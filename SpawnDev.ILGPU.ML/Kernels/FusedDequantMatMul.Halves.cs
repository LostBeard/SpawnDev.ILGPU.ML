using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;
using IV = ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense>;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

// Sixteen weights at a time as eight pairs of 16-bit floats, what the tensor cores take, for the experts of a prompt (MmaKQuantGemm.PartsExperts). Four calls of Quad read the scale and the signs four times and take every weight through a
// 32-bit float. Here they are read once, and for IQ3_XXS and IQ3_S a pair of weights is multiplied by one instruction (mul.rn.f16x2: sm_53+, one rounding, subnormals kept), with the bits of the 32-bit way: there code * scale * d is exact in
// 24 bits and rounded once to 16; here code * scale has at most 11 bits (62 * 31, 15 * 31 < 2048) and is exact in 16-bit floats, so the product with d is the only rounding.
// MEASURED 2026-12-30 (RTX 4070, tools/llm-bench/expert_parts_bench.cs, 145 experts of 14 rows, us a launch, 2048 -> 512 / 512 -> 2048): IQ3_XXS 653 / 628 -> 511 / 484, IQ3_S 668 / 633 -> 531 / 533, IQ4_XS 642 / 562 -> 605 / 527.
// IQ4_XS keeps the polynomial of its levels: a table of pairs with two exact products was slower than four at a time (698 us).
public partial class FusedDequantMatMul
{
    /// <summary>A/B: false reads the experts of IQ3_XXS, IQ3_S and IQ4_XS four weights at a time for the tensor cores, as every other type (env GGUF_EXPERT_HALVES=0). The same bits.</summary>
    public static bool ExpertHalves = Environment.GetEnvironmentVariable("GGUF_EXPERT_HALVES") != "0";

    /// <summary>16 weights, two 16-bit floats a word, the first lowest.</summary>
    internal struct H16 { public uint Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7; }
    internal interface IHalves
    {
        /// <summary>The weights 16 half .. 16 half + 15 of the row that begins at byte <paramref name="row"/>; t the type's <see cref="IQPairs"/>.</summary>
        static abstract H16 Of(IV w, IV t, int row, int half);
    }

    /// <summary>Any type, by its decoder for four weights.</summary>
    internal struct ByQuads<T> : IHalves where T : struct, IQuads
    {
        public static H16 Of(IV w, IV t, int row, int half)
        {
            int q = 4 * half; F4 a = T.Quad(w, t, row, q), b = T.Quad(w, t, row, q + 1), c = T.Quad(w, t, row, q + 2), d = T.Quad(w, t, row, q + 3);
            return new H16 { Y0 = MmaKQuantGemm.PackF16(a.A, a.B), Y1 = MmaKQuantGemm.PackF16(a.C, a.D), Y2 = MmaKQuantGemm.PackF16(b.A, b.B), Y3 = MmaKQuantGemm.PackF16(b.C, b.D),
                Y4 = MmaKQuantGemm.PackF16(c.A, c.B), Y5 = MmaKQuantGemm.PackF16(c.C, c.D), Y6 = MmaKQuantGemm.PackF16(d.A, d.B), Y7 = MmaKQuantGemm.PackF16(d.C, d.D) };
        }
    }
    /// <summary><see cref="ByQuads{T}"/> for Turing, which converts one float at a time.</summary>
    internal struct ByQuadsSm75<T> : IHalves where T : struct, IQuads
    {
        public static H16 Of(IV w, IV t, int row, int half)
        {
            int q = 4 * half; F4 a = T.Quad(w, t, row, q), b = T.Quad(w, t, row, q + 1), c = T.Quad(w, t, row, q + 2), d = T.Quad(w, t, row, q + 3);
            return new H16 { Y0 = MmaKQuantGemm.PackF16Sm75(a.A, a.B), Y1 = MmaKQuantGemm.PackF16Sm75(a.C, a.D), Y2 = MmaKQuantGemm.PackF16Sm75(b.A, b.B), Y3 = MmaKQuantGemm.PackF16Sm75(b.C, b.D),
                Y4 = MmaKQuantGemm.PackF16Sm75(c.A, c.B), Y5 = MmaKQuantGemm.PackF16Sm75(c.C, c.D), Y6 = MmaKQuantGemm.PackF16Sm75(d.A, d.B), Y7 = MmaKQuantGemm.PackF16Sm75(d.C, d.D) };
        }
    }

    private static uint Mul2(uint a, uint b) { CudaAsm.Emit("mul.rn.f16x2 %0, %1, %2;", out uint r, a, b); return r; }
    // a small whole number, or quarters of one, twice
    private static uint Twice(float v) { CudaAsm.Emit("{ .reg .b16 one; cvt.rn.f16.f32 one, %1; mov.b32 %0, {one, one}; }", out uint r, v); return r; }
    // two bits, set = minus, as the signs of a pair
    private static uint Signs2(int bits) => ((uint)(bits & 1) << 15) | ((uint)(bits & 2) << 30);

    // four entries of a code book of pairs, two words each, with 16 signs (the first weight's lowest), times scale, times d
    private static H16 Entries4(IV t, int e0, int e1, int e2, int e3, int signs, uint scale, uint d) => new()
    {
        Y0 = Mul2(d, Mul2(scale, (uint)t[2 * e0] ^ Signs2(signs))), Y1 = Mul2(d, Mul2(scale, (uint)t[2 * e0 + 1] ^ Signs2(signs >> 2))),
        Y2 = Mul2(d, Mul2(scale, (uint)t[2 * e1] ^ Signs2(signs >> 4))), Y3 = Mul2(d, Mul2(scale, (uint)t[2 * e1 + 1] ^ Signs2(signs >> 6))),
        Y4 = Mul2(d, Mul2(scale, (uint)t[2 * e2] ^ Signs2(signs >> 8))), Y5 = Mul2(d, Mul2(scale, (uint)t[2 * e2 + 1] ^ Signs2(signs >> 10))),
        Y6 = Mul2(d, Mul2(scale, (uint)t[2 * e3] ^ Signs2(signs >> 12))), Y7 = Mul2(d, Mul2(scale, (uint)t[2 * e3 + 1] ^ Signs2(signs >> 14))),
    };
    // the parity of 7 bits as the eighth
    private static int EvenSigns(int seven) { int f = seven ^ (seven >> 4); return seven | (((0x6996 >> (f & 15)) & 1) << 7); }

    internal struct Iq3XxsHalves : IHalves
    {
        public static H16 Of(IV w, IV t, int row, int half)
        {
            int b = row + (half >> 4) * 98, h = half & 15;
            int i = (b + 2 + 4 * h) >> 2, j = (b + 66 + 4 * (h >> 1)) >> 2, next = ((b + 2) >> 1) & 1; bool apart = next != 0;
            int e = Joined(w[i], w[i + next], apart), word = Joined(w[j], w[j + next], apart), d = ReadU16(w, b), fourteen = word >> (14 * (h & 1));
            int signs = EvenSigns(fourteen & 127) | (EvenSigns((fourteen >> 7) & 127) << 8);
            return Entries4(t, e & 255, (e >> 8) & 255, (e >> 16) & 255, (e >> 24) & 255, signs, Twice(0.25f + 0.5f * (int)((uint)word >> 28)), (uint)(d | (d << 16)));
        }
    }

    internal struct Iq3SHalves : IHalves
    {
        public static H16 Of(IV w, IV t, int row, int half)
        {
            int b = row + (half >> 4) * 110, h = half & 15, part = h >> 1;
            int i = (b + 2 + 4 * h) >> 2, next = ((b + 2) >> 1) & 1;
            int e = Joined(w[i], w[i + next], next != 0), ninth = U8(w, b + 66 + part) >> (4 * (h & 1)), signs = ReadU16(w, b + 74 + 2 * h), d = ReadU16(w, b);
            int scale = 1 + 2 * ((U8(w, b + 106 + (part >> 1)) >> ((part & 1) << 2)) & 15);
            return Entries4(t, (e & 255) | ((ninth & 1) << 8), ((e >> 8) & 255) | ((ninth & 2) << 7), ((e >> 16) & 255) | ((ninth & 4) << 6), ((e >> 24) & 255) | ((ninth & 8) << 5), signs, Twice(scale), (uint)(d | (d << 16)));
        }
    }

    internal struct Iq4XsHalves : IHalves
    {
        private static uint Pair(int two, float scale) => MmaKQuantGemm.PackF16Sm75(scale * Level(two & 15), scale * Level((two >> 8) & 15));
        public static H16 Of(IV w, IV t, int row, int half)
        {
            int i = (row + (half >> 4) * 136) >> 2, part = (half & 15) >> 1, at = i + 2 + 4 * part, shift = (half & 1) << 2, first = w[i], low = w[i + 1], d = first & 0xFFFF;
            float scale = HalfBits(d) * ((((low >> (4 * part)) & 15) | (((first >> (16 + 2 * part)) & 3) << 4)) - 32);
            int c0 = (w[at] >> shift) & 0x0F0F0F0F, c1 = (w[at + 1] >> shift) & 0x0F0F0F0F, c2 = (w[at + 2] >> shift) & 0x0F0F0F0F, c3 = (w[at + 3] >> shift) & 0x0F0F0F0F;
            return new H16 { Y0 = Pair(c0, scale), Y1 = Pair(c0 >> 16, scale), Y2 = Pair(c1, scale), Y3 = Pair(c1 >> 16, scale),
                Y4 = Pair(c2, scale), Y5 = Pair(c2 >> 16, scale), Y6 = Pair(c3, scale), Y7 = Pair(c3 >> 16, scale) };
        }
    }

    private MemoryBuffer1D<int, Stride1D.Dense>? _iqPairs;
    /// <summary>What <see cref="IHalves"/> of <paramref name="type"/> reads on the device: the code book as pairs of 16-bit floats, two words an entry. IQ4_XS reads none.</summary>
    private IV IQPairs(GGMLType type)
    {
        _iqPairs ??= _accelerator.Allocate1D(IQTables.Pairs());
        return type switch { GGMLType.IQ3_XXS => _iqPairs.View.SubView(0, 512), GGMLType.IQ3_S => _iqPairs.View.SubView(512, 1024), _ => _iqPairs.View };
    }

    private static Action<ArrayView<F4>, IV, IV, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, int, int>? HalvesOf(GGMLType type, bool turing) => type switch
    {
        _ when !ExpertHalves => null,
        GGMLType.IQ3_XXS => turing ? MmaKQuantGemm.PartsSm75Experts<Iq3Xxs, Iq3XxsHalves> : MmaKQuantGemm.PartsExperts<Iq3Xxs, Iq3XxsHalves>,
        GGMLType.IQ3_S => turing ? MmaKQuantGemm.PartsSm75Experts<Iq3S, Iq3SHalves> : MmaKQuantGemm.PartsExperts<Iq3S, Iq3SHalves>,
        GGMLType.IQ4_XS => turing ? MmaKQuantGemm.PartsSm75Experts<Iq4Xs, Iq4XsHalves> : MmaKQuantGemm.PartsExperts<Iq4Xs, Iq4XsHalves>,
        _ => null,
    };
}
