using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

// The weight types in blocks of 32 (Q4_0, Q4_1, Q5_0, Q8_0, IQ4_NL, MXFP4) for the kernels of FusedDequantMatMul.IQ.cs: 32 weights with their scale read once and the bytes four at a time. A matrix whose width is no multiple of 256
// cannot have a K-quant, so files take these types for it: the experts of Nemotron 3 Nano 30B (1,856 values) and Inkling 2 Mini (1,152). Their products with one token's row and with many rows have kernels of their own in
// FusedDequantMatMul.cs, which read a weight at a time (Q8_0: words); PartsOf32 puts these in their place, to compare.
public partial class FusedDequantMatMul
{
    /// <summary>A/B: true multiplies matrices of Q4_0, Q4_1, Q5_0, IQ4_NL and MXFP4 32 weights at a time, by a few rows and in tiles, on backends with groups (env GGUF_PARTS32=1 / 0). Not yet measured on a card, so null = false.</summary>
    public static bool? PartsOf32 = Environment.GetEnvironmentVariable("GGUF_PARTS32") is { } parts ? parts != "0" : null;

    /// <summary>The types <see cref="MethodsOf"/> has kernels for.</summary>
    private static bool HasParts(GGMLType type) => IsIQ(type) || type is GGMLType.Q4_0 or GGMLType.Q4_1 or GGMLType.Q5_0 or GGMLType.Q8_0 or GGMLType.IQ4_NL or GGMLType.MXFP4;
    private bool InParts(GGMLType type) => (PartsOf32 ?? false) && type != GGMLType.Q8_0 && HasParts(type) && _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
    private bool RowsInParts(FV input, int M, int N, GGMLType type) =>
        InParts(type) && M <= RowsMax && N % 4 == 0 && !ForceGenericRows && _accelerator.MaxGroupSize.X >= IqRowThreads && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0;
    /// <summary>Whether the experts' kernels read rows of <paramref name="K"/> weights of this type: whole blocks, and whole parts of 32.</summary>
    private static bool ExpertRow(GGMLType type, int K) => type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K ? K % 256 == 0 : HasParts(type) && K % Math.Max(32, BlockElements(type)) == 0;

    private const int Highs = unchecked((int)0xF0F0F0F0);
    private struct I4 { public int A, B, C, D; }
    // 32 bits of two words, from bit s of the first on (s = 0, 8, 16, 24)
    private static int Across(int low, int high, int s) => (int)((uint)low >> s) | ((high << (31 - s)) << 1);
    // 4 and 16 bytes from any byte on; the word behind is read only when they reach into it
    private static int Word(IV w, int b) { int i = b >> 2, s = (b & 3) << 3; return Across(w[i], w[i + IntrinsicMath.Min(s, 1)], s); }
    private static I4 Sixteen(IV w, int b)
    {
        int i = b >> 2, s = (b & 3) << 3, w0 = w[i], w1 = w[i + 1], w2 = w[i + 2], w3 = w[i + 3], w4 = w[i + 3 + IntrinsicMath.Min(s, 1)];
        return new I4 { A = Across(w0, w1, s), B = Across(w1, w2, s), C = Across(w2, w3, s), D = Across(w3, w4, s) };
    }

    // In all but Q8_0 byte j of the 16 bytes holds weight j in its low half and weight j + 16 in its high half.

    // [d fp16][16 bytes]: 18 bytes. A weight is d * (0..15 - 8)
    internal struct Q40 : IIQ
    {
        public static int RowBytes(int K) => (K >> 5) * 18;
        public static int Entries() => 0;
        // the low halves less 8, times 16: a half moves to the top of its byte, where turning its highest bit takes 8 off
        private static int Four(int halves) => ((halves << 4) & Highs) ^ Tops;
        private static float Scale(IV w, int b) => HalfBits(ReadU16(w, b)) * 0.0625f;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + u * 18; var n = Sixteen(w, b + 2);
            return Scale(w, b) * (Dot(Four(n.A), x0) + Dot(Four(n.B), x1) + Dot(Four(n.C), x2) + Dot(Four(n.D), x3) + Dot(Four(n.A >> 4), x4) + Dot(Four(n.B >> 4), x5) + Dot(Four(n.C >> 4), x6) + Dot(Four(n.D >> 4), x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q) { int b = row + (q >> 3) * 18; return Scaled(Four(At(w, b + 2 + 4 * (q & 3)) >> (q & 4)), Scale(w, b)); }
    }

    // [d fp16][m fp16][16 bytes]: 20 bytes, whole words. A weight is d * (0..15) + m
    internal struct Q41 : IIQ
    {
        public static int RowBytes(int K) => (K >> 5) * 20;
        public static int Entries() => 0;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = (row + u * 20) >> 2, both = w[i], a = w[i + 1], b = w[i + 2], c = w[i + 3], d = w[i + 4];
            return HalfBits(both & 0xFFFF) * (Dot(a & Fifteens, x0) + Dot(b & Fifteens, x1) + Dot(c & Fifteens, x2) + Dot(d & Fifteens, x3) + Dot((a >> 4) & Fifteens, x4) + Dot((b >> 4) & Fifteens, x5) + Dot((c >> 4) & Fifteens, x6) + Dot((d >> 4) & Fifteens, x7))
                + HalfBits((both >> 16) & 0xFFFF) * (Sum(x0) + Sum(x1) + Sum(x2) + Sum(x3) + Sum(x4) + Sum(x5) + Sum(x6) + Sum(x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int i = (row + (q >> 3) * 20) >> 2, both = w[i];
            return ScaledLess((w[i + 1 + (q & 3)] >> (q & 4)) & Fifteens, HalfBits(both & 0xFFFF), -HalfBits((both >> 16) & 0xFFFF));
        }
    }

    // [d fp16][4 bytes: the fifth bits][16 bytes]: 22 bytes. A weight is d * (0..31 - 16)
    internal struct Q50 : IIQ
    {
        public static int RowBytes(int K) => (K >> 5) * 22;
        public static int Entries() => 0;
        // four numbers of 5 bits less 16, times 8, as in Q40
        private static int Four(int halves, int fifths) => (((halves & Fifteens) | (Bits(fifths) << 4)) << 3) ^ Tops;
        private static float Scale(IV w, int b) => HalfBits(ReadU16(w, b)) * 0.125f;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + u * 22, h = At(w, b + 2); var n = Sixteen(w, b + 6);
            return Scale(w, b) * (Dot(Four(n.A, h), x0) + Dot(Four(n.B, h >> 4), x1) + Dot(Four(n.C, h >> 8), x2) + Dot(Four(n.D, h >> 12), x3)
                + Dot(Four(n.A >> 4, h >> 16), x4) + Dot(Four(n.B >> 4, h >> 20), x5) + Dot(Four(n.C >> 4, h >> 24), x6) + Dot(Four(n.D >> 4, h >> 28), x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int b = row + (q >> 3) * 22, k = q & 7; return Scaled(Four(At(w, b + 6 + 4 * (k & 3)) >> (k & 4), At(w, b + 2) >> (4 * k)), Scale(w, b));
        }
    }

    // [d fp16][32 bytes]: 34 bytes. A weight is d * (-128..127)
    internal struct Q80 : IIQ
    {
        public static int RowBytes(int K) => (K >> 5) * 34;
        public static int Entries() => 0;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + u * 34; var n = Sixteen(w, b + 2); var m = Sixteen(w, b + 18);
            return HalfBits(ReadU16(w, b)) * (Dot(n.A, x0) + Dot(n.B, x1) + Dot(n.C, x2) + Dot(n.D, x3) + Dot(m.A, x4) + Dot(m.B, x5) + Dot(m.C, x6) + Dot(m.D, x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q) { int b = row + (q >> 3) * 34; return Scaled(At(w, b + 2 + 4 * (q & 7)), HalfBits(ReadU16(w, b))); }
    }

    // [d fp16][16 bytes]: 18 bytes, Q4_0's with ggml's 16 levels in place of the numbers
    internal struct Iq4Nl : IIQ
    {
        public static int RowBytes(int K) => (K >> 5) * 18;
        public static int Entries() => 0;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + u * 18; var n = Sixteen(w, b + 2);
            return HalfBits(ReadU16(w, b)) * (DotLevels(n.A, 0, x0) + DotLevels(n.B, 0, x1) + DotLevels(n.C, 0, x2) + DotLevels(n.D, 0, x3) + DotLevels(n.A, 4, x4) + DotLevels(n.B, 4, x5) + DotLevels(n.C, 4, x6) + DotLevels(n.D, 4, x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int b = row + (q >> 3) * 18, c = At(w, b + 2 + 4 * (q & 3)) >> (q & 4); float scale = HalfBits(ReadU16(w, b));
            return new F4 { A = scale * Level(c & 15), B = scale * Level((c >> 8) & 15), C = scale * Level((c >> 16) & 15), D = scale * Level((c >> 24) & 15) };
        }
    }

    // [an exponent in a byte][16 bytes]: 17 bytes, so blocks and rows begin at any byte. A weight is 2^(e - 127) times a 4-bit float: a sign and 0, 0.5, 1, 1.5, 2, 3, 4, 6 (NVFP4's, which are counted in halves)
    internal struct Mxfp4 : IIQ
    {
        public static int RowBytes(int K) => (K >> 5) * 17;
        public static int Entries() => 0;
        private static float Scale(IV w, int b) => 0.5f * Float8E8M0Extensions.RawBitsToFloat(U8(w, b));
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + u * 17; var n = Sixteen(w, b + 1);
            return Scale(w, b) * (DotSmall(n.A, x0) + DotSmall(n.B, x1) + DotSmall(n.C, x2) + DotSmall(n.D, x3) + DotSmall(n.A >> 4, x4) + DotSmall(n.B >> 4, x5) + DotSmall(n.C >> 4, x6) + DotSmall(n.D >> 4, x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int b = row + (q >> 3) * 17, c = Word(w, b + 1 + 4 * (q & 3)) >> (q & 4); float scale = Scale(w, b);
            return new F4 { A = scale * SmallFloat(c), B = scale * SmallFloat(c >> 8), C = scale * SmallFloat(c >> 16), D = scale * SmallFloat(c >> 24) };
        }
    }
}
