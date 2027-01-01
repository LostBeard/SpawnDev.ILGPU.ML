using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using F4 = Vec4LoadMatMul.F4;
using W16 = FusedDequantMatMul.W16;

/// <summary>
/// One to eight tokens times a quantized matrix on the tensor cores in whole numbers (CUDA, sm_75 and later): output [M, N] = input [M, K] x weight [N][K], the weights read once for all tokens. A warp computes 16 outputs of 8 tokens. A token's
/// inputs share a step of their largest / 32,512 for every 32 of them (as Act16 and Row16 round), and such a whole number is 256 times one signed byte plus another: two products of 8-bit matrices, 32 weights deep, and exact. The weights only
/// have to be bytes, which takes a mask where <see cref="MmvKQuant"/> makes 16-bit floats of them, and there are half as many products. The kernel rounds the inputs itself: no launch before it, which small matrices waited for longer than they
/// took. A token's outputs do not depend on the tokens beside it, to the last bit.
/// </summary>
internal static class MmvTokens
{
    private const int Outputs = 16, MostWarps = 8;

    /// <summary>One lane's part of 64 weights of an output: eight bytes of each of two times 32 weights, and their scales.</summary>
    internal interface IWeights<TSelf> where TSelf : unmanaged, IWeights<TSelf>
    {
        /// <summary>The header of the 256 weights that a unit belongs to (types whose units have their own scales: nothing). Warps that took all 256, to read it once, were no faster, and slower on rows of 10,240 (MEASURED RTX 4070).</summary>
        static abstract TSelf Head(ArrayView<long> w, int output, int super, int K);
        /// <summary>One part, with the header read before.</summary>
        static abstract TSelf Load(TSelf head, ArrayView<long> w, int output, int unit, int K, int t);
        /// <summary>The weights 8t to 8t + 7 of the first (0) or second (1) 32, a signed byte each.</summary>
        static abstract long Bytes(TSelf o, int block);
        /// <summary>Where those 32 weights' inputs begin, in quads.</summary>
        static abstract int Quad(int unit, int block);
        /// <summary>The sum so far and these weights' share, every fused step spelt out: left to the driver, a token's last bit depended on its place among the eight. <paramref name="first"/> and <paramref name="second"/> are the sums over 16 weights each where <see cref="Halves"/>, else the first is the sum over all 32.</summary>
        static abstract float Add(float sum, TSelf o, int block, int first, int second, float step, float inputs);
        /// <summary>16 weights have a scale, not 32.</summary>
        static abstract bool Halves { get; }
    }

    /// <summary>The product of 16 rows and 8 columns, 32 deep.</summary>
    internal interface ICores { static abstract void Multiply(int a0, int a1, int a2, int a3, int b0, int b1, out int c0, out int c1, out int c2, out int c3); }
    internal struct Ampere : ICores
    {
        public static void Multiply(int a0, int a1, int a2, int a3, int b0, int b1, out int c0, out int c1, out int c2, out int c3)
            => CudaAsm.Emit("{ .reg .s32 z; mov.s32 z, 0; mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {z, z, z, z}; }", out c0, out c1, out c2, out c3, a0, a1, a2, a3, b0, b1);
    }
    // eight rows at a time: the form for 16 (m16n8k16) needs sm_80 (NVIDIA's ptxas, and an RTX 2060)
    internal struct Turing : ICores
    {
        public static void Multiply(int a0, int a1, int a2, int a3, int b0, int b1, out int c0, out int c1, out int c2, out int c3)
            => CudaAsm.Emit("{ .reg .s32 z, p, q, r, s; mov.s32 z, 0; mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {p, q}, {%4}, {%8}, {z, z}; mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%6}, {%9}, {p, q}; mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {r, s}, {%5}, {%8}, {z, z}; mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2, %3}, {%7}, {%9}, {r, s}; }", out c0, out c1, out c2, out c3, a0, a1, a2, a3, b0, b1);
    }

    private const long Low4 = 0x0F0F0F0F0F0F0F0F;
    // eight bytes from an even address, given in 16 bits
    private static long Eight(ArrayView<long> w, int at)
    {
        int i = at >> 2, by = (at & 3) << 4; long a = w[i]; if (by == 0) return a;
        long b = w[i + 1]; return (long)((ulong)a >> by) | (b << (64 - by));
    }
    private static int Word16(ArrayView<long> w, int at) => (int)(w[at >> 2] >> ((at & 3) << 4)) & 0xFFFF;
    private static float Half(int h) => FusedDequantMatMul.HalfToFloat(h);

    internal struct Q4K : IWeights<Q4K>
    {
        public long Q; public float D, Dmin; public int S0, S1;
        public static bool Halves => false;
        public static int Quad(int unit, int block) => unit * 16 + block * 8;
        public W16 H;
        public static Q4K Head(ArrayView<long> w, int output, int super, int K) { var h = w.Cast<W16>().AsAligned16()[(output * (K >> 8) + super) * 9]; return new Q4K { H = h, D = Half(h.a & 0xFFFF), Dmin = Half((h.a >> 16) & 0xFFFF) }; }
        public static Q4K Load(Q4K o, ArrayView<long> w, int output, int unit, int K, int t)
        {
            int so = (output * (K >> 8) + (unit >> 2)) * 9, part = unit & 3;
            return new Q4K
            {
                H = o.H, D = o.D, Dmin = o.Dmin, Q = w[2 * (so + 1 + 2 * part) + t],
                S0 = FusedDequantMatMul.ScaleMinRegs(o.H.b, o.H.c, o.H.d, 2 * part), S1 = FusedDequantMatMul.ScaleMinRegs(o.H.b, o.H.c, o.H.d, 2 * part + 1),
            };
        }
        public static long Bytes(Q4K o, int block) => (block == 0 ? o.Q : o.Q >> 4) & Low4;
        public static float Add(float sum, Q4K o, int block, int first, int second, float step, float inputs)
        {
            int s = block == 0 ? o.S0 : o.S1; return MathF.FusedMultiplyAdd(-o.Dmin * (s >> 8), inputs, MathF.FusedMultiplyAdd(o.D * (s & 0xFF), step * first, sum));
        }
    }

    internal struct Q5K : IWeights<Q5K>
    {
        public long Q, Fifth; public float D, Dmin; public int S0, S1;
        public static bool Halves => false;
        public static int Quad(int unit, int block) => unit * 16 + block * 8;
        public W16 H;
        public static Q5K Head(ArrayView<long> w, int output, int super, int K) { var h = w.Cast<W16>().AsAligned16()[(output * (K >> 8) + super) * 11]; return new Q5K { H = h, D = Half(h.a & 0xFFFF), Dmin = Half((h.a >> 16) & 0xFFFF) }; }
        public static Q5K Load(Q5K o, ArrayView<long> w, int output, int unit, int K, int t)
        {
            int so = (output * (K >> 8) + (unit >> 2)) * 11, part = unit & 3;
            return new Q5K
            {
                H = o.H, D = o.D, Dmin = o.Dmin, Q = w[2 * (so + 3 + 2 * part) + t], Fifth = w[2 * (so + 1) + t] >> (2 * part),
                S0 = FusedDequantMatMul.ScaleMinRegs(o.H.b, o.H.c, o.H.d, 2 * part), S1 = FusedDequantMatMul.ScaleMinRegs(o.H.b, o.H.c, o.H.d, 2 * part + 1),
            };
        }
        public static long Bytes(Q5K o, int block) => ((block == 0 ? o.Q : o.Q >> 4) & Low4) | (((block == 0 ? o.Fifth : o.Fifth >> 1) & 0x0101010101010101) << 4);
        public static float Add(float sum, Q5K o, int block, int first, int second, float step, float inputs)
        {
            int s = block == 0 ? o.S0 : o.S1; return MathF.FusedMultiplyAdd(-o.Dmin * (s >> 8), inputs, MathF.FusedMultiplyAdd(o.D * (s & 0xFF), step * first, sum));
        }
    }

    /// <summary>210 bytes for 256 values: the values 0-31 and 64-95 share their bytes (unit 0), 32-63 and 96-127 (1), the same 128 further on (2, 3).</summary>
    internal struct Q6K : IWeights<Q6K>
    {
        public long Q, High; public float D; public int S0, S1;
        public static bool Halves => true;
        public static int Quad(int unit, int block) => (unit >> 2) * 64 + (unit & 2) * 16 + (unit & 1) * 8 + block * 16;
        public long Scales0, Scales1;
        public static Q6K Head(ArrayView<long> w, int output, int super, int K)
        {
            int at = (output * (K >> 8) + super) * 105; return new Q6K { Scales0 = Eight(w, at + 96), Scales1 = Eight(w, at + 100), D = Half(Word16(w, at + 104)) };      // in 16 bits
        }
        public static Q6K Load(Q6K o, ArrayView<long> w, int output, int unit, int K, int t)
        {
            int at = (output * (K >> 8) + (unit >> 2)) * 105, half = (unit >> 1) & 1, odd = unit & 1; long scales = (half == 0 ? o.Scales0 : o.Scales1) >> (16 * odd);
            return new Q6K { Scales0 = o.Scales0, Scales1 = o.Scales1, D = o.D, Q = Eight(w, at + half * 32 + odd * 16 + t * 4), High = Eight(w, at + 64 + half * 16 + t * 4) >> (2 * odd), S0 = (int)scales & 0xFFFF, S1 = (int)(scales >> 32) & 0xFFFF };
        }
        // 0 to 63 less 32, as signed bytes
        public static long Bytes(Q6K o, int block) => ((((block == 0 ? o.Q : o.Q >> 4) & Low4) | (((block == 0 ? o.High : o.High >> 4) & 0x0303030303030303) << 4)) + 0x6060606060606060) ^ unchecked((long)0x8080808080808080);
        public static float Add(float sum, Q6K o, int block, int first, int second, float step, float inputs)
        {
            int s = block == 0 ? o.S0 : o.S1; return MathF.FusedMultiplyAdd(o.D * step, MathF.FusedMultiplyAdd((float)((s << 24) >> 24), (float)first, (float)((s << 16) >> 24) * (float)second), sum);
        }
    }

    /// <summary>Two blocks of 18 bytes: a scale, 16 bytes with values 0 to 15 in their low halves and 16 to 31 in their high ones, less 8.</summary>
    internal struct Q40 : IWeights<Q40>
    {
        public long Q0, Q1; public float D0, D1;
        public static bool Halves => false;
        public static int Quad(int unit, int block) => unit * 16 + block * 8;
        public static Q40 Head(ArrayView<long> w, int output, int super, int K) => default;
        public static Q40 Load(Q40 o, ArrayView<long> w, int output, int unit, int K, int t)
        {
            int at = (output * (K >> 6) + unit) * 18, part = (t & 1) * 4, by = (t >> 1) * 4;
            return new Q40 { Q0 = Eight(w, at + 1 + part) >> by, Q1 = Eight(w, at + 10 + part) >> by, D0 = Half(Word16(w, at)), D1 = Half(Word16(w, at + 9)) };
        }
        public static long Bytes(Q40 o, int block) => (((block == 0 ? o.Q0 : o.Q1) & Low4) + 0x7878787878787878) ^ unchecked((long)0x8080808080808080);
        public static float Add(float sum, Q40 o, int block, int first, int second, float step, float inputs) => MathF.FusedMultiplyAdd(block == 0 ? o.D0 : o.D1, step * first, sum);
    }

    internal struct Q80 : IWeights<Q80>
    {
        public long Q0, Q1; public float D0, D1;
        public static bool Halves => false;
        public static int Quad(int unit, int block) => unit * 16 + block * 8;
        public static Q80 Head(ArrayView<long> w, int output, int super, int K) => default;
        public static Q80 Load(Q80 o, ArrayView<long> w, int output, int unit, int K, int t)
        {
            int at = (output * (K >> 6) + unit) * 34; return new Q80 { Q0 = Eight(w, at + 1 + 4 * t), Q1 = Eight(w, at + 18 + 4 * t), D0 = Half(Word16(w, at)), D1 = Half(Word16(w, at + 17)) };
        }
        public static long Bytes(Q80 o, int block) => block == 0 ? o.Q0 : o.Q1;
        public static float Add(float sum, Q80 o, int block, int first, int second, float step, float inputs) => MathF.FusedMultiplyAdd(block == 0 ? o.D0 : o.D1, step * first, sum);
    }

    private static int Pack(int a, int b, int c, int d) => (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | (d << 24);
    private static int PackHigh(int a, int b, int c, int d) => (((a + 128) >> 8) & 0xFF) | (((b + 128) & 0xFF00)) | (((c + 128) & 0xFF00) << 8) | (((d + 128) & 0xFF00) << 16);

    internal static void Impl<TWeights, TCores>(ArrayView<F4> x4, ArrayView<long> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N) where TWeights : unmanaged, IWeights<TWeights> where TCores : struct, ICores
    {
        int tid = Group.IdxX, warps = Group.DimX >> 5, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, n0 = Grid.IdxX * Outputs, last = N - 1, rA = XMath.Min(n0 + g, last), rB = XMath.Min(n0 + g + 8, last), units = K >> 6;
        int tok0 = 2 * t, tok1 = 2 * t + 1; float a0 = 0f, a1 = 0f, b0 = 0f, b1 = 0f;      // the lane's results: outputs g and g + 8 for two tokens
        for (int unit = warp; unit < units; unit += warps)
        {
            var A = TWeights.Load(TWeights.Head(w, rA, unit >> 2, K), w, rA, unit, K, t); var B = TWeights.Load(TWeights.Head(w, rB, unit >> 2, K), w, rB, unit, K, t);
            Block<TWeights, TCores>(x4, A, B, 0, unit, M, K, g, t, tok0, tok1, ref a0, ref a1, ref b0, ref b1);
            Block<TWeights, TCores>(x4, A, B, 1, unit, M, K, g, t, tok0, tok1, ref a0, ref a1, ref b0, ref b1);
        }
        MmvKQuant.Store(output, a0, a1, b0, b1, tid, warps, warp, g, tok0, tok1, n0, M, N);
    }

    private static void Block<TWeights, TCores>(ArrayView<F4> x4, TWeights A, TWeights B, int block, int unit, int M, int K, int g, int t, int tok0, int tok1, ref float a0, ref float a1, ref float b0, ref float b1)
        where TWeights : unmanaged, IWeights<TWeights> where TCores : struct, ICores
    {
        // token g's inputs 8t to 8t + 7 of the 32; the largest of all 32 is found by the four lanes of the token
        F4 p = default, q = default; if (g < M) { int at = g * (K >> 2) + TWeights.Quad(unit, block) + 2 * t; p = x4.AsAligned16()[at]; q = x4.AsAligned16()[at + 1]; }
        float most = MathF.Max(MathF.Max(MathF.Max(MathF.Abs(p.A), MathF.Abs(p.B)), MathF.Max(MathF.Abs(p.C), MathF.Abs(p.D))), MathF.Max(MathF.Max(MathF.Abs(q.A), MathF.Abs(q.B)), MathF.Max(MathF.Abs(q.C), MathF.Abs(q.D))));
        most = MathF.Max(most, Warp.ShuffleXor(most, 1)); most = MathF.Max(most, Warp.ShuffleXor(most, 2));
        float by = most > 1e-30f ? 32512f / most : 0f, step = most / 32512f;
        int i0 = Whole(p.A * by), i1 = Whole(p.B * by), i2 = Whole(p.C * by), i3 = Whole(p.D * by), i4 = Whole(q.A * by), i5 = Whole(q.B * by), i6 = Whole(q.C * by), i7 = Whole(q.D * by);
        int sum = i0 + i1 + i2 + i3 + i4 + i5 + i6 + i7; sum += Warp.ShuffleXor(sum, 1); sum += Warp.ShuffleXor(sum, 2); float inputs = step * sum;
        int low0 = Pack(i0, i1, i2, i3), low1 = Pack(i4, i5, i6, i7), high0 = PackHigh(i0, i1, i2, i3), high1 = PackHigh(i4, i5, i6, i7);
        long wa = TWeights.Bytes(A, block), wb = TWeights.Bytes(B, block); int wa0 = (int)wa, wa1 = (int)(wa >> 32), wb0 = (int)wb, wb1 = (int)(wb >> 32);
        float step0 = Warp.Shuffle(step, 4 * tok0), step1 = Warp.Shuffle(step, 4 * tok1), inputs0 = Warp.Shuffle(inputs, 4 * tok0), inputs1 = Warp.Shuffle(inputs, 4 * tok1);
        int c0, c1, c2, c3, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        if (TWeights.Halves)
        {
            int one = t < 2 ? -1 : 0; Both<TCores>(wa0 & one, wb0 & one, wa1 & one, wb1 & one, low0, low1, high0, high1, out c0, out c1, out c2, out c3);
            Both<TCores>(wa0 & ~one, wb0 & ~one, wa1 & ~one, wb1 & ~one, low0, low1, high0, high1, out d0, out d1, out d2, out d3);
        }
        else Both<TCores>(wa0, wb0, wa1, wb1, low0, low1, high0, high1, out c0, out c1, out c2, out c3);
        a0 = TWeights.Add(a0, A, block, c0, d0, step0, inputs0); a1 = TWeights.Add(a1, A, block, c1, d1, step1, inputs1);
        b0 = TWeights.Add(b0, B, block, c2, d2, step0, inputs0); b1 = TWeights.Add(b1, B, block, c3, d3, step1, inputs1);
    }

    private static int Whole(float v) => (int)Interop.FloatAsInt(v + 12582912f) - 0x4B400000;       // FusedDequantMatMul.Rounded without what the float adds

    private static void Both<TCores>(int a0, int a1, int a2, int a3, int low0, int low1, int high0, int high1, out int c0, out int c1, out int c2, out int c3) where TCores : struct, ICores
    {
        TCores.Multiply(a0, a1, a2, a3, low0, low1, out int l0, out int l1, out int l2, out int l3); TCores.Multiply(a0, a1, a2, a3, high0, high1, out int h0, out int h1, out int h2, out int h3);
        c0 = l0 + (h0 << 8); c1 = l1 + (h1 << 8); c2 = l2 + (h2 << 8); c3 = l3 + (h3 << 8);
    }

    /// <summary>Warps in the whole grid that <see cref="WarpsFor"/> aims at. Env GGUF_TOKENS_WARPS, for measurements.</summary>
    internal static int TargetWarps = int.TryParse(Environment.GetEnvironmentVariable("GGUF_TOKENS_WARPS"), out int w) && w > 0 ? w : 6144;
    /// <summary>
    /// Warps that share a group's 16 outputs: enough in the whole grid to fill the card, no more than finish in as few turns, and two at least, as a core holds 32 groups but 64 warps (MEASURED RTX 4070, five tokens, one warp / two: Q4_K
    /// 2560 x 262144 2,506 / 1,732 us, Q6_K 2,566 / 1,648).
    /// </summary>
    internal static int WarpsFor(int N, int K)
    {
        int tiles = GroupsFor(N), blocks = K >> 6, warps = Math.Min(Math.Clamp((TargetWarps + tiles - 1) / tiles, 2, MostWarps), blocks), turns = (blocks + warps - 1) / warps;
        return (blocks + turns - 1) / turns;
    }
    internal static int GroupsFor(int N) => (N + Outputs - 1) / Outputs;

    internal static Action<KernelConfig, ArrayView<F4>, ArrayView<long>, ArrayView1D<float, Stride1D.Dense>, int, int, int> KernelFor(Accelerator accelerator, GGMLType type, bool turing) => !turing ? Of<Ampere>(accelerator, type) : Of<Turing>(accelerator, type);
    private static Action<KernelConfig, ArrayView<F4>, ArrayView<long>, ArrayView1D<float, Stride1D.Dense>, int, int, int> Of<TCores>(Accelerator accelerator, GGMLType type) where TCores : struct, ICores
        => accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<long>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(type switch
        { GGMLType.Q4_K => Impl<Q4K, TCores>, GGMLType.Q5_K => Impl<Q5K, TCores>, GGMLType.Q6_K => Impl<Q6K, TCores>, GGMLType.Q4_0 => Impl<Q40, TCores>, GGMLType.Q8_0 => Impl<Q80, TCores>, _ => throw new NotSupportedException($"{type}") });
}
