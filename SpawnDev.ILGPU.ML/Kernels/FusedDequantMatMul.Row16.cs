using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

// One row (a token) times a Q4_K matrix with the row in 16 bits. In fp32 every one of the matrix's weights is cut out of its word, made a float, multiplied and added; here 32 weights and 32 inputs give one whole number
// (16 dp2a: two 16-bit inputs times two bytes each, NVIDIA's PTX ISA 9.7.1.25, sm_61+) and one conversion. The kernel rounds the row itself, a lane its 64 values once for all outputs of its warp, so there is no launch
// for it and nothing for the step before to write. Rounding as in Act16: 32 values share a step of amax / 32512.
public partial class FusedDequantMatMul
{
    /// <summary>One row times Q4_K with 16-bit inputs (CUDA sm_61+): how many outputs a warp computes, 4 or 8; 0 for the fp32 kernel; -1 (the default): 8 on sm_75 and later, where it was measured (RTX 2060, Lore, 2026-12-29: Gemma 4 E4B writes 39 -> 46 tokens a second, Qwen3 4B 58 -> 69; RTX 4070, 2026-12-29: Gemma 3 4B writes 103 -> 109 tokens a second, Mistral 7B 79 -> 85,
    /// Gemma 4 E4B 74 -> 79; against fp32 no other token first in 1,204 of these and Qwen3 4B, GGUFKVDIST stores=act16,row16), the fp32 kernel on older cards. Env GGUF_ROW16. Never in a model that drafts (<see cref="RowsAlike"/>): several rows have no such kernel, and theirs would have other bits.</summary>
    public static int Row16 = int.TryParse(Environment.GetEnvironmentVariable("GGUF_ROW16"), out int row16) ? row16 : -1;

    private readonly Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int>?[] _row16 = new Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int>?[4];

    // outputs a warp of the kernel with 16-bit inputs; 0: one row runs in fp32 here
    private int Row16Way => _accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.Dp4a(_accelerator) || !CanShuffle32 ? 0 : Row16 >= 0 ? Row16 : CudaCaps.TensorCores(_accelerator) || CudaCaps.TuringTensorCores(_accelerator) ? 8 : 0;

    private bool TryRow16(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int K, int N, string? row = null)
    {
        int way = Row16Way; if (way is not (4 or 8)) return false;
        bool eight = way == 8, rounded = RowFor(input, K, row, out var x4); ref var kernel = ref _row16[(eight ? 2 : 0) + (rounded ? 1 : 0)];
        kernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int>(rounded ? eight ? Row16Impl<EightOutputs, IsRounded> : Row16Impl<FourOutputs, IsRounded> : eight ? Row16Impl<EightOutputs, RoundsItself> : Row16Impl<FourOutputs, RoundsItself>);
        int outputs = Q4KVecCols * way; kernel(new KernelConfig((N + outputs - 1) / outputs, Q4KVecCols * 32), x4, weight.BaseView.Cast<W16>(), output, K, N);
        LastRowsKernel = eight ? "q4k-row16-8" : "q4k-row16-4"; return true;
    }

    private interface IOutputs { static abstract int Count { get; } }
    private struct FourOutputs : IOutputs { public static int Count => 4; }
    private struct EightOutputs : IOutputs { public static int Count => 8; }

    // 32 rounded inputs: 16 words of two (the first in the low half), the step, and the step times the sum of the whole numbers
    private struct Inputs16 { public int A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P; public float Step, Sum; public int SumFirst, SumSecond; }

    private static int Dp2aLow(int pair, int bytes, int sum) { CudaAsm.Emit("dp2a.lo.s32.s32 %0, %1, %2, %3;", out int r, pair, bytes, sum); return r; }
    private static int Dp2aHigh(int pair, int bytes, int sum) { CudaAsm.Emit("dp2a.hi.s32.s32 %0, %1, %2, %3;", out int r, pair, bytes, sum); return r; }

    // 1.5 * 2^23: a float of that size has steps of one, so adding it rounds v to a whole number, which then stands in the float's low bits (two's complement; the bits are 0x4B400000 + the number)
    private const float RoundIn = 12582912f; private const int RoundBits = 0x4B400000;
    private static int Rounded(float v) => (int)Interop.FloatAsInt(v + RoundIn);
    private static int Pair(int first, int second) => (first & 0xFFFF) | (second << 16);
    private static float Largest(F4 v) => MathF.Max(MathF.Max(MathF.Abs(v.A), MathF.Abs(v.B)), MathF.Max(MathF.Abs(v.C), MathF.Abs(v.D)));

    private static Inputs16 Round32(ArrayView<F4> x4, int at)
    {
        var a = x4.AsAligned16()[at]; var b = x4.AsAligned16()[at + 1]; var c = x4.AsAligned16()[at + 2]; var d = x4.AsAligned16()[at + 3]; var e = x4.AsAligned16()[at + 4]; var f = x4.AsAligned16()[at + 5]; var g = x4.AsAligned16()[at + 6]; var h = x4.AsAligned16()[at + 7];
        float most = MathF.Max(MathF.Max(MathF.Max(Largest(a), Largest(b)), MathF.Max(Largest(c), Largest(d))), MathF.Max(MathF.Max(Largest(e), Largest(f)), MathF.Max(Largest(g), Largest(h))));
        float by = most > 1e-30f ? 32512f / most : 0f; var r = new Inputs16 { Step = most / 32512f }; int sum = 0;
        int p = Rounded(a.A * by), q = Rounded(a.B * by); r.A = Pair(p, q); sum += p + q; p = Rounded(a.C * by); q = Rounded(a.D * by); r.B = Pair(p, q); sum += p + q;
        p = Rounded(b.A * by); q = Rounded(b.B * by); r.C = Pair(p, q); sum += p + q; p = Rounded(b.C * by); q = Rounded(b.D * by); r.D = Pair(p, q); sum += p + q;
        p = Rounded(c.A * by); q = Rounded(c.B * by); r.E = Pair(p, q); sum += p + q; p = Rounded(c.C * by); q = Rounded(c.D * by); r.F = Pair(p, q); sum += p + q;
        p = Rounded(d.A * by); q = Rounded(d.B * by); r.G = Pair(p, q); sum += p + q; p = Rounded(d.C * by); q = Rounded(d.D * by); r.H = Pair(p, q); sum += p + q; r.SumFirst = sum - unchecked(16 * RoundBits); int half = sum;
        p = Rounded(e.A * by); q = Rounded(e.B * by); r.I = Pair(p, q); sum += p + q; p = Rounded(e.C * by); q = Rounded(e.D * by); r.J = Pair(p, q); sum += p + q;
        p = Rounded(f.A * by); q = Rounded(f.B * by); r.K = Pair(p, q); sum += p + q; p = Rounded(f.C * by); q = Rounded(f.D * by); r.L = Pair(p, q); sum += p + q;
        p = Rounded(g.A * by); q = Rounded(g.B * by); r.M = Pair(p, q); sum += p + q; p = Rounded(g.C * by); q = Rounded(g.D * by); r.N = Pair(p, q); sum += p + q;
        p = Rounded(h.A * by); q = Rounded(h.B * by); r.O = Pair(p, q); sum += p + q; p = Rounded(h.C * by); q = Rounded(h.D * by); r.P = Pair(p, q); sum += p + q;
        r.SumSecond = sum - half - unchecked(16 * RoundBits); r.Sum = r.Step * (sum - unchecked(32 * RoundBits)); return r;           // the numbers' sum is far below 2^31, so the wrapped additions give it exactly
    }

    // four weights (one half byte of each byte of w) times two pairs
    private static int Four(int w, int first, int second, int sum) => Dp2aHigh(second, w, Dp2aLow(first, w, sum));

    // 64 weights of one output: the sub-blocks 2t and 2t + 1 of the super-block at so, 32 weights each, and the super-block's scales
    private interface IWeights16<T> where T : unmanaged
    {
        /// <summary>16-byte pieces of a super-block of 256 weights.</summary>
        static abstract int Pieces { get; }
        static abstract T Load(ArrayView<W16> w16, int so, int t);
        /// <summary>The output's share: these weights times the rounded inputs <paramref name="l"/> (sub-block 2t) and <paramref name="h"/>.</summary>
        static abstract float Share(T w, int t, Inputs16 l, Inputs16 h);
    }
    private struct Weights4 : IWeights16<Weights4>
    {
        public W16 Head, First, Second; public static int Pieces => 9;
        public static Weights4 Load(ArrayView<W16> w16, int so, int t) => new() { Head = w16.AsAligned16()[so], First = w16.AsAligned16()[so + 1 + 2 * t], Second = w16.AsAligned16()[so + 2 + 2 * t] };
        public static float Share(Weights4 w, int t, Inputs16 l, Inputs16 h) => Unit16(w, t, l, h);
    }
    // Q5_K: the fifth bits of sub-block j are bit j of 32 bytes that stand before the half bytes
    private struct Weights5 : IWeights16<Weights5>
    {
        public W16 Head, FifthA, FifthB, First, Second; public static int Pieces => 11;
        public static Weights5 Load(ArrayView<W16> w16, int so, int t) => new() { Head = w16.AsAligned16()[so], FifthA = w16.AsAligned16()[so + 1], FifthB = w16.AsAligned16()[so + 2], First = w16.AsAligned16()[so + 3 + 2 * t], Second = w16.AsAligned16()[so + 4 + 2 * t] };
        public static float Share(Weights5 w, int t, Inputs16 l, Inputs16 h)
        {
            W16 a = w.FifthA, b = w.FifthB, u = w.First, v = w.Second; int p = 4 - 2 * t, q = 3 - 2 * t;      // how far to the left the fifth bits go to stand above the half byte
            int low = Four(Five(u.a, a.a, p), l.A, l.B, 0); low = Four(Five(u.b, a.b, p), l.C, l.D, low); low = Four(Five(u.c, a.c, p), l.E, l.F, low); low = Four(Five(u.d, a.d, p), l.G, l.H, low);
            low = Four(Five(v.a, b.a, p), l.I, l.J, low); low = Four(Five(v.b, b.b, p), l.K, l.L, low); low = Four(Five(v.c, b.c, p), l.M, l.N, low); low = Four(Five(v.d, b.d, p), l.O, l.P, low);
            int high = Four(Five(u.a >> 4, a.a, q), h.A, h.B, 0); high = Four(Five(u.b >> 4, a.b, q), h.C, h.D, high); high = Four(Five(u.c >> 4, a.c, q), h.E, h.F, high); high = Four(Five(u.d >> 4, a.d, q), h.G, h.H, high);
            high = Four(Five(v.a >> 4, b.a, q), h.I, h.J, high); high = Four(Five(v.b >> 4, b.b, q), h.K, h.L, high); high = Four(Five(v.c >> 4, b.c, q), h.M, h.N, high); high = Four(Five(v.d >> 4, b.d, q), h.O, h.P, high);
            return Scaled(w.Head, t, low, high, l, h);
        }
        // turned, not shifted: a bit that is wanted never passes the word's end, whichever way it goes
        private static int Five(int halves, int fifths, int left) => (halves & 0x0F0F0F0F) | (Turned(fifths, left) & 0x10101010);
        private static int Turned(int v, int left) { CudaAsm.Emit("shf.l.wrap.b32 %0, %1, %2, %3;", out int r, v, v, left); return r; }
    }

    // The registers of a thread decide how many groups a core holds. MEASURED 2026-12-30 (RTX 2060, 2560 -> 9728, 160 threads a group): all 64 inputs read at once and an output's weights at a time: 135 registers, 3 groups, 63 us; the second 32 inputs
    // read when the first are rounded, and two outputs' weights at a time: 91 registers, 4 groups, 56 us. Without the branches the compiler asks for the weights of all outputs first: 219 registers, 77 us.
    private static void Round64(ArrayView<F4> x4, int at, out Inputs16 l, out Inputs16 h)
    {
        l = Round32(x4, at); h = Round32(x4, at + 8 + ((l.SumSecond + (1 << 20)) >> 21));      // always 0 (16 numbers of at most 32512), which the compiler cannot know
    }

    // the shares of the outputs n to n + 3 that exist; at: the unit's super-block within a row of `row` pieces of 16 bytes
    private static F4 Units16<TW>(ArrayView<W16> w16, int n, int N, int row, int at, int t, Inputs16 l, Inputs16 h) where TW : unmanaged, IWeights16<TW>
    {
        F4 r = default; int so = n * row + at;
        if (n + 1 < N) { var a = TW.Load(w16, so, t); var b = TW.Load(w16, so + row, t); r.A = TW.Share(a, t, l, h); r.B = TW.Share(b, t, l, h); } else if (n < N) r.A = TW.Share(TW.Load(w16, so, t), t, l, h);
        if (n + 3 < N) { var a = TW.Load(w16, so + 2 * row, t); var b = TW.Load(w16, so + 3 * row, t); r.C = TW.Share(a, t, l, h); r.D = TW.Share(b, t, l, h); } else if (n + 2 < N) r.C = TW.Share(TW.Load(w16, so + 2 * row, t), t, l, h);
        return r;
    }

    // one output's share, as Q4KTUnit
    private static float Unit16(Weights4 w, int t, Inputs16 l, Inputs16 h)
    {
        W16 u = w.First, v = w.Second; const int m = 0x0F0F0F0F;
        int low = Four(u.a & m, l.A, l.B, 0); low = Four(u.b & m, l.C, l.D, low); low = Four(u.c & m, l.E, l.F, low); low = Four(u.d & m, l.G, l.H, low);
        low = Four(v.a & m, l.I, l.J, low); low = Four(v.b & m, l.K, l.L, low); low = Four(v.c & m, l.M, l.N, low); low = Four(v.d & m, l.O, l.P, low);
        int high = Four((u.a >> 4) & m, h.A, h.B, 0); high = Four((u.b >> 4) & m, h.C, h.D, high); high = Four((u.c >> 4) & m, h.E, h.F, high); high = Four((u.d >> 4) & m, h.G, h.H, high);
        high = Four((v.a >> 4) & m, h.I, h.J, high); high = Four((v.b >> 4) & m, h.K, h.L, high); high = Four((v.c >> 4) & m, h.M, h.N, high); high = Four((v.d >> 4) & m, h.O, h.P, high);
        return Scaled(w.Head, t, low, high, l, h);
    }
    // the whole numbers of the sub-blocks 2t and 2t + 1 times their scales, less their smallest weights times the inputs' sums
    private static float Scaled(W16 head, int t, int low, int high, Inputs16 l, Inputs16 h)
    {
        float d = HalfBits(head.a & 0xFFFF), dmin = HalfBits((head.a >> 16) & 0xFFFF); int s0 = ScaleMinRegs(head.b, head.c, head.d, 2 * t), s1 = ScaleMinRegs(head.b, head.c, head.d, 2 * t + 1);
        return d * ((s0 & 0xFF) * (l.Step * low) + (s1 & 0xFF) * (h.Step * high)) - dmin * ((s0 >> 8) * l.Sum + (s1 >> 8) * h.Sum);
    }

    // GemvQ4_KVecShuffleImpl's layout: a warp computes TO outputs, a lane walks the t-units (two sub-blocks, 64 weights) of its place in the row
    private static void Row16Impl<TO, TR>(ArrayView<F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, int K, int N) where TO : struct, IOutputs where TR : struct, IRowFrom => Row16Body<TO, TR>(x4, w16, output, K, N, Grid.IdxX);
    private static void Row16Body<TO, TR>(ArrayView<F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int grid) where TO : struct, IOutputs where TR : struct, IRowFrom
    {
        int lane = Group.IdxX & 31, n0 = (grid * Q4KVecCols + (Group.IdxX >> 5)) * TO.Count, supers = K >> 8, row = supers * 9, units = supers * 4;
        if (n0 >= N) return;
        F4 p = default, q = default;
        for (int unit = lane; unit < units; unit += 32)
        {
            int t = unit & 3, at = (unit >> 2) * 9; TR.Unit(x4, unit, out var l, out var h);
            var r = Units16<Weights4>(w16, n0, N, row, at, t, l, h); p.A += r.A; p.B += r.B; p.C += r.C; p.D += r.D;
            if (TO.Count == 8) { r = Units16<Weights4>(w16, n0 + 4, N, row, at, t, l, h); q.A += r.A; q.B += r.B; q.C += r.C; q.D += r.D; }
        }
        for (int off = 16; off > 0; off >>= 1)
        {
            p.A += Warp.ShuffleXor(p.A, off); p.B += Warp.ShuffleXor(p.B, off); p.C += Warp.ShuffleXor(p.C, off); p.D += Warp.ShuffleXor(p.D, off);
            if (TO.Count == 8) { q.A += Warp.ShuffleXor(q.A, off); q.B += Warp.ShuffleXor(q.B, off); q.C += Warp.ShuffleXor(q.C, off); q.D += Warp.ShuffleXor(q.D, off); }
        }
        if (lane != 0) return;
        Store4(output, n0, N, p); if (TO.Count == 8) Store4(output, n0 + 4, N, q);
    }
    private static void Store4(ArrayView1D<float, Stride1D.Dense> output, int n, int N, F4 v)
    {
        if (n < N) output[n] = v.A; if (n + 1 < N) output[n + 1] = v.B; if (n + 2 < N) output[n + 2] = v.C; if (n + 3 < N) output[n + 3] = v.D;
    }
}
