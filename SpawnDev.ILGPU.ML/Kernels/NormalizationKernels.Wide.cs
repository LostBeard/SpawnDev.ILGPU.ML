using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The norms of a token on CUDA. The kernels before them give a row 256 threads, which come back to memory for every four of their values and once more for them behind the sum, and add the squares in fp64, of which these cards do one for 64 in fp32:
/// 3.3 us for 2,560 values, 5.4 with the residual and a second norm, an empty launch 0.6 (RTX 4070). Here a thread has four values that lie together: it reads all it needs at once and keeps it, and the squares are added as pairs of fp32 numbers
/// (a sum and what its rounding left out), about 48 bits, so the root is that of the fp64 sum.
/// </summary>
public partial class NormalizationKernels
{
    /// <summary>Env GGUF_WIDE_NORMS=0 is the A/B.</summary>
    public static bool WideNorms = Environment.GetEnvironmentVariable("GGUF_WIDE_NORMS") != "0";
    /// <summary>
    /// Up to how many rows they are taken; any number by default. MEASURED 2026-12-30 (RTX 4070, tools/llm-bench/prompt_norms_bench.cs, us a launch, the norm alone / with the residual and a second norm, before -> here): 256 rows of 2,560 12.2 -> 8.5 / 21.3 -> 9.5,
    /// 1,024 rows of 1,536 27.5 -> 10.2 / 51.8 -> 17.2, 1,024 of 256 16.8 -> 6.5 / 29.3 -> 7.1. Reading 256 tokens: Gemma 4 E4B 3,442 -> 3,577 tokens a second, E2B 6,247 -> 6,561 (the best of eight rounds each). Env GGUF_WIDE_NORM_ROWS.
    /// </summary>
    public static int WideNormMostRows = int.TryParse(Environment.GetEnvironmentVariable("GGUF_WIDE_NORM_ROWS"), out int wideRows) ? wideRows : int.MaxValue;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int, int>? _wideNorm;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int>? _wideAddNorm;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float>? _wideNormAdd;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float, float>? _wideNormAddNorm;

    private bool WideFits(int rows, int C, params V[] views)
        => WideNorms && AddRmsShuffle && _accelerator.AcceleratorType == AcceleratorType.Cuda && rows <= WideNormMostRows && C % 128 == 0 && C / 4 <= Math.Min(1024, _accelerator.MaxGroupSize.X) && views.All(v => (((IContiguousArrayView)v.BaseView).IndexInBytes & 15) == 0);
    private static ArrayView<F4> Fours(V v) => v.BaseView.SubView(0, v.Length & ~3L).Cast<F4>();

    // PTX leaves an operation alone only when it says how to round (ISA 9.7.3); without that a product and a sum may become one, and the differences below would not be what the sum left out
    private static float Plus(float a, float b) { CudaAsm.Emit("add.rn.f32 %0, %1, %2;", out float r, a, b); return r; }
    private static float Minus(float a, float b) { CudaAsm.Emit("sub.rn.f32 %0, %1, %2;", out float r, a, b); return r; }
    private static float Times(float a, float b) { CudaAsm.Emit("mul.rn.f32 %0, %1, %2;", out float r, a, b); return r; }
    private static float TimesMinus(float a, float b, float c) { CudaAsm.Emit("{ .reg .f32 n; neg.f32 n, %3; fma.rn.f32 %0, %1, %2, n; }", out float r, a, b, c); return r; }

    private struct Pair { public float Sum, Rest; }

    // both sums and what their rounding leaves out (Knuth's sum of two)
    private static Pair Add(Pair a, Pair b)
    {
        float s = Plus(a.Sum, b.Sum), t = Minus(s, a.Sum), rest = Plus(Minus(a.Sum, Minus(s, t)), Minus(b.Sum, t));
        return new Pair { Sum = s, Rest = Plus(rest, Plus(a.Rest, b.Rest)) };
    }
    private static Pair Square(float v) { float p = Times(v, v); return new Pair { Sum = p, Rest = TimesMinus(v, v, p) }; }
    private static Pair Squares(F4 v) => Add(Add(Square(v.A), Square(v.B)), Add(Square(v.C), Square(v.D)));

    // 1 / sqrt(mean of the squares + epsilon): the lanes of a warp, then every warp adds the warps' sums for itself, so one barrier is enough
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float InverseOfPairs(Pair own, ArrayView<float> sums, int C, float epsilon)
    {
        int tid = Group.IdxX, lane = tid & 31, warps = Group.DimX >> 5;
        for (int off = 16; off > 0; off >>= 1) own = Add(own, new Pair { Sum = Warp.ShuffleXor(own.Sum, off), Rest = Warp.ShuffleXor(own.Rest, off) });
        if (lane == 0) { sums[2 * (tid >> 5)] = own.Sum; sums[2 * (tid >> 5) + 1] = own.Rest; }
        Group.Barrier();
        own = lane < warps ? new Pair { Sum = sums[2 * lane], Rest = sums[2 * lane + 1] } : default;
        for (int off = 16; off > 0; off >>= 1) own = Add(own, new Pair { Sum = Warp.ShuffleXor(own.Sum, off), Rest = Warp.ShuffleXor(own.Rest, off) });
        return 1f / MathF.Sqrt(Plus(own.Sum, own.Rest) / C + epsilon);
    }
    private static F4 Normed(F4 v, F4 w, float by) => new() { A = v.A * by * w.A, B = v.B * by * w.B, C = v.C * by * w.C, D = v.D * by * w.D };
    private static F4 Both(F4 r, F4 v, float scale) => new() { A = (r.A + v.A) * scale, B = (r.B + v.B) * scale, C = (r.C + v.C) * scale, D = (r.D + v.D) * scale };
    // hasWeight as in RMSNormFusedImpl: 0 none, n = n rows of weights the rows take by turns
    private static F4 Weights(ArrayView<F4> w, int hasWeight, int row, int quads, int tid) => hasWeight == 0 ? new F4 { A = 1f, B = 1f, C = 1f, D = 1f } : w.AsAligned16()[(hasWeight > 1 ? row % hasWeight * quads : 0) + tid];

    // every: a row of x begins every so many values (C, or more where something else lies behind each row)
    private static void WideNormImpl(ArrayView<F4> x, ArrayView<F4> to, ArrayView<F4> weight, int C, float epsilon, int hasWeight, int every)
    {
        int tid = Group.IdxX, row = Grid.IdxX, at = row * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(64);
        var v = x.AsAligned16()[row * (every >> 2) + tid]; var w = Weights(weight, hasWeight, row, C >> 2, tid);
        to.AsAligned16()[at] = Normed(v, w, InverseOfPairs(Squares(v), sums, C, epsilon));
    }

    private static void WideAddNormImpl(ArrayView<F4> a, ArrayView<F4> b, ArrayView<F4> sum, ArrayView<F4> normed, ArrayView<F4> weight, int C, float epsilon, int hasWeight)
    {
        int tid = Group.IdxX, row = Grid.IdxX, at = row * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(64);
        var p = a.AsAligned16()[at]; var q = b.AsAligned16()[at]; var w = Weights(weight, hasWeight, row, C >> 2, tid); var v = Both(p, q, 1f);
        sum.AsAligned16()[at] = v; normed.AsAligned16()[at] = Normed(v, w, InverseOfPairs(Squares(v), sums, C, epsilon));
    }

    // the same, and the normed row rounded for the product behind it (FusedDequantMatMul.RowPairs.cs); one row
    private static void WideNormRoundImpl(ArrayView<F4> x, ArrayView<F4> to, ArrayView<F4> weight, ArrayView<int> rounded, int C, float epsilon, int hasWeight)
    {
        int tid = Group.IdxX; var sums = SharedMemory.Allocate<float>(64); var v = x.AsAligned16()[tid]; var w = Weights(weight, hasWeight, 0, C >> 2, tid);
        v = Normed(v, w, InverseOfPairs(Squares(v), sums, C, epsilon)); to.AsAligned16()[tid] = v; FusedDequantMatMul.RoundFour(v, rounded, tid);
    }
    private static void WideAddNormRoundImpl(ArrayView<F4> a, ArrayView<F4> b, ArrayView<F4> sum, ArrayView<F4> normed, ArrayView<F4> weight, ArrayView<int> rounded, int C, float epsilon, int hasWeight)
    {
        int tid = Group.IdxX; var sums = SharedMemory.Allocate<float>(64); var p = a.AsAligned16()[tid]; var q = b.AsAligned16()[tid]; var w = Weights(weight, hasWeight, 0, C >> 2, tid); var v = Both(p, q, 1f);
        sum.AsAligned16()[tid] = v; v = Normed(v, w, InverseOfPairs(Squares(v), sums, C, epsilon)); normed.AsAligned16()[tid] = v; FusedDequantMatMul.RoundFour(v, rounded, tid);
    }
    private static void WideNormAddNormRoundImpl(ArrayView<F4> x, ArrayView<F4> weight, ArrayView<F4> r, ArrayView<F4> sum, ArrayView<F4> weight2, ArrayView<F4> normed, ArrayView<int> rounded, int C, float epsilon, float epsilon2, float scale)
    {
        int tid = Group.IdxX; var sums = SharedMemory.Allocate<float>(64); var v = x.AsAligned16()[tid]; var w = weight.AsAligned16()[tid]; var before = r.AsAligned16()[tid]; var w2 = weight2.AsAligned16()[tid];
        v = Both(before, Normed(v, w, InverseOfPairs(Squares(v), sums, C, epsilon)), scale); sum.AsAligned16()[tid] = v; Group.Barrier();
        v = Normed(v, w2, InverseOfPairs(Squares(v), sums, C, epsilon2)); normed.AsAligned16()[tid] = v; FusedDequantMatMul.RoundFour(v, rounded, tid);
    }
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>? _wideNormRound;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>? _wideAddNormRound;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, float, float>? _wideNormAddNormRound;

    private static void WideNormAddImpl(ArrayView<F4> x, ArrayView<F4> weight, ArrayView<F4> r, ArrayView<F4> sum, int C, float epsilon, float scale)
    {
        int tid = Group.IdxX, at = Grid.IdxX * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(64);
        var v = x.AsAligned16()[at]; var w = weight.AsAligned16()[tid]; var before = r.AsAligned16()[at];
        sum.AsAligned16()[at] = Both(before, Normed(v, w, InverseOfPairs(Squares(v), sums, C, epsilon)), scale);
    }

    private static void WideNormAddNormImpl(ArrayView<F4> x, ArrayView<F4> weight, ArrayView<F4> r, ArrayView<F4> sum, ArrayView<F4> weight2, ArrayView<F4> normed, int C, float epsilon, float epsilon2, float scale)
    {
        int tid = Group.IdxX, at = Grid.IdxX * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(64);
        var v = x.AsAligned16()[at]; var w = weight.AsAligned16()[tid]; var before = r.AsAligned16()[at]; var w2 = weight2.AsAligned16()[tid];
        v = Both(before, Normed(v, w, InverseOfPairs(Squares(v), sums, C, epsilon)), scale); sum.AsAligned16()[at] = v; Group.Barrier();       // the warps' sums are written again: everybody has read them
        normed.AsAligned16()[at] = Normed(v, w2, InverseOfPairs(Squares(v), sums, C, epsilon2));
    }

    /// <summary>The weighted norm of the first <paramref name="C"/> of every 2 * C values; false, and nothing launched, where the wide norms do not run.</summary>
    internal bool TryNormFirstHalf(V pairs, V output, V weight, int rows, int C, float epsilon) => TryWideNorm(pairs, output, weight, rows, C, epsilon, 1, null, 2 * C) || TryTreeNorm(pairs, output, weight, rows, C, epsilon, 1, null, 2 * C);

    private bool TryWideNorm(V input, V output, V weight, int rows, int C, float epsilon, int hasWeight, FusedDequantMatMul.RoundedRow? also = null, int every = 0)
    {
        if (!WideFits(rows, C, input, output, weight)) return false;
        if (rows == 1 && also is { Pairs: true } to)
        {
            (_wideNormRound ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>(WideNormRoundImpl))(new KernelConfig(1, C / 4), Fours(input), Fours(output), Fours(weight), to.To, C, epsilon, hasWeight); to.Done(); return true;
        }
        (_wideNorm ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int, int>(WideNormImpl))(new KernelConfig(rows, C / 4), Fours(input), Fours(output), Fours(weight), C, epsilon, hasWeight, every == 0 ? C : every);
        return true;
    }
    private bool TryWideAddNorm(V a, V b, V sum, V normed, V weight, int rows, int C, float epsilon, int hasWeight, FusedDequantMatMul.RoundedRow? also = null)
    {
        if (!WideFits(rows, C, a, b, sum, normed, weight)) return false;
        if (rows == 1 && also is { Pairs: true } to)
        {
            (_wideAddNormRound ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>(WideAddNormRoundImpl))(
                new KernelConfig(1, C / 4), Fours(a), Fours(b), Fours(sum), Fours(normed), Fours(weight), to.To, C, epsilon, hasWeight); to.Done(); LastAddRmsKernel = "wide"; return true;
        }
        (_wideAddNorm ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int>(WideAddNormImpl))(new KernelConfig(rows, C / 4), Fours(a), Fours(b), Fours(sum), Fours(normed), Fours(weight), C, epsilon, hasWeight);
        LastAddRmsKernel = "wide"; return true;
    }
    private bool TryWideNormAdd(V x, V w, V r, V sum, V? w2, V? normed, int rows, int C, float epsilon, float epsilon2, float scale, FusedDequantMatMul.RoundedRow? also = null)
    {
        bool two = w2.HasValue && normed.HasValue; if (!WideFits(rows, C, x, w, r, sum) || two && !WideFits(rows, C, w2!.Value, normed!.Value)) return false; var config = new KernelConfig(rows, C / 4);
        if (two && rows == 1 && also is { Pairs: true } to)
        {
            (_wideNormAddNormRound ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, float, float>(WideNormAddNormRoundImpl))(
                config, Fours(x), Fours(w), Fours(r), Fours(sum), Fours(w2!.Value), Fours(normed!.Value), to.To, C, epsilon, epsilon2, scale); to.Done();
        }
        else if (two) (_wideNormAddNorm ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float, float>(WideNormAddNormImpl))(config, Fours(x), Fours(w), Fours(r), Fours(sum), Fours(w2!.Value), Fours(normed!.Value), C, epsilon, epsilon2, scale);
        else (_wideNormAdd ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float>(WideNormAddImpl))(config, Fours(x), Fours(w), Fours(r), Fours(sum), C, epsilon, scale);
        LastNormAddKernel = "wide"; return true;
    }
}
