using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using IRoundRow = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.IRoundRow;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The norms of a row in the browser, laid out as those on CUDA (NormalizationKernels.Wide.cs): a thread has four values that lie together, reads all it needs at once and keeps it. The kernels before them give a row 256 threads that come back to
/// memory for every four of their values, add the squares in fp64, which a browser has to put together from fp32, and let one thread add the last 32 sums one after the other. The squares are added here in fp32, eight at a time over the group's
/// memory: a value goes through four or five additions that round, instead of one for every value before it, so the root is off by no more than its own rounding.
/// MEASURED in Chrome in recorded steps (RTX 4070, 2026-12-30), before / here: norm, residual and a second norm of 1,536 values 7.6 / 3.7 us, of 2,560 10.3 / 4.2; residual and norm of 2,560 6.2 / 3.6. Gemma 4 E2B 144.5 -> 153.6 tokens a second.
/// </summary>
public partial class NormalizationKernels
{
    /// <summary>null (the default): on WebGPU; true: on every backend with groups that are large enough (tests); false: never. Env GGUF_WIDE_TREE_NORMS = 1 / 0.</summary>
    public static bool? WideTreeNorms = Environment.GetEnvironmentVariable("GGUF_WIDE_TREE_NORMS") switch { "1" => true, "0" => false, _ => null };
    private const int MaxWideTree = 1024;      // threads a group, a thread for four values
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int, int>? _treeNorm;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int>? _treeAddNorm;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float>? _treeNormAdd;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float, float>? _treeNormAddNorm;

    private bool TreeFits(int C, params V[] views)
        => (WideTreeNorms ?? _accelerator.AcceleratorType == AcceleratorType.WebGPU) && _accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda
            && C % 128 == 0 && C / 4 <= Math.Min(MaxWideTree, _accelerator.MaxGroupSize.X) && views.All(v => (((IContiguousArrayView)v.BaseView).IndexInBytes & 15) == 0);

    // 1 / sqrt(mean of the squares + epsilon): the threads' sums, those of eight threads, of 64, and the up to 16 that are left every thread adds for itself. The levels lie behind one another, so that nobody writes where another one reads.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float InverseByEights(F4 v, ArrayView<float> sums, int C, float epsilon)
    {
        int tid = Group.IdxX, eights = (Group.DimX + 7) >> 3, last = (eights + 7) >> 3;
        sums[tid] = (v.A * v.A + v.B * v.B) + (v.C * v.C + v.D * v.D); Group.Barrier();
        if (tid < eights) sums[MaxWideTree + tid] = EightFrom(sums, tid * 8);      // C is a multiple of 128: the threads come in full eights
        Group.Barrier();
        if (tid < last) sums[MaxWideTree + 128 + tid] = (tid * 8 + 7 < eights ? EightFrom(sums, MaxWideTree + tid * 8) : RestFrom(sums, MaxWideTree + tid * 8, eights - tid * 8));
        Group.Barrier();
        float all = 0f; for (int i = 0; i < last; i++) all += sums[MaxWideTree + 128 + i];
        return 1f / MathF.Sqrt(all / C + epsilon);
    }
    private static float EightFrom(ArrayView<float> s, int at) => ((s[at] + s[at + 1]) + (s[at + 2] + s[at + 3])) + ((s[at + 4] + s[at + 5]) + (s[at + 6] + s[at + 7]));
    private static float RestFrom(ArrayView<float> s, int at, int count) { float sum = 0f; for (int i = 0; i < count; i++) sum += s[at + i]; return sum; }

    private static void TreeNormImpl(ArrayView<F4> x, ArrayView<F4> to, ArrayView<F4> weight, int C, float epsilon, int hasWeight, int every)
    {
        int tid = Group.IdxX, row = Grid.IdxX, at = row * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(MaxWideTree + 128 + 16);
        var v = x.AsAligned16()[row * (every >> 2) + tid]; var w = Weights(weight, hasWeight, row, C >> 2, tid);
        to.AsAligned16()[at] = Normed(v, w, InverseByEights(v, sums, C, epsilon));
    }

    private static void TreeAddNormImpl(ArrayView<F4> a, ArrayView<F4> b, ArrayView<F4> sum, ArrayView<F4> normed, ArrayView<F4> weight, int C, float epsilon, int hasWeight)
    {
        int tid = Group.IdxX, row = Grid.IdxX, at = row * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(MaxWideTree + 128 + 16);
        var p = a.AsAligned16()[at]; var q = b.AsAligned16()[at]; var w = Weights(weight, hasWeight, row, C >> 2, tid); var v = Both(p, q, 1f);
        sum.AsAligned16()[at] = v; normed.AsAligned16()[at] = Normed(v, w, InverseByEights(v, sums, C, epsilon));
    }

    private static void TreeNormAddImpl(ArrayView<F4> x, ArrayView<F4> weight, ArrayView<F4> r, ArrayView<F4> sum, int C, float epsilon, float scale)
    {
        int tid = Group.IdxX, at = Grid.IdxX * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(MaxWideTree + 128 + 16);
        var v = x.AsAligned16()[at]; var w = weight.AsAligned16()[tid]; var before = r.AsAligned16()[at];
        sum.AsAligned16()[at] = Both(before, Normed(v, w, InverseByEights(v, sums, C, epsilon)), scale);
    }

    private static void TreeNormAddNormImpl(ArrayView<F4> x, ArrayView<F4> weight, ArrayView<F4> r, ArrayView<F4> sum, ArrayView<F4> weight2, ArrayView<F4> normed, int C, float epsilon, float epsilon2, float scale)
    {
        int tid = Group.IdxX, at = Grid.IdxX * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(MaxWideTree + 128 + 16);
        var v = x.AsAligned16()[at]; var w = weight.AsAligned16()[tid]; var before = r.AsAligned16()[at]; var w2 = weight2.AsAligned16()[tid];
        v = Both(before, Normed(v, w, InverseByEights(v, sums, C, epsilon)), scale); sum.AsAligned16()[at] = v; Group.Barrier();       // the last sums may still be read: the first ones lie elsewhere, but not the others
        normed.AsAligned16()[at] = Normed(v, w2, InverseByEights(v, sums, C, epsilon2));
    }

    // The norms that also round what they made for the packed products behind them (FusedDequantMatMul.RoundedRows.cs). Four floats of the group's memory a thread.
    private const int RoundSpace = MaxWideTree * 4;
    private static void TreeNormRoundImpl<TR>(ArrayView<F4> x, ArrayView<F4> to, ArrayView<F4> weight, ArrayView<int> rounded, int C, float epsilon, int hasWeight) where TR : unmanaged, IRoundRow
    {
        int tid = Group.IdxX, row = Grid.IdxX, at = row * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(RoundSpace);
        var v = x.AsAligned16()[at]; var w = Weights(weight, hasWeight, row, C >> 2, tid);
        v = Normed(v, w, InverseByEights(v, sums, C, epsilon)); to.AsAligned16()[at] = v; FusedDequantMatMul.RoundRow<TR>(v, sums, rounded, row, C);
    }
    private static void TreeAddNormRoundImpl<TR>(ArrayView<F4> a, ArrayView<F4> b, ArrayView<F4> sum, ArrayView<F4> normed, ArrayView<F4> weight, ArrayView<int> rounded, int C, float epsilon, int hasWeight) where TR : unmanaged, IRoundRow
    {
        int tid = Group.IdxX, row = Grid.IdxX, at = row * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(RoundSpace);
        var p = a.AsAligned16()[at]; var q = b.AsAligned16()[at]; var w = Weights(weight, hasWeight, row, C >> 2, tid); var v = Both(p, q, 1f);
        sum.AsAligned16()[at] = v; v = Normed(v, w, InverseByEights(v, sums, C, epsilon)); normed.AsAligned16()[at] = v; FusedDequantMatMul.RoundRow<TR>(v, sums, rounded, row, C);
    }
    private static void TreeNormAddNormRoundImpl<TR>(ArrayView<F4> x, ArrayView<F4> weight, ArrayView<F4> r, ArrayView<F4> sum, ArrayView<F4> weight2, ArrayView<F4> normed, ArrayView<int> rounded, int C, float epsilon, float epsilon2, float scale) where TR : unmanaged, IRoundRow
    {
        int tid = Group.IdxX, row = Grid.IdxX, at = row * (C >> 2) + tid; var sums = SharedMemory.Allocate<float>(RoundSpace);
        var v = x.AsAligned16()[at]; var w = weight.AsAligned16()[tid]; var before = r.AsAligned16()[at]; var w2 = weight2.AsAligned16()[tid];
        v = Both(before, Normed(v, w, InverseByEights(v, sums, C, epsilon)), scale); sum.AsAligned16()[at] = v; Group.Barrier();
        v = Normed(v, w2, InverseByEights(v, sums, C, epsilon2)); normed.AsAligned16()[at] = v; FusedDequantMatMul.RoundRow<TR>(v, sums, rounded, row, C);
    }
    private readonly Dictionary<bool, Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>> _treeNormRound = new();
    private readonly Dictionary<bool, Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>> _treeAddNormRound = new();
    private readonly Dictionary<bool, Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, float, float>> _treeNormAddNormRound = new();
    private bool RoundsHere(FusedDequantMatMul.RoundedRow? also) => also is { Pairs: false } && _accelerator.MaxSharedMemoryPerGroup >= RoundSpace * sizeof(float);

    private bool TryTreeNorm(V input, V output, V weight, int rows, int C, float epsilon, int hasWeight, FusedDequantMatMul.RoundedRow? also = null, int every = 0)
    {
        if (!TreeFits(C, input, output) || hasWeight != 0 && !TreeFits(C, weight)) return false;
        if (RoundsHere(also))
        {
            bool eight = also!.Value.Eight; if (!_treeNormRound.TryGetValue(eight, out var kernel)) _treeNormRound[eight] = kernel = eight ? Load<FusedDequantMatMul.RoundTo8>() : Load<FusedDequantMatMul.RoundTo16>();
            kernel(new KernelConfig(rows, C / 4), Fours(input), Fours(output), hasWeight == 0 ? Unweighted() : Fours(weight), also.Value.To, C, epsilon, hasWeight); also.Value.Done(); return true;
            Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int> Load<TR>() where TR : unmanaged, IRoundRow => _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>(TreeNormRoundImpl<TR>);
        }
        (_treeNorm ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int, int>(TreeNormImpl))(new KernelConfig(rows, C / 4), Fours(input), Fours(output), hasWeight == 0 ? Unweighted() : Fours(weight), C, epsilon, hasWeight, every == 0 ? C : every);
        return true;
    }
    private bool TryTreeAddNorm(V a, V b, V sum, V normed, V weight, int rows, int C, float epsilon, int hasWeight, FusedDequantMatMul.RoundedRow? also = null)
    {
        if (!TreeFits(C, a, b, sum, normed) || hasWeight != 0 && !TreeFits(C, weight)) return false;
        if (RoundsHere(also))
        {
            bool eight = also!.Value.Eight; if (!_treeAddNormRound.TryGetValue(eight, out var kernel)) _treeAddNormRound[eight] = kernel = eight ? Load<FusedDequantMatMul.RoundTo8>() : Load<FusedDequantMatMul.RoundTo16>();
            kernel(new KernelConfig(rows, C / 4), Fours(a), Fours(b), Fours(sum), Fours(normed), hasWeight == 0 ? Unweighted() : Fours(weight), also.Value.To, C, epsilon, hasWeight); also.Value.Done(); LastAddRmsKernel = "wide-tree"; return true;
            Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int> Load<TR>() where TR : unmanaged, IRoundRow
                => _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, int>(TreeAddNormRoundImpl<TR>);
        }
        (_treeAddNorm ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, int>(TreeAddNormImpl))(new KernelConfig(rows, C / 4), Fours(a), Fours(b), Fours(sum), Fours(normed), hasWeight == 0 ? Unweighted() : Fours(weight), C, epsilon, hasWeight);
        LastAddRmsKernel = "wide-tree"; return true;
    }
    private bool TryTreeNormAdd(V x, V w, V r, V sum, V? w2, V? normed, int rows, int C, float epsilon, float epsilon2, float scale, FusedDequantMatMul.RoundedRow? also = null)
    {
        bool two = w2.HasValue && normed.HasValue; if (!TreeFits(C, x, w, r, sum) || two && !TreeFits(C, w2!.Value, normed!.Value)) return false; var config = new KernelConfig(rows, C / 4);
        if (two && RoundsHere(also))
        {
            bool eight = also!.Value.Eight; if (!_treeNormAddNormRound.TryGetValue(eight, out var kernel)) _treeNormAddNormRound[eight] = kernel = eight ? Load<FusedDequantMatMul.RoundTo8>() : Load<FusedDequantMatMul.RoundTo16>();
            kernel(config, Fours(x), Fours(w), Fours(r), Fours(sum), Fours(w2!.Value), Fours(normed!.Value), also.Value.To, C, epsilon, epsilon2, scale); also.Value.Done(); LastNormAddKernel = "wide-tree"; return true;
            Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, float, float> Load<TR>() where TR : unmanaged, IRoundRow
                => _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int, float, float, float>(TreeNormAddNormRoundImpl<TR>);
        }
        if (two) (_treeNormAddNorm ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float, float>(TreeNormAddNormImpl))(config, Fours(x), Fours(w), Fours(r), Fours(sum), Fours(w2!.Value), Fours(normed!.Value), C, epsilon, epsilon2, scale);
        else (_treeNormAdd ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, float, float>(TreeNormAddImpl))(config, Fours(x), Fours(w), Fours(r), Fours(sum), C, epsilon, scale);
        LastNormAddKernel = "wide-tree"; return true;
    }
    // what a norm without weights binds in their place
    private MemoryBuffer1D<float, Stride1D.Dense>? _unweighted;
    private ArrayView<F4> Unweighted() => Fours((_unweighted ??= _accelerator.Allocate1D(new[] { 1f, 1f, 1f, 1f })).View);
}
