using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The end of a block with a norm behind each part (Gemma 2 to 4, OLMo 2) as ONE launch: sum = (r + rmsnorm(x) * w) * scale, and with a second norm behind it
/// normed = rmsnorm(sum) * w2. Those are two to four launches otherwise, and a one-row launch costs more than its few thousand values.
/// </summary>
public partial class NormalizationKernels
{
    private Action<KernelConfig, V, V, V, V, int, float, float>? _normAdd, _normAddShuffle;
    private Action<KernelConfig, V, V, V, V, V, V, int, float, float, float>? _normAddNorm, _normAddNormShuffle;
    private Action<Index1D, V, V, V, V, int, float, float>? _normAddRow;
    private Action<Index1D, V, V, V, V, V, V, int, float, float, float>? _normAddNormRow;
    /// <summary>The kernels <see cref="NormAdd"/> last took ("tree", "shuffle", "row"; empty: none), for tests.</summary>
    public string LastNormAddKernel { get; private set; } = "";

    /// <summary>1 / sqrt(mean of the squares + epsilon) of a row from each thread's part of the sum: Warp.ShuffleXor in double, then one thread over the warps' sums (as <see cref="AddRMSNormFusedShuffleImpl"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float InverseByShuffle(double local, ArrayView<double> warpSums, ArrayView<float> inv, int C, float epsilon)
    {
        int tid = Group.IdxX, T = Group.DimX;
        for (int off = 16; off > 0; off >>= 1) local += Warp.ShuffleXor(local, off);
        if ((tid & 31) == 0) warpSums[tid >> 5] = local;
        Group.Barrier();
        if (tid == 0)
        {
            double sum = 0.0;
            for (int w = 0; w < (T >> 5); w++) sum += warpSums[w];
            inv[0] = 1f / MathF.Sqrt((float)(sum / C) + epsilon);
        }
        Group.Barrier();
        return inv[0];
    }

    /// <summary>As <see cref="InverseByShuffle"/> without shuffles: a tree in the group's memory down to 32 parts, which one thread adds (as <see cref="RMSNormFusedImpl"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float InverseByTree(double local, ArrayView<float> part, ArrayView<float> inv, int C, float epsilon)
    {
        int tid = Group.IdxX, T = Group.DimX;
        part[tid] = (float)local;
        Group.Barrier();
        for (int s = T >> 1; s >= 32; s >>= 1)
        {
            if (tid < s) part[tid] += part[tid + s];
            Group.Barrier();
        }
        if (tid == 0)
        {
            double sum = 0.0;
            for (int t = 0; t < Math.Min(T, 32); t++) sum += part[t];
            inv[0] = 1f / MathF.Sqrt((float)(sum / C) + epsilon);
        }
        Group.Barrier();
        return inv[0];
    }

    // A row is one group, and each of its threads has a value in 256: the loops below ask for the next four of them at once and then take them in their order. The same bits as one after another, but a quarter of the waits
    // for memory, which are most of a one-row launch (Gemma 4 E4B, RTX 4070: 219 norms a token, 15 to 16.5 us each, 3.5 of its 18 ms). NOT MEASURED yet.

    /// <summary>One thread's part of a row's sum of squares.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SquaresOf(V x, int offset, int C)
    {
        double local = 0.0; int T = Group.DimX, i = Group.IdxX;
        for (; i + 3 * T < C; i += 4 * T)
        {
            float a = x[offset + i], b = x[offset + i + T], c = x[offset + i + 2 * T], d = x[offset + i + 3 * T]; double v = (double)a; local = double.MultiplyAddEstimate(v, v, local);
            v = (double)b; local = double.MultiplyAddEstimate(v, v, local); v = (double)c; local = double.MultiplyAddEstimate(v, v, local); v = (double)d; local = double.MultiplyAddEstimate(v, v, local);
        }
        for (; i < C; i += T) { double v = (double)x[offset + i]; local = double.MultiplyAddEstimate(v, v, local); }
        return local;
    }

    /// <summary>One thread's part of to = x * inverse * w (without <paramref name="weighted"/>: x * inverse); <paramref name="own"/>: where the row's weights begin.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Scaled(V x, V w, V to, int offset, int own, int C, float inverse, bool weighted)
    {
        int T = Group.DimX, i = Group.IdxX;
        for (; i + 3 * T < C; i += 4 * T)
        {
            float a = x[offset + i], b = x[offset + i + T], c = x[offset + i + 2 * T], d = x[offset + i + 3 * T], wa = 1f, wb = 1f, wc = 1f, wd = 1f;
            if (weighted) { wa = w[own + i]; wb = w[own + i + T]; wc = w[own + i + 2 * T]; wd = w[own + i + 3 * T]; }
            to[offset + i] = a * inverse * wa; to[offset + i + T] = b * inverse * wb; to[offset + i + 2 * T] = c * inverse * wc; to[offset + i + 3 * T] = d * inverse * wd;
        }
        for (; i < C; i += T) to[offset + i] = x[offset + i] * inverse * (weighted ? w[own + i] : 1f);
    }

    /// <summary>One thread's part of sum = a + b; returns its part of the sum's squares.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Residual(V a, V b, V sum, int offset, int C)
    {
        double local = 0.0; int T = Group.DimX, i = Group.IdxX;
        for (; i + 3 * T < C; i += 4 * T)
        {
            float p = a[offset + i], q = a[offset + i + T], r = a[offset + i + 2 * T], s = a[offset + i + 3 * T]; p += b[offset + i]; q += b[offset + i + T]; r += b[offset + i + 2 * T]; s += b[offset + i + 3 * T];
            sum[offset + i] = p; sum[offset + i + T] = q; sum[offset + i + 2 * T] = r; sum[offset + i + 3 * T] = s; double v = (double)p; local = double.MultiplyAddEstimate(v, v, local);
            v = (double)q; local = double.MultiplyAddEstimate(v, v, local); v = (double)r; local = double.MultiplyAddEstimate(v, v, local); v = (double)s; local = double.MultiplyAddEstimate(v, v, local);
        }
        for (; i < C; i += T) { float p = a[offset + i] + b[offset + i]; sum[offset + i] = p; double v = (double)p; local = double.MultiplyAddEstimate(v, v, local); }
        return local;
    }

    /// <summary>One thread's part of sum = (r + x * inverse * w) * scale.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Added(V x, V w, V r, V sum, int offset, int C, float inverse, float scale)
    {
        int T = Group.DimX, i = Group.IdxX;
        for (; i + 3 * T < C; i += 4 * T)
        {
            float a = x[offset + i], b = x[offset + i + T], c = x[offset + i + 2 * T], d = x[offset + i + 3 * T], wa = w[i], wb = w[i + T], wc = w[i + 2 * T], wd = w[i + 3 * T];
            float ra = r[offset + i], rb = r[offset + i + T], rc = r[offset + i + 2 * T], rd = r[offset + i + 3 * T];
            sum[offset + i] = (ra + a * inverse * wa) * scale; sum[offset + i + T] = (rb + b * inverse * wb) * scale; sum[offset + i + 2 * T] = (rc + c * inverse * wc) * scale; sum[offset + i + 3 * T] = (rd + d * inverse * wd) * scale;
        }
        for (; i < C; i += T) sum[offset + i] = (r[offset + i] + x[offset + i] * inverse * w[i]) * scale;
    }

    /// <summary>One thread's part of sum = (r + x * inverse * w) * scale; returns its part of the sum's squares.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double AddNormed(V x, V w, V r, V sum, int offset, int C, float inverse, float scale)
    {
        double local = 0.0; int T = Group.DimX, i = Group.IdxX;
        for (; i + 3 * T < C; i += 4 * T)
        {
            float a = x[offset + i], b = x[offset + i + T], c = x[offset + i + 2 * T], d = x[offset + i + 3 * T], wa = w[i], wb = w[i + T], wc = w[i + 2 * T], wd = w[i + 3 * T];
            float ra = r[offset + i], rb = r[offset + i + T], rc = r[offset + i + 2 * T], rd = r[offset + i + 3 * T];
            a = (ra + a * inverse * wa) * scale; b = (rb + b * inverse * wb) * scale; c = (rc + c * inverse * wc) * scale; d = (rd + d * inverse * wd) * scale;
            sum[offset + i] = a; sum[offset + i + T] = b; sum[offset + i + 2 * T] = c; sum[offset + i + 3 * T] = d; double v = (double)a; local = double.MultiplyAddEstimate(v, v, local);
            v = (double)b; local = double.MultiplyAddEstimate(v, v, local); v = (double)c; local = double.MultiplyAddEstimate(v, v, local); v = (double)d; local = double.MultiplyAddEstimate(v, v, local);
        }
        for (; i < C; i += T)
        {
            float y = (r[offset + i] + x[offset + i] * inverse * w[i]) * scale;
            sum[offset + i] = y;
            double v = (double)y; local = double.MultiplyAddEstimate(v, v, local);
        }
        return local;
    }

    private Action<KernelConfig, V, V, V, int, float, int>? _rmsNormShuffle;

    /// <summary><see cref="RMSNormFusedImpl"/> with <see cref="InverseByShuffle"/>: two group barriers instead of five, no chain of 32 additions in one thread, and no part of the sum rounded to float.</summary>
    private static void RMSNormShuffleImpl(V input, V output, V weight, int C, float epsilon, int hasWeight)
    {
        int row = Grid.IdxX, offset = row * C, own = hasWeight > 1 ? row % hasWeight * C : 0;
        var warpSums = SharedMemory.Allocate<double>(MaxRmsGroup / 32); var inv = SharedMemory.Allocate<float>(1);
        float inverse = InverseByShuffle(SquaresOf(input, offset, C), warpSums, inv, C, epsilon);
        Scaled(input, weight, output, offset, own, C, inverse, hasWeight != 0);
    }

    private static void NormAddShuffleImpl(V x, V w, V r, V sum, int C, float epsilon, float scale)
    {
        int offset = Grid.IdxX * C;
        var warpSums = SharedMemory.Allocate<double>(MaxRmsGroup / 32); var inv = SharedMemory.Allocate<float>(1);
        float inverse = InverseByShuffle(SquaresOf(x, offset, C), warpSums, inv, C, epsilon);
        Added(x, w, r, sum, offset, C, inverse, scale);
    }

    private static void NormAddTreeImpl(V x, V w, V r, V sum, int C, float epsilon, float scale)
    {
        int offset = Grid.IdxX * C;
        var part = SharedMemory.Allocate<float>(MaxRmsGroup); var inv = SharedMemory.Allocate<float>(1);
        float inverse = InverseByTree(SquaresOf(x, offset, C), part, inv, C, epsilon);
        Added(x, w, r, sum, offset, C, inverse, scale);
    }

    private static void NormAddNormShuffleImpl(V x, V w, V r, V sum, V w2, V normed, int C, float epsilon, float epsilon2, float scale)
    {
        int offset = Grid.IdxX * C;
        var warpSums = SharedMemory.Allocate<double>(MaxRmsGroup / 32); var inv = SharedMemory.Allocate<float>(1);
        float inverse = InverseByShuffle(SquaresOf(x, offset, C), warpSums, inv, C, epsilon);
        double local = AddNormed(x, w, r, sum, offset, C, inverse, scale);
        float second = InverseByShuffle(local, warpSums, inv, C, epsilon2);
        Scaled(sum, w2, normed, offset, 0, C, second, true);
    }

    private static void NormAddNormTreeImpl(V x, V w, V r, V sum, V w2, V normed, int C, float epsilon, float epsilon2, float scale)
    {
        int offset = Grid.IdxX * C;
        var part = SharedMemory.Allocate<float>(MaxRmsGroup); var inv = SharedMemory.Allocate<float>(1);
        float inverse = InverseByTree(SquaresOf(x, offset, C), part, inv, C, epsilon);
        double local = AddNormed(x, w, r, sum, offset, C, inverse, scale);
        float second = InverseByTree(local, part, inv, C, epsilon2);
        Scaled(sum, w2, normed, offset, 0, C, second, true);
    }

    private static void NormAddRowImpl(Index1D row, V x, V w, V r, V sum, int C, float epsilon, float scale)
    {
        int o = row * C; double squares = 0.0;
        for (int i = 0; i < C; i++) { double v = x[o + i]; squares += v * v; }
        float inverse = 1f / MathF.Sqrt((float)(squares / C) + epsilon);
        for (int i = 0; i < C; i++) sum[o + i] = (r[o + i] + x[o + i] * inverse * w[i]) * scale;
    }

    private static void NormAddNormRowImpl(Index1D row, V x, V w, V r, V sum, V w2, V normed, int C, float epsilon, float epsilon2, float scale)
    {
        int o = row * C; double squares = 0.0;
        for (int i = 0; i < C; i++) { double v = x[o + i]; squares += v * v; }
        float inverse = 1f / MathF.Sqrt((float)(squares / C) + epsilon); squares = 0.0;
        for (int i = 0; i < C; i++) { float y = (r[o + i] + x[o + i] * inverse * w[i]) * scale; sum[o + i] = y; double v = y; squares += v * v; }
        inverse = 1f / MathF.Sqrt((float)(squares / C) + epsilon2);
        for (int i = 0; i < C; i++) normed[o + i] = sum[o + i] * inverse * w2[i];
    }

    /// <summary>
    /// sum = (r + rmsnorm(x) * w) * scale and, with <paramref name="w2"/> and <paramref name="normed"/>, normed = rmsnorm(sum) * w2, all of <paramref name="rows"/> rows of
    /// <paramref name="C"/> values. False where it has no kernel (WebGL, groups under 32 threads): the caller takes the single steps.
    /// </summary>
    public bool NormAdd(V x, V w, V r, V sum, V? w2, V? normed, int rows, int C, float epsilon, float epsilon2, float scale)
        => NormAdd(x, w, r, sum, w2, normed, rows, C, epsilon, epsilon2, scale, null);
    internal bool NormAdd(V x, V w, V r, V sum, V? w2, V? normed, int rows, int C, float epsilon, float epsilon2, float scale, FusedDequantMatMul.RoundedRow? also)
    {
        LastNormAddKernel = "";
        if (rows <= 0 || _accelerator.AcceleratorType == AcceleratorType.WebGL) return false;
        bool two = w2.HasValue && normed.HasValue;
        if (WasmGemm.Applies(_accelerator))
        {
            LastNormAddKernel = "row";
            if (two) (_normAddNormRow ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, V, int, float, float, float>(NormAddNormRowImpl))(rows, x, w, r, sum, w2!.Value, normed!.Value, C, epsilon, epsilon2, scale);
            else (_normAddRow ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, int, float, float>(NormAddRowImpl))(rows, x, w, r, sum, C, epsilon, scale);
            return true;
        }
        if (_rmsFusedGroup == 0) _rmsFusedGroup = (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Min(MaxRmsGroup, (int)_accelerator.MaxNumThreadsPerGroup) + 1) >> 1;
        int T = _rmsFusedGroup; if (T < 32) return false;
        if (TryWideNormAdd(x, w, r, sum, w2, normed, rows, C, epsilon, epsilon2, scale, also) || TryTreeNormAdd(x, w, r, sum, w2, normed, rows, C, epsilon, epsilon2, scale, also)) return true;
        bool shuffle = AddRmsShuffle && T % 32 == 0 && _accelerator.AcceleratorType == AcceleratorType.Cuda; LastNormAddKernel = shuffle ? "shuffle" : "tree";
        var config = new KernelConfig(new Index1D(rows), new Index1D(T));
        if (two)
        {
            var kernel = shuffle ? _normAddNormShuffle ??= _accelerator.LoadStreamKernel<V, V, V, V, V, V, int, float, float, float>(NormAddNormShuffleImpl)
                : _normAddNorm ??= _accelerator.LoadStreamKernel<V, V, V, V, V, V, int, float, float, float>(NormAddNormTreeImpl);
            kernel(config, x, w, r, sum, w2!.Value, normed!.Value, C, epsilon, epsilon2, scale);
        }
        else
        {
            var kernel = shuffle ? _normAddShuffle ??= _accelerator.LoadStreamKernel<V, V, V, V, int, float, float>(NormAddShuffleImpl)
                : _normAdd ??= _accelerator.LoadStreamKernel<V, V, V, V, int, float, float>(NormAddTreeImpl);
            kernel(config, x, w, r, sum, C, epsilon, scale);
        }
        return true;
    }
}
