using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Pipelines;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// The per-head RMS norm in place (qwen3's q / k norms in <see cref="GgufBatchDecoder"/>): for each of <c>heads</c> heads per row, x * w / sqrt(mean(x^2) + eps)
/// over the head's D values. A group per head (shared-memory reduction) where the accelerator has group reductions; two flat passes where it does not (WebGL:
/// <see cref="Kernels.GroupReduce"/>) - an inverse RMS per head, then every value of the rows at its own index (one store per thread). Same math either way.
/// </summary>
internal sealed class HeadRmsNorm : IDisposable
{
    private const int MaxD = 256;   // GgufBatchDecoder.AttChunk: the group form's reduction buffer
    private readonly Accelerator _acc;
    private readonly int _d;
    private readonly float _eps;
    private readonly bool _flat;
    private readonly Action<KernelConfig, FV, FV, int, int, int, float>? _norm;
    private readonly Action<KernelConfig, FV, FV, FV, int, int, int, float>? _normQk;
    private readonly Action<Index1D, FV, FV, int, int, int, int, float>? _inv;
    private readonly Action<Index1D, FV, FV, FV, FV, int, int, int, int, int>? _scale;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _invBufs = new();   // the old ones stay alive: a queued dispatch may read them
    private long _invCap;

    /// <summary><paramref name="headDim"/> values per head (a power of two, at most 256, for the group form).</summary>
    public HeadRmsNorm(Accelerator accelerator, int headDim, float eps)
    {
        _acc = accelerator; _d = headDim; _eps = eps;
        _flat = !Kernels.GroupReduce.Supported(accelerator, headDim);
        if (_flat)
        {
            _inv = accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, float>(InvImpl);
            _scale = accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int, int, int, int, int>(ScaleImpl);
        }
        else
        {
            if (headDim > MaxD || (headDim & (headDim - 1)) != 0) throw new NotSupportedException($"head width {headDim}: the group form needs a power of two up to {MaxD}");
            _norm = accelerator.LoadStreamKernel<FV, FV, int, int, int, float>(NormImpl);
            _normQk = accelerator.LoadStreamKernel<FV, FV, FV, int, int, int, float>(NormQkImpl);
        }
    }

    /// <summary>True when this accelerator takes the flat (WebGL) form.</summary>
    public bool Flat => _flat;

    /// <summary>
    /// Norm <paramref name="heads"/> heads in each of <paramref name="rows"/> rows of <paramref name="buf"/> (<paramref name="stride"/> apart, the heads from column
    /// <paramref name="off"/>); heads at or past <paramref name="qHeads"/> use <paramref name="wk"/>, the rest <paramref name="wq"/> (pass <paramref name="qHeads"/> =
    /// <paramref name="heads"/> for one weight; the joined q|k form needs <paramref name="off"/> = 0). Returns true when it allocated a bigger scratch (a caller that
    /// captures dispatch plans must capture again).
    /// </summary>
    public bool Run(FV buf, FV wq, FV wk, int rows, int stride, int off, int heads, int qHeads)
    {
        if (!_flat)
        {
            if (qHeads < heads)
            {
                if (off != 0) throw new ArgumentException("the joined q|k form starts at column 0");
                _normQk!(new KernelConfig(rows * heads, _d), buf, wq, wk, stride, qHeads, heads, _eps);
            }
            else _norm!(new KernelConfig(rows * heads, _d), buf, wq, stride, off, heads, _eps);
            return false;
        }
        long groups = (long)rows * heads;
        bool grew = false;
        if (_invBufs.Count == 0 || _invCap < groups)
        {
            _invCap = Math.Max(groups, _invCap * 2);
            _invBufs.Add(_acc.Allocate1D<float>(_invCap));
            grew = true;
        }
        var inv = _invBufs[^1].View;
        _inv!((int)groups, buf, inv, stride, off, heads, _d, _eps);
        _scale!((int)((long)rows * stride), buf, inv, wq, wk, stride, off, heads, qHeads, _d);
        return grew;
    }

    // group g = (row, head), a thread per value; rows are stride apart, the heads start at off
    private static void NormImpl(FV buf, FV w, int stride, int off, int heads, float eps)
    {
        int g = Grid.IdxX, t = Group.IdxX, D = Group.DimX;
        long b = (long)(g / heads) * stride + off + (long)(g % heads) * D;
        var red = SharedMemory.Allocate<float>(MaxD);
        float x = buf[b + t];
        red[t] = x * x;
        Group.Barrier();
        for (int s2 = D / 2; s2 > 0; s2 >>= 1)
        {
            if (t < s2) red[t] += red[t + s2];
            Group.Barrier();
        }
        buf[b + t] = x * (1f / MathF.Sqrt(red[0] / D + eps)) * w[t];
    }

    // NormImpl for the joined q|k rows in ONE launch: group g = (row, head) over the row's qHeads q heads then its k heads, from the row's start
    private static void NormQkImpl(FV buf, FV wq, FV wk, int stride, int qHeads, int heads, float eps)
    {
        int g = Grid.IdxX, t = Group.IdxX, D = Group.DimX, hh = g % heads;
        long b = (long)(g / heads) * stride + (long)hh * D;
        var red = SharedMemory.Allocate<float>(MaxD);
        float x = buf[b + t];
        red[t] = x * x;
        Group.Barrier();
        for (int s2 = D / 2; s2 > 0; s2 >>= 1)
        {
            if (t < s2) red[t] += red[t + s2];
            Group.Barrier();
        }
        float wt = hh < qHeads ? wq[t] : wk[t];
        buf[b + t] = x * (1f / MathF.Sqrt(red[0] / D + eps)) * wt;
    }

    // flat pass 1: inv[g] = 1 / sqrt(mean(x^2) + eps) per group g = (row, head), one thread each, at its own index
    private static void InvImpl(Index1D g, FV buf, FV inv, int stride, int off, int heads, int D, float eps)
    {
        int gi = g;
        long b = (long)(gi / heads) * stride + off + (long)(gi % heads) * D;
        float ss = 0f;
        for (int d = 0; d < D; d++) { float x = buf[b + d]; ss += x * x; }
        inv[gi] = 1f / MathF.Sqrt(ss / D + eps);
    }

    // flat pass 2: every value of the rows, one thread each at its own index: inside a normed head scaled by its inv and weight, otherwise copied through
    private static void ScaleImpl(Index1D i, FV buf, FV inv, FV wq, FV wk, int stride, int off, int heads, int qHeads, int D)
    {
        long ii = (int)i;
        int r = (int)(ii / stride), col = (int)(ii % stride) - off;
        float x = buf[ii];
        if (col >= 0 && col < heads * D)
        {
            int h = col / D, d = col - h * D;
            x = x * inv[(long)r * heads + h] * (h < qHeads ? wq[d] : wk[d]);
        }
        buf[ii] = x;
    }

    /// <summary>Free the scratch buffers.</summary>
    public void Dispose() { foreach (var b in _invBufs) b.Dispose(); _invBufs.Clear(); }
}
