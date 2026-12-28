using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Hyper-connection kernels (Qwen4, GGUF arch qwen4exp; llama.cpp build_hc_mix / build_hc_combine). The model
/// keeps <c>hc</c> parallel residual streams [rows, hc, n_embd] in place of layer norms. Before each sublayer the
/// streams are mixed down to one [rows, n_embd] input; after it the sublayer output is added back to every stream
/// with its own weight:
/// <code>
///   xn    = rmsnorm(res, per stream) * gamma                     NormScale
///   li    = (down_inject @ xn) / hc      (a MatMul node)          lo = li[:, :lr], inject = li[:, lr:]
///   gate  = up @ silu(lo)                (GateSplit, then a MatMul node)
///   mixed = mean over streams of xn * sigmoid(gate)              MixReduce
///   res  += block_out * 2*sigmoid(inject)   per stream           Combine   (GateSplit already made 2*sigmoid)
/// </code>
/// Spec and the numpy reference: Plans/qwen4exp-arch-spec-2026-12-21.md, tools/qwen4exp-ref/qwen4exp_ref.py.
/// Every kernel is stateless per row, so a 1-token decode step needs no cache.
/// </summary>
public sealed class HyperConnectionKernels : IDisposable
{
    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _expand;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, float>? _norm;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>? _normGroup;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, float>? _gate;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>? _silu;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int>? _mix;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _combine;

    public HyperConnectionKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>The wide residual starts as <paramref name="hc"/> copies of the embedding: x [rows, n] -> res [rows, hc, n].</summary>
    public void Expand(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> res, int rows, int n, int hc)
    {
        _expand ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int>(ExpandImpl);
        _expand(rows * hc * n, x, res, n, hc);
    }

    private static void ExpandImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> res, int n, int hc)
    {
        int row = i / (hc * n);
        res[i] = x[row * n + i % n];
    }

    /// <summary>Grouped RMSNorm: each stream of each row is normalised over its own <paramref name="n"/> values, then
    /// scaled by its gamma. x, xn: [rows, hc, n]; gamma: [hc, n] (the GGUF stores it flat [hc*n], (1 + w) folded in).</summary>
    public void NormScale(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> gamma,
        ArrayView1D<float, Stride1D.Dense> xn, int rows, int n, int hc, float eps)
    {
        if (UseGroups(_accelerator))
        {
            _normGroup ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>(NormGroupImpl);
            _normGroup(new KernelConfig(rows * hc, NormGroup), x, gamma, xn, n, hc, eps);
            return;
        }
        if (_accelerator.AcceleratorType == AcceleratorType.WebGL)      // a thread stores one value there: the factor of each stream first, then every value on its own
        {
            int streams = rows * hc;
            if (_factorsOf == null || _factorsOf.Length < streams) { _factorsOf?.Dispose(); _factorsOf = _accelerator.Allocate1D<float>(streams); }
            _factor ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, float>(FactorImpl);
            _factor(streams, x, _factorsOf.View, n, eps);
            _scale ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(ScaleImpl);
            _scale(streams * n, x, gamma, _factorsOf.View, xn, n, hc);
            return;
        }
        _norm ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>(NormImpl);
        _norm(rows * hc, x, gamma, xn, n, hc, eps);   // one thread per (row, stream)
    }

    // GPU backends: a group of 256 threads per (row, stream). With one thread each, a decode step (one row) ran 4 threads over 2,048 values: 0.55 ms on an
    // RTX 2060, 81 times a token in Qwen4-35B, the largest device cost of a step (measured 2026-12-21).
    private const int NormGroup = 256;
    internal static bool UseGroups(Accelerator a) => a.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU && a.MaxGroupSize.X >= NormGroup;

    private static void NormGroupImpl(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> gamma,
        ArrayView1D<float, Stride1D.Dense> xn, int n, int hc, float eps)
    {
        int g = Grid.IdxX, tid = Group.IdxX;
        int b = g * n, gb = (g % hc) * n;
        float s2 = 0f;
        for (int d = tid; d < n; d += NormGroup) { float v = x[b + d]; s2 = float.MultiplyAddEstimate(v, v, s2); }
        float inv = 1f / MathF.Sqrt(GroupSum(s2, tid) / n + eps);
        for (int d = tid; d < n; d += NormGroup) xn[b + d] = x[b + d] * inv * gamma[gb + d];
    }

    /// <summary>The sum of <paramref name="part"/> over the <see cref="NormGroup"/> threads of the group, on every thread.</summary>
    internal static float GroupSum(float part, int tid)
    {
        var sh = SharedMemory.Allocate<float>(NormGroup);
        sh[tid] = part;
        Group.Barrier();
        for (int stride = NormGroup / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        return sh[0];
    }

    private static void NormImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> gamma,
        ArrayView1D<float, Stride1D.Dense> xn, int n, int hc, float eps)
    {
        int b = idx * n;
        int g = (idx % hc) * n;
        float s2 = 0f;
        for (int d = 0; d < n; d++) { float v = x[b + d]; s2 = float.MultiplyAddEstimate(v, v, s2); }
        float inv = 1f / MathF.Sqrt(s2 / n + eps);
        for (int d = 0; d < n; d++) xn[b + d] = x[b + d] * inv * gamma[g + d];
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, float>? _factor;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _scale;
    private MemoryBuffer1D<float, Stride1D.Dense>? _factorsOf;      // written anew by every call

    private static void FactorImpl(Index1D stream, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> factors, int n, float eps)
    {
        int b = stream * n; float s2 = 0f;
        for (int d = 0; d < n; d++) { float v = x[b + d]; s2 = float.MultiplyAddEstimate(v, v, s2); }
        factors[stream] = 1f / MathF.Sqrt(s2 / n + eps);
    }

    private static void ScaleImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> gamma, ArrayView1D<float, Stride1D.Dense> factors, ArrayView1D<float, Stride1D.Dense> xn, int n, int hc)
        => xn[i] = x[i] * factors[i / n] * gamma[i / n % hc * n + i % n];

    /// <summary>Frees the working memory of <see cref="NormScale"/>.</summary>
    public void Dispose() { _factorsOf?.Dispose(); _factorsOf = null; }

    /// <summary>Split the down projection li [rows, lr + nInject] (already a MatMul output) and apply both gates:
    /// lo[rows, lr] = silu(li[:, :lr] * scale); w[rows, nInject] = 2 * sigmoid(li[:, lr:] * scale). scale = 1/hc.
    /// 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add.</summary>
    public void GateSplit(ArrayView1D<float, Stride1D.Dense> li, ArrayView1D<float, Stride1D.Dense> lo,
        ArrayView1D<float, Stride1D.Dense> w, int rows, int lr, int nInject, float scale)
    {
        _gate ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>(GateImpl);
        _gate(rows * (lr + nInject), li, lo, w, lr, nInject, scale);
    }

    private static void GateImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> li, ArrayView1D<float, Stride1D.Dense> lo,
        ArrayView1D<float, Stride1D.Dense> w, int lr, int nInject, float scale)
    {
        int width = lr + nInject;
        int row = i / width, c = i % width;
        float v = li[i] * scale;
        float sig = 1f / (1f + MathF.Exp(-v));
        if (c < lr) lo[row * lr + c] = v * sig;
        else w[row * nInject + (c - lr)] = 2f * sig;
    }

    /// <summary>The head mixer has no inject rows: lo = silu(li * scale), same shape.</summary>
    public void ScaledSilu(ArrayView1D<float, Stride1D.Dense> li, ArrayView1D<float, Stride1D.Dense> lo, int count, float scale)
    {
        _silu ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, float>(SiluImpl);
        _silu(count, li, lo, scale);
    }

    private static void SiluImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> li, ArrayView1D<float, Stride1D.Dense> lo, float scale)
    {
        float v = li[i] * scale;
        lo[i] = v / (1f + MathF.Exp(-v));
    }

    /// <summary>mixed[rows, n] = mean over the hc streams of xn * sigmoid(gate). xn, gate: [rows, hc, n].</summary>
    public void MixReduce(ArrayView1D<float, Stride1D.Dense> xn, ArrayView1D<float, Stride1D.Dense> gate,
        ArrayView1D<float, Stride1D.Dense> mixed, int rows, int n, int hc)
    {
        _mix ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(MixImpl);
        _mix(rows * n, xn, gate, mixed, n, hc);
    }

    private static void MixImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> xn, ArrayView1D<float, Stride1D.Dense> gate,
        ArrayView1D<float, Stride1D.Dense> mixed, int n, int hc)
    {
        int row = i / n, d = i % n;
        int b = row * hc * n + d;
        float acc = 0f;
        for (int s = 0; s < hc; s++)
        {
            int j = b + s * n;
            acc += xn[j] / (1f + MathF.Exp(-gate[j]));
        }
        mixed[i] = acc / hc;
    }

    /// <summary>outRes[rows, hc, n] = res + blockOut[rows, n] (broadcast over the streams) * w[rows, hc].
    /// outRes must be a different buffer from res (WebGPU forbids binding one buffer twice).</summary>
    public void Combine(ArrayView1D<float, Stride1D.Dense> res, ArrayView1D<float, Stride1D.Dense> blockOut,
        ArrayView1D<float, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> outRes, int rows, int n, int hc)
    {
        _combine ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(CombineImpl);
        _combine(rows * hc * n, res, blockOut, w, outRes, n, hc);
    }

    private static void CombineImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> res, ArrayView1D<float, Stride1D.Dense> blockOut,
        ArrayView1D<float, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> outRes, int n, int hc)
    {
        int rs = i / n;            // row * hc + stream
        int row = rs / hc;
        outRes[i] = float.MultiplyAddEstimate(blockOut[row * n + i % n], w[rs], res[i]);
    }
}
