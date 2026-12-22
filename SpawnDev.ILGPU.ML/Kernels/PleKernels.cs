using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Device side of Qwen4's PLE block (per-layer n-gram hash embedding; llama.cpp build_ple, spec in
/// Plans/qwen4exp-arch-spec-2026-12-21.md). The rows of the hash table are gathered on the host
/// (<see cref="GGUF.PleEmbedSource"/>); these kernels gate the projected value per residual stream and run the
/// dilated causal depthwise conv:
/// <code>
///   s     = sum(key * query, over n) / sqrt(n)               per (row, stream); key, query grouped-RMS-normed
///   gate  = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
///   gated = value[row, :] * gate                              [rows, hc, n]
///   out   = res + gated + silu(conv(norm(gated)))             conv: out[t, c] = sum_k w[c, k] * x[t - (K-1-k)*dil, c]
/// </code>
/// </summary>
public sealed class PleKernels
{
    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _gate;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _conv;

    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _gateGroup;

    public PleKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>key, query: [rows, hc, n] (already normed); value: [rows, n]; gated: [rows, hc, n].</summary>
    public void Gate(ArrayView1D<float, Stride1D.Dense> key, ArrayView1D<float, Stride1D.Dense> query,
        ArrayView1D<float, Stride1D.Dense> value, ArrayView1D<float, Stride1D.Dense> gated, int rows, int n, int hc)
    {
        if (HyperConnectionKernels.UseGroups(_accelerator))
        {
            _gateGroup ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(GateGroupImpl);
            _gateGroup(new KernelConfig(rows * hc, GateGroup), key, query, value, gated, n, hc);   // a group per (row, stream), see HyperConnectionKernels.NormGroupImpl
            return;
        }
        _gate ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(GateImpl);
        _gate(rows * hc, key, query, value, gated, n, hc);   // one thread per (row, stream)
    }

    private static void GateImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> key, ArrayView1D<float, Stride1D.Dense> query,
        ArrayView1D<float, Stride1D.Dense> value, ArrayView1D<float, Stride1D.Dense> gated, int n, int hc)
    {
        int b = idx * n;
        int vb = (idx / hc) * n;
        float s = 0f;
        for (int d = 0; d < n; d++) s = float.MultiplyAddEstimate(key[b + d], query[b + d], s);
        s /= MathF.Sqrt(n);
        float g = GateOf(s);
        for (int d = 0; d < n; d++) gated[b + d] = value[vb + d] * g;
    }

    // signed square root before the sigmoid
    private static float GateOf(float s)
    {
        float mag = MathF.Sqrt(MathF.Max(MathF.Abs(s), 1e-6f));
        float arg = s > 0f ? mag : (s < 0f ? -mag : 0f);
        return 1f / (1f + MathF.Exp(-arg));
    }

    private const int GateGroup = 256;   // the group HyperConnectionKernels.GroupSum reduces over

    private static void GateGroupImpl(ArrayView1D<float, Stride1D.Dense> key, ArrayView1D<float, Stride1D.Dense> query,
        ArrayView1D<float, Stride1D.Dense> value, ArrayView1D<float, Stride1D.Dense> gated, int n, int hc)
    {
        int idx = Grid.IdxX, tid = Group.IdxX;
        int b = idx * n, vb = (idx / hc) * n;
        float s = 0f;
        for (int d = tid; d < n; d += GateGroup) s = float.MultiplyAddEstimate(key[b + d], query[b + d], s);
        float g = GateOf(HyperConnectionKernels.GroupSum(s, tid) / MathF.Sqrt(n));
        for (int d = tid; d < n; d += GateGroup) gated[b + d] = value[vb + d] * g;
    }

    /// <summary>out[seq, C] = res + gated + silu(dilated causal depthwise conv of x). x, res, gated, out: [seq, C];
    /// w: [C, K] (GGUF ne [K, C]); hist: the (K-1)*dil rows of x that precede this call, oldest first (zeros at the
    /// start of a sequence). out must not alias an input.</summary>
    public void ConvAdd(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> res,
        ArrayView1D<float, Stride1D.Dense> gated, ArrayView1D<float, Stride1D.Dense> outp, int seq, int C, int K, int dil)
    {
        _conv ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(ConvImpl);
        _conv(seq * C, x, w, hist, res, gated, outp, C, K, dil, (K - 1) * dil);
    }

    private static void ConvImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> res,
        ArrayView1D<float, Stride1D.Dense> gated, ArrayView1D<float, Stride1D.Dense> outp, int C, int K, int dil, int H)
    {
        int t = i / C, c = i % C;
        float acc = 0f;
        for (int k = 0; k < K; k++)
        {
            int tt = t - (K - 1 - k) * dil;
            float v = tt >= 0 ? x[tt * C + c] : hist[(H + tt) * C + c];
            acc = float.MultiplyAddEstimate(w[c * K + k], v, acc);
        }
        outp[i] = res[i] + gated[i] + acc / (1f + MathF.Exp(-acc));
    }
}
