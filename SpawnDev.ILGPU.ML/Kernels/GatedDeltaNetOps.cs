using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The elementwise/reduction helper kernels around the Qwen3-Next Gated DeltaNet scan
/// (<see cref="GatedDeltaNetKernel"/>): the causal depthwise conv+SiLU, per-head L2-norm, and the gated
/// RMSNorm. Kept small and separate so each can be bit-verified against the numpy reference independently.
/// </summary>
public sealed class GatedDeltaNetOps : IDisposable
{
    private readonly Accelerator _accelerator;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _conv;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _convHist;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _l2;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>>? _zero;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _grms;

    // One write-once device buffer per distinct params content (see ContentParamBuffers); a fresh buffer per call
    // retired until Dispose() leaked one buffer per call.
    private ContentParamBuffers<int>? _params;
    private ContentParamBuffers<int> Params => _params ??= new ContentParamBuffers<int>(_accelerator);

    public GatedDeltaNetOps(Accelerator accelerator) => _accelerator = accelerator;

    // ── Causal depthwise conv (kernel L) + SiLU over the token axis, per channel of the CONCATENATED [q|k|v],
    //    fusing the split: the C=qDim+kDim+vDim channels of `qkv` are conv'd, then routed to the q/k/v outputs.
    //    qkv: [seq, C]; weight: [C, L] (ne=[L,C] → w[c*L+j]); no bias (qwen35). out[t,c]=silu(Σ_j w[c*L+j]*qkv[t-(L-1)+j,c]).
    /// <summary>Causal depthwise conv1d (kernel L) + SiLU over [q|k|v]'s C=qDim+kDim+vDim channels, split to the
    /// three contiguous outputs. <paramref name="weight"/> is [C,L] (GGUF ne=[L,C]). Zero-pads at seq start.</summary>
    public void CausalConvSiluSplit(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v,
        int seq, int qDim, int kDim, int vDim, int L)
    {
        _conv ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ConvImpl);
        int C = qDim + kDim + vDim;
        var p = new[] { seq, C, L, qDim, kDim };
        _conv(seq * C, qkv, weight, q, k, v, Params.Get(p));
    }

    private static void ConvImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> qkv,
        ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> q,
        ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int seq = p[0], C = p[1], L = p[2], qDim = p[3], kDim = p[4];
        int vDim = C - qDim - kDim;
        int t = idx / C, c = idx % C;
        int wBase = c * L;
        float acc = 0f;
        for (int j = 0; j < L; j++)
        {
            int tt = t - (L - 1) + j;
            if (tt >= 0) acc = float.MultiplyAddEstimate(weight[wBase + j], qkv[tt * C + c], acc);
        }
        float silu = acc / (1f + MathF.Exp(-acc));   // acc * sigmoid(acc)
        // Route to the contiguous q / k / v output (channels [0,qDim) / [qDim,qDim+kDim) / rest).
        if (c < qDim) q[t * qDim + c] = silu;
        else if (c < qDim + kDim) k[t * kDim + (c - qDim)] = silu;
        else v[t * vDim + (c - qDim - kDim)] = silu;
    }

    /// <summary><see cref="CausalConvSiluSplit"/> with the L-1 rows that precede this call: <paramref name="hist"/> is
    /// [L-1, C], oldest first (zeros at the start of a sequence). A 1-token decode step then sees the same window as
    /// the token would in a full pass (RecurrentStateCache holds the history between steps).</summary>
    public void CausalConvSiluSplitWithHistory(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> hist,
        ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v,
        int seq, int qDim, int kDim, int vDim, int L)
    {
        _convHist ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ConvHistImpl);
        int C = qDim + kDim + vDim;
        var p = new[] { seq, C, L, qDim, kDim };
        _convHist(seq * C, qkv, weight, hist, q, k, v, Params.Get(p));
    }

    private static void ConvHistImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> qkv,
        ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> q,
        ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int C = p[1], L = p[2], qDim = p[3], kDim = p[4];
        int vDim = C - qDim - kDim;
        int t = idx / C, c = idx % C;
        int wBase = c * L;
        float acc = 0f;
        for (int j = 0; j < L; j++)
        {
            int tt = t - (L - 1) + j;
            float x = tt >= 0 ? qkv[tt * C + c] : hist[(L - 1 + tt) * C + c];
            acc = float.MultiplyAddEstimate(weight[wBase + j], x, acc);
        }
        float silu = acc / (1f + MathF.Exp(-acc));
        if (c < qDim) q[t * qDim + c] = silu;
        else if (c < qDim + kDim) k[t * kDim + (c - qDim)] = silu;
        else v[t * vDim + (c - qDim - kDim)] = silu;
    }

    /// <summary>Zero the first <paramref name="n"/> elements of <paramref name="v"/> (recurrent-state reset for
    /// a fresh prefill; browser-safe write-index==thread-index fill).</summary>
    public void Zero(ArrayView1D<float, Stride1D.Dense> v, int n)
    {
        _zero ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>(
            (Index1D i, ArrayView1D<float, Stride1D.Dense> x) => x[i] = 0f);
        _zero(n, v);
    }

    // ── Per-head L2 normalize IN PLACE: x[seq, H, D] → each length-D head vector scaled by 1/sqrt(sum(sq)+eps).
    /// <summary>L2-normalize each length-<paramref name="D"/> head vector in place (eps 1e-6). Layout [seq,H,D].</summary>
    public void L2NormHeads(ArrayView1D<float, Stride1D.Dense> x, int rows, int D)
    {
        _l2 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<int, Stride1D.Dense>>(L2Impl);
        if (D <= HeadGroup && HyperConnectionKernels.UseGroups(_accelerator))
        {
            _l2Group ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, int>(L2GroupImpl);
            _l2Group(new KernelConfig(rows, HeadGroup), x, D);
            return;
        }
        var p = new[] { D };
        _l2(rows, x, Params.Get(p));   // one thread per (seq*H) head vector
    }

    // GPU backends: a group per head vector instead of a thread (one decoded token has 16 or 32 of them: 16 threads over 128 values took 35 us on an RTX 2060)
    private const int HeadGroup = 128;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, int>? _l2Group;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _grmsGroup;

    private static float HeadSum(float part, int tid)
    {
        var sh = SharedMemory.Allocate<float>(HeadGroup);
        sh[tid] = part;
        Group.Barrier();
        for (int stride = HeadGroup / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        return sh[0];
    }

    private static void L2GroupImpl(ArrayView1D<float, Stride1D.Dense> x, int D)
    {
        int tid = Group.IdxX, at = Grid.IdxX * D + tid;
        float v = 0f;
        if (tid < D) v = x[at];
        float inv = 1f / MathF.Sqrt(HeadSum(v * v, tid) + 1e-6f);
        if (tid < D) x[at] = v * inv;
    }

    private static void GrmsGroupImpl(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int D, int sigmoid)
    {
        int tid = Group.IdxX, at = Grid.IdxX * D + tid;
        float v = 0f;
        if (tid < D) v = scan[at];
        float inv = 1f / MathF.Sqrt(HeadSum(v * v, tid) / D + 1e-6f);
        if (tid < D)
        {
            float g = z[at];
            float gate = (sigmoid != 0 ? 1f : g) / (1f + MathF.Exp(-g));
            outp[at] = v * inv * normW[tid] * gate;
        }
    }

    private static void L2Impl(Index1D idx, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> p)
    {
        int D = p[0];
        int baseI = idx * D;
        float s2 = 0f;
        for (int d = 0; d < D; d++) { float val = x[baseI + d]; s2 = float.MultiplyAddEstimate(val, val, s2); }
        float inv = 1f / MathF.Sqrt(s2 + 1e-6f);
        for (int d = 0; d < D; d++) x[baseI + d] = x[baseI + d] * inv;
    }

    // ── Gated RMSNorm: out[t, hv*D + d] = rmsnorm(scan[t,hv,:], normW) * silu(z[t, hv*D + d]).
    //    scan: [seq, numVHeads, D]; normW: [D]; z: [seq, numVHeads*D]; out: [seq, numVHeads*D]. One thread/head-vec.
    /// <summary>Gated RMSNorm per value-head: rmsnorm(scan_head, <paramref name="normW"/>[D], eps 1e-6) elementwise-×
    /// silu(<paramref name="z"/>_head). Produces [seq, numVHeads*D].</summary>
    public void GatedRmsNorm(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW,
        ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int rows, int D, bool sigmoidGate = false)
    {
        _grms ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GrmsImpl);
        // p[1]: the output gate. 0 = silu(z) (Qwen3-Next / qwen35), 1 = sigmoid(z) (Qwen4 / qwen4exp: llama.cpp
        // qwen4exp.cpp build_norm_gated, "the one numerical difference from Qwen3.5's GDN").
        if (D <= HeadGroup && HyperConnectionKernels.UseGroups(_accelerator))
        {
            _grmsGroup ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(GrmsGroupImpl);
            _grmsGroup(new KernelConfig(rows, HeadGroup), scan, normW, z, outp, D, sigmoidGate ? 1 : 0);
            return;
        }
        var p = new[] { D, sigmoidGate ? 1 : 0 };
        _grms(rows, scan, normW, z, outp, Params.Get(p));   // one thread per (seq*numVHeads) head vector
    }

    private static void GrmsImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> scan,
        ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z,
        ArrayView1D<float, Stride1D.Dense> outp, ArrayView1D<int, Stride1D.Dense> p)
    {
        int D = p[0];
        float gMul = p[1] != 0 ? 0f : 1f;      // sigmoid gate: 1 * sig; silu gate: g * sig
        float gAdd = p[1] != 0 ? 1f : 0f;
        int baseI = idx * D;
        float s2 = 0f;
        for (int d = 0; d < D; d++) { float val = scan[baseI + d]; s2 = float.MultiplyAddEstimate(val, val, s2); }
        float inv = 1f / MathF.Sqrt(s2 / D + 1e-6f);
        for (int d = 0; d < D; d++)
        {
            float normed = scan[baseI + d] * inv * normW[d];
            float g = z[baseI + d];
            float gate = (g * gMul + gAdd) / (1f + MathF.Exp(-g));
            outp[baseI + d] = normed * gate;
        }
    }

    public void Dispose()
    {
        _params?.Dispose();
        _params = null;
    }
}
