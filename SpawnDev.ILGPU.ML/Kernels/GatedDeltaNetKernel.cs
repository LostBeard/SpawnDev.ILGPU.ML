using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Qwen3-Next "Gated DeltaNet" linear-attention recurrence (the 24 linear layers of GGUF arch qwen35).
///
/// Per value-head hv (num_v_heads, e.g. 32) with a recurrent state S[hv] of shape [head_k_dim, head_v_dim]
/// (e.g. [128,128]), for each token t in order (delta rule, from HF modeling_qwen3_next.py verbatim):
///     S      = S * exp(g_t[hv])                        # per-head scalar log-decay g (g&lt;=0)
///     kv[v]  = sum_k S[k,v] * k_t[kh][k]               # kh = hv % num_k_heads (ggml_repeat tile)
///     delta  = (v_t[hv][v] - kv[v]) * beta_t[hv]
///     S[k,v] = S[k,v] + k_t[kh][k] * delta[v]          # outer-product update
///     out_t[hv][v] = sum_k S[k,v] * (q_t[kh][k] / sqrt(head_k_dim))   # HF scales q by 1/sqrt(head_k_dim)
/// q and k are L2-normalized per head BEFORE this (done by the caller/op); the 1/sqrt(head_k_dim) query
/// scale is applied HERE. The output then goes through a gated RMSNorm (·silu(z)) and the out projection
/// (in the operator, not here). Verified against an independent numpy reference (GGUF qwen35): " Paris"
/// is rank-0 for "The capital of France is" with kh=hv%num_k_heads + the q-scale (both were bugs before).
///
/// Threading: one thread per (hv, v) = num_v_heads*head_v_dim threads; each owns the state COLUMN S[hv][:][v]
/// (head_k_dim values) and loops tokens sequentially (the recurrence is inherently causal/sequential over t,
/// which is exactly why linear-attention decode is O(1)/token). State layout is [hv][v][k] (k innermost →
/// each thread's head_k_dim values are contiguous). The state buffer PERSISTS across the call: pass a zeroed
/// state for a fresh prefill (it emerges holding the final state = the decode-start state); pass the carried
/// state for a 1-token decode step. This is the recurrent analogue of ShortConvStateCache.
///
/// GPU backends run <see cref="ScanGroupImpl"/> instead, which keeps the state in registers for the whole call.
/// </summary>
public sealed class GatedDeltaNetKernel : IDisposable
{
    private readonly Accelerator _accelerator;
    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,   // q     [seq, numKHeads, headKDim]  (L2-normed)
        ArrayView1D<float, Stride1D.Dense>,   // k     [seq, numKHeads, headKDim]  (L2-normed)
        ArrayView1D<float, Stride1D.Dense>,   // v     [seq, numVHeads, headVDim]
        ArrayView1D<float, Stride1D.Dense>,   // a     [seq, numVHeads]  (ssm_alpha proj)
        ArrayView1D<float, Stride1D.Dense>,   // b     [seq, numVHeads]  (ssm_beta proj)
        ArrayView1D<float, Stride1D.Dense>,   // ssmA  [numVHeads]  (A_log)
        ArrayView1D<float, Stride1D.Dense>,   // ssmDt [numVHeads]  (dt_bias)
        ArrayView1D<float, Stride1D.Dense>,   // outp  [seq, numVHeads, headVDim]
        ArrayView1D<float, Stride1D.Dense>,   // state [numVHeads, headVDim, headKDim]  (persists)
        int, int, int, int, int>? _kernel;   // seq, numKHeads, headKDim, numVHeads, headVDim: scalars. A tenth view made 11 storage bindings on WebGPU; an Apple GPU binds 10.

    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _groupKernel;

    public GatedDeltaNetKernel(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Run the delta-rule scan. q/k must be L2-normed per head already. The per-head gates are folded
    /// in: g = -exp(ssmA[hv]) * softplus(a[t,hv] + ssmDt[hv]); beta = sigmoid(b[t,hv]). <paramref name="state"/>
    /// is the persistent recurrent state [numVHeads, headVDim, headKDim] — zeroed for a fresh sequence, carried
    /// across decode steps. Produces <paramref name="outp"/> [seq, numVHeads, headVDim].</summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> q,
        ArrayView1D<float, Stride1D.Dense> k,
        ArrayView1D<float, Stride1D.Dense> v,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> ssmA,
        ArrayView1D<float, Stride1D.Dense> ssmDt,
        ArrayView1D<float, Stride1D.Dense> outp,
        ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim)
    {
        if (headKDim <= ScanGroup && HyperConnectionKernels.UseGroups(_accelerator))
        {
            _groupKernel ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(ScanGroupImpl);
            _groupKernel(new KernelConfig(numVHeads * ((headVDim + ScanRows - 1) / ScanRows), ScanGroup), q, k, v, a, b, ssmA, ssmDt, outp, state, seq, numKHeads, headKDim, numVHeads, headVDim);
            return;
        }
        _kernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(ScanImpl);

        _kernel(numVHeads * headVDim, q, k, v, a, b, ssmA, ssmDt, outp, state, seq, numKHeads, headKDim, numVHeads, headVDim);
    }

    private const int ScanGroup = 128, ScanRows = 4;

    /// <summary>
    /// The same recurrence for GPU backends: a group per <see cref="ScanRows"/> state rows S[hv][vd..], a thread per column k, so the rows stay in registers from
    /// the first token to the last and the state is read once and written once a call. <see cref="ScanImpl"/> walks it four times a token.
    /// One reduction a token gives all it needs, with S' = g S: kv = S'k, sq = S'q, kq = k q; delta = (v - kv) beta; out = (S' + delta k) q = sq + delta kq.
    /// Rows of one head share k, q and kq. The reduction is 128 -> 8 -> 1 per sum, all sums side by side: 4 barriers a token.
    /// </summary>
    private static void ScanGroupImpl(ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v,
        ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> ssmA,
        ArrayView1D<float, Stride1D.Dense> ssmDt, ArrayView1D<float, Stride1D.Dense> outp, ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim)
    {
        const int G = ScanGroup, Sums = 2 * ScanRows + 1, Parts = 8;
        int perHead = (headVDim + ScanRows - 1) / ScanRows, tid = Group.IdxX;
        int hv = Grid.IdxX / perHead, vd = Grid.IdxX % perHead * ScanRows, kh = hv % numKHeads;
        int rows = Math.Min(ScanRows, headVDim - vd), sAt = (hv * headVDim + vd) * headKDim + tid;
        bool col = tid < headKDim;
        float aCoeff = ssmA[hv], dtBias = ssmDt[hv], qScale = 1f / MathF.Sqrt(headKDim);
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        if (col)
        {
            s0 = state[sAt];
            if (rows > 1) s1 = state[sAt + headKDim];
            if (rows > 2) s2 = state[sAt + 2 * headKDim];
            if (rows > 3) s3 = state[sAt + 3 * headKDim];
        }
        var sh = SharedMemory.Allocate<float>(Sums * G);
        for (int t = 0; t < seq; t++)
        {
            float ax = a[t * numVHeads + hv] + dtBias;
            float sp = ax > 20f ? ax : MathF.Log(1f + MathF.Exp(ax));
            float beta = 1f / (1f + MathF.Exp(-b[t * numVHeads + hv]));
            float decay = MathF.Exp(aCoeff * sp);
            float kt = 0f, qt = 0f;
            if (col)
            {
                int at = (t * numKHeads + kh) * headKDim + tid;
                kt = k[at]; qt = q[at];
            }
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            sh[tid] = s0 * kt; sh[G + tid] = s1 * kt; sh[2 * G + tid] = s2 * kt; sh[3 * G + tid] = s3 * kt;
            sh[4 * G + tid] = s0 * qt; sh[5 * G + tid] = s1 * qt; sh[6 * G + tid] = s2 * qt; sh[7 * G + tid] = s3 * qt;
            sh[8 * G + tid] = kt * qt;
            Group.Barrier();
            if (tid < Sums * Parts)
            {
                int at = tid / Parts * G + tid % Parts;
                float part = 0f;
                for (int i = 0; i < G; i += Parts) part += sh[at + i];
                sh[at] = part;
            }
            Group.Barrier();
            if (tid < Sums)
            {
                float sum = 0f;
                for (int i = 0; i < Parts; i++) sum += sh[tid * G + i];
                sh[tid * G] = sum;
            }
            Group.Barrier();
            int vAt = (t * numVHeads + hv) * headVDim + vd;
            float d0 = (v[vAt] - sh[0]) * beta, d1 = 0f, d2 = 0f, d3 = 0f;
            if (rows > 1) d1 = (v[vAt + 1] - sh[G]) * beta;
            if (rows > 2) d2 = (v[vAt + 2] - sh[2 * G]) * beta;
            if (rows > 3) d3 = (v[vAt + 3] - sh[3 * G]) * beta;
            if (tid < rows)
            {
                float d = tid == 0 ? d0 : tid == 1 ? d1 : tid == 2 ? d2 : d3;
                outp[vAt + tid] = float.MultiplyAddEstimate(d, sh[8 * G], sh[(ScanRows + tid) * G]) * qScale;
            }
            s0 = float.MultiplyAddEstimate(kt, d0, s0); s1 = float.MultiplyAddEstimate(kt, d1, s1);
            s2 = float.MultiplyAddEstimate(kt, d2, s2); s3 = float.MultiplyAddEstimate(kt, d3, s3);
            Group.Barrier();   // the sums are read: the next token may overwrite them
        }
        if (col)
        {
            state[sAt] = s0;
            if (rows > 1) state[sAt + headKDim] = s1;
            if (rows > 2) state[sAt + 2 * headKDim] = s2;
            if (rows > 3) state[sAt + 3 * headKDim] = s3;
        }
    }

    private static void ScanImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> q,
        ArrayView1D<float, Stride1D.Dense> k,
        ArrayView1D<float, Stride1D.Dense> v,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> ssmA,
        ArrayView1D<float, Stride1D.Dense> ssmDt,
        ArrayView1D<float, Stride1D.Dense> outp,
        ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim)
    {
        int hv = idx / headVDim;        // value head
        int vd = idx % headVDim;        // value-dim within the head
        // k-head for this v-head: llama.cpp expands 16 k-heads -> 32 v-heads via ggml_repeat_4d
        // (TILE, not repeat_interleave) => kh = hv % numKHeads. Corroborated by GGUF
        // ssm.v_head_reordered=True. numpy ref verified: " Paris" rank 0 for "The capital of France is".
        int kh = hv % numKHeads;
        // HF torch_recurrent_gated_delta_rule scales the query by 1/sqrt(head_k_dim) before the scan.
        float qScale = 1f / MathF.Sqrt(headKDim);

        // This thread owns the state column S[hv][vd][0..headKDim-1] (k innermost, contiguous).
        int sBase = (hv * headVDim + vd) * headKDim;
        int qkHeadStride = numKHeads * headKDim;   // per-token stride of q/k
        int vHeadStride = numVHeads * headVDim;     // per-token stride of v/out

        // Per-head decay/beta constants that don't vary within the head. dt_bias is per v-head.
        // ssm_a is used DIRECTLY: the GGUF tensor is already -exp(A_log), pre-transformed at conversion
        // (llama.cpp ggml_mul(softplus, ssm_a); numpy g = softplus*ssm_a — both multiply the tensor as-is).
        // Applying -exp() here again was a bug (double transform) — caught by bit-verify vs the numpy ref.
        float aCoeff = ssmA[hv];
        float dtBias = ssmDt[hv];

        for (int t = 0; t < seq; t++)
        {
            // g = -exp(A_log) * softplus(a + dt_bias);  softplus(x)=log(1+exp(x)) (x>20 → x, avoid overflow).
            float ax = a[t * numVHeads + hv] + dtBias;
            float sp = ax > 20f ? ax : MathF.Log(1f + MathF.Exp(ax));
            float expG = MathF.Exp(aCoeff * sp);            // exp(g), g<=0 → decay in (0,1]
            float betaT = 1f / (1f + MathF.Exp(-b[t * numVHeads + hv]));   // sigmoid(b)
            int qkTok = t * qkHeadStride + kh * headKDim;   // base of k_t[kh] and q_t[kh]
            int vTok = t * vHeadStride + hv * headVDim;      // base of v_t[hv] and out_t[hv]

            // Pass 1: decay S, accumulate kv = sum_k S[k,vd] * k_t[k].
            float kv = 0f;
            for (int kk = 0; kk < headKDim; kk++)
            {
                float s = state[sBase + kk] * expG;
                state[sBase + kk] = s;
                kv = float.MultiplyAddEstimate(s, k[qkTok + kk], kv);
            }
            float delta = (v[vTok + vd] - kv) * betaT;

            // Pass 2: S += k_t ⊗ delta, accumulate out = sum_k S[k,vd] * q_t[k].
            float outAcc = 0f;
            for (int kk = 0; kk < headKDim; kk++)
            {
                float s = state[sBase + kk] + k[qkTok + kk] * delta;
                state[sBase + kk] = s;
                outAcc = float.MultiplyAddEstimate(s, (q[qkTok + kk] * qScale), outAcc);   // q pre-scaled by 1/sqrt(head_k_dim)
            }
            outp[vTok + vd] = outAcc;
        }
    }

    /// <summary>Nothing to free: the parameters are scalars now. Kept for callers that dispose it.</summary>
    public void Dispose() { }
}
