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
/// Gated DeltaProduct (Dory 2.0) learns several times from a token, each time from a k, a v and a beta of its own: S fades before the first of these steps only, and out is read behind the last one.
///
/// GPU backends run <see cref="ScanGroupImpl"/> instead, which keeps the state in registers for the whole call; the processor (Velocity) <see cref="ScanLanesImpl{TFades}"/>.
/// </summary>
public sealed partial class GatedDeltaNetKernel : IDisposable
{
    private readonly Accelerator _accelerator;
    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,   // qkv   [seq, (1 + steps) * numKHeads * headKDim + steps * numVHeads * headVDim]: a token's q heads, the k heads of each step (all L2-normed) and the v heads of each step
        ArrayView1D<float, Stride1D.Dense>,   // a     [seq, numVHeads]  (ssm_alpha proj)
        ArrayView1D<float, Stride1D.Dense>,   // b     [seq, steps, numVHeads]  (ssm_beta proj)
        ArrayView1D<float, Stride1D.Dense>,   // ssmA  [numVHeads]  (A_log)
        ArrayView1D<float, Stride1D.Dense>,   // ssmDt [numVHeads]  (dt_bias)
        ArrayView1D<float, Stride1D.Dense>,   // outp  [seq, numVHeads, headVDim]
        ArrayView1D<float, Stride1D.Dense>,   // state [numVHeads, headVDim, headKDim]  (persists)
        int, int, int, int, int, int, float>? _kernel;   // seq, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget: scalars. With them 8 storage bindings, what WebGPU promises everywhere; with q, k and v apart it was 10, which Chrome has on a Mac and Firefox (9) has not.

    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float>? _groupKernel;

    public GatedDeltaNetKernel(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Run the delta-rule scan. <paramref name="qkv"/> is [seq, C], a token's q heads, k heads and v heads side by side as the convolution leaves them; q and k must be L2-normed per head already. The per-head gates are folded
    /// in: g = -exp(ssmA[hv]) * softplus(a[t,hv] + ssmDt[hv]); beta = sigmoid(b[t,hv]). <paramref name="state"/>
    /// is the persistent recurrent state [numVHeads, headVDim, headKDim] — zeroed for a fresh sequence, carried
    /// across decode steps. Produces <paramref name="outp"/> [seq, numVHeads, headVDim]. Value head v takes key head v / <paramref name="sideBySide"/> % numKHeads:
    /// 1 for Qwen3.5 and Qwen4, numVHeads / numKHeads for Qwen3-Next. <paramref name="forget"/>: 0 = a head forgets all channels of its keys alike, as above. Otherwise each at its own pace
    /// (Kimi Delta Attention), and <paramref name="a"/> [seq, numVHeads * headKDim] and <paramref name="ssmDt"/> [numVHeads * headKDim] have a number for each: 1 = by the same formula (Kimi Linear),
    /// below 0 = g is this number times sigmoid(ssmA[hv] * (a + ssmDt)), so that a token never forgets more than exp(<paramref name="forget"/>) leaves (Ling 3). <paramref name="steps"/>: how often a token is learned from, 1 to 16. A token of <paramref name="qkv"/> is then [q | k of step 1 | k of step 2 ... | v of step 1 | v of step 2 ...], and <paramref name="b"/> is [seq, steps, numVHeads].</summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> qkv,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> ssmA,
        ArrayView1D<float, Stride1D.Dense> ssmDt,
        ArrayView1D<float, Stride1D.Dense> outp,
        ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim, int sideBySide = 1, float forget = 0f, int steps = 1)
    {
        if (steps is < 1 or > 16 || sideBySide is < 1 or > 0xFFFF) throw new ArgumentOutOfRangeException(nameof(steps), $"{steps} steps a token, {sideBySide} value heads side by side");
        if (TryBlocks(qkv, a, b, ssmA, ssmDt, outp, state, seq, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget, steps)) return;
        sideBySide |= steps - 1 << 16;      // a kernel takes 14 parameters at most, and this one has them
        if (headKDim <= ScanGroup && HyperConnectionKernels.UseGroups(_accelerator))
        {
            _groupKernel ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float>(ScanGroupImpl);
            _groupKernel(new KernelConfig(numVHeads * ((headVDim + ScanRows - 1) / ScanRows), ScanGroup), qkv, a, b, ssmA, ssmDt, outp, state, seq, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget);
            return;
        }
        if (EnableProcessorScan && _accelerator.AcceleratorType == AcceleratorType.Velocity && headKDim <= LanesMostKeys && headKDim % 2 == 0)
        {
            ScanOnProcessor(qkv, a, b, ssmA, ssmDt, outp, state, seq, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget);
            return;
        }
        _kernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float>(ScanImpl);

        _kernel(numVHeads * headVDim, qkv, a, b, ssmA, ssmDt, outp, state, seq, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget);
    }

    private const int ScanGroup = 128, ScanRows = 4;

    // What is left of the state after a token: exp(g), g <= 0. x = a + dt_bias; coefficient = ssm_a, which the files hold as -exp(A_log) already (Ling 3: exp(A_log)).
    private static float Left(float x, float coefficient, float forget)
    {
        float g = forget < 0f ? forget * ExpertRouter.SigmoidOf(coefficient * x) : coefficient * (x > 20f ? x : MathF.Log(1f + MathF.Exp(x)));
        return MathF.Exp(g);
    }

    /// <summary>
    /// The same recurrence for GPU backends: a group per <see cref="ScanRows"/> state rows S[hv][vd..], a thread per column k, so the rows stay in registers from
    /// the first token to the last and the state is read once and written once a call. <see cref="ScanImpl"/> walks it four times a token.
    /// One reduction a token gives all it needs, with S' = g S: kv = S'k, sq = S'q, kq = k q; delta = (v - kv) beta; out = (S' + delta k) q = sq + delta kq.
    /// Rows of one head share k, q and kq. The reduction is 128 -> 8 -> 1 per sum, all sums side by side: 4 barriers a token.
    /// </summary>
    private static void ScanGroupImpl(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> ssmA,
        ArrayView1D<float, Stride1D.Dense> ssmDt, ArrayView1D<float, Stride1D.Dense> outp, ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim, int sideBySide, float forget)
    {
        const int G = ScanGroup, Sums = 2 * ScanRows + 1, Parts = 8;
        int steps = (sideBySide >> 16) + 1; sideBySide &= 0xFFFF;
        int perHead = (headVDim + ScanRows - 1) / ScanRows, tid = Group.IdxX;
        int hv = Grid.IdxX / perHead, vd = Grid.IdxX % perHead * ScanRows, kh = hv / sideBySide % numKHeads;
        int rows = Math.Min(ScanRows, headVDim - vd), sAt = (hv * headVDim + vd) * headKDim + tid;
        int qDim = numKHeads * headKDim, vFrom = (1 + steps) * qDim, width = vFrom + steps * numVHeads * headVDim;      // a token: its q heads, the k heads of each step, the v heads of each step
        bool col = tid < headKDim;
        int paces = forget == 0f ? 1 : headKDim, mine = forget == 0f ? 0 : Math.Min(tid, headKDim - 1);      // how many a head has, and this thread's
        float aCoeff = ssmA[hv], dtBias = ssmDt[hv * paces + mine], qScale = 1f / MathF.Sqrt(headKDim);
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        if (col)
        {
            s0 = state[sAt];
            if (rows > 1) s1 = state[sAt + headKDim];
            if (rows > 2) s2 = state[sAt + 2 * headKDim];
            if (rows > 3) s3 = state[sAt + 3 * headKDim];
        }
        var sh = SharedMemory.Allocate<float>(Sums * G);
        for (int n = 0; n < seq * steps; n++)
        {
            int t = n / steps, step = n % steps;
            float beta = 1f / (1f + MathF.Exp(-b[n * numVHeads + hv]));
            float decay = 1f;
            if (step == 0) decay = Left(a[(t * numVHeads + hv) * paces + mine] + dtBias, aCoeff, forget);
            float kt = 0f, qt = 0f;
            if (col)
            {
                int at = t * width + kh * headKDim + tid;
                kt = qkv[at + (1 + step) * qDim]; qt = qkv[at];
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
            int vAt = (t * numVHeads + hv) * headVDim + vd, vIn = t * width + vFrom + (step * numVHeads + hv) * headVDim + vd;
            float d0 = (qkv[vIn] - sh[0]) * beta, d1 = 0f, d2 = 0f, d3 = 0f;
            if (rows > 1) d1 = (qkv[vIn + 1] - sh[G]) * beta;
            if (rows > 2) d2 = (qkv[vIn + 2] - sh[2 * G]) * beta;
            if (rows > 3) d3 = (qkv[vIn + 3] - sh[3 * G]) * beta;
            if (step == steps - 1 && tid < rows)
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
        ArrayView1D<float, Stride1D.Dense> qkv,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> ssmA,
        ArrayView1D<float, Stride1D.Dense> ssmDt,
        ArrayView1D<float, Stride1D.Dense> outp,
        ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim, int sideBySide, float forget)
    {
        int steps = (sideBySide >> 16) + 1; sideBySide &= 0xFFFF;
        int hv = idx / headVDim;        // value head
        int vd = idx % headVDim;        // value-dim within the head
        // k-head for this v-head: llama.cpp expands 16 k-heads -> 32 v-heads via ggml_repeat_4d
        // (TILE, not repeat_interleave) => kh = hv % numKHeads. Corroborated by GGUF
        // ssm.v_head_reordered=True. numpy ref verified: " Paris" rank 0 for "The capital of France is".
        // Qwen3-Next's files keep the value heads of a key head side by side: kh = hv / 2 there.
        int kh = hv / sideBySide % numKHeads;
        // HF torch_recurrent_gated_delta_rule scales the query by 1/sqrt(head_k_dim) before the scan.
        float qScale = 1f / MathF.Sqrt(headKDim);

        // This thread owns the state column S[hv][vd][0..headKDim-1] (k innermost, contiguous).
        int sBase = (hv * headVDim + vd) * headKDim;
        int qDim = numKHeads * headKDim;            // a token of qkv: its q heads, the k heads of each step, the v heads of each step
        int vHeadStride = numVHeads * headVDim;     // per-token stride of out
        int vFrom = (1 + steps) * qDim, width = vFrom + steps * vHeadStride;         // where its v heads begin, and the per-token stride of qkv

        // Per-head decay/beta constants that don't vary within the head. dt_bias is per v-head, or per channel of its keys.
        // ssm_a is used DIRECTLY: the GGUF tensor is already -exp(A_log), pre-transformed at conversion
        // (llama.cpp ggml_mul(softplus, ssm_a); numpy g = softplus*ssm_a — both multiply the tensor as-is).
        // Applying -exp() here again was a bug (double transform) — caught by bit-verify vs the numpy ref.
        float aCoeff = ssmA[hv];
        int paces = forget == 0f ? 1 : headKDim;

        for (int n = 0; n < seq * steps; n++)
        {
            int t = n / steps, step = n % steps;
            // g = -exp(A_log) * softplus(a + dt_bias);  softplus(x)=log(1+exp(x)) (x>20 → x, avoid overflow).
            int pTok = (t * numVHeads + hv) * paces;
            float expG = 1f;
            if (step == 0) expG = Left(a[pTok] + ssmDt[hv * paces], aCoeff, forget);            // exp(g), g<=0 → decay in (0,1]
            float betaT = 1f / (1f + MathF.Exp(-b[n * numVHeads + hv]));   // sigmoid(b)
            int qTok = t * width + kh * headKDim, kTok = qTok + (1 + step) * qDim;   // base of q_t[kh] and k_t[kh]
            int vTok = t * vHeadStride + hv * headVDim;      // base of out_t[hv]

            // Pass 1: decay S, accumulate kv = sum_k S[k,vd] * k_t[k].
            float kv = 0f;
            for (int kk = 0; kk < headKDim; kk++)
            {
                if (paces > 1 && step == 0) expG = Left(a[pTok + kk] + ssmDt[hv * paces + kk], aCoeff, forget);
                float s = state[sBase + kk] * expG;
                state[sBase + kk] = s;
                kv = float.MultiplyAddEstimate(s, qkv[kTok + kk], kv);
            }
            float delta = (qkv[t * width + vFrom + (step * numVHeads + hv) * headVDim + vd] - kv) * betaT;

            // Pass 2: S += k_t ⊗ delta, accumulate out = sum_k S[k,vd] * q_t[k].
            float outAcc = 0f;
            for (int kk = 0; kk < headKDim; kk++)
            {
                float s = state[sBase + kk] + qkv[kTok + kk] * delta;
                state[sBase + kk] = s;
                outAcc = float.MultiplyAddEstimate(s, (qkv[qTok + kk] * qScale), outAcc);   // q pre-scaled by 1/sqrt(head_k_dim)
            }
            if (step == steps - 1) outp[vTok + vd] = outAcc;
        }
    }

    /// <summary>Frees what a prompt in blocks needed.</summary>
    public void Dispose() { _products?.Dispose(); _rates?.Dispose(); _pairs?.Dispose(); _products = _rates = _pairs = null; }
}
