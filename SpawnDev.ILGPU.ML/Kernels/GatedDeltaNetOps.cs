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

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _convHist;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, int, float>? _l2;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>>? _zero;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, float>? _grms;

    // One write-once device buffer per distinct params content (see ContentParamBuffers); a fresh buffer per call
    // retired until Dispose() leaked one buffer per call.
    private ContentParamBuffers<int>? _params;
    private ContentParamBuffers<int> Params => _params ??= new ContentParamBuffers<int>(_accelerator);

    public GatedDeltaNetOps(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Causal depthwise conv1d (kernel L) + SiLU over the token axis, per channel of [q|k|v]: out[t,c] = silu(sum_j w[c*L+j] * qkv[t-(L-1)+j, c]). <paramref name="qkv"/> and <paramref name="outp"/> are [seq, C],
    /// <paramref name="weight"/> is [C, L] (GGUF ne=[L,C]), no bias (qwen35). <paramref name="hist"/> is [L-1, C], the rows that precede this call, oldest first (zeros at the start of a sequence): a 1-token decode step sees
    /// the same window as the token would in a full pass (RecurrentStateCache holds the history between steps).</summary>
    public void CausalConvSiluWithHistory(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> outp, int seq, int C, int L)
    {
        if (L == 4 && seq >= 4 && HyperConnectionKernels.UseGroups(_accelerator))
        {
            _convFour ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(ConvFourImpl);
            _convFour((seq + 3) / 4 * C, qkv, weight, hist, outp, C, seq);
            return;
        }
        _convHist ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(ConvHistImpl);
        _convHist(seq * C, qkv, weight, hist, outp, C, L);
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _convFour;

    // Four tokens of a channel a thread, for a window of four: 7 values and 4 weights for 4 results, all sent for at once, where a thread a result brings 4 and 4 for one. The sums are ConvHistImpl's, in its order.
    private static void ConvFourImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> outp, int C, int seq)
    {
        int t = idx / C * 4, c = idx % C, at = t * C + c, last = (seq - 1) * C + c, w = c * 4;
        int at1 = Math.Min(at + C, last), at2 = Math.Min(at + 2 * C, last), at3 = Math.Min(at + 3 * C, last);
        float a, b, d;
        if (t > 0) { a = qkv[at - 3 * C]; b = qkv[at - 2 * C]; d = qkv[at - C]; }
        else { a = hist[c]; b = hist[C + c]; d = hist[2 * C + c]; }
        float x0 = qkv[at], x1 = qkv[at1], x2 = qkv[at2], x3 = qkv[at3], w0 = weight[w], w1 = weight[w + 1], w2 = weight[w + 2], w3 = weight[w + 3];
        float r0 = Window(w0, w1, w2, w3, a, b, d, x0), r1 = Window(w0, w1, w2, w3, b, d, x0, x1), r2 = Window(w0, w1, w2, w3, d, x0, x1, x2), r3 = Window(w0, w1, w2, w3, x0, x1, x2, x3);
        outp[at] = r0;
        if (t + 1 < seq) outp[at1] = r1;
        if (t + 2 < seq) outp[at2] = r2;
        if (t + 3 < seq) outp[at3] = r3;
    }

    private static float Window(float w0, float w1, float w2, float w3, float a, float b, float c, float d)
    {
        float sum = float.MultiplyAddEstimate(w0, a, 0f);
        sum = float.MultiplyAddEstimate(w1, b, sum); sum = float.MultiplyAddEstimate(w2, c, sum); sum = float.MultiplyAddEstimate(w3, d, sum);
        return sum / (1f + MathF.Exp(-sum));
    }

    private static void ConvHistImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> outp, int C, int L)
    {
        int t = idx / C, c = idx % C;
        int wBase = c * L;
        float acc = 0f;
        for (int j = 0; j < L; j++)
        {
            int tt = t - (L - 1) + j;
            float x = tt >= 0 ? qkv[tt * C + c] : hist[(L - 1 + tt) * C + c];
            acc = float.MultiplyAddEstimate(weight[wBase + j], x, acc);
        }
        outp[idx] = acc / (1f + MathF.Exp(-acc));   // acc * sigmoid(acc)
    }

    /// <summary>A/B: false = two launches (env GGUF_CONV_NORM=0).</summary>
    internal static bool ConvWithNorm = Environment.GetEnvironmentVariable("GGUF_CONV_NORM") != "0";
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ConvNormShape>? _convNorm;
    /// <summary>The shape of one token's convolution with norms: C values, a window of L, Heads x D of them normed. Public because ILGPU's launcher needs it.</summary>
    public struct ConvNormShape { public int C, L, D, Heads, Moves; public float Epsilon; }
    /// <summary>A/B: false = the history is moved on by three copies behind the launch (env GGUF_CONV_MOVES=0).</summary>
    internal static bool ConvMovesHistory = Environment.GetEnvironmentVariable("GGUF_CONV_MOVES") != "0";

    /// <summary>One token: <see cref="CausalConvSiluWithHistory"/> and the <see cref="L2NormHeads(ArrayView1D{float, Stride1D.Dense}, int, int, float)"/> of its first <paramref name="heads"/> x <paramref name="D"/> values in one launch, with the same bits; false, and nothing launched, where groups do not run or a head has more values than a group threads. <paramref name="moves"/>: the history goes on by this token in the same launch (what <see cref="RecurrentStateCache.Push"/> does with three copies: Qwen3.5 0.8B made 54 of them a token).</summary>
    internal bool TryConvAndNorm(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> outp, int C, int L, int D, int heads, float epsilon, bool moves = false)
    {
        if (!CanConvAndNorm(C, D, heads)) return false;
        _convNorm ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ConvNormShape>(ConvNormImpl);
        _convNorm(new KernelConfig(heads + (C - heads * D + HeadGroup - 1) / HeadGroup, HeadGroup), qkv, weight, hist, outp, new ConvNormShape { C = C, L = L, D = D, Heads = heads, Moves = moves ? 1 : 0, Epsilon = epsilon }); return true;
    }
    /// <summary>Whether <see cref="TryConvAndNorm"/> would run.</summary>
    internal bool CanConvAndNorm(int C, int D, int heads) => ConvWithNorm && D <= HeadGroup && (long)heads * D <= C && HyperConnectionKernels.UseGroups(_accelerator);

    // a group a head, then a group for every 128 of the values behind them, which have no norm
    private static void ConvNormImpl(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> hist, ArrayView1D<float, Stride1D.Dense> outp, ConvNormShape s)
    {
        int tid = Group.IdxX; bool norm = Grid.IdxX < s.Heads; int c = norm ? Grid.IdxX * s.D + tid : s.Heads * s.D + (Grid.IdxX - s.Heads) * HeadGroup + tid; bool mine = norm ? tid < s.D : c < s.C; float v = 0f;
        if (mine)
        {
            float acc = 0f;
            for (int j = 0; j < s.L; j++) acc = float.MultiplyAddEstimate(weight[c * s.L + j], j == s.L - 1 ? qkv[c] : hist[j * s.C + c], acc);
            v = acc / (1f + MathF.Exp(-acc));
            // a column of the history belongs to one thread: it has read it, now every row goes one place down and the token comes behind them
            if (s.Moves != 0 && s.L > 1)
            {
                for (int j = 0; j < s.L - 2; j++) hist[j * s.C + c] = hist[(j + 1) * s.C + c];
                hist[(s.L - 2) * s.C + c] = qkv[c];
            }
        }
        float sum = HeadSum(v * v, tid); if (norm) v *= 1f / MathF.Sqrt(sum + s.Epsilon);
        if (mine) outp[c] = v;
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
    /// <summary>L2-normalize each length-<paramref name="D"/> head vector in place: x / sqrt(sum of its squares + <paramref name="epsilon"/>). Layout [seq,H,D].</summary>
    public void L2NormHeads(ArrayView1D<float, Stride1D.Dense> x, int rows, int D, float epsilon = 1e-6f) => L2NormHeads(x, rows, D, rows, 0, epsilon);

    /// <summary>The same for the first <paramref name="heads"/> head vectors of every token, where a token has <paramref name="width"/> values (q and k at the front of [q|k|v]); <paramref name="rows"/>: all of them, tokens x heads.</summary>
    public void L2NormHeads(ArrayView1D<float, Stride1D.Dense> x, int rows, int D, int heads, int width, float epsilon = 1e-6f)
    {
        if (D <= HeadGroup && HyperConnectionKernels.UseGroups(_accelerator))
        {
            _l2Group ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, int, int, int, float>(L2GroupImpl);
            _l2Group(new KernelConfig(rows, HeadGroup), x, D, heads, width, epsilon);
            return;
        }
        _l2 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, int, float>(L2Impl);
        _l2(rows, x, D, heads, width, epsilon);   // one thread per head vector
    }

    // GPU backends: a group per head vector instead of a thread (one decoded token has 16 or 32 of them: 16 threads over 128 values took 35 us on an RTX 2060)
    private const int HeadGroup = 128;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, int, int, int, float>? _l2Group;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>? _grmsGroup;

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

    private static void L2GroupImpl(ArrayView1D<float, Stride1D.Dense> x, int D, int heads, int width, float epsilon)
    {
        int tid = Group.IdxX, at = Grid.IdxX / heads * width + Grid.IdxX % heads * D + tid;
        float v = 0f;
        if (tid < D) v = x[at];
        float inv = 1f / MathF.Sqrt(HeadSum(v * v, tid) + epsilon);
        if (tid < D) x[at] = v * inv;
    }

    private static void GrmsGroupImpl(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int D, int sigmoid, float epsilon)
    {
        int tid = Group.IdxX, at = Grid.IdxX * D + tid;
        float v = 0f;
        if (tid < D) v = scan[at];
        float inv = 1f / MathF.Sqrt(HeadSum(v * v, tid) / D + epsilon);
        if (tid < D)
        {
            float g = z[at];
            float gate = (sigmoid != 0 ? 1f : g) / (1f + MathF.Exp(-g));
            outp[at] = v * inv * normW[tid] * gate;
        }
    }

    // the same for heads of whole warps, and the row of all heads rounded for the product behind it (FusedDequantMatMul.RowPairs.cs)
    private static void GrmsGroupRoundImpl(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, ArrayView<int> rounded, int D, int sigmoid, float epsilon)
    {
        int tid = Group.IdxX, at = Grid.IdxX * D + tid; float v = 0f; if (tid < D) v = scan[at]; float inv = 1f / MathF.Sqrt(HeadSum(v * v, tid) / D + epsilon); if (tid >= D) return;
        float g = z[at], gate = (sigmoid != 0 ? 1f : g) / (1f + MathF.Exp(-g)); v = v * inv * normW[tid] * gate; outp[at] = v; FusedDequantMatMul.RoundOne(v, rounded, at);
    }
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, float>? _grmsGroupRound;

    private static void L2Impl(Index1D idx, ArrayView1D<float, Stride1D.Dense> x, int D, int heads, int width, float epsilon)
    {
        int baseI = idx / heads * width + idx % heads * D;
        float s2 = 0f;
        for (int d = 0; d < D; d++) { float val = x[baseI + d]; s2 = float.MultiplyAddEstimate(val, val, s2); }
        float inv = 1f / MathF.Sqrt(s2 + epsilon);
        for (int d = 0; d < D; d++) x[baseI + d] = x[baseI + d] * inv;
    }

    // ── Gated RMSNorm: out[t, hv*D + d] = rmsnorm(scan[t,hv,:], normW) * silu(z[t, hv*D + d]).
    //    scan: [seq, numVHeads, D]; normW: [D]; z: [seq, numVHeads*D]; out: [seq, numVHeads*D]. One thread/head-vec.
    /// <summary>Gated RMSNorm per value-head: rmsnorm(scan_head, <paramref name="normW"/>[D], <paramref name="epsilon"/>) elementwise-×
    /// silu(<paramref name="z"/>_head). Produces [seq, numVHeads*D].</summary>
    public void GatedRmsNorm(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW,
        ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int rows, int D, bool sigmoidGate = false, float epsilon = 1e-6f)
        => GatedRmsNorm(scan, normW, z, outp, rows, D, sigmoidGate, epsilon, null);
    internal void GatedRmsNorm(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int rows, int D, bool sigmoidGate, float epsilon, FusedDequantMatMul.RoundedRow? also)
    {
        _grms ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, float>(GrmsImpl);
        // p[1]: the output gate. 0 = silu(z) (Qwen3-Next / qwen35), 1 = sigmoid(z) (Qwen4 / qwen4exp: llama.cpp
        // qwen4exp.cpp build_norm_gated, "the one numerical difference from Qwen3.5's GDN").
        if (D <= HeadGroup && HyperConnectionKernels.UseGroups(_accelerator))
        {
            if (also is { Pairs: true } to && D % 32 == 0)
            {
                (_grmsGroupRound ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, float>(GrmsGroupRoundImpl))(new KernelConfig(rows, HeadGroup), scan, normW, z, outp, to.To, D, sigmoidGate ? 1 : 0, epsilon); to.Done(); return;
            }
            _grmsGroup ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>(GrmsGroupImpl);
            _grmsGroup(new KernelConfig(rows, HeadGroup), scan, normW, z, outp, D, sigmoidGate ? 1 : 0, epsilon);
            return;
        }
        var p = new[] { D, sigmoidGate ? 1 : 0 };
        _grms(rows, scan, normW, z, outp, Params.Get(p), epsilon);   // one thread per (seq*numVHeads) head vector
    }

    private static void GrmsImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> scan,
        ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z,
        ArrayView1D<float, Stride1D.Dense> outp, ArrayView1D<int, Stride1D.Dense> p, float epsilon)
    {
        int D = p[0];
        float gMul = p[1] != 0 ? 0f : 1f;      // sigmoid gate: 1 * sig; silu gate: g * sig
        float gAdd = p[1] != 0 ? 1f : 0f;
        int baseI = idx * D;
        float s2 = 0f;
        for (int d = 0; d < D; d++) { float val = scan[baseI + d]; s2 = float.MultiplyAddEstimate(val, val, s2); }
        float inv = 1f / MathF.Sqrt(s2 / D + epsilon);
        for (int d = 0; d < D; d++)
        {
            float normed = scan[baseI + d] * inv * normW[d];
            float g = z[baseI + d];
            float gate = (g * gMul + gAdd) / (1f + MathF.Exp(-g));
            outp[baseI + d] = normed * gate;
        }
    }

    /// <summary>The other order (Dory 2.0): the gate first, then a norm over each <paramref name="D"/> neighbours. out = rmsnorm(<paramref name="scan"/> * silu(<paramref name="z"/>)) * <paramref name="normW"/>, which has a factor for
    /// each value of a token, <paramref name="groups"/> x D of them. <paramref name="rows"/>: all norms, tokens x groups.</summary>
    public void GateThenRmsNorm(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int rows, int D, int groups, float epsilon)
    {
        if (HyperConnectionKernels.UseGroups(_accelerator))
        {
            _gateNormGroup ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>(GateNormGroupImpl);
            _gateNormGroup(new KernelConfig(rows, HeadGroup), scan, normW, z, outp, D, groups, epsilon);
            return;
        }
        _gateNorm ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>(GateNormImpl);
        _gateNorm(rows, scan, normW, z, outp, D, groups, epsilon);
    }

    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>? _gateNormGroup;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>? _gateNorm;

    private static float Gated(float x, float g) => x * g / (1f + MathF.Exp(-g));

    private static void GateNormGroupImpl(ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int D, int groups, float epsilon)
    {
        int tid = Group.IdxX, at = Grid.IdxX * D, factor = Grid.IdxX % groups * D;
        float part = 0f;
        for (int d = tid; d < D; d += HeadGroup) { float v = Gated(scan[at + d], z[at + d]); part = float.MultiplyAddEstimate(v, v, part); }
        float inv = 1f / MathF.Sqrt(HeadSum(part, tid) / D + epsilon);
        for (int d = tid; d < D; d += HeadGroup) outp[at + d] = Gated(scan[at + d], z[at + d]) * inv * normW[factor + d];
    }

    private static void GateNormImpl(Index1D index, ArrayView1D<float, Stride1D.Dense> scan, ArrayView1D<float, Stride1D.Dense> normW, ArrayView1D<float, Stride1D.Dense> z, ArrayView1D<float, Stride1D.Dense> outp, int D, int groups, float epsilon)
    {
        int at = index * D, factor = index % groups * D;
        float sum = 0f;
        for (int d = 0; d < D; d++) { float v = Gated(scan[at + d], z[at + d]); sum = float.MultiplyAddEstimate(v, v, sum); }
        float inv = 1f / MathF.Sqrt(sum / D + epsilon);
        for (int d = 0; d < D; d++) outp[at + d] = Gated(scan[at + d], z[at + d]) * inv * normW[factor + d];
    }

    public void Dispose()
    {
        _params?.Dispose();
        _params = null;
    }
}
