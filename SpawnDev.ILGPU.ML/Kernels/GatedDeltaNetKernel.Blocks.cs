using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

// A prompt through the delta rule in blocks of 32 tokens (the block form of Yang et al., "Parallelizing Linear Transformers with the Delta Rule over Sequence Length", 2024, with Gated DeltaNet's fading). ScanGroupImpl waits for a sum over all
// key channels four times a token. MEASURED by Lore (RTX 2060, Qwen4 35B, 1,024 or 695 tokens): 12 ms a block of the model, a fifth of the prompt, for arithmetic of less than 1 ms. Over tokens t of a block with the state S before it,
// k_t, q_t the token's key and query, g_t what is left of the state after its fading, beta_t its gate, and F(j, t) = g_(j+1) ... g_t:
//   delta_t = beta_t (v_t - F(-1, t) S k_t - sum over j < t of F(j, t) (k_j . k_t) delta_j)        out_t = scale (F(-1, t) S q_t + sum over j <= t of F(j, t) (k_j . q_t) delta_j)
//   S'      = F(-1, last) S + sum over j of F(j, last) delta_j k_j
// So the state is read once and written once for 32 tokens. The products of the keys and queries among themselves are the same for every value head of a key head and come from a launch before, once for each key head: until 2026-12-31 each
// value head had its own, with the fading in them, which were three quarters of the time of Dory 2.0's scan (96 value heads on 8 key heads). beta and g of each token come from another small launch, and a third one brings both together for each value head.
public sealed partial class GatedDeltaNetKernel
{
    /// <summary>A/B: false = every prompt token by token (env GGUF_DELTA_BLOCKS=0).</summary>
    internal static bool Blocks = Environment.GetEnvironmentVariable("GGUF_DELTA_BLOCKS") != "0";
    /// <summary>From how many learning steps on (tokens times steps a token) the blocks are used. Few tokens stay on the scan: a token has the same bits alone and among up to eight.</summary>
    internal const int BlocksFrom = 24;
    /// <summary>What ran last: "blocks", or null for the scans token by token (tests).</summary>
    internal string? LastRoute;

    /// <summary>For the benchmark: 1 = only the launches for the heads, 2 = only the one for the state, 0 = all.</summary>
    internal static int OnlyLaunch;

    private const int BlockTokens = 32, BlockRows = 8, BlockPairs = 2 * BlockTokens * BlockTokens, BlockStride = BlockPairs + 3 * BlockTokens;
    /// <summary>The shape of a call. Tokens = learning steps: tokens times <see cref="Steps"/>.</summary>
    public struct BlockShape { public int Tokens, Steps, KHeads, KDim, VHeads, VDim, SideBySide, Width; public float Forget; }
    private MemoryBuffer1D<float, Stride1D.Dense>? _products, _rates, _pairs;
    private Action<KernelConfig, ArrayView<F4>, V, BlockShape>? _productsKernel;
    private Action<Index1D, V, V, V, V, V, BlockShape>? _ratesKernel;
    private Action<KernelConfig, V, V, V, BlockShape>? _pairsKernel;
    private Action<KernelConfig, ArrayView<F4>, V, V, V, BlockShape>? _blocksKernel, _twoKernel;
    // RTX 4070, 1,024 tokens: 96 heads with 64 keys x 32 values (Dory 2.0) 1.78 -> 1.12 ms; 16 heads of 128 x 128 (Qwen3.5 0.8B) 0.49 -> 0.53: too few groups for the card
    private const int TwoTokensKeys = 64;
    /// <summary>A/B: false = a thread a token, as in browsers (env GGUF_DELTA_TWO=0).</summary>
    internal static bool TwoTokens = Environment.GetEnvironmentVariable("GGUF_DELTA_TWO") != "0";

    private bool TryBlocks(V qkv, V a, V b, V ssmA, V ssmDt, V outp, V state, int seq, int numKHeads, int headKDim, int numVHeads, int headVDim, int sideBySide, float forget, int steps)
    {
        LastRoute = null; long tokens = (long)seq * steps;
        if (!Blocks || forget != 0f || tokens < BlocksFrom || headKDim > 128 || headKDim % 4 != 0 || headVDim % BlockRows != 0 || !HyperConnectionKernels.UseGroups(_accelerator) || (((IContiguousArrayView)qkv.BaseView).IndexInBytes & 15) != 0) return false;
        long blocks = (tokens + BlockTokens - 1) / BlockTokens, products = numKHeads * blocks * BlockPairs, pairs = numVHeads * blocks * BlockStride, rates = 2 * numVHeads * tokens; if (pairs > int.MaxValue || rates > int.MaxValue) return false;
        if (_pairs == null || _pairs.Length < pairs) { _pairs?.Dispose(); _pairs = _accelerator.Allocate1D<float>(pairs); }
        if (_products == null || _products.Length < products) { _products?.Dispose(); _products = _accelerator.Allocate1D<float>(products); }
        if (_rates == null || _rates.Length < rates) { _rates?.Dispose(); _rates = _accelerator.Allocate1D<float>(rates); }
        var shape = new BlockShape { Tokens = (int)tokens, Steps = steps, KHeads = numKHeads, KDim = headKDim, VHeads = numVHeads, VDim = headVDim, SideBySide = sideBySide, Width = (1 + steps) * numKHeads * headKDim + steps * numVHeads * headVDim, Forget = forget };
        var x4 = qkv.BaseView.SubView(0, (long)seq * shape.Width).Cast<F4>();
        if (OnlyLaunch != 2)
        {
            (_ratesKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, BlockShape>(RatesImpl))((int)(rates / 2), a, b, ssmA, ssmDt, _rates.View, shape);
            (_productsKernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, V, BlockShape>(ProductsImpl))(new KernelConfig((int)(numKHeads * blocks), BlockTokens), x4, _products.View, shape);
            (_pairsKernel ??= _accelerator.LoadStreamKernel<V, V, V, BlockShape>(PairsImpl))(new KernelConfig((int)(numVHeads * blocks), BlockTokens), _products.View, _rates.View, _pairs.View, shape);
        }
        if (OnlyLaunch != 1 && TwoTokens && headKDim <= TwoTokensKeys && headVDim % (2 * BlockRows) == 0 && _accelerator.MaxSharedMemoryPerGroup >= 24 * 1024)
            (_twoKernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, V, V, V, BlockShape>(TwoTokensImpl))(new KernelConfig(numVHeads * (headVDim / (2 * BlockRows)), BlockTokens), x4, _pairs.View, outp, state, shape);
        else if (OnlyLaunch != 1) (_blocksKernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, V, V, V, BlockShape>(BlocksImpl))(new KernelConfig(numVHeads * (headVDim / BlockRows), BlockTokens), x4, _pairs.View, outp, state, shape);
        LastRoute = "blocks"; return true;
    }

    // [head][learning step]: beta, and g, what is left of the head's state after the step's fading: only the first step of a token fades
    private static void RatesImpl(Index1D i, V a, V b, V ssmA, V ssmDt, V rates, BlockShape s)
    {
        int hv = i / s.Tokens, n = i - hv * s.Tokens, at = 2 * i;
        rates[at] = 1f / (1f + MathF.Exp(-b[n * s.VHeads + hv])); rates[at + 1] = n % s.Steps != 0 ? 1f : Left(a[n / s.Steps * s.VHeads + hv] + ssmDt[hv], ssmA[hv], 0f);
    }

    // For each key head and block: [0][j][t] = k_j . k_t and [1][j][t] = k_j . q_t for j <= t (q: the query of t's token). A thread is a t: it holds 16 channels of its own key and query and walks the keys of the tokens before it.
    private static void ProductsImpl(ArrayView<F4> x, V products, BlockShape s)
    {
        int t = Group.IdxX, blocks = (s.Tokens + BlockTokens - 1) / BlockTokens, kh = Grid.IdxX / blocks, first = (Grid.IdxX - kh * blocks) * BlockTokens, count = Math.Min(BlockTokens, s.Tokens - first), n = first + t;
        int quads = s.KDim / 4, heads = s.KHeads * quads, width = s.Width / 4, qAt = n / s.Steps * width + kh * quads, kAt = qAt + (1 + n % s.Steps) * heads; bool mine = t < count;
        var sums = SharedMemory.Allocate<float>(BlockPairs);      // a thread uses its own column only
        for (int j = 0; j < BlockTokens; j++) { sums[j * BlockTokens + t] = 0f; sums[BlockPairs / 2 + j * BlockTokens + t] = 0f; }
        for (int c = 0; c < quads; c += 4)
        {
            // a head of 12 channels has no fourth quad: its own numbers are 0 there, and the other side is read from a quad that exists
            int c1 = Math.Min(c + 1, quads - 1), c2 = Math.Min(c + 2, quads - 1), c3 = Math.Min(c + 3, quads - 1);
            F4 k0 = default, k1 = default, k2 = default, k3 = default, q0 = default, q1 = default, q2 = default, q3 = default;
            if (mine)
            {
                k0 = x[kAt + c]; q0 = x[qAt + c]; if (c + 1 < quads) { k1 = x[kAt + c1]; q1 = x[qAt + c1]; }
                if (c + 2 < quads) { k2 = x[kAt + c2]; q2 = x[qAt + c2]; } if (c + 3 < quads) { k3 = x[kAt + c3]; q3 = x[qAt + c3]; }
            }
            for (int j = 0; j < count; j++)
                if (mine && j <= t)
                {
                    int m = first + j, from = m / s.Steps * width + (1 + m % s.Steps) * heads + kh * quads, to = j * BlockTokens + t; F4 a = x[from + c], b = x[from + c1], d = x[from + c2], e = x[from + c3];
                    float kk = sums[to], kq = sums[BlockPairs / 2 + to];
                    kk = float.MultiplyAddEstimate(a.A, k0.A, kk); kk = float.MultiplyAddEstimate(a.B, k0.B, kk); kk = float.MultiplyAddEstimate(a.C, k0.C, kk); kk = float.MultiplyAddEstimate(a.D, k0.D, kk);
                    kk = float.MultiplyAddEstimate(b.A, k1.A, kk); kk = float.MultiplyAddEstimate(b.B, k1.B, kk); kk = float.MultiplyAddEstimate(b.C, k1.C, kk); kk = float.MultiplyAddEstimate(b.D, k1.D, kk);
                    kk = float.MultiplyAddEstimate(d.A, k2.A, kk); kk = float.MultiplyAddEstimate(d.B, k2.B, kk); kk = float.MultiplyAddEstimate(d.C, k2.C, kk); kk = float.MultiplyAddEstimate(d.D, k2.D, kk);
                    kk = float.MultiplyAddEstimate(e.A, k3.A, kk); kk = float.MultiplyAddEstimate(e.B, k3.B, kk); kk = float.MultiplyAddEstimate(e.C, k3.C, kk); kk = float.MultiplyAddEstimate(e.D, k3.D, kk);
                    kq = float.MultiplyAddEstimate(a.A, q0.A, kq); kq = float.MultiplyAddEstimate(a.B, q0.B, kq); kq = float.MultiplyAddEstimate(a.C, q0.C, kq); kq = float.MultiplyAddEstimate(a.D, q0.D, kq);
                    kq = float.MultiplyAddEstimate(b.A, q1.A, kq); kq = float.MultiplyAddEstimate(b.B, q1.B, kq); kq = float.MultiplyAddEstimate(b.C, q1.C, kq); kq = float.MultiplyAddEstimate(b.D, q1.D, kq);
                    kq = float.MultiplyAddEstimate(d.A, q2.A, kq); kq = float.MultiplyAddEstimate(d.B, q2.B, kq); kq = float.MultiplyAddEstimate(d.C, q2.C, kq); kq = float.MultiplyAddEstimate(d.D, q2.D, kq);
                    kq = float.MultiplyAddEstimate(e.A, q3.A, kq); kq = float.MultiplyAddEstimate(e.B, q3.B, kq); kq = float.MultiplyAddEstimate(e.C, q3.C, kq); kq = float.MultiplyAddEstimate(e.D, q3.D, kq);
                    sums[to] = kk; sums[BlockPairs / 2 + to] = kq;
                }
        }
        int into = Grid.IdxX * BlockPairs;
        for (int j = 0; j < BlockTokens; j++) { products[into + j * BlockTokens + t] = sums[j * BlockTokens + t]; products[into + BlockPairs / 2 + j * BlockTokens + t] = sums[BlockPairs / 2 + j * BlockTokens + t]; }
    }

    // For each value head and block: the products of its key head times F(j, t), 0 where there is none; then beta_t, F(-1, t) and F(t, last), 32 of each.
    private static void PairsImpl(V products, V rates, V pairs, BlockShape s)
    {
        int t = Group.IdxX, blocks = (s.Tokens + BlockTokens - 1) / BlockTokens, hv = Grid.IdxX / blocks, block = Grid.IdxX - hv * blocks, first = block * BlockTokens, count = Math.Min(BlockTokens, s.Tokens - first);
        int from = (hv / s.SideBySide % s.KHeads * blocks + block) * BlockPairs + t, to = Grid.IdxX * BlockStride + t, rateAt = 2 * (hv * s.Tokens + first); bool mine = t < count; float fades = 1f, left = 1f;
        for (int j = BlockTokens - 1; j >= 0; j--)
        {
            float kk = 0f, kq = 0f, g = 1f; if (j < count) g = rates[rateAt + 2 * j + 1];
            if (mine && j <= t) { kk = fades * products[from + j * BlockTokens]; kq = fades * products[from + BlockPairs / 2 + j * BlockTokens]; fades *= g; }
            if (j > t) left *= g;
            pairs[to + j * BlockTokens] = kk; pairs[to + BlockPairs / 2 + j * BlockTokens] = kq;
        }
        float beta = 0f; if (mine) beta = rates[rateAt + 2 * t];
        pairs[to + BlockPairs] = beta; pairs[to + BlockPairs + BlockTokens] = fades; pairs[to + BlockPairs + 2 * BlockTokens] = left;
    }

    // Eight rows of one head's state in shared memory, four channels in one load (single numbers: 6 % slower through CUDA, 16 to 22 % through OpenCL, RTX 2060), a thread a token of the block; then a thread four channels of the keys, with half of the rows where there are few channels.
    // A prompt's 1,024 tokens are one long chain in each group, and a card has more cores than a small model has groups: what counts is how often a group WAITS for the card's memory. MEASURED 2026-12-31 (RTX 4070, Qwen3.5 0.8B, 256 groups): 1.06 ms a layer with one load after another,
    // 96 waits a block; twice the heads took no longer. So loads are sent off several at a time: four quads of a key and its query, eight of the products (into shared memory), four keys. The order of the sums is unchanged, and with it every bit.
    private static void BlocksImpl(ArrayView<F4> x, V pairs, V outp, V state, BlockShape s)
    {
        int tid = Group.IdxX, slices = s.VDim / BlockRows, hv = Grid.IdxX / slices, vd = Grid.IdxX % slices * BlockRows, kh = hv / s.SideBySide % s.KHeads, K = s.KDim, quads = K / 4, heads = s.KHeads * quads, width = s.Width / 4;
        int blocks = (s.Tokens + BlockTokens - 1) / BlockTokens, stateAt = (hv * s.VDim + vd) * K; float scale = 1f / MathF.Sqrt(K);
        bool all8 = quads > BlockTokens / 2; int half = all8 ? 0 : tid / quads, quad = all8 ? tid : tid - half * quads; bool learns = all8 ? tid < quads : half < 2;      // whose turn it is behind a block: quad = its channels, half = its rows, where a thread has only four
        var S = SharedMemory.Allocate<F4>(BlockRows * 32); var D = SharedMemory.Allocate<F4>(BlockRows / 4 * BlockTokens);      // S [row][four channels], D [token][four rows]
        var P = SharedMemory.Allocate<float>(BlockPairs); var left = SharedMemory.Allocate<float>(BlockTokens);      // the block's products as in pairs, a thread its column; F(t, last)
        for (int e = tid; e < BlockRows * quads; e += BlockTokens) { int from = stateAt + 4 * e; F4 v; v.A = state[from]; v.B = state[from + 1]; v.C = state[from + 2]; v.D = state[from + 3]; S[e] = v; }
        Group.Barrier();
        for (int block = 0; block < blocks; block++)
        {
            int first = block * BlockTokens, n = first + tid, count = Math.Min(BlockTokens, s.Tokens - first), pairAt = (hv * blocks + block) * BlockStride, rates = pairAt + BlockPairs, token = n / s.Steps, step = n % s.Steps; bool mine = tid < count, writes = mine && step == s.Steps - 1;
            float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f, p4 = 0f, p5 = 0f, p6 = 0f, p7 = 0f;
            float o0 = 0f, o1 = 0f, o2 = 0f, o3 = 0f, o4 = 0f, o5 = 0f, o6 = 0f, o7 = 0f;
            float beta = pairs[rates + tid], fades = pairs[rates + BlockTokens + tid], lasts = pairs[rates + 2 * BlockTokens + tid];
            for (int j = 0; j < BlockTokens; j += 8)
            {
                int from = pairAt + j * BlockTokens + tid, to = j * BlockTokens + tid;
                float k0 = pairs[from + 0 * BlockTokens], k1 = pairs[from + 1 * BlockTokens], k2 = pairs[from + 2 * BlockTokens], k3 = pairs[from + 3 * BlockTokens], k4 = pairs[from + 4 * BlockTokens], k5 = pairs[from + 5 * BlockTokens], k6 = pairs[from + 6 * BlockTokens], k7 = pairs[from + 7 * BlockTokens];
                float q0 = pairs[from + BlockPairs / 2 + 0 * BlockTokens], q1 = pairs[from + BlockPairs / 2 + 1 * BlockTokens], q2 = pairs[from + BlockPairs / 2 + 2 * BlockTokens], q3 = pairs[from + BlockPairs / 2 + 3 * BlockTokens], q4 = pairs[from + BlockPairs / 2 + 4 * BlockTokens], q5 = pairs[from + BlockPairs / 2 + 5 * BlockTokens], q6 = pairs[from + BlockPairs / 2 + 6 * BlockTokens], q7 = pairs[from + BlockPairs / 2 + 7 * BlockTokens];
                P[to + 0 * BlockTokens] = k0; P[to + 1 * BlockTokens] = k1; P[to + 2 * BlockTokens] = k2; P[to + 3 * BlockTokens] = k3; P[to + 4 * BlockTokens] = k4; P[to + 5 * BlockTokens] = k5; P[to + 6 * BlockTokens] = k6; P[to + 7 * BlockTokens] = k7;
                P[to + BlockPairs / 2 + 0 * BlockTokens] = q0; P[to + BlockPairs / 2 + 1 * BlockTokens] = q1; P[to + BlockPairs / 2 + 2 * BlockTokens] = q2; P[to + BlockPairs / 2 + 3 * BlockTokens] = q3; P[to + BlockPairs / 2 + 4 * BlockTokens] = q4; P[to + BlockPairs / 2 + 5 * BlockTokens] = q5; P[to + BlockPairs / 2 + 6 * BlockTokens] = q6; P[to + BlockPairs / 2 + 7 * BlockTokens] = q7;
            }
            left[tid] = lasts;
            if (mine)
            {
                int qAt = token * width + kh * quads, kAt = qAt + (1 + step) * heads, c = 0;
                for (; c + 4 <= quads; c += 4)
                {
                    F4 k0 = x[kAt + c + 0], q0 = x[qAt + c + 0], k1 = x[kAt + c + 1], q1 = x[qAt + c + 1], k2 = x[kAt + c + 2], q2 = x[qAt + c + 2], k3 = x[kAt + c + 3], q3 = x[qAt + c + 3];
                    Row(S[0 * quads + c + 0], k0, q0, ref p0, ref o0); Row(S[1 * quads + c + 0], k0, q0, ref p1, ref o1); Row(S[2 * quads + c + 0], k0, q0, ref p2, ref o2); Row(S[3 * quads + c + 0], k0, q0, ref p3, ref o3); Row(S[4 * quads + c + 0], k0, q0, ref p4, ref o4); Row(S[5 * quads + c + 0], k0, q0, ref p5, ref o5); Row(S[6 * quads + c + 0], k0, q0, ref p6, ref o6); Row(S[7 * quads + c + 0], k0, q0, ref p7, ref o7);
                    Row(S[0 * quads + c + 1], k1, q1, ref p0, ref o0); Row(S[1 * quads + c + 1], k1, q1, ref p1, ref o1); Row(S[2 * quads + c + 1], k1, q1, ref p2, ref o2); Row(S[3 * quads + c + 1], k1, q1, ref p3, ref o3); Row(S[4 * quads + c + 1], k1, q1, ref p4, ref o4); Row(S[5 * quads + c + 1], k1, q1, ref p5, ref o5); Row(S[6 * quads + c + 1], k1, q1, ref p6, ref o6); Row(S[7 * quads + c + 1], k1, q1, ref p7, ref o7);
                    Row(S[0 * quads + c + 2], k2, q2, ref p0, ref o0); Row(S[1 * quads + c + 2], k2, q2, ref p1, ref o1); Row(S[2 * quads + c + 2], k2, q2, ref p2, ref o2); Row(S[3 * quads + c + 2], k2, q2, ref p3, ref o3); Row(S[4 * quads + c + 2], k2, q2, ref p4, ref o4); Row(S[5 * quads + c + 2], k2, q2, ref p5, ref o5); Row(S[6 * quads + c + 2], k2, q2, ref p6, ref o6); Row(S[7 * quads + c + 2], k2, q2, ref p7, ref o7);
                    Row(S[0 * quads + c + 3], k3, q3, ref p0, ref o0); Row(S[1 * quads + c + 3], k3, q3, ref p1, ref o1); Row(S[2 * quads + c + 3], k3, q3, ref p2, ref o2); Row(S[3 * quads + c + 3], k3, q3, ref p3, ref o3); Row(S[4 * quads + c + 3], k3, q3, ref p4, ref o4); Row(S[5 * quads + c + 3], k3, q3, ref p5, ref o5); Row(S[6 * quads + c + 3], k3, q3, ref p6, ref o6); Row(S[7 * quads + c + 3], k3, q3, ref p7, ref o7);
                }
                for (; c < quads; c++)
                {
                    F4 k = x[kAt + c], q = x[qAt + c];
                    Row(S[0 * quads + c], k, q, ref p0, ref o0); Row(S[1 * quads + c], k, q, ref p1, ref o1); Row(S[2 * quads + c], k, q, ref p2, ref o2); Row(S[3 * quads + c], k, q, ref p3, ref o3); Row(S[4 * quads + c], k, q, ref p4, ref o4); Row(S[5 * quads + c], k, q, ref p5, ref o5); Row(S[6 * quads + c], k, q, ref p6, ref o6); Row(S[7 * quads + c], k, q, ref p7, ref o7);
                }
                p0 *= fades; o0 *= fades; p1 *= fades; o1 *= fades; p2 *= fades; o2 *= fades; p3 *= fades; o3 *= fades; p4 *= fades; o4 *= fades; p5 *= fades; o5 *= fades; p6 *= fades; o6 *= fades; p7 *= fades; o7 *= fades;
                int vAt = token * width + (1 + s.Steps) * heads + ((step * s.VHeads + hv) * s.VDim + vd) / 4; F4 v0 = x[vAt], v1 = x[vAt + 1];
                p0 = v0.A - p0; p1 = v0.B - p1; p2 = v0.C - p2; p3 = v0.D - p3; p4 = v1.A - p4; p5 = v1.B - p5; p6 = v1.C - p6; p7 = v1.D - p7;
            }
            for (int j = 0; j < count; j++)
            {
                if (tid == j) { F4 d; d.A = p0 * beta; d.B = p1 * beta; d.C = p2 * beta; d.D = p3 * beta; D[2 * j] = d; d.A = p4 * beta; d.B = p5 * beta; d.C = p6 * beta; d.D = p7 * beta; D[2 * j + 1] = d; }
                Group.Barrier();
                if (mine && tid >= j)
                {
                    float kk = -P[j * BlockTokens + tid], kq = P[BlockPairs / 2 + j * BlockTokens + tid]; F4 d = D[2 * j], e = D[2 * j + 1];
                    p0 = float.MultiplyAddEstimate(kk, d.A, p0); o0 = float.MultiplyAddEstimate(kq, d.A, o0); p1 = float.MultiplyAddEstimate(kk, d.B, p1); o1 = float.MultiplyAddEstimate(kq, d.B, o1); p2 = float.MultiplyAddEstimate(kk, d.C, p2); o2 = float.MultiplyAddEstimate(kq, d.C, o2); p3 = float.MultiplyAddEstimate(kk, d.D, p3); o3 = float.MultiplyAddEstimate(kq, d.D, o3);
                    p4 = float.MultiplyAddEstimate(kk, e.A, p4); o4 = float.MultiplyAddEstimate(kq, e.A, o4); p5 = float.MultiplyAddEstimate(kk, e.B, p5); o5 = float.MultiplyAddEstimate(kq, e.B, o5); p6 = float.MultiplyAddEstimate(kk, e.C, p6); o6 = float.MultiplyAddEstimate(kq, e.C, o6); p7 = float.MultiplyAddEstimate(kk, e.D, p7); o7 = float.MultiplyAddEstimate(kq, e.D, o7);
                }
                Group.Barrier();
            }
            if (writes)
            {
                int to = (token * s.VHeads + hv) * s.VDim + vd; outp[to + 0] = o0 * scale; outp[to + 1] = o1 * scale; outp[to + 2] = o2 * scale; outp[to + 3] = o3 * scale; outp[to + 4] = o4 * scale; outp[to + 5] = o5 * scale; outp[to + 6] = o6 * scale; outp[to + 7] = o7 * scale;
            }
            // the state behind the block
            if (learns)
            {
                int at = 4 * half * quads + quad, j = 0; float all = pairs[rates + BlockTokens + count - 1]; F4 s4 = default, s5 = default, s6 = default, s7 = default;
                F4 s0 = Times(S[at + 0 * quads], all), s1 = Times(S[at + 1 * quads], all), s2 = Times(S[at + 2 * quads], all), s3 = Times(S[at + 3 * quads], all);
                if (all8) { s4 = Times(S[at + 4 * quads], all); s5 = Times(S[at + 5 * quads], all); s6 = Times(S[at + 6 * quads], all); s7 = Times(S[at + 7 * quads], all); }
                for (; j + 4 <= count; j += 4)
                {
                    int m = first + j; F4 k0 = x[KeyAt(m + 0, s.Steps, width, heads) + kh * quads + quad], k1 = x[KeyAt(m + 1, s.Steps, width, heads) + kh * quads + quad], k2 = x[KeyAt(m + 2, s.Steps, width, heads) + kh * quads + quad], k3 = x[KeyAt(m + 3, s.Steps, width, heads) + kh * quads + quad];
                    k0 = Times(k0, left[j + 0]); k1 = Times(k1, left[j + 1]); k2 = Times(k2, left[j + 2]); k3 = Times(k3, left[j + 3]);
                    { F4 d = D[2 * (j + 0) + half]; Learn(ref s0, d.A, k0); Learn(ref s1, d.B, k0); Learn(ref s2, d.C, k0); Learn(ref s3, d.D, k0); }
                    { F4 d = D[2 * (j + 1) + half]; Learn(ref s0, d.A, k1); Learn(ref s1, d.B, k1); Learn(ref s2, d.C, k1); Learn(ref s3, d.D, k1); }
                    { F4 d = D[2 * (j + 2) + half]; Learn(ref s0, d.A, k2); Learn(ref s1, d.B, k2); Learn(ref s2, d.C, k2); Learn(ref s3, d.D, k2); }
                    { F4 d = D[2 * (j + 3) + half]; Learn(ref s0, d.A, k3); Learn(ref s1, d.B, k3); Learn(ref s2, d.C, k3); Learn(ref s3, d.D, k3); }
                    if (all8)
                    {
                        { F4 e = D[2 * (j + 0) + 1]; Learn(ref s4, e.A, k0); Learn(ref s5, e.B, k0); Learn(ref s6, e.C, k0); Learn(ref s7, e.D, k0); }
                        { F4 e = D[2 * (j + 1) + 1]; Learn(ref s4, e.A, k1); Learn(ref s5, e.B, k1); Learn(ref s6, e.C, k1); Learn(ref s7, e.D, k1); }
                        { F4 e = D[2 * (j + 2) + 1]; Learn(ref s4, e.A, k2); Learn(ref s5, e.B, k2); Learn(ref s6, e.C, k2); Learn(ref s7, e.D, k2); }
                        { F4 e = D[2 * (j + 3) + 1]; Learn(ref s4, e.A, k3); Learn(ref s5, e.B, k3); Learn(ref s6, e.C, k3); Learn(ref s7, e.D, k3); }
                    }
                }
                for (; j < count; j++)
                {
                    F4 k = Times(x[KeyAt(first + j, s.Steps, width, heads) + kh * quads + quad], left[j]);
                    { F4 d = D[2 * (j) + half]; Learn(ref s0, d.A, k); Learn(ref s1, d.B, k); Learn(ref s2, d.C, k); Learn(ref s3, d.D, k); }
                    if (all8)
                    {
                        { F4 e = D[2 * (j) + 1]; Learn(ref s4, e.A, k); Learn(ref s5, e.B, k); Learn(ref s6, e.C, k); Learn(ref s7, e.D, k); }
                    }
                }
                S[at + 0 * quads] = s0; S[at + 1 * quads] = s1; S[at + 2 * quads] = s2; S[at + 3 * quads] = s3;
                if (all8) { S[at + 4 * quads] = s4; S[at + 5 * quads] = s5; S[at + 6 * quads] = s6; S[at + 7 * quads] = s7; }
            }
            Group.Barrier();
        }
        for (int e = tid; e < BlockRows * quads; e += BlockTokens) { int to = stateAt + 4 * e; F4 v = S[e]; state[to] = v.A; state[to + 1] = v.B; state[to + 2] = v.C; state[to + 3] = v.D; }
    }

    // BlocksImpl for cards with more shared memory than WebGPU promises: 16 threads have two tokens each and eight rows of the state, the other 16 the next eight rows. A load of the state serves two tokens, and a wait of the token loop 16 rows.
    private static void TwoTokensImpl(ArrayView<F4> x, V pairs, V outp, V state, BlockShape s)
    {
        const int Half = BlockTokens / 2; int tid = Group.IdxX, set = tid / Half, lane = tid - set * Half, slices = s.VDim / (2 * BlockRows), hv = Grid.IdxX / slices, rows = Grid.IdxX % slices * 2 * BlockRows, vd = rows + set * BlockRows, kh = hv / s.SideBySide % s.KHeads, K = s.KDim, quads = K / 4, heads = s.KHeads * quads, width = s.Width / 4;
        int blocks = (s.Tokens + BlockTokens - 1) / BlockTokens, stateAt = (hv * s.VDim + rows) * K, own = set * BlockRows * quads, ownD = set * 2 * BlockTokens; float scale = 1f / MathF.Sqrt(K);
        bool wide = quads > Half; int parts = wide ? 2 : tid < 2 * quads ? 1 : 0;      // behind a block a thread has four channels: of all 16 rows, or of eight where there are few channels
        var S = SharedMemory.Allocate<F4>(2 * BlockRows * 32); var D = SharedMemory.Allocate<F4>(4 * BlockTokens); var P = SharedMemory.Allocate<float>(BlockPairs); var left = SharedMemory.Allocate<float>(BlockTokens);
        for (int e = tid; e < 2 * BlockRows * quads; e += BlockTokens) { int from = stateAt + 4 * e; F4 v; v.A = state[from]; v.B = state[from + 1]; v.C = state[from + 2]; v.D = state[from + 3]; S[e] = v; }
        Group.Barrier();
        for (int block = 0; block < blocks; block++)
        {
            int first = block * BlockTokens, count = Math.Min(BlockTokens, s.Tokens - first), pairAt = (hv * blocks + block) * BlockStride, rates = pairAt + BlockPairs, t1 = lane + Half;
            int n = first + Math.Min(lane, count - 1), m = first + Math.Min(t1, count - 1);      // a token that there is not: the last one's numbers, and nothing is kept of them
            float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f, p4 = 0f, p5 = 0f, p6 = 0f, p7 = 0f, o0 = 0f, o1 = 0f, o2 = 0f, o3 = 0f, o4 = 0f, o5 = 0f, o6 = 0f, o7 = 0f;
            float u0 = 0f, u1 = 0f, u2 = 0f, u3 = 0f, u4 = 0f, u5 = 0f, u6 = 0f, u7 = 0f, y0 = 0f, y1 = 0f, y2 = 0f, y3 = 0f, y4 = 0f, y5 = 0f, y6 = 0f, y7 = 0f;
            float beta = pairs[rates + lane], fades = pairs[rates + BlockTokens + lane], beta1 = pairs[rates + t1], fades1 = pairs[rates + BlockTokens + t1], lasts = pairs[rates + 2 * BlockTokens + tid];
            for (int j = 0; j < BlockTokens; j += 8)
            {
                int from = pairAt + j * BlockTokens + tid, to = j * BlockTokens + tid;
                float k0 = pairs[from + 0 * BlockTokens], k1 = pairs[from + 1 * BlockTokens], k2 = pairs[from + 2 * BlockTokens], k3 = pairs[from + 3 * BlockTokens], k4 = pairs[from + 4 * BlockTokens], k5 = pairs[from + 5 * BlockTokens], k6 = pairs[from + 6 * BlockTokens], k7 = pairs[from + 7 * BlockTokens];
                float q0 = pairs[from + BlockPairs / 2 + 0 * BlockTokens], q1 = pairs[from + BlockPairs / 2 + 1 * BlockTokens], q2 = pairs[from + BlockPairs / 2 + 2 * BlockTokens], q3 = pairs[from + BlockPairs / 2 + 3 * BlockTokens], q4 = pairs[from + BlockPairs / 2 + 4 * BlockTokens], q5 = pairs[from + BlockPairs / 2 + 5 * BlockTokens], q6 = pairs[from + BlockPairs / 2 + 6 * BlockTokens], q7 = pairs[from + BlockPairs / 2 + 7 * BlockTokens];
                P[to + 0 * BlockTokens] = k0; P[to + 1 * BlockTokens] = k1; P[to + 2 * BlockTokens] = k2; P[to + 3 * BlockTokens] = k3; P[to + 4 * BlockTokens] = k4; P[to + 5 * BlockTokens] = k5; P[to + 6 * BlockTokens] = k6; P[to + 7 * BlockTokens] = k7;
                P[to + BlockPairs / 2 + 0 * BlockTokens] = q0; P[to + BlockPairs / 2 + 1 * BlockTokens] = q1; P[to + BlockPairs / 2 + 2 * BlockTokens] = q2; P[to + BlockPairs / 2 + 3 * BlockTokens] = q3; P[to + BlockPairs / 2 + 4 * BlockTokens] = q4; P[to + BlockPairs / 2 + 5 * BlockTokens] = q5; P[to + BlockPairs / 2 + 6 * BlockTokens] = q6; P[to + BlockPairs / 2 + 7 * BlockTokens] = q7;
            }
            left[tid] = lasts;
            int qAt = n / s.Steps * width + kh * quads, kAt = KeyAt(n, s.Steps, width, heads) + kh * quads, qAt1 = m / s.Steps * width + kh * quads, kAt1 = KeyAt(m, s.Steps, width, heads) + kh * quads, c = 0;
            for (; c + 4 <= quads; c += 4)
            {
                F4 k0 = x[kAt + c + 0], q0 = x[qAt + c + 0], l0 = x[kAt1 + c + 0], z0 = x[qAt1 + c + 0], k1 = x[kAt + c + 1], q1 = x[qAt + c + 1], l1 = x[kAt1 + c + 1], z1 = x[qAt1 + c + 1], k2 = x[kAt + c + 2], q2 = x[qAt + c + 2], l2 = x[kAt1 + c + 2], z2 = x[qAt1 + c + 2], k3 = x[kAt + c + 3], q3 = x[qAt + c + 3], l3 = x[kAt1 + c + 3], z3 = x[qAt1 + c + 3];
                { F4 a = S[own + 0 * quads + c + 0]; Row(a, k0, q0, ref p0, ref o0); Row(a, l0, z0, ref u0, ref y0); } { F4 a = S[own + 1 * quads + c + 0]; Row(a, k0, q0, ref p1, ref o1); Row(a, l0, z0, ref u1, ref y1); } { F4 a = S[own + 2 * quads + c + 0]; Row(a, k0, q0, ref p2, ref o2); Row(a, l0, z0, ref u2, ref y2); } { F4 a = S[own + 3 * quads + c + 0]; Row(a, k0, q0, ref p3, ref o3); Row(a, l0, z0, ref u3, ref y3); } { F4 a = S[own + 4 * quads + c + 0]; Row(a, k0, q0, ref p4, ref o4); Row(a, l0, z0, ref u4, ref y4); } { F4 a = S[own + 5 * quads + c + 0]; Row(a, k0, q0, ref p5, ref o5); Row(a, l0, z0, ref u5, ref y5); } { F4 a = S[own + 6 * quads + c + 0]; Row(a, k0, q0, ref p6, ref o6); Row(a, l0, z0, ref u6, ref y6); } { F4 a = S[own + 7 * quads + c + 0]; Row(a, k0, q0, ref p7, ref o7); Row(a, l0, z0, ref u7, ref y7); }
                { F4 a = S[own + 0 * quads + c + 1]; Row(a, k1, q1, ref p0, ref o0); Row(a, l1, z1, ref u0, ref y0); } { F4 a = S[own + 1 * quads + c + 1]; Row(a, k1, q1, ref p1, ref o1); Row(a, l1, z1, ref u1, ref y1); } { F4 a = S[own + 2 * quads + c + 1]; Row(a, k1, q1, ref p2, ref o2); Row(a, l1, z1, ref u2, ref y2); } { F4 a = S[own + 3 * quads + c + 1]; Row(a, k1, q1, ref p3, ref o3); Row(a, l1, z1, ref u3, ref y3); } { F4 a = S[own + 4 * quads + c + 1]; Row(a, k1, q1, ref p4, ref o4); Row(a, l1, z1, ref u4, ref y4); } { F4 a = S[own + 5 * quads + c + 1]; Row(a, k1, q1, ref p5, ref o5); Row(a, l1, z1, ref u5, ref y5); } { F4 a = S[own + 6 * quads + c + 1]; Row(a, k1, q1, ref p6, ref o6); Row(a, l1, z1, ref u6, ref y6); } { F4 a = S[own + 7 * quads + c + 1]; Row(a, k1, q1, ref p7, ref o7); Row(a, l1, z1, ref u7, ref y7); }
                { F4 a = S[own + 0 * quads + c + 2]; Row(a, k2, q2, ref p0, ref o0); Row(a, l2, z2, ref u0, ref y0); } { F4 a = S[own + 1 * quads + c + 2]; Row(a, k2, q2, ref p1, ref o1); Row(a, l2, z2, ref u1, ref y1); } { F4 a = S[own + 2 * quads + c + 2]; Row(a, k2, q2, ref p2, ref o2); Row(a, l2, z2, ref u2, ref y2); } { F4 a = S[own + 3 * quads + c + 2]; Row(a, k2, q2, ref p3, ref o3); Row(a, l2, z2, ref u3, ref y3); } { F4 a = S[own + 4 * quads + c + 2]; Row(a, k2, q2, ref p4, ref o4); Row(a, l2, z2, ref u4, ref y4); } { F4 a = S[own + 5 * quads + c + 2]; Row(a, k2, q2, ref p5, ref o5); Row(a, l2, z2, ref u5, ref y5); } { F4 a = S[own + 6 * quads + c + 2]; Row(a, k2, q2, ref p6, ref o6); Row(a, l2, z2, ref u6, ref y6); } { F4 a = S[own + 7 * quads + c + 2]; Row(a, k2, q2, ref p7, ref o7); Row(a, l2, z2, ref u7, ref y7); }
                { F4 a = S[own + 0 * quads + c + 3]; Row(a, k3, q3, ref p0, ref o0); Row(a, l3, z3, ref u0, ref y0); } { F4 a = S[own + 1 * quads + c + 3]; Row(a, k3, q3, ref p1, ref o1); Row(a, l3, z3, ref u1, ref y1); } { F4 a = S[own + 2 * quads + c + 3]; Row(a, k3, q3, ref p2, ref o2); Row(a, l3, z3, ref u2, ref y2); } { F4 a = S[own + 3 * quads + c + 3]; Row(a, k3, q3, ref p3, ref o3); Row(a, l3, z3, ref u3, ref y3); } { F4 a = S[own + 4 * quads + c + 3]; Row(a, k3, q3, ref p4, ref o4); Row(a, l3, z3, ref u4, ref y4); } { F4 a = S[own + 5 * quads + c + 3]; Row(a, k3, q3, ref p5, ref o5); Row(a, l3, z3, ref u5, ref y5); } { F4 a = S[own + 6 * quads + c + 3]; Row(a, k3, q3, ref p6, ref o6); Row(a, l3, z3, ref u6, ref y6); } { F4 a = S[own + 7 * quads + c + 3]; Row(a, k3, q3, ref p7, ref o7); Row(a, l3, z3, ref u7, ref y7); }
            }
            for (; c < quads; c++)
            {
                F4 k = x[kAt + c], q = x[qAt + c], l = x[kAt1 + c], z = x[qAt1 + c];
                { F4 a = S[own + 0 * quads + c]; Row(a, k, q, ref p0, ref o0); Row(a, l, z, ref u0, ref y0); } { F4 a = S[own + 1 * quads + c]; Row(a, k, q, ref p1, ref o1); Row(a, l, z, ref u1, ref y1); } { F4 a = S[own + 2 * quads + c]; Row(a, k, q, ref p2, ref o2); Row(a, l, z, ref u2, ref y2); } { F4 a = S[own + 3 * quads + c]; Row(a, k, q, ref p3, ref o3); Row(a, l, z, ref u3, ref y3); } { F4 a = S[own + 4 * quads + c]; Row(a, k, q, ref p4, ref o4); Row(a, l, z, ref u4, ref y4); } { F4 a = S[own + 5 * quads + c]; Row(a, k, q, ref p5, ref o5); Row(a, l, z, ref u5, ref y5); } { F4 a = S[own + 6 * quads + c]; Row(a, k, q, ref p6, ref o6); Row(a, l, z, ref u6, ref y6); } { F4 a = S[own + 7 * quads + c]; Row(a, k, q, ref p7, ref o7); Row(a, l, z, ref u7, ref y7); }
            }
            {
                int vAt = n / s.Steps * width + (1 + s.Steps) * heads + ((n % s.Steps * s.VHeads + hv) * s.VDim + vd) / 4; F4 v0 = x[vAt], v1 = x[vAt + 1];
                p0 = v0.A - p0 * fades; o0 *= fades; p1 = v0.B - p1 * fades; o1 *= fades; p2 = v0.C - p2 * fades; o2 *= fades; p3 = v0.D - p3 * fades; o3 *= fades; p4 = v1.A - p4 * fades; o4 *= fades; p5 = v1.B - p5 * fades; o5 *= fades; p6 = v1.C - p6 * fades; o6 *= fades; p7 = v1.D - p7 * fades; o7 *= fades;
            }
            {
                int vAt = m / s.Steps * width + (1 + s.Steps) * heads + ((m % s.Steps * s.VHeads + hv) * s.VDim + vd) / 4; F4 g0 = x[vAt], g1 = x[vAt + 1];
                u0 = g0.A - u0 * fades1; y0 *= fades1; u1 = g0.B - u1 * fades1; y1 *= fades1; u2 = g0.C - u2 * fades1; y2 *= fades1; u3 = g0.D - u3 * fades1; y3 *= fades1; u4 = g1.A - u4 * fades1; y4 *= fades1; u5 = g1.B - u5 * fades1; y5 *= fades1; u6 = g1.C - u6 * fades1; y6 *= fades1; u7 = g1.D - u7 * fades1; y7 *= fades1;
            }
            int near = Math.Min(Half, count);
            for (int j = 0; j < near; j++)
            {
                if (lane == j) { F4 w; w.A = p0 * beta; w.B = p1 * beta; w.C = p2 * beta; w.D = p3 * beta; D[ownD + 2 * j] = w; w.A = p4 * beta; w.B = p5 * beta; w.C = p6 * beta; w.D = p7 * beta; D[ownD + 2 * j + 1] = w; }
                Group.Barrier();
                F4 d = D[ownD + 2 * j], e = D[ownD + 2 * j + 1];
                {
                    float kk = -P[j * BlockTokens + t1], kq = P[BlockPairs / 2 + j * BlockTokens + t1];
                    u0 = float.MultiplyAddEstimate(kk, d.A, u0); y0 = float.MultiplyAddEstimate(kq, d.A, y0); u1 = float.MultiplyAddEstimate(kk, d.B, u1); y1 = float.MultiplyAddEstimate(kq, d.B, y1); u2 = float.MultiplyAddEstimate(kk, d.C, u2); y2 = float.MultiplyAddEstimate(kq, d.C, y2); u3 = float.MultiplyAddEstimate(kk, d.D, u3); y3 = float.MultiplyAddEstimate(kq, d.D, y3);
                    u4 = float.MultiplyAddEstimate(kk, e.A, u4); y4 = float.MultiplyAddEstimate(kq, e.A, y4); u5 = float.MultiplyAddEstimate(kk, e.B, u5); y5 = float.MultiplyAddEstimate(kq, e.B, y5); u6 = float.MultiplyAddEstimate(kk, e.C, u6); y6 = float.MultiplyAddEstimate(kq, e.C, y6); u7 = float.MultiplyAddEstimate(kk, e.D, u7); y7 = float.MultiplyAddEstimate(kq, e.D, y7);
                }
                if (lane >= j)
                {
                    float kk = -P[j * BlockTokens + lane], kq = P[BlockPairs / 2 + j * BlockTokens + lane];
                    p0 = float.MultiplyAddEstimate(kk, d.A, p0); o0 = float.MultiplyAddEstimate(kq, d.A, o0); p1 = float.MultiplyAddEstimate(kk, d.B, p1); o1 = float.MultiplyAddEstimate(kq, d.B, o1); p2 = float.MultiplyAddEstimate(kk, d.C, p2); o2 = float.MultiplyAddEstimate(kq, d.C, o2); p3 = float.MultiplyAddEstimate(kk, d.D, p3); o3 = float.MultiplyAddEstimate(kq, d.D, o3);
                    p4 = float.MultiplyAddEstimate(kk, e.A, p4); o4 = float.MultiplyAddEstimate(kq, e.A, o4); p5 = float.MultiplyAddEstimate(kk, e.B, p5); o5 = float.MultiplyAddEstimate(kq, e.B, o5); p6 = float.MultiplyAddEstimate(kk, e.C, p6); o6 = float.MultiplyAddEstimate(kq, e.C, o6); p7 = float.MultiplyAddEstimate(kk, e.D, p7); o7 = float.MultiplyAddEstimate(kq, e.D, o7);
                }
                Group.Barrier();
            }
            for (int j = Half; j < count; j++)
            {
                if (t1 == j) { F4 w; w.A = u0 * beta1; w.B = u1 * beta1; w.C = u2 * beta1; w.D = u3 * beta1; D[ownD + 2 * j] = w; w.A = u4 * beta1; w.B = u5 * beta1; w.C = u6 * beta1; w.D = u7 * beta1; D[ownD + 2 * j + 1] = w; }
                Group.Barrier();
                if (t1 >= j)
                {
                    F4 d = D[ownD + 2 * j], e = D[ownD + 2 * j + 1];
                    float kk = -P[j * BlockTokens + t1], kq = P[BlockPairs / 2 + j * BlockTokens + t1];
                    u0 = float.MultiplyAddEstimate(kk, d.A, u0); y0 = float.MultiplyAddEstimate(kq, d.A, y0); u1 = float.MultiplyAddEstimate(kk, d.B, u1); y1 = float.MultiplyAddEstimate(kq, d.B, y1); u2 = float.MultiplyAddEstimate(kk, d.C, u2); y2 = float.MultiplyAddEstimate(kq, d.C, y2); u3 = float.MultiplyAddEstimate(kk, d.D, u3); y3 = float.MultiplyAddEstimate(kq, d.D, y3);
                    u4 = float.MultiplyAddEstimate(kk, e.A, u4); y4 = float.MultiplyAddEstimate(kq, e.A, y4); u5 = float.MultiplyAddEstimate(kk, e.B, u5); y5 = float.MultiplyAddEstimate(kq, e.B, y5); u6 = float.MultiplyAddEstimate(kk, e.C, u6); y6 = float.MultiplyAddEstimate(kq, e.C, y6); u7 = float.MultiplyAddEstimate(kk, e.D, u7); y7 = float.MultiplyAddEstimate(kq, e.D, y7);
                }
                Group.Barrier();
            }
            if (lane < count && n % s.Steps == s.Steps - 1) { int to = (n / s.Steps * s.VHeads + hv) * s.VDim + vd; outp[to + 0] = o0 * scale; outp[to + 1] = o1 * scale; outp[to + 2] = o2 * scale; outp[to + 3] = o3 * scale; outp[to + 4] = o4 * scale; outp[to + 5] = o5 * scale; outp[to + 6] = o6 * scale; outp[to + 7] = o7 * scale; }
            if (t1 < count && m % s.Steps == s.Steps - 1) { int to = (m / s.Steps * s.VHeads + hv) * s.VDim + vd; outp[to + 0] = y0 * scale; outp[to + 1] = y1 * scale; outp[to + 2] = y2 * scale; outp[to + 3] = y3 * scale; outp[to + 4] = y4 * scale; outp[to + 5] = y5 * scale; outp[to + 6] = y6 * scale; outp[to + 7] = y7 * scale; }
            // the state behind the block
            float all = pairs[rates + BlockTokens + count - 1];
            for (int part = 0; part < parts; part++)
            {
                int which = wide ? part : tid / quads, quad = wide ? tid : tid - which * quads, at = which * BlockRows * quads + quad, atD = which * 2 * BlockTokens, j = 0;
                if (quad < quads)
                {
                    F4 s0 = Times(S[at + 0 * quads], all), s1 = Times(S[at + 1 * quads], all), s2 = Times(S[at + 2 * quads], all), s3 = Times(S[at + 3 * quads], all), s4 = Times(S[at + 4 * quads], all), s5 = Times(S[at + 5 * quads], all), s6 = Times(S[at + 6 * quads], all), s7 = Times(S[at + 7 * quads], all);
                    for (; j + 4 <= count; j += 4)
                    {
                        F4 k0 = x[KeyAt(first + j + 0, s.Steps, width, heads) + kh * quads + quad], k1 = x[KeyAt(first + j + 1, s.Steps, width, heads) + kh * quads + quad], k2 = x[KeyAt(first + j + 2, s.Steps, width, heads) + kh * quads + quad], k3 = x[KeyAt(first + j + 3, s.Steps, width, heads) + kh * quads + quad];
                        k0 = Times(k0, left[j + 0]); k1 = Times(k1, left[j + 1]); k2 = Times(k2, left[j + 2]); k3 = Times(k3, left[j + 3]);
                        { F4 d = D[atD + 2 * (j + 0)], e = D[atD + 2 * (j + 0) + 1]; Learn(ref s0, d.A, k0); Learn(ref s1, d.B, k0); Learn(ref s2, d.C, k0); Learn(ref s3, d.D, k0); Learn(ref s4, e.A, k0); Learn(ref s5, e.B, k0); Learn(ref s6, e.C, k0); Learn(ref s7, e.D, k0); }
                        { F4 d = D[atD + 2 * (j + 1)], e = D[atD + 2 * (j + 1) + 1]; Learn(ref s0, d.A, k1); Learn(ref s1, d.B, k1); Learn(ref s2, d.C, k1); Learn(ref s3, d.D, k1); Learn(ref s4, e.A, k1); Learn(ref s5, e.B, k1); Learn(ref s6, e.C, k1); Learn(ref s7, e.D, k1); }
                        { F4 d = D[atD + 2 * (j + 2)], e = D[atD + 2 * (j + 2) + 1]; Learn(ref s0, d.A, k2); Learn(ref s1, d.B, k2); Learn(ref s2, d.C, k2); Learn(ref s3, d.D, k2); Learn(ref s4, e.A, k2); Learn(ref s5, e.B, k2); Learn(ref s6, e.C, k2); Learn(ref s7, e.D, k2); }
                        { F4 d = D[atD + 2 * (j + 3)], e = D[atD + 2 * (j + 3) + 1]; Learn(ref s0, d.A, k3); Learn(ref s1, d.B, k3); Learn(ref s2, d.C, k3); Learn(ref s3, d.D, k3); Learn(ref s4, e.A, k3); Learn(ref s5, e.B, k3); Learn(ref s6, e.C, k3); Learn(ref s7, e.D, k3); }
                    }
                    for (; j < count; j++)
                    {
                        F4 k = Times(x[KeyAt(first + j, s.Steps, width, heads) + kh * quads + quad], left[j]), d = D[atD + 2 * j], e = D[atD + 2 * j + 1]; Learn(ref s0, d.A, k); Learn(ref s1, d.B, k); Learn(ref s2, d.C, k); Learn(ref s3, d.D, k); Learn(ref s4, e.A, k); Learn(ref s5, e.B, k); Learn(ref s6, e.C, k); Learn(ref s7, e.D, k);
                    }
                    S[at + 0 * quads] = s0; S[at + 1 * quads] = s1; S[at + 2 * quads] = s2; S[at + 3 * quads] = s3; S[at + 4 * quads] = s4; S[at + 5 * quads] = s5; S[at + 6 * quads] = s6; S[at + 7 * quads] = s7;
                }
            }
            Group.Barrier();
        }
        for (int e = tid; e < 2 * BlockRows * quads; e += BlockTokens) { int to = stateAt + 4 * e; F4 v = S[e]; state[to] = v.A; state[to + 1] = v.B; state[to + 2] = v.C; state[to + 3] = v.D; }
    }

    // where the keys of a learning step begin
    private static int KeyAt(int m, int steps, int width, int heads) => m / steps * width + (1 + m % steps) * heads;
    private static F4 Times(F4 v, float by) { v.A *= by; v.B *= by; v.C *= by; v.D *= by; return v; }
    // four channels of a row of the state times the key's and the query's
    private static void Row(F4 a, F4 k, F4 q, ref float p, ref float o)
    {
        p = float.MultiplyAddEstimate(a.A, k.A, p); p = float.MultiplyAddEstimate(a.B, k.B, p); p = float.MultiplyAddEstimate(a.C, k.C, p); p = float.MultiplyAddEstimate(a.D, k.D, p);
        o = float.MultiplyAddEstimate(a.A, q.A, o); o = float.MultiplyAddEstimate(a.B, q.B, o); o = float.MultiplyAddEstimate(a.C, q.C, o); o = float.MultiplyAddEstimate(a.D, q.D, o);
    }
    private static void Learn(ref F4 s, float d, F4 k)
    {
        s.A = float.MultiplyAddEstimate(d, k.A, s.A); s.B = float.MultiplyAddEstimate(d, k.B, s.B); s.C = float.MultiplyAddEstimate(d, k.C, s.C); s.D = float.MultiplyAddEstimate(d, k.D, s.D);
    }
}
