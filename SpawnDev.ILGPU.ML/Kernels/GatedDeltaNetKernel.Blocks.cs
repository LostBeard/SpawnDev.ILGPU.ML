using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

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
    private Action<KernelConfig, ArrayView<F4>, V, V, V, BlockShape>? _blocksKernel;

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
        if (OnlyLaunch != 1) (_blocksKernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, V, V, V, BlockShape>(BlocksImpl))(new KernelConfig(numVHeads * (headVDim / BlockRows), BlockTokens), x4, _pairs.View, outp, state, shape);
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
    private static void BlocksImpl(ArrayView<F4> x, V pairs, V outp, V state, BlockShape s)
    {
        int tid = Group.IdxX, slices = s.VDim / BlockRows, hv = Grid.IdxX / slices, vd = Grid.IdxX % slices * BlockRows, kh = hv / s.SideBySide % s.KHeads, K = s.KDim, quads = K / 4, heads = s.KHeads * quads, width = s.Width / 4;
        int blocks = (s.Tokens + BlockTokens - 1) / BlockTokens, stateAt = (hv * s.VDim + vd) * K; float scale = 1f / MathF.Sqrt(K);
        bool all8 = quads > BlockTokens / 2; int half = all8 ? 0 : tid / quads, quad = all8 ? tid : tid - half * quads; bool learns = all8 ? tid < quads : half < 2;      // whose turn it is behind a block: quad = its channels, half = its rows, where a thread has only four
        var S = SharedMemory.Allocate<F4>(BlockRows * 32); var D = SharedMemory.Allocate<F4>(BlockRows / 4 * BlockTokens);      // S [row][four channels], D [token][four rows]
        for (int e = tid; e < BlockRows * quads; e += BlockTokens) { int from = stateAt + 4 * e; F4 v; v.A = state[from]; v.B = state[from + 1]; v.C = state[from + 2]; v.D = state[from + 3]; S[e] = v; }
        Group.Barrier();
        for (int block = 0; block < blocks; block++)
        {
            int first = block * BlockTokens, n = first + tid, count = Math.Min(BlockTokens, s.Tokens - first), pairAt = (hv * blocks + block) * BlockStride, rates = pairAt + BlockPairs, token = n / s.Steps, step = n % s.Steps; bool mine = tid < count, writes = mine && step == s.Steps - 1;
            float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f, p4 = 0f, p5 = 0f, p6 = 0f, p7 = 0f;
            float o0 = 0f, o1 = 0f, o2 = 0f, o3 = 0f, o4 = 0f, o5 = 0f, o6 = 0f, o7 = 0f;
            if (mine)
            {
                int qAt = token * width + kh * quads, kAt = qAt + (1 + step) * heads;
                for (int c = 0; c < quads; c++)
                {
                    F4 k = x[kAt + c], q = x[qAt + c];
                    { F4 a = S[c]; p0 = float.MultiplyAddEstimate(a.A, k.A, p0); p0 = float.MultiplyAddEstimate(a.B, k.B, p0); p0 = float.MultiplyAddEstimate(a.C, k.C, p0); p0 = float.MultiplyAddEstimate(a.D, k.D, p0); o0 = float.MultiplyAddEstimate(a.A, q.A, o0); o0 = float.MultiplyAddEstimate(a.B, q.B, o0); o0 = float.MultiplyAddEstimate(a.C, q.C, o0); o0 = float.MultiplyAddEstimate(a.D, q.D, o0); }
                    { F4 a = S[quads + c]; p1 = float.MultiplyAddEstimate(a.A, k.A, p1); p1 = float.MultiplyAddEstimate(a.B, k.B, p1); p1 = float.MultiplyAddEstimate(a.C, k.C, p1); p1 = float.MultiplyAddEstimate(a.D, k.D, p1); o1 = float.MultiplyAddEstimate(a.A, q.A, o1); o1 = float.MultiplyAddEstimate(a.B, q.B, o1); o1 = float.MultiplyAddEstimate(a.C, q.C, o1); o1 = float.MultiplyAddEstimate(a.D, q.D, o1); }
                    { F4 a = S[2 * quads + c]; p2 = float.MultiplyAddEstimate(a.A, k.A, p2); p2 = float.MultiplyAddEstimate(a.B, k.B, p2); p2 = float.MultiplyAddEstimate(a.C, k.C, p2); p2 = float.MultiplyAddEstimate(a.D, k.D, p2); o2 = float.MultiplyAddEstimate(a.A, q.A, o2); o2 = float.MultiplyAddEstimate(a.B, q.B, o2); o2 = float.MultiplyAddEstimate(a.C, q.C, o2); o2 = float.MultiplyAddEstimate(a.D, q.D, o2); }
                    { F4 a = S[3 * quads + c]; p3 = float.MultiplyAddEstimate(a.A, k.A, p3); p3 = float.MultiplyAddEstimate(a.B, k.B, p3); p3 = float.MultiplyAddEstimate(a.C, k.C, p3); p3 = float.MultiplyAddEstimate(a.D, k.D, p3); o3 = float.MultiplyAddEstimate(a.A, q.A, o3); o3 = float.MultiplyAddEstimate(a.B, q.B, o3); o3 = float.MultiplyAddEstimate(a.C, q.C, o3); o3 = float.MultiplyAddEstimate(a.D, q.D, o3); }
                    { F4 a = S[4 * quads + c]; p4 = float.MultiplyAddEstimate(a.A, k.A, p4); p4 = float.MultiplyAddEstimate(a.B, k.B, p4); p4 = float.MultiplyAddEstimate(a.C, k.C, p4); p4 = float.MultiplyAddEstimate(a.D, k.D, p4); o4 = float.MultiplyAddEstimate(a.A, q.A, o4); o4 = float.MultiplyAddEstimate(a.B, q.B, o4); o4 = float.MultiplyAddEstimate(a.C, q.C, o4); o4 = float.MultiplyAddEstimate(a.D, q.D, o4); }
                    { F4 a = S[5 * quads + c]; p5 = float.MultiplyAddEstimate(a.A, k.A, p5); p5 = float.MultiplyAddEstimate(a.B, k.B, p5); p5 = float.MultiplyAddEstimate(a.C, k.C, p5); p5 = float.MultiplyAddEstimate(a.D, k.D, p5); o5 = float.MultiplyAddEstimate(a.A, q.A, o5); o5 = float.MultiplyAddEstimate(a.B, q.B, o5); o5 = float.MultiplyAddEstimate(a.C, q.C, o5); o5 = float.MultiplyAddEstimate(a.D, q.D, o5); }
                    { F4 a = S[6 * quads + c]; p6 = float.MultiplyAddEstimate(a.A, k.A, p6); p6 = float.MultiplyAddEstimate(a.B, k.B, p6); p6 = float.MultiplyAddEstimate(a.C, k.C, p6); p6 = float.MultiplyAddEstimate(a.D, k.D, p6); o6 = float.MultiplyAddEstimate(a.A, q.A, o6); o6 = float.MultiplyAddEstimate(a.B, q.B, o6); o6 = float.MultiplyAddEstimate(a.C, q.C, o6); o6 = float.MultiplyAddEstimate(a.D, q.D, o6); }
                    { F4 a = S[7 * quads + c]; p7 = float.MultiplyAddEstimate(a.A, k.A, p7); p7 = float.MultiplyAddEstimate(a.B, k.B, p7); p7 = float.MultiplyAddEstimate(a.C, k.C, p7); p7 = float.MultiplyAddEstimate(a.D, k.D, p7); o7 = float.MultiplyAddEstimate(a.A, q.A, o7); o7 = float.MultiplyAddEstimate(a.B, q.B, o7); o7 = float.MultiplyAddEstimate(a.C, q.C, o7); o7 = float.MultiplyAddEstimate(a.D, q.D, o7); }
                }
                float fades = pairs[rates + BlockTokens + tid]; p0 *= fades; o0 *= fades; p1 *= fades; o1 *= fades; p2 *= fades; o2 *= fades; p3 *= fades; o3 *= fades; p4 *= fades; o4 *= fades; p5 *= fades; o5 *= fades; p6 *= fades; o6 *= fades; p7 *= fades; o7 *= fades;
                int vAt = token * width + (1 + s.Steps) * heads + ((step * s.VHeads + hv) * s.VDim + vd) / 4; F4 v0 = x[vAt], v1 = x[vAt + 1];
                p0 = v0.A - p0; p1 = v0.B - p1; p2 = v0.C - p2; p3 = v0.D - p3; p4 = v1.A - p4; p5 = v1.B - p5; p6 = v1.C - p6; p7 = v1.D - p7;
            }
            float beta = mine ? pairs[rates + tid] : 0f;
            for (int j = 0; j < count; j++)
            {
                if (tid == j) { F4 d; d.A = p0 * beta; d.B = p1 * beta; d.C = p2 * beta; d.D = p3 * beta; D[2 * j] = d; d.A = p4 * beta; d.B = p5 * beta; d.C = p6 * beta; d.D = p7 * beta; D[2 * j + 1] = d; }
                Group.Barrier();
                if (mine && tid >= j)
                {
                    float kk = -pairs[pairAt + j * BlockTokens + tid], kq = pairs[pairAt + BlockPairs / 2 + j * BlockTokens + tid]; F4 d = D[2 * j], e = D[2 * j + 1];
                    p0 = float.MultiplyAddEstimate(kk, d.A, p0); p1 = float.MultiplyAddEstimate(kk, d.B, p1); p2 = float.MultiplyAddEstimate(kk, d.C, p2); p3 = float.MultiplyAddEstimate(kk, d.D, p3); o0 = float.MultiplyAddEstimate(kq, d.A, o0); o1 = float.MultiplyAddEstimate(kq, d.B, o1); o2 = float.MultiplyAddEstimate(kq, d.C, o2); o3 = float.MultiplyAddEstimate(kq, d.D, o3);
                    p4 = float.MultiplyAddEstimate(kk, e.A, p4); p5 = float.MultiplyAddEstimate(kk, e.B, p5); p6 = float.MultiplyAddEstimate(kk, e.C, p6); p7 = float.MultiplyAddEstimate(kk, e.D, p7); o4 = float.MultiplyAddEstimate(kq, e.A, o4); o5 = float.MultiplyAddEstimate(kq, e.B, o5); o6 = float.MultiplyAddEstimate(kq, e.C, o6); o7 = float.MultiplyAddEstimate(kq, e.D, o7);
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
                int at = 4 * half * quads + quad; float all = pairs[rates + BlockTokens + count - 1]; F4 s4 = default, s5 = default, s6 = default, s7 = default;
                F4 s0 = S[at]; s0.A *= all; s0.B *= all; s0.C *= all; s0.D *= all;
                F4 s1 = S[at + quads]; s1.A *= all; s1.B *= all; s1.C *= all; s1.D *= all;
                F4 s2 = S[at + 2 * quads]; s2.A *= all; s2.B *= all; s2.C *= all; s2.D *= all;
                F4 s3 = S[at + 3 * quads]; s3.A *= all; s3.B *= all; s3.C *= all; s3.D *= all;
                if (all8)
                {
                    s4 = S[at + 4 * quads]; s4.A *= all; s4.B *= all; s4.C *= all; s4.D *= all;
                    s5 = S[at + 5 * quads]; s5.A *= all; s5.B *= all; s5.C *= all; s5.D *= all;
                    s6 = S[at + 6 * quads]; s6.A *= all; s6.B *= all; s6.C *= all; s6.D *= all;
                    s7 = S[at + 7 * quads]; s7.A *= all; s7.B *= all; s7.C *= all; s7.D *= all;
                }
                for (int j = 0; j < count; j++)
                {
                    int m = first + j; F4 k = x[m / s.Steps * width + (1 + m % s.Steps) * heads + kh * quads + quad], d = D[2 * j + half]; float left = pairs[rates + 2 * BlockTokens + j]; k.A *= left; k.B *= left; k.C *= left; k.D *= left;
                    s0.A = float.MultiplyAddEstimate(d.A, k.A, s0.A); s0.B = float.MultiplyAddEstimate(d.A, k.B, s0.B); s0.C = float.MultiplyAddEstimate(d.A, k.C, s0.C); s0.D = float.MultiplyAddEstimate(d.A, k.D, s0.D);
                    s1.A = float.MultiplyAddEstimate(d.B, k.A, s1.A); s1.B = float.MultiplyAddEstimate(d.B, k.B, s1.B); s1.C = float.MultiplyAddEstimate(d.B, k.C, s1.C); s1.D = float.MultiplyAddEstimate(d.B, k.D, s1.D);
                    s2.A = float.MultiplyAddEstimate(d.C, k.A, s2.A); s2.B = float.MultiplyAddEstimate(d.C, k.B, s2.B); s2.C = float.MultiplyAddEstimate(d.C, k.C, s2.C); s2.D = float.MultiplyAddEstimate(d.C, k.D, s2.D);
                    s3.A = float.MultiplyAddEstimate(d.D, k.A, s3.A); s3.B = float.MultiplyAddEstimate(d.D, k.B, s3.B); s3.C = float.MultiplyAddEstimate(d.D, k.C, s3.C); s3.D = float.MultiplyAddEstimate(d.D, k.D, s3.D);
                    if (all8)
                    {
                        F4 e = D[2 * j + 1];
                        s4.A = float.MultiplyAddEstimate(e.A, k.A, s4.A); s4.B = float.MultiplyAddEstimate(e.A, k.B, s4.B); s4.C = float.MultiplyAddEstimate(e.A, k.C, s4.C); s4.D = float.MultiplyAddEstimate(e.A, k.D, s4.D);
                        s5.A = float.MultiplyAddEstimate(e.B, k.A, s5.A); s5.B = float.MultiplyAddEstimate(e.B, k.B, s5.B); s5.C = float.MultiplyAddEstimate(e.B, k.C, s5.C); s5.D = float.MultiplyAddEstimate(e.B, k.D, s5.D);
                        s6.A = float.MultiplyAddEstimate(e.C, k.A, s6.A); s6.B = float.MultiplyAddEstimate(e.C, k.B, s6.B); s6.C = float.MultiplyAddEstimate(e.C, k.C, s6.C); s6.D = float.MultiplyAddEstimate(e.C, k.D, s6.D);
                        s7.A = float.MultiplyAddEstimate(e.D, k.A, s7.A); s7.B = float.MultiplyAddEstimate(e.D, k.B, s7.B); s7.C = float.MultiplyAddEstimate(e.D, k.C, s7.C); s7.D = float.MultiplyAddEstimate(e.D, k.D, s7.D);
                    }
                }
                S[at] = s0; S[at + quads] = s1; S[at + 2 * quads] = s2; S[at + 3 * quads] = s3;
                if (all8) { S[at + 4 * quads] = s4; S[at + 5 * quads] = s5; S[at + 6 * quads] = s6; S[at + 7 * quads] = s7; }
            }
            Group.Barrier();
        }
        for (int e = tid; e < BlockRows * quads; e += BlockTokens) { int to = stateAt + 4 * e; F4 v = S[e]; state[to] = v.A; state[to + 1] = v.B; state[to + 2] = v.C; state[to + 3] = v.D; }
    }
}
