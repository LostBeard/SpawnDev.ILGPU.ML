using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// Plain attention (no mask, window, offset, sinks; as many K/V heads as Q heads) as GEMMs: per head, kT = transpose(k) once, then per chunk of query rows
/// scores = q kT on the register-blocked matmul, a softmax of scale * scores with one 256-thread group per row (coalesced), and o = scores v. For head
/// widths the tiled flash kernels do not cover, where the per-query register kernel was the only route: an SD 1.5 VAE decoder's mid-block self-attention
/// (9,216 tokens, one 512-wide head) took 1,358 ms in ONE dispatch on an RTX 2060 in Chrome, 54% of the decode's GPU time (Lore, 12-12; ~128 GFLOP/s).
/// The same fp32 attention (the softmax subtracts the row max), the products summed in another order: not the per-query kernel's bits.
/// The pattern is WanKernels.SpatialAttention's (the Wan VAE), generalised to heads and an operator's layout.
/// </summary>
public sealed class GemmAttention
{
    /// <summary>Route eligible plain attention here (default true). Settable (A/B, tests).</summary>
    public static bool Enabled = true;
    /// <summary>Query-key pairs a head at or above which the route applies (default 1M): below it the per-query kernel's single dispatch is already cheap. Settable (tests).</summary>
    public static long MinPairsPerHead = 1L << 20;
    /// <summary>The same for Wasm, whose matrix multiplies (<see cref="WasmGemm"/>) and softmax have no thread groups. Below it the per-query kernel wins: MEASURED
    /// 2026-12-18 on SpawnDev.ILGPU 5.4.85 (6 heads of 64, 12 threads), 128 tokens 6.6 ms per-query against 8.3 here; 400 tokens 53 against 23 (5.4.83). Settable (tests).</summary>
    public static long WasmMinPairsPerHead = 1L << 16;
    /// <summary>The largest score chunk, in bytes (64 MB): the query rows run in chunks of at most this many scores. Settable (tests).</summary>
    public static long ScoreChunkMaxBytes = 64L << 20;
    /// <summary>Attention calls that ran here (tests).</summary>
    public static long Calls;

    private const int Group = 256;
    private readonly Accelerator _acc;
    private readonly MatMulKernel _mm;
    private readonly ElementWiseKernels _ew;
    private Action<KernelConfig, FV, int, float>? _softmax;
    private Action<Index1D, FV, int, float>? _wasmSoftmax;

    public GemmAttention(Accelerator accelerator, MatMulKernel matMul, ElementWiseKernels elementWise)
    {
        _acc = accelerator; _mm = matMul; _ew = elementWise;
    }

    /// <summary>
    /// True when this route takes the call: enabled, 256-thread groups with shared memory (not WebGL), a head width that is a multiple of 64 (every per-head and
    /// per-row offset then lands on WebGPU's 256-byte binding alignment), a positive scale (the softmax folds it in after the max) and enough pairs a head.
    /// On Wasm any head width, and no groups.
    /// </summary>
    public bool Applies(int headDim, int seqQ, int seqKV, float scale)
        => _acc.AcceleratorType == AcceleratorType.Wasm && WasmGemm.Enabled ? Enabled && scale > 0f && (long)seqQ * seqKV >= WasmMinPairsPerHead
         : Enabled && headDim >= 64 && headDim % 64 == 0 && scale > 0f && (long)seqQ * seqKV >= MinPairsPerHead
           && _acc.MaxNumThreadsPerGroup >= Group && _acc.AcceleratorType != AcceleratorType.WebGL;

    /// <summary>The query rows a chunk: the score cap over seqKV, a multiple of 64, at least 64, at most seqQ.</summary>
    public static int RowsPerChunk(int seqQ, int seqKV)
    {
        long rows = ScoreChunkMaxBytes / sizeof(float) / Math.Max(1, seqKV);
        rows -= rows % 64;
        return (int)Math.Clamp(rows, Math.Min(64, seqQ), seqQ);
    }

    /// <summary>
    /// o [nHeads, seqQ, D] = softmax(scale * q kT) v per head, q [nHeads, seqQ, D], k and v [nHeads, seqKV, D]. Scratch: <paramref name="kT"/> [nHeads * D * seqKV],
    /// <paramref name="scores"/> [RowsPerChunk(seqQ, seqKV) * seqKV]. <paramref name="submitBetweenChunks"/> (browser) hands each chunk to the GPU on its own.
    /// </summary>
    public void Run(FV q, FV k, FV v, FV o, FV kT, FV scores, int nHeads, int seqQ, int seqKV, int headDim, float scale, Action? submitBetweenChunks = null)
    {
        bool wasm = _acc.AcceleratorType == AcceleratorType.Wasm && WasmGemm.Enabled;
        if (wasm) _wasmSoftmax ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, int, float>(SoftmaxRowImpl);
        else _softmax ??= _acc.LoadStreamKernel<FV, int, float>(SoftmaxRowsGroupImpl, new KernelSpecialization(Group, null));   // specialized: no dispatch-time WGSL patch
        long qd = (long)seqQ * headDim, kd = (long)seqKV * headDim;
        _ew.TransposeLastTwo(k.SubView(0, nHeads * kd), kT.SubView(0, nHeads * kd), nHeads, seqKV, headDim);
        int R = RowsPerChunk(seqQ, seqKV);
        for (int h = 0; h < nHeads; h++)
        {
            var kTh = kT.SubView(h * kd, kd);
            var vh = v.SubView(h * kd, kd);
            for (int r0 = 0; r0 < seqQ; r0 += R)
            {
                int rr = Math.Min(R, seqQ - r0);
                var s = scores.SubView(0, (long)rr * seqKV);
                long qo = h * qd + (long)r0 * headDim;
                _mm.MatMul(q.SubView(qo, (long)rr * headDim), kTh, s, rr, headDim, seqKV);
                if (wasm) _wasmSoftmax!(rr, s, seqKV, scale); else _softmax!(new KernelConfig(rr, Group), s, seqKV, scale);
                _mm.MatMul(s, vh, o.SubView(qo, (long)rr * headDim), rr, seqKV, headDim);
                submitBetweenChunks?.Invoke();
            }
        }
        Calls++;
    }

    // the same for Wasm: one thread a row, no group to emulate
    private static void SoftmaxRowImpl(Index1D row, FV s, int N, float scale)
    {
        int b = row * N;
        float mx = float.NegativeInfinity, sum = 0f;
        for (int j = 0; j < N; j++) mx = MathF.Max(mx, s[b + j]);
        for (int j = 0; j < N; j++) { float e = MathF.Exp((s[b + j] - mx) * scale); s[b + j] = e; sum += e; }
        float inv = 1f / sum;
        for (int j = 0; j < N; j++) s[b + j] *= inv;
    }

    // softmax(scale * s) over each row of N, one group per row: exp(scale (s - max s)) = exp(scale s - max(scale s)) for scale > 0 (WanKernels.SoftmaxRowsGroupImpl)
    private static void SoftmaxRowsGroupImpl(FV s, int N, float scale)
    {
        int row = Grid.IdxX, t = global::ILGPU.Group.IdxX;
        long b = (long)row * N;
        var sh = SharedMemory.Allocate<float>(Group);
        float mx = float.NegativeInfinity;
        for (int j = t; j < N; j += Group) mx = MathF.Max(mx, s[b + j]);
        sh[t] = mx;
        global::ILGPU.Group.Barrier();
        for (int st = Group / 2; st > 0; st >>= 1) { if (t < st) sh[t] = MathF.Max(sh[t], sh[t + st]); global::ILGPU.Group.Barrier(); }
        mx = sh[0];
        global::ILGPU.Group.Barrier();
        float sum = 0f;
        for (int j = t; j < N; j += Group) { float e = MathF.Exp((s[b + j] - mx) * scale); s[b + j] = e; sum += e; }
        sh[t] = sum;
        global::ILGPU.Group.Barrier();
        for (int st = Group / 2; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; global::ILGPU.Group.Barrier(); }
        float inv = 1f / sh[0];
        for (int j = t; j < N; j += Group) s[b + j] *= inv;
    }
}
