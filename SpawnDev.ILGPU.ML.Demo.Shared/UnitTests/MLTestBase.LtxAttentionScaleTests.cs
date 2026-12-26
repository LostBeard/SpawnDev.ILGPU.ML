using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

using FV = ArrayView1D<float, Stride1D.Dense>;

public abstract partial class MLTestBase
{
    // a deterministic value in [-2, 2) per index, the same bits on the device and the host (the inputs are made on the device: no 1 GB host array in the browser)
    private static float LtxAttnHash(int i, uint seed)
    {
        uint x = (uint)i * 2654435761u ^ seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return (x >> 8) * (4f / 16777216f) - 2f;
    }
    private static void LtxAttnFillImpl(Index1D i, FV o, uint seed) => o[i] = LtxAttnHash(i, seed);

    // first[p] = the first of the elements p, p + threads, .. whose bits differ, int.MaxValue when none does
    private static void LtxFirstDifferenceImpl(Index1D p, FV a, FV b, ArrayView1D<int, Stride1D.Dense> first, int count, int threads)
    {
        int at = int.MaxValue;
        for (int i = p; i < count; i += threads) if (Interop.FloatAsInt(a[i]) != Interop.FloatAsInt(b[i]) && i < at) at = i;
        first[p] = at;
    }

    /// <summary>
    /// LTX-Video 2B's DiT self-attention at production size (12-13, TJ's 1024x768 x 257 upscale clip: whole latent frames came out as a constant grid in bands that line
    /// up with the portable kernel's 768-query dispatch chunks): <see cref="DiTKernels.Attention"/> on the packed qkv [N, 3 x 2048] the DiT passes (32 heads of 64, self,
    /// one buffer), N = 10,395 (the first pass, 21 x 15 x 33) and 41,580 (the second pass, 42 x 30 x 33). Rows from every dispatch chunk and the last row, against a
    /// float64 host reference; the first-pass size also run in one dispatch, which must give the chunked result bit for bit.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task<string> Ltx_DiTSelfAttention_ProductionSize_MatchesHostReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU)
            throw new UnsupportedTestException("production-size LTX attention (~1.4 and 22 TFLOP): the LTX GPU backends (WebGPU, CUDA, OpenCL)");
        var dk = new DiTKernels(accelerator);
        const int H = 32, D = 64, C = H * D, stride = 3 * C;
        if (!dk.UsesFlashAttention(D)) throw new UnsupportedTestException($"no flash attention for D={D} on {accelerator.AcceleratorType}");
        var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, uint>(LtxAttnFillImpl);
        var notes = new List<string>();
        foreach (var (N, rowStep, unchunkedToo) in new[] { (10395, 384, true), (41580, 1500, false) })
        {
            if ((long)N * stride * 4 > accelerator.MaxBufferLengthInBytes) throw new UnsupportedTestException($"qkv of {(long)N * stride * 4} bytes exceeds this device's buffer limit");
            uint seed = (uint)N;
            using var qkv = accelerator.Allocate1D<float>((long)N * stride);
            using var o = accelerator.Allocate1D<float>((long)N * C);
            fill((int)qkv.Length, qkv.View, seed);
            dk.Attention(qkv.View, stride, 0, qkv.View, stride, C, 2 * C, default, o.View, N, N, H, D);
            await accelerator.SynchronizeAsync();

            long perRow = (long)N * H;
            int chunk = (int)Math.Min(N, Math.Max(128, DiTKernels.MaxAttentionPairsPerDispatch / perRow / 128 * 128));
            var rows = new List<int>();
            for (int r = rowStep / 2; r < N; r += rowStep) rows.Add(r);
            if ((N + chunk - 1) / chunk <= 32) for (int c0 = 0; c0 < N; c0 += chunk) { rows.Add(c0); if (c0 > 0) rows.Add(c0 - 1); }   // both sides of every chunk boundary
            else for (int c0 = 0; c0 < N; c0 += 16 * chunk) { rows.Add(c0); if (c0 > 0) rows.Add(c0 - 1); }
            rows.Add(N - 1);
            rows = rows.Distinct().OrderBy(r => r).ToList();

            // the float64 reference for (row, head): two heads, their k / v made once on the host (the same hash), both heads on every first-pass row, one a row after
            int[] heads = { 3, 20 };
            var kh = new float[heads.Length][]; var vh = new float[heads.Length][];
            for (int a = 0; a < heads.Length; a++)
            {
                kh[a] = new float[(long)N * D]; vh[a] = new float[(long)N * D];
                for (int j = 0; j < N; j++)
                    for (int d = 0; d < D; d++)
                    {
                        kh[a][j * D + d] = LtxAttnHash(j * stride + C + heads[a] * D + d, seed);
                        vh[a][j * D + d] = LtxAttnHash(j * stride + 2 * C + heads[a] * D + d, seed);
                    }
            }
            double maxErr = 0; int worstRow = -1, worstHead = -1, checkedPairs = 0;
            var p = new double[N];
            var badChunks = new SortedSet<int>();
            for (int k = 0; k < rows.Count; k++)
            {
                int i = rows[k];
                var got = await o.View.SubView((long)i * C, C).CopyToHostAsync();
                for (int a = 0; a < heads.Length; a++)
                {
                    if (!unchunkedToo && a != k % heads.Length) continue;
                    int h = heads[a];
                    var q = new double[D];
                    for (int d = 0; d < D; d++) q[d] = LtxAttnHash(i * stride + h * D + d, seed);
                    double mx = double.MinValue;
                    for (int j = 0; j < N; j++)
                    {
                        double s = 0;
                        for (int d = 0; d < D; d++) s += q[d] * kh[a][j * D + d];
                        p[j] = s * 0.125; if (p[j] > mx) mx = p[j];
                    }
                    double sum = 0; for (int j = 0; j < N; j++) { p[j] = Math.Exp(p[j] - mx); sum += p[j]; }
                    var acc = new double[D];
                    for (int j = 0; j < N; j++) { double pj = p[j]; for (int d = 0; d < D; d++) acc[d] += pj * vh[a][j * D + d]; }
                    if (k == 0)
                    {
                        // the check can fail: the next head's output against this head's reference must be far off
                        double other = 0; int h2 = (h + 1) % H;
                        for (int d = 0; d < D; d++) other = Math.Max(other, Math.Abs(got[h2 * D + d] - acc[d] / sum));
                        if (!(other > 1e-2)) throw new Exception($"N={N}: the oracle does not tell head {h2} from head {h} (max |diff| {other:E2}): the comparison cannot fail");
                    }
                    for (int d = 0; d < D; d++)
                    {
                        double err = Math.Abs(got[h * D + d] - acc[d] / sum);
                        if (!(err <= 2e-4)) badChunks.Add(i / chunk);
                        if (!(err <= maxErr)) { maxErr = double.IsNaN(err) ? double.PositiveInfinity : err; worstRow = i; worstHead = h; }
                    }
                    checkedPairs++;
                }
            }
            if (maxErr > 2e-4)
                throw new Exception($"N={N} ({chunk}-query chunks): max |err| {maxErr:E2} at row {worstRow} head {worstHead} on {accelerator.AcceleratorType}; " +
                    $"bad chunks {string.Join(",", badChunks)} of {(N + chunk - 1) / chunk}");

            if (unchunkedToo)
            {
                var chunked = await o.View.CopyToHostAsync();
                long was = DiTKernels.MaxAttentionPairsPerDispatch;
                DiTKernels.MaxAttentionPairsPerDispatch = long.MaxValue / 4;
                try
                {
                    using var o2 = accelerator.Allocate1D<float>((long)N * C);
                    dk.Attention(qkv.View, stride, 0, qkv.View, stride, C, 2 * C, default, o2.View, N, N, H, D);
                    var whole = await o2.View.CopyToHostAsync();
                    for (int e = 0; e < whole.Length; e++)
                        if (BitConverter.SingleToInt32Bits(whole[e]) != BitConverter.SingleToInt32Bits(chunked[e]))
                            throw new Exception($"N={N}: chunked differs from one dispatch first at row {e / C} (chunk {e / C / chunk}) col {e % C}: {chunked[e]} vs {whole[e]} on {accelerator.AcceleratorType}");
                }
                finally { DiTKernels.MaxAttentionPairsPerDispatch = was; }
            }
            notes.Add($"N={N}: {rows.Count} rows ({checkedPairs} row-heads) across {(N + chunk - 1) / chunk} chunks of {chunk}, max |err| {maxErr:E1}{(unchunkedToo ? ", chunked == one dispatch" : "")}");
        }
        return $"LTX self-attention ({dk.TiledAttentionKind}): " + string.Join("; ", notes);
    });
    // bf16 pairs in a word from the hash (each value the top 16 bits of LtxAttnHash(i) * scale): the device and host see the same weights
    private static uint LtxBf16Bits(int i, uint seed, float scale) => (uint)BitConverter.SingleToInt32Bits(LtxAttnHash(i, seed) * scale) >> 16;
    private static float LtxBf16Value(int i, uint seed, float scale) => BitConverter.Int32BitsToSingle((int)(LtxBf16Bits(i, seed, scale) << 16));
    private static void LtxBf16FillImpl(Index1D i, ArrayView1D<uint, Stride1D.Dense> o, uint seed, float scale)
    {
        uint lo = (uint)Interop.FloatAsInt(LtxAttnHash(2 * i, seed) * scale) >> 16, hi = (uint)Interop.FloatAsInt(LtxAttnHash(2 * i + 1, seed) * scale) >> 16;
        o[i] = lo | (hi << 16);
    }

    /// <summary>
    /// LTX-Video 2B's DiT linear layers at the first pass of TJ's 1024x768 x 257 upscale clip (10,395 tokens): qkv (2048 -> 6144), the feed-forward up with GELU-tanh (2048 -> 8192)
    /// and down (8192 -> 2048), bf16 weights and bias, through <see cref="DiTKernels.Linear"/>. In the browser these run as row chunks of <see cref="DiTKernels.MaxLinearFlopsPerSubmit"/>
    /// (4,081 / 5,446 rows): the chunked result must equal one call bit for bit, and rows on both sides of every chunk edge (and spread through the rest) must match a float64 host reference.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task<string> Ltx_DiTLinear_ProductionSize_MatchesHostReference() => await RunTest(async accelerator =>
    {
        // Velocity too (12-15): the guard named the GPU backends but let Velocity (SIMD CPU) through, which ran ~2 TFLOP of production-size linears and passed
        // the 600 s console cap on an i7-4770 (Lore's NV1080 gate, 604 s)
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("production-size LTX linears: the LTX GPU backends (WebGPU, CUDA, OpenCL)");
        var dk = new DiTKernels(accelerator);
        var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, uint>(LtxAttnFillImpl);
        var fillW = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<uint, Stride1D.Dense>, uint, float>(LtxBf16FillImpl);
        var firstDifference = accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<int, Stride1D.Dense>, int, int>(LtxFirstDifferenceImpl);
        const int M = 10395, Threads = 1 << 16;
        using var differs = accelerator.Allocate1D<int>(Threads);
        // CUDA with tensor cores and PreciseActivations off (the default) packs the activations to bf16 (DiTKernels.Linear's MMA path): ~2^-9 relative per input,
        // the same allowance the flash-attention test gives that path; every other backend computes in fp32
        bool bf16Acts = accelerator.AcceleratorType == AcceleratorType.Cuda && DiTKernels.EnableTensorCores && !dk.PreciseActivations && SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(accelerator);
        double tol = bf16Acts ? 2e-2 : 1e-4;
        var notes = new List<string>();
        foreach (var (K, N, act, name) in new[] { (2048, 6144, DiTKernels.Act.None, "qkv"), (2048, 8192, DiTKernels.Act.GeluTanh, "ffn.0"), (8192, 2048, DiTKernels.Act.None, "ffn.2") })
        {
            uint sx = (uint)(K * 3 + N), sw = sx + 1, sb = sx + 2;
            float wScale = 1f / MathF.Sqrt(K), bScale = 0.1f;
            using var x = accelerator.Allocate1D<float>((long)M * K);
            using var w = accelerator.Allocate1D<uint>((long)N * K / 2);
            using var b = accelerator.Allocate1D<uint>(N / 2);
            using var o = accelerator.Allocate1D<float>((long)M * N);
            using var o1 = accelerator.Allocate1D<float>((long)M * N);
            fill((int)x.Length, x.View, sx);
            fillW((int)w.Length, w.View, sw, wScale);
            fillW((int)b.Length, b.View, sb, bScale);
            var wv = w.View.Cast<uint, BFloat16>(); var bv = b.View.Cast<uint, BFloat16>();
            dk.Linear(x.View, wv, bv, o.View, M, K, N, act);                                      // the default: row chunks in the browser
            long was = DiTKernels.MaxLinearFlopsPerSubmit;
            DiTKernels.MaxLinearFlopsPerSubmit = long.MaxValue / 4;
            try { dk.Linear(x.View, wv, bv, o1.View, M, K, N, act); }                             // one call
            finally { DiTKernels.MaxLinearFlopsPerSubmit = was; }
            await accelerator.SynchronizeAsync();

            long rowsByWork = accelerator.IsBrowser() ? Math.Max(1, was / (2L * K * N)) : long.MaxValue;
            var edges = new List<int>();
            if (M > rowsByWork)
            {
                int cap = (int)Math.Min(int.MaxValue, rowsByWork), rows = cap > 30 ? cap - 15 : cap;
                for (int r0 = 0, rr; r0 < M; r0 += rr) { rr = M - r0 <= rows + 15 ? M - r0 : rows; if (r0 > 0) edges.Add(r0); }
            }
            var check = new SortedSet<int> { 0, M - 1 };
            foreach (int e in edges) { check.Add(e - 1); check.Add(e); }
            for (int r = 321; r < M; r += 997) check.Add(r);
            // bitwise: chunked == one call, every row. On the device: two host copies of 340 MB each did not fit into a page's heap after the tests before this one
            firstDifference(Threads, o.View, o1.View, differs.View, M * N, Threads);
            await accelerator.SynchronizeAsync();
            int first = (await differs.CopyToHostAsync<int>(0, Threads)).Min();
            if (first != int.MaxValue)
            {
                float one = (await o.View.SubView(first, 1).CopyToHostAsync())[0], other = (await o1.View.SubView(first, 1).CopyToHostAsync())[0];
                throw new Exception($"{name}: chunked differs from one call first at row {first / N} col {first % N} (chunk edges {string.Join(",", edges)}): {one} vs {other} on {accelerator.AcceleratorType}");
            }
            // float64 reference on sampled rows, 96 columns each
            double maxRel = 0; int worst = -1; var bad = new SortedSet<int>();
            var cols = Enumerable.Range(0, 96).Select(j => (int)((long)j * 7919 % N)).ToArray();
            foreach (int r in check)
            {
                var xr = new double[K];
                for (int k = 0; k < K; k++) xr[k] = LtxAttnHash(r * K + k, sx);
                var a = await o.View.SubView((long)r * N, N).CopyToHostAsync();
                foreach (int c in cols)
                {
                    double acc = LtxBf16Value(c, sb, bScale);
                    for (int k = 0; k < K; k++) acc += xr[k] * LtxBf16Value(c * K + k, sw, wScale);
                    if (act == DiTKernels.Act.GeluTanh) acc = 0.5 * acc * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (acc + 0.044715 * acc * acc * acc)));
                    double rel = Math.Abs(a[c] - acc) / (1 + Math.Abs(acc));
                    if (!(rel <= tol)) bad.Add(r);
                    if (!(rel <= maxRel)) { maxRel = double.IsNaN(rel) ? double.PositiveInfinity : rel; worst = r; }
                }
            }
            if (maxRel > tol) throw new Exception($"{name}: max rel err {maxRel:E2} at row {worst}; bad rows {string.Join(",", bad.Take(20))} (chunk edges {string.Join(",", edges)}) on {accelerator.AcceleratorType}");
            notes.Add($"{name} {K}->{N}{(bf16Acts ? " (bf16 activations)" : "")}: edges [{string.Join(",", edges)}], {check.Count} rows x 96 cols max rel {maxRel:E1}, chunked == one call");
        }
        return "LTX linears at 10,395 tokens: " + string.Join("; ", notes);
    });
}
