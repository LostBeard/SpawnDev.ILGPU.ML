using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Trellis2;

using FV = ArrayView1D<float, Stride1D.Dense>;
using BV = ArrayView1D<BFloat16, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;
using UV = ArrayView1D<uint, Stride1D.Dense>;

/// <summary>
/// The kernels of the TRELLIS.2 flow transformers (sparse-structure DiT and the two SLat DiTs): bf16 weights,
/// fp32 activations, fp32 accumulate. Every kernel here is the straightforward one-thread-per-output form: it
/// is the CORRECTNESS lane, checked element-for-element against tensors dumped from the real reference
/// (tools/trellis2-harness golden). The fast kernels (tiled / tensor-core GEMM, flash attention) are added
/// beside them and held to THESE as their oracle, never the other way round.
/// All entry points take the reference's own tensor layout, so a block reads like trellis2/modules/transformer.
/// </summary>
public sealed class DiTKernels : IDisposable
{
    private readonly Accelerator _acc;
    public DiTKernels(Accelerator accelerator) => _acc = accelerator;

    /// <summary>
    /// Frees the buffers these kernels keep between calls, the split or packed copies of keys, values and activations: they are as large as the largest call needed, hundreds of MB for long sequences. The next call that
    /// needs one allocates again. Only when every launch issued so far has finished. Returns the bytes freed.
    /// </summary>
    public long ReleaseScratch()
    {
        long freed = 0;
        void Free<T>(ref MemoryBuffer1D<T, Stride1D.Dense>? b) where T : unmanaged { if (b == null) return; freed += b.LengthInBytes; b.Dispose(); b = null; }
        Free(ref _kvSplit); Free(ref _kv16); Free(ref _packA); Free(ref _rowStatsBuf); Free(ref _hmQ); Free(ref _hmKv); Free(ref _hmO);
        foreach (var b in _retiredPackA) { freed += b.LengthInBytes; b.Dispose(); }
        foreach (var b in _retiredRowStats) { freed += b.LengthInBytes; b.Dispose(); }
        _retiredPackA.Clear(); _retiredRowStats.Clear();
        return freed;
    }

    /// <summary>Frees every buffer of these kernels. The kernels themselves are the accelerator's.</summary>
    public void Dispose()
    {
        ReleaseScratch();
        _kMean?.Dispose(); _scl?.Dispose(); _gemmScl?.Dispose(); _dummyU?.Dispose(); _dummyF?.Dispose(); _dummyB?.Dispose(); _dummyB2?.Dispose(); _noNbr?.Dispose();
        _kMean = _dummyF = null; _scl = _gemmScl = _dummyU = null; _dummyB = _dummyB2 = null; _noNbr = null;
        foreach (var b in _paddedBias.Values) b.Dispose();
        _paddedBias.Clear();
    }

    /// <summary>Epilogue of <see cref="Linear"/>.</summary>
    public enum Act { None = 0, Silu = 1, GeluTanh = 2, GeluErf = 3 }

    // ---------------------------------------------------------------------------------------------------
    // Linear: out[m,n] = act( bias[n] + sum_k x[m,k] * w[n,k] )        (nn.Linear, w stored [N,K])
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, FV, BV, BV, FV, int, int, int, int, int>? _linear;
    private static void LinearImpl(Index1D i, FV x, BV w, BV bias, FV o, int M, int K, int N, int hasBias, int act)
    {
        int m = i / N, n = i % N;
        long xo = (long)m * K, wo = (long)n * K;
        float acc = 0f;
        for (int k = 0; k < K; k++)
            acc = float.MultiplyAddEstimate(x[xo + k], PrecisionConvert.ConvertToSingle(w[wo + k]), acc);
        if (hasBias != 0) acc += PrecisionConvert.ConvertToSingle(bias[n]);
        o[i] = KernelMath.Activate(acc, act);
    }

    /// <summary>
    /// Tensor-core path for <see cref="Linear"/> (CUDA, bf16 mma.sync, activations rounded to bf16 as the
    /// reference does). TRELLIS2_MMA=0 forces the fp32 reference kernel: the A/B for any numerical question.
    /// </summary>
    public static bool EnableTensorCores = Environment.GetEnvironmentVariable("TRELLIS2_MMA") != "0";
    private Action<KernelConfig, ArrayView1D<F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, BV, FV, FV, IV, int, int, int, int, int, int, int>? _mmaLinear, _mmaLinearX2;

    /// <summary>
    /// fp32-class activations on CUDA's tensor-core paths, for models checked against an fp32-activation reference (ComfyUI's CPU runs: FLUX.1, Z-Image, Qwen-Image), where
    /// bf16 activations cost ~5e-3 relRMS per model call. <see cref="Linear"/> runs the split-activation kernel (<c>MmaGemm.KernelBf16x2Dense</c>: every activation staged
    /// as bf16 hi + bf16 lo, two MMA passes, ~16 mantissa bits instead of 8; the bf16 weights are exact) and <see cref="Attention"/> / <see cref="BiasedAttention"/> the
    /// exact tensor-core flash kernels (<see cref="ExactTensorCoreAttention"/>; else the portable fp32 one) instead of the bf16 tensor-core ones. Only CUDA changes: the other backends compute in fp32 already. Default from ML_PRECISE_ACT (1 = on) for A/B runs; a model sets it on its own kernels.
    /// </summary>
    public bool PreciseActivations { get; set; } = DefaultPreciseActivations;
    /// <summary>The default of <see cref="PreciseActivations"/> for new instances (env ML_PRECISE_ACT=1 turns it on).</summary>
    public static bool DefaultPreciseActivations { get; set; } = Environment.GetEnvironmentVariable("ML_PRECISE_ACT") == "1";
    private MemoryBuffer1D<int, Stride1D.Dense>? _noNbr;   // placeholder for the gather operand of the dense kernels (never read)

    private bool UseMma(int M, int K, int N)
        => EnableTensorCores && SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(_acc) && K % MmaGemm.BK == 0 && N >= 64 && N % 2 == 0 && M >= 16;    // sm_80 PTX (Kernels/CudaCaps)

    /// <summary>
    /// The most elements one <see cref="Linear"/> call's input or output may hold before it runs in row chunks (every kernel below indexes and dispatches with int: past int.MaxValue the
    /// fallback's <c>M * N</c> extent wrapped silently). Internal so a test can force chunks at a size a device holds.
    /// </summary>
    internal static long LinearChunkElements { get; set; } = int.MaxValue - 1;

    /// <summary>
    /// Browser only: the most multiply-adds x 2 one <see cref="Linear"/> puts in one command buffer (default 2^37, ~1.4e11 flops: a fraction of a second on a slow GPU).
    /// A larger product runs in row chunks, each submitted on its own (<see cref="DeviceSync.Submit"/>): Windows resets a GPU whose one submission runs past ~2 s
    /// (TDR, DXGI_ERROR_DEVICE_HUNG), and an LTX-Video feed-forward at 30k tokens is ~1 TFLOP (Lore 12-07, RTX 2060 in Chrome). Exact: rows are independent.
    /// </summary>
    public static long MaxLinearFlopsPerSubmit { get; set; } = 1L << 37;

    /// <summary>nn.Linear with a bf16 weight [N,K] and optional bf16 bias [N]; x is [M,K] fp32. Any M: rows past int.MaxValue elements of input or output run in chunks (exact: rows are independent).</summary>
    public void Linear(FV x, BV w, BV? bias, FV o, int M, int K, int N, Act act = Act.None)
    {
        long widest = Math.Max(K, N);
        bool browser = _acc.IsBrowser();
        long rowsByWork = browser ? Math.Max(1, MaxLinearFlopsPerSubmit / (2L * K * N)) : long.MaxValue;
        if ((long)M * widest > LinearChunkElements || M > rowsByWork)
        {
            int cap = (int)Math.Max(1, Math.Min(LinearChunkElements / widest, rowsByWork));
            // NextChunk folds a short remainder into the last chunk (the same kernel as one call); nominal chunks leave it room under the cap, so no chunk re-chunks
            int rows = cap > 2 * ChunkSlack ? cap - ChunkSlack : cap;
            for (int r0 = 0, rr; r0 < M; r0 += rr)
            {
                rr = cap > 2 * ChunkSlack ? NextChunk(M - r0, rows) : Math.Min(rows, M - r0);
                Linear(x.SubView((long)r0 * K, (long)rr * K), w, bias, o.SubView((long)r0 * N, (long)rr * N), rr, K, N, act);
                if (browser) _acc.Submit();                                          // each chunk its own command buffer (the GPU watchdog)
            }
            return;
        }
        EnsureDummies();
        var b = bias ?? _dummyB!.View;   // never read when hasBias == 0 (a separate buffer: WebGPU forbids binding w twice)
        if (UseGemv(M))
        {
            _gemv ??= _acc.LoadStreamKernel<FV, BV, BV, FV, int, int, int, int>(GemvImpl);
            _gemv(new KernelConfig(M * ((N + GemvCols - 1) / GemvCols), GemvThreads), x, w, b, o, K, N, bias.HasValue ? 1 : 0, (int)act);
            return;
        }
        if (UseMma(M, K, N) && !PreciseActivations && EnableMmaV6)
        {
            // the fast path: activations packed to bf16 once (cvt-rn rounding, as KernelBf16Dense staged them), then the cp.async / ldmatrix V6 pipeline
            long words = (long)M * K / 2;
            EnsurePackA(words);
            _packBf16 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, UV>(PackBf16Impl);
            _packBf16((int)words, x.SubView(0, (long)M * K), _packA!.View.SubView(0, words));
            _mmaV6Epi ??= _acc.LoadStreamKernel<ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, BV, FV, FV, int, int, int, int, int, int>(MmaGemm.KernelBf16PackedV6Epi);
            int tilesV6 = ((M + MmaGemm.BM - 1) / MmaGemm.BM) * ((N + MmaGemm.BN - 1) / MmaGemm.BN);
            _mmaV6Epi(new KernelConfig(tilesV6, MmaGemm.V5Threads), _packA.View.SubView(0, words).Cast<uint, U4>(), w.Cast<BFloat16, U4>(), b, o, o, M, K, N, bias.HasValue ? 1 : 0, (int)act, 0);
            return;
        }
        if (UseMma(M, K, N) && PreciseActivations && F16SplitActivations)
        {
            PrepareGemmScales(x, w, M, K, N);
            _mmaLinearF16x2 ??= _acc.LoadStreamKernel<ArrayView1D<F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, BV, FV, FV, UV, int, int, int, int, int, int>(MmaGemm.KernelF16x2Dense);
            int tilesF = ((M + MmaGemm.BM - 1) / MmaGemm.BM) * ((N + MmaGemm.BN - 1) / MmaGemm.BN);
            _mmaLinearF16x2(new KernelConfig(tilesF, MmaGemm.Threads), x.Cast<float, F4>(), w.Cast<BFloat16, U4>(), b, o, o, _gemmScl!.View, M, K, N, bias.HasValue ? 1 : 0, (int)act, 0);
            return;
        }
        if (UseMma(M, K, N))
        {
            var kernel = PreciseActivations
                ? (_mmaLinearX2 ??= _acc.LoadStreamKernel<ArrayView1D<F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, BV, FV, FV, IV, int, int, int, int, int, int, int>(MmaGemm.KernelBf16x2Dense))
                : (_mmaLinear ??= _acc.LoadStreamKernel<ArrayView1D<F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, BV, FV, FV, IV, int, int, int, int, int, int, int>(MmaGemm.KernelBf16Dense));
            _noNbr ??= _acc.Allocate1D<int>(1);
            int tiles = ((M + MmaGemm.BM - 1) / MmaGemm.BM) * ((N + MmaGemm.BN - 1) / MmaGemm.BN);
            kernel(new KernelConfig(tiles, MmaGemm.Threads), x.Cast<float, F4>(), w.Cast<BFloat16, U4>(), b, o, o, _noNbr.View, M, K, N, 0, bias.HasValue ? 1 : 0, (int)act, 0);
            return;
        }
        if (UseTiled(K) && TiledGemm.Fits(M, K, N))
        {
            _tiledBf16 ??= _acc.LoadStreamKernel<FV, UV, UV, FV, FV, IV, int, int, int, int, int, int, int>(TiledGemm.For(_acc, TiledGemm.ModeBf16));
            EnsureDummies();
            int tiles = ((M + TiledGemm.BM - 1) / TiledGemm.BM) * ((N + TiledGemm.BN - 1) / TiledGemm.BN);
            _tiledBf16(new KernelConfig(tiles, TiledGemm.Threads), x, w.Cast<BFloat16, uint>(), bias.HasValue ? BiasWords(bias.Value) : _dummyU!.View,
                o, _dummyF!.View, _noNbr!.View, M, K, N, 0, bias.HasValue ? 1 : 0, (int)act, 0);
            return;
        }
        _linear ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, BV, BV, FV, int, int, int, int, int>(LinearImpl);
        _linear(M * N, x, w, b, o, M, K, N, bias.HasValue ? 1 : 0, (int)act);
    }

    /// <summary>
    /// The fast tensor-core path (bf16 activations) packs the activations once and runs MmaGemm.KernelBf16PackedV6Epi (cp.async, ldmatrix, three stages)
    /// instead of KernelBf16Dense (register-staged). MEASURED 2026-11-28 RTX 4070: V6 46.3 TFLOPS where the dense kernel is 29.3 (M 1600, 4096 -> 4096);
    /// cuBLAS bf16 50-54 on the DiT shapes. Env ML_MMA_V6=0 = the dense kernel (A/B).
    /// </summary>
    public static bool EnableMmaV6 { get; set; } = Environment.GetEnvironmentVariable("ML_MMA_V6") != "0";
    private Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, BV, FV, FV, int, int, int, int, int, int>? _mmaV6Epi;
    private Action<Index1D, FV, UV>? _packBf16;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _packA;
    private readonly List<MemoryBuffer1D<uint, Stride1D.Dense>> _retiredPackA = new();   // outgrown packs: queued launches may still read them
    // o[i] = bf16(x[2i]) | bf16(x[2i + 1]) << 16, round to nearest even (cvt.rn.bf16x2's rounding for finite values)
    private static void PackBf16Impl(Index1D i, FV x, UV o)
    {
        uint a = (uint)Interop.FloatAsInt(x[2L * i]), b = (uint)Interop.FloatAsInt(x[2L * i + 1]);
        a = (a + 0x7FFFu + ((a >> 16) & 1u)) >> 16;
        b = (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
        o[i] = a | (b << 16);
    }
    private void EnsurePackA(long words)
    {
        if (_packA != null && _packA.Length >= words) return;
        if (_packA != null) _retiredPackA.Add(_packA);
        _packA = _acc.Allocate1D<uint>(Math.Max(words, (_packA?.Length ?? 0) * 3 / 2));
    }

    // ---------------------------------------------------------------------------------------------------
    // Small-M Linear (a GEMV per row): one 256-thread group per (row m, block of GemvCols outputs). Each thread sums its slice of K (k = tid, tid + 256, ...)
    // for the block's outputs, then a shared-memory tree adds the 256 partials. W is read once per row, coalesced; the sum is short runs then a tree
    // (near-pairwise accuracy) where the tiled GEMM ran one register through all of K. MEASURED reason (Plans/gemm-accumulation-precision-2026-11-28.md):
    // Anima's M = 1 adaLN modulations carried most of its per-call error (4.8e-6 from float64 on the first one; ComfyUI's fp32 2.6e-7), and the 128-row
    // tiled GEMM used 1 of its 128 rows there.
    // ---------------------------------------------------------------------------------------------------
    private const int GemvThreads = 256, GemvCols = 8;
    /// <summary>Linears with fewer rows than this run the GEMV (<see cref="EnableGemv"/>).</summary>
    public const int GemvMaxRows = 4;

    /// <summary>
    /// The rows a row-chunked loop's next chunk takes: <paramref name="chunk"/>, or every remaining row when fewer than 16 would be left after it. A chunk is
    /// then never shorter than the tensor-core GEMM's 16 rows (nor a GEMV's 1 to 3) unless the whole span is: <see cref="Linear"/> picks its kernel by row
    /// count, so a short last chunk would round differently from the same rows in one call. Chunked loops stay bit-identical to one call, except on the
    /// <see cref="PreciseActivations"/> fp16-split path, whose scale is max|x| of the call (a chunk takes its own: ~4e-7 relative, LTX-2). Buffers for one chunk
    /// hold <paramref name="chunk"/> + <see cref="ChunkSlack"/> rows.
    /// </summary>
    internal static int NextChunk(int remaining, int chunk) => remaining <= chunk + ChunkSlack ? remaining : chunk;
    /// <summary>The rows a chunk may take past its nominal size (<see cref="NextChunk"/>).</summary>
    internal const int ChunkSlack = 15;
    /// <summary>The small-M GEMV path (env ML_GEMV=0 turns it off for A/B).</summary>
    public static bool EnableGemv { get; set; } = Environment.GetEnvironmentVariable("ML_GEMV") != "0";
    private Action<KernelConfig, FV, BV, BV, FV, int, int, int, int>? _gemv;
    private static void GemvImpl(FV x, BV w, BV bias, FV o, int K, int N, int hasBias, int act)
    {
        int nb = (N + GemvCols - 1) / GemvCols;
        int m = Grid.IdxX / nb, n0 = (Grid.IdxX % nb) * GemvCols, tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(GemvCols * GemvThreads);
        long xb = (long)m * K;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f, s4 = 0f, s5 = 0f, s6 = 0f, s7 = 0f;
        long w0 = (long)n0 * K;
        int cols = N - n0 < GemvCols ? N - n0 : GemvCols;
        for (int k = tid; k < K; k += GemvThreads)
        {
            float v = x[xb + k];
            s0 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + k]), s0);
            if (cols > 1) s1 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + K + k]), s1);
            if (cols > 2) s2 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + 2L * K + k]), s2);
            if (cols > 3) s3 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + 3L * K + k]), s3);
            if (cols > 4) s4 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + 4L * K + k]), s4);
            if (cols > 5) s5 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + 5L * K + k]), s5);
            if (cols > 6) s6 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + 6L * K + k]), s6);
            if (cols > 7) s7 = float.MultiplyAddEstimate(v, PrecisionConvert.ConvertToSingle(w[w0 + 7L * K + k]), s7);
        }
        sh[tid] = s0; sh[GemvThreads + tid] = s1; sh[2 * GemvThreads + tid] = s2; sh[3 * GemvThreads + tid] = s3;
        sh[4 * GemvThreads + tid] = s4; sh[5 * GemvThreads + tid] = s5; sh[6 * GemvThreads + tid] = s6; sh[7 * GemvThreads + tid] = s7;
        Group.Barrier();
        for (int st = GemvThreads / 2; st > 0; st >>= 1)
        {
            if (tid < st)
                for (int j = 0; j < GemvCols; j++) sh[j * GemvThreads + tid] += sh[j * GemvThreads + tid + st];
            Group.Barrier();
        }
        if (tid < cols)
        {
            float v = sh[tid * GemvThreads];
            if (hasBias != 0) v += PrecisionConvert.ConvertToSingle(bias[n0 + tid]);
            o[(long)m * N + n0 + tid] = KernelMath.Activate(v, act);
        }
    }
    private bool UseGemv(int M) => EnableGemv && M < GemvMaxRows && _acc.MaxNumThreadsPerGroup >= GemvThreads && _acc.AcceleratorType != AcceleratorType.WebGL;

    /// <summary>
    /// With <see cref="PreciseActivations"/> on the tensor cores: split the activations into fp16 hi + lo at a power-of-two scale (22 bits; MmaGemm.KernelF16x2Dense)
    /// instead of bf16 hi + lo (16 bits; KernelBf16x2Dense). Same two MMA passes. MEASURED 2026-11-28 RTX 4070 (Benchmark_Gemm_VsCublas): the bf16 split was 2.5e-6
    /// from float64 at ~20 TFLOPS where cuBLAS fp32 is 3.1e-7 at 17 (Plans/gemm-accumulation-precision-2026-11-28.md). Static: env ML_PRECISE_SPLIT=bf16 turns it off (A/B).
    /// </summary>
    public static bool F16SplitActivations { get; set; } = Environment.GetEnvironmentVariable("ML_PRECISE_SPLIT") != "bf16";
    private Action<KernelConfig, ArrayView1D<F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, BV, FV, FV, UV, int, int, int, int, int, int>? _mmaLinearF16x2;
    private Action<Index1D, FV, FV, UV, int, int, int, int, int, int>? _gemmMaxAbs;
    private Action<Index1D, BV, UV, long, int>? _maxAbsBf16;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _gemmScl;

    // max |w| of a bf16 tensor as fp32 bits into dst[slot] (zero it first): a grid-stride loop, a warp max, one atomic per warp. Launch MmaAttention.MaxAbsThreads.
    private static void MaxAbsBf16Impl(Index1D i, BV src, UV dst, long n, int slot)
    {
        uint m = 0u;
        for (long x = i.X; x < n; x += MmaAttention.MaxAbsThreads)
        {
            uint b = (uint)Interop.FloatAsInt(PrecisionConvert.ConvertToSingle(src[x])) & 0x7FFFFFFFu;
            m = b > m ? b : m;
        }
        for (int d = 1; d < 32; d <<= 1) { uint v = Warp.ShuffleXor(m, d); m = v > m ? v : m; }
        if (Warp.LaneIdx == 0) Atomic.Max(ref dst[slot], m);
    }

    // The scales KernelF16x2Dense reads, on the stream: _gemmScl[0] = max|x|, [1] = max|w|, both of THIS call. Not cached per weight buffer: streamed
    // blocks and dequantised fp8 weights reuse one device buffer for different tensors (2026-11-28: a cache keyed by the buffer gave FLUX.1 and LTX-2 a
    // stale, smaller max, an fp16 overflow and NaN from the deep blocks on).
    private void PrepareGemmScales(FV x, BV w, int M, int K, int N)
    {
        EnsureDummies();
        _gemmScl ??= _acc.Allocate1D<uint>(2);
        _gemmMaxAbs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, UV, int, int, int, int, int, int>(MmaAttention.MaxAbs);
        _maxAbsBf16 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, BV, UV, long, int>(MaxAbsBf16Impl);
        _gemmScl.MemSetToZero();
        _gemmMaxAbs(MmaAttention.MaxAbsThreads, x, _dummyF!.View, _gemmScl.View, 0, M, K, 0, K, 0);
        _maxAbsBf16(MmaAttention.MaxAbsThreads, w.SubView(0, (long)N * K), _gemmScl.View, (long)N * K, 1);
    }

    /// <summary>
    /// Portable register-tiled path (<see cref="TiledGemm"/>) for every backend without the tensor-core kernels: WebGPU, OpenCL, CPU, and CUDA with
    /// TRELLIS2_MMA=0. TRELLIS2_TILED=0 forces the one-thread-per-output reference kernel.
    /// </summary>
    public static bool EnableTiled = Environment.GetEnvironmentVariable("TRELLIS2_TILED") != "0";
    internal bool UseTiled(int K) => TiledOn(_acc, K);
    internal static bool TiledOn(Accelerator acc, int K) => EnableTiled && K % TiledGemm.BK == 0 && acc.MaxNumThreadsPerGroup >= TiledGemm.Threads && acc.AcceleratorType != AcceleratorType.WebGL;   // WebGL has no shared memory

    /// <summary>
    /// WebGPU: begins to build the tiled GEMMs' pipelines in the background, one for each of <paramref name="modes"/> (<see cref="TiledGemm.For"/>), side by side. A loader calls it before it opens its file, so that the download or
    /// the reading covers the build; a model's first launch waited for it otherwise, with nothing to see on the page. Nothing happens for one that is built or being built. The task is for tests.
    /// </summary>
    internal static async Task BuildGemmAhead(Accelerator accelerator, params int[] modes)
    {
        if (accelerator is not global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web || !TiledOn(accelerator, TiledGemm.BK)) return;
        await Task.Yield();                                  // the kernel's translation is synchronous: the caller begins its download first
        try { await Task.WhenAll(modes.Select(m => web.PrecompileAsync(TiledGemm.For(accelerator, m), new Index3D(TiledGemm.Threads, 1, 1)))); }
        catch (Exception) { /* the first launch builds it then, and reports what is wrong */ }
    }
    private Action<KernelConfig, FV, UV, UV, FV, FV, IV, int, int, int, int, int, int, int>? _tiledBf16;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _dummyU;
    private MemoryBuffer1D<float, Stride1D.Dense>? _dummyF;

    // The tiled GEMM reads a bf16 bias as 32-bit words: Cast<BFloat16, uint> of an odd-length (or odd-start) view drops the last element (read past the binding:
    // wrong on WebGPU, see SparseKernels.BiasWords). Those get a zero-padded copy, made once per bias and kept.
    private readonly Dictionary<(object, long, long), MemoryBuffer1D<BFloat16, Stride1D.Dense>> _paddedBias = new();
    private UV BiasWords(BV bias)
    {
        IContiguousArrayView cv = bias.BaseView;
        if ((bias.Length & 1) == 0 && (cv.Index & 1) == 0) return bias.Cast<BFloat16, uint>();
        var key = ((object)cv.Buffer, cv.Index, bias.Length);
        if (!_paddedBias.TryGetValue(key, out var padded))
        {
            padded = _acc.Allocate1D<BFloat16>(bias.Length + 1);
            padded.MemSetToZero();
            padded.View.SubView(0, bias.Length).CopyFrom(bias);
            _paddedBias[key] = padded;
        }
        return padded.View.Cast<BFloat16, uint>();
    }
    private MemoryBuffer1D<BFloat16, Stride1D.Dense>? _dummyB, _dummyB2;
    private void EnsureDummies()
    {   // bound in place of absent operands: WebGPU forbids binding one buffer to two slots, so no operand may stand in for another
        _dummyU ??= _acc.Allocate1D<uint>(1); _dummyF ??= _acc.Allocate1D<float>(1); _noNbr ??= _acc.Allocate1D<int>(1);
        _dummyB ??= _acc.Allocate1D<BFloat16>(2); _dummyB2 ??= _acc.Allocate1D<BFloat16>(2);
    }

    // Activate (the epilogue activation) lives in KernelMath (SpawnDev.ILGPU.ML.Kernels): the generated GEMMs there call it too.

    // ---------------------------------------------------------------------------------------------------
    // SiLU on a vector (adaLN_modulation = SiLU -> Linear)
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, FV, FV>? _silu;
    private static void SiluImpl(Index1D i, FV x, FV o) => o[i] = KernelMath.Activate(x[i], 1);
    public void Silu(FV x, FV o, int count)
    {
        _silu ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV>(SiluImpl);
        _silu(count, x, o);
    }

    // ---------------------------------------------------------------------------------------------------
    // modv = bf16 per-block modulation parameter + fp32 shared modulation   ((self.modulation + mod))
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, BV, FV, FV>? _addBf16;
    private static void AddBf16Impl(Index1D i, BV a, FV b, FV o) => o[i] = PrecisionConvert.ConvertToSingle(a[i]) + b[i];
    public void AddBf16(BV a, FV b, FV o, int count)
    {
        _addBf16 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, BV, FV, FV>(AddBf16Impl);
        _addBf16(count, a, b, o);
    }

    // ---------------------------------------------------------------------------------------------------
    // LayerNorm over the last dim. modulate: out = LN(x) * (1 + mod[scaleOff+c]) + mod[shiftOff+c]
    //                              affine:   out = LN(x) * gamma[c] + beta[c]     (bf16)
    //                              plain:    out = LN(x)
    // eps is the reference's: 1e-6 inside the blocks, torch's default 1e-5 for the final F.layer_norm.
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, FV, FV, FV, BV, BV, int, int, int, int, float>? _layerNorm;
    private static void LayerNormImpl(Index1D m, FV x, FV o, FV mod, BV gamma, BV beta, int C, int mode, int shiftOff, int scaleOff, float eps)
    {
        long b = (long)(int)m * C;
        float mean = 0f;
        for (int c = 0; c < C; c++) mean += x[b + c];
        mean /= C;
        float var = 0f;
        for (int c = 0; c < C; c++) { float d = x[b + c] - mean; var = float.MultiplyAddEstimate(d, d, var); }
        float rstd = 1f / MathF.Sqrt(var / C + eps);
        for (int c = 0; c < C; c++)
        {
            float v = (x[b + c] - mean) * rstd;
            if (mode == 1) v = v * (1f + mod[scaleOff + c]) + mod[shiftOff + c];
            else if (mode == 2) v = v * PrecisionConvert.ConvertToSingle(gamma[c]) + PrecisionConvert.ConvertToSingle(beta[c]);
            o[b + c] = v;
        }
    }

    // One 256-thread group per row (rows are 1536 wide): two block reductions (mean, then variance of the centred values), then the
    // elementwise part. The one-thread-per-row form above is kept for backends whose groups cannot be 256 wide (the CPU accelerator).
    private const int NormGroup = 256;
    private Action<KernelConfig, FV, FV, FV, BV, BV, int, int, int, int, float>? _layerNormGroup;
    private static void LayerNormGroupImpl(FV x, FV o, FV mod, BV gamma, BV beta, int C, int mode, int shiftOff, int scaleOff, float eps)
    {
        int row = Grid.IdxX, t = Group.IdxX;
        long b = (long)row * C;
        var sh = SharedMemory.Allocate<float>(NormGroup);
        float s = 0f;
        for (int c = t; c < C; c += NormGroup) s += x[b + c];
        sh[t] = s;
        Group.Barrier();
        for (int st = NormGroup / 2; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; Group.Barrier(); }
        float mean = sh[0] / C;
        Group.Barrier();
        float q = 0f;
        for (int c = t; c < C; c += NormGroup) { float d = x[b + c] - mean; q = float.MultiplyAddEstimate(d, d, q); }
        sh[t] = q;
        Group.Barrier();
        for (int st = NormGroup / 2; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; Group.Barrier(); }
        float rstd = 1f / MathF.Sqrt(sh[0] / C + eps);
        for (int c = t; c < C; c += NormGroup)
        {
            float v = (x[b + c] - mean) * rstd;
            if (mode == 1) v = v * (1f + mod[scaleOff + c]) + mod[shiftOff + c];
            else if (mode == 2) v = v * PrecisionConvert.ConvertToSingle(gamma[c]) + PrecisionConvert.ConvertToSingle(beta[c]);
            o[b + c] = v;
        }
    }

    private void LayerNormCore(FV x, FV o, FV mod, BV gamma, BV beta, int rows, int C, int mode, int shiftOff, int scaleOff, float eps)
    {
        // operands the mode does not read are bound to 1-element placeholders: WebGPU cannot bind an empty (default) view
        EnsureDummies();
        if (mode != 1) mod = _dummyF!.View;
        if (mode != 2) { gamma = _dummyB!.View; beta = _dummyB2!.View; }
        if (_acc.MaxGroupSize.X >= NormGroup)
        {
            _layerNormGroup ??= _acc.LoadStreamKernel<FV, FV, FV, BV, BV, int, int, int, int, float>(LayerNormGroupImpl);
            _layerNormGroup(new KernelConfig(rows, NormGroup), x, o, mod, gamma, beta, C, mode, shiftOff, scaleOff, eps);
            return;
        }
        _layerNorm ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, BV, BV, int, int, int, int, float>(LayerNormImpl);
        _layerNorm(rows, x, o, mod, gamma, beta, C, mode, shiftOff, scaleOff, eps);
    }

    /// <summary>norm(x) * (1 + scale) + shift with shift/scale read from <paramref name="mod"/> (adaLN, share_mod).</summary>
    public void LayerNormModulate(FV x, FV o, FV mod, int shiftOff, int scaleOff, int rows, int C, float eps)
        => LayerNormCore(x, o, mod, default, default, rows, C, 1, shiftOff, scaleOff, eps);

    /// <summary>norm(x) * gamma + beta (elementwise_affine=True), bf16 parameters.</summary>
    public void LayerNormAffine(FV x, FV o, BV gamma, BV beta, int rows, int C, float eps)
        => LayerNormCore(x, o, default, gamma, beta, rows, C, 2, 0, 0, eps);

    /// <summary>norm(x) with no parameters (F.layer_norm(h, h.shape[-1:])).</summary>
    public void LayerNormPlain(FV x, FV o, int rows, int C, float eps)
        => LayerNormCore(x, o, default, default, default, rows, C, 0, 0, 0, eps);

    // ---------------------------------------------------------------------------------------------------
    // x[m,c] += gate[c] * h[m,c]     (gateOff < 0: plain residual add)
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, FV, FV, FV, int, int>? _gateResidual;
    private static void GateResidualImpl(Index1D i, FV x, FV h, FV mod, int gateOff, int C)
    {
        float g = gateOff < 0 ? 1f : mod[gateOff + i % C];
        x[i] = float.MultiplyAddEstimate(g, h[i], x[i]);
    }
    public void GateResidual(FV x, FV h, FV mod, int gateOff, int count, int C)
    {
        _gateResidual ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int>(GateResidualImpl);
        if (gateOff < 0) { EnsureDummies(); mod = _dummyF!.View; }   // plain residual: the unread gate binds a placeholder (WebGPU cannot bind an empty view)
        _gateResidual(count, x, h, mod, gateOff, C);
    }

    // ---------------------------------------------------------------------------------------------------
    // Per-head RMS norm (F.normalize(x, dim=-1) * gamma[h,:] * sqrt(D)), optional 3-D RoPE, IN PLACE.
    // Vector (n, h) lives at buf[n*stride + off + h*D .. + D). phases = [N, D/2, 2] (cos, sin).
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, FV, BV, FV, int, int, int, int, int>? _headNorm;
    private static void HeadNormImpl(Index1D i, FV buf, BV gamma, FV phases, int stride, int off, int H, int D, int useRope)
    {
        int h = i % H, n = i / H;
        long b = (long)n * stride + off + h * D;
        float ss = 0f;
        for (int d = 0; d < D; d++) { float v = buf[b + d]; ss = float.MultiplyAddEstimate(v, v, ss); }
        // torch F.normalize: x / max(||x||, 1e-12)
        float inv = 1f / MathF.Max(MathF.Sqrt(ss), 1e-12f);
        float scale = MathF.Sqrt((float)D);
        int pairs = D / 2;
        for (int p = 0; p < pairs; p++)
        {
            float x0 = buf[b + 2 * p] * inv * PrecisionConvert.ConvertToSingle(gamma[h * D + 2 * p]) * scale;
            float x1 = buf[b + 2 * p + 1] * inv * PrecisionConvert.ConvertToSingle(gamma[h * D + 2 * p + 1]) * scale;
            if (useRope != 0)
            {
                long pi = ((long)n * pairs + p) * 2;
                float c = phases[pi], s = phases[pi + 1];
                float r0 = x0 * c - x1 * s;
                float r1 = x0 * s + x1 * c;
                x0 = r0; x1 = r1;
            }
            buf[b + 2 * p] = x0;
            buf[b + 2 * p + 1] = x1;
        }
    }
    // One 32-lane warp per (token, head) vector: the lanes split the D/2 pairs, the sum of squares is a shuffle reduction.
    private Action<KernelConfig, FV, BV, FV, int, int, int, int, int>? _headNormWarp;
    private static void HeadNormWarpImpl(FV buf, BV gamma, FV phases, int stride, int off, int H, int D, int useRope)
    {
        int vec = Grid.IdxX, lane = Group.IdxX;
        int h = vec % H, n = vec / H;
        long b = (long)n * stride + off + h * D;
        int pairs = D / 2;
        float ss = 0f;
        for (int p = lane; p < pairs; p += 32)
        {
            float x0 = buf[b + 2 * p], x1 = buf[b + 2 * p + 1];
            ss += x0 * x0 + x1 * x1;
        }
        for (int m = 16; m > 0; m >>= 1) ss += Warp.ShuffleXor(ss, m);
        float inv = 1f / MathF.Max(MathF.Sqrt(ss), 1e-12f);
        float scale = MathF.Sqrt((float)D);
        for (int p = lane; p < pairs; p += 32)
        {
            float x0 = buf[b + 2 * p] * inv * PrecisionConvert.ConvertToSingle(gamma[h * D + 2 * p]) * scale;
            float x1 = buf[b + 2 * p + 1] * inv * PrecisionConvert.ConvertToSingle(gamma[h * D + 2 * p + 1]) * scale;
            if (useRope != 0)
            {
                long pi = ((long)n * pairs + p) * 2;
                float c = phases[pi], sn = phases[pi + 1];
                float r0 = x0 * c - x1 * sn;
                float r1 = x0 * sn + x1 * c;
                x0 = r0; x1 = r1;
            }
            buf[b + 2 * p] = x0;
            buf[b + 2 * p + 1] = x1;
        }
    }
    public void HeadNorm(FV buf, BV gamma, FV? phases, int N, int stride, int off, int H, int D)
    {
        if (_acc.AcceleratorType == AcceleratorType.Cuda)
        {
            _headNormWarp ??= _acc.LoadStreamKernel<FV, BV, FV, int, int, int, int, int>(HeadNormWarpImpl);
            EnsureDummies();
            _headNormWarp(new KernelConfig(N * H, 32), buf, gamma, phases ?? _dummyF!.View, stride, off, H, D, phases.HasValue ? 1 : 0);
            return;
        }
        _headNorm ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, BV, FV, int, int, int, int, int>(HeadNormImpl);
        EnsureDummies();   // an absent RoPE table binds a placeholder: WebGPU forbids binding buf twice
        _headNorm(N * H, buf, gamma, phases ?? _dummyF!.View, stride, off, H, D, phases.HasValue ? 1 : 0);
    }

    // ---------------------------------------------------------------------------------------------------
    // 3-D RoPE phase table from integer token coordinates. coords = [N,3]. Layout of the pair index p:
    // axis-major (axis = p / freqDim, j = p % freqDim), padded with angle 0 up to D/2 (RotaryPositionEmbedder).
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, IV, FV, int, int, float, float>? _ropePhases;
    private static void RopePhasesImpl(Index1D i, IV coords, FV phases, int pairs, int freqDim, float freqLo, float freqHi)
    {
        int n = i / pairs, p = i % pairs;
        float angle = 0f;
        if (p < 3 * freqDim)
        {
            int axis = p / freqDim, j = p % freqDim;
            float freq = freqLo / MathF.Pow(freqHi, (float)j / freqDim);
            angle = coords[n * 3 + axis] * freq;
        }
        phases[2 * i] = MathF.Cos(angle);
        phases[2 * i + 1] = MathF.Sin(angle);
    }
    public void RopePhases(IV coords, FV phases, int N, int headDim, float freqLo = 1f, float freqHi = 10000f)
    {
        _ropePhases ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, FV, int, int, float, float>(RopePhasesImpl);
        int pairs = headDim / 2;
        _ropePhases(N * pairs, coords, phases, pairs, pairs / 3, freqLo, freqHi);
    }

    // dense res^3 grid, 'ij' order (x slowest)
    private Action<Index1D, IV, int>? _gridCoords;
    private static void GridCoordsImpl(Index1D n, IV coords, int res)
    {
        coords[n * 3] = n / (res * res);
        coords[n * 3 + 1] = n / res % res;
        coords[n * 3 + 2] = n % res;
    }
    public void GridCoords(IV coords, int res)
    {
        _gridCoords ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int>(GridCoordsImpl);
        _gridCoords(res * res * res, coords, res);
    }

    // ---------------------------------------------------------------------------------------------------
    // Layout moves for the dense latent: [C, N] <-> [N, C]
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, FV, FV, int, int>? _transpose;
    private static void TransposeImpl(Index1D i, FV src, FV dst, int rows, int cols)
    {
        // dst[c,r] = src[r,c]   (src is rows x cols)
        int r = i / cols, c = i % cols;
        dst[c * rows + r] = src[i];
    }
    public void Transpose(FV src, FV dst, int rows, int cols)
    {
        _transpose ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(TransposeImpl);
        _transpose(rows * cols, src, dst, rows, cols);
    }

    // ---------------------------------------------------------------------------------------------------
    // REFERENCE attention (materialises the scores): the oracle the flash kernel is held to. Fine up to the
    // dense 4096-token sparse-structure stage; NOT the production path for the SLat stages.
    // q at q[i*qStride + qOff + h*D], k at k[j*kStride + kOff + h*D], v at v[j*kStride + vOff + h*D].
    // ---------------------------------------------------------------------------------------------------
    private Action<Index1D, FV, FV, FV, int, int, int, int, int, int, int, int, float>? _scores;
    private static void ScoresImpl(Index1D idx, FV q, FV k, FV s, int Nq, int Nk, int H, int D, int qStride, int qOff, int kStride, int kOff, float scale)
    {
        long jj = idx % Nk; long rest = idx / Nk; int i = (int)(rest % Nq); int h = (int)(rest / Nq);
        long qb = (long)i * qStride + qOff + h * D, kb = jj * kStride + kOff + h * D;
        float acc = 0f;
        for (int d = 0; d < D; d++) acc = float.MultiplyAddEstimate(q[qb + d], k[kb + d], acc);
        s[idx] = acc * scale;
    }
    // q and k as slices of ONE buffer (packed self-attention): one binding. WebGPU refuses the same buffer on two storage bindings ("Storage buffer aliasing
    // detected in kernel 'ScoresImpl'": Trellis2_BiasedAttention's packed case on the reference kernels, first WebGPU run 2026-11-17).
    private Action<Index1D, FV, FV, int, int, int, int, int, int, int, int, float>? _scoresSelf;
    private static void ScoresSelfImpl(Index1D idx, FV qk, FV s, int Nq, int Nk, int H, int D, int qStride, int qOff, int kStride, int kOff, float scale)
    {
        long jj = idx % Nk; long rest = idx / Nk; int i = (int)(rest % Nq); int h = (int)(rest / Nq);
        long qb = (long)i * qStride + qOff + h * D, kb = jj * kStride + kOff + h * D;
        float acc = 0f;
        for (int d = 0; d < D; d++) acc = float.MultiplyAddEstimate(qk[qb + d], qk[kb + d], acc);
        s[idx] = acc * scale;
    }
    // the reference kernels' scores, on the kernel that fits how q and k / v were passed
    private void Scores(int count, FV q, FV kv, FV scores, int Nq, int Nk, int H, int D, int qStride, int qOff, int kvStride, int kOff, float scale)
    {
        IContiguousArrayView qv = q.BaseView, kvv = kv.BaseView;
        if (qv.Buffer == kvv.Buffer)
        {
            if (qv.Index != kvv.Index) throw new ArgumentException("q and kv share a buffer but start at different offsets; pass the same view with offsets");
            _scoresSelf ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, int, int, int, float>(ScoresSelfImpl);
            _scoresSelf(count, q, scores, Nq, Nk, H, D, qStride, qOff, kvStride, kOff, scale);
            return;
        }
        _scores ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int, int, int, int, float>(ScoresImpl);
        _scores(count, q, kv, scores, Nq, Nk, H, D, qStride, qOff, kvStride, kOff, scale);
    }
    private Action<Index1D, FV, int>? _softmaxRows;
    private static void SoftmaxRowsImpl(Index1D row, FV s, int Nk)
    {
        long b = (long)(int)row * Nk;
        float mx = float.NegativeInfinity;
        for (int j = 0; j < Nk; j++) mx = MathF.Max(mx, s[b + j]);
        float sum = 0f;
        for (int j = 0; j < Nk; j++) { float e = IntrinsicMath.Fast.Exp(s[b + j] - mx); s[b + j] = e; sum += e; }
        float inv = 1f / sum;
        for (int j = 0; j < Nk; j++) s[b + j] *= inv;
    }
    // WebGL's flat form (transform feedback captures ONE element per store site per thread, so a thread cannot rewrite its row): the row's max and its sum of
    // exp(x - max) from one thread a row (two store sites), then exp(x - max) * (1 / sum) per element in place: SoftmaxRowsImpl's arithmetic
    private Action<Index1D, FV, FV, int>? _rowStats;
    private Action<Index1D, FV, FV, int>? _rowNormalize;
    private static void RowStatsImpl(Index1D row, FV s, FV stats, int Nk)
    {
        long b = (long)(int)row * Nk;
        float mx = float.NegativeInfinity;
        for (int j = 0; j < Nk; j++) mx = MathF.Max(mx, s[b + j]);
        float sum = 0f;
        for (int j = 0; j < Nk; j++) sum += IntrinsicMath.Fast.Exp(s[b + j] - mx);
        stats[2 * row] = mx;
        stats[2 * row + 1] = 1f / sum;
    }
    private static void RowNormalizeImpl(Index1D i, FV s, FV stats, int Nk)
    {
        long row = (long)(int)i / Nk;
        s[i] = IntrinsicMath.Fast.Exp(s[i] - stats[2 * row]) * stats[2 * row + 1];
    }
    private MemoryBuffer1D<float, Stride1D.Dense>? _rowStatsBuf;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredRowStats = new();   // outgrown: queued launches may still read them

    /// <summary>Softmax of every row of <paramref name="s"/> [rows, Nk] in place (WebGL: the flat two-kernel form; elsewhere one thread a row).</summary>
    private void SoftmaxRows(FV s, int rows, int Nk)
    {
        if (_acc.AcceleratorType != AcceleratorType.WebGL)
        {
            _softmaxRows ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, int>(SoftmaxRowsImpl);
            _softmaxRows(rows, s, Nk);
            return;
        }
        if (_rowStatsBuf == null || _rowStatsBuf.Length < 2L * rows)
        {
            if (_rowStatsBuf != null) _retiredRowStats.Add(_rowStatsBuf);
            _rowStatsBuf = _acc.Allocate1D<float>(2L * rows);
        }
        _rowStats ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int>(RowStatsImpl);
        _rowNormalize ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int>(RowNormalizeImpl);
        _rowStats(rows, s, _rowStatsBuf.View, Nk);
        _rowNormalize((int)((long)rows * Nk), s, _rowStatsBuf.View, Nk);
    }

    private Action<Index1D, FV, FV, FV, int, int, int, int, int, int>? _pv;
    private static void PvImpl(Index1D idx, FV p, FV v, FV o, int Nq, int Nk, int H, int D, int vStride, int vOff)
    {
        int d = idx % D; int rest = idx / D; int h = rest % H; int i = rest / H;
        long pb = ((long)h * Nq + i) * Nk;
        float acc = 0f;
        for (int j = 0; j < Nk; j++) acc = float.MultiplyAddEstimate(p[pb + j], v[(long)j * vStride + vOff + h * D + d], acc);
        o[idx] = acc;
    }

    private Action<KernelConfig, FV, UV, FV, int, int, int, int, int, int, int, int>? _flash;
    private Action<Index1D, FV, UV>? _toBf16Pairs;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _kv16;
    private Action<KernelConfig, FV, UV, FV, UV, int, int, int, int, int, int, int, int>? _flashExact;
    private Action<KernelConfig, FV, UV, FV, FV, int, int, int, int, int, int, int, int, int>? _flashBias;   // BiasedAttention on the tensor cores
    private Action<KernelConfig, FV, UV, FV, FV, UV, int, int, int, int, int, int, int, int, int>? _flashExactBias;
    private Action<Index1D, FV, UV, FV, UV, int, int, int, int, int>? _splitPairs;
    private Action<Index1D, FV, UV, FV, UV, int, int, int, int, int>? _splitHeads, _splitHeadsSm75;
    private readonly Action<KernelConfig, FV, UV, FV, UV, int, int, int, int, int, int, int, int, int>?[] _flashWidth = new Action<KernelConfig, FV, UV, FV, UV, int, int, int, int, int, int, int, int, int>?[2 * MmaAttentionWidths.Widths.Length];
    private Action<KernelConfig, FV, FV, UV, int, int, int, int, int, int, int, int>? _maxAbsHeads;
    private Action<Index1D, FV, FV, UV, int, int, int, int, int, int>? _maxAbs;
    private Action<Index1D, FV, FV, int, int, int>? _keyMean;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _kvSplit;
    private MemoryBuffer1D<float, Stride1D.Dense>? _kMean;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _scl;   // the exact kernels' three maxima (q, centred k, v)

    private static uint Bf16Bits(float f)
    {
        uint bits = (uint)Interop.FloatAsInt(f);
        return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
    }
    private static void ToBf16PairsImpl(Index1D i, FV src, UV dst) => dst[i] = Bf16Bits(src[2 * i]) | (Bf16Bits(src[2 * i + 1]) << 16);

    /// <summary>The most query x key x head products one portable-attention dispatch covers (default 2^28: ~1.4e11 flops at head width 128, a fraction of a second even on a slow GPU); larger attentions run as several dispatches. Settable for tests.</summary>
    public static long MaxAttentionPairsPerDispatch { get; set; } = long.TryParse(Environment.GetEnvironmentVariable("TRELLIS2_ATTN_PAIRS"), out var ap) && ap > 0 ? ap : 1L << 28;

    /// <summary>True when <see cref="Attention"/> runs a flash kernel (no score matrix, <c>scores</c> may be default): the tensor-core one or the portable one.</summary>
    public bool UsesFlashAttention(int headDim) => UsesMmaAttention(headDim) || UsesMmaExactAttention(headDim) || UsesMmaWidthAttention(headDim) || UsesTiledAttention(headDim);
    /// <summary>
    /// With <see cref="PreciseActivations"/> on a tensor-core card: run head-width-128 attention on <see cref="MmaAttention.KernelExact"/> (q, k, v and the
    /// probabilities as hi + lo fp16 halves at power-of-two scales, three MMAs per product, fp32 sums: fp32 accuracy) instead of the portable fp32 kernel.
    /// The halves were bf16 until 2026-11-19 (16 bits a value; fp16's 22 bits: 3e-6 -> 6e-8 from float64 on LTX-2's guided self-attention, see
    /// gen_mma_attention.py); the clip test below ran the bf16 form.
    /// On by default (<see cref="DefaultExactTensorCoreAttention"/>; env TRELLIS2_MMA_EXACT_ATTN=0 turns it off for new instances). DECIDED 2026-11-18 by a
    /// pre-registered test: LTX-2 distilled 768 x 512 x 121 clips, seeds 42 / 7 / 1234, mean |frame difference| (0..255) from the CUDA fp32-kernel clip:
    /// this kernel 0.0230 / 0.0075 / 0.0213 (mean 0.0173), the OpenCL fp32 path 0.0205 / 0.0186 / 0.0221 (mean 0.0204): inside the spread the precise path
    /// already has between backends. (PreciseActivations = false, for scale: 3.09.)
    /// </summary>
    public bool ExactTensorCoreAttention { get; set; } = DefaultExactTensorCoreAttention;
    /// <summary>The default of <see cref="ExactTensorCoreAttention"/> for new instances: true unless env TRELLIS2_MMA_EXACT_ATTN=0. Settable (an app's setting).</summary>
    public static bool DefaultExactTensorCoreAttention { get; set; } = Environment.GetEnvironmentVariable("TRELLIS2_MMA_EXACT_ATTN") != "0";
    /// <summary>False: the exact tensor-core attention does not centre its keys (tests use it to show what the centring is worth; env TRELLIS2_ATTN_CENTER=0).</summary>
    public static bool CenterAttentionKeys { get; set; } = Environment.GetEnvironmentVariable("TRELLIS2_ATTN_CENTER") != "0";
    private bool UsesMmaExactAttention(int headDim)
        => EnableTensorCores && PreciseActivations && ExactTensorCoreAttention && SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(_acc) && headDim == MmaAttention.HeadDim;
    /// <summary>
    /// The head widths 40 / 80 / 160 (the SD 1.x UNet), 72 (the vision tower of Qwen3-VL and Qwen4) and 64 (most ViTs) on the tensor cores at fp32 accuracy (<see cref="MmaAttentionWidths"/>: <see cref="MmaAttention.KernelExact"/>'s
    /// fp16 hi / lo form, so on regardless of <see cref="PreciseActivations"/>): sm_80+ and Turing (sm_75, m16n8k8). Default true; env ML_MMA_WIDTHS=0 turns it off
    /// for new instances (A/B runs). 12-08: those widths were 46% of an SD 1.5 768 UNet call on the portable fp32 kernels, PyTorch fp16 10.6x faster overall.
    /// </summary>
    public bool WidthTensorCoreAttention { get; set; } = DefaultWidthTensorCoreAttention;
    /// <summary>The default of <see cref="WidthTensorCoreAttention"/> for new instances.</summary>
    public static bool DefaultWidthTensorCoreAttention { get; set; } = Environment.GetEnvironmentVariable("ML_MMA_WIDTHS") != "0";
    /// <summary>Head width 64 (DINOv3, CLIP, Depth Anything 3, Anima, LTX-Video 2B, UMT5) on these kernels too. Off until those models have run on them (env ML_MMA_WIDTH64=1).</summary>
    public static bool TensorCoreWidth64 { get; set; } = Environment.GetEnvironmentVariable("ML_MMA_WIDTH64") == "1";
    /// <summary>
    /// The fewest query-key pairs (heads x queries x keys) that heads of 64 take the width kernels for: below them the portable flash kernels are faster, the split of k and v costs more than it saves. The second is for sequence-major
    /// inputs in buffers of their own (<see cref="TryAttentionSeqMajor"/>), which the others have to transpose first. MEASURED 12-23, RTX 4070, 12 heads: head-major 257 tokens 0.083 -> 0.098 ms, 512 tokens 0.273 -> 0.194;
    /// sequence-major 64 tokens 0.042 -> 0.052, 128 tokens 0.163 -> 0.113. Heads of 72 gain from 16 tokens on. Settable for tests.
    /// </summary>
    internal static long Width64MinPairs { get; set; } = 1L << 21;
    internal static long Width64MinPairsSeqMajor { get; set; } = 1L << 17;
    // Turing: 2^19. MEASURED 12-23 by Lore, RTX 2060, 12 heads, three runs: 197 tokens 0.118 -> 0.128 ms, 257 tokens 0.249 -> 0.199
    private long Least64 => SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(_acc) && !ForceSm75WidthKernels ? Width64MinPairs : Math.Min(Width64MinPairs, 1L << 19);
    private static bool TooShortFor64(int D, int heads, int Sq, int Sk, long least) => D == 64 && (long)heads * Sq * Sk < least;
    /// <summary>Tests: run the Turing (m16n8k8) width kernels on an sm_80+ card too, so their arithmetic is gated where no Turing card is.</summary>
    internal static bool ForceSm75WidthKernels { get; set; }
    /// <summary>The keys the width kernels' centring mean is taken over (the first ones; see PrepareExact): 256 removes a common part as well as all of them would.</summary>
    internal const int WidthMeanKeys = 256;
    /// <summary>Tests: whether an sm_80-only kernel of the exact attention was loaded (an sm_75 run must load none: the driver JIT rejects their PTX).</summary>
    internal bool LoadedSm80ExactKernels => _splitPairs != null || _splitHeads != null || _flashExact != null || _flashWidth.Where((k, i) => k != null && i % 2 == 0).Any();
    private bool UsesMmaWidthAttention(int headDim)
        => EnableTensorCores && WidthTensorCoreAttention && Array.IndexOf(MmaAttentionWidths.Widths, headDim) >= 0 && (headDim != 64 || TensorCoreWidth64)
           && SpawnDev.ILGPU.ML.Kernels.CudaCaps.TuringTensorCores(_acc);
    /// <summary>The device memory the split k and v of the width kernels leave free (<see cref="WidthHeadsAtOnce"/>). Settable for tests.</summary>
    internal static long SplitReserveBytes { get; set; } = 512L << 20;
    /// <summary>The size up to which that copy is made without a look at the free memory. Settable for tests.</summary>
    internal static long SplitAlwaysBytes { get; set; } = 64L << 20;
    /// <summary>Tests: the bytes the split copy holds now.</summary>
    internal long SplitCopyBytes => _kvSplit?.LengthInBytes ?? 0;
    // The width kernels read a split copy of k and v, as large as the two in fp32 (681 MB for LTX-Video 2B's 41,580 tokens). Where the copy of all heads would take the last of the device's memory, they take as many heads
    // at a time as fit; 0 = not even one. 12-23 (Lore, RTX 2060): beside a full Qwen4, the 151 MB of a 2048 x 2048 picture had no room, and the per-query kernel took 145 s for it.
    private int WidthHeadsAtOnce(int Nk, int H, int D)
    {
        long have = SplitCopyBytes, perHead = 2L * Nk * D * sizeof(uint), room = Math.Max(have, SplitAlwaysBytes);
        if (H * perHead > room) room = _acc.TryGetFreeMemory(out long free) ? Math.Max(room, free + have - SplitReserveBytes) : long.MaxValue;
        return (int)Math.Min(H, Math.Min(room / perHead, int.MaxValue / (2L * Nk * D)));
    }
    private bool WidthSm75 => ForceSm75WidthKernels || !SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(_acc);
    private bool UsesMmaAttention(int headDim)
        => EnableTensorCores && !PreciseActivations && SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(_acc) && headDim == MmaAttention.HeadDim;    // sm_80 PTX (Kernels/CudaCaps); bf16 q / k / v
    /// <summary>Portable flash attention (<see cref="TiledAttention"/>): needs 256-thread groups and warp shuffles over groups of 4 lanes.</summary>
    private bool UsesTiledAttention(int headDim)
        => EnableTiled && TiledWidth(headDim) >= 0 && _acc.MaxNumThreadsPerGroup >= TiledAttention.Threads && _acc.WarpSize >= 4 && _acc.AcceleratorType != AcceleratorType.WebGL;
    /// <summary>The head widths with a portable flash kernel, in kernel-key order (key = 2 * index + self): 160 / 80 / 40 are the SD 1.x UNet's.</summary>
    private static readonly int[] TiledWidths = { 128, 64, 160, 80, 40 };
    private static int TiledWidth(int headDim) => Array.IndexOf(TiledWidths, headDim);
    private static readonly Delegate[] CrossShuffle = { TiledAttention.CrossD128, TiledAttention.CrossD64, TiledAttention.CrossD160, TiledAttention.CrossD80, TiledAttention.CrossD40 };
    private static readonly Delegate[] CrossSmem = { TiledAttention.CrossD128Smem, TiledAttention.CrossD64Smem, TiledAttention.CrossD160Smem, TiledAttention.CrossD80Smem, TiledAttention.CrossD40Smem };
    private static readonly Delegate[] SelfShuffle = { TiledAttention.SelfD128, TiledAttention.SelfD64, TiledAttention.SelfD160, TiledAttention.SelfD80, TiledAttention.SelfD40 };
    private static readonly Delegate[] SelfSmem = { TiledAttention.SelfD128Smem, TiledAttention.SelfD64Smem, TiledAttention.SelfD160Smem, TiledAttention.SelfD80Smem, TiledAttention.SelfD40Smem };
    private readonly Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int>?[] _tiledCross = new Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int>?[10];
    private readonly Action<KernelConfig, FV, FV, int, int, int, int, int, int, int, int>?[] _tiledSelf = new Action<KernelConfig, FV, FV, int, int, int, int, int, int, int, int>?[10];
    /// <summary>Null until the first attention: whether this backend compiles warp shuffles (NVIDIA's OpenCL does not; browsers need the subgroups feature).</summary>
    private bool? _shuffleOk;

    /// <summary>
    /// D = 40 takes the register-blocked kernels (TiledAttention.CrossD40Rb / SelfD40Rb: the scores as a 4 x 4 GEMM micro-tile a thread, one exp a score, ~3.5 FMAs
    /// a shared / shuffle op against ~1.7) where the backend shuffles and a group may hold their 30 KB of shared memory; otherwise the D = 40 shuffle / shared-memory
    /// kernels. The SD 1.x UNet's 96^2 self-attention (12-09: ~26% of a 768 call on the 2060's Chrome). Settable (A/B runs).
    /// </summary>
    public static bool UseRegisterBlockedD40 = Environment.GetEnvironmentVariable("TRELLIS2_RB40") != "0";
    /// <summary>Null until the first D = 40 attention: whether the register-blocked D = 40 kernels run here.</summary>
    private bool? _rb40Ok;
    // Loaded with the group size it always dispatches with (12-11, Data / Lore's Chrome trace): an explicitly grouped kernel loaded without a KernelSpecialization
    // compiles @workgroup_size(64) and every 256-thread dispatch patches the WGSL into text nobody prebuilt, so its first dispatch built a pipeline inside the
    // queue (SD 1.5's first UNet call: nine GPU-process stalls, ~5.5 s) and the stored / precompiled shaders were never used. Specialized, the WGSL is
    // generated at 256 and the dispatch's patch is a no-op.
    private static readonly KernelSpecialization TiledSpec = new(TiledAttention.Threads, null);
    private Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int>? _rb40Cross;   // own slots: flipping UseRegisterBlockedD40 takes effect on the next call
    private Action<KernelConfig, FV, FV, int, int, int, int, int, int, int, int>? _rb40Self;
    private const int Rb40Index = 4;   // TiledWidths index of D = 40
    /// <summary>Whether the last D = 40 attention here ran the register-blocked kernels (tests).</summary>
    internal bool RanRegisterBlockedD40 => _rb40Ok == true && Rb40Fits;
    private bool Rb40Fits => UseRegisterBlockedD40 && _rb40Ok != false && _acc.MaxSharedMemoryPerGroup >= TiledAttention.SharedBytesRb40 && _acc.WarpSize >= 8;
    /// <summary>
    /// 12-15, A/B until measured on Lore's RTX 2060: D = 40 takes TiledAttention.CrossD40Pv / SelfD40Pv (P through shared memory, V transposed: ~8.9 FMAs a
    /// shared op in P V against ~2.2; 64 queries / 128 threads a group) instead of the Rb kernels. Same arithmetic in the same order (bit-identical).
    /// Settable; TRELLIS2_RB40V=1 turns it on.
    /// </summary>
    public static bool UseRb40Pv = Environment.GetEnvironmentVariable("TRELLIS2_RB40V") == "1";
    private bool? _pv40Ok;
    private static readonly KernelSpecialization PvSpec = new(TiledAttention.ThreadsPv40, null);
    private Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int>? _pv40Cross;
    private Action<KernelConfig, FV, FV, int, int, int, int, int, int, int, int>? _pv40Self;
    private bool Pv40Fits => UseRb40Pv && Rb40Fits && _pv40Ok != false && _acc.MaxSharedMemoryPerGroup >= TiledAttention.SharedBytesPv40;
    /// <summary>Whether the last D = 40 attention here ran the Pv kernels (tests).</summary>
    internal bool RanPv40 => _pv40Ok == true && Pv40Fits;
    /// <summary>
    /// 12-15, A/B: D = 40 takes TiledAttention.CrossD40Vt / SelfD40Vt (the register-blocked kernels with V stored transposed: 5 float4 V reads per 4 keys
    /// instead of 20 scalar ones, P still through shuffles; Rb's grid, group and occupancy, 31.4 KB shared). The Pv kernels lost 19% on Lore's RTX 2060
    /// (half the warps an SM on Turing's 64 KB); this keeps Rb's. Bit-identical to Rb. DEFAULT ON (12-15): RTX 4070 CUDA 1.15x / WebGPU 1.17x (run 159),
    /// Lore's RTX 2060 (D3D12) neutral (142.5 vs 140.3 ms /15 a 768 UNet call), BrowserStack Apple M6 (Metal) 0.5% faster a whole call, bit-identical on
    /// every one. Settable; TRELLIS2_RB40VT=0 turns it off.
    /// </summary>
    public static bool UseRb40Vt = Environment.GetEnvironmentVariable("TRELLIS2_RB40VT") != "0";
    private bool? _vt40Ok;
    private Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int>? _vt40Cross;
    private Action<KernelConfig, FV, FV, int, int, int, int, int, int, int, int>? _vt40Self;
    private bool Vt40Fits => UseRb40Vt && !Pv40Fits && Rb40Fits && _vt40Ok != false && _acc.MaxSharedMemoryPerGroup >= TiledAttention.SharedBytesVt40;
    /// <summary>Whether the last D = 40 attention here ran the Vt kernels (tests).</summary>
    internal bool RanVt40 => _vt40Ok == true && Vt40Fits;
    /// <summary>The queries a group of the portable kernel this backend runs at width <paramref name="D"/> (sets the grid).</summary>
    private int TiledQueriesPerGroup(int D)
        => _shuffleOk != true ? TiledAttention.QueriesPerGroupSmem : D == 40 && RanPv40 ? TiledAttention.QueriesPerGroupPv40
         : D == 40 && _rb40Ok == true && Rb40Fits ? TiledAttention.QueriesPerGroupRb40 : TiledAttention.QueriesPerGroupFor(D);

    /// <summary>
    /// WebGPU: build the pipelines of the large generated kernels (bf16 tiled GEMM; flash attention self/cross at D 128 and self at D 64, in
    /// the variant this backend runs) in the background, in parallel, before their first launch. Their first launches otherwise compile one
    /// at a time, each blocking the queue for seconds (MEASURED: the tiled GEMM 3.8 s). No-op on other backends.
    /// </summary>
    public async Task PrecompileAsync()
    {
        if (_acc is not global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web) return;
        var g = new Index3D(TiledGemm.Threads, 1, 1);
        var tasks = new List<Task>();
        if (UseTiled(TiledGemm.BK)) tasks.Add(Timed("Gemm", () => web.PrecompileAsync(TiledGemm.For(_acc, TiledGemm.ModeBf16), g)));
        await Task.Yield();                                  // let I/O continuations run between the (synchronous) IL compiles
        foreach (var (key, self) in new[] { (1, true), (0, false), (3, true) })
        {
            if (!UsesTiledAttention(key < 2 ? 128 : 64)) continue;
            if (self) SelfKernel(key); else CrossKernel(key);   // resolves the variant (shuffle or shared-memory) the launches will use
            var a = new Index3D(TiledAttention.Threads, 1, 1);
            Delegate m = (key, self, _shuffleOk == true) switch
            {
                (1, true, true) => (Delegate)TiledAttention.SelfD128, (1, true, false) => (Delegate)TiledAttention.SelfD128Smem,
                (0, false, true) => (Delegate)TiledAttention.CrossD128, (0, false, false) => (Delegate)TiledAttention.CrossD128Smem,
                (3, true, true) => (Delegate)TiledAttention.SelfD64, _ => (Delegate)TiledAttention.SelfD64Smem,
            };
            tasks.Add(Timed(m.Method.Name, () => web.PrecompileAsync(m, a)));
            await Task.Yield();
        }
        await Task.WhenAll(tasks);
    }

    /// <summary>TRELLIS2_PRECOMPILE_LOG-style timing in the console: the synchronous IL compile, then the pipeline build until it lands.</summary>
    internal static async Task Timed(string name, Func<Task> start)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var t = start();
        double il = sw.Elapsed.TotalMilliseconds;
        await t;
        Console.WriteLine($"[Trellis2] precompile {name}: IL {il:F0} ms, pipeline ready at +{sw.Elapsed.TotalMilliseconds:F0} ms");
    }

    /// <summary>Which portable attention kernel this backend runs (after the first attention): for benchmarks and logs.</summary>
    public string TiledAttentionKind => _shuffleOk switch
    {
        true => $"shuffle {TiledAttention.LanesPerQuery} lanes x {TiledAttention.QueriesPerGroup * TiledAttention.LanesPerQuery / TiledAttention.Threads} queries",
        false => "shared-memory reduction",
        null => "not resolved",
    };

    private KernelConfig Cfg(int Nq, int H, int D = 128)
    {
        int qpg = TiledQueriesPerGroup(D);
        return new KernelConfig(((Nq + qpg - 1) / qpg) * H, D == 40 && _shuffleOk == true && RanPv40 ? TiledAttention.ThreadsPv40 : TiledAttention.Threads);
    }

    // The shuffle kernel is tried first; a backend that cannot compile Warp.ShuffleXor (or whose warps are narrower than the lanes a query
    // spans) gets the shared-memory reduction variant.
    private Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int> CrossKernel(int key)
    {
        if (key / 2 == Rb40Index && Pv40Fits && global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc))
        {
            if (_pv40Cross != null) return _pv40Cross;
            try { _pv40Cross = _acc.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int, int, int>(TiledAttention.CrossD40Pv, PvSpec); _shuffleOk = true; _pv40Ok = true; return _pv40Cross; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _pv40Ok = false; }
        }
        if (key / 2 == Rb40Index && Vt40Fits && global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc))
        {
            if (_vt40Cross != null) return _vt40Cross;
            try { _vt40Cross = _acc.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int, int, int>(TiledAttention.CrossD40Vt, TiledSpec); _shuffleOk = true; _vt40Ok = true; _rb40Ok = true; return _vt40Cross; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _vt40Ok = false; }
        }
        if (key / 2 == Rb40Index && Rb40Fits && _rb40Cross != null) return _rb40Cross;
        if (_tiledCross[key] != null && !(key / 2 == Rb40Index && Rb40Fits && _rb40Cross == null && _rb40Ok != false)) return _tiledCross[key]!;
        if (_acc.WarpSize < TiledAttention.LanesPerQuery || !global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc)) _shuffleOk = false;   // a fixed warp whose lanes exchange values (not WebGPU without subgroups)
        if (_shuffleOk != false && key / 2 == Rb40Index && Rb40Fits)
        {
            try { _rb40Cross = _acc.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int, int, int>(TiledAttention.CrossD40Rb, TiledSpec); _shuffleOk = true; _rb40Ok = true; return _rb40Cross; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _rb40Ok = false; }
        }
        if (_shuffleOk != false)
        {
            try { _tiledCross[key] = _acc.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int, int, int>((Action<FV, FV, FV, int, int, int, int, int, int, int, int>)CrossShuffle[key / 2], TiledSpec); _shuffleOk = true; return _tiledCross[key]!; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _shuffleOk = false; }
        }
        return _tiledCross[key] = _acc.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int, int, int>((Action<FV, FV, FV, int, int, int, int, int, int, int, int>)CrossSmem[key / 2], TiledSpec);
    }
    private Action<KernelConfig, FV, FV, int, int, int, int, int, int, int, int> SelfKernel(int key)
    {
        if (key / 2 == Rb40Index && Pv40Fits && global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc))
        {
            if (_pv40Self != null) return _pv40Self;
            try { _pv40Self = _acc.LoadStreamKernel<FV, FV, int, int, int, int, int, int, int, int>(TiledAttention.SelfD40Pv, PvSpec); _shuffleOk = true; _pv40Ok = true; return _pv40Self; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _pv40Ok = false; }
        }
        if (key / 2 == Rb40Index && Vt40Fits && global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc))
        {
            if (_vt40Self != null) return _vt40Self;
            try { _vt40Self = _acc.LoadStreamKernel<FV, FV, int, int, int, int, int, int, int, int>(TiledAttention.SelfD40Vt, TiledSpec); _shuffleOk = true; _vt40Ok = true; _rb40Ok = true; return _vt40Self; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _vt40Ok = false; }
        }
        if (key / 2 == Rb40Index && Rb40Fits && _rb40Self != null) return _rb40Self;
        if (_tiledSelf[key] != null && !(key / 2 == Rb40Index && Rb40Fits && _rb40Self == null && _rb40Ok != false)) return _tiledSelf[key]!;
        if (_acc.WarpSize < TiledAttention.LanesPerQuery || !global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc)) _shuffleOk = false;   // a fixed warp whose lanes exchange values (not WebGPU without subgroups)
        if (_shuffleOk != false && key / 2 == Rb40Index && Rb40Fits)
        {
            try { _rb40Self = _acc.LoadStreamKernel<FV, FV, int, int, int, int, int, int, int, int>(TiledAttention.SelfD40Rb, TiledSpec); _shuffleOk = true; _rb40Ok = true; return _rb40Self; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _rb40Ok = false; }
        }
        if (_shuffleOk != false)
        {
            try { _tiledSelf[key] = _acc.LoadStreamKernel<FV, FV, int, int, int, int, int, int, int, int>((Action<FV, FV, int, int, int, int, int, int, int, int>)SelfShuffle[key / 2], TiledSpec); _shuffleOk = true; return _tiledSelf[key]!; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _shuffleOk = false; }
        }
        return _tiledSelf[key] = _acc.LoadStreamKernel<FV, FV, int, int, int, int, int, int, int, int>((Action<FV, FV, int, int, int, int, int, int, int, int>)SelfSmem[key / 2], TiledSpec);
    }

    // The exact tensor-core kernels' inputs (MmaAttention.KernelExact / KernelExactBias): the keys' mean (when CenterAttentionKeys), the largest |value| of q,
    // of the centred k and of v (MmaAttention.MaxAbs into _scl), then k / v as (hi, lo) fp16 pair words at those power-of-two scales (MmaAttention.SplitPairs):
    // one split pass here instead of one per query tile inside the kernel. All on the stream: no host round trip.
    private void PrepareExact(FV q, int qStride, int qOff, FV kv, int kvStride, int kOff, int vOff, int Nq, int Nk, int H, int D)
    {
        if ((kvStride & 1) != 0 || (kOff & 1) != 0 || (vOff & 1) != 0) throw new ArgumentException("the tensor-core attention reads k / v as pairs: kvStride, kOff and vOff must be even");
        _keyMean ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(MmaAttention.KeyMean);
        _maxAbs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, UV, int, int, int, int, int, int>(MmaAttention.MaxAbs);
        long pairs = ((long)(Nk - 1) * kvStride + Math.Max(kOff, vOff) + H * D + 1) / 2;
        if (_kvSplit == null || _kvSplit.Length < 2 * pairs) { _kvSplit?.Dispose(); _kvSplit = _acc.Allocate1D<uint>(2 * pairs); }
        if (_kMean == null || _kMean.Length < H * D) { _kMean?.Dispose(); _kMean = _acc.Allocate1D<float>(H * D); }
        _scl ??= _acc.Allocate1D<uint>(4);
        if (CenterAttentionKeys) _keyMean(H * D, kv, _kMean.View, Nk, kvStride, kOff); else _kMean.MemSetToZero();
        _scl.MemSetToZero();
        _maxAbs(MmaAttention.MaxAbsThreads, q, _kMean.View, _scl.View, 0, Nq, qStride, qOff, H * D, 0);
        _maxAbs(MmaAttention.MaxAbsThreads, kv, _kMean.View, _scl.View, 1, Nk, kvStride, kOff, H * D, 1);
        _maxAbs(MmaAttention.MaxAbsThreads, kv, _kMean.View, _scl.View, 2, Nk, kvStride, vOff, H * D, 0);
        _splitPairs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, UV, FV, UV, int, int, int, int, int>(MmaAttention.SplitPairs);
        _splitPairs((int)pairs, kv, _kvSplit.View, _kMean.View, _scl.View, kvStride, kOff, vOff, H * D, Nk);
    }

    // The width kernels' inputs (MmaAttentionWidths): PrepareExact's, but every head its own three scales, and the centring mean over the first WidthMeanKeys
    // keys (any vector common to every key gives the same attention: a softmax does not see a per-query shift; the mean only has to remove the keys' common
    // part so the hi / lo halves spend their bits on the variation, and KeyMean is one thread a column looping over its keys) (Scl[3h + 0 / 1 / 2]: MaxAbs over that head's
    // columns of q, of the centred k and of v), so a head quieter than the others keeps its bits when all heads run in one dispatch. Only the split
    // kernel this device runs is loaded (the sm_80 one's cvt.rn.f16x2.f32 fails an sm_75 driver JIT).
    // Here: the buffers (splitWords: k's and v's pair words), the keys' mean and every head's three maxima, one launch a tensor.
    private void WidthScales(FV q, int qStride, int qOff, FV k, int kOff, FV v, int vOff, int kvStride, int Nq, int Nk, int H, int D, long splitWords)
    {
        _keyMean ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(MmaAttention.KeyMean);
        _maxAbsHeads ??= _acc.LoadStreamKernel<FV, FV, UV, int, int, int, int, int, int, int, int>(MmaAttentionWidths.MaxAbsHeads);
        if (_kvSplit == null || _kvSplit.Length < splitWords || _kMean == null || _kMean.Length < H * D || _scl == null || _scl.Length < 3 * H + 1)
        {
            _acc.Fence();   // queued work may still use the old ones
            if (_kvSplit == null || _kvSplit.Length < splitWords) { _kvSplit?.Dispose(); _kvSplit = _acc.Allocate1D<uint>(splitWords); }
            if (_kMean == null || _kMean.Length < H * D) { _kMean?.Dispose(); _kMean = _acc.Allocate1D<float>(H * D); }
            if (_scl == null || _scl.Length < 3 * H + 1) { _scl?.Dispose(); _scl = _acc.Allocate1D<uint>(3 * H + 1); }
        }
        if (CenterAttentionKeys) _keyMean(H * D, k, _kMean.View, Math.Min(Nk, WidthMeanKeys), kvStride, kOff); else _kMean.MemSetToZero();
        _scl.MemSetToZero();
        var max = _maxAbsHeads; FV mean = _kMean.View; UV scl = _scl.View;
        void Max(FV src, int part, int rows, int stride, int off, int centre)
        {
            int perHead = MmaAttentionWidths.MaxAbsThreadsPerHead(H, (long)rows * D);
            max(new KernelConfig((H * perHead + MmaAttentionWidths.Threads - 1) / MmaAttentionWidths.Threads, MmaAttentionWidths.Threads), src, mean, scl, part, rows, stride, off, H, D, perHead, centre);
        }
        Max(q, 0, Nq, qStride, qOff, 0); Max(k, 1, Nk, kvStride, kOff, 1); Max(v, 2, Nk, kvStride, vOff, 0);
    }
    private Action<Index1D, FV, UV, FV, UV, int, int, int, int, int> WidthSplit(bool sm75) => sm75
        ? (_splitHeadsSm75 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, UV, FV, UV, int, int, int, int, int>(MmaAttentionWidths.SplitPairsHeadsSm75))
        : (_splitHeads ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, UV, FV, UV, int, int, int, int, int>(MmaAttentionWidths.SplitPairsHeads));
    private Action<KernelConfig, FV, UV, FV, UV, int, int, int, int, int, int, int, int, int> WidthKernel(int D, bool sm75)
    {
        ref var kernel = ref _flashWidth[2 * Array.IndexOf(MmaAttentionWidths.Widths, D) + (sm75 ? 1 : 0)];
        return kernel ??= _acc.LoadStreamKernel<FV, UV, FV, UV, int, int, int, int, int, int, int, int, int>((D, sm75) switch
        {
            (40, false) => MmaAttentionWidths.KernelD40, (40, true) => MmaAttentionWidths.KernelD40Sm75,
            (64, false) => MmaAttentionWidths.KernelD64, (64, true) => MmaAttentionWidths.KernelD64Sm75,
            (72, false) => MmaAttentionWidths.KernelD72, (72, true) => MmaAttentionWidths.KernelD72Sm75,
            (80, false) => MmaAttentionWidths.KernelD80, (80, true) => MmaAttentionWidths.KernelD80Sm75,
            (160, false) => MmaAttentionWidths.KernelD160, (160, true) => MmaAttentionWidths.KernelD160Sm75,
            _ => throw new ArgumentOutOfRangeException(nameof(D), D, "no tensor-core kernel at this head width"),
        });
    }
    // The width kernel over the prepared k / v, in launches of whole query tiles: Windows resets a GPU whose one launch runs past ~2 s, and 41,580 queries over as many keys in 32 heads
    // (LTX-Video 2B) are over a second on an RTX 4070. A launch takes eight times the pairs of a portable one, these kernels being several times faster. A query's bits do not depend on it.
    private void RunWidthKernel(FV q, int qStride, int qOff, FV o, int oStride, int Nq, int Nk, int H, int D, bool sm75)
    {
        const int Tile = MmaAttentionWidths.QTile;
        var kernel = WidthKernel(D, sm75);
        long tiles = Math.Max(1L, 8 * MaxAttentionPairsPerDispatch / ((long)Nk * H) / Tile);
        int step = (int)Math.Min(Nq, tiles * Tile);
        for (int r0 = 0; r0 < Nq; r0 += step)
        {
            int rows = Math.Min(step, Nq - r0);
            kernel(new KernelConfig((rows + Tile - 1) / Tile * H, MmaAttentionWidths.Threads), q, _kvSplit!.View, o.SubView((long)r0 * oStride, (long)(rows - 1) * oStride + H * D), _scl!.View,
                rows, Nk, H, qStride, qOff + r0 * qStride, H * D, 0, Nk * H * D, oStride);
        }
    }
    // The width kernels over q[i * qStride + qOff + h * D], k[j * kvStride + kOff + h * D] and v[j * kvStride + vOff + h * D] into o[i * oStride + h * D], atOnce heads at a time (WidthHeadsAtOnce). A head's bits do not
    // depend on the heads beside it: its scales, its keys' mean and its products are its own.
    private void WidthAttention(FV q, int qStride, int qOff, FV k, int kOff, FV v, int vOff, int kvStride, FV o, int oStride, int Nq, int Nk, int H, int D, int atOnce)
    {
        bool sm75 = WidthSm75;
        for (int h0 = 0; h0 < H; h0 += atOnce)
        {
            int heads = Math.Min(atOnce, H - h0), cols = heads * D, at = h0 * D; long half = (long)Nk * cols;
            WidthScales(q, qStride, qOff + at, k, kOff + at, v, vOff + at, kvStride, Nq, Nk, heads, D, 2 * half);
            var words = _kvSplit!.View;
            WidthSplit(sm75)((int)(half / 2), k, words.SubView(0, half), _kMean!.View, _scl!.View, kvStride, kOff + at, cols, D, 1);
            WidthSplit(sm75)((int)(half / 2), v, words.SubView(half, half), _kMean.View, _scl.View, kvStride, vOff + at, cols, D, 2);
            Phase("prepare");
            RunWidthKernel(q, qStride, qOff + at, o.SubView(at, (long)(Nq - 1) * oStride + cols), oStride, Nq, Nk, heads, D, sm75);
            Phase("kernel");
        }
    }

    /// <summary>
    /// Attention over SEQ-MAJOR q [Sq, heads, D], k and v [Sk, heads, D] in buffers of their own, no mask, into o [Sq, heads, D] at <paramref name="scale"/> (&lt;= 0: 1/sqrt(D)), on the
    /// tensor-core width kernels (<see cref="WidthTensorCoreAttention"/>). q is read and o written in place; k and v go straight into their split pairs. Returns false where those kernels do
    /// not run. 12-22: the vision tower of Qwen3-VL and Qwen4 (16 heads of 72) has this layout; its attention ran at 1.5 TFLOPS in fp32 on an RTX 4070.
    /// </summary>
    public bool TryAttentionSeqMajor(FV q, FV k, FV v, FV o, int heads, int Sq, int Sk, int D, float scale)
    {
        if (!UsesMmaWidthAttention(D) || TooShortFor64(D, heads, Sq, Sk, Width64MinPairsSeqMajor)) return false;
        int row = heads * D, atOnce = WidthHeadsAtOnce(Sk, heads, D);
        if ((long)Sq * row > int.MaxValue || (long)Sk * row > int.MaxValue || atOnce < 1) return false;
        Phase("");
        int qStride = row, qOff = 0;
        ScaleQuery(ref q, ref qStride, ref qOff, heads, Sq, D, scale);
        WidthAttention(q, qStride, qOff, k, 0, v, 0, row, o, row, Sq, Sk, heads, D, atOnce);
        return true;
    }
    // The kernels apply 1/sqrt(D): at another scale, q becomes a dense token-major copy times the ratio.
    private void ScaleQuery(ref FV q, ref int qStride, ref int qOff, int heads, int Sq, int D, float scale)
    {
        float s0 = (float)(1.0 / Math.Sqrt(D));
        if (scale <= 0f || scale == s0) return;
        long nq = (long)heads * Sq * D;
        Grow(ref _hmQ, nq);
        _tmStridedScale ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, float>(TmStridedScaleImpl);
        _tmStridedScale((int)nq, q, _hmQ!.View, heads * D, qStride, qOff, scale / s0);
        q = _hmQ.View.SubView(0, nq); qStride = heads * D; qOff = 0;
    }

    // ---- head-major attention on the portable flash kernels (the ONNX FusedAttention operator's layout) ----
    private MemoryBuffer1D<float, Stride1D.Dense>? _hmQ, _hmKv, _hmO;
    private Action<Index1D, FV, FV, int, int, float>? _hmScale;
    private Action<Index1D, FV, FV, FV, int, int, int>? _hmPack;
    private Action<Index1D, FV, FV, int, int>? _hmUnpad;
    private static void HmScaleImpl(Index1D idx, FV src, FV dst, int per, int pitch, float r) { int h = idx / per, i = idx - h * per; dst[(long)h * pitch + i] = src[idx] * r; }
    private static void HmPackImpl(Index1D idx, FV k, FV v, FV dst, int Sk, int D, int pitch)
    {
        int perK = Sk * D, h = idx / perK, rr = idx - h * perK, j = rr / D, c = rr - j * D;
        long b = (long)h * pitch + (long)j * 2 * D;
        dst[b + c] = k[idx]; dst[b + D + c] = v[idx];
    }
    private static void HmUnpadImpl(Index1D idx, FV src, FV dst, int per, int pitch) { int h = idx / per, i = idx - h * per; dst[idx] = src[(long)h * pitch + i]; }
    // head-major [H, S, D] <-> token-major [S, H * D] (the width kernels' layout, all heads in one dispatch)
    private Action<Index1D, FV, FV, int, int, int, float>? _tmScale;
    private Action<Index1D, FV, FV, FV, int, int, int>? _tmPack;
    private Action<Index1D, FV, FV, int, int, int>? _tmUnpack;
    private static void TmScaleImpl(Index1D idx, FV src, FV dst, int H, int S, int D, float r)
    { int d = idx % D, rest = idx / D, i = rest % S, h = rest / S; dst[((long)i * H + h) * D + d] = src[idx] * r; }
    private static void TmPackImpl(Index1D idx, FV k, FV v, FV dst, int H, int S, int D)
    { int d = idx % D, rest = idx / D, j = rest % S, h = rest / S; long b = (long)j * 2 * H * D + (long)h * D + d; dst[b] = k[idx]; dst[b + (long)H * D] = v[idx]; }
    private static void TmUnpackImpl(Index1D idx, FV src, FV dst, int H, int S, int D)
    { int d = idx % D, rest = idx / D, i = rest % S, h = rest / S; dst[idx] = src[((long)i * H + h) * D + d]; }
    private void Grow(ref MemoryBuffer1D<float, Stride1D.Dense>? b, long n) { if (b == null || b.Length < n) { _acc.Fence(); b?.Dispose(); b = _acc.Allocate1D<float>(Math.Max(n, 64)); } }

    /// <summary>
    /// Attention over HEAD-MAJOR q [heads, Sq, D], k / v [heads, Sk, D] (no mask, all heads their own k / v) into o [heads, Sq, D] at
    /// <paramref name="scale"/> (&lt;= 0: 1/sqrt(D)), on the portable flash kernels (<see cref="TiledAttention"/>: head widths 128, 64, 160, 80, 40, the
    /// browser-safe query chunks of <see cref="Attention"/>). Each head is one call with k | v packed into one row ([Sk, 2D]); a scale other than the
    /// kernel's built-in 1/sqrt(D) goes on a copy of q (the ratio). Returns false where those kernels do not run (another width, WebGL, the
    /// tensor-core path): the caller keeps its own kernel. 12-07, Lore: the SD 1.5 ONNX UNet's 40 / 80-wide heads fell to FusedAttention's
    /// per-query kernel, 92.5% of a 768 x 768 batch-4 call (50 s on an RTX 4070, 22 min for 20 steps on an RTX 2060).
    /// </summary>
    /// <summary>Tests / benchmarks: when set, <see cref="TryAttentionHeadMajor"/> and the width kernels' <see cref="Attention"/> synchronize after each phase and
    /// add its milliseconds here (pack, prepare, kernel, unpad). Null (the default) costs one check a call.</summary>
    internal static Dictionary<string, double>? PhaseMs;
    private long _phaseT;
    private void Phase(string name)
    {
        if (PhaseMs == null) return;
        _acc.Synchronize();
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (name.Length > 0) PhaseMs[name] = PhaseMs.GetValueOrDefault(name) + (now - _phaseT) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _phaseT = now;
    }

    /// <summary>
    /// The portable flash kernels take every head in one dispatch too (the token-major pack the tensor-core width kernels use) instead of a dispatch a head.
    /// 12-11 (Lore, eager timestamps, Chrome on an RTX 2060, SD 1.5 768): a head of 9216 queries was 72 groups (2.4 waves on 30 SMs), at 48^2 18 and at 24^2 5;
    /// all heads: 576 / 144 / 40. The same kernel and per-query arithmetic: the same bits. Settable (A/B).
    /// </summary>
    public static bool TiledAllHeads = Environment.GetEnvironmentVariable("ML_TILED_ALL_HEADS") != "0";

    /// <summary>
    /// Attention over TOKEN-MAJOR inputs, read in place (12-12, the SD UNet's packed projections): q at q[i * qStride + qOff + h * D], k at kv[j * kvStride + kOff + h * D],
    /// v at kv[j * kvStride + vOff + h * D] (one buffer: a packed QKV [S, 3 H D] passes itself for both, a packed KV [Sk, 2 H D] for kv), into o [Sq, H * D]
    /// token-major. No head-major transposes or repacks: the tiled / width kernels' own layout. A scale other than the kernels' 1/sqrt(D) (&lt;= 0 = that default)
    /// goes on a dense copy of q. Returns false where those kernels do not run (another width, WebGL, the exact tensor-core paths): the caller keeps its own route.
    /// </summary>
    public bool TryAttentionTokenMajor(FV q, int qStride, int qOff, FV kv, int kvStride, int kOff, int vOff, FV o, int heads, int Sq, int Sk, int D, float scale)
    {
        if (UsesMmaExactAttention(D) || UsesMmaAttention(D) || !(UsesTiledAttention(D) || UsesMmaWidthAttention(D))) return false;
        long nq = (long)heads * Sq * D;
        if (nq > int.MaxValue || (long)Sq * qStride > int.MaxValue || (long)Sk * kvStride > int.MaxValue) return false;
        ScaleQuery(ref q, ref qStride, ref qOff, heads, Sq, D, scale);
        Attention(q, qStride, qOff, kv, kvStride, kOff, vOff, o, o.SubView(0, nq), Sq, Sk, heads, D);
        return true;
    }
    private Action<Index1D, FV, FV, int, int, int, float>? _tmStridedScale;
    // dst [S, HD] dense = src[i * stride + off + c] * r
    private static void TmStridedScaleImpl(Index1D idx, FV src, FV dst, int hd, int stride, int off, float r)
    { int i = idx / hd, c = idx - i * hd; dst[idx] = src[(long)i * stride + off + c] * r; }

    public bool TryAttentionHeadMajor(FV q, FV k, FV v, FV o, int heads, int Sq, int Sk, int D, float scale)
    {
        if (UsesMmaExactAttention(D) || UsesMmaAttention(D) || !(UsesTiledAttention(D) || UsesMmaWidthAttention(D))) return false;
        int atOnce = UsesMmaWidthAttention(D) && !(UsesTiledAttention(D) && TooShortFor64(D, heads, Sq, Sk, Least64)) ? WidthHeadsAtOnce(Sk, heads, D) : 0;
        if (atOnce > 0 && atOnce < heads && (long)heads * Sq * D <= int.MaxValue && (long)heads * Sk * D <= int.MaxValue)
        {
            // no room for the split k and v of all heads, so none for a packed copy of them either: a head at a time, read and written in place
            Phase("");
            for (int h = 0; h < heads; h++)
            {
                FV qh = q; int qStride = D, qOff = h * Sq * D, kvOff = h * Sk * D;
                ScaleQuery(ref qh, ref qStride, ref qOff, 1, Sq, D, scale);
                WidthAttention(qh, qStride, qOff, k, kvOff, v, kvOff, D, o.SubView((long)h * Sq * D, (long)Sq * D), D, Sq, Sk, 1, D, 1);
            }
            return true;
        }
        if (UsesMmaWidthAttention(D) || (TiledAllHeads && UsesTiledAttention(D)))
        {
            // all heads in ONE dispatch (12-08, run 27: per-head launches left the low-resolution blocks at 5 / 18 groups for 46 SMs): q and k | v laid
            // out token-major ([S, H D], [S, 2 H D]: the kernel's own layout), the output back to head-major
            long nq = (long)heads * Sq * D, nk = (long)heads * Sk * D;
            if (nq > int.MaxValue || 2 * nk > int.MaxValue) return false;
            if (!UsesTiledAttention(D) && atOnce < 1) return false;
            float s0w = (float)(1.0 / Math.Sqrt(D)), rw = scale <= 0f ? 1f : scale / s0w;
            Grow(ref _hmQ, nq); Grow(ref _hmKv, 2 * nk); Grow(ref _hmO, nq);
            _tmScale ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, float>(TmScaleImpl);
            _tmPack ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int>(TmPackImpl);
            _tmUnpack ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(TmUnpackImpl);
            Phase("");
            _tmScale((int)nq, q, _hmQ!.View, heads, Sq, D, rw);
            _tmPack((int)nk, k, v, _hmKv!.View, heads, Sk, D);
            Phase("pack");
            Attention(_hmQ.View.SubView(0, nq), heads * D, 0, _hmKv.View.SubView(0, 2 * nk), 2 * heads * D, 0, heads * D, _hmO!.View, _hmO.View.SubView(0, nq), Sq, Sk, heads, D);
            _tmUnpack((int)nq, _hmO.View, o, heads, Sq, D);
            Phase("unpad");
            return true;
        }
        long qPer = (long)Sq * D, kvPer = (long)Sk * 2 * D;
        if (heads * qPer > int.MaxValue || heads * (long)Sk * D > int.MaxValue) return false;
        long qPitch = (qPer + 63) / 64 * 64, kvPitch = (kvPer + 63) / 64 * 64;      // 256-byte-aligned heads (WebGPU binds views only there)
        if (heads * qPitch > int.MaxValue || heads * kvPitch > int.MaxValue) return false;
        float s0 = (float)(1.0 / Math.Sqrt(D));                                      // the kernels' own constant
        float r = scale <= 0f ? 1f : scale / s0;
        Grow(ref _hmQ, heads * qPitch); Grow(ref _hmKv, heads * kvPitch);
        bool padOut = qPitch != qPer;
        if (padOut) Grow(ref _hmO, heads * qPitch);
        _hmScale ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, float>(HmScaleImpl);
        _hmPack ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int>(HmPackImpl);
        Phase("");
        _hmScale((int)(heads * qPer), q, _hmQ!.View, (int)qPer, (int)qPitch, r);
        _hmPack(heads * Sk * D, k, v, _hmKv!.View, Sk, D, (int)kvPitch);
        Phase("pack");
        for (int h = 0; h < heads; h++)
        {
            var oh = padOut ? _hmO!.View.SubView(h * qPitch, qPer) : o.SubView(h * qPer, qPer);
            Attention(_hmQ.View.SubView(h * qPitch, qPer), D, 0, _hmKv.View.SubView(h * kvPitch, kvPer), 2 * D, 0, D, oh, oh, Sq, Sk, 1, D);
        }
        if (padOut)
        {
            _hmUnpad ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(HmUnpadImpl);
            _hmUnpad((int)(heads * qPer), _hmO!.View, o, (int)qPer, (int)qPitch);
            Phase("unpad");
        }
        return true;
    }

    /// <summary>
    /// Multi-head attention, no mask. q at q[i*qStride + qOff + h*D], k at kv[j*kvStride + kOff + h*D], v at
    /// kv[j*kvStride + vOff + h*D]; o is [Nq, H*D]. Flash kernel on CUDA (bf16 tensor cores, O(1) extra memory);
    /// otherwise the reference kernels, which need <paramref name="scores"/> to hold H*Nq*Nk floats.
    /// </summary>
    public void Attention(FV q, int qStride, int qOff, FV kv, int kvStride, int kOff, int vOff, FV scores, FV o, int Nq, int Nk, int H, int D)
    {
        if (UsesMmaExactAttention(D))
        {
            PrepareExact(q, qStride, qOff, kv, kvStride, kOff, vOff, Nq, Nk, H, D);
            _flashExact ??= _acc.LoadStreamKernel<FV, UV, FV, UV, int, int, int, int, int, int, int, int>(MmaAttention.KernelExact);
            _flashExact(new KernelConfig(((Nq + MmaAttention.QTile - 1) / MmaAttention.QTile) * H, MmaAttention.Threads),
                q, _kvSplit!.View, o, _scl!.View, Nq, Nk, H, qStride, qOff, kvStride, kOff, vOff);
            return;
        }
        if (UsesMmaWidthAttention(D))
        {
            bool others = UsesTiledAttention(D);   // kernels that need no copy
            int atOnce = others && TooShortFor64(D, H, Nq, Nk, Least64) ? 0 : WidthHeadsAtOnce(Nk, H, D);
            if (atOnce > 0 || !others) { WidthAttention(q, qStride, qOff, kv, kOff, kv, vOff, kvStride, o, H * D, Nq, Nk, H, D, Math.Max(1, atOnce)); return; }
        }
        if (!UsesMmaAttention(D) && UsesTiledAttention(D))
        {
            IContiguousArrayView qv = q.BaseView, kvv = kv.BaseView;
            bool self = qv.Buffer == kvv.Buffer;
            if (self && qv.Index != kvv.Index) throw new ArgumentException("q and kv share a buffer but start at different offsets; pass the same view with offsets");
            int key = 2 * TiledWidth(D) + (self ? 1 : 0);
            Action<KernelConfig, FV, FV, int, int, int, int, int, int, int, int>? selfK = null;
            Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int>? crossK = null;
            if (self) selfK = SelfKernel(key); else crossK = CrossKernel(key);     // resolves _shuffleOk, which sets the queries per group
            // One dispatch costs Nq * Nk * H * D * 4 flops: at 20k tokens that is 2.4 TFLOP, seconds on a portable kernel, and Windows kills a GPU
            // dispatch that runs past ~2 s (the browser then loses the device: DXGI_ERROR_DEVICE_HUNG). The queries are split into dispatches
            // of at most MaxAttentionPairsPerDispatch (query x key x head) each; every query's result is the same computation as in one dispatch.
            int qpg = TiledQueriesPerGroup(D);
            long perRow = Math.Max(1L, (long)Nk * H);
            int chunk = (int)Math.Min(Nq, Math.Max(qpg, MaxAttentionPairsPerDispatch / perRow / qpg * qpg));
            for (int r0 = 0; r0 < Nq; r0 += chunk)
            {
                int rows = Math.Min(chunk, Nq - r0);
                var oc = r0 == 0 && rows == Nq ? o : o.SubView((long)r0 * H * D, (long)rows * H * D);
                int qo = qOff + r0 * qStride;                                       // the kernel reads query i at q[i * qStride + qOff + h * D]: rows start at r0
                if (self) selfK!(Cfg(rows, H, D), q, oc, rows, Nk, H, qStride, qo, kvStride, kOff, vOff);   // q and k/v are slices of one buffer: one binding
                else crossK!(Cfg(rows, H, D), q, kv, oc, rows, Nk, H, qStride, qo, kvStride, kOff, vOff);
                if (rows < Nq) _acc.Submit();                                       // browser: each chunk its own command buffer (the ~2 s GPU watchdog)
            }
            return;
        }
        if (UsesMmaAttention(D))
        {
            // K and V go to the kernel as bf16 pairs (one rounding pass here instead of one conversion per query tile inside the kernel)
            _flash ??= _acc.LoadStreamKernel<FV, UV, FV, int, int, int, int, int, int, int, int>(MmaAttention.Kernel);
            _toBf16Pairs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, UV>(ToBf16PairsImpl);
            long pairs = ((long)(Nk - 1) * kvStride + Math.Max(kOff, vOff) + H * D + 1) / 2;
            if (_kv16 == null || _kv16.Length < pairs) { _kv16?.Dispose(); _kv16 = _acc.Allocate1D<uint>(pairs); }
            _toBf16Pairs((int)pairs, kv, _kv16.View);
            _flash(new KernelConfig(((Nq + MmaAttention.QTile - 1) / MmaAttention.QTile) * H, MmaAttention.Threads),
                q, _kv16.View, o, Nq, Nk, H, qStride, qOff, kvStride, kOff, vOff);
            return;
        }
        ReferenceAttention(q, qStride, qOff, kv, kvStride, kOff, vOff, scores, o, Nq, Nk, H, D);
    }

    // ---------------------------------------------------------------------------------------------------
    // Two-group biased self-attention (LTX-2's keyframe guides): tokens from `split` on are group 1 (the guide tokens), the rest group 0; a score
    // whose query and key are in different groups gets tokenBias[query] + tokenBias[key] before the softmax (tokenBias is 0 for group 0).
    // ---------------------------------------------------------------------------------------------------
    private Action<KernelConfig, FV, FV, FV, FV, int, int, int, int, int, int, int, int, int, int>? _biasCross;
    private Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int, int, int>? _biasSelf;
    private Action<KernelConfig, FV, FV, FV, FV, int, int, int, int, int, int, int, int, int, int> BiasCrossKernel()
    {
        if (_biasCross != null) return _biasCross;
        if (_acc.WarpSize < TiledAttention.LanesPerQuery || !global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc)) _shuffleOk = false;
        if (_shuffleOk != false)
        {
            try { _biasCross = _acc.LoadStreamKernel<FV, FV, FV, FV, int, int, int, int, int, int, int, int, int, int>(TiledAttention.CrossD128Bias, TiledSpec); _shuffleOk = true; return _biasCross; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _shuffleOk = false; }
        }
        return _biasCross = _acc.LoadStreamKernel<FV, FV, FV, FV, int, int, int, int, int, int, int, int, int, int>(TiledAttention.CrossD128BiasSmem, TiledSpec);
    }
    private Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int, int, int> BiasSelfKernel()
    {
        if (_biasSelf != null) return _biasSelf;
        if (_acc.WarpSize < TiledAttention.LanesPerQuery || !global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffle(_acc)) _shuffleOk = false;
        if (_shuffleOk != false)
        {
            try { _biasSelf = _acc.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int, int, int, int, int>(TiledAttention.SelfD128Bias, TiledSpec); _shuffleOk = true; return _biasSelf; }
            catch (Exception ex) when (ex is global::ILGPU.InternalCompilerException || ex.InnerException is global::ILGPU.Backends.InvalidCodeGenerationException || ex is NotSupportedException) { _shuffleOk = false; }
        }
        return _biasSelf = _acc.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int, int, int, int, int>(TiledAttention.SelfD128BiasSmem, TiledSpec);
    }

    private Action<Index1D, FV, FV, int, int>? _scoreBias;
    private static void ScoreBiasImpl(Index1D idx, FV s, FV tokenBias, int N, int split)
    {
        int j = idx % N, i = (idx / N) % N;                          // scores [h][i][j]
        bool g = i >= split;
        float bl = g ? tokenBias[i] : 0f, bhm = g ? 0f : 1f;        // a guide query adds its own bias to noisy keys; a noisy query takes a guide key's
        s[idx] += j >= split ? bhm * tokenBias[j] : bl;
    }

    /// <summary>The most negative token bias <see cref="BiasedAttention"/> takes (a fully blocked token: ln 0). Finite, so no infinity enters the softmax.</summary>
    public const float BlockedTokenBias = -1e30f;

    /// <summary>True when <see cref="BiasedAttention"/> runs a flash kernel (no score matrix, <c>scores</c> may be default): the tensor-core ones or the portable one.</summary>
    public bool UsesFlashBiasedAttention(int headDim)
        => headDim == 128 && ((TensorCoreBiasedAttention && (UsesMmaExactAttention(headDim) || UsesMmaAttention(headDim))) || UsesTiledAttention(headDim));

    /// <summary>
    /// <see cref="BiasedAttention"/> on the tensor cores where <see cref="Attention"/> runs there. Default ON (env TRELLIS2_MMA_BIAS_ATTN=0 turns it off: the portable
    /// fp32 kernel). DECIDED 2026-11-19 by a pre-registered test (TJ chose it after a 3-seed run missed by 6%; the rule written before any of its clips ran):
    /// LTX-2 distilled 768 x 512 x 121 clips guided by a keyframe at frame 0, strength 0.6, nine seeds (42 / 7 / 1234 / 3 / 99 / 777 / 2025 / 4242 / 31337),
    /// mean |frame difference| (0..255) from the CUDA all-fp32 clip: these kernels (with the fp16 exact attention) 0.302 / 0.130 / 0.256 / 0.044 / 0.317 /
    /// 0.110 / 0.082 / 0.342 / 0.167 (mean 0.194), the OpenCL fp32 path 0.268 / 0.089 / 0.289 / 0.092 / 0.345 / 0.356 / 0.095 / 0.075 / 2.477 (mean 0.454):
    /// the rule needed the first to be no larger. OpenCL's seed-31337 clip diverged far (2.48); without that seed 0.198 vs 0.201, still inside. MEASURED 2026-11-19, RTX 4070, 6528 x 6528 tokens (a 384-token guide frame at ln 0.6), 32 heads: portable 193.6 ms, exact tensor-core
    /// (fp16 halves) 61.3 ms, bf16 tensor-core 23.7 ms. Against ComfyUI on CUDA the two-guide call is 1.27e-5 (before: the portable biased kernel
    /// beside the bf16-halves exact one 2.26e-5; OpenCL, all fp32, 4.80e-6).
    /// </summary>
    public bool TensorCoreBiasedAttention { get; set; } = Environment.GetEnvironmentVariable("TRELLIS2_MMA_BIAS_ATTN") != "0";

    /// <summary>
    /// Self-attention over <paramref name="N"/> tokens (as <see cref="Attention"/>; q and k / v may sit in one buffer or two) with a two-group additive score bias: tokens
    /// from <paramref name="split"/> on are group 1, the rest group 0, and a score whose query and key are in different groups gets
    /// <c>tokenBias[query] + tokenBias[key]</c> (<paramref name="tokenBias"/> [N]: 0 for group 0, at least <see cref="BlockedTokenBias"/>). LTX-2's keyframe guides:
    /// tokenBias = ln(strength x mask) of a guide token, MEASURED on ComfyUI's attention masks (one guide, two guides at different strengths, a pixel mask: every entry).
    /// Head width 128 runs the same kernel <see cref="Attention"/> would, in its bias form: on a tensor-core card <see cref="MmaAttention.KernelExactBias"/>
    /// (<see cref="PreciseActivations"/> with <see cref="ExactTensorCoreAttention"/>) or <see cref="MmaAttention.KernelBias"/> (bf16 activations), else the portable flash
    /// kernel in fp32, chunked like <see cref="Attention"/>; other widths and backends without it run the reference kernels, which need <paramref name="scores"/> of
    /// H * N * N floats.
    /// </summary>
    public void BiasedAttention(FV q, int qStride, int qOff, FV kv, int kvStride, int kOff, int vOff, FV scores, FV o, int N, int H, int D, int split, FV tokenBias)
    {
        if (tokenBias.Length < N) throw new ArgumentException($"a bias per token: {N} values", nameof(tokenBias));
        if (TensorCoreBiasedAttention && UsesMmaExactAttention(D))
        {
            // as Attention's exact path, one dispatch (the centring shifts a query's scores by one constant; the bias is per query and key, added inside the
            // kernel, so the softmax is the same)
            PrepareExact(q, qStride, qOff, kv, kvStride, kOff, vOff, N, N, H, D);
            _flashExactBias ??= _acc.LoadStreamKernel<FV, UV, FV, FV, UV, int, int, int, int, int, int, int, int, int>(MmaAttention.KernelExactBias);
            _flashExactBias(new KernelConfig(((N + MmaAttention.QTile - 1) / MmaAttention.QTile) * H, MmaAttention.Threads),
                q, _kvSplit!.View, o, tokenBias, _scl!.View, N, N, H, qStride, qOff, kvStride, kOff, vOff, split);
            return;
        }
        if (TensorCoreBiasedAttention && UsesMmaAttention(D))
        {
            _flashBias ??= _acc.LoadStreamKernel<FV, UV, FV, FV, int, int, int, int, int, int, int, int, int>(MmaAttention.KernelBias);
            _toBf16Pairs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, UV>(ToBf16PairsImpl);
            long pairs = ((long)(N - 1) * kvStride + Math.Max(kOff, vOff) + H * D + 1) / 2;
            if (_kv16 == null || _kv16.Length < pairs) { _kv16?.Dispose(); _kv16 = _acc.Allocate1D<uint>(pairs); }
            _toBf16Pairs((int)pairs, kv, _kv16.View);
            _flashBias(new KernelConfig(((N + MmaAttention.QTile - 1) / MmaAttention.QTile) * H, MmaAttention.Threads),
                q, _kv16.View, o, tokenBias, N, N, H, qStride, qOff, kvStride, kOff, vOff, split);
            return;
        }
        if (UsesFlashBiasedAttention(D))
        {
            IContiguousArrayView qv = q.BaseView, kvv = kv.BaseView;
            bool self = qv.Buffer == kvv.Buffer;
            if (self && qv.Index != kvv.Index) throw new ArgumentException("q and kv share a buffer but start at different offsets; pass the same view with offsets");
            Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int, int, int, int, int>? selfK = null;
            Action<KernelConfig, FV, FV, FV, FV, int, int, int, int, int, int, int, int, int, int>? crossK = null;
            if (self) selfK = BiasSelfKernel(); else crossK = BiasCrossKernel();     // resolves _shuffleOk, which sets the queries per group
            int qpg = _shuffleOk == true ? TiledAttention.QueriesPerGroup : TiledAttention.QueriesPerGroupSmem;
            long perRow = Math.Max(1L, (long)N * H);
            int chunk = (int)Math.Min(N, Math.Max(qpg, MaxAttentionPairsPerDispatch / perRow / qpg * qpg));   // no dispatch grows with the input (see Attention)
            for (int r0 = 0; r0 < N; r0 += chunk)
            {
                int rows = Math.Min(chunk, N - r0);
                var oc = r0 == 0 && rows == N ? o : o.SubView((long)r0 * H * D, (long)rows * H * D);
                int qo = qOff + r0 * qStride;
                // the kernel's query rows start at token r0 (its qBase); keys are absolute
                if (self) selfK!(Cfg(rows, H), q, oc, tokenBias, rows, N, H, qStride, qo, kvStride, kOff, vOff, split, r0);
                else crossK!(Cfg(rows, H), q, kv, oc, tokenBias, rows, N, H, qStride, qo, kvStride, kOff, vOff, split, r0);
            }
            return;
        }
        long need = (long)H * N * N;
        if (scores.Length < need)
            throw new ArgumentException($"reference biased attention needs scores of H * N * N = {need} elements, got {scores.Length}: no flash biased attention "
                + $"path on {_acc.AcceleratorType} for head width {D} (see UsesFlashBiasedAttention)", nameof(scores));
        if (need > int.MaxValue)
            throw new ArgumentException($"reference biased attention over H * N * N = {need} scores exceeds the kernel's int index range", nameof(scores));
        _scoreBias ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(ScoreBiasImpl);
        _pv ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int, int>(PvImpl);
        Scores((int)need, q, kv, scores, N, N, H, D, qStride, qOff, kvStride, kOff, 1f / MathF.Sqrt(D));
        _scoreBias((int)need, scores, tokenBias, N, split);
        SoftmaxRows(scores, H * N, N);
        _pv(N * H * D, scores, kv, o, N, N, H, D, kvStride, vOff);
    }

    /// <summary>scores must hold H*Nq*Nk floats. o is [Nq, H*D].</summary>
    public void ReferenceAttention(FV q, int qStride, int qOff, FV kv, int kvStride, int kOff, int vOff, FV scores, FV o, int Nq, int Nk, int H, int D)
    {
        // The reference path materializes every score: it needs scores of H * Nq * Nk. A smaller view (callers on a flash-capable backend pass
        // a placeholder) used to be indexed past its end - an "X index out of bounds" assertion that killed the process on the CPU accelerator
        // (Trellis2_Flow20kTokens_OpTimes, 2026-11-04), a silent out-of-bounds write on a GPU. Size scores with UsesFlashAttention.
        // The queries run in chunks of as many rows as the scores buffer holds (callers size it with ScoresElements: H * Nq * Nk capped by the device's buffer limit
        // and int.MaxValue; WebGL has no flash kernel and its 1 GiB buffers held H * N^2 only to ~4.7k tokens, 12-07 audit). Each row's scores, softmax and output
        // depend on that row alone: the chunks are exact; in the browser each is its own command buffer.
        long perRow = (long)H * Nk;
        if (scores.Length < perRow)
            throw new ArgumentException($"reference attention needs scores of at least H * Nk = {perRow} elements (one query row), got {scores.Length}: no flash attention "
                + $"path on {_acc.AcceleratorType} for head width {D} (size it with ScoresElements)", nameof(scores));
        int rowsPer = (int)Math.Min(Nq, Math.Min(scores.Length, int.MaxValue) / perRow);
        _pv ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int, int>(PvImpl);
        float scale = 1f / MathF.Sqrt(D);
        for (int r0 = 0; r0 < Nq; r0 += rowsPer)
        {
            int rows = Math.Min(rowsPer, Nq - r0);
            var oc = rows == Nq ? o : o.SubView((long)r0 * H * D, (long)rows * H * D);
            Scores((int)(perRow * rows), q, kv, scores, rows, Nk, H, D, qStride, qOff + r0 * qStride, kvStride, kOff, scale);
            SoftmaxRows(scores, H * rows, Nk);
            _pv(rows * H * D, scores, kv, oc, rows, Nk, H, D, kvStride, vOff);
            if (rows < Nq) _acc.Submit();
        }
    }

    /// <summary>
    /// The scores buffer an attention of <paramref name="heads"/> x <paramref name="nq"/> queries x <paramref name="nk"/> keys needs: 1 where a flash kernel runs (no score matrix), else
    /// H * Nq * Nk capped at what one buffer of this device holds (and int.MaxValue elements), never below one query row: <see cref="ReferenceAttention"/> runs the queries in chunks of what fits.
    /// </summary>
    public long ScoresElements(int headDim, long heads, long nq, long nk)
    {
        if (UsesFlashAttention(headDim)) return 1;
        long cap = Math.Min(int.MaxValue, _acc.MaxBufferLengthInBytes / 4);
        return Math.Max(heads * nk, Math.Min(heads * nq * nk, cap / Math.Max(1, heads * nk) * heads * nk));
    }
}
