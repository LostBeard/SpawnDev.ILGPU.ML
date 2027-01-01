using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Fused weight dequantization inside MatMul — dequantize GGUF-quantized weights
/// as they load into registers, never expanding the full weight matrix.
///
/// Standard path: dequantize ALL weights (2.3GB → 4.6GB) → MatMul
/// Fused path: load quantized block → dequantize in register → accumulate → next block
///
/// Memory bandwidth saved: weights stay compressed in GPU memory.
/// Only expand to FP32 in registers during the actual computation.
///
/// WEIGHT ORIENTATION CONTRACT: the quantized bytes are the GGUF tensor's raw storage,
/// which for a linear weight is [N rows][K contiguous] (ggml ne = [K, N], ne0 fastest).
/// The kernels read it that way — output[m,n] = Σ_k input[m,k] · W[n,k] — which IS the
/// ONNX MatMul with B declared [K, N]. Do NOT "fix" the indexing to read [K rows][N]:
/// the transposed read is the contract that lets raw GGUF bytes serve as MatMul B.
///
/// BLOCK LAYOUTS are exact ports of ggml-quants.c dequantize_row_* (fetched + verified
/// 2026-06-11, see _DevComms seven P1 thread). The element ORDER inside a block is part
/// of the format: Q4_0/Q4_K take low nibbles of a byte run first, then high nibbles —
/// an interleaved read permutes the weights and produces silent garbage. The CPU
/// reference (GGUFModel.Dequantize*) implements the same layouts; the unit tests assert
/// GPU == CPU per type.
///
/// Supported here: Q4_0 (18B/32), Q8_0 (34B/32), Q4_K (144B/256), Q5_K (176B/256), Q6_K (210B/256) —
/// the gemma4 Q4_K_M mix plus the common legacy types. Anything else must be
/// CPU-dequantized to F32 at load (see GGUFGraphBuilder.ExtractWeight); the loader
/// gates on <see cref="Supports"/> so an unsupported type can never reach Forward.
///
/// All backends use ONE kernel per type reading bytes from int32 words (Cast&lt;byte,int&gt;):
/// browser backends require it (ArrayView&lt;byte&gt; WGSL transpilation reads packed words),
/// and on desktop the extra shift/mask is noise next to memory bandwidth. One
/// implementation per type means one place to be wrong. NOTE: callers must upload
/// quantized buffers padded to a 4-byte multiple or Cast truncates the tail bytes
/// (InferenceSession.CreateFromGGUF does).
/// </summary>
public partial class FusedDequantMatMul : IDisposable
{
    private readonly Accelerator _accelerator;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>>? _kernelQ4_0, _kernelQ8_0, _kernelQ4_K, _kernelQ6_K, _kernelMXFP4, _kernelQ5_0, _kernelQ4_1;

    // ── M=1 (GEMV) coalesced path ──
    // At seq=1 decode, M=1, so the general one-thread-per-output-element kernel above launches only N
    // threads, each STREAMING an entire weight row — consecutive threads read consecutive rows (strided
    // by bytesPerRow), so the warp's loads are uncoalesced (~32x bandwidth waste), and N threads with no
    // K-parallelism leaves the GPU under-occupied. MEASURED: this is 96.9% of gemma4:12b decode time
    // (~25ms per MLP down-proj at ~0.26% of card bandwidth). The GEMV kernels below assign a GROUP of
    // GemvGroupSize threads to ONE output column n; thread tid strides k=tid,tid+G,... so consecutive
    // lanes read consecutive k = consecutive weight bytes (coalesced), then a shared-memory tree reduction
    // sums the per-thread partials. Same per-type decode (DecodeQ4KElement etc.) — only the parallel shape
    // changes — so the M>1 oracle correctness carries over. Dispatched only when M==1; M>1 keeps the GEMM.
    // Group size is 64 = the LOWEST max-group-per-dim across our backends (the ILGPU CPU accelerator caps
    // groupDim at 64; WebGPU/WebGL allow 256, CUDA 1024). A larger group would throw
    // "Invalid group dimensions (128,...) exceeds maximum (64,64,64)" on CPU. 64 = 2 warps, still fully
    // coalesced per warp and ample K-parallelism; must stay a power of two for the tree reduction.
    private const int GemvGroupSize = 64;

    // dp4a GEMV: warps PER BLOCK. The original launch was 1 warp/block (KernelConfig(N, 32)); on the 4070 the
    // hardware blocks-per-SM cap (~16-32) then limited occupancy to ~16-32 of the 48 max warps/SM ⇒ ~54% of
    // peak bandwidth. Packing multiple warps/block (each warp still computes ONE output column with its 32
    // lanes + warp-shuffle reduce; NO shared mem, so no extra pressure) fills the SM with warps ⇒ higher
    // achieved bandwidth — the llama.cpp MMVQ structure. CUDA-only (warp==32). Power-of-two.
    private const int Dp4aWarps = 4;

    /// <summary>Route WebGPU M==1 onto the cooperative shared-mem GEMV (hardware re-measurement of
    /// the voided 2026-06-13 SwiftShader-era "75x slower" exclusion - see the routing comment).
    /// Env GGUF_GEMV_WEBGPU=1 or set directly. Default OFF until the A/B verdict.</summary>
    public static bool EnableWebGPUGemv =
        Environment.GetEnvironmentVariable("GGUF_GEMV_WEBGPU") == "1";

    // DIAGNOSTIC TOGGLE (env GGUF_GEMV_OFF=1): force M==1 onto the per-element M*N kernel instead of
    // the shared-memory/barrier GEMV. A/B switch for isolating the M=1 GEMV as a suspect in the CPU
    // KV-decode non-determinism investigation (2026-06-15). Read once; zero cost in production.
    internal static readonly bool ForcePerElementGemv =
        Environment.GetEnvironmentVariable("GGUF_GEMV_OFF") == "1";

    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>>? _gemvQ4_K, _gemvQ6_K, _gemvQ8_0, _gemvQ4_0, _gemvMXFP4, _gemvWarpQ4_K, _gemvWarpQ6_K, _gemvQ5_0, _gemvQ4_1;

    // Warp-cooperative GEMV (opt-in GGUF_GEMV_V2=1): the default GEMV pays two Group.Barrier() per super-block
    // (scale-decode + before-reuse) plus a shared-mem tree reduction — those syncs cap M=1 decode at ~10% of the
    // card's bandwidth. The warp kernel shares sub-block scales + reduces via Warp.Shuffle (warp-synchronous, NO
    // barrier, NO shared mem). Q4_K first (the qwen decode weight). Gated to warp>=32 GPUs (CUDA/OpenCL); CPU/Wasm
    // (small warp) keep the portable shared-mem kernel. Bit-identical math (same DecodeQ4KNibble + folded scales).
    public static bool EnableWarpGemv =
        Environment.GetEnvironmentVariable("GGUF_GEMV_V2") == "1";

    // dp4a int8-activation decode GEMV (opt-in GGUF_GEMV_DP4A=1): the llama.cpp/Ollama MMVQ technique. The
    // activation vector is quantized to int8 per 32-block (block_q8_1: int8 quants + scale d + s=d·Σq) once per
    // matmul, then the dot runs in the INTEGER domain via dp4a (4x int8 MAC/instr) — 8 float FMAs/word become
    // 2 dp4a, freeing the issue slots so the 32-bit weight loads saturate bandwidth (the path past our warp
    // GEMV's ~26%). NUMERICS: int8-approximate (the activation quant), NOT float-exact — same approximation
    // Ollama uses; validate vs the int8-activation reference / Ollama oracle, not the float GEMV. CUDA only
    // (dp4a is a CUDA inline-PTX intrinsic). Q4_K first (qwen's main decode weight).
    // MEASURED 2026-11-09 in the batch decoder (RTX 4070, qwen3:1.7b Q4_K_M, nsys + interleaved tok/s, quiet machine; TJ: int8 activations only as an
    // opt-in, measure first): per GEMV vs the float vector kernels Q4_K 39.3 -> 36.5 / 13.5 -> 13.8 / 14.8 -> 12.1 us, Q6_K down 41.2 -> 37.8, the Q6_K
    // LM head 648 -> 810 (slower), plus QuantizeActQ8_1 (one group, 4.8 us) per launch, ~112 a token. Decode 203.9 / 203.4 -> 183.4 / 183.1 tok/s
    // (-10%), and the greedy text leaves the float path after ~10 tokens. Not wired into the decode path (ForwardRows): as built it is slower AND
    // less accurate. A worthwhile opt-in would need the activation quantized once per input (fused into the preceding norm), vector-style dp4a
    // kernels, and the head left in float: estimated ~+4% decode at that accuracy cost.
    public static bool EnableDp4aGemv =
        Environment.GetEnvironmentVariable("GGUF_GEMV_DP4A") == "1";

    // Cached int8-quantized-activation temp buffers, per K (a model uses a few distinct K). Member-owned (never
    // method-local) so a pending dispatch never references a freed buffer (CLAUDE.md "Never Dispose Before Flush").
    private readonly Dictionary<int, MemoryBuffer1D<int, Stride1D.Dense>> _actQs = new();
    private readonly Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> _actDs = new();
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int>? _quantActKernel;
    private Action<KernelConfig, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>>? _gemvDp4aQ4_K, _gemvDp4aQ6_K;

    // Multi-row dequant GEMM for M>1 (prefill): dequant each weight element ONCE, reuse across GemmMTile rows —
    // kills the O(M) redundant dequant of the general per-element kernel (the prefill bottleneck). Output is
    // BIT-IDENTICAL to the per-element kernel (a faster MatMul, not a semantic change); A/B-VERIFIED on
    // qwen2.5-coder:7b Q4_K_M (CUDA, 50-tok prompt) — token+logit identical, prefill 34.0s→2.0s (~16.6x).
    // DEFAULT ON (2026-06-22): the full 6-backend sweep is GREEN — PMT FusedDequantMatMul_{MultiRow,RegBlocked}
    // _MatchesOracle_{Q4_K,Q6_K} 56/56 across CPU/CUDA/OpenCL/WebGPU/WebGL/Wasm vs the ggml CPU reference.
    // Env GGUF_GEMM_MR=0 forces it OFF (per-element fallback — the A/B diagnostic). Q4_K/Q6_K only; other
    // types' M>1 still use the per-element kernel; browser GPU keeps per-element by design (see dispatch).
    public static bool EnableMultiRowGemm =
        Environment.GetEnvironmentVariable("GGUF_GEMM_MR") != "0";

    // 128 x 128 tile dequant GEMM for Q4_K prefill (CUDA): 256 threads each hold an 8 x 8 register tile (64 FMAs per 16 shared loads, against the 64 x 64 / 4 x 4 kernel's 16 per 8), a K-tile of
    // 32 (one Q4_K sub-block: one scale and one min per column) so there are two barriers per 32 k instead of three per 16, and the B tile is dequantised from whole 32-bit words.
    // MEASURED 2026-10-16 (RTX 4070): the 64 x 64 kernel ran a llama3.1:8b prefill's matrix multiplies at ~1.4 TFLOPS of the 29 the card does. GGUF_GEMM_FAST=0 turns it off (the A/B).
    public static bool EnableFastGemm = Environment.GetEnvironmentVariable("GGUF_GEMM_FAST") != "0";
    /// <summary>M &gt; 1 of Q4_K / Q6_K on the tensor-core GEMMs (<see cref="MmaKQuantGemm"/>) on CUDA sm_75+ (default on). GGUF_GEMM_MMA=0 turns them off (the SIMT kernels: the A/B).</summary>
    public static bool EnableMmaGemm = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA") != "0";
    /// <summary>The kernel family <see cref="Forward"/> last took for M &gt; 1 ("mma-q4k", "mma-q4k-sm75", "mma-q6k", "mma-q6k-sm75" or "simt"): tests check the route they mean to cover.</summary>
    public string LastGemmKernel { get; private set; } = "";
    /// <summary>Diagnostics (GGUFSPEED peaks): called with the input of every product before it runs.</summary>
    internal static Action<string, ArrayView1D<float, Stride1D.Dense>>? InputSeen;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _mmaQ4K, _mmaQ4KSm75, _mmaQ4KV2, _mmaQ4KSm75V2, _mmaQ4KV3, _mmaQ4KSm75V3;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _mmaQ6K, _mmaQ6KSm75, _mmaQ6KV2, _mmaQ6KSm75V2, _mmaQ6KV3, _mmaQ6KSm75V3;
    /// <summary>Tests: the Turing (sm_75, m16n8k8) variant of the tensor-core GEMM on an sm_80+ card too (its instructions run there), so it is gated where no Turing card is.</summary>
    public static bool ForceSm75Mma = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_SM75") == "1";
    /// <summary>
    /// The V2 tensor-core K-quant GEMMs (MmaKQuantGemm.*V2: double-buffered shared tiles, 64-bit fragment loads; default on). GGUF_GEMM_MMA_V2=0
    /// runs the V1 kernels (the A/B). Same arithmetic: the operands are rounded and accumulated identically, only the staging differs.
    /// </summary>
    public static bool EnableMmaV2 = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_V2") != "0";
    /// <summary>
    /// The V3 tensor-core K-quant GEMMs (MmaKQuantGemm.*V3: 256 x 128 tiles, so each weight tile is decoded once per 256 rows; V2's 64-bit
    /// fragment loads, single-buffered). Taken over V2 when on and M is large enough to fill 256-row tiles. GGUF_GEMM_MMA_V3=0 = V2.
    /// </summary>
    public static bool EnableMmaV3 = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_V3") != "0";
    /// <summary>The row count from which <see cref="EnableMmaV3"/> applies.</summary>
    public static int MmaV3MinRows = 512;
    /// <summary>
    /// Scratch-operand GEMM for large M (default on): the weight is dequantized ONCE to f16 (MmaKQuantGemm.Dequant*F16: the same decode helpers as
    /// the in-kernel GEMMs, bit-identical words) and A rounded to f16 (cvt.rn), then the 16-bit tensor-core GEMM runs (sm_80+: MmaGemm.KernelF16PackedV4,
    /// cp.async + ldmatrix; sm_75: KernelF16Sm75PackedV2). Same operands, same MMA instruction and K order as the V3 kernels: bit-identical output.
    /// The in-kernel kernels decode each weight once per 256-row band; this decodes it once per call. GGUF_GEMM_MMA_SCRATCH=0 = the V3 / V2 kernels.
    /// </summary>
    public static bool EnableMmaScratch = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_SCRATCH") != "0";

    /// <summary>
    /// sm_80+: the 16-bit tensor-core GEMMs (this scratch path and the training backward's) run MmaGemm's V5 kernels (4 warps of 64 x 64 per
    /// 128 x 128 block) instead of V4 (8 warps of 64 x 32). Each output accumulates the same MMAs in the same K order: bit-identical.
    /// MEASURED 2026-11-05 (RTX 4070, llama3.1:8b shapes at 1,600 rows): 43.7 -> 46.0 (q / o), 49.4 -> 52.0 (down), 45.4 -> 48.4 (gate / up) TFLOPS f16.
    /// GGUF_GEMM_V5=0 = V4.
    /// </summary>
    public static bool EnableMmaV5 = Environment.GetEnvironmentVariable("GGUF_GEMM_V5") != "0";

    /// <summary>
    /// sm_80+ with <see cref="EnableMmaV5"/>: the V6 kernels (V5 with three cp.async stages and XOR-swizzled 64-byte rows, 48 KB shared).
    /// Bit-identical. MEASURED 2026-11-05 (RTX 4070): +1.5 - 4% over V5 (f16 q / o 45.2 -> 46.9, down 52.3 -> 53.9 TFLOPS). GGUF_GEMM_V6=0 = V5.
    /// </summary>
    public static bool EnableMmaV6 = Environment.GetEnvironmentVariable("GGUF_GEMM_V6") != "0";

    /// <summary>
    /// Turing (sm_75): the 16-bit GEMMs run MmaGemm.KernelF16Sm75PackedV5 (64 x 64 warp tiles, ldmatrix, register-staged double buffering) instead
    /// of PackedV2, and with it the Turing sibling groups and SwiGLU epilogue. Bit-identical (same m16n8k8 MMAs per output, same K order).
    /// MEASURED 2026-11-05 on an RTX 2060 (Seven, llama3.1:8b LoRA step at 1,600 tokens): 5,804 -> 5,564 ms, identical loss and gradients.
    /// GGUF_GEMM_SM75_V5=0 = PackedV2.
    /// </summary>
    public static bool EnableMmaSm75V5 = Environment.GetEnvironmentVariable("GGUF_GEMM_SM75_V5") != "0";

    /// <summary>
    /// Turing with <see cref="EnableMmaSm75V5"/>: the V6 form (XOR-swizzled 64-byte rows: two stages in 32 KB, so two blocks fit an SM's 64 KB of
    /// shared memory where V5's 40 KB fit one). Bit-identical. GGUF_GEMM_SM75_V6=0 = V5.
    /// </summary>
    public static bool EnableMmaSm75V6 = Environment.GetEnvironmentVariable("GGUF_GEMM_SM75_V6") != "0";

    /// <summary>
    /// Turing: the V7 kernels (256 x 128 block tiles: 85 FLOP per loaded byte vs 64) for 0 = none, 1 = every GEMM, 2 = reductions of 8,192 or more
    /// (env GGUF_GEMM_SM75_V7 = 0 / 1 / long; default long). Bit-identical. The RTX 2060's GEMMs are DRAM-bound (Nsight: the K = 14,336 GEMMs at
    /// ~14.5 TFLOPS where a 128 x 128 tile's ceiling at 336 GB/s is ~21.5). MEASURED by Seven on the RTX 2060 (llama3.1:8b LoRA step, 1,600 tokens):
    /// V6 4,654 ms, V7 on every GEMM 4,893, V7 on the long reductions 4,533 (identical losses). The first pass compiles the bigger kernels (~7 s once).
    /// </summary>
    public static int Sm75V7Mode = Environment.GetEnvironmentVariable("GGUF_GEMM_SM75_V7") switch { "0" => 0, "1" => 1, _ => 2 };

    internal static bool UseSm75V7(int K) => Sm75V7Mode == 1 || (Sm75V7Mode == 2 && K >= 8192);

    internal static int V7Tiles(int M, int N) => ((M + Trellis2.MmaGemm.V7BM - 1) / Trellis2.MmaGemm.V7BM) * ((N + Trellis2.MmaGemm.BN - 1) / Trellis2.MmaGemm.BN);

    /// <summary>The row count from which <see cref="EnableMmaScratch"/> applies; null: by type and shape (<see cref="WrittenOut"/>), and 512 for several weights in one GEMM.</summary>
    public static int? MmaScratchMinRows = null;

    /// <summary>
    /// Whether <paramref name="M"/> rows are fastest with the weights written out as f16 first. MEASURED 2026-12-29 (RTX 4070, tools/llm-bench/prompt_products_bench.cs, seven shapes from 1536 -> 256 to 10240 -> 2560, 16..512 rows): Q8_0, whose
    /// packed blocks no tensor-core kernel reads, always (at 16..256 rows 2-7 times as fast as the plain kernels); Q6_K and Q4_0 from the second tile of 128 rows on (1.1-1.7 and 1.1-1.4), Q4_K from the third (1.0-1.4; at 256 rows
    /// 0.9-1.2), but not a grid so small that the packed kernels split it over K (64 us written out, 23 packed). Turing is not measured: 512 as before.
    /// </summary>
    private bool WrittenOut(GGMLType type, int M, int K, int N, bool turing)
    {
        if (MmaScratchMinRows is { } from) return M >= from;
        if (type is GGMLType.Q8_0 or GGMLType.Q8_0G) return true;
        bool split = !turing && EnableMmaV2 && KqSplitK && SplitCount((M + MmaKQuantGemm.BM - 1) / MmaKQuantGemm.BM * ((N + MmaKQuantGemm.BN - 1) / MmaKQuantGemm.BN), K / MmaKQuantGemm.BK, _accelerator.NumMultiprocessors) > 1;
        return M >= 512 ? type != GGMLType.Q4_0 || !split : !turing && !split && M > (type == GGMLType.Q4_K ? 256 : 128);
    }
    /// <summary>
    /// The largest f16 weight (N x K x 2 bytes) the scratch path dequantizes; larger ones run the in-kernel V3 GEMM. MEASURED 2026-11-05: an 8B
    /// model's 128,256-word output head took a 1,002 MiB scratch, which pushed a 1,600-token training step onto a near-full 12 GB card and made
    /// it slower (3.0 -> 3.6 s). The largest layer weight of an 8B model is 112 MiB.
    /// </summary>
    public static long MmaScratchMaxWeightBytes = 256L << 20;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _scratchA16, _scratchW16, _scratchA16Lo;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _q8Qs;
    private Action<KernelConfig, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvQ6Dp4aSplit;
    /// <summary>
    /// The prefill half of <see cref="Int8ActGemv"/> (on with it; env GGUF_INT8_ACT_GEMM=0 is the A/B): M &gt; 1 rows of Q4_K / Q6_K on the int8 tensor-core
    /// GEMMs (<see cref="MmaS8Gemm"/>, llama.cpp / Ollama's MMQ scheme: A in q8_1, W unpacked to int8 with per-32-value scales). CUDA sm_80+.
    /// </summary>
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _s8Q4KDirectSwiGLU, _s8Q4KDirectSwiGLUM32;
    /// <summary>
    /// Prefills of at most this many rows take the int8 GEMMs' M32 kernels (a 32-row A tile, as ggml's mmq sizes mmq_x to the batch): the 128-row tile spent
    /// 4.4x the needed MMAs on padding at a 29-token prompt (nsys 2026-11-11: Ollama's mmq 20 us a GEMM, ours 64-140 us). Env GGUF_S8_M32_MAX (0 = off) is the A/B.
    /// </summary>
    public static int S8M32Max = int.TryParse(Environment.GetEnvironmentVariable("GGUF_S8_M32_MAX"), out var m32Max) ? m32Max : 64;

    /// <summary>
    /// Opt-in int8 activations, prefill: a JOINED Q4_K gate | up weight [2 Nff, K] with SwiGLU in the GEMM's epilogue (<c>MmaS8Gemm.S8Q4KDirectSwiGLU</c>):
    /// writes s [M, Nff] = silu(x W_gate^T) * (x W_up^T) without the gate | up output reaching memory. The same MMAs and SwiGLU expression as the GEMM then
    /// <c>GgufBatchDecoder.SwigluJoinedImpl</c>: bit-identical. pre: x as q8_1 when its producer wrote it. Returns false (nothing launched) where it does
    /// not apply (the int8 GEMM's conditions, Q4_K, Nff % 64, <see cref="Int8ActFuse"/>); the caller then runs the GEMM and the SwiGLU.
    /// </summary>
    public bool ForwardGateUpSwiGLUInt8(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> wGateUp, GGMLType type,
        ArrayView1D<float, Stride1D.Dense> s, int M, int K, int Nff, Q8Act? pre)
    {
        if (!(M > RowsMax && Int8ActGemv && Int8ActGemm && Int8ActFuse && S8Direct && type == GGMLType.Q4_K && K % 256 == 0 && Nff % 64 == 0
            && CudaCaps.TensorCores(_accelerator) && CudaCaps.Dp4a(_accelerator) && CanShuffle32 && (((IContiguousArrayView)wGateUp.BaseView).IndexInBytes & 15) == 0))
            return false;
        // a small grid (a short prompt): the split-K GEMM then the SwiGLU kernel fill the SMs; this kernel cannot split K (SwiGLU needs the full sums)
        bool m32 = M <= S8M32Max;
        int bmS = m32 ? MmaS8Gemm.BMS : MmaS8Gemm.BM;
        if (S8KSplit(((M + bmS - 1) / bmS) * (Nff / 64), K) > 1) return false;
        long aQ = (long)M * K;
        ArrayView1D<Trellis2.U4, Stride1D.Dense> aqU, asU;
        bool fused8 = pre.HasValue && pre.Value.Qs.Length >= aQ && pre.Value.Ds.Length >= aQ / 16 && (((IContiguousArrayView)pre.Value.Qs.BaseView).IndexInBytes & 15) == 0
            && (((IContiguousArrayView)pre.Value.Ds.BaseView).IndexInBytes & 15) == 0;
        if (fused8) { aqU = pre!.Value.Qs.SubView(0, aQ).Cast<byte, Trellis2.U4>(); asU = pre.Value.Ds.SubView(0, aQ / 16).Cast<float, Trellis2.U4>(); }
        else
        {
            var s8a = GrowScratch(ref _s8A, aQ / 4); var s8as = GrowScratch(ref _s8As, aQ / 16);
            _quantQ8Warp ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(QuantizeQ8_1WarpImpl);
            _quantQ8Warp((int)aQ, input.SubView(0, aQ), s8a.View.SubView(0, aQ / 4).Cast<uint, byte>(), s8as.View.SubView(0, aQ / 16).Cast<uint, float>());
            aqU = s8a.View.SubView(0, aQ / 4).Cast<uint, Trellis2.U4>(); asU = s8as.View.SubView(0, aQ / 16).Cast<uint, Trellis2.U4>();
        }
        int tiles = ((M + bmS - 1) / bmS) * (Nff / 64);
        var gk = m32 ? _s8Q4KDirectSwiGLUM32 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaS8Gemm.S8Q4KDirectSwiGLUM32<Gates.Silu>)
                     : _s8Q4KDirectSwiGLU ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaS8Gemm.S8Q4KDirectSwiGLU<Gates.Silu>);
        gk(new KernelConfig(tiles, MmaS8Gemm.Threads), aqU, asU, wGateUp.BaseView.Cast<W16>(), wGateUp.SubView((long)Nff * (K >> 8) * 144, (long)Nff * (K >> 8) * 144).BaseView.Cast<W16>(), s, M, K, Nff);
        LastGemmKernel = "mma-s8-q4k-direct-swiglu" + (m32 ? "-m32" : "") + (fused8 ? "-pre" : "");
        return true;
    }

    /// <summary>Q4_K prefill rows on <see cref="MmaS8Gemm"/>'s direct kernel (raw Q4_K, no unpack pass; default) or the unpack + S8Q4K pair (env GGUF_S8_DIRECT=0).</summary>
    public static bool S8Direct = Environment.GetEnvironmentVariable("GGUF_S8_DIRECT") != "0";
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _s8Q4KDirect, _s8Q4KDirectM32;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, long>? _sumSlices;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _s8Part;
    /// <summary>
    /// Split-K for the int8 Q4_K GEMM's SMALL grids (a short prompt: fewer 128 x 128 tiles than the GPU has SMs, each block looping all of K while most SMs
    /// sit idle - nsys 2026-11-11, 29 tokens: the o projection ran 16 blocks on 46 SMs at 63 us). Splits K so the grid fills the SMs once; env GGUF_S8_SPLITK=0 is the A/B.
    /// </summary>
    public static bool S8SplitK = Environment.GetEnvironmentVariable("GGUF_S8_SPLITK") != "0";
    /// <summary>The same split-K for the F16-weight tensor-core GEMM's small grids (MmaGemm.KernelF16PackedV6SplitK; qwen3 Q4_K_M's attn_v at a short prompt ran 8 blocks on 46 SMs, 121 us, on the OverlapV critical path); env GGUF_F16_SPLITK=0 is the A/B.</summary>
    public static bool F16SplitK = Environment.GetEnvironmentVariable("GGUF_F16_SPLITK") != "0";
    /// <summary>The same split-K for the default path's Q4_K / Q6_K tensor-core GEMMs below the scratch threshold (MmaKQuantGemm.Q4KV2SplitK / Q6KV2SplitK); env GGUF_KQ_SPLITK=0 is the A/B.</summary>
    public static bool KqSplitK = Environment.GetEnvironmentVariable("GGUF_KQ_SPLITK") != "0";
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _mmaQ4KV2SplitK, _mmaQ4KV2M32;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _mmaQ6KV2SplitK, _mmaQ6KV2M32;
    /// <summary>
    /// Prefills of at most this many rows take the default path's V2M32 K-quant kernels (MmaKQuantGemm.Q4KV2M32SplitK / Q6KV2M32SplitK: a 32-row A tile, as
    /// ggml's mmq sizes mmq_x to the batch; the 128-row tile spent 4.4x the needed MMAs on padding at 29 tokens). Env GGUF_KQ_M32_MAX (0 = off) is the A/B.
    /// </summary>
    public static int KqM32Max = int.TryParse(Environment.GetEnvironmentVariable("GGUF_KQ_M32_MAX"), out var kqM32) ? kqM32 : 64;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _kqPart;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _f16V6SplitK, _f16V6M32;
    /// <summary>
    /// Prefills of at most this many rows take the F16 GEMM's V6M32 kernel (MmaGemm.KernelF16PackedV6M32SplitK: a 32-row A tile; the 128-row tile spent 4.4x the
    /// needed MMAs on padding at 29 tokens, where qwen3's F16 v projection ran 107 us on 8 blocks). Env GGUF_F16_M32_MAX (0 = off) is the A/B.
    /// </summary>
    public static int F16M32Max = int.TryParse(Environment.GetEnvironmentVariable("GGUF_F16_M32_MAX"), out var f16M32) ? f16M32 : 64;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _f16Part;
    private int S8KSplit(int tiles, int K)
    {
        int sms = _accelerator.NumMultiprocessors, kt = K / MmaS8Gemm.BK;
        if (!S8SplitK) return 1;
        return SplitCount(tiles, kt, sms);
    }
    /// <summary>
    /// The split for a grid of <paramref name="tiles"/> blocks over <paramref name="kt"/> K tiles on <paramref name="sms"/> SMs: floor(SMs / tiles), so the split
    /// grid is ONE wave (1 when tiles &gt; SMs / 2); each slice at least 2 K tiles, none empty. MEASURED 2026-11-11 (RTX 4070, qwen3:1.7b Q4_K_M, 29 tokens,
    /// interleaved x3): floor 1,282 tok/s vs ceil(SMs / tiles) 1,240 on the default path (+3.3%: 16 tiles x 3 = 48 blocks left a 2-block tail wave), int8 1,888 vs 1,877.
    /// </summary>
    internal static int SplitCount(int tiles, int kt, int sms)
    {
        if (tiles <= 0 || tiles * 2 > sms) return 1;
        return SplitNoEmpty(Math.Min(sms / tiles, kt / 2), kt);
    }
    /// <summary>
    /// The split kernels give slice s the K tiles [s per, (s + 1) per) with per = ceil(kt / kSplit); a raw kSplit can leave the LAST slice empty
    /// (kt = 32, kSplit = 12: per = 3, slice 11 starts at tile 33), whose prologue load would read past K. ceil(kt / per) slices cover kt with none empty.
    /// </summary>
    internal static int SplitNoEmpty(int kSplit, int kt)
    {
        if (kSplit <= 1 || kt <= 1) return 1;
        int per = (kt + kSplit - 1) / kSplit;
        return (kt + per - 1) / per;
    }
    // C[i] = sum over s of P[s mn + i], in slice order (split-K's deterministic reduction)
    private static void SumSlicesImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense> c, int slices, long mn)
    {
        float acc = p[i];
        for (int s = 1; s < slices; s++) acc += p[s * mn + i];
        c[i] = acc;
    }
    /// <summary>
    /// With <see cref="Int8ActGemv"/>: F16-weight prefill rows (qwen3 Q4_K_M's attn_v) as Ollama runs them, the activations rounded to f16 and ONE tensor-core
    /// GEMM, instead of the default's hi + lo split (two GEMMs, fp32-path accuracy). On by default with the opt-in; env GGUF_INT8_ACT_F16=0 keeps the split.
    /// </summary>
    public static bool Int8ActF16Round = Environment.GetEnvironmentVariable("GGUF_INT8_ACT_F16") != "0";
    public static bool Int8ActGemm = Environment.GetEnvironmentVariable("GGUF_INT8_ACT_GEMM") != "0";
    private MemoryBuffer1D<uint, Stride1D.Dense>? _s8A, _s8As, _s8W, _s8Ws;
    private Action<Index1D, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int>? _unpackQ4KS8;
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int>? _unpackQ6KS8;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>,
        ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _s8Q4K, _s8Q6K, _s8Q4KM32, _s8Q6KM32;

    // Q4_K rows -> int8 nibbles [N][K] (two W16 a 32-value block) and per block (ws, wm) = (d * sc_j, dmin * m_j): w = ws * q - wm. A thread per (row, block):
    // i = n * (K / 32) + blk; sub-block j = blk % 8 of super-block blk / 8 takes the low (j even) or high nibbles of qs bytes 32 (j / 2) .. +31
    private static void UnpackQ4KS8Impl(Index1D i, ArrayView<W16> w16, ArrayView<W16> q8, ArrayView1D<float, Stride1D.Dense> sc, int K)
    {
        int ii = i, nb = K >> 5, n = ii / nb, blk = ii - n * nb, sb = blk >> 3, j = blk & 7;
        long so = (long)n * (K >> 8) * 9 + sb * 9;
        W16 h = w16.AsAligned16()[so];
        W16 qa = w16.AsAligned16()[so + 1 + 2 * (j >> 1)], qb = w16.AsAligned16()[so + 2 + 2 * (j >> 1)];
        int sh = (j & 1) * 4;
        const int m4 = 0x0F0F0F0F;
        W16 o0, o1;
        o0.a = (qa.a >> sh) & m4; o0.b = (qa.b >> sh) & m4; o0.c = (qa.c >> sh) & m4; o0.d = (qa.d >> sh) & m4;
        o1.a = (qb.a >> sh) & m4; o1.b = (qb.b >> sh) & m4; o1.c = (qb.c >> sh) & m4; o1.d = (qb.d >> sh) & m4;
        q8.AsAligned16()[2L * ii] = o0; q8.AsAligned16()[2L * ii + 1] = o1;
        int sm = ScaleMinRegs(h.b, h.c, h.d, j);
        sc[2L * ii] = HalfBits(h.a & 0xFFFF) * (sm & 0xFF);
        sc[2L * ii + 1] = HalfBits((h.a >> 16) & 0xFFFF) * (sm >> 8);
    }

    // Q6_K rows (210-byte super-blocks: ql[128], qh[64], int8 sc[16], fp16 d) -> int8 q - 32 [N][K] and per 32-value block (s0, s1) = d * sc of its two
    // 16-value halves: block (half nh, quarter q) of a super-block is values 128 nh + 32 q + l: the low (q < 2) or high nibble of ql[64 nh + 32 (q & 1) + l],
    // bits 2q.. of qh[32 nh + l], scales sc[8 nh + 2q] (l < 16) and sc[8 nh + 2q + 1] (llama.cpp dequantize_row_q6_K)
    private static void UnpackQ6KS8Impl(Index1D i, ArrayView1D<int, Stride1D.Dense> w, ArrayView<W16> q8, ArrayView1D<float, Stride1D.Dense> sc, int K)
    {
        int ii = i, nb = K >> 5, n = ii / nb, blk = ii - n * nb, sb = blk >> 3, nh = (blk >> 2) & 1, q = blk & 3;
        int so = n * (K >> 8) * 210 + sb * 210;
        int ls = 4 * (q >> 1), hs = 2 * q;
        int qlo = so + 64 * nh + 32 * (q & 1), qho = so + 128 + 32 * nh;
        W16 o0, o1;
        o0.a = Q6S8(ReadWordAt(w, qlo), ReadWordAt(w, qho), ls, hs); o0.b = Q6S8(ReadWordAt(w, qlo + 4), ReadWordAt(w, qho + 4), ls, hs);
        o0.c = Q6S8(ReadWordAt(w, qlo + 8), ReadWordAt(w, qho + 8), ls, hs); o0.d = Q6S8(ReadWordAt(w, qlo + 12), ReadWordAt(w, qho + 12), ls, hs);
        o1.a = Q6S8(ReadWordAt(w, qlo + 16), ReadWordAt(w, qho + 16), ls, hs); o1.b = Q6S8(ReadWordAt(w, qlo + 20), ReadWordAt(w, qho + 20), ls, hs);
        o1.c = Q6S8(ReadWordAt(w, qlo + 24), ReadWordAt(w, qho + 24), ls, hs); o1.d = Q6S8(ReadWordAt(w, qlo + 28), ReadWordAt(w, qho + 28), ls, hs);
        q8.AsAligned16()[2L * ii] = o0; q8.AsAligned16()[2L * ii + 1] = o1;
        float d = HalfBits(ReadU16(w, so + 208));
        int s2 = ReadU16(w, so + 192 + 8 * nh + 2 * q);
        sc[2L * ii] = d * (((s2 & 0xFF) ^ 0x80) - 0x80);
        sc[2L * ii + 1] = d * ((((s2 >> 8) & 0xFF) ^ 0x80) - 0x80);
    }
    // four 6-bit values (low nibbles of lo >> ls | 2 bits of hi >> hs, byte-wise: 0..63) minus 32 as four int8, byte-wise without borrows: (b | 0x80) - 32 stays
    // in 96..159, and ^ 0x80 maps it to (b - 32) & 0xFF
    private static int Q6S8(int lo, int hi, int ls, int hs)
    {
        int v = ((lo >> ls) & 0x0F0F0F0F) | (((hi >> hs) & 0x03030303) << 4);
        return ((v | unchecked((int)0x80808080)) - 0x20202020) ^ unchecked((int)0x80808080);
    }

    /// <summary>A/B switch for the Q6_K half of <see cref="Int8ActGemv"/> (env GGUF_INT8_ACT_Q6=0 keeps Q6_K on fp32 activations).</summary>
    public static bool Int8ActQ6 = Environment.GetEnvironmentVariable("GGUF_INT8_ACT_Q6") != "0";
    private MemoryBuffer1D<float, Stride1D.Dense>? _q8Ds;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _quantQ8Warp;
    private Action<KernelConfig, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvQ4KDp4aVec;
    /// <summary>
    /// OPT-IN (off by default): one-row Q4_K GEMVs on int8 activations, llama.cpp / Ollama's MMVQ scheme - the activation vector quantized to ggml's q8_1
    /// (32-value blocks, d = amax / 127, round to nearest) and dotted with dp4a (<c>GemvQ4_KDp4aVecImpl</c>). Faster, at Ollama's accuracy cost for the
    /// same technique (the activations carry ~7 bits a block). CUDA (dp4a, 32-lane warps). Env GGUF_INT8_ACT=1. TJ 2026-11-10: such techniques as opt-ins.
    /// MEASURED 2026-11-10 (RTX 4070, qwen3:1.7b Q4_K_M): Gemv_Q4K_Int8Act_MatchesGgmlQ8_1Scheme - the kernel computes the q8_1 scheme to 1e-8; the scheme
    /// costs mean 2-3e-4 (worst ~1e-3) of sum |w x| against fp32 activations. Q4_K GEMVs + quantize 2,251 -> 1,946 us a token; decode (quiet, interleaved x2)
    /// 234.2 / 237.1 -> 255.9 / 251.1 tok/s short, 221.8 / 221.9 -> 238.0 / 238.2 long (+7.5%); greedy text identical to fp32 for ~140 tokens, then a
    /// coherent alternative. The quantize is its own launch per GEMV (1.15 us, ~112 us a token): fusing it into the producers is the next step.
    /// </summary>
    public static bool Int8ActGemv = Environment.GetEnvironmentVariable("GGUF_INT8_ACT") == "1";

    /// <summary>Activations already quantized to q8_1 by their producer (<see cref="Q8_1WarpStore"/>): Qs one int8 a value, Ds (d, d * sum q) a 32-value block.</summary>
    public readonly struct Q8Act
    {
        public readonly ArrayView1D<byte, Stride1D.Dense> Qs;
        public readonly ArrayView1D<float, Stride1D.Dense> Ds;
        public Q8Act(ArrayView1D<byte, Stride1D.Dense> qs, ArrayView1D<float, Stride1D.Dense> ds) { Qs = qs; Ds = ds; }
    }

    /// <summary>
    /// Whether this accelerator takes an int8-activation route for M rows of K columns: the one-row GEMVs (<see cref="ForwardRows"/>, M = 1) or the int8
    /// tensor-core GEMM (<see cref="Forward(ArrayView1D{float, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{float, Stride1D.Dense}, int, int, int, GGMLType, Q8Act?)"/>,
    /// M &gt; 1, <see cref="Int8ActGemm"/>), for Q4_K / Q6_K weights: a producer writes <see cref="Q8Act"/> only when it is read. Fusion env A/B:
    /// GGUF_INT8_ACT_FUSE=0 keeps the consumers' own quantize launches.
    /// </summary>
    public bool Int8ActFor(int M, int K) => Int8ActGemv && Int8ActFuse && K % 256 == 0 && (M == 1
        ? !ForceGenericRows && Q4KVec && (Q4KVecShuffle ?? _accelerator.AcceleratorType == AcceleratorType.Cuda) && CanShuffle32 && CudaCaps.Dp4a(_accelerator)
        : M > 1 && Int8ActGemm && CudaCaps.TensorCores(_accelerator) && CudaCaps.Dp4a(_accelerator) && CanShuffle32);
    // the input as q8_1: the producer's (pre) when it wrote one, else quantized here into the scratch (one launch); true when pre was used
    private bool Q8Input(ArrayView1D<float, Stride1D.Dense> input, int K, Q8Act? pre, out ArrayView1D<byte, Stride1D.Dense> qs, out ArrayView1D<float, Stride1D.Dense> ds)
    {
        if (pre.HasValue && pre.Value.Qs.Length >= K && pre.Value.Ds.Length >= K / 16 && (((IContiguousArrayView)pre.Value.Qs.BaseView).IndexInBytes & 15) == 0)
        {
            qs = pre.Value.Qs; ds = pre.Value.Ds;
            return true;
        }
        if (_q8Qs == null || _q8Qs.Length < K) { if (_q8Qs != null) _scratchRetired.Add(_q8Qs); _q8Qs = _accelerator.Allocate1D<byte>(Math.Max(K, 256)); }
        if (_q8Ds == null || _q8Ds.Length < K / 16) { if (_q8Ds != null) _scratchRetired.Add(_q8Ds); _q8Ds = _accelerator.Allocate1D<float>(Math.Max(K / 16, 16)); }
        _quantQ8Warp ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(QuantizeQ8_1WarpImpl);
        _quantQ8Warp(K, input.SubView(0, K), _q8Qs.View, _q8Ds.View);
        qs = _q8Qs.View; ds = _q8Ds.View;
        return false;
    }

    /// <summary>A/B switch for the producers' fused q8_1 (on by default with <see cref="Int8ActGemv"/>; env GGUF_INT8_ACT_FUSE=0).</summary>
    public static bool Int8ActFuse = Environment.GetEnvironmentVariable("GGUF_INT8_ACT_FUSE") != "0";
    private MemoryBuffer1D<float, Stride1D.Dense>? _scratchF16Out;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, int>? _packA16Lo;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _addInto;
    /// <summary>
    /// M &gt; 1 of F16 weights on the tensor-core GEMM (CUDA sm_75+): the weights feed it in place (GGUF's F16 rows are the f16 [N][K] the kernel reads),
    /// the activations split as A = hi + lo * 2^-11, both f16, and the GEMM run on each (the two products added in f32): A to ~22 bits, so the activations
    /// are not rounded to f16 (that alone gives ~2e-4 of sum |x w|). MEASURED 2026-11-10 (RTX 4070, Gemm_F16_MmaSplit_MatchesFp32): error 0.7-1.3e-6 of
    /// sum |x w| (the fp32 tiled GEMM: 0.3-0.4e-6; the rest is the tensor cores' own f32 accumulation); qwen3:1.7b Q4_K_M prefill (its attn_v is F16)
    /// 8,054 / 7,989 -> 9,867 / 9,839 tok/s at 1,830 tokens (+23%), 810 / 808 -> 918 / 940 at 25 (+14%), greedy text identical. Default on (CUDA sm_75+
    /// only); env GGUF_GEMM_MMA_F16=0 is the A/B.
    /// </summary>
    public static bool EnableMmaF16 = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_F16") != "0";
    /// <summary>The fewest rows <see cref="EnableMmaF16"/> takes (env GGUF_GEMM_MMA_F16_MIN_ROWS): 9, every M past ForwardRows (RowsMax 8). MEASURED 2026-11-10:
    /// at 64 the 25-token prefill stayed on the tiled GEMM (810 tok/s); at 9 it took the split (918 / 940).</summary>
    public static int MmaF16MinRows = int.TryParse(Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_F16_MIN_ROWS"), out var f16r) ? f16r : 9;
    private MemoryBuffer1D<float, Stride1D.Dense>? _scratchOnes;
    private readonly List<IDisposable> _scratchRetired = new();
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>>? _packA16;
    private Action<Index1D, ArrayView<W16>, ArrayView<W16>, int, int>? _deqQ4K, _deqQ4KSm75;
    private Action<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>? _deqQ6K, _deqQ6KSm75;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, int>? _f16V4, _f16V5, _f16V6, _f16Sm75V2, _f16Sm75V5, _f16Sm75V5V6;

    // word i = f16(x[2i]) | f16(x[2i + 1]) << 16, round to nearest even (two cvt.rn.f16.f32: sm_75 and later, the same bits as cvt.rn.f16x2.f32)
    private static void PackA16Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView<uint> o)
    {
        CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint packed, x[2 * i], x[2 * i + 1]);
        o[i] = packed;
    }

    // the low half of PackA16Impl's split, SCALED: lo = f16((x - f32(f16(x))) * 2^11) for each value, packed as PackA16Impl packs. The residual is below
    // half an f16 ulp of x, so unscaled it is subnormal for |x| below ~0.1 (2^-24 steps: ~3 bits left at |x| = 1e-3); times 2^11 (exact) it keeps 11 bits,
    // so A = hi + lo * 2^-11 holds ~22 bits at every magnitude down to ~1e-8. AddIntoImpl scales the lo product back by 2^-11 (exact). The F16-weight
    // tensor-core GEMM runs both halves, so its activations are not rounded to f16.
    private static void PackA16LoImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView<uint> o, ArrayView1D<float, Stride1D.Dense> scale, int K)
    {
        float up = 1f / scale[i / (K >> 1)];      // a power of two (PackRows)
        CudaAsm.Emit("{ .reg .b16 h0, h1, l0, l1; .reg .f32 f0, f1; cvt.rn.f16.f32 h0, %1; cvt.rn.f16.f32 h1, %2; cvt.f32.f16 f0, h0; cvt.f32.f16 f1, h1; "
            + "sub.rn.f32 f0, %1, f0; sub.rn.f32 f1, %2, f1; mul.rn.f32 f0, f0, 0f45000000; mul.rn.f32 f1, f1, 0f45000000; "
            + "cvt.rn.f16.f32 l0, f0; cvt.rn.f16.f32 l1, f1; mov.b32 %0, {l0, l1}; }", out uint packed, x[2 * i] * up, x[2 * i + 1] * up);
        o[i] = packed;
    }
    // EnableMmaF16: out = (A_hi + A_lo) x W^T on the tensor-core GEMM, W the F16 rows in place, A split into two f16 halves (PackA16Impl / PackA16LoImpl),
    // the second product added in f32 (AddIntoImpl). The same kernel choice as the scratch route below.
    private void ForwardMmaF16Split(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, bool turing)
    {
        long aWords = (long)M * K / 2, wWords = (long)N * K / 2;
        var aHi = GrowScratch(ref _scratchA16, aWords);
        var aLo = GrowScratch(ref _scratchA16Lo, aWords);
        if (_scratchF16Out == null || _scratchF16Out.Length < (long)M * N)
        {
            // a replaced buffer may still be referenced by queued work: keep it owned until dispose, as GrowScratch does
            if (_scratchF16Out != null) _scratchRetired.Add(_scratchF16Out);
            _scratchF16Out = _accelerator.Allocate1D<float>((long)M * N);
        }
        _scratchOnes ??= _accelerator.Allocate1D(new[] { 1f, 1f });
        _packA16Lo ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, int>(PackA16LoImpl);
        _addInto ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(AddIntoImpl);
        var x = input.SubView(0, (long)M * K);
        var rowScale = PackRows(x, aHi.View.BaseView, M, K);
        // the opt-in int8 activations take Ollama's F16 matmul as it is: A rounded to f16, one GEMM (ggml casts src1 to f16 for an F16 weight on CUDA)
        bool hiOnly = Int8ActGemv && Int8ActF16Round;
        if (!hiOnly) _packA16Lo((int)aWords, x, aLo.View.BaseView, rowScale, K);
        var w = weightQuant.SubView(0, wWords * 4).Cast<byte, uint>().Cast<uint, Trellis2.U4>();
        var tmp = _scratchF16Out.View.SubView(0, (long)M * N);
        bool v5 = turing ? EnableMmaSm75V5 : EnableMmaV5;
        int f16Split = 1; bool f16M32 = false;
        void Gemm(MemoryBuffer1D<uint, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> o)
        {
            var a4 = a.View.SubView(0, aWords).Cast<uint, Trellis2.U4>();
            if (!turing && v5 && EnableMmaV6 && M <= F16M32Max)
            {
                // a short prompt: the 32-row A tile (V6M32), split over K too when its grid is small
                int tilesM = ((M + Trellis2.MmaGemm.BMS - 1) / Trellis2.MmaGemm.BMS) * ((N + Trellis2.MmaGemm.BN - 1) / Trellis2.MmaGemm.BN);
                int ksM = F16SplitK ? SplitCount(tilesM, (K + Trellis2.MmaGemm.BK - 1) / Trellis2.MmaGemm.BK, _accelerator.NumMultiprocessors) : 1;
                long mnM = (long)M * N;
                var dst = ksM > 1 ? GrowScratch(ref _f16Part, ksM * mnM).View.SubView(0, ksM * mnM).Cast<uint, float>() : o;
                (_f16V6M32 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV6M32SplitK))(
                    new KernelConfig(tilesM * ksM, Trellis2.MmaGemm.V5Threads), a4, w, _scratchOnes.View, dst, M, K, N, ksM);
                if (ksM > 1)
                    (_sumSlices ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, long>(SumSlicesImpl))(
                        (int)mnM, dst, o.SubView(0, mnM), ksM, mnM);
                f16Split = ksM; f16M32 = true;
                return;
            }
            if (turing && v5 && UseSm75V7(K))
            {
                (_f16Sm75V7 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV7))(
                    new KernelConfig(V7Tiles(M, N), Trellis2.MmaGemm.V7Threads), a4, w, _scratchOnes.View, o, M, K, N);
                return;
            }
            var gemm = turing && v5
                ? (EnableMmaSm75V6 ? _f16Sm75V5V6 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV6) : _f16Sm75V5 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV5))
                : turing
                ? _f16Sm75V2 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV2)
                : v5 && EnableMmaV6 ? _f16V6 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV6)
                : v5 ? _f16V5 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV5)
                : _f16V4 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV4);
            int tilesS = ((M + Trellis2.MmaGemm.BM - 1) / Trellis2.MmaGemm.BM) * ((N + Trellis2.MmaGemm.BN - 1) / Trellis2.MmaGemm.BN);
            int kSplit = !turing && v5 && EnableMmaV6 && F16SplitK ? SplitCount(tilesS, (K + Trellis2.MmaGemm.BK - 1) / Trellis2.MmaGemm.BK, _accelerator.NumMultiprocessors) : 1;
            if (kSplit > 1)
            {
                // a small grid (a short prompt): K split over kSplit slices so every SM works, the partials summed in slice order (deterministic)
                long mn = (long)M * N;
                var part = GrowScratch(ref _f16Part, kSplit * mn);
                (_f16V6SplitK ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV6SplitK))(
                    new KernelConfig(tilesS * kSplit, Trellis2.MmaGemm.V5Threads), a4, w, _scratchOnes.View, part.View.SubView(0, kSplit * mn).Cast<uint, float>(), M, K, N, kSplit);
                (_sumSlices ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, long>(SumSlicesImpl))(
                    (int)mn, part.View.SubView(0, kSplit * mn).Cast<uint, float>(), o.SubView(0, mn), kSplit, mn);
                f16Split = kSplit;
                return;
            }
            gemm(new KernelConfig(tilesS, v5 ? Trellis2.MmaGemm.V5Threads : Trellis2.MmaGemm.Threads), a4, w, _scratchOnes.View, o, M, K, N);
        }
        Gemm(aHi, output);
        if (!hiOnly)
        {
            Gemm(aLo, tmp);
            _addInto((int)((long)M * N), output.SubView(0, (long)M * N), tmp);
        }
        ScaleBack(output, rowScale, M, N);
        LastGemmKernel = (hiOnly ? "mma-f16" : "mma-f16-split") + (turing ? "-sm75" : "") + (v5 ? (!turing && EnableMmaV6 ? "-v6" : "-v5") : "") + (f16M32 ? "-m32" : "") + (f16Split > 1 ? "-splitk" : "");
    }

    // o[i] += t[i] * 2^-11 (the scaled lo product back to scale: exact)
    private static void AddIntoImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> o, ArrayView1D<float, Stride1D.Dense> t) => o[i] += t[i] * (1f / 2048f);

    private MemoryBuffer1D<uint, Stride1D.Dense> GrowScratch(ref MemoryBuffer1D<uint, Stride1D.Dense>? b, long words)
    {
        if (b == null || b.Length < words)
        {
            if (b != null) _scratchRetired.Add(b);   // a queued launch may still read it
            b = _accelerator.Allocate1D<uint>(words);
        }
        return b;
    }
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _fastQ4_K;
    private const int FgBm = 128, FgBn = 128, FgBk = 32, FgThreads = 256, FgPer = 8;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>>? _gemmMRQ4_K, _gemmMRQ6_K, _rbQ4_K, _rbQ6_K;

    // Params buffers cached per (M,K,N). Never disposed mid-session: a WebGPU dispatch
    // that referenced the buffer may still be pending in the command encoder, and
    // disposing before the flush makes the GPU read freed memory (see CLAUDE.md
    // "Never Dispose Buffers Before Flush"). A model uses a handful of distinct shapes.
    private readonly Dictionary<(int M, int K, int N), MemoryBuffer1D<int, Stride1D.Dense>> _paramsBufs = new();

    public FusedDequantMatMul(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Quantization types this kernel can dequantize in-register. The GGUF loader refuses a weight of any other quantized type: it never decodes one on the CPU.</summary>
    public static bool Supports(GGMLType type) =>
        type is GGMLType.Q4_0 or GGMLType.Q4_1 or GGMLType.Q5_0 or GGMLType.Q8_0 or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K or GGMLType.MXFP4 or GGMLType.IQ4_NL || IsIQ(type);

    /// <summary>
    /// Every type <see cref="Forward"/> / <see cref="ForwardRows"/> multiply by: <see cref="Supports"/>'s block types and F16 / BF16 (two bytes a value; Ollama's
    /// Q4_K_M / Q8_0 exports keep some tensors in F16: qwen3's attn_v, smollm2's token_embd). <see cref="Supports"/> stays the GGUF loader's routing (the session
    /// engine dequantizes what it does not list to F32 at load); a caller that keeps F16 / BF16 matrices as they are (GgufBatchDecoder) checks this.
    /// </summary>
    public static bool Accepts(GGMLType type) => Supports(type) || type is GGMLType.F16 or GGMLType.BF16 or GGMLType.Q8_0G;

    /// <summary>Elements per quantization block for a supported type.</summary>
    private static int BlockElements(GGMLType type) =>
        type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K or GGMLType.Q8_0G ? 256 : IsIQ(type) ? IQBlocks.BlockWeights(type) : type is GGMLType.F16 or GGMLType.BF16 ? 2 : 32;      // F16 / BF16: rows of whole words

    /// <summary>
    /// MatMul with a GGUF-quantized weight matrix.
    /// input [M, K] (float) × weight (raw GGUF blocks, [N rows][K contiguous]) → output [M, N].
    /// </summary>
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _f16V6Split;

    /// <summary>
    /// Sibling projections of ONE input as one GEMM (2026-11-05; MatMulGroup, see GraphAutograd.GroupSiblingMatMuls): 2 or 3 Q4_K / Q6_K weights
    /// [N_i, K] are dequantized into one f16 scratch [sum N_i, K], the input is packed once, and MmaGemm.KernelF16PackedV6Split writes each output's
    /// column range straight into its own tensor. Every output element accumulates the same MMAs in the same order as its own scratch GEMM:
    /// bit-identical to separate <see cref="Forward"/> calls. Returns false (nothing launched) where it does not apply (not sm_80+, M below the
    /// scratch threshold, a type other than Q4_K / Q6_K, alignment, the weights over <see cref="MmaScratchMaxWeightBytes"/>); the caller then
    /// runs the projections one by one. MEASURED (RTX 4070, llama3.1:8b, 1,600 rows): k and v alone (N = 1024) filled 104 blocks, ~1.1 waves, at 31
    /// TFLOPS; as part of q|k|v (N = 6144) they run at the big-shape rate, and q, k, v (gate, up) share one packed input.
    /// </summary>
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, int, int, int>? _f16V6SwiGLU;
    private Action<Index1D, ArrayView<W16>, ArrayView<W16>, int, int, int, int>? _deqQ4KRows;
    private Action<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int, int, int>? _deqQ6KRows, _deqQ6KRowsSm75;
    private Action<Index1D, ArrayView<W16>, ArrayView<W16>, int, int, int, int>? _deqQ4KRowsSm75;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, int, int, int>? _f16Sm75V5SwiGLU, _f16Sm75V5SwiGLUV6;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _f16Sm75V5Split, _f16Sm75V5SplitV6;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _scratchS16;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _f16Sm75V7;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _f16Sm75V7Split;
    private Action<KernelConfig, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, int, int, int>? _f16Sm75V7SwiGLU;

    /// <summary>
    /// M &gt; 1 of Q8_0 on the tensor cores (CUDA sm_75+): the rows dequantized once to f16 (<see cref="DequantQ8_0F16Impl"/>), then the same 16-bit GEMMs as
    /// the K-quants' scratch form. MEASURED 2026-11-05 before it (RTX 4070, qwen3:1.7b Q8_0, an 1,830-token prefill): 1,265 tok/s on the SIMT tiled GEMM against
    /// Ollama's 16,141. Weights rounded to f16 (d x q, round to nearest even), as the K-quants' path rounds d x sc x q. GGUF_GEMM_MMA_Q8=0: the SIMT GEMM.
    /// </summary>
    public static bool EnableMmaQ8 = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_Q8") != "0";
    /// <summary>More than one row of Q4_0 on the tensor cores (CUDA sm_75+), as Q4_K and Q6_K. Env GGUF_GEMM_MMA_Q4_0=0 is the A/B. MEASURED before it (RTX 4070, Gemma 4 E2B, a prompt of 256 tokens): 290 of 347 ms in these products.</summary>
    public static bool EnableMmaQ4_0 = Environment.GetEnvironmentVariable("GGUF_GEMM_MMA_Q4_0") != "0";
    private Action<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>? _deqQ40, _deqQ40Sm75;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _mmaQ40V2, _mmaQ40Sm75V2;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _mmaQ40V2SplitK, _mmaQ40V2M32;
    private Action<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>? _deqQ8;

    // two int8 (the bytes of u, a ushort of a Q8_0 block) times d, rounded to f16 (nearest even), packed low / high
    internal static uint Q8PairF16(int u, float d)
    {
        float lo = d * ((u << 24) >> 24), hi = d * ((u << 16) >> 24);
        CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint packed, lo, hi);
        return packed;
    }

    /// <summary>Q8_0 rows -> f16 words [N][K / 2]: a thread per block (34 bytes: fp16 d, 32 int8; read as 17 ushorts), four 16-byte stores. idx over N * K / 32.</summary>
    private static void DequantQ8_0F16Impl(Index1D idx, ArrayView<ushort> Wq, ArrayView<W16> O, int N, int K)
    {
        int nb = K >> 5, n = idx / nb, b = idx - n * nb;
        long bo = ((long)n * nb + b) * 17;
        float d = HalfBits(Wq[bo]);
        long o = ((long)n * (K >> 1) + ((long)b << 4)) >> 2;
        O.AsAligned16()[o] = new W16 { a = (int)Q8PairF16(Wq[bo + 1], d), b = (int)Q8PairF16(Wq[bo + 2], d), c = (int)Q8PairF16(Wq[bo + 3], d), d = (int)Q8PairF16(Wq[bo + 4], d) };
        O.AsAligned16()[o + 1] = new W16 { a = (int)Q8PairF16(Wq[bo + 5], d), b = (int)Q8PairF16(Wq[bo + 6], d), c = (int)Q8PairF16(Wq[bo + 7], d), d = (int)Q8PairF16(Wq[bo + 8], d) };
        O.AsAligned16()[o + 2] = new W16 { a = (int)Q8PairF16(Wq[bo + 9], d), b = (int)Q8PairF16(Wq[bo + 10], d), c = (int)Q8PairF16(Wq[bo + 11], d), d = (int)Q8PairF16(Wq[bo + 12], d) };
        O.AsAligned16()[o + 3] = new W16 { a = (int)Q8PairF16(Wq[bo + 13], d), b = (int)Q8PairF16(Wq[bo + 14], d), c = (int)Q8PairF16(Wq[bo + 15], d), d = (int)Q8PairF16(Wq[bo + 16], d) };
    }

    private void DequantRows(ArrayView1D<byte, Stride1D.Dense> w, GGMLType type, ArrayView<W16> dst, int N, int K, int dstBlock, int dstOff, bool turing = false)
    {
        int count = N * (K >> 5) * 2;
        if (turing)
        {
            if (type == GGMLType.Q4_K)
                (_deqQ4KRowsSm75 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<W16>, ArrayView<W16>, int, int, int, int>(MmaKQuantGemm.DequantQ4KF16Sm75Rows))(
                    count, w.BaseView.Cast<W16>(), dst, N, K, dstBlock, dstOff);
            else
                (_deqQ6KRowsSm75 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int, int, int>(MmaKQuantGemm.DequantQ6KF16Sm75Rows))(
                    count, w.BaseView.Cast<ushort>(), dst, N, K, dstBlock, dstOff);
            return;
        }
        if (type == GGMLType.Q4_K)
            (_deqQ4KRows ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<W16>, ArrayView<W16>, int, int, int, int>(MmaKQuantGemm.DequantQ4KF16Rows))(
                count, w.BaseView.Cast<W16>(), dst, N, K, dstBlock, dstOff);
        else
            (_deqQ6KRows ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int, int, int>(MmaKQuantGemm.DequantQ6KF16Rows))(
                count, w.BaseView.Cast<ushort>(), dst, N, K, dstBlock, dstOff);
    }

    /// <summary>
    /// A transformer FFN's forward as two GEMMs (2026-11-05; GateUpSwiGLUDown, see GraphAutograd.FuseSwiGLUDown): y = SwiGLU(x Wg, x Wu) Wd with
    /// gate and up dequantized row-interleaved in 8-row blocks into one f16 scratch, so the gate | up GEMM's epilogue
    /// (MmaGemm.KernelF16PackedV6SwiGLU) holds g and u of the same columns and writes silu(g) u straight to the down GEMM's packed f16 input:
    /// g, u and the SwiGLU output never reach memory. Same expression and rounding as the separate SwiGLU and A-pack passes, same MMAs:
    /// bit-identical. Returns false (nothing launched) where it does not apply (as <see cref="ForwardGroup"/>; Nff a multiple of 256).
    /// x [M, K]; gate / up rows [Nff, K]; down rows [Nout, Nff]; y [M, Nout].
    /// </summary>
    public bool ForwardGateUpSwiGLUDown(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> wGate, GGMLType tGate,
        ArrayView1D<byte, Stride1D.Dense> wUp, GGMLType tUp, ArrayView1D<byte, Stride1D.Dense> wDown, GGMLType tDown,
        ArrayView1D<float, Stride1D.Dense> output, int M, int K, int Nff, int Nout)
    {
        // sm_80+: the V6 kernels; Turing (or ForceSm75Mma): the Turing V5 kernels, which exist only behind EnableMmaSm75V5
        bool turing = !CudaCaps.TensorCores(_accelerator) || ForceSm75Mma;
        if (!EnableMmaGemm || !EnableMmaScratch || !CudaCaps.TuringTensorCores(_accelerator)) return false;
        if (turing ? !EnableMmaSm75V5 : (!EnableMmaV5 || !EnableMmaV6)) return false;
        if (M < (MmaScratchMinRows ?? 512) || K % 256 != 0 || Nff % 256 != 0 || Nout % 8 != 0) return false;
        if (((IContiguousArrayView)input.BaseView).IndexInBytes % 16 != 0) return false;
        foreach (var (w, t) in new[] { (wGate, tGate), (wUp, tUp), (wDown, tDown) })
        {
            long wb = ((IContiguousArrayView)w.BaseView).IndexInBytes;
            if (!((t == GGMLType.Q4_K && (wb & 15) == 0) || (t == GGMLType.Q6_K && (wb & 1) == 0))) return false;
        }
        if (2L * Nff * K * 2 > MmaScratchMaxWeightBytes || (long)Nout * Nff * 2 > MmaScratchMaxWeightBytes) return false;
        KernelTimings.Start(_accelerator);
        long aWords = (long)M * K / 2, guWords = (long)Nff * K, sWords = (long)M * Nff / 2, dWords = (long)Nout * Nff / 2;
        var a16 = GrowScratch(ref _scratchA16, aWords);
        var w16 = GrowScratch(ref _scratchW16, Math.Max(guWords, dWords));
        var s16 = GrowScratch(ref _scratchS16, sWords);
        _scratchOnes ??= _accelerator.Allocate1D(new[] { 1f, 1f });
        _packA16 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>>(PackA16Impl);
        _packA16((int)aWords, input.SubView(0, (long)M * K), a16.View.BaseView);
        KernelTimings.Mark(_accelerator, "ffn.packA");
        var wDst = w16.View.SubView(0, guWords).BaseView.Cast<W16>();
        DequantRows(wGate, tGate, wDst, Nff, K, 16, 0, turing);
        DequantRows(wUp, tUp, wDst, Nff, K, 16, 8, turing);
        KernelTimings.Mark(_accelerator, "ffn.dequantGateUp");
        var swi = turing
            ? (EnableMmaSm75V6 ? _f16Sm75V5SwiGLUV6 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV6SwiGLU) : _f16Sm75V5SwiGLU ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV5SwiGLU))
            : _f16V6SwiGLU ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV6SwiGLU);
        int tilesGu = ((M + Trellis2.MmaGemm.BM - 1) / Trellis2.MmaGemm.BM) * ((2 * Nff + Trellis2.MmaGemm.BN - 1) / Trellis2.MmaGemm.BN);
        if (turing && UseSm75V7(K))
            (_f16Sm75V7SwiGLU ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV7SwiGLU))(
                new KernelConfig(V7Tiles(M, 2 * Nff), Trellis2.MmaGemm.V7Threads), a16.View.SubView(0, aWords).Cast<uint, Trellis2.U4>(),
                w16.View.SubView(0, guWords).Cast<uint, Trellis2.U4>(), _scratchOnes.View, s16.View.SubView(0, sWords).BaseView, M, K, 2 * Nff);
        else
        swi(new KernelConfig(tilesGu, Trellis2.MmaGemm.V5Threads), a16.View.SubView(0, aWords).Cast<uint, Trellis2.U4>(),
            w16.View.SubView(0, guWords).Cast<uint, Trellis2.U4>(), _scratchOnes.View, s16.View.SubView(0, sWords).BaseView, M, K, 2 * Nff);
        KernelTimings.Mark(_accelerator, "ffn.gemmGateUpSwiGLU");
        // down: the same scratch (stream order: the gate | up GEMM has read it), rows as stored
        DequantRows(wDown, tDown, w16.View.SubView(0, dWords).BaseView.Cast<W16>(), Nout, Nff, 8, 0, turing);
        KernelTimings.Mark(_accelerator, "ffn.dequantDown");
        var downGemm = turing
            ? (EnableMmaSm75V6 ? _f16Sm75V5V6 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV6) : _f16Sm75V5 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV5))
            : _f16V6 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV6);
        int tilesD = ((M + Trellis2.MmaGemm.BM - 1) / Trellis2.MmaGemm.BM) * ((Nout + Trellis2.MmaGemm.BN - 1) / Trellis2.MmaGemm.BN);
        if (turing && UseSm75V7(Nff))
            (_f16Sm75V7 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV7))(
                new KernelConfig(V7Tiles(M, Nout), Trellis2.MmaGemm.V7Threads), s16.View.SubView(0, sWords).Cast<uint, Trellis2.U4>(), w16.View.SubView(0, dWords).Cast<uint, Trellis2.U4>(),
                _scratchOnes.View, output.SubView(0, (long)M * Nout), M, Nff, Nout);
        else
        downGemm(new KernelConfig(tilesD, Trellis2.MmaGemm.V5Threads), s16.View.SubView(0, sWords).Cast<uint, Trellis2.U4>(), w16.View.SubView(0, dWords).Cast<uint, Trellis2.U4>(),
            _scratchOnes.View, output.SubView(0, (long)M * Nout), M, Nff, Nout);
        KernelTimings.Mark(_accelerator, "ffn.gemmDown");
        LastGemmKernel = "mma-scratch-swiglu" + (turing ? "-sm75" : "");
        return true;
    }

    public bool ForwardGroup(ArrayView1D<float, Stride1D.Dense> input, IReadOnlyList<ArrayView1D<byte, Stride1D.Dense>> weights, IReadOnlyList<GGMLType> types,
        IReadOnlyList<int> ns, IReadOnlyList<ArrayView1D<float, Stride1D.Dense>> outputs, int M, int K)
    {
        int count = weights.Count;
        if (count < 2 || count > 3 || types.Count != count || ns.Count != count || outputs.Count != count) return false;
        // sm_80+: the V6 kernels; Turing (or ForceSm75Mma): the Turing V5 kernels, which exist only behind EnableMmaSm75V5
        bool turing = !CudaCaps.TensorCores(_accelerator) || ForceSm75Mma;
        if (!EnableMmaGemm || !EnableMmaScratch || !CudaCaps.TuringTensorCores(_accelerator)) return false;
        if (turing ? !EnableMmaSm75V5 : (!EnableMmaV5 || !EnableMmaV6)) return false;
        if (M < (MmaScratchMinRows ?? 512) || K % 256 != 0) return false;
        long inByte = ((IContiguousArrayView)input.BaseView).IndexInBytes;
        if ((inByte & 15) != 0) return false;
        long nTot = 0;
        for (int i = 0; i < count; i++)
        {
            if (ns[i] % 8 != 0) return false;
            long wByte = ((IContiguousArrayView)weights[i].BaseView).IndexInBytes;
            if (!((types[i] == GGMLType.Q4_K && (wByte & 15) == 0) || (types[i] == GGMLType.Q6_K && (wByte & 1) == 0))) return false;
            nTot += ns[i];
        }
        if (nTot * K * 2 > MmaScratchMaxWeightBytes) return false;
        KernelTimings.Start(_accelerator);
        long aWords = (long)M * K / 2, wWords = nTot * K / 2;
        var a16 = GrowScratch(ref _scratchA16, aWords);
        var w16 = GrowScratch(ref _scratchW16, wWords);
        _scratchOnes ??= _accelerator.Allocate1D(new[] { 1f, 1f });
        var rowScale = PackRows(input, a16.View.BaseView, M, K);
        KernelTimings.Mark(_accelerator, "group.packA");
        long rowOff = 0;
        for (int i = 0; i < count; i++)
        {
            // weight i fills rows [rowOff, rowOff + N_i) of the scratch (K % 256 == 0 keeps every block 16-byte aligned)
            var dst = w16.View.SubView(rowOff * K / 2, (long)ns[i] * K / 2).BaseView.Cast<W16>();
            int deqCount = ns[i] * (K >> 5) * 2;
            if (types[i] == GGMLType.Q4_K)
                (turing ? _deqQ4KSm75 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<W16>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ4KF16Sm75)
                        : _deqQ4K ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<W16>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ4KF16))(
                    deqCount, weights[i].BaseView.Cast<W16>(), dst, ns[i], K);
            else
                (turing ? _deqQ6KSm75 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ6KF16Sm75)
                        : _deqQ6K ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ6KF16))(
                    deqCount, weights[i].BaseView.Cast<ushort>(), dst, ns[i], K);
            rowOff += ns[i];
        }
        var split = turing
            ? (EnableMmaSm75V6 ? _f16Sm75V5SplitV6 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV6Split) : _f16Sm75V5Split ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV5Split))
            : _f16V6Split ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(Trellis2.MmaGemm.KernelF16PackedV6Split);
        KernelTimings.Mark(_accelerator, "group.dequant");
        int N = (int)nTot;
        int tiles = ((M + Trellis2.MmaGemm.BM - 1) / Trellis2.MmaGemm.BM) * ((N + Trellis2.MmaGemm.BN - 1) / Trellis2.MmaGemm.BN);
        var o2 = count == 3 ? outputs[2] : outputs[1];   // the third tensor is never written with two outputs (N0 + N1 = N)
        if (turing && UseSm75V7(K))
            (_f16Sm75V7Split ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(Trellis2.MmaGemm.KernelF16Sm75PackedV7Split))(
                new KernelConfig(V7Tiles(M, N), Trellis2.MmaGemm.V7Threads), a16.View.SubView(0, aWords).Cast<uint, Trellis2.U4>(), w16.View.SubView(0, wWords).Cast<uint, Trellis2.U4>(),
                _scratchOnes.View, outputs[0].SubView(0, (long)M * ns[0]), outputs[1].SubView(0, (long)M * ns[1]), o2, M, K, N, ns[0], count == 3 ? ns[1] : N - ns[0]);
        else
        split(new KernelConfig(tiles, Trellis2.MmaGemm.V5Threads), a16.View.SubView(0, aWords).Cast<uint, Trellis2.U4>(), w16.View.SubView(0, wWords).Cast<uint, Trellis2.U4>(),
            _scratchOnes.View, outputs[0].SubView(0, (long)M * ns[0]), outputs[1].SubView(0, (long)M * ns[1]), o2, M, K, N, ns[0], count == 3 ? ns[1] : N - ns[0]);
        for (int i = 0; i < count; i++) ScaleBack(outputs[i], rowScale, M, ns[i]);
        KernelTimings.Mark(_accelerator, "group.gemm");
        LastGemmKernel = "mma-scratch-group" + count + (turing ? "-sm75" : "");
        return true;
    }

    public void Forward(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<byte, Stride1D.Dense> weightQuant,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, GGMLType type) => Forward(input, weightQuant, output, M, K, N, type, null);

    private InterleavedRows? _interleaved;      // the processor's layout

    // Forward and ForwardRows only decide; each path is a method of its own, and should stay one. .NET's interpreter (a page without AOT) translates a method a second
    // time at its 1,001st call, in a time that grows much faster than the method: with every path inside, that was 1.4 s here and 0.5 s in ForwardRows, in the first
    // answer of a model (E2B in Chrome, 2026-12-31; measured with SpawnDev.AI's tools/browser-probes/translate_times.c).
    /// <summary>Forward with the input rows' q8_1 form when their producer wrote it (<see cref="Int8ActFor"/>): used only by the opt-in int8 GEMM, ignored elsewhere.</summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<byte, Stride1D.Dense> weightQuant,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, GGMLType type, Q8Act? pre, string? row = null)
    {
        if (Graph.CardMarks.List != null) { Graph.CardMarks.Product = ($"{type} {M} x {K} -> {N}", this); LastRowsKernel = ""; }
        InputSeen?.Invoke($"{type} {K} -> {N}", input.SubView(0, (long)M * K)); if (RoundsInputs(type)) { input = WithRoundedInput(input, (long)M * K, type); row = null; }
        if (InterleavedRows.InFile(type) is { } inFile) { (_interleaved ??= new InterleavedRows(_accelerator)).Forward(input, weightQuant, output, M, K, N, inFile); return; }
        if (!Accepts(type))
            throw new NotSupportedException(
                $"FusedDequantMatMul does not support GGML type {type}. The loader must " +
                "CPU-dequantize this tensor to F32 (gate on FusedDequantMatMul.Supports).");
        int blockElems = BlockElements(type);
        if (K % blockElems != 0)
            throw new ArgumentException(
                $"K={K} is not a multiple of the {type} block size {blockElems} — not a valid " +
                "GGUF quantized tensor row.");
        if (TryTokensAlike(input, weightQuant, output, M, K, N, type, row)) return;
        if (IsIQ(type) || RowsInParts(input, M, N, type)) { IqForward(input, weightQuant, output, M, K, N, type); return; }

        if (!_paramsBufs.TryGetValue((M, K, N), out var paramsBuf))
        {
            paramsBuf = _accelerator.Allocate1D(new[] { M, K, N });
            _paramsBufs[(M, K, N)] = paramsBuf;
        }

        // All backends read bytes from packed int words (see class doc). The upload
        // must be padded to a 4-byte multiple or the tail bytes vanish in the Cast.
        var intView = weightQuant.Cast<byte, int>();
        if (_accelerator.AcceleratorType == AcceleratorType.WebGL && K > WebGLSerialKMax)
        {
            ForwardChunkedWebGL(input, intView, output, M, K, N, type switch { GGMLType.F16 => 7, GGMLType.BF16 => 8, _ => TypeCode(type) });
            return;
        }

        if (TryWasm(input, intView, output, M, K, N, type switch { GGMLType.F16 => 7, GGMLType.BF16 => 8, _ => TypeCode(type) })) return;

        // F16 / BF16 (two bytes a value): one row to eight on ForwardRows' kernel, more on the tiled GEMM, WebGL on the per-element kernel; all through DecodeOf
        if (type is GGMLType.F16 or GGMLType.BF16) { ForwardHalves(input, weightQuant, intView, output, M, K, N, type, row); return; }

        // M==1 GEMV: coalesced group-per-column path (see field comment). Per-type; types without a
        // GEMV kernel yet fall through to the general M*N kernel below (correct, just not coalesced).
        //
        // The GEMV uses SharedMemory.Allocate + Group.Barrier (a tree reduction). Verified CORRECT on
        // CPU / CUDA / OpenCL / Wasm (oracle-green) AND now WebGPU too (4.12.1-local.2 fixed the WGSL
        // grid-stride emitter bug). But both browser-GPU backends are EXCLUDED for different reasons:
        //  - WebGL: NO workgroup shared memory / barriers (GLSL ES 3.0 Transform-Feedback vertex path) -
        //    a hard capability wall; the GLSL codegen would throw UnsupportedKernelFeatureException.
        //  - WebGPU: was excluded on a "~75x SLOWER" measurement from 2026-06-13 - which the
        //    2026-07-03 SwiftShader discovery VOIDED (the PMT browser had no hardware WebGPU then;
        //    that 530ms/dispatch was a CPU rasterizer choking on workgroup barriers, not Dawn).
        //    <see cref="EnableWebGPUGemv"/> re-routes WebGPU M==1 onto the cooperative GEMV for the
        //    hardware re-measurement (decode attribution: the per-element fallback is 72% of the
        //    decode GPU floor at ~33GB/s effective vs the GEMV's 292GB/s on CUDA).
        // WebGL falls through to the general per-element M*N kernel below (correct; the pre-GEMV path).
        bool gpuBrowser = _accelerator.AcceleratorType == AcceleratorType.WebGL
                       || (_accelerator.AcceleratorType == AcceleratorType.WebGPU && !EnableWebGPUGemv);
        // M == 1 of Q8_0 / Q4_K / Q6_K on ForwardRows' word-wise kernels: on a 4070 (tools/llm-bench/gemv_rows_bench.cs) 2.2x the Q8_0 GEMV below, 2.5x the Q4_K one,
        // 3x the Q6_K one. They barrier only in the final reduction (WebGPU-uniform), so WebGPU takes them too instead of the per-element kernel. The opt-in CUDA dp4a /
        // warp kernels keep precedence when enabled; GGUF_GEMV_ROWS_GENERIC=1 restores the per-type GEMVs.
        bool cudaOptIn = (EnableDp4aGemv && CudaCaps.Dp4a(_accelerator)) || (EnableWarpGemv && _accelerator.AcceleratorType == AcceleratorType.Cuda);
        if ((M == 1 || M <= RowsMax && FewRows) && !ForceGenericRows && !ForcePerElementGemv && !cudaOptIn && _accelerator.AcceleratorType != AcceleratorType.WebGL
            && (type is GGMLType.Q8_0 or GGMLType.Q8_0G or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K || type == GGMLType.Q4_0 && (TakesShaped(type, M, K, N) || TakesTokens(input, weightQuant, M, K, N, type))))
        {
            ForwardRows(input, weightQuant, output, M, K, N, type, null, row);
            return;
        }
        if (M == 1 && !gpuBrowser && !ForcePerElementGemv
            && (cudaOptIn && TryCudaGemv(input, intView, output, K, N, type, paramsBuf.View) || TryGemv(input, intView, output, K, N, type, paramsBuf.View))) return;

        // M > 1 (a prefill's rows) on the tiled GEMM for every block type, wherever the tuned CUDA / OpenCL Q4_K / Q6_K kernels below do not take it: WebGPU (all
        // types), Q8_0 / Q4_0 / Q4_1 / Q5_0 everywhere but WebGL (no shared memory). It replaced the per-element kernel (a thread per output walking K): MEASURED
        // 2026-11-01, a qwen3-4b Q4_K_M prefill of 600 tokens took 111 s on WebGPU on it (~43 GFLOPS), and SpawnDev.AI lost the WebGPU device on such prefills.
        // M > 1 of Q4_K / Q6_K on CUDA sm_75+: the tensor-core GEMMs (MmaKQuantGemm: weights dequantised to f16 in shared memory, f16 x f16 -> f32 mma.sync). MEASURED
        // 2026-11-02 before it (RTX 4070, llama3.1:8b, a 4,400-token prefill): the SIMT GEMMs ran gate-up at ~7.6 TFLOPS and down at ~4.8, 67% of the prefill.
        LastGemmKernel = "simt";
        if (CudaCaps.TuringTensorCores(_accelerator)      // both need it, and TryWholeRows inside the first: a page never has to translate them
            && (TryRows8Of8(input, weightQuant, output, M, K, N, type) || TryPacked16(input, weightQuant, output, M, K, N, type) || TryAct16(input, weightQuant, output, M, K, N, type))) return;
        // OPT-IN int8 activations, prefill: the int8 tensor-core GEMM (MmaS8Gemm) for Q4_K / Q6_K rows
        if (M > 1 && Int8ActGemv && Int8ActGemm && (type == GGMLType.Q4_K || type == GGMLType.Q6_K) && K % 256 == 0 && CudaCaps.TensorCores(_accelerator)
            && CudaCaps.Dp4a(_accelerator) && CanShuffle32 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & (type == GGMLType.Q4_K ? 15 : 3)) == 0)
            { Int8Gemm(input, weightQuant, output, M, K, N, type, pre); return; }
        if (TryWrittenOut(input, weightQuant, output, M, K, N, type)) return;
        if (M > 1 && EnableMmaGemm && K % 256 == 0 && (CudaCaps.TensorCores(_accelerator) || CudaCaps.TuringTensorCores(_accelerator)) && TryMma(input, weightQuant, output, M, K, N, type)) return;

        // 9 rows and some more (a short prompt, the rest of a long one) in groups of eight on ForwardRows' word-wise kernels, one after the other: see RowGroupsTo
        bool tiles = Tiles(K), wholeWords = _accelerator.AcceleratorType != AcceleratorType.WebGPU && type is GGMLType.Q4_K or GGMLType.Q6_K;
        if (M > RowsMax && M <= (RowGroupsTo ?? (!wholeWords ? 0 : tiles ? RowGroupsOn(_accelerator) : RB_TILE - 1)) && EnableMultiRowGemm && FewRows && !ForceTiledGemm && !ForceGenericRows
            && _accelerator.AcceleratorType != AcceleratorType.WebGL && (type is GGMLType.Q8_0 or GGMLType.Q8_0G or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K))
            { ForwardRowGroups(input, weightQuant, output, M, K, N, type); return; }

        // From 64 rows on, Q4_K and Q6_K have the kernels below. Fewer of them went to a kernel that decodes byte by byte, once for every eight rows, until 2026-12-25: twice as slow as this one or slower on a GeForce 940MX.
        bool tuned = M >= RB_TILE && EnableMultiRowGemm && !gpuBrowser && _accelerator.AcceleratorType != AcceleratorType.WebGPU && (type == GGMLType.Q4_K || type == GGMLType.Q6_K);
        if (InParts(type) && M > RowsMax) { IqForward(input, weightQuant, output, M, K, N, type); return; }
        if (TryPromptTiles(input, intView, output, M, K, N, type)) return;
        if (tuned && FewRows && !ForceTiledGemm && !ForceGenericRows && _accelerator.MaxGroupSize.X >= RB_BLOCK * RB_BLOCK && TryTilesAndRows(input, weightQuant, output, M, K, N, type)) return;
        if (M > 1 && tiles && (!tuned || ForceTiledGemm))
        {
            ForwardTiled(input, intView, output, M, K, N, TypeCode(type));
            return;
        }

        // Multi-row dequant GEMM for M>1 (prefill) — on by default (GGUF_GEMM_MR=0 turns it off). Same shared-mem
        // /barrier shape as the GEMV, so it's gated to non-browser-GPU backends (WebGL has no workgroup shared
        // memory; WebGPU's workgroup reduction is slow on Tint/Dawn — both keep the per-element kernel below).
        // Never on WebGPU, even with EnableWebGPUGemv: WebGPU prefill runs the tiled GEMM above, and nothing has measured these kernels against it there
        // (Plans/webgpu-q4k-gemv-uniform-barrier-2026-10-19.md, update 2026-11-24).
        if (M > 1 && EnableMultiRowGemm && !gpuBrowser && _accelerator.AcceleratorType != AcceleratorType.WebGPU && (type == GGMLType.Q4_K || type == GGMLType.Q6_K))
            { ForwardManyRows(input, intView, output, M, K, N, type, paramsBuf.View); return; }

        ForwardPerElement(input, intView, output, M, K, N, type, paramsBuf.View);
    }

    /// <summary>F16 / BF16 weights.</summary>
    private void ForwardHalves(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<int, Stride1D.Dense> intView, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, string? row)
    {
        int wcode = TypeCode(type);
        if (_accelerator.AcceleratorType != AcceleratorType.WebGL)
        {
            if (M <= RowsMax) { ForwardRows(input, weightQuant, output, M, K, N, type, null, row); return; }
            // CUDA sm_75+: F16 rows on the tensor cores with the activations split hi + lo (EnableMmaF16; fp32-path accuracy)
            bool tc80 = CudaCaps.TensorCores(_accelerator), tc75 = CudaCaps.TuringTensorCores(_accelerator);
            if (type == GGMLType.F16 && EnableMmaF16 && EnableMmaGemm && M >= MmaF16MinRows && K % 256 == 0 && (tc80 || tc75)
                && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 15) == 0)
            {
                ForwardMmaF16Split(input, weightQuant, output, M, K, N, !tc80 || ForceSm75Mma);
                return;
            }
            if (TryPromptTiles(input, intView, output, M, K, N, type)) return;
            if (Tiles(K)) { ForwardTiled(input, intView, output, M, K, N, wcode); return; }
        }
        _perElementOf ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(PerElementOfImpl);
        _perElementOf(M * N, input, intView, output, M, K, N, wcode);
        return;
    }

    /// <summary>The opt-in kernels for one row on CUDA (dp4a, warps). False: none of them is asked for.</summary>
    private bool TryCudaGemv(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> intView, ArrayView1D<float, Stride1D.Dense> output, int K, int N, GGMLType type, ArrayView1D<int, Stride1D.Dense> pars)
    {
        // dp4a int8-activation Q4_K GEMV: quantize the activation to int8 (block_q8_1) once, then dot in the
        // integer domain via dp4a (the llama.cpp MMVQ path). CUDA only (dp4a inline-PTX intrinsic).
        if (EnableDp4aGemv && type == GGMLType.Q4_K && CudaCaps.Dp4a(_accelerator))     // dp4a: sm_61 PTX (CudaCaps)
        {
            int nBlk = K / 32;
            if (!_actQs.TryGetValue(K, out var qsBuf)) { qsBuf = _accelerator.Allocate1D<int>(nBlk * 8); _actQs[K] = qsBuf; }
            if (!_actDs.TryGetValue(K, out var dsBuf)) { dsBuf = _accelerator.Allocate1D<float>(nBlk * 2); _actDs[K] = dsBuf; }
            _quantActKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(QuantizeActQ8_1Impl);
            _quantActKernel(nBlk, input, qsBuf.View, dsBuf.View, nBlk);
            _gemvDp4aQ4_K ??= _accelerator.LoadStreamKernel<ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvDp4aQ4_KImpl);
            _gemvDp4aQ4_K(new KernelConfig((N + Dp4aWarps - 1) / Dp4aWarps, Dp4aWarps * _accelerator.WarpSize), qsBuf.View, dsBuf.View, intView, output, pars);
            return true;
        }
        if (EnableDp4aGemv && type == GGMLType.Q6_K && CudaCaps.Dp4a(_accelerator))     // dp4a: sm_61 PTX (CudaCaps)
        {
            int nBlk = K / 32;
            if (!_actQs.TryGetValue(K, out var qsBuf)) { qsBuf = _accelerator.Allocate1D<int>(nBlk * 8); _actQs[K] = qsBuf; }
            if (!_actDs.TryGetValue(K, out var dsBuf)) { dsBuf = _accelerator.Allocate1D<float>(nBlk * 2); _actDs[K] = dsBuf; }
            _quantActKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(QuantizeActQ8_1Impl);
            _quantActKernel(nBlk, input, qsBuf.View, dsBuf.View, nBlk);
            _gemvDp4aQ6_K ??= _accelerator.LoadStreamKernel<ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvDp4aQ6_KImpl);
            _gemvDp4aQ6_K(new KernelConfig((N + Dp4aWarps - 1) / Dp4aWarps, Dp4aWarps * _accelerator.WarpSize), qsBuf.View, dsBuf.View, intView, output, pars);
            return true;
        }
        // Warp-cooperative Q4_K GEMV: one warp per output column, Warp.Shuffle scale-broadcast + reduction,
        // NO Group.Barrier / NO shared mem (the default kernel's per-super-block barriers cap its bandwidth).
        // CUDA only: warp==32 + Warp.Shuffle always available. ILGPU's OpenCL backend needs the
        // cl_khr_subgroup_shuffle / cl_intel_subgroups extension (absent on NVIDIA's OpenCL → "Invalid code
        // generation"), so OpenCL keeps the portable GEMV until that capability path lands (ILGPU/Geordi).
        if (EnableWarpGemv && type == GGMLType.Q4_K && _accelerator.AcceleratorType == AcceleratorType.Cuda)
        {
            var warpCfg = new KernelConfig(N, _accelerator.WarpSize);
            _gemvWarpQ4_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ4_KWarpImpl);
            _gemvWarpQ4_K(warpCfg, input, intView, output, pars);
            return true;
        }
        if (EnableWarpGemv && type == GGMLType.Q6_K && _accelerator.AcceleratorType == AcceleratorType.Cuda)
        {
            var warpCfg = new KernelConfig(N, _accelerator.WarpSize);
            _gemvWarpQ6_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ6_KWarpImpl);
            _gemvWarpQ6_K(warpCfg, input, intView, output, pars);
            return true;
        }
        return false;
    }

    /// <summary>One row, a kernel for each block type. False: the type has none.</summary>
    private bool TryGemv(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> intView, ArrayView1D<float, Stride1D.Dense> output, int K, int N, GGMLType type, ArrayView1D<int, Stride1D.Dense> pars)
    {
        var gemvConfig = new KernelConfig(N, GemvGroupSize);
        switch (type)
        {
            case GGMLType.Q4_K:
                _gemvQ4_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ4_KImpl);
                _gemvQ4_K(gemvConfig, input, intView, output, pars);
                return true;
            case GGMLType.Q6_K:
                _gemvQ6_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ6_KImpl);
                _gemvQ6_K(gemvConfig, input, intView, output, pars);
                return true;
            case GGMLType.Q8_0:
                _gemvQ8_0 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ8_0Impl);
                _gemvQ8_0(gemvConfig, input, intView, output, pars);
                return true;
            case GGMLType.Q4_0:
                _gemvQ4_0 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ4_0Impl);
                _gemvQ4_0(gemvConfig, input, intView, output, pars);
                return true;
            case GGMLType.Q4_1:
                _gemvQ4_1 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ4_1Impl);
                _gemvQ4_1(gemvConfig, input, intView, output, pars);
                return true;
            case GGMLType.Q5_0:
                _gemvQ5_0 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(GemvDequantQ5_0Impl);
                _gemvQ5_0(gemvConfig, input, intView, output, pars);
                return true;
            case GGMLType.MXFP4:
                _gemvMXFP4 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(GemvDequantMXFP4Impl);
                _gemvMXFP4(gemvConfig, input, intView, output, pars);
                return true;
        }
        return false;
    }

    /// <summary>Many rows of Q4_K / Q6_K with int8 activations on the tensor cores (opt-in).</summary>
    private void Int8Gemm(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, Q8Act? pre)
    {
        long aQ = (long)M * K, wQ = (long)N * K;
        // the rows as q8_1: the producer's (a fused norm / SwiGLU wrote them, pre), else quantized here (one launch)
        ArrayView1D<Trellis2.U4, Stride1D.Dense> aqU, asU;
        bool fused8 = pre.HasValue && pre.Value.Qs.Length >= aQ && pre.Value.Ds.Length >= aQ / 16 && (((IContiguousArrayView)pre.Value.Qs.BaseView).IndexInBytes & 15) == 0
            && (((IContiguousArrayView)pre.Value.Ds.BaseView).IndexInBytes & 15) == 0;
        if (fused8) { aqU = pre!.Value.Qs.SubView(0, aQ).Cast<byte, Trellis2.U4>(); asU = pre.Value.Ds.SubView(0, aQ / 16).Cast<float, Trellis2.U4>(); }
        else
        {
            var s8a = GrowScratch(ref _s8A, aQ / 4); var s8as = GrowScratch(ref _s8As, aQ / 16);
            _quantQ8Warp ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(QuantizeQ8_1WarpImpl);
            _quantQ8Warp((int)aQ, input.SubView(0, aQ), s8a.View.SubView(0, aQ / 4).Cast<uint, byte>(), s8as.View.SubView(0, aQ / 16).Cast<uint, float>());
            aqU = s8a.View.SubView(0, aQ / 4).Cast<uint, Trellis2.U4>(); asU = s8as.View.SubView(0, aQ / 16).Cast<uint, Trellis2.U4>();
        }
        bool m32 = M <= S8M32Max;
        int bmS = m32 ? MmaS8Gemm.BMS : MmaS8Gemm.BM;
        int tilesD = ((M + bmS - 1) / bmS) * ((N + MmaS8Gemm.BN - 1) / MmaS8Gemm.BN);
        if (type == GGMLType.Q4_K && S8Direct)
        {
            // straight from the raw Q4_K rows: no unpack pass, no N x K scratch
            var gd = m32 ? _s8Q4KDirectM32 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaS8Gemm.S8Q4KDirectM32)
                         : _s8Q4KDirect ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaS8Gemm.S8Q4KDirect);
            int kSplit = S8KSplit(tilesD, K);
            if (kSplit > 1)
            {
                // a small grid (a short prompt): K split over kSplit slices so every SM works, the partials summed in slice order (deterministic)
                long mn = (long)M * N;
                var part = GrowScratch(ref _s8Part, kSplit * mn);
                gd(new KernelConfig(tilesD * kSplit, MmaS8Gemm.Threads), aqU, asU, weightQuant.BaseView.Cast<W16>(), part.View.SubView(0, kSplit * mn).Cast<uint, float>(), M, K, N, kSplit);
                (_sumSlices ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, long>(SumSlicesImpl))(
                    (int)mn, part.View.SubView(0, kSplit * mn).Cast<uint, float>(), output.SubView(0, mn), kSplit, mn);
            }
            else
                gd(new KernelConfig(tilesD, MmaS8Gemm.Threads), aqU, asU, weightQuant.BaseView.Cast<W16>(), output, M, K, N, 1);
            LastGemmKernel = "mma-s8-q4k-direct" + (m32 ? "-m32" : "") + (kSplit > 1 ? "-splitk" : "") + (fused8 ? "-pre" : "");
            return;
        }
        var s8w = GrowScratch(ref _s8W, wQ / 4); var s8ws = GrowScratch(ref _s8Ws, wQ / 16);
        int nBlk = (int)(wQ >> 5);
        if (type == GGMLType.Q4_K)
            (_unpackQ4KS8 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int>(UnpackQ4KS8Impl))(
                nBlk, weightQuant.BaseView.Cast<W16>(), s8w.View.BaseView.Cast<W16>(), s8ws.View.SubView(0, wQ / 16).Cast<uint, float>(), K);
        else
            (_unpackQ6KS8 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int>(UnpackQ6KS8Impl))(
                nBlk, weightQuant.Cast<byte, int>(), s8w.View.BaseView.Cast<W16>(), s8ws.View.SubView(0, wQ / 16).Cast<uint, float>(), K);
        var g8 = type == GGMLType.Q4_K
            ? (m32 ? _s8Q4KM32 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>,
                ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaS8Gemm.S8Q4KM32)
                   : _s8Q4K ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>,
                ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaS8Gemm.S8Q4K))
            : (m32 ? _s8Q6KM32 ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>,
                ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaS8Gemm.S8Q6KM32)
                   : _s8Q6K ??= _accelerator.LoadStreamKernel<ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<Trellis2.U4, Stride1D.Dense>,
                ArrayView1D<Trellis2.U4, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaS8Gemm.S8Q6K));
        int tiles8 = tilesD;
        int kSplit8 = S8KSplit(tiles8, K);
        if (kSplit8 > 1)
        {
            // a small grid (a short prompt): split K, the partials summed in slice order (deterministic)
            long mn = (long)M * N;
            var part = GrowScratch(ref _s8Part, kSplit8 * mn);
            g8(new KernelConfig(tiles8 * kSplit8, MmaS8Gemm.Threads), aqU, asU, s8w.View.SubView(0, wQ / 4).Cast<uint, Trellis2.U4>(), s8ws.View.SubView(0, wQ / 16).Cast<uint, Trellis2.U4>(),
                part.View.SubView(0, kSplit8 * mn).Cast<uint, float>(), M, K, N, kSplit8);
            (_sumSlices ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, long>(SumSlicesImpl))(
                (int)mn, part.View.SubView(0, kSplit8 * mn).Cast<uint, float>(), output.SubView(0, mn), kSplit8, mn);
        }
        else
            g8(new KernelConfig(tiles8, MmaS8Gemm.Threads), aqU, asU,
                s8w.View.SubView(0, wQ / 4).Cast<uint, Trellis2.U4>(), s8ws.View.SubView(0, wQ / 16).Cast<uint, Trellis2.U4>(), output, M, K, N, 1);
        LastGemmKernel = (type == GGMLType.Q4_K ? "mma-s8-q4k" : "mma-s8-q6k") + (m32 ? "-m32" : "") + (kSplit8 > 1 ? "-splitk" : "") + (fused8 ? "-pre" : "");
        return;
    }

    /// <summary>The weights written out as f16 once, then the 16-bit GEMM (see EnableMmaScratch).</summary>
    private void MmaWrittenOut(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, bool turing)
    {
        // dequantize once to f16, round A to f16, then the 16-bit GEMM (see EnableMmaScratch)
        KernelTimings.Start(_accelerator);
        long wWords = (long)N * K / 2;
        var w16 = GrowScratch(ref _scratchW16, wWords);
        int deqCount = N * (K >> 5) * 2;
        if (type == GGMLType.Q8_0)
            (_deqQ8 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(DequantQ8_0F16Impl))(
                N * (K >> 5), weightQuant.BaseView.Cast<ushort>(), w16.View.BaseView.Cast<W16>(), N, K);
        else if (type == GGMLType.Q8_0G)
            (_deqQ8G ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(DequantQ8_0GF16Impl))(
                N * (K >> 5), weightQuant.BaseView.Cast<ushort>(), w16.View.BaseView.Cast<W16>(), N, K);
        else if (type == GGMLType.Q4_K)
            (turing ? _deqQ4KSm75 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<W16>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ4KF16Sm75)
                    : _deqQ4K ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<W16>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ4KF16))(
                deqCount, weightQuant.BaseView.Cast<W16>(), w16.View.BaseView.Cast<W16>(), N, K);
        else if (type == GGMLType.Q4_0)
            (turing ? _deqQ40Sm75 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ40F16Sm75)
                    : _deqQ40 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ40F16))(
                deqCount, weightQuant.BaseView.Cast<ushort>(), w16.View.BaseView.Cast<W16>(), N, K);
        else
            (turing ? _deqQ6KSm75 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ6KF16Sm75)
                    : _deqQ6K ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>(MmaKQuantGemm.DequantQ6KF16))(
                deqCount, weightQuant.BaseView.Cast<ushort>(), w16.View.BaseView.Cast<W16>(), N, K);
        KernelTimings.Mark(_accelerator, "fwd.dequant");
        string product = F16Product(input, w16, output, M, K, N, turing);
        KernelTimings.Mark(_accelerator, "fwd.gemm");
        LastGemmKernel = (type == GGMLType.Q4_K ? "mma-q4k" : type == GGMLType.Q4_0 ? "mma-q4_0" : type == GGMLType.Q8_0 ? "mma-q8_0" : type == GGMLType.Q8_0G ? "mma-q8_0g" : "mma-q6k") + (turing ? "-sm75" : "") + "-scratch" + product;
        return;
    }

    /// <summary>A short prompt: the 32-row A tile (V2M32), split over K too when its grid is small.</summary>
    private void MmaShortPrompt(ArrayView<Vec4LoadMatMul.F4> a4, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        int tilesM = ((M + MmaKQuantGemm.BMS - 1) / MmaKQuantGemm.BMS) * ((N + MmaKQuantGemm.BN - 1) / MmaKQuantGemm.BN);
        int ksM = KqSplitK ? SplitCount(tilesM, K / MmaKQuantGemm.BK, _accelerator.NumMultiprocessors) : 1;
        long mn = (long)M * N;
        var dst = ksM > 1 ? GrowScratch(ref _kqPart, ksM * mn).View.SubView(0, ksM * mn).Cast<uint, float>() : output;
        var cfgM = new KernelConfig(tilesM * ksM, MmaKQuantGemm.Threads);
        if (type == GGMLType.Q4_K)
            (_mmaQ4KV2M32 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaKQuantGemm.Q4KV2M32SplitK))(
                cfgM, a4, weightQuant.BaseView.Cast<W16>(), dst, M, K, N, ksM);
        else if (type == GGMLType.Q4_0)
            (_mmaQ40V2M32 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaKQuantGemm.Q40V2M32SplitK))(
                cfgM, a4, weightQuant.BaseView.Cast<ushort>(), dst, M, K, N, ksM);
        else
            (_mmaQ6KV2M32 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaKQuantGemm.Q6KV2M32SplitK))(
                cfgM, a4, weightQuant.BaseView.Cast<ushort>(), dst, M, K, N, ksM);
        if (ksM > 1)
            (_sumSlices ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, long>(SumSlicesImpl))(
                (int)mn, dst, output.SubView(0, mn), ksM, mn);
        LastGemmKernel = (type == GGMLType.Q4_K ? "mma-q4k" : type == GGMLType.Q4_0 ? "mma-q4_0" : "mma-q6k") + "-v2-m32" + (ksM > 1 ? "-splitk" : "");
        return;
    }

    /// <summary>A small grid: K split over slices, the partials summed in slice order.</summary>
    private void MmaSplitK(ArrayView<Vec4LoadMatMul.F4> a4, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, int tilesKq, int kSplitKq)
    {
        long mn = (long)M * N;
        var part = GrowScratch(ref _kqPart, kSplitKq * mn);
        var pv = part.View.SubView(0, kSplitKq * mn).Cast<uint, float>();
        var cfgS = new KernelConfig(tilesKq * kSplitKq, MmaKQuantGemm.Threads);
        if (type == GGMLType.Q4_K)
            (_mmaQ4KV2SplitK ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaKQuantGemm.Q4KV2SplitK))(
                cfgS, a4, weightQuant.BaseView.Cast<W16>(), pv, M, K, N, kSplitKq);
        else if (type == GGMLType.Q4_0)
            (_mmaQ40V2SplitK ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaKQuantGemm.Q40V2SplitK))(
                cfgS, a4, weightQuant.BaseView.Cast<ushort>(), pv, M, K, N, kSplitKq);
        else
            (_mmaQ6KV2SplitK ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(MmaKQuantGemm.Q6KV2SplitK))(
                cfgS, a4, weightQuant.BaseView.Cast<ushort>(), pv, M, K, N, kSplitKq);
        (_sumSlices ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, long>(SumSlicesImpl))(
            (int)mn, pv, output.SubView(0, mn), kSplitKq, mn);
        LastGemmKernel = (type == GGMLType.Q4_K ? "mma-q4k" : type == GGMLType.Q4_0 ? "mma-q4_0" : "mma-q6k") + "-v2-splitk";
        return;
    }

    /// <summary>One tile a group, the kernel by block type, card and version.</summary>
    private void MmaTiles(KernelConfig cfg, ArrayView<Vec4LoadMatMul.F4> a4, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, bool v3, bool turing)
    {
        if (type == GGMLType.Q4_0)
        {
            var kernel = turing ? _mmaQ40Sm75V2 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q40Sm75V2)
                                : _mmaQ40V2 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q40V2);
            kernel(cfg, a4, weightQuant.BaseView.Cast<ushort>(), output, M, K, N);
            LastGemmKernel = (turing ? "mma-q4_0-sm75" : "mma-q4_0") + "-v2";
        }
        else if (type == GGMLType.Q4_K)
        {
            var kernel = v3
                ? (turing ? _mmaQ4KSm75V3 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q4KSm75V3)
                          : _mmaQ4KV3 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q4KV3))
                : (turing, EnableMmaV2) switch
            {
                (true, false) => _mmaQ4KSm75 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q4KSm75),
                (false, false) => _mmaQ4K ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q4K),
                (true, true) => _mmaQ4KSm75V2 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q4KSm75V2),
                _ => _mmaQ4KV2 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q4KV2),
            };
            kernel(cfg, a4, weightQuant.BaseView.Cast<W16>(), output, M, K, N);
            LastGemmKernel = (turing ? "mma-q4k-sm75" : "mma-q4k") + (v3 ? "-v3" : EnableMmaV2 ? "-v2" : "");
        }
        else
        {
            var kernel = v3
                ? (turing ? _mmaQ6KSm75V3 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q6KSm75V3)
                          : _mmaQ6KV3 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q6KV3))
                : (turing, EnableMmaV2) switch
            {
                (true, false) => _mmaQ6KSm75 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q6KSm75),
                (false, false) => _mmaQ6K ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q6K),
                (true, true) => _mmaQ6KSm75V2 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q6KSm75V2),
                _ => _mmaQ6KV2 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmaKQuantGemm.Q6KV2),
            };
            kernel(cfg, a4, weightQuant.BaseView.Cast<ushort>(), output, M, K, N);
            LastGemmKernel = (turing ? "mma-q6k-sm75" : "mma-q6k") + (v3 ? "-v3" : EnableMmaV2 ? "-v2" : "");
        }
    }

    /// <summary>Many rows of a block type on the tensor cores of a CUDA card. False: not for this product.</summary>
    private bool TryMma(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        // sm_75 (Turing) on the same kernels built from m16n8k8 (the Sm75 variants); ForceSm75Mma runs those on a newer card (the tests)
        bool sm80 = CudaCaps.TensorCores(_accelerator), sm75 = CudaCaps.TuringTensorCores(_accelerator);
        long inByte = ((IContiguousArrayView)input.BaseView).IndexInBytes, wByte = ((IContiguousArrayView)weightQuant.BaseView).IndexInBytes;
        bool q8Scratch = type is GGMLType.Q8_0 or GGMLType.Q8_0G && EnableMmaScratch && EnableMmaQ8 && WrittenOut(type, M, K, N, !sm80 || ForceSm75Mma) && (long)N * K * 2 <= MmaScratchMaxWeightBytes && (wByte & 1) == 0;
        if (M > 1 && EnableMmaGemm && K % 256 == 0 && (sm80 || sm75) && (inByte & 15) == 0
            && ((type == GGMLType.Q4_K && (wByte & 15) == 0) || (type == GGMLType.Q6_K && (wByte & 1) == 0) || (type == GGMLType.Q4_0 && EnableMmaQ4_0 && (wByte & 1) == 0) || q8Scratch))
        {
            bool turing = !sm80 || ForceSm75Mma;
            if (q8Scratch || (EnableMmaScratch && WrittenOut(type, M, K, N, turing) && (long)N * K * 2 <= MmaScratchMaxWeightBytes))
                { MmaWrittenOut(input, weightQuant, output, M, K, N, type, turing); return true; }
            bool v3 = EnableMmaV3 && M >= MmaV3MinRows && type != GGMLType.Q4_0;      // Q4_0 has the V2 kernels only
            var cfg = new KernelConfig(((M + (v3 ? 256 : MmaKQuantGemm.BM) - 1) / (v3 ? 256 : MmaKQuantGemm.BM)) * ((N + MmaKQuantGemm.BN - 1) / MmaKQuantGemm.BN), MmaKQuantGemm.Threads);
            bool guard = v3 || !EnableMmaV2; ArrayView1D<float, Stride1D.Dense> rowScale = default;      // the V2 kernels look after rows past fp16's range themselves
            var a4 = (guard ? InRange(input, M, K, out rowScale) : input.SubView(0, (long)M * K)).BaseView.Cast<Vec4LoadMatMul.F4>();
            // a small grid (a short prompt: fewer 128 x 128 tiles than SMs) on sm_80+ V2: split K so every SM works (Q4KV2SplitK / Q6KV2SplitK), the partials
            // summed in slice order (deterministic); env GGUF_KQ_SPLITK=0 is the A/B
            if (!v3 && !turing && EnableMmaV2 && M <= KqM32Max)
                { MmaShortPrompt(a4, weightQuant, output, M, K, N, type); return true; }
            int tilesKq = ((M + MmaKQuantGemm.BM - 1) / MmaKQuantGemm.BM) * ((N + MmaKQuantGemm.BN - 1) / MmaKQuantGemm.BN);
            int kSplitKq = !v3 && !turing && EnableMmaV2 && KqSplitK ? SplitCount(tilesKq, K / MmaKQuantGemm.BK, _accelerator.NumMultiprocessors) : 1;
            if (kSplitKq > 1)
                { MmaSplitK(a4, weightQuant, output, M, K, N, type, tilesKq, kSplitKq); return true; }
            MmaTiles(cfg, a4, weightQuant, output, M, K, N, type, v3, turing);
            if (guard) ScaleBack(output, rowScale, M, N);
            return true;
        }
        return false;
    }

    /// <summary>Groups of eight rows, one after the other (see RowGroupsTo).</summary>
    private void ForwardRowGroups(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        for (int first = 0; first < M; first += RowsMax)
        {
            int rows = Math.Min(RowsMax, M - first);
            ForwardRows(input.SubView((long)first * K, (long)rows * K), weightQuant, output.SubView((long)first * N, (long)rows * N), rows, K, N, type);
        }
        LastGemmKernel = "row-groups";
    }

    /// <summary>Whole tiles on the blocked kernels and the few rows left over the way of a short prompt. False: all rows on the blocked kernels.</summary>
    private bool TryTilesAndRows(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        // Whole tiles, and a few rows more: a tile takes as long for one row as for all of its rows, so these go the way of a short prompt
        int tile = EnableFastGemm && type == GGMLType.Q4_K && _accelerator.AcceleratorType == AcceleratorType.Cuda && K % FgBk == 0 ? FgBm : RB_TILE, rest = M % tile, whole = M - rest;
        if (whole > 0 && rest > 0 && rest <= Math.Clamp(RowGroupsTo ?? RowGroupsOn(_accelerator), RowsMax, RestMost))
        {
            Forward(input.SubView(0, (long)whole * K), weightQuant, output.SubView(0, (long)whole * N), whole, K, N, type);
            Forward(input.SubView((long)whole * K, (long)rest * K), weightQuant, output.SubView((long)whole * N, (long)rest * N), rest, K, N, type);
            LastGemmKernel = "blocked-and-rows"; return true;
        }
        LastGemmKernel = "blocked";
        return false;
    }

    /// <summary>Many rows of Q4_K / Q6_K on the SIMT kernels: blocked from RB_TILE rows on, else multi-row.</summary>
    private void ForwardManyRows(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> intView, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, ArrayView1D<int, Stride1D.Dense> pars)
    {
        // M>=RB_TILE (large prefill): FLOP-efficient register-blocked tiled dequant GEMM. Smaller M: multi-row.
        // The register-blocked kernel launches RB_BLOCK*RB_BLOCK (256) threads per group; the ILGPU CPU
        // accelerator caps a group dimension at 64 (same reason GemvGroupSize=64), so on any backend whose
        // max group-X is below 256 (CPU) we fall through to the multi-row kernel (group 64) — which handles
        // any M correctly, just less FLOP-efficiently. CUDA/OpenCL/Wasm allow >=256 and take the fast path.
        if (M >= RB_TILE && EnableFastGemm && type == GGMLType.Q4_K && _accelerator.AcceleratorType == AcceleratorType.Cuda && K % FgBk == 0)
        {
            _fastQ4_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(FastGemmQ4_KImpl);
            _fastQ4_K(new KernelConfig(((M + FgBm - 1) / FgBm) * ((N + FgBn - 1) / FgBn), FgThreads), input, intView, output, pars);
            return;
        }
        if (M >= RB_TILE && _accelerator.MaxGroupSize.X >= RB_BLOCK * RB_BLOCK)
        {
            var rbConfig = new KernelConfig(
                ((M + RB_TILE - 1) / RB_TILE) * ((N + RB_TILE - 1) / RB_TILE), RB_BLOCK * RB_BLOCK);
            if (type == GGMLType.Q4_K)
            {
                _rbQ4_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(RegBlockedDequantQ4_KImpl);
                _rbQ4_K(rbConfig, input, intView, output, pars);
            }
            else
            {
                _rbQ6_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>(RegBlockedDequantQ6_KImpl);
                _rbQ6_K(rbConfig, input, intView, output, pars);
            }
            return;
        }

        var mrConfig = new KernelConfig(N * ((M + GemmMTile - 1) / GemmMTile), GemvGroupSize);
        if (type == GGMLType.Q4_K)
        {
            _gemmMRQ4_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>>(GemmDequantQ4_K_MultiRowImpl);
            _gemmMRQ4_K(mrConfig, input, intView, output, pars);
        }
        else
        {
            _gemmMRQ6_K ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<int, Stride1D.Dense>>(GemmDequantQ6_K_MultiRowImpl);
            _gemmMRQ6_K(mrConfig, input, intView, output, pars);
        }
        return;
    }

    /// <summary>A thread for each output, any block type.</summary>
    private void ForwardPerElement(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> intView, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, ArrayView1D<int, Stride1D.Dense> pars)
    {
        switch (type)
        {
            case GGMLType.Q8_0G:
            case GGMLType.IQ4_NL:
            case GGMLType.Q5_K:
                _perElementOf ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(PerElementOfImpl);
                _perElementOf(M * N, input, intView, output, M, K, N, TypeCode(type));
                return;
            case GGMLType.Q4_0:
                _kernelQ4_0 ??= LoadKernel(FusedDequantQ4_0Impl);
                _kernelQ4_0(M * N, input, intView, output, pars);
                break;
            case GGMLType.Q4_1:
                _kernelQ4_1 ??= LoadKernel(FusedDequantQ4_1Impl);
                _kernelQ4_1(M * N, input, intView, output, pars);
                break;
            case GGMLType.Q5_0:
                _kernelQ5_0 ??= LoadKernel(FusedDequantQ5_0Impl);
                _kernelQ5_0(M * N, input, intView, output, pars);
                break;
            case GGMLType.Q8_0:
                _kernelQ8_0 ??= LoadKernel(FusedDequantQ8_0Impl);
                _kernelQ8_0(M * N, input, intView, output, pars);
                break;
            case GGMLType.Q4_K:
                _kernelQ4_K ??= LoadKernel(FusedDequantQ4_KImpl);
                _kernelQ4_K(M * N, input, intView, output, pars);
                break;
            case GGMLType.Q6_K:
                _kernelQ6_K ??= LoadKernel(FusedDequantQ6_KImpl);
                _kernelQ6_K(M * N, input, intView, output, pars);
                break;
            case GGMLType.MXFP4:
                _kernelMXFP4 ??= LoadKernel(FusedDequantMXFP4Impl);
                _kernelMXFP4(M * N, input, intView, output, pars);
                break;
        }
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>> LoadKernel(
        Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>> impl) =>
        _accelerator.LoadAutoGroupedStreamKernel(impl);

    // ─────────────────────────────────────────────────────────────────────────
    //  Q4_0: 18 bytes per 32 values — [d:fp16][16 × packed nibbles]
    //  Element j (0..15) = low nibble of byte j; element j+16 = HIGH nibble of
    //  byte j (ggml split order, NOT interleaved). value = (nibble - 8) * d.
    // ─────────────────────────────────────────────────────────────────────────
    private static void FusedDequantQ4_0Impl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int m = idx / N;
        int n = idx % N;
        if (m >= M) return;

        int blocksPerRow = K / 32;
        int bytesPerRow = blocksPerRow * 18;
        int inBase = m * K;

        float sum = 0f;
        for (int block = 0; block < blocksPerRow; block++)
        {
            int bOff = n * bytesPerRow + block * 18;
            float d = HalfToFloat(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
            int kBase = block * 32;

            for (int j = 0; j < 16; j++)
            {
                int packed = ReadByte(w, bOff + 2 + j);
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j], (((packed & 0xF) - 8) * d), sum);
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j + 16], (((packed >> 4) - 8) * d), sum);
            }
        }
        output[idx] = sum;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Q4_1: 20 bytes per 32 values: [d:fp16][m:fp16][16 x packed nibbles]. Same nibble order as Q4_0
    //  (element j = low nibble of byte j, j+16 = HIGH nibble of byte j); value = nibble * d + m.
    //  llama.cpp's Q4_0 files keep a few tensors (ffn_down of some layers, attn_v) in Q4_1.
    // ─────────────────────────────────────────────────────────────────────────
    private static void FusedDequantQ4_1Impl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int m = idx / N;
        int n = idx % N;
        if (m >= M) return;

        int blocksPerRow = K / 32;
        int bytesPerRow = blocksPerRow * 20;
        int inBase = m * K;

        float sum = 0f;
        for (int block = 0; block < blocksPerRow; block++)
        {
            int bOff = n * bytesPerRow + block * 20;
            float d = HalfToFloat(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
            float mn = HalfToFloat(ReadByte(w, bOff + 2) | (ReadByte(w, bOff + 3) << 8));
            int kBase = block * 32;

            for (int j = 0; j < 16; j++)
            {
                int packed = ReadByte(w, bOff + 4 + j);
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j], ((packed & 0xF) * d + mn), sum);
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j + 16], ((packed >> 4) * d + mn), sum);
            }
        }
        output[idx] = sum;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Q5_0: 22 bytes per 32 values — [d:fp16][qh:uint32 LE][16 × packed nibbles].
    //  Like Q4_0 (element j = low nibble of byte j, j+16 = HIGH nibble of byte j;
    //  ggml split order), but each value gets a 5th (high) bit from the qh bitmask:
    //  the bit for element `within` (0..31) is bit `within` of qh, placed at bit 4.
    //  value = ((nibble | (qhBit << 4)) - 16) * d  (ggml dequantize_row_q5_0).
    // ─────────────────────────────────────────────────────────────────────────
    private static void FusedDequantQ5_0Impl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int m = idx / N;
        int n = idx % N;
        if (m >= M) return;

        int blocksPerRow = K / 32;
        int bytesPerRow = blocksPerRow * 22;
        int inBase = m * K;

        float sum = 0f;
        for (int block = 0; block < blocksPerRow; block++)
        {
            int bOff = n * bytesPerRow + block * 22;
            float d = HalfToFloat(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
            // qh: 4 little-endian bytes at bOff+2 → one 32-bit mask of per-element high bits.
            int qh = ReadByte(w, bOff + 2) | (ReadByte(w, bOff + 3) << 8)
                   | (ReadByte(w, bOff + 4) << 16) | (ReadByte(w, bOff + 5) << 24);
            int kBase = block * 32;

            for (int j = 0; j < 16; j++)
            {
                int packed = ReadByte(w, bOff + 6 + j);
                int xhLo = ((qh >> j) & 1) << 4;          // high bit for element j
                int xhHi = ((qh >> (j + 16)) & 1) << 4;   // high bit for element j+16
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j], ((((packed & 0xF) | xhLo) - 16) * d), sum);
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j + 16], ((((packed >> 4) | xhHi) - 16) * d), sum);
            }
        }
        output[idx] = sum;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  MXFP4 (ggml GGML_TYPE_MXFP4 = 39, used by gpt-oss): 17 bytes per 32 values —
    //  [e:E8M0 (1 byte)][16 × packed FP4 nibbles]. Element j (0..15) = LOW nibble of
    //  byte j; element j+16 = HIGH nibble of byte j (ggml split order, like Q4_0).
    //  value = E2M1[nibble] · 2^(e-127) — the canonical MX form (OCP E2M1 element ×
    //  E8M0 shared scale). This is ggml dequantize_row_mxfp4 with its doubled
    //  kvalues_mxfp4 table folded into the canonical scale: ggml uses {0,1,2,3,4,6,8,
    //  12,...} (= 2× E2M1) paired with the HALVED scale 2^(e-128); 2×E2M1·2^(e-128) ≡
    //  E2M1·2^(e-127). We compose the VERIFIED library E2M1 decode
    //  Float4E2M1Extensions.RawBitsToFloat (bit-exact ml_dtypes.float4_e2m1fn, all 6
    //  backends, pure bit-math = no struct ctor) instead of a hand-rolled table —
    //  single source of truth (Rule 2). Scale = the verified library E8M0 decode
    //  Float8E8M0Extensions.RawBitsToFloat (2^(e-127), e==0xFF→NaN; bit-exact
    //  ml_dtypes.float8_e8m0fnu, all 6 backends, pure bit-math = no struct ctor).
    // ─────────────────────────────────────────────────────────────────────────
    private static void FusedDequantMXFP4Impl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int m = idx / N;
        int n = idx % N;
        if (m >= M) return;

        int blocksPerRow = K / 32;
        int bytesPerRow = blocksPerRow * 17;
        int inBase = m * K;

        float sum = 0f;
        for (int block = 0; block < blocksPerRow; block++)
        {
            int bOff = n * bytesPerRow + block * 17;
            float d = Float8E8M0Extensions.RawBitsToFloat(ReadByte(w, bOff));
            int kBase = block * 32;

            for (int j = 0; j < 16; j++)
            {
                int packed = ReadByte(w, bOff + 1 + j);
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j], (Float4E2M1Extensions.RawBitsToFloat(packed & 0xF) * d), sum);
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j + 16], (Float4E2M1Extensions.RawBitsToFloat(packed >> 4) * d), sum);
            }
        }
        output[idx] = sum;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Q8_0: 34 bytes per 32 values — [d:fp16][32 × int8]. value = q * d.
    // ─────────────────────────────────────────────────────────────────────────
    private static void FusedDequantQ8_0Impl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int m = idx / N;
        int n = idx % N;
        if (m >= M) return;

        int blocksPerRow = K / 32;
        int bytesPerRow = blocksPerRow * 34;
        int inBase = m * K;

        float sum = 0f;
        for (int block = 0; block < blocksPerRow; block++)
        {
            int bOff = n * bytesPerRow + block * 34;
            float d = HalfToFloat(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
            int kBase = block * 32;

            for (int j = 0; j < 32; j++)
            {
                int q = SignExtend8(ReadByte(w, bOff + 2 + j));
                sum = float.MultiplyAddEstimate(input[inBase + kBase + j], (q * d), sum);
            }
        }
        output[idx] = sum;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Q4_K: 144 bytes per 256 values — [d:fp16][dmin:fp16][scales:12B][qs:128B]
    //  Four 64-element chunks; chunk t reads 32 bytes: LOW nibbles are elements
    //  64t..64t+31 (6-bit scale/min pair 2t), HIGH nibbles are elements
    //  64t+32..64t+63 (pair 2t+1). value = d·sc·nibble − dmin·m.
    //
    //  SHAPE WARNING: this kernel must stay ONE FLAT DYNAMIC k-loop with per-element
    //  decode (the same shape as GatherQ4_KImpl, which is proven small + green on
    //  WebGL). Chunk-structured forms - constant 4×32 nested loops, with the scale
    //  decode hoisted per chunk - explode the WebGL GLSL emitter: nested per-access
    //  bounds-check branches × unrolled iterations × sequential-loops-in-loop block
    //  re-emission produced 31.5MB (if/else scales), 253MB (ternary scales), 12MB
    //  (straight-line scales), 5.6MB (dynamic lane bounds) of GLSL vs ~50KB for this
    //  form - all measured offline via ShaderCompiler.Generate, 2026-06-11. The
    //  per-element re-decode costs ALU, not bandwidth; revisit only after the ILGPU
    //  WebGL emitter fix (filed to the ILGPU lane) and only with the probe re-run.
    // ─────────────────────────────────────────────────────────────────────────
    private static void FusedDequantQ4_KImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int m = idx / N;
        int n = idx % N;
        if (m >= M) return;

        int bytesPerRow = K / 256 * 144;
        int rowBase = n * bytesPerRow;
        int inBase = m * K;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[inBase + k], DecodeQ4KElement(w, rowBase, k), sum);
        output[idx] = sum;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Q4_K GEMV (M==1): one thread GROUP per output column n. Thread tid accumulates
    //  input[k]·W[n,k] over k = tid, tid+G, tid+2G, … (consecutive lanes → consecutive k →
    //  coalesced weight bytes), then a shared-memory tree reduction sums the partials → output[n].
    //  Reuses DecodeQ4KElement (same layout inverse as the M>1 kernel), so GPU==CPU oracle holds.
    //  M is 1 by construction (GEMV dispatch), so input base is 0.
    // ─────────────────────────────────────────────────────────────────────────
    private static void GemvDequantQ4_KImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;       // one group per output column
        int tid = Group.IdxX;    // 0..GemvGroupSize-1

        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        // Per-block sub-block-scale cache: a Q4_K block has 8 sub-blocks (j=0..7), each with a 6-bit (sc,mn)
        // shared by 32 elements. Extracting them per element (get_scale_min_k4 = ~15 ALU) was the GEMV's
        // bottleneck (MEASURED: Q4_K GEMV 33 GB/s vs trivial-dequant Q8_0 86 GB/s on a 4070 — ALU-bound, not
        // bandwidth). Decode the 8 folded {d·sc, dmin·mn} ONCE per block into shared, then the per-element work
        // is a nibble fetch + 1 mul + 1 sub (DecodeQ4KNibble). Bit-identical to DecodeQ4KScaled.
        var shDsc = SharedMemory.Allocate<float>(8);
        var shDmm = SharedMemory.Allocate<float>(8);
        float partial = 0f;
        if (n < N)
        {
            int bytesPerRow = K / 256 * 144;
            int rowBase = n * bytesPerRow;
            int numBlocks = K / 256;
            int perThread = 256 / GemvGroupSize;
            for (int blk = 0; blk < numBlocks; blk++)
            {
                int sbOff = rowBase + blk * 144;
                // 8 threads decode the block's 8 sub-block scales once (d/dmin block-constant, folded into d·sc/dmin·mn).
                if (tid < 8)
                {
                    float d = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
                    float dmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
                    int j = tid, scOff = sbOff + 4;
                    int lowBit = ((j - 4) >> 31) & 1, hiBit = 1 - lowBit;
                    int bj = ReadByte(w, scOff + j), bj4 = ReadByte(w, scOff + j + 4), bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
                    float sc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
                    float mn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
                    shDsc[j] = d * sc; shDmm[j] = dmin * mn;
                }
                Group.Barrier();
                int kBase = blk * 256;
                for (int sub = 0; sub < perThread; sub++)
                {
                    int r = tid + sub * GemvGroupSize;
                    int j = 2 * (r >> 6) + ((r >> 5) & 1);
                    partial = float.MultiplyAddEstimate(input[kBase + r], DecodeQ4KNibble(w, sbOff, r, shDsc[j], shDmm[j]), partial);
                }
                Group.Barrier(); // before the next block overwrites shDsc/shDmm
            }
        }
        sh[tid] = partial;
        Group.Barrier();

        // Tree reduction over the group (GemvGroupSize is a power of two).
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        if (tid == 0 && n < N) output[n] = sh[0];
    }

    // Warp-cooperative VECTORIZED Q4_K GEMV (M==1 decode hot path): one 32-lane WARP per output column. The
    // default GemvDequantQ4_KImpl reads each 4-bit weight via ReadByte — loading a full 32-bit word to use ONE
    // nibble = 8× redundant loads (MEASURED the bottleneck: warp-shuffle reduction alone barely moved it, ~10%
    // of card bandwidth). Here each lane loads its 32-bit word of nibbles EXACTLY ONCE and decodes all 8 nibbles
    // in it (4 bytes × 2 nibbles = 8 elements). A super-block's 128 nibble-bytes = 32 words = one word per lane.
    // The 8 sub-block folded {d·sc, dmin·mn} are decoded by lanes<8 and shared via Warp.Shuffle; the final
    // reduction is Warp.ShuffleDown — ZERO Group.Barrier, ZERO shared memory. Same dequant math as DecodeQ4KNibble
    // (dsc·nibble − dmm); accumulation order differs (per-lane), so results match the per-element kernel to GEMV
    // float-reduction precision (the existing GEMV already differs from a serial sum at that level; argmax-identical,
    // oracle-verified to 2e-3). Requires warp size == 32 (gated at dispatch); CPU/Wasm/other keep the portable kernel.
    private static void GemvDequantQ4_KWarpImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;          // one warp per output column
        int lane = Group.IdxX;      // 0..31
        float partial = 0f;
        if (n < N)
        {
            int bytesPerRow = K / 256 * 144;
            int rowBase = n * bytesPerRow;
            int numBlocks = K / 256;
            // Lane→data map (32 nibble-words/super-block, 1 per lane): the nibble region is 4 sub-block-pairs of
            // 32 bytes; lane's 4 bytes lie within ONE pair t = lane>>3 at l = 4·(lane&7)+bi (bi=0..3). t selects
            // sub-blocks 2t (nibble hi=0) and 2t+1 (nibble hi=1) — both shared in via Warp.Shuffle.
            int t = lane >> 3;            // 0..3  → sub-block pair {2t, 2t+1}
            int lBase = 4 * (lane & 7);   // 0,4,...,28  → first of this lane's 4 nibble columns
            for (int blk = 0; blk < numBlocks; blk++)
            {
                int sbOff = rowBase + blk * 144;
                // Lanes<8 decode their sub-block's folded {d·sc, dmin·mn} (mirrors the default kernel's shDsc/shDmm).
                float myDsc = 0f, myDmm = 0f;
                if (lane < 8)
                {
                    float d = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
                    float dmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
                    int j = lane, scOff = sbOff + 4;
                    int lowBit = ((j - 4) >> 31) & 1, hiBit = 1 - lowBit;
                    int bj = ReadByte(w, scOff + j), bj4 = ReadByte(w, scOff + j + 4), bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
                    float sc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
                    float mn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
                    myDsc = d * sc; myDmm = dmin * mn;
                }
                float dsc0 = Warp.Shuffle(myDsc, 2 * t), dmm0 = Warp.Shuffle(myDmm, 2 * t);
                float dsc1 = Warp.Shuffle(myDsc, 2 * t + 1), dmm1 = Warp.Shuffle(myDmm, 2 * t + 1);

                // Load this lane's 4 nibble-bytes as ONE 32-bit word (sbOff+16 is 4-aligned; +32t+lBase too).
                int word = w[(sbOff + 16 + 32 * t + lBase) >> 2];
                int kHi0 = blk * 256 + (t << 6) + lBase;   // global index of hi=0 element at l=lBase
                for (int bi = 0; bi < 4; bi++)
                {
                    int b = (word >> (bi * 8)) & 0xFF;
                    int nib0 = b & 0xF;          // hi=0 nibble → sub-block 2t
                    int nib1 = (b >> 4) & 0xF;   // hi=1 nibble → sub-block 2t+1
                    partial = float.MultiplyAddEstimate(input[kHi0 + bi], (dsc0 * nib0 - dmm0), partial);
                    partial = float.MultiplyAddEstimate(input[kHi0 + 32 + bi], (dsc1 * nib1 - dmm1), partial);
                }
            }
        }
        // Warp-shuffle reduction (no shared mem / no barrier): lane 0 ends with the column's dot product.
        for (int off = 16; off > 0; off >>= 1)
            partial += Warp.ShuffleDown(partial, off);
        if (lane == 0 && n < N) output[n] = partial;
    }

    // Warp-cooperative Q6_K decode GEMV (M==1): one 32-lane warp per output column. The default GemvDequantQ6_KImpl
    // calls DecodeQ6KScaled per element, which RE-reads the same qh / ql / scale bytes for each of the 4 elements
    // they encode (~4x redundant loads). Here lane = l (0..31) reads each block's qh[l] + ql[l] + ql[l+32] ONCE and
    // decodes all 4 variants (q1..q4) — the EXACT decode of the verified Q6_K multi-row GEMM (GemmDequantQ6_K_*), so
    // bit-for-tolerance identical. 32 consecutive lanes read 32 consecutive bytes → coalesced. Final reduction via
    // Warp.ShuffleDown (no Group.Barrier, no shared mem). CUDA only (Warp.Shuffle); others keep the portable kernel.
    private static void GemvDequantQ6_KWarpImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;
        int l = Group.IdxX;     // lane == element index l (0..31) within a half
        float partial = 0f;
        if (n < N)
        {
            int bytesPerRow = K / 256 * 210;
            int rowBase = n * bytesPerRow;
            int numBlocks = K / 256;
            for (int blk = 0; blk < numBlocks; blk++)
            {
                int sbOff = rowBase + blk * 210;
                float d = HalfToFloatFinite(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
                int kBase = blk * 256;
                for (int half = 0; half < 2; half++)
                {
                    int ql = sbOff + 64 * half;
                    int qh = sbOff + 128 + 32 * half;
                    int sc = sbOff + 192 + 8 * half;
                    int y = kBase + half * 128;
                    int isIdx = l >> 4;                 // l/16 -> 0 or 1 (scale sub-index)
                    int hb = ReadByte(w, qh + l);
                    int lo0 = ReadByte(w, ql + l);      // 4 elements per (l,half) from 1 qh + 2 ql bytes (no redundancy)
                    int lo32 = ReadByte(w, ql + l + 32);
                    int q1 = ((lo0 & 0xF) | ((hb & 3) << 4)) - 32;
                    int q2 = ((lo32 & 0xF) | (((hb >> 2) & 3) << 4)) - 32;
                    int q3 = ((lo0 >> 4) | (((hb >> 4) & 3) << 4)) - 32;
                    int q4 = ((lo32 >> 4) | (((hb >> 6) & 3) << 4)) - 32;
                    float s0 = SignExtend8(ReadByte(w, sc + isIdx));
                    float s2 = SignExtend8(ReadByte(w, sc + isIdx + 2));
                    float s4 = SignExtend8(ReadByte(w, sc + isIdx + 4));
                    float s6 = SignExtend8(ReadByte(w, sc + isIdx + 6));
                    partial = float.MultiplyAddEstimate(input[y + l], (d * s0 * q1), partial);
                    partial = float.MultiplyAddEstimate(input[y + l + 32], (d * s2 * q2), partial);
                    partial = float.MultiplyAddEstimate(input[y + l + 64], (d * s4 * q3), partial);
                    partial = float.MultiplyAddEstimate(input[y + l + 96], (d * s6 * q4), partial);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1)
            partial += Warp.ShuffleDown(partial, off);
        if (l == 0 && n < N) output[n] = partial;
    }

    // 16-byte struct-of-4-ints: bind a weight chunk as ArrayView<W16> + AsAligned16() so ILGPU's PTX backend
    // emits a single 128-bit ld.v4.b32 (= SASS LDG.E.128) instead of 4 scalar ld.b32 — the decode-GEMV
    // weight-bandwidth lever (PROVEN by Geordi, VectorizedLoadPtxDump). Sequential layout: a,b,c,d = the 4
    // consecutive int words. See GemvDp4aQ4_KImpl.
    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    /// <summary>16 bytes as four ints: the 128-bit weight load unit (public: ILGPU maps it as a kernel parameter).</summary>
    public struct W16 { public int a, b, c, d; }

    // Wrapper for the dp4a (4x int8 dot-accumulate) PTX intrinsic: d = c + Σ a.s8[i]·b.s8[i]. CUDA-only.
    private static int Dp4a(int a, int b, int c)
    {
        CudaAsm.Emit("dp4a.s32.s32 %0, %1, %2, %3;", out int r, a, b, c);
        return r;
    }

    // Quantize the activation vector to block_q8_1 (32-element blocks): per block, int8 quants packed 4/word
    // (8 words/block) + d (= amax/127) + s (= d·Σq, the term for the Q4_K dmin·mn offset). One thread per block.
    private static void QuantizeActQ8_1Impl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> qs, ArrayView1D<float, Stride1D.Dense> ds, int nBlk)
    {
        int blk = idx.X;
        if (blk >= nBlk) return;
        int b = blk * 32;
        float amax = 0f;
        for (int j = 0; j < 32; j++) { float a = input[b + j]; a = a < 0f ? -a : a; if (a > amax) amax = a; }
        float d = amax * (1f / 127f);
        float invd = amax > 0f ? 127f / amax : 0f;
        int sum = 0;
        for (int wi = 0; wi < 8; wi++)
        {
            int packed = 0;
            for (int e = 0; e < 4; e++)
            {
                float v = input[b + wi * 4 + e] * invd;
                int q = (int)(v + (v >= 0f ? 0.5f : -0.5f));
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                sum += q;
                packed |= (q & 0xFF) << (e * 8);
            }
            qs[blk * 8 + wi] = packed;
        }
        ds[blk * 2 + 0] = d;
        ds[blk * 2 + 1] = d * sum;
    }

    // Folded Q4_K sub-block scale {d·sc, dmin·mn} for sub-block j (0..7) at super-block byte sbOff — same 6-bit
    // extraction as DecodeQ4KScaled / the warp kernel. Returns d·sc; dmin·mn via out.
    private static float DecodeQ4KDsc(ArrayView1D<int, Stride1D.Dense> w, int sbOff, int j, out float dmm)
    {
        float d = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
        float dmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
        int scOff = sbOff + 4;
        int lowBit = ((j - 4) >> 31) & 1, hiBit = 1 - lowBit;
        int bj = ReadByte(w, scOff + j), bj4 = ReadByte(w, scOff + j + 4), bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
        float sc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
        float mn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
        dmm = dmin * mn;
        return d * sc;
    }

    // dp4a int8-activation Q4_K decode GEMV (the llama.cpp MMVQ path): one 32-lane warp per output column; each
    // lane owns whole "t-units" (one t = sub-blocks 2t,2t+1 = 64 elements), reading its 8 weight nibble-words
    // ONCE, nibble-masking to two int4-packed words, and dp4a-ing against the int8 activation quants. Dot in
    // int32, then folded to float by the weight scale × activation scale:
    //   partial += (d·sc)·d_a·dot − (dmin·mn)·s_a   per sub-block.   Warp-reduce. CUDA only (dp4a).
    private static void GemvDp4aQ4_KImpl(
        ArrayView1D<int, Stride1D.Dense> qs,
        ArrayView1D<float, Stride1D.Dense> ds,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX * Dp4aWarps + (Group.IdxX >> 5);   // 4 warps/block, each owns one output column
        int lane = Group.IdxX & 31;
        float partial = 0f;
        if (n < N)
        {
            int bytesPerRow = K / 256 * 144;
            int rowBase = n * bytesPerRow;
            int nTU = K / 64;
            for (int tu = lane; tu < nTU; tu += 32)
            {
                int super = tu >> 2;
                int t = tu & 3;
                int sbOff = rowBase + super * 144;
                float dmm0, dmm1;
                float dsc0 = DecodeQ4KDsc(w, sbOff, 2 * t, out dmm0);
                float dsc1 = DecodeQ4KDsc(w, sbOff, 2 * t + 1, out dmm1);
                int ablk0 = super * 8 + 2 * t, ablk1 = ablk0 + 1;
                float da0 = ds[ablk0 * 2], sa0 = ds[ablk0 * 2 + 1];
                float da1 = ds[ablk1 * 2], sa1 = ds[ablk1 * 2 + 1];
                // 128-bit vectorized weight load: this t-unit's 8 nibble-words are two 16-byte chunks. Reading
                // each as a W16 (struct of 4 ints) via AsAligned16() makes ILGPU emit ld.v4.b32 (=LDG.E.128) —
                // ONE 128-bit load per 4 words instead of 4 scalar ld.b32, cutting weight load-issue 4× (the
                // 52%→~73% bandwidth lever, llama.cpp MMVQ level; [[reference-ilgpu-128bit-vectorized-load-via-asaligned16]]).
                // Base is provably 16-aligned: sbOff = rowBase + super·144, with rowBase = n·(K/256·144) and
                // 144 both multiples of 16; +16 +32·t stays a multiple of 16. Bit-identical to the scalar loop.
                var w16 = w.BaseView.Cast<W16>().AsAligned16();
                int w16Base = (sbOff + 16 + 32 * t) >> 4;   // byte offset / 16 → W16 index
                W16 c0 = w16[w16Base], c1 = w16[w16Base + 1];
                int dot0 = 0, dot1 = 0;
                dot0 = Dp4a((c0.a >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 0], dot0);
                dot1 = Dp4a((c0.a >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 0], dot1);
                dot0 = Dp4a((c0.b >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 1], dot0);
                dot1 = Dp4a((c0.b >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 1], dot1);
                dot0 = Dp4a((c0.c >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 2], dot0);
                dot1 = Dp4a((c0.c >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 2], dot1);
                dot0 = Dp4a((c0.d >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 3], dot0);
                dot1 = Dp4a((c0.d >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 3], dot1);
                dot0 = Dp4a((c1.a >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 4], dot0);
                dot1 = Dp4a((c1.a >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 4], dot1);
                dot0 = Dp4a((c1.b >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 5], dot0);
                dot1 = Dp4a((c1.b >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 5], dot1);
                dot0 = Dp4a((c1.c >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 6], dot0);
                dot1 = Dp4a((c1.c >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 6], dot1);
                dot0 = Dp4a((c1.d >> 0) & 0x0F0F0F0F, qs[ablk0 * 8 + 7], dot0);
                dot1 = Dp4a((c1.d >> 4) & 0x0F0F0F0F, qs[ablk1 * 8 + 7], dot1);
                partial += dsc0 * da0 * dot0 - dmm0 * sa0;
                partial += dsc1 * da1 * dot1 - dmm1 * sa1;
            }
        }
        for (int off = 16; off > 0; off >>= 1)
            partial += Warp.ShuffleDown(partial, off);
        if (lane == 0 && n < N) output[n] = partial;
    }

    // Misaligned 4-byte load: the 4 bytes starting at arbitrary byteOff as an int (Q6_K's 210-byte super-blocks
    // are not 4-aligned). At most 2 int loads.
    private static int Load4Bytes(ArrayView1D<int, Stride1D.Dense> w, int byteOff)
    {
        int wi = byteOff >> 2;
        int sh = (byteOff & 3) * 8;
        int lo = w[wi];
        if (sh == 0) return lo;
        int hi = w[wi + 1];
        return (int)(((uint)lo >> sh) | ((uint)hi << (32 - sh)));
    }

    // Pack 4 Q6_K values of one variant into an int32 of 4 int8: q = (qlNib | (qhBits<<4)) − 32, q∈[-32,31].
    private static int PackQ6(int qlInt, int qhInt, int nibShift, int qhShift)
    {
        int packed = 0;
        for (int e = 0; e < 4; e++)
        {
            int qlNib = ((qlInt >> (e * 8 + nibShift)) & 0xF);
            int qhBits = ((qhInt >> (e * 8 + qhShift)) & 3);
            int q = (qlNib | (qhBits << 4)) - 32;
            packed |= (q & 0xFF) << (e * 8);
        }
        return packed;
    }

    // dp4a int8-activation Q6_K decode GEMV. Q6_K is SYMMETRIC (q∈[-32,31], value=d·sc·q, NO dmin), with 16-elem
    // int8-scaled sub-blocks and 6-bit values split ql(4)+qh(2). Each lane owns whole "(half, l-group-of-4)"
    // units: reads ql[l..l+3], ql[l+32..l+35], qh[l..l+3] ONCE (3 misaligned 4-byte loads), decodes all 4
    // variants × 4 elements, packs each variant's 4 q's, dp4a's against the int8 activation quants (variant v →
    // activation block super*8+half*4+v). partial += d·sc_v·d_a·dot_v. Same int8-act numerics as Q4_K dp4a; warp-
    // reduce. CUDA only (dp4a).
    private static void GemvDp4aQ6_KImpl(
        ArrayView1D<int, Stride1D.Dense> qs,
        ArrayView1D<float, Stride1D.Dense> ds,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX * Dp4aWarps + (Group.IdxX >> 5);   // 4 warps/block, each owns one output column
        int lane = Group.IdxX & 31;
        float partial = 0f;
        if (n < N)
        {
            int bytesPerRow = K / 256 * 210;
            int rowBase = n * bytesPerRow;
            int nUnits = K / 16;     // 16 units per 256-super-block
            for (int u = lane; u < nUnits; u += 32)
            {
                int super = u >> 4;
                int half = (u >> 3) & 1;
                int lgroup = u & 7;
                int l = lgroup * 4;
                int sbOff = rowBase + super * 210;
                float dw = HalfToFloatFinite(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
                int qlBase = sbOff + 64 * half;
                int qhBase = sbOff + 128 + 32 * half;
                int scBase = sbOff + 192 + 8 * half;
                int qlA = Load4Bytes(w, qlBase + l);
                int qlB = Load4Bytes(w, qlBase + 32 + l);
                int qhW = Load4Bytes(w, qhBase + l);
                int scIdx = lgroup >> 2;                 // l>>4
                int ablkBase = super * 8 + half * 4;
                int d0 = Dp4a(PackQ6(qlA, qhW, 0, 0), qs[(ablkBase + 0) * 8 + lgroup], 0);
                int d1 = Dp4a(PackQ6(qlB, qhW, 0, 2), qs[(ablkBase + 1) * 8 + lgroup], 0);
                int d2 = Dp4a(PackQ6(qlA, qhW, 4, 4), qs[(ablkBase + 2) * 8 + lgroup], 0);
                int d3 = Dp4a(PackQ6(qlB, qhW, 4, 6), qs[(ablkBase + 3) * 8 + lgroup], 0);
                partial = float.MultiplyAddEstimate(dw * SignExtend8(ReadByte(w, scBase + scIdx + 0)) * ds[(ablkBase + 0) * 2], d0, partial);
                partial = float.MultiplyAddEstimate(dw * SignExtend8(ReadByte(w, scBase + scIdx + 2)) * ds[(ablkBase + 1) * 2], d1, partial);
                partial = float.MultiplyAddEstimate(dw * SignExtend8(ReadByte(w, scBase + scIdx + 4)) * ds[(ablkBase + 2) * 2], d2, partial);
                partial = float.MultiplyAddEstimate(dw * SignExtend8(ReadByte(w, scBase + scIdx + 6)) * ds[(ablkBase + 3) * 2], d3, partial);
            }
        }
        for (int off = 16; off > 0; off >>= 1)
            partial += Warp.ShuffleDown(partial, off);
        if (lane == 0 && n < N) output[n] = partial;
    }

    /// <summary>Decode element <paramref name="r"/> (0..255) within a Q4_K super-block at byte
    /// <paramref name="sbOff"/>, given the block's already-decoded fp16 <paramref name="d"/>/<paramref name="dmin"/>
    /// (hoisted out of the per-element loop in the GEMV). The 6-bit sub-block scale/min + nibble are identical
    /// to <see cref="DecodeQ4KElement"/>; only the redundant fp16 decode is lifted.</summary>
    private static float DecodeQ4KScaled(ArrayView1D<int, Stride1D.Dense> w, int sbOff, int r, float d, float dmin)
    {
        int t = r >> 6;
        int c = r & 63;
        int l = c & 31;
        int hi = (c >> 5) & 1;
        int scOff = sbOff + 4;
        int j = 2 * t + hi;
        int lowBit = ((j - 4) >> 31) & 1;
        int hiBit = 1 - lowBit;
        int bj = ReadByte(w, scOff + j);
        int bj4 = ReadByte(w, scOff + j + 4);
        int bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
        int sc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
        int mn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
        int packed = ReadByte(w, sbOff + 16 + 32 * t + l);
        int nibble = (packed >> (4 * hi)) & 0xF;
        return d * sc * nibble - dmin * mn;
    }

    /// <summary>Decode Q4_K element <paramref name="r"/> (0..255) within a super-block at byte <paramref name="sbOff"/>,
    /// given the per-column products already folded: <paramref name="dsc"/> = d·sc and <paramref name="dminmn"/> =
    /// dmin·mn (both constant across a K-tile, which lies within one Q4_K sub-block). Only the per-element nibble is
    /// read here, so the per-element dequant is a nibble fetch + one multiply + one subtract. Bit-identical to
    /// <see cref="DecodeQ4KElement"/>: d·sc·nibble − dmin·mn == (d·sc)·nibble − (dmin·mn), same float op order.</summary>
    private static float DecodeQ4KNibble(ArrayView1D<int, Stride1D.Dense> w, int sbOff, int r, float dsc, float dminmn)
    {
        int t = r >> 6;
        int l = (r & 63) & 31;
        int hi = (r >> 5) & 1;
        int packed = ReadByte(w, sbOff + 16 + 32 * t + l);
        int nibble = (packed >> (4 * hi)) & 0xF;
        return dsc * nibble - dminmn;
    }

    /// <summary>Decode Q6_K element <paramref name="r"/> (0..255) within a super-block at byte <paramref name="sbOff"/>,
    /// given the per-column product <paramref name="dsc"/> = d·sc already folded (constant across a K-tile, which lies
    /// within one Q6_K scale group of 16). Only the 6-bit quant is read here. Bit-identical to
    /// <see cref="DecodeQ6KElement"/>: d·sc·q == (d·sc)·q, same float op order.</summary>
    private static float DecodeQ6KNibble(ArrayView1D<int, Stride1D.Dense> w, int sbOff, int r, float dsc)
    {
        int half = r >> 7;
        int rh = r & 127;
        int variant = rh >> 5;
        int l = rh & 31;
        int qlByte = ReadByte(w, sbOff + 64 * half + l + (variant & 1) * 32);
        int qh = ReadByte(w, sbOff + 128 + 32 * half + l);
        int isHigh = variant >> 1;
        int qlNib = isHigh == 1 ? (qlByte >> 4) : (qlByte & 0xF);
        int qhBits = (qh >> (2 * variant)) & 3;
        int q = (qlNib | (qhBits << 4)) - 32;
        return dsc * q;
    }

    // Number of output rows (M) a single multi-row-GEMM group handles. Each weight element is dequantized
    // ONCE and reused across these GemmMTile input rows — killing the O(M) redundant dequant of the general
    // per-element kernel (the prefill bottleneck). Small enough that the per-thread accumulators stay in regs.
    private const int GemmMTile = 8;

    // Register-blocked dequant GEMM (the FLOP-efficient prefill path for M>=RB_TILE). Mirrors the verified f32
    // RegisterBlockedMatMul (16x16 block, each thread a 4x4 register tile, 64x64 output tile) — the ONLY change
    // is the B (weight) tile is dequantized on load into shared memory, then reused REG×BLOCK times from
    // registers. So a weight element is dequantized once per K-tile and amortized across the whole output tile.
    private const int RB_BLOCK = 16;  // 16x16 = 256 threads
    private const int RB_REG = 4;     // each thread computes REG x REG outputs
    private const int RB_TILE = RB_BLOCK * RB_REG; // 64x64 output tile

    /// <summary>
    /// Q4_K dequant GEMM for M&gt;1 (prefill). Group-per-(output column n, M-tile): the group walks the column's
    /// Q4_K blocks coalesced (identical to the M=1 GEMV), dequantizes each element ONCE via
    /// <see cref="DecodeQ4KScaled"/>, and accumulates it into <see cref="GemmMTile"/> input rows at once — so a
    /// weight is dequantized M/GemmMTile times instead of M times. Bit-compatible with the per-element kernel
    /// (same decode, same fp32 accumulation order per element). Grid = N·⌈M/GemmMTile⌉ groups.
    /// </summary>
    private static void GemmDequantQ4_K_MultiRowImpl(
        ArrayView1D<float, Stride1D.Dense> input,   // [M, K]
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,   // [M, N]
        ArrayView1D<int, Stride1D.Dense> p)          // [M, K, N]
    {
        int M = p[0], K = p[1], N = p[2];
        int gi = Grid.IdxX;
        int n = gi % N;
        int mBase = (gi / N) * GemmMTile;
        int tid = Group.IdxX;

        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        var partial = new float[GemmMTile]; // per-thread M-tile accumulators (device-local array; correct on all
        for (int mi = 0; mi < GemmMTile; mi++) partial[mi] = 0f; // 6 backends since SpawnDev.ILGPU 4.15.1)

        if (n < N)
        {
            int bytesPerRow = K / 256 * 144;
            int rowBase = n * bytesPerRow;
            int numBlocks = K / 256;
            int perThread = 256 / GemvGroupSize;
            for (int blk = 0; blk < numBlocks; blk++)
            {
                int sbOff = rowBase + blk * 144;
                float d = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
                float dmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
                int kBase = blk * 256;
                for (int sub = 0; sub < perThread; sub++)
                {
                    int r = tid + sub * GemvGroupSize;
                    float wval = DecodeQ4KScaled(w, sbOff, r, d, dmin); // dequant ONCE, reuse across rows
                    int kIdx = kBase + r;
                    for (int mi = 0; mi < GemmMTile; mi++)
                    {
                        int m = mBase + mi;
                        if (m < M) partial[mi] = float.MultiplyAddEstimate(input[m * K + kIdx], wval, partial[mi]);
                    }
                }
            }
        }

        // Reduce each row's partials across the group → output[m, n]. sh is reused per row (barrier between).
        for (int mi = 0; mi < GemmMTile; mi++)
        {
            sh[tid] = partial[mi];
            Group.Barrier();
            for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride) sh[tid] += sh[tid + stride];
                Group.Barrier();
            }
            int m = mBase + mi;
            if (tid == 0 && n < N && m < M) output[m * N + n] = sh[0];
            Group.Barrier();
        }
    }

    /// <summary>Q6_K dequant GEMM for M&gt;1 — the Q6_K analogue of <see cref="GemmDequantQ4_K_MultiRowImpl"/>
    /// (210-byte super-blocks, scale at offset 208, no dmin, <see cref="DecodeQ6KScaled"/>). Frequently the
    /// output/logits projection, so this is a large prefill win.</summary>
    private static void GemmDequantQ6_K_MultiRowImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int gi = Grid.IdxX;
        int n = gi % N;
        int mBase = (gi / N) * GemmMTile;
        int tid = Group.IdxX;

        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        var partial = new float[GemmMTile];
        for (int mi = 0; mi < GemmMTile; mi++) partial[mi] = 0f;

        if (n < N)
        {
            int bytesPerRow = K / 256 * 210;
            int rowBase = n * bytesPerRow;
            int numBlocks = K / 256;
            int perThread = 256 / GemvGroupSize;
            for (int blk = 0; blk < numBlocks; blk++)
            {
                int sbOff = rowBase + blk * 210;
                float d = HalfToFloatFinite(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
                int kBase = blk * 256;
                for (int sub = 0; sub < perThread; sub++)
                {
                    int r = tid + sub * GemvGroupSize;
                    float wval = DecodeQ6KScaled(w, sbOff, r, d); // dequant ONCE, reuse across rows
                    int kIdx = kBase + r;
                    for (int mi = 0; mi < GemmMTile; mi++)
                    {
                        int m = mBase + mi;
                        if (m < M) partial[mi] = float.MultiplyAddEstimate(input[m * K + kIdx], wval, partial[mi]);
                    }
                }
            }
        }

        for (int mi = 0; mi < GemmMTile; mi++)
        {
            sh[tid] = partial[mi];
            Group.Barrier();
            for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride) sh[tid] += sh[tid + stride];
                Group.Barrier();
            }
            int m = mBase + mi;
            if (tid == 0 && n < N && m < M) output[m * N + n] = sh[0];
            Group.Barrier();
        }
    }

    /// <summary>
    /// 128 x 128 tile dequant GEMM for Q4_K (see <see cref="EnableFastGemm"/>): C[M,N] = A[M,K] x W^T, W stored [N rows][K] in Q4_K blocks. Block = one output tile; thread (ty, tx) of a
    /// 16 x 16 grid owns rows ty + 16 i and columns tx + 16 j (i, j = 0..7), so a warp's shared loads are broadcasts or consecutive words (no bank conflicts). Each K-tile of 32 is one Q4_K
    /// sub-block: the A tile (stored k-major) is loaded from global, the B tile is dequantised from the weights' 32-bit words with the column's folded d*sc and dmin*mn.
    /// </summary>
    private static void FastGemmQ4_KImpl(
        ArrayView1D<float, Stride1D.Dense> A,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> C,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int numTilesN = (N + FgBn - 1) / FgBn;
        int bytesPerRow = K / 256 * 144;
        int tileRow = Grid.IdxX / numTilesN;
        int tileCol = Grid.IdxX % numTilesN;
        int tid = Group.IdxX;
        int ty = tid / 16, tx = tid % 16;

        var aS = SharedMemory.Allocate<float>(FgBk * FgBm);
        var bS = SharedMemory.Allocate<float>(FgBk * FgBn);
        // The 64 accumulators and the A/B fragments are plain locals, not arrays: ILGPU's array lowering fails (a NullReferenceException in LowerArrays) on a local array this large
        // indexed inside the K loop, and plain scalars are what the register tile wants anyway.
        float c00 = 0f, c01 = 0f, c02 = 0f, c03 = 0f, c04 = 0f, c05 = 0f, c06 = 0f, c07 = 0f;
        float c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f, c14 = 0f, c15 = 0f, c16 = 0f, c17 = 0f;
        float c20 = 0f, c21 = 0f, c22 = 0f, c23 = 0f, c24 = 0f, c25 = 0f, c26 = 0f, c27 = 0f;
        float c30 = 0f, c31 = 0f, c32 = 0f, c33 = 0f, c34 = 0f, c35 = 0f, c36 = 0f, c37 = 0f;
        float c40 = 0f, c41 = 0f, c42 = 0f, c43 = 0f, c44 = 0f, c45 = 0f, c46 = 0f, c47 = 0f;
        float c50 = 0f, c51 = 0f, c52 = 0f, c53 = 0f, c54 = 0f, c55 = 0f, c56 = 0f, c57 = 0f;
        float c60 = 0f, c61 = 0f, c62 = 0f, c63 = 0f, c64 = 0f, c65 = 0f, c66 = 0f, c67 = 0f;
        float c70 = 0f, c71 = 0f, c72 = 0f, c73 = 0f, c74 = 0f, c75 = 0f, c76 = 0f, c77 = 0f;

        // This thread's A-tile load: row m, 16 consecutive k starting at kHalf * 16.
        int aM = tid / 2, aK0 = (tid % 2) * 16;
        int aRow = tileRow * FgBm + aM;
        // This thread's B-tile load: column n, 16 consecutive k starting at kHalf * 16.
        int bN = tid % 128, bK0 = (tid / 128) * 16;
        int bCol = tileCol * FgBn + bN;

        int numKTiles = K / FgBk;
        for (int t = 0; t < numKTiles; t++)
        {
            int k0 = t * FgBk;

            // A: 16 floats of row aRow, stored k-major.
            for (int i = 0; i < 16; i++)
                aS[(aK0 + i) * FgBm + aM] = aRow < M ? A[aRow * K + k0 + aK0 + i] : 0f;

            // B: this column's sub-block metadata (one d*sc and dmin*mn for all 32 k), then 16 nibbles from 4 words.
            float dsc = 0f, dminmn = 0f;
            int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            int hi = 0;
            if (bCol < N)
            {
                int sbOff = bCol * bytesPerRow + (k0 >> 8) * 144;
                int r0 = k0 & 255;
                int tt = r0 >> 6;
                hi = (r0 >> 5) & 1;
                float md = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
                float mdmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
                int scOff = sbOff + 4;
                int j = 2 * tt + hi;
                int lowBit = ((j - 4) >> 31) & 1;
                int hiBit = 1 - lowBit;
                int bj = ReadByte(w, scOff + j);
                int bj4 = ReadByte(w, scOff + j + 4);
                int bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
                float msc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
                float mmn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
                dsc = md * msc;
                dminmn = mdmin * mmn;
                int wordBase = (sbOff + 16 + 32 * tt + bK0) >> 2;      // 16-byte aligned: 144-byte blocks, 16 + 32 tt + 16 kHalf
                w0 = w[wordBase];
                w1 = w[wordBase + 1];
                w2 = w[wordBase + 2];
                w3 = w[wordBase + 3];
            }
            int sh = 4 * hi;
            float live = bCol < N ? 1f : 0f;
            for (int by = 0; by < 4; by++)
            {
                int s8 = 8 * by + sh;
                bS[(bK0 + by) * FgBn + bN] = live * (dsc * ((w0 >> s8) & 0xF) - dminmn);
                bS[(bK0 + 4 + by) * FgBn + bN] = live * (dsc * ((w1 >> s8) & 0xF) - dminmn);
                bS[(bK0 + 8 + by) * FgBn + bN] = live * (dsc * ((w2 >> s8) & 0xF) - dminmn);
                bS[(bK0 + 12 + by) * FgBn + bN] = live * (dsc * ((w3 >> s8) & 0xF) - dminmn);
            }
            Group.Barrier();

            for (int k = 0; k < FgBk; k++)
            {
                float a0 = aS[k * FgBm + ty + 0];
                float a1 = aS[k * FgBm + ty + 16];
                float a2 = aS[k * FgBm + ty + 32];
                float a3 = aS[k * FgBm + ty + 48];
                float a4 = aS[k * FgBm + ty + 64];
                float a5 = aS[k * FgBm + ty + 80];
                float a6 = aS[k * FgBm + ty + 96];
                float a7 = aS[k * FgBm + ty + 112];
                float b0 = bS[k * FgBn + tx + 0];
                float b1 = bS[k * FgBn + tx + 16];
                float b2 = bS[k * FgBn + tx + 32];
                float b3 = bS[k * FgBn + tx + 48];
                float b4 = bS[k * FgBn + tx + 64];
                float b5 = bS[k * FgBn + tx + 80];
                float b6 = bS[k * FgBn + tx + 96];
                float b7 = bS[k * FgBn + tx + 112];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03); c04 = float.MultiplyAddEstimate(a0, b4, c04); c05 = float.MultiplyAddEstimate(a0, b5, c05); c06 = float.MultiplyAddEstimate(a0, b6, c06); c07 = float.MultiplyAddEstimate(a0, b7, c07);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13); c14 = float.MultiplyAddEstimate(a1, b4, c14); c15 = float.MultiplyAddEstimate(a1, b5, c15); c16 = float.MultiplyAddEstimate(a1, b6, c16); c17 = float.MultiplyAddEstimate(a1, b7, c17);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23); c24 = float.MultiplyAddEstimate(a2, b4, c24); c25 = float.MultiplyAddEstimate(a2, b5, c25); c26 = float.MultiplyAddEstimate(a2, b6, c26); c27 = float.MultiplyAddEstimate(a2, b7, c27);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33); c34 = float.MultiplyAddEstimate(a3, b4, c34); c35 = float.MultiplyAddEstimate(a3, b5, c35); c36 = float.MultiplyAddEstimate(a3, b6, c36); c37 = float.MultiplyAddEstimate(a3, b7, c37);
                c40 = float.MultiplyAddEstimate(a4, b0, c40); c41 = float.MultiplyAddEstimate(a4, b1, c41); c42 = float.MultiplyAddEstimate(a4, b2, c42); c43 = float.MultiplyAddEstimate(a4, b3, c43); c44 = float.MultiplyAddEstimate(a4, b4, c44); c45 = float.MultiplyAddEstimate(a4, b5, c45); c46 = float.MultiplyAddEstimate(a4, b6, c46); c47 = float.MultiplyAddEstimate(a4, b7, c47);
                c50 = float.MultiplyAddEstimate(a5, b0, c50); c51 = float.MultiplyAddEstimate(a5, b1, c51); c52 = float.MultiplyAddEstimate(a5, b2, c52); c53 = float.MultiplyAddEstimate(a5, b3, c53); c54 = float.MultiplyAddEstimate(a5, b4, c54); c55 = float.MultiplyAddEstimate(a5, b5, c55); c56 = float.MultiplyAddEstimate(a5, b6, c56); c57 = float.MultiplyAddEstimate(a5, b7, c57);
                c60 = float.MultiplyAddEstimate(a6, b0, c60); c61 = float.MultiplyAddEstimate(a6, b1, c61); c62 = float.MultiplyAddEstimate(a6, b2, c62); c63 = float.MultiplyAddEstimate(a6, b3, c63); c64 = float.MultiplyAddEstimate(a6, b4, c64); c65 = float.MultiplyAddEstimate(a6, b5, c65); c66 = float.MultiplyAddEstimate(a6, b6, c66); c67 = float.MultiplyAddEstimate(a6, b7, c67);
                c70 = float.MultiplyAddEstimate(a7, b0, c70); c71 = float.MultiplyAddEstimate(a7, b1, c71); c72 = float.MultiplyAddEstimate(a7, b2, c72); c73 = float.MultiplyAddEstimate(a7, b3, c73); c74 = float.MultiplyAddEstimate(a7, b4, c74); c75 = float.MultiplyAddEstimate(a7, b5, c75); c76 = float.MultiplyAddEstimate(a7, b6, c76); c77 = float.MultiplyAddEstimate(a7, b7, c77);
            }
            Group.Barrier();
        }

        {
            int m = tileRow * FgBm + ty + 0;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c00; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c01; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c02; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c03; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c04; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c05; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c06; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c07; }
            }
        }
        {
            int m = tileRow * FgBm + ty + 16;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c10; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c11; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c12; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c13; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c14; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c15; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c16; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c17; }
            }
        }
        {
            int m = tileRow * FgBm + ty + 32;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c20; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c21; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c22; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c23; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c24; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c25; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c26; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c27; }
            }
        }
        {
            int m = tileRow * FgBm + ty + 48;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c30; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c31; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c32; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c33; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c34; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c35; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c36; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c37; }
            }
        }
        {
            int m = tileRow * FgBm + ty + 64;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c40; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c41; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c42; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c43; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c44; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c45; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c46; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c47; }
            }
        }
        {
            int m = tileRow * FgBm + ty + 80;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c50; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c51; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c52; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c53; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c54; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c55; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c56; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c57; }
            }
        }
        {
            int m = tileRow * FgBm + ty + 96;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c60; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c61; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c62; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c63; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c64; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c65; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c66; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c67; }
            }
        }
        {
            int m = tileRow * FgBm + ty + 112;
            if (m < M)
            {
                { int n = tileCol * FgBn + tx + 0; if (n < N) C[m * N + n] = c70; }
                { int n = tileCol * FgBn + tx + 16; if (n < N) C[m * N + n] = c71; }
                { int n = tileCol * FgBn + tx + 32; if (n < N) C[m * N + n] = c72; }
                { int n = tileCol * FgBn + tx + 48; if (n < N) C[m * N + n] = c73; }
                { int n = tileCol * FgBn + tx + 64; if (n < N) C[m * N + n] = c74; }
                { int n = tileCol * FgBn + tx + 80; if (n < N) C[m * N + n] = c75; }
                { int n = tileCol * FgBn + tx + 96; if (n < N) C[m * N + n] = c76; }
                { int n = tileCol * FgBn + tx + 112; if (n < N) C[m * N + n] = c77; }
            }
        }
    }

    /// <summary>Register-blocked dequant GEMM for Q4_K, M&gt;=RB_TILE (prefill). The verified f32
    /// RegisterBlockedMatMul with ONLY the B(weight) tile dequantized on load: W is stored [N,K], so the
    /// GEMM's B[k][n] = W[n][k] = <see cref="DecodeQ4KElement"/>(w, n·bytesPerRow, k). Each weight element is
    /// dequantized ONCE per K-tile and amortized across the 64×64 output tile (16 MACs/k from registers).</summary>
    private static void RegBlockedDequantQ4_KImpl(
        ArrayView1D<float, Stride1D.Dense> A,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> C,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int numTilesN = (N + RB_TILE - 1) / RB_TILE;
        int bytesPerRow = K / 256 * 144;

        var aTile = SharedMemory.Allocate<float>(RB_TILE * RB_BLOCK);
        var bTile = SharedMemory.Allocate<float>(RB_BLOCK * RB_TILE);
        // Per-column Q4_K metadata for the current K-tile: the folded products {d·sc, dmin·mn} × RB_TILE columns.
        // A K-tile is 16 k deep and 16-aligned, so it lies entirely within ONE Q4_K sub-block (32 elems) for every
        // column — hence d/dmin (block-constant) AND the 6-bit sc/mn (sub-block-constant), and therefore d·sc and
        // dmin·mn, are the SAME for all 16 k. Decode + fold them ONCE per tile (64 cooperating threads) instead of
        // re-decoding per B-tile element (the old DecodeQ4KElement redid the fp16 d/dmin + 6-bit scale extraction
        // + the d·sc/dmin·mn products 16× redundantly per column). The per-element B load is then a nibble fetch +
        // one multiply + one subtract (DecodeQ4KNibble) — bit-identical.
        var bMeta = SharedMemory.Allocate<float>(RB_TILE * 2);

        int tileIdx = Grid.IdxX;
        int tileRow = tileIdx / numTilesN;
        int tileCol = tileIdx % numTilesN;
        int threadRow = Group.IdxX / RB_BLOCK;
        int threadCol = Group.IdxX % RB_BLOCK;

        float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        int numKTiles = (K + RB_BLOCK - 1) / RB_BLOCK;
        for (int t = 0; t < numKTiles; t++)
        {
            for (int r = 0; r < RB_REG; r++)
            {
                int aRow = tileRow * RB_TILE + threadRow * RB_REG + r;
                int aCol = t * RB_BLOCK + threadCol;
                aTile[(threadRow * RB_REG + r) * RB_BLOCK + threadCol] = (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0f;
            }
            // Decode this K-tile's per-column metadata once (one thread per column; the rest wait at the barrier).
            // r = k0 & 255 picks any element in the tile — the sub-block scale index j is constant across the tile.
            if (Group.IdxX < RB_TILE)
            {
                int metaCol = Group.IdxX;
                int n = tileCol * RB_TILE + metaCol;
                float dsc = 0f, dminmn = 0f;
                if (n < N)
                {
                    int k0 = t * RB_BLOCK;
                    int sbOff = n * bytesPerRow + (k0 >> 8) * 144;
                    int r = k0 & 255;
                    int tt = r >> 6;
                    int hi = (r >> 5) & 1;
                    float md = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
                    float mdmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
                    int scOff = sbOff + 4;
                    int j = 2 * tt + hi;
                    int lowBit = ((j - 4) >> 31) & 1;
                    int hiBit = 1 - lowBit;
                    int bj = ReadByte(w, scOff + j);
                    int bj4 = ReadByte(w, scOff + j + 4);
                    int bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
                    float msc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
                    float mmn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
                    dsc = md * msc;       // d·sc folded once per column (was recomputed per element)
                    dminmn = mdmin * mmn; // dmin·mn folded once per column
                }
                bMeta[metaCol * 2 + 0] = dsc;
                bMeta[metaCol * 2 + 1] = dminmn;
            }
            Group.Barrier();
            for (int r = 0; r < RB_REG; r++)
            {
                int bRow = t * RB_BLOCK + threadRow;                    // k
                int metaCol = threadCol * RB_REG + r;                   // column within tile (0..RB_TILE-1)
                int bCol = tileCol * RB_TILE + metaCol;                 // n
                int sbOff = bCol * bytesPerRow + (bRow >> 8) * 144;
                bTile[threadRow * RB_TILE + metaCol] =
                    (bRow < K && bCol < N)
                        ? DecodeQ4KNibble(w, sbOff, bRow & 255, bMeta[metaCol * 2 + 0], bMeta[metaCol * 2 + 1])
                        : 0f;
            }
            Group.Barrier();
            for (int k = 0; k < RB_BLOCK; k++)
            {
                float a0 = aTile[(threadRow * RB_REG + 0) * RB_BLOCK + k];
                float a1 = aTile[(threadRow * RB_REG + 1) * RB_BLOCK + k];
                float a2 = aTile[(threadRow * RB_REG + 2) * RB_BLOCK + k];
                float a3 = aTile[(threadRow * RB_REG + 3) * RB_BLOCK + k];
                float b0 = bTile[k * RB_TILE + threadCol * RB_REG + 0];
                float b1 = bTile[k * RB_TILE + threadCol * RB_REG + 1];
                float b2 = bTile[k * RB_TILE + threadCol * RB_REG + 2];
                float b3 = bTile[k * RB_TILE + threadCol * RB_REG + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }
        WriteRegTile(C, M, N, tileRow * RB_TILE + threadRow * RB_REG, tileCol * RB_TILE + threadCol * RB_REG,
            c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
    }

    /// <summary>Q6_K register-blocked dequant GEMM (Q6_K analogue: 210-byte blocks, <see cref="DecodeQ6KElement"/>).</summary>
    private static void RegBlockedDequantQ6_KImpl(
        ArrayView1D<float, Stride1D.Dense> A,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> C,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int numTilesN = (N + RB_TILE - 1) / RB_TILE;
        int bytesPerRow = K / 256 * 210;

        var aTile = SharedMemory.Allocate<float>(RB_TILE * RB_BLOCK);
        var bTile = SharedMemory.Allocate<float>(RB_BLOCK * RB_TILE);
        // Per-column folded product d·sc for the current K-tile (one float per column). A K-tile (16 deep,
        // 16-aligned) lies within one Q6_K scale group of 16, so d (block-constant) and sc (group-constant)
        // — and thus d·sc — are the same for all 16 k. Decode once per tile; per-element B load is then just
        // the 6-bit quant fetch × dsc (DecodeQ6KNibble) — bit-identical to the per-element DecodeQ6KElement.
        var bMeta = SharedMemory.Allocate<float>(RB_TILE);

        int tileIdx = Grid.IdxX;
        int tileRow = tileIdx / numTilesN;
        int tileCol = tileIdx % numTilesN;
        int threadRow = Group.IdxX / RB_BLOCK;
        int threadCol = Group.IdxX % RB_BLOCK;

        float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        int numKTiles = (K + RB_BLOCK - 1) / RB_BLOCK;
        for (int t = 0; t < numKTiles; t++)
        {
            for (int r = 0; r < RB_REG; r++)
            {
                int aRow = tileRow * RB_TILE + threadRow * RB_REG + r;
                int aCol = t * RB_BLOCK + threadCol;
                aTile[(threadRow * RB_REG + r) * RB_BLOCK + threadCol] = (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0f;
            }
            if (Group.IdxX < RB_TILE)
            {
                int metaCol = Group.IdxX;
                int n = tileCol * RB_TILE + metaCol;
                float dsc = 0f;
                if (n < N)
                {
                    int k0 = t * RB_BLOCK;
                    int sbOff = n * bytesPerRow + (k0 >> 8) * 210;
                    int r = k0 & 255;
                    int half = r >> 7;
                    int rh = r & 127;
                    int variant = rh >> 5;
                    int l = rh & 31;
                    float md = HalfToFloatFinite(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
                    float msc = SignExtend8(ReadByte(w, sbOff + 192 + 8 * half + (l >> 4) + 2 * variant));
                    dsc = md * msc; // d·sc folded once per column (was recomputed per element)
                }
                bMeta[metaCol] = dsc;
            }
            Group.Barrier();
            for (int r = 0; r < RB_REG; r++)
            {
                int bRow = t * RB_BLOCK + threadRow;
                int metaCol = threadCol * RB_REG + r;
                int bCol = tileCol * RB_TILE + metaCol;
                int sbOff = bCol * bytesPerRow + (bRow >> 8) * 210;
                bTile[threadRow * RB_TILE + metaCol] =
                    (bRow < K && bCol < N) ? DecodeQ6KNibble(w, sbOff, bRow & 255, bMeta[metaCol]) : 0f;
            }
            Group.Barrier();
            for (int k = 0; k < RB_BLOCK; k++)
            {
                float a0 = aTile[(threadRow * RB_REG + 0) * RB_BLOCK + k];
                float a1 = aTile[(threadRow * RB_REG + 1) * RB_BLOCK + k];
                float a2 = aTile[(threadRow * RB_REG + 2) * RB_BLOCK + k];
                float a3 = aTile[(threadRow * RB_REG + 3) * RB_BLOCK + k];
                float b0 = bTile[k * RB_TILE + threadCol * RB_REG + 0];
                float b1 = bTile[k * RB_TILE + threadCol * RB_REG + 1];
                float b2 = bTile[k * RB_TILE + threadCol * RB_REG + 2];
                float b3 = bTile[k * RB_TILE + threadCol * RB_REG + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }
        WriteRegTile(C, M, N, tileRow * RB_TILE + threadRow * RB_REG, tileCol * RB_TILE + threadCol * RB_REG,
            c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
    }

    private static void WriteRegTile(ArrayView1D<float, Stride1D.Dense> C, int M, int N, int baseRow, int baseCol,
        float c00, float c01, float c02, float c03, float c10, float c11, float c12, float c13,
        float c20, float c21, float c22, float c23, float c30, float c31, float c32, float c33)
    {
        if (baseRow + 0 < M && baseCol + 0 < N) C[(baseRow + 0) * N + baseCol + 0] = c00;
        if (baseRow + 0 < M && baseCol + 1 < N) C[(baseRow + 0) * N + baseCol + 1] = c01;
        if (baseRow + 0 < M && baseCol + 2 < N) C[(baseRow + 0) * N + baseCol + 2] = c02;
        if (baseRow + 0 < M && baseCol + 3 < N) C[(baseRow + 0) * N + baseCol + 3] = c03;
        if (baseRow + 1 < M && baseCol + 0 < N) C[(baseRow + 1) * N + baseCol + 0] = c10;
        if (baseRow + 1 < M && baseCol + 1 < N) C[(baseRow + 1) * N + baseCol + 1] = c11;
        if (baseRow + 1 < M && baseCol + 2 < N) C[(baseRow + 1) * N + baseCol + 2] = c12;
        if (baseRow + 1 < M && baseCol + 3 < N) C[(baseRow + 1) * N + baseCol + 3] = c13;
        if (baseRow + 2 < M && baseCol + 0 < N) C[(baseRow + 2) * N + baseCol + 0] = c20;
        if (baseRow + 2 < M && baseCol + 1 < N) C[(baseRow + 2) * N + baseCol + 1] = c21;
        if (baseRow + 2 < M && baseCol + 2 < N) C[(baseRow + 2) * N + baseCol + 2] = c22;
        if (baseRow + 2 < M && baseCol + 3 < N) C[(baseRow + 2) * N + baseCol + 3] = c23;
        if (baseRow + 3 < M && baseCol + 0 < N) C[(baseRow + 3) * N + baseCol + 0] = c30;
        if (baseRow + 3 < M && baseCol + 1 < N) C[(baseRow + 3) * N + baseCol + 1] = c31;
        if (baseRow + 3 < M && baseCol + 2 < N) C[(baseRow + 3) * N + baseCol + 2] = c32;
        if (baseRow + 3 < M && baseCol + 3 < N) C[(baseRow + 3) * N + baseCol + 3] = c33;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Q6_K GEMV (M==1): same group-per-column + coalesced strided-k + shared-mem
    //  reduction as Q4_K, using the per-element DecodeQ6KElement layout inverse.
    // ─────────────────────────────────────────────────────────────────────────
    private static void GemvDequantQ6_KImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;
        int tid = Group.IdxX;

        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        float partial = 0f;
        if (n < N)
        {
            int bytesPerRow = K / 256 * 210;
            int rowBase = n * bytesPerRow;
            // Block-structured (same as the Q4_K GEMV): decode the block's fp16 d ONCE per 256-block instead
            // of per element (Pathology #3); each thread owns 256/G=4 elements per block, same coalesced access.
            int numBlocks = K / 256;
            int perThread = 256 / GemvGroupSize;
            for (int blk = 0; blk < numBlocks; blk++)
            {
                int sbOff = rowBase + blk * 210;
                float d = HalfToFloatFinite(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
                int kBase = blk * 256;
                for (int sub = 0; sub < perThread; sub++)
                {
                    int r = tid + sub * GemvGroupSize;
                    partial = float.MultiplyAddEstimate(input[kBase + r], DecodeQ6KScaled(w, sbOff, r, d), partial);
                }
            }
        }
        sh[tid] = partial;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        if (tid == 0 && n < N) output[n] = sh[0];
    }

    /// <summary>Decode element <paramref name="r"/> (0..255) within a Q6_K super-block at byte
    /// <paramref name="sbOff"/>, given the block's already-decoded fp16 <paramref name="d"/> (hoisted out of
    /// the per-element GEMV loop). Quant + sub-block scale math identical to <see cref="DecodeQ6KElement"/>.</summary>
    private static float DecodeQ6KScaled(ArrayView1D<int, Stride1D.Dense> w, int sbOff, int r, float d)
    {
        int half = r >> 7;
        int rh = r & 127;
        int variant = rh >> 5;
        int l = rh & 31;
        int qlBase = sbOff + 64 * half;
        int qhBase = sbOff + 128 + 32 * half;
        int scBase = sbOff + 192 + 8 * half;
        int qlByte = ReadByte(w, qlBase + l + (variant & 1) * 32);
        int qh = ReadByte(w, qhBase + l);
        int isHigh = variant >> 1;
        int qlNib = isHigh == 1 ? (qlByte >> 4) : (qlByte & 0xF);
        int qhBits = (qh >> (2 * variant)) & 3;
        int q = (qlNib | (qhBits << 4)) - 32;
        int sc = SignExtend8(ReadByte(w, scBase + (l >> 4) + 2 * variant));
        return d * sc * q;
    }

    /// <summary>Decode element <paramref name="col"/> of a Q6_K-quantized row whose blocks start at
    /// byte <paramref name="rowByteBase"/>. The single-element inverse of the FusedDequantQ6_KImpl block
    /// layout (210B/256: [ql:128][qh:64][scales:16×int8][d:fp16@208], two 128-elem halves). Used by the
    /// M==1 GEMV. PURE INTEGER ARITHMETIC + the branchless HalfToFloatFinite (no branches/selects), same
    /// WebGL-emitter discipline as DecodeQ4KElement.</summary>
    /// <summary>
    /// Four consecutive Q6_K values (col a multiple of 4: one variant, one scale): d and the scale are read once. Each value is
    /// <c>(d * sc) * q</c>, the same expression and order as <see cref="DecodeQ6KElement"/>: bit-identical. Super-blocks are 210 bytes (2-byte
    /// aligned), so the quant bytes are read one by one.
    /// </summary>
    internal static void DecodeQ6KRun4(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col, out float v0, out float v1, out float v2, out float v3)
    {
        int sbOff = rowByteBase + (col >> 8) * 210;
        int r = col & 255;
        int half = r >> 7, rh = r & 127, variant = rh >> 5, l = rh & 31;
        int qlB = sbOff + 64 * half + l + (variant & 1) * 32;
        int qhB = sbOff + 128 + 32 * half + l;
        int isHigh = variant >> 1, qsh = 2 * variant;
        int sc = SignExtend8(ReadByte(w, sbOff + 192 + 8 * half + (l >> 4) + 2 * variant));
        float d = HalfToFloatFinite(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
        float ds = d * sc;
        int b0 = ReadByte(w, qlB), b1 = ReadByte(w, qlB + 1), b2 = ReadByte(w, qlB + 2), b3 = ReadByte(w, qlB + 3);
        int h0 = ReadByte(w, qhB), h1 = ReadByte(w, qhB + 1), h2 = ReadByte(w, qhB + 2), h3 = ReadByte(w, qhB + 3);
        v0 = ds * (((isHigh == 1 ? b0 >> 4 : b0 & 0xF) | (((h0 >> qsh) & 3) << 4)) - 32);
        v1 = ds * (((isHigh == 1 ? b1 >> 4 : b1 & 0xF) | (((h1 >> qsh) & 3) << 4)) - 32);
        v2 = ds * (((isHigh == 1 ? b2 >> 4 : b2 & 0xF) | (((h2 >> qsh) & 3) << 4)) - 32);
        v3 = ds * (((isHigh == 1 ? b3 >> 4 : b3 & 0xF) | (((h3 >> qsh) & 3) << 4)) - 32);
    }

    /// <summary>Q5_K value <paramref name="col"/> of the row at byte <paramref name="rowByteBase"/>: 176 B/256 = [d, dmin: fp16][12 packed scale bytes, as Q4_K]
    /// [32 high-bit bytes][128 nibble bytes]. Sub-block j (32 values): nibbles as Q4_K, bit 4 of lane l = bit j of high-bit byte l (ggml dequantize_row_q5_K).
    /// Integer arithmetic only, no branch or select, like <see cref="DecodeQ4KElement"/>.</summary>
    internal static float DecodeQ5KElement(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int sbOff = rowByteBase + (col >> 8) * 176;
        int r = col & 255, j = r >> 5, l = r & 31;
        float d = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
        float dmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
        int scOff = sbOff + 4;
        int lowBit = ((j - 4) >> 31) & 1, hiBit = 1 - lowBit;   // get_scale_min_k4, see DecodeQ4KElement
        int bj = ReadByte(w, scOff + j), bj4 = ReadByte(w, scOff + j + 4), bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
        int sc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
        int mn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
        int nibble = (ReadByte(w, sbOff + 48 + 32 * (j >> 1) + l) >> (4 * (j & 1))) & 0xF;
        int high = (ReadByte(w, sbOff + 16 + l) >> j) & 1;
        return d * sc * (nibble | (high << 4)) - dmin * mn;
    }

    internal static float DecodeQ6KElement(
        ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int sbOff = rowByteBase + (col >> 8) * 210;
        int r = col & 255;
        int half = r >> 7;           // 0 or 1 (which 128-element half)
        int rh = r & 127;            // 0..127 within the half
        int variant = rh >> 5;       // 0..3 -> el l / l+32 / l+64 / l+96
        int l = rh & 31;             // 0..31

        int qlBase = sbOff + 64 * half;
        int qhBase = sbOff + 128 + 32 * half;
        int scBase = sbOff + 192 + 8 * half;

        // ql index: variant 0,2 use byte l; variant 1,3 use byte l+32.
        int qlByte = ReadByte(w, qlBase + l + (variant & 1) * 32);
        int qh = ReadByte(w, qhBase + l);
        // nibble: variant 0,1 -> low nibble; variant 2,3 -> high nibble.
        int isHigh = variant >> 1;
        int qlNib = isHigh == 1 ? (qlByte >> 4) : (qlByte & 0xF);
        // qh bits: variant v -> bits 2v..2v+1.
        int qhBits = (qh >> (2 * variant)) & 3;
        int q = ((qlNib | (qhBits << 4)) - 32);

        int sc = SignExtend8(ReadByte(w, scBase + (l >> 4) + 2 * variant));
        float d = HalfToFloatFinite(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
        return d * sc * q;
    }

    // ── multi-row GEMV (M = 2..8): the GEMV's group-per-column shape with each decoded weight multiplied into M rows ──
    /// <summary>A/B: <see cref="Forward"/> takes <see cref="ForwardRows"/> for 2..<see cref="RowsMax"/> rows too, not for one only (env GGUF_FEW_ROWS=0).</summary>
    public static bool FewRows = Environment.GetEnvironmentVariable("GGUF_FEW_ROWS") != "0";
    /// <summary>
    /// Up to how many rows <see cref="Forward"/> takes in groups of <see cref="RowsMax"/> on <see cref="ForwardRows"/>' kernels where no tensor cores do it: each group reads all weights once, but in whole words. null = what is faster
    /// for Q4_K and Q6_K on the device (<see cref="RowGroupsOn"/>), 63 on the CPU accelerator, which has no tiled product; nothing for other types and on WebGPU. A number holds for every type that has such a kernel, on WebGPU too;
    /// 0 = never (env GGUF_ROW_GROUPS).
    /// </summary>
    public static int? RowGroupsTo = int.TryParse(Environment.GetEnvironmentVariable("GGUF_ROW_GROUPS"), out int rowGroups) ? rowGroups : null;
    /// <summary>
    /// <see cref="RowGroupsTo"/> without a number on a device that has the tiled product, which costs the same for 9 rows as for 32. The chip decides. MEASURED 2026-12-26, prompts of Llama 3.2 1B and LFM2 1.2B in Q4_K_M: an Intel
    /// HD 620 takes 50 ms a row in groups and 2,850 ms for a tile; a GeForce 940MX 53 ms a row on CUDA and 1,070 ms for a tile (equal at 20 rows), and on OpenCL, where another kernel reads the rows, 118 and 1,092 ms (equal at 9).
    /// Not measured on a chip of AMD.
    /// </summary>
    internal static int RowGroupsOn(Accelerator accelerator) => accelerator is global::ILGPU.Runtime.OpenCL.CLAccelerator card
        ? card.Vendor switch { global::ILGPU.Runtime.OpenCL.CLDeviceVendor.Intel => RB_TILE - 1, global::ILGPU.Runtime.OpenCL.CLDeviceVendor.Nvidia => 0, _ => 2 * RowsMax } : 20;
    // Rows behind whole tiles of 64: another tile costs what 54 of them cost in groups (the Intel HD 620, whose tiled product for fewer than 64 rows is slower still)
    private const int RestMost = 48;
    /// <summary>The most rows <see cref="ForwardRows"/> takes.</summary>
    public const int RowsMax = 8;
    private readonly Dictionary<(int M, int K, int N, int T), MemoryBuffer1D<int, Stride1D.Dense>> _rowsParams = new();
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvRows;

    /// <summary>
    /// input [M, K] x weight (raw GGUF blocks) -> output [M, N] for a few rows (M &lt;= <see cref="RowsMax"/>): one group of 64 threads per output column walks its weight row
    /// once, coalesced, and multiplies each decoded weight into all M rows (batched decoding: M sequences, one token each, read every weight once a step). The general kernel
    /// <see cref="Forward"/> uses for M &gt; 1 streams the whole weight row once per output element. Any block type <see cref="Supports"/>; barriers only in the reduction, so
    /// it also suits WebGPU's uniformity rule (not WebGL: no shared memory).
    /// </summary>
    public void ForwardRows(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
        => ForwardRows(input, weightQuant, output, M, K, N, type, null);

    /// <summary>ForwardRows with the input's q8_1 form when its producer wrote one (<see cref="Int8ActFor"/>); used only on the int8-activation route, ignored elsewhere.</summary>
    /// <param name="row">Names the input within this run of a graph, so that matrices with one input share what is made of it (<see cref="PackedInput"/>).</param>
    public void ForwardRows(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, Q8Act? pre, string? row = null)
    {
        if (M == 1 && type == GGMLType.Q6_K && Int8ActGemv && TryRowQ6Dp4aSplit(input, weightQuant, output, K, N, pre)) return;
        if (M < 1 || M > RowsMax) throw new ArgumentOutOfRangeException(nameof(M), $"1..{RowsMax}");
        if (!Accepts(type)) throw new NotSupportedException($"ForwardRows: {type}");
        if (RoundsInputs(type)) { input = WithRoundedInput(input, (long)M * K, type); row = null; }
        if (TryTokensAlike(input, weightQuant, output, M, K, N, type, row)) return;
        if (IsIQ(type) || RowsInParts(input, M, N, type)) { Forward(input, weightQuant, output, M, K, N, type); return; }
        if (_accelerator.AcceleratorType == AcceleratorType.WebGL) { Forward(input, weightQuant, output, M, K, N, type); return; }
        // int8 activations (Int8ActGemv) are asked for by name and written by the producers before: one row of Q4_K then runs on its own kernel below
        bool int8 = M == 1 && type == GGMLType.Q4_K && Int8ActGemv && Q4KVec && K % 256 == 0 && (Q4KVecShuffle ?? _accelerator.AcceleratorType == AcceleratorType.Cuda) && CanShuffle32 && CudaCaps.Dp4a(_accelerator);
        if (M > 1 && type == GGMLType.Q4_0 && TryTokensQ40(input, weightQuant, output, M, K, N, row)) return;
        if (!int8 && !ForceGenericRows && TryTokenRows(input, weightQuant, output, M, K, N, type)) return;
        if (M == 1 && type == GGMLType.Q4_0 && !RowsAlike && !ForceGenericRows && ShapedRows == null && TryPackedRowQ40(input, weightQuant, output, K, N, row)) return;
        if (M == 1 && TryShaped16(input, weightQuant, output, K, N, type)) return;
        if (!int8 && TakesShaped(type, M, K, N) && (M == 1 ? TryShapedRow(input, weightQuant, output, K, N, type) : TryShapedRows(input, weightQuant, output, M, K, N, type))) return;
        int code = TypeCode(type);
        if (!_rowsParams.TryGetValue((M, K, N, code), out var pb)) { pb = _accelerator.Allocate1D(new[] { M, K, N, code }); _rowsParams[(M, K, N, code)] = pb; }
        // Each path in a method of its own: a page translates the one it uses, not all of them (one method of it all blocked the page for 0.5 s, see Forward).
        if (!ForceGenericRows && (M == 1
            ? type switch
            {
                GGMLType.Q8_0G => TryRowQ8G(input, weightQuant, output, K, N, pb.View),
                GGMLType.F16 => TryRowF16(input, weightQuant, output, K, N, pb.View),
                GGMLType.Q6_K => TryRowQ6K(input, weightQuant, output, K, N, pb.View),
                GGMLType.Q8_0 => TryRowQ80(input, weightQuant, output, K, N, pb.View),
                GGMLType.Q4_K => TryRowQ4K(input, weightQuant, output, K, N, pre, row, pb.View),
                _ => false,
            }
            : type == GGMLType.Q4_K ? TryRowsQ4K(input, weightQuant, output, M, K, N, pb.View) : type == GGMLType.Q6_K && TryRowsQ6K(input, weightQuant, output, M, K, N, pb.View))) return;
        var kernel = ForceGenericRows ? null : type switch
        {
            GGMLType.Q8_0 => _gemvRowsQ8_0 ??= LoadRows(GemvRowsQ8_0Impl),
            GGMLType.Q8_0G => _gemvRowsQ8G ??= LoadRows(GemvRowsQ8_0GImpl),
            GGMLType.Q4_K => _gemvRowsQ4_K ??= LoadRows(GemvRowsQ4_KImpl),
            GGMLType.Q5_K => _gemvRowsQ5_K ??= LoadRows(GemvRowsQ5_KImpl),
            GGMLType.Q6_K => _gemvRowsQ6_K ??= LoadRows(GemvRowsQ6_KImpl),
            _ => null,
        };
        LastRowsKernel = kernel == null ? "per-element" : $"rows-{type}";
        kernel ??= _gemvRows ??= LoadRows(GemvRowsImpl);
        kernel(new KernelConfig(N, GemvGroupSize), input, weightQuant.Cast<byte, int>(), output, pb.View);
    }

    /// <summary>One row of Q6_K with int8 activations, the split form (opt-in).</summary>
    private bool TryRowQ6Dp4aSplit(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int K, int N, Q8Act? pre)
    {
        if (Int8ActQ6 && !ForceGenericRows && K % 256 == 0 && N <= Q6SplitMaxN && Q6VecSplit != false && CanShuffle32 && CudaCaps.Dp4a(_accelerator)
            && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 3) == 0)
        {
            const int M = 1; int code6 = TypeCode(GGMLType.Q6_K);
            if (!_rowsParams.TryGetValue((M, K, N, code6), out var pb6)) { pb6 = _accelerator.Allocate1D(new[] { M, K, N, code6 }); _rowsParams[(M, K, N, code6)] = pb6; }
            bool fused6 = Q8Input(input, K, pre, out var qs6, out var ds6);
            _gemvQ6Dp4aSplit ??= _accelerator.LoadStreamKernel<ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ6_KDp4aSplitImpl);
            _gemvQ6Dp4aSplit(new KernelConfig((N + Q8VecRows - 1) / Q8VecRows, Q6SplitWarps * 32), qs6.SubView(0, K).Cast<byte, int>(), ds6, weightQuant.Cast<byte, int>(), output, pb6.View);
            LastRowsKernel = "q6k-dp4a-split" + (fused6 ? "-pre" : "");
            return true;
        }
        return false;
    }

    /// <summary>One row of Q8_0G in 16-byte loads.</summary>
    private bool TryRowQ8G(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int K, int N, ArrayView1D<int, Stride1D.Dense> pars)
    {
        if ((((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 15) == 0)
        {
            _gemvQ8GVec ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ8_0GVecImpl);
            _gemvQ8GVec(new KernelConfig((N + Q8VecCols * Q8VecRows - 1) / (Q8VecCols * Q8VecRows), Q8VecCols * 32),
                input.SubView(0, (long)K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.BaseView.Cast<W16>(), output, pars);
            LastRowsKernel = "q8g-vec";
            return true;
        }
        return false;
    }

    /// <summary>One row of F16 in 16-byte loads.</summary>
    private bool TryRowF16(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int K, int N, ArrayView1D<int, Stride1D.Dense> pars)
    {
        if (F16Vec && K % 8 == 0
            && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 15) == 0)
        {
            if ((F16VecRows1 ?? _accelerator.AcceleratorType == AcceleratorType.Cuda) && CanShuffle32)
            {
                _gemvF16Vec1 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvF16VecShuffle1Impl);
                _gemvF16Vec1(new KernelConfig((N + Q8VecCols - 1) / Q8VecCols, Q8VecCols * 32),
                    input.SubView(0, (long)K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.BaseView.Cast<W16>(), output, pars);
                LastRowsKernel = "f16-vec-1";
                return true;
            }
            _gemvF16Vec ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvF16VecImpl);
            _gemvF16Vec(new KernelConfig((N + Q8VecCols * Q8VecRows - 1) / (Q8VecCols * Q8VecRows), Q8VecCols * 32),
                input.SubView(0, (long)K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.BaseView.Cast<W16>(), output, pars);
            LastRowsKernel = "f16-vec";
            return true;
        }
        return false;
    }

    /// <summary>One row of Q6_K in 16-byte loads.</summary>
    private bool TryRowQ6K(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int K, int N, ArrayView1D<int, Stride1D.Dense> pars)
    {
        if (Q6Vec && (_accelerator.AcceleratorType != AcceleratorType.WebGPU || Q6VecWebGPU) && K % 256 == 0
            && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 3) == 0)
        {
            if ((Q6VecSplit ?? _accelerator.AcceleratorType == AcceleratorType.Cuda) && N <= Q6SplitMaxN && CanShuffle32)
            {
                _gemvQ6VecSplit ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ6_KVecSplitImpl);
                _gemvQ6VecSplit(new KernelConfig((N + Q8VecRows - 1) / Q8VecRows, Q6SplitWarps * 32),
                    input.SubView(0, (long)K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.Cast<byte, int>(), output, pars);
                LastRowsKernel = "q6k-vec-split";
                return true;
            }
            _gemvQ6Vec ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ6_KVecImpl);
            _gemvQ6Vec(new KernelConfig((N + Q8VecCols * Q8VecRows - 1) / (Q8VecCols * Q8VecRows), Q8VecCols * 32),
                input.SubView(0, (long)K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.Cast<byte, int>(), output, pars);
            LastRowsKernel = "q6k-vec";
            return true;
        }
        return false;
    }

    /// <summary>One row of Q8_0 in 16-byte loads.</summary>
    private bool TryRowQ80(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int K, int N, ArrayView1D<int, Stride1D.Dense> pars)
    {
        if (Q8Vec && (_accelerator.AcceleratorType != AcceleratorType.WebGPU || Q8VecWebGPU) && K % 64 == 0
            && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 3) == 0)
        {
            _gemvQ8Vec ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ8_0VecImpl);
            _gemvQ8Vec(new KernelConfig((N + Q8VecCols * Q8VecRows - 1) / (Q8VecCols * Q8VecRows), Q8VecCols * 32),
                input.SubView(0, (long)K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.Cast<byte, int>(), output, pars);
            LastRowsKernel = "q8-vec";
            return true;
        }
        return false;
    }

    /// <summary>One row of Q4_K in 16-byte loads.</summary>
    private bool TryRowQ4K(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int K, int N, Q8Act? pre, string? row, ArrayView1D<int, Stride1D.Dense> pars)
    {
        if (Q4KVec && K % 256 == 0
            && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 15) == 0)
        {
            if (!Int8ActGemv && !RowsAlike && (TryPackedRow(input, weightQuant, output, K, N, row) || TryEvenRow(input, weightQuant, output, K, N, Row16Way is 4 or 8) || TryRow16(input, weightQuant, output, K, N))) return true;
            bool shuffle = (Q4KVecShuffle ?? _accelerator.AcceleratorType == AcceleratorType.Cuda) && CanShuffle32;
            if (Int8ActGemv && shuffle && CudaCaps.Dp4a(_accelerator))
            {
                bool fused = Q8Input(input, K, pre, out var qs, out var ds);
                _gemvQ4KDp4aVec ??= _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ4_KDp4aVecImpl);
                _gemvQ4KDp4aVec(new KernelConfig((N + Q4KVecCols * Q4KVecRows - 1) / (Q4KVecCols * Q4KVecRows), Q4KVecCols * 32),
                    qs.SubView(0, K).BaseView.Cast<W16>(), ds, weightQuant.BaseView.Cast<W16>(), output, pars);
                LastRowsKernel = fused ? "q4k-dp4a-vec-pre" : "q4k-dp4a-vec";
                return true;
            }
            var q4k = shuffle
                ? _gemvQ4KVecShuffle ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ4_KVecShuffleImpl)
                : _gemvQ4KVec ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvQ4_KVecImpl);
            q4k(new KernelConfig((N + Q4KVecCols * Q4KVecRows - 1) / (Q4KVecCols * Q4KVecRows), Q4KVecCols * 32),
                input.SubView(0, (long)K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.BaseView.Cast<W16>(), output, pars);
            LastRowsKernel = shuffle ? "q4k-vec-shuffle" : "q4k-vec";
            return true;
        }
        return false;
    }

    /// <summary>A few rows of Q4_K: the tensor cores (opt-in), or the 16-byte loads.</summary>
    private bool TryRowsQ4K(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, ArrayView1D<int, Stride1D.Dense> pars)
    {
        if (MmvTensorCores && (MmvOnlyN == 0 || MmvOnlyN == N) && K % 256 == 0 && CudaCaps.TensorCores(_accelerator)
            && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 15) == 0)
        {
            // few rows on the tensor cores: a weight decoded once for all rows (MmvKQuant)
            long hw = 8L * K / 2, nbk = 8L * K / 32;
            var hiB = GrowScratch(ref _mmvHi, hw); var loB = GrowScratch(ref _mmvLo, hw); var sumB = GrowScratch(ref _mmvSums, nbk); var sclB = GrowScratch(ref _mmvScl, nbk);
            var sums = sumB.View.SubView(0, nbk).Cast<uint, float>(); var scl = sclB.View.SubView(0, nbk).Cast<uint, float>();
            _mmvSplit ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(MmvKQuant.SplitImpl);
            _mmvSplit((int)hw, input.SubView(0, (long)M * K), hiB.View.SubView(0, hw), loB.View.SubView(0, hw), sums, scl, M, K);
            _mmvQ4K ??= _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmvKQuant.Q4KImpl);
            _mmvQ4K(new KernelConfig((N + MmvKQuant.Cols - 1) / MmvKQuant.Cols, MmvKQuant.WarpsFor(N, K) * 32), weightQuant.BaseView.Cast<W16>(),
                hiB.View.SubView(0, hw).BaseView.Cast<W16>(), loB.View.SubView(0, hw).BaseView.Cast<W16>(), sums, scl, output, M, K, N);
            LastRowsKernel = "q4k-mmv-tc";
            return true;
        }
        if (Q4KVec && RowsVec && K % 256 == 0 && (Q4KVecShuffle ?? _accelerator.AcceleratorType == AcceleratorType.Cuda) && CanShuffle32
            && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 15) == 0)
        {
            _gemvRowsQ4KVec ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvRowsQ4_KVecImpl);
            _gemvRowsQ4KVec(new KernelConfig((N + Q4KVecCols * Q4KVecRows - 1) / (Q4KVecCols * Q4KVecRows), Q4KVecCols * 32),
                input.SubView(0, (long)M * K).BaseView.Cast<Vec4LoadMatMul.F4>(), weightQuant.BaseView.Cast<W16>(), output, pars);
            LastRowsKernel = "q4k-vec-rows";
            return true;
        }
        return false;
    }

    /// <summary>A few rows of Q6_K: the tensor cores (opt-in), or the split form.</summary>
    private bool TryRowsQ6K(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weightQuant, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, ArrayView1D<int, Stride1D.Dense> pars)
    {
        if (MmvTensorCores && (MmvOnlyN == 0 || MmvOnlyN == N) && K % 256 == 0 && CudaCaps.TensorCores(_accelerator)
            && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 3) == 0)
        {
            long hw = 8L * K / 2, nbk = 8L * K / 32;
            var hiB = GrowScratch(ref _mmvHi, hw); var loB = GrowScratch(ref _mmvLo, hw); var sumB = GrowScratch(ref _mmvSums, nbk); var sclB = GrowScratch(ref _mmvScl, nbk);
            var scl = sclB.View.SubView(0, nbk).Cast<uint, float>();
            _mmvSplit ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(MmvKQuant.SplitImpl);
            _mmvSplit((int)hw, input.SubView(0, (long)M * K), hiB.View.SubView(0, hw), loB.View.SubView(0, hw), sumB.View.SubView(0, nbk).Cast<uint, float>(), scl, M, K);
            _mmvQ6K ??= _accelerator.LoadStreamKernel<ArrayView1D<int, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MmvKQuant.Q6KImpl);
            _mmvQ6K(new KernelConfig((N + MmvKQuant.Cols - 1) / MmvKQuant.Cols, MmvKQuant.WarpsForQ6(K) * 32), weightQuant.Cast<byte, int>(),
                hiB.View.SubView(0, hw), loB.View.SubView(0, hw), scl, output, M, K, N);
            LastRowsKernel = "q6k-mmv-tc";
            return true;
        }
        // Q6_K: the split shapes only (ffn_down, v); a rows version of the plain kernel (the LM head) was SLOWER than the word-wise one at 4 rows (3.31 -> 3.87 ms)
        if (Q6Vec && RowsVec && _accelerator.AcceleratorType == AcceleratorType.Cuda && K % 256 == 0
            && (Q6VecSplit ?? true) && N <= Q6SplitMaxN && CanShuffle32
            && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weightQuant.BaseView).IndexInBytes & 3) == 0)
        {
            _gemvRowsQ6Split ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GemvRowsQ6_KVecSplitImpl);
            _gemvRowsQ6Split(new KernelConfig((N + Q8VecRows - 1) / Q8VecRows, Q6SplitWarps * 32), input.SubView(0, (long)M * K).BaseView.Cast<Vec4LoadMatMul.F4>(),
                weightQuant.Cast<byte, int>(), output, pars);
            LastRowsKernel = "q6k-vec-split-rows";
            return true;
        }
        return false;
    }

    /// <summary>
    /// M = 2..<see cref="RowsMax"/> Q4_K rows on <c>GemvRowsQ4_KVecImpl</c> (the one-row vector kernel's layout, rows in an inner loop, each row bit-identical
    /// to the one-row kernel) where the one-row shuffle kernel runs (CUDA by default). Env GGUF_ROWS_VEC=0 is the A/B (the word-wise rows kernel).
    /// </summary>
    public static bool RowsVec = Environment.GetEnvironmentVariable("GGUF_ROWS_VEC") != "0";
    /// <summary>
    /// M = 2..<see cref="RowsMax"/> Q4_K rows on the tensor cores (<see cref="MmvKQuant"/>, CUDA sm_80+): the weights decoded once for every row, at the float
    /// kernels' accuracy (exact nibbles, activations split hi + lo). Env GGUF_MMV_TC=0 is the A/B.
    /// </summary>
    public static bool MmvTensorCores = Environment.GetEnvironmentVariable("GGUF_MMV_TC") != "0";
    /// <summary>Diagnostics: <see cref="MmvTensorCores"/> only for products N outputs wide (0 = all), to bisect a model's matrices.</summary>
    public static int MmvOnlyN;
    /// <summary>Tuning (benchmarks): <see cref="MmvTensorCores"/>' warps a group, 1..8, 0 = chosen from the grid size (env GGUF_MMV_WARPS).</summary>
    public static int MmvForceWarps { get => MmvKQuant.ForceWarps; set => MmvKQuant.ForceWarps = value; }
    private MemoryBuffer1D<uint, Stride1D.Dense>? _mmvHi, _mmvLo, _mmvSums, _mmvScl;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _mmvSplit;
    private Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _mmvQ4K;
    private Action<KernelConfig, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _mmvQ6K;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvRowsQ4KVec;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvRowsQ6Split;
    /// <summary>A/B switch (env GGUF_GEMV_ROWS_GENERIC=1): <see cref="ForwardRows"/> on its per-element kernel for every type instead of the word-wise Q8_0 / Q4_K / Q6_K ones.</summary>
    public static bool ForceGenericRows = Environment.GetEnvironmentVariable("GGUF_GEMV_ROWS_GENERIC") == "1";
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvRowsQ8_0, _gemvRowsQ4_K, _gemvRowsQ5_K, _gemvRowsQ6_K, _gemvRowsQ8G;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvQ8GVec;
    private Action<Index1D, ArrayView<ushort>, ArrayView<W16>, int, int>? _deqQ8G;
    private Action<KernelConfig, ArrayView1D<int, Stride1D.Dense>, int>? _repackQ8G;
    /// <summary>The kernel <see cref="ForwardRows"/> last launched ("q4k-vec", "rows-Q4_K", "per-element", ...): tests check the route they mean to cover was taken.</summary>
    public string LastRowsKernel { get; private set; } = "";
    /// <summary>
    /// One Q4_K row (M = 1, a decode step) on <see cref="GemvQ4_KVecImpl"/>: 128-bit loads, a lane per t-unit, four outputs a warp sharing the lane's inputs. Needs
    /// 16-byte-aligned input and weight views (else the word-wise kernel). MEASURED 2026-11-02 RTX 4070 CUDA, llama3.1:8b shapes: 411-460 GB/s against the word-wise
    /// kernel's 135-144 (float, not the int8-activation dp4a kernel's approximation). Default on; GGUF_Q4K_VEC=0 is the A/B.
    /// </summary>
    public static bool Q4KVec = Environment.GetEnvironmentVariable("GGUF_Q4K_VEC") != "0";
    private const int Q4KVecCols = 2;      // warps a group holds: 32 lanes each
    private const int Q4KVecRows = 4;      // outputs a warp computes: each lane's inputs are read once for all of them
    // MEASURED 2026-11-09 (nsys, RTX 4070, qwen3:1.7b Q4_K_M captured decode, shuffle path): 2 outputs a warp (twice the warps) is SLOWER - 13.42 -> 16.37 us
    // (2048 rows), 14.70 -> 14.18 (3072), 39.00 -> 43.52 (12288), decode -4.5%: the input re-reads cost more than the extra warps win. The small decode GEMVs
    // are bound by a fixed per-kernel cost (ramp-up, tail, graph-node launch: 3072 rows take ~14 us where streaming alone would be ~8), not by warp count.
    // MEASURED 2026-11-09 the other way (nsys, same model, an 8-outputs-a-warp shuffle kernel, bit-identical: each lane's 16 input loads serving 8 rows):
    // 12288 rows 39.26 -> 41.86 us, 2048 (o / ffn_down) 13.45 -> 17.17, only 3072 (q+k) 14.84 -> 13.45. No size threshold separates the winner, so
    // the kernel was not kept: fewer, longer warps lose the latency hiding the input reuse would buy.
    // ncu 2026-11-09 (RTX 4070, captured decode; registers / theoretical occupancy / us for the 3072 / 2048 / 12288-row GEMVs): shuffle kernel
    // 128 / 33% / 16.3, 10.3, 40.6 (q+k runs 1.04 waves). Row loop outside the input halves (8 live float4): 48 / 83% / 19.2, 14.0, 63.5 - SLOWER.
    // KernelSpecialization(64, 9 groups an SM): 96 / 42% / 14.8, 11.3, 45.3 - only q+k gains, net worse. No spills. The kernel is load/store and
    // issue bound: a lane moves 256 B of input (L1) per t-unit against 192 B of weights for its four rows, so re-reading inputs costs more than
    // occupancy wins. Not adopted. (int8 activations + dp4a would cut that traffic but rounds the activations: not done, accuracy first.)
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvQ4KVec, _gemvQ4KVecShuffle;
    /// <summary>
    /// <see cref="Q4KVec"/> with the warp's sums reduced by Warp.ShuffleXor instead of shared memory + six group barriers (where <see cref="CanShuffle32"/>).
    /// null (default) = on for CUDA, off elsewhere until measured there; env GGUF_Q4K_VEC_SHUFFLE=0 / 1 forces it. MEASURED 2026-11-09 (nsys, RTX 4070,
    /// qwen3:1.7b Q4_K_M captured decode, interleaved): per GEMV 13.91 -> 13.47 us (2048 rows), 15.75 -> 14.86 (3072), 40.61 -> 39.39 (12288); decode
    /// +1-1.5% (190.8 / 190.2 -> 192.9 / 191.7 tok/s short, 158.5 / 158.9 -> 161.1 / 160.3 long).
    /// </summary>
    public static bool? Q4KVecShuffle = Environment.GetEnvironmentVariable("GGUF_Q4K_VEC_SHUFFLE") switch { "0" => false, "1" => true, _ => null };
    /// <summary>
    /// Warp.ShuffleXor compiles and every warp is a whole number of aligned 32-lane groups. WarpSize alone is not enough: NVIDIA's OpenCL reports 32 but has
    /// no subgroup shuffle extension (the kernel fails to compile: "Subgroup shuffle requires SubGroupShuffle capability"). The gated kernels use only
    /// lane = tid &amp; 31 / wid = tid &gt;&gt; 5 and xor offsets up to 16 (never Warp.WarpSize or Warp.LaneIdx), so a 64-wide subgroup (AMD GCN on WebGPU:
    /// an RX 590 reports 64/64, and SpawnDev.ILGPU 5.4.56+ makes WarpSize 64 there) runs them as two 32-lane halves; the exact-width check refused it.
    /// </summary>
    internal bool CanShuffle32 => global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffleLanes(_accelerator, 32);
    /// <summary>
    /// One Q8_0 row (M = 1, a decode step) on <see cref="GemvQ8_0VecImpl"/>: a warp per <see cref="Q8VecRows"/> outputs, a lane per pair of blocks (64 values,
    /// 68 bytes: 17 aligned 32-bit loads, no word read twice), its 64 inputs read once (sixteen float4 loads) for all the warp's outputs. Needs K a multiple of
    /// 64, a 16-byte-aligned input and a 4-byte-aligned weight view (else the word-wise kernel). Default on; GGUF_Q8_VEC=0 is the A/B.
    /// </summary>
    public static bool Q8Vec = Environment.GetEnvironmentVariable("GGUF_Q8_VEC") != "0";
    /// <summary>
    /// <see cref="Q8Vec"/> on WebGPU too. Off: MEASURED 2026-11-05 (Chrome, RTX 4070, Qwen3-1.7B Q8_0 decode, captured steps) the word-wise kernel is faster there,
    /// 128.3 against 116.6 tok/s (Dawn's shader compiler already makes the word-wise kernel fast; on CUDA the vector kernel is the win).
    /// </summary>
    public static bool Q8VecWebGPU;
    /// <summary>
    /// One F16 row (M = 1) on <see cref="GemvF16VecImpl"/>: a lane per 8 values (one 16-byte weight load per output, two float4 input loads shared by four
    /// outputs a warp). Needs K a multiple of 8 and 16-byte-aligned views. MEASURED 2026-11-06 before it (Nsight, RTX 4070, Ollama's qwen3:1.7b Q8_0, whose
    /// attn_v is F16): the per-element kernel at ~150 GB/s, 0.78 ms of a 6.5 ms decode token. GGUF_F16_VEC=0 is the A/B.
    /// </summary>
    public static bool F16Vec = Environment.GetEnvironmentVariable("GGUF_F16_VEC") != "0";
    /// <summary>
    /// One Q6_K row (M = 1) on <see cref="GemvQ6_KVecImpl"/>: a lane per 16 values of a super-block half (three words: low nibbles of l..l+3 and l+32..l+35,
    /// high bits of l..l+3), its 16 inputs (four float4 loads) shared by four outputs a warp. Q4_K_M files keep ffn_down and the LM head in Q6_K, and the
    /// word-wise kernel (a group per output) is the design that held Q8_0 at ~200 GB/s on the RTX 4070. Needs K a multiple of 256, a 16-byte-aligned input
    /// and a 4-byte-aligned weight view. GGUF_Q6_VEC=0 is the A/B; on WebGPU only with <see cref="Q6VecWebGPU"/> until measured there.
    /// </summary>
    public static bool Q6Vec = Environment.GetEnvironmentVariable("GGUF_Q6_VEC") != "0";
    /// <summary><see cref="Q6Vec"/> on WebGPU too (off until measured there: Q8Vec was slower on WebGPU than the word-wise kernel).</summary>
    public static bool Q6VecWebGPU;
    /// <summary>
    /// <see cref="Q6Vec"/> split along K over <see cref="Q6SplitWarps"/> warps a group (<c>GemvQ6_KVecSplitImpl</c>), for N &lt;= <see cref="Q6SplitMaxN"/> and where
    /// <see cref="CanShuffle32"/>. null (default) = on for CUDA, off elsewhere until measured; env GGUF_Q6_VEC_SPLIT=1 / 0 forces it. MEASURED 2026-11-09
    /// (nsys, RTX 4070, qwen3:1.7b Q4_K_M ffn_down 2048 x 6144): 41.55 -> 30.91 us a GEMV (249 -> 334 GB/s); the two-warp kernel ran 0.35 waves (ncu).
    /// </summary>
    public static bool? Q6VecSplit = Environment.GetEnvironmentVariable("GGUF_Q6_VEC_SPLIT") switch { "1" => true, "0" => false, _ => null };
    private const int Q6SplitWarps = 4;
    /// <summary>Largest N the split kernel takes (the LM head, N = vocab, already fills the GPU on the plain kernel).</summary>
    public static int Q6SplitMaxN = 8192;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvQ6VecSplit;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvQ6Vec;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvF16Vec, _gemvF16Vec1;
    /// <summary>
    /// <see cref="F16Vec"/> with ONE output a warp (<c>GemvF16VecShuffle1Impl</c>: 4x the warps, shuffle reduction; where <see cref="CanShuffle32"/>).
    /// null (default) = on for CUDA, off elsewhere until measured there; env GGUF_F16_VEC_ROWS=1 / 4 forces it. MEASURED 2026-11-09 (nsys, RTX 4070,
    /// qwen3:1.7b Q4_K_M captured decode, its F16 attn_v 1024 x 2048): 20.56 -> 10.83 us a GEMV (201 -> 387 GB/s).
    /// </summary>
    public static bool? F16VecRows1 = Environment.GetEnvironmentVariable("GGUF_F16_VEC_ROWS") switch { "1" => true, "4" => false, _ => null };
    private const int Q8VecCols = 2;       // warps a group holds
    private const int Q8VecRows = 4;       // outputs a warp computes
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gemvQ8Vec;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>> LoadRows(
        Action<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>> impl) =>
        _accelerator.LoadStreamKernel(impl);

    // ── word-wise multi-row GEMVs: a thread decodes a word's weights once (block scales read once per block, the fp16 exponent by bit construction, not a pow) and
    //    multiplies them into all M rows; the shared-memory reduction over the group is the per-element kernel's ──

    // fp16 bits -> float, exact: subnormals scaled, the exponent built in the float's bits (inf / nan do not occur in a block scale)
    internal static float HalfBits(int h)
    {
        int exp = (h >> 10) & 0x1F, man = h & 0x3FF;
        float r = exp == 0 ? man * (1f / 16777216f) : Interop.IntAsFloat((uint)(((exp + 112) << 23) | (man << 13)));
        return (h & 0x8000) != 0 ? -r : r;
    }
    // 16 bits at an even byte offset
    private static int ReadU16(ArrayView1D<int, Stride1D.Dense> w, int byteOff) => (w[byteOff >> 2] >> ((byteOff & 2) << 3)) & 0xFFFF;
    // 32 bits at an even byte offset (two words when it is not 4-aligned; the second index is clamped so an aligned read at the end stays in the buffer)
    private static int ReadWordAt(ArrayView1D<int, Stride1D.Dense> w, int byteOff)
    {
        int i = byteOff >> 2, s = (byteOff & 3) << 3;
        int lo = w[i], hi = w[Math.Min(i + 1, (int)w.Length - 1)];
        return s == 0 ? lo : (int)(((uint)lo >> s) | ((uint)hi << ((32 - s) & 31)));
    }
    private static float Dot4(ArrayView1D<float, Stride1D.Dense> x, int o, float w0, float w1, float w2, float w3) => x[o] * w0 + x[o + 1] * w1 + x[o + 2] * w2 + x[o + 3] * w3;

    // the group's per-thread row sums -> output[r, n] (rows 0..M-1)
    private static void ReduceRows(ArrayView1D<float, Stride1D.Dense> output, int M, int N, int n, int tid,
        float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7)
    {
        var sh = SharedMemory.Allocate<float>(GemvGroupSize * RowsMax);
        sh[tid] = a0; sh[GemvGroupSize + tid] = a1; sh[2 * GemvGroupSize + tid] = a2; sh[3 * GemvGroupSize + tid] = a3;
        sh[4 * GemvGroupSize + tid] = a4; sh[5 * GemvGroupSize + tid] = a5; sh[6 * GemvGroupSize + tid] = a6; sh[7 * GemvGroupSize + tid] = a7;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                for (int r = 0; r < M; r++) sh[r * GemvGroupSize + tid] += sh[r * GemvGroupSize + tid + stride];
            Group.Barrier();
        }
        if (tid < M && n < N) output[(long)tid * N + n] = sh[tid * GemvGroupSize];
    }

    // Q8_0 (34 B per 32: fp16 d, 32 int8): a thread per word (4 weights), neighbouring threads on neighbouring words, so the weight and the input reads coalesce
    private static void GemvRowsQ8_0Impl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int n = Grid.IdxX, tid = Group.IdxX;
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, a4 = 0f, a5 = 0f, a6 = 0f, a7 = 0f;
        if (n < N)
        {
            int rowBase = n * (K >> 5) * 34;
            for (int c = tid; c < (K >> 2); c += GemvGroupSize)
            {
                int bo = rowBase + (c >> 3) * 34;
                float d = HalfBits(ReadU16(w, bo));
                {
                    int q = ReadWordAt(w, bo + 2 + ((c & 7) << 2));
                    float w0 = d * ((q << 24) >> 24), w1 = d * ((q << 16) >> 24), w2 = d * ((q << 8) >> 24), w3 = d * (q >> 24);
                    int k = c << 2;
                    a0 += Dot4(input, k, w0, w1, w2, w3);
                    if (M > 1) a1 += Dot4(input, K + k, w0, w1, w2, w3);
                    if (M > 2) a2 += Dot4(input, 2 * K + k, w0, w1, w2, w3);
                    if (M > 3) a3 += Dot4(input, 3 * K + k, w0, w1, w2, w3);
                    if (M > 4) a4 += Dot4(input, 4 * K + k, w0, w1, w2, w3);
                    if (M > 5) a5 += Dot4(input, 5 * K + k, w0, w1, w2, w3);
                    if (M > 6) a6 += Dot4(input, 6 * K + k, w0, w1, w2, w3);
                    if (M > 7) a7 += Dot4(input, 7 * K + k, w0, w1, w2, w3);
                }
            }
        }
        ReduceRows(output, M, N, n, tid, a0, a1, a2, a3, a4, a5, a6, a7);
    }

    // q - 32 of four 6-bit values: byte lanes of lo (4 bits at shift ls) and hi (2 bits at shift hs) against an input quad
    private static float Q6x4(int lo, int ls, int hi, int hs, Vec4LoadMatMul.F4 x) =>
        x.A * ((((lo >> ls) & 0xF) | (((hi >> hs) & 3) << 4)) - 32) + x.B * ((((lo >> (ls + 8)) & 0xF) | (((hi >> (hs + 8)) & 3) << 4)) - 32)
      + x.C * ((((lo >> (ls + 16)) & 0xF) | (((hi >> (hs + 16)) & 3) << 4)) - 32) + x.D * ((((lo >> (ls + 24)) & 0xF) | (((hi >> (hs + 24)) & 3) << 4)) - 32);

    // one output's unit of a Q6_K super-block (at byte so: 128 B low nibbles, 64 B high bit pairs, 16 int8 scales, fp16 d) for half h, values l..l+3 of each
    // of its four 32-value groups: d * (s0 * sum(x (q - 32)) over l.., s2 over l+32.., s4 over l+64.., s6 over l+96..)
    private static float Q6Unit(ArrayView1D<int, Stride1D.Dense> w, int so, int h, int l,
        Vec4LoadMatMul.F4 x0, Vec4LoadMatMul.F4 x1, Vec4LoadMatMul.F4 x2, Vec4LoadMatMul.F4 x3)
    {
        float d = HalfBits(ReadU16(w, so + 208));
        int sc = so + 192 + 8 * h + (l >> 4);
        int qa = ReadWordAt(w, so + 64 * h + l), qb = ReadWordAt(w, so + 64 * h + l + 32), qh = ReadWordAt(w, so + 128 + 32 * h + l);
        // the four scales (bytes sc, sc + 2, sc + 4, sc + 6) from two word reads, sign-extended without a branch: the same ints as four ReadByte /
        // SignExtend8 (a load, a signed divide and modulo, and a branch each). MEASURED 2026-11-10 (ncu, RTX 4070, the qwen3:1.7b Q6_K LM head):
        // SM throughput 85.5% beside DRAM 80.9% - the head was issue-bound as much as memory-bound.
        int sa = ReadWordAt(w, sc), sb4 = ReadWordAt(w, sc + 4);
        int s0 = ((sa & 0xFF) ^ 0x80) - 0x80, s2 = (((sa >> 16) & 0xFF) ^ 0x80) - 0x80;
        int s4 = ((sb4 & 0xFF) ^ 0x80) - 0x80, s6 = (((sb4 >> 16) & 0xFF) ^ 0x80) - 0x80;
        return d * (s0 * Q6x4p(qa, 0, qh, 0, x0) + s2 * Q6x4p(qb, 0, qh, 2, x1) + s4 * Q6x4p(qa, 4, qh, 4, x2) + s6 * Q6x4p(qb, 4, qh, 6, x3));
    }
    // Q6x4 with the four 6-bit values assembled in one word (low nibbles | high bit pairs << 4, byte-wise: each byte 0..63, no carries between bytes) and
    // read out a byte at a time: the same four ints, so the same sum, in fewer instructions
    private static float Q6x4p(int lo, int ls, int hi, int hs, Vec4LoadMatMul.F4 x)
    {
        int q = ((lo >> ls) & 0x0F0F0F0F) | (((hi >> hs) & 0x03030303) << 4);
        return x.A * ((q & 0xFF) - 32) + x.B * (((q >> 8) & 0xFF) - 32) + x.C * (((q >> 16) & 0xFF) - 32) + x.D * (((q >> 24) & 0xFF) - 32);
    }

    // M = 1, Q6_K: a warp per Q8VecRows outputs, a lane per 16-value unit (u over 16 units a super-block: half h = (u >> 3) & 1, l = 4 (u & 7)); the
    // unit's 16 inputs (four float4: values l, l + 32, l + 64, l + 96 of the half) are read once for all the warp's outputs
    private static void GemvQ6_KVecImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q8VecCols + (tid >> 5)) * Q8VecRows;
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nsb = K >> 8, rowB = nsb * 210, nU = nsb * 16;
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int u = lane; u < nU; u += 32)
            {
                int sb = u >> 4, h = (u >> 3) & 1, l = (u & 7) << 2;
                int xb = ((sb << 8) + (h << 7) + l) >> 2;                  // float4 index of value l of the half; the other three are 8, 16, 24 further
                var x0 = x4.AsAligned16()[xb]; var x1 = x4.AsAligned16()[xb + 8]; var x2 = x4.AsAligned16()[xb + 16]; var x3 = x4.AsAligned16()[xb + 24];
                int so = n0 * rowB + sb * 210;
                p0 += Q6Unit(w, so, h, l, x0, x1, x2, x3);
                if (r1) p1 += Q6Unit(w, so + rowB, h, l, x0, x1, x2, x3);
                if (r2) p2 += Q6Unit(w, so + 2 * rowB, h, l, x0, x1, x2, x3);
                if (r3) p3 += Q6Unit(w, so + 3 * rowB, h, l, x0, x1, x2, x3);
            }
        }
        var sh = SharedMemory.Allocate<float>(Q8VecCols * 32 * Q8VecRows);
        int wb = (tid >> 5) * 32 * Q8VecRows;
        sh[wb + lane] = p0; sh[wb + 32 + lane] = p1; sh[wb + 64 + lane] = p2; sh[wb + 96 + lane] = p3;
        Group.Barrier();
        for (int stride = 16; stride > 0; stride >>= 1)
        {
            if (lane < stride)
                for (int r = 0; r < Q8VecRows; r++) sh[wb + 32 * r + lane] += sh[wb + 32 * r + lane + stride];
            Group.Barrier();
        }
        if (lane < Q8VecRows && n0 + lane < N) output[n0 + lane] = sh[wb + 32 * lane];
    }

    // GemvQ6_KVecImpl SPLIT ALONG K: a group of Q6SplitWarps warps shares the same Q8VecRows outputs, warp w taking units w*32 + lane, stepping
    // 32 * Q6SplitWarps; each warp's sums are shuffle-reduced, then the warps' partials added through shared memory (one barrier). The same per-unit
    // math and input reuse (four outputs a warp); Q6SplitWarps x the warps. ncu 2026-11-09 (RTX 4070, qwen3:1.7b Q4_K_M ffn_down 2048 x 6144): the
    // two-warp kernel ran 0.35 waves (256 groups), 21% achieved occupancy, 49% of DRAM bandwidth. Needs a real 32-lane warp (CanShuffle32).
    private static void GemvQ6_KVecSplitImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, wid = tid >> 5, n0 = Grid.IdxX * Q8VecRows;
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nsb = K >> 8, rowB = nsb * 210, nU = nsb * 16;
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int u = wid * 32 + lane; u < nU; u += 32 * Q6SplitWarps)
            {
                int sb = u >> 4, h = (u >> 3) & 1, l = (u & 7) << 2;
                int xb = ((sb << 8) + (h << 7) + l) >> 2;
                var x0 = x4.AsAligned16()[xb]; var x1 = x4.AsAligned16()[xb + 8]; var x2 = x4.AsAligned16()[xb + 16]; var x3 = x4.AsAligned16()[xb + 24];
                int so = n0 * rowB + sb * 210;
                p0 += Q6Unit(w, so, h, l, x0, x1, x2, x3);
                if (r1) p1 += Q6Unit(w, so + rowB, h, l, x0, x1, x2, x3);
                if (r2) p2 += Q6Unit(w, so + 2 * rowB, h, l, x0, x1, x2, x3);
                if (r3) p3 += Q6Unit(w, so + 3 * rowB, h, l, x0, x1, x2, x3);
            }
        }
        for (int off = 16; off > 0; off >>= 1)
        {
            p0 += Warp.ShuffleXor(p0, off); p1 += Warp.ShuffleXor(p1, off);
            p2 += Warp.ShuffleXor(p2, off); p3 += Warp.ShuffleXor(p3, off);
        }
        var sh = SharedMemory.Allocate<float>(Q6SplitWarps * Q8VecRows);
        if (lane == 0) { sh[wid * 4] = p0; sh[wid * 4 + 1] = p1; sh[wid * 4 + 2] = p2; sh[wid * 4 + 3] = p3; }
        Group.Barrier();
        if (tid < Q8VecRows && n0 + tid < N)
        {
            float s = 0f;
            for (int k = 0; k < Q6SplitWarps; k++) s += sh[k * 4 + tid];
            output[n0 + tid] = s;
        }
    }

    // M = 2..RowsMax Q6_K rows: one row's four outputs of one unit (the lane's four float4 of row m) added EXACTLY as the one-row kernels add them,
    // p += Q6Unit(...): Q6Unit ends in a multiply, so the add fuses into an FMA there; a product kept in a variable and added later rounds differently
    // (MEASURED: 1.95e-3 on a K = 4096 sum, not bitwise)
    private static void Q6RowAcc(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, int xb, int so, int rowB, int h, int l, bool r1, bool r2, bool r3,
        ref float p0, ref float p1, ref float p2, ref float p3)
    {
        var x0 = x4.AsAligned16()[xb]; var x1 = x4.AsAligned16()[xb + 8]; var x2 = x4.AsAligned16()[xb + 16]; var x3 = x4.AsAligned16()[xb + 24];
        p0 += Q6Unit(w, so, h, l, x0, x1, x2, x3);
        if (r1) p1 += Q6Unit(w, so + rowB, h, l, x0, x1, x2, x3);
        if (r2) p2 += Q6Unit(w, so + 2 * rowB, h, l, x0, x1, x2, x3);
        if (r3) p3 += Q6Unit(w, so + 3 * rowB, h, l, x0, x1, x2, x3);
    }

    // GemvQ6_KVecSplitImpl for M rows (the rows in an inner loop: a unit's weights from DRAM once): each row's sums, shuffles and cross-warp adds in the
    // one-row kernel's order, so each row equals it bit for bit
    private static void GemvRowsQ6_KVecSplitImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, wid = tid >> 5, n0 = Grid.IdxX * Q8VecRows;
        int nsb = K >> 8, rowB = nsb * 210, nU = nsb * 16, k4 = K >> 2;
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        float a00 = 0f, a01 = 0f, a02 = 0f, a03 = 0f, a10 = 0f, a11 = 0f, a12 = 0f, a13 = 0f, a20 = 0f, a21 = 0f, a22 = 0f, a23 = 0f, a30 = 0f, a31 = 0f, a32 = 0f, a33 = 0f;
        float a40 = 0f, a41 = 0f, a42 = 0f, a43 = 0f, a50 = 0f, a51 = 0f, a52 = 0f, a53 = 0f, a60 = 0f, a61 = 0f, a62 = 0f, a63 = 0f, a70 = 0f, a71 = 0f, a72 = 0f, a73 = 0f;
        if (r0)
        {
            for (int u = wid * 32 + lane; u < nU; u += 32 * Q6SplitWarps)
            {
                int sb = u >> 4, h = (u >> 3) & 1, l = (u & 7) << 2;
                int xb = ((sb << 8) + (h << 7) + l) >> 2, so = n0 * rowB + sb * 210;
                for (int m = 0; m < M; m++)
                {
                    int xm = m * k4 + xb;
                    if (m == 0) Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a00, ref a01, ref a02, ref a03);
                    else if (m == 1) Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a10, ref a11, ref a12, ref a13);
                    else if (m == 2) Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a20, ref a21, ref a22, ref a23);
                    else if (m == 3) Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a30, ref a31, ref a32, ref a33);
                    else if (m == 4) Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a40, ref a41, ref a42, ref a43);
                    else if (m == 5) Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a50, ref a51, ref a52, ref a53);
                    else if (m == 6) Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a60, ref a61, ref a62, ref a63);
                    else Q6RowAcc(x4, w, xm, so, rowB, h, l, r1, r2, r3, ref a70, ref a71, ref a72, ref a73);
                }
            }
        }
        var sh = SharedMemory.Allocate<float>(RowsMax * Q6SplitWarps * Q8VecRows);
        SplitShuffleStore(sh, lane, wid, 0, a00, a01, a02, a03);
        SplitShuffleStore(sh, lane, wid, 1, a10, a11, a12, a13);
        if (M > 2) SplitShuffleStore(sh, lane, wid, 2, a20, a21, a22, a23);
        if (M > 3) SplitShuffleStore(sh, lane, wid, 3, a30, a31, a32, a33);
        if (M > 4) SplitShuffleStore(sh, lane, wid, 4, a40, a41, a42, a43);
        if (M > 5) SplitShuffleStore(sh, lane, wid, 5, a50, a51, a52, a53);
        if (M > 6) SplitShuffleStore(sh, lane, wid, 6, a60, a61, a62, a63);
        if (M > 7) SplitShuffleStore(sh, lane, wid, 7, a70, a71, a72, a73);
        Group.Barrier();
        // thread (m, o) sums its output over the warps, k = 0.. in order (the one-row kernel's loop)
        if (tid < M * Q8VecRows)
        {
            int m = tid >> 2, o = tid & 3;
            if (n0 + o < N)
            {
                float s = 0f;
                for (int k = 0; k < Q6SplitWarps; k++) s += sh[(m * Q6SplitWarps + k) * 4 + o];
                output[m * N + n0 + o] = s;
            }
        }
    }
    private static void SplitShuffleStore(ArrayView<float> sh, int lane, int wid, int m, float p0, float p1, float p2, float p3)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            p0 += Warp.ShuffleXor(p0, off); p1 += Warp.ShuffleXor(p1, off);
            p2 += Warp.ShuffleXor(p2, off); p3 += Warp.ShuffleXor(p3, off);
        }
        int b = (m * Q6SplitWarps + wid) * 4;
        if (lane == 0) { sh[b] = p0; sh[b + 1] = p1; sh[b + 2] = p2; sh[b + 3] = p3; }
    }

    // ---- opt-in int8 activations, Q6_K (ggml vec_dot_q6_K_q8_1 in dp4a) ----
    // one output's unit (half h, values l..l+3 of its four 32-value groups) against the four q8_1 words of those values (xj: group j's 4 int8, d8j: its
    // block's d): d * sum_j s_j * d8_j * sum((q - 32) x) - the 6-bit values assembled byte-wise as in Q6x4p (0..63), the -32 as a second dp4a against
    // bytes of -32 (0xE0E0E0E0)
    private static float Q6Dp4aUnit(ArrayView1D<int, Stride1D.Dense> w, int so, int h, int l, int x0, int x1, int x2, int x3, float d80, float d81, float d82, float d83)
    {
        float d = HalfBits(ReadU16(w, so + 208));
        int sc = so + 192 + 8 * h + (l >> 4);
        int qa = ReadWordAt(w, so + 64 * h + l), qb = ReadWordAt(w, so + 64 * h + l + 32), qh = ReadWordAt(w, so + 128 + 32 * h + l);
        int sa = ReadWordAt(w, sc), sb4 = ReadWordAt(w, sc + 4);
        int s0 = ((sa & 0xFF) ^ 0x80) - 0x80, s2 = (((sa >> 16) & 0xFF) ^ 0x80) - 0x80;
        int s4 = ((sb4 & 0xFF) ^ 0x80) - 0x80, s6 = (((sb4 >> 16) & 0xFF) ^ 0x80) - 0x80;
        const int m32 = unchecked((int)0xE0E0E0E0);
        int v0 = (qa & 0x0F0F0F0F) | ((qh & 0x03030303) << 4), v1 = (qb & 0x0F0F0F0F) | (((qh >> 2) & 0x03030303) << 4);
        int v2 = ((qa >> 4) & 0x0F0F0F0F) | (((qh >> 4) & 0x03030303) << 4), v3 = ((qb >> 4) & 0x0F0F0F0F) | (((qh >> 6) & 0x03030303) << 4);
        int t0 = Dp4a(v0, x0, Dp4a(m32, x0, 0)), t1 = Dp4a(v1, x1, Dp4a(m32, x1, 0)), t2 = Dp4a(v2, x2, Dp4a(m32, x2, 0)), t3 = Dp4a(v3, x3, Dp4a(m32, x3, 0));
        return d * (d80 * (s0 * t0) + d81 * (s2 * t1) + d82 * (s4 * t2) + d83 * (s6 * t3));
    }

    // the lane's unit u: its four q8_1 words and their blocks' d (qi: the q8_1 bytes as ints)
    private static void Q6Dp4aLoad(ArrayView1D<int, Stride1D.Dense> qi, ArrayView1D<float, Stride1D.Dense> ds, int u,
        out int x0, out int x1, out int x2, out int x3, out float d0, out float d1, out float d2, out float d3, out int sb, out int h, out int l)
    {
        sb = u >> 4; h = (u >> 3) & 1; l = (u & 7) << 2;
        int v = (sb << 8) + (h << 7) + l, wi = v >> 2, b = v >> 5;
        x0 = qi[wi]; x1 = qi[wi + 8]; x2 = qi[wi + 16]; x3 = qi[wi + 24];
        d0 = ds[2 * b]; d1 = ds[2 * b + 2]; d2 = ds[2 * b + 4]; d3 = ds[2 * b + 6];
    }

    // GemvQ6_KVecSplitImpl on q8_1 activations: Q6SplitWarps warps share the same Q8VecRows outputs, each a slice of the units. Only the split shapes
    // (N <= Q6SplitMaxN: ffn_down, v): MEASURED 2026-11-10 (nsys, RTX 4070, qwen3:1.7b Q4_K_M) ffn_down 30.91 -> 27.40 us; a plain-layout dp4a kernel
    // on the LM head (2048 x 151,936) was SLOWER than the float one (558 -> 596 us), so the head keeps fp32 activations (no int8 rounding in the logits).
    private static void GemvQ6_KDp4aSplitImpl(ArrayView1D<int, Stride1D.Dense> qi, ArrayView1D<float, Stride1D.Dense> ds, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, wid = tid >> 5, n0 = Grid.IdxX * Q8VecRows;
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nsb = K >> 8, rowB = nsb * 210, nU = nsb * 16;
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int u = wid * 32 + lane; u < nU; u += 32 * Q6SplitWarps)
            {
                Q6Dp4aLoad(qi, ds, u, out int x0, out int x1, out int x2, out int x3, out float d0, out float d1, out float d2, out float d3, out int sb, out int h, out int l);
                int so = n0 * rowB + sb * 210;
                p0 += Q6Dp4aUnit(w, so, h, l, x0, x1, x2, x3, d0, d1, d2, d3);
                if (r1) p1 += Q6Dp4aUnit(w, so + rowB, h, l, x0, x1, x2, x3, d0, d1, d2, d3);
                if (r2) p2 += Q6Dp4aUnit(w, so + 2 * rowB, h, l, x0, x1, x2, x3, d0, d1, d2, d3);
                if (r3) p3 += Q6Dp4aUnit(w, so + 3 * rowB, h, l, x0, x1, x2, x3, d0, d1, d2, d3);
            }
        }
        for (int off = 16; off > 0; off >>= 1)
        {
            p0 += Warp.ShuffleXor(p0, off); p1 += Warp.ShuffleXor(p1, off);
            p2 += Warp.ShuffleXor(p2, off); p3 += Warp.ShuffleXor(p3, off);
        }
        var sh = SharedMemory.Allocate<float>(Q6SplitWarps * Q8VecRows);
        if (lane == 0) { sh[wid * 4] = p0; sh[wid * 4 + 1] = p1; sh[wid * 4 + 2] = p2; sh[wid * 4 + 3] = p3; }
        Group.Barrier();
        if (tid < Q8VecRows && n0 + tid < N)
        {
            float t = 0f;
            for (int k = 0; k < Q6SplitWarps; k++) t += sh[k * 4 + tid];
            output[n0 + tid] = t;
        }
    }

    // fp16 bits -> float, every value (subnormals scaled, inf / nan kept): full F16 weights, unlike a block scale, may hold any of them
    internal static float HalfBitsAll(int h)
    {
        int exp = (h >> 10) & 0x1F, man = h & 0x3FF;
        float r = exp == 0 ? man * (1f / 16777216f) : exp == 31 ? Interop.IntAsFloat((uint)(0x7F800000 | (man << 13))) : Interop.IntAsFloat((uint)(((exp + 112) << 23) | (man << 13)));
        return (h & 0x8000) != 0 ? -r : r;
    }
    // 8 halves (a 16-byte load) against two input quads
    private static float H8(W16 w, Vec4LoadMatMul.F4 x0, Vec4LoadMatMul.F4 x1) =>
        x0.A * HalfBitsAll(w.a & 0xFFFF) + x0.B * HalfBitsAll((w.a >> 16) & 0xFFFF) + x0.C * HalfBitsAll(w.b & 0xFFFF) + x0.D * HalfBitsAll((w.b >> 16) & 0xFFFF)
      + x1.A * HalfBitsAll(w.c & 0xFFFF) + x1.B * HalfBitsAll((w.c >> 16) & 0xFFFF) + x1.C * HalfBitsAll(w.d & 0xFFFF) + x1.D * HalfBitsAll((w.d >> 16) & 0xFFFF);

    // M = 1, F16: a warp per Q8VecRows outputs, a lane per 8 values; neighbouring lanes on neighbouring 16-byte chunks (coalesced)
    private static void GemvF16VecImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q8VecCols + (tid >> 5)) * Q8VecRows;
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nU = K >> 3;                                               // 16-byte chunks a row
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int u = lane; u < nU; u += 32)
            {
                var x0 = x4.AsAligned16()[2 * u]; var x1 = x4.AsAligned16()[2 * u + 1];
                long wi = (long)n0 * nU + u;
                p0 += H8(w16.AsAligned16()[wi], x0, x1);
                if (r1) p1 += H8(w16.AsAligned16()[wi + nU], x0, x1);
                if (r2) p2 += H8(w16.AsAligned16()[wi + 2 * nU], x0, x1);
                if (r3) p3 += H8(w16.AsAligned16()[wi + 3 * nU], x0, x1);
            }
        }
        var sh = SharedMemory.Allocate<float>(Q8VecCols * 32 * Q8VecRows);
        int wb = (tid >> 5) * 32 * Q8VecRows;
        sh[wb + lane] = p0; sh[wb + 32 + lane] = p1; sh[wb + 64 + lane] = p2; sh[wb + 96 + lane] = p3;
        Group.Barrier();
        for (int stride = 16; stride > 0; stride >>= 1)
        {
            if (lane < stride)
                for (int r = 0; r < Q8VecRows; r++) sh[wb + 32 * r + lane] += sh[wb + 32 * r + lane + stride];
            Group.Barrier();
        }
        if (lane < Q8VecRows && n0 + lane < N) output[n0 + lane] = sh[wb + 32 * lane];
    }

    // M = 1, F16, ONE output a warp (GemvF16VecImpl's four, with 4x the warps): a lane per 8 values, the row's 32 lane sums reduced by
    // Warp.ShuffleXor. F16 has no decode work, so re-reading the (L1-resident) input for each row is cheap, and the four-row kernel leaves the
    // small decode matrices with few warps (1024 rows = 256 warps on 46 SMs: 201 GB/s on the RTX 4070 for qwen3:1.7b's attn_v). Needs a real
    // 32-lane warp (CanShuffle32).
    private static void GemvF16VecShuffle1Impl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n = Grid.IdxX * Q8VecCols + (tid >> 5);
        float s = 0f;
        int nU = K >> 3;                                               // 16-byte chunks a row
        if (n < N)
        {
            long wb = (long)n * nU;
            for (int u = lane; u < nU; u += 32)
            {
                var x0 = x4.AsAligned16()[2 * u]; var x1 = x4.AsAligned16()[2 * u + 1];
                s += H8(w16.AsAligned16()[wb + u], x0, x1);
            }
        }
        for (int off = 16; off > 0; off >>= 1) s += Warp.ShuffleXor(s, off);
        if (lane == 0 && n < N) output[n] = s;
    }

    // 4 int8 values (the bytes of q) against an input quad
    private static float I8x4(int q, Vec4LoadMatMul.F4 x) => x.A * ((q << 24) >> 24) + x.B * ((q << 16) >> 24) + x.C * ((q << 8) >> 24) + x.D * (q >> 24);
    // two Q8_0 blocks (68 bytes from int index wi: d_A in bytes 0-1, the first block's 32 quants in 2-33, d_B in 34-35, the second's in 36-67) against 64 inputs.
    // The first block's quants straddle the words by two bytes: each quad is the high half of one word and the low half of the next; the second's are aligned.
    private static float Q8Pair(ArrayView1D<int, Stride1D.Dense> w, int wi,
        Vec4LoadMatMul.F4 x0, Vec4LoadMatMul.F4 x1, Vec4LoadMatMul.F4 x2, Vec4LoadMatMul.F4 x3, Vec4LoadMatMul.F4 x4, Vec4LoadMatMul.F4 x5, Vec4LoadMatMul.F4 x6, Vec4LoadMatMul.F4 x7,
        Vec4LoadMatMul.F4 x8, Vec4LoadMatMul.F4 x9, Vec4LoadMatMul.F4 x10, Vec4LoadMatMul.F4 x11, Vec4LoadMatMul.F4 x12, Vec4LoadMatMul.F4 x13, Vec4LoadMatMul.F4 x14, Vec4LoadMatMul.F4 x15)
    {
        int i0 = w[wi], i1 = w[wi + 1], i2 = w[wi + 2], i3 = w[wi + 3], i4 = w[wi + 4], i5 = w[wi + 5], i6 = w[wi + 6], i7 = w[wi + 7], i8 = w[wi + 8];
        int i9 = w[wi + 9], i10 = w[wi + 10], i11 = w[wi + 11], i12 = w[wi + 12], i13 = w[wi + 13], i14 = w[wi + 14], i15 = w[wi + 15], i16 = w[wi + 16];
        float sa = I8x4((int)(((uint)i0 >> 16) | ((uint)i1 << 16)), x0) + I8x4((int)(((uint)i1 >> 16) | ((uint)i2 << 16)), x1)
                 + I8x4((int)(((uint)i2 >> 16) | ((uint)i3 << 16)), x2) + I8x4((int)(((uint)i3 >> 16) | ((uint)i4 << 16)), x3)
                 + I8x4((int)(((uint)i4 >> 16) | ((uint)i5 << 16)), x4) + I8x4((int)(((uint)i5 >> 16) | ((uint)i6 << 16)), x5)
                 + I8x4((int)(((uint)i6 >> 16) | ((uint)i7 << 16)), x6) + I8x4((int)(((uint)i7 >> 16) | ((uint)i8 << 16)), x7);
        float sb = I8x4(i9, x8) + I8x4(i10, x9) + I8x4(i11, x10) + I8x4(i12, x11) + I8x4(i13, x12) + I8x4(i14, x13) + I8x4(i15, x14) + I8x4(i16, x15);
        return HalfBits(i0 & 0xFFFF) * sa + HalfBits((i8 >> 16) & 0xFFFF) * sb;
    }

    // M = 1, Q8_0: a warp per Q8VecRows outputs, a lane per block pair (64 values). The lane reads its 64 inputs once (sixteen float4 loads) and applies them to
    // each output's pair (17 aligned word loads each: a row is K * 17 / 16 bytes, a multiple of 68 when K is a multiple of 64). Neighbouring lanes take
    // neighbouring pairs, so a warp's loads cover a contiguous 2,176 bytes of each row.
    private static void GemvQ8_0VecImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q8VecCols + (tid >> 5)) * Q8VecRows;
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nU = K >> 6, rowI = nU * 17;                               // block pairs a row, words a row
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int u = lane; u < nU; u += 32)
            {
                int xb = u << 4, wi = n0 * rowI + u * 17;
                var x0 = x4.AsAligned16()[xb]; var x1 = x4.AsAligned16()[xb + 1]; var x2 = x4.AsAligned16()[xb + 2]; var x3 = x4.AsAligned16()[xb + 3];
                var x4_ = x4.AsAligned16()[xb + 4]; var x5 = x4.AsAligned16()[xb + 5]; var x6 = x4.AsAligned16()[xb + 6]; var x7 = x4.AsAligned16()[xb + 7];
                var x8 = x4.AsAligned16()[xb + 8]; var x9 = x4.AsAligned16()[xb + 9]; var x10 = x4.AsAligned16()[xb + 10]; var x11 = x4.AsAligned16()[xb + 11];
                var x12 = x4.AsAligned16()[xb + 12]; var x13 = x4.AsAligned16()[xb + 13]; var x14 = x4.AsAligned16()[xb + 14]; var x15 = x4.AsAligned16()[xb + 15];
                p0 += Q8Pair(w, wi, x0, x1, x2, x3, x4_, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15);
                if (r1) p1 += Q8Pair(w, wi + rowI, x0, x1, x2, x3, x4_, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15);
                if (r2) p2 += Q8Pair(w, wi + 2 * rowI, x0, x1, x2, x3, x4_, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15);
                if (r3) p3 += Q8Pair(w, wi + 3 * rowI, x0, x1, x2, x3, x4_, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15);
            }
        }
        var sh = SharedMemory.Allocate<float>(Q8VecCols * 32 * Q8VecRows);
        int wb = (tid >> 5) * 32 * Q8VecRows;
        sh[wb + lane] = p0; sh[wb + 32 + lane] = p1; sh[wb + 64 + lane] = p2; sh[wb + 96 + lane] = p3;
        Group.Barrier();
        for (int stride = 16; stride > 0; stride >>= 1)
        {
            if (lane < stride)
                for (int r = 0; r < Q8VecRows; r++) sh[wb + 32 * r + lane] += sh[wb + 32 * r + lane + stride];
            Group.Barrier();
        }
        if (lane < Q8VecRows && n0 + lane < N) output[n0 + lane] = sh[wb + 32 * lane];
    }

    // Q4_K (144 B per 256: fp16 d, fp16 dmin, 12 B of 6-bit scales / mins, 128 B of nibbles): a thread per nibble word (8 values: 4 low nibbles of sub-block 2t,
    // 4 high of 2t + 1), neighbouring threads on neighbouring words (coalesced); value = d * sc * q - dmin * m, folded into the decoded weight
    private static void GemvRowsQ4_KImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int n = Grid.IdxX, tid = Group.IdxX;
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, a4 = 0f, a5 = 0f, a6 = 0f, a7 = 0f;
        if (n < N)
        {
            int nsb = K >> 8, rowBase = n * nsb * 144, words = nsb * 32;
            for (int u = tid; u < words; u += GemvGroupSize)
            {
                int sb = u >> 5, t = (u >> 3) & 3, j = u & 7, so = rowBase + sb * 144;
                int dw = w[so >> 2];
                float d = HalfBits(dw & 0xFFFF), dmin = HalfBits((dw >> 16) & 0xFFFF);
                int sm0 = GetScaleMinK4(w, so + 4, 2 * t), sm1 = GetScaleMinK4(w, so + 4, 2 * t + 1);
                float c0 = d * (sm0 & 0xFF), m0 = dmin * (sm0 >> 8), c1 = d * (sm1 & 0xFF), m1 = dmin * (sm1 >> 8);
                int k0 = (sb << 8) + 64 * t;
                {
                    int q = w[((so + 16 + 32 * t) >> 2) + j];
                    float l0 = c0 * (q & 0xF) - m0, l1 = c0 * ((q >> 8) & 0xF) - m0, l2 = c0 * ((q >> 16) & 0xF) - m0, l3 = c0 * ((q >> 24) & 0xF) - m0;
                    float h0 = c1 * ((q >> 4) & 0xF) - m1, h1 = c1 * ((q >> 12) & 0xF) - m1, h2 = c1 * ((q >> 20) & 0xF) - m1, h3 = c1 * ((q >> 28) & 0xF) - m1;
                    int k = k0 + 4 * j;
                    a0 += Dot4(input, k, l0, l1, l2, l3) + Dot4(input, k + 32, h0, h1, h2, h3);
                    if (M > 1) a1 += Dot4(input, K + k, l0, l1, l2, l3) + Dot4(input, K + k + 32, h0, h1, h2, h3);
                    if (M > 2) a2 += Dot4(input, 2 * K + k, l0, l1, l2, l3) + Dot4(input, 2 * K + k + 32, h0, h1, h2, h3);
                    if (M > 3) a3 += Dot4(input, 3 * K + k, l0, l1, l2, l3) + Dot4(input, 3 * K + k + 32, h0, h1, h2, h3);
                    if (M > 4) a4 += Dot4(input, 4 * K + k, l0, l1, l2, l3) + Dot4(input, 4 * K + k + 32, h0, h1, h2, h3);
                    if (M > 5) a5 += Dot4(input, 5 * K + k, l0, l1, l2, l3) + Dot4(input, 5 * K + k + 32, h0, h1, h2, h3);
                    if (M > 6) a6 += Dot4(input, 6 * K + k, l0, l1, l2, l3) + Dot4(input, 6 * K + k + 32, h0, h1, h2, h3);
                    if (M > 7) a7 += Dot4(input, 7 * K + k, l0, l1, l2, l3) + Dot4(input, 7 * K + k + 32, h0, h1, h2, h3);
                }
            }
        }
        ReduceRows(output, M, N, n, tid, a0, a1, a2, a3, a4, a5, a6, a7);
    }

    // Q5_K: Q4_K's walk (the same header and packed scales, 176 bytes a super-block) with bit 4 of every value from the 32 bytes at +16.
    private static void GemvRowsQ5_KImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int n = Grid.IdxX, tid = Group.IdxX;
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, a4 = 0f, a5 = 0f, a6 = 0f, a7 = 0f;
        if (n < N)
        {
            int nsb = K >> 8, rowBase = n * nsb * 176, words = nsb * 32;
            for (int u = tid; u < words; u += GemvGroupSize)
            {
                int sb = u >> 5, t = (u >> 3) & 3, j = u & 7, so = rowBase + sb * 176;
                int dw = w[so >> 2];
                float d = HalfBits(dw & 0xFFFF), dmin = HalfBits((dw >> 16) & 0xFFFF);
                int sm0 = GetScaleMinK4(w, so + 4, 2 * t), sm1 = GetScaleMinK4(w, so + 4, 2 * t + 1);
                float c0 = d * (sm0 & 0xFF), m0 = dmin * (sm0 >> 8), c1 = d * (sm1 & 0xFF), m1 = dmin * (sm1 >> 8);
                int k0 = (sb << 8) + 64 * t;
                {
                    int q = w[((so + 48 + 32 * t) >> 2) + j], hb = w[((so + 16) >> 2) + j] >> (2 * t);   // byte i of hb: bit 0 tops the low nibble, bit 1 the high one
                    float l0 = c0 * (((q >> 0) & 0xF) | (((hb >> 0) & 1) << 4)) - m0, l1 = c0 * (((q >> 8) & 0xF) | (((hb >> 8) & 1) << 4)) - m0;
                    float l2 = c0 * (((q >> 16) & 0xF) | (((hb >> 16) & 1) << 4)) - m0, l3 = c0 * (((q >> 24) & 0xF) | (((hb >> 24) & 1) << 4)) - m0;
                    float h0 = c1 * (((q >> 4) & 0xF) | (((hb >> 1) & 1) << 4)) - m1, h1 = c1 * (((q >> 12) & 0xF) | (((hb >> 9) & 1) << 4)) - m1;
                    float h2 = c1 * (((q >> 20) & 0xF) | (((hb >> 17) & 1) << 4)) - m1, h3 = c1 * (((q >> 28) & 0xF) | (((hb >> 25) & 1) << 4)) - m1;
                    int k = k0 + 4 * j;
                    a0 += Dot4(input, k, l0, l1, l2, l3) + Dot4(input, k + 32, h0, h1, h2, h3);
                    if (M > 1) a1 += Dot4(input, K + k, l0, l1, l2, l3) + Dot4(input, K + k + 32, h0, h1, h2, h3);
                    if (M > 2) a2 += Dot4(input, 2 * K + k, l0, l1, l2, l3) + Dot4(input, 2 * K + k + 32, h0, h1, h2, h3);
                    if (M > 3) a3 += Dot4(input, 3 * K + k, l0, l1, l2, l3) + Dot4(input, 3 * K + k + 32, h0, h1, h2, h3);
                    if (M > 4) a4 += Dot4(input, 4 * K + k, l0, l1, l2, l3) + Dot4(input, 4 * K + k + 32, h0, h1, h2, h3);
                    if (M > 5) a5 += Dot4(input, 5 * K + k, l0, l1, l2, l3) + Dot4(input, 5 * K + k + 32, h0, h1, h2, h3);
                    if (M > 6) a6 += Dot4(input, 6 * K + k, l0, l1, l2, l3) + Dot4(input, 6 * K + k + 32, h0, h1, h2, h3);
                    if (M > 7) a7 += Dot4(input, 7 * K + k, l0, l1, l2, l3) + Dot4(input, 7 * K + k + 32, h0, h1, h2, h3);
                }
            }
        }
        ReduceRows(output, M, N, n, tid, a0, a1, a2, a3, a4, a5, a6, a7);
    }

    // byte i (0..11) of a Q4_K super-block's scale bytes, held in the header's last three words
    private static int ScaleByte(int b0, int b1, int b2, int i)
    {
        int word = (i >> 2) == 0 ? b0 : (i >> 2) == 1 ? b1 : b2;
        return (word >> ((i & 3) << 3)) & 0xFF;
    }
    // sub-block j's 6-bit scale (low byte) and min (high byte), from the scale bytes in registers (GetScaleMinK4's packing)
    internal static int ScaleMinRegs(int b0, int b1, int b2, int j)
    {
        bool low = j < 4;
        int bj = ScaleByte(b0, b1, b2, j), bj4 = ScaleByte(b0, b1, b2, j + 4), bjm4 = ScaleByte(b0, b1, b2, low ? j : j - 4);
        int sc = low ? (bj & 63) : ((bj4 & 0xF) | ((bjm4 >> 6) << 4));
        int mn = low ? (bj4 & 63) : ((bj4 >> 4) | ((bj >> 6) << 4));
        return sc | (mn << 8);
    }
    // 4 nibbles (byte lanes, shifted by sh) of q against an input quad
    private static float Nib4(int q, int sh, Vec4LoadMatMul.F4 x) =>
        x.A * ((q >> sh) & 0xF) + x.B * ((q >> (sh + 8)) & 0xF) + x.C * ((q >> (sh + 16)) & 0xF) + x.D * ((q >> (sh + 24)) & 0xF);

    // one output's t-unit (header and two nibble chunks at W16 index so16, sub-blocks 2t, 2t + 1) against the lane's 64 inputs (sl, shh: their two sums)
    private static float Q4KTUnit(ArrayView<W16> w16, int so16, int t,
        Vec4LoadMatMul.F4 xl0, Vec4LoadMatMul.F4 xl1, Vec4LoadMatMul.F4 xl2, Vec4LoadMatMul.F4 xl3, Vec4LoadMatMul.F4 xl4, Vec4LoadMatMul.F4 xl5, Vec4LoadMatMul.F4 xl6, Vec4LoadMatMul.F4 xl7,
        Vec4LoadMatMul.F4 xh0, Vec4LoadMatMul.F4 xh1, Vec4LoadMatMul.F4 xh2, Vec4LoadMatMul.F4 xh3, Vec4LoadMatMul.F4 xh4, Vec4LoadMatMul.F4 xh5, Vec4LoadMatMul.F4 xh6, Vec4LoadMatMul.F4 xh7,
        float sl, float shh)
    {
        W16 h = w16.AsAligned16()[so16];
        float d = HalfBits(h.a & 0xFFFF), dmin = HalfBits((h.a >> 16) & 0xFFFF);
        int sm0 = ScaleMinRegs(h.b, h.c, h.d, 2 * t), sm1 = ScaleMinRegs(h.b, h.c, h.d, 2 * t + 1);
        W16 c0 = w16.AsAligned16()[so16 + 1 + 2 * t], c1 = w16.AsAligned16()[so16 + 2 + 2 * t];
        float lo = Nib4(c0.a, 0, xl0) + Nib4(c0.b, 0, xl1) + Nib4(c0.c, 0, xl2) + Nib4(c0.d, 0, xl3) + Nib4(c1.a, 0, xl4) + Nib4(c1.b, 0, xl5) + Nib4(c1.c, 0, xl6) + Nib4(c1.d, 0, xl7);
        float hi = Nib4(c0.a, 4, xh0) + Nib4(c0.b, 4, xh1) + Nib4(c0.c, 4, xh2) + Nib4(c0.d, 4, xh3) + Nib4(c1.a, 4, xh4) + Nib4(c1.b, 4, xh5) + Nib4(c1.c, 4, xh6) + Nib4(c1.d, 4, xh7);
        return d * (sm0 & 0xFF) * lo - dmin * (sm0 >> 8) * sl + d * (sm1 & 0xFF) * hi - dmin * (sm1 >> 8) * shh;
    }
    private static float Sum16(Vec4LoadMatMul.F4 a, Vec4LoadMatMul.F4 b, Vec4LoadMatMul.F4 c, Vec4LoadMatMul.F4 d) =>
        a.A + a.B + a.C + a.D + b.A + b.B + b.C + b.D + c.A + c.B + c.C + c.D + d.A + d.B + d.C + d.D;

    // M = 1, Q4_K, 128-bit loads: a warp per Q4KVecRows outputs, a lane per t-unit (sub-blocks 2t, 2t + 1 of a super-block: 8 nibble words, 64 values). The
    // lane reads its 64 inputs once (sixteen float4 loads) and applies them to each output's t-unit: the super-block header (d, dmin, 12 scale bytes: 16 B,
    // 16-aligned) is one 128-bit load, the nibbles two; the scales are decoded in registers. value = d * sc * q - dmin * m, summed per sub-block as
    // d*sc*sum(x*q) - dmin*m*sum(x).
    private static void GemvQ4_KVecImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q4KVecCols + (tid >> 5)) * Q4KVecRows;
        var s = Q4KVecLaneSums(x4, w16, K, N, n0, lane);
        float p0 = s.A, p1 = s.B, p2 = s.C, p3 = s.D;
        // per warp, per output: the 32 lanes' sums
        var sh = SharedMemory.Allocate<float>(Q4KVecCols * 32 * Q4KVecRows);
        int wb = (tid >> 5) * 32 * Q4KVecRows;
        sh[wb + lane] = p0; sh[wb + 32 + lane] = p1; sh[wb + 64 + lane] = p2; sh[wb + 96 + lane] = p3;
        Group.Barrier();
        for (int stride = 16; stride > 0; stride >>= 1)
        {
            if (lane < stride)
                for (int r = 0; r < Q4KVecRows; r++) sh[wb + 32 * r + lane] += sh[wb + 32 * r + lane + stride];
            Group.Barrier();
        }
        if (lane < Q4KVecRows && n0 + lane < N) output[n0 + lane] = sh[wb + 32 * lane];
    }

    // GemvQ4_KVecImpl with the warp's sums reduced by Warp.ShuffleXor (five shuffles an output) instead of shared memory and six group barriers: for
    // the decode shapes (K = 2048: one t-unit a lane) the reduction is a large part of the kernel. Needs 32-wide warps (the lane layout already assumes 32).
    private static void GemvQ4_KVecShuffleImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q4KVecCols + (tid >> 5)) * Q4KVecRows;
        var s = Q4KVecLaneSums(x4, w16, K, N, n0, lane);
        float p0 = s.A, p1 = s.B, p2 = s.C, p3 = s.D;
        for (int off = 16; off > 0; off >>= 1)
        {
            p0 += Warp.ShuffleXor(p0, off); p1 += Warp.ShuffleXor(p1, off);
            p2 += Warp.ShuffleXor(p2, off); p3 += Warp.ShuffleXor(p3, off);
        }
        if (lane == 0)
        {
            if (n0 < N) output[n0] = p0;
            if (n0 + 1 < N) output[n0 + 1] = p1;
            if (n0 + 2 < N) output[n0 + 2] = p2;
            if (n0 + 3 < N) output[n0 + 3] = p3;
        }
    }

    // ---- opt-in int8 activations (Int8ActGemv): llama.cpp / Ollama's MMVQ scheme ----
    // the activation vector to ggml's q8_1 blocks, a thread per value and a warp per 32-value block (K a multiple of 32; an auto-grouped launch of K threads,
    // groups a multiple of 32, so warps align with blocks): amax by warp max, d = amax / 127, q = round(x / d) half away from zero (roundf; 0 when amax is 0),
    // the block's int8 quants to qs (byte i), and per block ds = (d, d * sum q) - the min term of the Q4_K dot uses the sum of the QUANTIZED values, as ggml's
    // vec_dot_q4_K_q8_1 does (dp4a(0x01010101, u)). ggml keeps d as half; it stays float here (no less exact).
    private static void QuantizeQ8_1WarpImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<byte, Stride1D.Dense> qs, ArrayView1D<float, Stride1D.Dense> ds)
        => Q8_1WarpStore(x[(int)i], i, qs, ds);

    /// <summary>
    /// One value's share of ggml's q8_1 for a whole warp: lane (ii &amp; 31) holds value ii of a 32-aligned block, all 32 lanes active. Producers that already hold the
    /// values in warp-aligned order (the CUDA residual-add + RMSNorm, the decoder's SwiGLU) call it to write the int8 activations a <see cref="Int8ActGemv"/> GEMV
    /// reads (<see cref="Q8Act"/>), so the GEMV skips its own quantize launch. The same arithmetic as <c>QuantizeQ8_1WarpImpl</c>, so the same bytes.
    /// </summary>
    internal static void Q8_1WarpStore(float v, int ii, ArrayView1D<byte, Stride1D.Dense> qs, ArrayView1D<float, Stride1D.Dense> ds)
    {
        int lane = ii & 31;
        float amax = MathF.Abs(v);
        for (int off = 16; off > 0; off >>= 1) amax = MathF.Max(amax, Warp.ShuffleXor(amax, off));
        float d = amax / 127f;
        int q = Q8Of(v, amax, d);
        qs[ii] = (byte)(q & 0xFF);
        int sum = q;
        for (int off = 16; off > 0; off >>= 1) sum += Warp.ShuffleXor(sum, off);
        if (lane == 0) { int b = ii >> 5; ds[2 * b] = d; ds[2 * b + 1] = d * sum; }
    }

    // q8_1's value: round(v / d) half away from zero, 0 for an all-zero block
    private static int Q8Of(float v, float amax, float d)
    {
        int q = 0;
        if (amax > 0f) { float t = v / d; q = (int)(t + (t >= 0f ? 0.5f : -0.5f)); }
        return q;
    }

    /// <summary>
    /// <see cref="Q8_1WarpStore"/> for four values a lane in four blocks (indices i0..i3, each 32-aligned across the warp) with the eight shuffle chains
    /// interleaved: a producer that walks its row in steps (the norm's group strides it) pays one chain's latency for four blocks instead of four in a row.
    /// The same arithmetic per block, so the same bytes.
    /// </summary>
    internal static void Q8_1WarpStore4(float v0, float v1, float v2, float v3, int i0, int i1, int i2, int i3,
        ArrayView1D<byte, Stride1D.Dense> qs, ArrayView1D<float, Stride1D.Dense> ds)
    {
        float a0 = MathF.Abs(v0), a1 = MathF.Abs(v1), a2 = MathF.Abs(v2), a3 = MathF.Abs(v3);
        for (int off = 16; off > 0; off >>= 1)
        {
            a0 = MathF.Max(a0, Warp.ShuffleXor(a0, off)); a1 = MathF.Max(a1, Warp.ShuffleXor(a1, off));
            a2 = MathF.Max(a2, Warp.ShuffleXor(a2, off)); a3 = MathF.Max(a3, Warp.ShuffleXor(a3, off));
        }
        float d0 = a0 / 127f, d1 = a1 / 127f, d2 = a2 / 127f, d3 = a3 / 127f;
        int q0 = Q8Of(v0, a0, d0), q1 = Q8Of(v1, a1, d1), q2 = Q8Of(v2, a2, d2), q3 = Q8Of(v3, a3, d3);
        qs[i0] = (byte)(q0 & 0xFF); qs[i1] = (byte)(q1 & 0xFF); qs[i2] = (byte)(q2 & 0xFF); qs[i3] = (byte)(q3 & 0xFF);
        int s0 = q0, s1 = q1, s2 = q2, s3 = q3;
        for (int off = 16; off > 0; off >>= 1)
        {
            s0 += Warp.ShuffleXor(s0, off); s1 += Warp.ShuffleXor(s1, off);
            s2 += Warp.ShuffleXor(s2, off); s3 += Warp.ShuffleXor(s3, off);
        }
        if ((i0 & 31) == 0)
        {
            int b0 = i0 >> 5, b1 = i1 >> 5, b2 = i2 >> 5, b3 = i3 >> 5;
            ds[2 * b0] = d0; ds[2 * b0 + 1] = d0 * s0; ds[2 * b1] = d1; ds[2 * b1 + 1] = d1 * s1;
            ds[2 * b2] = d2; ds[2 * b2 + 1] = d2 * s2; ds[2 * b3] = d3; ds[2 * b3 + 1] = d3 * s3;
        }
    }

    // one output's t-unit (sub-blocks 2t, 2t + 1) against the lane's two q8_1 blocks (xa, xb: block 2t's 32 int8; xc, xd: block 2t + 1's), ggml's
    // vec_dot_q4_K_q8_1 in dp4a: per sub-block d * sc * d8 * dot(q4, q8) - dmin * m * (d8 * sum q8)
    private static float Q4KDp4aUnit(ArrayView<W16> w16, int so16, int t, W16 xa, W16 xb, W16 xc, W16 xd, float da0, float sa0, float da1, float sa1)
    {
        W16 h = w16.AsAligned16()[so16];
        float d = HalfBits(h.a & 0xFFFF), dmin = HalfBits((h.a >> 16) & 0xFFFF);
        int sm0 = ScaleMinRegs(h.b, h.c, h.d, 2 * t), sm1 = ScaleMinRegs(h.b, h.c, h.d, 2 * t + 1);
        W16 c0 = w16.AsAligned16()[so16 + 1 + 2 * t], c1 = w16.AsAligned16()[so16 + 2 + 2 * t];
        const int m4 = 0x0F0F0F0F;
        int dot0 = Dp4a(c0.a & m4, xa.a, 0); dot0 = Dp4a(c0.b & m4, xa.b, dot0); dot0 = Dp4a(c0.c & m4, xa.c, dot0); dot0 = Dp4a(c0.d & m4, xa.d, dot0);
        dot0 = Dp4a(c1.a & m4, xb.a, dot0); dot0 = Dp4a(c1.b & m4, xb.b, dot0); dot0 = Dp4a(c1.c & m4, xb.c, dot0); dot0 = Dp4a(c1.d & m4, xb.d, dot0);
        int dot1 = Dp4a((c0.a >> 4) & m4, xc.a, 0); dot1 = Dp4a((c0.b >> 4) & m4, xc.b, dot1); dot1 = Dp4a((c0.c >> 4) & m4, xc.c, dot1); dot1 = Dp4a((c0.d >> 4) & m4, xc.d, dot1);
        dot1 = Dp4a((c1.a >> 4) & m4, xd.a, dot1); dot1 = Dp4a((c1.b >> 4) & m4, xd.b, dot1); dot1 = Dp4a((c1.c >> 4) & m4, xd.c, dot1); dot1 = Dp4a((c1.d >> 4) & m4, xd.d, dot1);
        return d * (sm0 & 0xFF) * da0 * dot0 - dmin * (sm0 >> 8) * sa0 + d * (sm1 & 0xFF) * da1 * dot1 - dmin * (sm1 >> 8) * sa1;
    }

    // M = 1 Q4_K on q8_1 activations (Int8ActGemv): GemvQ4_KVecShuffleImpl's layout (a warp per Q4KVecRows outputs, a lane per t-unit, 128-bit weight loads,
    // shuffle reduction) with the lane's 64 activations as two q8_1 blocks: four 128-bit loads (were sixteen float4) shared by the warp's rows, 16 dp4a a row.
    private static void GemvQ4_KDp4aVecImpl(ArrayView<W16> q16, ArrayView1D<float, Stride1D.Dense> ds, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q4KVecCols + (tid >> 5)) * Q4KVecRows;
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nsb = K >> 8, rowW = nsb * 9, nTU = nsb * 4;
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int tu = lane; tu < nTU; tu += 32)
            {
                int sb = tu >> 2, t = tu & 3, so16 = n0 * rowW + sb * 9;
                int ab = sb * 8 + 2 * t;                                     // the q8_1 block of sub-block 2t (2t + 1 follows)
                W16 xa = q16.AsAligned16()[2 * ab], xb = q16.AsAligned16()[2 * ab + 1], xc = q16.AsAligned16()[2 * ab + 2], xd = q16.AsAligned16()[2 * ab + 3];
                float da0 = ds[2 * ab], sa0 = ds[2 * ab + 1], da1 = ds[2 * ab + 2], sa1 = ds[2 * ab + 3];
                p0 += Q4KDp4aUnit(w16, so16, t, xa, xb, xc, xd, da0, sa0, da1, sa1);
                if (r1) p1 += Q4KDp4aUnit(w16, so16 + rowW, t, xa, xb, xc, xd, da0, sa0, da1, sa1);
                if (r2) p2 += Q4KDp4aUnit(w16, so16 + 2 * rowW, t, xa, xb, xc, xd, da0, sa0, da1, sa1);
                if (r3) p3 += Q4KDp4aUnit(w16, so16 + 3 * rowW, t, xa, xb, xc, xd, da0, sa0, da1, sa1);
            }
        }
        for (int off = 16; off > 0; off >>= 1)
        {
            p0 += Warp.ShuffleXor(p0, off); p1 += Warp.ShuffleXor(p1, off);
            p2 += Warp.ShuffleXor(p2, off); p3 += Warp.ShuffleXor(p3, off);
        }
        if (lane == 0)
        {
            if (r0) output[n0] = p0;
            if (r1) output[n0 + 1] = p1;
            if (r2) output[n0 + 2] = p2;
            if (r3) output[n0 + 3] = p3;
        }
    }

    // M = 2..RowsMax Q4_K rows on GemvQ4_KVecShuffleImpl's layout (a warp per Q4KVecRows outputs, a lane per t-unit, 128-bit loads, shuffle reduction) with
    // the rows in an inner loop: a t-unit's weights come from DRAM once and serve every row from L1. Row m's sums are the one-row kernel's expression in the
    // same order with the same reduction, so each row equals GemvQ4_KVecShuffleImpl on that row bit for bit (a speculative check = the decode steps).
    private static void GemvRowsQ4_KVecImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q4KVecCols + (tid >> 5)) * Q4KVecRows;
        int nsb = K >> 8, rowW = nsb * 9, nTU = nsb * 4, k4 = K >> 2;
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        float a00 = 0f, a01 = 0f, a02 = 0f, a03 = 0f, a10 = 0f, a11 = 0f, a12 = 0f, a13 = 0f, a20 = 0f, a21 = 0f, a22 = 0f, a23 = 0f, a30 = 0f, a31 = 0f, a32 = 0f, a33 = 0f;
        float a40 = 0f, a41 = 0f, a42 = 0f, a43 = 0f, a50 = 0f, a51 = 0f, a52 = 0f, a53 = 0f, a60 = 0f, a61 = 0f, a62 = 0f, a63 = 0f, a70 = 0f, a71 = 0f, a72 = 0f, a73 = 0f;
        if (r0)
        {
            for (int tu = lane; tu < nTU; tu += 32)
            {
                int sb = tu >> 2, t = tu & 3, so16 = n0 * rowW + sb * 9;
                for (int m = 0; m < M; m++)
                {
                    int xb = m * k4 + (sb << 6) + 16 * t;
                    var xl0 = x4.AsAligned16()[xb]; var xl1 = x4.AsAligned16()[xb + 1]; var xl2 = x4.AsAligned16()[xb + 2]; var xl3 = x4.AsAligned16()[xb + 3];
                    var xl4 = x4.AsAligned16()[xb + 4]; var xl5 = x4.AsAligned16()[xb + 5]; var xl6 = x4.AsAligned16()[xb + 6]; var xl7 = x4.AsAligned16()[xb + 7];
                    var xh0 = x4.AsAligned16()[xb + 8]; var xh1 = x4.AsAligned16()[xb + 9]; var xh2 = x4.AsAligned16()[xb + 10]; var xh3 = x4.AsAligned16()[xb + 11];
                    var xh4 = x4.AsAligned16()[xb + 12]; var xh5 = x4.AsAligned16()[xb + 13]; var xh6 = x4.AsAligned16()[xb + 14]; var xh7 = x4.AsAligned16()[xb + 15];
                    float sl = Sum16(xl0, xl1, xl2, xl3) + Sum16(xl4, xl5, xl6, xl7), shh = Sum16(xh0, xh1, xh2, xh3) + Sum16(xh4, xh5, xh6, xh7);
                    float v0 = Q4KTUnit(w16, so16, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh);
                    float v1 = r1 ? Q4KTUnit(w16, so16 + rowW, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh) : 0f;
                    float v2 = r2 ? Q4KTUnit(w16, so16 + 2 * rowW, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh) : 0f;
                    float v3 = r3 ? Q4KTUnit(w16, so16 + 3 * rowW, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh) : 0f;
                    if (m == 0) { a00 += v0; a01 += v1; a02 += v2; a03 += v3; }
                    else if (m == 1) { a10 += v0; a11 += v1; a12 += v2; a13 += v3; }
                    else if (m == 2) { a20 += v0; a21 += v1; a22 += v2; a23 += v3; }
                    else if (m == 3) { a30 += v0; a31 += v1; a32 += v2; a33 += v3; }
                    else if (m == 4) { a40 += v0; a41 += v1; a42 += v2; a43 += v3; }
                    else if (m == 5) { a50 += v0; a51 += v1; a52 += v2; a53 += v3; }
                    else if (m == 6) { a60 += v0; a61 += v1; a62 += v2; a63 += v3; }
                    else { a70 += v0; a71 += v1; a72 += v2; a73 += v3; }
                }
            }
        }
        ReduceStore4(output, lane, 0, N, n0, a00, a01, a02, a03);
        ReduceStore4(output, lane, 1, N, n0, a10, a11, a12, a13);
        if (M > 2) ReduceStore4(output, lane, 2, N, n0, a20, a21, a22, a23);
        if (M > 3) ReduceStore4(output, lane, 3, N, n0, a30, a31, a32, a33);
        if (M > 4) ReduceStore4(output, lane, 4, N, n0, a40, a41, a42, a43);
        if (M > 5) ReduceStore4(output, lane, 5, N, n0, a50, a51, a52, a53);
        if (M > 6) ReduceStore4(output, lane, 6, N, n0, a60, a61, a62, a63);
        if (M > 7) ReduceStore4(output, lane, 7, N, n0, a70, a71, a72, a73);
    }

    // a warp's four outputs of row m: the lanes' sums reduced by GemvQ4_KVecShuffleImpl's shuffles, lane 0 stores them (output row m: [m * N + n])
    private static void ReduceStore4(ArrayView1D<float, Stride1D.Dense> output, int lane, int m, int N, int n0, float p0, float p1, float p2, float p3)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            p0 += Warp.ShuffleXor(p0, off); p1 += Warp.ShuffleXor(p1, off);
            p2 += Warp.ShuffleXor(p2, off); p3 += Warp.ShuffleXor(p3, off);
        }
        if (lane == 0)
        {
            int o = m * N + n0;
            if (n0 < N) output[o] = p0;
            if (n0 + 1 < N) output[o + 1] = p1;
            if (n0 + 2 < N) output[o + 2] = p2;
            if (n0 + 3 < N) output[o + 3] = p3;
        }
    }

    // one lane's partial sums of a warp's Q4KVecRows outputs (GemvQ4_KVecImpl and GemvQ4_KVecShuffleImpl share it; they differ only in the reduction)
    private static Vec4LoadMatMul.F4 Q4KVecLaneSums(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w16, int K, int N, int n0, int lane)
    {
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nsb = K >> 8, rowW = nsb * 9, nTU = nsb * 4;           // a super-block is 144 B = 9 W16
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int tu = lane; tu < nTU; tu += 32)
            {
                int sb = tu >> 2, t = tu & 3, so16 = n0 * rowW + sb * 9;
                int xb = (sb << 6) + 16 * t;                                 // float4 index of value sb*256 + 64t
                var xl0 = x4.AsAligned16()[xb]; var xl1 = x4.AsAligned16()[xb + 1]; var xl2 = x4.AsAligned16()[xb + 2]; var xl3 = x4.AsAligned16()[xb + 3];
                var xl4 = x4.AsAligned16()[xb + 4]; var xl5 = x4.AsAligned16()[xb + 5]; var xl6 = x4.AsAligned16()[xb + 6]; var xl7 = x4.AsAligned16()[xb + 7];
                var xh0 = x4.AsAligned16()[xb + 8]; var xh1 = x4.AsAligned16()[xb + 9]; var xh2 = x4.AsAligned16()[xb + 10]; var xh3 = x4.AsAligned16()[xb + 11];
                var xh4 = x4.AsAligned16()[xb + 12]; var xh5 = x4.AsAligned16()[xb + 13]; var xh6 = x4.AsAligned16()[xb + 14]; var xh7 = x4.AsAligned16()[xb + 15];
                float sl = Sum16(xl0, xl1, xl2, xl3) + Sum16(xl4, xl5, xl6, xl7), shh = Sum16(xh0, xh1, xh2, xh3) + Sum16(xh4, xh5, xh6, xh7);
                p0 += Q4KTUnit(w16, so16, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh);
                if (r1) p1 += Q4KTUnit(w16, so16 + rowW, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh);
                if (r2) p2 += Q4KTUnit(w16, so16 + 2 * rowW, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh);
                if (r3) p3 += Q4KTUnit(w16, so16 + 3 * rowW, t, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sl, shh);
            }
        }
        return new Vec4LoadMatMul.F4 { A = p0, B = p1, C = p2, D = p3 };
    }

    // Q6_K (210 B per 256: 128 B low nibbles, 64 B high bit pairs, 16 int8 scales, fp16 d): a thread per 16 values (one half, four l of the 32: values l, l + 32,
    // l + 64, l + 96 of the half, each l a byte of three words), value = d * sc * (q - 32)
    private static void GemvRowsQ6_KImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int n = Grid.IdxX, tid = Group.IdxX;
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, a4 = 0f, a5 = 0f, a6 = 0f, a7 = 0f;
        if (n < N)
        {
            int nsb = K >> 8, rowBase = n * nsb * 210, units = nsb * 16;
            for (int u = tid; u < units; u += GemvGroupSize)
            {
                int sb = u >> 4, h = (u >> 3) & 1, g = u & 7, so = rowBase + sb * 210, l = 4 * g;
                float d = HalfBits(ReadU16(w, so + 208));
                int sc = so + 192 + 8 * h + (l >> 4);
                float s0 = d * SignExtend8(ReadByte(w, sc)), s2 = d * SignExtend8(ReadByte(w, sc + 2)), s4 = d * SignExtend8(ReadByte(w, sc + 4)), s6 = d * SignExtend8(ReadByte(w, sc + 6));
                int qa = ReadWordAt(w, so + 64 * h + l), qb = ReadWordAt(w, so + 64 * h + l + 32), qh = ReadWordAt(w, so + 128 + 32 * h + l);
                // byte i of each word: A = ql[l + i], B = ql[l + 32 + i], H = qh[l + i]
                float e00 = s0 * ((((qa) & 0xF) | (((qh) & 3) << 4)) - 32), e01 = s0 * ((((qa >> 8) & 0xF) | (((qh >> 8) & 3) << 4)) - 32);
                float e02 = s0 * ((((qa >> 16) & 0xF) | (((qh >> 16) & 3) << 4)) - 32), e03 = s0 * ((((qa >> 24) & 0xF) | (((qh >> 24) & 3) << 4)) - 32);
                float e10 = s2 * ((((qb) & 0xF) | (((qh >> 2) & 3) << 4)) - 32), e11 = s2 * ((((qb >> 8) & 0xF) | (((qh >> 10) & 3) << 4)) - 32);
                float e12 = s2 * ((((qb >> 16) & 0xF) | (((qh >> 18) & 3) << 4)) - 32), e13 = s2 * ((((qb >> 24) & 0xF) | (((qh >> 26) & 3) << 4)) - 32);
                float e20 = s4 * ((((qa >> 4) & 0xF) | (((qh >> 4) & 3) << 4)) - 32), e21 = s4 * ((((qa >> 12) & 0xF) | (((qh >> 12) & 3) << 4)) - 32);
                float e22 = s4 * ((((qa >> 20) & 0xF) | (((qh >> 20) & 3) << 4)) - 32), e23 = s4 * ((((qa >> 28) & 0xF) | (((qh >> 28) & 3) << 4)) - 32);
                float e30 = s6 * ((((qb >> 4) & 0xF) | (((qh >> 6) & 3) << 4)) - 32), e31 = s6 * ((((qb >> 12) & 0xF) | (((qh >> 14) & 3) << 4)) - 32);
                float e32 = s6 * ((((qb >> 20) & 0xF) | (((qh >> 22) & 3) << 4)) - 32), e33 = s6 * ((((qb >> 28) & 0xF) | (((qh >> 30) & 3) << 4)) - 32);
                int k = (sb << 8) + 128 * h + l;
                for (int r = 0; r < M; r++)
                {
                    int o = r * K + k;
                    float v = Dot4(input, o, e00, e01, e02, e03) + Dot4(input, o + 32, e10, e11, e12, e13) + Dot4(input, o + 64, e20, e21, e22, e23) + Dot4(input, o + 96, e30, e31, e32, e33);
                    if (r == 0) a0 += v; else if (r == 1) a1 += v; else if (r == 2) a2 += v; else if (r == 3) a3 += v;
                    else if (r == 4) a4 += v; else if (r == 5) a5 += v; else if (r == 6) a6 += v; else a7 += v;
                }
            }
        }
        ReduceRows(output, M, N, n, tid, a0, a1, a2, a3, a4, a5, a6, a7);
    }

    /// <summary>M &gt; 1 on <see cref="TiledGemmImpl"/> where the tuned kernels do not take it (default on). GGUF_GEMM_TILED=0 turns it off (the per-element kernel: the A/B).</summary>
    public static bool EnableTiledGemm = Environment.GetEnvironmentVariable("GGUF_GEMM_TILED") != "0";
    /// <summary>Tests: M &gt; 1 on <see cref="TiledGemmImpl"/> even where a tuned kernel would take it (its gate runs it on every backend).</summary>
    public static bool ForceTiledGemm;
    private const int TgM = 64, TgN = 64, TgK = 16, TgThreads = 256;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _tiledGemm;

    /// <summary>Rows of a tile of <see cref="TiledGemmImpl"/>: 64 rows of 64 outputs, or 32 rows of 128 where those hold all rows. With one shape only, two of three threads had no row to work for in a prompt of 20 tokens.</summary>
    internal static int TileRows(int M) => M <= 32 ? 32 : 64;
    private const int TileOutputs = TgM * TgN;        // of 256 threads with 4 x 4 each
    private bool Tiles(int K) => EnableTiledGemm && _accelerator.AcceleratorType != AcceleratorType.WebGL && _accelerator.MaxGroupSize.X >= TgThreads && K % TgK == 0;
    private static KernelConfig TileGroups(int M, int N) { int rows = TileRows(M), columns = TileOutputs / rows; return new KernelConfig((M + rows - 1) / rows * ((N + columns - 1) / columns), TgThreads); }
    private void ForwardTiled(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> weights, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, int code)
    {
        _tiledGemm ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(TiledGemmImpl);
        _tiledGemm(TileGroups(M, N), input, weights, output, M, K, N, code); LastGemmKernel = "tiled";
    }

    // The tiled GEMM for every block type: group g = (64 rows of M) x (64 outputs of N), or 32 x 128 (TileRows), 256 threads, each a 4 x 4 block of outputs in registers.
    // Each K step of 16 loads the input tile and dequantizes the weight tile (DecodeOf: 4 values a thread, or 8) into shared memory once, both read from global memory
    // with consecutive threads on consecutive k and stored k-major, then every thread takes 16 FMAs per k from 8 shared reads. 12 KB of shared memory (WebGPU
    // allows 16 KB); the K loop's bound is a kernel scalar (the WGSL backend keeps its barriers in uniform control flow). An output's bits do not depend on the tile's shape.
    private static void TiledGemmImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, int code)
    {
        int g = Grid.IdxX, t = Group.IdxX;
        int rows = TileRows(M), columns = TileOutputs / rows, across = columns / 4;
        int tilesN = (N + columns - 1) / columns;
        int m0 = (g / tilesN) * rows, n0 = (g % tilesN) * columns;
        var As = SharedMemory.Allocate<float>(TgK * TgM);           // [k][m]
        var Ws = SharedMemory.Allocate<float>(TgK * TgN * 2);       // [k][n]
        int tm = (t / across) * 4, tn = (t % across) * 4;
        int rowBytes = RowBytesOf(code, K);
        float c00 = 0f, c01 = 0f, c02 = 0f, c03 = 0f, c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f;
        float c20 = 0f, c21 = 0f, c22 = 0f, c23 = 0f, c30 = 0f, c31 = 0f, c32 = 0f, c33 = 0f;
        for (int k0 = 0; k0 < K; k0 += TgK)
        {
            for (int e = t; e < rows * TgK; e += TgThreads)
            {
                int r = e / TgK, kk = e % TgK, m = m0 + r;
                As[kk * rows + r] = m < M ? input[(long)m * K + k0 + kk] : 0f;
            }
            for (int e = t; e < columns * TgK; e += TgThreads)
            {
                int c = e / TgK, kk = e % TgK, n = n0 + c;
                Ws[kk * columns + c] = n < N ? DecodeOf(code, w, n * rowBytes, k0 + kk) : 0f;
            }
            Group.Barrier();
            for (int kk = 0; kk < TgK; kk++)
            {
                int a = kk * rows + tm, b = kk * columns + tn;
                float a0 = As[a], a1 = As[a + 1], a2 = As[a + 2], a3 = As[a + 3];
                float b0 = Ws[b], b1 = Ws[b + 1], b2 = Ws[b + 2], b3 = Ws[b + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }
        StoreTile(output, M, N, m0 + tm, n0 + tn, c00, c01, c02, c03);
        StoreTile(output, M, N, m0 + tm + 1, n0 + tn, c10, c11, c12, c13);
        StoreTile(output, M, N, m0 + tm + 2, n0 + tn, c20, c21, c22, c23);
        StoreTile(output, M, N, m0 + tm + 3, n0 + tn, c30, c31, c32, c33);
    }

    // one row of a thread's 4 x 4 block, the outputs past M or N left out
    private static void StoreTile(ArrayView1D<float, Stride1D.Dense> output, int M, int N, int m, int n, float v0, float v1, float v2, float v3)
    {
        if (m >= M) return;
        long o = (long)m * N;
        if (n < N) output[o + n] = v0;
        if (n + 1 < N) output[o + n + 1] = v1;
        if (n + 2 < N) output[o + n + 2] = v2;
        if (n + 3 < N) output[o + n + 3] = v3;
    }

    /// <summary>The block type as the code <see cref="DecodeOf"/> and <see cref="RowBytesOf"/> take (one kernel for every supported type).</summary>
    internal static int TypeCode(GGMLType type) => type switch { GGMLType.Q8_0 => 0, GGMLType.Q4_0 => 1, GGMLType.Q4_1 => 2, GGMLType.Q5_0 => 3, GGMLType.Q4_K => 4, GGMLType.Q6_K => 5,
        GGMLType.F16 => 7, GGMLType.BF16 => 8, GGMLType.Q8_0G => 9, GGMLType.IQ4_NL => 10, GGMLType.Q5_K => 11, GGMLType.MXFP4 => 6,
        _ => throw new NotSupportedException($"{type} has no decoder for one value (DecodeOf); the products that read it: Forward, ForwardRows, ForwardExpertRows, ExpertsGateUp, ExpertsDown") };
    private const int TypeCodes = 12;   // one past the largest
    /// <summary>Bytes of one row of K values of the block type <paramref name="code"/>.</summary>
    internal static int RowBytesOf(int code, int K) => code switch { 0 or 9 => K / 32 * 34, 1 => K / 32 * 18, 2 => K / 32 * 20, 3 => K / 32 * 22, 4 => K / 256 * 144, 5 => K / 256 * 210,
        7 or 8 => K * 2, 10 => K / 32 * 18, 11 => K / 256 * 176, _ => K / 32 * 17 };
    /// <summary>Value <paramref name="k"/> of the row starting at byte <paramref name="rowBase"/> of block type <paramref name="code"/> (callable from other kernels).</summary>
    internal static float DecodeOf(int code, ArrayView1D<int, Stride1D.Dense> w, int rowBase, int k) => code switch
    {
        0 => DecodeQ8_0Element(w, rowBase, k),
        1 => DecodeQ4_0Element(w, rowBase, k),
        2 => DecodeQ4_1Element(w, rowBase, k),
        3 => DecodeQ5_0Element(w, rowBase, k),
        4 => DecodeQ4KElement(w, rowBase, k),
        5 => DecodeQ6KElement(w, rowBase, k),
        7 => DecodeF16Element(w, rowBase, k),
        8 => DecodeBF16Element(w, rowBase, k),
        9 => DecodeQ8_0GElement(w, rowBase, k),
        10 => DecodeIQ4NLElement(w, rowBase, k),
        11 => DecodeQ5KElement(w, rowBase, k),
        _ => DecodeMXFP4Element(w, rowBase, k),
    };

    private static void GemvRowsImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2], code = p[3];
        int n = Grid.IdxX, tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(GemvGroupSize * RowsMax);
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, a4 = 0f, a5 = 0f, a6 = 0f, a7 = 0f;
        if (n < N)
        {
            int rowBase = n * RowBytesOf(code, K);
            for (int k = tid; k < K; k += GemvGroupSize)
            {
                float wv = DecodeOf(code, w, rowBase, k);
                a0 = float.MultiplyAddEstimate(input[k], wv, a0);
                if (M > 1) a1 = float.MultiplyAddEstimate(input[K + k], wv, a1);
                if (M > 2) a2 = float.MultiplyAddEstimate(input[2 * K + k], wv, a2);
                if (M > 3) a3 = float.MultiplyAddEstimate(input[3 * K + k], wv, a3);
                if (M > 4) a4 = float.MultiplyAddEstimate(input[4 * K + k], wv, a4);
                if (M > 5) a5 = float.MultiplyAddEstimate(input[5 * K + k], wv, a5);
                if (M > 6) a6 = float.MultiplyAddEstimate(input[6 * K + k], wv, a6);
                if (M > 7) a7 = float.MultiplyAddEstimate(input[7 * K + k], wv, a7);
            }
        }
        sh[tid] = a0; sh[GemvGroupSize + tid] = a1; sh[2 * GemvGroupSize + tid] = a2; sh[3 * GemvGroupSize + tid] = a3;
        sh[4 * GemvGroupSize + tid] = a4; sh[5 * GemvGroupSize + tid] = a5; sh[6 * GemvGroupSize + tid] = a6; sh[7 * GemvGroupSize + tid] = a7;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                for (int r = 0; r < RowsMax; r++) sh[r * GemvGroupSize + tid] += sh[r * GemvGroupSize + tid + stride];
            Group.Barrier();
        }
        if (tid < M && n < N) output[(long)tid * N + n] = sh[tid * GemvGroupSize];
    }

    // ── Q8_0 GEMV (M==1): 34B/32 = [d:fp16][32×int8], value = q·d ──
    private static void GemvDequantQ8_0Impl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        float partial = 0f;
        if (n < N)
        {
            int rowBase = n * (K / 32 * 34);
            for (int k = tid; k < K; k += GemvGroupSize)
                partial = float.MultiplyAddEstimate(input[k], DecodeQ8_0Element(w, rowBase, k), partial);
        }
        sh[tid] = partial;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        if (tid == 0 && n < N) output[n] = sh[0];
    }

    /// <summary>Decode element <paramref name="col"/> of a Q8_0 row (34B/32: [d:fp16][32×int8]; value = q·d).</summary>
    /// <summary>Value <paramref name="col"/> of an F16 row (two little-endian bytes, exact incl. subnormals).</summary>
    internal static float DecodeF16Element(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int o = rowByteBase + 2 * col;
        return HalfBits(ReadByte(w, o) | (ReadByte(w, o + 1) << 8));
    }

    /// <summary>Value <paramref name="col"/> of a BF16 row (the float's high half).</summary>
    internal static float DecodeBF16Element(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int o = rowByteBase + 2 * col;
        return Interop.IntAsFloat((uint)((ReadByte(w, o) | (ReadByte(w, o + 1) << 8)) << 16));
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _perElementOf;

    // --- WebGL, long rows: no thread walks a whole row ---
    // Every per-element kernel here gives an output one thread that decodes and sums K weights, several texel fetches each. WebGL has no shared memory to
    // split that with, and Apple's driver silently aborts such draws once they are long (12-16: a 4,864-wide MLP projection, found by ILGPU's WebGL canary;
    // every later draw in the page then returned zeros). Partial sums of WebGLKChunk weights first, then one thread an output over its partials.
    /// <summary>The longest row (weights) one WebGL thread decodes and sums alone.</summary>
    internal const int WebGLSerialKMax = 1024;
    private const int WebGLKChunk = 512;
    /// <summary>
    /// Partial sums (threads) a draw; bounds the scratch, not a known GPU limit. One draw of 589,824 threads broke an Apple GPU's context once, after two
    /// identical ones passed (12-16, run 174, dispatch 633 of a long-lived context). Unexplained: Data ran the same shader at that size 72 times, and a
    /// simpler one at 1,048,576 threads, without a break, in fresh contexts. ILGPU 5.4.79 reports such a break by the kernel's name.
    /// </summary>
    private const int WebGLPartialsMax = 1 << 20;
    private readonly Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>?[] _glPartial = new Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>?[TypeCodes];   // by TypeCode
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _glCombine;
    private MemoryBuffer1D<float, Stride1D.Dense>? _glPartials;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredGlPartials = new();

    private void ForwardChunkedWebGL(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, int code)
    {
        var partialOf = _glPartial[code] ??= code switch
        {
            0 => LoadPartial<RowQ8_0>(), 1 => LoadPartial<RowQ4_0>(), 2 => LoadPartial<RowQ4_1>(), 3 => LoadPartial<RowQ5_0>(), 4 => LoadPartial<RowQ4K>(),
            5 => LoadPartial<RowQ6K>(), 7 => LoadPartial<RowF16>(), 8 => LoadPartial<RowBF16>(), 9 => LoadPartial<RowQ8_0G>(), 10 => LoadPartial<RowIQ4NL>(), 11 => LoadPartial<RowQ5K>(), _ => LoadPartial<RowMXFP4>(),
        };
        ChunkedWebGL(output, M, K, N, (threads, partials, o0) => partialOf(threads, input, w, partials, o0, K, N));
    }

    /// <summary><paramref name="partialOf"/>(threads, partials, o0) launches the partial sums of the outputs from o0 on, <see cref="WebGLKChunk"/> weights a thread; one thread an output adds them up.</summary>
    private void ChunkedWebGL(ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, Action<int, ArrayView1D<float, Stride1D.Dense>, int> partialOf)
    {
        int parts = (K + WebGLKChunk - 1) / WebGLKChunk;
        int total = M * N, batch = Math.Clamp(WebGLPartialsMax / parts, 1, total);   // outputs a draw
        int need = batch * parts;
        if (_glPartials == null || _glPartials.Length < need)
        {
            if (_glPartials != null) _retiredGlPartials.Add(_glPartials);   // queued work may still read it: freed with the kernels
            _glPartials = _accelerator.Allocate1D<float>(need);
        }
        _glCombine ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(CombinePartialsImpl);
        for (int o0 = 0; o0 < total; o0 += batch)
        {
            int n = Math.Min(batch, total - o0);
            var partials = _glPartials.View.SubView(0, n * parts);
            partialOf(n * parts, partials, o0);
            _glCombine(n, partials, output.SubView(o0, n), parts);
        }
        LastGemmKernel = "webgl-chunked";
    }

    // One kernel a format: with DecodeOf's switch inside the loop all ten decoders sat in one 101 KB shader, slow to compile. It runs no faster for it
    // (MEASURED on an Apple M6, 12-16, Data: a constant format against the run-time switch, 59 vs 59 to 299 vs 299 ms: Metal does not flatten the switch).
    private interface IRowFormat { static abstract int Code { get; } static abstract float Decode(ArrayView1D<int, Stride1D.Dense> w, int rowBase, int k); }
    private struct RowQ8_0 : IRowFormat { public static int Code => 0; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ8_0Element(w, r, k); }
    private struct RowQ4_0 : IRowFormat { public static int Code => 1; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ4_0Element(w, r, k); }
    private struct RowQ4_1 : IRowFormat { public static int Code => 2; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ4_1Element(w, r, k); }
    private struct RowQ5_0 : IRowFormat { public static int Code => 3; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ5_0Element(w, r, k); }
    private struct RowQ4K : IRowFormat { public static int Code => 4; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ4KElement(w, r, k); }
    private struct RowQ6K : IRowFormat { public static int Code => 5; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ6KElement(w, r, k); }
    private struct RowMXFP4 : IRowFormat { public static int Code => 6; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeMXFP4Element(w, r, k); }
    private struct RowF16 : IRowFormat { public static int Code => 7; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeF16Element(w, r, k); }
    private struct RowBF16 : IRowFormat { public static int Code => 8; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeBF16Element(w, r, k); }
    private struct RowQ8_0G : IRowFormat { public static int Code => 9; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ8_0GElement(w, r, k); }
    private struct RowIQ4NL : IRowFormat { public static int Code => 10; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeIQ4NLElement(w, r, k); }
    private struct RowQ5K : IRowFormat { public static int Code => 11; public static float Decode(ArrayView1D<int, Stride1D.Dense> w, int r, int k) => DecodeQ5KElement(w, r, k); }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int> LoadPartial<TRow>() where TRow : struct, IRowFormat
        => _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(PartialRowOfImpl<TRow>);

    private static void PartialRowOfImpl<TRow>(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> partials, int o0, int K, int N) where TRow : struct, IRowFormat
    {
        int parts = (K + WebGLKChunk - 1) / WebGLKChunk;
        int o = o0 + idx / parts, k0 = (idx % parts) * WebGLKChunk, k1 = IntrinsicMath.Min(k0 + WebGLKChunk, K);
        int row = (o / N) * K, rowBase = (o % N) * RowBytesOf(TRow.Code, K);
        float sum = 0f;
        for (int k = k0; k < k1; k++) sum = float.MultiplyAddEstimate(input[row + k], TRow.Decode(w, rowBase, k), sum);
        partials[idx] = sum;
    }

    private static void CombinePartialsImpl(Index1D o, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<float, Stride1D.Dense> output, int parts)
    {
        float sum = 0f;
        for (int i = 0; i < parts; i++) sum += partials[o * parts + i];
        output[o] = sum;
    }

    // a thread per output, any type through DecodeOf (F16 / BF16 on WebGL: no shared memory)
    private static void PerElementOfImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, int code)
    {
        int m = idx / N, n = idx % N;
        if (m >= M) return;
        int rowBase = n * RowBytesOf(code, K);
        float sum = 0f;
        for (int k = 0; k < K; k++) sum = float.MultiplyAddEstimate(input[(long)m * K + k], DecodeOf(code, w, rowBase, k), sum);
        output[idx] = sum;
    }

    // ── Q8_0G: Q8_0 regrouped in place (GGMLType.Q8_0G). MEASURED 2026-11-06 (Bench_Q8RepackedLayout_Gemv: DRAM-cold slices, WebGPU timed by timestamped
    //    plan replay) the one-row GEMV on it against the native layout's best kernel: WebGPU (Chrome, RTX 4070) o-proj 281 -> 314, q|k 302 -> 351, gate|up
    //    363 -> 440, down 334 -> 405 GB/s; CUDA 321 -> 340, 337 -> 386, 438 -> 442, 404 -> 423. The native blocks are 34 bytes, so every read was a 32-bit word
    //    recombined across a 2-byte boundary; regrouped, the quants are 16-byte chunks and a group's scales one 16-byte header. ──

    /// <summary>
    /// Regroups Q8_0 rows IN PLACE into <see cref="GGMLType.Q8_0G"/> (no extra memory): each 272-byte span of 8 blocks becomes the 8 fp16 scales then the 256
    /// int8 values. <paramref name="groups"/> = bytes / 272 (K a multiple of 256, so a row is whole groups). The view must start 4-byte aligned.
    /// </summary>
    public void RepackQ8_0Grouped(ArrayView1D<byte, Stride1D.Dense> w, long groups)
    {
        if (groups <= 0) return;
        if (groups * 272 > w.Length) throw new ArgumentOutOfRangeException(nameof(groups));
        if (!GroupReduce.Supported(_accelerator, 64))
        {
            // WebGL (Kernels.GroupReduce): no shared memory, one store per thread at its own index - so a chunk of spans is copied aside and every regrouped
            // word is built from the copy by its own thread. The copy is instance-owned and reused (a browser backend must not free what a queued dispatch reads).
            var words = w.SubView(0, groups * 272).Cast<byte, int>();
            _repackQ8GTemp ??= _accelerator.Allocate1D<int>(RepackFlatChunkGroups * 68);
            _repackQ8GFlat ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(RepackQ8_0GroupedFlatImpl);
            for (long g0 = 0; g0 < groups; g0 += RepackFlatChunkGroups)
            {
                int n = (int)Math.Min(RepackFlatChunkGroups, groups - g0) * 68;
                var chunk = words.SubView(g0 * 68, n);
                _repackQ8GTemp.View.SubView(0, n).CopyFrom(chunk);
                _repackQ8GFlat(n, _repackQ8GTemp.View, chunk);
            }
            return;
        }
        _repackQ8G ??= _accelerator.LoadStreamKernel<ArrayView1D<int, Stride1D.Dense>, int>(RepackQ8_0GroupedImpl);
        _repackQ8G(new KernelConfig((int)Math.Min(groups, 65535), 64), w.SubView(0, groups * 272).Cast<byte, int>(), (int)groups);
    }
    private const int RepackFlatChunkGroups = 4096;   // 4096 spans = 1.1 MB of scratch
    private MemoryBuffer1D<int, Stride1D.Dense>? _repackQ8GTemp;
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _repackQ8GFlat;
    // one thread per output word i of the chunk: word t = i % 68 of span i / 68, built from the native copy exactly as RegroupedWord builds it from shared memory
    private static void RepackQ8_0GroupedFlatImpl(Index1D i, ArrayView1D<int, Stride1D.Dense> src, ArrayView1D<int, Stride1D.Dense> w)
    {
        int span = i / 68, t = i - span * 68;
        long b = (long)span * 68;
        int word;
        if (t < 4) word = SrcU16(src, b, 68 * t) | (SrcU16(src, b, 68 * t + 34) << 16);
        else
        {
            int j = (t - 4) >> 3, o = 34 * j + 2 + (((t - 4) & 7) << 2);
            word = SrcU16(src, b, o) | (SrcU16(src, b, o + 2) << 16);
        }
        w[i] = word;
    }
    private static int SrcU16(ArrayView1D<int, Stride1D.Dense> src, long baseWord, int byteOff) => (src[baseWord + (byteOff >> 2)] >> ((byteOff & 2) << 3)) & 0xFFFF;

    // a group of 64 threads per 272-byte span (68 words; threads 0-3 also take words 64-67): all 68 words to shared memory, then each regrouped word is built
    // (words 0-3: the scale pairs of blocks 2t, 2t + 1; words 4-67: block j = (t - 4) / 8, values 4 ((t - 4) % 8) ..+3, at native byte 34 j + 2 + i: two
    // 16-bit halves). 64, not 68: the CPU accelerator caps a group at 64.
    private static void RepackQ8_0GroupedImpl(ArrayView1D<int, Stride1D.Dense> w, int groups)
    {
        var sh = SharedMemory.Allocate<int>(68);
        int t = Group.IdxX;
        for (int g = Grid.IdxX; g < groups; g += Grid.DimX)
        {
            int b = g * 68;
            sh[t] = w[b + t];
            if (t < 4) sh[64 + t] = w[b + 64 + t];
            Group.Barrier();
            int v = RegroupedWord(sh, t), v2 = t < 4 ? RegroupedWord(sh, 64 + t) : 0;
            Group.Barrier();
            w[b + t] = v;
            if (t < 4) w[b + 64 + t] = v2;
            Group.Barrier();
        }
    }
    private static int RegroupedWord(ArrayView<int> sh, int t)
    {
        if (t < 4) return ShU16(sh, 68 * t) | (ShU16(sh, 68 * t + 34) << 16);
        int j = (t - 4) >> 3, o = 34 * j + 2 + (((t - 4) & 7) << 2);
        return ShU16(sh, o) | (ShU16(sh, o + 2) << 16);
    }
    private static int ShU16(ArrayView<int> sh, int byteOff) => (sh[byteOff >> 2] >> ((byteOff & 2) << 3)) & 0xFFFF;

    // value col of a Q8_0G row starting at byte rowByteBase
    internal static float DecodeQ8_0GElement(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int gb = rowByteBase + (col >> 8) * 272;
        int blk = (col >> 5) & 7;
        float d = HalfToFloatFinite(ReadByte(w, gb + 2 * blk) | (ReadByte(w, gb + 2 * blk + 1) << 8));
        return SignExtend8(ReadByte(w, gb + 16 + (col & 255))) * d;
    }

    // M = 1, Q8_0G: a warp per Q8VecRows outputs, a lane per 16-value chunk (one 16-byte quant load, the group's 16-byte scale header), the chunk's inputs (four
    // float4) read once for the warp's rows. One buffer binding (WebGPU forbids binding one buffer twice).
    private static void GemvQ8_0GVecImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int tid = Group.IdxX, lane = tid & 31, n0 = (Grid.IdxX * Q8VecCols + (tid >> 5)) * Q8VecRows;
        float p0 = 0f, p1 = 0f, p2 = 0f, p3 = 0f;
        int nC = K >> 4, rowU = (K >> 8) * 17;                          // 16-value chunks a row; 16-byte units a row
        bool r0 = n0 < N, r1 = n0 + 1 < N, r2 = n0 + 2 < N, r3 = n0 + 3 < N;
        if (r0)
        {
            for (int c = lane; c < nC; c += 32)
            {
                var x0 = x4.AsAligned16()[4 * c]; var x1 = x4.AsAligned16()[4 * c + 1]; var x2 = x4.AsAligned16()[4 * c + 2]; var x3 = x4.AsAligned16()[4 * c + 3];
                int hu = (c >> 4) * 17, j = c & 15;
                p0 += Q8GChunk(w16, n0 * rowU + hu, j, x0, x1, x2, x3);
                if (r1) p1 += Q8GChunk(w16, (n0 + 1) * rowU + hu, j, x0, x1, x2, x3);
                if (r2) p2 += Q8GChunk(w16, (n0 + 2) * rowU + hu, j, x0, x1, x2, x3);
                if (r3) p3 += Q8GChunk(w16, (n0 + 3) * rowU + hu, j, x0, x1, x2, x3);
            }
        }
        var sh = SharedMemory.Allocate<float>(Q8VecCols * 32 * Q8VecRows);
        int wb = (tid >> 5) * 32 * Q8VecRows;
        sh[wb + lane] = p0; sh[wb + 32 + lane] = p1; sh[wb + 64 + lane] = p2; sh[wb + 96 + lane] = p3;
        Group.Barrier();
        for (int stride = 16; stride > 0; stride >>= 1)
        {
            if (lane < stride)
                for (int r = 0; r < Q8VecRows; r++) sh[wb + 32 * r + lane] += sh[wb + 32 * r + lane + stride];
            Group.Barrier();
        }
        if (lane < Q8VecRows && n0 + lane < N) output[n0 + lane] = sh[wb + 32 * lane];
    }
    // chunk j (0..15) of the group whose header is 16-byte unit gu: its values at unit gu + 1 + j, its scale (block j / 2) in the header
    private static float Q8GChunk(ArrayView<W16> w16, int gu, int j, Vec4LoadMatMul.F4 x0, Vec4LoadMatMul.F4 x1, Vec4LoadMatMul.F4 x2, Vec4LoadMatMul.F4 x3)
    {
        W16 h = w16.AsAligned16()[gu];
        W16 q = w16.AsAligned16()[gu + 1 + j];
        int sel = j >> 2, sw = sel == 0 ? h.a : sel == 1 ? h.b : sel == 2 ? h.c : h.d;
        float d = HalfBits(((j >> 1) & 1) != 0 ? (sw >> 16) & 0xFFFF : sw & 0xFFFF);
        return d * (I8x4(q.a, x0) + I8x4(q.b, x1) + I8x4(q.c, x2) + I8x4(q.d, x3));
    }

    // M = 1..8, Q8_0G, word-wise (as GemvRowsQ8_0Impl): a thread per word of 4 values; its block's scale from the group header
    private static void GemvRowsQ8_0GImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int n = Grid.IdxX, tid = Group.IdxX;
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, a4 = 0f, a5 = 0f, a6 = 0f, a7 = 0f;
        if (n < N)
        {
            int rowW = n * (K >> 8) * 68;
            for (int c = tid; c < (K >> 2); c += GemvGroupSize)
            {
                int gw = rowW + (c >> 6) * 68, j = c & 63, blk = j >> 3;
                int hw = w[gw + (blk >> 1)];
                float d = HalfBits((blk & 1) != 0 ? (hw >> 16) & 0xFFFF : hw & 0xFFFF);
                int q = w[gw + 4 + j];
                float w0 = d * ((q << 24) >> 24), w1 = d * ((q << 16) >> 24), w2 = d * ((q << 8) >> 24), w3 = d * (q >> 24);
                int k = c << 2;
                a0 += Dot4(input, k, w0, w1, w2, w3);
                if (M > 1) a1 += Dot4(input, K + k, w0, w1, w2, w3);
                if (M > 2) a2 += Dot4(input, 2 * K + k, w0, w1, w2, w3);
                if (M > 3) a3 += Dot4(input, 3 * K + k, w0, w1, w2, w3);
                if (M > 4) a4 += Dot4(input, 4 * K + k, w0, w1, w2, w3);
                if (M > 5) a5 += Dot4(input, 5 * K + k, w0, w1, w2, w3);
                if (M > 6) a6 += Dot4(input, 6 * K + k, w0, w1, w2, w3);
                if (M > 7) a7 += Dot4(input, 7 * K + k, w0, w1, w2, w3);
            }
        }
        ReduceRows(output, M, N, n, tid, a0, a1, a2, a3, a4, a5, a6, a7);
    }

    /// <summary>Q8_0G rows -> f16 words [N][K / 2] for the tensor-core prefill: a thread per block (its scale in the group header, its 32 values 16 ushorts on).</summary>
    private static void DequantQ8_0GF16Impl(Index1D idx, ArrayView<ushort> Wq, ArrayView<W16> O, int N, int K)
    {
        int nb = K >> 5, n = idx / nb, b = idx - n * nb;
        long g = ((long)n * (K >> 8) + (b >> 3)) * 136;                 // the group's first ushort (272 bytes = 136 ushorts)
        float d = HalfBits(Wq[g + (b & 7)]);
        long q = g + 8 + (b & 7) * 16;
        long o = ((long)n * (K >> 1) + ((long)b << 4)) >> 2;
        O.AsAligned16()[o] = new W16 { a = (int)Q8PairF16(Wq[q], d), b = (int)Q8PairF16(Wq[q + 1], d), c = (int)Q8PairF16(Wq[q + 2], d), d = (int)Q8PairF16(Wq[q + 3], d) };
        O.AsAligned16()[o + 1] = new W16 { a = (int)Q8PairF16(Wq[q + 4], d), b = (int)Q8PairF16(Wq[q + 5], d), c = (int)Q8PairF16(Wq[q + 6], d), d = (int)Q8PairF16(Wq[q + 7], d) };
        O.AsAligned16()[o + 2] = new W16 { a = (int)Q8PairF16(Wq[q + 8], d), b = (int)Q8PairF16(Wq[q + 9], d), c = (int)Q8PairF16(Wq[q + 10], d), d = (int)Q8PairF16(Wq[q + 11], d) };
        O.AsAligned16()[o + 3] = new W16 { a = (int)Q8PairF16(Wq[q + 12], d), b = (int)Q8PairF16(Wq[q + 13], d), c = (int)Q8PairF16(Wq[q + 14], d), d = (int)Q8PairF16(Wq[q + 15], d) };
    }

    internal static float DecodeQ8_0Element(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int bOff = rowByteBase + (col >> 5) * 34;   // 32 values per block
        float d = HalfToFloatFinite(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
        int q = SignExtend8(ReadByte(w, bOff + 2 + (col & 31)));
        return q * d;
    }

    // ── Q4_0 GEMV (M==1): 18B/32 = [d:fp16][16 packed nibbles]; el j=low nibble of byte j, el j+16=high; value=(nib-8)·d ──
    private static void GemvDequantQ4_0Impl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        float partial = 0f;
        if (n < N)
        {
            int rowBase = n * (K / 32 * 18);
            for (int k = tid; k < K; k += GemvGroupSize)
                partial = float.MultiplyAddEstimate(input[k], DecodeQ4_0Element(w, rowBase, k), partial);
        }
        sh[tid] = partial;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        if (tid == 0 && n < N) output[n] = sh[0];
    }

    // MXFP4 GEMV (M==1 decode hot path): one thread GROUP per output column n, coalesced strided-k read +
    // shared-mem tree reduction. Mirror of GemvDequantQ4_0Impl with the MXFP4 row stride (17B/block) and
    // decode. Browser-GPU backends are excluded by the caller (WebGL = no shared mem; WebGPU = perf) and
    // fall through to the per-element GEMM — same as every other type.
    private static void GemvDequantMXFP4Impl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        float partial = 0f;
        if (n < N)
        {
            int rowBase = n * (K / 32 * 17);
            for (int k = tid; k < K; k += GemvGroupSize)
                partial = float.MultiplyAddEstimate(input[k], DecodeMXFP4Element(w, rowBase, k), partial);
        }
        sh[tid] = partial;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        if (tid == 0 && n < N) output[n] = sh[0];
    }

    /// <summary>Decode element <paramref name="col"/> of an MXFP4 row (17B/32: [e:E8M0][16 nibble bytes];
    /// el j = low nibble of byte j, el j+16 = high nibble of byte j; value = E2M1[nibble]·2^(e-127)).
    /// Shared by the MXFP4 GEMV; same layout inverse as the GEMM kernel.</summary>
    internal static float DecodeMXFP4Element(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int within = col & 31;
        int bOff = rowByteBase + (col >> 5) * 17;
        float d = Float8E8M0Extensions.RawBitsToFloat(ReadByte(w, bOff));
        int packed = ReadByte(w, bOff + 1 + (within & 15));
        int nib = (within >> 4) == 1 ? (packed >> 4) : (packed & 0xF);  // within>=16 -> high nibble
        return Float4E2M1Extensions.RawBitsToFloat(nib) * d;
    }

    /// <summary>Decode element <paramref name="col"/> of a Q4_0 row (18B/32: [d:fp16][16 nibble bytes];
    /// el j = low nibble of byte j, el j+16 = high nibble of byte j; value = (nibble-8)·d).</summary>
    internal static float DecodeQ4_0Element(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int within = col & 31;                       // 0..31 within the 32-value block
        int bOff = rowByteBase + (col >> 5) * 18;
        float d = HalfToFloatFinite(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
        int packed = ReadByte(w, bOff + 2 + (within & 15));
        int nib = (within >> 4) == 1 ? (packed >> 4) : (packed & 0xF);  // within>=16 -> high nibble
        return (nib - 8) * d;
    }

    /// <summary>ggml's IQ4_NL level for a 4-bit index (<c>kvalues_iq4nl</c>: -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113), read from
    /// four packed 32-bit words (byte nib &amp; 3 of word nib &gt;&gt; 2) so every backend gets it without a constant array.</summary>
    internal static int IQ4NLValue(int nib)
    {
        int q = nib >> 2;
        int word = q == 0 ? unchecked((int)0xBFAD9881) : q == 1 ? unchecked((int)0xF6EADDCF) : q == 2 ? 0x26190D01 : 0x71594535;
        int v = (word >> (8 * (nib & 3))) & 0xFF;
        return v >= 128 ? v - 256 : v;
    }

    /// <summary>IQ4_NL value <paramref name="col"/> of the row at byte <paramref name="rowByteBase"/>: 18 B/32 = [d:fp16][16 nibble bytes], element j = low
    /// nibble of byte j, j + 16 = high nibble (Q4_0's layout); value = d * <see cref="IQ4NLValue"/>(nibble) (ggml dequantize_row_iq4_nl).</summary>
    internal static float DecodeIQ4NLElement(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int within = col & 31;
        int bOff = rowByteBase + (col >> 5) * 18;
        float d = HalfToFloatFinite(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
        int packed = ReadByte(w, bOff + 2 + (within & 15));
        int nib = (within >> 4) == 1 ? (packed >> 4) : (packed & 0xF);
        return d * IQ4NLValue(nib);
    }

    // ── Q4_1 GEMV (M==1): 20B/32 = [d:fp16][m:fp16][16 packed nibbles]; el j=low nibble of byte j, el j+16=high; value=nib·d+m ──
    private static void GemvDequantQ4_1Impl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        float partial = 0f;
        if (n < N)
        {
            int rowBase = n * (K / 32 * 20);
            for (int k = tid; k < K; k += GemvGroupSize)
                partial = float.MultiplyAddEstimate(input[k], DecodeQ4_1Element(w, rowBase, k), partial);
        }
        sh[tid] = partial;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        if (tid == 0 && n < N) output[n] = sh[0];
    }

    /// <summary>Decode element <paramref name="col"/> of a Q4_1 row (20B/32: [d:fp16][m:fp16][16 nibble bytes];
    /// el j = low nibble of byte j, el j+16 = high nibble of byte j; value = nibble·d + m).</summary>
    internal static float DecodeQ4_1Element(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int within = col & 31;                       // 0..31 within the 32-value block
        int bOff = rowByteBase + (col >> 5) * 20;
        float d = HalfToFloatFinite(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
        float m = HalfToFloatFinite(ReadByte(w, bOff + 2) | (ReadByte(w, bOff + 3) << 8));
        int packed = ReadByte(w, bOff + 4 + (within & 15));
        int nib = (within >> 4) == 1 ? (packed >> 4) : (packed & 0xF);
        return nib * d + m;
    }

    // ── Q5_0 GEMV (M==1): 22B/32 = [d:fp16][qh:u32][16 nibbles]; el j=low nibble + qh bit j, el j+16=high nibble + qh bit j+16; value=((nib|xh)-16)·d ──
    private static void GemvDequantQ5_0Impl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int K = p[1], N = p[2];
        int n = Grid.IdxX;
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(GemvGroupSize);
        float partial = 0f;
        if (n < N)
        {
            int rowBase = n * (K / 32 * 22);
            for (int k = tid; k < K; k += GemvGroupSize)
                partial = float.MultiplyAddEstimate(input[k], DecodeQ5_0Element(w, rowBase, k), partial);
        }
        sh[tid] = partial;
        Group.Barrier();
        for (int stride = GemvGroupSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride) sh[tid] += sh[tid + stride];
            Group.Barrier();
        }
        if (tid == 0 && n < N) output[n] = sh[0];
    }

    /// <summary>Decode element <paramref name="col"/> of a Q5_0 row (22B/32: [d:fp16][qh:u32][16 nibble bytes];
    /// el j = low nibble of byte j, el j+16 = high nibble of byte j, each OR'd with its qh high bit at bit 4;
    /// value = ((nibble | qhBit&lt;&lt;4) - 16)·d).</summary>
    internal static float DecodeQ5_0Element(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int within = col & 31;                       // 0..31 within the 32-value block
        int bOff = rowByteBase + (col >> 5) * 22;
        float d = HalfToFloatFinite(ReadByte(w, bOff) | (ReadByte(w, bOff + 1) << 8));
        int qh = ReadByte(w, bOff + 2) | (ReadByte(w, bOff + 3) << 8)
               | (ReadByte(w, bOff + 4) << 16) | (ReadByte(w, bOff + 5) << 24);
        int packed = ReadByte(w, bOff + 6 + (within & 15));
        int nib = (within >> 4) == 1 ? (packed >> 4) : (packed & 0xF);  // within>=16 -> high nibble
        int xh = ((qh >> within) & 1) << 4;          // 5th bit for this element, at bit 4
        return ((nib | xh) - 16) * d;
    }

    /// <summary>Decode element <paramref name="col"/> of a Q4_K-quantized row whose
    /// blocks start at byte <paramref name="rowByteBase"/>. Shared by the fused MatMul
    /// and Gather kernels - ONE copy of the layout inverse. PURE INTEGER ARITHMETIC,
    /// zero branches AND zero selects: a single ternary in a dynamic-loop body multiplies
    /// the WebGL GLSL emitter's block duplication (5 selects here = 4.7MB of GLSL;
    /// this form ≈ 60KB; measured 2026-06-11 - see the kernel SHAPE WARNING above).</summary>
    /// <summary>
    /// Four consecutive Q4_K values (col a multiple of 4: one sub-block, one nibble word): the header and the sub-block scale / min are read
    /// once. Each value is <c>(d * sc) * q - dmin * m</c>, the same expression and order as <see cref="DecodeQ4KElement"/>: bit-identical.
    /// </summary>
    internal static void DecodeQ4KRun4(ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col, out float v0, out float v1, out float v2, out float v3)
    {
        int sbOff = rowByteBase + (col >> 8) * 144;
        int r = col & 255;
        int t = r >> 6, c = r & 63, l = c & 31, hi = (c >> 5) & 1;
        float d = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
        float dmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));
        int scOff = sbOff + 4;
        int j = 2 * t + hi;
        int lowBit = ((j - 4) >> 31) & 1;
        int hiBit = 1 - lowBit;
        int bj = ReadByte(w, scOff + j);
        int bj4 = ReadByte(w, scOff + j + 4);
        int bjAlt = ReadByte(w, scOff + j - 4 * hiBit);
        int sc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
        int mn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));
        float ds = d * sc, dm = dmin * mn;
        int word = w[(sbOff + 16 + 32 * t + l) >> 2];   // 4 bytes, 4-aligned: l is a multiple of 4, rows are 16-byte multiples
        int sh = 4 * hi;
        v0 = ds * ((word >> sh) & 0xF) - dm;
        v1 = ds * ((word >> (8 + sh)) & 0xF) - dm;
        v2 = ds * ((word >> (16 + sh)) & 0xF) - dm;
        v3 = ds * ((word >> (24 + sh)) & 0xF) - dm;
    }

    internal static float DecodeQ4KElement(
        ArrayView1D<int, Stride1D.Dense> w, int rowByteBase, int col)
    {
        int sbOff = rowByteBase + (col >> 8) * 144;
        int r = col & 255;
        // chunk t = r/64; within-chunk c = r%64; lane l = c%32; hi = (c>=32) as 0/1.
        int t = r >> 6;
        int c = r & 63;
        int l = c & 31;
        int hi = (c >> 5) & 1;

        float d = HalfToFloatFinite(ReadByte(w, sbOff) | (ReadByte(w, sbOff + 1) << 8));
        float dmin = HalfToFloatFinite(ReadByte(w, sbOff + 2) | (ReadByte(w, sbOff + 3) << 8));

        // ggml get_scale_min_k4(j) for j = 2t + hi, as mask arithmetic. j in 0..7;
        // lowBit = 1 when j < 4 (sign of j-4), else 0:
        //   low form  (j<4):  sc = s[j] & 63;                    m = s[j+4] & 63
        //   high form (j>=4): sc = (s[j+4]&0xF) | ((s[j-4]>>6)<<4); m = (s[j+4]>>4) | ((s[j]>>6)<<4)
        int scOff = sbOff + 4;
        int j = 2 * t + hi;
        int lowBit = ((j - 4) >> 31) & 1;
        int hiBit = 1 - lowBit;
        int bj = ReadByte(w, scOff + j);
        int bj4 = ReadByte(w, scOff + j + 4);
        int bjAlt = ReadByte(w, scOff + j - 4 * hiBit); // j (low) or j-4 (high), always in range
        int sc = lowBit * (bj & 63) + hiBit * ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
        int mn = lowBit * (bj4 & 63) + hiBit * ((bj4 >> 4) | ((bj >> 6) << 4));

        int packed = ReadByte(w, sbOff + 16 + 32 * t + l);
        int nibble = (packed >> (4 * hi)) & 0xF;
        return d * sc * nibble - dmin * mn;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Q6_K: 210 bytes per 256 values — [ql:128B][qh:64B][scales:16×int8][d:fp16]
    //  Two 128-element halves (ql+=64, qh+=32, sc+=8). Within a half, for l in
    //  0..31: el l = ql[l].lo|qh[l]&3; el l+32 = ql[l+32].lo|qh bits 2-3;
    //  el l+64 = ql[l].hi|qh bits 4-5; el l+96 = ql[l+32].hi|qh bits 6-7;
    //  all −32, scale sc[l/16 + {0,2,4,6}] (signed). value = d·sc·q.
    // ─────────────────────────────────────────────────────────────────────────
    private static void FusedDequantQ6_KImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int M = p[0], K = p[1], N = p[2];
        int m = idx / N;
        int n = idx % N;
        if (m >= M) return;

        int sbPerRow = K / 256;
        int bytesPerRow = sbPerRow * 210;
        int inBase = m * K;

        float sum = 0f;
        for (int sb = 0; sb < sbPerRow; sb++)
        {
            int sbOff = n * bytesPerRow + sb * 210;
            float d = HalfToFloat(ReadByte(w, sbOff + 208) | (ReadByte(w, sbOff + 209) << 8));
            int ql = sbOff;
            int qh = sbOff + 128;
            int sc = sbOff + 192;
            int kBase = sb * 256;

            for (int half = 0; half < 2; half++)
            {
                int y = kBase + half * 128;
                for (int l = 0; l < 32; l++)
                {
                    int isIdx = l / 16;
                    int hb = ReadByte(w, qh + l);
                    int lo0 = ReadByte(w, ql + l);
                    int lo32 = ReadByte(w, ql + l + 32);
                    int q1 = ((lo0 & 0xF) | ((hb & 3) << 4)) - 32;
                    int q2 = ((lo32 & 0xF) | (((hb >> 2) & 3) << 4)) - 32;
                    int q3 = ((lo0 >> 4) | (((hb >> 4) & 3) << 4)) - 32;
                    int q4 = ((lo32 >> 4) | (((hb >> 6) & 3) << 4)) - 32;
                    float s0 = SignExtend8(ReadByte(w, sc + isIdx));
                    float s2 = SignExtend8(ReadByte(w, sc + isIdx + 2));
                    float s4 = SignExtend8(ReadByte(w, sc + isIdx + 4));
                    float s6 = SignExtend8(ReadByte(w, sc + isIdx + 6));
                    sum = float.MultiplyAddEstimate(input[inBase + y + l], (d * s0 * q1), sum);
                    sum = float.MultiplyAddEstimate(input[inBase + y + l + 32], (d * s2 * q2), sum);
                    sum = float.MultiplyAddEstimate(input[inBase + y + l + 64], (d * s4 * q3), sum);
                    sum = float.MultiplyAddEstimate(input[inBase + y + l + 96], (d * s6 * q4), sum);
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        output[idx] = sum;
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  Helpers (inlined into kernels by the ILGPU frontend)
    // ─────────────────────────────────────────────────────────────────────────

    /// <summary>ggml get_scale_min_k4: j-th 6-bit (scale, min) pair from a Q4_K/Q5_K
    /// 12-byte scales array. Packed return: scale in bits 0-7, min in bits 8-15
    /// (kernels cannot use out params on all backends). Shared with
    /// <see cref="FusedDequantGather"/> - keep ONE copy of every block-decode helper.</summary>
    internal static int GetScaleMinK4(ArrayView1D<int, Stride1D.Dense> w, int scOff, int j)
    {
        // BRANCHLESS (ternary selects only, no if/else blocks): an if/else here, inlined
        // into the unrolled constant chunk loops of the K-quant kernels, triggered a
        // WebGL GLSL codegen path explosion - 8 sequential two-way branches per
        // super-block blew FusedDequantQ4_KImpl up to 31.5MB of GLSL (447k lines) and
        // OOM'd the browser marshaling it to the worker. Selects emit as expressions,
        // and they are the better GPU form anyway (no divergence).
        bool low = j < 4;
        int bj = ReadByte(w, scOff + j);
        int bj4 = ReadByte(w, scOff + j + 4);
        int bjAlt = ReadByte(w, scOff + (low ? j : j - 4));
        int sc = low ? (bj & 63) : ((bj4 & 0xF) | ((bjAlt >> 6) << 4));
        int mn = low ? (bj4 & 63) : ((bj4 >> 4) | ((bj >> 6) << 4));
        return sc | (mn << 8);
    }

    /// <summary>Extract a single byte from a packed int32 array.</summary>
    internal static int ReadByte(ArrayView1D<int, Stride1D.Dense> packed, int byteIndex)
    {
        int word = packed[byteIndex / 4];
        return (word >> ((byteIndex % 4) * 8)) & 0xFF;
    }

    /// <summary>Sign-extend an unsigned byte value (0..255) to a signed int — explicit
    /// int-domain arithmetic; sbyte reinterpret sign-extension is not reliable across
    /// browser backends.</summary>
    internal static int SignExtend8(int b) => (b & 0x80) != 0 ? b - 256 : b;

    /// <summary>Branchless FP16-bits → float for PER-ELEMENT loop bodies. Handles
    /// normals, subnormals, and signed zero exactly; Inf/NaN map to a large finite
    /// value (a valid GGUF weight scale is never Inf/NaN - the full-semantics
    /// <see cref="HalfToFloat"/> stays for per-block use). Zero branches/selects:
    /// the branchy version inlined twice per loop iteration multiplied the WebGL
    /// GLSL emitter's block duplication (1.2MB -> ~70KB; measured 2026-06-11).</summary>
    internal static float HalfToFloatFinite(int h)
    {
        // Built from BITS, exact on every backend: a normal half's float is sign | (exp + 112) << 23 | mant << 13, and a
        // subnormal's is mant * 2^-24 (exact: a 10-bit integer times a power of two). This used to be
        // (1 + mant / 1024) * MathF.Pow(2f, exp - 15): inlined into the dequant GEMM / GEMV inner loops, that was a separate
        // __nv_powf call per conversion on CUDA with LibDevice (SpawnDev.ILGPU 5.4.19+, 9 per TiledGemmImpl / GemvRowsImpl
        // iteration), and without LibDevice Exp(y * Log(2)), which is not exactly a power of two (scales off in their low bits).
        int sign = (h >> 15) & 1;
        int exp = (h >> 10) & 0x1F;
        int mant = h & 0x3FF;
        int normMask = (-exp) >> 31;                                     // all ones when exp > 0
        int normBits = ((exp + 112) << 23) | (mant << 13);
        int subBits = (int)Interop.FloatAsInt(mant * (1f / 16777216f));  // mant * 2^-24; mant 0 gives +0
        int bits = (normBits & normMask) | (subBits & ~normMask) | (sign << 31);
        return Interop.IntAsFloat((uint)bits);
    }

    /// <summary>Convert FP16 bits to float.</summary>
    internal static float HalfToFloat(int h)
    {
        // Finite halves (zeros, subnormals, normals) through the one bit-built conversion; only Inf / NaN differ.
        // (The zero used to be the constant `sign == 1 ? -0f : 0f`, which SpawnDev.ILGPU 5.4.20 emitted as +0 on WebGPU and
        // WebGL - reported to SpawnDev.ILGPU 2026-11-09; F16_DequantHalfToFloat_AllBitPatterns_Exact caught it.)
        if (((h >> 10) & 0x1F) == 31)
        {
            // Inf keeps its sign; NaN keeps sign and payload (half mantissa in the top of the float mantissa)
            return Interop.IntAsFloat((uint)((((h >> 15) & 1) << 31) | 0x7F800000 | ((h & 0x3FF) << 13)));
        }
        return HalfToFloatFinite(h);
    }

    /// <summary>
    /// Free the scratch buffers a growth replaced (kept until now because a queued launch could still read them). Call only when the device
    /// has finished every launch issued so far (after a synchronizing readback). Returns the bytes freed.
    /// </summary>
    public long ReleaseRetired()
    {
        long bytes = 0;
        foreach (var r in _scratchRetired)
        {
            if (r is MemoryBuffer mb) bytes += mb.LengthInBytes;
            r.Dispose();
        }
        _scratchRetired.Clear();
        return bytes;
    }

    public void Dispose() { ReleaseScratch(); _interleaved?.Dispose(); _interleaved = null; }

    /// <summary>
    /// Frees everything these kernels allocated for themselves: packed activations and weights, partial sums, parameter buffers. All of it is made again when a product needs it. Only when every launch issued so far has
    /// finished. Returns the bytes freed.
    /// </summary>
    internal long ReleaseScratch()
    {
        long freed = 0; foreach (var (made, _, _, _) in _packedInputs.Values.Concat(_packedInputs8.Values)) { freed += made.LengthInBytes; made.Dispose(); } _packedInputs.Clear(); _packedInputs8.Clear();
        void Free<T>(ref MemoryBuffer1D<T, Stride1D.Dense>? b) where T : unmanaged { if (b == null) return; freed += b.LengthInBytes; b.Dispose(); b = null; }
        void FreeAll<TKey, T>(Dictionary<TKey, MemoryBuffer1D<T, Stride1D.Dense>> all) where TKey : notnull where T : unmanaged { foreach (var b in all.Values) { freed += b.LengthInBytes; b.Dispose(); } all.Clear(); }
        freed += ReleaseWasmScratch();
        Free(ref _glPartials);
        foreach (var b in _retiredGlPartials) { freed += b.LengthInBytes; try { b.Dispose(); } catch { } }
        _retiredGlPartials.Clear();
        Free(ref _scratchA16); Free(ref _scratchA16Lo); Free(ref _promptWords); Free(ref _scratchW16); Free(ref _scratchRowScale); Free(ref _scratchInRange); Free(ref _repackQ8GTemp);
        Free(ref _mmvHi); Free(ref _mmvLo); Free(ref _mmvSums); Free(ref _mmvScl);
        Free(ref _q8Qs); Free(ref _q8Ds); Free(ref _s8Part); Free(ref _f16Part); Free(ref _kqPart);
        Free(ref _s8A); Free(ref _s8As); Free(ref _s8Az); Free(ref _w8B); Free(ref _roundedInput); Free(ref _w8D); Free(ref _s8W); Free(ref _s8Ws);
        Free(ref _scratchF16Out); Free(ref _scratchS16); Free(ref _scratchOnes);
        FreeAll(_paramsBufs); FreeAll(_rowsParams); FreeAll(_iqPlans); Free(ref _iqTable); Free(ref _iqPairs); FreeAll(_actQs); FreeAll(_actDs);
        return freed + (_interleaved?.ReleaseScratch() ?? 0) + ReleaseRetired();
    }
}
