using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using System.Numerics;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Fused multi-head attention kernel — entire attention block in a single GPU dispatch.
/// Computes: softmax(mask(Q @ K^T / sqrt(d))) @ V in one kernel, eliminating
/// 3+ dispatch boundaries (command buffer submissions on WebGPU).
///
/// Standard (unfused) attention requires 5 dispatches:
///   1. Q @ K^T (MatMul)
///   2. Scale by 1/sqrt(d) (ElementWise)
///   3. Softmax (two-pass: max + exp+sum)
///   4. Scores @ V (MatMul)
///   5. Output projection
///
/// This kernel does steps 1-4 in a single dispatch per head, with the attention matrix
/// never materialized in global memory (online softmax, single pass over KV).
///
/// MASKING (decoder LLMs - gemma4 etc.): causal + sliding-window, computed from indices
/// in-kernel (no mask tensor). Query position = kvOffset + sq, so KV-cache decode
/// (seqQ = 1 at an arbitrary position) works. Sliding window is PER CALL: gemma-style
/// 5:1 SWA/global interleaves pass their per-layer window; global layers pass
/// window &gt;= seqKV (no window constraint). The caller wires per-layer values
/// (GGUF graph wiring owns that); this kernel just honors the parameters.
///
/// SHAPE RULE: the kernel body is BRANCH-FREE - no if/else, ternaries, or early returns
/// inside the KV loop. Masking is sign-bit arithmetic driving scores to -1e10 (exp -> 0),
/// and the online-softmax max-update is MathF.Max/Exp algebra (the correction factor is
/// exactly 1 when the max does not change). Any branch construct inlined into a loop body
/// multiplies the WebGL GLSL emitter's block duplication catastrophically (31.5MB shader
/// OOM - measured 2026-06-11, repro filed to the ILGPU lane; see FusedDequantMatMul).
/// </summary>
public partial class FusedAttentionKernel : IDisposable
{
    private readonly Accelerator _accelerator;

    // Strided + native-low-p K/V variant (the KV-cache decode path): K/V read in their native type
    // (BFloat16 / float) and converted to float in-register, with a per-head element STRIDE (p[10]) that
    // decouples the store's row pitch from the logical seqKV — so the cache reads its maxSeq-strided store
    // DIRECTLY (no per-token repack/widen). One compiled kernel per concrete T, cached.
    private readonly Dictionary<(Type Value, Type Keys), object> _stridedKernels = new();
    // Barrier-free per-query kernel cache (the universal non-grouped path; replaces the per-element strided kernel).
    private readonly Dictionary<(Type Value, Type Keys), object> _perQueryStridedKernels = new();
    private readonly Dictionary<(Type Value, Type Keys), object> _laneSplitKernels = new();
    private readonly Dictionary<(Type Value, Type Keys), object> _perQueryRegisterKernels = new();
    private readonly Dictionary<Type, Action<KernelConfig, ArrayView<F4>, ArrayView<F4>,
        ArrayView<F4>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>> _perQueryRegisterF32Kernels = new();   // by key order
    private readonly Dictionary<Type, Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>> _laneSplitF32Kernels = new();

    // Dummy 1-element sinks buffer for the no-sinks case (the kernel always takes a sinks view but only
    // reads it when sinkCount > 0). gpt-oss/OpenAI-MoE attention passes real per-head sink logits.
    private MemoryBuffer1D<float, Stride1D.Dense>? _dummySinks;

    // Params-buffer ring: each call gets its own slot. From the time when WebGPU gave a queued launch the params of a later
    // call; ILGPU now keeps an upload behind the launches queued before it, on every backend. Each slot is allocated ONCE (at ParamSize) and reused via CopyFromCPU; an earlier version did
    // a fresh Allocate1D per call (~48 attention nodes/token => ~48 tiny GPU allocs/token).
    private const int RingSize = 64;
    private UploadRing? _paramsUpload;
    private const int ParamSize = 24; // >= the largest params array (ForwardStrided with a key list = 18 ints); kernel reads only the prefix
    private readonly MemoryBuffer1D<int, Stride1D.Dense>?[] _paramsRing
        = new MemoryBuffer1D<int, Stride1D.Dense>?[RingSize];
    private int _ringNext;

    // CUDA-GRAPH CAPTURE: stable per-forward params slots. The ring (below) hands out a DIFFERENT device
    // pointer each call, so a captured kernel node would bake the capture-step's slot and replay (no host
    // code runs) would never see refreshed params. With stable slots, the k-th attention call of every
    // forward gets the SAME device buffer (counter auto-resets when GraphExecutor.ForwardGeneration ticks),
    // so the captured node reads a stable buffer the host can refresh between replays. During the actual
    // capture pass (GraphExecutor.SuppressDrains) the H2D is SKIPPED — a CopyFromCPU synchronizes, which is
    // illegal mid-capture; the slot already holds the immediately-preceding warm pass's params (same state).
    public static bool UseStableCaptureSlots
    {
        // Flow-scoped like GraphExecutor's capture flags: true only in the capturing flow (see GraphExecutor.SuppressDrains).
        get => _useStableCaptureSlots && SpawnDev.ILGPU.ML.Graph.GraphExecutor.InCaptureFlow;
        set => _useStableCaptureSlots = value;
    }
    private static bool _useStableCaptureSlots;

    /// <summary>Patch-point discovery observer (parameterized replay - WebGPUDecodeCapture): fired on
    /// every STABLE-slot params rent that carries data (warm passes; not under SuppressDrains) with
    /// (slotIndex, paramsData, slotView). Same probe-and-diff contract as
    /// <see cref="CaptureParamArena.IntSlotObserver"/>. Static - null in production.</summary>
    public static Action<int, int[], ArrayView1D<int, Stride1D.Dense>>? CaptureSlotObserver;
    private const int CaptureSlotMax = 512;   // >= attention nodes per forward (28-layer qwen = 28)
    private MemoryBuffer1D<int, Stride1D.Dense>?[] _captureSlots
        = new MemoryBuffer1D<int, Stride1D.Dense>?[CaptureSlotMax];
    private MemoryBuffer1D<int, Stride1D.Dense>? _captureBlock;
    private int _captureSlotNext;
    private long _captureSlotGen = -1;

    // 🔴 A CAPTURED PLAN READS THESE BUFFERS AT REPLAY TIME, so a slot a plan binds must never be written
    // again. This kernel lives on the session's OperatorRegistry, so one instance serves every capture the
    // session makes: without this, the warm passes of the SECOND capture CopyFromCPU'd different window /
    // kvOffset / seqKV params straight into the buffers the FIRST plan reads, and that plan replayed with
    // the wrong attention parameters from then on - silently, since overwriting a live buffer is legal.
    // Same defect the per-capture CaptureParamArena scope fixes; see CaptureParamArena.BeginCaptureScope.
    // A new capture scope therefore takes a FRESH slot array and RETIRES the old one (alive for the life of
    // the kernel - a few hundred 64-byte buffers per capture, against a wrong answer).
    private long _captureSlotScope = -1;
    private readonly List<MemoryBuffer1D<int, Stride1D.Dense>> _retiredCaptureSlots = new();

    // Lazily allocate ring slot `_ringNext` and upload paramsData into it, returning the exact-length view.
    private ArrayView1D<int, Stride1D.Dense> RentParamsSlot(int[] paramsData)
    {
        if (UseStableCaptureSlots)
        {
            // New capture scope → fresh slots; the previous scope's plan still reads the old ones.
            long scope = CaptureParamArena.ScopeId;
            if (scope != _captureSlotScope)
            {
                _captureSlotScope = scope;
                foreach (var b in _captureSlots) if (b != null) _retiredCaptureSlots.Add(b);
                if (_captureBlock != null) { _retiredCaptureSlots.Add(_captureBlock); _captureBlock = null; }
                _captureSlots = new MemoryBuffer1D<int, Stride1D.Dense>?[CaptureSlotMax];
                _captureSlotGen = -1;
            }
            long gen = SpawnDev.ILGPU.ML.Graph.GraphExecutor.ForwardGeneration;
            if (gen != _captureSlotGen) { _captureSlotGen = gen; _captureSlotNext = 0; }
            int slot = _captureSlotNext++;
            // CUDA: all slots in one block, so that a replay writes the numbers of all layers with one copy (CudaDecodeCapture.MoveSlots). WebGPU binds at multiples of 256 bytes and keeps a buffer a slot.
            var sview = _accelerator.AcceleratorType == AcceleratorType.Cuda ? (_captureBlock ??= _accelerator.Allocate1D<int>(CaptureSlotMax * ParamSize)).View.SubView((long)slot * ParamSize, paramsData.Length)
                : (_captureSlots[slot] ??= _accelerator.Allocate1D<int>(ParamSize)).View.SubView(0, paramsData.Length);
            // Skip the synchronizing H2D during capture; the warm pass already populated this stable slot.
            if (!SpawnDev.ILGPU.ML.Graph.GraphExecutor.SuppressDrains)
            {
                sview.CopyFromCPU(paramsData);
                CaptureSlotObserver?.Invoke(slot, paramsData, sview);
            }
            else CaptureParamArena.WhileRecording?.Invoke(sview, paramsData);
            return sview;
        }
        var slotIdx = _ringNext;
        _ringNext = (_ringNext + 1) % RingSize;
        var buf = _paramsRing[slotIdx] ??= _accelerator.Allocate1D<int>(ParamSize);
        var view = buf.View.SubView(0, paramsData.Length);
        // a copy from ordinary memory waits until the card has done all before it, in every layer
        if (_accelerator is global::ILGPU.Runtime.Cuda.CudaAccelerator cuda && !SpawnDev.ILGPU.ML.Graph.GraphExecutor.CudaDrainsWait)
            (_paramsUpload ??= new UploadRing(cuda, ParamSize * sizeof(int), RingSize)).Upload((global::ILGPU.Runtime.Cuda.CudaStream)cuda.DefaultStream, System.Runtime.InteropServices.MemoryMarshal.AsBytes(paramsData.AsSpan()), ((ArrayView<int>)view).Cast<byte>());
        else view.CopyFromCPU(paramsData);
        return view;
    }

    // ── Grouped-per-query attention (the prefill win) ──
    // The per-element kernels above launch ONE thread per (bh, sq, d) output element, and each thread
    // recomputes the FULL D-length Q·K dot once per output dim d — the score depends only on (bh, sq, kv),
    // so the dot is computed D times redundantly (D=128 → 128×). At long prompts this made FusedAttention
    // ~70% of prefill. The grouped kernel runs ONE thread GROUP per (bh, sq) query: phase 1 computes each
    // Q·K score EXACTLY ONCE into shared scores[SKV] (cooperatively across the group), then phase 2 has each
    // thread own a slice of the D output dims and replay the IDENTICAL online-softmax recurrence per dim
    // reading the shared score instead of recomputing the dot. Because the per-output-element math is
    // reproduced operation-for-operation (same dd-order dot, same Max/Exp recurrence, same sink epilogue),
    // the output is BIT-IDENTICAL to the per-element kernel — only the redundant dot work is removed.
    //
    // Shape: one group per (bh, sq) = nHeads*seqQ groups, AttnGroupSize threads each. The dot loop and the
    // V-accumulation are each O(SKV·D) per query (vs the per-element kernel's O(SKV·D²) dot), so ~D/2 less work.
    //
    // GATING (mirrors the GEMV / tiled-GEMM): shared scores[] is a fixed-size static allocation, so SKV must
    // be ≤ AttnSharedSkvMax and headDim ≤ AttnHeadDimMax — anything larger falls back to the per-element
    // kernel (huge-context prefill needs kv-tiled flash attention, the documented follow-up). Browser-GPU
    // backends keep the per-element kernel too: WebGL has no workgroup shared memory, and WebGPU's
    // workgroup reduction maps ~75× slow onto Tint/Dawn (same reason the cooperative GEMV is desktop-only).
    // Opt-in (env GGUF_ATTN_GROUP=1 / EnableGroupedAttention) until the full 6-backend sweep promotes it.
    private const int AttnGroupSize = 64;       // power of two; ≤ CPU's 64-thread group cap
    private const int AttnSharedSkvMax = 4096;  // the single-pass grouped kernel holds all scores in shared (16KB);
                                                // used when SKV ≤ this (the fast common case — fewer barriers, no
                                                // per-kv owned-dim branch than the tiled kernel below)
    private const int AttnKvBlock = 512;        // the KV-TILED kernel (SKV > AttnSharedSkvMax) processes KV one
                                                // 512-block at a time → scoresBlk[] is 2KB, so SKV is UNBOUNDED
    private const int AttnHeadDimMax = 256;     // qShared[]; covers gemma4's 256-dim heads. The tiled kernel has each
                                                // thread own up to AttnHeadDimMax/AttnGroupSize = 4 dims (wV0..wV3)
    public static bool EnableGroupedAttention =
        Environment.GetEnvironmentVariable("GGUF_ATTN_GROUP") == "1";

    // BENCHMARK/diagnostic only: force the legacy per-element attention (skip the barrier-free per-query path) so
    // a benchmark can A/B the two on the same backend. Leave false in production.
    public static bool DisablePerQuery;

    // Warp-cooperative REGISTER per-query attention: T=D/16 lanes cooperate per query, each holding a const-16
    // REGISTER accumulator tile (Geordi's scalar-replace recipe) — no shared-mem slice, no barrier; the Q·K dot is
    // split across the T lanes + butterfly-reduced via Warp.ShuffleXor. MEASURED ~20% faster decode + 2.7× prefill
    // attention (RTX 4070, argmax-identical). DEFAULT ON; the dispatch still gates it to CUDA (warp==32 +
    // Warp.Shuffle, D%16==0) — other backends keep the shared-slice per-query. GGUF_ATTN_REG=0 forces OFF (A/B).
    public static bool EnableRegisterAttention =
        Environment.GetEnvironmentVariable("GGUF_ATTN_REG") != "0";
    private static bool IsPowerOfTwo(int n) => n > 0 && (n & (n - 1)) == 0;
    private bool UseRegister(int headDim) => EnableRegisterAttention && headDim % RegTileD == 0 && headDim <= 32 * RegTileD && IsPowerOfTwo(headDim / RegTileD)      // the lanes of a query are in one warp
        && global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffleLanes(_accelerator, 32)
        && _accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.WebGPU;
    /// <summary>fp32 keys and values, and Q, K and V all start on a 16-byte boundary: the 128-bit loads may be used (AsAligned16 is an assertion, not a check).</summary>
    private static bool Vec4Views<T>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V) where T : unmanaged
        => typeof(T) == typeof(float) && (((IContiguousArrayView)Q.BaseView).IndexInBytes & 15) == 0
            && (((IContiguousArrayView)K.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)V.BaseView).IndexInBytes & 15) == 0;
    private const int RegTileD = 16; // per-lane register tile width (≤16 scalar-replaces; divides 64/128/256)
    /// <summary>Threads a group of the lane-split attention kernel (<see cref="FusedAttentionLaneSplitImpl{T, TKeys}"/>).</summary>
    private const int LsGroup = 128;
    /// <summary>Keys a tile of the lane-split kernel: each lane's partial dots for this many keys go through shared memory per pair of barriers.</summary>
    private const int LsKeys = 16;
    /// <summary>Row stride (floats) of the lane-split kernel's [key][thread] partial-dot array: one float of padding so step 2's reads spread over the banks.</summary>
    private const int LsPartStride = LsGroup + 1;
    /// <summary>Fewest lanes a query (D / RegTileD) the lane-split kernel takes; bounds its score array to LsGroup * LsKeys / LsMinLanes floats.</summary>
    private const int LsMinLanes = 8;
    /// <summary>
    /// The lane-split attention kernel (no warp shuffles) for heads the register kernel cannot take on this device: no 32-lane subgroup shuffles (an adapter
    /// without subgroups, Intel's 8..32, llvmpipe). On by default; env GGUF_ATTN_LANESPLIT=0 turns it off (the per-query kernel then takes those heads).
    /// </summary>
    public static bool EnableLaneSplitAttention = Environment.GetEnvironmentVariable("GGUF_ATTN_LANESPLIT") != "0";
    /// <summary>The lane-split kernel's F32 route with 128-bit K / V / Q loads (16-byte-aligned float views); off = the scalar-load generic form (A/B; env GGUF_ATTN_LANESPLIT_VEC4=0).</summary>
    public static bool EnableLaneSplitVec4 = Environment.GetEnvironmentVariable("GGUF_ATTN_LANESPLIT_VEC4") != "0";
    private bool UseLaneSplit(int headDim) => EnableLaneSplitAttention && headDim % RegTileD == 0 && headDim / RegTileD >= LsMinLanes
        && headDim / RegTileD <= LsGroup && _accelerator.MaxNumThreadsPerGroup >= LsGroup && _accelerator.AcceleratorType != AcceleratorType.WebGL;

    private readonly Dictionary<Type, object> _groupedStridedKernels = new();
    private readonly Dictionary<Type, object> _tiledStridedKernels = new();

    public FusedAttentionKernel(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>
    /// Fused bidirectional attention (no mask) - original API, behavior unchanged.
    /// Q [B*H, seqQ, D], K [B*H, seqKV, D], V [B*H, seqKV, D] → output [B*H, seqQ, D].
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<float, Stride1D.Dense> K,
        ArrayView1D<float, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        int batchHeads, int seqQ, int seqKV, int headDim) =>
        Forward(Q, K, V, output, batchHeads, seqQ, seqKV, headDim,
            causal: false, window: int.MaxValue, kvOffset: 0);

    /// <summary>
    /// Fused attention with index-computed masking (Q and K/V share head count).
    /// Query position = <paramref name="kvOffset"/> + sq (pass the KV-cache length for
    /// single-token decode). <paramref name="causal"/> hides kv &gt; qPos.
    /// <paramref name="window"/> additionally hides kv &lt;= qPos - window (sliding-window
    /// attention; pass int.MaxValue or anything &gt;= seqKV for no window). Without <paramref name="causal"/> the window holds
    /// both ways: a query sees the keys less than <paramref name="window"/> positions away from it.
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<float, Stride1D.Dense> K,
        ArrayView1D<float, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        int batchHeads, int seqQ, int seqKV, int headDim,
        bool causal, int window, int kvOffset) =>
        Forward(Q, K, V, output, batchHeads, batchHeads, seqQ, seqKV, headDim,
            causal, window, kvOffset, scale: 0f);

    /// <summary>
    /// Fused attention with masking, GROUPED-QUERY heads, and an explicit scale.
    /// Q [nHeads, seqQ, D]; K, V [kvHeads, seqKV, D]; output [nHeads, seqQ, D] - query
    /// head h attends kv head h / (nHeads / kvHeads) (GQA; gemma4 runs 8 kv heads on
    /// sliding layers and 1 on global layers). <paramref name="scale"/> &lt;= 0 means the
    /// default 1/sqrt(headDim); gemma-family models pass their query_pre_attn_scalar-
    /// derived value instead.
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<float, Stride1D.Dense> K,
        ArrayView1D<float, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        int nHeads, int kvHeads, int seqQ, int seqKV, int headDim,
        bool causal, int window, int kvOffset, float scale,
        ArrayView1D<float, Stride1D.Dense>? sinks = null, int sinkCount = 0,
        bool seqMajorOut = false, bool seqMajorQ = false, bool seqMajorKV = false) =>
        // Delegate to the strided dispatch: T=float + kvRowStride=seqKV*headDim is byte-identical (documented
        // on ForwardStrided), and its chain is a strict SUPERSET of the old inline one - grouped (opt-in) →
        // warp-register per-query (CUDA + WebGPU) → barrier-free per-query (all but WebGL) → per-element.
        // The old inline dispatch here predated register attention and never reached it, so the FUSED
        // (non-KV-cache) attention path - vision transformers like DAv3, SD - ran the shared-slice per-query
        // kernel even on backends where the measured-2.7x-prefill register kernel was available. One chain,
        // no drift.
        ForwardStrided(Q, K, V, output, nHeads, kvHeads, seqQ, seqKV, headDim,
            causal, window, kvOffset, scale, kvRowStride: seqKV * headDim,
            sinks, sinkCount, seqMajorOut, seqMajorQ, seqMajorKV);

    /// <summary>
    /// Whether the grouped-per-query kernel applies: opted in, a non-browser-GPU backend (WebGL has no
    /// workgroup shared memory; WebGPU's workgroup reduction is ~75× slow on Tint/Dawn), and headDim fits the
    /// per-thread owned-dim unroll (≤ AttnHeadDimMax). SKV is unbounded (the kernel KV-tiles into shared blocks).
    /// Otherwise the per-element kernel runs.
    /// </summary>
    // Grouped-per-query is a DECODE kernel in practice: one block per (head, query) reads the whole K/V, which is fine for a single query (the key positions are spread across the
    // block's threads) and wasteful for a tile of queries. MEASURED 2026-10-16 (RTX 4070, 32 heads / 8 kv heads, 300 queries over 3,165 keys, bfloat16 KV): grouped 39 ms per layer against
    // the register per-query kernel's 18, and a llama3.1:8b turn's real prefill spent 65 ms per layer in it. So it serves queries ≤ GroupedMaxQueries; more go to the register kernel.
    private const int GroupedMaxQueries = 4;

    private bool UseGrouped(int seqKV, int headDim, int seqQ) =>
        EnableGroupedAttention
        && seqQ <= GroupedMaxQueries
        && _accelerator.AcceleratorType != AcceleratorType.WebGL
        && _accelerator.AcceleratorType != AcceleratorType.WebGPU
        && headDim <= AttnHeadDimMax;

    /// <summary>
    /// Fused attention reading K/V in a NATIVE type <typeparamref name="T"/> (<c>BFloat16</c> or <c>float</c>),
    /// converted to float in-register, with an explicit per-head element stride <paramref name="kvRowStride"/>
    /// for K/V. This lets a KV-cache read its <c>[kvHeads, maxSeq, hd]</c> store DIRECTLY (pass
    /// <c>kvRowStride = maxSeq*hd</c>) instead of repacking + bf16→f32-widening the whole history into a
    /// contiguous f32 buffer every token. Q stays f32; output is f32. With <c>T=float</c> and
    /// <c>kvRowStride = seqKV*headDim</c> this is byte-identical to <see cref="Forward(ArrayView1D{float,Stride1D.Dense},ArrayView1D{float,Stride1D.Dense},ArrayView1D{float,Stride1D.Dense},ArrayView1D{float,Stride1D.Dense},int,int,int,int,int,bool,int,int,float,ArrayView1D{float,Stride1D.Dense}?,int)"/>.
    /// <para>With <paramref name="keyBlocks"/> [seqQ, <paramref name="keyBudget"/>] the query in row q attends only to the blocks of <paramref name="keyBlockSize"/>
    /// positions its row names (ascending; its first min(budget, complete blocks up to q) entries are read) and to the incomplete block it stands in.</para>
    /// <para><paramref name="scoreCap"/> &gt; 0: every score s becomes cap * tanh(s / cap) before the softmax (Gemma 2). The scores then lie in a buffer between passes, on every backend, whose size follows the context.</para>
    /// <para><paramref name="wanted"/> &gt; 0, a multiple of 8: only the first so many numbers of each row of the output will be read, the others may be anything (DeepSeek 2's keys hold the values and have a part behind them that is no value).</para>
    /// <para><paramref name="relative"/>: scores that also depend on how far a key lies behind its query (<see cref="RelativeScores"/>), in the same passes.</para>
    /// <para><paramref name="slopes"/> [nHeads]: every score is less by its head's slope times the distance between query and key, on either side (ALiBi: <see cref="DistanceSlopes"/>), in the same passes too.</para>
    /// </summary>
    public void ForwardStrided<T>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        int nHeads, int kvHeads, int seqQ, int seqKV, int headDim,
        bool causal, int window, int kvOffset, float scale, int kvRowStride,
        ArrayView1D<float, Stride1D.Dense>? sinks = null, int sinkCount = 0,
        bool seqMajorOut = false, bool seqMajorQ = false, bool seqMajorKV = false,
        ArrayView1D<float, Stride1D.Dense>? keyBlocks = null, int keyBudget = 0, int keyBlockSize = 0, float scoreCap = 0f, RelativeScores? relative = null,
        int wanted = 0, ArrayView1D<float, Stride1D.Dense>? slopes = null)
        where T : unmanaged, INumber<T>
    {
        bool scored = scoreCap > 0f || relative != null || slopes != null;
        if (scored && keyBlocks.HasValue) throw new NotSupportedException("capped or relative scores together with a list of key blocks");
        if (slopes is { } given && given.Length < nHeads) throw new ArgumentException($"{given.Length} slopes for {nHeads} heads");
        if (relative is { } own)
        {
            if (sinkCount > 0) throw new NotSupportedException("relative scores bring the sinks of their queries, and there are others");
            if (own.Of.Length < (long)nHeads * seqQ * own.Count || own.Table.Length < (long)own.Count * own.Extent || own.Sinks.Length < (long)nHeads * seqQ) throw new ArgumentException($"{own.Of.Length} relative values, {own.Table.Length} in the table and {own.Sinks.Length} sinks for {seqQ} x {nHeads} queries, {own.Count} relatives up to {own.Extent}", nameof(relative));
            sinks = null; sinkCount = 1;        // the sinks are taken off the scores, and zero stands for each of them
        }
        if (window <= 0) throw new ArgumentOutOfRangeException(nameof(window), "window must be positive");
        if (wanted < 0 || wanted > headDim || wanted % 8 != 0) throw new ArgumentOutOfRangeException(nameof(wanted), $"{wanted} of {headDim} numbers");
        if (kvHeads <= 0 || nHeads % kvHeads != 0)
            throw new ArgumentOutOfRangeException(nameof(kvHeads),
                $"kvHeads ({kvHeads}) must evenly divide nHeads ({nHeads}) for grouped-query attention.");
        // Never a bound made of the step's own lengths (this was min(window, seqKV + seqQ + kvOffset + 1) until 2026-12-22): a decode capture fits every parameter as a
        // line through two cursors. Of a prompt shorter than half the window it saw that bound grow by 2 a token, and its replays then attended to keys far
        // outside the window, without an error. "No window" only has to be so large that no key falls out and qPos - window - key stays an int.
        int effWindow = Math.Min(window, 1 << 30);
        float effScale = scale > 0f ? scale : 1f / MathF.Sqrt(headDim);
        var paramsData = new int[]
        {
            nHeads, seqQ, seqKV, headDim,
            BitConverter.SingleToInt32Bits(effScale),
            causal ? 1 : 0, effWindow, kvOffset,
            nHeads / kvHeads,
            sinkCount,
            kvRowStride, // p[10]: per-head element stride of K/V (maxSeq*hd for the strided store; seqKV*hd contiguous)
            seqMajorOut ? 1 : 0, // p[11]: write output SEQ-major (oBase=(sq*BH+bh)*D) — lets the graph drop the
                                 // post-attention Transpose[0,2,1,3] (universal data-movement elimination).
            seqMajorQ ? 1 : 0,   // p[12]: read Q SEQ-major (qBase=(sq*BH+bh)*D) — lets the graph drop the Q
                                 // PRE-attention Transpose[0,2,1,3] (step 2).
            seqMajorKV ? 1 : 0,  // p[13]: read K/V SEQ-major (kBase=(kv*kvHeads+kvHead)*D) — drops the K/V PRE-attention
                                 // transposes (step 3). For the strided decode store, the store itself is seq-major.
        };

        if (keyBlocks is { } listView) paramsData = ListedParams(paramsData, listView.Length, keyBudget, keyBlockSize);
        bool eightBits = typeof(T) == typeof(sbyte); long storeKeys = (eightBits ? K.Length / GGUFDecodeKVCache.EightBitBlockBytes * GGUFDecodeKVCache.EightBitBlock : K.Length) / ((long)kvHeads * headDim);
        if (eightBits && (!seqMajorKV || headDim % 32 != 0 || (long)kvHeads * headDim % GGUFDecodeKVCache.EightBitBlock != 0)) throw new NotSupportedException($"a store in 8 bits with {kvHeads} heads of {headDim}{(seqMajorKV ? "" : ", a head after the other")}");
        if (!scored && keyBlocks == null && sinkCount == 0 && TryFlash(Q, K, V, output, nHeads, kvHeads, seqQ, seqKV, headDim, causal, effWindow, kvOffset, effScale, seqMajorOut && seqMajorQ && seqMajorKV, storeKeys)) return;
        if (keyBlocks is { } few && sinkCount == 0 && !scored && TryListedCores(Q, K, V, output, few, nHeads, kvHeads, seqQ, seqKV, headDim, effWindow, kvOffset, effScale, keyBudget, keyBlockSize, seqMajorOut && seqMajorQ && seqMajorKV, storeKeys)) return;
        bool windowed = keyBlocks == null && WalksWindow(causal, effWindow, kvOffset, seqQ, seqKV, storeKeys);
        int end = kvOffset + seqQ, walked = windowed ? WindowKeys.Steps(effWindow, end) : seqKV;
        if (windowed) { paramsData = WindowParams(paramsData, walked, scored); WindowedCalls++; }
        bool around = !causal && effWindow < Math.Max(seqKV, end);
        if (around)
        {
            if (scored) throw new NotSupportedException("capped or relative scores in a window that holds both ways");
            paramsData = AroundParams(paramsData); WindowedCalls++;
        }
        int steps = paramsData[2];   // the keys a query's loop walks at most
        bool ownKeys = keyBlocks.HasValue || windowed;
        int chunkKeys = 0, splitKeys = around ? 0 : SplitKeysChunks(Q, K, V, nHeads, headDim, kvRowStride, seqQ, nHeads / kvHeads, windowed ? walked : steps, ownKeys ? steps : storeKeys, ownKeys, windowed, out chunkKeys);

        if (!scored && !keyBlocks.HasValue && !around && UseProcessor<T>(headDim)) { DispatchProcessor(Q, K, V, output, sinks ?? (_dummySinks ??= _accelerator.Allocate1D(new float[1])).View, paramsData, nHeads, seqQ, seqKV); return; }

        if (eightBits && (scored || splitKeys == 0)) throw new NotSupportedException("a store in 8 bits with scores that are changed before the softmax, a window to both sides, or queries off 16 bytes");

        var paramsView = RentParamsSlot(paramsData);

        _dummySinks ??= _accelerator.Allocate1D(new float[1]);
        var sinksView = sinks ?? _dummySinks.View;

        if (scored)
        {
            if (windowed) OnKeysOf<T>.Scored<WindowKeys>(this, Q, K, V, output, sinksView, paramsView, nHeads * seqQ, steps, headDim, scoreCap, relative, slopes);
            else OnKeysOf<T>.Scored<AllKeys>(this, Q, K, V, output, sinksView, paramsView, nHeads * seqQ, steps, headDim, scoreCap, relative, slopes);
            return;
        }

        // The keys spread across many groups: decode steps, and prompts in slices (FusedAttentionKernel.SplitKeys.cs).
        if (splitKeys > 0)
        {
            DispatchSplitKeys(Q, K, V, output, sinksView, paramsView, keyBlocks, windowed, nHeads, kvHeads, seqQ, headDim, causal, kvOffset, splitKeys, chunkKeys, wanted > 0 ? wanted : headDim);
            return;
        }

        if (keyBlocks is { } list) { DispatchListed(Q, K, V, output, sinksView, paramsView, list, nHeads * seqQ, steps, headDim); return; }
        if (windowed) { OnKeysOf<T>.Dispatch<WindowKeys>(this, Q, K, V, output, sinksView, paramsView, nHeads * seqQ, steps, end, headDim); return; }
        if (around) { OnKeysOf<T>.Dispatch<AroundKeys>(this, Q, K, V, output, sinksView, paramsView, nHeads * seqQ, steps, end, headDim); return; }

        // Grouped-per-query path (bit-identical, opt-in, non-browser-GPU) — this is the prefill hotpath (the
        // KV-cache strided bf16 read). SKV ≤ cap = fast single-pass kernel; larger SKV = KV-tiled (unbounded).
        if (UseGrouped(seqKV, headDim, seqQ))
        {
            var dict = seqKV <= AttnSharedSkvMax ? _groupedStridedKernels : _tiledStridedKernels;
            if (!dict.TryGetValue(typeof(T), out var gk))
                dict[typeof(T)] = gk = _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                    ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(
                    seqKV <= AttnSharedSkvMax ? FusedAttentionGroupedStridedImpl<T> : FusedAttentionTiledStridedImpl<T>);
            ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>)gk)(
                new KernelConfig(nHeads * seqQ, AttnGroupSize), Q, K, V, output, sinksView, paramsView);
            return;
        }
        OnKeysOf<T>.Dispatch<AllKeys>(this, Q, K, V, output, sinksView, paramsView, nHeads * seqQ, steps, 0, headDim);
    }

    // A call of a generic method with one argument open (T) and the other fixed makes Mono's AOT compiler build the method for T = object too, whatever T's constraints say, and the delegate types over ArrayView1D<object> in it can stop
    // the page at a later lookup of any other method ("Assertion at loader.c:1826": found by Lore, proven by Data, 2026-12-28). With T on a class it does not.
    private static class OnKeysOf<T> where T : unmanaged, INumber<T>
    {
        public static void Dispatch<TKeys>(FusedAttentionKernel kernel, ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, int queries, int steps, int end, int headDim) where TKeys : struct, IKeyOrder
            => kernel.DispatchKeys<T, TKeys>(Q, K, V, output, sinks, p, queries, steps, end, headDim);
        public static void Scored<TKeys>(FusedAttentionKernel kernel, ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, int queries, int steps, int headDim, float cap, RelativeScores? relative, ArrayView1D<float, Stride1D.Dense>? slopes) where TKeys : struct, IKeyOrder
            => kernel.ForwardScored<T, TKeys>(Q, K, V, output, sinks, p, queries, steps, headDim, cap, relative, slopes);
    }

    /// <summary>The kernels that need no list of key blocks: every query walks <c>TKeys.Steps(steps, end)</c> keys in the order of <typeparamref name="TKeys"/>.</summary>
    private void DispatchKeys<T, TKeys>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinksView, ArrayView1D<int, Stride1D.Dense> paramsView, int queries, int steps, int end, int headDim)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        var kernelKey = (typeof(T), typeof(TKeys));
        // Non-grouped path (WebGPU always; desktop when grouped not opted in): the BARRIER-FREE per-query kernel
        // — one thread per (bh, sq), each accumulating all D outputs in its OWN shared-memory slice (no barrier,
        // no reduction), O(SKV·D) (kills the per-element kernel's D× redundant dot). Byte-identical output.
        // EXCLUDES WebGL: it has NO workgroup shared memory (Transform-Feedback model), so the shared slice is
        // invalid there — WebGL keeps the shared-mem-free per-element kernel. headDim ≤ MaxAttnHeadDimPQ (the
        // per-thread slice width); larger heads fall back to per-element.
        // Warp-cooperative REGISTER per-query (warp==32 + Warp.ShuffleXor; D%16==0). T=D/16 lanes share a query,
        // each holding a 16-wide register acc tile; block = one warp holding 32/T queries. CUDA always; WebGPU when
        // the adapter exposes subgroups (WarpSize reports 32 → ShuffleXor lowers to subgroupShuffleXor; needs ILGPU
        // 4.16.2+ which emits the subgroup_uniformity diagnostic so the storage-bound kv-loop shuffle compiles).
        // OpenCL EXCLUDED (NVIDIA OpenCL lacks cl_khr_subgroup_shuffle); CPU/Wasm/WebGL keep the shared-slice.
        // 🔴 headDim/RegTileD (the lanes that share one query) must be a POWER OF TWO: the Q.K dot is reduced across those
        // lanes with Warp.ShuffleXor (a butterfly over xor 1,2,4..), and 32 lanes are packed into 32/T queries. At T=3
        // (headDim 48: ReDimNet2's attention) the butterfly mixes lanes of DIFFERENT queries and 2 lanes idle: the output
        // was 67% wrong with no error. MEASURED on ReDimNet2-B6 against onnxruntime; flipping only this switch fixed it.
        // Heads of 80 (T=5), 96 (T=6), 112 (T=7) were wrong the same way; 16/32/64/128/256 are unaffected.
        // 32-thread groups, lane = Group.IdxX, xor offsets < 32, no Warp.WarpSize / LaneIdx: runs on any subgroup that is a multiple of 32 lanes wide
        // (SupportsWarpShuffleLanes), e.g. an RX 590's 64 on WebGPU, which the exact-width SupportsWarpShuffle(acc, 32) refused from SpawnDev.ILGPU 5.4.56.
        if (UseRegister(headDim))
        {
            int regT = headDim / RegTileD, regQPerWarp = 32 / regT;
            int regWarps = (queries + regQPerWarp - 1) / regQPerWarp;
            // F32 vec4 route: same kernel shape but K/V (+ the one-time Q hoist) stream through
            // 128-bit F4/AsAligned16 loads - bit-identical output, 4x fewer load instructions on
            // the frame-dominant kv loop. Requires 16-byte-aligned view offsets (AsAligned16 is an
            // alignment ASSERTION); pool tensors are 256-aligned in practice, but gate at runtime
            // and fall through to the scalar generic form when any view is offset-misaligned.
            if (Vec4Views(Q, K, V))
            {
                if (!_perQueryRegisterF32Kernels.TryGetValue(typeof(TKeys), out var regF32))
                    _perQueryRegisterF32Kernels[typeof(TKeys)] = regF32 = _accelerator.LoadStreamKernel<
                        ArrayView<F4>, ArrayView<F4>,
                        ArrayView<F4>, ArrayView1D<float, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(FusedAttentionPerQueryRegisterF32Impl<TKeys>);
                // Cast HOST-side (in-kernel ViewCast has no WGSL lowering); AsAligned16 stays at
                // the kernel's use sites on the raw params - the recognized vec4-trigger shape.
                regF32(new KernelConfig(regWarps, 32),
                    Q.BaseView.Cast<F4>(),
                    ((ArrayView1D<float, Stride1D.Dense>)(object)K).BaseView.Cast<F4>(),
                    ((ArrayView1D<float, Stride1D.Dense>)(object)V).BaseView.Cast<F4>(),
                    output, sinksView, paramsView);
                return;
            }
            if (!_perQueryRegisterKernels.TryGetValue(kernelKey, out var rg))
                _perQueryRegisterKernels[kernelKey] = rg = _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                    ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(FusedAttentionPerQueryRegisterImpl<T, TKeys>);
            ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>)rg)(
                new KernelConfig(regWarps, 32), Q, K, V, output, sinksView, paramsView);
            return;
        }

        // Lane-split (no shuffles): the register kernel's layout with the cross-lane dot summed through shared memory, every lane of the group busy. The
        // per-query kernel below runs PQGroup (8) or fewer threads a group, so most of a 32- or 64-wide warp idles; see FusedAttentionLaneSplitImpl.
        if (UseLaneSplit(headDim))
        {
            int lsQ = LsGroup / (headDim / RegTileD);
            int lsB = (queries + lsQ - 1) / lsQ;
            // F32 with 16-byte-aligned views: the same kernel with 128-bit K / V / Q loads (as the register kernel's F32 route)
            if (EnableLaneSplitVec4 && Vec4Views(Q, K, V))
            {
                if (!_laneSplitF32Kernels.TryGetValue(typeof(TKeys), out var lsF32))
                    _laneSplitF32Kernels[typeof(TKeys)] = lsF32 = _accelerator.LoadStreamKernel<
                        ArrayView<F4>, ArrayView<F4>, ArrayView<F4>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>(FusedAttentionLaneSplitF32Impl<TKeys>);
                lsF32(new KernelConfig(lsB, LsGroup),
                    Q.BaseView.Cast<F4>(),
                    ((ArrayView1D<float, Stride1D.Dense>)(object)K).BaseView.Cast<F4>(),
                    ((ArrayView1D<float, Stride1D.Dense>)(object)V).BaseView.Cast<F4>(),
                    output, sinksView, paramsView, steps, end);
                return;
            }
            if (!_laneSplitKernels.TryGetValue(kernelKey, out var ls))
                _laneSplitKernels[kernelKey] = ls = _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                    ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>(FusedAttentionLaneSplitImpl<T, TKeys>);
            ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>)ls)(
                new KernelConfig(lsB, LsGroup), Q, K, V, output, sinksView, paramsView, steps, end);
            return;
        }

        // Per-query (a thread per query, its D-wide accumulator in shared memory). Heads up to MaxAttnHeadDimPQ keep PQGroup threads a group; WIDER heads
        // (up to PQSharedFloats) run with fewer threads a group in the same shared array (PQSharedFloats / D: 4 at D = 512). Before 2026-11-28 a head over
        // 256 fell to FusedAttentionStridedImpl (a thread per OUTPUT ELEMENT, each recomputing the D-wide q.k dot for every key: O(SQ * SKV * D^2)):
        // FLUX's VAE mid-block attention (one head of 512, 4096 tokens a tile) became one ~4.4e12-MAC dispatch and hung an RX 590 (D3D12
        // DXGI_ERROR_DEVICE_HUNG) once SpawnDev.ILGPU 5.4.56 reported its 64-wide subgroups and the register path above stopped qualifying (Lore).
        if (!DisablePerQuery && headDim <= PQSharedFloats && _accelerator.AcceleratorType != AcceleratorType.WebGL)
        {
            if (!_perQueryStridedKernels.TryGetValue(kernelKey, out var pq))
                _perQueryStridedKernels[kernelKey] = pq = _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                    ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(FusedAttentionPerQueryStridedImpl<T, TKeys>);
            int pqGroup = PerQueryGroup(headDim);
            int pqBlocks = (queries + pqGroup - 1) / pqGroup;
            ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>)pq)(
                new KernelConfig(pqBlocks, pqGroup), Q, K, V, output, sinksView, paramsView);
            return;
        }

        if (EnableWebGLScoredAttention && _accelerator.AcceleratorType == AcceleratorType.WebGL && (long)steps * headDim >= WebGLScoredMinLoop)
        {
            ForwardScored<T, TKeys>(Q, K, V, output, sinksView, paramsView, queries, steps, headDim);
            return;
        }

        if (!_stridedKernels.TryGetValue(kernelKey, out var k))
            _stridedKernels[kernelKey] = k = _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(FusedAttentionStridedImpl<T, TKeys>);

        ((Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
            ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>)k)(
            queries * headDim, Q, K, V, output, sinksView, paramsView);
    }

    // --- WebGL: the scores once, then the softmax, then the sum over V ---
    // FusedAttentionStridedImpl gives every output ELEMENT a thread that recomputes the query's D-wide dot with every key: O(SQ * SKV * D^2) and SKV * D
    // iterations a thread. WebGL has neither shared memory nor scattered stores, so it was the only backend left on it. 12-16 (TJ, an Apple GPU; found by
    // ILGPU's WebGL canary): Depth Anything's 1370 x 64 loops are silently aborted by Apple's driver, after which every draw in the page returns zeros.
    // In passes with one store a thread: scores[query, key] (D iterations), max and 1 / sum per query (SKV), output (SKV).
    /// <summary>A/B and tests: false keeps WebGL on the per-element kernel.</summary>
    public static bool EnableWebGLScoredAttention = true;
    private const int WebGLScoredMinLoop = 2048;         // keys x head width: below it one per-element pass is short enough and cheaper than three
    private const int WebGLScoredChunk = 1 << 20;        // scores (threads) a draw; more queries than fit run in chunks
    private readonly Dictionary<(Type Value, Type Keys), object> _scoreKernels = new(), _scoredOutKernels = new();
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>? _scoreStats;
    private MemoryBuffer1D<float, Stride1D.Dense>? _scores, _scoreMax, _scoreInvSum;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredScores = new();

    /// <summary>Tests: the scratch in use whose size follows the context, and the replaced buffers that are kept until Dispose, in values.</summary>
    internal (long InUse, long Replaced) ContextScratch => ((_splitScratch?.Length ?? 0) + (_scores?.Length ?? 0) + (_scoreMax?.Length ?? 0) + (_scoreInvSum?.Length ?? 0),
        _retiredSplitScratch.Sum(b => b.Length) + _retiredScores.Sum(b => b.Length));

    private ArrayView1D<float, Stride1D.Dense> ScoreScratch(ref MemoryBuffer1D<float, Stride1D.Dense>? buf, int length)
    {
        if (buf == null || buf.Length < length)
        {
            if (buf != null) _retiredScores.Add(buf);   // queued work may still read it: freed with the kernel
            buf = _accelerator.Allocate1D<float>(Math.Max(length, 2 * (buf?.Length ?? 0)));     // doubles: a decode step needs a little more than the one before it
        }
        return buf.View.SubView(0, length);
    }

    private void ForwardScored<T, TKeys>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, int queries, int steps, int headDim, float cap = 0f, RelativeScores? relative = null, ArrayView1D<float, Stride1D.Dense>? slopes = null)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        if (!_scoreKernels.TryGetValue((typeof(T), typeof(TKeys)), out var sk))
            _scoreKernels[(typeof(T), typeof(TKeys))] = sk = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(AttentionScoresImpl<T, TKeys>);
        if (!_scoredOutKernels.TryGetValue((typeof(T), typeof(TKeys)), out var ok))
            _scoredOutKernels[(typeof(T), typeof(TKeys))] = ok = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(AttentionFromScoresImpl<T, TKeys>);
        _scoreStats ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(AttentionScoreStatsImpl);
        var scoresOf = (Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>)sk;
        var outputOf = (Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>)ok;
        int chunk = Math.Clamp(WebGLScoredChunk / steps, 1, queries);
        for (int q0 = 0; q0 < queries; q0 += chunk)
        {
            int n = Math.Min(chunk, queries - q0);
            var scores = ScoreScratch(ref _scores, n * steps);
            var max = ScoreScratch(ref _scoreMax, n);
            var invSum = ScoreScratch(ref _scoreInvSum, n);
            scoresOf(n * steps, Q, K, scores, p, q0);
            if (cap > 0f) (_capScores ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float>(CapScoresImpl))(n * steps, scores, cap);
            if (relative is { } by)
            {
                if (!_relativeKernels.TryGetValue(typeof(TKeys), out var rk))
                    _relativeKernels[typeof(TKeys)] = rk = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int, int>(RelativeScoresImpl<TKeys>);
                rk(n * steps, scores, by.Of, by.Table, by.Sinks, p, q0, by.Count, by.Extent);
            }
            if (slopes is { } each)
            {
                if (!_slopeKernels.TryGetValue(typeof(TKeys), out var lk)) _slopeKernels[typeof(TKeys)] = lk = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(SlopeScoresImpl<TKeys>);
                lk(n * steps, scores, each, p, q0);
            }
            _scoreStats(n, scores, sinks, max, invSum, p, q0);
            outputOf(n * headDim, scores, max, invSum, V, output.SubView((long)q0 * headDim, (long)n * headDim), p, q0);
        }
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float>? _capScores;
    private readonly Dictionary<Type, Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int, int>> _relativeKernels = new();

    private readonly Dictionary<Type, Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>> _slopeKernels = new();

    /// <summary>ALiBi's slope of each head: 2^(-most * (h + 1) / n) for the largest power of two n that is not above the number of heads, and for the heads behind it every second one of the row for 2 n.</summary>
    public static float[] DistanceSlopes(int heads, float most)
    {
        int n = 1; while (n * 2 <= heads) n *= 2;
        return Enumerable.Range(0, heads).Select(h => (float)Math.Pow(2, h < n ? -(double)most * (h + 1) / n : -(double)most / 2 * (2 * (h - n) + 1) / n)).ToArray();
    }

    private static void SlopeScoresImpl<TKeys>(Index1D i, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> slopes, ArrayView1D<int, Stride1D.Dense> p, int q0) where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], SKV = p[2], query = q0 + i / SKV, bh = p[11] == 1 ? query % BH : query / SQ, qPos = p[7] + (p[11] == 1 ? query / BH : query % SQ);
        int far = qPos - TKeys.Key(scores, 0, TKeys.Param(p, 16), TKeys.Blocks(TKeys.Param(p, 15), 0, qPos), qPos, i % SKV); float s = scores[i];
        scores[i] = s < -1e29f ? s : s - slopes[bh] * IntrinsicMath.Abs(far);        // hidden keys stay hidden
    }

    /// <summary>
    /// What Inkling 2 adds to the scores in the place of turned queries and keys: the score of query q with the key d positions before it grows by the sum over r of Table[d * Count + r] * Of[q * Count + r] for d &lt; Extent, and by nothing
    /// for a key further away. Sinks[q] is the logit of a key without a value, one for each query. Of and Sinks count the queries as they come: the heads of the first position, then those of the next.
    /// </summary>
    public readonly record struct RelativeScores(ArrayView1D<float, Stride1D.Dense> Of, ArrayView1D<float, Stride1D.Dense> Table, ArrayView1D<float, Stride1D.Dense> Sinks, int Count, int Extent);

    // softmax does not change when every score, the sink's too, is less by the sink: so the sink is zero for all queries, as in llama.cpp. Hidden keys stay hidden.
    private static void RelativeScoresImpl<TKeys>(Index1D i, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> of, ArrayView1D<float, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, int q0, int count, int extent) where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], SKV = p[2], query = q0 + i / SKV, bh = p[11] == 1 ? query % BH : query / SQ, sq = p[11] == 1 ? query / BH : query % SQ, qPos = p[7] + sq, own = sq * BH + bh;
        int far = qPos - TKeys.Key(scores, 0, TKeys.Param(p, 16), TKeys.Blocks(TKeys.Param(p, 15), 0, qPos), qPos, i % SKV); float s = scores[i], more = 0f;
        if (far >= 0 && far < extent) for (int r = 0; r < count; r++) more += table[far * count + r] * of[own * count + r];
        scores[i] = s < -1e29f ? s : s + (more - sinks[own]);
    }

    // hidden keys (-1e30) stay hidden; beyond 20 the tangent is 1 in fp32, and some GPUs compute it as infinity over infinity from 88 on
    private static void CapScoresImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> scores, float cap)
    {
        float s = scores[i];
        scores[i] = s < -1e29f ? s : cap * MathF.Tanh(MathF.Min(20f, MathF.Max(-20f, s / cap)));
    }

    /// <summary>scores[(query - q0) * steps + step]: the scaled dot with the key of that step, -1e30 where masked. Queries count in OUTPUT order (p[11]).</summary>
    private static void AttentionScoresImpl<T, TKeys>(Index1D i, ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<int, Stride1D.Dense> p, int q0)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], SKV = p[2], D = p[3];
        int query = q0 + i / SKV, step = i % SKV;
        int seqMajor = p[11];
        int bh = seqMajor == 1 ? query % BH : query / SQ;
        int sq = seqMajor == 1 ? query / BH : query % SQ;
        int qBase = p[12] == 1 ? (sq * BH + bh) * D : (bh * SQ + sq) * D;
        int kvHeadStride = p[13] == 1 ? D : p[10];
        int kvTokenStride = p[13] == 1 ? (BH / p[8]) * D : D;
        int qPos = p[7] + sq;
        int kv = TKeys.Key(Q, 0, TKeys.Param(p, 16), TKeys.Blocks(TKeys.Param(p, 15), 0, qPos), qPos, step);
        int kBase = (bh / p[8]) * kvHeadStride + TKeys.Slot(kv, TKeys.Param(p, 17)) * kvTokenStride;
        float dot = 0f;
        for (int dd = 0; dd < D; dd++)
            dot = float.MultiplyAddEstimate(Q[qBase + dd], PrecisionConvert.ConvertToSingle(K[kBase + dd]), dot);
        int valid = (1 - (p[5] & ((qPos - kv) >> 31) & 1)) & ((qPos - p[6] - kv) >> 31) & 1;
        scores[i] = dot * Interop.IntAsFloat((uint)p[4]) * valid + -1e30f * (1 - valid);
    }

    private static void AttentionScoreStatsImpl(Index1D q, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<float, Stride1D.Dense> max, ArrayView1D<float, Stride1D.Dense> invSum, ArrayView1D<int, Stride1D.Dense> p, int q0)
    {
        int BH = p[0], SQ = p[1], SKV = p[2], sinkCount = p[9];
        int query = q0 + q, bh = p[11] == 1 ? query % BH : query / SQ, at = q * SKV;
        float m = -1e10f;
        for (int kv = 0; kv < SKV; kv++) m = MathF.Max(m, scores[at + kv]);
        float sink = 0f;
        if (sinkCount > 0) { sink = sinks[bh % sinkCount]; m = MathF.Max(m, sink); }
        float sum = 0f;
        for (int kv = 0; kv < SKV; kv++) sum += IntrinsicMath.Fast.Exp(scores[at + kv] - m);
        if (sinkCount > 0) sum += IntrinsicMath.Fast.Exp(sink - m);
        max[q] = m;
        invSum[q] = 1f / (sum + 1e-10f);
    }

    private static void AttentionFromScoresImpl<T, TKeys>(Index1D idx, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> max, ArrayView1D<float, Stride1D.Dense> invSum, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p, int q0)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], SKV = p[2], D = p[3];
        int q = idx / D, d = idx % D, query = q0 + q;
        int bh = p[11] == 1 ? query % BH : query / SQ;
        int kvTokenStride = p[13] == 1 ? (BH / p[8]) * D : D;
        int vBase = (bh / p[8]) * (p[13] == 1 ? D : p[10]) + d, at = q * SKV;
        int qPos = p[7] + (p[11] == 1 ? query / BH : query % SQ), blocks = TKeys.Blocks(TKeys.Param(p, 15), 0, qPos), shift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);
        float m = max[q], sum = 0f;
        for (int step = 0; step < SKV; step++)
            sum = float.MultiplyAddEstimate(IntrinsicMath.Fast.Exp(scores[at + step] - m), PrecisionConvert.ConvertToSingle(V[vBase + TKeys.Slot(TKeys.Key(scores, 0, shift, blocks, qPos, step), lastSlot) * kvTokenStride]), sum);
        output[idx] = sum * invSum[q];
    }

    /// <summary>
    /// Per-element fused attention with Online Softmax (single pass) and arithmetic
    /// masking. Each thread computes one output value by iterating all KV positions.
    /// BRANCH-FREE BODY (see class doc): masked positions get score -1e10 via sign-bit
    /// masks (their exp underflows to 0 and they never win the running max); the
    /// max-update is pure Max/Exp algebra (correction factor is exactly 1 when the
    /// running max is unchanged, so unconditional application is identical math).
    /// </summary>
    private static void FusedAttentionImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<float, Stride1D.Dense> K,
        ArrayView1D<float, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int BH = p[0], SQ = p[1], SKV = p[2], D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8]; // nHeads / kvHeads; query head bh reads kv head bh / gqaGroup
        int sinkCount = p[9]; // 0 => no sinks; else per-head sink logit count (gpt-oss attention sinks)

        // Decompose index. p[11]=1 → idx enumerates the SEQ-MAJOR output [1,seq,heads,hd] (head varies faster
        // than seq), so each thread's OWN slot output[idx] already IS its seq-major position — one store per
        // thread, NO scatter, so it's WebGL-safe (and lets the graph drop the post-attention transpose). The Q
        // read still uses the heads-major qBase. p[11]=0 → heads-major [1,heads,seq,hd] (the original layout).
        int d = idx % D;
        int sq, bh;
        if (p[11] == 1) { bh = (idx / D) % BH; sq = idx / (BH * D); }
        else { sq = (idx / D) % SQ; bh = idx / (SQ * D); }

        if (bh >= BH) return;

        int kvHead = bh / gqaGroup;
        // Q read base: seq-major (sq*BH+bh)*D when p[12]=1 (graph dropped the Q pre-transpose), else heads-major.
        int qBase = p[12] == 1 ? (sq * BH + bh) * D : (bh * SQ + sq) * D;
        int qPos = kvOffset + sq;
        // K/V layout (p[13]=1 seq-major [kv,kvHeads,hd]: head offset D, token stride kvHeads*D; else head-major
        // contiguous [kvHeads,SKV,hd]: head offset SKV*D, token D). Drops the K/V pre-attention transposes.
        int kvHeadStride = p[13] == 1 ? D : SKV * D;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;

        float runningMax = -1e10f;
        float runningSum = 0f;
        float weightedV = 0f;

        for (int kv = 0; kv < SKV; kv++)
        {
            int kBase = kvHead * kvHeadStride + kv * kvTokenStride;
            float dot = 0f;
            for (int dd = 0; dd < D; dd++)
                dot += Q[qBase + dd] * K[kBase + dd];
            float score = dot * scale;

            // valid = (!causal || kv <= qPos) && (kv > qPos - window), as 0/1 ints:
            // causalOk: causal=0 -> always 1; else 1 when qPos - kv >= 0.
            // windowOk: 1 when qPos - window - kv < 0 (sign bit).
            int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
            int windowOk = ((qPos - window - kv) >> 31) & 1;
            int valid = causalOk & windowOk;
            // Masked score must sit STRICTLY below the runningMax init (-1e10): at
            // exactly -1e10 a masked position preceding any valid one would hit
            // exp(score - newMax) = exp(0) = 1 and contribute full weight. -1e30
            // keeps the init as the max and its exp underflows cleanly to 0.
            score = score * valid + -1e30f * (1 - valid);

            // Branch-free online softmax: when score <= runningMax the correction is
            // exp(0) = 1 and nothing shifts; otherwise the running terms rescale.
            float newMax = MathF.Max(runningMax, score);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            float weight = IntrinsicMath.Fast.Exp(score - newMax);
            runningSum = runningSum * correction + weight;
            weightedV = weightedV * correction + weight * V[kBase + d];
            runningMax = newMax;
        }

        // Attention sinks (gpt-oss): a per-head learned logit joins the softmax as if it were one more score
        // whose value vector is 0 - it participates in the max + denominator but adds nothing to the numerator.
        // Equivalent to concatenating the sink to the scores before softmax. sinkCount is uniform across all
        // threads (no warp divergence). sink index = head within the batch (bh % sinkCount).
        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            weightedV = weightedV * correction; // sink contributes 0 to the value sum
            runningMax = newMax;
        }

        output[idx] = weightedV / (runningSum + 1e-10f);
    }

    /// <summary>
    /// Strided + native-low-p K/V variant of <see cref="FusedAttentionImpl"/>: identical online-softmax math
    /// and branch-free masking, but K/V are read in type <typeparamref name="T"/> and converted to float
    /// in-register (<c>PrecisionConvert.ConvertToSingle</c> — branchless; <c>T=float</c> lowers to nothing), and
    /// the per-head base uses the explicit stride <c>p[10]</c> instead of <c>SKV</c>. With <c>T=float</c> and
    /// <c>p[10]=SKV*D</c> it is byte-identical to <see cref="FusedAttentionImpl"/> (the correctness anchor).
    /// </summary>
    private static void FusedAttentionStridedImpl<T, TKeys>(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], SKV = TKeys.Steps(p[2], p[7] + p[1]), D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];
        int kvStride = p[10]; // per-head element stride of K/V (decouples the store row pitch from SKV)

        // p[11]=1 → idx enumerates the SEQ-MAJOR output (head faster than seq) so output[idx] is the thread's own
        // seq-major slot (no scatter, WebGL-safe; graph drops the post-attn transpose). Q read stays heads-major.
        int d = idx % D;
        int sq, bh;
        if (p[11] == 1) { bh = (idx / D) % BH; sq = idx / (BH * D); }
        else { sq = (idx / D) % SQ; bh = idx / (SQ * D); }
        if (bh >= BH) return;

        int kvHead = bh / gqaGroup;
        // Q read base: seq-major (sq*BH+bh)*D when p[12]=1 (graph dropped the Q pre-transpose), else heads-major.
        int qBase = p[12] == 1 ? (sq * BH + bh) * D : (bh * SQ + sq) * D;
        int qPos = kvOffset + sq;
        // K/V layout (p[13]=1 seq-major store [kv,kvHeads,hd]: head offset D, token stride kvHeads*D; else
        // head-major strided: head offset kvStride, token D). Drops the K/V pre-attention transposes (step 3).
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;

        float runningMax = -1e10f;
        float runningSum = 0f;
        float weightedV = 0f;

        int blocks = TKeys.Blocks(TKeys.Param(p, 15), 0, qPos), shift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);
        for (int step = 0; step < SKV; step++)
        {
            int kv = TKeys.Key(sinks, 0, shift, blocks, qPos, step);
            int kBase = kvHead * kvHeadStride + TKeys.Slot(kv, lastSlot) * kvTokenStride;
            float dot = 0f;
            for (int dd = 0; dd < D; dd++)
                dot = float.MultiplyAddEstimate(Q[qBase + dd], PrecisionConvert.ConvertToSingle(K[kBase + dd]), dot);
            float score = dot * scale;

            int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
            int windowOk = ((qPos - window - kv) >> 31) & 1;
            int valid = causalOk & windowOk;
            score = score * valid + -1e30f * (1 - valid);

            float newMax = MathF.Max(runningMax, score);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            float weight = IntrinsicMath.Fast.Exp(score - newMax);
            runningSum = runningSum * correction + weight;
            weightedV = weightedV * correction + weight * PrecisionConvert.ConvertToSingle(V[kBase + d]);
            runningMax = newMax;
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            weightedV = weightedV * correction;
            runningMax = newMax;
        }

        output[idx] = weightedV / (runningSum + 1e-10f);
    }

    // Per-query kernel: threads/block and the max headDim each thread's shared-memory accumulator slice covers
    // (gemma4 = 256, qwen = 128). Shared size = PQGroup * MaxAttnHeadDimPQ floats = 8*256*4 = 8 KB (within
    // WebGPU's 16 KB workgroup-storage limit). PQGroup is small because each thread owns a FULL D-wide slice.
    private const int MaxAttnHeadDimPQ = 256;
    private const int PQGroup = 8;
    /// <summary>The per-query kernel's shared array (floats): PQGroup slices of MaxAttnHeadDimPQ, or fewer, wider slices for heads up to this width.</summary>
    private const int PQSharedFloats = PQGroup * MaxAttnHeadDimPQ;
    /// <summary>Threads a group of the per-query kernel for a head of <paramref name="headDim"/>: PQGroup up to MaxAttnHeadDimPQ, then PQSharedFloats / headDim.</summary>
    internal static int PerQueryGroup(int headDim) => headDim <= MaxAttnHeadDimPQ ? PQGroup : Math.Max(1, PQSharedFloats / headDim);

    /// <summary>
    /// BARRIER-FREE per-query attention — ONE thread per (bh, sq). Identical online-softmax + branch-free masking
    /// to <see cref="FusedAttentionStridedImpl{T, TKeys}"/>, but each thread computes the Q·K dot ONCE per kv and
    /// accumulates ALL D outputs — so the per-element kernel's D× redundant dot is gone (O(SKV·D) per query vs
    /// O(SKV·D²)). The D accumulators live in the thread's OWN slice of workgroup shared memory (no cross-thread
    /// access → NO <c>Group.Barrier</c>, NO workgroup reduction). Because the running max/sum/correction sequence
    /// is independent of the output dim, the per-dim result is BYTE-IDENTICAL to the per-element kernel (the
    /// correctness anchor). The point: no barrier/reduction means it runs FAST on WebGPU/WebGL (where the grouped
    /// kernel's reduction is ~75× slow on Tint/Dawn and is therefore disabled) AND on every other backend — the
    /// universal non-grouped attention path. (Shared mem is used as per-thread scratch only because ILGPU cannot
    /// yet lower a dynamically-indexed device-LOCAL array in this kernel — flagged to Geordi for the cleaner form.)
    /// </summary>
    private static void FusedAttentionPerQueryStridedImpl<T, TKeys>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
        => FusedAttentionPerQueryStridedBody<T, TKeys>(Q, K, V, output, sinks, p, sinks);

    private static void FusedAttentionPerQueryStridedListedImpl<T>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T>
        => FusedAttentionPerQueryStridedBody<T, ListedKeys>(Q, K, V, output, sinks, p, list);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]   // into its kernels, whatever its size: the dense one must stay the code it was
    private static void FusedAttentionPerQueryStridedBody<T, TKeys>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], SKV = TKeys.Steps(p[2], p[7] + p[1]), D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];
        int kvStride = p[10];
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int query = Grid.IdxX * Group.DimX + Group.IdxX;   // global query index = (bh, sq); the group is PerQueryGroup(D) threads
        if (query >= BH * SQ) return;
        int sq = query % SQ;
        int bh = query / SQ;

        int kvHead = bh / gqaGroup;
        // Per-thread bases: heads-major [1,heads,seq,hd] vs seq-major [1,seq,heads,hd]. p[12]=1 → READ Q seq-major
        // (graph dropped the Q pre-transpose, step 2); p[11]=1 → WRITE output seq-major (dropped the post-attention
        // transpose, step 1). Independent flags (step 1 shipped with Q still heads-major / p[12]=0).
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int oBase = p[11] == 1 ? sBase : hBase;
        int qPos = kvOffset + sq;
        int keyRow = sq * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, qPos);
        // K/V layout (p[13]=1 seq-major store [kv,kvHeads,hd]: head offset D, token stride kvHeads*D; else head-major
        // strided: head offset kvStride, token D). Drops the K/V pre-attention transposes (step 3).
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;

        // This thread's private D-wide accumulator slice in shared memory (no other thread touches it).
        var sh = SharedMemory.Allocate<float>(PQSharedFloats);
        int accBase = Group.IdxX * (D <= MaxAttnHeadDimPQ ? MaxAttnHeadDimPQ : D);   // the same slices as before for D <= 256; D-wide ones for wider heads
        for (int dd = 0; dd < D; dd++) sh[accBase + dd] = 0f;

        float runningMax = -1e10f;
        float runningSum = 0f;

        for (int key = 0; key < SKV; key++)
        {
            int kv = TKeys.Key(list, keyRow, keyShift, blocks, qPos, key), slot = TKeys.Slot(kv, lastSlot);
            int kBase = kvHead * kvHeadStride + slot * kvTokenStride;
            float dot = 0f;
            for (int dd = 0; dd < D; dd++)
                dot = float.MultiplyAddEstimate(Q[qBase + dd], PrecisionConvert.ConvertToSingle(K[kBase + dd]), dot);
            float score = dot * scale;

            int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
            int windowOk = ((qPos - window - kv) >> 31) & 1;
            int valid = causalOk & windowOk;
            score = score * valid + -1e30f * (1 - valid);

            float newMax = MathF.Max(runningMax, score);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            float weight = IntrinsicMath.Fast.Exp(score - newMax);
            runningSum = runningSum * correction + weight;
            for (int dd = 0; dd < D; dd++)
                sh[accBase + dd] = sh[accBase + dd] * correction + weight * PrecisionConvert.ConvertToSingle(V[kBase + dd]);
            runningMax = newMax;
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            for (int dd = 0; dd < D; dd++) sh[accBase + dd] = sh[accBase + dd] * correction;
            runningMax = newMax;
        }

        float inv = 1f / (runningSum + 1e-10f);
        for (int dd = 0; dd < D; dd++)
            output[oBase + dd] = sh[accBase + dd] * inv;
    }

    /// <summary>
    /// Lane-split attention WITHOUT warp shuffles: the register kernel's layout (T = D / 16 lanes a query, each lane owning 16 dims of Q and of the
    /// output in registers, every lane of the group busy) with the cross-lane q.k sum done in shared memory a tile of <see cref="LsKeys"/> keys at a time:
    /// each lane writes its partial dots for the tile, one barrier, then the group's threads sum them into the tile's scores (one per query and key), a
    /// second barrier, then each lane runs a tile-wise online softmax (one rescale a tile) over its 16 accumulators. Two barriers every 16 keys and no
    /// per-thread D-wide slice: the per-query kernel holds 4 threads a group at D 512, 4 live lanes of a 64-wide wave, and FLUX's VAE attention ran
    /// past an RX 590's watchdog there (2026-11-28, Lore). <paramref name="SKV"/> is a SCALAR argument: the barriers sit in its loop, and WGSL requires
    /// a uniform bound (a value read from the params buffer is not one). Queries past the last run clamped and store nothing, so every thread reaches
    /// every barrier.
    /// </summary>
    private static void FusedAttentionLaneSplitImpl<T, TKeys>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        int SKV, int end)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
        => FusedAttentionLaneSplitBody<T, TKeys>(Q, K, V, output, sinks, p, TKeys.Steps(SKV, end), sinks);

    private static void FusedAttentionLaneSplitListedImpl<T>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        int SKV,
        ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T>
        => FusedAttentionLaneSplitBody<T, ListedKeys>(Q, K, V, output, sinks, p, SKV, list);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]   // into its kernels, whatever its size: the dense one must stay the code it was
    private static void FusedAttentionLaneSplitBody<T, TKeys>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        int SKV,
        ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5], window = p[6], kvOffset = p[7], gqaGroup = p[8], sinkCount = p[9], kvStride = p[10];
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int tid = Group.IdxX;
        int nLanes = D / RegTileD;
        int qpg = LsGroup / nLanes;                    // queries a group
        int ql = tid / nLanes, t = tid % nLanes;       // threads past qpg * nLanes idle (D / 16 not dividing the group) but reach every barrier
        int qlC = ql < qpg ? ql : 0;
        int rawQuery = Grid.IdxX * qpg + ql;
        bool active = ql < qpg && rawQuery < BH * SQ;
        int query = active ? rawQuery : 0;

        int sq = query % SQ, bh = query / SQ, kvHead = bh / gqaGroup;
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int ownPos = kvOffset + sq, keyRow = sq * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, ownPos);
        int oBase = p[11] == 1 ? sBase : hBase;
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;
        int myDim = (t < nLanes ? t : 0) * RegTileD;
        int kvHeadBase = kvHead * kvHeadStride + myDim;

        // [key][thread] partial dots, rows padded by one float (LsPartStride): step 1's writes (consecutive threads, one key) hit consecutive banks, and
        // step 2's reads (thread (q, j) walks u) land on bank (j + u) % 32, two-way at worst. The [thread][key] layout this replaced put 32 threads'
        // writes on 2 banks (stride 16 floats): a 16-way conflict on every one of a tile's 16 writes. MEASURED 2026-11-28 (RTX 4070): no change in time
        // (scalar-load form 74-77 ms on the 4096 x 4096, D 512 tile either way); kept because it costs nothing. The win was the F32 route's 128-bit loads.
        var part = SharedMemory.Allocate<float>(LsKeys * LsPartStride);           // 8.06 KB
        var sc = SharedMemory.Allocate<float>(LsGroup * LsKeys / LsMinLanes);     // [query][key] scores (1 KB)

        var qr = new float[RegTileD];
        var acc = new float[RegTileD];
        for (int d = 0; d < RegTileD; d++) { qr[d] = Q[qBase + myDim + d]; acc[d] = 0f; }
        float runningMax = -1e10f, runningSum = 0f;

        for (int k0 = 0; k0 < SKV; k0 += LsKeys)
        {
            // 1. this lane's partial dots for the tile (keys past the end read the last key; their scores are masked in step 2)
            for (int j = 0; j < LsKeys; j++)
            {
                int kBase = kvHeadBase + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, ownPos, Math.Min(k0 + j, SKV - 1)), lastSlot) * kvTokenStride;
                float pd = 0f;
                for (int d = 0; d < RegTileD; d++)
                    pd = float.MultiplyAddEstimate(qr[d], PrecisionConvert.ConvertToSingle(K[kBase + d]), pd);
                part[j * LsPartStride + tid] = pd;
            }
            Group.Barrier();
            // 2. the tile's scores: one thread per (query, key) sums that query's lanes
            for (int i = tid; i < qpg * LsKeys; i += LsGroup)
            {
                int q = i / LsKeys, j = i - q * LsKeys;
                float s = 0f;
                int row = j * LsPartStride + q * nLanes;
                for (int u = 0; u < nLanes; u++) s += part[row + u];
                int rq = Grid.IdxX * qpg + q;
                int rs = (rq < BH * SQ ? rq : 0) % SQ, qPos = kvOffset + rs;
                int key = k0 + j, kv = TKeys.Key(list, rs * keyBudget, keyShift, TKeys.Blocks(keyBudget, keyShift, qPos), qPos, key);
                int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
                int windowOk = ((qPos - window - kv) >> 31) & 1;
                int inRange = ((key - SKV) >> 31) & 1;
                int valid = causalOk & windowOk & inRange;
                sc[i] = s * scale * valid + -1e30f * (1 - valid);
            }
            Group.Barrier();
            // 3. tile-wise online softmax: one rescale, then the tile's weights into the 16 accumulators
            float m = -1e30f;
            for (int j = 0; j < LsKeys; j++) m = MathF.Max(m, sc[qlC * LsKeys + j]);
            float newMax = MathF.Max(runningMax, m);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum *= correction;
            for (int d = 0; d < RegTileD; d++) acc[d] *= correction;
            for (int j = 0; j < LsKeys; j++)
            {
                float w = IntrinsicMath.Fast.Exp(sc[qlC * LsKeys + j] - newMax);
                runningSum += w;
                int vBase = kvHeadBase + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, ownPos, Math.Min(k0 + j, SKV - 1)), lastSlot) * kvTokenStride;
                for (int d = 0; d < RegTileD; d++)
                    acc[d] = float.MultiplyAddEstimate(w, PrecisionConvert.ConvertToSingle(V[vBase + d]), acc[d]);
            }
            runningMax = newMax;
            // no third barrier: the next tile writes `part` (read only before barrier 2) and writes `sc` only after its own barrier 1, which every
            // thread reaches after finishing step 3 here
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            for (int d = 0; d < RegTileD; d++) acc[d] *= correction;
        }

        float inv = 1f / (runningSum + 1e-10f);
        if (active)
            for (int d = 0; d < RegTileD; d++)
                output[oBase + myDim + d] = acc[d] * inv;
    }

    /// <summary>F32 form of <see cref="FusedAttentionLaneSplitImpl{T, TKeys}"/> with 128-bit Q / K / V loads (<see cref="F4"/> via AsAligned16,
    /// views cast host-side as for <see cref="FusedAttentionPerQueryRegisterF32Impl"/>): 4 loads a 16-dim tile instead of 16, the same MAC order, so the
    /// output is bit-identical to the generic form at T = float. Every float offset used is a multiple of 4 (D % 16 == 0, myDim = t * 16, D-multiple strides).</summary>
    private static void FusedAttentionLaneSplitF32Impl<TKeys>(
        ArrayView<F4> Q4,
        ArrayView<F4> K4,
        ArrayView<F4> V4,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        int SKV, int end)
        where TKeys : struct, IKeyOrder
        => FusedAttentionLaneSplitF32Body<TKeys>(Q4, K4, V4, output, sinks, p, TKeys.Steps(SKV, end), sinks);

    private static void FusedAttentionLaneSplitF32ListedImpl(
        ArrayView<F4> Q4,
        ArrayView<F4> K4,
        ArrayView<F4> V4,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        int SKV,
        ArrayView1D<float, Stride1D.Dense> list)
        => FusedAttentionLaneSplitF32Body<ListedKeys>(Q4, K4, V4, output, sinks, p, SKV, list);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]   // into its kernels, whatever its size: the dense one must stay the code it was
    private static void FusedAttentionLaneSplitF32Body<TKeys>(
        ArrayView<F4> Q4,
        ArrayView<F4> K4,
        ArrayView<F4> V4,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        int SKV,
        ArrayView1D<float, Stride1D.Dense> list)
        where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5], window = p[6], kvOffset = p[7], gqaGroup = p[8], sinkCount = p[9], kvStride = p[10];
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int tid = Group.IdxX;
        int nLanes = D / RegTileD;
        int qpg = LsGroup / nLanes;
        int ql = tid / nLanes, t = tid % nLanes;
        int qlC = ql < qpg ? ql : 0;
        int rawQuery = Grid.IdxX * qpg + ql;
        bool active = ql < qpg && rawQuery < BH * SQ;
        int query = active ? rawQuery : 0;

        int sq = query % SQ, bh = query / SQ, kvHead = bh / gqaGroup;
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int ownPos = kvOffset + sq, keyRow = sq * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, ownPos);
        int oBase = p[11] == 1 ? sBase : hBase;
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;
        int myDim = t * RegTileD;
        int kvHeadBase = kvHead * kvHeadStride + myDim;

        var part = SharedMemory.Allocate<float>(LsKeys * LsPartStride);
        var sc = SharedMemory.Allocate<float>(LsGroup * LsKeys / LsMinLanes);

        var qr = new float[RegTileD];
        var acc = new float[RegTileD];
        int qOff4 = (qBase + myDim) >> 2;
        for (int i = 0; i < RegTileD / 4; i++)
        {
            var qv = Q4.AsAligned16()[qOff4 + i];
            qr[i * 4 + 0] = qv.A; qr[i * 4 + 1] = qv.B; qr[i * 4 + 2] = qv.C; qr[i * 4 + 3] = qv.D;
        }
        for (int d = 0; d < RegTileD; d++) acc[d] = 0f;
        float runningMax = -1e10f, runningSum = 0f;

        for (int k0 = 0; k0 < SKV; k0 += LsKeys)
        {
            for (int j = 0; j < LsKeys; j++)
            {
                int kBase4 = (kvHeadBase + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, ownPos, Math.Min(k0 + j, SKV - 1)), lastSlot) * kvTokenStride) >> 2;
                float pd = 0f;
                for (int i = 0; i < RegTileD / 4; i++)
                {
                    var k4 = K4.AsAligned16()[kBase4 + i];
                    pd = float.MultiplyAddEstimate(qr[i * 4 + 0], k4.A, pd);
                    pd = float.MultiplyAddEstimate(qr[i * 4 + 1], k4.B, pd);
                    pd = float.MultiplyAddEstimate(qr[i * 4 + 2], k4.C, pd);
                    pd = float.MultiplyAddEstimate(qr[i * 4 + 3], k4.D, pd);
                }
                part[j * LsPartStride + tid] = pd;
            }
            Group.Barrier();
            for (int i = tid; i < qpg * LsKeys; i += LsGroup)
            {
                int q = i / LsKeys, j = i - q * LsKeys;
                float s = 0f;
                int row = j * LsPartStride + q * nLanes;
                for (int u = 0; u < nLanes; u++) s += part[row + u];
                int rq = Grid.IdxX * qpg + q;
                int rs = (rq < BH * SQ ? rq : 0) % SQ, qPos = kvOffset + rs;
                int key = k0 + j, kv = TKeys.Key(list, rs * keyBudget, keyShift, TKeys.Blocks(keyBudget, keyShift, qPos), qPos, key);
                int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
                int windowOk = ((qPos - window - kv) >> 31) & 1;
                int inRange = ((key - SKV) >> 31) & 1;
                int valid = causalOk & windowOk & inRange;
                sc[i] = s * scale * valid + -1e30f * (1 - valid);
            }
            Group.Barrier();
            float m = -1e30f;
            for (int j = 0; j < LsKeys; j++) m = MathF.Max(m, sc[qlC * LsKeys + j]);
            float newMax = MathF.Max(runningMax, m);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum *= correction;
            for (int d = 0; d < RegTileD; d++) acc[d] *= correction;
            for (int j = 0; j < LsKeys; j++)
            {
                float w = IntrinsicMath.Fast.Exp(sc[qlC * LsKeys + j] - newMax);
                runningSum += w;
                int vBase4 = (kvHeadBase + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, ownPos, Math.Min(k0 + j, SKV - 1)), lastSlot) * kvTokenStride) >> 2;
                for (int i = 0; i < RegTileD / 4; i++)
                {
                    var v4 = V4.AsAligned16()[vBase4 + i];
                    acc[i * 4 + 0] = float.MultiplyAddEstimate(w, v4.A, acc[i * 4 + 0]);
                    acc[i * 4 + 1] = float.MultiplyAddEstimate(w, v4.B, acc[i * 4 + 1]);
                    acc[i * 4 + 2] = float.MultiplyAddEstimate(w, v4.C, acc[i * 4 + 2]);
                    acc[i * 4 + 3] = float.MultiplyAddEstimate(w, v4.D, acc[i * 4 + 3]);
                }
            }
            runningMax = newMax;
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            for (int d = 0; d < RegTileD; d++) acc[d] *= correction;
        }

        float inv = 1f / (runningSum + 1e-10f);
        if (active)
            for (int d = 0; d < RegTileD; d++)
                output[oBase + myDim + d] = acc[d] * inv;
    }

    /// <summary>Warp-cooperative REGISTER per-query attention (opt-in GGUF_ATTN_REG, CUDA-first). T = D/RegTileD
    /// lanes cooperate on ONE query; each lane owns dims [t·16,(t+1)·16) for BOTH the Q·K dot-partial AND the output,
    /// holding its 16 online-softmax accumulators in REGISTERS (the const-16 array scalar-replaces — Geordi's recipe;
    /// NO shared-mem slice, NO barrier). Per kv: each lane computes its partial dot; the T lanes butterfly-reduce it
    /// via Warp.ShuffleXor (aligned power-of-2 group → every lane gets the full dot); then each lane runs the SAME
    /// scalar online-softmax recurrence and updates its 16 register accs. Same masking/recurrence as
    /// FusedAttentionPerQueryStridedImpl; the dot is summed per-tile+shuffle (vs sequential) so it matches to GEMV
    /// float-reduction tolerance (argmax-identical). Requires warp==32 + D%16==0; block = one warp holding 32/T queries.</summary>
    private static void FusedAttentionPerQueryRegisterImpl<T, TKeys>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
        => FusedAttentionPerQueryRegisterBody<T, TKeys>(Q, K, V, output, sinks, p, sinks);

    private static void FusedAttentionPerQueryRegisterListedImpl<T>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T>
        => FusedAttentionPerQueryRegisterBody<T, ListedKeys>(Q, K, V, output, sinks, p, list);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]   // into its kernels, whatever its size: the dense one must stay the code it was
    private static void FusedAttentionPerQueryRegisterBody<T, TKeys>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T> where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], SKV = TKeys.Steps(p[2], p[7] + p[1]), D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];
        int kvStride = p[10];
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int lane = Group.IdxX;          // 0..31 (block = one 32-lane warp)
        int nLanes = D / RegTileD;      // lanes cooperating per query (4/8/16)
        int qPerWarp = 32 / nLanes;     // queries per warp
        int rawQuery = Grid.IdxX * qPerWarp + lane / nLanes;
        int t = lane % nLanes;          // this lane's dim tile
        // NO early return: a partial last warp would make the Warp.ShuffleXor below DIVERGENT (subgroup ops with
        // inactive lanes are UB on WebGPU + CUDA). Instead ALL lanes run the shuffle uniformly — out-of-range lanes
        // read a CLAMPED in-bounds query (query=0, safe) and just skip the final output store. (lane/nLanes is
        // constant within a query's nLanes-group, so a group is wholly active or inactive — but we keep every lane
        // live so the subgroup op is genuinely uniform, per Geordi's WGSL-uniformity guidance, 4.16.2.)
        bool active = rawQuery < BH * SQ;
        int query = active ? rawQuery : 0;

        int sq = query % SQ;
        int bh = query / SQ;
        int kvHead = bh / gqaGroup;
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int oBase = p[11] == 1 ? sBase : hBase;
        int qPos = kvOffset + sq;
        int keyRow = sq * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, qPos);
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;
        int myDim = t * RegTileD;       // first head-dim this lane owns

        var acc = new float[RegTileD];  // REGISTERS (const 16 → scalar-replaced; no shared mem)
        for (int d = 0; d < RegTileD; d++) acc[d] = 0f;
        // Hoist this lane's 16 Q floats into registers ONCE - the kv loop previously re-read the
        // SAME 16 values from global memory every iteration (SKV x 16 redundant loads per lane;
        // attribution measured this kernel at 56% of the DAv3 WebGPU frame). Pure load hoist -
        // arithmetic order unchanged, output bit-identical.
        var qr = new float[RegTileD];
        for (int d = 0; d < RegTileD; d++) qr[d] = Q[qBase + myDim + d];
        float runningMax = -1e10f;
        float runningSum = 0f;

        for (int key = 0; key < SKV; key++)
        {
            int kv = TKeys.Key(list, keyRow, keyShift, blocks, qPos, key), slot = TKeys.Slot(kv, lastSlot);
            int kBase = kvHead * kvHeadStride + slot * kvTokenStride;
            float pd = 0f;
            for (int d = 0; d < RegTileD; d++)
                pd = float.MultiplyAddEstimate(qr[d], PrecisionConvert.ConvertToSingle(K[kBase + myDim + d]), pd);
            // butterfly-reduce the partial dot across this query's nLanes (aligned power-of-2 → all lanes get it).
            for (int off = nLanes >> 1; off > 0; off >>= 1)
                pd += Warp.ShuffleXor(pd, off);
            float score = pd * scale;
            int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
            int windowOk = ((qPos - window - kv) >> 31) & 1;
            int valid = causalOk & windowOk;
            score = score * valid + -1e30f * (1 - valid);

            float newMax = MathF.Max(runningMax, score);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            float weight = IntrinsicMath.Fast.Exp(score - newMax);
            runningSum = runningSum * correction + weight;
            for (int d = 0; d < RegTileD; d++)
                acc[d] = acc[d] * correction + weight * PrecisionConvert.ConvertToSingle(V[kBase + myDim + d]);
            runningMax = newMax;
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            for (int d = 0; d < RegTileD; d++) acc[d] = acc[d] * correction;
            runningMax = newMax;
        }

        float inv = 1f / (runningSum + 1e-10f);
        if (active)
            for (int d = 0; d < RegTileD; d++)
                output[oBase + myDim + d] = acc[d] * inv;
    }

    /// <summary>F32 specialization of <see cref="FusedAttentionPerQueryRegisterImpl{T, TKeys}"/>: same lanes/tiles/
    /// masking/recurrence and the same MAC ORDER (output bit-identical to the generic form at T=float), but the
    /// K/V streams and the one-time Q hoist go through 128-bit <see cref="F4"/> loads via
    /// <c>AsAligned16()</c> (PTX ld.v4.b32 / WGSL vec4&lt;f32&gt;) - 4 loads per 16-dim tile instead of 16.
    /// The kv loop is the DAv3 WebGPU frame's dominant term (attribution: 49.5ms of 88ms = 56%) and is
    /// load-bound, so load width is the lever. Host routes here for T=float when the Q/K/V view byte offsets
    /// are 16-aligned (AsAligned16 is an alignment ASSERTION - misalignment is UB); every float offset used is
    /// a multiple of 4 by construction (D%16==0, myDim=t*16, strides are D-multiples), so F4-unit indexing is
    /// exact.</summary>
    private static void FusedAttentionPerQueryRegisterF32Impl<TKeys>(
        ArrayView<F4> Q4,
        ArrayView<F4> K4,
        ArrayView<F4> V4,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
        where TKeys : struct, IKeyOrder
        => FusedAttentionPerQueryRegisterF32Body<TKeys>(Q4, K4, V4, output, sinks, p, sinks);

    private static void FusedAttentionPerQueryRegisterF32ListedImpl(
        ArrayView<F4> Q4,
        ArrayView<F4> K4,
        ArrayView<F4> V4,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list)
        => FusedAttentionPerQueryRegisterF32Body<ListedKeys>(Q4, K4, V4, output, sinks, p, list);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]   // into its kernels, whatever its size: the dense one must stay the code it was
    private static void FusedAttentionPerQueryRegisterF32Body<TKeys>(
        ArrayView<F4> Q4,
        ArrayView<F4> K4,
        ArrayView<F4> V4,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list)
        where TKeys : struct, IKeyOrder
    {
        // Q/K/V arrive PRE-CAST to F4 (host-side Cast<F4>()) because the WGSL backend has no
        // in-kernel ViewCast lowering (fail-loud NotSupportedException; same reason Vec4LoadImpl
        // takes ArrayView<F4> params) - AsAligned16 on the raw param at the use site below is the
        // exact shape the WGSL vec4 trigger (and the PTX ld.v4 path) recognizes.
        int BH = p[0], SQ = p[1], SKV = TKeys.Steps(p[2], p[7] + p[1]), D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];
        int kvStride = p[10];
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int lane = Group.IdxX;
        int nLanes = D / RegTileD;
        int qPerWarp = 32 / nLanes;
        int rawQuery = Grid.IdxX * qPerWarp + lane / nLanes;
        int t = lane % nLanes;
        bool active = rawQuery < BH * SQ;   // same no-early-return uniformity contract as the generic form
        int query = active ? rawQuery : 0;

        int sq = query % SQ;
        int bh = query / SQ;
        int kvHead = bh / gqaGroup;
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int oBase = p[11] == 1 ? sBase : hBase;
        int qPos = kvOffset + sq;
        int keyRow = sq * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, qPos);
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;
        int myDim = t * RegTileD;

        var acc = new float[RegTileD];
        for (int d = 0; d < RegTileD; d++) acc[d] = 0f;
        // One-time Q hoist into registers (the generic form re-read these SKV times), F4-wide.
        var qr = new float[RegTileD];
        int qOff4 = (qBase + myDim) >> 2;
        for (int i = 0; i < RegTileD / 4; i++)
        {
            var qv = Q4.AsAligned16()[qOff4 + i];
            qr[i * 4 + 0] = qv.A; qr[i * 4 + 1] = qv.B; qr[i * 4 + 2] = qv.C; qr[i * 4 + 3] = qv.D;
        }
        float runningMax = -1e10f;
        float runningSum = 0f;

        for (int key = 0; key < SKV; key++)
        {
            int kv = TKeys.Key(list, keyRow, keyShift, blocks, qPos, key), slot = TKeys.Slot(kv, lastSlot);
            int kBase4 = (kvHead * kvHeadStride + slot * kvTokenStride + myDim) >> 2;
            float pd = 0f;
            for (int i = 0; i < RegTileD / 4; i++)
            {
                var kv4 = K4.AsAligned16()[kBase4 + i];   // one 128-bit load; MAC order below matches the scalar form
                pd = float.MultiplyAddEstimate(qr[i * 4 + 0], kv4.A, pd);
                pd = float.MultiplyAddEstimate(qr[i * 4 + 1], kv4.B, pd);
                pd = float.MultiplyAddEstimate(qr[i * 4 + 2], kv4.C, pd);
                pd = float.MultiplyAddEstimate(qr[i * 4 + 3], kv4.D, pd);
            }
            for (int off = nLanes >> 1; off > 0; off >>= 1)
                pd += Warp.ShuffleXor(pd, off);
            float score = pd * scale;
            int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
            int windowOk = ((qPos - window - kv) >> 31) & 1;
            int valid = causalOk & windowOk;
            score = score * valid + -1e30f * (1 - valid);

            float newMax = MathF.Max(runningMax, score);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            float weight = IntrinsicMath.Fast.Exp(score - newMax);
            runningSum = runningSum * correction + weight;
            for (int i = 0; i < RegTileD / 4; i++)
            {
                var vv4 = V4.AsAligned16()[kBase4 + i];   // one 128-bit load; update order matches the scalar form
                acc[i * 4 + 0] = acc[i * 4 + 0] * correction + weight * vv4.A;
                acc[i * 4 + 1] = acc[i * 4 + 1] * correction + weight * vv4.B;
                acc[i * 4 + 2] = acc[i * 4 + 2] * correction + weight * vv4.C;
                acc[i * 4 + 3] = acc[i * 4 + 3] * correction + weight * vv4.D;
            }
            runningMax = newMax;
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            for (int d = 0; d < RegTileD; d++) acc[d] = acc[d] * correction;
            runningMax = newMax;
        }

        float inv = 1f / (runningSum + 1e-10f);
        if (active)
            for (int d = 0; d < RegTileD; d++)
                output[oBase + myDim + d] = acc[d] * inv;
    }

    /// <summary>
    /// Single-pass grouped-per-query attention (contiguous f32 K/V) — the fast path for SKV ≤ AttnSharedSkvMax.
    /// One thread GROUP per (bh, sq): phase 1 computes EVERY Q·K score once into shared <c>scores[]</c>; phase 2
    /// has each thread own a slice of the D output dims and replay the per-element online softmax over the resident
    /// scores. Fewer barriers + a simpler inner loop than the KV-tiled kernel, so it's faster when all scores fit
    /// shared. BIT-IDENTICAL to <see cref="FusedAttentionImpl"/> (same dd-order dot, same per-kv recurrence order).
    /// </summary>
    private static void FusedAttentionGroupedImpl(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<float, Stride1D.Dense> K,
        ArrayView1D<float, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int BH = p[0], SQ = p[1], SKV = p[2], D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];

        int g = Grid.IdxX;
        int tid = Group.IdxX;
        int bh = g / SQ;
        int sq = g % SQ;

        int kvHead = bh / gqaGroup;
        // Per-thread bases: heads-major [1,heads,seq,hd] vs seq-major [1,seq,heads,hd]. p[12]=1 → READ Q seq-major
        // (graph dropped the Q pre-transpose, step 2); p[11]=1 → WRITE output seq-major (dropped the post-attention
        // transpose, step 1). Independent flags (step 1 shipped with Q still heads-major / p[12]=0).
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int oBase = p[11] == 1 ? sBase : hBase;
        int qPos = kvOffset + sq;
        // K/V layout (p[13]=1 seq-major [kv,kvHeads,hd]: head offset D, token stride kvHeads*D; else head-major
        // contiguous: head offset SKV*D, token D). Drops the K/V pre-attention transposes (step 3).
        int kvHeadStride = p[13] == 1 ? D : SKV * D;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;

        var qSh = SharedMemory.Allocate<float>(AttnHeadDimMax);
        var scores = SharedMemory.Allocate<float>(AttnSharedSkvMax);

        for (int dd = tid; dd < D; dd += AttnGroupSize)
            qSh[dd] = Q[qBase + dd];
        Group.Barrier();

        for (int kv = tid; kv < SKV; kv += AttnGroupSize)
        {
            int kBase = kvHead * kvHeadStride + kv * kvTokenStride;
            float dot = 0f;
            for (int dd = 0; dd < D; dd++)
                dot += qSh[dd] * K[kBase + dd];
            float score = dot * scale;
            int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
            int windowOk = ((qPos - window - kv) >> 31) & 1;
            int valid = causalOk & windowOk;
            scores[kv] = score * valid + -1e30f * (1 - valid);
        }
        Group.Barrier();

        for (int d = tid; d < D; d += AttnGroupSize)
        {
            float runningMax = -1e10f;
            float runningSum = 0f;
            float weightedV = 0f;
            for (int kv = 0; kv < SKV; kv++)
            {
                float score = scores[kv];
                float newMax = MathF.Max(runningMax, score);
                float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
                float weight = IntrinsicMath.Fast.Exp(score - newMax);
                runningSum = runningSum * correction + weight;
                weightedV = weightedV * correction + weight * V[kvHead * kvHeadStride + kv * kvTokenStride + d];
                runningMax = newMax;
            }
            if (sinkCount > 0)
            {
                float sink = sinks[bh % sinkCount];
                float newMax = MathF.Max(runningMax, sink);
                float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
                runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
                weightedV = weightedV * correction;
                runningMax = newMax;
            }
            output[oBase + d] = weightedV / (runningSum + 1e-10f);
        }
    }

    /// <summary>Strided + native-low-p <typeparamref name="T"/> variant of <see cref="FusedAttentionGroupedImpl"/>
    /// (single-pass, SKV ≤ AttnSharedSkvMax). Byte-identical at T=float, p[10]=SKV*D.</summary>
    private static void FusedAttentionGroupedStridedImpl<T>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
        where T : unmanaged, INumber<T>
    {
        int BH = p[0], SQ = p[1], SKV = p[2], D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];
        int kvStride = p[10];

        int g = Grid.IdxX;
        int tid = Group.IdxX;
        int bh = g / SQ;
        int sq = g % SQ;

        int kvHead = bh / gqaGroup;
        // Per-thread bases: heads-major [1,heads,seq,hd] vs seq-major [1,seq,heads,hd]. p[12]=1 → READ Q seq-major
        // (graph dropped the Q pre-transpose, step 2); p[11]=1 → WRITE output seq-major (dropped the post-attention
        // transpose, step 1). Independent flags (step 1 shipped with Q still heads-major / p[12]=0).
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int oBase = p[11] == 1 ? sBase : hBase;
        int qPos = kvOffset + sq;
        // K/V layout (p[13]=1 seq-major store [kv,kvHeads,hd]: head offset D, token stride kvHeads*D; else head-major
        // strided: head offset kvStride, token D). Drops the K/V pre-attention transposes (step 3).
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;

        var qSh = SharedMemory.Allocate<float>(AttnHeadDimMax);
        var scores = SharedMemory.Allocate<float>(AttnSharedSkvMax);

        for (int dd = tid; dd < D; dd += AttnGroupSize)
            qSh[dd] = Q[qBase + dd];
        Group.Barrier();

        for (int kv = tid; kv < SKV; kv += AttnGroupSize)
        {
            int kBase = kvHead * kvHeadStride + kv * kvTokenStride;
            float dot = 0f;
            for (int dd = 0; dd < D; dd++)
                dot = float.MultiplyAddEstimate(qSh[dd], PrecisionConvert.ConvertToSingle(K[kBase + dd]), dot);
            float score = dot * scale;
            int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
            int windowOk = ((qPos - window - kv) >> 31) & 1;
            int valid = causalOk & windowOk;
            scores[kv] = score * valid + -1e30f * (1 - valid);
        }
        Group.Barrier();

        for (int d = tid; d < D; d += AttnGroupSize)
        {
            float runningMax = -1e10f;
            float runningSum = 0f;
            float weightedV = 0f;
            for (int kv = 0; kv < SKV; kv++)
            {
                float score = scores[kv];
                float newMax = MathF.Max(runningMax, score);
                float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
                float weight = IntrinsicMath.Fast.Exp(score - newMax);
                runningSum = runningSum * correction + weight;
                weightedV = weightedV * correction + weight * PrecisionConvert.ConvertToSingle(V[kvHead * kvHeadStride + kv * kvTokenStride + d]);
                runningMax = newMax;
            }
            if (sinkCount > 0)
            {
                float sink = sinks[bh % sinkCount];
                float newMax = MathF.Max(runningMax, sink);
                float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
                runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
                weightedV = weightedV * correction;
                runningMax = newMax;
            }
            output[oBase + d] = weightedV / (runningSum + 1e-10f);
        }
    }

    /// <summary>
    /// KV-TILED grouped attention (contiguous f32 K/V) — the unbounded-SKV path (SKV &gt; AttnSharedSkvMax).
    /// One thread GROUP per (bh, sq); KV is processed one <see cref="AttnKvBlock"/> at a time so only a single
    /// block of scores is resident, making SKV unbounded. Each thread keeps ONE online softmax shared across its
    /// up-to-4 owned output dims + a weightedV per dim, and the per-kv recurrence runs IN ORDER, so the result is
    /// BIT-IDENTICAL to <see cref="FusedAttentionGroupedImpl"/> and the per-element <see cref="FusedAttentionImpl"/>.
    /// </summary>
    private static void FusedAttentionTiledImpl(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<float, Stride1D.Dense> K,
        ArrayView1D<float, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int BH = p[0], SQ = p[1], SKV = p[2], D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];

        int g = Grid.IdxX;        // one group per (bh, sq)
        int tid = Group.IdxX;     // 0..AttnGroupSize-1
        int bh = g / SQ;
        int sq = g % SQ;

        int kvHead = bh / gqaGroup;
        // Per-thread bases: heads-major [1,heads,seq,hd] vs seq-major [1,seq,heads,hd]. p[12]=1 → READ Q seq-major
        // (graph dropped the Q pre-transpose, step 2); p[11]=1 → WRITE output seq-major (dropped the post-attention
        // transpose, step 1). Independent flags (step 1 shipped with Q still heads-major / p[12]=0).
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int oBase = p[11] == 1 ? sBase : hBase;
        int qPos = kvOffset + sq;
        // K/V layout (p[13]=1 seq-major [kv,kvHeads,hd]: head offset D, token stride kvHeads*D; else head-major
        // contiguous: head offset SKV*D, token D). Drops the K/V pre-attention transposes (step 3).
        int kvHeadStride = p[13] == 1 ? D : SKV * D;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;

        var qSh = SharedMemory.Allocate<float>(AttnHeadDimMax);
        var scoresBlk = SharedMemory.Allocate<float>(AttnKvBlock);

        // Load this query's Q row into shared once (an exact copy → the dot stays bit-identical).
        for (int dd = tid; dd < D; dd += AttnGroupSize)
            qSh[dd] = Q[qBase + dd];
        Group.Barrier();

        // Each thread owns up to 4 output dims d0..d3 = tid + {0,1,2,3}·G (< D), keeping ONE online softmax
        // (runningMax/runningSum, identical across the dims since they depend only on the scores) and a weightedV
        // per owned dim. KV is processed in blocks: each block's scores are computed ONCE into shared scoresBlk[],
        // then the per-kv online recurrence runs over the block IN ORDER — the SAME per-kv order as
        // FusedAttentionImpl, so the result is BIT-IDENTICAL while the shared footprint is one block (unbounded SKV).
        int d0 = tid, d1 = tid + AttnGroupSize, d2 = tid + 2 * AttnGroupSize, d3 = tid + 3 * AttnGroupSize;
        float runningMax = -1e10f, runningSum = 0f;
        float wV0 = 0f, wV1 = 0f, wV2 = 0f, wV3 = 0f;

        for (int blockStart = 0; blockStart < SKV; blockStart += AttnKvBlock)
        {
            int curBK = Math.Min(AttnKvBlock, SKV - blockStart);
            for (int j = tid; j < curBK; j += AttnGroupSize)
            {
                int kv = blockStart + j;
                int kBase = kvHead * kvHeadStride + kv * kvTokenStride;
                float dot = 0f;
                for (int dd = 0; dd < D; dd++)
                    dot += qSh[dd] * K[kBase + dd];
                float score = dot * scale;
                int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
                int windowOk = ((qPos - window - kv) >> 31) & 1;
                int valid = causalOk & windowOk;
                scoresBlk[j] = score * valid + -1e30f * (1 - valid);
            }
            Group.Barrier();
            for (int j = 0; j < curBK; j++)
            {
                int vBase = kvHead * kvHeadStride + (blockStart + j) * kvTokenStride;
                float score = scoresBlk[j];
                float newMax = MathF.Max(runningMax, score);
                float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
                float weight = IntrinsicMath.Fast.Exp(score - newMax);
                runningSum = runningSum * correction + weight;
                if (d0 < D) wV0 = wV0 * correction + weight * V[vBase + d0];
                if (d1 < D) wV1 = wV1 * correction + weight * V[vBase + d1];
                if (d2 < D) wV2 = wV2 * correction + weight * V[vBase + d2];
                if (d3 < D) wV3 = wV3 * correction + weight * V[vBase + d3];
                runningMax = newMax;
            }
            Group.Barrier();
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            wV0 *= correction; wV1 *= correction; wV2 *= correction; wV3 *= correction;
            runningMax = newMax;
        }

        // Division (not reciprocal-multiply) to match FusedAttentionImpl bit-for-bit.
        if (d0 < D) output[oBase + d0] = wV0 / (runningSum + 1e-10f);
        if (d1 < D) output[oBase + d1] = wV1 / (runningSum + 1e-10f);
        if (d2 < D) output[oBase + d2] = wV2 / (runningSum + 1e-10f);
        if (d3 < D) output[oBase + d3] = wV3 / (runningSum + 1e-10f);
    }

    /// <summary>
    /// Strided + native-low-p <typeparamref name="T"/> K/V variant of <see cref="FusedAttentionTiledImpl"/>
    /// (the unbounded-SKV KV-cache prefill path). K/V read in type T and converted in-register
    /// (<c>PrecisionConvert.ConvertToSingle</c>) with the per-head element stride <c>p[10]</c>. With T=float and
    /// <c>p[10]=SKV*D</c> it is byte-identical to <see cref="FusedAttentionTiledImpl"/> and, in turn, to the
    /// per-element <see cref="FusedAttentionStridedImpl{T, TKeys}"/> (the correctness anchor).
    /// </summary>
    private static void FusedAttentionTiledStridedImpl<T>(
        ArrayView1D<float, Stride1D.Dense> Q,
        ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks,
        ArrayView1D<int, Stride1D.Dense> p)
        where T : unmanaged, INumber<T>
    {
        int BH = p[0], SQ = p[1], SKV = p[2], D = p[3];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int sinkCount = p[9];
        int kvStride = p[10];

        int g = Grid.IdxX;
        int tid = Group.IdxX;
        int bh = g / SQ;
        int sq = g % SQ;

        int kvHead = bh / gqaGroup;
        // Per-thread bases: heads-major [1,heads,seq,hd] vs seq-major [1,seq,heads,hd]. p[12]=1 → READ Q seq-major
        // (graph dropped the Q pre-transpose, step 2); p[11]=1 → WRITE output seq-major (dropped the post-attention
        // transpose, step 1). Independent flags (step 1 shipped with Q still heads-major / p[12]=0).
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D;
        int qBase = p[12] == 1 ? sBase : hBase;
        int oBase = p[11] == 1 ? sBase : hBase;
        int qPos = kvOffset + sq;
        // K/V layout (p[13]=1 seq-major store [kv,kvHeads,hd]: head offset D, token stride kvHeads*D; else head-major
        // strided: head offset kvStride, token D). Drops the K/V pre-attention transposes (step 3).
        int kvHeadStride = p[13] == 1 ? D : kvStride;
        int kvTokenStride = p[13] == 1 ? (BH / gqaGroup) * D : D;

        var qSh = SharedMemory.Allocate<float>(AttnHeadDimMax);
        var scoresBlk = SharedMemory.Allocate<float>(AttnKvBlock);

        for (int dd = tid; dd < D; dd += AttnGroupSize)
            qSh[dd] = Q[qBase + dd];
        Group.Barrier();

        // KV-tiled grouped attention (see FusedAttentionTiledImpl) — strided low-p K/V read in type T and
        // converted in-register; per-head base uses the explicit stride p[10]. Bit-identical to the contiguous
        // grouped kernel (and the per-element strided kernel) at T=float, p[10]=SKV*D.
        int d0 = tid, d1 = tid + AttnGroupSize, d2 = tid + 2 * AttnGroupSize, d3 = tid + 3 * AttnGroupSize;
        float runningMax = -1e10f, runningSum = 0f;
        float wV0 = 0f, wV1 = 0f, wV2 = 0f, wV3 = 0f;

        for (int blockStart = 0; blockStart < SKV; blockStart += AttnKvBlock)
        {
            int curBK = Math.Min(AttnKvBlock, SKV - blockStart);
            for (int j = tid; j < curBK; j += AttnGroupSize)
            {
                int kv = blockStart + j;
                int kBase = kvHead * kvHeadStride + kv * kvTokenStride;
                float dot = 0f;
                for (int dd = 0; dd < D; dd++)
                    dot = float.MultiplyAddEstimate(qSh[dd], PrecisionConvert.ConvertToSingle(K[kBase + dd]), dot);
                float score = dot * scale;
                int causalOk = 1 - (causal & ((qPos - kv) >> 31) & 1);
                int windowOk = ((qPos - window - kv) >> 31) & 1;
                int valid = causalOk & windowOk;
                scoresBlk[j] = score * valid + -1e30f * (1 - valid);
            }
            Group.Barrier();
            for (int j = 0; j < curBK; j++)
            {
                int vBase = kvHead * kvHeadStride + (blockStart + j) * kvTokenStride;
                float score = scoresBlk[j];
                float newMax = MathF.Max(runningMax, score);
                float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
                float weight = IntrinsicMath.Fast.Exp(score - newMax);
                runningSum = runningSum * correction + weight;
                if (d0 < D) wV0 = wV0 * correction + weight * PrecisionConvert.ConvertToSingle(V[vBase + d0]);
                if (d1 < D) wV1 = wV1 * correction + weight * PrecisionConvert.ConvertToSingle(V[vBase + d1]);
                if (d2 < D) wV2 = wV2 * correction + weight * PrecisionConvert.ConvertToSingle(V[vBase + d2]);
                if (d3 < D) wV3 = wV3 * correction + weight * PrecisionConvert.ConvertToSingle(V[vBase + d3]);
                runningMax = newMax;
            }
            Group.Barrier();
        }

        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            float newMax = MathF.Max(runningMax, sink);
            float correction = IntrinsicMath.Fast.Exp(runningMax - newMax);
            runningSum = runningSum * correction + IntrinsicMath.Fast.Exp(sink - newMax);
            wV0 *= correction; wV1 *= correction; wV2 *= correction; wV3 *= correction;
            runningMax = newMax;
        }

        if (d0 < D) output[oBase + d0] = wV0 / (runningSum + 1e-10f);
        if (d1 < D) output[oBase + d1] = wV1 / (runningSum + 1e-10f);
        if (d2 < D) output[oBase + d2] = wV2 / (runningSum + 1e-10f);
        if (d3 < D) output[oBase + d3] = wV3 / (runningSum + 1e-10f);
    }

    public void Dispose()
    {
        _paramsUpload?.Dispose(); _paramsUpload = null;
        foreach (var buf in _paramsRing) buf?.Dispose();
        Array.Clear(_paramsRing);
        // The capture slots outlive individual captures on purpose (a recorded plan binds them); they die
        // with the kernel, i.e. with the session that owns every plan holding them.
        foreach (var buf in _captureSlots) buf?.Dispose();
        Array.Clear(_captureSlots); _captureBlock?.Dispose(); _captureBlock = null;
        foreach (var buf in _retiredCaptureSlots) { try { buf.Dispose(); } catch { } }
        _retiredCaptureSlots.Clear();
        _dummySinks?.Dispose();
        _dummySinks = null;
        ReleaseScratch();
    }
}
