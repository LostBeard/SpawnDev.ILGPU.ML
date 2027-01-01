using System.IO;
using System.Threading;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Tensors;

/// <summary>
/// GPU buffer pool for reusing allocations. Buffers are bucketed by size
/// (rounded up to next power of 2) to maximize reuse.
///
/// Usage:
///   var tensor = pool.Rent(new[] { 1370, 384 });
///   // ... use tensor ...
///   pool.Return(tensor);
/// </summary>
public partial class BufferPool : IDisposable, IDeviceMemoryReclaimer
{
    private readonly Accelerator _accelerator;
    // Every pool registers with its accelerator as a holder of reclaimable memory (ILGPU MemoryPressure), so an
    // allocation ANYWHERE on the device - another model's pool, a KV cache, a weight upload - can have this pool's
    // idle buffers back before the driver runs out. That reclaim arrives on the ALLOCATING thread, usually not
    // ours: _sync guards the free buckets and the allocation lists against it. The owner's own use stays
    // single-threaded; the lock is uncontended except during such a reclaim. MEASURED 2026-10-12 (Vertex, four
    // models in one process on a 12 GB card): 7.3 GB idle across the pools, 1.4 GB spilled into system RAM by a
    // driver that never fails an allocation, and a one-sentence reply took 5.5 minutes.
    private readonly object _sync = new();
    private long _lastUsedTimestamp = System.Diagnostics.Stopwatch.GetTimestamp();
    // Running total of the free buckets, readable from any thread without the lock (ReclaimableBytes).
    private long _freeBucketedBytesCounter;
    // > 0 while a captured graph replays buffers that sit in this pool's free buckets (see Pin).
    private int _pinCount;
    private readonly Dictionary<int, StableFreeList<MemoryBuffer1D<float, Stride1D.Dense>>> _buckets = new();
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _allBuffers = new();
    // CUDA-graph capture: an UNNAMED Rent is never Returned (Return keys on name), so it would allocate a fresh
    // buffer every call → a cuMemAlloc mid-capture (illegal). In capture-mode we hand unnamed Rents a STABLE
    // per-forward-ordinal slot (allocated in the WARM pass, reused thereafter; reset on ForwardGeneration). The
    // op's GPU write into the buffer is captured normally; only the buffer address must stay fixed for replay.
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _captureUnnamedSlots = new();
    private int _captureUnnamedNext;
    private long _captureUnnamedGen = -1;
    // fp16 weight buffers (ILGPU.Half) — half the bytes of the fp32 _allBuffers. Tracked separately for
    // disposal (different element type). See AllocateHalfWeightFromStreamAsync.
    private readonly List<MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>> _allHalfBuffers = new();
    // Native low-precision weight buffers of any element type (BFloat16 / Float8E* / ...). Held as the base
    // MemoryBuffer because only disposal is needed here; the typed view lives on the LowPTensor<T>.
    private readonly List<MemoryBuffer> _allLowPBuffers = new();

    // GPU fp16->fp32 upcast for the zero-copy weight-load path: lets an fp16-source weight that needs an
    // fp32 GPU buffer stream JS->GPU (bytes never enter .NET) instead of the CPU read+convert loop.
    private SpawnDev.ILGPU.ML.Kernels.PrecisionConvertKernels? _fp16Convert;
    // Causal-mask generator: a triangular mask is a pure function of its shape, so it is cheaper to
    // GENERATE on the GPU than to upload. See the mask branch in AllocatePermanentChunked.
    private SpawnDev.ILGPU.ML.Kernels.MaskKernels? _maskKernels;
    // Deferred fp16-upcast temp buffers: freed as a BATCH after ONE drain (see AllocatePermanentFromStreamAsync)
    // — a per-weight drain is 52s on WebGPU. Caller MUST call FlushPendingFp16ConvertsAsync at end-of-load.
    // Holds the base MemoryBuffer, not MemoryBuffer1D<Half>: the deferred-drain trick is identical for every
    // low-precision source type (Half / BFloat16 / FP8), and disposal only needs the base.
    private readonly List<MemoryBuffer> _pendingFp16Temps = new();
    private long _pendingFp16Bytes;
    private const long Fp16TempFlushCap = 64L * 1024 * 1024; // 64MB of pending temps → drain + free the batch
    // fp16 ACTIVATION pool (mixed-precision activations): bucketed Half buffers for graph intermediates,
    // the half-bytes counterpart to the fp32 _buckets/_namedBuffers. Returned buffers reuse by size bucket.
    private readonly Dictionary<int, StableFreeList<MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>>> _halfBuckets = new();
    private readonly Dictionary<string, MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>> _halfNamedBuffers = new();

    /// <summary>Total fp16 (Half) buffers this pool has allocated (weights + activations).</summary>
    public int AllocatedHalfBufferCount => _allHalfBuffers.Count;

    /// <summary>Total number of GPU buffers allocated by this pool.</summary>
    public int AllocatedBufferCount => _allBuffers.Count;
    /// <summary>Number of buffers available for reuse.</summary>
    public int AvailableBufferCount { get { lock (_sync) return _buckets.Values.Sum(s => s.Count); } }

    /// <summary>
    /// Buffers currently RENTED (recorded in <c>_namedBuffers</c>, not yet Returned). Rising across a pass
    /// while the free count falls is the signature of rentals that never come back - which drains the pool
    /// and, during a capture, turns every later Rent into an allocation.
    /// </summary>
    public int LiveNamedCount => _namedBuffers.Count;

    /// <summary>Buffers this pool allocated that are not free (weights and unnamed scratch included), with their names ("" = none): neither in a bucket nor an idle slot of a reuse plan. As many
    /// before as after a run whose outputs were returned = the run kept nothing.</summary>
    internal Dictionary<MemoryBuffer, string> RentedBuffers()
    {
        lock (_sync)
        {
            var rented = new Dictionary<MemoryBuffer, string>(ReferenceEqualityComparer.Instance);
            foreach (var b in _allBuffers) rented[b.Buffer] = _live.TryGetValue(b.Buffer, out var r) ? r.Name ?? "" : "";
            foreach (var b in _allHalfBuffers) rented[b.Buffer] = _liveHalf.TryGetValue(b.Buffer, out var r) ? r.Name ?? "" : "";
            foreach (var free in _buckets.Values) foreach (var b in free) rented.Remove(b.Buffer);
            foreach (var free in _halfBuckets.Values) foreach (var b in free) rented.Remove(b.Buffer);
            foreach (var (b, slot) in _slotOf) if (!slot.Busy) rented.Remove(b);
            return rented;
        }
    }

    /// <summary>The rented (not yet Returned) fp32 buffers by name and size, largest first. Diagnostic: diff it across runs to name a rent that never comes back.</summary>
    public List<(string Name, long Bytes)> LiveNamedBuffers()
    {
        lock (_sync) return _namedBuffers.Select(kv => (kv.Key, kv.Value.LengthInBytes)).OrderByDescending(x => x.Item2).ToList();
    }

    /// <summary>
    /// Compact "bucketSize:freeCount" profile of the FREE buckets, largest counts first. Answers the
    /// question a miss count alone cannot: whether the capture pass started against an EMPTY pool or a
    /// pool primed with the WRONG bucket sizes. Diagnostic only.
    /// </summary>
    public string BucketProfileSummary(int top = 10)
    {
        lock (_sync)
        {
            var parts = _buckets.Where(kv => kv.Value.Count > 0)
                .OrderByDescending(kv => kv.Value.Count)
                .Take(top)
                .Select(kv => $"{kv.Key}:{kv.Value.Count}");
            return string.Join(" ", parts);
        }
    }

    /// <summary>Test/diagnostic switch: when true, the browser JS zero-copy weight-upload path is skipped and
    /// the .NET byte[] chunked path is used instead. Lets a measurement A/B the two upload paths from the same
    /// cached source to isolate the JS&lt;-&gt;.NET copy cost. Default false (zero-copy on where applicable).</summary>
    public static bool DisableJsZeroCopyWeights = false;

    /// <summary>DIAGNOSTIC (VAE-decode "external Instance reference no longer exists" regression hunt): count of
    /// times the under-pressure <c>AllocateWithReclaim</c> reclaim (<see cref="DisposeBucketedBuffers"/>) has
    /// FIRED — i.e. the pool hit GPU memory pressure mid-run and disposed bucketed buffers. On WebGPU the pre-
    /// reclaim flush is a sync <c>Synchronize()</c> (flush, NOT a drain), so a reclaim firing mid-forward is the
    /// prime suspect for a disposed-while-referenced buffer. Non-zero after a crashing VAE decode = confirmed.
    /// Cumulative; a consumer resets via <see cref="ResetReclaimTrace"/> before a measured generation.</summary>
    public static int ReclaimFireCount;
    /// <summary>Those of the flow that records a step, since <see cref="ResetReclaimTrace"/>: another engine that runs short of memory meanwhile says nothing about the recorded step's buffers.</summary>
    internal static int ReclaimsWhileCapturing;
    /// <summary>Total bytes disposed across all reclaim fires (see <see cref="ReclaimFireCount"/>).</summary>
    public static long ReclaimFreedBytes;
    /// <summary>When true, each reclaim fire logs its node (GraphExecutor.CurrentRunNodeIndex), buffer count, and
    /// bytes to the console. Default off (a healthy run never reclaims).</summary>
    public static bool TraceReclaim = false;
    /// <summary>Zero the reclaim trace counters before a measured generation.</summary>
    public static void ResetReclaimTrace() { ReclaimFireCount = 0; ReclaimFreedBytes = 0; ReclaimsWhileCapturing = 0; }

    /// <summary>DIAGNOSTIC (node-256 disposed-instance repro): when &gt;0, FORCE a reclaim
    /// (<see cref="DisposeBucketedBuffers"/>) every N in-run <see cref="Rent"/>s — deterministically injecting the
    /// exact buffer-disposal an under-pressure <c>AllocateWithReclaim</c> does in production, WITHOUT needing a
    /// real OOM (which a fat GPU never hits with SD-Turbo). If disposing bucketed buffers mid-forward is unsafe
    /// (a bucketed buffer is still referenced by a batched dispatch), this reproduces "external Instance reference
    /// no longer exists" at the next drain — deterministically, in ANY environment. If it stays green, bucketed
    /// buffers are drain-safe and the reclaim path is EXONERATED. Only fires while a run is active
    /// (GraphExecutor.CurrentRunNodeIndex &gt;= 0). Default 0 = off.</summary>
    public static int ForceReclaimEveryNRents = 0;
    private int _rentsSinceForcedReclaim;

    /// <summary>Total weight bytes uploaded straight from JS to the GPU (zero-copy: never entered the .NET heap)
    /// by the browser streaming-load path. Stays 0 on desktop / non-JS streams. Lets a load measurement confirm
    /// the zero-copy path actually fired instead of the .NET byte[] fallback.</summary>
    public long ZeroCopyWeightBytes { get; private set; }

    // ── Opt-in peak instrumentation (default OFF = zero cost). Measures whether the pool's high-water is
    //    the SUM of intermediates (reuse failure → memory planning fixes it) or a genuinely large LIVE set
    //    (→ needs fp16 activations / tiling). Static so a console measurement reads it without wiring. ──
    /// <summary>Enable peak-bytes tracking on Rent (diagnostic; default false).</summary>
    public static bool TrackPeaks = false;
    /// <summary>DIAGNOSTIC: log every NEW (not bucket-reused) allocation ≥ LargeRunAllocThresholdBytes that
    /// happens DURING a graph run — for hunting a per-gen not-Returned leak on a warm resident pipeline.</summary>
    public static bool LogLargeRunAllocs = false;
    /// <summary>Threshold (bytes) for LogLargeRunAllocs. Default 64 MiB.</summary>
    public static long LargeRunAllocThresholdBytes = 64L * 1024 * 1024;

    /// <summary>
    /// Opt-in diagnostic: log each tensor that takes the PROTO-RESIDENT path in
    /// <see cref="AllocatePermanentChunked"/> - i.e. it has no <c>raw_data</c> to seek to, so the streaming
    /// loader cannot stream it and its values must be converted and host-copied. Off by default (libraries
    /// do not log unconditionally). Turn it on to find out WHICH tensors keep a model off the zero-copy
    /// path, rather than inferring it from a byte count in a guard message.
    /// </summary>
    public static bool LogProtoResidentTensors = false;

    // ── Pool OWNERSHIP diagnostics (ZipVoice long-utterance buffer-aliasing hunt, 2026-09-01) ──
    //
    // Rent/Return key ownership on the tensor NAME alone, so the pool's record of "which buffer is named X"
    // is whatever was Rented under X most recently. That is sound for a straight-line graph run once, and
    // unsound the moment a name is Rented twice while an earlier tensor of that name is still LIVE — which
    // is exactly what a CACHED subgraph executor does when its plan re-runs (ZipVoice's Euler sampler runs
    // the same If-branch plan 4x per utterance and hands its outputs out to the caller). Then:
    //   • REBIND-LIVE  - Rent('X') overwrites the record while the previous buffer of X is still live.
    //   • ALIEN-RETURN - Return(tensor named 'X') pools whatever _namedBuffers['X'] now holds, which is a
    //                    DIFFERENT, still-live buffer. That buffer is now in the free bucket AND live, so
    //                    the next Rent of its size bucket hands out a second view of it: two live tensors
    //                    aliasing one buffer, and the smaller one's values get clobbered.
    // Both are OBSERVATIONS, not repairs — they print what happened and change nothing.
    /// <summary>Opt-in (<c>ML_TRACE_POOL=1</c>): report Rent/Return ownership violations - a name re-Rented
    /// while its previous buffer is still live, and a Return that pools a buffer the returned tensor does not
    /// view. Off by default (a library never logs unconditionally).</summary>
    public static bool TracePoolOwnership
        = Environment.GetEnvironmentVariable("ML_TRACE_POOL") is "1" or "true";
    /// <summary>
    /// DIAGNOSTIC: when non-null, every <see cref="Return"/>/<see cref="ReturnHalf"/> appends (name, the buffer it
    /// put in the free list, node index). Lets a capture name WHICH release recycled a buffer an output views.
    /// </summary>
    public static List<(string Name, MemoryBuffer Buffer, int Node)>? ReturnLog;

    /// <summary>Every ownership violation seen since the last <see cref="ResetPoolOwnershipTrace"/>, in order.
    /// Non-empty after a run = the pool handed the same buffer to two live tensors.</summary>
    public static readonly List<string> PoolOwnershipViolations = new();
    /// <summary>Clear <see cref="PoolOwnershipViolations"/> before a measured run.</summary>
    public static void ResetPoolOwnershipTrace() { lock (PoolOwnershipViolations) PoolOwnershipViolations.Clear(); }

    /// <summary>
    /// Pool a buffer on <see cref="Return"/> ONLY when the returned tensor is the one the pool recorded under
    /// that name (<c>ML_STRICT_RETURN=1</c>). A mismatch becomes a no-op instead of pooling a buffer this
    /// tensor never owned - which may still be in use.
    /// </summary>
    /// <remarks>
    /// A switch rather than a silent behaviour change because it trades a correctness risk for a reuse loss:
    /// every mismatched Return stops recycling its buffer, so the pool's high-water can rise. Kept separable
    /// so the two can be measured against each other on the same graph rather than argued about.
    /// </remarks>
    public static bool StrictReturnIdentity
        = Environment.GetEnvironmentVariable("ML_STRICT_RETURN") is "1" or "true";

    /// <summary>
    /// Fill every rented buffer with <c>0xFF</c> bytes - which is NaN for float32 - before handing it out
    /// (<c>ML_POISON_RENT=1</c>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// A pooled buffer arrives holding the LAST tensor's values, so a node that reads memory it did not write
    /// reads plausible numbers instead of garbage, and the graph runs to completion with a wrong answer. That
    /// is invisible to every value gate whose reference happens to be close, and it is why changing the pool's
    /// recycling pattern (e.g. <see cref="StrictReturnIdentity"/>) MOVES the error instead of removing it -
    /// the tell that a read is unwritten rather than miscomputed.
    /// </para>
    /// <para>
    /// Poisoning makes that deterministic and LOUD: NaN propagates through arithmetic, so the first node whose
    /// output turns NaN is the node that read what nobody wrote. Diagnostic only - it costs a MemSet per Rent.
    /// </para>
    /// </remarks>
    public static bool PoisonRentedBuffers
        = Environment.GetEnvironmentVariable("ML_POISON_RENT") is "1" or "true";

    /// <summary>
    /// DIAGNOSTIC (<c>ML_POISON_FREE=1</c>): fill a buffer with NaN the moment it goes back into a free bucket.
    /// </summary>
    /// <remarks>
    /// The twin of <see cref="PoisonRentedBuffers"/>, for the opposite defect: a buffer released while a later node
    /// still reads it. Without memory pressure such a buffer usually still holds its values when the late reader
    /// runs, so the bug is silent; under pressure a reclaim frees it first and the read is an illegal address
    /// (MEASURED 2026-10-12, Vertex: Kernel_PadImpl reading freed memory on CUDA). The fill is enqueued after the
    /// release on the same stream, so a reader enqueued BEFORE the release still sees the real values: only a
    /// premature release turns an output NaN.
    /// </remarks>
    public static bool PoisonFreedBuffers
        = Environment.GetEnvironmentVariable("ML_POISON_FREE") is "1" or "true";

    /// <summary>
    /// The byte <see cref="PoisonRentedBuffers"/> fills with. Default <c>0xFF</c> = NaN as float32.
    /// </summary>
    /// <remarks>
    /// 🔴 THE VALUE IS THE EXPERIMENT, not a detail. NaN and a large FINITE value fail in OPPOSITE
    /// directions through a comparison: <c>max(NaN, x)</c> generally yields <c>x</c>, so NaN silently
    /// LOSES and a reduction over unwritten padding still returns the right answer - while
    /// <c>0x7F7F7F7F</c> (3.4e38) WINS and destroys it.
    /// <para>
    /// MEASURED 2026-09-04 on WebGPU, ZipVoice at 296 characters: with poison OFF the synthesis was
    /// NONDETERMINISTIC and wrong (two different audio hashes, 67% / 73% read-back) while CUDA was
    /// bit-identical and 100%; with poison ON (0xFF/NaN) it became bit-identical and 100% - and NO NaN
    /// reached the output. Stale pooled values are harmful, NaN is harmless, nothing reads poison as
    /// arithmetic. Setting this to <c>0x7F</c> distinguishes "a reduction reads beyond the valid region"
    /// (output goes garbage) from "the fill is merely acting as a barrier" (output stays correct).
    /// </para>
    /// </remarks>
    public static byte PoisonRentByte = 0xFF;

    /// <summary>
    /// Log every NAMED rent as <c>name=bufferId</c> (<c>ML_TRACE_RENTS=1</c>).
    /// </summary>
    /// <remarks>
    /// For graph capture/replay. A captured CUDA graph is a fixed list of kernel launches at FIXED device
    /// pointers, and replay re-runs NO C# - so every buffer the recorded work touches must be the SAME
    /// buffer on the replay pass. Pool reuse is order-dependent, so if anything perturbs the rent order
    /// between the capture pass and a later pass, the recorded pointers go stale and replay reads freed or
    /// foreign memory ("an illegal memory access was encountered" on CUDA, DXGI_ERROR_DEVICE_HUNG on
    /// WebGPU). Diffing this trace across the two passes answers whether that is what is happening, rather
    /// than inferring it from a crash address.
    /// </remarks>
    public static bool TraceRents
        = Environment.GetEnvironmentVariable("ML_TRACE_RENTS") is "1" or "true";

    /// <summary>
    /// Rents that MISSED the pool while <see cref="Graph.GraphExecutor.SuppressDrains"/> was set, i.e.
    /// during a capture pass. On CUDA every one of these is a <c>cuMemAlloc</c> mid-capture: illegal, the
    /// context is corrupted, and the next free anywhere access-violates. So a capture is only safe when
    /// this reads ZERO across the pass.
    /// </summary>
    /// <remarks>
    /// MEASURED 2026-09-09, ZipVoice fm_decoder on CUDA: <b>6,972 misses</b> across a 6,149-node graph -
    /// roughly one per node, spread over every bucket size (3,207 at bucket=1, 930 at 131072, 339 at
    /// 262144). That is the reported "an illegal memory access was encountered" in
    /// <c>Pipeline_ZipVoice_CaptureReplayFidelity</c>, and it is a PRIMING gap, not a kernel bug.
    /// The cause is a liveness mismatch: warm passes release on the DEFERRED schedule while the capture
    /// pass returns immediately, so the buckets warm leaves are not the buckets capture rents.
    /// </remarks>
    public static int CaptureMissCount;

    /// <summary>Reset <see cref="CaptureMissCount"/> before a pass you intend to prove miss-free.</summary>
    public static void ResetCaptureMissCount() => CaptureMissCount = 0;

    /// <summary>
    /// Buffers actually RETURNED to a bucket while <see cref="Graph.GraphExecutor.SuppressDrains"/> was set.
    /// Paired with <see cref="CaptureMissCount"/> it separates the two reasons a capture pass allocates:
    /// the pool was too small (returns happen, demand exceeds supply) versus nothing is being recycled at
    /// all (returns ~0, so every Rent is a first Rent). Those need opposite fixes, and a miss count alone
    /// cannot tell them apart.
    /// </summary>
    public static int CaptureReturnCount;

    /// <summary>
    /// Device buffers this process has allocated through ANY BufferPool. Static on purpose: a per-instance
    /// count can be read off the wrong pool - InferenceSession.ResolveExecutor hands each shape its own
    /// shape-specialised GraphExecutor, each with its own pool, so `session.Executor`'s pool is not
    /// necessarily the one a forward just used (measured: it read 0 while the graph was clearly allocating).
    /// Used to split "the accelerator's child objects are growing" into pool buffers versus everything else
    /// (kernels, streams, out-of-pool allocations), which have fixes in different places.
    /// </summary>
    public static int TotalDeviceAllocations;

    /// <summary>
    /// Cumulative wall time inside the device allocation itself (the <c>AllocateWithReclaim</c> call).
    /// </summary>
    /// <remarks>
    /// 🔴 A COUNT IS NOT A COST. MEASURED on Kokoro in a browser worker: sharing the pool across shape
    /// executors cut a new shape's fresh allocations 1,491 -> 589 and bought only ~170 ms of a ~1,280 ms
    /// cold-shape penalty, which prices an allocation at ~0.19 ms and rules it out as the cause - while
    /// the four WebGPU dispatch phases came back near-identical cold and warm (1,195 ms vs 1,117 ms),
    /// ruling those out too. Something else carries that second, and a counter that reports only "how
    /// many" cannot say whether it is this one. So this measures the allocation, rather than inviting the
    /// next reader to price it by arithmetic the way I just did.
    /// </remarks>
    public static double TotalDeviceAllocationMs;

    /// <summary>
    /// Names of the most recent FRESH device allocations (pool misses). A count says a forward leaks
    /// buffers; this says WHICH rents, which is what points at the operator responsible.
    /// Capped, and only appended when <see cref="TraceFreshAllocNames"/> is on.
    /// </summary>
    public static readonly List<string> RecentFreshAllocNames = new();

    /// <summary>True only inside <see cref="CudaGraphCapture"/>'s capture window: a pool miss then throws rather than allocating (see RentCore).</summary>
    /// <remarks>Only in the flow that records: another engine of the process goes on allocating meanwhile.</remarks>
    public static bool CudaCaptureActive { get => _cudaCaptureActive && Graph.GraphExecutor.InCaptureFlow; set => _cudaCaptureActive = value; }
    private static volatile bool _cudaCaptureActive;

    /// <summary>Enables <see cref="RecentFreshAllocNames"/>. Diagnostic; off by default.</summary>
    public static bool TraceFreshAllocNames;

    private static void PoolViolation(string message)
    {
        lock (PoolOwnershipViolations)
        {
            // Cap the list: a violating graph can repeat this thousands of times and the first few name it.
            if (PoolOwnershipViolations.Count < 200) PoolOwnershipViolations.Add(message);
            else if (PoolOwnershipViolations.Count == 200) PoolOwnershipViolations.Add("... (further violations suppressed)");
        }
        Console.WriteLine($"[POOL] {message}");
    }

    /// <summary>Short stable identity for a buffer, for the ownership trace.</summary>
    private static string Bid(object? buffer) =>
        buffer == null ? "none" : "#" + (System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(buffer) & 0xFFFFFF).ToString("x6");

    /// <summary>The <see cref="MemoryBuffer"/> a view actually points into. The generic struct constraint makes
    /// this a constrained call, so it does NOT box the view (<c>(IArrayView)view</c> would, on every Return).</summary>
    private static MemoryBuffer? BufferOf<TView>(TView view) where TView : struct, IArrayView
    {
        try { return view.Buffer; } catch { return null; }
    }

    /// <summary>
    /// USE-AFTER-RETURN check (diagnostic): is this tensor's buffer sitting in a FREE bucket right now?
    /// </summary>
    /// <remarks>
    /// A tensor whose buffer has been Returned is still perfectly readable - it just holds whatever the next
    /// Rent of that size bucket wrote. That is the other way one live 1-element value reads correctly on some
    /// executions and as another tensor's data on others, and unlike an aliasing Rent it leaves NO trace at
    /// the Return site. Checked at input-gather, it names the consuming node instead.
    /// Only meaningful with <see cref="TracePoolOwnership"/> on: the bucket scan is O(free buffers).
    /// </remarks>
    public bool IsReturnedToPool(Tensor tensor)
    {
        var actual = BufferOf(tensor.Data);
        return actual != null && IsBufferFree(actual);
    }

    /// <summary>Is this buffer sitting in a free bucket right now? O(free buffers) - diagnostic paths only.</summary>
    private bool IsBufferFree(MemoryBuffer buffer)
    {
        lock (_sync)
        {
            foreach (var stack in _buckets.Values)
                foreach (var b in stack)
                    if (ReferenceEquals(b.Buffer, buffer)) return true;   // a view's Buffer is the RAW buffer, not the MemoryBuffer1D wrapper
            return false;
        }
    }

    /// <summary>Report a consuming node reading a tensor whose buffer is already back in the free pool.</summary>
    public void NoteUseAfterReturn(string where, string tensorName)
        => PoolViolation($"USE-AFTER-RETURN '{tensorName}' read by {where}: its buffer is in the FREE bucket, " +
                         "so its contents belong to whatever Rented that bucket next");
    /// <summary>Max total fp32+fp16 bytes ever allocated by ANY pool at one Rent (sum of all live buffers).</summary>
    public static long PeakTotalBytes;
    /// <summary>Max simultaneously-RENTED (named/live, not yet Returned) bytes at one Rent — the true working set.</summary>
    public static long PeakLiveBytes;
    /// <summary>Reset the peak counters before a measured run.</summary>
    public static void ResetPeaks() { PeakTotalBytes = 0; PeakLiveBytes = 0; PeakLiveSnapshot = null; }

    /// <summary>When TrackLivePeakComposition is set, holds the (name, bytes, isHalf) of every live buffer at the
    /// moment the LIVE peak was last raised — i.e. exactly what dominates the working set. Diagnostic only.</summary>
    public static List<(string name, long bytes, bool isHalf)>? PeakLiveSnapshot;
    /// <summary>Capture <see cref="PeakLiveSnapshot"/> on each new LIVE peak (extra cost; default off).</summary>
    public static bool TrackLivePeakComposition = false;

    private void UpdatePeaks()
    {
        if (!TrackPeaks) return;
        long total = 0;
        foreach (var b in _allBuffers) total += b.LengthInBytes;
        foreach (var b in _allHalfBuffers) total += b.LengthInBytes;
        long live = 0;
        foreach (var kv in _namedBuffers) live += kv.Value.LengthInBytes;
        foreach (var kv in _halfNamedBuffers) live += kv.Value.LengthInBytes;
        if (total > PeakTotalBytes) PeakTotalBytes = total;
        if (live > PeakLiveBytes)
        {
            // Throttle the (O(buffers)) composition snapshot: only re-capture when the peak jumps by >2 MiB,
            // else thousands of micro-peak-raises each trigger a full snapshot and dominate runtime.
            bool bigJump = live - PeakLiveBytes > 2L * 1024 * 1024;
            PeakLiveBytes = live;
            if (TrackLivePeakComposition && (bigJump || PeakLiveSnapshot == null))
            {
                var snap = new List<(string, long, bool)>();
                foreach (var kv in _namedBuffers) snap.Add((kv.Key, kv.Value.LengthInBytes, false));
                foreach (var kv in _halfNamedBuffers) snap.Add((kv.Key, kv.Value.LengthInBytes, true));
                PeakLiveSnapshot = snap;
            }
        }
    }

    /// <summary>The raw device buffer behind a typed one (what the accelerator allocated and counts).</summary>
    internal static MemoryBuffer RawBuffer(MemoryBuffer buffer) => buffer is IArrayView { Buffer: { } raw } ? raw : buffer;

    /// <summary>Adds every device buffer this pool holds (live, free, planned, fp16, low-precision weights) to <paramref name="into"/>: a set, so a buffer two owners list counts once.</summary>
    internal void CollectDeviceBuffers(HashSet<MemoryBuffer> into)
    {
        lock (_sync)
        {
            foreach (var b in _allBuffers) into.Add(RawBuffer(b));
            foreach (var b in _allHalfBuffers) into.Add(RawBuffer(b));
            foreach (var b in _allLowPBuffers) into.Add(RawBuffer(b));
            foreach (var b in _captureUnnamedSlots) into.Add(RawBuffer(b));
            foreach (var b in _pendingFp16Temps) into.Add(RawBuffer(b));
            foreach (var slot in _slotOf.Values) into.Add(RawBuffer(slot.Buffer));
        }
    }

    public BufferPool(Accelerator accelerator)
    {
        _accelerator = accelerator;
        accelerator.RegisterReclaimer(this);
    }

    /// <summary>Bytes a reclaim could take from this pool right now: its free buckets, or 0 while pinned.</summary>
    public long ReclaimableBytes => Volatile.Read(ref _pinCount) > 0 ? 0 : Interlocked.Read(ref _freeBucketedBytesCounter);

    /// <summary>When this pool last handed out a buffer (<see cref="System.Diagnostics.Stopwatch.GetTimestamp"/>);
    /// the least recently used pool gives memory back first.</summary>
    public long LastUsedTimestamp => Interlocked.Read(ref _lastUsedTimestamp);

    /// <summary>
    /// Called by ILGPU's <see cref="MemoryPressure"/> from whichever thread is allocating: frees free-bucket
    /// buffers, largest first, until <paramref name="bytesWanted"/> is reached. Returns 0 without waiting when the
    /// owner is using the pool at this moment, when it is pinned by a captured graph, or during a capture window.
    /// </summary>
    public long Reclaim(long bytesWanted)
    {
        if (!Monitor.TryEnter(_sync)) return 0;
        try { return DisposeBucketedBuffers(bytesWanted); }
        finally { Monitor.Exit(_sync); }
    }

    /// <summary>
    /// Keeps this pool's free buffers from being reclaimed while a captured graph is alive. A capture (CUDA graph,
    /// WebGPU plan) bakes the addresses of the intermediates it was recorded with; those intermediates are Returned
    /// into the free buckets afterwards and every replay writes them again. Freeing one would leave the graph
    /// writing memory the pool no longer owns. Undo with <see cref="Unpin"/>.
    /// </summary>
    internal void Pin() => Interlocked.Increment(ref _pinCount);

    /// <summary>Undoes one <see cref="Pin"/>.</summary>
    internal void Unpin() => Interlocked.Decrement(ref _pinCount);

    /// <summary>True while a captured graph depends on this pool's free buffers (see <see cref="Pin"/>).</summary>
    public bool IsPinned => Volatile.Read(ref _pinCount) > 0;

    // ── Return by IDENTITY, not only by name ──
    // A name is re-Rented while its previous tensor is still live in two hot paths: the GGUF decode loop ('logits'
    // every step) and Whisper's decoder ('present.N.decoder.key/value'). Return(old tensor) used to pool whatever
    // the NAME recorded - the NEW, still-live buffer - so a live buffer sat in the free bucket. Harmless-looking
    // until a reclaim freed it under a running kernel: "an illegal memory access was encountered", Vertex
    // AiSessionTests turn 6, 2026-10-12. So every named rent is tracked by its raw buffer, with the name that
    // currently records it (null once the name moved on: orphaned but live), and Return frees the right buffer.
    private sealed class LiveRent<T>(MemoryBuffer1D<T, Stride1D.Dense> buffer, string? name) where T : unmanaged
    {
        public MemoryBuffer1D<T, Stride1D.Dense> Buffer { get; } = buffer;
        public string? Name { get; set; } = name;
    }
    private readonly Dictionary<MemoryBuffer, LiveRent<float>> _live = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<MemoryBuffer, LiveRent<global::ILGPU.Half>> _liveHalf = new(ReferenceEqualityComparer.Instance);
    // Raw buffers this pool allocated for Rent: tells a DOUBLE Return (own buffer is ours and already free) from an
    // alias (the tensor views memory the pool never rented under any name).
    private readonly HashSet<MemoryBuffer> _rentable = new(ReferenceEqualityComparer.Instance);

    /// <summary>Records <paramref name="buffer"/> as the live rent of <paramref name="name"/>; the buffer it replaces,
    /// if still live, is orphaned (its own tensor's Return will free it).</summary>
    private void Record(string name, MemoryBuffer1D<float, Stride1D.Dense> buffer)
    {
        NoteRebind(name, buffer);
        if (_namedBuffers.TryGetValue(name, out var previous) && !ReferenceEquals(previous, buffer)
            && _live.TryGetValue(previous.Buffer, out var orphan))
            orphan.Name = null;
        _namedBuffers[name] = buffer;
        _live[buffer.Buffer] = new LiveRent<float>(buffer, name);
    }

    private void RecordHalf(string name, MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense> buffer)
    {
        NoteRebindHalf(name, buffer);
        if (_halfNamedBuffers.TryGetValue(name, out var previous) && !ReferenceEquals(previous, buffer)
            && _liveHalf.TryGetValue(previous.Buffer, out var orphan))
            orphan.Name = null;
        _halfNamedBuffers[name] = buffer;
        _liveHalf[buffer.Buffer] = new LiveRent<global::ILGPU.Half>(buffer, name);
    }

    private void Track(MemoryBuffer1D<float, Stride1D.Dense> buffer) { lock (_sync) _allBuffers.Add(buffer); }

    private void TrackHalf(MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense> buffer) { lock (_sync) _allHalfBuffers.Add(buffer); }

    private void PushFree(MemoryBuffer1D<float, Stride1D.Dense> buffer)
    {
        if (NotePlannedFree(buffer)) return;   // a planned slot: free again, never in a bucket
        if (PoisonFreedBuffers && (buffer.IsDisposed || !_rentable.Contains(buffer.Buffer)))
            Console.WriteLine($"[POOL] FREE-OF-{(buffer.IsDisposed ? "DISPOSED" : "FOREIGN")} {Bid(buffer)} len={buffer.Length} " +
                              $"node {Graph.GraphExecutor.CurrentRunNodeIndex}\n{Environment.StackTrace}");
        int bucketSize = (int)buffer.Length;
        if (!_buckets.TryGetValue(bucketSize, out var stack))
        {
            stack = new StableFreeList<MemoryBuffer1D<float, Stride1D.Dense>>();
            _buckets[bucketSize] = stack;
        }
        if (PoisonFreedBuffers) { try { buffer.View.MemSet(PoisonRentByte); } catch { } }
        stack.Push(buffer);
        Interlocked.Add(ref _freeBucketedBytesCounter, buffer.LengthInBytes);
    }

    // ── Node-scoped scratch (unnamed Rents made while a graph run is executing) ──
    //
    // Return keys on the tensor NAME, so an unnamed Rent can never be Returned: every operator that took a
    // private temp (a de-alias copy, a params upload, a transpose staging buffer) kept it until the pool was
    // disposed. MEASURED 2026-09-28, DAv3-Small on CUDA: 16 fresh buffers on EVERY warm forward, all traced to
    // ConcatOperator's de-alias copy (the RoPE `cat(x, x)` nodes) - directly, or by draining a bucket a later
    // named Rent then missed. SpawnScene's 83-pass TruckFull cascade accumulated ~1,300 of them.
    // While a run has a sink installed, unnamed Rents are recorded here; the executor hands each node's
    // scratch back on its deferred-release schedule, except any buffer the node's outputs still view (an
    // escape, e.g. SplitToSequence's pieces), which stays out of the pool exactly as before.
    private List<MemoryBuffer1D<float, Stride1D.Dense>>? _scratchSink;

    /// <summary>Install the list unnamed Rents are recorded into (null = record nothing) and return the previous
    /// one, so a nested run (an If/Loop/Scan body sharing this pool) can restore its caller's sink.</summary>
    internal List<MemoryBuffer1D<float, Stride1D.Dense>>? SwapScratchSink(List<MemoryBuffer1D<float, Stride1D.Dense>>? sink)
    {
        var prev = _scratchSink;
        _scratchSink = sink;
        return prev;
    }

    /// <summary>Put an unnamed scratch buffer (see <see cref="SwapScratchSink"/>) back in its free bucket. The
    /// caller owns the timing: on browser backends only after a drain, like every other deferred release.</summary>
    internal void ReturnScratch(MemoryBuffer1D<float, Stride1D.Dense> buffer)
    {
        ReturnLog?.Add(("(scratch)", buffer, Graph.GraphExecutor.CurrentRunNodeIndex));
        lock (_sync) PushFree(buffer);
    }

    /// <summary>Rent a tensor with the given shape. May reuse a pooled buffer.</summary>
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _namedBuffers = new();

    /// <summary>
    /// Size buckets hand out the LOWEST-NUMBERED free buffer (true, default) instead of the last returned (false, the
    /// old LIFO stack), so a steady forward binds the same buffers in the same places every time. See
    /// <see cref="StableFreeList{T}"/>. A switch so the two can be timed against each other in one build.
    /// </summary>
    public static bool DeterministicReuse
    {
        get => StableFreeList<MemoryBuffer1D<float, Stride1D.Dense>>.Sorted;
        set
        {
            StableFreeList<MemoryBuffer1D<float, Stride1D.Dense>>.Sorted = value;
            StableFreeList<MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>>.Sorted = value;
        }
    }

    public Tensor Rent(int[] shape, string? name = null)
    {
        lock (_sync)
        {
            Interlocked.Exchange(ref _lastUsedTimestamp, System.Diagnostics.Stopwatch.GetTimestamp());
            return RentCore(shape, name);
        }
    }

    private Tensor RentCore(int[] shape, string? name)
    {
        int count = TensorHelpers.ElementCount(shape);
        int bucketSize = BucketSize(count);

        // DIAGNOSTIC: deterministically inject the production reclaim disposal mid-forward (see
        // ForceReclaimEveryNRents). Only while a run is active (not during weight load) so it exercises the
        // inference-time bucket contents, exactly like an under-pressure AllocateWithReclaim would.
        if (ForceReclaimEveryNRents > 0 && Graph.GraphExecutor.CurrentRunNodeIndex >= 0
            && !Graph.GraphExecutor.SuppressDrains
            && ++_rentsSinceForcedReclaim >= ForceReclaimEveryNRents)
        {
            _rentsSinceForcedReclaim = 0;
            DisposeBucketedBuffers();
        }

        // CUDA-graph capture: unnamed Rents get a stable per-forward slot (see _captureUnnamedSlots). Populated
        // during the warm pass (UseCaptureParamSlots set, SuppressDrains not) so no allocation on the capture pass.
        if (name == null && Graph.GraphExecutor.UseCaptureParamSlots)
        {
            long cgen = Graph.GraphExecutor.ForwardGeneration;
            if (cgen != _captureUnnamedGen) { _captureUnnamedGen = cgen; _captureUnnamedNext = 0; }
            int ci = _captureUnnamedNext++;
            MemoryBuffer1D<float, Stride1D.Dense> cbuf;
            if (ci < _captureUnnamedSlots.Count && _captureUnnamedSlots[ci].Length >= bucketSize)
                cbuf = _captureUnnamedSlots[ci];
            else
            {
                TotalDeviceAllocations++;
                cbuf = _accelerator.Allocate1D<float>(bucketSize);
                if (ci < _captureUnnamedSlots.Count) { _captureUnnamedSlots[ci].Dispose(); _captureUnnamedSlots[ci] = cbuf; }
                else _captureUnnamedSlots.Add(cbuf);
            }
            UpdatePeaks();
            return new Tensor(cbuf.View.SubView(0, count), shape, null);
        }

        bool planned = TryRentPlanned(bucketSize, out var buffer);
        if (planned || (_buckets.TryGetValue(bucketSize, out var stack) && stack.Count > 0 && (buffer = stack.Pop()) != null))
        {
            if (!planned) Interlocked.Add(ref _freeBucketedBytesCounter, -buffer.LengthInBytes);
            NoteRecordedRent(bucketSize, buffer);
            // 0xFF bytes = NaN as float32: the plausible leftovers of an earlier tensor are what hides an unwritten read. The fresh ones below too: they are zero on some backends and anything at all on others.
            if (PoisonRentedBuffers) buffer.View.MemSet(PoisonRentByte);
            // a slot can be larger than this rent's bucket: view exactly the bucket, as a bucket buffer is
            var tensor = new Tensor(planned && buffer.Length != bucketSize ? buffer.View.SubView(0, bucketSize) : buffer.View, shape, name);
            if (name != null) Record(name, buffer);
            else _scratchSink?.Add(buffer);
            if (TraceRents && name != null) Console.WriteLine($"[RENT] {name}={Bid(buffer)} reuse");
            UpdatePeaks();
            return tensor;
        }

        // CUDA-graph capture diagnostic: a pool allocation while SuppressDrains means the warm passes did NOT
        // prime this size-bucket, so the capture pass is about to cuMemAlloc (illegal mid-capture → native crash).
        // Naming it here (survives the crash) reveals which Rent site is under-primed. Inert in production.
        if (Graph.GraphExecutor.SuppressDrains)
        {
            // Counted ALWAYS, not only when the trace file is on: a capture is safe only when this is zero,
            // and the guard that decides whether to capture must not depend on a diagnostic being enabled.
            CaptureMissCount++;
            if (Graph.GraphExecutor.CaptureTraceFile != null)
            {
                try { System.IO.File.AppendAllText(Graph.GraphExecutor.CaptureTraceFile,
                    $"   -> POOL-ALLOC '{name}' count={count} bucket={bucketSize}  (capture priming gap)\n"); } catch { }
            }
            // 🔴 Inside a CUDA graph capture the allocation below is a cuMemAlloc on a capturing stream: an UNCATCHABLE access violation
            // that kills the process (MEASURED 2026-11-08, D-FINE-S). Throwing instead lets CudaGraphCapture end the capture and fall
            // back to a direct forward, and names the rent the warm passes did not prime.
            if (CudaCaptureActive)
                throw new InvalidOperationException($"CUDA graph capture: pool rent '{name ?? "(unnamed)"}' ({count} floats, bucket {bucketSize}) at node "
                    + $"{Graph.GraphExecutor.CurrentRunNodeIndex} ({Graph.GraphExecutor.CurrentRunOpType}) was not primed by the warm passes; "
                    + "allocating inside the capture window would crash the process, so the capture is abandoned.");
        }
        // Memory-bounded execution: the pool retains every Returned buffer in size-buckets for reuse, so a
        // 1-pass large model (e.g. a 512x512 VAE decode = ~227 distinct-size feature maps, each used once)
        // grows the pool to the SUM of its intermediates (multi-GB), not the live working set. Under GPU memory
        // pressure, ILGPU's AllocateWithReclaim flushes pending GPU work, runs our reclaim (dispose the
        // AVAILABLE Returned-not-live bucketed buffers), retries once, and throws our working-set message if
        // still OOM. Models that fit never hit this; models that don't are bounded to their live set.
        TotalDeviceAllocations++;
        if (TraceFreshAllocNames && RecentFreshAllocNames.Count < 4000)
            RecentFreshAllocNames.Add($"{name ?? "(unnamed)"}#{bucketSize}@{Graph.GraphExecutor.CurrentRunNodeIndex}:{Graph.GraphExecutor.CurrentRunOpType}");
        var _allocSw = System.Diagnostics.Stopwatch.StartNew();
        MemoryBuffer1D<float, Stride1D.Dense> newBuffer = _accelerator.AllocateWithReclaim(
            () => _accelerator.Allocate1D<float>(bucketSize),   // allocate
            () => DisposeBucketedBuffers(),                     // reclaim (dispose Returned-not-live), returns bytes freed
            reclaimed =>
            {
                long live = 0; foreach (var b in _allBuffers) live += b.LengthInBytes;
                long half = 0; foreach (var b in _allHalfBuffers) half += b.LengthInBytes;
                return $"GPU out of memory renting '{name}' (+{bucketSize * 4L / 1048576}MB) after reclaiming " +
                       $"{reclaimed / 1048576}MB of pooled buffers; live working set = {_allBuffers.Count} fp32 " +
                       $"({live / 1048576}MB) + {_allHalfBuffers.Count} fp16 ({half / 1048576}MB). Exceeds VRAM — " +
                       "needs tiled execution or fp16 activations.";
            });
        TotalDeviceAllocationMs += _allocSw.Elapsed.TotalMilliseconds;
        _allBuffers.Add(newBuffer);
        _rentable.Add(newBuffer.Buffer);
        NoteRecordedRent(bucketSize, newBuffer);
        if (PoisonRentedBuffers) newBuffer.View.MemSet(PoisonRentByte);
        // DIAGNOSTIC (Tuvok 2026-07-11): a NEW (not bucket-reused) large allocation DURING a run. On a warm,
        // resident pipeline these should be ~0 per gen (the working set reuses returned buckets). A buffer that
        // allocates fresh EVERY gen = a not-Returned leak (the +128MiB/gen SD-Turbo 2nd-gen OOM). Logs name+MiB.
        if (LogLargeRunAllocs && Graph.GraphExecutor.CurrentRunNodeIndex >= 0
            && newBuffer.LengthInBytes >= LargeRunAllocThresholdBytes)
            Console.WriteLine($"[NEW-ALLOC] node {Graph.GraphExecutor.CurrentRunNodeIndex} {newBuffer.LengthInBytes / 1048576.0:F1}MiB name='{name}' bucket={bucketSize}");
        var newTensor = new Tensor(newBuffer.View, shape, name);
        if (name != null) Record(name, newBuffer);
        else _scratchSink?.Add(newBuffer);
        if (TraceRents && name != null) Console.WriteLine($"[RENT] {name}={Bid(newBuffer)} fresh");
        UpdatePeaks();
        return newTensor;
    }

    /// <summary>Bytes held in the free buckets (Returned, not live), fp32 and fp16 together. What
    /// <see cref="ReleaseFreeBuffers"/> would give back.</summary>
    public long FreeBucketedBytes
    {
        get
        {
            lock (_sync)
            {
                long total = 0;
                foreach (var stack in _buckets.Values) foreach (var b in stack) total += b.LengthInBytes;
                foreach (var stack in _halfBuckets.Values) foreach (var b in stack) total += b.LengthInBytes;
                return total;
            }
        }
    }

    /// <summary>
    /// Dispose every free (Returned, not live) bucketed buffer and return the bytes freed. The explicit,
    /// caller-driven form of the under-pressure reclaim: a model that has finished its run and is
    /// idle holds its whole activation arena in these buckets (a 6-view DAv3 forward: 3.9 GB, MEASURED
    /// 2026-09-23) and nothing else on the GPU can have it back until this is called or the pool is
    /// disposed. On WebGPU the under-pressure path cannot fire at all - createBuffer never throws
    /// synchronously - so this is the ONLY way that memory comes back short of disposing the session.
    /// Pending dispatches are flushed first (see the encoder-safety note inside). Live tensors and
    /// permanent weights are untouched; the next run re-allocates on demand.
    /// </summary>
    public long ReleaseFreeBuffers() => DisposeBucketedBuffers();

    /// <summary>
    /// Dispose all AVAILABLE (Returned, not-live) bucketed buffers, reclaiming their GPU memory. Live (rented)
    /// buffers — held in <c>_namedBuffers</c> until Returned — and permanent weights are untouched. Called under
    /// GPU memory pressure (see Rent's catch). The pool re-allocates these sizes on demand afterward, so the
    /// only cost is lost reuse, never correctness. Returns bytes freed.
    /// </summary>
    /// <param name="target">Free at least this many bytes, largest buffers first, then stop; the default frees
    /// everything free. A partial reclaim keeps the small, frequently reused buckets warm.</param>
    private long DisposeBucketedBuffers(long target = long.MaxValue)
    {
        lock (_sync)
        {
            // A captured graph writes these buffers on every replay (see Pin): freeing one corrupts it.
            if (Volatile.Read(ref _pinCount) > 0) return 0;
            return target == long.MaxValue ? DisposeAllBucketedLocked() : DisposeLargestBucketedLocked(target);
        }
    }

    /// <summary>Partial reclaim under <see cref="_sync"/>: largest free buffers first until
    /// <paramref name="target"/> bytes are freed.</summary>
    private long DisposeLargestBucketedLocked(long target)
    {
        if (Graph.GraphExecutor.SuppressDrains) return 0;   // capture window: see DisposeAllBucketedLocked
        DropAllPlansLocked();   // planned slots become free buffers the reclaim can take
        var sizes = new List<(long Bytes, bool Half, int Key)>();
        // A bucket's key is its buffers' element count (Rent allocates exactly bucketSize elements).
        foreach (var kv in _buckets) if (kv.Value.Count > 0) sizes.Add((kv.Key * 4L, false, kv.Key));
        foreach (var kv in _halfBuckets) if (kv.Value.Count > 0) sizes.Add((kv.Key * 2L, true, kv.Key));
        if (sizes.Count == 0) return 0;
        sizes.Sort((a, b) => b.Bytes.CompareTo(a.Bytes));
        // Submit pending work first (browser), wait for it (CUDA / OpenCL): see DrainBeforeFree.
        DrainBeforeFree();

        long freed = 0; int nBuf = 0;
        foreach (var (_, half, key) in sizes)
        {
            if (half)
            {
                var stack = _halfBuckets[key];
                while (stack.Count > 0 && freed < target)
                {
                    var buf = stack.Pop();
                    freed += buf.LengthInBytes; nBuf++;
                    _allHalfBuffers.Remove(buf); _rentable.Remove(buf.Buffer);
                    buf.Dispose();
                }
            }
            else
            {
                var stack = _buckets[key];
                while (stack.Count > 0 && freed < target)
                {
                    var buf = stack.Pop();
                    freed += buf.LengthInBytes; nBuf++;
                    _allBuffers.Remove(buf); _rentable.Remove(buf.Buffer);
                    buf.Dispose();
                }
            }
            if (freed >= target) break;
        }
        Interlocked.Add(ref _freeBucketedBytesCounter, -freed);
        ReclaimFireCount++; ReclaimFreedBytes += freed; if (Graph.GraphExecutor.InCaptureFlow) ReclaimsWhileCapturing++;
        if (TraceReclaim)
            Console.WriteLine($"[RECLAIM #{ReclaimFireCount}] partial at node {Graph.GraphExecutor.CurrentRunNodeIndex}: " +
                $"disposed {nBuf} bucketed buffers, {freed / 1048576.0:F1} MiB of {target / 1048576.0:F1} MiB wanted");
        return freed;
    }

    /// <summary>Full reclaim under <see cref="_sync"/>: every free buffer.</summary>
    /// <summary>
    /// Before free buffers are disposed: on CUDA and OpenCL WAIT for the queued work (a free buffer may still be read by a queued kernel since
    /// <see cref="Graph.GraphExecutor.ImmediateRelease"/> returns buffers at their last use, not after a drain, and freeing device memory a queued kernel reads is
    /// undefined); on the browser backends SUBMIT the pending encoder (destroying a buffer of submitted work is legal; see DisposeAllBucketedLocked's note).
    /// Reclaims are rare (memory pressure), so the wait costs nothing in the common case. Any later use of a freed bucket has to Rent it under _sync first.
    /// </summary>
    internal void DrainBeforeFree()
    {
        if (_accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL)
            _accelerator.Synchronize();
        else
            try { _accelerator.Flush(); } catch { /* desktop CPU: no-op; browser: already-flushed is harmless */ }
    }

    private long DisposeAllBucketedLocked()
    {
        // NEVER free during a graph-capture window: cuMemFree while CUDA stream capture is active
        // corrupts the context (native 0xC0000005 at the NEXT free - SD-Turbo UNet capture under
        // VRAM pressure, 2026-07-03). Reclaiming nothing makes the OOM throw cleanly instead; the
        // capture wrapper falls back to the direct forward.
        if (Graph.GraphExecutor.SuppressDrains) return 0;
        DropAllPlansLocked();   // planned slots become free buffers the reclaim can take

        // Nothing bucketed → nothing to reclaim (and no need to flush).
        bool anyToDispose = false;
        foreach (var stack in _buckets.Values) if (stack.Count > 0) { anyToDispose = true; break; }
        if (!anyToDispose)
            foreach (var stack in _halfBuckets.Values) if (stack.Count > 0) { anyToDispose = true; break; }
        if (!anyToDispose) return 0;

        // ── WebGPU/WebGL command-encoder SAFETY (the SD-Turbo node-256 regression fix) ──
        // A bucketed (Returned) buffer can still be referenced by an UN-SUBMITTED dispatch batched in the
        // current command encoder. Destroying it now → "[Buffer] used in submit while destroyed" /
        // "external Instance reference no longer exists" at the next Queue.Submit (reproduced deterministically
        // via ForceReclaimEveryNRents). Flush() SUBMITS the pending encoder first — valid SYNCHRONOUSLY on every
        // backend (a no-op on desktop, the encoder submit on browser) — so every referenced buffer is now in an
        // IN-FLIGHT (submitted) command buffer, which WebGPU permits destroy() on (the memory is freed only once
        // the queued work completes). AllocateWithReclaim's OWN pre-reclaim flush is Accelerator.Synchronize(),
        // which THROWS on WebGPU and is swallowed (MemoryPressure.cs) → the encoder was never submitted before
        // this reclaim disposed. Flushing HERE makes the reclaim self-safe regardless of the caller.
        DrainBeforeFree();

        long freed = 0; int nBuf = 0;
        foreach (var stack in _buckets.Values)
            while (stack.Count > 0)
            {
                var buf = stack.Pop();
                freed += buf.LengthInBytes; nBuf++;
                _allBuffers.Remove(buf); _rentable.Remove(buf.Buffer);
                buf.Dispose();
            }
        _buckets.Clear();
        // Also reclaim returned-not-live fp16 activation buffers.
        foreach (var stack in _halfBuckets.Values)
            while (stack.Count > 0)
            {
                var buf = stack.Pop();
                freed += buf.LengthInBytes; nBuf++;
                _allHalfBuffers.Remove(buf); _rentable.Remove(buf.Buffer);
                buf.Dispose();
            }
        _halfBuckets.Clear();
        Interlocked.Exchange(ref _freeBucketedBytesCounter, 0);
        // DIAGNOSTIC: a reclaim FIRING mid-forward is the prime suspect for the WebGPU VAE-decode
        // "external Instance reference no longer exists" crash — the pre-reclaim flush is a sync
        // Synchronize() (flush, not drain), so a bucketed buffer whose last dispatch is still in-flight
        // could be disposed here. Record node + magnitude so a crashing run names exactly where it fired.
        ReclaimFireCount++; ReclaimFreedBytes += freed; if (Graph.GraphExecutor.InCaptureFlow) ReclaimsWhileCapturing++;
        if (TraceReclaim)
            Console.WriteLine($"[RECLAIM #{ReclaimFireCount}] fired at node {Graph.GraphExecutor.CurrentRunNodeIndex}: " +
                $"disposed {nBuf} bucketed buffers, {freed / 1048576.0:F1} MiB (flush-not-drain on browser backends)");
        return freed;
    }

    /// <summary>A name is about to be re-bound to <paramref name="incoming"/>. If the record it replaces is a
    /// DIFFERENT buffer, the replaced one is still live with nothing left pointing at it - see the
    /// <see cref="TracePoolOwnership"/> notes. Observation only.</summary>
    private void NoteRebind(string name, object incoming)
    {
        if (!TracePoolOwnership) return;
        if (_namedBuffers.TryGetValue(name, out var prev) && !ReferenceEquals(prev, incoming))
            PoolViolation($"REBIND-LIVE '{name}': record {Bid(prev)} -> {Bid(incoming)} while {Bid(prev)} is still live " +
                          $"(node {Graph.GraphExecutor.CurrentRunNodeIndex})");
    }

    /// <summary>Return a tensor's buffer to the pool for reuse by name.</summary>
    /// <remarks>
    /// 🔴 IDENTITY WINS OVER THE NAME RECORD when the two disagree. This method pools the buffer recorded
    /// under the tensor's NAME, and when a name is re-Rented before its previous tensor is Returned, that
    /// record no longer points at the buffer this tensor views - so the tensor's own buffer was pooled by
    /// nobody: not free, not live-named, never returnable again, and a permanent ILGPU accelerator child.
    ///
    /// MEASURED 2026-09-09, ZipVoice fm_decoder on CUDA. Every forward allocated 5 fresh buffers while BOTH
    /// the free count (~357-382) and the live count (24) stayed flat - buffers vanishing from the pool's own
    /// bookkeeping - and the ownership trace named them: 201 ALIEN-RETURN violations with
    /// <c>ownAlreadyFree=False</c>, e.g. "'v': pooling #44627d but this tensor views #16da15" (node 6146,
    /// the graph OUTPUT) and "'_mmi_azp': pooling #5fbe22 but this tensor views #536487".
    ///
    /// That leak is why <see cref="CudaGraphCapture"/> refuses to record this graph: it warms until the
    /// accelerator's child-object count stops growing, and a per-forward leak means it never does (+12 per
    /// pass, of which 5 are these).
    ///
    /// ⚠️ The old comment called ALIEN-RETURN "often benign". It is benign only when the tensor's own buffer
    /// is ALREADY FREE (a view or handoff carrying a name it never Rented) - which is why that case is still
    /// left alone here. When the own buffer is live and pool-owned, it is a leak.
    /// ⚠️ NOT YET FIXED. An identity-based reclaim was written here and MEASURABLY NEVER EXECUTED: it
    /// required the orphaned buffer to be in <c>_allBuffers</c>, and the new path's own trace line never
    /// appeared once across a 12-forward run while plain ALIEN-RETURN fired 201 times. So the orphaned
    /// buffers are NOT plain entries of that list - sub-views resolving to a parent buffer, or permanent
    /// allocations tracked elsewhere, are the candidates. Removed rather than left as dead code.
    /// 🔴 2026-09-28: the likelier reason it never matched is that every identity check here compared a view's
    /// <c>Buffer</c> (the RAW accelerator buffer) against the <c>MemoryBuffer1D</c> WRAPPER - two different
    /// objects for the same memory, so no comparison could ever succeed. That also made every Return report
    /// ALIEN-RETURN (SpawnScene <c>&amp;pooltrace=2</c>: 40,709 lines on a bit-exact run) and would have made
    /// <see cref="StrictReturnIdentity"/> skip every Return. The checks now compare <c>buffer.Buffer</c>.
    /// </remarks>
    public void Return(Tensor tensor)
    {
        lock (_sync) ReturnLocked(tensor);
    }

    private void ReturnLocked(Tensor tensor)
    {
        var name = tensor.Name;
        var own = BufferOf(tensor.Data);
        if (Graph.GraphExecutor.TraceRefsMatch is { } trm && name != null && name.Contains(trm, StringComparison.Ordinal))
            Console.WriteLine($"[REF] Return '{name}' node {Graph.GraphExecutor.CurrentRunNodeIndex}: own {Bid(own)} (live {(own != null && _live.ContainsKey(own))}, "
                + $"live name '{(own != null && _live.TryGetValue(own, out var tl) ? tl.Name : "-")}', rentable {(own != null && _rentable.Contains(own))}); "
                + $"name records {(_namedBuffers.TryGetValue(name, out var tnb) ? Bid(tnb.Buffer) : "none")}");
        // STALE RETURN: this tensor's own buffer is still live but its name has been re-Rented since (the GGUF decode
        // loop's 'logits', Whisper's per-step 'present.*'). Free exactly this buffer; the name's current one is live.
        if (own != null && _live.TryGetValue(own, out var mine) && mine.Name == null)
        {
            _live.Remove(own);
            ReturnLog?.Add((name ?? "(orphan)", mine.Buffer, Graph.GraphExecutor.CurrentRunNodeIndex));
            PushFree(mine.Buffer);
            if (Graph.GraphExecutor.SuppressDrains) CaptureReturnCount++;
            return;
        }
        if (name != null && _namedBuffers.TryGetValue(name, out var buffer))
        {
            // DOUBLE RETURN: this tensor's buffer is one of ours and already free, so the name's record is somebody
            // else's live tensor now. Pooling it would put a live buffer in the free bucket.
            if (own != null && !ReferenceEquals(own, buffer.Buffer) && _rentable.Contains(own) && !_live.ContainsKey(own))
            {
                if (TracePoolOwnership)
                    PoolViolation($"DOUBLE-RETURN '{name}': {Bid(own)} is already free; not pooling the live {Bid(buffer.Buffer)} " +
                                  $"(node {Graph.GraphExecutor.CurrentRunNodeIndex})");
                return;
            }
            if (StrictReturnIdentity)
            {
                if (own != null && !ReferenceEquals(own, buffer.Buffer))
                {
                    if (TracePoolOwnership)
                        PoolViolation($"STRICT-SKIP '{name}': record {Bid(buffer.Buffer)} != this tensor's {Bid(own)}, " +
                                      $"not pooling (node {Graph.GraphExecutor.CurrentRunNodeIndex})");
                    return;
                }
            }
            if (TracePoolOwnership)
            {
                var actual = BufferOf(tensor.Data);
                if (actual != null && !ReferenceEquals(actual, buffer.Buffer))
                    // ownAlreadyFree DISCRIMINATES the two ways the record can diverge from the tensor:
                    //   true  - this exact tensor was ALREADY Returned once; the name was then re-Rented, and
                    //           this second Return pools the new, live buffer. A double Return.
                    //   false - this tensor's buffer was never pooled under this name at all (an alias built
                    //           outside Rent - a zero-copy reshape/slice view carrying the same name).
                    // ⚠️ WORDING IS DELIBERATE. This reports ONLY what is observed: the buffer recorded under
                    // this name is not the one the returned tensor views. It does NOT establish that the
                    // pooled buffer is still in use, and an earlier version of this message claimed exactly
                    // that ("goes into the free bucket while STILL LIVE"). MEASURED 2026-09-01: it fires 21x
                    // on tiny_loop and 23x on tiny_scan, both of which match onnxruntime exactly - so on this
                    // evidence it is usually BENIGN (a view or handoff carrying a name it never Rented).
                    // Do not read a count of these as a count of corruptions. USE-AFTER-RETURN is the
                    // unambiguous one; this is a lead, not a verdict.
                    PoolViolation($"ALIEN-RETURN '{name}': pooling {Bid(buffer.Buffer)} but this tensor views {Bid(actual)} " +
                                  $"- the name's record is not this tensor's buffer (often benign; see notes) " +
                                  $"(node {Graph.GraphExecutor.CurrentRunNodeIndex}, ownAlreadyFree={IsBufferFree(actual)})");
            }
            _namedBuffers.Remove(name);
            _live.Remove(buffer.Buffer);
            ReturnLog?.Add((name, buffer, Graph.GraphExecutor.CurrentRunNodeIndex));
            PushFree(buffer);
            if (Graph.GraphExecutor.SuppressDrains) CaptureReturnCount++;
        }
    }

    /// <summary>
    /// Return <paramref name="tensor"/> only if the pool's record for its name IS this tensor's buffer; true if pooled.
    /// For an operator that drops a buffer the executor rented for it (replacing the output with another one): the
    /// identity check makes it safe even when the name has been re-bound since, where a plain <see cref="Return"/>
    /// would pool whatever buffer the name now records - possibly a live one.
    /// </summary>
    public bool ReturnIfOwned(Tensor tensor)
    {
        if (tensor.Name == null || !_namedBuffers.TryGetValue(tensor.Name, out var buffer)) return false;
        var own = BufferOf(tensor.Data);
        if (own == null || !ReferenceEquals(own, buffer.Buffer)) return false;
        Return(tensor);
        return true;
    }

    /// <summary>Transfer a live (rented) fp32 buffer's pool ownership from one name to another — the zero-copy
    /// Reshape ownership-handoff (the executor rebinds a single-consumer input's buffer to the reshape output
    /// instead of renting+copying). After this, <see cref="Return"/>(tensor named <paramref name="newName"/>)
    /// frees the buffer. No-op if <paramref name="oldName"/> isn't a live named buffer. Returns true if moved.
    /// <paramref name="tensor"/>: the tensor handed over. When another run has rented its name since (the parts of a prompt take turns), its own buffer moves, not the one the name records.</summary>
    public bool Rename(string oldName, string newName, Tensor? tensor = null)
    {
        if (oldName == newName) return true;
        lock (_sync)
        {
            MemoryBuffer1D<float, Stride1D.Dense>? buf;
            if (tensor != null && BufferOf(tensor.Data) is { } own && _live.TryGetValue(own, out var orphaned) && orphaned.Name == null) buf = orphaned.Buffer;
            else if (_namedBuffers.TryGetValue(oldName, out buf)) _namedBuffers.Remove(oldName);
            else return false;
            // Overwrites any prior newName entry (the reshape never pre-rents one); a live one it displaces is orphaned.
            if (_namedBuffers.TryGetValue(newName, out var displaced) && !ReferenceEquals(displaced, buf)
                && _live.TryGetValue(displaced.Buffer, out var orphan))
                orphan.Name = null;
            _namedBuffers[newName] = buf;
            if (_live.TryGetValue(buf.Buffer, out var moved)) moved.Name = newName;
            return true;
        }
    }

    /// <summary>Rent an fp16 (<see cref="ILGPU.Half"/>) ACTIVATION tensor — half the bytes of <see cref="Rent"/>.
    /// Reuses a pooled Half buffer of the right size bucket when free; else allocates (with the same
    /// under-pressure reclaim as the fp32 path). The mixed-precision-activation counterpart to Rent — the
    /// executor keeps heavy intermediates fp16 and converts at fp32 boundaries
    /// (Plans/fp16-bf16-mixed-precision-activations-2026-06-16.md).</summary>
    public HalfTensor RentHalf(int[] shape, string? name = null)
    {
        lock (_sync)
        {
            Interlocked.Exchange(ref _lastUsedTimestamp, System.Diagnostics.Stopwatch.GetTimestamp());
            return RentHalfCore(shape, name);
        }
    }

    private HalfTensor RentHalfCore(int[] shape, string? name)
    {
        int count = TensorHelpers.ElementCount(shape);
        int bucketSize = NextPowerOf2(count);

        if (_halfBuckets.TryGetValue(bucketSize, out var stack) && stack.Count > 0)
        {
            var buffer = stack.Pop();
            Interlocked.Add(ref _freeBucketedBytesCounter, -buffer.LengthInBytes);
            if (name != null) RecordHalf(name, buffer);
            UpdatePeaks();
            return new HalfTensor(buffer.View, shape, name);
        }

        var newBuffer = _accelerator.AllocateWithReclaim(
            () => _accelerator.Allocate1D<global::ILGPU.Half>(bucketSize),
            () => DisposeBucketedBuffers(),
            reclaimed => $"GPU out of memory renting fp16 '{name}' (+{bucketSize * 2L / 1048576}MB) after reclaiming " +
                         $"{reclaimed / 1048576}MB of pooled buffers; {_allHalfBuffers.Count} fp16 + {_allBuffers.Count} fp32 live. Exceeds VRAM.");
        _allHalfBuffers.Add(newBuffer);
        _rentable.Add(newBuffer.Buffer);
        if (name != null) RecordHalf(name, newBuffer);
        UpdatePeaks();
        return new HalfTensor(newBuffer.View, shape, name);
    }

    /// <summary>fp16 counterpart of <see cref="NoteRebind"/>. The half activation pool keys ownership on the
    /// name exactly as the fp32 pool does, so it carries the same defect and needs the same detector.</summary>
    private void NoteRebindHalf(string name, object incoming)
    {
        if (!TracePoolOwnership) return;
        if (_halfNamedBuffers.TryGetValue(name, out var prev) && !ReferenceEquals(prev, incoming))
            PoolViolation($"REBIND-LIVE (fp16) '{name}': record {Bid(prev)} -> {Bid(incoming)} while {Bid(prev)} is still live " +
                          $"(node {Graph.GraphExecutor.CurrentRunNodeIndex})");
    }

    /// <summary>Return an fp16 (Half) tensor's buffer to the pool for reuse by name.</summary>
    public void ReturnHalf(HalfTensor tensor)
    {
        lock (_sync)
        {
            var name = tensor.Name;
            var own = BufferOf(tensor.Data);
            MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>? free = null;
            // Same identity rules as Return: a stale tensor frees its own orphaned buffer, a double Return frees nothing.
            if (own != null && _liveHalf.TryGetValue(own, out var mine) && mine.Name == null)
            {
                _liveHalf.Remove(own);
                free = mine.Buffer;
            }
            else if (name != null && _halfNamedBuffers.TryGetValue(name, out var buffer))
            {
                if (own != null && !ReferenceEquals(own, buffer.Buffer) && _rentable.Contains(own) && !_liveHalf.ContainsKey(own))
                {
                    if (TracePoolOwnership)
                        PoolViolation($"DOUBLE-RETURN (fp16) '{name}': {Bid(own)} is already free; not pooling the live {Bid(buffer.Buffer)} " +
                                      $"(node {Graph.GraphExecutor.CurrentRunNodeIndex})");
                    return;
                }
                if (TracePoolOwnership && own != null && !ReferenceEquals(own, buffer.Buffer))
                    PoolViolation($"ALIEN-RETURN (fp16) '{name}': pooling {Bid(buffer.Buffer)} but this tensor views {Bid(own)} " +
                                  $"- the name's record is not this tensor's buffer (node {Graph.GraphExecutor.CurrentRunNodeIndex})");
                _halfNamedBuffers.Remove(name);
                _liveHalf.Remove(buffer.Buffer);
                free = buffer;
            }
            if (free == null) return;
            ReturnLog?.Add((name ?? "(orphan)", free, Graph.GraphExecutor.CurrentRunNodeIndex));
            int bucketSize = (int)free.Length;
            if (!_halfBuckets.TryGetValue(bucketSize, out var stack))
            {
                stack = new StableFreeList<MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>>();
                _halfBuckets[bucketSize] = stack;
            }
            if (PoisonFreedBuffers) { try { free.View.MemSet(PoisonRentByte); } catch { } }
            stack.Push(free);
            Interlocked.Add(ref _freeBucketedBytesCounter, free.LengthInBytes);
        }
    }

    /// <summary>Allocate a permanent tensor (not pooled). For weights.</summary>
    public Tensor AllocatePermanent(float[] data, int[] shape, string? name = null)
    {
        var buffer = _accelerator.Allocate1D(data);
        Track(buffer);
        return new Tensor(buffer.View, shape, name);
    }

    /// <summary>
    /// Allocate a permanent tensor from an ONNX tensor proto, uploading in chunks.
    /// Avoids allocating the full float[] for large tensors (GPT-2 = 154MB).
    /// Uses a reusable chunk buffer — peak CPU: chunk size (~1MB), not full tensor.
    /// </summary>
    public Tensor AllocatePermanentChunked(Onnx.OnnxTensorProto tensor, int[] shape, string? name = null)
    {
        int count = TensorHelpers.ElementCount(shape);

        // Reaching this method AT ALL during a streaming load means the tensor had no
        // RawDataStreamOffset, so it could not be streamed and its bytes must cross the managed heap.
        // Log every one when asked - naming them is the only way to find out WHY a model stays off the
        // zero-copy path, and the per-branch logging below misses whichever branch is not taken.
        // ── Causal mask: generate on the GPU instead of uploading it ──
        // A decoder's attention mask is a pure function of its shape. distilgpt2 ships one as
        // onnx::Slice_260 - a 1024x1024 BOOL mask carried as a Constant NODE ATTRIBUTE, not a graph
        // initializer, which is why the streaming parser records no raw_data offset for it: node
        // submessages are read whole. So it cannot stream, gets expanded BOOL->float32 (1 MiB of mask
        // becoming 4 MiB), and is host-copied. MEASURED 2026-08-30 over a full streaming load: it is the
        // ONLY non-scalar host copy distilgpt2 makes - every other tensor on this path in that model is a
        // 4-byte scalar - and it is what tripped BrowserBufferPolicy's host-copy guard on every browser
        // backend (as a 1,048,576-byte FIRST CHUNK, once the fallthrough branch below was chunked).
        //
        // ⚠️ Rank: the mask ships as [1,1,1024,1024], NOT [1024,1024], so the `shape.Length == 2` gate this
        // check used to carry never once fired on the tensor the code was written for - MEASURED
        // 2026-08-30: `GENERATED` logged ZERO times across a full distilgpt2 load. Leading singleton dims
        // are broadcast axes carrying no data, so they are collapsed away before the check.
        //
        // ⚠️ TryDetectTriangular verifies EVERY element before we substitute. A generated mask standing in
        // for data that is only MOSTLY triangular would silently change what the model computes, which is
        // far worse than the copy this avoids. Anything that does not match exactly falls through below.
        if (tensor.DataType == 9 && TryAsMaskExtent(shape, out int maskRows, out int maskCols))
        {
            var maskBytes = tensor.RawData;
            if (maskBytes == null && tensor.RawDataSource != null && tensor.RawDataLength >= count)
                maskBytes = tensor.RawDataSource.AsSpan(tensor.RawDataOffset, tensor.RawDataLength).ToArray();

            if (maskBytes != null && maskBytes.Length >= count &&
                SpawnDev.ILGPU.ML.Kernels.MaskKernels.TryDetectTriangular(maskBytes, maskRows, maskCols, out var triMode))
            {
                var maskBuf = _accelerator.Allocate1D<float>(count);
                Track(maskBuf);
                (_maskKernels ??= new SpawnDev.ILGPU.ML.Kernels.MaskKernels(_accelerator))
                    .FillTriangular(maskBuf.View, maskRows, maskCols, triMode);
                if (LogProtoResidentTensors)
                    Console.WriteLine($"[BufferPool] GENERATED '{name ?? tensor.Name}' {maskRows}x{maskCols} " +
                                      $"{triMode} mask on the GPU - skipped a {(long)count * 4:N0}-byte host copy");
                return new Tensor(maskBuf.View, shape, name);
            }
        }

        if (LogProtoResidentTensors)
            Console.WriteLine($"[BufferPool] NET-chunked '{name ?? tensor.Name}' dtype={tensor.DataType} " +
                              $"shape=[{string.Join(",", shape)}] count={count} ({(long)count * 4:N0} B) " +
                              $"rawData={(tensor.RawData != null ? tensor.RawData.Length.ToString() : "null")} " +
                              $"rawSrc={(tensor.RawDataSource != null ? "yes" : "no")} streamOff={tensor.RawDataStreamOffset}");

        // For small tensors, use the standard path (no chunking overhead)
        if (count <= 262144) // 1MB
        {
            try
            {
                return AllocatePermanent(tensor.ToFloatArray(), shape, name);
            }
            catch (InvalidOperationException ex) when (ex.Message.Contains("StrictHostCopyMaxBytes"))
            {
                // ⚠️ The other two host-copy paths already name the offending tensor; this one did not, and
                // it is the path a 64 KB-1 MB weight takes. The guard's own message is a byte count and
                // nothing else, so a violation here arrived as "147456 bytes exceeds 65536" with no way to
                // tell WHICH tensor, of what dtype, out of thousands. Identifying it by byte count is
                // guesswork; that is the whole reason the sibling paths wrap this.
                throw new InvalidOperationException(
                    $"Tensor '{name ?? tensor.Name}' (dtype={tensor.DataType}, {count} floats, " +
                    $"{(long)count * 4:N0} B, rawData={(tensor.RawData != null ? "yes" : "no")}, " +
                    $"rawSrc={(tensor.RawDataSource != null ? "yes" : "no")}) took the SMALL-tensor host-copy " +
                    "path. Under 1 MB it is materialised and copied whole rather than streamed JS-side, so a " +
                    "weight in that size band never reaches the zero-copy loader at all. " + ex.Message, ex);
            }
        }

        // Large tensor: its values first (the shape alone would take any amount of device memory), then an empty GPU buffer, filled in chunks
        bool plain = (tensor.RawData ?? tensor.RawDataSource) is { Length: > 0 } && tensor.DataType == 1;
        float[]? converted = plain ? null : tensor.ToFloatArray();
        long held = plain ? (tensor.RawData?.Length ?? tensor.RawDataLength) / 4 : converted!.Length;
        if (held < count) throw new InvalidDataException($"'{name ?? tensor.Name}': {held} values for ({string.Join(",", shape)})");
        var buffer = _accelerator.Allocate1D<float>(count);
        Track(buffer);

        // Use a fixed-size chunk buffer (reusable across calls)
        const int CHUNK = 262144; // 256K floats = 1MB
        var chunk = new float[Math.Min(CHUNK, count)];

        // Determine raw data source — either RawData copy or zero-copy reference
        byte[]? rawBytes = tensor.RawData;
        int rawOffset = 0;
        if (rawBytes == null && tensor.RawDataSource != null)
        {
            rawBytes = tensor.RawDataSource;
            rawOffset = tensor.RawDataOffset;
        }

        // Convert and upload chunk by chunk
        // For FLOAT raw data (most common large tensor type): direct BlockCopy
        // Uses Scale(1.0f) for GPU→GPU copy — CopyTo is not supported on WebGPU.
        if (rawBytes != null && rawBytes.Length > 0 && tensor.DataType == 1)
        {
            // Upload chunks directly via CopyFromCPU (queue.writeBuffer on WebGPU).
            // Do NOT use Scale kernel + temp buffer: on WebGPU, the temp buffer is
            // destroyed before the batched command encoder submits, causing use-after-free
            // (all weights read as zeros). CopyFromCPU is immediate — no temp buffer needed.
            int offset = 0;
            try
            {
                while (offset < count)
                {
                    int n = Math.Min(CHUNK, count - offset);
                    var chunkSlice = new float[n];
                    Buffer.BlockCopy(rawBytes, rawOffset + offset * 4, chunkSlice, 0, n * 4);
                    buffer.View.SubView(offset, n).CopyFromCPU(chunkSlice);
                    offset += n;
                }
            }
            catch (InvalidOperationException ex) when (ex.Message.Contains("StrictHostCopyMaxBytes"))
            {
                // Same reason as the proto-resident branch below: the raw guard message is a byte count and
                // nothing else, and identifying a tensor from a byte count is guesswork.
                throw new InvalidOperationException(
                    $"Tensor '{name ?? tensor.Name}' (dtype={tensor.DataType}, {count} floats, " +
                    $"{(long)count * 4:N0} B) took the NET-chunked host-copy path - it has raw_data but no " +
                    "stream offset, so the streaming loader could not seek to it. " + ex.Message, ex);
            }
        }
        else
        {
            // Other formats (no raw_data, or a non-FLOAT dtype): the values live in the proto's TYPED
            // fields, so there is no stream offset to seek to and they have to be converted. But the
            // upload was a SINGLE whole-tensor CopyFromCPU, which made this method a lie about its own
            // name for exactly the tensors that most need chunking. MEASURED 2026-08-29: loading
            // distilgpt2 through CreateFromOnnxStreamAsync tripped the browser host-copy guard here with
            // ONE 4,194,304-byte copy (1,048,576 floats) — and on the byte[] path the same full
            // materialisation is part of what OOM'd the sweep.
            //
            // Chunked the same way as the raw-float branch above: peak CPU is now one chunk instead of
            // the whole tensor. ⚠️ This does NOT make the browser guard pass, and should not be read as
            // fixing that — a genuinely proto-resident tensor is already in the managed heap by the time
            // it gets here, so no chunk size makes it a JS-side transfer. Making THAT true means teaching
            // the ONNX parser to stream typed-field tensors, which is a separate change.
            var data = converted!;
            // PMT captures NO test console output (measured 2026-08-29), so a Console.WriteLine here is
            // invisible in a run. The EXCEPTION is the only channel that survives, which is why the
            // host-copy failure below is re-thrown naming the tensor: the raw guard message gives a byte
            // count and nothing else, and identifying the tensor from a byte count is guesswork.
            if (LogProtoResidentTensors)
                Console.WriteLine($"[BufferPool] '{name ?? tensor.Name}' dtype={tensor.DataType} " +
                                  $"count={data.Length} ({(long)data.Length * 4:N0} B) took the proto-resident " +
                                  "path (no raw_data) — cannot stream, host copy required");
            int off = 0;
            try
            {
                while (off < data.Length)
                {
                    int n = Math.Min(CHUNK, data.Length - off);
                    var slice = new float[n];
                    Array.Copy(data, off, slice, 0, n);
                    buffer.View.SubView(off, n).CopyFromCPU(slice);
                    off += n;
                }
            }
            catch (InvalidOperationException ex) when (ex.Message.Contains("StrictHostCopyMaxBytes"))
            {
                // The browser host-copy guard fired. Its message names a byte count and nothing else, so
                // say WHICH tensor forced the host copy and why - that is the actionable part.
                throw new InvalidOperationException(
                    $"Tensor '{name ?? tensor.Name}' (dtype={tensor.DataType}, {data.Length} floats, " +
                    $"{(long)data.Length * 4:N0} B) is PROTO-RESIDENT - it has no raw_data for the streaming " +
                    "loader to seek to, so its values must be converted and host-copied, which no chunk size " +
                    "can turn into a JS-side transfer. " + ex.Message, ex);
            }
        }

        return new Tensor(buffer.View, shape, name);
    }

    /// <summary>
    /// View <paramref name="shape"/> as a 2-D mask extent, collapsing LEADING singleton (broadcast) axes:
    /// <c>[1,1,1024,1024]</c>, <c>[1,1024,1024]</c> and <c>[1024,1024]</c> all yield 1024x1024.
    /// </summary>
    /// <remarks>
    /// Only leading 1s are dropped, and only the trailing TWO axes are taken as the extent - the mask
    /// kernel writes row-major over rows*cols, so a real (non-1) axis in front of those two would mean the
    /// buffer holds SEVERAL planes and one triangular fill would be wrong for every plane but the first.
    /// Rows and columns must both exceed 1: a 1xN or Nx1 "triangle" is degenerate and matches trivially.
    /// </remarks>
    /// <param name="shape">Tensor shape.</param>
    /// <param name="rows">Mask row count when this returns true.</param>
    /// <param name="cols">Mask column count when this returns true.</param>
    /// <returns>True when the shape describes a single 2-D mask plane.</returns>
    internal static bool TryAsMaskExtent(int[] shape, out int rows, out int cols)
    {
        rows = cols = 0;
        if (shape == null || shape.Length < 2) return false;
        for (int i = 0; i < shape.Length - 2; i++)
            if (shape[i] != 1) return false;                     // a real leading axis = multiple planes
        rows = shape[shape.Length - 2];
        cols = shape[shape.Length - 1];
        return rows > 1 && cols > 1;
    }

    /// <summary>The file has the bytes of all values: device memory is taken by the shape, and a shape can claim any number.</summary>
    internal static void RequireBytes(string? name, int count, long byteLength, int dataType, Stream stream, long at)
    {
        int each = dataType switch { 1 or 6 => 4, 7 => 8, 10 or 16 => 2, 2 or 3 or 9 or 17 or 18 or 19 or 20 => 1, _ => count == 0 ? 0 : throw new NotSupportedException($"'{name}': values of type {dataType} cannot be streamed") };
        long length = long.MaxValue; try { length = stream.Length; } catch (NotSupportedException) { }
        if (byteLength < (long)count * each || at < 0 || byteLength > length - at) throw new InvalidDataException($"'{name}': {byteLength:N0} bytes from {at:N0} on for {count:N0} values, and the file ends at {length:N0}");
    }

    /// <summary>As with a length of 64 bits; programs built against 5.8.84 and earlier call this one.</summary>
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public Task<Tensor> AllocatePermanentFromStreamAsync(Stream stream, long byteOffset, int byteLength, int dataType, int[] shape, string? name = null, CancellationToken ct = default) =>
        AllocatePermanentFromStreamAsync(stream, byteOffset, (long)byteLength, dataType, shape, name, ct);

    /// <summary>
    /// Allocate a permanent GPU tensor whose weight data lives at <paramref name="byteOffset"/> in a
    /// SEEKABLE <paramref name="stream"/> (the streaming-load path). Seeks once, then reads the raw_data in
    /// 1 MB chunks straight to the GPU via <c>CopyFromCPU</c> (queue.writeBuffer on WebGPU) — peak CPU is one
    /// chunk, never the whole tensor, and the bytes are never held as a managed array. Supports FLOAT32
    /// (dtype 1) and FLOAT16 (dtype 10) raw_data, converting FP16 → FP32 per chunk.
    /// </summary>
    public async Task<Tensor> AllocatePermanentFromStreamAsync(
        Stream stream, long byteOffset, long byteLength, int dataType, int[] shape,
        string? name = null, CancellationToken ct = default)
    {
        int count = TensorHelpers.ElementCount(shape); RequireBytes(name, count, byteLength, dataType, stream, byteOffset);
        var buffer = _accelerator.Allocate1D<float>(count);
        Track(buffer);
        if (count == 0) return new Tensor(buffer.View, shape, name);

        // Every float format ILGPU has a type for streams the same way: raw bytes -> a GPU buffer of that
        // type -> ONE generic GPU upcast. Restricting this to FLOAT32+FLOAT16 meant a bf16 model had EVERY
        // weight materialised and host-copied - the entire zero-copy path bypassed on the format modern
        // exports increasingly use - while ILGPU already carried Half/BFloat16/Float8E4M3/Float8E5M2 and a
        // generic PrecisionConvert.ConvertToSingle<T> added for exactly this.
        // ⚠️ The FNUZ FP8 variants (18 = E4M3FNUZ, 20 = E5M2FNUZ) are deliberately NOT mapped onto the plain
        // types: they differ in NaN/zero encoding, so accepting them would silently mis-decode weights. Integer
        // and DOUBLE dtypes need a cast kernel rather than PrecisionConvert and are a separate change.
        // INT8 (3) and UINT8 (2) join the float formats here. They are QUANTISED WEIGHTS, not the small
        // shape/index constants the integer exclusion was written for, and on an int8 export they are most
        // of the model: ZipVoice's browser load died on one 147 KB int8 matrix taking the managed path
        // ("147456 bytes exceeds StrictHostCopyMaxBytes=65536"), which is precisely the bulk data that rule
        // exists to keep off the single-threaded WASM heap.
        //
        // They upcast exactly like the float formats because PrecisionConvert.ConvertToSingle<T> is
        // float.CreateTruncating over INumber<T> - sbyte and byte satisfy it, and inside a kernel it lowers
        // to a native convert. The resulting float values are identical to what ToFloatArray produced on
        // the managed path, so MatMulInteger sees the same numbers it always did.
        // ⚠️ INT8 (3) only - UINT8 (2) is NOT claimed. Streaming a uint8 weight returned 255 as -1 (caught
        // by DType_AllClaimedStreamingDtypes_LoadExactly the moment it was claimed): the convert lowers as
        // signed, so the top half of the range wraps negative. A quantised weight off by 256 is noise, not
        // a rounding difference. uint8 keeps materialising, exactly as before, until that lowering is fixed
        // in ILGPU - claiming a dtype this path decodes wrongly is worse than not claiming it.
        int srcElemBytes = dataType switch { 1 => 4, 10 => 2, 16 => 2, 17 => 1, 19 => 1, 18 => 1, 20 => 1,
                                             3 => 1, 2 => 1, 6 => 4, 7 => 8, 9 => 1, _ => 0 };
        if (srcElemBytes == 0)
            throw new NotSupportedException(
                $"Streaming load supports FLOAT32 (1), FLOAT16 (10), BFLOAT16 (16), FLOAT8E4M3 (17), " +
                $"FLOAT8E5M2 (19), FLOAT8E4M3FNUZ (18), FLOAT8E5M2FNUZ (20), INT8 (3), UINT8 (2), INT32 (6), INT64 (7) and BOOL (9) raw_data; " +
                $"got dtype " +
                $"{dataType} for '{name}'. " +
                "Load this model via CreateFromOnnx(byte[]).");

        stream.Seek(byteOffset, SeekOrigin.Begin);

        // RAW FLOAT32: a fp32 weight's raw little-endian bytes ARE the GPU float buffer's bytes (no conversion),
        // so delegate to ILGPU's CopyFromStreamAsync. It streams the bytes in 16 MiB chunks and, on a browser
        // IJSReadStream source + browser buffer, goes JS->GPU via CopyFromJS without the bytes ever entering the
        // .NET/WASM managed heap (the whole point in the browser); on desktop it awaits ReadExactlyAsync ->
        // CopyFromCPU (genuinely async, never blocking). FP16 source (dtype 10) needs a per-element upcast, so
        // it stays on the byte[] path below. DisableJsZeroCopyWeights forces the managed loop (A/B diagnostic).
        if (dataType == 1 && byteLength == (long)count * 4 && !DisableJsZeroCopyWeights)
        {
            await buffer.View.CopyFromStreamAsync(stream, cancellationToken: ct).ConfigureAwait(false);
            if (stream is SpawnDev.SpawnJS.Toolbox.IJSReadStream && buffer.Buffer is SpawnDev.ILGPU.IBrowserMemoryBuffer)
                ZeroCopyWeightBytes += byteLength; // count only the true JS->GPU zero-copy path
            return new Tensor(buffer.View, shape, name);
        }

        // RAW FLOAT16 -> FP32: stream the fp16 bytes to a TEMP GPU Half buffer (zero-copy JS->GPU on a
        // browser IJSReadStream, identical to AllocateHalfWeightFromStreamAsync's fast path) then upcast
        // Half->float ON THE GPU via the existing PrecisionConvertKernels. The weight bytes never enter the
        // .NET/WASM managed heap and there is no per-element CPU BitConverter loop - this replaces the slow
        // ReadExact + CopyFromCPU loop below for the common SD-Turbo (fp16) weight case, which was pulling
        // every weight through .NET (Captain 2026-07-05). Works on all backends (browser gets true zero-copy;
        // desktop streams managed into the Half buffer, still a GPU convert not a CPU one).
        // FNUZ (18/20) has no ILGPU type - managed decode. int8/uint8 map straight onto sbyte/byte.
        bool hasNativeType = dataType is 10 or 16 or 17 or 19 or 3 or 2 or 6 or 7 or 9;
        if (hasNativeType && byteLength == (long)count * srcElemBytes && !DisableJsZeroCopyWeights)
        {
            // Every low-p float dtype takes the SAME shape: stream the raw bytes into a native temp of the
            // matching ILGPU type (no conversion - the layouts are identical), then ONE generic GPU upcast.
            // ⚠️ Adding a dtype to the srcElemBytes switch WITHOUT a branch here silently routed it to the
            // managed fallback below, which decoded anything-not-FLOAT32 as fp16 - bf16 0x3FC0 came back as
            // 1.9375 instead of 1.5, and FP8's single bytes were read two at a time. Caught by
            // DType_AllClaimedStreamingDtypes_LoadExactly on all six backends.
            switch (dataType)
            {
                case 10: await StreamLowPUpcastAsync<global::ILGPU.Half>(stream, buffer, count, ct).ConfigureAwait(false); break;
                case 16: await StreamLowPUpcastAsync<global::ILGPU.BFloat16>(stream, buffer, count, ct).ConfigureAwait(false); break;
                case 17: await StreamLowPUpcastAsync<global::ILGPU.Float8E4M3>(stream, buffer, count, ct).ConfigureAwait(false); break;
                case 19: await StreamLowPUpcastAsync<global::ILGPU.Float8E5M2>(stream, buffer, count, ct).ConfigureAwait(false); break;
                // ⚠️ SIGNEDNESS IS THE WHOLE POINT of keeping these separate: reading an INT8 -1 (0xFF) as
                // a byte gives 255, and a quantised weight off by 256 is not subtly wrong, it is noise.
                case 3: await StreamLowPUpcastAsync<sbyte>(stream, buffer, count, ct).ConfigureAwait(false); break;
                // UINT8 since SpawnDev.ILGPU 5.4.62: PrecisionConvert keeps an unsigned T's sign (5.4.61) and WebGPU loads a byte view zero-extended (5.4.62);
                // before, 255 came back as -1 (and 4294967295 on WebGPU with 5.4.61)
                case 2: await StreamLowPUpcastAsync<byte>(stream, buffer, count, ct).ConfigureAwait(false); break;
                // INT32 / INT64 / BOOL (audit V3, 2026-11-30): large integer and mask initializers (a GPT-2 style 1024 x 1024 BOOL mask is 1 MB) went through
                // RawData on the managed heap. Same float values as the host decoder: (float)int, (float)long, bool = non-zero -> 1.
                case 6: await StreamLowPUpcastAsync<int>(stream, buffer, count, ct).ConfigureAwait(false); break;
                case 7: await StreamLowPUpcastAsync<long>(stream, buffer, count, ct).ConfigureAwait(false); break;
                case 9: await StreamBoolAsync(stream, buffer, count, ct).ConfigureAwait(false); break;
                default: throw new NotSupportedException($"no streaming branch for dtype {dataType} ('{name}')");
            }
            // The convert dispatch READS halfTmp, so halfTmp must survive until the convert runs. A per-weight
            // `await SynchronizeAsync()` here is CATASTROPHIC on WebGPU — each is a full async GPU round-trip
            // (~76ms × 686 unet weights = 52s; measured 2026-07-05). Instead DEFER: every fp16 weight gets its
            // OWN temp (no reuse hazard), held in a pending list, and freed as a BATCH after ONE drain once the
            // list crosses the cap (or at end-of-load via FlushPendingFp16ConvertsAsync). ~13 drains, not 686.
            if (stream is SpawnDev.SpawnJS.Toolbox.IJSReadStream && buffer.Buffer is SpawnDev.ILGPU.IBrowserMemoryBuffer)
                ZeroCopyWeightBytes += byteLength; // count only the true JS->GPU zero-copy path
            if (_pendingFp16Bytes >= Fp16TempFlushCap)
                await FlushPendingFp16ConvertsAsync().ConfigureAwait(false);
            return new Tensor(buffer.View, shape, name);
        }

        const int CHUNK = 262144; // 256K floats = 1 MB float buffer
        var byteBuf = new byte[CHUNK * srcElemBytes];
        var floatChunk = new float[CHUNK];
        int uploaded = 0;
        while (uploaded < count)
        {
            int n = Math.Min(CHUNK, count - uploaded);
            int wantBytes = n * srcElemBytes;
            await ReadExactAsync(stream, byteBuf, wantBytes, ct).ConfigureAwait(false);

            if (dataType == 1) // FLOAT32 — direct little-endian copy
                Buffer.BlockCopy(byteBuf, 0, floatChunk, 0, wantBytes);
            else if (dataType == 10) // FLOAT16 -> FLOAT32
                for (int i = 0; i < n; i++)
                    floatChunk[i] = (float)BitConverter.ToHalf(byteBuf, i * 2);
            else if (dataType == 16) // BFLOAT16 -> FLOAT32: the bytes ARE the top half of the fp32 word
                for (int i = 0; i < n; i++)
                    floatChunk[i] = BitConverter.Int32BitsToSingle(
                        (int)((uint)(ushort)(byteBuf[i * 2] | (byteBuf[i * 2 + 1] << 8)) << 16));
            else if (dataType == 17) // FLOAT8E4M3
                for (int i = 0; i < n; i++)
                    floatChunk[i] = (float)global::ILGPU.Float8E4M3.FromRawBits(byteBuf[i]);
            else if (dataType == 19) // FLOAT8E5M2
                for (int i = 0; i < n; i++)
                    floatChunk[i] = (float)global::ILGPU.Float8E5M2.FromRawBits(byteBuf[i]);
            else if (dataType == 18) // FLOAT8E4M3FNUZ - bias 8, NOT the OCP E4M3 ILGPU carries
                for (int i = 0; i < n; i++)
                    floatChunk[i] = SpawnDev.ILGPU.ML.Onnx.Fp8Fnuz.E4M3FnuzToFloat(byteBuf[i]);
            else if (dataType == 20) // FLOAT8E5M2FNUZ - bias 16, NOT the OCP E5M2 ILGPU carries
                for (int i = 0; i < n; i++)
                    floatChunk[i] = SpawnDev.ILGPU.ML.Onnx.Fp8Fnuz.E5M2FnuzToFloat(byteBuf[i]);
            else if (dataType == 3) for (int i = 0; i < n; i++) floatChunk[i] = (sbyte)byteBuf[i];          // INT8 (the managed fallback had no decode for it)
            else if (dataType == 2) for (int i = 0; i < n; i++) floatChunk[i] = byteBuf[i];                 // UINT8
            else if (dataType == 6) for (int i = 0; i < n; i++) floatChunk[i] = BitConverter.ToInt32(byteBuf, i * 4);   // INT32
            else if (dataType == 7) for (int i = 0; i < n; i++) floatChunk[i] = BitConverter.ToInt64(byteBuf, i * 8);   // INT64
            else if (dataType == 9) for (int i = 0; i < n; i++) floatChunk[i] = byteBuf[i] != 0 ? 1f : 0f;               // BOOL
            else
                throw new NotSupportedException($"managed fallback has no decode for dtype {dataType} ('{name}')");

            // Upload exactly n floats. CopyFromCPU is immediate (no temp buffer / command-encoder hazard).
            buffer.View.SubView(uploaded, n).CopyFromCPU(n == floatChunk.Length ? floatChunk : floatChunk[..n]);
            uploaded += n;
        }
        return new Tensor(buffer.View, shape, name);
    }

    /// <summary>
    /// Stream a native low-precision weight into a temp GPU buffer of <typeparamref name="T"/> and upcast it
    /// to the fp32 <paramref name="dst"/> on the GPU. The bytes never enter the managed heap.
    /// </summary>
    /// <remarks>
    /// The temp is DEFERRED, not drained per weight: the convert dispatch reads it, and a per-weight
    /// <c>SynchronizeAsync</c> costs ~76ms each on WebGPU (~52s over a UNet). Each weight gets its OWN temp
    /// so there is no reuse hazard, and the batch is freed after ONE drain once the pending bytes cross the
    /// cap - see <see cref="FlushPendingFp16ConvertsAsync"/>, which callers must invoke at end-of-load.
    /// </remarks>
    private async Task StreamBoolAsync(Stream stream, MemoryBuffer1D<float, Stride1D.Dense> dst, int count, CancellationToken ct)
    {
        var tmp = PendingTemp<byte>(count);
        await tmp.View.CopyFromStreamAsync(stream, cancellationToken: ct).ConfigureAwait(false);
        (_fp16Convert ??= new SpawnDev.ILGPU.ML.Kernels.PrecisionConvertKernels(_accelerator)).BoolToFloat(tmp.View, dst.View, count);
    }

    // a weight's bytes on the device until they are converted. In the list BEFORE the stream fills it: a read that ends early (a stop, a lost connection) left the buffer to the garbage collector
    private MemoryBuffer1D<T, Stride1D.Dense> PendingTemp<T>(int count) where T : unmanaged
    {
        var tmp = _accelerator.Allocate1D<T>(count);
        _pendingFp16Temps.Add(tmp);
        _pendingFp16Bytes += (long)count * System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        return tmp;
    }

    private async Task StreamLowPUpcastAsync<T>(
        Stream stream, MemoryBuffer1D<float, Stride1D.Dense> dst, int count, CancellationToken ct)
        where T : unmanaged, System.Numerics.INumber<T>
    {
        var tmp = PendingTemp<T>(count);
        await tmp.View.CopyFromStreamAsync(stream, cancellationToken: ct).ConfigureAwait(false);
        (_fp16Convert ??= new SpawnDev.ILGPU.ML.Kernels.PrecisionConvertKernels(_accelerator))
            .LowPToFloat<T>(tmp.View, dst.View, count);
    }

    /// <summary>Drain once, then free the batch of deferred fp16-upcast temp buffers (see the fp16 branch of
    /// <see cref="AllocatePermanentFromStreamAsync"/>). The single drain guarantees every pending Half→float
    /// convert has read its temp before we free it — replacing a per-weight drain that costs ~52s on WebGPU.
    /// The CALLER (weight-load loop) must invoke this at end-of-load so the last sub-cap batch is flushed.</summary>
    public async Task FlushPendingFp16ConvertsAsync()
    {
        if (_pendingFp16Temps.Count == 0) return;
        await _accelerator.SynchronizeAsync().ConfigureAwait(false); // ONE drain: all pending converts complete
        foreach (var t in _pendingFp16Temps) { try { t.Dispose(); } catch { /* may already be gone */ } }
        _pendingFp16Temps.Clear();
        _pendingFp16Bytes = 0;
    }

    /// <summary>As with a length of 64 bits; programs built against 5.8.84 and earlier call this one.</summary>
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public Task<Tensor> AllocateLowPWeightFromStreamAsync<T>(Stream stream, long byteOffset, int byteLength, int dataType, int[] shape, string? name = null, CancellationToken ct = default) where T : unmanaged, System.Numerics.INumber<T> =>
        AllocateLowPWeightFromStreamAsync<T>(stream, byteOffset, (long)byteLength, dataType, shape, name, ct);

    /// <summary>
    /// Stream a weight into GPU memory in its NATIVE low-precision type - no conversion, no expansion.
    /// </summary>
    /// <remarks>
    /// The generic form of <see cref="AllocateHalfWeightFromStreamAsync"/>, and the piece that was missing
    /// between two already-generic ends: <c>MatMulKernel.MatMulLowPWeight&lt;T&gt;</c> has been able to consume
    /// native Half/BFloat16/Float8E* weights since PrecisionConvert shipped, and ILGPU has carried those types
    /// since they were added for this ML code - but the LOADER was hard-coded to Half, so a bf16 or FP8 weight
    /// could only reach the GPU by being upcast to fp32 first. That wastes 2x the memory for bf16 and 4x for
    /// FP8, which defeats the reason those formats exist.
    /// <para>
    /// This is a pure byte passthrough: the ONNX raw_data layout for a dtype IS the layout of the matching
    /// ILGPU type (BFLOAT16 == BFloat16, FLOAT16 == Half - IEEE binary16, FLOAT8E4M3 / FLOAT8E5M2 == one byte
    /// each), so <c>CopyFromStreamAsync</c> moves them unchanged and, on a browser IJSReadStream + browser
    /// buffer, straight from JS to the GPU without entering the managed heap.
    /// </para>
    /// <para>
    /// ⚠️ It deliberately REFUSES a mismatched dtype rather than converting: a silent fp32-&gt;bf16 downcast
    /// here would be exactly the in-RAM conversion this method exists to avoid. Callers that genuinely need a
    /// different storage type should say so explicitly via the fp32 or Half loaders.
    /// </para>
    /// </remarks>
    /// <typeparam name="T">Native element type; must match <paramref name="dataType"/>'s layout.</typeparam>
    /// <param name="stream">Seekable source (an IJSReadStream in the browser).</param>
    /// <param name="byteOffset">Offset of the weight's raw_data in the stream.</param>
    /// <param name="byteLength">Raw byte length of the weight.</param>
    /// <param name="dataType">ONNX TensorProto dtype of the source.</param>
    /// <param name="shape">Weight shape.</param>
    /// <param name="name">Optional weight name.</param>
    /// <param name="ct">Cancellation.</param>
    /// <returns>A low-p-backed <see cref="Tensor"/>: DType set, native view readable via <c>AsView&lt;T&gt;()</c>,
    /// no float buffer allocated. Stays Tensor-typed so the executor map and op dispatch need no change.</returns>
    public async Task<Tensor> AllocateLowPWeightFromStreamAsync<T>(
        Stream stream, long byteOffset, long byteLength, int dataType, int[] shape,
        string? name = null, CancellationToken ct = default)
        where T : unmanaged, System.Numerics.INumber<T>
    {
        int count = TensorHelpers.ElementCount(shape);

        // The dtype must MATCH the requested storage type - see the refusal note above.
        int expectBytes = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        bool layoutMatches = dataType switch
        {
            10 => typeof(T) == typeof(global::ILGPU.Half),
            16 => typeof(T) == typeof(global::ILGPU.BFloat16),
            17 => typeof(T) == typeof(global::ILGPU.Float8E4M3),
            19 => typeof(T) == typeof(global::ILGPU.Float8E5M2),
            // Quantized integer weights store natively too - a quarter of the fp32 bytes - and are widened
            // at USE by DequantizeLinear, not on load. Same rule as the float formats: no expansion in RAM.
            3 => typeof(T) == typeof(sbyte),
            2 => typeof(T) == typeof(byte),
            _ => false,
        };
        if (!layoutMatches)
            throw new NotSupportedException(
                $"Native low-precision load needs the ONNX dtype and the storage type to have the SAME layout; " +
                $"got dtype {dataType} into {typeof(T).Name} for '{name}'. Supported: FLOAT16 (10)->Half, " +
                "BFLOAT16 (16)->BFloat16, FLOAT8E4M3 (17)->Float8E4M3, FLOAT8E5M2 (19)->Float8E5M2, "
                + "INT8 (3)->sbyte, UINT8 (2)->byte. " +
                "Converting here would be an in-RAM cast, which is what this path exists to avoid - use " +
                "AllocatePermanentFromStreamAsync (fp32) if a converted weight is genuinely wanted.");
        if (byteLength != (long)count * expectBytes)
            throw new InvalidDataException(
                $"Weight '{name}' raw byteLength {byteLength} != {count} elements x {expectBytes} bytes.");
        RequireBytes(name, count, byteLength, dataType, stream, byteOffset);
        var buffer = _accelerator.Allocate1D<T>(count);
        _allLowPBuffers.Add(buffer);
        if (count == 0) return Tensor.FromLowP<T>(buffer.View, (TensorDataType)dataType, shape, name);

        stream.Seek(byteOffset, SeekOrigin.Begin);
        await buffer.View.CopyFromStreamAsync(stream, cancellationToken: ct).ConfigureAwait(false);
        if (stream is SpawnDev.SpawnJS.Toolbox.IJSReadStream && buffer.Buffer is SpawnDev.ILGPU.IBrowserMemoryBuffer)
            ZeroCopyWeightBytes += byteLength; // count only the true JS->GPU zero-copy path
        return Tensor.FromLowP<T>(buffer.View, (TensorDataType)dataType, shape, name);
    }

    /// <summary>As with a length of 64 bits; programs built against 5.8.84 and earlier call this one.</summary>
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public Task<HalfTensor> AllocateHalfWeightFromStreamAsync(Stream stream, long byteOffset, int byteLength, int dataType, int[] shape, string? name = null, CancellationToken ct = default) =>
        AllocateHalfWeightFromStreamAsync(stream, byteOffset, (long)byteLength, dataType, shape, name, ct);

    /// <summary>
    /// Like <see cref="AllocatePermanentFromStreamAsync"/> but stores the weight as fp16
    /// (<see cref="ILGPU.Half"/>) — HALF the GPU bytes of the fp32 path. FLOAT16 (dtype 10) source is the
    /// common case (e.g. SD-Turbo); FLOAT32 (dtype 1) is downcast to fp16. Weight-consuming kernels read
    /// the result via their half-weight overload (e.g. <c>MatMulKernel.MatMulHalfWeight</c>), upconverting
    /// to float and accumulating fp32 (ORT-style mixed precision; no accuracy loss). Peak CPU is one chunk,
    /// never the whole tensor. The f16 spike (2026-06-05) confirmed ILGPU.Half storage works on all 6 backends.
    /// </summary>
    public async Task<HalfTensor> AllocateHalfWeightFromStreamAsync(
        Stream stream, long byteOffset, long byteLength, int dataType, int[] shape,
        string? name = null, CancellationToken ct = default)
    {
        int count = TensorHelpers.ElementCount(shape); RequireBytes(name, count, byteLength, dataType, stream, byteOffset);
        var buffer = _accelerator.Allocate1D<global::ILGPU.Half>(count);
        TrackHalf(buffer);
        if (count == 0) return new HalfTensor(buffer.View, shape, name);

        int srcElemBytes = dataType switch { 1 => 4, 10 => 2, _ => 0 };
        if (srcElemBytes == 0)
            throw new NotSupportedException(
                $"f16 weight load supports FLOAT32 (1) and FLOAT16 (10) raw_data; got dtype {dataType} for '{name}'.");

        stream.Seek(byteOffset, SeekOrigin.Begin);

        // RAW FLOAT16: ILGPU.Half is IEEE binary16, same 2-byte layout as the source (no conversion), so
        // delegate to CopyFromStreamAsync. It streams in 16 MiB chunks and, on a browser IJSReadStream + browser
        // buffer, goes JS->GPU via CopyFromJS with no managed-heap copy; the WebGPU 4-byte WriteBuffer rule (an
        // odd-count Half tensor = byteLength not a multiple of 4) is handled by its managed padded fallback, so
        // no element-count guard is needed here. FLOAT32 source (dtype 1) streams to an fp32 temp and is downcast on
        // the GPU (next branch). DisableJsZeroCopyWeights forces the managed loop (A/B diagnostic).
        if (dataType == 10 && byteLength == (long)count * 2 && !DisableJsZeroCopyWeights)
        {
            await buffer.View.CopyFromStreamAsync(stream, cancellationToken: ct).ConfigureAwait(false);
            if (stream is SpawnDev.SpawnJS.Toolbox.IJSReadStream && buffer.Buffer is SpawnDev.ILGPU.IBrowserMemoryBuffer)
                ZeroCopyWeightBytes += byteLength; // count only the true JS->GPU zero-copy path
            return new HalfTensor(buffer.View, shape, name);
        }

        // RAW FLOAT32 stored as fp16 (WeightStorage.Half): the mirror of StreamLowPUpcastAsync. Stream the fp32 bytes
        // into a TEMP fp32 GPU buffer (JS->GPU on a browser IJSReadStream - the bytes never enter the managed heap) and
        // downcast ON THE GPU. The byte[] loop below pushed every weight through .NET, and on a browser load the
        // StrictHostCopyMaxBytes guard rightly refused its 1 MB CopyFromCPU chunks, so Half storage could not load at
        // all in a browser. The temp is deferred like the upcast temps: freed after ONE drain (FlushPendingFp16ConvertsAsync).
        if (dataType == 1 && byteLength == (long)count * 4 && !DisableJsZeroCopyWeights)
        {
            var tmp = PendingTemp<float>(count);
            await tmp.View.CopyFromStreamAsync(stream, cancellationToken: ct).ConfigureAwait(false);
            (_fp16Convert ??= new SpawnDev.ILGPU.ML.Kernels.PrecisionConvertKernels(_accelerator))
                .FloatToHalf(tmp.View, buffer.View, count);
            if (stream is SpawnDev.SpawnJS.Toolbox.IJSReadStream && tmp.Buffer is SpawnDev.ILGPU.IBrowserMemoryBuffer)
                ZeroCopyWeightBytes += byteLength; // count only the true JS->GPU zero-copy path
            if (_pendingFp16Bytes >= Fp16TempFlushCap)
                await FlushPendingFp16ConvertsAsync().ConfigureAwait(false);
            return new HalfTensor(buffer.View, shape, name);
        }

        const int CHUNK = 262144; // 256K elements
        var byteBuf = new byte[CHUNK * srcElemBytes];
        var halfChunk = new global::ILGPU.Half[CHUNK];
        int uploaded = 0;
        while (uploaded < count)
        {
            int n = Math.Min(CHUNK, count - uploaded);
            int wantBytes = n * srcElemBytes;
            await ReadExactAsync(stream, byteBuf, wantBytes, ct).ConfigureAwait(false);

            if (dataType == 10) // FLOAT16 source — round-trip through float (lossless: both are IEEE fp16)
                for (int i = 0; i < n; i++)
                    halfChunk[i] = (global::ILGPU.Half)(float)BitConverter.ToHalf(byteBuf, i * 2);
            else // FLOAT32 source — downcast to fp16
                for (int i = 0; i < n; i++)
                    halfChunk[i] = (global::ILGPU.Half)BitConverter.ToSingle(byteBuf, i * 4);

            buffer.View.SubView(uploaded, n).CopyFromCPU(n == halfChunk.Length ? halfChunk : halfChunk[..n]);
            uploaded += n;
        }
        return new HalfTensor(buffer.View, shape, name);
    }

    /// <summary>
    /// Stream a QUANTIZED tensor's RAW BYTES (Q4_K/Q6_K/Q8_0/...) from <paramref name="byteOffset"/> in a
    /// seekable <paramref name="stream"/> straight to a GPU byte buffer — the quantized sibling of
    /// <see cref="AllocatePermanentFromStreamAsync"/> (which is float-only and throws on quantized dtypes).
    /// The bytes stay COMPRESSED on the GPU; FusedDequantMatMul/Gather decode blocks in-register. Peak CPU is
    /// one 4 MB chunk, never the whole tensor — this is what makes a 7 GB GGUF loadable (a single byte[] caps
    /// at ~2 GB). The buffer is padded to a 4-byte multiple (fused kernels read packed int32 words; WebGPU
    /// requires 4-byte buffer sizes). Returns the buffer so the caller owns its lifetime (mirrors the existing
    /// quantized-upload path, whose buffers the session disposes).
    /// </summary>
    public async Task<MemoryBuffer1D<byte, Stride1D.Dense>> AllocateQuantizedBytesFromStreamAsync(
        Stream stream, long byteOffset, int byteLength, CancellationToken ct = default)
    {
        CheckRange(stream, byteOffset, byteLength);
        var buffer = _accelerator.Allocate1D<byte>((byteLength + 3) & ~3);
        try { await FillQuantizedBytesFromStreamAsync(buffer.View, stream, byteOffset, byteLength, ct).ConfigureAwait(false); }
        catch { buffer.Dispose(); throw; }      // nobody else knows it yet
        return buffer;
    }

    private static void CheckRange(Stream stream, long byteOffset, int byteLength)
    {
        // Guard the range BEFORE allocating/copying: a bad byteOffset/byteLength (e.g. an upstream quant
        // byte-size miscalc producing a negative or over-large length) otherwise hits an uncatchable ILGPU
        // "Index/Extent out of bounds" FailFast inside CopyFromStreamRawAsync. Surface it as a clear,
        // catchable error naming the actual values instead.
        long streamLen = stream.CanSeek ? stream.Length : -1;
        if (byteLength < 0 || byteOffset < 0 || (streamLen >= 0 && byteOffset + (long)byteLength > streamLen))
            throw new InvalidDataException(
                $"Quantized tensor byte range out of bounds: byteOffset={byteOffset}, byteLength={byteLength}, streamLength={streamLen}.");
    }

    /// <summary>The most bytes of a tensor that are asked of a stream at a time; the measurements are in <see cref="FillQuantizedBytesFromStreamAsync"/>.</summary>
    internal const int StreamPiece = 16 * 1024 * 1024;

    /// <summary>The same into memory that is there already.</summary>
    internal async Task FillQuantizedBytesFromStreamAsync(ArrayView1D<byte, Stride1D.Dense> to, Stream stream, long byteOffset, int byteLength, CancellationToken ct = default)
    {
        CheckRange(stream, byteOffset, byteLength);
        if (byteLength == 0) return;

        stream.Seek(byteOffset, SeekOrigin.Begin);
        // 16 MiB, matching ILGPU's MemoryBuffer.DefaultStreamChunkSizeInBytes that every other
        // CopyFromStreamAsync call in this file uses. This was the one site overriding that default
        // DOWNWARD, to 4 MiB, and it cost real throughput.
        // MEASURED 2026-09-14, OPFS read of a 192 MiB file, three browser lanes (MB/s):
        //     64 KiB   75 /   87 /   86      1 MiB   577 /  591 /  612
        //      4 MiB 1290 / 1320 / 1291     16 MiB  1559 / 1986 / 1981   <- 1.21x-1.53x over 4 MiB
        // Above 16 MiB the sweep is NOISE, not signal (32/64 MiB were fastest on one lane and near-slowest
        // on another - only 3-6 reads fit in the file at those sizes), so 16 MiB is the largest size with a
        // trustworthy gain. Still 4-byte aligned, which the zero-copy gate below requires.
        // CopyFromStreamAsync auto-selects the ZERO-COPY browser path: when `stream` is an IJSReadStream
        // (TorrentReadStream / OPFS) and the (offset,length,chunk) are 4-byte aligned, each chunk's Uint8Array
        // goes STRAIGHT to the GPU via queue.writeBuffer (CopyFromJS) — never entering the .NET/WASM managed
        // heap (the whole point on a 7 GB model). 4-aligned weights (the bulk; K-quant block sizes are mostly
        // even) take that path; an odd-length tail gracefully falls back to the managed read. Desktop always
        // takes the managed path. Replaces the old hand-rolled ReadExactAsync + CopyFromCPU marshal loop.
        await to.SubView(0, byteLength).CopyFromStreamAsync(stream, StreamPiece, ct).ConfigureAwait(false);
        await Hub.UploadRoom.WroteAsync(_accelerator, byteLength).ConfigureAwait(false);
    }

    /// <summary>Read exactly <paramref name="count"/> bytes into the start of <paramref name="buf"/>, or throw.</summary>
    private static async Task ReadExactAsync(Stream stream, byte[] buf, int count, CancellationToken ct)
    {
        int got = 0;
        while (got < count)
        {
            int n = await stream.ReadAsync(buf.AsMemory(got, count - got), ct).ConfigureAwait(false);
            if (n == 0) throw new EndOfStreamException($"Stream ended {count - got} bytes short of a weight chunk.");
            got += n;
        }
    }

    /// <summary>Allocate a permanent zero-initialized tensor.</summary>
    public Tensor AllocatePermanent(int[] shape, string? name = null)
    {
        int count = TensorHelpers.ElementCount(shape);
        var buffer = _accelerator.Allocate1D<float>(count);
        Track(buffer);
        return new Tensor(buffer.View, shape, name);
    }

    /// <summary>
    /// True once <see cref="Dispose"/> has run, so anything CACHING tensors allocated from this pool can
    /// tell that they are dead rather than binding freed GPU memory.
    /// </summary>
    /// <remarks>
    /// 🔴 A shape-specialised <c>GraphExecutor</c> owns a pool, and <c>InferenceSession.ResolveExecutor</c>
    /// LRU-EVICTS and disposes it when the input shapes change. Anything that outlives the executor and
    /// still holds tensors from its pool - notably <c>SubgraphRunner</c>'s cached branch plans, which live
    /// on the REGISTRY - is holding freed memory from that moment on. MEASURED 2026-09-04: a 250-character
    /// ZipVoice utterance bound a disposed 4-byte constant inside the relative-position else branch and
    /// died in <c>createBindGroup</c>.
    /// </remarks>
    public bool IsDisposed { get; private set; }

    public void Dispose()
    {
        _accelerator.UnregisterReclaimer(this);
        lock (_sync) DisposeLocked();
    }

    private void DisposeLocked()
    {
        IsDisposed = true;
        Interlocked.Exchange(ref _freeBucketedBytesCounter, 0);
        foreach (var buffer in _allBuffers)
        {
            try { buffer.Dispose(); }
            catch { /* Buffer may already be disposed by executor ref-counting or external code */ }
        }
        foreach (var buffer in _captureUnnamedSlots)
        {
            try { buffer.Dispose(); }
            catch { /* may already be disposed */ }
        }
        foreach (var buffer in _allLowPBuffers)
        {
            try { buffer.Dispose(); }
            catch { /* may already be disposed */ }
        }
        foreach (var buffer in _allHalfBuffers)
        {
            try { buffer.Dispose(); }
            catch { /* may already be disposed */ }
        }
        _allBuffers.Clear();
        _allHalfBuffers.Clear();
        _buckets.Clear();
        _rentable.Clear();
        _live.Clear();
        _liveHalf.Clear();
        try { _fp16Convert?.Dispose(); } catch { /* kernel cache may already be torn down */ }
        _fp16Convert = null;
        foreach (var t in _pendingFp16Temps) { try { t.Dispose(); } catch { /* may already be gone */ } }
        _pendingFp16Temps.Clear();
    }

    private static int NextPowerOf2(int v)
    {
        if (v <= 0) return 1;
        v--;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return v + 1;
    }
}
