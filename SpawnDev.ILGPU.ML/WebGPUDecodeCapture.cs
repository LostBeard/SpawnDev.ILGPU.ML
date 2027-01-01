using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// PARAMETERIZED WebGPU dispatch-plan replay of the GGUF DECODE STEP - the browser answer to the
/// measured 60x decode gap (686ms/tok of which ~570ms is per-node dispatch orchestration; the
/// same-state replay probe proved the GPU floor is ~21ms/tok, bit-exact).
///
/// The decode graph at fixed shape [1,1] is IDENTICAL per token except for a handful of values that
/// depend on the KV cursor (pastLen): attention SKV/kvOffset (stable param slots), RoPE
/// startPosition (packed _scalar_params bytes), materialized shape values (CaptureParamArena slots),
/// and the KV-cache append destinations (plan copy entries). Rather than hard-coding where those
/// live per architecture, this driver DISCOVERS them: it captures TWO plans at pastLen P0 and P0+1
/// (identical structure - only values differ), plus two observer probes of every stable-slot write,
/// and DIFFS them. Every difference is fitted as value(P) = valueAtP0 + slope*(P - P0) (decode
/// state advances by exactly 1 token, so every cursor-dependent value is affine in pastLen; a
/// non-int or structurally-mismatched diff throws - fail loud, never silently wrong).
///
/// Per token, <see cref="PatchAndReplayAsync"/> then: writes the token id into the stable input
/// buffer, patches the discovered scalar bytes / slot arrays / copy offsets for the current
/// pastLen, replays plan A with ONE interop crossing, and returns the stable logits tensor.
/// Correctness gate: token-identical greedy decode vs the uncaptured path
/// (GGUF_WebGPU_DecodeCapture_TokenIdentical).
/// </summary>
public sealed class WebGPUDecodeCapture : IRecordedStep, IRecordedRound
{
    private readonly Accelerator _accelerator;
    private readonly InferenceSession _session;
    private readonly WebGPUDispatchPlan _plan;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _inputBuf;
    /// <summary>Kernel-params slots THIS plan binds and patches. Disposed with the capture, never before.</summary>
    private CaptureParamArena? _arena;
    // Keeps the plan's replayed intermediates (in the session pools' free buckets) from being reclaimed.
    private IDisposable? _poolPins;
    private readonly Dictionary<string, Tensor> _inputDict;
    private readonly Dictionary<string, Tensor> _outputs;
    private readonly int _p0;

    // Discovered patch points (affine in pastLen, anchored at P0). Slot + input patches write via
    // RAW queue.WriteBuffer on the resolved GPUBuffer (measured ~0.02ms/write) - the ILGPU
    // ArrayView.CopyFromCPU chain costs ~14ms/call on WebGPU (flush + marshal + wrapper churn;
    // library root-cause tracked separately) and made the first patched replay 456ms/tok.
    private readonly List<(int SnapIdx, int ByteOfs, int ValAtP0, int Slope)> _scalarPatches;
    private readonly List<(int EntryIdx, double DstAtP0, double Slope)> _copyPatches;
    private sealed record SlotPatch(SpawnDev.SpawnJS.JSObjects.GPUBuffer Buf, long ByteOfs,
        System.Array Template, int[] Indices, long[] Slopes, bool IsFloat, byte[] Scratch);
    private readonly List<SlotPatch> _slotPatches;
    private readonly int[] _copyEntryIdx;
    private readonly double[] _copyOfsScratch;
    private readonly SpawnDev.SpawnJS.JSObjects.GPUQueue _queue;
    private readonly SpawnDev.SpawnJS.JSObjects.GPUBuffer _inputRawBuf;
    private readonly long _inputRawOfs;

    /// <summary>Raw (GPUBuffer, byteOffset) of a contiguous WebGPU view - the fast-write handle.</summary>
    private static (SpawnDev.SpawnJS.JSObjects.GPUBuffer Buf, long ByteOfs) RawOf(IContiguousArrayView view)
    {
        var mb = view.Buffer as WebGPUMemoryBuffer
            ?? throw new InvalidOperationException("view is not backed by a WebGPU buffer");
        return (mb.NativeBuffer.NativeBuffer!, view.IndexInBytes);
    }

    /// <summary>Ops in the captured plan (diagnostics).</summary>
    public int DispatchCount => _plan.DispatchCount;
    /// <summary>Discovered patch-point counts (diagnostics): scalar ints / copy offsets / slot arrays.</summary>
    public (int Scalars, int Copies, int Slots) PatchCounts => (_scalarPatches.Count, _copyPatches.Count, _slotPatches.Count);

    private WebGPUDecodeCapture(Accelerator acc, InferenceSession session, WebGPUDispatchPlan plan,
        MemoryBuffer1D<float, Stride1D.Dense> inputBuf, Dictionary<string, Tensor> inputDict,
        Dictionary<string, Tensor> outputs, int p0,
        List<(int, int, int, int)> scalarPatches, List<(int, double, double)> copyPatches, List<SlotPatch> slotPatches)
    {
        _accelerator = acc; _session = session; _plan = plan; _inputBuf = inputBuf;
        _inputDict = inputDict; _outputs = outputs; _p0 = p0;
        _scalarPatches = scalarPatches; _copyPatches = copyPatches; _slotPatches = slotPatches;
        _copyEntryIdx = copyPatches.Select(c => c.Item1).ToArray();
        _copyOfsScratch = new double[copyPatches.Count];
        _queue = ((WebGPUAccelerator)acc).NativeAccelerator.Queue
            ?? throw new InvalidOperationException("WebGPU queue unavailable");
        (_inputRawBuf, _inputRawOfs) = RawOf((IContiguousArrayView)inputBuf.View.BaseView);
    }

    /// <summary>
    /// Whether a capture can start at the session's cursor. Not at 0 for a model with state besides its K/V rows (short conv, Gated DeltaNet): a first token begins from zeros, no later one does. And not where a picture stands at the
    /// cursor or behind it: the plan holds the rotary position as the cursor plus a constant.
    /// </summary>
    internal static bool CanStart(InferenceSession session)
    {
        int at = session.DecodePastLen; bool state = session.ConvStateCache != null || session.RecurrentState != null;
        return (at > 0 || !state) && StepIsAlike(session) && session.RotaryShift(at) is int shift && session.RotaryShift(at + 1) == shift && WorkOf(session, at) == WorkOf(session, at + 1);
    }
    /// <summary>The same for a round's work with <paramref name="tokens"/> tokens: the two cursors that are compared need room for them.</summary>
    internal static bool CanStart(InferenceSession session, int tokens) => session.DecodePastLen > 0 && session.DecodePastLen + 1 + tokens <= session.DecodeCapacity && CanStart(session);
    /// <summary>Whether a recorded step may stand for the one at the session's cursor: not for the few tokens whose block of a sparse attention has a picture's tokens in it (<see cref="RecurrentStateCache.StepIsAlike"/>). They run the
    /// ordinary way, and the plan is kept.</summary>
    internal static bool StepIsAlike(InferenceSession session) => StepIsAlike(session, session.DecodePastLen);
    internal static bool StepIsAlike(InferenceSession session, int at) => session.RecurrentState is not { } kept || kept.StepIsAlike(session.Pictures, at);
    // Which of a model's kinds of step the one at a cursor is: sparse attention has more to do once the context has more blocks than it keeps.
    internal static int WorkOf(InferenceSession session, int at) => session.RecurrentState?.WorkAt(at + 1) ?? 0;
    /// <summary>Tests: whether the last capture needed the second, longer round of passes.</summary>
    internal static bool Settled { get; private set; }
    /// <summary>Tests: runs when all passes of a capture are done and nothing is decided yet; what it throws makes the capture fail there.</summary>
    internal static Action? BeforeComparing { get; set; }
    /// <summary>Whether this plan's rotary positions are right at the session's cursor: the pictures before it move them as much as they did where the plan was recorded. Another context, with other pictures or none, needs a plan of
    /// its own.</summary>
    internal bool Fits(InferenceSession session) => FitsTable(session) && session.RotaryShift(session.DecodePastLen) == _rotaryShift && WorkOf(session, session.DecodePastLen) == _work && (_moves == 1 || session.DecodePastLen + _moves <= session.DecodeCapacity);
    bool IRecordedRound.Fits(InferenceSession session) => Fits(session);
    private int _moves = 1;      // tokens the cursor goes on by: 0 for drafts, which leave no rows
    bool IRecordedStep.Fits(InferenceSession session) => Fits(session);
    bool IRecordedStep.FitsAt(InferenceSession session, int at) => at < session.DecodeCapacity && FitsTable(session) && StepIsAlike(session, at) && session.RotaryShift(at) == _rotaryShift && WorkOf(session, at) == _work;
    private int? _rotaryShift; private int _work; private string _passes = "";
    private GGUF.PleDeviceTable? _table;      // what the plan takes the per-layer rows from: gone or asked for by somebody = record another plan
    private bool FitsTable(InferenceSession session) => session.PleSource?.Table == _table && _table?.AskedFor != true;
    private Operators.PleStep? _ple;      // where the plan takes the n-gram rows of its token from

    // What a session keeps besides its K/V rows, at one cursor: every run of a step moves it on, so a cursor that runs again needs it put back first.
    internal sealed class StepState : IDisposable
    {
        private readonly InferenceSession _of; private readonly ShortConvStateCache.Snapshot? _conv; private readonly RecurrentStateCache.Snapshot? _recurrent;
        private StepState(InferenceSession of) { _of = of; _conv = of.ConvStateCache?.CreateSnapshot(); _recurrent = of.RecurrentState?.CreateSnapshot(); }
        public static StepState? Of(InferenceSession session) => session.ConvStateCache == null && session.RecurrentState == null ? null : new StepState(session);
        public void PutBack() { if (_conv != null) _of.ConvStateCache!.RestoreSnapshot(_conv); if (_recurrent != null) _of.RecurrentState!.RestoreSnapshot(_recurrent); }
        public void Dispose() { _conv?.Dispose(); _recurrent?.Dispose(); }
    }

    // One observer probe forward: records every stable-slot write (attention + arena int/float).
    private sealed class SlotProbe
    {
        public readonly List<(int Slot, int[] Data, ArrayView1D<int, Stride1D.Dense> View)> Attn = new();
        public readonly List<(int Slot, int[] Data, ArrayView1D<int, Stride1D.Dense> View)> ArenaInt = new();
        public readonly List<(int Slot, float[] Data, ArrayView1D<float, Stride1D.Dense> View)> ArenaFloat = new();
        public void Attach()
        {
            FusedAttentionKernel.CaptureSlotObserver = (s, d, v) => Attn.Add((s, (int[])d.Clone(), v));
            CaptureParamArena.IntSlotObserver = (s, d, v) => ArenaInt.Add((s, (int[])d.Clone(), v));
            CaptureParamArena.FloatSlotObserver = (s, d, v) => ArenaFloat.Add((s, (float[])d.Clone(), v));
        }
        public static void Detach()
        {
            FusedAttentionKernel.CaptureSlotObserver = null;
            CaptureParamArena.IntSlotObserver = null;
            CaptureParamArena.FloatSlotObserver = null;
        }
    }

    /// <summary>
    /// Capture the decode step at the session's CURRENT cursor (pastLen = P0) with
    /// <paramref name="tokenId"/> as the step's input, behind a recording at pastLen = P0+1 with the same token
    /// that shows the cursor-dependent patch points. On return the session cursor is at P0+1 and
    /// the step's real output is in <see cref="StepOutputs"/> - the caller
    /// treats the capture exactly like a normal decode step and replays from the NEXT token on.
    /// NOTE: the P0+1 recording writes throwaway K/V into cache row P0+1; the first
    /// <see cref="PatchAndReplayAsync"/> at pastLen P0+1 rewrites that row with the real token
    /// before attention reads it (the decode step always writes its own row first), so no stale
    /// data survives. Returns null on non-WebGPU accelerators.
    /// </summary>
    private GpuArgMax? _argmax;
    private int _vocab;
    private ArrayView1D<float, Stride1D.Dense> _lastLogitsView;
    private float[]? _logitsHost;            // REUSED host logits buffer - see PatchAndReadLogitsAsync
    private WebGPUMemoryBuffer? _logitsMb;   // raw readback handle of the logits view
    private long _logitsByteOfs;

    /// <summary>
    /// Capture with the greedy ARGMAX folded into the plan: the partial-argmax kernel over the
    /// step's last-position logits is recorded as the plan's final dispatch, so
    /// <see cref="PatchAndDecodeGreedyAsync"/> needs exactly ONE GPU round-trip per token (the
    /// partials readback's own mapAsync fence - no separate SynchronizeAsync, no separate argmax
    /// dispatch). <paramref name="argmax"/> is the caller's (generator's) instance - shared so the
    /// capture pass and non-captured steps reduce identically (lowest-index tie-break preserved).
    /// </summary>
    public static Task<WebGPUDecodeCapture?> TryCaptureAsync(InferenceSession session, float tokenId, GpuArgMax? argmax = null) => TryCaptureAsync(session, new[] { tokenId }, argmax, session.RunDecodeStepAsync, null, 1);

    /// <summary>
    /// The same for other work at the cursor: <paramref name="run"/> gets the tokens as input_ids and is followed by <paramref name="behind"/>, both recorded. The cursor goes on by <paramref name="moves"/> tokens: as many as go in for a check step,
    /// none for drafts, which another session makes (<paramref name="beside"/>) over this one's K/V store. Replays: <see cref="ReplayAsync"/>, <see cref="Outputs"/>.
    /// </summary>
    internal static Task<WebGPUDecodeCapture?> TryCaptureAsync(InferenceSession session, float[] tokens, GpuArgMax? argmax, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> run, Action<Dictionary<string, Tensor>>? behind, int moves,
        InferenceSession? beside = null) => Graph.GraphExecutor.InCaptureTurnAsync(() => CaptureAsync(session, tokens, argmax, run, behind, moves, beside));

    private static async Task<WebGPUDecodeCapture?> CaptureAsync(InferenceSession session, float[] tokens, GpuArgMax? argmax, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> run, Action<Dictionary<string, Tensor>>? behind, int moves,
        InferenceSession? beside)
    {
        if (session.Accelerator is not WebGPUAccelerator webGpu) return null;
        // Qwen4: its n-gram rows depend on the tokens alone (said beforehand, the step reads nothing back for them), and its sparse attention works on the unfinished block too, so that every step is alike.
        var ple = session.PleSource is null or { Table: not null } || beside != null ? null : new Operators.PleStep(webGpu, System.Array.ConvertAll(tokens, t => (int)t)); WebGPUDecodeCapture? made = null;
        var clock = System.Diagnostics.Stopwatch.StartNew(); session.PleStep = ple; Operators.BlockSelectOperator.EveryStepAlike = true; var routing = session.Routing; bool ahead = routing?.Ahead ?? false;
        try
        {
            made = await CaptureAsync(session, webGpu, tokens, argmax, run, behind, moves, beside);
            if (made != null) { made.MadeInMs = (clock.Elapsed.TotalMilliseconds, made.MadeInMs.Twins); made._ple = ple; made._table = session.PleSource?.Table; made._work = WorkOf(session, made._p0); Console.WriteLine($"[capture] a step at {made._p0} recorded in {clock.Elapsed.TotalMilliseconds:F0} ms; its passes {made._passes}"); }
            return made;
        }
        finally { if (routing != null) { routing.Ahead = ahead; routing.BeforeRouter = null; routing.Restart(); } session.PleStep = null; Operators.BlockSelectOperator.EveryStepAlike = false; if (made == null) ple?.Dispose(); }
    }

    private static async Task<WebGPUDecodeCapture?> CaptureAsync(InferenceSession session, WebGPUAccelerator webGpu, float[] tokens, GpuArgMax? argmax, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> run,
        Action<Dictionary<string, Tensor>>? behind, int moves, InferenceSession? beside)
    {
        Accelerator acc = webGpu;
        // A mixture of experts whose choice stays on the device: nothing in the step depends on what the host reads, and a missing expert stops it (WebGPUStoppablePlan).
        var routing = session.Routing; var routers = new List<int>(); if (routing != null && (moves != 1 || beside != null)) { Console.WriteLine("[capture] rounds of drafts are not recorded with experts that come when they are asked for"); return null; }
        if (routing != null) routing.Ahead = true; var ran = beside ?? session;
        // 🔴 Data-dependent dispatch (MoE routing, Qwen4's PLE hash). The P0 / P0+1 diff below cannot see it: both probes run the SAME token, so the routing either
        // matches (the plan then keeps this token's experts for every later token) or differs (and is fitted as if it were linear in the cursor).
        var dataDispatched = ran.DataDispatchedOperatorTypes;
        if (dataDispatched.Length > 0)
        {
            Console.WriteLine($"[capture] decode capture refused: dispatches depend on data read back during the run "
                + $"({string.Join(", ", dataDispatched)}); decoding directly.");
            return null;
        }
        if (Enumerable.Range(0, ran.NodeCount).Any(i => ran.GetNode(i).opType == "FusedAttention" && (ran.NodeAttribute(i, "score_cap") ?? ran.NodeAttribute(i, "max_alibi_bias") ?? ran.NodeAttribute(i, "relative_extent")) != null))
        {
            Console.WriteLine("[capture] decode capture refused: attention with capped or relative scores works in passes whose size follows the context; decoding directly.");
            return null;
        }
        if (!CanStart(session)) throw new InvalidOperationException($"no decode capture at cursor {session.DecodePastLen}: see {nameof(CanStart)}");

        int p0 = session.DecodePastLen;
        session.CacheShapeReadbacks = true;

        bool prevFold = GraphCompiler.ShapeSubgraphFoldEnabled;
        bool prevElide = GraphExecutor.ShapeInterpElideDispatch;
        bool prevValidate = GraphExecutor.ShapeInterpValidate;
        bool prevBgCache = WebGPUBackend.EnableBindGroupCaching;
        GraphCompiler.ShapeSubgraphFoldEnabled = true;
        GraphExecutor.ShapeInterpElideDispatch = true;
        GraphExecutor.ShapeInterpValidate = false;
        WebGPUBackend.EnableBindGroupCaching = false;
        FusedAttentionKernel.UseStableCaptureSlots = true;
        GraphExecutor.UseCaptureParamSlots = true;
        // 🔴 THIS CAPTURE GETS ITS OWN PARAM ARENA. The plan binds the arena's slots and this class also
        // PATCHES them per replay, so sharing one arena per accelerator meant a later capture's warm pass
        // (or this class's own patches) wrote over parameters another live plan reads.
        // See CaptureParamArena.BeginCaptureScope.
        var arena = CaptureParamArena.BeginCaptureScope(acc);
        IDisposable poolPins = beside == null ? session.PinPools() : new CudaDecodeCapture.Both(session.PinPools(), beside.PinPools());   // see InferenceSession.PinPools; released below if no plan survives
        bool arenaHandedOff = false;

        var inputBuf = acc.Allocate1D(tokens);
        var inputDict = new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(inputBuf.View, new[] { 1, tokens.Length }, "input_ids") };
        // Conv-state snapshots live out here so the finally can always release them (see the shift-register
        // note below).
        StepState? atP0 = null;   // state that step P0 must see
        WebGPUDispatchPlan? planA = null, planB = null;
        try
        {
            // Conv-state (LFM2 / short-conv) is a SHIFT REGISTER, and Gated DeltaNet blocks keep an accumulated state: every run of a step moves them on, unlike the K/V cache (which writes row pastLen and so is idempotent). Left alone,
            // the passes below would hand the replay a history that several steps had moved on (LFM2 decoded fluent but WRONG text, 2026-07-16). So each pass starts from the state at P0, and the last one is the caller's step: what
            // it leaves is what one step leaves. Null / no-op for pure-attention models.
            atP0 = StepState.Of(session);

            // With the choice on the device the passes below may miss experts and compute nonsense. They are there for the arguments of their launches only: the caller's answer comes from an ordinary run at the end, and
            // the state is put back before each. The table of places is brought up to date now, so that nothing is written into it while the plan is recorded.
            if (routing != null) { routing.Update(session.Experts); routing.Restart(); await acc.SynchronizeAsync(); }

            async Task<Dictionary<string, Tensor>> StepAt(int p, bool suppress)
            {
                session.SetGGUFDecodePastLen(p);
                if (suppress) GraphExecutor.SuppressDrains = true;
                try { return await run(inputDict); }
                finally { GraphExecutor.SuppressDrains = false; }
            }

            // Last-position logits view of a step's outputs + the argmax fold: recorded INTO the
            // plan as its final dispatch (constant params - the logits tensor is stable, vocab
            // fixed), so replays carry their own argmax. Dispatched in BOTH recordings (P0+1's discarded)
            // to keep the A/B structural parity check exact.
            (ArrayView1D<float, Stride1D.Dense> View, int Vocab) LastLogits(Dictionary<string, Tensor> o)
            {
                var t = o.TryGetValue("logits", out var l) ? l : o.Values.First();
                int vocab = t.Shape[^1];
                int so = t.ElementCount / vocab;
                return (t.Data.SubView((long)(so - 1) * vocab, vocab), vocab);
            }

            // The state goes back OUTSIDE the recording: baked INTO the plan, every replay would reset it to this snapshot and the history would never advance (LFM2 collapses to "the the the the", measured 2026-07-16).
            // What a pass at P0+1 computes is thrown away, only its launches count: it too starts from the state at P0, which only has to be at the cursor.
            async Task BackAsync(int p)
            {
                if (atP0 == null) return;
                atP0.PutBack(); session.ConvStateCache?.MovedTo(p); session.RecurrentState?.MovedTo(p); await acc.SynchronizeAsync();
            }
            double host = 0; var passes = new List<string>(); var lap = System.Diagnostics.Stopwatch.StartNew(); void Lap(string what) { passes.Add($"{what} {lap.Elapsed.TotalMilliseconds:F0}{(host > 0 ? $" (host {host:F0})" : "")}"); host = 0; lap.Restart(); }
            // One recording: an ordinary run first, which writes the slots, reads back what the step reads back and hands both to the run that is recorded (that one reads and uploads nothing). `settle` adds a run like the recorded one between them.
            async Task<(WebGPUDispatchPlan Plan, SlotProbe Slots, Dictionary<string, Tensor> Outputs)> RecordAsync(int p, bool settle)
            {
                var slots = new SlotProbe(); slots.Attach();
                try { await BackAsync(p); var o = await StepAt(p, false); behind?.Invoke(o); host = lap.Elapsed.TotalMilliseconds; await acc.SynchronizeAsync(); } finally { SlotProbe.Detach(); }
                Lap("run");
                if (settle) { await BackAsync(p); var again = await StepAt(p, true); behind?.Invoke(again); await acc.SynchronizeAsync(); }
                await BackAsync(p);
                var plan = webGpu.BeginDispatchCapture(); plan.CaptureScalarSnapshots = true;
                try
                {
                    if (routing != null && p == p0) { routers.Clear(); routing.BeforeRouter = _ => routers.Add(plan.DispatchCount); }
                    var o = await StepAt(p, true);
                    if (routing != null) routing.BeforeRouter = null;
                    if (argmax != null) { var (lv, vc) = LastLogits(o); argmax.DispatchPartials(lv, vc); }
                    behind?.Invoke(o);
                    webGpu.EndDispatchCapture(); host = lap.Elapsed.TotalMilliseconds; await acc.SynchronizeAsync();
                    Lap("recorded"); return (plan, slots, o);
                }
                catch { try { webGpu.EndDispatchCapture(); } catch { } plan.Dispose(); throw; }
            }

            // P0+1 first, for the comparison only; P0 last, because that recording IS the caller's step: its outputs, its K/V row and the state it leaves are the answer. MEASURED before it (Gemma 4 E2B in Chrome, interpreted): seven passes of
            // about 0.6 s stood between the first token and the second. When the two took different paths, something was made once on the way: once more with both settled.
            SlotProbe probeA = null!, probeB = null!; Dictionary<string, Tensor> capOut = null!;
            bool Alike() => planA!.DispatchCount == planB!.DispatchCount && planA.ScalarSnapshots.Count == planB.ScalarSnapshots.Count && planA.CopyEntries.Count == planB.CopyEntries.Count;
            foreach (bool settle in new[] { false, true })
            {
                planA?.Dispose(); planB?.Dispose(); planA = planB = null;
                (planB, probeB, _) = await RecordAsync(p0 + 1, settle);
                (planA, probeA, capOut) = await RecordAsync(p0, settle);
                Settled = settle; if (Alike()) break;
                if (!settle) Console.WriteLine($"[capture] the two recordings differ ({planB.DispatchCount} and {planA.DispatchCount} launches): once more, each behind another run");
            }

            List<(int, int, int, int)> scalarPatches;
            List<(int, double, double)> copyPatches;
            List<SlotPatch> slotPatches;
            {
                BeforeComparing?.Invoke();
                // Structural parity - a mismatch means the two captures took different graph paths
                // and NO diff is trustworthy. Fail loud.
                if (!Alike())
                {
                    // 🔴 LOUD, BUT NOT FATAL. A mismatch means the two captures took different graph
                    // paths, so no diff between them is trustworthy and this graph must NOT be replayed -
                    // that part is unchanged, and abandoning the capture entirely is the whole response.
                    //
                    // ⚠️ What changed is that it no longer THROWS. This method is `TryCaptureAsync`, and
                    // its caller (GgufGenerator) already handles null exactly right: run the step
                    // directly and stop attempting capture for the rest of the session. Throwing instead
                    // turned "this graph cannot be accelerated" into "chat does not work at all" - and it
                    // did, for hours, on a shipped demo, with the user seeing only
                    // "Error: /api/chat: decode capture parity mismatch". A capture is an OPTIMISATION;
                    // an optimisation that cannot be built must never be load-bearing.
                    //
                    // The counts stay in the log because they are the whole diagnosis: +5 ops and +5
                    // copies with scalars identical says one structure repeated five times took a
                    // different branch at p0+1 than at p0.
                    Console.WriteLine(
                        $"[capture] decode capture ABANDONED - parity mismatch: " +
                        $"ops {planA!.DispatchCount}/{planB!.DispatchCount}, " +
                        $"scalars {planA.ScalarSnapshots.Count}/{planB.ScalarSnapshots.Count}, " +
                        $"copies {planA.CopyEntries.Count}/{planB.CopyEntries.Count}. " +
                        $"Decoding directly; this session will not retry capture.");
                    return null;
                }

                // Scalar bytes: diff as 4-byte ints (all cursor-dependent scalars are ints - a
                // non-int-aligned diff throws).
                scalarPatches = new();
                for (int s = 0; s < planA!.ScalarSnapshots.Count; s++)
                {
                    var (entryA, _, a) = planA.ScalarSnapshots[s];
                    var (entryB, _, b) = planB!.ScalarSnapshots[s];
                    if (entryA != entryB || a.Length != b.Length)
                        throw new InvalidOperationException($"scalar snapshot {s} parity mismatch (entry {entryA}/{entryB}, len {a.Length}/{b.Length})");
                    for (int i = 0; i + 4 <= a.Length; i += 4)
                    {
                        int va = BitConverter.ToInt32(a, i), vb = BitConverter.ToInt32(b, i);
                        if (va != vb) scalarPatches.Add((s, i, va, vb - va));
                    }
                    // Guard the 4-byte-int assumption: any residual byte-level diff outside aligned
                    // int words would have been caught above only if int-visible; verify totals.
                    for (int i = a.Length & ~3; i < a.Length; i++)
                        if (a[i] != b[i]) throw new InvalidOperationException($"scalar snapshot {s}: non-int-aligned diff at byte {i}");
                }

                // Copy destinations (KV appends): affine dstOffset.
                copyPatches = new();
                for (int c = 0; c < planA.CopyEntries.Count; c++)
                {
                    var ea = planA.CopyEntries[c]; var eb = planB.CopyEntries[c];
                    if (ea.EntryIndex != eb.EntryIndex || ea.Size != eb.Size)
                        throw new InvalidOperationException($"copy entry {c} parity mismatch");
                    if (ea.DstOffset != eb.DstOffset)
                        copyPatches.Add((ea.EntryIndex, ea.DstOffset, (double)eb.DstOffset - ea.DstOffset));
                    if (ea.SrcOffset != eb.SrcOffset)
                        throw new InvalidOperationException($"copy entry {c}: srcOffset is cursor-dependent ({ea.SrcOffset} vs {eb.SrcOffset}) - unsupported");
                }

                // Stable slots (attention params + arena int/float): diff element-wise per slot.
                slotPatches = new();
                void DiffInt(List<(int Slot, int[] Data, ArrayView1D<int, Stride1D.Dense> View)> la,
                             List<(int Slot, int[] Data, ArrayView1D<int, Stride1D.Dense> View)> lb, string family)
                {
                    if (la.Count != lb.Count) throw new InvalidOperationException($"{family} slot count mismatch {la.Count}/{lb.Count}");
                    for (int k = 0; k < la.Count; k++)
                    {
                        var (sa, da, va) = la[k]; var (sb, db, _) = lb[k];
                        if (sa != sb || da.Length != db.Length) throw new InvalidOperationException($"{family} slot {k} parity mismatch");
                        var idx = new List<int>(); var slopes = new List<long>();
                        for (int i = 0; i < da.Length; i++) if (da[i] != db[i]) { idx.Add(i); slopes.Add((long)db[i] - da[i]); }
                        if (idx.Count > 0)
                        {
                            var (rb, ro) = RawOf((IContiguousArrayView)va.BaseView);
                            slotPatches.Add(new SlotPatch(rb, ro, (int[])da.Clone(), idx.ToArray(), slopes.ToArray(), false, new byte[da.Length * 4]));
                        }
                    }
                }
                DiffInt(probeA.Attn, probeB.Attn, "attention");
                DiffInt(probeA.ArenaInt, probeB.ArenaInt, "arena-int");
                if (probeA.ArenaFloat.Count != probeB.ArenaFloat.Count)
                    throw new InvalidOperationException($"arena-float slot count mismatch {probeA.ArenaFloat.Count}/{probeB.ArenaFloat.Count}");
                for (int k = 0; k < probeA.ArenaFloat.Count; k++)
                {
                    var (sa, da, va) = probeA.ArenaFloat[k]; var (sb, db, _) = probeB.ArenaFloat[k];
                    if (sa != sb || da.Length != db.Length) throw new InvalidOperationException($"arena-float slot {k} parity mismatch");
                    var idx = new List<int>(); var slopes = new List<long>();
                    for (int i = 0; i < da.Length; i++)
                        if (da[i] != db[i])
                        {
                            // Cursor-dependent floats are integer-valued lengths/positions; anything else is unsupported.
                            long ia = (long)da[i], ib = (long)db[i];
                            if (ia != da[i] || ib != db[i])
                                throw new InvalidOperationException($"arena-float slot {k}[{i}]: non-integer cursor-dependent float {da[i]} -> {db[i]}");
                            idx.Add(i); slopes.Add(ib - ia);
                        }
                    if (idx.Count > 0)
                    {
                        var (rb, ro) = RawOf((IContiguousArrayView)va.BaseView);
                        slotPatches.Add(new SlotPatch(rb, ro, (float[])da.Clone(), idx.ToArray(), slopes.ToArray(), true, new byte[da.Length * 4]));
                    }
                }
            }

            // The slots hold P0's values: the first PatchAndReplay, at P0+1, rewrites all that change. The row that P0+1 wrote into the K/V cache is written again by the step that gets there.
            // 🔴 What the caller gets must be the outputs of the LAST run: every pass writes the same pinned buffers. With P0+1 recorded last, every first answer after a load went on from a wrong second token (SmolLM2: "1" again, then
            // "1111..."; max |logit difference| from the direct step 8.9 there, 12.9 with Qwen2.5; 2026-11-01).
            var stepOut = capOut;
            if (routing != null)      // the recorded run may have missed experts: the caller's step the ordinary way
            {
                routing.Restart(); routing.Ahead = false;
                await BackAsync(p0); stepOut = await StepAt(p0, false); await acc.SynchronizeAsync();
            }
            session.SetGGUFDecodePastLen(p0 + moves);
            var cap = new WebGPUDecodeCapture(acc, session, planA, inputBuf, inputDict, capOut, p0,
                scalarPatches, copyPatches, slotPatches);
            cap._moves = moves; cap._stepOutputs = stepOut; Lap("compared"); cap._passes = string.Join(", ", passes) + " ms";
            if (routing != null && session.Experts != null)      // with every expert on the device no step ever stops: the plan runs as it is
            {
                var twins = System.Diagnostics.Stopwatch.StartNew(); cap._stopping = await planA.MakeStoppableAsync(routing.Step.Cast<uint, int>().BaseView, routers.ToArray()); cap.MadeInMs = (0, twins.Elapsed.TotalMilliseconds); cap._routers = routers.ToArray(); cap._routing = routing;
            }
            cap._rotaryShift = session.RotaryShift(p0);
            cap._arena = arena;
            cap._poolPins = poolPins;
            arenaHandedOff = true;
            cap._argmax = argmax;
            var (lastView, lastVocab) = LastLogits(capOut);
            cap._vocab = lastVocab;
            cap._lastLogitsView = lastView;
            return cap;
        }
        finally
        {
            CaptureParamArena.EndCaptureScope();
            // No plan survived → nothing binds these slots.
            // DRAIN FIRST: the warm/probe passes' dispatches read these slots.
            if (!arenaHandedOff)
            {
                // And the caller decodes this step directly: from the cursor and the state it had before the passes above moved them on. (Until 2026-12-23 they stayed where the passes left them, two tokens further.)
                try { session.SetGGUFDecodePastLen(p0); atP0?.PutBack(); } catch { }
                try { await acc.SynchronizeAsync(); } catch { }
                try { planA?.Dispose(); } catch { }
                try { inputBuf.Dispose(); } catch { }
                try { arena.Dispose(); } catch { }
                poolPins.Dispose();
            }
            SlotProbe.Detach();
            FusedAttentionKernel.UseStableCaptureSlots = false;
            GraphExecutor.UseCaptureParamSlots = false;
            GraphExecutor.SuppressDrains = false;
            GraphCompiler.ShapeSubgraphFoldEnabled = prevFold;
            GraphExecutor.ShapeInterpElideDispatch = prevElide;
            GraphExecutor.ShapeInterpValidate = prevValidate;
            WebGPUBackend.EnableBindGroupCaching = prevBgCache;
            atP0?.Dispose();
            planB?.Dispose();
        }
    }

    /// <summary>The plan's output tensors (stable: every <see cref="PatchAndReplayAsync"/> writes and returns them). After <see cref="TryCaptureAsync"/> the
    /// captured step's answer is <see cref="StepOutputs"/>.</summary>
    public IReadOnlyDictionary<string, Tensor> Outputs => _outputs;

    /// <summary>The captured step's own outputs (the step at P0 with the token the capture was given), recomputed after the probe passes: the caller's answer
    /// for the step that built the capture.</summary>
    public IReadOnlyDictionary<string, Tensor> StepOutputs => _stepOutputs ?? _outputs;
    private IReadOnlyDictionary<string, Tensor>? _stepOutputs;

    /// <summary>
    /// Decode ONE token via patched plan replay: writes <paramref name="tokenId"/> into the stable
    /// input buffer, patches every discovered cursor-dependent value for
    /// <paramref name="pastLen"/>, replays with one interop crossing, and advances the session
    /// cursor. The returned dict's logits are valid until the next call.
    /// </summary>
    /// <summary>Per-phase ms of the most recent <see cref="PatchAndReplayAsync"/> (diagnostics).</summary>
    public double LastPatchMs { get; private set; }
    /// <summary>Patch sub-phases (diagnostics): input write / scalar patches / slot patches / copy patches.</summary>
    public (double Input, double Scalars, double Slots, double Copies) LastPatchSplitMs { get; private set; }
    /// <summary>ms of the last replay's plan call (interop + JS encode + submit).</summary>
    public double LastReplayMs { get; private set; }
    /// <summary>ms of the last replay's GPU wait.</summary>
    public double LastSyncMs { get; private set; }

    private WebGPUStoppablePlan? _stopping; private ExpertRouting? _routing; private int[] _routers = System.Array.Empty<int>();
    /// <summary>How long making this recording took, and how much of it the stoppable twins' programs (diagnostics).</summary>
    public (double All, double Twins) MadeInMs { get; private set; }
    /// <summary>How often replayed steps stopped for a missing expert, and how many steps were replayed.</summary>
    public (long Stops, long Steps) Stopped { get; private set; }

    // One step of the plan. When its experts are chosen on the device: until it ran to its end. Each time it stops, the experts of that block are brought and it goes on from the block's router.
    private async Task ReplayStepAsync(int pastLen)
    {
        _session.CheckStates();
        if (_stopping == null)
        {
            await _plan.ReplayAsync();
            // The device works on this step now, and the host has nothing to do until its token is there: it makes ready what the next step needs besides that token. What is written here takes effect behind the step just
            // submitted (writeBuffer keeps the queue's order), and the copies' targets are read when a replay is encoded. Not for a plan that may stop: it goes on with the same parameters.
            // Not behind the last row of the store either: there is no next step.
            if (_ahead && ((IRecordedStep)this).FitsAt(_session, pastLen + 1)) await MoveToAsync(pastLen + 1);
            return;
        }
        _routing!.Update(_session.Experts); int first = 0, entry = 0, stops = 0;
        try
        {
            while (true)
            {
                await _stopping.ReplayFromAsync(entry); int stopped = await _routing.SettleAsync(_session.Experts, first, _routers.Length, 1); if (stopped < 0) break;
                entry = _routers[stopped]; first = stopped + 1; stops++;
            }
        }
        catch { _session.LoseStates(); throw; }      // an expert could not be read: the blocks in front of the stop have the token in their states
        Stopped = (Stopped.Stops + stops, Stopped.Steps + 1);
    }

    IReadOnlyDictionary<string, Tensor> IRecordedRound.RecordedOutputs => _outputs;
    internal Task<string> TimedAsync() => _plan.ReplayTimedAsync();
    bool IRecordedRound.TakesTokens => _ple == null && _stopping == null;
    ArrayView1D<float, Stride1D.Dense> IRecordedRound.Input => _inputBuf.View;
    /// <summary>Runs the recording for <paramref name="tokens"/>, as many as it was made with, at <paramref name="pastLen"/>, and the cursor goes on by those that count. Its results are in <see cref="Outputs"/> and where the work behind it put them;
    /// nothing is waited for.</summary>
    public async Task ReplayAsync(float[]? tokens, int pastLen)
    {
        if (tokens == null && _ple != null) throw new NotSupportedException("this step needs its tokens on the host"); if (tokens != null && tokens.Length != _inputBuf.Length) throw new ArgumentException($"{tokens.Length} tokens for a recording of {_inputBuf.Length}"); if (_stopping != null) throw new NotSupportedException("rounds are not recorded with experts that come when they are asked for");
        _session.CheckStates(); var t1 = await PatchAllAsync(tokens, pastLen); await _plan.ReplayAsync(); LastReplayMs = System.Diagnostics.Stopwatch.GetElapsedTime(t1).TotalMilliseconds; LastSyncMs = 0;
        _session.SetGGUFDecodePastLen(pastLen + _moves);
    }

    public async Task<IReadOnlyDictionary<string, Tensor>> PatchAndReplayAsync(float tokenId, int pastLen)
    {
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync(pastLen);
        var t2 = System.Diagnostics.Stopwatch.GetTimestamp();
        await _accelerator.SynchronizeAsync();
        var t3 = System.Diagnostics.Stopwatch.GetTimestamp();
        LastReplayMs = System.Diagnostics.Stopwatch.GetElapsedTime(t1, t2).TotalMilliseconds;
        LastSyncMs = System.Diagnostics.Stopwatch.GetElapsedTime(t2, t3).TotalMilliseconds;
        _session.DecodeStepReplayed(pastLen);
        return _outputs;
    }

    /// <summary>
    /// Greedy decode ONE token with a SINGLE GPU round-trip: patch + replay (the plan's final
    /// dispatch is the folded argmax partial kernel) + read the partial pairs - the readback's own
    /// mapAsync fence orders after the replay, so no separate SynchronizeAsync is needed. Requires
    /// the capture to have been built with an argmax instance.
    /// </summary>
    public async Task<int> PatchAndDecodeGreedyAsync(float tokenId, int pastLen)
    {
        if (_argmax == null) throw new InvalidOperationException("capture was built without an argmax fold");
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync(pastLen);
        var t2 = System.Diagnostics.Stopwatch.GetTimestamp();
        int token = await _argmax.ReadPartialsAsync(_vocab);   // the ONLY per-token fence
        var t3 = System.Diagnostics.Stopwatch.GetTimestamp();
        LastReplayMs = System.Diagnostics.Stopwatch.GetElapsedTime(t1, t2).TotalMilliseconds;
        LastSyncMs = System.Diagnostics.Stopwatch.GetElapsedTime(t2, t3).TotalMilliseconds;
        _session.DecodeStepReplayed(pastLen);
        return token;
    }

    /// <summary>
    /// SAMPLED decode step with a SINGLE GPU round-trip: patch + replay + read the last-position
    /// logits to the host directly - the readback's own mapAsync fence orders after the replay (no
    /// separate SynchronizeAsync, no intermediate device copy). The caller applies repetition
    /// penalty / top-k / top-p on the returned array (the /ai-chat page path). ~vocab*4 bytes per
    /// token; the fence latency dominates, not the bytes.
    /// </summary>
    public async Task<float[]> PatchAndReadLogitsAsync(float tokenId, int pastLen)
    {
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync(pastLen);
        var t2 = System.Diagnostics.Stopwatch.GetTimestamp();
        // REUSED readback: CopyToHostAsync allocated a fresh vocab-sized array per token (~600KB x
        // 512 toks = 300MB of managed garbage per response; the Mono GC pauses landed inside the
        // decode fence on the /ai-chat page). Instead: mapAsync readback to a JS Uint8Array (the
        // per-token fence), then one JS-side Set into a pinned view of ONE reused float[] - zero
        // managed allocation per token, bytes cross into .NET exactly once.
        if (_logitsMb == null)
        {
            var c = (IContiguousArrayView)_lastLogitsView.BaseView;
            _logitsMb = c.Buffer as WebGPUMemoryBuffer
                ?? throw new InvalidOperationException("logits view is not backed by a WebGPU buffer");
            _logitsByteOfs = c.IndexInBytes;
            _logitsHost = new float[_vocab];
        }
        using (var u8 = await _logitsMb.CopyToHostUint8ArrayAsync(_logitsByteOfs, (long)_vocab * 4))   // the ONLY per-token fence
        using (var hv = new HeapView<float, Uint8Array>(_logitsHost!))
            hv.View.Set(u8);
        var logits = _logitsHost!;
        var t3 = System.Diagnostics.Stopwatch.GetTimestamp();
        LastReplayMs = System.Diagnostics.Stopwatch.GetElapsedTime(t1, t2).TotalMilliseconds;
        LastSyncMs = System.Diagnostics.Stopwatch.GetElapsedTime(t2, t3).TotalMilliseconds;
        _session.DecodeStepReplayed(pastLen);
        return logits;
    }

    /// <summary>
    /// SAMPLED decode step that leaves the logits ON THE DEVICE: patch + replay, no read. Returns the last
    /// position's logits view (vocab floats) for a device sampler (<see cref="Kernels.DeviceSampler"/>), whose
    /// one-int read is then the per-token fence instead of the ~vocab*4-byte logits read.
    /// </summary>
    public async Task<ArrayView1D<float, Stride1D.Dense>> PatchAndReplayKeepLogitsAsync(float tokenId, int pastLen)
    {
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync(pastLen);
        LastReplayMs = System.Diagnostics.Stopwatch.GetElapsedTime(t1, System.Diagnostics.Stopwatch.GetTimestamp()).TotalMilliseconds;
        LastSyncMs = 0;
        _session.DecodeStepReplayed(pastLen);
        return _lastLogitsView;
    }

    private bool _ahead = true;      // what depends on the cursor alone is made ready for the next step while the device works on this one
    private int _readyFor = -1;      // the cursor whose parameters the plan has

    /// <inheritdoc/>
    void IRecordedStep.BeginAnswer(bool ahead) { _readyFor = -1; _ahead = ahead; }

    // Only what comes from the token by way of the host keeps a step waiting for it: the rows of a per-layer table, and experts that are not on the device.
    bool IRecordedStep.CanRunAhead => _ple == null && _stopping == null;
    ArrayView1D<float, Stride1D.Dense> IRecordedStep.Input => _inputBuf.View;
    ArrayView1D<float, Stride1D.Dense> IRecordedStep.Logits => _lastLogitsView;
    async Task IRecordedStep.QueueAsync(float? tokenId, int pastLen)
    {
        if (_ple != null || _stopping != null) throw new NotSupportedException("this step needs its token on the host");
        _session.CheckStates();
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await _plan.ReplayAsync();      // submits what is pending first: the kernel that writes the token
        LastReplayMs = System.Diagnostics.Stopwatch.GetElapsedTime(t1).TotalMilliseconds; LastSyncMs = 0;
    }

    // Shared patch phase: input token + scalar bytes + slot arrays + copy destinations, with the
    // sub-phase diagnostics. Returns the end-of-patch timestamp.
    private Task<long> PatchAllAsync(float? tokenId, int pastLen) => PatchAllAsync(tokenId is { } token ? new[] { token } : null, pastLen);
    private async Task<long> PatchAllAsync(float[]? tokens, int pastLen)
    {
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        if (tokens != null)
        {
            _queue.WriteBuffer(_inputRawBuf, (ulong)_inputRawOfs, System.Runtime.InteropServices.MemoryMarshal.AsBytes(tokens.AsSpan()).ToArray());
            if (_ple != null)
                await _ple.FillAsync(_session.PleSource!, System.Array.ConvertAll(tokens, t => (int)t), pastLen, (view, rows) => { var (buf, at) = RawOf(view); _queue.WriteBuffer(buf, (ulong)at, rows); });
        }
        var ta = System.Diagnostics.Stopwatch.GetTimestamp();
        var (scalars, slots, copies) = await MoveToAsync(pastLen);
        var t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        LastPatchSplitMs = (System.Diagnostics.Stopwatch.GetElapsedTime(t0, ta).TotalMilliseconds, scalars, slots, copies);
        LastPatchMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0, t1).TotalMilliseconds;
        return t1;
    }

    // The plan's parameters for a step at this cursor, computed from the recorded ones and not from the last step's: a step that was made ready and never came does no harm. Nothing to do when they are there.
    private async Task<(double Scalars, double Slots, double Copies)> MoveToAsync(int pastLen)
    {
        if (_readyFor == pastLen) return default;
        _readyFor = -1;
        int dp = pastLen - _p0;
        var ta = System.Diagnostics.Stopwatch.GetTimestamp();

        foreach (var (snap, ofs, v0, slope) in _scalarPatches)
            _plan.PatchScalarInt(snap, ofs, v0 + slope * dp);
        var tb = System.Diagnostics.Stopwatch.GetTimestamp();

        // Slot templates are anchored at P0 - recompute absolutely (not incrementally) each call.
        // RAW queue.WriteBuffer (bytes built in the preallocated scratch) - see the field comment.
        foreach (var sp in _slotPatches)
        {
            if (sp.IsFloat)
            {
                var t = (float[])sp.Template;
                System.Buffer.BlockCopy(t, 0, sp.Scratch, 0, sp.Scratch.Length);
                for (int i = 0; i < sp.Indices.Length; i++)
                    BitConverter.GetBytes(t[sp.Indices[i]] + sp.Slopes[i] * dp).CopyTo(sp.Scratch, sp.Indices[i] * 4);
            }
            else
            {
                var t = (int[])sp.Template;
                System.Buffer.BlockCopy(t, 0, sp.Scratch, 0, sp.Scratch.Length);
                for (int i = 0; i < sp.Indices.Length; i++)
                    BitConverter.GetBytes((int)(t[sp.Indices[i]] + sp.Slopes[i] * dp)).CopyTo(sp.Scratch, sp.Indices[i] * 4);
            }
            _queue.WriteBuffer(sp.Buf, (ulong)sp.ByteOfs, sp.Scratch);
        }

        var tc = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_copyPatches.Count > 0)
        {
            for (int i = 0; i < _copyPatches.Count; i++)
                _copyOfsScratch[i] = _copyPatches[i].DstAtP0 + _copyPatches[i].Slope * dp;
            await _plan.PatchCopyDstOffsetsAsync(_copyEntryIdx, _copyOfsScratch);
        }

        _readyFor = pastLen;
        return (System.Diagnostics.Stopwatch.GetElapsedTime(ta, tb).TotalMilliseconds, System.Diagnostics.Stopwatch.GetElapsedTime(tb, tc).TotalMilliseconds, System.Diagnostics.Stopwatch.GetElapsedTime(tc).TotalMilliseconds);
    }

    public void Dispose()
    {
        try { _stopping?.Dispose(); } catch { }
        try { _plan.Dispose(); } catch { }
        try { _inputBuf.Dispose(); } catch { }
        try { _ple?.Dispose(); } catch { }
        // Only now: the plan's bind groups read these slots on every replay.
        try { _arena?.Dispose(); } catch { }
        _poolPins?.Dispose();
    }
}
