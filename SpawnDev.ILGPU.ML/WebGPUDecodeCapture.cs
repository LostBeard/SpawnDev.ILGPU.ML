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
public sealed class WebGPUDecodeCapture : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly InferenceSession _session;
    private readonly WebGPUDispatchPlan _plan;
    // The step's input: a one-float token buffer of the capture's own, rewritten on each replay; or, for a plan recorded with an embedding row
    // (TryCaptureAsync with a view), the caller's row itself, which this class never writes or frees (null here).
    private readonly MemoryBuffer1D<float, Stride1D.Dense>? _ownedInput;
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
    /// <summary>True for a plan recorded with an embedding row (<see cref="TryCaptureAsync(InferenceSession, ArrayView1D{float, Stride1D.Dense}, GpuArgMax?)"/>):
    /// it is replayed with the overloads that take only the cursor, after the caller has written the step's row into its view.</summary>
    public bool TakesEmbeddings { get; }

    private WebGPUDecodeCapture(Accelerator acc, InferenceSession session, WebGPUDispatchPlan plan,
        ArrayView1D<float, Stride1D.Dense> input, MemoryBuffer1D<float, Stride1D.Dense>? ownedInput, Dictionary<string, Tensor> inputDict,
        Dictionary<string, Tensor> outputs, int p0,
        List<(int, int, int, int)> scalarPatches, List<(int, double, double)> copyPatches, List<SlotPatch> slotPatches)
    {
        _accelerator = acc; _session = session; _plan = plan; _ownedInput = ownedInput; TakesEmbeddings = ownedInput == null;
        _inputDict = inputDict; _outputs = outputs; _p0 = p0;
        _scalarPatches = scalarPatches; _copyPatches = copyPatches; _slotPatches = slotPatches;
        _copyEntryIdx = copyPatches.Select(c => c.Item1).ToArray();
        _copyOfsScratch = new double[copyPatches.Count];
        _queue = ((WebGPUAccelerator)acc).NativeAccelerator.Queue
            ?? throw new InvalidOperationException("WebGPU queue unavailable");
        (_inputRawBuf, _inputRawOfs) = RawOf((IContiguousArrayView)input.BaseView);
    }

    /// <summary>
    /// Whether a capture can start at the session's cursor. Not at 0 for a model with state besides its K/V rows (short conv, Gated DeltaNet): a first token begins from zeros, no later one does. And not where a picture stands at the
    /// cursor or behind it: the plan holds the rotary position as the cursor plus a constant.
    /// </summary>
    internal static bool CanStart(InferenceSession session)
    {
        int at = session.DecodePastLen; bool state = session.ConvStateCache != null || session.RecurrentState != null;
        return (at > 0 || !state) && session.RotaryShift(at) is int shift && session.RotaryShift(at + 1) == shift && WorkOf(session, at) == WorkOf(session, at + 1);
    }
    // Which of a model's kinds of step the one at a cursor is: sparse attention has more to do once the context has more blocks than it keeps.
    private static int WorkOf(InferenceSession session, int at) => session.RecurrentState?.WorkAt(at + 1) ?? 0;
    /// <summary>Tests: runs when all passes of a capture are done and nothing is decided yet; what it throws makes the capture fail there.</summary>
    internal static Action? BeforeComparing { get; set; }
    /// <summary>Whether this plan's rotary positions are right at the session's cursor: the pictures before it move them as much as they did where the plan was recorded. Another context, with other pictures or none, needs a plan of
    /// its own.</summary>
    internal bool Fits(InferenceSession session) => session.RotaryShift(session.DecodePastLen) == _rotaryShift && WorkOf(session, session.DecodePastLen) == _work;
    private int? _rotaryShift; private int _work;
    private Operators.PleStep? _ple;      // where the plan takes the n-gram rows of its token from

    // What a session keeps besides its K/V rows, at one cursor: every run of a step moves it on, so a cursor that runs again needs it put back first.
    private sealed class StepState : IDisposable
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
    /// <paramref name="tokenId"/> as the step's input, then probe pastLen = P0+1 with the same token
    /// to discover the cursor-dependent patch points. On return the session cursor is at P0+1 and
    /// the CAPTURE PASS's logits (the step's real output) are in <see cref="Outputs"/> - the caller
    /// treats the capture exactly like a normal decode step and replays from the NEXT token on.
    /// NOTE: the P0+1 probe writes throwaway K/V into cache row P0+1; the first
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
    public static Task<WebGPUDecodeCapture?> TryCaptureAsync(InferenceSession session, float tokenId, GpuArgMax? argmax = null)
        => TryCaptureCoreAsync(session, tokenId, null, argmax);

    /// <summary>
    /// As <see cref="TryCaptureAsync(InferenceSession, float, GpuArgMax?)"/>, for a session whose step takes one embedding row instead of a token id
    /// (created with <c>acceptInputsEmbeds</c>): <paramref name="inputsEmbedsRow"/> is the caller's own view of one row, n_embd floats on this accelerator, and it
    /// IS the step's input (<c>inputs_embeds</c>, [1, 1, n_embd]). The capture records with the row the view holds when it is called (the step at the cursor,
    /// whose answer is <see cref="StepOutputs"/>). Each later step: write that step's row into the same view with a normal kernel, then call one of the
    /// overloads that take only the cursor (<see cref="PatchAndReplayAsync(int)"/>, <see cref="PatchAndReadLogitsAsync(int)"/>,
    /// <see cref="PatchAndDecodeGreedyAsync(int)"/>, <see cref="PatchAndReplayKeepLogitsAsync(int)"/>). The replay submits everything queued before it, so it reads
    /// the new row, and nothing goes through the host. The view must stay alive (and in the same place) as long as the capture; the capture never writes or frees it.
    /// </summary>
    /// <exception cref="NotSupportedException">The model needs its token ids besides the embeddings (per-layer n-gram rows: Qwen4, Gemma 4 E2B / E4B), or the
    /// session does not take <c>inputs_embeds</c>.</exception>
    public static Task<WebGPUDecodeCapture?> TryCaptureAsync(InferenceSession session, ArrayView1D<float, Stride1D.Dense> inputsEmbedsRow, GpuArgMax? argmax = null)
    {
        if (session.PleSource != null)
            throw new NotSupportedException("this model reads per-layer rows of its token ids besides the embeddings (Qwen4, Gemma 4 E2B / E4B): an embedding row alone cannot drive its step");
        if (!session.InputNames.Contains("inputs_embeds"))
            throw new NotSupportedException("the session does not take inputs_embeds: create it with acceptInputsEmbeds, or capture with a token id");
        if (inputsEmbedsRow.Length <= 0) throw new ArgumentException("the embedding row is empty", nameof(inputsEmbedsRow));
        return TryCaptureCoreAsync(session, 0f, inputsEmbedsRow, argmax);
    }

    private static async Task<WebGPUDecodeCapture?> TryCaptureCoreAsync(InferenceSession session, float tokenId, ArrayView1D<float, Stride1D.Dense>? embedsRow, GpuArgMax? argmax)
    {
        if (session.Accelerator is not WebGPUAccelerator webGpu) return null;
        // Qwen4: its n-gram rows depend on the tokens alone (said beforehand, the step reads nothing back for them), and its sparse attention works on the unfinished block too, so that every step is alike.
        var ple = session.PleSource == null ? null : new Operators.PleStep(webGpu, (int)tokenId); WebGPUDecodeCapture? made = null;
        var clock = System.Diagnostics.Stopwatch.StartNew(); session.PleStep = ple; Operators.BlockSelectOperator.EveryStepAlike = true; var routing = session.Routing; bool ahead = routing?.Ahead ?? false;
        try
        {
            made = await CaptureAsync(session, webGpu, tokenId, argmax, embedsRow);
            if (made != null) { made.MadeInMs = (clock.Elapsed.TotalMilliseconds, made.MadeInMs.Twins); made._ple = ple; made._work = WorkOf(session, made._p0); }
            return made;
        }
        finally { if (routing != null) { routing.Ahead = ahead; routing.BeforeRouter = null; routing.Restart(); } session.PleStep = null; Operators.BlockSelectOperator.EveryStepAlike = false; if (made == null) ple?.Dispose(); }
    }

    private static async Task<WebGPUDecodeCapture?> CaptureAsync(InferenceSession session, WebGPUAccelerator webGpu, float tokenId, GpuArgMax? argmax,
        ArrayView1D<float, Stride1D.Dense>? embedsRow)
    {
        Accelerator acc = webGpu;
        // A mixture of experts whose choice stays on the device: nothing in the step depends on what the host reads, and a missing expert stops it (WebGPUStoppablePlan).
        var routing = session.Routing; var routers = new List<int>(); if (routing != null) routing.Ahead = true;
        // 🔴 Data-dependent dispatch (MoE routing, Qwen4's PLE hash). The P0 / P0+1 diff below cannot see it: both probes run the SAME token, so the routing either
        // matches (the plan then keeps this token's experts for every later token) or differs (and is fitted as if it were linear in the cursor).
        var dataDispatched = session.DataDispatchedOperatorTypes;
        if (dataDispatched.Length > 0)
        {
            Console.WriteLine($"[capture] decode capture refused: dispatches depend on data read back during the run "
                + $"({string.Join(", ", dataDispatched)}); decoding directly.");
            return null;
        }
        if (Enumerable.Range(0, session.NodeCount).Any(i => session.GetNode(i).opType == "FusedAttention" && (session.NodeAttribute(i, "score_cap") ?? session.NodeAttribute(i, "max_alibi_bias") ?? session.NodeAttribute(i, "relative_extent")) != null))
        {
            Console.WriteLine("[capture] decode capture refused: attention with capped or relative scores works in passes whose size follows the context; decoding directly.");
            return null;
        }
        if (session.RecurrentState is { } kept && !kept.EveryStepIsAlike(session.HasPictures))
        {
            Console.WriteLine("[capture] decode capture refused: the model's steps are not alike (sparse attention with pictures in the context); decoding directly.");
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
        var poolPins = session.PinPools();   // see InferenceSession.PinPools; released below if no plan survives
        bool arenaHandedOff = false;

        // The step's input. A token id: a one-float buffer of the capture's own, rewritten on each replay. An embedding row: the caller's view itself
        // ([1, 1, n_embd], inputs_embeds), filled by the caller before each replay; the capture owns nothing there.
        var inputBuf = embedsRow == null ? acc.Allocate1D(new[] { tokenId }) : null;
        var inputView = embedsRow ?? inputBuf!.View;
        var inputDict = embedsRow != null
            ? new Dictionary<string, Tensor> { ["inputs_embeds"] = new Tensor(inputView, new[] { 1, 1, (int)inputView.Length }, "inputs_embeds") }
            : new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(inputView, new[] { 1, 1 }, "input_ids") };
        // Conv-state snapshots live out here so the finally can always release them (see the shift-register
        // note below).
        StepState? atP0 = null;   // state that step P0 must see
        StepState? atP1 = null;   // state after the ONE real P0 step
        WebGPUDispatchPlan? planA = null;
        try
        {
            // Conv-state (LFM2 / short-conv) is a SHIFT REGISTER: every decode step advances it, and unlike the
            // KV cache (which writes row pastLen and so is idempotent) re-running a cursor shifts it AGAIN. The
            // six probe/warm/capture steps below would leave replay starting from a six-times-corrupted history
            // (LFM2 decoded fluent but WRONG text - 2026-07-16). So each run at a given cursor is preceded by a
            // restore of the state that cursor must see, and capture exits with EXACTLY the one real step (the
            // Plan A capture pass) applied. Null / no-op for pure-attention models. The same holds for the recurrent
            // state of Gated DeltaNet blocks (Qwen3.5 / Qwen3-Next): a shift register and an accumulated state.
            atP0 = StepState.Of(session);

            // With the choice on the device the passes below may miss experts and compute nonsense. They are there for the arguments of their launches only: the caller's answer comes from an ordinary run at the end, and
            // the state is put back before each. The table of places is brought up to date now, so that nothing is written into it while the plan is recorded.
            if (routing != null) { routing.Update(session.Experts); routing.Restart(); await acc.SynchronizeAsync(); }

            async Task<Dictionary<string, Tensor>> StepAt(int p, bool suppress, StepState? restore = null)
            {
                restore?.PutBack();
                session.SetGGUFDecodePastLen(p);
                if (suppress) GraphExecutor.SuppressDrains = true;
                try { return await session.RunDecodeStepAsync(inputDict); }
                finally { GraphExecutor.SuppressDrains = false; }
            }

            // ── Plan A at P0: warm A (observer probe) + warm B (suppressed) + capture (snapshots on) ──
            var probeA = new SlotProbe(); probeA.Attach();
            await StepAt(p0, false); await acc.SynchronizeAsync();               // state entering == atP0
            SlotProbe.Detach();
            await StepAt(p0, true, atP0); await acc.SynchronizeAsync();

            // Last-position logits view of a step's outputs + the argmax fold: recorded INTO the
            // plan as its final dispatch (constant params - the logits tensor is stable, vocab
            // fixed), so replays carry their own argmax. Dispatched in BOTH captures (B's discarded)
            // to keep the A/B structural parity check exact.
            (ArrayView1D<float, Stride1D.Dense> View, int Vocab) LastLogits(Dictionary<string, Tensor> o)
            {
                var t = o.TryGetValue("logits", out var l) ? l : o.Values.First();
                int vocab = t.Shape[^1];
                int so = t.ElementCount / vocab;
                return (t.Data.SubView((long)(so - 1) * vocab, vocab), vocab);
            }

            Dictionary<string, Tensor> capOut;
            // Restore OUTSIDE the capture window: a restore issued while the plan is recording would be baked
            // INTO the plan, so every replay would reset the conv state to this snapshot and the history would
            // never advance (LFM2 collapses to "the the the the" - measured 2026-07-16). The plan must contain
            // ONLY the step's own commands.
            if (atP0 != null) { atP0.PutBack(); await acc.SynchronizeAsync(); }
            planA = webGpu.BeginDispatchCapture();
            planA.CaptureScalarSnapshots = true;
            try
            {
                // THE real step at P0 (its outputs are returned to the caller): the conv-state advance this
                // pass makes is the one the caller's cursor expects to survive capture.
                if (routing != null) routing.BeforeRouter = _ => routers.Add(planA.DispatchCount);
                capOut = await StepAt(p0, true);
                if (routing != null) routing.BeforeRouter = null;
                if (argmax != null) { var (lv, vc) = LastLogits(capOut); argmax.DispatchPartials(lv, vc); }
            }
            catch { webGpu.EndDispatchCapture(); throw; }   // planA: disposed below
            webGpu.EndDispatchCapture();
            await acc.SynchronizeAsync();
            atP1 = StepState.Of(session);   // == state after exactly one step at P0

            // ── Plan B at P0+1 (value probe only - discarded after the diff) ──
            var probeB = new SlotProbe(); probeB.Attach();
            await StepAt(p0 + 1, false); await acc.SynchronizeAsync();          // state entering == atP1
            SlotProbe.Detach();
            await StepAt(p0 + 1, true, atP1); await acc.SynchronizeAsync();

            // Same rule as Plan A: restore before recording starts, so Plan A and Plan B stay structurally
            // identical (the parity check below) and neither bakes a restore into the plan.
            if (atP1 != null) { atP1.PutBack(); await acc.SynchronizeAsync(); }
            var planB = webGpu.BeginDispatchCapture();
            planB.CaptureScalarSnapshots = true;
            try
            {
                var outB = await StepAt(p0 + 1, true);
                if (argmax != null) { var (lv, vc) = LastLogits(outB); argmax.DispatchPartials(lv, vc); }
            }
            catch { webGpu.EndDispatchCapture().Dispose(); throw; }
            webGpu.EndDispatchCapture();
            await acc.SynchronizeAsync();

            List<(int, int, int, int)> scalarPatches;
            List<(int, double, double)> copyPatches;
            List<SlotPatch> slotPatches;
            using (planB)
            {
                BeforeComparing?.Invoke();
                // Structural parity - a mismatch means the two captures took different graph paths
                // and NO diff is trustworthy. Fail loud.
                if (planA.DispatchCount != planB.DispatchCount
                    || planA.ScalarSnapshots.Count != planB.ScalarSnapshots.Count
                    || planA.CopyEntries.Count != planB.CopyEntries.Count)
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
                        $"ops {planA.DispatchCount}/{planB.DispatchCount}, " +
                        $"scalars {planA.ScalarSnapshots.Count}/{planB.ScalarSnapshots.Count}, " +
                        $"copies {planA.CopyEntries.Count}/{planB.CopyEntries.Count}. " +
                        $"Decoding directly; this session will not retry capture.");
                    return null;
                }

                // Scalar bytes: diff as 4-byte ints (all cursor-dependent scalars are ints - a
                // non-int-aligned diff throws).
                scalarPatches = new();
                for (int s = 0; s < planA.ScalarSnapshots.Count; s++)
                {
                    var (entryA, _, a) = planA.ScalarSnapshots[s];
                    var (entryB, _, b) = planB.ScalarSnapshots[s];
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

            // The P0+1 probe left stale slot/scalar values (for P0+1 with the SAME dummy relation) -
            // consistent with the FIRST PatchAndReplay being at pastLen P0+1, which rewrites all of
            // them anyway. Cursor: leave at P0+1 (the capture pass consumed the real token at P0).
            //
            // Conv and recurrent state are NOT self-correcting the way those are: the P0+1 probes advanced them past the
            // real cursor. The step below starts from the P0 state again and leaves the post-P0 one, so the first replay
            // (at P0+1) reads the true history - otherwise LFM2 decodes fluent but wrong text (2026-07-16).
            // 🔴 THE CAPTURE PASS'S OUTPUTS ARE NOT THIS STEP'S ANSWER ANY MORE. Plan B's passes ran at P0+1 (this token fed again) into the same pinned
            // buffers, so capOut now holds THEIR logits: what the model predicts after seeing the token twice. The generator took the capture step's token from
            // them, so every first answer after a load was decoded from a wrong second token (SmolLM2: "1" again, then "1111..."; Qwen2.5 survived by luck: its
            // repeated token predicted the same next word). MEASURED 2026-11-01: max |logit difference| from the direct step 8.9 (SmolLM2), 12.9 (Qwen2.5).
            // Re-run this step from the state it must see (conv-state: the P0 snapshot; it leaves the post-P0 state, as above) for the caller's answer.
            if (routing != null) { routing.Restart(); routing.Ahead = false; }      // an ordinary run again
            var stepOut = await StepAt(p0, false, atP0);
            await acc.SynchronizeAsync();
            session.SetGGUFDecodePastLen(p0 + 1);
            var cap = new WebGPUDecodeCapture(acc, session, planA, inputView, inputBuf, inputDict, capOut, p0,
                scalarPatches, copyPatches, slotPatches);
            cap._stepOutputs = stepOut;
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
                try { inputBuf?.Dispose(); } catch { }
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
            atP1?.Dispose();
        }
    }

    /// <summary>The plan's output tensors (stable: every <see cref="PatchAndReplayAsync"/> writes and returns them). After <see cref="TryCaptureAsync"/> they hold
    /// its last probe pass (P0+1), NOT the captured step's answer: that is <see cref="StepOutputs"/>.</summary>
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
    private async Task ReplayStepAsync()
    {
        _session.CheckStates();
        if (_stopping == null) { await _plan.ReplayAsync(); return; }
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

    public Task<IReadOnlyDictionary<string, Tensor>> PatchAndReplayAsync(float tokenId, int pastLen) => ReplayAtAsync(tokenId, pastLen);

    /// <summary>As <see cref="PatchAndReplayAsync(float, int)"/> for a plan recorded with an embedding row (<see cref="TakesEmbeddings"/>): patches the
    /// cursor only; the step's input is the row the caller wrote into its view before this call.</summary>
    public Task<IReadOnlyDictionary<string, Tensor>> PatchAndReplayAsync(int pastLen) => ReplayAtAsync(null, pastLen);

    private async Task<IReadOnlyDictionary<string, Tensor>> ReplayAtAsync(float? tokenId, int pastLen)
    {
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync();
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
    public Task<int> PatchAndDecodeGreedyAsync(float tokenId, int pastLen) => DecodeGreedyAtAsync(tokenId, pastLen);

    /// <summary>As <see cref="PatchAndDecodeGreedyAsync(float, int)"/> for a plan recorded with an embedding row (<see cref="TakesEmbeddings"/>): patches the
    /// cursor only.</summary>
    public Task<int> PatchAndDecodeGreedyAsync(int pastLen) => DecodeGreedyAtAsync(null, pastLen);

    private async Task<int> DecodeGreedyAtAsync(float? tokenId, int pastLen)
    {
        if (_argmax == null) throw new InvalidOperationException("capture was built without an argmax fold");
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync();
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
    public Task<float[]> PatchAndReadLogitsAsync(float tokenId, int pastLen) => ReadLogitsAtAsync(tokenId, pastLen);

    /// <summary>As <see cref="PatchAndReadLogitsAsync(float, int)"/> for a plan recorded with an embedding row (<see cref="TakesEmbeddings"/>): patches the
    /// cursor only.</summary>
    public Task<float[]> PatchAndReadLogitsAsync(int pastLen) => ReadLogitsAtAsync(null, pastLen);

    private async Task<float[]> ReadLogitsAtAsync(float? tokenId, int pastLen)
    {
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync();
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
    public Task<ArrayView1D<float, Stride1D.Dense>> PatchAndReplayKeepLogitsAsync(float tokenId, int pastLen) => ReplayKeepLogitsAtAsync(tokenId, pastLen);

    /// <summary>As <see cref="PatchAndReplayKeepLogitsAsync(float, int)"/> for a plan recorded with an embedding row (<see cref="TakesEmbeddings"/>): patches the
    /// cursor only.</summary>
    public Task<ArrayView1D<float, Stride1D.Dense>> PatchAndReplayKeepLogitsAsync(int pastLen) => ReplayKeepLogitsAtAsync(null, pastLen);

    private async Task<ArrayView1D<float, Stride1D.Dense>> ReplayKeepLogitsAtAsync(float? tokenId, int pastLen)
    {
        var t1 = await PatchAllAsync(tokenId, pastLen);
        await ReplayStepAsync();
        LastReplayMs = System.Diagnostics.Stopwatch.GetElapsedTime(t1, System.Diagnostics.Stopwatch.GetTimestamp()).TotalMilliseconds;
        LastSyncMs = 0;
        _session.DecodeStepReplayed(pastLen);
        return _lastLogitsView;
    }

    // Shared patch phase: input token (a token plan) + scalar bytes + slot arrays + copy destinations, with the
    // sub-phase diagnostics. Returns the end-of-patch timestamp. An embedding plan gets no token: its input is the
    // caller's row, already written by the time the replay is submitted.
    private async Task<long> PatchAllAsync(float? tokenId, int pastLen)
    {
        if (TakesEmbeddings && tokenId != null)
            throw new InvalidOperationException("this plan was recorded with an embedding row: write the step's row into its view and call the overload that takes only the cursor");
        if (!TakesEmbeddings && tokenId == null)
            throw new InvalidOperationException("this plan was recorded with a token id: pass the step's token");
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        int dp = pastLen - _p0;
        if (tokenId is float token)
        {
            _queue.WriteBuffer(_inputRawBuf, (ulong)_inputRawOfs, BitConverter.GetBytes(token));
            if (_ple != null)
                await _ple.FillAsync(_session.PleSource!, (int)token, pastLen, (view, rows) => { var (buf, at) = RawOf((IContiguousArrayView)view.BaseView); _queue.WriteBuffer(buf, (ulong)at, System.Runtime.InteropServices.MemoryMarshal.AsBytes(rows.AsSpan()).ToArray()); });
        }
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

        var t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        LastPatchSplitMs = (
            System.Diagnostics.Stopwatch.GetElapsedTime(t0, ta).TotalMilliseconds,
            System.Diagnostics.Stopwatch.GetElapsedTime(ta, tb).TotalMilliseconds,
            System.Diagnostics.Stopwatch.GetElapsedTime(tb, tc).TotalMilliseconds,
            System.Diagnostics.Stopwatch.GetElapsedTime(tc, t1).TotalMilliseconds);
        LastPatchMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0, t1).TotalMilliseconds;
        return t1;
    }

    public void Dispose()
    {
        try { _stopping?.Dispose(); } catch { }
        try { _plan.Dispose(); } catch { }
        try { _ownedInput?.Dispose(); } catch { }      // an embedding plan's row is the caller's
        try { _ple?.Dispose(); } catch { }
        // Only now: the plan's bind groups read these slots on every replay.
        try { _arena?.Dispose(); } catch { }
        _poolPins?.Dispose();
    }
}
