using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.Operators;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// Reusable capture-once/replay-many wrapper around one <see cref="InferenceSession"/> at FIXED
/// input shapes: CUDA graphs on CUDA, dispatch plans on WebGPU (<see cref="WebGPUGraphCapture"/>),
/// transparent <c>RunAsync</c> fall-through everywhere else (and when capture fails). The
/// DepthEstimationPipeline proved the pattern (6s direct forward → ~300ms page estimates); this
/// class makes it one field + one call for the OTHER multi-model pipelines (SD-Turbo's CLIP/UNet/
/// VAE, and any future repeat-inference session) instead of a third inline copy of the dance.
/// Callers must keep input tensor SHAPES fixed across calls (contents are free to change); a shape
/// change throws - construct a new instance per shape.
/// </summary>
public sealed class SessionGraphCapture : IDisposable
{
    private readonly InferenceSession _session;
    private readonly Accelerator _accelerator;
    private CudaGraphCapture? _cuda;
    private WebGPUGraphCapture? _webGpu;
    private bool _captureAttempted;
    private bool _controlFlowObserved;
    private int _observedBodyRuns;
    private int[][]? _capturedShapes;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _ownedInputs = new();

    /// <summary>False disables capture entirely (plain RunAsync) - the per-pipeline opt-out.</summary>
    public bool Enabled { get; set; } = true;

    /// <summary>
    /// Refuse to capture graphs containing If/Loop/Scan. Default true.
    /// </summary>
    /// <remarks>
    /// ⚠️ The reason to keep this ON is that the failure it prevents is UNRECOVERABLE, not merely wrong:
    /// a device allocation inside a capture window is an uncatchable 0xC0000005 on CUDA and a HUNG DEVICE
    /// on WebGPU (DXGI_ERROR_DEVICE_HUNG - a TDR that resets the display driver, which is felt outside the
    /// process). No try/catch reaches either.
    ///
    /// It became liftable once SubgraphRunner started caching its compiled plans, because the allocation
    /// it guards against now happens on the FIRST execution - during capture's warm passes - instead of
    /// every execution. Verify per graph before trusting it: a body that allocates for some other reason
    /// still bites exactly as hard.
    /// </remarks>
    public static bool RefuseControlFlow { get; set; } = true;

    /// <summary>
    /// Per-instance override of <see cref="RefuseControlFlow"/>. Null follows the static default.
    /// </summary>
    /// <remarks>
    /// ⚠️ WHY PER INSTANCE. The refusal is a property of ONE graph - whether ITS subgraph bodies allocate
    /// per call - so a global switch is the wrong shape twice over: it cannot express "this graph is
    /// verified and that one is not", and flipping it for one pipeline silently changes every other
    /// pipeline in the process, including ones nobody has checked.
    /// <para>
    /// ⚠️ It also has to be a PROPERTY rather than an environment variable. The old opt-in was
    /// <c>ML_CF_CAPTURE=1</c>, which cannot work where it matters: environment variables do not reach the
    /// Blazor WASM runtime, so in a browser lane that switch was read as unset no matter what was exported
    /// - and the browser is the only place the refusal costs ~20x. MEASURED 2026-09-03: a run with
    /// <c>ML_CF_CAPTURE=1</c> exported still reported <c>refused: graph contains control flow (If)</c>.
    /// </para>
    /// </remarks>
    public bool? AllowControlFlow { get; set; }

    /// <summary>
    /// WebGPU: keep the forward's periodic drains in the recorded pass, so buffers released during it are recycled on a plain forward's
    /// schedule instead of every intermediate being pinned for the plan's lifetime. Null follows
    /// <see cref="WebGPUGraphCapture.KeepDrainsDuringCapture"/> (off). Ignored on CUDA (its capture already recycles).
    /// </summary>
    /// <remarks>
    /// Per instance for the same reason as <see cref="AllowControlFlow"/>: whether a graph replays right with drains is a property of that
    /// graph (ZipVoice's decoder does not), so it is verified and opted into per pipeline. MEASURED 2026-11-04 (Riker, AssistZ, RX 590):
    /// CLAP's audio tower captured without drains held +337 MB of storage and +4,437 buffers for the plan's lifetime.
    /// </remarks>
    public bool? KeepDrains { get; set; }

    /// <summary>WebGPU: the storage bytes the live capture added (pinned for the plan's life), measured around the capture; 0 before one or on CUDA.</summary>
    public long CapturePinnedBytes { get; private set; }

    /// <summary>
    /// WebGPU: a capture WITHOUT drains that pins more than this many bytes gets a warning in <see cref="CaptureStatus"/> and on the console. MEASURED
    /// 2026-12-08 (Lore, Chrome on an RTX 2060, SD 1.5's 768 x 768 ONNX UNet): replays without drains took 5.2-5.5 s, with drains 1.46 s (eager also 1.46 s):
    /// every intermediate pinned for the plan's life, and the driver paged. A warning, not a refusal: whether a graph replays right WITH drains is per graph
    /// (<see cref="KeepDrains"/>), so the fix is to verify it and opt in. Settable.
    /// </summary>
    public static long PinnedWarnBytes { get; set; } = 1L << 30;

    private string PinnedWarning()
    {
        if (_webGpu == null || (KeepDrains ?? WebGPUGraphCapture.KeepDrainsDuringCapture) || CapturePinnedBytes <= PinnedWarnBytes) return "";
        return $"; WARNING: captured without KeepDrains and {CapturePinnedBytes / 1048576} MiB of intermediates stay pinned for the plan's life: a graph this "
            + "size can replay several times slower than a plain forward in the browser (SD 1.5 768 UNet, 12-08: 5.2 s vs 1.46 s). Verify the graph replays "
            + "bit-identical with KeepDrains = true and opt in.";
    }

    public SessionGraphCapture(InferenceSession session, Accelerator accelerator)
    {
        _session = session;
        _accelerator = accelerator;
    }

    /// <summary>True once a capture is live (calls replay instead of a full graph walk).</summary>
    public bool IsCaptured => _cuda != null || _webGpu != null;

    /// <summary>WHY capture is or is not live, in words.</summary>
    /// <remarks>
    /// ⚠️ <see cref="IsCaptured"/> alone is a dead end when the answer is "false": there are five separate
    /// ways to get there - disabled by the caller, an ineligible backend, the control-flow refusal, a
    /// TryCapture that returned null, and a thrown capture - and they call for completely different work.
    /// MEASURED 2026-09-03: the ZipVoice decoder reported <c>capture LIVE: False</c> on WebGPU while
    /// costing 8.4 s per Euler step, of which the class docs put ~62% in per-node HOST work that a
    /// recorded plan skips. Knowing it was false cost a whole measurement cycle that knowing WHY would
    /// have saved. Two of those five reasons print nothing at all on their own.
    /// </remarks>
    public string CaptureStatus { get; private set; } = "not attempted";

    /// <summary>
    /// True when the last <see cref="RunAsync"/> returned a recorded graph's outputs (stable buffers the capture owns: do not return them). False when it
    /// ran the session directly (refused, observing, ineligible, disabled): those outputs are pool-rented like any <see cref="InferenceSession.RunAsync"/>
    /// result, so the caller hands them back with <see cref="InferenceSession.ReturnOutputs"/> once consumed, or each such call leaks one output set.
    /// </summary>
    public bool LastRunReplayed { get; private set; }

    /// <summary>
    /// The WebGPU replay's own split of the last frame - input copies, the single plan crossing, and the
    /// wait for GPU completion. Null on CUDA or before a capture is live.
    /// </summary>
    /// <remarks>
    /// Surfaced because without it a caller measuring a replayed frame can only see the total and has to
    /// GUESS which term dominates - and the terms are wildly different in kind: the plan call is one
    /// interop crossing, while the sync is a round trip through the JS event loop.
    /// </remarks>
    public (double InputCopyMs, double PlanCallMs, double SyncMs)? LastReplaySplit
        => _webGpu == null ? null
         : (_webGpu.LastInputCopyMs, _webGpu.LastPlanCallMs, _webGpu.LastSyncMs);

    /// <summary>
    /// Diagnostic (WebGPU, a live plan): one replay with GPU timestamps, GPU milliseconds by kernel label (JSON); null without a WebGPU plan. Where a model's GPU time goes,
    /// without the per-node syncs that swamp it in the browser. Needs the device's timestamp-query feature.
    /// </summary>
    public Task<string>? ProfileReplayAsync() => _webGpu?.ReplayTimedAsync();

    /// <summary>Number of GPU dispatches the captured WebGPU plan replays. 0 when no plan is live.</summary>
    public int DispatchCount => _webGpu?.DispatchCount ?? 0;

    /// <summary>
    /// Run the session: first eligible call captures (paying a few warm forwards), subsequent calls
    /// replay. Input tensor shapes must match the captured shapes exactly.
    /// </summary>
    public async Task<Dictionary<string, Tensor>> RunAsync(Dictionary<string, Tensor> inputs)
    {
        LastRunReplayed = false;
        bool eligible = Enabled
            && (_accelerator.AcceleratorType == AcceleratorType.Cuda
                || _accelerator.AcceleratorType == AcceleratorType.WebGPU);
        if (!eligible)
        {
            CaptureStatus = Enabled
                ? $"ineligible backend {_accelerator.AcceleratorType} (capture is CUDA and WebGPU only)"
                : "disabled by the caller";
            return await _session.RunAsync(inputs).ConfigureAwait(false);
        }

        var shapes = inputs.Values.Select(t => t.Shape).ToArray();
        // ⚠️ Only enforced when a capture is actually LIVE. The shapes are baked into a recorded graph, so
        // they matter to a replay and to nothing else - and a wrapper that never captured must behave
        // exactly like the plain session it is standing in for.
        //
        // This previously recorded the shapes on the FIRST call and enforced them forever, including when
        // capture had been refused and every call was a direct forward. ZipVoice's decoder is shaped by the
        // utterance length, so the second thing it said - being a different length - threw
        // "input shape changed after capture" from a wrapper that had captured nothing.
        if (_capturedShapes != null && IsCaptured)
        {
            if (shapes.Length != _capturedShapes.Length
                || shapes.Where((s, i) => !s.AsSpan().SequenceEqual(_capturedShapes[i])).Any())
                throw new InvalidOperationException(
                    "SessionGraphCapture: input shapes changed after capture - use one instance per fixed shape set.");
        }

        // 🔴 DROP A PLAN THE POOL HAS INVALIDATED. WebGPUGraphCapture records bind groups that reference
        // pooled intermediates. BufferPool reclaim (AllocateWithReclaim under VRAM pressure - and Whisper's
        // encoder is enough to trip it on a shared browser GPU) DESTROYS those buffers while this wrapper
        // still holds a "live" plan. ReplayAsync used to only LOG the mismatch and submit anyway, which
        // surfaces as "[Buffer (unlabeled)] used in submit while destroyed" on some graphs and as SILENT
        // garbage outputs on others.
        //
        // MEASURED on hands-free: after one Whisper transcription Silero's speech probability stuck at
        // ~0.02–0.05 with the input meter still moving on real speech (peakP never crossed the 0.5
        // threshold). A page refresh rebuilt the VAD capture and hearing returned. Dropping here forces a
        // recapture (or a direct forward) instead of a deaf endpointer until reload.
        if (_webGpu != null && _webGpu.InvalidatedByReclaim)
        {
            Console.WriteLine(
                $"[SessionGraphCapture] dropping WebGPU plan: BufferPool reclaim ×"
                + $"{Tensors.BufferPool.ReclaimFireCount - _webGpu.ReclaimGenerationAtCapture} since recording "
                + $"({Tensors.BufferPool.ReclaimFreedBytes / 1048576.0:F0} MiB freed this process) - "
                + "bind groups may reference destroyed buffers");
            try { _webGpu.Dispose(); } catch { }
            _webGpu = null;
            foreach (var b in _ownedInputs) { try { b.Dispose(); } catch { } }
            _ownedInputs.Clear();
            _capturedShapes = null;
            _captureAttempted = false;
            CaptureStatus = "dropped: BufferPool reclaim invalidated the recorded plan; will recapture";
        }

        if (!_captureAttempted)
        {
            _captureAttempted = true;

            // 🔴 Data-dependent dispatch (MoE routing) is refused for good: a replay would run the recorded input's experts for every later input.
            var dataDispatched = _session.DataDispatchedOperatorTypes;
            if (dataDispatched.Length > 0)
            {
                CaptureStatus = $"refused: dispatches depend on data read back during the run ({string.Join(", ", dataDispatched)}); "
                              + "a recorded plan cannot follow it";
                return await _session.RunAsync(inputs).ConfigureAwait(false);
            }

            // ⚠️ Control flow is refused HERE, for EVERY backend - not inside the CUDA path.
            //
            // If/Loop/Scan run their bodies through SubgraphRunner, which calls BuildExecutor on every
            // execution and allocates permanent buffers there. A device allocation inside a capture window
            // is fatal in a way no try/catch reaches: on CUDA a mid-capture cuMemAlloc is an uncatchable
            // 0xC0000005 (segfault, exit 139), and on WebGPU it HUNG THE GPU - DXGI_ERROR_DEVICE_HUNG, a
            // D3D12 TDR, reproducibly, which surfaces later as "device has been lost" on an innocent node.
            //
            // I first put this guard in CudaGraphCapture alone. That fixed CUDA and left WebGPU - the one
            // backend this project actually ships to - hanging the device instead. The eligibility decision
            // is made in this class, so the guard belongs in this class.
            bool refuseControlFlow = AllowControlFlow is bool allow ? !allow : RefuseControlFlow;
            bool hasControlFlow = _session.OperatorTypes.Any(o => o is "If" or "Loop" or "Scan");

            // ── Control flow: OBSERVE before deciding, when the caller has opted in ──────────────────
            //
            // ⚠️ The hazard is a device allocation inside the recording window, and MEASURED 2026-09-03 it
            // comes from EXECUTING A BODY there, not from an If existing. With the body removed, the same
            // ZipVoice decoder recorded 8,197 dispatches with no device hang and its steady-state Euler
            // step went 8,578 ms -> 147 ms (58x). A branch that is a single Constant is now written
            // directly and never reaches SubgraphRunner, so such a graph runs no body at all.
            //
            // "Runs no body" is a fact about this graph at these shapes, so it is MEASURED rather than
            // assumed: one direct forward with the counter zeroed, and capture is attempted on the next
            // call only if nothing ran. A body execution refuses permanently, exactly as before.
            //
            // ⚠️ THE CALLER OWES ONE THING THIS CANNOT CHECK: the branch choice must be a function of the
            // SHAPES, not of the data. A capture is bound to fixed input shapes, so a shape-determined
            // condition cannot change while the plan is valid - but a data-dependent one could flip on a
            // later call, and a replayed plan would not re-evaluate it. The output would then be confidently
            // wrong rather than broken. ZipVoice qualifies and it was checked, not assumed: every leaf of
            // its condition is an initializer or a Shape (tools/probe-control-flow.cs). Anything else must
            // leave AllowControlFlow alone.
            if (hasControlFlow && !refuseControlFlow && !_controlFlowObserved)
            {
                _controlFlowObserved = true;
                _captureAttempted = false;                 // decide on the NEXT call, once observed
                SubgraphRunner.ResetExecutionCount();
                var observed = await _session.RunAsync(inputs).ConfigureAwait(false);
                _observedBodyRuns = SubgraphRunner.ExecutionCount;
                if (_observedBodyRuns == 0)
                {
                    CaptureStatus = "observing: a full forward ran NO control-flow body, so recording is "
                                  + "safe; capture is attempted on the next call";
                }
                else
                {
                    _captureAttempted = true;              // permanent refusal, same as the old behaviour
                    CaptureStatus = $"refused: {_observedBodyRuns} control-flow body execution(s) in one "
                                  + "forward - a body allocates inside the recording window, which is "
                                  + "unrecoverable (0xC0000005 on CUDA, a hung device on WebGPU)";
                    Console.WriteLine($"[SessionGraphCapture] {_observedBodyRuns} control-flow body "
                        + "execution(s) observed; running direct forward.");
                }
                return observed;
            }

            if (refuseControlFlow && hasControlFlow)
            {
                var cf = string.Join(", ", _session.OperatorTypes.Where(o => o is "If" or "Loop" or "Scan"));
                CaptureStatus = $"refused: graph contains control flow ({cf}); "
                              + "set SessionGraphCapture.RefuseControlFlow = false to lift, after verifying "
                              + "the subgraph bodies do not allocate per call";
                Console.WriteLine($"[SessionGraphCapture] graph contains control flow ({cf}), whose subgraph "
                    + "executors allocate per call - a mid-capture allocation is unrecoverable on both CUDA "
                    + "and WebGPU; running direct forward.");
                return await _session.RunAsync(inputs).ConfigureAwait(false);
            }
            // The capture BINDS its input buffers into the recorded graph (CUDA graph nodes hold
            // device pointers; WebGPU plans hold GPUBuffer refs) - so the capture-pass inputs must
            // OUTLIVE the capture. Callers pass per-step transients (disposing one crashed cuMemFree
            // with 0xC0000005, SD-Turbo 2026-07-03), so this wrapper OWNS stable clones: copy the
            // caller's data in, capture against the clones; ReplayAsync copies every later call's
            // tensors into these same stable buffers.
            var stable = new Dictionary<string, Tensor>();
            foreach (var (name, t) in inputs)
            {
                var buf = _accelerator.Allocate1D<float>(Math.Max(1, t.ElementCount));
                _ownedInputs.Add(buf);
                if (t.ElementCount > 0)
                    await buf.View.SubView(0, t.ElementCount).CopyFromAsync(t.Data.SubView(0, t.ElementCount));
                stable[name] = new Tensor(buf.View.SubView(0, Math.Max(1, t.ElementCount)), (int[])t.Shape.Clone());
            }
            await _accelerator.SynchronizeAsync();
            // Set only by the catch below, so the outcome line further down can tell "a throw already
            // described this attempt" from "the previous call's status is still sitting there".
            bool statusWrittenByThrow = false;
            // The implicit-GEMM Conv owns scratch buffers it allocates on first use and grows: not something to run inside a recording window (a device allocation there is fatal on CUDA), and a
            // recorded WebGPU plan of it replayed 6x SLOWER than the direct run (SDTurbo_WebGPU_Capture_Replay: 85 s vs 14 s). Recording uses the direct convolution kernels, as it always did.
            // CUDA (12-08): NOT suspended. Its warm passes (CudaGraphCapture) run the forward before recording, so the GEMM paths' scratch is allocated and their kernels
            // loaded there, and the capture refuses to record while the warm passes still allocate. Suspending them made the replay a different computation from the
            // direct forward once fp32-weight convolutions took the tensor cores (Warm_MobileNetV2_DirectVsCapture: 1987 of 2000 values differed) and ran the
            // recording on the slower direct kernels.
            bool suspendGemm = _accelerator.AcceleratorType != AcceleratorType.Cuda;
            if (suspendGemm) Kernels.Conv2DGemm.SuspendCount++;
            try
            {
                if (_accelerator.AcceleratorType == AcceleratorType.Cuda)
                    // ⚠️ Hand DOWN the decision this class just made. The backend guard cannot see the
                    // per-instance opt-in or the observed body count, and without this it refused every
                    // control-flow graph regardless of what was observed here.
                    _cuda = await CudaGraphCapture.TryCaptureAsync(_session, stable, !refuseControlFlow)
                        .ConfigureAwait(false);
                else
                {
                    long storage0 = global::SpawnDev.ILGPU.WebGPU.WebGPUBufferAccounting.LiveStorageBytes;
                    _webGpu = await WebGPUGraphCapture.TryCaptureAsync(_session, stable, KeepDrains).ConfigureAwait(false);
                    CapturePinnedBytes = _webGpu != null ? Math.Max(0, global::SpawnDev.ILGPU.WebGPU.WebGPUBufferAccounting.LiveStorageBytes - storage0) : 0;
                }
            }
            catch (Exception ex)
            {
                // Capture is BEST-EFFORT: an over-VRAM model (pool reclaim is forbidden mid-capture)
                // or a capture-unsafe op must degrade to the direct forward, not fail generation.
                CaptureStatus = $"capture threw {ex.GetType().Name}: {ex.Message}";
                statusWrittenByThrow = true;
                Console.WriteLine($"[SessionGraphCapture] capture failed - running direct: {ex.Message}");
            }
            finally { if (suspendGemm) Kernels.Conv2DGemm.SuspendCount--; }

            // ⚠️ TryCapture returning NULL is the one outcome that prints nothing and throws nothing, so
            // without this the loudest signal for the commonest silent failure is no signal at all.
            //
            // 🔴 AND IT MUST NOT BE GATED ON THE SENTINEL. This used to read
            // `if (CaptureStatus == "not attempted")`, but the OBSERVE pass on the PREVIOUS call has
            // already replaced that sentinel with "capture is attempted on the next call" - so on the very
            // call that attempts the capture, the gate was false and the real outcome was never written.
            // The stale observe text then survived forever.
            //
            // MEASURED 2026-09-09, CUDA lane: `Pipeline_ZipVoice_CaptureReplayFidelity` reported
            // "observing ... capture is attempted on the next call" across FIVE capture-enabled decoder
            // calls, so the failure looked like a state machine stuck in observe. It was not: capture was
            // attempted every time and `TryCaptureAsync` returned null, silently. A status field that only
            // reports its FIRST outcome describes the wrong event for every call after it.
            if (!statusWrittenByThrow)
                CaptureStatus = IsCaptured
                    ? $"live on {_accelerator.AcceleratorType} ({DispatchCount} dispatches)" + PinnedWarning()
                    : $"TryCapture returned null on {_accelerator.AcceleratorType}: "
                    + (CudaGraphCapture.LastRefusalReason ?? "no reason recorded - the graph was ineligible "
                      + "to record and the backend left no explanation");
            if (IsCaptured && !statusWrittenByThrow && CaptureStatus.Contains("WARNING")) Console.WriteLine($"[SessionGraphCapture] {CaptureStatus}");
        }

        // Recorded only once a capture is live, so it describes a graph that actually exists.
        if (IsCaptured) _capturedShapes ??= shapes;
        if (_cuda != null) { var r = await _cuda.ReplayAsync(inputs).ConfigureAwait(false); LastRunReplayed = true; return r; }
        if (_webGpu != null) { var r = await _webGpu.ReplayAsync(inputs).ConfigureAwait(false); LastRunReplayed = true; return r; }
        return await _session.RunAsync(inputs).ConfigureAwait(false);   // capture unavailable - direct
    }

    public void Dispose()
    {
        _cuda?.Dispose(); _cuda = null;
        _webGpu?.Dispose(); _webGpu = null;
        foreach (var b in _ownedInputs) { try { b.Dispose(); } catch { } }
        _ownedInputs.Clear();
    }
}
