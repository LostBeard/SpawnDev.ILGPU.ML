using System.Buffers.Binary;
using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML;

/// <summary>A recorded decode step that is replayed for the tokens after it: <see cref="WebGPUDecodeCapture"/> in the browser, <see cref="CudaDecodeCapture"/> on CUDA.</summary>
internal interface IRecordedStep : IDisposable
{
    /// <summary>Whether the recording is right at the session's cursor.</summary>
    bool Fits(InferenceSession session);
    /// <summary>The answer of the step it was recorded with.</summary>
    IReadOnlyDictionary<string, Tensor> StepOutputs { get; }
    /// <summary>One token, chosen as the likeliest, with one wait for the device.</summary>
    Task<int> PatchAndDecodeGreedyAsync(float tokenId, int pastLen);
    /// <summary>One token; its logits stay on the device.</summary>
    Task<ArrayView1D<float, Stride1D.Dense>> PatchAndReplayKeepLogitsAsync(float tokenId, int pastLen);
    /// <summary>One token; its logits come to the host.</summary>
    Task<float[]> PatchAndReadLogitsAsync(float tokenId, int pastLen);
    /// <summary>An answer begins, or goes on with a new recording: other work may have changed what was made ready for a step that never came. <paramref name="ahead"/>: <see cref="Pipelines.GgufGenerator.StepsAhead"/>.</summary>
    void BeginAnswer(bool ahead) { }
    /// <summary>Whether a step can be queued before its token is known (<see cref="QueueAsync"/>).</summary>
    bool CanRunAhead => false;
    /// <summary>Queues the step at <paramref name="pastLen"/> and reads nothing. The session's cursor stays where it is: the caller moves it once the step counts (<see cref="InferenceSession.DecodeStepReplayed"/>).
    /// <paramref name="tokenId"/> null: a kernel queued before this call writes the token into <see cref="Input"/>.</summary>
    Task QueueAsync(float? tokenId, int pastLen) => throw new NotSupportedException("this recording cannot run ahead");
    /// <summary>Where the recorded step takes its token from: one number.</summary>
    ArrayView1D<float, Stride1D.Dense> Input => throw new NotSupportedException("this recording cannot run ahead");
    /// <summary>The last position's logits of the step that ran last.</summary>
    ArrayView1D<float, Stride1D.Dense> Logits => throw new NotSupportedException("this recording cannot run ahead");
    /// <summary>Whether the recording is right for a step at <paramref name="at"/>, which need not be the session's cursor.</summary>
    bool FitsAt(InferenceSession session, int at) => false;
    /// <summary>Launches and copies of the recording.</summary>
    int DispatchCount { get; }
    /// <summary>How many values, copy targets and buffers change from token to token.</summary>
    (int Scalars, int Copies, int Slots) PatchCounts { get; }
    /// <summary>What recording took, in ms.</summary>
    (double All, double Twins) MadeInMs { get; }
    /// <summary>Stops for a missing expert, and steps.</summary>
    (long Stops, long Steps) Stopped { get; }
    /// <summary>The last token's times in ms.</summary>
    double LastPatchMs { get; }
    /// <inheritdoc cref="LastPatchMs"/>
    double LastReplayMs { get; }
    /// <inheritdoc cref="LastPatchMs"/>
    double LastSyncMs { get; }
    /// <inheritdoc cref="LastPatchMs"/>
    (double Input, double Scalars, double Slots, double Copies) LastPatchSplitMs { get; }
}

/// <summary>
/// The decode step of a chat as a CUDA graph: recorded once, then replayed with one call a token instead of a launch for each of its several hundred kernels. MEASURED 2026-12-29 (RTX 4070, one token, the
/// same bits): Gemma 4 E2B 11.7 -> 6.7 ms, Gemma 3 4B 12.3 -> 10.1, Mistral 7B 15.1 -> 13.5.
/// <para>
/// A step differs from the next one in a few numbers that grow with the cursor: arguments of launches, targets of the K/V copies, parameter buffers. Which ones is found by recording the step at two neighbouring
/// cursors and comparing. Recording runs nothing on the device, so the finding is checked at two more cursors, one of them the last that the recording is to serve: a value that does not grow evenly up to there
/// (a rounded number of groups, another kernel for a longer context) makes the recording fail, and the chat goes on the ordinary way.
/// </para>
/// <para>
/// The attention's launch follows the length of the context. Here it gets the size it needs at the last cursor of the recording (<see cref="FusedAttentionKernel.RecordedKeys"/>); past that <see cref="Fits"/> is
/// false and the next step is recorded anew, for twice the length.
/// </para>
/// </summary>
internal sealed class CudaDecodeCapture : IRecordedStep, IRecordedRound
{
    /// <summary>The shortest context a recording serves, if the store is that long. Tests lower it.</summary>
    internal static int FirstKeys = 1024;
    /// <summary>GGUF_RECORD_STEPS=0 turns it off (the A/B).</summary>
    public static bool Enabled = Environment.GetEnvironmentVariable("GGUF_RECORD_STEPS") != "0";
    /// <summary>Why the last recording was not made; null when it was.</summary>
    public static string? LastRefusal { get; private set; }
    // The last refusal came from the state of the card and not from the model: a later answer may try again. Per flow: two engines may record one after the other.
    private static bool LastRefusalMayPass { get => _mayPass.Value?.Value ?? false; set { if (_mayPass.Value is { } box) box.Value = value; } }
    private static readonly AsyncLocal<System.Runtime.CompilerServices.StrongBox<bool>?> _mayPass = new();

    // `Wide`: the 8 bytes at that place are one number (an address, or an int whose neighbour stays), else 4 bytes are.
    private readonly record struct Change(int At, bool Wide, long First, long Slope);
    private sealed record LaunchChange(CudaGraphOperation Launch, Change[] Changes, byte[] Arguments);
    private sealed record SlotChange(ArrayView1D<int, Stride1D.Dense>? Ints, ArrayView1D<float, Stride1D.Dense>? Floats, int[]? Int, float[]? Float, (int At, long Slope)[] Changes);

    private readonly InferenceSession _session; private readonly CudaAccelerator _accelerator; private readonly int _p0, _keys, _vocab; private readonly int? _rotaryShift; private readonly GpuArgMax? _argmax; private int _moves = 1;      // tokens the cursor goes on by: 0 for drafts, which leave no rows
    private int Span => Math.Max(1, _moves);
    private readonly int _changing;      // parameter buffers that change from token to token
    private readonly CudaGraph _graph; private readonly CudaGraphExec _exec; private readonly LaunchChange[] _launches; private readonly (CudaGraphOperation Copy, long Slope)[] _copies; private readonly SlotChange[] _slots;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _input; private readonly PleStep? _ple; private readonly CaptureParamArena _arena; private readonly IDisposable _poolPins;
    private readonly SlotBlock[] _blocks;
    private readonly ArrayView1D<float, Stride1D.Dense> _logits; private int _ready = -1; private long _steps; private readonly UploadRing _ring;

    private CudaDecodeCapture(InferenceSession session, CudaAccelerator accelerator, int p0, int keys, Recording first, Found found, GpuArgMax? argmax, MemoryBuffer1D<float, Stride1D.Dense> input, PleStep? ple, CaptureParamArena arena,
        IDisposable poolPins, IReadOnlyDictionary<string, Tensor> answer)
    {
        (_session, _accelerator, _p0, _keys, _argmax, _input, _ple, _arena, _poolPins, StepOutputs) = (session, accelerator, p0, keys, argmax, input, ple, arena, poolPins, answer);
        (_graph, _logits, _vocab) = (first.Graph, first.Logits, first.Vocab); (_launches, _copies) = (found.Launches, found.Copies); (_blocks, _slots) = InBlocks(found.Slots); _changing = found.Slots.Length; _rotaryShift = session.RotaryShift(p0);
        _ring = new UploadRing(accelerator, 16 << 10, Math.Max(16, 4 * (_slots.Length + _blocks.Length + 2)));
        _exec = _graph.Instantiate(); RecordedOutputs = first.Outputs;
    }

    /// <summary>Where every replay leaves its outputs (<see cref="StepOutputs"/>: the first step's, which was run the ordinary way).</summary>
    public IReadOnlyDictionary<string, Tensor> RecordedOutputs { get; }

    public IReadOnlyDictionary<string, Tensor> StepOutputs { get; }
    public int DispatchCount => _graph.Operations.Count;
    /// <summary>Diagnostics (GGUFSPEED recorded): the recording itself.</summary>
    internal (CudaGraph Graph, CudaGraphExec Exec) Recorded => (_graph, _exec);
    public (int Scalars, int Copies, int Slots) PatchCounts => (_launches.Sum(l => l.Changes.Length), _copies.Length, _changing);
    public (double All, double Twins) MadeInMs { get; private set; }
    public (long Stops, long Steps) Stopped => (0, _steps);
    public double LastPatchMs { get; private set; }
    public double LastReplayMs { get; private set; }
    public double LastSyncMs { get; private set; }
    public (double Input, double Scalars, double Slots, double Copies) LastPatchSplitMs { get; private set; }
    private int _work;        // what a sparse attention had to do where this was recorded (WebGPUDecodeCapture.WorkOf)
    public bool Fits(InferenceSession session) => FitsTable(session) && session.DecodePastLen + Span <= _keys && _keys <= session.MappedTokens && WebGPUDecodeCapture.WorkOf(session, session.DecodePastLen) == _work && session.RotaryShift(session.DecodePastLen) == _rotaryShift;

    /// <summary>Whether a recording can start at the session's cursor: this driver can change a graph, and there is room for the cursors that are compared. A model may keep a state besides its K/V rows (Qwen3.5, LFM2):
    /// it is put back before every run of the step. A sparse attention must have as many blocks to read at these cursors.</summary>
    public static bool CanStart(InferenceSession session, int tokens = 1) => Enabled && session.Accelerator is CudaAccelerator && CudaStream.SupportsGraphCapture && CudaGraphExec.SupportsChanges
        && WebGPUDecodeCapture.StepIsAlike(session) && session.DecodePastLen is var at && at > 0 && at + 3 + tokens < session.DecodeCapacity
        && session.RotaryShift(at) is int shift && session.RotaryShift(at + 1) == shift && session.RotaryShift(at + 2) == shift
        && WebGPUDecodeCapture.WorkOf(session, at) == WebGPUDecodeCapture.WorkOf(session, at + 2);

    // What one recording has: its operations, and what the parameter buffers held at its cursor.
    private sealed class Recording
    {
        public required CudaGraph Graph; public required IReadOnlyDictionary<string, Tensor> Outputs; public ArrayView1D<float, Stride1D.Dense> Logits; public int Vocab;
        public readonly List<(ArrayView1D<int, Stride1D.Dense> View, int[] Data)> Ints = new(); public readonly List<(ArrayView1D<float, Stride1D.Dense> View, float[] Data)> Floats = new();
    }
    private sealed record Found(LaunchChange[] Launches, (CudaGraphOperation, long)[] Copies, SlotChange[] Slots);

    /// <summary>
    /// Runs the step at the session's cursor with <paramref name="tokenId"/> and records it. The cursor is one further afterwards and <see cref="StepOutputs"/> has the step's answer. Null (with
    /// <see cref="LastRefusal"/>) when it cannot be recorded; the session is then where it was.
    /// </summary>
    public static Task<CudaDecodeCapture?> TryCaptureAsync(InferenceSession session, float tokenId, GpuArgMax argmax) => TryCaptureAsync(session, new[] { tokenId }, argmax, session.RunDecodeStepAsync, null, 1);

    /// <summary>
    /// The same for other work at the cursor: <paramref name="run"/> gets the tokens as input_ids and is followed by <paramref name="behind"/>, both recorded. The cursor goes on by <paramref name="moves"/> tokens: as many as go in for a check step,
    /// none for drafts, which another session makes (<paramref name="beside"/>) over this one's K/V store. Replays: <see cref="ReplayAsync"/>, <see cref="RecordedOutputs"/>.
    /// </summary>
    internal static Task<CudaDecodeCapture?> TryCaptureAsync(InferenceSession session, float[] tokens, GpuArgMax? argmax, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> run, Action<Dictionary<string, Tensor>>? behind, int moves,
        InferenceSession? beside = null) => GraphExecutor.InCaptureTurnAsync(() => CaptureAsync(session, tokens, argmax, run, behind, moves, beside));

    /// <summary>
    /// <see cref="TryCaptureAsync(InferenceSession, float, GpuArgMax)"/> for a caller that goes on without a recording whatever is in its way: null after an error, too, with <paramref name="tries"/> told whether it may be asked again.
    /// </summary>
    internal static async Task<T?> OrNoneAsync<T>(Func<Task<T?>> record, RecordingTries tries) where T : class
    {
        _mayPass.Value = new(false);      // a new one: what the recording sets in there comes back, and no other flow has it
        try { var made = await record(); if (made == null) tries.Failed(forGood: !LastRefusalMayPass); return made; }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            tries.Failed(forGood: false); Console.WriteLine($"[capture] the step was not recorded: {e.GetType().Name}: {e.Message}. This answer goes on without a recording{(tries.Left ? "" : ", and so do the later ones")}."); return null;
        }
    }

    private static async Task<CudaDecodeCapture?> CaptureAsync(InferenceSession session, float[] tokens, GpuArgMax? argmax, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> run, Action<Dictionary<string, Tensor>>? behind, int moves,
        InferenceSession? beside)
    {
        int span = Math.Max(1, moves); LastRefusal = null; if (!CanStart(session, span)) return Refuse($"no recording at cursor {session.DecodePastLen}");
        if (session.HasVariables) return Refuse("the model carries variables");
        // With the token known beforehand the per-layer rows of Gemma 4 and Qwen4 are no data read back: asked with the step's rows in place.
        var clock = Stopwatch.StartNew(); var accelerator = (CudaAccelerator)session.Accelerator; int p0 = session.DecodePastLen, room = session.DecodeCapacity, keys = (int)Math.Min(room, Math.Max(FirstKeys, 2L * (p0 + span)));
        if (session.StoreGrows)
        {
            try { keys = Math.Min(keys, Math.Max(FirstKeys, p0 + span + 8192)); await session.RoomForAsync(keys); }      // a replay asks for nothing: all its cursors get their rows now, and experts do not give up more than that
            catch (Exception e) when (e is CudaException or InvalidOperationException) { Refuse($"no memory for {keys:N0} tokens of chat: {e.Message}"); LastRefusalMayPass = true; return null; }
        }
        var ple = session.PleSource is null or { Table: not null } || beside != null ? null : new PleStep(accelerator, Array.ConvertAll(tokens, t => (int)t)); session.PleStep = ple;
        if ((beside ?? session).DataDispatchedOperatorTypes is { Length: > 0 } data) { session.PleStep = null; ple?.Dispose(); return Refuse($"launches depend on data read back during the run ({string.Join(", ", data)})"); }
        var input = accelerator.Allocate1D(tokens);
        var inputs = new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, tokens.Length }, "input_ids") }; var recordings = new List<Recording>(); CudaDecodeCapture? made = null;

        bool cache = session.CacheShapeReadbacks, fold = GraphCompiler.ShapeSubgraphFoldEnabled, elide = GraphExecutor.ShapeInterpElideDispatch, validate = GraphExecutor.ShapeInterpValidate; long release = GraphExecutor.MaxPendingReleaseBytes;
        session.CacheShapeReadbacks = true; GraphCompiler.ShapeSubgraphFoldEnabled = true; GraphExecutor.ShapeInterpElideDispatch = true; GraphExecutor.ShapeInterpValidate = false; GraphExecutor.MaxPendingReleaseBytes = 64L << 20;
        FusedAttentionKernel.UseStableCaptureSlots = true; GraphExecutor.UseCaptureParamSlots = true; FusedAttentionKernel.RecordedKeys = keys;
        var arena = CaptureParamArena.BeginCaptureScope(accelerator); IDisposable pins = beside == null ? session.PinPools() : new Both(session.PinPools(), beside.PinPools()); var stream = (CudaStream)accelerator.CreateStream();
        var state = WebGPUDecodeCapture.StepState.Of(session); int work = WebGPUDecodeCapture.WorkOf(session, p0);      // copies of what the model keeps besides its K/V rows, as the step at p0 needs it
        try
        {
            Dictionary<string, Tensor> last = null!;
            // The state goes back before a run, never into a recording (it would be put back with every replay); a recorded step runs nothing, so there only the state's position has to be the cursor's.
            async Task StepAt(int at, bool recorded = false)
            {
                session.SetGGUFDecodePastLen(at); if (recorded) { session.ConvStateCache?.MovedTo(at); session.RecurrentState?.MovedTo(at); } else state?.PutBack(); last = await run(inputs); if (argmax != null) { var (logits, vocab) = LastLogits(last); argmax.DispatchPartials(logits, vocab); } behind?.Invoke(last);
            }
            // The prompt's rows and the copies of the state were made on the accelerator's own stream, and the recording's stream does not wait for that one. Behind the work of another engine on this accelerator they were not done yet, and the
            // step went on from an older state (wrong logits, 2026-12-29).
            await accelerator.SynchronizeAsync();
            using (accelerator.WithDefaultStream(stream))
            {
                if (await SteadyAsync(accelerator, () => StepAt(p0)) is { } unsteady) return Refuse(unsteady);

                async Task<Recording> RecordAsync(int at)
                {
                    var ints = new List<(ArrayView1D<int, Stride1D.Dense>, int[])>(); var floats = new List<(ArrayView1D<float, Stride1D.Dense>, float[])>();
                    CaptureParamArena.WhileRecording = (v, d) => ints.Add((v, (int[])d.Clone())); CaptureParamArena.FloatsWhileRecording = (v, d) => floats.Add((v, (float[])d.Clone()));
                    // ThreadLocal: Global forbids every thread of the process to allocate meanwhile, and an engine beside this one ended the process with it (Worf, 940MX, 2026-12-29). The recorded step stays on this thread, which EndCapture needs in both modes.
                    GraphExecutor.SuppressDrains = true; stream.BeginCapture(CudaStreamCaptureMode.ThreadLocal, keepOperations: true); BufferPool.CudaCaptureActive = true; CudaGraph graph;
                    try { await StepAt(at, true); graph = stream.EndCapture(); }
                    catch { try { stream.EndCapture().Dispose(); } catch { } throw; }      // takes the stream out of recording: the context is lost otherwise
                    finally { GraphExecutor.SuppressDrains = false; BufferPool.CudaCaptureActive = false; CaptureParamArena.WhileRecording = null; CaptureParamArena.FloatsWhileRecording = null; }
                    var r = new Recording { Graph = graph, Outputs = last }; (r.Logits, r.Vocab) = LastLogits(last); r.Ints.AddRange(ints); r.Floats.AddRange(floats); recordings.Add(r); return r;
                }
                WebGPUDecodeCapture.BeforeComparing?.Invoke();
                var a = await RecordAsync(p0); var found = Compare(a, await RecordAsync(p0 + 1));
                foreach (int at in new[] { p0 + 2, keys - span }.Distinct())
                    if (session.RotaryShift(at) == session.RotaryShift(p0) && WebGPUDecodeCapture.WorkOf(session, at) == work) Check(a, found, await RecordAsync(at), at - p0);
                foreach (var r in recordings.Skip(1)) r.Graph.Dispose(); recordings.RemoveRange(1, recordings.Count - 1);

                // The step itself, the ordinary way: recording ran nothing.
                await StepAt(p0); await accelerator.SynchronizeAsync(); session.SetGGUFDecodePastLen(p0 + moves);
                made = new CudaDecodeCapture(session, accelerator, p0, keys, a, found, argmax, input, ple, arena, pins, last) { _work = work, _moves = moves, _table = session.PleSource?.Table }; made._exec.Upload(stream); await stream.SynchronizeAsync();
            }
            made.MadeInMs = (clock.Elapsed.TotalMilliseconds, 0); return made;
        }
        catch (InvalidOperationException e) when (e is Uneven) { return Refuse(e.Message); }
        finally
        {
            CaptureParamArena.EndCaptureScope(); FusedAttentionKernel.UseStableCaptureSlots = false; GraphExecutor.UseCaptureParamSlots = false; FusedAttentionKernel.RecordedKeys = 0; session.PleStep = null;
            session.CacheShapeReadbacks = cache; GraphCompiler.ShapeSubgraphFoldEnabled = fold; GraphExecutor.ShapeInterpElideDispatch = elide; GraphExecutor.ShapeInterpValidate = validate; GraphExecutor.MaxPendingReleaseBytes = release;
            if (made == null)
            {
                session.SetGGUFDecodePastLen(p0); try { state?.PutBack(); await accelerator.SynchronizeAsync(); } catch { }
                foreach (var r in recordings) r.Graph.Dispose(); ple?.Dispose(); input.Dispose(); arena.Dispose(); pins.Dispose();
            }
            try { await accelerator.SynchronizeAsync(); } catch { }
            state?.Dispose(); stream.Dispose();
        }
        static CudaDecodeCapture? Refuse(string why) { LastRefusal = why; Console.WriteLine($"[CudaDecodeCapture] {why}: the chat goes on without a recording."); return null; }
    }

    private static (ArrayView1D<float, Stride1D.Dense> View, int Vocab) LastLogits(Dictionary<string, Tensor> outputs)
    {
        var t = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First(); int vocab = t.Shape[^1]; return (t.Data.SubView((long)(t.ElementCount / vocab - 1) * vocab, vocab), vocab);
    }

    // Runs the step until it makes no new objects of the accelerator: nothing may be allocated or loaded while a graph is recorded (the driver ends the process), and ILGPU's own collector must have nothing to unload then.
    // The same criterion as CudaGraphCapture's, which has the measurements behind it. Only the objects of this flow count: with speech or embeddings on the same accelerator meanwhile (BrainSpawn), everybody's would never stand still.
    private static async Task<string?> SteadyAsync(CudaAccelerator accelerator, Func<Task> step)
    {
        await step(); await accelerator.SynchronizeAsync(); BufferPool.ResetReclaimTrace(); int calm = 0; using var made = accelerator.WatchNewObjects();
        for (int i = 0; i < 12 && calm < 2; i++)
        {
            Collect(); int before = CudaGraphCapture.LiveCount(made);
            await step(); await accelerator.SynchronizeAsync(); Collect(); calm = CudaGraphCapture.LiveCount(made) <= before ? calm + 1 : 0;
        }
        if (BufferPool.ReclaimsWhileCapturing > 0) { LastRefusalMayPass = true; return "the card is too full to keep the step's buffers"; }
        return calm < 2 ? "the step makes new objects every time it runs" : null;
        static void Collect() { GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect(); }
    }

    internal sealed class Both(IDisposable a, IDisposable b) : IDisposable { public void Dispose() { a.Dispose(); b.Dispose(); } }

    private sealed class Uneven(string what) : InvalidOperationException(what);

    // The 8-byte places of two argument blocks that differ, as numbers that grow with the cursor.
    private static IEnumerable<Change> Differences(byte[] a, byte[] b)
    {
        for (int i = 0; i < a.Length; i += 8)
        {
            if (a.Length - i < 8) { if (a.Length - i >= 4) { if (Int(a, i) != Int(b, i)) yield return new(i, false, Int(a, i), (long)Int(b, i) - Int(a, i)); } continue; }
            int low = Int(a, i), low2 = Int(b, i), high = Int(a, i + 4), high2 = Int(b, i + 4);
            // The upper half stays: one 64-bit number that grows, or an int beside one that stays. Both add up the same way unless the int is negative, which no length or position is.
            if (high == high2) { if (low != low2) yield return new(i, true, Long(a, i), Long(b, i) - Long(a, i)); }
            else if (low == low2 || (uint)low2 >= (uint)low) { if (low != low2) yield return new(i, false, low, (long)low2 - low); yield return new(i + 4, false, high, (long)high2 - high); }
            else yield return new(i, true, Long(a, i), Long(b, i) - Long(a, i));       // a carry
        }
    }
    private static int Int(byte[] b, int at) => BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(at)); private static long Long(byte[] b, int at) => BinaryPrimitives.ReadInt64LittleEndian(b.AsSpan(at));
    private static void Set(byte[] arguments, Change[] changes, int steps)
    {
        foreach (var c in changes)
            if (c.Wide) BinaryPrimitives.WriteInt64LittleEndian(arguments.AsSpan(c.At), c.First + c.Slope * steps); else BinaryPrimitives.WriteInt32LittleEndian(arguments.AsSpan(c.At), (int)(c.First + c.Slope * steps));
    }

    private static void SameShape(Recording a, Recording b)
    {
        var (x, y) = (a.Graph.Operations, b.Graph.Operations); if (x.Count != y.Count) throw new Uneven($"{x.Count} operations at one cursor, {y.Count} at another");
        for (int i = 0; i < x.Count; i++)
            if (x[i].Kind != y[i].Kind || x[i].Kind == CudaGraphOperationKind.Launch && (!ReferenceEquals(x[i].Kernel, y[i].Kernel) || !x[i].GridDim.Equals(y[i].GridDim) || !x[i].GroupDim.Equals(y[i].GroupDim) || x[i].Arguments.Length != y[i].Arguments.Length
                    || x[i].DynamicSharedMemory != y[i].DynamicSharedMemory) || x[i].Kind != CudaGraphOperationKind.Launch && (x[i].Source != y[i].Source || x[i].LengthInBytes != y[i].LengthInBytes))
                throw new Uneven($"operation {i} ({x[i].Kind} {x[i].Kernel?.CompiledKernel.Name}) is another one at another cursor: {x[i].GridDim} and {y[i].GridDim} groups, {x[i].LengthInBytes} and {y[i].LengthInBytes} bytes");
        if (a.Ints.Count != b.Ints.Count || a.Floats.Count != b.Floats.Count || a.Ints.Zip(b.Ints).Any(p => p.First.Data.Length != p.Second.Data.Length) || a.Floats.Zip(b.Floats).Any(p => p.First.Data.Length != p.Second.Data.Length))
            throw new Uneven("other parameter buffers at another cursor");
    }

    private static Found Compare(Recording a, Recording b)
    {
        SameShape(a, b); var launches = new List<LaunchChange>(); var copies = new List<(CudaGraphOperation, long)>(); var slots = new List<SlotChange>(); var (x, y) = (a.Graph.Operations, b.Graph.Operations);
        for (int i = 0; i < x.Count; i++)
        {
            if (x[i].Kind == CudaGraphOperationKind.Launch) { var bytes = x[i].Arguments.ToArray(); var changes = Differences(bytes, y[i].Arguments.ToArray()).ToArray(); if (changes.Length > 0) launches.Add(new(x[i], changes, bytes)); }
            else if (x[i].Target != y[i].Target) copies.Add((x[i], y[i].Target - x[i].Target));
        }
        for (int i = 0; i < a.Ints.Count; i++)
        {
            var (p, q) = (a.Ints[i].Data, b.Ints[i].Data); var c = Enumerable.Range(0, p.Length).Where(k => p[k] != q[k]).Select(k => (k, (long)q[k] - p[k])).ToArray(); if (c.Length > 0) slots.Add(new(a.Ints[i].View, null, p, null, c));
        }
        for (int i = 0; i < a.Floats.Count; i++)
        {
            var (p, q) = (a.Floats[i].Data, b.Floats[i].Data); var c = Enumerable.Range(0, p.Length).Where(k => p[k] != q[k]).Select(k => (k, (long)q[k] - (long)p[k])).ToArray(); if (c.Length > 0) slots.Add(new(null, a.Floats[i].View, null, p, c));
        }
        return new(launches.ToArray(), copies.ToArray(), slots.ToArray());
    }

    // What the changes give `steps` further has to be what was recorded there, byte by byte.
    private static void Check(Recording a, Found found, Recording there, int steps)
    {
        SameShape(a, there); var changed = found.Launches.ToDictionary(l => l.Launch, l => l, ReferenceEqualityComparer.Instance); var moved = found.Copies.ToDictionary(c => (object)c.Item1, c => c.Item2, ReferenceEqualityComparer.Instance);
        for (int i = 0; i < a.Graph.Operations.Count; i++)
        {
            var o = a.Graph.Operations[i]; var want = there.Graph.Operations[i];
            if (o.Kind == CudaGraphOperationKind.Launch) { var bytes = o.Arguments.ToArray(); if (changed.TryGetValue(o, out var l)) Set(bytes, l.Changes, steps); if (!want.Arguments.Span.SequenceEqual(bytes)) throw new Uneven($"an argument of {o.Kernel?.CompiledKernel.Name} does not grow evenly up to {steps} tokens further"); }
            else if (o.Target + moved.GetValueOrDefault(o) * steps != want.Target) throw new Uneven($"a copy's target does not grow evenly up to {steps} tokens further");
        }
        var slots = found.Slots;
        for (int i = 0; i < a.Ints.Count; i++) { var d = slots.FirstOrDefault(s => ReferenceEquals(s.Int, a.Ints[i].Data)) is { } s ? At(s.Int!, s.Changes, steps) : a.Ints[i].Data; if (!d.AsSpan().SequenceEqual(there.Ints[i].Data)) throw new Uneven($"parameter buffer {i} does not grow evenly up to {steps} tokens further"); }
        for (int i = 0; i < a.Floats.Count; i++) { var d = slots.FirstOrDefault(s => ReferenceEquals(s.Float, a.Floats[i].Data)) is { } s ? At(s.Float!, s.Changes, steps) : a.Floats[i].Data; if (!d.AsSpan().SequenceEqual(there.Floats[i].Data)) throw new Uneven($"parameter buffer {i} (floats) does not grow evenly up to {steps} tokens further"); }
    }
    private static int[] At(int[] data, (int At, long Slope)[] changes, int steps) { var d = (int[])data.Clone(); foreach (var (at, slope) in changes) d[at] = (int)(data[at] + slope * steps); return d; }
    private static float[] At(float[] data, (int At, long Slope)[] changes, int steps) { var d = (float[])data.Clone(); foreach (var (at, slope) in changes) d[at] = data[at] + slope * steps; return d; }

    // The changes of the graph for a cursor. They count for the replays launched afterwards, so the next token's are made while the card works on this one.
    private void Prepare(int pastLen)
    {
        if (_ready == pastLen) return; int steps = pastLen - _p0; _ready = -1;
        foreach (var l in _launches) { Set(l.Arguments, l.Changes, steps); _exec.SetLaunch(l.Launch, l.Arguments); }
        foreach (var (copy, slope) in _copies) _exec.SetCopy(copy, copy.Target + slope * steps, copy.Source, copy.LengthInBytes);
        _ready = pastLen;
    }

    /// <summary>Runs the recording for <paramref name="tokens"/> at <paramref name="pastLen"/>, and the cursor goes on. Its results are in <see cref="RecordedOutputs"/> and where the work behind it put them; nothing is waited for.</summary>
    public async Task ReplayAsync(float[]? tokens, int pastLen) { await LaunchAsync(tokens, pastLen); _session.SetGGUFDecodePastLen(pastLen + _moves); }

    private Task LaunchAsync(float tokenId, int pastLen) => LaunchAsync(new[] { tokenId }, pastLen);
    bool IRecordedRound.TakesTokens => _ple == null;
    ArrayView1D<float, Stride1D.Dense> IRecordedRound.Input => _input.View;
    private async Task LaunchAsync(float[]? tokens, int pastLen)
    {
        if (tokens == null && _ple != null) throw new NotSupportedException("this step needs its tokens on the host"); if (tokens != null && tokens.Length != _input.Length) throw new ArgumentException($"{tokens.Length} tokens for a recording of {_input.Length}"); if (pastLen + Span > _keys) throw new InvalidOperationException($"the recorded step serves cursors below {_keys}, not {pastLen}");
        long t0 = Stopwatch.GetTimestamp(); _session.CheckStates(); Prepare(pastLen); long t1 = Stopwatch.GetTimestamp();
        if (tokens != null) Upload(tokens, _input.View); if (_ple != null) await _ple.FillAsync(_session.PleSource!, Array.ConvertAll(tokens!, t => (int)t), pastLen, (view, bytes) => _ring.Upload((CudaStream)_accelerator.DefaultStream, bytes, ((ArrayView<byte>)view.AsRawArrayView()).SubView(0, bytes.Length)));
        long t2 = Stopwatch.GetTimestamp(); MoveSlots(pastLen);
        long t3 = Stopwatch.GetTimestamp(); _exec.Launch((CudaStream)_accelerator.DefaultStream); _steps++;
        if (_moves == 1 && pastLen + 1 < _keys) Prepare(pastLen + 1); long t4 = Stopwatch.GetTimestamp();
        LastPatchSplitMs = (Ms(t1, t2), Ms(t0, t1), Ms(t2, t3), 0); LastPatchMs = Ms(t0, t3); LastReplayMs = Ms(t3, t4);
    }
    // Nothing here waits for the card: the values go through page-locked memory, behind the work queued so far.
    private void Upload<T>(T[] from, ArrayView1D<T, Stride1D.Dense> to) where T : unmanaged => _ring.Upload((CudaStream)_accelerator.DefaultStream, System.Runtime.InteropServices.MemoryMarshal.AsBytes(from.AsSpan()), ((ArrayView<T>)to.SubView(0, from.Length)).Cast<byte>());
    // Parameter buffers that lie in one buffer, near each other: what is in it from the first to the last of them, and what of it grows.
    private sealed record SlotBlock(ArrayView<int> View, int[] First, int[] Now, (int At, long Slope)[] Changes);
    /// <summary>The attention of every layer has a parameter buffer that grows with the cursor, 34 to 42 of them a token, all in one block (FusedAttentionKernel). One by one the card took about 0.3 ms for their copies. The rest of the block is written
    /// with them as it is, read from the device here, after the step at the first cursor.</summary>
    private static (SlotBlock[], SlotChange[]) InBlocks(SlotChange[] slots)
    {
        const int Most = 4096; var blocks = new List<SlotBlock>(); var alone = slots.Where(s => s.Ints == null).ToList();
        foreach (var group in slots.Where(s => s.Ints != null).GroupBy(s => ((IContiguousArrayView)s.Ints!.Value.BaseView).Buffer, ReferenceEqualityComparer.Instance))
        {
            static long At(SlotChange s) => ((IContiguousArrayView)s.Ints!.Value.BaseView).IndexInBytes / sizeof(int);
            long from = group.Min(At), to = group.Max(s => At(s) + s.Ints!.Value.Length); if (group.Count() == 1 || to - from > Most) { alone.AddRange(group); continue; }
            var view = ((MemoryBuffer)group.Key!).AsRawArrayView().Cast<int>().SubView(from, to - from); var now = new int[to - from]; view.CopyToCPU(now);
            blocks.Add(new(view, now, (int[])now.Clone(), group.SelectMany(s => s.Changes.Select(c => ((int)(At(s) - from) + c.At, c.Slope))).ToArray()));
            foreach (var s in group) foreach (var (at, _) in s.Changes) if (now[At(s) - from + at] != s.Int![at]) throw new Uneven("a parameter buffer does not hold what its step wrote");
        }
        return (blocks.ToArray(), alone.ToArray());
    }
    private void MoveSlots(int pastLen)
    {
        int steps = pastLen - _p0;
        foreach (var b in _blocks)
        {
            foreach (var (at, slope) in b.Changes) b.Now[at] = (int)(b.First[at] + slope * steps);
            _ring.Upload((CudaStream)_accelerator.DefaultStream, System.Runtime.InteropServices.MemoryMarshal.AsBytes(b.Now.AsSpan()), b.View.Cast<byte>());
        }
        foreach (var s in _slots) if (s.Ints is { } ints) Upload(At(s.Int!, s.Changes, steps), ints); else Upload(At(s.Float!, s.Changes, steps), s.Floats!.Value);
    }

    // A step ahead of its token (GgufGenerator.StepsAhead): not where the rows of a per-layer table come from the token by way of the host.
    bool IRecordedStep.CanRunAhead => RunsAhead && _ple == null && _moves == 1;
    ArrayView1D<float, Stride1D.Dense> IRecordedStep.Input => _input.View;
    ArrayView1D<float, Stride1D.Dense> IRecordedStep.Logits => _logits;
    private GGUF.PleDeviceTable? _table;      // see WebGPUDecodeCapture
    private bool FitsTable(InferenceSession session) => session.PleSource?.Table == _table && _table?.AskedFor != true;
    bool IRecordedStep.FitsAt(InferenceSession session, int at) => at + Span <= _keys && _keys <= session.MappedTokens && FitsTable(session) && at < session.DecodeCapacity && WebGPUDecodeCapture.StepIsAlike(session, at) && WebGPUDecodeCapture.WorkOf(session, at) == _work && session.RotaryShift(at) == _rotaryShift;
    Task IRecordedStep.QueueAsync(float? tokenId, int pastLen)
    {
        if (_ple != null || _moves != 1) throw new NotSupportedException("this step needs its token on the host"); if (pastLen + Span > _keys) throw new InvalidOperationException($"the recorded step serves cursors below {_keys}, not {pastLen}");
        long t0 = Stopwatch.GetTimestamp(); _session.CheckStates(); Prepare(pastLen); if (tokenId is { } token) Upload(new[] { token }, _input.View); MoveSlots(pastLen); long t1 = Stopwatch.GetTimestamp();
        _exec.Launch((CudaStream)_accelerator.DefaultStream); _steps++; if (pastLen + 1 < _keys) Prepare(pastLen + 1); LastPatchMs = Ms(t0, t1); LastReplayMs = Ms(t1, Stopwatch.GetTimestamp()); LastSyncMs = 0; return Task.CompletedTask;
    }
    /// <summary>A/B: false = no step is queued before its token was read (env GGUF_STEPS_AHEAD=0).</summary>
    internal static bool RunsAhead = Environment.GetEnvironmentVariable("GGUF_STEPS_AHEAD") != "0";

    private static double Ms(long from, long to) => Stopwatch.GetElapsedTime(from, to).TotalMilliseconds;

    public async Task<int> PatchAndDecodeGreedyAsync(float tokenId, int pastLen)
    {
        await LaunchAsync(tokenId, pastLen); long t = Stopwatch.GetTimestamp(); int token = await _argmax!.ReadPartialsAsync(_vocab); LastSyncMs = Ms(t, Stopwatch.GetTimestamp()); _session.DecodeStepReplayed(pastLen); return token;
    }
    public async Task<ArrayView1D<float, Stride1D.Dense>> PatchAndReplayKeepLogitsAsync(float tokenId, int pastLen) { await LaunchAsync(tokenId, pastLen); LastSyncMs = 0; _session.DecodeStepReplayed(pastLen); return _logits; }
    public async Task<float[]> PatchAndReadLogitsAsync(float tokenId, int pastLen)
    {
        await LaunchAsync(tokenId, pastLen); long t = Stopwatch.GetTimestamp(); await _accelerator.SynchronizeAsync(); var logits = _logits.GetAsArray1D(); LastSyncMs = Ms(t, Stopwatch.GetTimestamp()); _session.DecodeStepReplayed(pastLen); return logits;
    }

    public void Dispose() { _ring.Dispose(); _exec.Dispose(); _graph.Dispose(); _input.Dispose(); _ple?.Dispose(); _arena.Dispose(); _poolPins.Dispose(); }
}

/// <summary>Recorded work of a round of drafts, on CUDA or in the browser: the check of a few tokens, or the chain of drafts (InferenceSession.Drafter.cs).</summary>
internal interface IRecordedRound : IDisposable
{
    /// <summary>Whether the recording is right at the session's cursor.</summary>
    bool Fits(InferenceSession session);
    /// <summary>The answer of the run it was recorded with.</summary>
    IReadOnlyDictionary<string, Tensor> StepOutputs { get; }
    /// <summary>Where every replay leaves its outputs.</summary>
    IReadOnlyDictionary<string, Tensor> RecordedOutputs { get; }
    /// <summary>Runs the recording for <paramref name="tokens"/> at <paramref name="pastLen"/>, and the cursor goes on; nothing is waited for. Null: work queued before this call writes them into <see cref="Input"/>
    /// (<see cref="TakesTokens"/>).</summary>
    Task ReplayAsync(float[]? tokens, int pastLen);
    /// <summary>Whether the tokens may be known to the device alone: not where the rows of a per-layer table come from the tokens by way of the host.</summary>
    bool TakesTokens { get; }
    /// <summary>Where the recording takes its tokens from.</summary>
    ArrayView1D<float, Stride1D.Dense> Input { get; }

    /// <summary>Whether this kind of device records.</summary>
    static bool Serves(Accelerator accelerator) => accelerator is CudaAccelerator or global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator;
    /// <summary>Whether a recording of <paramref name="tokens"/> tokens can start at the session's cursor.</summary>
    static bool CanStart(InferenceSession session, int tokens = 1) => session.Accelerator is CudaAccelerator ? CudaDecodeCapture.CanStart(session, tokens) : session.Accelerator is global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator && WebGPUDecodeCapture.CanStart(session, tokens);
    /// <summary><see cref="CudaDecodeCapture.TryCaptureAsync(InferenceSession, float[], GpuArgMax, Func{Dictionary{string, Tensor}, Task{Dictionary{string, Tensor}}}, Action{Dictionary{string, Tensor}}, int, InferenceSession)"/>, or the same in the browser.</summary>
    static async Task<IRecordedRound?> TryCaptureAsync(InferenceSession session, float[] tokens, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> run, Action<Dictionary<string, Tensor>>? behind, int moves, InferenceSession? beside = null)
        => session.Accelerator is CudaAccelerator ? await CudaDecodeCapture.TryCaptureAsync(session, tokens, null, run, behind, moves, beside) : await WebGPUDecodeCapture.TryCaptureAsync(session, tokens, null, run, behind, moves, beside);
}

/// <summary>
/// Whether a step may be recorded (again). An error, or a card too full at the moment, ends it for the answer: with speech or embeddings on the same card that says nothing about the next one. The third such failure ends it for good, and so does
/// a model whose step cannot be recorded.
/// </summary>
internal sealed class RecordingTries
{
    private const int Most = 3;
    private int _failed; private bool _now = true;
    public bool May => _now && Left;
    public bool Left => _failed < Most;
    public void NewAnswer() => _now = true;
    public void Failed(bool forGood) { _now = false; _failed = forGood ? Most : _failed + 1; }
    public void Reset() { _failed = 0; _now = true; }
}
