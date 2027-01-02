using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>Storage precision for graph ACTIVATION intermediates (weights are handled separately).
/// F32 = the default all-fp32 path. F16 = store eligible large float feature-maps as fp16 (half the held
/// GPU bytes); operators still compute fp32 (convert at boundaries). Extensible to bf16/fp8 as Geordi's
/// low-precision types land — add an enum value + a switch case in RunAsync's convert/rent.</summary>
public enum ActivationPrecision { F32, F16 }

/// <summary>
/// Executes a compiled graph on GPU.
/// Manages tensor allocation, operator dispatch, and buffer lifecycle.
/// Automatically detects and manages KV cache with TurboQuant compression
/// for autoregressive transformer models (GPT-2, Whisper decoder, etc.).
/// </summary>
public class GraphExecutor : IDisposable
{
    // ── Shape-value conversions for the per-node shape path ──
    // Plain loops, not LINQ: they run for every shape-carrying node of every forward, and under Blazor WASM AOT
    // LINQ over value types partly runs in the interpreter (SegmentedArrayBuilder<int> showed up interpreted in
    // the 2026-10-02 DAv3 CPU profile). Same arithmetic as the lambdas they replaced.
    private static int[] ToIntArray(float[] a) { var r = new int[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = (int)a[i]; return r; }
    private static int[] ToIntArray(long[] a) { var r = new int[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = (int)a[i]; return r; }
    private static long[] ToLongArray(float[] a) { var r = new long[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = (long)a[i]; return r; }
    private static int[] RoundToIntArray(float[] a) { var r = new int[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = (int)MathF.Round(a[i]); return r; }
    private static int[] RoundToAxes(float[] a, int rank) { var r = new int[a.Length]; for (int i = 0; i < a.Length; i++) { int v = (int)MathF.Round(a[i]); r[i] = v < 0 ? v + rank : v; } return r; }
    private static int[] ToAxes(long[] a, int rank) { var r = new int[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = (int)(a[i] < 0 ? a[i] + rank : a[i]); return r; }

    private readonly Accelerator _accelerator;
    private readonly CompiledGraph _graph;
    private readonly BufferPool _pool;
    private readonly Dictionary<string, Tensor> _weights;
    // Executor-owned buffers for CompiledGraph.OptimizerFoldedInitializers - see the constructor.
    private List<MemoryBuffer1D<float, Stride1D.Dense>>? _optimizerFoldedBuffers;
    private readonly Dictionary<string, float[]>? _constantValues;
    private readonly ElementWiseKernels _ew;

    // Per-RUN setup templates, precomputed ONCE from the fixed graph (_graph/_weights/_constantValues are all
    // readonly; recompile builds a NEW executor). RunAsync clones these instead of re-walking all ~1400 nodes
    // (refcount build) + a LINQ Constant scan + a node walk to strip stale constants on EVERY token — the
    // super-linear per-node CPU residual that forced multimodal prefill token-by-token. Built lazily.
    private Dictionary<string, int>? _baseRefCounts;       // node-input refcounts; graph OUTPUTS + WEIGHTS pinned to int.MaxValue

    /// <summary>Names a node produces that NOTHING reads - returned as soon as the node has run.</summary>
    /// <remarks>See where this is built: the refcount table cannot see them, so without this they leak.</remarks>
    private HashSet<string>? _deadOutputs;
    private Dictionary<string, float[]>? _cleanConstants;   // _constantValues with non-Constant-node outputs already stripped
    // The weights as a tensor-map template: RunAsyncCore copies it (a same-comparer Dictionary copy, no rehash) instead
    // of re-inserting every weight by name each forward. Rebuilt if the weight set ever changes size; the session
    // only writes weights while loading, and _baseRefCounts already assumes the weight set is fixed after the first run.
    private Dictionary<string, Tensor>? _baseTensors;
    private int _baseTensorsWeightCount = -1;
    // CUDA-graph capture: the full runtimeConstants snapshot from the last warm pass (UseCaptureParamSlots &&
    // !SuppressDrains). Seeded into the capture pass so it needs no readbacks yet elides identically to warm.
    private Dictionary<string, float[]>? _captureRuntimeSeed;

    /// <summary>
    /// Outputs whose VALUE depends, transitively, on the DATA of a graph input.
    /// </summary>
    /// <remarks>
    /// <para>
    /// 🔴 WHY THIS EXISTS. Two mechanisms in this executor turn a small tensor into a host-side constant and
    /// stop dispatching the node that produced it: the readback cache (<see cref="CacheShapeReadbacks"/>) and
    /// dispatch-elide (<see cref="ShapeInterpElideDispatch"/>). Both are correct for a SHAPE-derived value,
    /// which cannot change while the input shapes are fixed. Both are WRONG for a value derived from input
    /// DATA, which changes on every call.
    /// </para>
    /// <para>
    /// The readback cache tried to tell them apart empirically - "identical across two probe runs" - and that
    /// test is sound only when the two runs carry DIFFERENT data. A graph capture runs its warm passes with
    /// the SAME inputs (<c>WebGPUGraphCapture.TryCaptureAsync</c>: two warm forwards, then a recorded third),
    /// so under capture every data-derived value looks perfectly stable and is cached as a constant.
    /// </para>
    /// <para>
    /// MEASURED 2026-09-03 on ZipVoice's <c>fm_decoder</c>: the Euler timestep <c>t</c> is a rank-0 INPUT, so
    /// every node in the time-embedding chain has a &lt;=64-element output and is read back. Replaying the
    /// captured plan produced audio in which <b>all 73,216 samples differed</b> from the direct forward -
    /// fluent, confident, and a different utterance, because <c>t</c> was frozen at its capture-time value
    /// and the four Euler steps all integrated the same instant.
    /// </para>
    /// <para>
    /// ⚠️ <c>Shape</c> and <c>Size</c> BREAK the taint: they read their input's shape, never its data. That is
    /// what keeps the whole shape-interpreter fast path alive - the entire Shape/Gather/Concat family stays
    /// eligible - and it is sound here because a capture is already bound to fixed input shapes
    /// (<c>SessionGraphCapture.RunAsync</c> throws if they change).
    /// </para>
    /// </remarks>
    private HashSet<string>? _inputTaintedOutputs;

    /// <summary>
    /// Run each INPUT-INDEPENDENT node once per executor and reuse its result on every later forward. True by default.
    /// </summary>
    /// <remarks>
    /// <para>
    /// An executor is compiled for fixed input shapes, so a node whose value depends only on those shapes and on
    /// constants - never on the input DATA (the complement of <see cref="_inputTaintedOutputs"/>) - computes the
    /// same thing on every forward: RoPE position and frequency tables, camera-decoder constants, and the whole
    /// shape-plumbing subgraph (Shape/Gather/Unsqueeze/Concat/Cast...). This is the constant folding
    /// ONNX Runtime's graph optimizer does. MEASURED 2026-09-30: 1,678 of DAv3 Small's 2,607 nodes are
    /// input-independent, executed every forward at ~100 us of host time each.
    /// </para>
    /// <para>
    /// The GPU still computes them - on the first forward, as always. The executor then keeps only the FRONTIER
    /// (the folded outputs a non-folded node consumes) in executor-owned buffers (one GPU-to-GPU copy each, once),
    /// plus the host values the shape interpreter produced for folded outputs. Later forwards bind those, skip
    /// every folded node, and still release the inputs a folded node would have consumed (a Shape reads a data
    /// tensor that must go back to the pool on time).
    /// </para>
    /// <para>
    /// ⚠️ Plain forwards only: never under capture (the plan records what actually ran), never with fp16
    /// activations (the frontier would be half tensors), never with decode-time state (KV caches, conv state).
    /// Random, control-flow and Sequence ops never fold, and neither does anything downstream of them.
    /// </para>
    /// </remarks>
    public static bool FoldInputIndependentNodes = true;
    private bool[]? _foldNode;                                // per node index: skipped on a warm forward
    // The node indices a WARM forward visits: every non-folded node, plus the folded nodes that consume a VARYING
    // input (Shape/Size fold on a varying input - and may be its last consumer, so their release must still run).
    // Every other folded node is skipped without a loop iteration: its inputs are fold results, weights or constants,
    // none of which a warm forward holds in the pool, so its release is a no-op. DAv3: 2,524 nodes -> ~850 visited.
    private int[]? _foldWarmOrder;
    private int _foldWarmSkipped;                             // folded nodes _foldWarmOrder leaves out

    /// <summary>
    /// A warm folded forward visits only <see cref="_foldWarmOrder"/> instead of walking every folded node (~4 us of
    /// interpreted bookkeeping each in a browser; DAv3 has 1,678). On by default; the switch exists so a test can
    /// prove the skip changes nothing - outputs bit-identical, the same bytes released.
    /// </summary>
    public static bool FoldWarmSkipFolded = true;

    /// <summary>
    /// DIAGNOSTIC ABLATION - OUTPUTS ARE GARBAGE WHILE SET. Skips every operator's ExecuteAsync and keeps everything
    /// else the executor does per node (input gather, shape resolution, rent, release, drains). The time of a forward
    /// with this set is the executor's own bookkeeping, measured WITHOUT per-node profiling marks - which in a browser
    /// cost more than the bookkeeping they try to time. Off by default; never set it outside a measurement.
    /// </summary>
    public static bool DiagSkipOperatorExecute;

    /// <summary>
    /// DIAGNOSTIC - null (off) by default. When set, every executed node appends one line naming the buffers its input and
    /// output tensors are bound to (buffer identity, element offset, length): exactly what a WebGPU bind group is keyed on.
    /// Diff two warm forwards' logs to find the nodes whose bindings change from one forward to the next - each such
    /// change is a bind-group cache MISS (and a createBindGroup) on WebGPU, every frame.
    /// </summary>
    public static List<string>? DiagBindingLog;

    static void LogBindings(int nodeIdx, CompiledNode node, Tensor?[] ins, Tensor?[] outs)
    {
        static string B(Tensor? t) => t == null || !t.Data.IsValid ? "-"
            : $"{System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(((IArrayView)t.Data).Buffer):x}@{((IContiguousArrayView)t.Data.BaseView).IndexInBytes / 4}+{t.Data.Length}";
        DiagBindingLog!.Add($"{nodeIdx} {node.OpType} {(node.OutputNames.Length > 0 ? node.OutputNames[0] : "")} | in {string.Join(" ", ins.Select(B))} | out {string.Join(" ", outs.Select(B))}");
    }
    private HashSet<string>? _foldFrontier;                   // folded outputs a non-folded node consumes
    private Dictionary<string, Tensor>? _foldTensors;         // executor-owned copies of the frontier tensors
    private List<MemoryBuffer1D<float, Stride1D.Dense>>? _foldBuffers;   // ...and the buffers behind them
    private List<MemoryBuffer1D<float, Stride1D.Dense>>? _foldPendingBuffers; // a recording forward's copies, until committed
    private Dictionary<string, float[]>? _foldValues;         // runtimeConstants of folded outputs
    private Dictionary<string, float[]>? _foldInterp;         // shapeInterpVals of folded outputs
    private bool _foldReady, _foldDisabled;
    private string? _foldInputSig;                            // the input shapes the fold was recorded at

    /// <summary>DIAGNOSTIC: nodes the most recent RunAsync skipped because their folded result was reused.</summary>
    public static int LastRunFoldedNodes;
    /// <summary>DIAGNOSTIC: of <see cref="LastRunFoldedNodes"/>, those a warm forward still VISITED to release a varying
    /// input (see <see cref="_foldWarmOrder"/>). The rest were skipped without a loop iteration.</summary>
    public static int LastRunFoldedVisited;
    /// <summary>DIAGNOSTIC: why the most recent RunAsync did or did not fold (see FoldInputIndependentNodes).</summary>
    public static string LastRunFoldState = "";
    private string? _foldAbortReason;

    /// <summary>DIAGNOSTIC (filled only while <see cref="OpProfile"/> is set): host ms of the node loop by phase, named by
    /// <see cref="OpPhaseNames"/>. Executed nodes: 0 prelude + shape interpreter, 1 input gather, 2 runtime shape
    /// resolution, 3 output rent, 4 op context + decode intercepts, 7 the operator's ExecuteAsync (its own host work
    /// plus the backend's dispatch CPU), 5 small-output readback checks, 8 input/dead-output releases, 9 op log + drain
    /// point. Folded nodes (input-independent, bound from the fold): 6, all of it.</summary>
    public static readonly double[] OpPhaseMs = new double[10];

    /// <summary>Names of the <see cref="OpPhaseMs"/> slots, by index.</summary>
    public static readonly string[] OpPhaseNames =
    {
        "prelude", "inputs", "shapes", "rent", "context", "readbackChecks", "folded", "execute", "release", "drain",
    };

    /// <summary>Ops never folded (nondeterministic, control flow, host sequences) - nor anything downstream of them.</summary>
    private static readonly HashSet<string> NeverFoldOps = new(StringComparer.Ordinal)
    {
        "Constant", "RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike", "Multinomial", "Bernoulli",
        "Dropout", "If", "Loop", "Scan", "SequenceConstruct", "SequenceEmpty", "SequenceAt", "SequenceInsert",
        "SequenceErase", "SequenceLength", "SplitToSequence", "ConcatFromSequence", "Optional", "OptionalGetElement",
        "OptionalHasElement", "SequenceMap",
    };

    /// <summary>Ops whose outputs may hold more than predicted: an empty prediction does not say there is nothing to do (a Loop whose state begins empty and grows).</summary>
    private static readonly HashSet<string> RunDecidesSize = new(StringComparer.Ordinal) { "If", "Loop", "Scan", "SequenceAt", "ConcatFromSequence", "OptionalGetElement" };

    /// <summary>Ops whose output SIZE is their input's data, whatever the shapes (see <see cref="BuildFoldSet"/>).</summary>
    private static readonly HashSet<string> DataShapedOps = new(StringComparer.Ordinal)
    {
        "NonZero", "NonMaxSuppression", "Unique", "Compress",
    };

    /// <summary>
    /// Whether <paramref name="n"/>'s output shape can differ between forwards of one executor (fixed input shapes): it is
    /// data-shaped, it reads a shape-driving VALUE (a <see cref="HostValueInputSlots"/> slot) that varies, or one of its
    /// inputs already has a varying shape.
    /// </summary>
    private static bool OutputShapeMayVary(CompiledNode n, HashSet<string> varyingValues, HashSet<string> varyingShapes)
    {
        if (DataShapedOps.Contains(n.OpType)) return true;
        foreach (var inp in n.InputNames)
            if (!string.IsNullOrEmpty(inp) && varyingShapes.Contains(inp)) return true;
        if (HostValueInputSlots.TryGetValue(n.OpType, out var slots))
            foreach (var s in slots)
                if (s < n.InputNames.Length && !string.IsNullOrEmpty(n.InputNames[s]) && varyingValues.Contains(n.InputNames[s]))
                    return true;
        return false;
    }

    /// <summary>Builds <see cref="_foldNode"/> and <see cref="_foldFrontier"/> from the input-taint set.</summary>
    private void BuildFoldSet(HashSet<string> tainted, HashSet<string> graphOutputs)
    {
        var nodes = _graph.Nodes;
        var fold = new bool[nodes.Length];
        // Values that may differ between forwards: input-tainted, or produced by a node that is not folded.
        var varying = new HashSet<string>(tainted, StringComparer.Ordinal);
        // 🔴 TENSORS WHOSE SHAPE VARIES AT FIXED INPUT SHAPES. "An executor has fixed shapes" holds for the INPUTS only.
        // An op whose output shape is set by a VALUE (Reshape's target, Expand's shape, Range's limits, ConstantOfShape -
        // the host-value slots) makes a data-dependent shape when that value varies, and so does an op whose output size
        // is its data (NonZero). Everything shaped from such a tensor varies too. A Shape/Size of one is NOT fixed, so it
        // must not fold. MEASURED 2026-10-12, Kokoro: its vocoder length is set by the predicted durations, i.e. by the
        // text; two sentences of the same token count share an executor, and the fold handed the second one the first
        // one's length (87,000 for 87,600) - the vocoder's Pad then ran rank-3 pads on a rank-2 tensor, a CUDA illegal
        // address (Vertex, after one turn). Test: Pipeline_Kokoro_SameTokenCount_DifferentSentence_MatchesAFreshPipeline.
        var shapeVarying = new HashSet<string>(StringComparer.Ordinal);
        var foldedOutputs = new HashSet<string>(StringComparer.Ordinal);
        int count = 0;
        var consumesVarying = new bool[nodes.Length];
        for (int i = 0; i < nodes.Length; i++)
        {
            var n = nodes[i];
            foreach (var inp in n.InputNames)
                if (!string.IsNullOrEmpty(inp) && varying.Contains(inp)) { consumesVarying[i] = true; break; }
            if (OutputShapeMayVary(n, varying, shapeVarying))
                foreach (var o in n.OutputNames)
                    if (!string.IsNullOrEmpty(o)) shapeVarying.Add(o);
            // A Constant always runs (it is free) and its value never varies, so it neither folds nor blocks.
            if (n.OpType == "Constant") continue;
            bool ok = !NeverFoldOps.Contains(n.OpType) && n.OutputNames.Length > 0;
            if (ok && n.OpType is ("Shape" or "Size"))
            {
                // Shape/Size read the shape, never the data: they fold exactly when that shape is fixed.
                if (n.InputNames.Length > 0 && !string.IsNullOrEmpty(n.InputNames[0]) && shapeVarying.Contains(n.InputNames[0]))
                    ok = false;
            }
            else if (ok)
                foreach (var inp in n.InputNames)
                    if (!string.IsNullOrEmpty(inp) && varying.Contains(inp)) { ok = false; break; }
            if (ok)
                foreach (var o in n.OutputNames)
                    if (!string.IsNullOrEmpty(o) && graphOutputs.Contains(o)) { ok = false; break; }
            fold[i] = ok;
            foreach (var o in n.OutputNames)
            {
                if (string.IsNullOrEmpty(o)) continue;
                if (ok) foldedOutputs.Add(o); else varying.Add(o);
            }
            if (ok) count++;
        }
        if (count == 0) { _foldNode = null; _foldFrontier = null; _foldWarmOrder = null; _foldWarmSkipped = 0; return; }
        var frontier = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Length; i++)
        {
            if (fold[i]) continue;
            foreach (var inp in nodes[i].InputNames)
                if (!string.IsNullOrEmpty(inp) && foldedOutputs.Contains(inp)) frontier.Add(inp);
        }
        _foldNode = fold;
        _foldFrontier = frontier;
        var order = new List<int>(nodes.Length - count + 16);
        for (int i = 0; i < nodes.Length; i++)
            if (!fold[i] || consumesVarying[i]) order.Add(i);
        _foldWarmOrder = order.ToArray();
        _foldWarmSkipped = nodes.Length - _foldWarmOrder.Length;
    }

    /// <summary>True when <paramref name="name"/>'s value depends on graph-input DATA. See <see cref="_inputTaintedOutputs"/>.</summary>
    private bool IsInputTainted(string? name)
        => name != null && _inputTaintedOutputs != null && _inputTaintedOutputs.Contains(name);

    /// <summary>
    /// One reusable 64-element staging buffer for the per-node small-value readback.
    /// </summary>
    /// <remarks>
    /// ⚠️ The readback path used to <c>Allocate1D</c> a fresh device buffer PER READBACK and dispose it.
    /// MEASURED 2026-09-03 on ZipVoice's decoder: 25 readbacks per Euler step, so 25 device allocations and
    /// 25 disposals per step, on every backend. Two costs, and the second is the expensive one:
    /// <list type="bullet">
    /// <item>a WebGPU <c>createBuffer</c>/<c>destroy</c> pair per readback, which is not free;</item>
    /// <item>on CUDA, every allocation is an ILGPU CHILD-OBJECT REGISTRATION, and registrations are what
    /// pulse ILGPU's background collector - the thread whose <c>cuModuleUnload</c> inside a capture window is
    /// an uncatchable 0xC0000005. CudaGraphCapture warms "until nothing new registers" and MEASURED
    /// 2026-09-03 it never converged: +14 objects on every warm pass, so ZipVoice's decoder capture was
    /// refused on CUDA for a reason the readback loop was manufacturing.</item>
    /// </list>
    /// The readback is strictly sequential - Scale, synchronize, copy back - so one buffer is enough, and the
    /// cap is the same 64 elements the readback path itself enforces.
    /// </remarks>
    private MemoryBuffer1D<float, Stride1D.Dense>? _readbackStaging;

    /// <summary>Older, smaller staging buffers kept alive until this executor is disposed.</summary>
    /// <remarks>
    /// ⚠️ NOT disposed at the moment they are replaced. A staging buffer is the DESTINATION of a
    /// <c>Scale</c> dispatch, and on the browser backends a dispatch that has been encoded but not yet
    /// submitted still references it - freeing it there is the documented "never dispose buffers before
    /// flush" defect that made every transformer weight above 1 MB silently zero. Growth is rare and each
    /// buffer is a few KB, so they are simply retained and released with the executor.
    /// </remarks>
    private List<MemoryBuffer1D<float, Stride1D.Dense>>? _retiredReadbackStaging;

    /// <summary>Adds the device buffers this executor holds (its pool and its readback staging) to <paramref name="into"/>.</summary>
    internal void CollectDeviceBuffers(HashSet<MemoryBuffer> into)
    {
        Pool.CollectDeviceBuffers(into);
        if (_readbackStaging != null) into.Add(BufferPool.RawBuffer(_readbackStaging));
        if (_retiredReadbackStaging != null) foreach (var b in _retiredReadbackStaging) into.Add(BufferPool.RawBuffer(b));
    }

    /// <summary>The shared staging buffer, allocated on first use. See <see cref="_readbackStaging"/>.</summary>
    /// <remarks>
    /// 🔴 IT MUST FIT WHAT THE CALLER ASKS FOR. This was a fixed <see cref="MaxSmallReadbackElements"/>
    /// (64) buffer, while the SYNC <c>Run</c> path's runtime-constant capture guards on
    /// <c>ElementCount &lt;= 2048</c> - so every node output between 65 and 2048 elements requested a
    /// <c>SubView</c> larger than the buffer and threw, killing the process. MEASURED 2026-09-04: this is
    /// the whole of <c>IntegrationTests.DirectOnnxLoading_MobileNetV2</c>,
    /// <c>FullExecution_MobileNetV2_WithRealWeights</c> and <c>FullExecution_SqueezeNet_WithRealWeights</c>
    /// - three PMT failures that predate the shape work and had been carried as "pre-existing". The async
    /// path clamps to 64 and never noticed; the two paths disagreed from the day the shared staging buffer
    /// replaced the per-readback allocation.
    /// <para>
    /// Growing (rather than clamping the caller) keeps the sync path's runtime-constant capture working for
    /// the shape tensors it was written to fetch - clamping would have "fixed" the crash by silently
    /// dropping the values those models resolve their shapes from.
    /// </para>
    /// </remarks>
    private ArrayView1D<float, Stride1D.Dense> ReadbackStagingView(int elementCount)
    {
        if (_readbackStaging == null || _readbackStaging.Length < elementCount)
        {
            if (_readbackStaging != null)
                (_retiredReadbackStaging ??= new()).Add(_readbackStaging);
            _readbackStaging = _accelerator.Allocate1D<float>(Math.Max(MaxSmallReadbackElements, elementCount));
        }
        return _readbackStaging.View.SubView(0, elementCount);
    }

    /// <summary>Largest output the per-node small-value readback will fetch (elements).</summary>
    private const int MaxSmallReadbackElements = 64;

    private void EnsureRunTemplates()
    {
        if (_baseRefCounts != null) return;
        var rc = new Dictionary<string, int>();
        foreach (var node in _graph.Nodes)
            foreach (var inputName in node.RefInputNames)              // implicit (subgraph outer-scope) reads count too
                if (!string.IsNullOrEmpty(inputName))
                    rc[inputName] = rc.GetValueOrDefault(inputName, 0) + 1;
        foreach (var name in _graph.OutputNames) rc[name] = int.MaxValue;
        foreach (var name in _weights.Keys) rc[name] = int.MaxValue;

        // 🔴 A PRODUCED-BUT-UNREAD OUTPUT IS A LEAK. `rc` is built from node INPUTS only, so a name
        // nothing consumes never gets an entry, never reaches zero, and is never returned. ONNX is full
        // of them: every optional output an exporter emitted and no consumer wanted.
        // MEASURED on Kokoro-82M: the shared LSTM's Y_h and Y_c (`LSTM_output_1`/`_output_2`, [2,1,256],
        // zero consumers) leaked EVERY forward - the accelerator's child-object count grew by a flat 26
        // per pass with no sign of levelling off, which is unbounded GPU growth over a long session, and
        // it also made the graph permanently ineligible for dispatch-plan capture (whose warm-up check
        // refuses to record while allocations are still growing).
        var graphOutputs = new HashSet<string>(_graph.OutputNames, StringComparer.Ordinal);
        var dead = new HashSet<string>(StringComparer.Ordinal);
        foreach (var node in _graph.Nodes)
            foreach (var outName in node.OutputNames)
                if (!string.IsNullOrEmpty(outName)
                    && !rc.ContainsKey(outName)            // nothing reads it
                    && !graphOutputs.Contains(outName)     // and it is not a result
                    && !_weights.ContainsKey(outName))
                    dead.Add(outName);
        _deadOutputs = dead;
        if (TraceRefsMatch != null)
            foreach (var node in _graph.Nodes)
                foreach (var outName in node.OutputNames)
                    if (!string.IsNullOrEmpty(outName) && outName.Contains(TraceRefsMatch, StringComparison.Ordinal))
                        Console.WriteLine($"[REF] template: '{outName}' produced by {node.OpType}: refcount {(rc.TryGetValue(outName, out var r0) ? (r0 == int.MaxValue ? "PINNED" : r0.ToString()) : "none")}"
                            + $"{(dead.Contains(outName) ? ", DEAD (no consumer)" : "")}; consumers: "
                            + string.Join(", ", _graph.Nodes.Where(nn => nn.RefInputNames.Contains(outName)).Select(nn => nn.OpType)));
        if (VerboseLogging && dead.Count > 0)
            Console.WriteLine($"[GraphExecutor] {dead.Count} produced-but-unread output(s) will be "
                + $"released immediately: {string.Join(", ", dead.Take(6))}");

        var clean = _constantValues != null
            ? new Dictionary<string, float[]>(_constantValues)
            : new Dictionary<string, float[]>();
        var constantNodeOutputs = new HashSet<string>(
            _graph.Nodes.Where(n => n.OpType == "Constant").SelectMany(n => n.OutputNames));
        foreach (var node in _graph.Nodes)
        {
            if (node.OpType == "Constant") continue;
            foreach (var outName in node.OutputNames)
                if (!constantNodeOutputs.Contains(outName))
                    clean.Remove(outName);
        }

        // Input-data taint (see _inputTaintedOutputs). The nodes are in topological order, so one forward
        // pass propagates it: an output is tainted when any input is, except through Shape/Size.
        var tainted = new HashSet<string>(StringComparer.Ordinal);
        foreach (var name in _graph.InputNames)
            if (!string.IsNullOrEmpty(name) && !_weights.ContainsKey(name))
                tainted.Add(name);
        foreach (var node in _graph.Nodes)
        {
            if (node.OpType is "Shape" or "Size") continue;   // reads the shape, never the data
            bool any = false;
            foreach (var inName in node.RefInputNames)
                if (!string.IsNullOrEmpty(inName) && tainted.Contains(inName)) { any = true; break; }
            if (!any) continue;
            foreach (var outName in node.OutputNames)
                if (!string.IsNullOrEmpty(outName)) tainted.Add(outName);
        }
        _inputTaintedOutputs = tainted;
        BuildFoldSet(tainted, graphOutputs);

        _cleanConstants = clean;
        _baseRefCounts = rc; // set LAST so the null-check above is the completion signal
    }
    // Precision-aware (F16 pass-through) op kernels — owned here (not via the optional _registry, which is null
    // in registry-less executor uses like the controlled mixed-precision test). Stateless kernel caches.
    private readonly PrecisionAwareKernels _precisionAware;
    // Owned (not via the optional _registry, which is null for ONNX-model executors) — used for the in-place
    // InstanceNorm executor path.
    private readonly NormalizationKernels _normalization;
    private readonly Operators.OperatorRegistry? _registry;

    // Mixed-precision activations (opt-in). When != F32, RunAsync stores eligible large float feature-map
    // intermediates in low precision (half the held GPU bytes) and converts at fp32 op boundaries — operators
    // stay fp32 (zero per-op risk). F32 (default) is byte-identical to the all-fp32 path (the whole mechanism
    // is guarded off). dtype-parameterized: a new low-p type = one switch case + its convert + a RentX pool.
    // Plan: Plans/fp16-bf16-mixed-precision-activations-2026-06-16.md.
    /// <summary>Activation storage precision for graph intermediates (default F32 = unchanged).</summary>
    public ActivationPrecision ActivationDtype { get; set; } = ActivationPrecision.F32;
    // Optional allowlist of OpTypes permitted to take the F16 precision-aware pass-through. Null = all eligible
    // ops pass through (the default). Env `PA_OPS=Conv,Relu` restricts it (bisection / escape hatch); the
    // disallowed ops fall back to the fp32 convert-around-node path. Read once from env at construction.
    private static readonly HashSet<string>? _paOpsAllowlist =
        Environment.GetEnvironmentVariable("PA_OPS") is { Length: > 0 } s
            ? new HashSet<string>(s.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            : null;
    private Kernels.PrecisionConvertKernels? _convert;

    // TurboQuant KV cache (auto-detected)
    private readonly KVCacheAnalyzer.KVCacheInfo? _kvCacheInfo;
    private QuantizedKVCache? _kvCache;
    private MemoryBuffer1D<float, Stride1D.Dense>? _kvCacheFlagBuf;
    private readonly Dictionary<string, int>? _presentKeyOutputToLayer;
    private readonly Dictionary<string, int>? _presentValueOutputToLayer;

    /// <summary>GGUF incremental-decode KV cache (full-precision, GGUF-native — distinct from the
    /// TurboQuant <see cref="_kvCache"/>). Session-owned and shared across the prefill executor (seq=N)
    /// and the decode executor (seq=1); set by the session before a decode-mode run. When non-null, the
    /// async node loop intercepts each FusedAttention node (tagged with a "layer" attr): it writes the
    /// step's K/V into the cache at <see cref="DecodePastLen"/> and feeds the kernel the full history.
    /// Null = the normal full-recompute forward (untouched).</summary>
    public GGUFDecodeKVCache? DecodeKVCache { get; set; }

    /// <summary>Number of tokens already cached BEFORE this run's tokens (the session advances it between
    /// runs: 0 for prefill, then prompt-length, then +1 per decoded token). All layers in a run share it.</summary>
    public int DecodePastLen { get; set; }

    /// <summary>WebGL reads a 16-bit K/V store where it lies, like every other backend, instead of a packed fp32 copy of the whole history each token. Off: ILGPU's WebGL backend read such a store at wrong addresses in 2026-07.
    /// GGUFDecodeKVCache_WebGL_ReadsSixteenBitStoresInPlace tells when that is over; the packed copy goes then.</summary>
    internal static bool WebGLReadsStoreInPlace { get; set; }

    /// <summary>LFM2 (short-conv mixer) incremental-decode conv-state cache — the conv analogue of
    /// <see cref="DecodeKVCache"/>. When non-null, each ShortConv node (tagged with a "layer" attr) is run via
    /// the cache so decode-step conv sees the previous L-1 tokens' history (<see cref="DecodePastLen"/>&gt;0)
    /// instead of zero-padding every step. Null = normal full-recompute conv (untouched). Set by the session
    /// alongside <see cref="DecodeKVCache"/> for models that carry ShortConv nodes.</summary>
    public Kernels.ShortConvStateCache? ConvStateCache { get; set; }

    /// <summary>When set, the mid-graph runtime-constant readbacks (the ≤64-elem shape/scalar tensors
    /// captured via SynchronizeAsync+CopyToHostAsync — measured at ~7.8s of a 1554-node DistilGPT-2
    /// forward) are cached and reused across calls. This executor is shape-specialized (one input
    /// shape for its whole life), so SHAPE-derived readbacks are constant across calls — but some
    /// captured ≤64-elem tensors are DATA-derived (e.g. input_ids itself, when seq≤64), which change
    /// per call. The cache AUTO-DETECTS which: it probes the first two runs (full readback both),
    /// caches ONLY the readbacks whose values were IDENTICAL across those two different-data runs,
    /// and re-reads the rest every call. Correct by construction. Opt-in via
    /// InferenceSession.CacheShapeReadbacks; default off so general inference is unchanged.</summary>
    public bool CacheShapeReadbacks { get; set; }
    private Dictionary<string, float[]>? _readbackProbe;     // first probe run's values (for comparison)
    private Dictionary<string, float[]>? _readbackStable;    // proven-stable values, reused once finalized
    private bool _readbackStableFinalized;                   // true once _readbackStable is built
    private List<Tensor>? _priorRunOutputs;                  // last run's graph-output tensors, recycled next run

    /// <summary>Fixed-shape decode (CacheShapeReadbacks) buffer cache for Shape op outputs: output name →
    /// (retained GPU buffer, the input dims it holds). ShapeOperator re-uploads the constant input dims via
    /// CopyFromCPU on EVERY step (measured ~1537ms across 141 Shape nodes per GPT-2 decode step on WebGPU —
    /// per-op writeBuffer latency, not data size). In a shape-specialized executor those dims never change,
    /// so the buffer is uploaded once (first step) and reused thereafter. Reusing the BUFFER (not just the
    /// value) is required because at least one downstream consumer reads the Shape output as a GPU TENSOR,
    /// so skipping the upload outright corrupts output — see
    /// feedback-shape-outputs-consumed-as-gpu-tensor-not-just-value. Retained buffers are never returned to
    /// the pool (so no other node's Rent can clobber them) and are freed when the pool is disposed.</summary>
    private Dictionary<string, (Tensor Buf, int[] Dims)>? _shapeBufferCache;

    /// <summary>When true, logs each node execution to Console.</summary>
    public static bool VerboseLogging { get; set; }

    /// <summary>Number of nodes RunAsync executes between GPU command-buffer flushes
    /// (<c>SynchronizeAsync</c>). Each flush is an async round-trip; on WebGPU/Blazor that latency
    /// dominates large-graph forward time (a 1554-node decoder at interval 64 = ~24 round-trips).
    /// Higher = fewer round-trips (faster) but more unsubmitted commands + deferred buffer releases
    /// held longer (higher peak GPU memory). Tunable so the autoregressive decode loop can trade
    /// memory for latency.</summary>
    public static int SyncIntervalNodes = 64;

    /// <summary>
    /// WebGPU: the most estimated work (floating-point operations) one command buffer carries before the executor submits it, on top of
    /// the <see cref="SyncIntervalNodes"/> cadence. A GPU driver resets a device whose command buffer runs past its watchdog (2 s on
    /// Windows); 64 nodes of a full-resolution VAE decoder in one command buffer lost the WebGPU device on an RX 590 in Chrome (FLUX.2 Klein,
    /// 2026-11-23, Lore: at the decode's final sync, 1 of 3 passes; the FLUX.2 transformer had the same problem per block). Node count says
    /// nothing about GPU time: a 3x3 conv at 512 x 512 x 128 channels is ~77 GFLOP, an Add is nothing. Submitting is a queue.submit (no
    /// wait, no buffer recycling; the math is unchanged), so a budget that keeps each command buffer far under the watchdog on a slow GPU costs
    /// a few submits per forward on a fast one. 0 disables. Per session: <see cref="SubmitWorkBudgetFlopsOverride"/>.
    /// </summary>
    public static double SubmitWorkBudgetFlops = 128e9;

    /// <summary>Per-executor override of <see cref="SubmitWorkBudgetFlops"/>; null = the static default.</summary>
    public double? SubmitWorkBudgetFlopsOverride { get; set; }

    private double EffectiveSubmitWorkBudget => SubmitWorkBudgetFlopsOverride ?? SubmitWorkBudgetFlops;

    /// <summary>
    /// WebGPU: a node of <see cref="HeavyOps"/> first submits what is queued if that is at least this much estimated work (floating-point operations), so two
    /// heavy nodes share a command buffer only while they are small. 0 = before every heavy node (the rule from 12-07 until 12-22, which cost a small model a submit
    /// for each of its convolutions and linears). No effect while <see cref="SubmitWorkBudgetFlops"/> is off: then every heavy node submits.
    /// </summary>
    public static double HeavySubmitFlops = 8e9;

    // End the command buffer BEFORE a node that would take the queued work past the budget, so that none can outrun a slow GPU's driver watchdog.
    private void SubmitByWork(string opType, int[]?[] inputShapes, ref double workSinceSubmit)
    {
        double cost = EstimateNodeFlops(opType, inputShapes);
        if (workSinceSubmit > 0 && (workSinceSubmit + cost > EffectiveSubmitWorkBudget || workSinceSubmit >= HeavySubmitFlops && HeavyOps.Contains(opType)))
        {
            _accelerator.Flush();
            LastRunWorkSubmitCount++;
            workSinceSubmit = 0;
        }
        workSinceSubmit += cost;
    }

    /// <summary>DIAGNOSTIC: command buffers submitted in the most recent run because of the estimated work in them
    /// (<see cref="SubmitWorkBudgetFlops"/>, <see cref="HeavySubmitFlops"/>; WebGPU). Reset per run.</summary>
    public static int LastRunWorkSubmitCount;

    /// <summary>
    /// Rough floating-point operations of one node from its input shapes (null = unknown). Conv / ConvTranspose: 2 x the multiply-adds of the
    /// input resolution (stride ignored: an over-estimate, which only submits earlier). MatMul-like: 2 x M x K x N. Attention: 4 x Q x keys.
    /// Another of <see cref="HeavyOps"/>, or one of these with an unknown shape: infinite, so that it gets a command buffer of its own.
    /// Everything else: the largest input's element count (memory-bound, small next to the budget).
    /// </summary>
    internal static double EstimateNodeFlops(string opType, int[]?[] inputShapes)
    {
        static double Elems(int[]? s) { if (s == null || s.Length == 0) return 0; double e = 1; foreach (var d in s) e *= Math.Max(d, 1); return e; }
        int[]? a = inputShapes.Length > 0 ? inputShapes[0] : null, b = inputShapes.Length > 1 ? inputShapes[1] : null;
        switch (opType)
        {
            case "Conv":
                if (a is { Length: >= 3 } && b is { Length: >= 3 })
                {   // X [N, Cin, spatial...], W [Cout, Cin/g, k...]
                    double spatial = 1; for (int i = 2; i < a.Length; i++) spatial *= Math.Max(a[i], 1);
                    double perOut = 1; for (int i = 1; i < b.Length; i++) perOut *= Math.Max(b[i], 1);
                    return 2.0 * Math.Max(a[0], 1) * Math.Max(b[0], 1) * spatial * perOut;
                }
                break;
            case "ConvTranspose":
                if (a is { Length: >= 3 } && b is { Length: >= 3 })
                {   // X [N, Cin, spatial...], W [Cin, Cout/g, k...]
                    double perIn = 1; for (int i = 1; i < b.Length; i++) perIn *= Math.Max(b[i], 1);
                    return 2.0 * Elems(a) * perIn;
                }
                break;
            case "MatMul": case "Gemm": case "FusedLinear": case "BatchedMatMul": case "MatMulInteger": case "MatMulIntegerToFloat":
                if (a is { Length: >= 1 } && b != null && a[^1] > 0)
                    return 2.0 * Elems(a) * Elems(b) / a[^1];
                break;
            case "FusedAttention":
                if (a is { Length: >= 2 } && b is { Length: >= 2 })
                    return 4.0 * Elems(a) * Math.Max(b[^2], 1);
                break;
        }
        if (HeavyOps.Contains(opType)) return double.PositiveInfinity;
        double max = 0; foreach (var sh in inputShapes) max = Math.Max(max, Elems(sh));
        return max;
    }

    /// <summary>
    /// WebGPU plain forward (no capture): a drain point SUBMITS the pending command encoder (<c>Flush</c>) and returns
    /// the deferred buffers to the pool, instead of awaiting GPU completion. True by default.
    /// </summary>
    /// <remarks>
    /// The deferral exists so a kernel still queued against a dead buffer cannot see a later Rent's writes. On WebGPU
    /// that is guaranteed by the queue itself: every later use of a recycled buffer - a dispatch, or a
    /// <c>CopyFromCPU</c> (which flushes pending dispatches before its <c>writeBuffer</c>) - executes after the work
    /// already submitted, and <c>destroy()</c> on a buffer of SUBMITTED work is legal (the pool's reclaim flushes
    /// first too). So the host wait bought nothing but a round trip per drain: DAv3 Small 518 paid 104 of them,
    /// ~410 ms of an uncaptured forward whose whole GPU budget in Transformers.js is 61 ms. The buffers are returned
    /// at exactly the same points, so peak memory and the math are unchanged.
    /// <para>
    /// ⚠️ WebGPU ONLY and never during capture: Wasm runs dispatches on a worker pool that is NOT queue-ordered
    /// against the host (a recycled SharedArrayBuffer region can be rewritten under a still-queued dispatch - see
    /// CLAUDE.md), and a capture pass keeps its real drains (see <see cref="KeepDrainsDuringCapture"/>).
    /// </para>
    /// </remarks>
    public static bool QueueOrderedDrains = true;

    /// <summary>
    /// CUDA: a drain point every <see cref="SyncIntervalNodes"/> nodes waits for the card. Off: the one stream orders every later use of a returned buffer, which <see cref="ImmediateRelease"/> relies on already, so the wait only kept the host from working ahead.
    /// A drain for <see cref="MaxPendingReleaseBytes"/> waits as before. Env ML_CUDA_DRAINS=1 for the old way (A/B).
    /// </summary>
    internal static bool CudaDrainsWait = Environment.GetEnvironmentVariable("ML_CUDA_DRAINS") == "1";

    /// <summary>
    /// Return a buffer to the pool at its last use instead of at the next drain, on backends whose work is ordered against later use of the same buffer:
    /// CUDA (one stream), OpenCL (an in-order queue), WebGPU (the queue; plain forwards only), CPU and Velocity (synchronous). Never during a capture pass and
    /// never on Wasm (its worker pool is not ordered against the host) or WebGL. Default on; env ML_IMMEDIATE_RELEASE=0 for the deferred schedule (the A/B).
    /// </summary>
    /// <remarks>
    /// The deferral exists so a kernel still queued against a dead buffer cannot see a later Rent's writes; on an ordered queue that later write executes after
    /// the queued read by construction, the same argument the CUDA capture path's immediate return rests on. MEASURED 2026-11-03 before it (CUDA, ReDimNet2-B6,
    /// 51 MB of weights, one 6 s embedding): peak live 846 MiB of which up to <see cref="MaxPendingReleaseBytes"/> (512 MiB) was dead buffers waiting for a
    /// drain, and a 2,141 MiB pool (Data, SpawnDev.AI).
    /// </remarks>
    public static bool ImmediateRelease = Environment.GetEnvironmentVariable("ML_IMMEDIATE_RELEASE") is not ("0" or "false");

    /// <summary>
    /// This run may record / replay a planned-reuse plan (<see cref="Tensors.BufferPool.PlannedReuse"/>): the ordered-queue desktop backends with
    /// <see cref="ImmediateRelease"/> on, and no capture regime (a capture-flagged run drops the executor's plan for good, so capture priming is unchanged).
    /// WebGPU: see <see cref="PlannedReuseOnWebGPU"/>. Never WebGL / Wasm (their release paths differ).
    /// </summary>
    /// <summary>
    /// Null when output <paramref name="i"/> of <paramref name="node"/> is a named graph value; otherwise (the operator produced more outputs than the
    /// node names, or the node's name for it is "") a pool name unique to this node, so two unbound outputs never share a pool record.
    /// </summary>
    private static string? UnboundOutputName(CompiledNode node, int i)
    {
        if (i < node.OutputNames.Length && !string.IsNullOrEmpty(node.OutputNames[i])) return null;
        string owner = node.OutputNames.FirstOrDefault(n => !string.IsNullOrEmpty(n)) ?? node.OpType;
        return $"{owner}#unbound{i}";
    }

    private bool PlannedReuseEligible => ImmediateReleaseActive && !UseCaptureParamSlots
        && (_accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.CPU or AcceleratorType.Velocity
            || (PlannedReuseOnWebGPU && _accelerator.AcceleratorType == AcceleratorType.WebGPU));

    /// <summary>
    /// Planned buffer reuse on WebGPU plain forwards. Both WebGPU captures (WebGPUGraphCapture, WebGPUDecodeCapture) set UseCaptureParamSlots for
    /// their whole window, so a capturing executor's plan is dropped for good, as on CUDA; outside captures a plan hands rent k the SAME slot buffer
    /// every run, which keeps buffer identity (and the bind-group cache) more stable than the buckets do. A static switch, not an environment
    /// variable: those do not reach the Blazor WASM runtime.
    /// </summary>
    public static bool PlannedReuseOnWebGPU = true;

    /// <summary>True when <see cref="ImmediateRelease"/> applies to this executor's backend right now.</summary>
    private bool ImmediateReleaseActive => ImmediateRelease && !SuppressDrains
        && _accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity;

    /// <summary>Per-session override of <see cref="SyncIntervalNodes"/>. Null = use the static default.</summary>
    /// <remarks>
    /// 🔴 THIS IS PER SESSION BECAUSE THE RIGHT ANSWER IS PER MODEL, and the two known cases point in
    /// OPPOSITE directions. The periodic flush is pipelining: it lets the GPU start while the CPU keeps
    /// dispatching. When per-node GPU work is LARGE that is a win - raising it made Gemma4 SLOWER, which
    /// is why the default stays 64. When a graph is many SMALL nodes the GPU has nothing to overlap and
    /// the flush is pure round-trip latency.
    /// <para>
    /// MEASURED on Kokoro-82M (1,885 nodes, tiny tensors) in a browser worker: <b>25 drains costing
    /// 1,961 ms of a 4,329 ms synthesis</b> - 45% of the whole render - against ~1 ms per drain on CUDA,
    /// where the same cadence is free. Raising the interval takes it to 3 drains. Output is BIT-IDENTICAL
    /// either way (verified: correlation 0.9940, same max|diff|, same first differing sample) - this
    /// changes only WHEN buffers are recycled, never the math.
    /// </para>
    /// ⚠️ <see cref="MaxPendingReleaseBytes"/> still bounds peak memory independently, which is what makes
    /// raising this safe: the byte cap is the real guard, the node cadence is a latency/pipelining knob.
    /// <para>
    /// ⚠️ AND THE SAVING IS NOT THE WHOLE DRAIN TIME. Raising the cadence moved Kokoro's warm worker
    /// synthesis 4,329 -> 3,889 ms, not the ~1.7 s the drain column suggested: most of that column was
    /// REAL GPU work being waited on, which simply re-attributes itself to dispatch when the waits are
    /// removed (drains 1,961 -> 429 ms, residual 1,691 -> 2,755 ms). Adding a cheap submit-only
    /// <c>Flush()</c> at the old cadence to restore CPU/GPU overlap changed nothing measurable
    /// (3,889 vs 3,874 ms), so it is deliberately NOT here - the overlap was not the mechanism.
    /// </para>
    /// </remarks>
    public int? SyncIntervalNodesOverride { get; set; }

    /// <summary>
    /// Ops that can carry seconds of GPU work: on WebGPU they share a command buffer only while they are small (<see cref="HeavySubmitFlops"/>), elsewhere in the browser
    /// each one ends its command buffer (a submit, no wait). The drains above stay on their
    /// cadence; this only keeps one submission under the ~2 s watchdog Windows enforces (Lore 12-07, RTX 2060 in Chrome: SD 1.5's UNet at 768 x 768
    /// batch 4 went to the GPU as one submission and hung the device; LtxDiT had the same). Elementwise nodes between two of these are cheap.
    /// </summary>
    private static readonly HashSet<string> HeavyOps = new(StringComparer.Ordinal)
    { "MatMul", "Gemm", "Conv", "ConvTranspose", "FusedAttention", "FusedLinear", "BatchedMatMul", "Einsum", "MatMulInteger", "MatMulIntegerToFloat", "QLinearMatMul", "Attention", "MultiHeadAttention" };
    private bool _browserSubmits => _browserSubmitsCache ??= Trellis2.DeviceSync.IsBrowser(_accelerator);
    private bool? _browserSubmitsCache;

    /// <summary>The drain cadence in force for this executor.</summary>
    private int EffectiveSyncInterval => SyncIntervalNodesOverride is > 0 ? SyncIntervalNodesOverride.Value
                                                                          : SyncIntervalNodes;

    /// <summary>Memory bound on the async deferred-release window: when the bytes of buffers awaiting
    /// release (dead by refcount, but held until a drain so a still-queued kernel can't read freed memory)
    /// exceed this, force the sync+return EARLY — independent of <see cref="SyncIntervalNodes"/>. Bounds the
    /// peak GPU working set to ~(true live set + this cap) instead of "sum of up to N nodes' intermediates",
    /// which is what blew a 512² VAE decode to ~10 GB (227 large feature maps released only every 64 nodes).
    /// A small-tensor graph (LLM token decode) never hits the cap, so it keeps the cheap N-node cadence.
    /// 512 MiB default = generous headroom vs the latency of an extra drain. Exact: changes only WHEN buffers
    /// are recycled, never the math.</summary>
    public static long MaxPendingReleaseBytes = 512L * 1024 * 1024;

    /// <summary>Per-session override of <see cref="MaxPendingReleaseBytes"/>. Null = the global default.</summary>
    /// <remarks>
    /// 🔴 THIS IS THE DRAIN LEVER THAT ACTUALLY FIRES AT PRODUCTION UTTERANCE LENGTHS.
    /// <see cref="SyncIntervalNodesOverride"/> is the node-cadence knob and Kokoro already raises it, which
    /// is why a 35-token synthesis shows only 3 drains. But the byte cap is INDEPENDENT of the cadence, and
    /// it is what fires once the tensors get big: MEASURED 2026-09-15 on WebGPU, the same Kokoro graph
    /// drained 3 times at 35 tokens, <b>15 times at 180 tokens and 27 times at 360 tokens</b> - the sizes
    /// the SpawnDev.AI demo actually renders (160 / 320 characters per chunk). At 360 tokens that was
    /// 5,123 ms of a 10,126 ms pass.
    /// <para>
    /// The node count does not change with the utterance; the INTERMEDIATE SIZES do, so a fixed 512 MiB
    /// budget is hit proportionally more often the longer the sentence. That makes the cap a
    /// per-model-and-shape decision, exactly like the cadence, and for the same reason it belongs on the
    /// session rather than in a static every other model shares.
    /// </para>
    /// ⚠️ Raising it raises PEAK GPU memory to ~(live set + this cap). That is the whole trade; it is safe
    /// for a small-weight model like Kokoro-82M and is NOT safe to raise globally - a 512² VAE decode blew
    /// to ~10 GB on exactly this budget (see <see cref="MaxPendingReleaseBytes"/>).
    /// <para>
    /// ⚠️ Exact either way: this changes only WHEN buffers are recycled, never the math.
    /// </para>
    /// </remarks>
    public long? MaxPendingReleaseBytesOverride { get; set; }

    /// <summary>The deferred-release byte budget in force for this executor.</summary>
    private long EffectiveMaxPendingReleaseBytes =>
        MaxPendingReleaseBytesOverride is > 0 ? MaxPendingReleaseBytesOverride.Value : MaxPendingReleaseBytes;

    /// <summary>
    /// DIAGNOSTIC: when set, RunAsync's main loop breaks after executing
    /// `BreakAtNode` nodes (1-indexed). Used to bisect which operator triggers
    /// WebGPU buffer-used-while-destroyed in Pipeline_Diffusion_DDPM.
    /// </summary>
    public static int? BreakAtNode { get; set; }

    /// <summary>
    /// DIAGNOSTIC: when set, RunAsync appends "{nodeIdx} {OpType} {outName}" to this file
    /// (flushed) immediately BEFORE each operator dispatch. Survives a hard NATIVE crash
    /// (access violation / driver fault) that the managed try/catch cannot catch — after the
    /// crash the file's LAST line names the exact op that faulted. Used to localize the CUDA-graph
    /// capture access violation (a per-node native fault leaves no managed stack). Off in production.
    /// </summary>
    public static string? CaptureTraceFile { get; set; }

    /// <summary>
    /// DIAGNOSTIC: dump shape/min/max/mean/head for every node output whose NAME or OP TYPE contains this
    /// substring, as the graph runs. Set directly or via the <c>ML_DUMP_TENSORS</c> environment variable.
    /// </summary>
    /// <remarks>
    /// For a wrong VALUE mid-graph there is otherwise nothing to look at: the run completes, every shape is
    /// right, and only the final answer is quietly wrong. Used to find why Whisper's decoder produced
    /// uniform logits - `ML_DUMP_TENSORS=Where` shows what the causal mask actually contains.
    /// </remarks>
    public static string? DumpTensorsMatching { get; set; }

    /// <summary>
    /// Where dump lines go when set. Defaults to the console.
    /// </summary>
    /// <remarks>
    /// In a browser extension the graph runs in the content script, whose console is not reachable from the
    /// page-world tooling that drives the tests - so a console-only diagnostic is invisible exactly where
    /// backend-specific bugs live. A sink lets the caller collect the lines and return them with its result.
    /// </remarks>
    public static Action<string>? DumpSink { get; set; }

    /// <summary>
    /// Stop dumping after this many lines. Defaults to unlimited.
    /// </summary>
    /// <remarks>
    /// A generative pipeline re-runs its decoder once per token, so an op-type filter that matches ten nodes
    /// costs ten readbacks per token - and on the browser backends, where each readback is an async buffer
    /// map, that turns a 90-second self-test into something that does not finish. The first N lines are the
    /// prefill/encoder pass, which is what a divergence hunt wants anyway.
    /// </remarks>
    public static int DumpMaxLines { get; set; } = int.MaxValue;
    private static int _dumpCount;

    /// <summary>Resets the <see cref="DumpMaxLines"/> budget, so each run gets a full one.</summary>
    public static void ResetDumpBudget() => _dumpCount = 0;

    private static bool DumpBudgetExhausted => Volatile.Read(ref _dumpCount) >= DumpMaxLines;

    private static void DumpLine(string line)
    {
        if (Interlocked.Increment(ref _dumpCount) > DumpMaxLines) return;
        if (DumpSink is { } sink) sink(line);
        else Console.WriteLine(line);
    }
    private static readonly string? _dumpMatchEnv = Environment.GetEnvironmentVariable("ML_DUMP_TENSORS");
    private static string? _dumpMatch => DumpTensorsMatching ?? (string.IsNullOrEmpty(_dumpMatchEnv) ? null : _dumpMatchEnv);

    /// <summary>
    /// Async-readback version of <see cref="DumpNodeOutputs"/>, for the browser backends.
    /// </summary>
    /// <remarks>
    /// The sync <c>CopyToCPU</c> the other overload uses THROWS on WebGPU/WebGL/Wasm - so on exactly the
    /// backends where a backend-specific bug lives, the diagnostic was unusable. <c>CopyToHostAsync</c> is
    /// the supported readback there (it drains on its own). Only called from the async execution path.
    /// </remarks>
    private static async Task DumpNodeOutputsAsync(int nodeIdx, CompiledNode node, Tensor[] nodeOutputs)
    {
        var match = _dumpMatch;
        if (match == null || DumpBudgetExhausted) return;   // skip the readback, not just the line
        for (int i = 0; i < node.OutputNames.Length && i < nodeOutputs.Length; i++)
        {
            var name = node.OutputNames[i];
            if (!name.Contains(match, StringComparison.OrdinalIgnoreCase)
                && !node.OpType.Contains(match, StringComparison.OrdinalIgnoreCase)) continue;
            try
            {
                var t = nodeOutputs[i];
                if (t == null) { DumpLine($"[dump] {nodeIdx,4} {node.OpType,-16} {name} = null"); continue; }
                // Stats over the WHOLE tensor: a prefix min/max is not the tensor's, and first_divergence.py
                // then reports a mismatch on a node that is right (the input Reshape of a [1,3,98,168] image
                // read 'max 2.449' from its first 4096 values against ORT's true 2.922).
                var host = await t.Data.BaseView.SubView(0, DumpElementCount(t)).CopyToHostAsync();
                float mn = float.MaxValue, mx = float.MinValue; double mean = 0; int finite = 0;
                foreach (var v in host)
                {
                    if (float.IsNaN(v) || float.IsInfinity(v)) continue;
                    finite++; mn = MathF.Min(mn, v); mx = MathF.Max(mx, v); mean += v;
                }
                mean = finite > 0 ? mean / finite : 0;
                var head = string.Join(" ", host.Take(8).Select(v => v.ToString("G4")));
                DumpLine($"[dump] {nodeIdx,4} {node.OpType,-16} {name,-46} "
                    + $"shape=[{string.Join(",", t.Shape)}] min={mn:G4} max={mx:G4} mean={mean:G4} "
                    + $"nonfinite={host.Length - finite} head=[{head}]");
            }
            catch (Exception ex) { DumpLine($"[dump] {name}: {ex.GetType().Name}: {ex.Message}"); }
        }
    }

    /// <summary>
    /// Elements a tensor dump reads: the tensor's own element count (its buffer may be a larger pooled one, whose
    /// tail is another tensor's stale data), capped so a diagnostic never reads gigabytes.
    /// </summary>
    private static int DumpElementCount(Tensor t) => (int)Math.Min(Math.Min(t.Data.Length, (long)t.ElementCount), 1L << 24);

    /// <summary>Print stats for any of this node's outputs matching <see cref="DumpTensorsMatching"/>.</summary>
    private static void DumpNodeOutputs(int nodeIdx, CompiledNode node, Tensor[] nodeOutputs)
    {
        var match = _dumpMatch;
        if (match == null || DumpBudgetExhausted) return;   // skip the readback, not just the line
        for (int i = 0; i < node.OutputNames.Length && i < nodeOutputs.Length; i++)
        {
            var name = node.OutputNames[i];
            if (!name.Contains(match, StringComparison.OrdinalIgnoreCase)
                && !node.OpType.Contains(match, StringComparison.OrdinalIgnoreCase)) continue;
            try
            {
                var t = nodeOutputs[i];
                if (t == null) { DumpLine($"[dump] {nodeIdx,4} {node.OpType,-16} {name} = null"); continue; }
                var host = new float[DumpElementCount(t)];
                t.Data.BaseView.SubView(0, host.Length).CopyToCPU(host);
                float mn = float.MaxValue, mx = float.MinValue; double mean = 0; int finite = 0;
                foreach (var v in host)
                {
                    if (float.IsNaN(v) || float.IsInfinity(v)) continue;
                    finite++; mn = MathF.Min(mn, v); mx = MathF.Max(mx, v); mean += v;
                }
                mean = finite > 0 ? mean / finite : 0;
                var head = string.Join(" ", host.Take(8).Select(v => v.ToString("G4")));
                DumpLine($"[dump] {nodeIdx,4} {node.OpType,-16} {name,-46} "
                    + $"shape=[{string.Join(",", t.Shape)}] min={mn:G4} max={mx:G4} mean={mean:G4} "
                    + $"nonfinite={host.Length - finite} head=[{head}]"
                    + $" <- [{string.Join(", ", node.InputNames)}]");
            }
            catch (Exception ex) { DumpLine($"[dump] {name}: {ex.GetType().Name}: {ex.Message}"); }
        }
    }

    /// <summary>
    /// DIAGNOSTIC: the OpType + node index of every operator run in the most recent RunAsync invocation
    /// ("0042 MatMul", "0043 Reshape~view", ...). Cleared at the start of each call.
    /// </summary>
    /// <remarks>
    /// Formatted ON READ: the run records (index, op, tag) and nothing else. It used to format one interpolated
    /// string per executed node on every forward - a diagnostic nobody reads unless something failed, paid ~900
    /// times per DAv3 forward in the WASM interpreter.
    /// </remarks>
    public static List<string> LastRunOpLog
    {
        get
        {
            var list = new List<string>(_opLog.Count);
            foreach (var (idx, op, tag) in _opLog) list.Add(tag == null ? $"{idx:D4} {op}" : $"{idx:D4} {op}~{tag}");
            return list;
        }
    }
    private static readonly List<(int Idx, string Op, string? Tag)> _opLog = new();

    /// <summary>The last <paramref name="n"/> entries of <see cref="LastRunOpLog"/>, joined for an error message.</summary>
    private static string OpLogTail(int n = 40)
    {
        int start = Math.Max(0, _opLog.Count - n);
        var sb = new System.Text.StringBuilder();
        for (int i = start; i < _opLog.Count; i++)
        {
            var (idx, op, tag) = _opLog[i];
            if (i > start) sb.Append(" | ");
            sb.Append(idx.ToString("D4")).Append(' ').Append(op);
            if (tag != null) sb.Append('~').Append(tag);
        }
        return sb.ToString();
    }

    /// <summary>
    /// When non-null, captures first 10 values of each node's output for debugging.
    /// Performance cost: GPU sync + readback per node. Only use for diagnostics.
    /// </summary>
    public static Dictionary<string, float[]>? CapturedOutputs { get; set; }

    /// <summary>
    /// DIAGNOSTIC sibling to <see cref="CapturedOutputs"/>: when CapturedOutputs is
    /// non-null, this dictionary captures per-node metadata keyed identically -
    /// OpType, input names + shapes, output names + shapes, and any stringified
    /// attributes. Lets the test harness identify the EXACT op variant (axis,
    /// dtype combo, broadcast pattern) when the captured float[] sample shows
    /// the bug. Use the same key as CapturedOutputs to look up shape context.
    /// </summary>
    public static Dictionary<string, string>? CapturedNodeInfo { get; set; }

    /// <summary>DIAGNOSTIC: max elements captured per node into <see cref="CapturedOutputs"/>.
    /// Default 1024 (covers shape tensors + small features). Raise to capture full
    /// feature channels (e.g. a 48x48x17 heatmap = 39168) when hunting a spatial bug.</summary>
    public static int CaptureMaxElements = 1024;

    /// <summary>When non-null (and <see cref="CapturedOutputs"/> is set), restrict capture to ONLY the listed
    /// node output names, and capture those in FULL (ignoring <see cref="CaptureMaxElements"/>). Used to pull a
    /// single intermediate tensor out of a graph cheaply — e.g. the tiled VAE decoder captures just the mid-block
    /// output (combined with <see cref="BreakAtNode"/> so the rest of the graph never runs).</summary>
    public static HashSet<string>? CaptureOutputNames { get; set; }

    /// <summary>
    /// DIAGNOSTIC: when non-null, captures per-node Execute() wall-clock time in
    /// milliseconds keyed by the same node key as <see cref="CapturedOutputs"/>.
    /// Combined with <see cref="PerOpSync"/> the timing reflects each op's full
    /// dispatch + sync cost, which surfaces slow kernels (e.g. why is WebGPU
    /// SemanticSearch 5x slower than CUDA on the same model graph - is it a
    /// specific MatMul / LayerNorm taking the bulk of the time, or is the cost
    /// spread evenly?).
    ///
    /// Off by default; opt-in alongside CapturedOutputs / CapturedNodeInfo.
    /// </summary>
    public static Dictionary<string, double>? CapturedNodeTimingsMs { get; set; }

    /// <summary>With <see cref="CapturedNodeTimingsMs"/>: when each node's Execute ended (<see cref="System.Diagnostics.Stopwatch.GetTimestamp"/>), same keys. A node
    /// that waits for the device anyway (a readback, as MoE's routing) marks how far the device is: the real time between two of them, with no wait added.</summary>
    public static Dictionary<string, long>? CapturedNodeEnds { get; set; }

    /// <summary>
    /// DIAGNOSTIC: when true, calls await accelerator.SynchronizeAsync() after EVERY
    /// node's Execute. Without this, async-dispatch backends (Wasm worker pool, WebGPU
    /// command-encoder batches) only surface kernel traps at the next periodic sync
    /// (every 64 nodes by default), so an OOB or remainder-by-zero in node 17 reads as
    /// "node-64 sync caught Wasm Worker N error: memory access out of bounds" with no
    /// way to identify the actual failing op. Per-op sync makes the augmented Execute
    /// catch fire on the exact node that traps.
    ///
    /// Performance cost is significant - one full GPU flush per op, which serializes
    /// what would otherwise be a batched submission. Only enable for kernel-bisection
    /// debugging on small models.
    /// </summary>
    /// <remarks>
    /// Settable with <c>ML_PER_OP_SYNC=1</c> so it can be turned on for a host process that is already
    /// built - a CUDA illegal-memory-access is reported at the next SYNC, not at the kernel that caused
    /// it, so without this the fault lands on whatever node happens to sync next and names an innocent op.
    /// </remarks>
    public static bool PerOpSync { get; set; }
        = Environment.GetEnvironmentVariable("ML_PER_OP_SYNC") is "1" or "true";

    /// <summary>
    /// CUDA-GRAPH CAPTURE: when true, <see cref="RunAsync"/> skips ALL periodic + final
    /// <c>SynchronizeAsync</c> drains. A synchronize is illegal during
    /// <c>cuStreamBeginCapture</c> (it aborts the capture), so the decode-graph capture path
    /// sets this for the single forward it records into a <see cref="ILGPU.Runtime.Cuda.CudaGraph"/>.
    /// The forward must already be WARM (pools + readback cache primed) so the drain-free pass
    /// allocates nothing and reads nothing back. Always reset to false immediately after EndCapture.
    /// </summary>
    public static bool SuppressDrains
    {
        get => _suppressDrains && InCaptureFlow;
        set { if (value) ClaimCaptureFlow(); _suppressDrains = value; ReleaseCaptureFlowIfIdle(); }
    }
    private static bool _suppressDrains;

    // ── Capture flags are FLOW-SCOPED (2026-11-08) ──
    // SuppressDrains / UseCaptureParamSlots / KeepDrainsDuringCapture (and FusedAttentionKernel.UseStableCaptureSlots) change how EVERY
    // forward behaves. As plain statics they did so for every session at once: MEASURED (Riker, AssistZ, RX 590, 2026-11-06) a YOLOv8
    // capture recorded with the video and audio loops running took 280 dispatches where a quiet one takes 250 - the other loops' forwards
    // ran in capture mode (no drains, capture param slots) while SpawnDev.ILGPU recorded their kernels into YOLO's plan. SpawnDev.ILGPU now
    // scopes a dispatch-plan recording to the async flow that began it (Data, 2026-11-08); these flags follow the same rule: setting one
    // TRUE claims the current async flow, and the getters read true only in that flow (and the flows it awaits into). Outside a capture
    // the getters cost one field read - the AsyncLocal is consulted only while a flag is set. A second flow claiming while another holds
    // the capture throws: two concurrent captures were never supported, and silently sharing the flags is how the bug above happened.
    private static readonly AsyncLocal<object?> _captureFlowToken = new();
    private static object? _captureOwner;
    private static readonly object _captureOwnerLock = new();
    /// <summary>True when the current async flow is the one that set the capture flags.</summary>
    internal static bool InCaptureFlow
    {
        get { var o = _captureOwner; return o != null && ReferenceEquals(_captureFlowToken.Value, o); }
    }
    /// <summary>
    /// Runs <paramref name="capture"/> when no other flow records: recordings of a process go one at a time (their switches are the process's), and a second engine's waits its turn instead of failing. Within a recording it runs at once.
    /// </summary>
    internal static async Task<T> InCaptureTurnAsync<T>(Func<Task<T>> capture)
    {
        if (InCaptureFlow) return await capture();
        await _captureTurn.WaitAsync(); try { return await capture(); } finally { _captureTurn.Release(); }
    }
    private static readonly SemaphoreSlim _captureTurn = new(1, 1);
    private static void ClaimCaptureFlow()
    {
        lock (_captureOwnerLock)
        {
            if (_captureOwner != null && ReferenceEquals(_captureFlowToken.Value, _captureOwner)) return;
            if (_captureOwner != null && (_suppressDrains || _useCaptureParamSlots || _keepDrainsDuringCapture))
                throw new InvalidOperationException("A graph capture is already in progress in another async flow; captures are one at a time "
                    + "(GraphExecutor capture flags are flow-scoped - see SuppressDrains).");
            _captureOwner = new object();
            _captureFlowToken.Value = _captureOwner;   // set in a SYNC call, so the caller's flow carries it from here on
        }
    }
    private static void ReleaseCaptureFlowIfIdle()
    {
        lock (_captureOwnerLock)
            if (!_suppressDrains && !_useCaptureParamSlots && !_keepDrainsDuringCapture) _captureOwner = null;
    }

    /// <summary>
    /// WebGPU only, opt-in: <see cref="RunAsync"/> ends with a SUBMIT (<c>Flush</c>) instead of the final
    /// <c>await SynchronizeAsync()</c>. For callers that only feed the outputs to more GPU work - WebGPU's single
    /// queue orders that work, and any later readback, after this run. MEASURED 2026-10-04: Firefox 156 resolves
    /// <c>onSubmittedWorkDone</c> / <c>mapAsync</c> on a ~100 ms poll even for an empty queue, so the final wait set
    /// Anaglyphohol's video at ~10 FPS there (Chrome ~5 ms). Ignored on every other backend (the Wasm worker pool has
    /// no queue order) and while <see cref="SuppressDrains"/> is set. Mid-run drains are unchanged.
    /// </summary>
    public bool SkipCompletionWait { get; set; }

    /// <summary>The same on CUDA, for a caller whose whole work is on the accelerator's default stream and who reads what comes of the outputs afterwards (the GGUF generator: the next token). The stream keeps the order, as WebGPU's queue does.</summary>
    internal bool SkipCompletionWaitOnCuda { get; set; }

    /// <summary>True when the most recent <see cref="RunAsync"/> submitted without awaiting completion (see <see cref="SkipCompletionWait"/>).</summary>
    public bool LastRunCompletionWaitSkipped { get; private set; }

    /// <summary>
    /// CUDA-GRAPH CAPTURE: when true, per-node kernels that upload a small int[] params array route it
    /// through a <see cref="SpawnDev.ILGPU.ML.Kernels.CaptureParamArena"/> instead of a fresh
    /// <c>Allocate1D</c> per call. The arena hands the k-th param-rent of every forward the SAME stable
    /// device buffer (reset on <see cref="ForwardGeneration"/> tick) and SKIPS the H2D upload while
    /// <see cref="SuppressDrains"/> is set. This removes the per-call <c>cuMemAlloc</c> (ILLEGAL during
    /// capture — it crashes with a native access violation) and the per-call <c>CopyFromCPU</c> (a
    /// synchronize, also illegal). When false, kernels keep their normal fresh-alloc + defer-dispose path,
    /// so the browser backends (WebGPU/Wasm) are byte-identical to today. CUDA-only capability.
    /// </summary>
    public static bool UseCaptureParamSlots
    {
        get => _useCaptureParamSlots && InCaptureFlow;
        set { if (value) ClaimCaptureFlow(); _useCaptureParamSlots = value; ReleaseCaptureFlowIfIdle(); }
    }
    private static bool _useCaptureParamSlots;

    /// <summary>
    /// Under <see cref="SuppressDrains"/>, return a consumed buffer to the pool IMMEDIATELY instead of
    /// deferring it to the next drain. Default true - the behaviour a capture pass has always had.
    /// </summary>
    /// <remarks>
    /// ⚠️ WHY IT IS A SWITCH. The capture pass runs a forward that must be BIT-IDENTICAL to a plain one, and
    /// MEASURED 2026-09-03 on ZipVoice's fm_decoder it is not: with <c>SuppressDrains</c> alone, and no
    /// capture or replay anywhere near it, the forward disagreed with a plain forward in 16,900 of 16,900
    /// values (worst 0.716364), while the other three regime flags each changed nothing
    /// (<c>Pipeline_ZipVoice_CaptureReplayFidelity</c>). <c>SuppressDrains</c> does two separable things -
    /// it skips the per-node small-value readbacks, and it recycles buffers immediately rather than at a
    /// drain - and telling them apart by reading the code has been tried and did not settle it.
    /// </remarks>
    public static bool CaptureImmediateReturn = true;

    /// <summary>
    /// Set by <see cref="WebGPUGraphCapture"/> around its capture pass: keep the periodic drains (and so the
    /// deferred buffer release) of a normal forward, instead of skipping them like CUDA's capture must.
    /// Default false - CUDA capture and <see cref="WebGPUDecodeCapture"/> are unchanged.
    /// </summary>
    /// <remarks>
    /// 🔴 WITHOUT THEM A WEBGPU CAPTURE PINS EVERY INTERMEDIATE OF THE GRAPH. The capture pass sets
    /// <see cref="SuppressDrains"/>, and immediate return is CUDA-only (it corrupted ZipVoice's WebGPU
    /// capture pass, see the <c>captureImmediate</c> note), so with no drain nothing released during the
    /// recorded forward was ever recycled. MEASURED 2026-09-23, DAv3 at 518 (DA3_MultiView_ScalingSweep,
    /// RTX 4070 12 GB): pool peak during capture 3.9 / 7.4 / 8.3 / 14.3 / 16.1 GB at 1-6 views against a
    /// direct forward's 0.8-2.7 GB, and the replay went from ~55 ms per view to 7.5 s the moment the plan
    /// no longer fit - VRAM pinned at the ceiling, GPU 6-33% busy (WDDM paging). CUDA's capture peak equals
    /// its direct peak.
    /// <para>
    /// A drain inside the recording window is legal on WebGPU (it is a submit-and-wait; the plan records
    /// pipelines, bind groups and dimensions, not encoder boundaries - the final-sync note below measured
    /// exactly this). With the drains, the capture pass recycles buffers on the SAME schedule as a plain
    /// forward - release only after the GPU has finished with them - rather than the immediate reuse that
    /// corrupted ZipVoice. The replay then re-issues that schedule in order.
    /// </para>
    /// <para>
    /// ⚠️ Still NOT safe for every graph: ZipVoice's fm_decoder replays wrong with it too, which is why it is
    /// opt-in per capture - see <see cref="WebGPUGraphCapture.KeepDrainsDuringCapture"/> for what has been
    /// measured and ruled out.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Browser: <see cref="RunAsync"/> gives the page a turn (a 1 ms timer) between nodes once this much host time has passed since the last one (0 = never). A warm run
    /// rarely reaches it; a cold one (kernels generated synchronously inside each node's first Execute) is cut into page-sized pieces instead of one multi-second block.
    /// </summary>
    public static int BrowserYieldMs { get; set; } = 200;

    public static bool KeepDrainsDuringCapture
    {
        get => _keepDrainsDuringCapture && InCaptureFlow;
        set { if (value) ClaimCaptureFlow(); _keepDrainsDuringCapture = value; ReleaseCaptureFlowIfIdle(); }
    }
    private static bool _keepDrainsDuringCapture;

    /// <summary>
    /// Set by <see cref="WebGPUGraphCapture"/> alongside <see cref="KeepDrainsDuringCapture"/>: the recording
    /// plan's work count (dispatches + copies + clears). A node across which it does not move RECORDED
    /// NOTHING - its output holds bytes the plan will never reproduce (a value already sitting in a buffer
    /// when recording began: an If constant branch, a cached value). Such outputs are PINNED for the pass -
    /// never recycled inside the plan - because a later recorded write into that buffer would be replayed
    /// before every read of it after the first. Everything the plan does write recycles normally.
    /// </summary>
    public static Func<int>? CaptureRecordedWorkCounter;

    /// <summary>
    /// DIAGNOSTIC (capture pass with <see cref="CaptureRecordedWorkCounter"/> set): when non-null, every node
    /// that recorded work appends its input and output tensor names and the buffers they view, in execution
    /// order. <see cref="WebGPUGraphCapture"/> turns it into a READ-BEFORE-WRITE report: a buffer the plan
    /// reads before it first writes it holds bytes from OUTSIDE the plan, and a later write into it in the
    /// same plan is replayed before every read after the first.
    /// </summary>
    public static List<(int Node, string Op, string[] InNames, MemoryBuffer?[] InBufs, string[] OutNames, MemoryBuffer?[] OutBufs)>? CaptureAccessLog;


    /// <summary>
    /// DIAGNOSTIC: when non-null, records the first up-to-64 floats of every node's first output, keyed by
    /// output name, in execution order (<see cref="NodeProbeOrder"/>).
    /// </summary>
    /// <remarks>
    /// ⚠️ WHY A PROBE AND NOT MORE REASONING. Two forwards of the same graph can disagree in every output
    /// value, and the only thing that localises it is knowing WHICH NODE first differs. MEASURED 2026-09-03
    /// on ZipVoice's fm_decoder, a forward with <see cref="SuppressDrains"/> set disagreed with a plain
    /// forward in all 16,900 values; four separate hypotheses about which part of the capture regime caused
    /// it were each tested and each was wrong. A first-divergent-node report ends that.
    /// <para>
    /// It SYNCHRONIZES and reads back per node, so it is pessimal by construction and deliberately ignores
    /// <see cref="SuppressDrains"/> - the point is to observe, not to be fast. Never leave it on.
    /// </para>
    /// </remarks>
    public static Dictionary<string, float[]>? NodeProbeFirst64;

    /// <summary>Node output names in execution order, for the run that filled <see cref="NodeProbeFirst64"/>.</summary>
    public static List<string>? NodeProbeOrder;

    /// <summary>
    /// Probe only nodes at or after this index, so the run before it is UNPERTURBED.
    /// </summary>
    /// <remarks>
    /// ⚠️ WHY IT IS NEEDED. MEASURED 2026-09-03 on ZipVoice's fm_decoder: under the full capture regime the
    /// forward disagrees with a plain one in all 16,900 output values, yet with the per-node probe armed for
    /// EVERY node not one of the 4,873 node outputs differed. The probe synchronizes per node, so arming it
    /// everywhere fixes the very thing it is trying to observe - which by itself says the fault is an
    /// ORDERING hazard rather than wrong arithmetic. Windowing keeps the suspect region unperturbed while
    /// still reading values out of it.
    /// </remarks>
    public static int NodeProbeFromIndex;

    /// <summary>Element count of each probed node's first output. Filled alongside <see cref="NodeProbeFirst64"/>.</summary>
    /// <remarks>⚠️ The SIZE is half the evidence. A value that differs because the buffer was never written
    /// looks identical to one that differs because the arithmetic was wrong - until you see that the two
    /// runs allocated different element counts for the same node.</remarks>
    public static Dictionary<string, long>? NodeProbeCounts;

    /// <summary>
    /// CUDA-GRAPH CAPTURE: bumped once at the start of every <see cref="RunAsync"/>. Per-node operators
    /// that hand out stable device "slots" for capture (e.g. <c>FusedAttentionKernel</c>'s params buffer)
    /// reset their per-forward slot counter when this value changes, so the k-th call of a given op gets
    /// the SAME device pointer every forward — the requirement for a captured node to read a stable buffer
    /// the host refreshes between replays. Harmless (a monotonic counter) when capture is not in use.
    /// </summary>
    /// <remarks>
    /// Per FORWARD, not process-wide (2026-11-08): each forward takes the next value of a global sequence and carries it in its own async
    /// flow, so a concurrent session's forward no longer resets a capturing forward's slot cursors mid-pass (see <see cref="SuppressDrains"/>).
    /// </remarks>
    public static long ForwardGeneration
    {
        get => _forwardGeneration.Value;
        set => _forwardGeneration.Value = value;
    }
    private static readonly AsyncLocal<long> _forwardGeneration = new();
    private static long _forwardGenerationSequence;

    /// <summary>
    /// DIAGNOSTIC: incremented each time the Pad readback fallback fires at execute time.
    /// After session-init Pad pre-extraction (InferenceSession 2026-05-05), this should
    /// remain 0 for every well-formed ONNX model. Tests assert == 0 after a Run/RunAsync
    /// to verify pre-extraction covered every Pad node. Reset manually before a run.
    /// </summary>
    public static int PadReadbackFallbackFiredCount;

    /// <summary>
    /// DIAGNOSTIC: stringified info from the last fired Pad readback fallback (path + node + pads tensor name).
    /// Use with <see cref="PadReadbackFallbackFiredCount"/> to identify which Pad node missed pre-extraction.
    /// </summary>
    public static string? LastPadReadbackFallbackInfo;

    /// <summary>
    /// DIAGNOSTIC: times a <c>Slice</c> resolved its window from COMPILE-TIME attributes because the
    /// runtime values were absent this run.
    /// </summary>
    /// <remarks>
    /// 🔴 THIS IS THE SILENT WRONG-ANSWER PATH, AND IT HAS NO OTHER SYMPTOM. A compile-time window is a
    /// PREDICTION made from the branch the compiler could see. Downstream of an <c>If</c> that prediction
    /// can be wrong, and being wrong costs no error: ZipVoice's <c>fm_decoder</c> resolves this Slice for
    /// the then_branch's <c>[1999,48]</c> relative-position table, the else_branch recomputes it as
    /// <c>[2443,48]</c>, and the stale window clamps to 222 rows and then to an EMPTY <c>[0,48]</c> - a
    /// zero-element output SKIPS its operator, so everything downstream reads a buffer nobody wrote.
    /// <para>
    /// MEASURED 2026-09-04 in the SpawnDev.AI demo on WebGPU: utterances that took only the then_branch
    /// (<c>else=0</c>) read back at 100% word overlap, and the first one to take the else_branch
    /// (<c>then=39 else=24</c>) read back at 0% - Whisper reported "[MUSIC PLAYING]". Count this to find
    /// out whether the runtime values were actually available on the branch that matters, instead of
    /// inferring it from the audio.
    /// </para>
    /// Reset manually before a run; see <see cref="ResetSliceAttrFallbackDiagnostics"/>.
    /// </remarks>
    public static int SliceAttrFallbackCount;

    /// <summary>
    /// DIAGNOSTIC: which Slice last fell back, the shape it was slicing, and WHICH runtime params were
    /// missing - the missing one names the producer whose readback did not happen.
    /// </summary>
    public static string? LastSliceAttrFallbackInfo;

    /// <summary>Zero the Slice compile-time-fallback census. See <see cref="SliceAttrFallbackCount"/>.</summary>
    public static void ResetSliceAttrFallbackDiagnostics()
    {
        SliceAttrFallbackCount = 0;
        LastSliceAttrFallbackInfo = null;
    }

    /// <summary>
    /// DIAGNOSTIC: read every node output back and NAME the first one that contains NaN or Infinity.
    /// Set with <c>ML_FIND_NAN=1</c>. Off by default - it reads back every tensor, so it is a hunt, not
    /// a monitor.
    /// </summary>
    /// <remarks>
    /// 🔴 PAIR IT WITH <c>ML_POISON_RENT=1</c>. Reading a buffer nobody wrote is this engine's
    /// characteristic silent failure: pooled memory still holds the PREVIOUS tensor's plausible values,
    /// so the graph completes, the amplitudes look right, and the answer is quietly wrong. Poisoning
    /// turns that read into NaN/Infinity, and this finds the first node it reaches - which is the node
    /// downstream of the real defect, and the first fact worth having.
    /// <para>
    /// MEASURED 2026-09-04 on ZipVoice's <c>fm_decoder</c> at <c>x[1,1210,100]</c> (past the 1000 frames
    /// the precomputed <c>[1999,48]</c> relative-position table covers, so the <c>If</c> takes its
    /// else_branch): plain CUDA raised "an illegal memory access was encountered"; under
    /// <c>ML_POISON_RENT=1</c> the same synthesis COMPLETED and shipped infinities all the way out to the
    /// audio samples. On WebGPU, whose spec clamps out-of-bounds accesses, neither happens - it just
    /// speaks 8.82 s of confident nonsense that Whisper reads back as "[MUSIC PLAYING]".
    /// </para>
    /// </remarks>
    /// <summary>DIAGNOSTIC (<c>ML_TRACE_REFS=substring</c>): every refcount decrement of a matching tensor name (value, PINNED or ABSENT,
    /// and the buffer), to find a tensor that is never released within a forward.</summary>
    public static string? TraceRefsMatch = Environment.GetEnvironmentVariable("ML_TRACE_REFS") is { Length: > 0 } trm ? trm : null;

    /// <summary>DIAGNOSTIC (<c>ML_TRACE_SHAPES=substring</c>): every node whose first output name contains it - input shapes (and small host values), output shape.</summary>
    public static string? TraceShapesPrefix = Environment.GetEnvironmentVariable("ML_TRACE_SHAPES") is { Length: > 0 } tsp ? tsp : null;

    public static bool FindFirstNonFinite { get; set; }
        = Environment.GetEnvironmentVariable("ML_FIND_NAN") is "1" or "true";

    /// <summary>The first node whose output went non-finite. See <see cref="FindFirstNonFinite"/>.</summary>
    public static string? FirstNonFiniteNodeInfo;

    /// <summary>
    /// The first node whose output tensor DECLARES more elements in its shape than its buffer actually
    /// holds - the origin of a read-past-the-data, where <see cref="FirstNonFiniteNodeInfo"/> only names
    /// the first consumer that trips over it. Gated by <see cref="FindFirstNonFinite"/>.
    /// </summary>
    public static string? FirstShortBufferNodeInfo;

    /// <summary>Data layout format (NCHW for ONNX, NHWC for TFLite).</summary>
    public DataFormat Format { get; set; } = DataFormat.NCHW;

    /// <summary>The layout of one node: a graph from TensorFlow has pictures with the channels last, and between them nodes that take them first.</summary>
    private DataFormat FormatOf(Dictionary<string, object> attributes) => attributes.TryGetValue("_data_format", out var own) && own is string name ? name == "NHWC" ? DataFormat.NHWC : DataFormat.NCHW : Format;

    /// <summary>Executors made from now on also keep the keys and values that an ONNX decoder with <c>past_key_values</c> inputs gives, compressed to 4 bits (TurboQuant), for <see cref="InjectKVCacheInputs"/>. Off by default: 4 bits change
    /// the values, and no pipeline of this library reads them back. Until 5.8.87 it was always on, so such a decoder compressed every step for nothing. GGUF models have a store of their own (<see cref="Kernels.KVCachePrecision"/>).</summary>
    public static bool CompressKVCache { get; set; }

    /// <summary>Whether TurboQuant KV cache compression is active for this model (<see cref="CompressKVCache"/>).</summary>
    public bool HasKVCache => _kvCache != null;

    /// <summary>Access to the quantized KV cache (null if model doesn't use KV cache).</summary>
    public QuantizedKVCache? KVCache => _kvCache;

    /// <summary>DIAGNOSTIC: number of GPU intermediate buffers this executor's pool has allocated.
    /// A freshly-recompiled executor starts at 0 and allocates one per distinct intermediate-buffer
    /// size on its first Run — lets the decode loop see whether per-step cost is fresh-pool churn.</summary>
    public int AllocatedBufferCount => _pool.AllocatedBufferCount;

    /// <summary>Bytes of GPU memory this executor's pool holds in its free buckets (Returned, not live).
    /// This is the activation arena a forward leaves behind for the next one to reuse; see
    /// <see cref="ReleaseWorkingMemory"/>.</summary>
    public long PooledFreeBytes => _pool.FreeBucketedBytes;

    /// <summary>
    /// Hand a run's OUTPUT tensors back to the pool. A graph output is rented like any intermediate
    /// but is pinned (never refcount-released) because it is the result, and outside the decode loop
    /// nothing ever returned it: the next run rents the same output NAME and the pool's name record
    /// moves to the new buffer, leaving the old one in <c>_allBuffers</c> with nothing pointing at it.
    /// One leaked set of outputs per forward, forever.
    ///
    /// MEASURED 2026-09-23, SpawnScene DrJohnson, DAv3 multi-view N=6 at 672x672: predicted_depth and
    /// confidence are 2.7M floats each, a 4M-float bucket each, so every joint pass left 32 MiB of
    /// outputs behind (plus the rest), +90 MB/pass over 14 passes, on top of the 3.9 GB arena. The
    /// GPU process was at 7.4 GB dedicated when Chrome dropped the device.
    ///
    /// Call this once the caller has copied or consumed everything it needs from the outputs. After it,
    /// the tensors are invalid. Outputs that alias an input or a weight are skipped (not pool-owned),
    /// and a name the pool no longer records is a no-op, so calling this twice is harmless.
    /// </summary>
    /// <summary>Drops the prior run's outputs from the decode-loop recycling below: the session returns them itself
    /// (<see cref="InferenceSession.OutputsLiveUntilNextRun"/>), by identity, and never while they are an input.</summary>
    internal void ForgetPriorRunOutputs() => _priorRunOutputs = null;

    public void ReturnOutputs(IEnumerable<Tensor> outputs)
    {
        foreach (var t in outputs)
        {
            if (t.Name == null || _weights.ContainsKey(t.Name)) continue;
            _pool.Return(t);
        }
        // The decode loop recycles the prior run's outputs itself at the next RunAsync; those are
        // now already back in the buckets, and returning them a second time after a re-rent of the
        // same name would pool a LIVE buffer.
        _priorRunOutputs = null;
    }

    /// <summary>
    /// Dispose every free (Returned, not live) bucketed buffer in this executor's pool and return the
    /// bytes freed. Live tensors and weights are untouched; the next run re-allocates what it needs.
    ///
    /// The pool keeps every intermediate a forward Returned, bucketed by size, so it can hand them out
    /// again without allocating. That is the right trade while a model is being run back to back, and
    /// the wrong one the moment the run is over and something else needs the GPU: a 6-view DAv3
    /// forward leaves 3.9 GB in the buckets (MEASURED, above), and on WebGPU there is no OOM to
    /// trigger the under-pressure reclaim - <c>createBuffer</c> never throws synchronously, the GPU
    /// process just dies. Pending dispatches are flushed first so nothing in flight is destroyed.
    /// </summary>
    public long ReleaseWorkingMemory()
    {
        if (SuppressDrains) return 0;                          // a capture window: nothing may be freed in it
        _pool.DrainBeforeFree();                               // submits (browser) / waits for (desktop) the pending work: the pool does so only when it has something to free
        long freed = _pool.ReleaseFreeBuffers();
        freed += _registry?.ReleaseScratch() ?? 0;             // the kernels' own scratch (12-12: SpawnGen releases its SD VAE executor after each decode)
        return freed + DropFold();                             // 12-23: a vision tower's resized position embedding, one copy for each size of picture
    }

    // The kept results of the nodes that do not depend on an input (see FoldInputIndependentNodes); the next forward records them again. Only when no launch reads them any more. No output shares their buffers (a Reshape hands on a
    // tensor with one reader left, these never are) and no captured graph binds them (a capture runs every node). Returns the bytes freed.
    private long DropFold()
    {
        long freed = 0;
        if (_foldBuffers != null) foreach (var b in _foldBuffers) { freed += b.LengthInBytes; b.Dispose(); }
        _foldBuffers = null; _foldTensors = null; _foldValues = null; _foldInterp = null; _foldReady = false;
        return freed;
    }

    /// <summary>Quantized weight byte buffers on GPU (Q4_0, Q8_0, etc.)
    /// for fused dequantization during MatMul.</summary>
    private readonly Dictionary<string, ArrayView1D<byte, Stride1D.Dense>>? _quantizedWeights;

    /// <summary>The quantized weight byte-view map this executor was constructed with (null when the
    /// model has no quantized weights). A shape-recompiled executor MUST be constructed with the SAME
    /// map as the base executor — quantized weights are session-lifetime GPU buffers shared across all
    /// per-shape executors. InferenceSession.RecompileForShapes reads it from here; omitting it routes
    /// every quantized MatMul/Gather to the F32 path against a ShapeOnly tensor's empty view (a CUDA
    /// illegal memory access at the first quantized node — the gemma4 seq&gt;1 fault, 2026-06-12).</summary>
    internal Dictionary<string, ArrayView1D<byte, Stride1D.Dense>>? QuantizedWeights => _quantizedWeights;

    /// <summary>Names of tensors whose ONNX-declared dtype is integer
    /// (INT8/16/32/64, UINT8/16/32/64, BOOL). Built once at session-init by
    /// walking initializer dtypes + integer-producing op outputs + propagating
    /// through dtype-preserving / binary ops. See <see cref="BuildTensorTypes"/>.</summary>
    private readonly HashSet<string> _integerTensorNames;

    /// <summary>The ONNX element type of every tensor, as far as the graph tells. The integer names above are those of an integer type.</summary>
    private readonly Dictionary<string, int> _tensorTypes;

    /// <summary>Output tensor names whose ≤64-elem mid-graph readback is provably unnecessary and is
    /// SKIPPED (built once at construction by <see cref="BuildReadbackSkipSet"/>). These are
    /// feature/data tensors — e.g. LayerNorm ReduceMean/Add/Sqrt intermediates — that no downstream op
    /// consumes as a runtime-constant value, only as a GPU tensor. The eager ≤64 readback grabbed them
    /// anyway (they're small + token-dependent so the warm cache can't elide them), costing ~2.7s/step
    /// on WebGPU GPT-2 (53 readbacks) for values nothing reads. See <see cref="BuildReadbackSkipSet"/>
    /// for the safety rules (never skips anything a value-needing op consumes).</summary>
    private readonly HashSet<string> _readbackSkipNames;
    private Func<string, bool>? _isInitializerFunc;
    private Func<string, bool> _isInitializer => _isInitializerFunc ??= _weights.ContainsKey;
    /// <summary>Graph inputs a node reads DIRECTLY as a host value (TopK's K, Range's bounds, a Reshape target...).
    /// Every other host value is a node output, read back after its node runs; a graph input has no producing node,
    /// so these were never read at all - TopK with K as an input ran with the compile-time upper bound (2026-10-01).
    /// Direct slots only: an input reaching a host value through other ops is read back at those ops' outputs.</summary>
    private readonly string[] _hostValueGraphInputs;

    /// <summary>
    /// Values of graph inputs the caller already has on the host, for the next run: an operator that needs one reads it here and not from the device. Set before every run by whoever
    /// runs a body of If, Loop or Scan; they belong to one run.
    /// </summary>
    internal IReadOnlyDictionary<string, float[]>? HostInputValues { get; set; }
    /// <summary>DIAGNOSTIC: count of names in <see cref="_readbackSkipNames"/> for the most recently
    /// constructed executor.</summary>
    public static int LastReadbackSkipCount;

    /// <summary>Number of integer-typed tensors identified by BuildTensorTypes
    /// in the most recently constructed GraphExecutor. Diagnostic for verifying that
    /// dtype propagation is reaching Div / Mul / Mod chains it needs to.</summary>
    public static int LastIntegerTensorCount;
    /// <summary>Snapshot of the integer-tensor-name set built by the most recently
    /// constructed GraphExecutor. Diagnostic; cleared and overwritten per construction.</summary>
    public static List<string> LastIntegerTensorNames = new();
    /// <summary>Size of CompiledGraph.InitializerDataTypes at GraphExecutor construction
    /// time (or -1 if null). Diagnostic to verify dtype plumbing is reaching the executor.</summary>
    public static int LastInitializerDataTypesCount;
    /// <summary>Number of Div ops in the most recent RunAsync where all inputs were
    /// flagged integer and TruncateInPlace was applied. Useful for verifying that the
    /// MoveNet Cast(int)→Div(int,int) floordiv chain is actually being trunc'd.
    /// Reset to 0 at the start of every RunAsync.</summary>
    public static int LastRunIntegerDivCount;

    /// <summary>DIAGNOSTIC: number of mid-graph small-tensor (≤64-elem) runtime-constant readbacks
    /// (each a SynchronizeAsync + CopyToHostAsync GPU round-trip) in the most recent RunAsync. With
    /// const-folding (enableOptimization) these shape/scalar values are computed at compile time and
    /// this drops toward 0. Reset at the start of every RunAsync.</summary>
    public static int LastRunReadbackCount;

    /// <summary>
    /// Opt-in (null = off, zero cost) HOST profile of a forward by op type: wall time of each node's WHOLE loop iteration
    /// (input gather, shape work, rents/releases, Execute, readbacks, drains - everything the executor does for that node)
    /// plus the WebGPU dispatches, readbacks and drains it caused. Set to a fresh dictionary before a run, read after.
    /// Built to find where an UNCAPTURED browser forward spends time between dispatches (DAv3 518: ~1.75 s of 3 s).
    /// </summary>
    public static Dictionary<string, OpProfileEntry>? OpProfile { get; set; }
    public sealed class OpProfileEntry
    {
        public int Count;
        public double WallMs;
        public long Dispatches;
        public int Readbacks;
        public int Drains;
        /// <summary>WebGPU: submits during the node's iteration, the host ms in them, and the host ms in SpawnDev.ILGPU's launch call.</summary>
        public long Submits;
        public double SubmitMs, LaunchMs;
        /// <summary>Managed bytes allocated on this thread during the node's iteration (GC pressure).</summary>
        public long AllocBytes;
    }
    /// <summary>DIAGNOSTIC: total wall-clock ms spent in those mid-graph readbacks. Reset per RunAsync.</summary>
    public static double LastRunReadbackMs;
    /// <summary>DIAGNOSTIC: "OpType:outName" of every mid-graph readback that actually fired in the most
    /// recent RunAsync (i.e. NOT skipped by the warm shape-readback cache). In warm fixed-shape decode this
    /// is the RESIDUAL set — the per-step token-dependent readbacks the cache can't elide. Reset per RunAsync.
    /// Used to decide whether those readbacks are even needed downstream (vs pure-data waste).</summary>
    public static List<string> LastRunReadbackNames = new();

    /// <summary>DIAGNOSTIC: total wall-clock ms of the entire most-recent RunAsync (executor-internal,
    /// excludes the session's recompile and the caller's logits readback). Combined with
    /// <see cref="LastRunReadbackMs"/> and <see cref="LastRunSyncDrainMs"/> this partitions per-token
    /// decode time into readback round-trips / periodic GPU sync-drains / (dispatch+CPU+alloc) residual.
    /// Reset per RunAsync.</summary>
    public static double LastRunTotalMs;
    /// <summary>DIAGNOSTIC: count of the periodic <see cref="SyncIntervalNodes"/> command-buffer drains
    /// plus the one final drain in the most recent RunAsync (each an <c>await SynchronizeAsync()</c> that
    /// forces GPU completion). These are NOT the shape readbacks — they carry no host copy. Reset per RunAsync.</summary>
    public static int LastRunSyncDrainCount;
    /// <summary>How often the most recent run waited for the device at a drain point or at its end: <see cref="LastRunSyncDrainCount"/> less the drain points that only submit or do nothing.</summary>
    internal static int LastRunDeviceWaits;
    /// <summary>DIAGNOSTIC: total wall-clock ms spent in those periodic + final GPU sync-drains. Reset per RunAsync.</summary>
    public static double LastRunSyncDrainMs;
    /// <summary>DIAGNOSTIC: how many of the periodic drains the deferred-release BYTE cap fired (the rest are the
    /// node cadence plus the final drain). Reset per RunAsync.</summary>
    public static int LastRunSyncDrainByBytesCount;

    /// <summary>DIAGNOSTIC: total bytes of intermediates deferred for release across the most recent
    /// RunAsync, and the largest backlog reached before a drain cleared it. Reset per RunAsync.</summary>
    /// <remarks>
    /// 🔴 THESE SAY WHETHER A DRAIN COUNT IS INHERENT OR A SYMPTOM. Drains fire on EITHER the node cadence
    /// or <see cref="MaxPendingReleaseBytesOverride"/>, so when the cadence is set above the node count -
    /// as Kokoro's is - every drain is the BYTE CAP, and the drain count is really a statement about how
    /// much intermediate memory the graph churns. Without these you can see that a pass drained 4 times and
    /// have no idea whether that is 4 x 2 GiB of genuine traffic or one runaway allocation re-tripping it.
    /// </remarks>
    public static long LastRunDeferredReleaseBytes;
    /// <summary>Largest <c>pendingReleaseBytes</c> backlog reached in the most recent RunAsync.</summary>
    public static long LastRunPeakPendingReleaseBytes;

    // ── Cumulative counters, across MANY RunAsync calls ────────────────────────────────────────────────
    //
    // ⚠️ WHY THESE EXIST. Every LastRun* field above is overwritten by the NEXT RunAsync, so for a pipeline
    // that runs the graph more than once they describe only the final call. That is most of what we run:
    // Whisper is one encoder pass plus N decoder steps, ZipVoice is NumSteps Euler iterations. Reading
    // LastRunTotalMs after a 13.6 s transcription reports one decode step and looks reassuringly small,
    // which is worse than no number at all - it is a measurement that invites the wrong conclusion.
    //
    // Usage: CumulativeReset() before the pipeline call, read the Cumulative* fields after. They are
    // deliberately caller-driven rather than auto-resetting, because only the caller knows where one
    // logical operation begins and ends.
    //
    // ⚠️ Static and NOT thread-safe, exactly like the LastRun* fields they extend. One inference at a time
    // per process is the existing contract here (the engines each hold a load gate); if that ever changes
    // these need to move onto the executor instance along with everything above them.

    /// <summary>Number of <see cref="RunAsync"/> calls since <see cref="CumulativeReset"/>.</summary>
    public static int CumulativeRunCount;
    /// <summary>Summed <see cref="LastRunTotalMs"/> since <see cref="CumulativeReset"/>.</summary>
    public static double CumulativeTotalMs;
    /// <summary>Summed <see cref="LastRunReadbackCount"/> since <see cref="CumulativeReset"/>.</summary>
    public static int CumulativeReadbackCount;
    /// <summary>Summed <see cref="LastRunReadbackMs"/> since <see cref="CumulativeReset"/>.</summary>
    public static double CumulativeReadbackMs;
    /// <summary>Summed <see cref="LastRunSyncDrainCount"/> since <see cref="CumulativeReset"/>.</summary>
    public static int CumulativeSyncDrainCount;
    /// <summary>Summed <see cref="LastRunSyncDrainMs"/> since <see cref="CumulativeReset"/>.</summary>
    public static double CumulativeSyncDrainMs;

    /// <summary>Zero the cumulative counters. Call immediately before the operation being measured.</summary>
    public static void CumulativeReset()
    {
        CumulativeRunCount = 0;
        CumulativeTotalMs = 0;
        CumulativeReadbackCount = 0;
        CumulativeReadbackMs = 0;
        CumulativeSyncDrainCount = 0;
        CumulativeSyncDrainMs = 0;
    }

    /// <summary>DIAGNOSTIC (VAE-decode "external Instance reference no longer exists" hunt): the node index the
    /// executor is CURRENTLY at, published every node so <see cref="Tensors.BufferPool"/> can name the node an
    /// under-pressure <c>AllocateWithReclaim</c> reclaim (buffer dispose) fired at. -1 when no run is active.</summary>
    public static int CurrentRunNodeIndex = -1;

    /// <summary>
    /// The scratch buffers node <paramref name="n"/> rented (see <see cref="Tensors.BufferPool.SwapScratchSink"/>)
    /// that may go back to the pool: all of them except any one of n's outputs still views. Clears
    /// <paramref name="nodeScratch"/>. Shared by <see cref="Run"/> and <see cref="RunAsync"/>.
    /// </summary>
    /// <remarks>
    /// An escaped buffer outlives the node, so recycling it would alias a live value. SplitToSequence's pieces live on
    /// in a host Sequence: they go back at the end of the run. An op may hand a temp out as its output: that one
    /// stays out of the pool, which is what every unnamed Rent used to do.
    /// ⚠️ RAW buffers on both sides: a view's <c>Buffer</c> is the raw accelerator buffer, NOT the
    /// <c>MemoryBuffer1D</c> wrapper the pool holds (<c>MemoryBuffer&lt;TView&gt;.Buffer =&gt; View.Buffer</c>),
    /// so the scratch side compares <c>b.Buffer</c>.
    /// </remarks>
    /// <param name="inLists">Gets the buffers that lie in a list the node gave: <see cref="GiveLists"/>.</param>
    private static List<MemoryBuffer1D<float, Stride1D.Dense>> TakeReleasableScratch(
        List<MemoryBuffer1D<float, Stride1D.Dense>> nodeScratch, CompiledNode? n,
        Dictionary<string, Tensor> tensors, Dictionary<string, HalfTensor>? halfTensors,
        Dictionary<string, OnnxValue> hostValues, List<MemoryBuffer1D<float, Stride1D.Dense>> inLists)
    {
        HashSet<MemoryBuffer>? escaped = null, listed = null;
        void Escape(MemoryBuffer? b) { if (b != null) (escaped ??= new HashSet<MemoryBuffer>(ReferenceEqualityComparer.Instance)).Add(b); }
        void EscapeView(ArrayView1D<float, Stride1D.Dense> v) { try { Escape(((IArrayView)v).Buffer); } catch { } }
        if (n != null)
            foreach (var outName in n.OutputNames)
            {
                if (string.IsNullOrEmpty(outName)) continue;
                if (tensors.TryGetValue(outName, out var t)) EscapeView(t.Data);
                if (halfTensors != null && halfTensors.TryGetValue(outName, out var h)) { try { Escape(((IArrayView)h.Data).Buffer); } catch { } }
                if (hostValues.TryGetValue(outName, out var hv)) Operators.ListValues.AddBuffers(hv, listed ??= new HashSet<MemoryBuffer>(ReferenceEqualityComparer.Instance));
            }
        var release = new List<MemoryBuffer1D<float, Stride1D.Dense>>(nodeScratch.Count);
        foreach (var b in nodeScratch)
            if (escaped?.Contains(b.Buffer) == true) continue;
            else if (listed?.Contains(b.Buffer) == true) inLists.Add(b);
            else release.Add(b);
        nodeScratch.Clear();
        return release;
    }

    /// <summary>
    /// Values from outside that are lists (<see cref="Operators.ListValues"/>), for the next run of a body: what the graph around it holds, or a state of its loop. Set before every run.
    /// </summary>
    internal Dictionary<string, OnnxValue>? HostInputs { get; set; }

    private Operators.ListOutputs? _givenLists;

    /// <summary>
    /// The outputs of the run just finished that are lists. Their elements stay valid until <see cref="ReturnLists"/> (or the next run); <paramref name="forGood"/>: until the caller
    /// gives each buffer back to <see cref="Pool"/>.
    /// </summary>
    internal Operators.ListOutputs? TakeLists(bool forGood = false)
    {
        var lists = _givenLists;
        if (forGood) _givenLists = null;
        return lists;
    }

    /// <summary>The caller of the last run has copied what it needs of <see cref="TakeLists"/>.</summary>
    internal void ReturnLists()
    {
        if (_givenLists != null) foreach (var b in _givenLists.Buffers) _pool.ReturnScratch(b);
        _givenLists = null;
    }

    /// <summary>A run is over: the elements of its lists go back to the pool, except those of lists that are outputs.</summary>
    private void GiveLists(Dictionary<string, OnnxValue> hostValues, List<MemoryBuffer1D<float, Stride1D.Dense>> inLists, Action<MemoryBuffer1D<float, Stride1D.Dense>> giveBack)
    {
        if (hostValues.Count == 0) return;
        Operators.ListOutputs? given = null;
        var needed = new HashSet<MemoryBuffer>(ReferenceEqualityComparer.Instance);
        foreach (var name in _graph.OutputNames)
            if (hostValues.TryGetValue(name, out var value) && Operators.ListValues.IsList(value))
            {
                (given ??= new Operators.ListOutputs()).Values[name] = value;
                Operators.ListValues.AddBuffers(value, needed);
            }
        foreach (var b in inLists)
            if (needed.Contains(b.Buffer)) given!.Buffers.Add(b); else giveBack(b);
        inLists.Clear();
        _givenLists = given;
    }

    private Dictionary<string, OnnxValue> StartHostValues()
    {
        ReturnLists();
        return HostInputs != null ? new Dictionary<string, OnnxValue>(HostInputs, StringComparer.Ordinal) : new Dictionary<string, OnnxValue>(StringComparer.Ordinal);
    }

    /// <summary>DIAGNOSTIC: op type of the node at <see cref="CurrentRunNodeIndex"/>, so a pool miss can name the
    /// operator that rented it (see <see cref="Tensors.BufferPool.RecentFreshAllocNames"/>). Null when no run is active.</summary>
    public static string? CurrentRunOpType;

    /// <summary>
    /// The intermediate-tensor pool this executor rents from. Exposed so a session can hand the SAME pool
    /// to the executors it recompiles for other input shapes - see <paramref name="sharedPool"/>.
    /// </summary>
    public Tensors.BufferPool Pool => _pool;

    /// <summary>True when this executor created its pool and must therefore dispose it.</summary>
    private readonly bool _ownsPool;

    /// <summary>True when this executor built its own kernel helpers rather than sharing the registry's.</summary>
    private readonly bool _ownsKernels;

    /// <param name="sharedPool">
    /// An existing intermediate pool to rent from instead of creating one.
    /// </param>
    /// <remarks>
    /// 🔴 WHY THIS PARAMETER EXISTS. A pool per executor is correct until a session recompiles for a new
    /// INPUT SHAPE, which it does whenever a sequence length changes - and then the new executor starts
    /// with an EMPTY pool and re-allocates every intermediate from the device. For a model whose input
    /// length changes on every call (any TTS utterance, any chat turn) that is every call.
    /// <para>
    /// MEASURED on Kokoro in the demo's browser worker, the same sentence twice: a NEW shape cost
    /// <b>1,491 device allocations</b> for one 1,850-node forward and ran at RTF 1.81x; the REPEAT, which
    /// hit the shape-executor cache and therefore a warm pool, cost <b>5</b> and ran at <b>0.75x</b>. The
    /// difference is not per-node dispatch cost, though it lands in the same "residual" column and looks
    /// exactly like it - and reading it as such is how the same number was called a "worker gap" for days.
    /// </para>
    /// <para>
    /// ⚠️ OWNERSHIP. Whoever creates the pool disposes it. An executor handed a shared pool must not,
    /// or the next executor rents from a disposed one - the same rule as the accelerator itself.
    /// </para>
    /// </remarks>
    public GraphExecutor(Accelerator accelerator, CompiledGraph graph,
        Dictionary<string, Tensor> weights, Dictionary<string, float[]>? constantValues = null,
        Dictionary<string, ArrayView1D<byte, Stride1D.Dense>>? quantizedWeights = null,
        Operators.OperatorRegistry? registry = null,
        Tensors.BufferPool? sharedPool = null)
    {
        _accelerator = accelerator;
        _graph = graph;
        _ownsPool = sharedPool == null;
        _pool = sharedPool ?? new BufferPool(accelerator);
        _weights = UploadOptimizerFoldedInitializers(accelerator, graph, weights, out _optimizerFoldedBuffers);
        _constantValues = MergeOptimizerFoldedValues(graph, constantValues);
        _quantizedWeights = quantizedWeights;
        _registry = registry;
        // 🔴 THE REGISTRY ALREADY OWNS THESE, and building a second set per executor is what makes a
        // recompiled shape expensive. Each of these classes caches its ILGPU kernels in INSTANCE fields
        // (`_roundKernel ??= LoadAutoGroupedStreamKernel(...)`), so a fresh set starts with every cache
        // empty and the first forward re-loads every kernel it touches.
        //
        // MEASURED on Kokoro in the demo's browser worker, the same sentence on a NEW input shape versus a
        // REPEAT that hits the shape-executor cache: 3,036 ms of residual against 1,635 ms, a 1,401 ms
        // penalty of which the device allocations account for **39 ms** and the four WebGPU dispatch
        // phases for **80 ms**. Neither is the cost; a per-executor kernel cache that starts empty is.
        //
        // ⚠️ OWNERSHIP, and it removes a hazard rather than adding one. OperatorRegistry.Dispose already
        // documents that an executor tearing down ITS copies can unload a module out from under the
        // registry's (MEASURED: 0xC0000005 in cuModuleUnload). One owner, one disposal, no such race.
        _ownsKernels = registry == null;
        _ew = registry?.ElementWise ?? new ElementWiseKernels(accelerator);
        _precisionAware = registry?.PrecisionAware ?? new PrecisionAwareKernels(accelerator);
        _normalization = registry?.Normalization ?? new NormalizationKernels(accelerator);
        LastInitializerDataTypesCount = graph.InitializerDataTypes?.Count ?? -1;
        _tensorTypes = BuildTensorTypes(graph);
        _integerTensorNames = _tensorTypes.Where(t => IsIntegerType(t.Value)).Select(t => t.Key).ToHashSet();
        LastIntegerTensorCount = _integerTensorNames.Count;
        LastIntegerTensorNames = _integerTensorNames.ToList();
        _readbackSkipNames = BuildReadbackSkipSet(graph);
        _hostValueGraphInputs = HostValueGraphInputs(graph, _weights);
        LastReadbackSkipCount = _readbackSkipNames.Count;

        // Auto-detect KV cache pattern
        var inputShapes = new Dictionary<string, int[]>();
        // ⚠️ Seed from the graph's declared INPUTS first. This dictionary used to be built ONLY from
        // `weights`, but `past_key_values.*` are graph INPUTS and never weights - so the analyzer's
        // `KVCachePoint.Shape` was null for EVERY model, and QuantizedKVCache silently fell back to a
        // hardcoded 12 heads x 64. That guess is exactly right for the GPT-2 family, which is why nothing
        // ever caught it; MEASURED 2026-08-30 on whisper-tiny (6 heads), the cache sized itself for
        // 12*64=768 while the executor handed it the true 384-element vector, and TurboQuant's
        // ComputeNorms read 384 floats past the end of the buffer.
        foreach (var (name, shape) in graph.InputShapes)
            if (!string.IsNullOrEmpty(name) && shape is { Length: > 0 })
                inputShapes[name] = shape;
        foreach (var node in graph.Nodes)
        {
            for (int i = 0; i < node.InputNames.Length; i++)
            {
                var name = node.InputNames[i];
                if (!string.IsNullOrEmpty(name) && weights.TryGetValue(name, out var wt))
                    inputShapes[name] = wt.Shape;
            }
        }
        _kvCacheInfo = KVCacheAnalyzer.Analyze(graph.InputNames, graph.OutputNames, inputShapes);

        if (CompressKVCache && _kvCacheInfo.ShouldQuantize)
        {
            try
            {
                _kvCache = new QuantizedKVCache(accelerator, _kvCacheInfo);

                // Build lookup maps for fast output interception
                _presentKeyOutputToLayer = new Dictionary<string, int>();
                _presentValueOutputToLayer = new Dictionary<string, int>();
                foreach (var layer in _kvCacheInfo.Layers)
                {
                    _presentKeyOutputToLayer[layer.PresentKeyOutput] = layer.LayerIndex;
                    _presentValueOutputToLayer[layer.PresentValueOutput] = layer.LayerIndex;
                }

                if (VerboseLogging)
                    Console.WriteLine($"[GraphExecutor] TurboQuant KV cache enabled: {_kvCacheInfo.NumLayers} layers, headDim={_kvCacheInfo.Layers[0].HeadDim}");
            }
            catch (Exception ex)
            {
                // KV cache allocation failed (e.g., insufficient GPU memory) — fall back to no cache
                if (VerboseLogging)
                    Console.WriteLine($"[GraphExecutor] TurboQuant KV cache disabled: {ex.Message}");
                _kvCache = null;
                _kvCacheInfo = null;
            }
        }
    }

    /// <summary>
    /// Run inference. Input tensors are provided by name.
    /// Returns output tensors by name.
    /// </summary>
    public Dictionary<string, Tensor> Run(Dictionary<string, Tensor> inputs)
    {
        // Node-scoped scratch, as in RunAsync (see TakeReleasableScratch), except returned right after the node
        // like this path's other releases: every browser backend orders a host write after the dispatches
        // already queued against that buffer (WebGPU flushes first, Wasm snapshots on the race, WebGL uploads
        // before the next dispatch), so the next Rent's CopyFromCPU cannot reach a kernel still pending.
        // Restores the caller's sink and published node: SubgraphRunner runs If/Loop/Scan bodies through here,
        // INSIDE an outer node.
        var nodeScratch = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        int prevNode = CurrentRunNodeIndex;
        string? prevOp = CurrentRunOpType;
        var prevSink = _pool.SwapScratchSink(SuppressDrains || UseCaptureParamSlots ? null : nodeScratch);
        _pool.BeginPlannedRun(this, PlannedReuseEligible);
        var held = new HeldByRun();
        try { return RunCore(inputs, nodeScratch, held); }
        catch when (held.GiveBack != null) { held.GiveBack(); throw; }        // reused in order, as after each node of this path
        finally { _pool.EndPlannedRun(this); CurrentRunNodeIndex = prevNode; CurrentRunOpType = prevOp; _pool.SwapScratchSink(prevSink); }
    }

    private Dictionary<string, Tensor> RunCore(Dictionary<string, Tensor> inputs, List<MemoryBuffer1D<float, Stride1D.Dense>> nodeScratch, HeldByRun held)
    {
        // Tensor registry: maps value names to tensors
        var tensors = new Dictionary<string, Tensor>();
        // Host-side Sequence/Optional/String/Bytes values (shared for the whole run).
        var hostValues = StartHostValues();
        var inLists = new List<MemoryBuffer1D<float, Stride1D.Dense>>();

        // Register inputs
        foreach (var (name, tensor) in inputs)
            tensors[name] = tensor;

        // Register weights/initializers
        foreach (var (name, tensor) in _weights)
            tensors[name] = tensor;

        // Reference counting: track how many more times each tensor is needed as input.
        // When a tensor's ref count reaches 0, return it to the pool to free GPU memory.
        var refCounts = new Dictionary<string, int>();
        var outputNameSet = new HashSet<string>(_graph.OutputNames);
        foreach (var node in _graph.Nodes)
        {
            foreach (var inputName in node.RefInputNames)
            {
                if (!string.IsNullOrEmpty(inputName))
                    refCounts[inputName] = refCounts.GetValueOrDefault(inputName, 0) + 1;
            }
        }
        // Mark graph outputs as "never release"
        foreach (var name in outputNameSet)
            refCounts[name] = int.MaxValue;
        // Mark weights as "never release"
        foreach (var name in _weights.Keys)
            refCounts[name] = int.MaxValue;
        // Mark external inputs as "never release"
        foreach (var name in inputs.Keys)
            refCounts[name] = int.MaxValue;

        Tensor?[]? running = null;     // the outputs of the node that runs, until they are in `tensors`
        if (!SuppressDrains) held.GiveBack = () =>
        {
            foreach (var b in nodeScratch) _pool.ReturnScratch(b);
            foreach (var b in inLists) _pool.ReturnScratch(b);
            foreach (var (name, t) in tensors)
                if (refCounts.TryGetValue(name, out int uses) && uses > 0 && (uses < int.MaxValue || outputNameSet.Contains(name) && !inputs.ContainsKey(name) && !_weights.ContainsKey(name))) _pool.Return(t);
            foreach (var t in running ?? Array.Empty<Tensor?>()) if (t != null) _pool.Return(t);
        };

        // Runtime constant values: starts with initializer constants, grows as small
        // intermediate tensors (shape vectors, scalars) are captured back to CPU.
        // This enables operators like Slice, Reshape, Expand to resolve their parameters
        // from runtime-computed shape tensors (Shape→Gather→Concat chains in transformers).
        var runtimeConstants = _constantValues != null
            ? new Dictionary<string, float[]>(_constantValues)
            : new Dictionary<string, float[]>();

        // Remove stale compile-time constants for dynamically-computed node outputs.
        // These may have been computed with different input dimensions at compile time.
        // KEEP: Constant node outputs (fixed model values like indices, scales, axes).
        // CLEAR: Shape, Gather, Concat, Slice, etc. outputs that depend on input dims.
        var constantNodeOutputs = new HashSet<string>(
            _graph.Nodes.Where(n => n.OpType == "Constant").SelectMany(n => n.OutputNames));
        foreach (var node in _graph.Nodes)
        {
            if (node.OpType == "Constant") continue;
            foreach (var outName in node.OutputNames)
                if (!constantNodeOutputs.Contains(outName))
                    runtimeConstants.Remove(outName);
        }

        if (HostInputValues != null)
            foreach (var (name, values) in HostInputValues) runtimeConstants[name] = values;
        // Host-value graph inputs (see _hostValueGraphInputs). Sync copy: desktop backends only, as below.
        foreach (var hvName in _hostValueGraphInputs)
            if (!runtimeConstants.ContainsKey(hvName) && inputs.TryGetValue(hvName, out var hvT)
                && hvT.ElementCount > 0 && hvT.ElementCount <= 64)
            {
                try
                {
                    var stage = ReadbackStagingView(hvT.ElementCount);
                    stage.CopyFrom(hvT.Data.SubView(0, hvT.ElementCount));
                    _accelerator.Synchronize();
                    runtimeConstants[hvName] = _readbackStaging!.View.SubView(0, hvT.ElementCount).GetAsArray1D();
                }
                catch (NotSupportedException) { /* Browser/WASM backend - no sync copy; use RunAsync */ }
            }

        // Execute each node in topological order
        int nodeIdx = 0;
        double workSinceSubmit = 0;   // estimated FLOPs queued since the last submit (WebGPU; see SubmitWorkBudgetFlops)
        LastRunWorkSubmitCount = 0;
        foreach (var node in _graph.Nodes)
        {
            CurrentRunNodeIndex = nodeIdx;   // pool-miss / reclaim attribution, as in RunAsync
            CurrentRunOpType = node.OpType;
            if (VerboseLogging)
            {
                var shapeInfo = string.Join(", ", node.OutputShapes.Select(s => $"[{string.Join(",", s)}]"));
                Console.WriteLine($"[GraphExecutor] Node {nodeIdx}/{_graph.Nodes.Length}: {node.OpType} [{string.Join(",", node.InputNames)}] -> [{string.Join(",", node.OutputNames)}] shapes={shapeInfo}");
                Console.Out.Flush();
            }
            // Constant nodes: output is already in weights (stored by extraction script)
            if (node.OpType == "Constant")
            {
                for (int i = 0; i < node.OutputNames.Length; i++)
                {
                    var outName = node.OutputNames[i];
                    if (tensors.ContainsKey(outName)) continue; // Already registered as weight
                    // Allocate empty tensor if not found (shouldn't happen with fixed extraction)
                    var shape = node.OutputShapes.Length > i ? node.OutputShapes[i] : new[] { 1 };
                    tensors[outName] = _pool.Rent(shape, outName);
                }
                continue;
            }

            // Gather input tensors
            var nodeInputs = new Tensor[node.InputNames.Length];
            for (int i = 0; i < node.InputNames.Length; i++)
            {
                var name = node.InputNames[i];
                if (string.IsNullOrEmpty(name)) continue; // Optional inputs
                if (!tensors.TryGetValue(name, out var tensor))
                    throw new InvalidOperationException($"Tensor '{name}' not found (needed by {node.OpType})");
                // Pool-ownership diagnostic — see the identical check on the async path. Both paths carry the
                // same node loop, and instrumenting only one is how a fix here gets believed twice.
                if (Tensors.BufferPool.TracePoolOwnership && _pool.IsReturnedToPool(tensor))
                    _pool.NoteUseAfterReturn($"node {nodeIdx} {node.OpType} input {i}", name);
                nodeInputs[i] = tensor;
            }

            // Use COMPILED shapes by default — they're correct for the compiled input dims.
            // Only override for operators with runtime-dependent shape tensors
            // (Reshape, Slice, Expand, Resize) resolved below. Dynamic input shapes (e.g. a
            // growing decode sequence) are handled by InferenceSession recompiling the graph at
            // the actual shape, so the executor always runs a graph compiled for THESE dims.
            int[][] runtimeOutputShapes = node.OutputShapes;

            // 🔴 RE-INFER WHEN THIS RUN'S INPUT SHAPES ARE NOT THE ONES THE COMPILER PREDICTED FROM.
            // node.OutputShapes is op.InferOutputShapes() evaluated ONCE at compile time. The per-op
            // special cases below patch the operators known to move at runtime (Slice, Reshape, Expand,
            // Pad, Conv, Resize, Squeeze, Range); every OTHER operator keeps the compile-time prediction,
            // and a shape-preserving op fed a bigger tensor than the compiler saw then declares an output
            // SMALLER than its own input - which nothing downstream can detect, because the buffer is
            // allocated to the declared size and the surplus is simply never written.
            // See CompiledNode.CompileTimeInputShapes for the ZipVoice measurement that found this.
            // This is a NO-OP whenever the shapes match compile time (same function, same inputs), so
            // static-shape models are bit-identical; it only fires on genuinely dynamic shapes.
            // ⚠️ ONE INPUT ONLY, AND ONLY WHEN THE OPERATOR ALREADY PROVED IT PRESERVES SHAPE.
            // The first attempt at this re-inferred EVERY node through InferOutputShapes with runtime
            // shapes, on the theory that it could not be worse than the compile-time answer. MEASURED:
            // that broke 8 PMT tests - MobileNetV2, SqueezeNet, GPT-2, the Whisper encoder/decoder and
            // TurboQuant KV-cache captures - with `DivideByZeroException` inside ElementWiseKernels.Scale
            // under AddOperator, i.e. a zero-element output. For an operator whose output depends on more
            // than its first input (broadcast Add, MatMul, Conv), re-inferring from shapes alone is NOT
            // safely better than the prediction.
            //
            // So the rule claims only what it can prove. If, at COMPILE time, this operator returned
            // exactly its single input's shape, it is shape-preserving by its own account - and a
            // shape-preserving op's output is its input's shape at runtime too, whatever that is. That is
            // the entire DynamicQuantizeLinear case (one input; output[0] == input[0]; outputs 1 and 2 are
            // the scalar scale/zero-point and stay as predicted), and it cannot touch a multi-input op.
            if (node.CompileTimeInputShapes is { } ctIn && nodeInputs.Length > 0)
            {
                bool basisChanged = false, allKnown = true;
                // a zero is believed when an input really is empty this run: then it is the data, not a placeholder
                bool anyEmpty = Array.Exists(nodeInputs, t => t != null && t.ElementCount == 0);
                var runIn = new int[nodeInputs.Length][];
                for (int k = 0; k < nodeInputs.Length; k++)
                {
                    // 🔴 AN ABSENT OPTIONAL INPUT IS NOT AN UNKNOWN ONE. This abandoned runtime
                    // re-inference entirely the moment ANY input was null - and ONNX is full of
                    // legitimately omitted optional inputs, so the operators most likely to need
                    // re-inference were the least likely to get it.
                    // MEASURED on Kokoro: LSTM declares `sequence_lens` and the model omits it, so a
                    // bidirectional LSTM fed [35,1,640] kept its compile-time Y shape of [1,2,1,256] - the
                    // sequence collapsed from 35 to 1, and every shape downstream inherited it. The failure
                    // surfaced 500 nodes later, in the vocoder, as an unrelated-looking broadcast error.
                    // ⚠️ Empty is exactly what GraphCompiler passes for an omitted input
                    // (Array.Empty<int>()), so the compile-time and runtime bases stay directly comparable
                    // and an absent input can never read as "changed".
                    var t = nodeInputs[k];
                    var rs = t?.Shape ?? Array.Empty<int>();
                    runIn[k] = rs;
                    if (k >= ctIn.Length || ctIn[k] == null || !ctIn[k].AsSpan().SequenceEqual(rs))
                        basisChanged = true;
                }
                if (allKnown && basisChanged)
                {
                    try
                    {
                        var reInferred = node.Operator.InferOutputShapes(runIn, node.Attributes);
                        // ⚠️ EVERY DIMENSION MUST BE > 0, NOT >= 0. A zero anywhere makes a zero-ELEMENT
                        // output, whose operator is then skipped entirely and whose consumers read a buffer
                        // nobody wrote - the same class of defect this re-inference exists to remove.
                        // MEASURED 2026-09-04: accepting `d >= 0` here broke 8 PMT tests (MobileNetV2,
                        // SqueezeNet, GPT-2, Whisper encoder/decoder, TurboQuant KV-cache captures) with
                        // DivideByZeroException inside ElementWiseKernels.Scale under AddOperator - a
                        // broadcast whose re-inferred output had collapsed to zero elements. An operator
                        // that cannot infer a usable shape from shapes alone keeps the compile-time
                        // prediction, which is exactly what it had before.
                        if (reInferred != null && reInferred.Length >= node.OutputNames.Length
                            && reInferred.Take(node.OutputNames.Length).All(s => s != null && s.Length > 0
                                                                                && s.All(d => d > 0 || d == 0 && anyEmpty)))
                            runtimeOutputShapes = reInferred;
                    }
                    catch { /* an operator that cannot infer from shapes alone keeps the prediction */ }
                }
            }

            // Runtime Slice: resolve output shape from compiler-resolved attrs (backend/elide-independent),
            // falling back to runtimeConstants. See the async-path copy for the root cause (Seven's Slice_4).
            if (node.OpType == "Slice" && node.InputNames.Length >= 3)
            {
                var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                // ⚠️ RUNTIME VALUES WIN, compiler-resolved attrs are the FALLBACK - and the four params are
                // taken as ONE GROUP so a runtime `starts` can never be paired with a compile-time `axes`.
                //
                // Seven's fix (preferring the attrs) was for values that are ABSENT at cascade time on WebGPU
                // async / under dispatch-elide, and the fallback below still covers exactly that. But when the
                // runtime values ARE present they are this run's truth, and the compile-time ones are only a
                // prediction - which is wrong whenever the sliced length is not knowable at compile time.
                //
                // MEASURED on ZipVoice's fm_decoder (2026-09-01): the relative-position table comes out of an
                // `If`. The compiler can only see the then_branch's [1999,48] constant, so it resolved this
                // Slice's window for a 1999-row table; at runtime the else_branch RECOMPUTES the table as
                // [2443,48] and the true window is [0,2443). The stale attrs clamped that to 222 rows (and to
                // an EMPTY [0,48] one node later), the zero-element output skipped the operator entirely, and
                // everything downstream read a buffer nobody wrote - NaN under ML_POISON_RENT, plausible
                // garbage without it. A branch is a runtime fact; a Slice downstream of one cannot be resolved
                // at compile time.
                float[]? rtStarts = node.InputNames.Length > 1 ? runtimeConstants.GetValueOrDefault(node.InputNames[1]) : null;
                float[]? rtEnds = node.InputNames.Length > 2 ? runtimeConstants.GetValueOrDefault(node.InputNames[2]) : null;
                // ⚠️ The runtime group is only usable if EVERY param the node actually declares has a runtime
                // value. starts+ends alone is not enough: if the node declares an `axes` input whose value is
                // not available this run, falling back to the positional default would slice a DIFFERENT
                // dimension than the model asked for - silently, and with a plausible shape. Absent inputs are
                // fine (ONNX defines defaults for them); a DECLARED-but-unavailable one is not.
                bool rtDeclaredAvailable(int idx) =>
                    node.InputNames.Length <= idx || string.IsNullOrEmpty(node.InputNames[idx])
                    || runtimeConstants.ContainsKey(node.InputNames[idx]);
                bool useRuntime = rtStarts != null && rtEnds != null
                    && rtDeclaredAvailable(3) && rtDeclaredAvailable(4);
                if (!useRuntime)
                {
                    // See SliceAttrFallbackCount: this is the silent wrong-answer path, so it gets counted
                    // and NAMED. The missing param identifies the producer whose readback did not happen,
                    // which is the actual thing to fix - the fallback itself is only where it surfaces.
                    System.Threading.Interlocked.Increment(ref SliceAttrFallbackCount);
                    LastSliceAttrFallbackInfo =
                        $"{node.OpType} -> {(node.OutputNames.Length > 0 ? node.OutputNames[0] : "?")} "
                        + $"in[{string.Join(",", inShape)}] missing:"
                        + (rtStarts == null ? $" starts({(node.InputNames.Length > 1 ? node.InputNames[1] : "-")})" : "")
                        + (rtEnds == null ? $" ends({(node.InputNames.Length > 2 ? node.InputNames[2] : "-")})" : "")
                        + (!rtDeclaredAvailable(3) ? $" axes({(node.InputNames.Length > 3 ? node.InputNames[3] : "-")})" : "")
                        + (!rtDeclaredAvailable(4) ? $" steps({(node.InputNames.Length > 4 ? node.InputNames[4] : "-")})" : "");
                }
                float[]? starts = useRuntime ? rtStarts : ResolvedShapeAttr(node, "_resolved_starts");
                float[]? ends = useRuntime ? rtEnds : ResolvedShapeAttr(node, "_resolved_ends");
                float[]? axes = useRuntime
                    ? (node.InputNames.Length > 3 && !string.IsNullOrEmpty(node.InputNames[3]) ? runtimeConstants.GetValueOrDefault(node.InputNames[3]) : null)
                    : ResolvedShapeAttr(node, "_resolved_axes");
                float[]? steps = useRuntime
                    ? (node.InputNames.Length > 4 && !string.IsNullOrEmpty(node.InputNames[4]) ? runtimeConstants.GetValueOrDefault(node.InputNames[4]) : null)
                    : ResolvedShapeAttr(node, "_resolved_steps");
                if (starts != null && ends != null)
                {
                    var resolved = inShape.ToArray();
                    for (int si = 0; si < starts.Length; si++)
                    {
                        int ax = axes != null && si < axes.Length ? (int)axes[si] : si;
                        if (ax < 0) ax += resolved.Length;
                        if (ax >= 0 && ax < resolved.Length)
                        {
                            // Long arithmetic: the "to the beginning" sentinel is INT64_MIN, and adding the
                            // dimension to it in int would wrap into a positive number.
                            long sStart = SatFloatToInt(starts[si]);
                            long sEnd = SatFloatToInt(ends[si]);
                            long sStep = steps != null && si < steps.Length ? SatFloatToInt(steps[si]) : 1;
                            if (sStep == 0) sStep = 1;
                            long axDim = resolved[ax];
                            if (sStart < 0) sStart += axDim;
                            if (sEnd < 0) sEnd += axDim;

                            long sliceLen;
                            if (axDim <= 0)
                            {
                                sliceLen = 0;
                            }
                            else if (sStep > 0)
                            {
                                sStart = Math.Clamp(sStart, 0, axDim);
                                sEnd = Math.Clamp(sEnd, 0, axDim);
                                sliceLen = sEnd > sStart ? (sEnd - sStart + sStep - 1) / sStep : 0;
                            }
                            else
                            {
                                // A negative step walks backwards and may legitimately end one BEFORE index 0,
                                // which is what the INT64_MIN sentinel means. The forward clamp (end floored at
                                // 0, step taken as its magnitude) turns "reverse this axis" into an empty slice.
                                sStart = Math.Clamp(sStart, 0, axDim - 1);
                                sEnd = Math.Clamp(sEnd, -1, axDim - 1);
                                sliceLen = sStart > sEnd ? (sStart - sEnd - 1) / (-sStep) + 1 : 0;
                            }
                            // Empty slices ARE valid (e<=s → 0): DAv3's extrinsics builds an EMPTY [.,.,0,4] row
                            // (Slice [3:3] on a size-3 axis, ORT value_info [?,?,0,4]) that a later Concat treats
                            // as a no-op. Rejecting the 0-dim here collapsed the whole shape to the compile-time
                            // rank-2 [1,4] → the extrinsics Concat then crashed on a rank/inner mismatch.
                            resolved[ax] = (int)Math.Max(0, sliceLen);
                        }
                    }
                    if (resolved.All(d => d >= 0))
                        runtimeOutputShapes = new[] { resolved };
                }
            }

            // Reshape is not resolved here: the operator sets the shape when it runs. Doing it here made buffers of the wrong size in attention blocks once.

            // For Expand/Resize, also check runtime constants for dynamic targets
            if (node.OpType == "Expand" && node.InputNames.Length >= 2
                && runtimeConstants.TryGetValue(node.InputNames[1], out var expandTarget))
            {
                var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                int outRank = Math.Max(inShape.Length, expandTarget.Length);
                var resolved = new int[outRank];
                for (int j = 0; j < outRank; j++)
                {
                    int inDim = j < outRank - inShape.Length ? 1 : inShape[j - (outRank - inShape.Length)];
                    int tgtDim = j < outRank - expandTarget.Length ? 1 : (int)expandTarget[j - (outRank - expandTarget.Length)];
                    resolved[j] = inDim == 1 ? tgtDim : tgtDim == 1 ? inDim : Math.Max(inDim, tgtDim);   // broadcast: a 1 takes the other size, 0 included
                }
                runtimeOutputShapes = new[] { resolved };
            }
            if (node.OpType is "Resize" or "Upsample" && nodeInputs[0] != null
                && Operators.ResizePlan.Of(node.OpType, nodeInputs[0]!.Shape, node.Attributes, node.InputNames.Length,
                    slot => slot < node.InputNames.Length && !string.IsNullOrEmpty(node.InputNames[slot]) && runtimeConstants.TryGetValue(node.InputNames[slot], out var given) ? given : null) is { } resize)
                runtimeOutputShapes = new[] { resize.Shape };
            // Runtime Conv output sizing: an upstream dynamic op (e.g. a Resize whose size tensor is only
            // known at runtime) can grow a conv's input beyond its COMPILED shape, leaving the compiled output
            // shape stale and its rented buffer too small for what the kernel actually writes. DAv3-v3's depth
            // head hits this: the final /head Resize resolves 8x16 -> 224x16 at runtime, so /head/output_conv2's
            // output (compiled [.,32,8,16]) is 28x too small for the [.,32,224,16] the kernel produces. Recompute
            // the output spatial dims from the RUNTIME input using the SAME formula ForwardPadded uses, and
            // override ONLY when the result differs from the compiled shape — so every conv whose compiled shape
            // was already correct (compiled input == runtime input) is left untouched (zero regression risk).
            if (node.OpType == "Conv"
                && nodeInputs.Length >= 2 && nodeInputs[0] != null && nodeInputs[1] != null
                && nodeInputs[0]!.Shape.Length == 4 && nodeInputs[1]!.Shape.Length == 4
                && runtimeOutputShapes.Length > 0 && runtimeOutputShapes[0].Length == 4)
            {
                var xShapeC = nodeInputs[0]!.Shape;
                var wShapeC = nodeInputs[1]!.Shape; var formatC = FormatOf(node.Attributes);
                var convCtx = new OnnxOpContext
                {
                    Inputs = nodeInputs,
                    Outputs = System.Array.Empty<Tensor>(),
                    Attributes = node.Attributes,
                    Pool = _pool,
                    Format = formatC,
                    InputNames = node.InputNames,
                };
                var (strideC, strideWC, padTopC, padLeftC, padBottomC, padRightC, dilationHC, dilationWC) =
                    SpawnDev.ILGPU.ML.Operators.ConvOperator.ResolveConv2DSpatialParams(convCtx, xShapeC, wShapeC, formatC);
                var (_, inCC, inHC, inWC) = LayoutHelper.GetDims(xShapeC, formatC);
                var (outCC, _, kHC, kWC) = LayoutHelper.GetWeightDims(wShapeC, formatC);

                // DEPTHWISE: w[0] is NOT the output channel count. A depthwise weight is [1,kH,kW,C] in NHWC
                // (and [C,1,kH,kW] with group==C in NCHW), so GetWeightDims reports outC=1 and the channel
                // axis below would be set to 1 - an inC-times-too-small buffer the depthwise kernel overruns.
                // ConvOperator.InferOutputShapes already resolves this; this override has to AGREE with it,
                // or it replaces a correct compiled shape with a wrong one.
                //
                // Not hypothetical: the recomputed channel count differs from the compiled one on every
                // depthwise conv, so this fired on all of them and corrupted each - EfficientNetLite0 and
                // BlazeFace failed on ALL SIX backends with "DepthwiseConv2D NHWC output buffer too small:
                // output.Length=12544 ... will write 401408". The "only override when it differs, so zero
                // regression risk" reasoning holds for standard convs and inverts here: for depthwise,
                // differing is the SYMPTOM, not the trigger.
                int groupC = convCtx.GetInt("group", 1);
                if (groupC == -1) groupC = inCC;                       // TFLite depthwise sentinel
                if (groupC > 1 && groupC == inCC && (outCC == 1 || outCC == groupC))
                    outCC = inCC;
                int effKHC = dilationHC * (kHC - 1) + 1;
                int effKWC = dilationWC * (kWC - 1) + 1;
                int outHC = (inHC + padTopC + padBottomC - effKHC) / strideC + 1;
                int outWC = (inWC + padLeftC + padRightC - effKWC) / strideWC + 1;
                if (outHC > 0 && outWC > 0)
                {
                    var resolvedC = (int[])xShapeC.Clone();   // rank 4; batch (axis 0) passes through
                    resolvedC[LayoutHelper.ChannelAxis(formatC)] = outCC;
                    resolvedC[LayoutHelper.HeightAxis(formatC)] = outHC;
                    resolvedC[LayoutHelper.WidthAxis(formatC)] = outWC;
                    if (!resolvedC.SequenceEqual(runtimeOutputShapes[0]))
                        runtimeOutputShapes = new[] { resolvedC };
                }
            }
            // Runtime Pad: opset >= 11 has pads as input[1] tensor, not as attribute.
            // PadOperator.InferOutputShapes can't read the tensor value at compile time
            // and returns inputs[0] unchanged — output buffer would be sized to INPUT,
            // but the kernel writes to OUTPUT (input + pads) → OOB. Resolve here.
            // 2026-05-04 Data: surfaced StyleMosaic Wasm hang via PerOpSync diag at
            // disp=176 'Kernel_PadImpl' with items=108M into 102.7M-float V0 buffer.
            if (node.OpType == "Pad")
            {
                // Try runtime constant first
                int[]? padsResolved = null;
                if (node.InputNames.Length >= 2
                    && runtimeConstants.TryGetValue(node.InputNames[1], out var padsTensorRC)
                    && padsTensorRC.Length > 0)
                {
                    padsResolved = ToIntArray(padsTensorRC);
                }
                // Fallback to attribute (opset < 11)
                else if (node.Attributes.TryGetValue("pads", out var padsAttrObj) && padsAttrObj is long[] padsAttr)
                {
                    padsResolved = ToIntArray(padsAttr);
                }

                if (padsResolved != null)
                {
                    var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                    int rank = inShape.Length;
                    if (padsResolved.Length == 2 * rank)
                    {
                        var resolved = new int[rank];
                        for (int j = 0; j < rank; j++)
                            resolved[j] = inShape[j] + padsResolved[j] + padsResolved[rank + j];
                        if (resolved.All(d => d > 0))
                            runtimeOutputShapes = new[] { resolved };
                    }
                }
                else if (node.InputNames.Length >= 2 && nodeInputs.Length > 1 && nodeInputs[1] != null)
                {
                    // DIAGNOSTIC: arriving here means session-init Pad pre-extraction missed this node.
                    System.Threading.Interlocked.Increment(ref PadReadbackFallbackFiredCount);
                    LastPadReadbackFallbackInfo = $"sync output={(node.OutputNames.Length > 0 ? node.OutputNames[0] : "?")} pads={node.InputNames[1]}";
                    if (VerboseLogging) Console.WriteLine($"[GraphExecutor] PAD READBACK FALLBACK FIRED ({LastPadReadbackFallbackInfo}) - session-init pre-extraction missed this node");

                    // Sync path: try sync GPU readback for pads tensor. May NotSupported
                    // on browser backends — that's fine, the async RunAsync() path is what
                    // those backends use anyway.
                    var padsTensor = nodeInputs[1]!;
                    if (padsTensor.ElementCount > 0 && padsTensor.ElementCount <= 32)
                    {
                        try
                        {
                            using var tmp = _accelerator.Allocate1D<float>(padsTensor.ElementCount);
                            _ew.Scale(padsTensor.Data.SubView(0, padsTensor.ElementCount), tmp.View, padsTensor.ElementCount, 1f);
                            _accelerator.Synchronize();
                            var padsHost = tmp.GetAsArray1D();
                            runtimeConstants[node.InputNames[1]] = padsHost;
                            var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                            int rank = inShape.Length;
                            if (padsHost.Length == 2 * rank)
                            {
                                var resolved = new int[rank];
                                for (int j = 0; j < rank; j++)
                                    resolved[j] = inShape[j] + (int)padsHost[j] + (int)padsHost[rank + j];
                                if (resolved.All(d => d > 0))
                                    runtimeOutputShapes = new[] { resolved };
                            }
                        }
                        catch { /* fall through to compiled shapes */ }
                    }
                }
            }

            // Runtime Unsqueeze: re-infer the output shape from the ACTUAL runtime input
            // shape (insert size-1 dims at axes). At compile time, an upstream dynamic op
            // (e.g. Range, whose placeholder shape is [1]) poisons Unsqueeze's compiled output
            // shape, so the buffer is mis-sized and element count collapses. Unsqueeze only
            // inserts size-1 dims, so re-inferring from the real input shape is always safe and
            // preserves element count. (Needed so the position-id range survives Range→Unsqueeze
            // →Reshape into the wpe Gather.)
            if (node.OpType == "Unsqueeze" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                long[]? axesArr = null;
                if (node.Attributes.TryGetValue("axes", out var axObj) && axObj is long[] al) axesArr = al;
                else if (node.InputNames.Length >= 2 && !string.IsNullOrEmpty(node.InputNames[1])
                    && runtimeConstants.TryGetValue(node.InputNames[1], out var axC) && axC.Length > 0)
                    axesArr = ToLongArray(axC);
                if (axesArr != null)
                {
                    var inShape = nodeInputs[0]!.Shape;
                    int outRank = inShape.Length + axesArr.Length;
                    var norm = new HashSet<int>();
                    foreach (var a in axesArr) { int x = (int)a; if (x < 0) x += outRank; norm.Add(x); }
                    var resolved = new int[outRank];
                    int ii = 0;
                    for (int j = 0; j < outRank; j++)
                        resolved[j] = norm.Contains(j) ? 1 : (ii < inShape.Length ? inShape[ii++] : 1);
                    if (resolved.All(d => d > 0)) runtimeOutputShapes = new[] { resolved };
                }
            }

            // Runtime Squeeze: output = input shape with the listed size-1 axes removed (or ALL size-1 dims if
            // no axes). Compile-time collapses it — DAv3's DEPTH head does Reshape(target = Shape(Squeeze(...))),
            // and a collapsed Squeeze shape made the reshape target's W dim read 0 → depth came out [50176,1,1,1]
            // instead of [1,1,224,224] (VALUES were correct, only the final shape was wrong).
            if (node.OpType == "Squeeze" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var sqIn = nodeInputs[0]!.Shape;
                int[]? sqAxes = null;
                if (node.Attributes.TryGetValue("axes", out var sqAxObj) && sqAxObj is long[] sqal)
                    sqAxes = ToIntArray(sqal);
                else if (node.InputNames.Length >= 2 && !string.IsNullOrEmpty(node.InputNames[1])
                    && runtimeConstants.TryGetValue(node.InputNames[1], out var sqAxV))
                    sqAxes = RoundToIntArray(sqAxV);
                var sqOut = new List<int>();
                if (sqAxes != null && sqAxes.Length > 0)
                {
                    var sqSet = sqAxes.Select(a => a < 0 ? a + sqIn.Length : a).ToHashSet();
                    for (int d = 0; d < sqIn.Length; d++) if (!sqSet.Contains(d)) sqOut.Add(sqIn[d]);
                }
                else
                    for (int d = 0; d < sqIn.Length; d++) if (sqIn[d] != 1) sqOut.Add(sqIn[d]);
                if (sqOut.Count == 0) sqOut.Add(1);
                if (sqOut.All(x => x > 0)) runtimeOutputShapes = new[] { sqOut.ToArray() };
            }

            // Runtime Range: output length = ceil((limit - start) / delta), knowable only
            // from the scalar input VALUES, not their shapes. RangeOperator.InferOutputShapes
            // returns the [1] placeholder, so without this the output buffer is sized to ONE
            // element and Range writes nothing (its ElementCount>=count guard fails) — collapsing
            // a position-id range like [0,1,2,3,4] to [0]. That silently broke every wpe /
            // position-embedding Gather (only position 0 correct, the rest stale garbage).
            if (node.OpType == "Range" && node.InputNames.Length >= 3)
            {
                var startV = runtimeConstants.GetValueOrDefault(node.InputNames[0]);
                var limitV = runtimeConstants.GetValueOrDefault(node.InputNames[1]);
                var deltaV = runtimeConstants.GetValueOrDefault(node.InputNames[2]);
                if (startV != null && startV.Length > 0 && limitV != null && limitV.Length > 0
                    && deltaV != null && deltaV.Length > 0 && deltaV[0] != 0f)
                {
                    int count = Math.Max(0, (int)MathF.Ceiling((limitV[0] - startV[0]) / deltaV[0]));
                    if (count >= 0) runtimeOutputShapes = new[] { new[] { count } };   // start / limit / delta are this run's values: an empty range is real
                }
                // ⚠️ FAIL LOUD instead of emitting stale memory. Falling through here leaves the
                // compile-time placeholder shape ([1] whenever the bounds are runtime-derived), the operator
                // writes nothing, and the consumer reads whatever the pooled buffer held. That is a silent
                // wrong answer - it cost two days on ZipVoice, read the whole time as an unfaithful capture
                // replay (see the readback note above). If the bounds are genuinely unavailable, that is a
                // defect in whatever was supposed to provide them, and it must say so here.
                else if (!SuppressDrains && node.OutputShapes.Length > 0
                         && node.OutputShapes[0].Length == 1 && node.OutputShapes[0][0] <= 1)
                    throw new InvalidOperationException(
                        $"Range '{node.OutputNames.FirstOrDefault()}' cannot resolve its bounds at runtime "
                      + $"(start='{node.InputNames[0]}'={(startV == null ? "MISSING" : string.Join(",", startV))}, "
                      + $"limit='{node.InputNames[1]}'={(limitV == null ? "MISSING" : string.Join(",", limitV))}, "
                      + $"delta='{node.InputNames[2]}'={(deltaV == null ? "MISSING" : string.Join(",", deltaV))}) "
                      + "and its compile-time shape is the [1] placeholder. Emitting a 1-element output here "
                      + "would leave the buffer UNWRITTEN and the consumer reading stale pool memory.");
            }

            // Runtime TopK: K (input[1]) known only now - see TopKRuntimeShapes.
            if (node.OpType == "TopK" && TopKRuntimeShapes(node, nodeInputs, runtimeConstants) is { } topKShapes)
                runtimeOutputShapes = topKShapes;

            // Runtime ConstantOfShape: output shape = input shape-tensor VALUES (e.g. [77,77]). Placeholder
            // at compile time → fill buffer collapses → CLIP causal mask broke. Same class as Range.
            if (node.OpType == "ConstantOfShape" && node.InputNames.Length >= 1 && !string.IsNullOrEmpty(node.InputNames[0])
                && runtimeConstants.TryGetValue(node.InputNames[0], out var cosDims) && cosDims.Length > 0)
            {
                var resolved = RoundToIntArray(cosDims);
                if (resolved.All(d => d >= 0)) runtimeOutputShapes = new[] { resolved };      // this run's values: a zero is meant
            }

            // Runtime ScatterND / ScatterElements: output shape = the DATA input's shape. ONNX defines a
            // scatter as "a copy of data with some positions overwritten", so the output is data-shaped by
            // construction and never depends on the indices.
            //
            // ⚠️ The compile-time inference already returns inputs[0] - and that is exactly the trap. When
            // data comes from an op whose shape is only knowable at RUNTIME, inputs[0] is a PLACEHOLDER at
            // compile time, so the scatter faithfully copies a [1] shape forward and every consumer inherits
            // it. ConstantOfShape and Range are resolved just above for the same reason; a scatter sitting
            // downstream of one silently was not.
            //
            // MEASURED, ZipVoice fm_decoder encoder_pos (the branch that BUILDS the positional table, taken
            // by any utterance long enough to miss the precomputed [1999,48] one): data was a correct
            // [3191,48] ConstantOfShape at runtime, but ScatterND's output tensor was allocated [1]. Both
            // `Range` bounds downstream read Shape(scatter)[0] and [1], so both collapsed to 1, one Slice
            // came back EMPTY, and the Add consuming it dispatched a broadcast against a zero-length buffer -
            // an illegal memory access reported at whatever node happened to synchronize NEXT (an innocent
            // Add, 1-2 nodes later), which is what made this look like a fault in elementwise code.
            if (node.OpType is "ScatterND" or "ScatterElements" or "Scatter"
                && nodeInputs.Length > 0 && nodeInputs[0] != null)
                runtimeOutputShapes = new[] { (int[])nodeInputs[0]!.Shape.Clone() };

            // Runtime Expand: output = broadcast(input shape, target-shape VALUES) (input[1] is runtime).
            if (node.OpType == "Expand" && node.InputNames.Length >= 2 && nodeInputs.Length > 0 && nodeInputs[0] != null
                && !string.IsNullOrEmpty(node.InputNames[1])
                && runtimeConstants.TryGetValue(node.InputNames[1], out var expDims) && expDims.Length > 0)
            {
                var tgt = RoundToIntArray(expDims);
                var inS = nodeInputs[0]!.Shape; int rank = Math.Max(tgt.Length, inS.Length);
                var resolved = new int[rank];
                for (int dd = 0; dd < rank; dd++)
                {
                    int tv = dd - (rank - tgt.Length) >= 0 ? tgt[dd - (rank - tgt.Length)] : 1;
                    int iv = dd - (rank - inS.Length) >= 0 ? inS[dd - (rank - inS.Length)] : 1;
                    // Broadcast, not max: a size-1 dimension takes the OTHER side's size, including ZERO.
                    // Expanding to a target dim of 0 must produce an EMPTY tensor, and max() produces a
                    // one-element one instead - which then rides through a Concat as a phantom frame.
                    resolved[dd] = iv == 1 ? tv : tv == 1 ? iv : Math.Max(tv, iv);
                }
                // >= 0, not > 0: an empty result is a legitimate shape here, and rejecting it would fall
                // back to the compiled shape and reintroduce the phantom element.
                if (resolved.All(d => d >= 0)) runtimeOutputShapes = new[] { resolved };

                if (_dumpMatch is { } expandMatch && node.OutputNames.Length > 0
                    && node.OutputNames[0].Contains(expandMatch, StringComparison.OrdinalIgnoreCase))
                    DumpLine($"[dump] Expand resolve {node.OutputNames[0]} target=[{string.Join(",", tgt)}] "
                           + $"input=[{string.Join(",", inS)}] -> [{string.Join(",", resolved)}]");
            }

            // Runtime Shape: output = [input rank] at runtime (compile-time buffer can be too small).
            if (node.OpType == "Shape" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var (shS, shE) = Operators.ShapeOperator.Window(nodeInputs[0]!.Shape.Length, node.Attributes);
                runtimeOutputShapes = new[] { new[] { shE - shS } };
            }

            // Runtime Concat: output shape = input0's shape with the concat axis replaced by the SUM of
            // all inputs' axis dims. Build-time inference leaves the axis dim unresolved when an upstream
            // produces a dynamic dim — DAv3's 2D-RoPE position grid (/backbone/Concat_12: [grid,1]+[grid,1]
            // axis=1 -> [grid,2]) collapses the output buffer to [1], and the fused Concat kernel then
            // overflows it (the "Concat fused launch extent exceeds output buffer" abort). Resolve from the
            // ACTUAL runtime input shapes (all resolved by now). Only the clean same-rank case — a rank
            // mismatch falls back to ConcatOperator's flat-concat path, so leave those on compiled shapes.
            if (node.OpType == "Concat" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var cBase = nodeInputs[0]!.Shape;
                int cAxis = 0;
                if (node.Attributes.TryGetValue("axis", out var cAxObj)) cAxis = Convert.ToInt32(cAxObj);
                if (cAxis < 0) cAxis += cBase.Length;
                bool cOk = cAxis >= 0 && cAxis < cBase.Length;
                if (cOk)
                    foreach (var t in nodeInputs)
                        if (t == null || t.Shape.Length != cBase.Length || cAxis >= t.Shape.Length) { cOk = false; break; }
                if (cOk)
                {
                    int cSum = 0;
                    foreach (var t in nodeInputs) cSum += t!.Shape[cAxis];
                    var cResolved = (int[])cBase.Clone();
                    cResolved[cAxis] = cSum;
                    if (cResolved.All(d => d > 0)) runtimeOutputShapes = new[] { cResolved };
                }
            }

            // Runtime Gather: output shape = data.shape[:axis] + indices.shape + data.shape[axis+1:], computed
            // from the ACTUAL runtime input shapes. Compile-time inference bakes an upstream multi-view dynamic
            // dim into the output — DAv3's 2D-RoPE `Gather(Reshape_26=[1,257,2], axis=2, scalar)` was baked
            // [3,257] (the channel-3 leak) instead of [1,257]; that 3x-bloats the RoPE cos/sin and corrupts
            // attention from block 4 (~5%/block → ~11% depth error). Mirrors GatherOperator.InferOutputShapes.
            if (node.OpType == "Gather" && nodeInputs.Length >= 2 && nodeInputs[0] != null && nodeInputs[1] != null)
            {
                var gData = nodeInputs[0]!.Shape;
                var gIdx = nodeInputs[1]!.Shape;
                int gAxis = 0;
                if (node.Attributes.TryGetValue("axis", out var gAxObj)) gAxis = Convert.ToInt32(gAxObj);
                if (gAxis < 0) gAxis += gData.Length;
                if (gAxis >= 0 && gAxis < gData.Length)
                {
                    // A [1] index on multi-dim data collapses to a scalar (drops the axis) — matches the operator.
                    // ⚠️ A TRUE ONNX rank-0 index drops the axis on ANY rank, including rank-1 data, where the
                    // result is rank-0. Storage cannot express that (every scalar is a 1-element [1] buffer), so
                    // the declared rank is carried alongside - see CompiledGraph.ScalarTensorNames. Without it a
                    // Gather over a Shape vector reported rank 1, and the Unsqueeze after it produced [1,1].
                    bool gIdxScalar = _graph.ScalarTensorNames != null
                        && node.InputNames.Length > 1 && !string.IsNullOrEmpty(node.InputNames[1])
                        && _graph.ScalarTensorNames.Contains(node.InputNames[1]);
                    var gEff = (gIdxScalar || (gData.Length > 1 && gIdx.Length == 1 && gIdx[0] == 1))
                        ? Array.Empty<int>() : gIdx;
                    var gOut = new List<int>();
                    for (int i = 0; i < gAxis; i++) gOut.Add(gData[i]);
                    gOut.AddRange(gEff);
                    for (int i = gAxis + 1; i < gData.Length; i++) gOut.Add(gData[i]);
                    // Count == 0 is a legitimate RANK-0 result and must not fall back to the compiled shape;
                    // it is accepted only when the index really is a declared scalar, so an unresolved dim
                    // still falls through to the proven path.
                    if (gOut.All(d => d > 0) && (gOut.Count > 0 || gIdxScalar))
                        runtimeOutputShapes = new[] { gOut.ToArray() };
                }
            }

            // Runtime Einsum: resolve output shape from the equation + ACTUAL runtime input dims. Compile-time
            // collapses a dynamic outer-product/contraction to [1] — DAv3's 2D-RoPE freqs
            // Einsum("i,j->ij", pos[17], invfreq[16]) should be [17,16]=272 but was baked [1], which collapses
            // the whole cos/sin chain and ZEROES the rotation (RoPE'd q loses magnitude → flat attention).
            if (node.OpType == "Einsum" && nodeInputs.Length > 0 && node.Attributes.TryGetValue("equation", out var equation) && Array.TrueForAll(nodeInputs, t => t != null))
            {
                var einsum = EinsumEquation.Of(equation.ToString()!, nodeInputs.Select(t => t.Shape).ToArray()).Shape;
                if (einsum.Length > 0 && einsum.All(x => x > 0)) runtimeOutputShapes = new[] { einsum };
            }

            // Runtime Transpose: output shape = input shape permuted by perm, from the ACTUAL runtime input.
            // Compile-time collapses dynamic dims — DAv3's RoPE position transpose input [16,16,48]=12288 got
            // output [48,1,2]=96, and the transpose kernel (launch extent = product(input)=12288) then WRITES
            // 12288 floats into the 96-float output buffer → a massive OOB write that corrupts a live buffer a
            // few blocks later (illegal memory access surfacing at block 9). Permute the runtime input shape.
            if (node.OpType == "Transpose" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var tIn = nodeInputs[0]!.Shape;
                int[] tPerm;
                if (node.Attributes.TryGetValue("perm", out var tPermObj) && tPermObj is long[] tpl)
                    tPerm = ToIntArray(tpl);
                else { tPerm = new int[tIn.Length]; for (int i = 0; i < tIn.Length; i++) tPerm[i] = tIn.Length - 1 - i; }
                if (tPerm.Length == tIn.Length && tPerm.All(pp => pp >= 0 && pp < tIn.Length))
                {
                    var tOut = new int[tIn.Length];
                    for (int i = 0; i < tIn.Length; i++) tOut[i] = tIn[tPerm[i]];
                    if (tOut.All(d => d > 0)) runtimeOutputShapes = new[] { tOut };
                }
            }

            // Runtime MatMul: batched matmul output = broadcast(a.batchDims, b.batchDims) + [M, N].
            // Compile-time inference can size the batch from the wrong operand — DAv3's multi-view attention
            // (a=[3,6,6,64] @ b=[1,6,64,6] should broadcast batch to [3,6] → [3,6,6,6]=648, but compile-time
            // used b's [1,6] → [1,6,6,6]=216 and the kernel overflows). Resolve from the ACTUAL runtime ranks.
            if (node.OpType == "MatMul" && nodeInputs.Length >= 2 && nodeInputs[0] != null && nodeInputs[1] != null)
            {
                var mA = nodeInputs[0]!.Shape;
                var mB = nodeInputs[1]!.Shape;
                // One rule for compile time and run time (MatMulOperator.OutputShape): batch broadcast AND the rank-1
                // operand rules ([S,K] x [K] -> [S]); this block once required rank >= 2 and kept a wrong compiled shape.
                if (mA.Length >= 1 && mB.Length >= 1)
                {
                    var mOut = Operators.MatMulOperator.OutputShape(mA, mB);
                    if (mOut.All(d => d > 0)) runtimeOutputShapes = new[] { mOut };
                }
            }

            // Runtime shape-preserving ops: a single-output op whose output has input[0]'s exact shape
            // (softmax + unary activations). When an upstream dynamic dim (DAv3's multi-view batch) leaves
            // the compiled output buffer sized for the wrong batch, resolve from the actual runtime input.
            if (nodeInputs.Length > 0 && nodeInputs[0] != null && (
                node.OpType is "Softmax" or "LogSoftmax" or "Relu" or "Gelu" or "Sigmoid" or "Tanh"
                or "Erf" or "Exp" or "Sqrt" or "Neg" or "Reciprocal" or "Softplus" or "Elu" or "LeakyRelu"
                or "Abs" or "Sin" or "Cos" or "Clip" or "Mish"
                // ⚠️ This list is an ALLOWLIST of unary shape-preserving ops, and anything missing from it
                // silently keeps its COMPILE-TIME output shape. MEASURED 2026-09-01 on ZipVoice's fm_decoder:
                // `Abs` and `Sign` read the SAME [2443,1] input; Abs was on the list and resolved correctly,
                // Sign was not and kept a compile-time [1] - collapsing the whole relative-position lane to a
                // single scalar (`Mul_1 = [-6.9282]`), which then fed the position table. Nothing errored: a
                // rank-1 one-element tensor is legal everywhere downstream.
                // The graph that exposed it also uses Atan and Log, which had exactly the same gap.
                // Membership must follow the OP's semantics (output shape == input[0]'s), never which models
                // happened to be tested, so every supported unary shape-preserving op is listed here.
                or "Sign" or "Round" or "Log" or "Tan" or "Asin" or "Acos" or "Atan"
                or "Sinh" or "Cosh" or "Asinh" or "Acosh" or "Atanh"
                or "Softsign" or "HardSigmoid" or "HardSwish" or "Selu" or "Celu"
                or "ThresholdedRelu" or "Shrink" or "Not" or "IsNaN" or "IsInf"
                or "BitwiseNot" or "Identity" or "PRelu" or "Swish" or "Log1p" or "Expm1" or "Binarizer" or "Hardmax"))
                runtimeOutputShapes = new[] { (int[])nodeInputs[0]!.Shape.Clone() };

            // Runtime Reduce (ReduceMax/Min/Mean/Sum/...): output = input shape with the reduced axes removed
            // (keepdims=0) or set to 1 (keepdims=1). opset-18 passes axes as input[1]; when axes are absent
            // the ONNX default is REDUCE ALL (unless noop_with_empty_axes=1) — NOT last-dim. Compile-time
            // inference can't read the runtime axes input, so resolve here. DAv3 RoPE: ReduceMax over a
            // 3-D dynamic tensor must collapse to a scalar; the attr-only default left [3,257].
            if ((node.OpType is "ReduceMax" or "ReduceMin" or "ReduceMean" or "ReduceSum" or "ReduceProd"
                 or "ReduceL1" or "ReduceL2" or "ReduceSumSquare" or "ReduceLogSum" or "ReduceLogSumExp")
                && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var rIn = nodeInputs[0]!.Shape; int rRank = rIn.Length;
                int[] rAx;
                float[]? rAxV = node.InputNames.Length > 1 && !string.IsNullOrEmpty(node.InputNames[1])
                    ? runtimeConstants.GetValueOrDefault(node.InputNames[1]) : null;
                if (rAxV != null && rAxV.Length > 0)
                    rAx = RoundToAxes(rAxV, rRank);
                else if (node.Attributes.TryGetValue("axes", out var rAxObj) && rAxObj is long[] rAl && rAl.Length > 0)
                    rAx = ToAxes(rAl, rRank);
                else
                {
                    bool rNoop = node.Attributes.TryGetValue("noop_with_empty_axes", out var rNop) && Convert.ToInt32(rNop) != 0;
                    rAx = rNoop ? Array.Empty<int>() : Enumerable.Range(0, rRank).ToArray(); // ONNX default: reduce ALL
                }
                bool rKeep = !node.Attributes.TryGetValue("keepdims", out var rKd) || Convert.ToInt32(rKd) != 0;
                var rOut = new List<int>();
                for (int i = 0; i < rRank; i++)
                {
                    if (Array.IndexOf(rAx, i) >= 0) { if (rKeep) rOut.Add(1); }
                    else rOut.Add(rIn[i]);
                }
                runtimeOutputShapes = new[] { rOut.Count > 0 ? rOut.ToArray() : new[] { 1 } }; // empty => scalar (1 elem)
            }

            // Runtime broadcast re-inference for elementwise/select ops poisoned by an upstream
            // value-dependent placeholder — re-infer the output from the ACTUAL runtime input shapes.
            if ((node.OpType == "Where" || node.OpType == "Cast" || node.OpType == "Add" || node.OpType == "Sub"
                 || node.OpType == "Mul" || node.OpType == "Div" || node.OpType == "Equal" || node.OpType == "Less"
                 || node.OpType == "Greater" || node.OpType == "And" || node.OpType == "Or" || node.OpType == "Not"
                 || node.OpType == "Min" || node.OpType == "Max" || node.OpType == "Pow") && nodeInputs.Length > 0)
            {
                int wr = 0;
                foreach (var t in nodeInputs) if (t != null) wr = Math.Max(wr, t.Shape.Length);
                if (wr > 0)
                {
                    var resolved = new int[wr];
                    for (int dd = 0; dd < wr; dd++)
                    {
                        // NumPy broadcast: a 1 takes the other side's size, INCLUDING 0 (Max(1, 0) turned SAM 2's empty box tensor into one box)
                        int mx = 1; bool zero = false;
                        foreach (var t in nodeInputs) if (t != null) { int id = dd - (wr - t.Shape.Length); if (id >= 0) { int s = t.Shape[id]; if (s == 0) zero = true; else mx = Math.Max(mx, s); } }
                        resolved[dd] = zero ? 0 : mx;
                    }
                    // a zero is believed only when an input really is empty this run (data, not an upstream placeholder)
                    bool anyEmpty = Array.Exists(nodeInputs, t => t != null && t.ElementCount == 0);
                    if (resolved.All(d => d > 0) || (anyEmpty && resolved.All(d => d >= 0))) runtimeOutputShapes = new[] { resolved };
                }
            }

            var nodeOutputs = new Tensor[node.OutputShapes.Length]; running = nodeOutputs;
            for (int i = 0; i < node.OutputShapes.Length; i++)
            {
                // Copy before touching it. These arrays are the COMPILED shapes; the clamp below used to
                // write straight through them, so one node's repair became a permanent edit to the graph.
                var source = i < runtimeOutputShapes.Length ? runtimeOutputShapes[i] : node.OutputShapes[i];
                var shape = node.Operator is Operators.IGivesLists ? new[] { 1 } : (int[])source.Clone();

                // A zero dimension from COMPILE-TIME inference is still treated as an inference error and
                // rounded up, as it always was. But a shape RESOLVED at runtime from actual values is
                // believed, zeros included: an empty tensor is legal in ONNX and is how a graph expresses
                // "no padding needed here". Rounding that up to one element made ZipVoice's decoder carry a
                // phantom frame into the next Concat, and the mismatch only appeared three nodes later.
                bool resolvedAtRuntime = !ReferenceEquals(runtimeOutputShapes, node.OutputShapes);
                // ⚠️ A compile-time zero is ALSO believed when one of this node's inputs is actually EMPTY this run: the emptiness then comes from
                // the data, not from a bad prediction (SAM 2's decoder with no box: input_boxes [1,0,4] -> Add -> [1,0,4]; rounded up, it became
                // one [1,1,4] box of garbage and a divide-by-zero on CUDA / OpenCL, 2026-12-01).
                bool emptyInput = Array.Exists(nodeInputs, t => t != null && t.ElementCount == 0);
                for (int d = 0; d < shape.Length; d++)
                    if (shape[d] < 0 || (shape[d] == 0 && !resolvedAtRuntime && !emptyInput)) shape[d] = 1;
                var name = UnboundOutputName(node, i) ?? node.OutputNames[i];
                nodeOutputs[i] = _pool.Rent(shape, name);
            }

            // Work-based submit (WebGPU, see SubmitWorkBudgetFlops): end the command buffer BEFORE a node that would take the queued work
            // past the budget - the same rule as RunAsync, so no command buffer can outrun a slow GPU's driver watchdog.
            bool byWork = EffectiveSubmitWorkBudget > 0 && _accelerator.AcceleratorType == AcceleratorType.WebGPU;
            if (byWork)
            {
                var workShapes = new int[]?[nodeInputs.Length];
                for (int wi = 0; wi < workShapes.Length; wi++) workShapes[wi] = nodeInputs[wi]?.Shape;
                SubmitByWork(node.OpType, workShapes, ref workSinceSubmit);
            }

            // Execute operator
            var ctx = new OnnxOpContext
            {
                Inputs = nodeInputs,
                Outputs = nodeOutputs,
                Attributes = node.Attributes,
                Pool = _pool,
                Format = FormatOf(node.Attributes),
                InputNames = node.InputNames,
                OutputNames = node.OutputNames,
                ConstantValues = runtimeConstants,
                IsInitializer = _isInitializer,
                IsInputTainted = IsInputTainted,
                QuantizedWeights = _quantizedWeights,
                Registry = _registry,
                OpType = node.OpType,
                IntegerTensorNames = _integerTensorNames,
                TensorTypes = _tensorTypes,
                ScopeTensors = tensors,
                HostValues = hostValues,
            };
            var nodeSw = VerboseLogging ? System.Diagnostics.Stopwatch.StartNew() : null;
            // An operator whose outputs are ALL empty has nothing to compute, and running it anyway means
            // dispatching over a zero extent - which is where Expand divided by its own output count.
            // Skipping is not a shortcut here: an empty tensor carries no data by definition.
            if (!AllOutputsEmpty(nodeOutputs) || RunDecidesSize.Contains(node.OpType)) node.Operator.Execute(ctx);
            if (_browserSubmits && !byWork && HeavyOps.Contains(node.OpType)) _accelerator.Flush();   // see HeavyOps
            if (VerboseLogging && nodeSw != null)
            {
                _accelerator.Flush();   // submit (4.12.0: Synchronize() throws on browser)
                nodeSw.Stop();
                Console.WriteLine($"[GraphExecutor]   -> {node.OpType} took {nodeSw.Elapsed.TotalMilliseconds:F0}ms");
                Console.Out.Flush();
            }

            // Flush GPU command buffer periodically (64 nodes between flushes).
            // Flush() not Synchronize(): the intent is to submit the encoder, not block-wait;
            // and Synchronize() throws on browser in 4.12.0 (submit+wait is desktop-only).
            if (nodeIdx > 0 && nodeIdx % 64 == 0)
            {
                _accelerator.Flush();
                workSinceSubmit = 0;
            }

            // Register outputs
            for (int i = 0; i < node.OutputNames.Length; i++)
                tensors[node.OutputNames[i]] = nodeOutputs[i];
            running = null;

            DumpNodeOutputs(nodeIdx, node, nodeOutputs);

            // Capture small intermediate outputs as runtime constants.
            // Shape tensors, scalars, and small 1D vectors (≤64 elements) are read back
            // to CPU so downstream operators (Slice, Reshape, Gather, Expand) can resolve
            // their parameters from runtime-computed values (e.g., Shape→Concat→Slice chains).
            for (int i = 0; i < nodeOutputs.Length; i++)
            {
                var outTensor = nodeOutputs[i];
                if (outTensor != null && outTensor.ElementCount > 0 && outTensor.ElementCount <= 2048)
                {
                    var outName = i < node.OutputNames.Length ? node.OutputNames[i] : null;
                    if (outName != null && !(hostValues.Count > 0 && hostValues.TryGetValue(outName, out var value) && Operators.ListValues.IsList(value)))
                    {
                        // Skip runtime constant capture in sync Run() — WebGPU/WebGL/Wasm
                        // don't support synchronous GPU→CPU copies. NLP models that need
                        // runtime constants (Shape→Slice chains) should use RunAsync().
                        // Desktop backends (CPU/CUDA/OpenCL) can use sync copies.
                        try
                        {
                            int elCount = outTensor.ElementCount;
                            var stage = ReadbackStagingView(elCount);   // pooled - see _readbackStaging
                            stage.CopyFrom(outTensor.Data.SubView(0, elCount));
                            _accelerator.Synchronize();
                            runtimeConstants[outName] = _readbackStaging!.View.SubView(0, elCount).GetAsArray1D();
                        }
                        catch (NotSupportedException) { /* Browser/WASM backend — skip sync copy */ }
                    }
                }
            }

            // Release input tensors whose ref count reached 0
            foreach (var inputName in node.RefInputNames)
            {
                if (string.IsNullOrEmpty(inputName)) continue;
                if (refCounts.TryGetValue(inputName, out var rc) && rc < int.MaxValue)
                {
                    refCounts[inputName] = rc - 1;
                    if (rc - 1 <= 0 && tensors.TryGetValue(inputName, out var releaseTensor))
                    {
                        _pool.Return(releaseTensor);
                    }
                }
            }
            if (nodeScratch.Count > 0)
                foreach (var b in TakeReleasableScratch(nodeScratch, node, tensors, null, hostValues, inLists))
                    _pool.ReturnScratch(b);

            nodeIdx++;
        }
        GiveLists(hostValues, inLists, _pool.ReturnScratch);

        // Flush all dispatches before readback. Flush() (submit) not Synchronize() (submit+wait,
        // which throws on browser in 4.12.0): Run() returns GPU tensor REFERENCES, and callers
        // read them via the async readback path (CopyToHostAsync) which drains on its own; a
        // desktop sync read also synchronizes implicitly, so no completion is lost here.
        _accelerator.Flush();

        // Collect requested outputs
        var results = new Dictionary<string, Tensor>();
        foreach (var name in _graph.OutputNames)
        {
            if (tensors.TryGetValue(name, out var tensor))
                results[name] = tensor;
        }
        return results;
    }

    /// <summary>
    /// Async version of Run. Required for browser backends (WebGPU/WebGL/Wasm): a synchronous
    /// Synchronize() only FLUSHES (dispatches/submits) the GPU queue and returns WITHOUT waiting —
    /// it does NOT deadlock — so results aren't ready for a synchronous readback. You must
    /// SynchronizeAsync() to AWAIT GPU completion. Periodically awaits SynchronizeAsync() to
    /// flush + drain GPU command buffers.
    /// </summary>
    /// <summary>DIAGNOSTIC: shape-interp values that disagreed with the GPU readback on the last run (validation
    /// mode). Must be 0 - any mismatch is a bug in the CPU shape eval.</summary>
    public static int LastRunShapeInterpMismatches;
    /// <summary>DIAGNOSTIC: number of shape-op outputs the CPU interpreter resolved on the last run.</summary>
    public static int LastRunShapeInterpResolved;
    /// <summary>Dispatch-elide (all-backend): when true, shape ops the CPU interpreter resolves are NOT dispatched
    /// to the GPU at all (not just their readback skipped) — they run entirely on the CPU like ORT. This removes
    /// ~1200 nodes of per-node dispatch/sync/alloc orchestration (the ~1200ms CUDA residual Seven measured) on
    /// EVERY backend. GPU-tensor consumers of an elided output get it materialized on-demand from the CPU value.
    /// Requires ShapeSubgraphFoldEnabled. **DEFAULT ON (Tuvok 2026-07-11)** — bit-exact on the DAv3 rig
    /// (DA3Small_Pipeline_5D_ElideDispatch) + SD-Turbo WebGPU (SDTurbo_WebGPU_ElideAB, 0.00% pixel-diff, 1.9x)
    /// after the CLIP Range INT64_MAX-sentinel fix AND the MoveNet integer-floordiv fix (truncating integer Div
    /// in TryComputeShapeOnCpu). Validated by the standard 6-backend PMT sweep.</summary>
    // ML_NO_SHAPE_ELIDE=1 turns the dispatch-elide OFF for an already-built binary. The elide path
    // materialises an elided value on demand AS RANK-1, so when it is wrong the symptom is a corrupt
    // TENSOR far from the elided node - being able to flip it is how you attribute that in one run.
    public static bool ShapeInterpElideDispatch =
        Environment.GetEnvironmentVariable("ML_NO_SHAPE_ELIDE") is not ("1" or "true");
    /// <summary>DIAGNOSTIC (Tuvok 2026-07-11): log every shape op the CPU interpreter resolves to an EMPTY value,
    /// with each input's resolved value + tensor shape. The FIRST such line whose inputs are all non-empty is the
    /// root op that collapses a real shape to empty (the CLIP text_model Range-limit keystone). Console-only.</summary>
    public static bool LogEmptyShapeInterp;
    /// <summary>DIAGNOSTIC (Tuvok 2026-07-11): at run end, log large pooled buffers whose refcount never hit 0
    /// (a per-gen not-Returned leak — the SD-Turbo 2nd-gen OOM). Console-only.</summary>
    public static bool LogLeakedBuffers;
    /// <summary>DIAGNOSTIC: when non-null, the executor records "OpType in=[shapes]" for each FLOP-carrying node
    /// (MatMul/Conv/Einsum/FusedLinear/FusedAttention/Gemm/ConvTranspose) so we can histogram the actual kernel
    /// shapes (M,K,N / C,H,W,k) — the input Seven needs to pick per-shape tile configs for the SGEMM core.</summary>
    public static System.Collections.Generic.List<string>? CaptureKernelShapes;
    /// <summary>When true, the CPU shape interpreter STILL does the GPU readback and compares (populating
    /// <see cref="LastRunShapeInterpMismatches"/>) instead of skipping it - used to prove the eval is correct
    /// before trusting it. Default false (skip the readback = the actual perf win).</summary>
    public static bool ShapeInterpValidate;

    /// <summary>
    /// Runtime CPU shape interpreter. Computes a shape-subgraph op on the CPU from the ACTUAL runtime tensor
    /// shapes (metadata the CPU already has) + already-resolved shape values - so its tiny integer result never
    /// has to be read back from the GPU (the WebGPU per-op mapAsync round-trip that dominates DAv3). Returns true
    /// + the fp32 value array (runtimeConstants' representation) for a supported single-output shape op whose
    /// inputs are all CPU-available; false otherwise (the node then runs + reads back as usual). The heavy tensor
    /// math is untouched - only the shape bookkeeping moves to the CPU, where ORT does it too.
    /// </summary>
    /// <summary>
    /// Rank-CHANGING shape ops: their CPU value (a flat integer list in runtimeConstants) corresponds to a
    /// tensor whose true rank is NOT 1 — Unsqueeze/Squeeze add/drop axes, Reshape/Expand/ConstantOfShape build
    /// a multi-dim tensor. Dispatch-elide must NOT skip these: an elided output consumed as a GPU tensor is
    /// materialized on-demand as rank-1 [len] (see the input-gather materialization), which is only correct when
    /// the true output IS rank-1. A rank-1 materialization of a genuinely multi-dim tensor collapses a downstream
    /// rank-matched op (the DAv3 2D-RoPE Concat_12: [grid,1]+[grid,1] → [grid,2]). All the OTHER interpreter ops
    /// (Shape/Gather/Concat-axis0/Slice-axis0/Cast/Identity/arithmetic/compare) produce a rank-1 vector, so their
    /// rank-1 materialization is exact and they elide freely.
    /// </summary>
    private static bool IsRankChangingShapeOp(string opType) => opType is
        "Unsqueeze" or "Squeeze" or "Reshape" or "Expand" or "ConstantOfShape";

    // Cached per-graph set of shape-op outputs that dispatch-elide must NOT skip (path-c consumer gate).
    private HashSet<string>? _elideBlockedOutputs;

    /// <summary>
    /// Path-c dispatch-elide safety: an interpreter-resolved shape op may skip its GPU dispatch ONLY if its
    /// output is never read as a GPU tensor - every consumer must read it as a CPU shape-param (from
    /// runtimeConstants) OR be itself a pure CPU-resolvable shape op (reads all inputs as CPU values). If ANY
    /// consumer reads it as a real tensor (on-demand materialization, or a runtime shape-resolver reading
    /// nodeInputs[i].Shape), eliding it corrupts that consumer (the DAv3 Concat_19 / FusedAttention class).
    /// Blocking such an output just makes it dispatch (the proven elide-off path) - provably non-regressive.
    /// Computed once from the fixed graph + cached.
    /// </summary>
    private HashSet<string> ElideBlockedOutputs()
    {
        if (_elideBlockedOutputs != null) return _elideBlockedOutputs;

        // 1) shapeValue: the pure CPU shape subgraph (least-fixpoint). A name is a shape value if it's a
        //    compile-time constant, or the single output of an interpreter-resolvable op whose EVERY value
        //    input is itself a shape value. (Shape reads tensor metadata, so it's a shape value unconditionally.)
        var shapeValue = new HashSet<string>();
        if (_constantValues != null) foreach (var k in _constantValues.Keys) shapeValue.Add(k);
        foreach (var n in _graph.Nodes)
            if (n.OpType == "Constant")
                foreach (var o in n.OutputNames) if (!string.IsNullOrEmpty(o)) shapeValue.Add(o);

        bool changed = true;
        while (changed)
        {
            changed = false;
            foreach (var n in _graph.Nodes)
            {
                if (n.OutputNames.Length != 1) continue;
                var outName = n.OutputNames[0];
                if (string.IsNullOrEmpty(outName) || shapeValue.Contains(outName)) continue;
                if (!IsInterpreterResolvableOp(n)) continue;
                bool allVals = n.OpType == "Shape";   // Shape needs no value inputs
                if (!allVals)
                {
                    allVals = true;
                    foreach (var vi in n.InputNames)
                        if (!string.IsNullOrEmpty(vi) && !shapeValue.Contains(vi)) { allVals = false; break; }
                }
                if (allVals) { shapeValue.Add(outName); changed = true; }
            }
        }

        // 2) blocked: a graph output, OR consumed by some node in a NON-shape-param slot where that consumer is
        //    NOT itself a pure shape value (so it reads the input as a real GPU tensor).
        var blocked = new HashSet<string>(_graph.OutputNames.Where(o => !string.IsNullOrEmpty(o)));
        foreach (var c in _graph.Nodes)
        {
            // A consumer "reads all inputs via Vals" (tensor-consumes nothing) ONLY if it actually resolves on the
            // CPU AND is elided. A rank-CHANGING op is interpreter-resolvable (a shape value) BUT is excluded from
            // dispatch-elide (IsRankChangingShapeOp) - so it DISPATCHES and reads its data input as a real GPU
            // tensor (ONNX Reshape keep-dim reads nodeInputs[0].Shape). Treating it as consumerIsShape left its
            // data producer un-blocked -> elided -> materialized wrong -> the channel-3 leak (Reshape_26 dim0=3
            // -> block-4 RoPE Gather -> q/k rank-5). So a rank-changing consumer is a REAL tensor consumer.
            bool consumerIsShape = c.OutputNames.Length == 1 && !string.IsNullOrEmpty(c.OutputNames[0])
                && shapeValue.Contains(c.OutputNames[0]) && !IsRankChangingShapeOp(c.OpType);
            if (consumerIsShape) continue;   // resolves on the CPU AND elided -> reads every input via Vals
            for (int i = 0; i < c.InputNames.Length; i++)
            {
                var inName = c.InputNames[i];
                if (string.IsNullOrEmpty(inName)) continue;
                if (IsShapeParamSlot(c.OpType, i)) continue;   // read from runtimeConstants, never as a tensor
                blocked.Add(inName);
            }
        }
        _elideBlockedOutputs = blocked;
        return blocked;
    }

    // Ops the CPU interpreter (TryComputeShapeOnCpu) can resolve, with their statically-checkable op-conditions.
    private static bool IsInterpreterResolvableOp(CompiledNode n) => n.OpType switch
    {
        "Shape" => true,
        "Concat" or "Gather" => AttrAxisIsZero(n),   // interpreter only handles axis 0
        "Slice" or "Unsqueeze" or "Squeeze" or "Identity" or "Cast" or "Reshape"
            or "Mul" or "Add" or "Sub" or "Div" or "Where" or "Equal" or "Greater" or "Less"
            or "Floor" or "Ceil" or "Neg" or "Abs" or "Mod" or "Min" or "Max"
            or "ConstantOfShape" or "Expand" or "Transpose" => true,
        // 🔴 A DURATION PREDICTOR IS A SHAPE CHAIN. Kokoro decides how many audio frames each phoneme
        // gets, and every tensor after that point is sized by the answer - so Round/Clip/CumSum are
        // read back as SHAPE values, one GPU round trip each, on a vector of 35 numbers the host was
        // already holding. MEASURED on CUDA before this: 7 readbacks a pass, five of them this chain.
        // Each of the three is pure arithmetic over a value the interpreter already has, so resolving
        // them costs nothing and removes a full queue drain apiece.
        "Round" or "Clip" => true,
        "CumSum" => true,
        // 🔴 THE HEAD OF THE SAME DURATION CHAIN. /encoder/predictor/ReduceSum is the SUM OF THE PHONEME
        // DURATIONS - the total number of audio frames - so every tensor after it is sized by this one
        // number, and the executor was stopping the GPU to fetch it on every utterance. MEASURED on
        // WebGPU: 4 readbacks a pass, 278 ms of readback plus 502 ms of the drains they force, and it is
        // a sum over ~35 numbers the interpreter is already holding. Resolving it also unblocks the ops
        // DOWNSTREAM of it, which decline today only because their input is unresolved.
        "ReduceSum" => true,
        _ => false,
    };

    private static bool AttrAxisIsZero(CompiledNode n)
    {
        if (n.Attributes != null && n.Attributes.TryGetValue("axis", out var a) && a != null)
        {
            try { return Convert.ToInt32(a) == 0; } catch { return false; }
        }
        return true;   // ONNX default axis is 0
    }

    // Input slots an op reads as a CPU shape-PARAM (from runtimeConstants) even when it dispatches on the GPU.
    // Conservative: anything NOT listed here is treated as a real-tensor slot (blocks elide of its producer).
    private static bool IsShapeParamSlot(string opType, int slot) => opType switch
    {
        "Reshape" or "Expand" or "Unsqueeze" or "Squeeze" or "Tile" or "Pad" => slot == 1,
        "ConstantOfShape" => slot == 0,
        "Slice" => slot >= 1 && slot <= 4,
        "Resize" => slot >= 1 && slot <= 3,
        "Range" => slot >= 0 && slot <= 2,
        _ => false,
    };

    // Compiler-resolved shape params (`_resolved_starts`/`_resolved_ends`/... on the node's attrs, stored by
    // GraphCompiler when it can resolve a Slice at compile time). Backend-independent, no GPU readback - the
    // reliable source for the runtime shape override, vs runtimeConstants which is NOT populated at cascade
    // time on the WebGPU async path OR when the producing shape op is dispatch-elided. Returns null if absent
    // (non-compiler-resolvable Slice) so the caller falls back to runtimeConstants.
    // Saturating float->int for slice params. The ONNX "to the end" sentinel is INT_MAX (2147483647), but a
    // float can't hold it exactly: (float)2147483647 rounds to 2147483648f, and a plain (int) cast of that
    // OVERFLOWS to INT_MIN - which then reads as a huge NEGATIVE start/end and collapses the slice to 0 (DAv3
    // blocks.4 rope [16:32] -> [.,.,.,0]). Saturate instead, exactly like SliceOperator path-2.
    private static int SatFloatToInt(float v) => v <= int.MinValue ? int.MinValue : v >= int.MaxValue ? int.MaxValue : (int)v;

    /// <summary>
    /// Read an opset-6 style FLOAT attribute, or leave the default alone when the attribute is absent.
    /// </summary>
    /// <returns>
    /// False when the attribute EXISTS but is not a number we can read - which must not be treated as
    /// "absent", because absent means unbounded and a bound we cannot read is a bound we may not drop.
    /// </returns>
    private static bool TryAttrFloat(CompiledNode node, string key, ref float value)
    {
        if (node.Attributes == null || !node.Attributes.TryGetValue(key, out var o) || o == null) return true;
        switch (o)
        {
            case float f: value = f; return true;
            case double d: value = (float)d; return true;
            case long l: value = l; return true;
            case int i: value = i; return true;
            case float[] fa when fa.Length > 0: value = fa[0]; return true;
            case double[] da when da.Length > 0: value = (float)da[0]; return true;
            default: return false;
        }
    }

    private static float[]? ResolvedShapeAttr(CompiledNode node, string key)
    {
        if (node.Attributes != null && node.Attributes.TryGetValue(key, out var o) && o != null)
        {
            switch (o)
            {
                case long[] la: { var r = new float[la.Length]; for (int i = 0; i < la.Length; i++) r[i] = la[i]; return r; }
                case int[] ia: { var r = new float[ia.Length]; for (int i = 0; i < ia.Length; i++) r[i] = ia[i]; return r; }
                case float[] fa: return fa;
            }
        }
        return null;
    }

    // True when EVERY input of the node is a declared integer tensor — mirrors IOnnxOperator.AllInputsAreInteger,
    // so the CPU shape interpreter can match the GPU operator's integer semantics (e.g. truncating Div).
    private bool AllNodeInputsInteger(CompiledNode node)
    {
        if (node.InputNames.Length == 0) return false;
        foreach (var nm in node.InputNames)
            if (string.IsNullOrEmpty(nm) || !_integerTensorNames.Contains(nm!)) return false;
        return true;
    }

    private bool TryComputeShapeOnCpu(CompiledNode node,
        Dictionary<string, Tensor> tensors,
        Dictionary<string, HalfTensor> halfTensors,
        Dictionary<string, float[]> runtimeConstants,
        out float[] result)
    {
        result = System.Array.Empty<float>();
        if (node.OutputNames.Length != 1 || string.IsNullOrEmpty(node.OutputNames[0])) return false;
        var ins = node.InputNames;

        float[]? Vals(string? name)
        {
            if (string.IsNullOrEmpty(name)) return null;
            if (runtimeConstants.TryGetValue(name!, out var v)) return v;
            if (_constantValues != null && _constantValues.TryGetValue(name!, out var c)) return c;
            return null;
        }
        int[]? ShapeOf(string? name)
        {
            if (string.IsNullOrEmpty(name)) return null;
            if (tensors.TryGetValue(name!, out var t)) return t.Shape;
            if (halfTensors.TryGetValue(name!, out var h)) return h.Shape;
            return null;
        }
        // Flat lists pair up element by element only where their shapes are the same, but for 1s in front, or where one is a single value: [n, 1] with [1, n] makes a table of n x n, and a causal mask is made like that.
        bool PairUp(params string[] names)
        {
            int[]? first = null;
            foreach (var name in names)
            {
                var v = Vals(name); if (v == null) return false; if (v.Length == 1) continue;
                // a value without a tensor was elided, which only flat lists are
                var s = ShapeOf(name); if (s == null || TensorHelpers.ElementCount(s) != v.Length) s = new[] { v.Length };
                int from = 0; while (from < s.Length - 1 && s[from] == 1) from++;
                if (first == null) first = s[from..]; else if (!first.AsSpan().SequenceEqual(s.AsSpan(from))) return false;
            }
            return true;
        }
        long[]? AttrLongArray(string key)
        {
            if (node.Attributes == null || !node.Attributes.TryGetValue(key, out var o) || o == null) return null;
            switch (o)
            {
                case long[] la: return la;
                case int[] ia:
                {
                    var converted = new long[ia.Length];
                    for (int i = 0; i < ia.Length; i++) converted[i] = ia[i];
                    return converted;
                }
                case long l: return new[] { l };
                case int i2: return new long[] { i2 };
                default: return null;
            }
        }
        long AttrLong(string key, long dflt)
        {
            if (node.Attributes == null || !node.Attributes.TryGetValue(key, out var o) || o == null) return dflt;
            return o switch
            {
                long l => l,
                int i => i,
                long[] la when la.Length > 0 => la[0],
                int[] ia when ia.Length > 0 => ia[0],
                _ => dflt
            };
        }

        switch (node.OpType)
        {
            case "Shape":
            {
                var s = ShapeOf(ins.Length > 0 ? ins[0] : null);
                if (s == null) return false;
                int rank = s.Length;
                long start = AttrLong("start", 0), end = AttrLong("end", rank);
                if (start < 0) start += rank;
                if (end < 0) end += rank;
                start = System.Math.Clamp(start, 0, rank);
                end = System.Math.Clamp(end, 0, rank);
                if (end < start) end = start;
                var outv = new float[end - start];
                for (int i = 0; i < outv.Length; i++) outv[i] = s[start + i];
                result = outv; return true;
            }
            case "Gather":
            {
                var data = Vals(ins.Length > 0 ? ins[0] : null);
                var idx = Vals(ins.Length > 1 ? ins[1] : null);
                if (data == null || idx == null || AttrLong("axis", 0) != 0) return false;
                // 🔴 A GATHER ON AXIS 0 TAKES A SLICE, NOT AN ELEMENT. This read one float per index,
                // which is right only while the data is rank 1 - the shape vectors this interpreter was
                // built for. Kokoro gathers ROW 0 of the [1,35] per-phoneme DURATIONS, and one-float-per
                // -index returned the first duration (13) as the whole row: a 35-element tensor reported
                // as 1 element. Nothing consumed that value, so it was wrong and invisible for as long as
                // it existed; the moment CumSum was taught to resolve on the CPU it became 13 audio frames
                // where there should be 182, and the utterance came out at 0.33 s instead of 2.27 s.
                //
                // ⚠️ The slice width comes from the data tensor's REAL shape, and when that is unavailable
                // (the producer's dispatch was elided, so there is no tensor to ask) this falls back to the
                // old one-per-index behaviour deliberately. An elided producer means the value came from
                // this interpreter, whose values are flat rank-1 shape vectors - exactly the case the old
                // code was right for. So the fix engages where there is ground truth and changes nothing
                // where there is not.
                var dshape = ShapeOf(ins[0]);
                var outer = dshape is { Length: > 0 } ? dshape[0] : data.Length;
                if (outer <= 0 || data.Length % outer != 0) return false;
                var slice = data.Length / outer;
                var outv = new float[idx.Length * slice];
                for (int i = 0; i < idx.Length; i++)
                {
                    int ii = (int)idx[i]; if (ii < 0) ii += outer;
                    if (ii < 0 || ii >= outer) return false;
                    System.Array.Copy(data, ii * slice, outv, i * slice, slice);
                }
                result = outv; return true;
            }
            case "Concat":
            {
                if (AttrLong("axis", 0) != 0) return false;
                var parts = new System.Collections.Generic.List<float>();
                foreach (var inp in ins) { var v = Vals(inp); if (v == null) return false; parts.AddRange(v); }
                result = parts.ToArray(); return true;
            }
            case "Unsqueeze":
            case "Squeeze":
            case "Identity":
            case "Cast":
            {
                // These change the rank or the type, not the flat list of values; a Cast gives what the type has of them.
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                if (node.OpType == "Cast") { int castTo = (int)AttrLong("to", Onnx.OnnxDataType.FLOAT); v = Array.ConvertAll(v, x => ElementTypes.Convert(x, castTo)); }
                result = v; return true;
            }
            case "Slice":
            {
                var data = Vals(ins.Length > 0 ? ins[0] : null);
                var starts = Vals(ins.Length > 1 ? ins[1] : null);
                var ends = Vals(ins.Length > 2 ? ins[2] : null);
                if (data == null || starts == null || ends == null || starts.Length < 1 || ends.Length < 1) return false;
                var axesV = Vals(ins.Length > 3 ? ins[3] : null);
                var stepsV = Vals(ins.Length > 4 ? ins[4] : null);
                if (axesV == null && ins.Length > 3 && !string.IsNullOrEmpty(ins[3]) || stepsV == null && ins.Length > 4 && !string.IsNullOrEmpty(ins[4])) return false;   // given, and not known here
                // SATURATE float->int (NOT a plain (int) cast): the ONNX "to the end" sentinel is INT64_MAX, stored here as a float of about 9.223372E+18. A plain (int)9.2e18f OVERFLOWS to int.MinValue, and the slice comes out
                // EMPTY: CLIP's text_model, Slice([77,77], starts=[-1], ends=[9.2e18]), must yield the last element [77], and Range(limit=EMPTY) threw.
                long[] Whole(float[] of) => System.Array.ConvertAll(of, x => (long)SatFloatToInt(x));
                // the unit of movement along axis 0 of a table is a row; without a shape only a flat list can be cut
                var cutShape = ShapeOf(ins.Length > 0 ? ins[0] : null) is { Length: > 0 } known ? known : new[] { data.Length };
                if (Operators.SliceOperator.OfList(data, cutShape, Whole(starts), Whole(ends), axesV == null ? null : Whole(axesV), stepsV == null ? null : Whole(stepsV)) is not { } cut) return false;
                result = cut.Values; return true;
            }
            case "Mul": case "Add": case "Sub": case "Div":
            {
                var a = Vals(ins.Length > 0 ? ins[0] : null);
                var b = Vals(ins.Length > 1 ? ins[1] : null);
                if (a == null || b == null) return false;
                int len = System.Math.Max(a.Length, b.Length);
                if (!PairUp(ins[0], ins[1])) return false;
                // ONNX Div on INTEGER dtypes truncates toward zero (C-style), matching the GPU DivOperator's
                // AllInputsAreInteger -> TruncateInPlace (ElementWiseOperators.cs). Without it the interpreter
                // returns 887/48=18.479 instead of 18, breaking MoveNet's argmax->coord decode (TF floordiv_1)
                // by ~0.4 per keypoint when the Div is shape-interp-resolved under fold/elide (Tuvok 2026-07-11).
                // Mul/Add/Sub of integers are already integer-valued, so only Div needs truncation.
                bool truncInt = node.OpType == "Div" && AllNodeInputsInteger(node);
                var outv = new float[len];
                for (int i = 0; i < len; i++)
                {
                    float av = a[a.Length == 1 ? 0 : i], bv = b[b.Length == 1 ? 0 : i];
                    float r = node.OpType switch { "Mul" => av * bv, "Add" => av + bv, "Sub" => av - bv, "Div" => bv != 0 ? av / bv : 0, _ => av };
                    outv[i] = truncInt ? System.MathF.Truncate(r) : r;
                }
                result = outv; return true;
            }
            case "Reshape":
            {
                // Reshaping a SHAPE VECTOR (in runtimeConstants) only changes rank, not the flat values. If the
                // input isn't a CPU shape value (it's GPU feature data), Vals returns null -> fall through to GPU.
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                result = v; return true;
            }
            case "Where":
            {
                var cond = Vals(ins.Length > 0 ? ins[0] : null);
                var x = Vals(ins.Length > 1 ? ins[1] : null);
                var y = Vals(ins.Length > 2 ? ins[2] : null);
                if (cond == null || x == null || y == null) return false;
                int len = System.Math.Max(cond.Length, System.Math.Max(x.Length, y.Length));
                if (!PairUp(ins[0], ins[1], ins[2])) return false;
                var outv = new float[len];
                for (int i = 0; i < len; i++)
                    outv[i] = (cond[cond.Length == 1 ? 0 : i] != 0f) ? x[x.Length == 1 ? 0 : i] : y[y.Length == 1 ? 0 : i];
                result = outv; return true;
            }
            case "Equal": case "Greater": case "Less":
            {
                var a = Vals(ins.Length > 0 ? ins[0] : null);
                var b = Vals(ins.Length > 1 ? ins[1] : null);
                if (a == null || b == null) return false;
                int len = System.Math.Max(a.Length, b.Length);
                if (!PairUp(ins[0], ins[1])) return false;
                var outv = new float[len];
                for (int i = 0; i < len; i++)
                {
                    float av = a[a.Length == 1 ? 0 : i], bv = b[b.Length == 1 ? 0 : i];
                    outv[i] = node.OpType switch { "Equal" => av == bv ? 1f : 0f, "Greater" => av > bv ? 1f : 0f, "Less" => av < bv ? 1f : 0f, _ => 0f };
                }
                result = outv; return true;
            }
            case "Floor": case "Ceil": case "Neg": case "Abs":
            {
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                var outv = new float[v.Length];
                for (int i = 0; i < v.Length; i++)
                    outv[i] = node.OpType switch { "Floor" => (float)System.Math.Floor(v[i]), "Ceil" => (float)System.Math.Ceiling(v[i]), "Neg" => -v[i], "Abs" => System.Math.Abs(v[i]), _ => v[i] };
                result = outv; return true;
            }
            case "Round":
            {
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                var outv = new float[v.Length];
                // ⚠️ ROUND-HALF-TO-EVEN, and written the way the KERNEL writes it rather than as
                // MathF.Round. The two agree, but "agree" is the claim that has to stay true: this must
                // match RoundImpl in ElementWiseKernels bit for bit, because whichever path runs decides a
                // phoneme's frame count, and a single half-case disagreeing shifts every later sample.
                for (int i = 0; i < v.Length; i++)
                {
                    float x = v[i];
                    float rounded = (float)System.Math.Floor(x + 0.5f);
                    float xp = x + 0.5f;
                    if (xp == rounded && (float)System.Math.Floor(rounded * 0.5f) * 2f != rounded) rounded -= 1f;
                    outv[i] = rounded;
                }
                result = outv; return true;
            }
            case "Clip":
            {
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                // ⚠️ THE BOUNDS ARE FLOATS AND LIVE IN TWO PLACES. Opset 6 puts them in `min`/`max`
                // ATTRIBUTES; opset 11+ (what every current exporter emits) puts them in optional INPUTS,
                // where an omitted one is an EMPTY NAME rather than a missing slot - so "has an input at
                // index 2" is not the test. Mirrors ClipOperator, which is the code that runs when this
                // declines; the two disagreeing would mean the same Clip clamps differently depending on
                // whether its value happened to be needed as a shape.
                float lo = float.MinValue, hi = float.MaxValue;
                if (!TryAttrFloat(node, "min", ref lo) || !TryAttrFloat(node, "max", ref hi)) return false;
                if (ins.Length > 1 && !string.IsNullOrEmpty(ins[1]))
                {
                    var lv = Vals(ins[1]);
                    if (lv == null) return false;               // a bound we cannot see is not a bound we may guess
                    if (lv.Length > 0) lo = lv[0];
                }
                if (ins.Length > 2 && !string.IsNullOrEmpty(ins[2]))
                {
                    var hv = Vals(ins[2]);
                    if (hv == null) return false;
                    if (hv.Length > 0) hi = hv[0];
                }
                var outv = new float[v.Length];
                for (int i = 0; i < v.Length; i++) outv[i] = System.Math.Clamp(v[i], lo, hi);
                result = outv; return true;
            }
            case "CumSum":
            {
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                // ⚠️ DECLINE RATHER THAN GUESS THE LAYOUT. The interpreter holds values FLAT, so a
                // cumulative sum along an inner axis needs the real shape to stride correctly. Resolve
                // only the case the flat buffer already expresses - one summed axis - and let anything
                // else take the GPU round trip it was taking before. Same for exclusive/reverse: they are
                // cheap to implement and impossible to verify against a model that never emits them.
                var shape = ShapeOf(ins[0]);
                if (shape != null)
                {
                    var nonTrivial = 0;
                    foreach (var d in shape) if (d > 1) nonTrivial++;
                    if (nonTrivial > 1) return false;
                }
                if (AttrLong("exclusive", 0) != 0 || AttrLong("reverse", 0) != 0) return false;
                var axisVals = ins.Length > 1 ? Vals(ins[1]) : null;
                if (ins.Length > 1 && !string.IsNullOrEmpty(ins[1]) && axisVals == null) return false;
                // 🔴 A VALUE SHORTER THAN ITS TENSOR IS A WRONG VALUE, NOT A SHORTER ONE. This op's
                // result sizes every tensor after the duration predictor, so summing a truncated view of
                // its input produces a shorter UTTERANCE and nothing that looks like an error. MEASURED
                // while the Gather above was returning one element of a 35-element row: 13 frames instead
                // of 182, i.e. 0.33 s of audio for a 2.27 s line, at correlation 0.15. Declining costs one
                // GPU round trip; not declining costs the audio.
                if (shape != null)
                {
                    var expected = 1;
                    foreach (var d in shape) expected *= d > 0 ? d : 1;
                    if (expected != v.Length) return false;
                }
                var outc = new float[v.Length];
                var running = 0f;
                for (int i = 0; i < v.Length; i++) { running += v[i]; outc[i] = running; }
                result = outc; return true;
            }
            case "ReduceSum":
            {
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                // Same decline-rather-than-guess rule as CumSum: the interpreter holds values FLAT, so a
                // reduction along an inner axis of a genuinely multi-dimensional tensor cannot be strided
                // correctly here. Resolve the case the flat buffer expresses - at most one non-trivial
                // axis - and let anything else take the round trip it takes today.
                var rshape = ShapeOf(ins[0]);
                if (rshape != null)
                {
                    var nonTrivial = 0;
                    foreach (var d in rshape) if (d > 1) nonTrivial++;
                    if (nonTrivial > 1) return false;
                    // A value shorter than its tensor is a WRONG value, not a shorter one - summing a
                    // truncated view yields a shorter utterance and nothing that looks like an error.
                    // This is the defect the Gather fix chased: 13 frames instead of 182.
                    var expected = 1;
                    foreach (var d in rshape) expected *= d > 0 ? d : 1;
                    if (expected != v.Length) return false;
                }
                // 'axes' may be an attribute (opset < 13) or input 1 (opset >= 13). With a single
                // non-trivial axis the result is the same total either way, so the axes VALUE does not
                // change the answer - but an unresolvable axes input means the node is not what we think,
                // so decline.
                if (ins.Length > 1 && !string.IsNullOrEmpty(ins[1]) && Vals(ins[1]) == null) return false;
                float total = 0f;
                for (int i = 0; i < v.Length; i++) total += v[i];
                // keepdims (default 1) only affects RANK, and the interpreter stores values flat, so the
                // single total is the correct payload either way.
                result = new[] { total }; return true;
            }
            case "Mod": case "Min": case "Max":
            {
                if (ins.Length > 2) return false;      // Min and Max take any number of values
                var a = Vals(ins.Length > 0 ? ins[0] : null);
                var b = Vals(ins.Length > 1 ? ins[1] : null);
                if (a == null || b == null) return false;
                int len = System.Math.Max(a.Length, b.Length);
                if (!PairUp(ins[0], ins[1])) return false;
                var outv = new float[len];
                for (int i = 0; i < len; i++)
                {
                    float av = a[a.Length == 1 ? 0 : i], bv = b[b.Length == 1 ? 0 : i];
                    // Mod honours fmod exactly as ModOperator does (truncated for fmod=1, floored for the default 0).
                    outv[i] = node.OpType switch
                    {
                        "Mod" => AttrLong("fmod", 0) != 0 ? (bv != 0 ? av % bv : 0) : ElementWiseKernels.BroadcastFloorModOp(av, bv),
                        "Min" => System.Math.Min(av, bv), "Max" => System.Math.Max(av, bv), _ => av
                    };
                }
                result = outv; return true;
            }
            case "Transpose":
            {
                // Needed by the standard torch F.pad export, which builds its pad list by reshaping the
                // amounts into pairs, reversing them, TRANSPOSING, and flattening. Without this the chain
                // breaks here and the pad amounts fall back to a placeholder - which is not a silent
                // wrong answer but a hard crash, because the fallback is the wrong LENGTH for the rank.
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                if (v == null) return false;
                var shape = ShapeOf(ins.Length > 0 ? ins[0] : null);
                if (shape == null || shape.Length == 0) return false;

                long total = 1;
                foreach (var d in shape) total *= d;
                // If our shape and the value vector disagree, one of them is already wrong; guessing which
                // would turn a detectable failure into a plausible wrong answer.
                if (total != v.Length) return false;

                var perm = AttrLongArray("perm");
                if (perm == null || perm.Length == 0)
                {
                    perm = new long[shape.Length];
                    for (int i = 0; i < shape.Length; i++) perm[i] = shape.Length - 1 - i;   // ONNX default: reverse
                }
                if (perm.Length != shape.Length) return false;

                var axes = new int[shape.Length];
                var outShape = new int[shape.Length];
                for (int i = 0; i < shape.Length; i++)
                {
                    int axis = (int)perm[i];
                    if (axis < 0) axis += shape.Length;
                    if (axis < 0 || axis >= shape.Length) return false;
                    axes[i] = axis;
                    outShape[i] = shape[axis];
                }

                var inStrides = new int[shape.Length];
                inStrides[shape.Length - 1] = 1;
                for (int i = shape.Length - 2; i >= 0; i--) inStrides[i] = inStrides[i + 1] * shape[i + 1];

                var transposed = new float[v.Length];
                var index = new int[shape.Length];
                for (int flat = 0; flat < transposed.Length; flat++)
                {
                    int src = 0;
                    for (int i = 0; i < shape.Length; i++) src += index[i] * inStrides[axes[i]];
                    transposed[flat] = v[src];
                    for (int i = shape.Length - 1; i >= 0; i--)
                    {
                        if (++index[i] < outShape[i]) break;
                        index[i] = 0;
                    }
                }
                result = transposed; return true;
            }
            case "ConstantOfShape":
            {
                var shp = Vals(ins.Length > 0 ? ins[0] : null);
                if (shp == null) return false;
                long len = 1; foreach (var d in shp) len *= (long)d;
                if (len < 0 || len > 4096) return false;
                // The fill value is a tensor-valued "value" attribute (default 0 per ONNX, but often 1). Parse it
                // across the representations the loader may produce; if we can't, DON'T guess - read it back.
                float val;
                object? vo = null;
                node.Attributes?.TryGetValue("value", out vo);
                switch (vo)
                {
                    case float[] vf when vf.Length > 0: val = vf[0]; break;
                    case int[] vi when vi.Length > 0: val = vi[0]; break;
                    case long[] vl when vl.Length > 0: val = vl[0]; break;
                    case float f: val = f; break;
                    case int ii: val = ii; break;
                    case long ll: val = ll; break;
                    case null: val = 0f; break; // no attribute → ONNX default 0
                    default: return false;      // unknown representation → fall through to GPU readback
                }
                var outv = new float[len];
                for (int i = 0; i < len; i++) outv[i] = val;
                result = outv; return true;
            }
            case "Expand":
            {
                var v = Vals(ins.Length > 0 ? ins[0] : null);
                var shp = Vals(ins.Length > 1 ? ins[1] : null);
                if (v == null || shp == null) return false;
                long len = 1; foreach (var d in shp) len *= (long)d;
                if (len < 0 || len > 4096) return false;
                if (v.Length == 1) { var outv = new float[len]; for (int i = 0; i < len; i++) outv[i] = v[0]; result = outv; return true; }
                if (v.Length == len) { result = v; return true; }
                return false;
            }
            // NOTE: Range/Pow/Reciprocal/Cos/Sin are NOT handled - they generate FLOAT data (RoPE/positional
            // frequencies), not integer shape vectors. They are float tensors, so the integer-tensor readback gate
            // skips their (unused) readback anyway; a CPU re-derivation would be float-rounding-unreliable.
            default: return false;
        }
    }

    public Task<Dictionary<string, Tensor>> RunAsync(Dictionary<string, Tensor> inputs) => RunWithPausesAsync(inputs, null);

    /// <summary>
    /// Where a run waits for its caller: before each node of <see cref="Before"/> it awaits <see cref="Paused"/>. Several runs, of one executor or of executors that share a pool, may be under way
    /// like this as long as only one of them is ever between two pauses: the parts of a prompt take turns, block by block (<see cref="InferenceSession.PromptChunk"/>). The caller sets what the executor
    /// keeps as properties (<see cref="DecodePastLen"/> and the state caches) before it lets a run go on. If <see cref="Paused"/> throws, the run gives its buffers back and ends with that exception.
    /// </summary>
    internal sealed record RunPauses(IReadOnlySet<int> Before, Func<Task> Paused)
    {
        /// <summary>Called before every node with its index. What it throws ends the run, which gives its buffers back first.</summary>
        public Func<int, ValueTask>? Look { get; init; }
        /// <summary>No pauses, only looks: for a run that somebody may cancel.</summary>
        public static RunPauses Looking(Func<int, ValueTask> look) => new(new HashSet<int>(), () => Task.CompletedTask) { Look = look };
    }

    /// <summary>For each two successive nodes of type <paramref name="opType"/> (the last operator of a block) the node between them before which the fewest tensors of a run are alive.</summary>
    internal int[] CutsBetween(string opType)
    {
        var nodes = _graph.Nodes;
        var lastUse = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Length; i++) foreach (var name in nodes[i].RefInputNames) if (!string.IsNullOrEmpty(name)) lastUse[name] = i;
        foreach (var name in _graph.OutputNames) lastUse[name] = nodes.Length;
        var change = new int[nodes.Length + 2];                                   // of the number of live tensors, by the node before which it is counted
        for (int i = 0; i < nodes.Length; i++)
            foreach (var name in nodes[i].OutputNames)
                if (!string.IsNullOrEmpty(name) && lastUse.TryGetValue(name, out int last) && last > i) { change[i + 1]++; change[last + 1]--; }
        var cuts = new List<int>();
        for (int i = 0, alive = 0, fewest = 0, at = -1; i < nodes.Length; i++)
        {
            alive += change[i];
            if (at >= 0 && (at == 0 || alive < fewest)) { fewest = alive; at = i; }
            if (nodes[i].OpType != opType) continue;
            if (at > 0) cuts.Add(at);
            at = 0;                                                                // the next node is the first candidate
        }
        return cuts.ToArray();
    }

    /// <summary><see cref="RunAsync"/>, waiting for the caller where <paramref name="pauses"/> says.</summary>
    internal async Task<Dictionary<string, Tensor>> RunWithPausesAsync(Dictionary<string, Tensor> inputs, RunPauses? pauses)
    {
        // Restore (not clear) the published node on exit: a subgraph executor (If/Loop/Scan body) runs INSIDE
        // an outer node, so the outer run's node is the right attribution again once the body returns. Without
        // this the last node of the last run stayed published forever, and pool misses made outside any run
        // (pipeline pre/post-processing) were blamed on it.
        // Same for the pool's scratch sink: a body run that shares this pool installs its own and must hand the
        // outer node's back, or the outer node's remaining unnamed Rents would be recorded nowhere.
        int prevNode = CurrentRunNodeIndex;
        string? prevOp = CurrentRunOpType;
        var prevSink = _pool.SwapScratchSink(null);
        // not planned with pauses: the rents of several runs mix, so a recorded order seldom comes again (it would be safe: a slot that is taken falls back to the buckets)
        _pool.BeginPlannedRun(this, PlannedReuseEligible && pauses is not { Before.Count: > 0 });
        var held = new HeldByRun(); bool whole = false;
        try
        {
            await ShaderCacheStore.WarmOnceAsync(_accelerator);   // browser WebGPU: the stored shaders, once per page, and their pipelines built, before this run loads kernels
            var result = await RunAsyncCore(inputs, pauses, held);
            whole = true;
            ShaderCacheStore.NoteRun(_accelerator);                 // new shaders generated: stored in the background once the page settles
            return result;
        }
        catch when (held.GiveBack != null)
        {
            try { await _accelerator.SynchronizeAsync(); } catch { /* the first exception tells more */ }      // kernels that were launched may still use the buffers
            held.GiveBack();
            throw;
        }
        finally { _pool.EndPlannedRun(this, whole); CurrentRunNodeIndex = prevNode; CurrentRunOpType = prevOp; _pool.SwapScratchSink(prevSink); }
    }

    // what a run that ends with an exception returns to the pool: everything it rented, which nobody else knows of (null in a capture)
    private sealed class HeldByRun { public Action? GiveBack; }

    private async Task<Dictionary<string, Tensor>> RunAsyncCore(Dictionary<string, Tensor> inputs, RunPauses? pauses, HeldByRun held)
    {
        // Pool state at the START of a capture pass. A miss COUNT says the capture allocated; this says
        // WHY - an empty pool (warm primed nothing that survived) reads very differently from a pool full
        // of the wrong bucket sizes, and the priming fix is different for each. Rides the existing
        // CaptureTraceFile opt-in so it costs nothing on a normal run.
        if (SuppressDrains && CaptureTraceFile != null)
        {
            try { System.IO.File.AppendAllText(CaptureTraceFile,
                $"== capture-regime pass start: free={_pool.AvailableBufferCount} "
                + $"live={_pool.LiveNamedCount} "
                + $"missesSoFar={Tensors.BufferPool.CaptureMissCount} "
                + $"returnsSoFar={Tensors.BufferPool.CaptureReturnCount} "
                + $"buckets[{_pool.BucketProfileSummary()}]\n"); } catch { }
        }
        ForwardGeneration = Interlocked.Increment(ref _forwardGenerationSequence);   // per-forward; resets the "stable capture slot" counters (CUDA-graph capture)
        _opLog.Clear();
        LastRunIntegerDivCount = 0;
        LastRunReadbackCount = 0;
        LastRunReadbackMs = 0;
        LastRunReadbackNames.Clear();
        LastRunSyncDrainCount = 0; LastRunDeviceWaits = 0;
        LastRunSyncDrainMs = 0;
        LastRunSyncDrainByBytesCount = 0;
        LastRunWorkSubmitCount = 0;
        LastRunDeferredReleaseBytes = 0;
        LastRunPeakPendingReleaseBytes = 0;
        var _runSw = System.Diagnostics.Stopwatch.StartNew();
        using var slowRun = SlowSteps.Begin();
        var _drainSw = new System.Diagnostics.Stopwatch();
        var hostValues = StartHostValues();
        var inLists = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        if (_baseTensors == null || _baseTensorsWeightCount != _weights.Count)
        {
            _baseTensors = new Dictionary<string, Tensor>(_weights);
            _baseTensorsWeightCount = _weights.Count;
        }
        var tensors = new Dictionary<string, Tensor>(_baseTensors);
        // Inputs, then weights, used to be inserted in that order, so a weight won a name clash: keep that.
        foreach (var (name, tensor) in inputs) tensors.TryAdd(name, tensor);

        // Reference counting for buffer recycling + the runtime-constant map. Clone the graph-fixed templates
        // (precomputed once by EnsureRunTemplates) and pin only this call's inputs — instead of re-walking all
        // ~1400 nodes for the refcounts + a LINQ Constant scan + a node walk to strip stale constants on EVERY
        // token. The templates already pin graph outputs + weights to int.MaxValue and pre-strip non-Constant
        // node outputs from the constants, so the result is identical to the per-run rebuild.
        EnsureRunTemplates();
        var refCounts = new Dictionary<string, int>(_baseRefCounts!);
        foreach (var name in inputs.Keys) refCounts[name] = int.MaxValue;

        var runtimeConstants = new Dictionary<string, float[]>(_cleanConstants!);
        // CUDA-graph capture: seed the FULL runtime-constant set captured from the warm pass. The capture pass
        // skips ALL per-node readbacks (a readback is illegal mid-capture), so without this seed a downstream
        // shape op whose value was read back in warm would be MISSING here → it would dispatch instead of elide
        // → the per-forward arena rent sequence would diverge from warm → a slot resize (cuMemAlloc) mid-capture.
        // Seeding keeps the elide decisions (and thus the whole rent/dispatch sequence) identical to the warm pass.
        if (UseCaptureParamSlots && SuppressDrains && _captureRuntimeSeed != null)
            foreach (var kv in _captureRuntimeSeed) runtimeConstants[kv.Key] = kv.Value;
        if (HostInputValues != null)
            foreach (var (name, values) in HostInputValues) runtimeConstants[name] = values;
        // Host-value graph inputs (see _hostValueGraphInputs). Skipped mid-capture like every other readback.
        if (!SuppressDrains)
            foreach (var hvName in _hostValueGraphInputs)
                if (!runtimeConstants.ContainsKey(hvName) && inputs.TryGetValue(hvName, out var hvT)
                    && hvT.ElementCount > 0 && hvT.ElementCount <= 64)
                {
                    var stage = ReadbackStagingView(hvT.ElementCount);   // pooled - see _readbackStaging
                    stage.CopyFrom(hvT.Data.SubView(0, hvT.ElementCount));
                    await _accelerator.SynchronizeAsync();
                    runtimeConstants[hvName] = await _readbackStaging!.CopyToHostAsync<float>(0, hvT.ElementCount);
                }
        // Runtime CPU shape interpreter (gated on ShapeSubgraphFoldEnabled): shape-op outputs it resolves on the
        // CPU this run. Their value is put straight into runtimeConstants and their per-node GPU->CPU readback is
        // skipped - correct by construction because it reads the REAL runtime tensor shapes as tensors flow.
        var shapeInterpVals = new Dictionary<string, float[]>();
        var elidedOutputs = new HashSet<string>();   // elide-gap diagnostics (throw-site invariant report)
        // Gate the CPU shape interpreter to the browser GPU backends. On WebGPU/WebGL a per-op readback is a
        // ~345ms mapAsync round-trip, so computing shape ops on the CPU + skipping the readback is a massive win.
        // On CUDA/OpenCL/CPU a readback is a cheap synchronous memcpy, so the interpreter's CPU->GPU write cost is
        // a slight net loss there (and its CPU-backend path can fault) — so it stays off on native backends.
        // Interpreter runs on the browser GPU backends (readback-skip win) OR whenever dispatch-elide is on
        // (all-backend: eliding the node removes orchestration everywhere, not just the readback).
        bool shapeInterp = GraphCompiler.ShapeSubgraphFoldEnabled
            && (_accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL
                || ShapeInterpElideDispatch);
        LastRunShapeInterpMismatches = 0;
        LastRunShapeInterpResolved = 0;

        // Decode-loop output recycling: this executor is reused every step (fixed-shape decode), but
        // the graph's OUTPUT buffers (logits + present.*) are never refcount-released — they're the
        // results. Without this they'd accumulate ~13 fresh buffers/step (logits alone ≈11MB) and OOM
        // long generations. Gated on CacheShapeReadbacks (the decode-loop signal, where the caller has
        // consumed the prior outputs before this call): return last run's output buffers to the pool
        // BEFORE renting, so this run's same-named, same-shape outputs reuse them. _namedBuffers still
        // maps the output names to the prior buffers here, so Return→bucket→Rent recycles cleanly.
        if (CacheShapeReadbacks && _priorRunOutputs != null)
        {
            foreach (var t in _priorRunOutputs) _pool.Return(t);
            _priorRunOutputs = null;
        }

        // Readback cache (auto-detecting). Once finalized, seed the proven-stable shape-derived values
        // so the per-node capture loop SKIPS their GPU round-trips. While probing (first two runs),
        // record this run's readbacks for cross-run comparison.
        bool warmReadback = CacheShapeReadbacks && _readbackStableFinalized && _readbackStable != null;
        if (warmReadback)
            foreach (var (k, v) in _readbackStable!) runtimeConstants[k] = v;
        Dictionary<string, float[]>? readbackThisRun =
            (CacheShapeReadbacks && !_readbackStableFinalized) ? new Dictionary<string, float[]>() : null;

        int nodeIdx = 0;
        var pendingReleases = new List<Tensor>();
        long pendingReleaseBytes = 0; // bytes of buffers in pendingReleases; triggers an early drain past the cap
        double workSinceSubmit = 0;   // estimated FLOPs queued since the last submit (WebGPU; see SubmitWorkBudgetFlops)
        // Unnamed Rents made by the node now executing (see BufferPool.SwapScratchSink), and those waiting for
        // the next drain. Not recorded in a capture regime: a captured plan replays WITHOUT running C#, so a
        // scratch buffer an op filled from the CPU (a params upload) must still hold those bytes at replay -
        // recycling it into a later node would hand the replay that node's data. There the old behaviour (kept
        // until the pool is disposed) is the correct one, and capture-slot Rents never reach the sink anyway.
        var nodeScratch = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        var pendingScratch = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        _pool.SwapScratchSink(SuppressDrains || UseCaptureParamSlots ? null : nodeScratch);
        CompiledNode? scratchNode = null;
        // Mixed-precision activations (ActivationDtype != F32): eligible float feature-map intermediates are
        // stored low-p here (NOT in `tensors`); consumers convert back to an fp32 temp at input-gather.
        // Empty + untouched when ActivationDtype == F32 (the whole path is guarded), so F32 is unchanged.
        var halfTensors = new Dictionary<string, HalfTensor>();
        var pendingHalfReleases = new List<HalfTensor>();
        Tensor?[]? running = null;     // the outputs of the node that runs, until they are in `tensors`
        // not in a capture: whoever records one decides what happens to its buffers
        if (!SuppressDrains) held.GiveBack = () =>
        {
            foreach (var b in nodeScratch) _pool.ReturnScratch(b);
            foreach (var b in inLists) _pool.ReturnScratch(b);
            foreach (var b in pendingScratch) _pool.ReturnScratch(b);
            foreach (var t in pendingReleases) _pool.Return(t);
            foreach (var h in pendingHalfReleases) _pool.ReturnHalf(h);
            // counted uses left, or an output of the graph; the others belong to the caller, the model or the shape cache
            bool Ours(string name) => refCounts.TryGetValue(name, out int uses) && uses > 0
                && (uses < int.MaxValue || _graph.OutputNames.Contains(name) && !inputs.ContainsKey(name) && !_weights.ContainsKey(name) && _shapeBufferCache?.ContainsKey(name) != true);
            foreach (var (name, h) in halfTensors) if (Ours(name)) _pool.ReturnHalf(h);
            foreach (var (name, t) in tensors) if (Ours(name)) _pool.Return(t);
            foreach (var t in running ?? Array.Empty<Tensor?>()) if (t?.Name != null && !(_shapeBufferCache?.TryGetValue(t.Name, out var kept) == true && ReferenceEquals(kept.Buf, t))) _pool.Return(t);
        };

        // Input-independent folding (see FoldInputIndependentNodes).
        if (_foldPendingBuffers != null)
        {
            // A recording forward that never committed (it threw): its copies may still be referenced by
            // submitted work, so drain before freeing them.
            await _accelerator.SynchronizeAsync();
            foreach (var b in _foldPendingBuffers) b.Dispose();
            _foldPendingBuffers = null;
        }
        // The fold is valid for the input SHAPES it was recorded at. An executor normally has fixed shapes, but one
        // without a recompile graph runs whatever it is given - so key it, and drop it when the shapes change.
        string? foldSig = null;
        if (FoldInputIndependentNodes && _foldNode != null && !_foldDisabled)
        {
            var sb = new System.Text.StringBuilder();
            foreach (var (nm, t) in inputs) sb.Append(nm).Append(':').Append(string.Join(",", t.Shape)).Append('|');
            foldSig = sb.ToString();
            if (_foldReady && foldSig != _foldInputSig)
            {
                await _accelerator.SynchronizeAsync();
                DropFold();
            }
        }
        bool foldEligible = FoldInputIndependentNodes && _foldNode != null && !_foldDisabled
            && !SuppressDrains && !UseCaptureParamSlots && ActivationDtype == ActivationPrecision.F32
            && DecodeKVCache == null && ConvStateCache == null && (_kvCacheInfo?.NumLayers ?? 0) == 0 && !BreakAtNode.HasValue;
        bool foldWarm = foldEligible && _foldReady;
        bool foldRecord = foldEligible && !_foldReady;
        Dictionary<string, Tensor>? foldTensorsRec = null;
        Dictionary<string, float[]>? foldValuesRec = null, foldInterpRec = null;
        bool foldAbort = false;
        LastRunFoldedNodes = 0;
        LastRunFoldedVisited = 0;
        LastRunFoldState = !FoldInputIndependentNodes ? "off"
            : _foldNode == null ? "no foldable nodes"
            : _foldDisabled ? $"disabled ({_foldAbortReason})"
            : SuppressDrains || UseCaptureParamSlots ? "capture"
            : ActivationDtype != ActivationPrecision.F32 ? $"activations {ActivationDtype}"
            : DecodeKVCache != null || ConvStateCache != null || (_kvCacheInfo?.NumLayers ?? 0) > 0 ? "decode state"
            : BreakAtNode.HasValue ? "break"
            : foldWarm ? $"warm ({_foldTensors!.Count} frontier tensors, {_foldValues!.Count} values)"
            : $"recording ({_foldNode.Count(f => f)} foldable nodes, frontier {_foldFrontier!.Count})";
        if (foldWarm)
        {
            foreach (var (nm, t) in _foldTensors!) { tensors[nm] = t; refCounts[nm] = int.MaxValue; }
            foreach (var (nm, v) in _foldValues!) runtimeConstants[nm] = v;
            foreach (var (nm, v) in _foldInterp!) shapeInterpVals[nm] = v;
        }
        else if (foldRecord)
        {
            foldTensorsRec = new(StringComparer.Ordinal);
            foldValuesRec = new(StringComparer.Ordinal);
            foldInterpRec = new(StringComparer.Ordinal);
            _foldPendingBuffers = new();
        }
        // Keeps a folded node's results: every host value it produced, and an executor-owned copy of each
        // frontier tensor. Called for node i at the top of iteration i+1 - its outputs are still live there
        // (only LATER nodes consume them) and its kernel is already recorded, so the copy lands after it.
        void FoldKeep(int idx)
        {
            var n = _graph.Nodes[idx];
            foreach (var o in n.OutputNames)
            {
                if (string.IsNullOrEmpty(o)) continue;
                if (runtimeConstants.TryGetValue(o, out var v)) foldValuesRec![o] = v;
                if (shapeInterpVals.TryGetValue(o, out var sv)) foldInterpRec![o] = sv;
                if (!_foldFrontier!.Contains(o)) continue;
                if (halfTensors.ContainsKey(o)) { foldAbort = true; _foldAbortReason ??= $"half tensor {o}"; continue; }
                if (tensors.TryGetValue(o, out var t))
                {
                    int count = t.ElementCount;
                    if (count > 0 && t.Data.Length >= count)
                    {
                        var buf = _accelerator.Allocate1D<float>(count);
                        _foldPendingBuffers!.Add(buf);
                        buf.View.SubView(0, count).CopyFrom(t.Data.SubView(0, count));
                        foldTensorsRec![o] = new Tensor(buf.View, t.Shape.ToArray(), o);
                    }
                    else foldTensorsRec![o] = t;   // shape-only / empty: no data to keep, the tensor itself is enough
                }
                else if (!runtimeConstants.ContainsKey(o)) { foldAbort = true; _foldAbortReason ??= $"{n.OpType} {o}: no tensor, no value"; }
            }
        }
        int foldLoopIdx = -1;


        // Capture pass keeping its drains: outputs of nodes that recorded no GPU work (see
        // CaptureRecordedWorkCounter). Null outside that regime, so a normal forward is untouched.
        var pinCounter = SuppressDrains && KeepDrainsDuringCapture ? CaptureRecordedWorkCounter : null;
        var capturePinned = new HashSet<string>();
        CompiledNode? pinPrevNode = null;
        int pinPrevMark = 0;
        long pinnedBytesFloor = 0;
        MemoryBuffer? BufOf(string name)
        {
            try
            {
                if (tensors.TryGetValue(name, out var t)) return ((IArrayView)t.Data).Buffer;
                if (halfTensors.TryGetValue(name, out var h)) return ((IArrayView)h.Data).Buffer;
            }
            catch { }
            return null;
        }
        void ClassifyForCapture(CompiledNode n, int markAtStart)
        {
            if (pinCounter!() != markAtStart)
            {
                // the node recorded work: its outputs are replayed
                if (CaptureAccessLog is { } log)
                {
                    var ins = n.InputNames.Where(x => !string.IsNullOrEmpty(x)).ToArray();
                    var outs = n.OutputNames.Where(x => !string.IsNullOrEmpty(x)).ToArray();
                    log.Add((nodeIdx - 1, n.OpType, ins, ins.Select(BufOf).ToArray(), outs, outs.Select(BufOf).ToArray()));
                }
                return;
            }
            foreach (var outName in n.OutputNames)
            {
                if (string.IsNullOrEmpty(outName)) continue;
                MemoryBuffer? outBuf = null;
                try
                {
                    if (tensors.TryGetValue(outName, out var ot)) outBuf = ((IArrayView)ot.Data).Buffer;
                    else if (halfTensors.TryGetValue(outName, out var oh)) outBuf = ((IArrayView)oh.Data).Buffer;
                }
                catch { }
                if (outBuf == null) continue;   // not a GPU tensor (CPU-resolved / elided): nothing to pin
                // A zero-copy view of an input is exactly as replayable as that input.
                string? aliasOf = null;
                foreach (var inName in n.InputNames)
                {
                    if (string.IsNullOrEmpty(inName)) continue;
                    try
                    {
                        if (tensors.TryGetValue(inName, out var it) && ReferenceEquals(((IArrayView)it.Data).Buffer, outBuf)) { aliasOf = inName; break; }
                        if (halfTensors.TryGetValue(inName, out var ih) && ReferenceEquals(((IArrayView)ih.Data).Buffer, outBuf)) { aliasOf = inName; break; }
                    }
                    catch { }
                }
                if (aliasOf == null || capturePinned.Contains(aliasOf)) capturePinned.Add(outName);
            }
        }

        // Decrement each consumed input's refcount and, when it hits zero, defer-release its buffer (low-p or
        // fp32) until the next drain (ordered, browser-safe). Shared by the normal fp32 path and the F16
        // precision-aware pass-through below — single source of truth for input lifetime.
        void ReleaseConsumedInputs(CompiledNode n)
        {
            foreach (var inputName in n.RefInputNames)
            {
                if (string.IsNullOrEmpty(inputName)) continue;
                if (TraceRefsMatch != null && inputName.Contains(TraceRefsMatch, StringComparison.Ordinal))
                    Console.WriteLine($"[REF] node {CurrentRunNodeIndex} {n.OpType} consumes '{inputName}': refcount "
                        + (refCounts.TryGetValue(inputName, out var trc) ? (trc == int.MaxValue ? "PINNED" : $"{trc} -> {trc - 1}") : "ABSENT")
                        + (tensors.TryGetValue(inputName, out var ttr) ? $" tensor #{System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(ttr):x}" : " (no tensor)"));
                if (refCounts.TryGetValue(inputName, out var rc) && rc < int.MaxValue)
                {
                    refCounts[inputName] = rc - 1;
                    if (rc - 1 <= 0)
                    {
                        // CUDA-graph capture: drains are suppressed, so the deferred-release path would never
                        // return buffers mid-forward → the whole working set stays live → pool miss → cuMemAlloc
                        // (ILLEGAL during capture, crashes). Instead return IMMEDIATELY: on the single capture
                        // stream, a later node's kernel that re-Rents this buffer is recorded after this input's
                        // last consumer, so stream ordering makes the reuse safe with no host drain. Keeps the
                        // captured forward's pool footprint bounded with ZERO allocation.
                        //
                        // 🔴 CUDA ONLY, and the restriction it serves is CUDA's. `cuMemAlloc` mid-capture is what
                        // makes a pool miss fatal there; a WebGPU capture merely RECORDS dispatches, so allocating
                        // during it is fine. Applying this to WebGPU bought nothing and cost correctness:
                        // MEASURED 2026-09-09 on ZipVoice's fm_decoder, a replay differed from a plain forward in
                        // 16900 of 16900 values (worst 3.873695), deterministically, since 2026-09-04. With the
                        // immediate return off it is 0 of 16900 (worst 0.000000).
                        //
                        // ⚠️ The stream-ordering argument above is what fails here. It holds for a single CUDA
                        // stream; a WebGPU replay submits the recorded plan with its own encoder/barrier
                        // structure, so once one buffer serves TWO tensors the replay is not equivalent to the
                        // forward it recorded. REUSE INSIDE THE CAPTURE is the fault - not the buffer escaping to
                        // the shared pool afterwards, which was built, measured and REFUTED (identical 16900,
                        // worst 3.873695) before landing this.
                        bool captureImmediate = (SuppressDrains && CaptureImmediateReturn
                                             && _accelerator.AcceleratorType == AcceleratorType.Cuda) || ImmediateReleaseActive;
                        if (halfTensors.TryGetValue(inputName, out var hrel))
                        {
                            halfTensors.Remove(inputName);
                            if (captureImmediate) _pool.ReturnHalf(hrel);
                            else { pendingHalfReleases.Add(hrel); pendingReleaseBytes += (long)hrel.ElementCount * 2; }
                        }
                        else if (tensors.TryGetValue(inputName, out var releaseTensor))
                        {
                            if (captureImmediate) _pool.Return(releaseTensor);
                            else { pendingReleases.Add(releaseTensor); pendingReleaseBytes += (long)releaseTensor.ElementCount * sizeof(float); }
                        }
                    }
                }
            }
        }

        /// <summary>
        /// Release the outputs a node produced that NOTHING will ever read.
        /// </summary>
        /// <remarks>
        /// 🔴 These cannot go through <c>ReleaseConsumedInputs</c>, because that walks refcounts and a
        /// name with no consumer never gets one - it is invisible to the whole lifetime mechanism, which
        /// is exactly why it leaked silently. See where <c>_deadOutputs</c> is built for the measurement.
        /// ⚠️ Deferred like every other release, never returned immediately: the node's own kernel may
        /// still be queued against this buffer, and handing it back to the pool before the drain is how a
        /// later Rent reads memory the GPU is still writing.
        /// </remarks>
        void ReleaseDeadOutputs(CompiledNode n)
        {
            if (_deadOutputs is not { Count: > 0 }) return;
            // CUDA-graph capture: the same immediate return as a consumed input (see ReleaseConsumedInputs - single stream, so a later re-Rent
            // is ordered after this node's kernel). Deferred to a drain that capture suppresses, a dead output was NEVER returned in the
            // capture pass while the warm passes recycled it, so the capture needed more buffers than warm primed. MEASURED 2026-11-08,
            // D-FINE-S: a [1,300] dead output (TopK's unread values) left the 512 bucket one short and node 1073 hit cuMemAlloc mid-capture.
            bool immediate = ImmediateReleaseActive
                || (SuppressDrains && CaptureImmediateReturn && _accelerator.AcceleratorType == AcceleratorType.Cuda);
            foreach (var outName in n.OutputNames)
            {
                if (string.IsNullOrEmpty(outName) || !_deadOutputs.Contains(outName)) continue;
                if (TraceRefsMatch != null && outName.Contains(TraceRefsMatch, StringComparison.Ordinal))
                    Console.WriteLine($"[REF] node {CurrentRunNodeIndex} {n.OpType}: dead output '{outName}' released");
                if (halfTensors.TryGetValue(outName, out var hdead))
                {
                    halfTensors.Remove(outName);
                    if (immediate) _pool.ReturnHalf(hdead);
                    else { pendingHalfReleases.Add(hdead); pendingReleaseBytes += (long)hdead.ElementCount * 2; }
                }
                else if (tensors.TryGetValue(outName, out var dead))
                {
                    tensors.Remove(outName);
                    if (immediate) _pool.Return(dead);
                    else { pendingReleases.Add(dead); pendingReleaseBytes += (long)dead.ElementCount * sizeof(float); }
                }
            }
        }

        // Schedule the scratch node `n` rented for release at the next drain - all of it except buffers one of
        // n's outputs still views. Those escaped the node (SplitToSequence's pieces live on in a host Sequence;
        // an op may hand a temp out as its output) and recycling them would alias a live value, so they stay
        // out of the pool as every unnamed Rent used to. Called at the top of the NEXT node, which every path
        // through the loop body reaches, and once after the loop.
        void ScheduleNodeScratch(CompiledNode? n)
        {
            if (nodeScratch.Count == 0) return;
            foreach (var b in TakeReleasableScratch(nodeScratch, n, tensors, halfTensors, hostValues, inLists))
            {
                if (ImmediateReleaseActive) { _pool.ReturnScratch(b); continue; }
                pendingScratch.Add(b);
                pendingReleaseBytes += b.LengthInBytes;
            }
        }

        // Periodic GPU command-buffer drain: flush + wait every SyncIntervalNodes nodes, or early when the
        // deferred-release backlog exceeds MaxPendingReleaseBytes, then return the deferred buffers. Shared by
        // both execution paths so peak GPU memory is bounded to ~(live set + cap) regardless of which path ran.
        bool drainNow = false;     // before a pause: what this run no longer needs is for the others
        async Task DrainPointAsync()
        {
            // CUDA-graph capture records this forward; a synchronize would abort the capture. The
            // captured forward is warm, so skipping the drain leaks no buffers within the single pass.
            // A WebGPU forward capture keeps its drains - see KeepDrainsDuringCapture.
            if (SuppressDrains && !KeepDrainsDuringCapture) return;
            if (drainNow || nodeIdx % EffectiveSyncInterval == 0 || pendingReleaseBytes - pinnedBytesFloor >= EffectiveMaxPendingReleaseBytes)
            {
                if (nodeIdx % EffectiveSyncInterval != 0) LastRunSyncDrainByBytesCount++;
                _drainSw.Restart();
                try
                {
                    // See QueueOrderedDrains: on a WebGPU plain forward the queue orders every reuse after the
                    // submitted work, so submitting is enough - no host round trip. NOT when the drain fired because
                    // the deferred-release BYTE CAP was hit: that is memory pressure, and a submit alone lets the host
                    // enqueue the rest of the graph far ahead of the GPU while every buffer it replaced stays resident
                    // until the queued work runs (a 512 px SD VAE decode reached 8.3 GB of VRAM and Chrome 145-151 lost
                    // the device; per-op sync passed). The byte-cap drain waits so the cap bounds REAL memory.
                    if (QueueOrderedDrains && !SuppressDrains && _accelerator.AcceleratorType == AcceleratorType.WebGPU
                        && nodeIdx % EffectiveSyncInterval == 0)
                        _accelerator.Flush();
                    else if (!CudaDrainsWait && !drainNow && ImmediateReleaseActive && !UseCaptureParamSlots && _accelerator.AcceleratorType == AcceleratorType.Cuda
                        && pendingReleaseBytes - pinnedBytesFloor < EffectiveMaxPendingReleaseBytes) { }
                    else
                    {
                        LastRunDeviceWaits++; await _accelerator.SynchronizeAsync();
                    }
                }
                catch (Exception syncEx)
                {
                    var tailLen = Math.Min(40, _opLog.Count);
                    var tail = OpLogTail(40);
                    throw new Exception(
                        $"[GE node-{nodeIdx} sync] {syncEx.Message} || reclaims-this-process={Tensors.BufferPool.ReclaimFireCount} " +
                        $"({Tensors.BufferPool.ReclaimFreedBytes / 1048576.0:F0} MiB freed) || last {tailLen} ops: {tail}");
                }
                _drainSw.Stop(); LastRunSyncDrainCount++; LastRunSyncDrainMs += _drainSw.Elapsed.TotalMilliseconds;
                workSinceSubmit = 0;   // the drain submitted (or waited for) everything queued
                // Now safe to return deferred buffers — GPU has finished reading them
                foreach (var b in pendingScratch) _pool.ReturnScratch(b);
                pendingScratch.Clear();
                if (pinCounter != null && capturePinned.Count > 0)
                {
                    // Pinned buffers stay out of the pool until the end of the forward (the final release
                    // returns them, as it always has); the byte counter is left at their total so the cap
                    // still reflects what is pending.
                    var keep = new List<Tensor>(); var keepH = new List<HalfTensor>(); long keepBytes = 0;
                    foreach (var t in pendingReleases)
                        if (t.Name != null && capturePinned.Contains(t.Name)) { keep.Add(t); keepBytes += (long)t.ElementCount * sizeof(float); }
                        else _pool.Return(t);
                    foreach (var h in pendingHalfReleases)
                        if (h.Name != null && capturePinned.Contains(h.Name)) { keepH.Add(h); keepBytes += (long)h.ElementCount * 2; }
                        else _pool.ReturnHalf(h);
                    pendingReleases.Clear(); pendingReleases.AddRange(keep);
                    pendingHalfReleases.Clear(); pendingHalfReleases.AddRange(keepH);
                    LastRunDeferredReleaseBytes += pendingReleaseBytes - keepBytes;
                    if (pendingReleaseBytes > LastRunPeakPendingReleaseBytes)
                        LastRunPeakPendingReleaseBytes = pendingReleaseBytes;
                    pendingReleaseBytes = keepBytes;
                    // Pinned bytes are permanent for this pass: without discounting them a pinned set above
                    // the cap would force a drain after every node.
                    pinnedBytesFloor = keepBytes;
                    return;
                }
                foreach (var t in pendingReleases)
                    _pool.Return(t);
                foreach (var h in pendingHalfReleases)
                    _pool.ReturnHalf(h);
                pendingReleases.Clear();
                pendingHalfReleases.Clear();
                // Account the backlog this drain just cleared, BEFORE zeroing it - the backlog only grows
                // between drains, so sampling here captures both the running total and the true peak.
                LastRunDeferredReleaseBytes += pendingReleaseBytes;
                if (pendingReleaseBytes > LastRunPeakPendingReleaseBytes)
                    LastRunPeakPendingReleaseBytes = pendingReleaseBytes;
                pendingReleaseBytes = 0;
            }
        }

        // F16 precision-aware pass-through: when an op implements IPrecisionAwareOperator AND all its inputs are
        // resolvable (low-p or fp32) AND its output is half-eligible, run it reading low-p inputs and writing a
        // RentHalf output DIRECTLY — NO fp32 temp. Returns the half output on success (caller stores it), or null
        // to fall back to the fp32 convert-around-node path. This is what actually cuts the activation working
        // set (the convert-around-node path keeps an fp32 temp live next to the fp32 output, so it does not).
        HalfTensor? TryPrecisionAwarePassThrough(CompiledNode n, IPrecisionAwareOperator pao)
        {
            if (_paOpsAllowlist != null && !_paOpsAllowlist.Contains(n.OpType)) return null;
            if (n.OutputNames.Length != 1) return null;
            var outName = n.OutputNames[0];
            if (string.IsNullOrEmpty(outName)) return null;
            if (_graph.OutputNames.Contains(outName)) return null;                  // graph outputs stay fp32 for the caller
            if (_integerTensorNames.Contains(outName)) return null;
            if (runtimeConstants.ContainsKey(outName)) return null;
            if (refCounts.TryGetValue(outName, out var orc) && orc >= int.MaxValue) return null;  // retained (shape-cache)
            if (n.OutputShapes.Length < 1) return null;
            var rawShape = n.OutputShapes[0];
            var outShape = new int[rawShape.Length];
            for (int d = 0; d < rawShape.Length; d++) outShape[d] = rawShape[d] <= 0 ? 1 : rawShape[d];
            if (TensorHelpers.ElementCount(outShape) < 4096) return null;           // small tensors stay fp32 (parity with store floor)

            var mixed = new PrecisionAwareInput[n.InputNames.Length];
            for (int i = 0; i < n.InputNames.Length; i++)
            {
                var name = n.InputNames[i];
                if (string.IsNullOrEmpty(name)) return null;                        // these ops have no empty-optional inputs we pass through
                if (halfTensors.TryGetValue(name, out var h)) mixed[i] = new PrecisionAwareInput(h);
                else if (tensors.TryGetValue(name, out var t)) mixed[i] = new PrecisionAwareInput(t);
                else return null;                                                   // input not materialized → can't pass through
            }

            var halfOut = _pool.RentHalf(outShape, outName);
            var pctx = new OnnxOpContext
            {
                Inputs = Array.Empty<Tensor>(),
                Outputs = Array.Empty<Tensor>(),
                Attributes = n.Attributes,
                Pool = _pool,
                Format = FormatOf(n.Attributes),
                InputNames = n.InputNames,
                ConstantValues = runtimeConstants,
                IsInitializer = _isInitializer,
                IsInputTainted = IsInputTainted,
                IntegerTensorNames = _integerTensorNames,
                TensorTypes = _tensorTypes,
                Registry = _registry,
                OpType = n.OpType,
            };
            bool ok;
            try { ok = pao.TryExecuteHalf(pctx, mixed, halfOut, _precisionAware); }
            catch { _pool.ReturnHalf(halfOut); throw; }   // a real kernel failure must surface, not silently fall back
            if (!ok) { _pool.ReturnHalf(halfOut); return null; }
            return halfOut;
        }

        // OpProfile bookkeeping (see OpProfile). Each iteration closes the PREVIOUS node's interval, so every `continue`
        // path is covered without touching the loop body.
        var opProf = OpProfile;
        string? opProfPrev = null;
        long opProfT0 = 0, opProfD0 = 0, opProfA0 = 0;
        int opProfR0 = 0, opProfS0 = 0;
        long opProfB0 = 0; double opProfBms0 = 0, opProfL0 = 0;
        static double LaunchMsSoFar() => SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileCpuShaderResolveMs + SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileCpuArgBuildMs
            + SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileCpuBindGroupMs + SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileCpuEncodeMs;
        void OpProfileMark(string? nextOp)
        {
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            long d = SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileCpuDispatchCount;
            if (opProfPrev != null)
            {
                if (!opProf!.TryGetValue(opProfPrev, out var e)) opProf[opProfPrev] = e = new OpProfileEntry();
                e.Count++;
                e.WallMs += (now - opProfT0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                e.Dispatches += d - opProfD0;
                e.Readbacks += LastRunReadbackCount - opProfR0;
                e.Drains += LastRunSyncDrainCount - opProfS0;
                e.Submits += SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileBatchSubmitCount - opProfB0;
                e.SubmitMs += SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileBatchSubmitMs - opProfBms0;
                e.LaunchMs += LaunchMsSoFar() - opProfL0;
                e.AllocBytes += GC.GetAllocatedBytesForCurrentThread() - opProfA0;
            }
            opProfPrev = nextOp; opProfT0 = now; opProfD0 = d; opProfR0 = LastRunReadbackCount; opProfS0 = LastRunSyncDrainCount;
            opProfB0 = SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileBatchSubmitCount; opProfBms0 = SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.ProfileBatchSubmitMs; opProfL0 = LaunchMsSoFar();
            opProfA0 = GC.GetAllocatedBytesForCurrentThread();
        }

        int phCur = -1;
        long phT = 0;
        void PhaseMark(int next)
        {
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            if (phCur >= 0) OpPhaseMs[phCur] += (now - phT) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            phCur = next; phT = now;
        }
        if (opProf != null) System.Array.Clear(OpPhaseMs);

        // Drain cadence for this forward (read once - see DrainDue).
        int drainInterval = EffectiveSyncInterval;
        long drainMaxPending = EffectiveMaxPendingReleaseBytes;
        // The cheap synchronous half of DrainPointAsync's test: most nodes drain nothing, and an awaited async local
        // function costs a state machine per node in the browser's interpreter even when it returns at once.
        bool DrainDue() => !(SuppressDrains && !KeepDrainsDuringCapture)
            && (nodeIdx % drainInterval == 0 || pendingReleaseBytes - pinnedBytesFloor >= drainMaxPending);

        var loopNodes = _graph.Nodes;
        int[]? warmOrder = foldWarm && FoldWarmSkipFolded ? _foldWarmOrder : null;
        int loopCount = warmOrder?.Length ?? loopNodes.Length;
        if (warmOrder != null) LastRunFoldedNodes += _foldWarmSkipped;
        bool yieldToPage = _browserSubmits && BrowserYieldMs > 0 && !SuppressDrains;
        var yieldSw = yieldToPage ? System.Diagnostics.Stopwatch.StartNew() : null;
        for (int loopPos = 0; loopPos < loopCount; loopPos++)
        {
            // Browser: hand the page a turn between nodes once BrowserYieldMs of host time has passed (a cold run generates each node's kernels synchronously inside
            // its Execute: SD 1.5's first UNet call blocked Chrome's page thread 8.2 s, CLIP's 4.8 s; Lore 12-11). A timer (a real browser task), not Task.Yield,
            // which can continue without the event loop's turn. Never inside a capture (SuppressDrains).
            if (yieldSw != null && yieldSw.ElapsedMilliseconds >= BrowserYieldMs) { await Task.Delay(1); yieldSw.Restart(); }
            var node = loopNodes[warmOrder != null ? warmOrder[loopPos] : loopPos];
            if (opProf != null) OpProfileMark(node.OpType);
            if (opProf != null) PhaseMark(0);
            foldLoopIdx = warmOrder != null ? warmOrder[loopPos] : foldLoopIdx + 1;
            if (foldRecord && foldLoopIdx > 0 && _foldNode![foldLoopIdx - 1]) FoldKeep(foldLoopIdx - 1);
            if (foldWarm && _foldNode![foldLoopIdx])
            {
                if (opProf != null) PhaseMark(6);
                // Folded: its result is bound already. Its inputs are still consumed, so release them on time.
                ReleaseConsumedInputs(node);
                LastRunFoldedNodes++;
                LastRunFoldedVisited++;
                continue;
            }
            // The previous node is finished on every path through this body (including each `continue`).
            ScheduleNodeScratch(scratchNode);
            if (pauses?.Look is { } look) await look(foldLoopIdx);
            if (pauses != null && pauses.Before.Contains(foldLoopIdx))
            {
                if (pendingReleaseBytes > 0) { drainNow = true; await DrainPointAsync(); drainNow = false; }
                await pauses.Paused();
                _pool.SwapScratchSink(SuppressDrains || UseCaptureParamSlots ? null : nodeScratch);     // another run's since
            }
            scratchNode = node;
            CurrentRunNodeIndex = nodeIdx;   // published for BufferPool reclaim attribution (see CurrentRunNodeIndex doc)
            CurrentRunOpType = node.OpType;
            if (pinCounter != null)
            {
                // The previous node has finished (every path ends it before the next iteration); its
                // consumers release its outputs later, so classifying here always precedes their recycling.
                if (pinPrevNode != null) ClassifyForCapture(pinPrevNode, pinPrevMark);
                pinPrevNode = node;
                pinPrevMark = pinCounter();
            }
            // DIAGNOSTIC (CaptureTraceFile): append+flush BEFORE any per-node work so a native fault
            // (access violation / driver fault, uncatchable) on ANY path — elided, view, f16, or real
            // dispatch — leaves this node as the file's last line. See CaptureTraceFile doc.
            if (CaptureTraceFile != null)
            {
                // In a capture pass, the capture status BEFORE this node: the first node to see Invalidated follows the illegal operation.
                string capStatus = SuppressDrains && _accelerator.DefaultStream is global::ILGPU.Runtime.Cuda.CudaStream cs ? $"  [capture {cs.CaptureStatus}]" : "";
                try { System.IO.File.AppendAllText(CaptureTraceFile,
                    $"{nodeIdx} {node.OpType} {(node.OutputNames.Length > 0 ? node.OutputNames[0] : "")}{capStatus}\n"); } catch { }
            }
            if (VerboseLogging)
            {
                var shapeInfo = string.Join(", ", node.OutputShapes.Select(s => $"[{string.Join(",", s)}]"));
                Console.WriteLine($"[GraphExecutor] Node {nodeIdx}/{_graph.Nodes.Length}: {node.OpType} [{string.Join(",", node.InputNames)}] -> [{string.Join(",", node.OutputNames)}] shapes={shapeInfo}");
                Console.Out.Flush();
            }

            if (node.OpType == "Constant")
            {
                for (int i = 0; i < node.OutputNames.Length; i++)
                {
                    var outName = node.OutputNames[i];
                    if (tensors.ContainsKey(outName)) continue;
                    var shape = node.OutputShapes.Length > i ? node.OutputShapes[i] : new[] { 1 };
                    tensors[outName] = _pool.Rent(shape, outName);
                }
                continue;
            }

            // Runtime CPU shape interpreter: resolve this shape op's value on the CPU from the REAL tensor shapes
            // now flowing through, and publish it into runtimeConstants so downstream shape params read it without
            // a GPU->CPU readback. The node STILL runs on the GPU below (so any tensor consumer is unaffected) -
            // we only eliminate the round-trip of its value. Correct because it mirrors the GPU op on real inputs.
            if (shapeInterp && TryComputeShapeOnCpu(node, tensors, halfTensors, runtimeConstants, out var cpuShapeVal))
            {
                runtimeConstants[node.OutputNames[0]] = cpuShapeVal;
                shapeInterpVals[node.OutputNames[0]] = cpuShapeVal;
                LastRunShapeInterpResolved++;
                // A CPU-interpreted shape value never dispatches, so the tensor dump below cannot see it -
                // yet these values decide every dynamic shape in the graph. Report them under the same filter,
                // or a wrong one is invisible twice over.
                if (_dumpMatch != null
                    && (node.OutputNames[0].Contains(_dumpMatch, StringComparison.OrdinalIgnoreCase)
                        || node.OpType.Contains(_dumpMatch, StringComparison.OrdinalIgnoreCase)))
                    DumpLine($"[interp] {nodeIdx,4} {node.OpType,-16} {node.OutputNames[0],-46} "
                        + $"= [{string.Join(",", cpuShapeVal.Take(8).Select(v => v.ToString("G6")))}]"
                        + $"{(cpuShapeVal.Length > 8 ? $" (+{cpuShapeVal.Length - 8})" : "")}"
                        + $" <- [{string.Join(", ", node.InputNames)}]");
                if (LogEmptyShapeInterp && cpuShapeVal.Length == 0)
                {
                    var _sb = new System.Text.StringBuilder();
                    _sb.Append($"[EMPTY-SHAPEINTERP] node {nodeIdx} {node.OpType} -> {node.OutputNames[0]} = EMPTY; in:");
                    foreach (var _inn in node.InputNames)
                    {
                        if (string.IsNullOrEmpty(_inn)) { _sb.Append(" <null>"); continue; }
                        float[]? _iv = runtimeConstants.TryGetValue(_inn!, out var _rv) ? _rv
                                     : (_constantValues != null && _constantValues.TryGetValue(_inn!, out var _cvv) ? _cvv : null);
                        string _ts = tensors.TryGetValue(_inn!, out var _tt) ? $"[{string.Join(",", _tt.Shape)}]" : "-";
                        string _vs = _iv == null ? "null" : _iv.Length == 0 ? "EMPTY" : $"[{string.Join(",", _iv.Take(8))}]";
                        _sb.Append($" {_inn}={_vs}(t={_ts})");
                    }
                    Console.WriteLine(_sb.ToString());
                    // Browser: PMT captures console.error → browser_console.log. JS is null on desktop.
                    SpawnDev.SpawnJS.SpawnJSRuntime.Instance?.LogError(_sb.ToString());
                }
                // DISPATCH-ELIDE: a CPU-resolved shape op (value now in runtimeConstants) need not dispatch to the
                // GPU — that removes its per-node orchestration (dispatch/sync/alloc), the ~1200ms CUDA residual. A
                // GPU consumer of an elided output materializes it on-demand at input-gather below AS RANK-1 [len],
                // which is EXACT only when the true output is a rank-<=1 SHAPE VECTOR. So elide ONLY a genuine
                // shape vector: (a) not a rank-changing op (Unsqueeze/Squeeze/Reshape/Expand/ConstantOfShape), AND
                // (b) a SMALL value (<=64 — a real shape/dim list is tiny; its LENGTH is the described tensor's
                // RANK, <=8), AND (c) compile rank <=1. This rejects the interpreter OVER-REACHING on a feature
                // tensor it merely happened to be able to compute on the CPU — DAv3's /backbone/Add_2 is the
                // 2738-elem [1,1,1369,2] RoPE position grid; eliding it and materializing rank-1 collapsed its
                // rank-matched Concat_19 (axis=2) consumer to [3] -> buffer overflow. Non-elided ops still gained
                // the readback-skip (value already in runtimeConstants); only their GPU dispatch is retained.
                // Provably safe: a non-elided op falls back to the proven elide-off path (dispatch + real tensor).
                bool elideSafe = !IsRankChangingShapeOp(node.OpType)
                    // Zero-length values canNOT be elided: the on-demand materializer requires len>0
                    // (a pool tensor can't be empty), so a GPU consumer of an elided EMPTY value throws
                    // "Tensor not found". Empty results are legitimate (DAv3 blocks.N/attn Slice → Cast:
                    // an empty dim-list slice) - they just must DISPATCH via the proven path, which
                    // produces the real empty GPU tensor. This was THE WebGPU elide gap (2026-07-03;
                    // diagnostic: elidedThisRun=True inRuntimeConstants=True constLen=0).
                    && cpuShapeVal.Length > 0
                    && cpuShapeVal.Length <= 64
                    // == 1, not <= 1: the on-demand materializer above rebuilds an elided value AS RANK-1
                    // [len], so a RANK-0 output would come back rank-1 and silently undo its own rank. Nothing
                    // produced a rank-0 compiled shape until Gather started honouring a scalar index (see
                    // CompiledGraph.ScalarTensorNames), so this excludes exactly those and nothing else - they
                    // keep their GPU dispatch and therefore their real shape.
                    && node.OutputShapes.Length > 0 && node.OutputShapes[0].Length == 1
                    // Never elide a value derived from input DATA. Eliding removes the dispatch, and under
                    // capture the recorded plan then has no way to recompute it - the buffer keeps whatever
                    // the capture pass left in it, forever. See _inputTaintedOutputs.
                    && !IsInputTainted(node.OutputNames[0])
                    && !ElideBlockedOutputs().Contains(node.OutputNames[0]);   // path-c: no GPU-tensor consumer
                if (ShapeInterpElideDispatch && elideSafe)
                {
                    if (CaptureTraceFile != null) { try { System.IO.File.AppendAllText(CaptureTraceFile, "   -> ELIDED\n"); } catch { } }
                    elidedOutputs.Add(node.OutputNames[0]);
                    ReleaseConsumedInputs(node);
                    ReleaseDeadOutputs(node);
                    nodeIdx++;
                    _opLog.Add((nodeIdx, node.OpType, "cpu-elided"));
                    continue;
                }
            }

            // Kernel-shape histogram for Seven's SGEMM tile-config design: record the actual operand shapes of each
            // FLOP-carrying node. Input tensors are already in `tensors` (producers ran in topo order).
            if (CaptureKernelShapes != null && (node.OpType is "MatMul" or "Conv" or "ConvTranspose" or "Einsum"
                    or "FusedLinear" or "FusedAttention" or "Gemm" or "BatchedMatMul"))
            {
                var inShapes = string.Join(";", node.InputNames.Where(n => !string.IsNullOrEmpty(n))
                    .Select(n => tensors.TryGetValue(n, out var t) ? "[" + string.Join(",", t.Shape) + "]" : "?"));
                CaptureKernelShapes.Add($"{node.OpType} in={inShapes}");
            }

            // Work-based submit (WebGPU): end the command buffer BEFORE a node that would take the queued work past the budget, so no
            // single command buffer can outrun a slow GPU's driver watchdog. Same capture rule as the drains: skipped while a CUDA-style
            // capture suppresses drains, kept for a WebGPU forward capture (KeepDrainsDuringCapture).
            bool byWork = EffectiveSubmitWorkBudget > 0 && _accelerator.AcceleratorType == AcceleratorType.WebGPU && !(SuppressDrains && !KeepDrainsDuringCapture);
            if (byWork)
            {
                var shapes = new int[]?[node.InputNames.Length];
                for (int i = 0; i < shapes.Length; i++)
                {
                    var n = node.InputNames[i];
                    if (string.IsNullOrEmpty(n)) continue;
                    if (tensors.TryGetValue(n, out var t)) shapes[i] = t.Shape;
                    else if (halfTensors.TryGetValue(n, out var h)) shapes[i] = h.Shape;
                }
                SubmitByWork(node.OpType, shapes, ref workSinceSubmit);
            }

            // ── F16 precision-aware pass-through (approach i) ──
            // Before the fp32 gather, if this op can run read-low-p / write-low-p with no fp32 temp, do so. On
            // success the node is fully handled here (output stored low-p, inputs released, drain advanced) and
            // we skip the fp32 path. On a miss (null) we fall through to the convert-around-node fp32 path.
            if (ActivationDtype == ActivationPrecision.F16 && node.Operator is IPrecisionAwareOperator pao)
            {
                var halfOut = TryPrecisionAwarePassThrough(node, pao);
                if (halfOut != null)
                {
                    halfTensors[node.OutputNames[0]] = halfOut;
                    ReleaseConsumedInputs(node);
                    ReleaseDeadOutputs(node);
                    nodeIdx++;
                    _opLog.Add((nodeIdx, node.OpType, "f16"));
                    await DrainPointAsync();
                    if (BreakAtNode.HasValue && nodeIdx >= BreakAtNode.Value) break;
                    continue;
                }
            }

            if (opProf != null) PhaseMark(1);
            var nodeInputs = new Tensor[node.InputNames.Length];
            for (int i = 0; i < node.InputNames.Length; i++)
            {
                var name = node.InputNames[i];
                if (string.IsNullOrEmpty(name)) continue;
                // Mixed-precision: an input stored low-p → convert to an fp32 temp for the (fp32) operator.
                // The temp is deferred-released after the op (ordered, browser-safe) via pendingReleases.
                if (halfTensors.TryGetValue(name, out var htIn))
                {
                    EnsureConvert();
                    var tmp = _pool.Rent(htIn.Shape, $"__f32in_{nodeIdx}_{i}");
                    _convert!.HalfToFloat(htIn.Data, tmp.Data.SubView(0, htIn.ElementCount), htIn.ElementCount);
                    nodeInputs[i] = tmp;
                    pendingReleases.Add(tmp);
                    pendingReleaseBytes += (long)htIn.ElementCount * sizeof(float);
                    continue;
                }
                if (!tensors.TryGetValue(name, out var tensor))
                {
                    // A dispatch-elided shape op's output consumed here as a GPU tensor: materialize it on-demand
                    // from the CPU value the interpreter computed (the producing node was never dispatched). Rare —
                    // most elided outputs are consumed only as CPU shape params. Refcount for `name` is tracked
                    // normally, so this pooled tensor is released after its last consumer.
                    if (shapeInterp && runtimeConstants.TryGetValue(name, out var cval) && cval.Length > 0)
                    {
                        Tensor mt;
                        if (UseCaptureParamSlots)
                        {
                            // CUDA-graph capture: a pool Rent here can cuMemAlloc (illegal mid-capture — the pool's
                            // on-demand materialization buckets aren't primed like the per-node output buckets). Use a
                            // stable arena buffer holding this constant shape value instead. It is NOT registered in the
                            // pool's _namedBuffers, so ReleaseConsumedInputs' _pool.Return(mt) is a safe no-op. The H2D
                            // is skipped under SuppressDrains (the warm pass already wrote this slot; value is constant).
                            var matView = Kernels.CaptureParamArena.Shared(_accelerator).RentStableSlotFloat(cval);
                            mt = new Tensor(matView, new[] { cval.Length }, name);
                        }
                        else if (foldRecord && _foldFrontier!.Contains(name))
                        {
                            // A folded value materialized for a GPU consumer: keep it (executor-owned, never pooled),
                            // so a warm forward finds it bound instead of re-uploading it every time.
                            var fbuf = _accelerator.Allocate1D<float>(cval.Length);
                            _foldPendingBuffers!.Add(fbuf);
                            fbuf.View.SubView(0, cval.Length).CopyFromCPU(cval);
                            mt = new Tensor(fbuf.View, new[] { cval.Length }, name);
                            foldTensorsRec![name] = mt;
                            refCounts[name] = int.MaxValue;
                        }
                        else
                        {
                            mt = _pool.Rent(new[] { cval.Length }, name);
                            mt.Data.SubView(0, cval.Length).CopyFromCPU(cval);
                        }
                        tensors[name] = mt;
                        tensor = mt;
                    }
                    else
                    {
                        // Elide-gap diagnostic: name every invariant so the failure mode reads off the message.
                        var producer = _graph.Nodes.FirstOrDefault(n => n.OutputNames.Contains(name));
                        throw new InvalidOperationException(
                            $"Tensor '{name}' not found (needed by {node.OpType}). Diagnostic: " +
                            $"producerOp={producer?.OpType ?? "NONE"} elidedThisRun={elidedOutputs.Contains(name)} " +
                            $"inRuntimeConstants={runtimeConstants.ContainsKey(name)} " +
                            $"constLen={(runtimeConstants.TryGetValue(name, out var dv) ? dv.Length : -1)} " +
                            $"shapeInterp={shapeInterp} inHalf={halfTensors.ContainsKey(name)} " +
                            $"elideBlocked={ElideBlockedOutputs().Contains(name)}");
                    }
                }
                // Pool-ownership diagnostic (ML_TRACE_POOL=1): is this input's buffer already back in the free
                // bucket? A Returned buffer still READS fine - it just holds whatever Rented that bucket next -
                // so a use-after-return leaves no trace at the Return site and shows up only as values that
                // change between otherwise identical executions. Naming the consuming NODE is what localises it.
                if (Tensors.BufferPool.TracePoolOwnership && tensor != null && !string.IsNullOrEmpty(name)
                    && _pool.IsReturnedToPool(tensor))
                    _pool.NoteUseAfterReturn($"node {nodeIdx} {node.OpType} input {i}", name);

                nodeInputs[i] = tensor;
            }


            // Use COMPILED shapes by default (same as sync Run path).
            // Full runtime re-inference caused cascading shape mismatches in attention blocks;
            // dynamic input shapes are instead handled by InferenceSession recompiling the graph
            // for the actual shape, so this executor always runs a graph compiled for THESE dims.
            if (opProf != null) PhaseMark(2);
            int[][] runtimeOutputShapes = node.OutputShapes;

            // 🔴 RE-INFER WHEN THIS RUN'S INPUT SHAPES ARE NOT THE ONES THE COMPILER PREDICTED FROM.
            // node.OutputShapes is op.InferOutputShapes() evaluated ONCE at compile time. The per-op
            // special cases below patch the operators known to move at runtime (Slice, Reshape, Expand,
            // Pad, Conv, Resize, Squeeze, Range); every OTHER operator keeps the compile-time prediction,
            // and a shape-preserving op fed a bigger tensor than the compiler saw then declares an output
            // SMALLER than its own input - which nothing downstream can detect, because the buffer is
            // allocated to the declared size and the surplus is simply never written.
            // See CompiledNode.CompileTimeInputShapes for the ZipVoice measurement that found this.
            // This is a NO-OP whenever the shapes match compile time (same function, same inputs), so
            // static-shape models are bit-identical; it only fires on genuinely dynamic shapes.
            // ⚠️ ONE INPUT ONLY, AND ONLY WHEN THE OPERATOR ALREADY PROVED IT PRESERVES SHAPE.
            // The first attempt at this re-inferred EVERY node through InferOutputShapes with runtime
            // shapes, on the theory that it could not be worse than the compile-time answer. MEASURED:
            // that broke 8 PMT tests - MobileNetV2, SqueezeNet, GPT-2, the Whisper encoder/decoder and
            // TurboQuant KV-cache captures - with `DivideByZeroException` inside ElementWiseKernels.Scale
            // under AddOperator, i.e. a zero-element output. For an operator whose output depends on more
            // than its first input (broadcast Add, MatMul, Conv), re-inferring from shapes alone is NOT
            // safely better than the prediction.
            //
            // So the rule claims only what it can prove. If, at COMPILE time, this operator returned
            // exactly its single input's shape, it is shape-preserving by its own account - and a
            // shape-preserving op's output is its input's shape at runtime too, whatever that is. That is
            // the entire DynamicQuantizeLinear case (one input; output[0] == input[0]; outputs 1 and 2 are
            // the scalar scale/zero-point and stay as predicted), and it cannot touch a multi-input op.
            if (node.CompileTimeInputShapes is { } ctIn && nodeInputs.Length > 0)
            {
                bool basisChanged = false, allKnown = true;
                // a zero is believed when an input really is empty this run: then it is the data, not a placeholder
                bool anyEmpty = Array.Exists(nodeInputs, t => t != null && t.ElementCount == 0);
                var runIn = new int[nodeInputs.Length][];
                for (int k = 0; k < nodeInputs.Length; k++)
                {
                    // 🔴 AN ABSENT OPTIONAL INPUT IS NOT AN UNKNOWN ONE. This abandoned runtime
                    // re-inference entirely the moment ANY input was null - and ONNX is full of
                    // legitimately omitted optional inputs, so the operators most likely to need
                    // re-inference were the least likely to get it.
                    // MEASURED on Kokoro: LSTM declares `sequence_lens` and the model omits it, so a
                    // bidirectional LSTM fed [35,1,640] kept its compile-time Y shape of [1,2,1,256] - the
                    // sequence collapsed from 35 to 1, and every shape downstream inherited it. The failure
                    // surfaced 500 nodes later, in the vocoder, as an unrelated-looking broadcast error.
                    // ⚠️ Empty is exactly what GraphCompiler passes for an omitted input
                    // (Array.Empty<int>()), so the compile-time and runtime bases stay directly comparable
                    // and an absent input can never read as "changed".
                    var t = nodeInputs[k];
                    var rs = t?.Shape ?? Array.Empty<int>();
                    runIn[k] = rs;
                    if (k >= ctIn.Length || ctIn[k] == null || !ctIn[k].AsSpan().SequenceEqual(rs))
                        basisChanged = true;
                }
                if (allKnown && basisChanged)
                {
                    try
                    {
                        var reInferred = node.Operator.InferOutputShapes(runIn, node.Attributes);
                        // ⚠️ EVERY DIMENSION MUST BE > 0, NOT >= 0. A zero anywhere makes a zero-ELEMENT
                        // output, whose operator is then skipped entirely and whose consumers read a buffer
                        // nobody wrote - the same class of defect this re-inference exists to remove.
                        // MEASURED 2026-09-04: accepting `d >= 0` here broke 8 PMT tests (MobileNetV2,
                        // SqueezeNet, GPT-2, Whisper encoder/decoder, TurboQuant KV-cache captures) with
                        // DivideByZeroException inside ElementWiseKernels.Scale under AddOperator - a
                        // broadcast whose re-inferred output had collapsed to zero elements. An operator
                        // that cannot infer a usable shape from shapes alone keeps the compile-time
                        // prediction, which is exactly what it had before.
                        if (reInferred != null && reInferred.Length >= node.OutputNames.Length
                            && reInferred.Take(node.OutputNames.Length).All(s => s != null && s.Length > 0
                                                                                && s.All(d => d > 0 || d == 0 && anyEmpty)))
                            runtimeOutputShapes = reInferred;
                    }
                    catch { /* an operator that cannot infer from shapes alone keeps the prediction */ }
                }
            }

            // Runtime Slice (same as sync Run). Prefer compiler-resolved attrs over runtimeConstants (Seven's
            // root cause: on WebGPU async / under dispatch-elide the runtimeConstants values are not present at
            // cascade time, the override silently no-ops, and the compile-time OutputShapes garbage stands -
            // DAv3 blocks.4 rope Slice_4 got [1,6,1370,1] not [...,16] -> wrong RoPE -> 0.1616 vs 0.1365).
            if (node.OpType == "Slice" && node.InputNames.Length >= 3)
            {
                var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                // ⚠️ RUNTIME VALUES WIN, compiler-resolved attrs are the FALLBACK - and the four params are
                // taken as ONE GROUP so a runtime `starts` can never be paired with a compile-time `axes`.
                //
                // Seven's fix (preferring the attrs) was for values that are ABSENT at cascade time on WebGPU
                // async / under dispatch-elide, and the fallback below still covers exactly that. But when the
                // runtime values ARE present they are this run's truth, and the compile-time ones are only a
                // prediction - which is wrong whenever the sliced length is not knowable at compile time.
                //
                // MEASURED on ZipVoice's fm_decoder (2026-09-01): the relative-position table comes out of an
                // `If`. The compiler can only see the then_branch's [1999,48] constant, so it resolved this
                // Slice's window for a 1999-row table; at runtime the else_branch RECOMPUTES the table as
                // [2443,48] and the true window is [0,2443). The stale attrs clamped that to 222 rows (and to
                // an EMPTY [0,48] one node later), the zero-element output skipped the operator entirely, and
                // everything downstream read a buffer nobody wrote - NaN under ML_POISON_RENT, plausible
                // garbage without it. A branch is a runtime fact; a Slice downstream of one cannot be resolved
                // at compile time.
                float[]? rtStarts = node.InputNames.Length > 1 ? runtimeConstants.GetValueOrDefault(node.InputNames[1]) : null;
                float[]? rtEnds = node.InputNames.Length > 2 ? runtimeConstants.GetValueOrDefault(node.InputNames[2]) : null;
                // ⚠️ The runtime group is only usable if EVERY param the node actually declares has a runtime
                // value. starts+ends alone is not enough: if the node declares an `axes` input whose value is
                // not available this run, falling back to the positional default would slice a DIFFERENT
                // dimension than the model asked for - silently, and with a plausible shape. Absent inputs are
                // fine (ONNX defines defaults for them); a DECLARED-but-unavailable one is not.
                bool rtDeclaredAvailable(int idx) =>
                    node.InputNames.Length <= idx || string.IsNullOrEmpty(node.InputNames[idx])
                    || runtimeConstants.ContainsKey(node.InputNames[idx]);
                bool useRuntime = rtStarts != null && rtEnds != null
                    && rtDeclaredAvailable(3) && rtDeclaredAvailable(4);
                if (!useRuntime)
                {
                    // See SliceAttrFallbackCount: this is the silent wrong-answer path, so it gets counted
                    // and NAMED. The missing param identifies the producer whose readback did not happen,
                    // which is the actual thing to fix - the fallback itself is only where it surfaces.
                    System.Threading.Interlocked.Increment(ref SliceAttrFallbackCount);
                    LastSliceAttrFallbackInfo =
                        $"{node.OpType} -> {(node.OutputNames.Length > 0 ? node.OutputNames[0] : "?")} "
                        + $"in[{string.Join(",", inShape)}] missing:"
                        + (rtStarts == null ? $" starts({(node.InputNames.Length > 1 ? node.InputNames[1] : "-")})" : "")
                        + (rtEnds == null ? $" ends({(node.InputNames.Length > 2 ? node.InputNames[2] : "-")})" : "")
                        + (!rtDeclaredAvailable(3) ? $" axes({(node.InputNames.Length > 3 ? node.InputNames[3] : "-")})" : "")
                        + (!rtDeclaredAvailable(4) ? $" steps({(node.InputNames.Length > 4 ? node.InputNames[4] : "-")})" : "");
                }
                float[]? starts = useRuntime ? rtStarts : ResolvedShapeAttr(node, "_resolved_starts");
                float[]? ends = useRuntime ? rtEnds : ResolvedShapeAttr(node, "_resolved_ends");
                float[]? axes = useRuntime
                    ? (node.InputNames.Length > 3 && !string.IsNullOrEmpty(node.InputNames[3]) ? runtimeConstants.GetValueOrDefault(node.InputNames[3]) : null)
                    : ResolvedShapeAttr(node, "_resolved_axes");
                float[]? steps = useRuntime
                    ? (node.InputNames.Length > 4 && !string.IsNullOrEmpty(node.InputNames[4]) ? runtimeConstants.GetValueOrDefault(node.InputNames[4]) : null)
                    : ResolvedShapeAttr(node, "_resolved_steps");
                if (starts != null && ends != null)
                {
                    var resolved = inShape.ToArray();
                    for (int si = 0; si < starts.Length; si++)
                    {
                        int ax = axes != null && si < axes.Length ? (int)axes[si] : si;
                        if (ax < 0) ax += resolved.Length;
                        if (ax >= 0 && ax < resolved.Length)
                        {
                            // Long arithmetic: the "to the beginning" sentinel is INT64_MIN, and adding the
                            // dimension to it in int would wrap into a positive number.
                            long sStart = SatFloatToInt(starts[si]);
                            long sEnd = SatFloatToInt(ends[si]);
                            long sStep = steps != null && si < steps.Length ? SatFloatToInt(steps[si]) : 1;
                            if (sStep == 0) sStep = 1;
                            long axDim = resolved[ax];
                            if (sStart < 0) sStart += axDim;
                            if (sEnd < 0) sEnd += axDim;

                            long sliceLen;
                            if (axDim <= 0)
                            {
                                sliceLen = 0;
                            }
                            else if (sStep > 0)
                            {
                                sStart = Math.Clamp(sStart, 0, axDim);
                                sEnd = Math.Clamp(sEnd, 0, axDim);
                                sliceLen = sEnd > sStart ? (sEnd - sStart + sStep - 1) / sStep : 0;
                            }
                            else
                            {
                                // A negative step walks backwards and may legitimately end one BEFORE index 0,
                                // which is what the INT64_MIN sentinel means. The forward clamp (end floored at
                                // 0, step taken as its magnitude) turns "reverse this axis" into an empty slice.
                                sStart = Math.Clamp(sStart, 0, axDim - 1);
                                sEnd = Math.Clamp(sEnd, -1, axDim - 1);
                                sliceLen = sStart > sEnd ? (sStart - sEnd - 1) / (-sStep) + 1 : 0;
                            }
                            // Empty slices ARE valid (e<=s → 0): DAv3's extrinsics builds an EMPTY [.,.,0,4] row
                            // (Slice [3:3] on a size-3 axis, ORT value_info [?,?,0,4]) that a later Concat treats
                            // as a no-op. Rejecting the 0-dim here collapsed the whole shape to the compile-time
                            // rank-2 [1,4] → the extrinsics Concat then crashed on a rank/inner mismatch.
                            resolved[ax] = (int)Math.Max(0, sliceLen);
                        }
                    }
                    if (resolved.All(d => d >= 0))
                        runtimeOutputShapes = new[] { resolved };
                }
            }

            // Runtime Reshape (same as sync Run)
            if (node.OpType == "Reshape" && node.InputNames.Length >= 2
                && runtimeConstants.TryGetValue(node.InputNames[1], out var reshapeTargetAsync)
                && reshapeTargetAsync.Length > 0)
            {
                int inputElems = nodeInputs[0]?.ElementCount ?? runtimeOutputShapes[0].Aggregate(1, (a, b) => a * b);
                var resolved = Operators.ReshapeOperator.Target(ToIntArray(reshapeTargetAsync), nodeInputs[0]?.Shape ?? Array.Empty<int>(), inputElems,
                    node.Attributes.TryGetValue("allowzero", out var literalZero) && Convert.ToInt32(literalZero) != 0);
                bool valid = resolved.All(d => d >= 0) &&
                    resolved.Aggregate(1L, (a, b) => a * b) == inputElems;
                if (valid)
                    runtimeOutputShapes = new[] { resolved };
                else if (nodeInputs[0] != null)
                {
                    // Reshape target doesn't match input elements — use input shape as
                    // safe fallback. Prevents both undersized (crash) and oversized
                    // (garbage data from uninitialized memory) buffer allocation.
                    long compiledElems = runtimeOutputShapes[0].Aggregate(1L, (a, b) => a * Math.Max(b, 1));
                    if (compiledElems != inputElems)
                        runtimeOutputShapes = new[] { nodeInputs[0].Shape };
                }
            }

            if (node.OpType == "Expand" && node.InputNames.Length >= 2
                && runtimeConstants.TryGetValue(node.InputNames[1], out var expandTarget))
            {
                var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                int outRank = Math.Max(inShape.Length, expandTarget.Length);
                var resolved = new int[outRank];
                for (int j = 0; j < outRank; j++)
                {
                    int inDim = j < outRank - inShape.Length ? 1 : inShape[j - (outRank - inShape.Length)];
                    int tgtDim = j < outRank - expandTarget.Length ? 1 : (int)expandTarget[j - (outRank - expandTarget.Length)];
                    resolved[j] = inDim == 1 ? tgtDim : tgtDim == 1 ? inDim : Math.Max(inDim, tgtDim);   // broadcast: a 1 takes the other size, 0 included
                }
                runtimeOutputShapes = new[] { resolved };
            }
            if (node.OpType is "Resize" or "Upsample" && nodeInputs[0] != null
                && Operators.ResizePlan.Of(node.OpType, nodeInputs[0]!.Shape, node.Attributes, node.InputNames.Length,
                    slot => slot < node.InputNames.Length && !string.IsNullOrEmpty(node.InputNames[slot]) && runtimeConstants.TryGetValue(node.InputNames[slot], out var given) ? given : null) is { } resize)
                runtimeOutputShapes = new[] { resize.Shape };
            // Runtime Conv output sizing: an upstream dynamic op (e.g. a Resize whose size tensor is only
            // known at runtime) can grow a conv's input beyond its COMPILED shape, leaving the compiled output
            // shape stale and its rented buffer too small for what the kernel actually writes. DAv3-v3's depth
            // head hits this: the final /head Resize resolves 8x16 -> 224x16 at runtime, so /head/output_conv2's
            // output (compiled [.,32,8,16]) is 28x too small for the [.,32,224,16] the kernel produces. Recompute
            // the output spatial dims from the RUNTIME input using the SAME formula ForwardPadded uses, and
            // override ONLY when the result differs from the compiled shape — so every conv whose compiled shape
            // was already correct (compiled input == runtime input) is left untouched (zero regression risk).
            if (node.OpType == "Conv"
                && nodeInputs.Length >= 2 && nodeInputs[0] != null && nodeInputs[1] != null
                && nodeInputs[0]!.Shape.Length == 4 && nodeInputs[1]!.Shape.Length == 4
                && runtimeOutputShapes.Length > 0 && runtimeOutputShapes[0].Length == 4)
            {
                var xShapeC = nodeInputs[0]!.Shape;
                var wShapeC = nodeInputs[1]!.Shape; var formatC = FormatOf(node.Attributes);
                var convCtx = new OnnxOpContext
                {
                    Inputs = nodeInputs,
                    Outputs = System.Array.Empty<Tensor>(),
                    Attributes = node.Attributes,
                    Pool = _pool,
                    Format = formatC,
                    InputNames = node.InputNames,
                };
                var (strideC, strideWC, padTopC, padLeftC, padBottomC, padRightC, dilationHC, dilationWC) =
                    SpawnDev.ILGPU.ML.Operators.ConvOperator.ResolveConv2DSpatialParams(convCtx, xShapeC, wShapeC, formatC);
                var (_, inCC, inHC, inWC) = LayoutHelper.GetDims(xShapeC, formatC);
                var (outCC, _, kHC, kWC) = LayoutHelper.GetWeightDims(wShapeC, formatC);

                // DEPTHWISE: w[0] is NOT the output channel count. A depthwise weight is [1,kH,kW,C] in NHWC
                // (and [C,1,kH,kW] with group==C in NCHW), so GetWeightDims reports outC=1 and the channel
                // axis below would be set to 1 - an inC-times-too-small buffer the depthwise kernel overruns.
                // ConvOperator.InferOutputShapes already resolves this; this override has to AGREE with it,
                // or it replaces a correct compiled shape with a wrong one.
                //
                // Not hypothetical: the recomputed channel count differs from the compiled one on every
                // depthwise conv, so this fired on all of them and corrupted each - EfficientNetLite0 and
                // BlazeFace failed on ALL SIX backends with "DepthwiseConv2D NHWC output buffer too small:
                // output.Length=12544 ... will write 401408". The "only override when it differs, so zero
                // regression risk" reasoning holds for standard convs and inverts here: for depthwise,
                // differing is the SYMPTOM, not the trigger.
                int groupC = convCtx.GetInt("group", 1);
                if (groupC == -1) groupC = inCC;                       // TFLite depthwise sentinel
                if (groupC > 1 && groupC == inCC && (outCC == 1 || outCC == groupC))
                    outCC = inCC;
                int effKHC = dilationHC * (kHC - 1) + 1;
                int effKWC = dilationWC * (kWC - 1) + 1;
                int outHC = (inHC + padTopC + padBottomC - effKHC) / strideC + 1;
                int outWC = (inWC + padLeftC + padRightC - effKWC) / strideWC + 1;
                if (outHC > 0 && outWC > 0)
                {
                    var resolvedC = (int[])xShapeC.Clone();   // rank 4; batch (axis 0) passes through
                    resolvedC[LayoutHelper.ChannelAxis(formatC)] = outCC;
                    resolvedC[LayoutHelper.HeightAxis(formatC)] = outHC;
                    resolvedC[LayoutHelper.WidthAxis(formatC)] = outWC;
                    if (!resolvedC.SequenceEqual(runtimeOutputShapes[0]))
                        runtimeOutputShapes = new[] { resolvedC };
                }
            }
            // Runtime Pad: opset >= 11 has pads as input[1] tensor, not as attribute.
            // PadOperator.InferOutputShapes can't read the tensor value at compile time
            // and returns inputs[0] unchanged — output buffer would be sized to INPUT,
            // but the kernel writes to OUTPUT (input + pads) → OOB. Resolve here.
            // 2026-05-04 Data: surfaced StyleMosaic Wasm hang via PerOpSync diag at
            // disp=176 'Kernel_PadImpl' with items=108M into 102.7M-float V0 buffer.
            if (node.OpType == "Pad")
            {
                // Try runtime constant first
                int[]? padsResolved = null;
                if (node.InputNames.Length >= 2
                    && runtimeConstants.TryGetValue(node.InputNames[1], out var padsTensorRC)
                    && padsTensorRC.Length > 0)
                {
                    padsResolved = ToIntArray(padsTensorRC);
                }
                // Fallback to attribute (opset < 11)
                else if (node.Attributes.TryGetValue("pads", out var padsAttrObj) && padsAttrObj is long[] padsAttr)
                {
                    padsResolved = ToIntArray(padsAttr);
                }

                if (padsResolved != null)
                {
                    var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                    int rank = inShape.Length;
                    if (padsResolved.Length == 2 * rank)
                    {
                        var resolved = new int[rank];
                        for (int j = 0; j < rank; j++)
                            resolved[j] = inShape[j] + padsResolved[j] + padsResolved[rank + j];
                        if (resolved.All(d => d > 0))
                            runtimeOutputShapes = new[] { resolved };
                    }
                }
                else if (node.InputNames.Length >= 2 && nodeInputs.Length > 1 && nodeInputs[1] != null)
                {
                    // DIAGNOSTIC: arriving here means session-init Pad pre-extraction missed this node.
                    System.Threading.Interlocked.Increment(ref PadReadbackFallbackFiredCount);
                    LastPadReadbackFallbackInfo = $"async output={(node.OutputNames.Length > 0 ? node.OutputNames[0] : "?")} pads={node.InputNames[1]}";
                    if (VerboseLogging) Console.WriteLine($"[GraphExecutor] PAD READBACK FALLBACK FIRED ({LastPadReadbackFallbackInfo}) - session-init pre-extraction missed this node");

                    // Pads tensor exists on GPU but wasn't pre-extracted as a runtime constant.
                    // Async readback (this is the async RunAsync path).
                    var padsTensor = nodeInputs[1]!;
                    if (padsTensor.ElementCount > 0 && padsTensor.ElementCount <= 32)
                    {
                        try
                        {
                            using var tmp = _accelerator.Allocate1D<float>(padsTensor.ElementCount);
                            _ew.Scale(padsTensor.Data.SubView(0, padsTensor.ElementCount), tmp.View, padsTensor.ElementCount, 1f);
                            await _accelerator.SynchronizeAsync();
                            var padsHost = await tmp.CopyToHostAsync<float>(0, padsTensor.ElementCount);
                            runtimeConstants[node.InputNames[1]] = padsHost;
                            var inShape = nodeInputs[0]?.Shape ?? runtimeOutputShapes[0];
                            int rank = inShape.Length;
                            if (padsHost.Length == 2 * rank)
                            {
                                var resolved = new int[rank];
                                for (int j = 0; j < rank; j++)
                                    resolved[j] = inShape[j] + (int)padsHost[j] + (int)padsHost[rank + j];
                                if (resolved.All(d => d > 0))
                                    runtimeOutputShapes = new[] { resolved };
                            }
                        }
                        catch { /* fall through to compiled shapes */ }
                    }
                }
            }

            // Runtime Unsqueeze: re-infer the output shape from the ACTUAL runtime input
            // shape (insert size-1 dims at axes). At compile time, an upstream dynamic op
            // (e.g. Range, whose placeholder shape is [1]) poisons Unsqueeze's compiled output
            // shape, so the buffer is mis-sized and element count collapses. Unsqueeze only
            // inserts size-1 dims, so re-inferring from the real input shape is always safe and
            // preserves element count. (Needed so the position-id range survives Range→Unsqueeze
            // →Reshape into the wpe Gather.)
            if (node.OpType == "Unsqueeze" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                long[]? axesArr = null;
                if (node.Attributes.TryGetValue("axes", out var axObj) && axObj is long[] al) axesArr = al;
                else if (node.InputNames.Length >= 2 && !string.IsNullOrEmpty(node.InputNames[1])
                    && runtimeConstants.TryGetValue(node.InputNames[1], out var axC) && axC.Length > 0)
                    axesArr = ToLongArray(axC);
                if (axesArr != null)
                {
                    var inShape = nodeInputs[0]!.Shape;
                    int outRank = inShape.Length + axesArr.Length;
                    var norm = new HashSet<int>();
                    foreach (var a in axesArr) { int x = (int)a; if (x < 0) x += outRank; norm.Add(x); }
                    var resolved = new int[outRank];
                    int ii = 0;
                    for (int j = 0; j < outRank; j++)
                        resolved[j] = norm.Contains(j) ? 1 : (ii < inShape.Length ? inShape[ii++] : 1);
                    if (resolved.All(d => d > 0)) runtimeOutputShapes = new[] { resolved };
                }
            }

            // Runtime Squeeze: output = input shape with the listed size-1 axes removed (or ALL size-1 dims if
            // no axes). Compile-time collapses it — DAv3's DEPTH head does Reshape(target = Shape(Squeeze(...))),
            // and a collapsed Squeeze shape made the reshape target's W dim read 0 → depth came out [50176,1,1,1]
            // instead of [1,1,224,224] (VALUES were correct, only the final shape was wrong).
            if (node.OpType == "Squeeze" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var sqIn = nodeInputs[0]!.Shape;
                int[]? sqAxes = null;
                if (node.Attributes.TryGetValue("axes", out var sqAxObj) && sqAxObj is long[] sqal)
                    sqAxes = ToIntArray(sqal);
                else if (node.InputNames.Length >= 2 && !string.IsNullOrEmpty(node.InputNames[1])
                    && runtimeConstants.TryGetValue(node.InputNames[1], out var sqAxV))
                    sqAxes = RoundToIntArray(sqAxV);
                var sqOut = new List<int>();
                if (sqAxes != null && sqAxes.Length > 0)
                {
                    var sqSet = sqAxes.Select(a => a < 0 ? a + sqIn.Length : a).ToHashSet();
                    for (int d = 0; d < sqIn.Length; d++) if (!sqSet.Contains(d)) sqOut.Add(sqIn[d]);
                }
                else
                    for (int d = 0; d < sqIn.Length; d++) if (sqIn[d] != 1) sqOut.Add(sqIn[d]);
                if (sqOut.Count == 0) sqOut.Add(1);
                if (sqOut.All(x => x > 0)) runtimeOutputShapes = new[] { sqOut.ToArray() };
            }

            // Runtime Range: output length = ceil((limit - start) / delta), knowable only
            // from the scalar input VALUES, not their shapes. RangeOperator.InferOutputShapes
            // returns the [1] placeholder, so without this the output buffer is sized to ONE
            // element and Range writes nothing (its ElementCount>=count guard fails) — collapsing
            // a position-id range like [0,1,2,3,4] to [0]. That silently broke every wpe /
            // position-embedding Gather (only position 0 correct, the rest stale garbage).
            if (node.OpType == "Range" && node.InputNames.Length >= 3)
            {
                var startV = runtimeConstants.GetValueOrDefault(node.InputNames[0]);
                var limitV = runtimeConstants.GetValueOrDefault(node.InputNames[1]);
                var deltaV = runtimeConstants.GetValueOrDefault(node.InputNames[2]);
                if (startV != null && startV.Length > 0 && limitV != null && limitV.Length > 0
                    && deltaV != null && deltaV.Length > 0 && deltaV[0] != 0f)
                {
                    int count = Math.Max(0, (int)MathF.Ceiling((limitV[0] - startV[0]) / deltaV[0]));
                    if (count >= 0) runtimeOutputShapes = new[] { new[] { count } };   // start / limit / delta are this run's values: an empty range is real
                }
            }

            // Runtime TopK: K (input[1]) known only now - see TopKRuntimeShapes.
            if (node.OpType == "TopK" && TopKRuntimeShapes(node, nodeInputs, runtimeConstants) is { } topKShapes)
                runtimeOutputShapes = topKShapes;

            // Runtime ConstantOfShape: output shape = input shape-tensor VALUES (e.g. [77,77]). Placeholder
            // at compile time → fill buffer collapses → CLIP causal mask broke. Same class as Range.
            if (node.OpType == "ConstantOfShape" && node.InputNames.Length >= 1 && !string.IsNullOrEmpty(node.InputNames[0])
                && runtimeConstants.TryGetValue(node.InputNames[0], out var cosDims) && cosDims.Length > 0)
            {
                var resolved = RoundToIntArray(cosDims);
                if (resolved.All(d => d >= 0)) runtimeOutputShapes = new[] { resolved };      // this run's values: a zero is meant
            }

            // Runtime ScatterND / ScatterElements: output shape = the DATA input's shape. ONNX defines a
            // scatter as "a copy of data with some positions overwritten", so the output is data-shaped by
            // construction and never depends on the indices.
            //
            // ⚠️ The compile-time inference already returns inputs[0] - and that is exactly the trap. When
            // data comes from an op whose shape is only knowable at RUNTIME, inputs[0] is a PLACEHOLDER at
            // compile time, so the scatter faithfully copies a [1] shape forward and every consumer inherits
            // it. ConstantOfShape and Range are resolved just above for the same reason; a scatter sitting
            // downstream of one silently was not.
            //
            // MEASURED, ZipVoice fm_decoder encoder_pos (the branch that BUILDS the positional table, taken
            // by any utterance long enough to miss the precomputed [1999,48] one): data was a correct
            // [3191,48] ConstantOfShape at runtime, but ScatterND's output tensor was allocated [1]. Both
            // `Range` bounds downstream read Shape(scatter)[0] and [1], so both collapsed to 1, one Slice
            // came back EMPTY, and the Add consuming it dispatched a broadcast against a zero-length buffer -
            // an illegal memory access reported at whatever node happened to synchronize NEXT (an innocent
            // Add, 1-2 nodes later), which is what made this look like a fault in elementwise code.
            if (node.OpType is "ScatterND" or "ScatterElements" or "Scatter"
                && nodeInputs.Length > 0 && nodeInputs[0] != null)
                runtimeOutputShapes = new[] { (int[])nodeInputs[0]!.Shape.Clone() };

            // Runtime Expand: output = broadcast(input shape, target-shape VALUES) (input[1] is runtime).
            if (node.OpType == "Expand" && node.InputNames.Length >= 2 && nodeInputs.Length > 0 && nodeInputs[0] != null
                && !string.IsNullOrEmpty(node.InputNames[1])
                && runtimeConstants.TryGetValue(node.InputNames[1], out var expDims) && expDims.Length > 0)
            {
                var tgt = RoundToIntArray(expDims);
                var inS = nodeInputs[0]!.Shape; int rank = Math.Max(tgt.Length, inS.Length);
                var resolved = new int[rank];
                for (int dd = 0; dd < rank; dd++)
                {
                    int tv = dd - (rank - tgt.Length) >= 0 ? tgt[dd - (rank - tgt.Length)] : 1;
                    int iv = dd - (rank - inS.Length) >= 0 ? inS[dd - (rank - inS.Length)] : 1;
                    // Broadcast, not max: a size-1 dimension takes the OTHER side's size, including ZERO.
                    // Expanding to a target dim of 0 must produce an EMPTY tensor, and max() produces a
                    // one-element one instead - which then rides through a Concat as a phantom frame.
                    resolved[dd] = iv == 1 ? tv : tv == 1 ? iv : Math.Max(tv, iv);
                }
                // >= 0, not > 0: an empty result is a legitimate shape here, and rejecting it would fall
                // back to the compiled shape and reintroduce the phantom element.
                if (resolved.All(d => d >= 0)) runtimeOutputShapes = new[] { resolved };

                if (_dumpMatch is { } expandMatch && node.OutputNames.Length > 0
                    && node.OutputNames[0].Contains(expandMatch, StringComparison.OrdinalIgnoreCase))
                    DumpLine($"[dump] Expand resolve {node.OutputNames[0]} target=[{string.Join(",", tgt)}] "
                           + $"input=[{string.Join(",", inS)}] -> [{string.Join(",", resolved)}]");
            }

            // Runtime Shape: output = the [start, end) window of the input's rank (compile-time buffer can be too small).
            if (node.OpType == "Shape" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var (shS, shE) = Operators.ShapeOperator.Window(nodeInputs[0]!.Shape.Length, node.Attributes);
                runtimeOutputShapes = new[] { new[] { shE - shS } };
            }

            // Runtime Concat: output shape = input0's shape with the concat axis replaced by the SUM of
            // all inputs' axis dims. Build-time inference leaves the axis dim unresolved when an upstream
            // produces a dynamic dim — DAv3's 2D-RoPE position grid (/backbone/Concat_12: [grid,1]+[grid,1]
            // axis=1 -> [grid,2]) collapses the output buffer to [1], and the fused Concat kernel then
            // overflows it (the "Concat fused launch extent exceeds output buffer" abort). Resolve from the
            // ACTUAL runtime input shapes (all resolved by now). Only the clean same-rank case — a rank
            // mismatch falls back to ConcatOperator's flat-concat path, so leave those on compiled shapes.
            if (node.OpType == "Concat" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var cBase = nodeInputs[0]!.Shape;
                int cAxis = 0;
                if (node.Attributes.TryGetValue("axis", out var cAxObj)) cAxis = Convert.ToInt32(cAxObj);
                if (cAxis < 0) cAxis += cBase.Length;
                bool cOk = cAxis >= 0 && cAxis < cBase.Length;
                if (cOk)
                    foreach (var t in nodeInputs)
                        if (t == null || t.Shape.Length != cBase.Length || cAxis >= t.Shape.Length) { cOk = false; break; }
                if (cOk)
                {
                    int cSum = 0;
                    foreach (var t in nodeInputs) cSum += t!.Shape[cAxis];
                    var cResolved = (int[])cBase.Clone();
                    cResolved[cAxis] = cSum;
                    if (cResolved.All(d => d > 0)) runtimeOutputShapes = new[] { cResolved };
                }
            }

            // Runtime Gather: output shape = data.shape[:axis] + indices.shape + data.shape[axis+1:], computed
            // from the ACTUAL runtime input shapes. Compile-time inference bakes an upstream multi-view dynamic
            // dim into the output — DAv3's 2D-RoPE `Gather(Reshape_26=[1,257,2], axis=2, scalar)` was baked
            // [3,257] (the channel-3 leak) instead of [1,257]; that 3x-bloats the RoPE cos/sin and corrupts
            // attention from block 4 (~5%/block → ~11% depth error). Mirrors GatherOperator.InferOutputShapes.
            if (node.OpType == "Gather" && nodeInputs.Length >= 2 && nodeInputs[0] != null && nodeInputs[1] != null)
            {
                var gData = nodeInputs[0]!.Shape;
                var gIdx = nodeInputs[1]!.Shape;
                int gAxis = 0;
                if (node.Attributes.TryGetValue("axis", out var gAxObj)) gAxis = Convert.ToInt32(gAxObj);
                if (gAxis < 0) gAxis += gData.Length;
                if (gAxis >= 0 && gAxis < gData.Length)
                {
                    // A [1] index on multi-dim data collapses to a scalar (drops the axis) — matches the operator.
                    // ⚠️ A TRUE ONNX rank-0 index drops the axis on ANY rank, including rank-1 data, where the
                    // result is rank-0. Storage cannot express that (every scalar is a 1-element [1] buffer), so
                    // the declared rank is carried alongside - see CompiledGraph.ScalarTensorNames. Without it a
                    // Gather over a Shape vector reported rank 1, and the Unsqueeze after it produced [1,1].
                    bool gIdxScalar = _graph.ScalarTensorNames != null
                        && node.InputNames.Length > 1 && !string.IsNullOrEmpty(node.InputNames[1])
                        && _graph.ScalarTensorNames.Contains(node.InputNames[1]);
                    var gEff = (gIdxScalar || (gData.Length > 1 && gIdx.Length == 1 && gIdx[0] == 1))
                        ? Array.Empty<int>() : gIdx;
                    var gOut = new List<int>();
                    for (int i = 0; i < gAxis; i++) gOut.Add(gData[i]);
                    gOut.AddRange(gEff);
                    for (int i = gAxis + 1; i < gData.Length; i++) gOut.Add(gData[i]);
                    // Count == 0 is a legitimate RANK-0 result and must not fall back to the compiled shape;
                    // it is accepted only when the index really is a declared scalar, so an unresolved dim
                    // still falls through to the proven path.
                    if (gOut.All(d => d > 0) && (gOut.Count > 0 || gIdxScalar))
                        runtimeOutputShapes = new[] { gOut.ToArray() };
                }
            }

            // Runtime Einsum: resolve output shape from the equation + ACTUAL runtime input dims. Compile-time
            // collapses a dynamic outer-product/contraction to [1] — DAv3's 2D-RoPE freqs
            // Einsum("i,j->ij", pos[17], invfreq[16]) should be [17,16]=272 but was baked [1], which collapses
            // the whole cos/sin chain and ZEROES the rotation (RoPE'd q loses magnitude → flat attention).
            if (node.OpType == "Einsum" && nodeInputs.Length > 0 && node.Attributes.TryGetValue("equation", out var equation) && Array.TrueForAll(nodeInputs, t => t != null))
            {
                var einsum = EinsumEquation.Of(equation.ToString()!, nodeInputs.Select(t => t.Shape).ToArray()).Shape;
                if (einsum.Length > 0 && einsum.All(x => x > 0)) runtimeOutputShapes = new[] { einsum };
            }

            // Runtime Transpose: output shape = input shape permuted by perm, from the ACTUAL runtime input.
            // Compile-time collapses dynamic dims — DAv3's RoPE position transpose input [16,16,48]=12288 got
            // output [48,1,2]=96, and the transpose kernel (launch extent = product(input)=12288) then WRITES
            // 12288 floats into the 96-float output buffer → a massive OOB write that corrupts a live buffer a
            // few blocks later (illegal memory access surfacing at block 9). Permute the runtime input shape.
            if (node.OpType == "Transpose" && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var tIn = nodeInputs[0]!.Shape;
                int[] tPerm;
                if (node.Attributes.TryGetValue("perm", out var tPermObj) && tPermObj is long[] tpl)
                    tPerm = ToIntArray(tpl);
                else { tPerm = new int[tIn.Length]; for (int i = 0; i < tIn.Length; i++) tPerm[i] = tIn.Length - 1 - i; }
                if (tPerm.Length == tIn.Length && tPerm.All(pp => pp >= 0 && pp < tIn.Length))
                {
                    var tOut = new int[tIn.Length];
                    for (int i = 0; i < tIn.Length; i++) tOut[i] = tIn[tPerm[i]];
                    if (tOut.All(d => d > 0)) runtimeOutputShapes = new[] { tOut };
                }
            }

            // Runtime MatMul: batched matmul output = broadcast(a.batchDims, b.batchDims) + [M, N].
            // Compile-time inference can size the batch from the wrong operand — DAv3's multi-view attention
            // (a=[3,6,6,64] @ b=[1,6,64,6] should broadcast batch to [3,6] → [3,6,6,6]=648, but compile-time
            // used b's [1,6] → [1,6,6,6]=216 and the kernel overflows). Resolve from the ACTUAL runtime ranks.
            if (node.OpType == "MatMul" && nodeInputs.Length >= 2 && nodeInputs[0] != null && nodeInputs[1] != null)
            {
                var mA = nodeInputs[0]!.Shape;
                var mB = nodeInputs[1]!.Shape;
                // One rule for compile time and run time (MatMulOperator.OutputShape): batch broadcast AND the rank-1
                // operand rules ([S,K] x [K] -> [S]); this block once required rank >= 2 and kept a wrong compiled shape.
                if (mA.Length >= 1 && mB.Length >= 1)
                {
                    var mOut = Operators.MatMulOperator.OutputShape(mA, mB);
                    if (mOut.All(d => d > 0)) runtimeOutputShapes = new[] { mOut };
                }
            }

            // Runtime shape-preserving ops: a single-output op whose output has input[0]'s exact shape
            // (softmax + unary activations). When an upstream dynamic dim (DAv3's multi-view batch) leaves
            // the compiled output buffer sized for the wrong batch, resolve from the actual runtime input.
            if (nodeInputs.Length > 0 && nodeInputs[0] != null && (
                node.OpType is "Softmax" or "LogSoftmax" or "Relu" or "Gelu" or "Sigmoid" or "Tanh"
                or "Erf" or "Exp" or "Sqrt" or "Neg" or "Reciprocal" or "Softplus" or "Elu" or "LeakyRelu"
                or "Abs" or "Sin" or "Cos" or "Clip" or "Mish"
                // ⚠️ This list is an ALLOWLIST of unary shape-preserving ops, and anything missing from it
                // silently keeps its COMPILE-TIME output shape. MEASURED 2026-09-01 on ZipVoice's fm_decoder:
                // `Abs` and `Sign` read the SAME [2443,1] input; Abs was on the list and resolved correctly,
                // Sign was not and kept a compile-time [1] - collapsing the whole relative-position lane to a
                // single scalar (`Mul_1 = [-6.9282]`), which then fed the position table. Nothing errored: a
                // rank-1 one-element tensor is legal everywhere downstream.
                // The graph that exposed it also uses Atan and Log, which had exactly the same gap.
                // Membership must follow the OP's semantics (output shape == input[0]'s), never which models
                // happened to be tested, so every supported unary shape-preserving op is listed here.
                or "Sign" or "Round" or "Log" or "Tan" or "Asin" or "Acos" or "Atan"
                or "Sinh" or "Cosh" or "Asinh" or "Acosh" or "Atanh"
                or "Softsign" or "HardSigmoid" or "HardSwish" or "Selu" or "Celu"
                or "ThresholdedRelu" or "Shrink" or "Not" or "IsNaN" or "IsInf"
                or "BitwiseNot" or "Identity" or "PRelu" or "Swish" or "Log1p" or "Expm1" or "Binarizer" or "Hardmax"))
                runtimeOutputShapes = new[] { (int[])nodeInputs[0]!.Shape.Clone() };

            // Runtime Reduce (ReduceMax/Min/Mean/Sum/...): output = input shape with the reduced axes removed
            // (keepdims=0) or set to 1 (keepdims=1). opset-18 passes axes as input[1]; when axes are absent
            // the ONNX default is REDUCE ALL (unless noop_with_empty_axes=1) — NOT last-dim. Compile-time
            // inference can't read the runtime axes input, so resolve here. DAv3 RoPE: ReduceMax over a
            // 3-D dynamic tensor must collapse to a scalar; the attr-only default left [3,257].
            if ((node.OpType is "ReduceMax" or "ReduceMin" or "ReduceMean" or "ReduceSum" or "ReduceProd"
                 or "ReduceL1" or "ReduceL2" or "ReduceSumSquare" or "ReduceLogSum" or "ReduceLogSumExp")
                && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                var rIn = nodeInputs[0]!.Shape; int rRank = rIn.Length;
                int[] rAx;
                float[]? rAxV = node.InputNames.Length > 1 && !string.IsNullOrEmpty(node.InputNames[1])
                    ? runtimeConstants.GetValueOrDefault(node.InputNames[1]) : null;
                if (rAxV != null && rAxV.Length > 0)
                    rAx = RoundToAxes(rAxV, rRank);
                else if (node.Attributes.TryGetValue("axes", out var rAxObj) && rAxObj is long[] rAl && rAl.Length > 0)
                    rAx = ToAxes(rAl, rRank);
                else
                {
                    bool rNoop = node.Attributes.TryGetValue("noop_with_empty_axes", out var rNop) && Convert.ToInt32(rNop) != 0;
                    rAx = rNoop ? Array.Empty<int>() : Enumerable.Range(0, rRank).ToArray(); // ONNX default: reduce ALL
                }
                bool rKeep = !node.Attributes.TryGetValue("keepdims", out var rKd) || Convert.ToInt32(rKd) != 0;
                var rOut = new List<int>();
                for (int i = 0; i < rRank; i++)
                {
                    if (Array.IndexOf(rAx, i) >= 0) { if (rKeep) rOut.Add(1); }
                    else rOut.Add(rIn[i]);
                }
                runtimeOutputShapes = new[] { rOut.Count > 0 ? rOut.ToArray() : new[] { 1 } }; // empty => scalar (1 elem)
            }

            // Runtime broadcast re-inference for elementwise/select ops poisoned by an upstream
            // value-dependent placeholder — re-infer the output from the ACTUAL runtime input shapes.
            if ((node.OpType == "Where" || node.OpType == "Cast" || node.OpType == "Add" || node.OpType == "Sub"
                 || node.OpType == "Mul" || node.OpType == "Div" || node.OpType == "Equal" || node.OpType == "Less"
                 || node.OpType == "Greater" || node.OpType == "And" || node.OpType == "Or" || node.OpType == "Not"
                 || node.OpType == "Min" || node.OpType == "Max" || node.OpType == "Pow") && nodeInputs.Length > 0)
            {
                int wr = 0;
                foreach (var t in nodeInputs) if (t != null) wr = Math.Max(wr, t.Shape.Length);
                if (wr > 0)
                {
                    var resolved = new int[wr];
                    for (int dd = 0; dd < wr; dd++)
                    {
                        // NumPy broadcast: a 1 takes the other side's size, INCLUDING 0 (Max(1, 0) turned SAM 2's empty box tensor into one box)
                        int mx = 1; bool zero = false;
                        foreach (var t in nodeInputs) if (t != null) { int id = dd - (wr - t.Shape.Length); if (id >= 0) { int s = t.Shape[id]; if (s == 0) zero = true; else mx = Math.Max(mx, s); } }
                        resolved[dd] = zero ? 0 : mx;
                    }
                    // a zero is believed only when an input really is empty this run (data, not an upstream placeholder)
                    bool anyEmpty = Array.Exists(nodeInputs, t => t != null && t.ElementCount == 0);
                    if (resolved.All(d => d > 0) || (anyEmpty && resolved.All(d => d >= 0))) runtimeOutputShapes = new[] { resolved };
                }
            }

            // Fixed-shape decode: reuse the Shape op's output BUFFER across steps instead of
            // re-uploading the (constant) input dims via CopyFromCPU every step. See
            // _shapeBufferCache and feedback-shape-outputs-consumed-as-gpu-tensor-not-just-value.
            // We reuse the BUFFER (not just publish the value) because a downstream consumer reads
            // the Shape output as a GPU tensor — skipping the upload outright corrupts output.
            bool shapeCacheHit = false;
            Tensor? cachedShapeBuf = null;
            if (CacheShapeReadbacks && node.OpType == "Shape" && node.OutputNames.Length == 1
                && nodeInputs.Length > 0 && nodeInputs[0] != null)
            {
                _shapeBufferCache ??= new Dictionary<string, (Tensor Buf, int[] Dims)>();
                var sName = node.OutputNames[0];
                var curDims = nodeInputs[0]!.Shape;
                if (_shapeBufferCache.TryGetValue(sName, out var entry)
                    && entry.Dims.Length == curDims.Length
                    && entry.Dims.AsSpan().SequenceEqual(curDims))
                {
                    // Cache hit: reuse the retained buffer; skip this step's CopyFromCPU upload.
                    shapeCacheHit = true;
                    cachedShapeBuf = entry.Buf;
                    tensors[sName] = entry.Buf;
                    refCounts[sName] = int.MaxValue; // retained across runs; never returned to the pool
                    // Publish the dims to downstream VALUE consumers (Reshape/Slice/Concat targets),
                    // exactly as the post-execute readback-capture would, but with no GPU round-trip.
                    // The [start, end) window, as ShapeOperator wrote into the cached buffer - not the whole shape.
                    var (shS, shE) = Operators.ShapeOperator.Window(curDims.Length, node.Attributes);
                    var dimVals = new float[shE - shS];
                    for (int d = 0; d < dimVals.Length; d++) dimVals[d] = curDims[shS + d];
                    runtimeConstants[sName] = dimVals;
                    if (readbackThisRun != null && !IsInputTainted(sName)) readbackThisRun[sName] = dimVals;
                }
            }

            // ── Zero-copy metadata-only ops (Reshape / Squeeze / Unsqueeze / Flatten) ──
            // These just reinterpret the same data at a new shape, but their Execute COPIES into a freshly-rented
            // buffer (the 256 MiB VAE GroupNorm reshape was a pure duplicate). When the data input is a
            // single-consumer pooled fp32 intermediate (the common case), HAND OFF its buffer to the output as a
            // view (Tensor over the same Data, new shape) + transfer the pool ownership — no Rent, no copy.
            // Single-consumer = provably safe (no aliasing): this op is the buffer's last reader. Falls through to
            // the copy path for shared / graph-IO / fp16 / shape-cached inputs (and tiny / shape-value ones).
            // A Transpose that only moves size-1 axes is a reshape too (Operators.TransposeOperator.IsOrderPreserving).
            bool viewTranspose = node.OpType == "Transpose" && nodeInputs.Length >= 1 && nodeInputs[0] != null
                && node.Attributes.TryGetValue("perm", out var vpObj) && vpObj is long[] vp
                && Operators.TransposeOperator.IsOrderPreserving(nodeInputs[0]!.Shape, Array.ConvertAll(vp, x => (int)x));
            // So is a Slice that takes everything, forwards: the last token's row in a step of one token.
            bool wholeSlice = node.OpType == "Slice" && node.InputNames.Length == 1 && nodeInputs.Length >= 1 && nodeInputs[0] != null && Operators.SliceOperator.TakesAll(nodeInputs[0]!.Shape, node.Attributes)
                && (runtimeOutputShapes.Length > 0 ? runtimeOutputShapes[0] : node.OutputShapes[0]).AsSpan().SequenceEqual(nodeInputs[0]!.Shape);
            if ((node.OpType is "Reshape" or "Squeeze" or "Unsqueeze" or "Flatten" || viewTranspose || wholeSlice) && !shapeCacheHit
                && node.OutputNames.Length == 1 && nodeInputs.Length >= 1 && nodeInputs[0] != null)
            {
                var src = nodeInputs[0];
                var srcName = node.InputNames[0];
                var outName = node.OutputNames[0];
                if (!string.IsNullOrEmpty(srcName) && !string.IsNullOrEmpty(outName) && !src.IsHalf
                    && src.ElementCount > 0                                      // ⚠️ NO SIZE FLOOR - see below.
                                                                                // Was 4096, then 256 for the GGUF decode
                                                                                // q/k/v + head-merge reshapes. Both of
                                                                                // those floors priced this as a COPY-SIZE
                                                                                // decision; on WebGPU it is a DISPATCH
                                                                                // decision, and a dispatch costs the same
                                                                                // whether it moves four floats or four
                                                                                // million. MEASURED 2026-09-03, whisper-
                                                                                // tiny decode with PerOpSync: Unsqueeze
                                                                                // cost 3.43 ms/node over 205 nodes (702 ms,
                                                                                // 23.4% of all node time) - the SAME
                                                                                // per-node price as FusedLinear's 4.09 ms,
                                                                                // which is what a flat profile across ops
                                                                                // that do no arithmetic means. At seq=1
                                                                                // every decode tensor is small, so the
                                                                                // floor excluded precisely the cases where
                                                                                // dispatching a copy is most absurd.
                                                                                // Safety is unchanged: it rests on the
                                                                                // single-consumer refcount, the
                                                                                // runtimeConstants exclusion and the
                                                                                // graph-output exclusion below, none of
                                                                                // which involve size.
                    && !runtimeConstants.ContainsKey(outName)                    // not a value a downstream reads on CPU
                    && tensors.TryGetValue(srcName, out var srcT) && ReferenceEquals(srcT, src)
                    && refCounts.TryGetValue(srcName, out var srcRc) && srcRc == 1
                    && !_graph.OutputNames.Contains(srcName))
                {
                    var rshape = (runtimeOutputShapes.Length > 0 ? runtimeOutputShapes[0] : node.OutputShapes[0]).ToArray();
                    for (int d = 0; d < rshape.Length; d++) if (rshape[d] <= 0) rshape[d] = 1;
                    if (TensorHelpers.ElementCount(rshape) == src.ElementCount && _pool.Rename(srcName, outName, src))
                    {
                        if (capturePinned.Contains(srcName)) capturePinned.Add(outName);   // same buffer, same replayability
                        tensors[outName] = new Tensor(src.Data, rshape, outName);
                        tensors.Remove(srcName);
                        refCounts[srcName] = 0;   // buffer handed off to outName; never re-release srcName
                        // Release this Reshape's OTHER inputs (e.g. the shape tensor) — the data input was handed off.
                        for (int ii = 1; ii < node.InputNames.Length; ii++)
                        {
                            var inN = node.InputNames[ii];
                            if (string.IsNullOrEmpty(inN)) continue;
                            if (refCounts.TryGetValue(inN, out var rc) && rc < int.MaxValue)
                            {
                                refCounts[inN] = rc - 1;
                                if (rc - 1 <= 0 && tensors.TryGetValue(inN, out var rt))
                                { pendingReleases.Add(rt); pendingReleaseBytes += (long)rt.ElementCount * sizeof(float); }
                            }
                        }
                        nodeIdx++;
                        _opLog.Add((nodeIdx, node.OpType, "view"));
                        await DrainPointAsync();
                        if (BreakAtNode.HasValue && nodeIdx >= BreakAtNode.Value) break;
                        continue;
                    }
                }
            }

            // ── In-place InstanceNormalization ──
            // InstanceNorm's pass-2 reads in[idx] then writes out[idx]; with a single read_write buffer (the
            // in-place kernel) it can write back over its input. When that input is a single-consumer pooled fp32
            // intermediate (refCount==1 → the norm is its last reader; a residual/shortcut share would make it >1
            // and fall through to the two-buffer copy), normalize IN PLACE and hand the buffer to the output —
            // dropping the separate output feature map (256 MiB in the SD VAE at 512²). fp32 scale/bias only.
            if (node.OpType == "InstanceNormalization" && !shapeCacheHit
                && node.OutputNames.Length == 1 && nodeInputs.Length >= 3
                && nodeInputs[0] != null && nodeInputs[1] != null && nodeInputs[2] != null)
            {
                var src = nodeInputs[0]; var srcName = node.InputNames[0]; var outName = node.OutputNames[0];
                if (!string.IsNullOrEmpty(srcName) && !string.IsNullOrEmpty(outName)
                    && !src.IsHalf && !nodeInputs[1].IsHalf && !nodeInputs[2].IsHalf && src.ElementCount >= 4096
                    && tensors.TryGetValue(srcName, out var st) && ReferenceEquals(st, src)
                    && refCounts.TryGetValue(srcName, out var rc) && rc == 1
                    && !_graph.OutputNames.Contains(srcName) && _pool.Rename(srcName, outName, src))
                {
                    var shape = src.Shape;
                    var (nN, nC, _, _) = shape.Length >= 4 ? LayoutHelper.GetDims(shape, FormatOf(node.Attributes))
                        : (shape[0], shape.Length > 1 ? shape[1] : 1, 1, 1);
                    int sp = src.ElementCount / (nN * nC);
                    _normalization.InstanceNormInPlace(src.Data, nodeInputs[1].Data, nodeInputs[2].Data, nN, nC, sp);
                    tensors[outName] = new Tensor(src.Data, shape, outName);
                    tensors.Remove(srcName);
                    refCounts[srcName] = 0;
                    // Release the scale/bias inputs (the data input was handed off in place).
                    for (int ii = 1; ii < node.InputNames.Length; ii++)
                    {
                        var inN = node.InputNames[ii];
                        if (string.IsNullOrEmpty(inN)) continue;
                        if (refCounts.TryGetValue(inN, out var brc) && brc < int.MaxValue)
                        {
                            refCounts[inN] = brc - 1;
                            if (brc - 1 <= 0 && tensors.TryGetValue(inN, out var rt))
                            { pendingReleases.Add(rt); pendingReleaseBytes += (long)rt.ElementCount * sizeof(float); }
                        }
                    }
                    nodeIdx++;
                    _opLog.Add((nodeIdx, "InstanceNormalization", "inplace"));
                    await DrainPointAsync();
                    if (BreakAtNode.HasValue && nodeIdx >= BreakAtNode.Value) break;
                    continue;
                }
            }

            if (opProf != null) PhaseMark(3);
            var nodeOutputs = new Tensor[node.OutputShapes.Length]; running = nodeOutputs;
            for (int i = 0; i < node.OutputShapes.Length; i++)
            {
                // Copy before touching it. These arrays are the COMPILED shapes; the clamp below used to
                // write straight through them, so one node's repair became a permanent edit to the graph.
                var source = i < runtimeOutputShapes.Length ? runtimeOutputShapes[i] : node.OutputShapes[i];
                var shape = node.Operator is Operators.IGivesLists ? new[] { 1 } : (int[])source.Clone();

                // A zero dimension from COMPILE-TIME inference is still treated as an inference error and
                // rounded up, as it always was. But a shape RESOLVED at runtime from actual values is
                // believed, zeros included: an empty tensor is legal in ONNX and is how a graph expresses
                // "no padding needed here". Rounding that up to one element made ZipVoice's decoder carry a
                // phantom frame into the next Concat, and the mismatch only appeared three nodes later.
                bool resolvedAtRuntime = !ReferenceEquals(runtimeOutputShapes, node.OutputShapes);
                // ⚠️ A compile-time zero is ALSO believed when one of this node's inputs is actually EMPTY this run: the emptiness then comes from
                // the data, not from a bad prediction (SAM 2's decoder with no box: input_boxes [1,0,4] -> Add -> [1,0,4]; rounded up, it became
                // one [1,1,4] box of garbage and a divide-by-zero on CUDA / OpenCL, 2026-12-01).
                bool emptyInput = Array.Exists(nodeInputs, t => t != null && t.ElementCount == 0);
                for (int d = 0; d < shape.Length; d++)
                    if (shape[d] < 0 || (shape[d] == 0 && !resolvedAtRuntime && !emptyInput)) shape[d] = 1;
                var name = UnboundOutputName(node, i) ?? node.OutputNames[i];
                // Shape-cache hit: bind the retained buffer instead of renting a fresh one.
                nodeOutputs[i] = shapeCacheHit && i == 0 ? cachedShapeBuf! : _pool.Rent(shape, name);
            }

            // ── GGUF incremental-decode KV-cache intercept (gated on DecodeKVCache; normal forward
            //    untouched when it's null) ──
            // The static graph rope's/attends at kv_offset=0 (full-recompute). In decode mode the step's
            // tokens live at absolute positions [DecodePastLen, DecodePastLen+seqQ). So:
            //  - RoPE nodes: override kv_offset = DecodePastLen, so Q/K rotate at their true position
            //    (position = kv_offset + row/rows_per_position). Uniform across all RoPE nodes in a step.
            //  - FusedAttention nodes (tagged "layer"): write this step's K/V (the post-transpose
            //    head-major [kvHeads,seqQ,hd] inputs) into the per-layer cache at DecodePastLen, then
            //    feed the kernel the FULL history [kvHeads, DecodePastLen+seqQ, hd] with kv_offset =
            //    DecodePastLen. Prefill (seq=N, pastLen=0) is numerically identical to the normal forward
            //    AND populates the cache; decode (seq=1) attends the new query against all cached tokens.
            Dictionary<string, object>? decodeAttrs = null;
            if (DecodeKVCache == null && node.OpType == "FusedAttention" && node.Attributes?.ContainsKey("kv_foreign") == true) throw new InvalidOperationException("a draft model runs over the K/V store of the model it drafts for");
            if (DecodeKVCache != null && node.Attributes != null)
            {
                if (node.OpType is "RoPE" or "RoPEPair" or "NormTurnPair")
                {
                    decodeAttrs = new Dictionary<string, object>(node.Attributes) { ["kv_offset"] = (long)DecodePastLen, ["context"] = (long)DecodeKVCache.MaxSeqLen };
                }
                else if (node.OpType is "GatedDeltaNet" or "Mamba2" or "PLEConv" or "PLEEmbed" or "BlockSelect" or "PictureRows" or "CausalTaps" or "RowClip")
                {
                    // Recurrent mixers and the PLE hash keep per-step state addressed by the cursor (RecurrentStateCache,
                    // PleEmbedSource): tell them the absolute position of this run's first token.
                    decodeAttrs = new Dictionary<string, object>(node.Attributes) { ["past_len"] = (long)DecodePastLen };
                }
                else if (node.OpType == "FusedAttention"
                    && node.Attributes.TryGetValue("layer", out var _dLayerEl)
                    && nodeInputs.Length >= 3 && nodeInputs[1] != null && nodeInputs[2] != null)
                {
                    int dLayer = Convert.ToInt32(_dLayerEl);
                    int dHd = DecodeKVCache.HeadDim(dLayer), dKvH = DecodeKVCache.KvHeads(dLayer);
                    // a draft model ("kv_foreign") has no rows of its own in the store: it reads those of the tokens before this one
                    int dSeqQ = node.Attributes.ContainsKey("kv_foreign") ? 0 : nodeInputs[1]!.ElementCount / (dKvH * dHd);
                    int dTotal = DecodePastLen + dSeqQ;
                    // Write this step's K/V into the per-layer store (CopyFromAsync orders the copy against the
                    // producing kernel on the Wasm worker pool — a sync CopyFrom of a node OUTPUT silently races
                    // there; the await completes it before the attention kernel below reads the store).
                    // A block that shares another block's K/V (Gemma 4 E2B / E4B: "layer" names the source) finds them in the store.
                    if (!node.Attributes.ContainsKey("kv_shared"))
                        await DecodeKVCache.WriteAsync(dLayer, nodeInputs[1]!.Data, nodeInputs[2]!.Data, DecodePastLen, dSeqQ).ConfigureAwait(false);
                    // Feed FusedAttention the [kvHeads, maxSeq, hd] store DIRECTLY in its native type (bf16/f32),
                    // read maxSeq-strided — NO per-token repack + bf16→f32-widen of the whole history (that was
                    // O(history) memory-bandwidth per token). kv_seq_len = the LIVE length (the store is padded).
                    // EXCEPTION: WebGL's sub-word (bf16) kernel read of the large strided store mis-addresses
                    // (an ILGPU WebGL backend limitation — f32-strided + all other backends are byte-exact;
                    // surfaced to Geordi). WebGL+bf16 falls back to the repack (correct, just the old O(history)).
                    bool stridedOk = _accelerator.AcceleratorType != AcceleratorType.WebGL || WebGLReadsStoreInPlace
                                     || DecodeKVCache.Precision == KVCachePrecision.F32;
                    if (stridedOk)
                    {
                        nodeInputs[1] = DecodeKVCache.StoreK(dLayer, node.InputNames[1]);
                        nodeInputs[2] = DecodeKVCache.StoreV(dLayer, node.InputNames[2]);
                        decodeAttrs = new Dictionary<string, object>(node.Attributes)
                        {
                            ["kv_offset"] = (long)DecodePastLen,
                            ["kv_seq_len"] = (long)dTotal,
                        };
                    }
                    else
                    {
                        // SEQ-MAJOR packed tensors [1, dTotal, dKvH, dHd] (step 3): the pack is contiguous seq-major;
                        // the contiguous Forward path reads it with seq_major_kv (carried in node.Attributes below).
                        nodeInputs[1] = new Tensor(await DecodeKVCache.PackedKAsync(dLayer, dTotal).ConfigureAwait(false), new[] { 1, dTotal, dKvH, dHd }, node.InputNames[1]);
                        nodeInputs[2] = new Tensor(await DecodeKVCache.PackedVAsync(dLayer, dTotal).ConfigureAwait(false), new[] { 1, dTotal, dKvH, dHd }, node.InputNames[2]);
                        decodeAttrs = new Dictionary<string, object>(node.Attributes) { ["kv_offset"] = (long)DecodePastLen };
                    }
                }
            }

            if (opProf != null) PhaseMark(4);
            var ctx = new OnnxOpContext
            {
                Inputs = nodeInputs,
                Outputs = nodeOutputs,
                Attributes = decodeAttrs ?? node.Attributes,
                Pool = _pool,
                Format = FormatOf(node.Attributes),
                InputNames = node.InputNames,
                OutputNames = node.OutputNames,
                ConstantValues = runtimeConstants,
                IsInitializer = _isInitializer,
                IsInputTainted = IsInputTainted,
                QuantizedWeights = _quantizedWeights,
                Registry = _registry,
                OpType = node.OpType,
                IntegerTensorNames = _integerTensorNames,
                // The live tensor map, so control-flow bodies can resolve outer-scope references. Passed by
                // reference - no copy - and read only by If/Loop/Scan.
                ScopeTensors = tensors,
                TensorTypes = _tensorTypes,
                HostValues = hostValues,
            };
            if (TraceShapesPrefix != null && node.OutputNames.Length > 0 && node.OutputNames[0].Contains(TraceShapesPrefix, StringComparison.Ordinal))
                Console.WriteLine($"[shape-trace] {nodeIdx} {node.OpType} {node.OutputNames[0]}: in "
                    + string.Join(" ", nodeInputs.Select((t, k) => $"{(k < node.InputNames.Length ? node.InputNames[k] : "?")}[{string.Join(",", t?.Shape ?? Array.Empty<int>())}]"
                        + (k < node.InputNames.Length && runtimeConstants.TryGetValue(node.InputNames[k], out var tsv) && tsv.Length <= 8 ? "=" + string.Join(",", tsv) : "")))
                    + $" -> [{string.Join(",", nodeOutputs.Length > 0 && nodeOutputs[0] != null ? nodeOutputs[0]!.Shape : Array.Empty<int>())}]");
            // ── LFM2 short-conv decode intercept (conv analogue of the FusedAttention KV intercept above) ──
            // When the conv-state cache is active, run ShortConv THROUGH it so a decode step (pastLen>0) sees
            // the previous L-1 tokens' history instead of zero-padding. Prefill (pastLen==0) runs the plain
            // zero-pad conv AND snapshots the tail as the initial state. Skips the operator's normal Execute.
            bool convStateHandled = false;
            if (ConvStateCache != null && node.OpType == "ShortConv" && !shapeCacheHit
                && node.Attributes != null && node.Attributes.TryGetValue("layer", out var _scLayerEl)
                && nodeInputs.Length >= 2 && nodeInputs[0] != null && nodeInputs[1] != null
                && nodeOutputs.Length >= 1 && nodeOutputs[0] != null)
            {
                var scBcxShape = nodeInputs[0]!.Shape;
                int scSeq = scBcxShape.Length >= 2 ? scBcxShape[^2] : 1;
                int scH = scBcxShape[^1] / 3;
                int scL = scH > 0 ? (int)(nodeInputs[1]!.ElementCount / scH) : 0;
                if (scH > 0 && scL > 0)
                {
                    ConvStateCache.Forward(Convert.ToInt32(_scLayerEl),
                        nodeInputs[0]!.Data, nodeInputs[1]!.Data, nodeOutputs[0]!.Data,
                        scSeq, scH, scL, DecodePastLen);
                    convStateHandled = true;
                }
            }

            // CapturedNodeTimingsMs (opt-in): wall-clock time per Execute + optional sync.
            // Captures via Stopwatch around node.Operator.Execute (and the PerOpSync sync
            // when enabled). Pairs with CapturedOutputs key for cross-lookup.
            var sw = CapturedNodeTimingsMs != null ? System.Diagnostics.Stopwatch.StartNew() : null;
            var slow = SuppressDrains ? null : SlowSteps.Now; long launchedAt = slow != null ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            try
            {
                // Async dispatch: operators that need a runtime GPU->CPU readback (Loop/If/Scan
                // condition, Einsum dynamic inputs) override ExecuteAsync to await the
                // browser-safe readback; all others fall through to the synchronous Execute via
                // the default interface method. This is the browser-parity path.
                // shapeCacheHit: buffer already holds the correct dims from a prior step — skip.
                // convStateHandled: ShortConv already ran through the conv-state cache above — skip.
                if (CaptureTraceFile != null && !shapeCacheHit) { try { System.IO.File.AppendAllText(CaptureTraceFile, "   -> DISPATCH\n"); } catch { } }
                if (opProf != null) PhaseMark(7);
                if (!shapeCacheHit && !convStateHandled && (!AllOutputsEmpty(nodeOutputs) || RunDecidesSize.Contains(node.OpType)) && !DiagSkipOperatorExecute)
                {
                    if (DiagBindingLog != null) LogBindings(nodeIdx, node, nodeInputs, nodeOutputs);
                    await node.Operator.ExecuteAsync(ctx);
                    if (_browserSubmits && !byWork && HeavyOps.Contains(node.OpType)) _accelerator.Flush();   // see HeavyOps
                    if (CaptureTraceFile != null && SuppressDrains && _accelerator.DefaultStream is global::ILGPU.Runtime.Cuda.CudaStream cs2)
                        try { System.IO.File.AppendAllText(CaptureTraceFile, $"   -> executed [capture {cs2.CaptureStatus}]\n"); } catch { }
                }
                if (opProf != null) PhaseMark(4);
                if (CardMarks.List != null) CardMarks.Here(_accelerator, $"{nodeIdx:D3}_{node.OpType}_{node.OutputNames.FirstOrDefault()}");
                // PerOpSync: opt-in diagnostic flag (off by default). Forces a flush + wait
                // after every Execute so async-backend kernel traps (Wasm worker errors,
                // WebGPU command-encoder errors) surface AT the failing node instead of
                // being lumped into the next periodic 64-node sync. Significant perf cost;
                // only useful for kernel-bisection debugging.
                if (slow != null && node.OpType is not ("If" or "Loop" or "Scan" or "SequenceMap"))        // the steps in their bodies count by themselves
                {
                    double launching = System.Diagnostics.Stopwatch.GetElapsedTime(launchedAt).TotalMilliseconds; await _accelerator.SynchronizeAsync();
                    slow.Add(System.Diagnostics.Stopwatch.GetElapsedTime(launchedAt).TotalMilliseconds - launching, launching, $"{node.OpType} {node.OutputNames.FirstOrDefault()} {string.Join(" ", nodeInputs.Where(t => t != null).Select(t => $"[{string.Join(",", t!.Shape)}]"))} -> {string.Join(" ", nodeOutputs.Where(t => t != null).Select(t => $"[{string.Join(",", t.Shape)}]"))}");
                }
                if (PerOpSync) await _accelerator.SynchronizeAsync();
                // 🔴 THE SHAPES THAT ACTUALLY EXIST, printed AFTER the node ran. The line above this loop
                // prints node.OutputShapes, which is a COMPILE-TIME PREDICTION - and when a graph goes
                // wrong on a dynamic length the prediction is exactly the thing that is lying. Tracing a
                // Kokoro failure, every compile-time line read [1,128,121] while the tensors were
                // [1,128,4201] and [1,128,5]; the trace agreed with itself all the way down and pointed
                // nowhere. Runtime shapes name the node where the two diverged.
                if (VerboseLogging)
                {
                    // Inputs as well as outputs: a shape that is wrong here was either produced wrong by
                    // the node above or predicted wrong for this one, and only the pair distinguishes them.
                    var ins = string.Join(", ", nodeInputs.Select(t =>
                        t == null ? "null" : $"[{string.Join(",", t.Shape)}]"));
                    var actual = string.Join(", ", nodeOutputs.Select(t =>
                        t == null ? "null" : $"[{string.Join(",", t.Shape)}]"));
                    Console.WriteLine($"[GraphExecutor]   runtime {nodeIdx} {node.OpType} ({ins}) -> {actual}");
                    Console.Out.Flush();
                }
                if (sw != null && CapturedNodeTimingsMs != null && node.OutputNames.Length > 0)
                {
                    sw.Stop();
                    // Match CapturedOutputs key format (nodeIdx is pre-increment here, same
                    // as where CapturedOutputs is written downstream).
                    CapturedNodeTimingsMs[$"{nodeIdx:D3}_{node.OpType}_{node.OutputNames[0]}"] = sw.Elapsed.TotalMilliseconds;
                    if (CapturedNodeEnds != null) CapturedNodeEnds[$"{nodeIdx:D3}_{node.OpType}_{node.OutputNames[0]}"] = System.Diagnostics.Stopwatch.GetTimestamp();
                }
            }
            catch (Exception ex)
            {
                var inputInfo = string.Join(", ", nodeInputs.Where(t => t != null).Select(t => $"[{string.Join(",", t.Shape)}]({t.ElementCount})"));
                var outputInfo = string.Join(", ", node.OutputShapes.Select(s => $"[{string.Join(",", s)}]"));
                // the tensors actually rented this run, beside the compiled prediction: when the two disagree, that IS the bug
                var rentedInfo = string.Join(", ", nodeOutputs.Select(t => t == null ? "null" : $"[{string.Join(",", t.Shape)}]({t.ElementCount})"));
                var msg = $"Node {nodeIdx}/{_graph.Nodes.Length} '{node.OpType}' failed: {ex.Message} | " +
                    $"Inputs: [{string.Join(",", node.InputNames)}] shapes=({inputInfo}), " +
                    $"Outputs: [{string.Join(",", node.OutputNames)}] shapes=({outputInfo}) rented=({rentedInfo})";
                if (InferenceSession.VerboseLogging) Console.WriteLine($"[GraphExecutor] ERROR: {msg}");
                throw new InvalidOperationException(msg, ex);
            }

            for (int i = 0; i < node.OutputNames.Length; i++)
                if (UnboundOutputName(node, i) == null) tensors[node.OutputNames[i]] = nodeOutputs[i];
            running = null;

            if (_dumpMatch != null) await DumpNodeOutputsAsync(nodeIdx, node, nodeOutputs);

            // DIAGNOSTIC: name the FIRST node whose output goes non-finite. See FindFirstNonFinite.
            if (FindFirstNonFinite && FirstNonFiniteNodeInfo == null)
            {
                // SHORT BUFFER FIRST, and it is the more useful of the two. A tensor whose SHAPE claims
                // more elements than its BUFFER actually holds is the origin; the NaN scan below only
                // finds the first CONSUMER that reads past the real data. Costs no readback - both
                // numbers are already here - so it runs ahead of the expensive scan.
                for (int i = 0; i < nodeOutputs.Length; i++)
                {
                    var st = nodeOutputs[i];
                    if (st == null) continue;
                    long declared = st.ElementCount, actual = st.Data.Length;
                    if (declared > actual && FirstShortBufferNodeInfo == null)
                    {
                        FirstShortBufferNodeInfo =
                            $"node {nodeIdx} '{node.OpType}' -> "
                            + $"{(i < node.OutputNames.Length ? node.OutputNames[i] : "?")} "
                            + $"shape[{string.Join(",", st.Shape)}] declares {declared} elements but the "
                            + $"buffer holds {actual} ({declared - actual} short) "
                            + $"| inputs: {string.Join(", ", node.InputNames)}";
                        Console.WriteLine($"[GraphExecutor] FIRST SHORT BUFFER: {FirstShortBufferNodeInfo}");
                    }
                }

                for (int i = 0; i < nodeOutputs.Length; i++)
                {
                    var t = nodeOutputs[i];
                    if (t == null || t.ElementCount <= 0 || t.ElementCount > 8_000_000) continue;
                    try
                    {
                        var host = t.Data.SubView(0, (int)t.ElementCount).GetAsArray1D();
                        int bad = 0; int firstAt = -1;
                        for (int k = 0; k < host.Length; k++)
                            if (float.IsNaN(host[k]) || float.IsInfinity(host[k]))
                            { bad++; if (firstAt < 0) firstAt = k; }
                        if (bad > 0)
                        {
                            // The node's INPUTS with real element counts. An op that cannot change
                            // element count (Transpose, Reshape) whose input holds fewer elements than
                            // its output shape declares IS the shape-inference bug, and the input count
                            // is the number that says so.
                            var inInfo = new List<string>();
                            for (int k = 0; k < nodeInputs.Length; k++)
                            {
                                var it = nodeInputs[k];
                                var nm = k < node.InputNames.Length ? node.InputNames[k] : "?";
                                inInfo.Add(it == null ? $"{nm}=null"
                                    : $"{nm} shape[{string.Join(",", it.Shape)}] declared={it.ElementCount} buffer={it.Data.Length}");
                            }
                            FirstNonFiniteNodeInfo =
                                $"node {nodeIdx} '{node.OpType}' -> "
                                + $"{(i < node.OutputNames.Length ? node.OutputNames[i] : "?")} "
                                + $"shape[{string.Join(",", t.Shape)}] declared={t.ElementCount} "
                                + $"buffer={t.Data.Length} :: {bad}/{host.Length} non-finite "
                                + $"(first at {firstAt})\n    INPUTS: {string.Join("\n            ", inInfo)}";
                            Console.WriteLine($"[GraphExecutor] FIRST NON-FINITE: {FirstNonFiniteNodeInfo}");

                            // The PRODUCER CHAIN, not the neighbours. Index adjacency is execution order,
                            // which interleaves unrelated branches - the first attempt printed the time
                            // embedding sitting between two attention nodes and said nothing. Walking
                            // InputNames backwards follows the actual dataflow to the origin.
                            Console.WriteLine("[GraphExecutor] producer chain (dataflow, nearest first):");
                            var producerOf = new Dictionary<string, int>();
                            for (int n = 0; n < _graph.Nodes.Length; n++)
                                foreach (var on in _graph.Nodes[n].OutputNames)
                                    if (!string.IsNullOrEmpty(on)) producerOf.TryAdd(on, n);

                            var seen = new HashSet<string>();
                            var queue = new Queue<string>();
                            foreach (var nm in node.InputNames) if (!string.IsNullOrEmpty(nm)) queue.Enqueue(nm);
                            for (int printed = 0; printed < 24 && queue.Count > 0; )
                            {
                                var nm = queue.Dequeue();
                                if (!seen.Add(nm)) continue;
                                var shp = tensors.TryGetValue(nm, out var pt) && pt != null
                                    ? $"[{string.Join(",", pt.Shape)}] n={pt.ElementCount}"
                                    : "(released)";
                                if (producerOf.TryGetValue(nm, out var pIdx))
                                {
                                    var pn = _graph.Nodes[pIdx];
                                    Console.WriteLine($"    {pIdx,4} {pn.OpType,-22} {nm} {shp}");
                                    printed++;
                                    foreach (var inNm in pn.InputNames)
                                        if (!string.IsNullOrEmpty(inNm)) queue.Enqueue(inNm);
                                }
                                else { Console.WriteLine($"    init/input           {nm} {shp}"); printed++; }
                            }
                            break;
                        }
                    }
                    catch { /* a tensor we cannot read back tells us nothing; keep scanning */ }
                }
            }

            // First step (or shape changed): retain this Shape output buffer so later steps reuse it.
            // refCounts=MaxValue keeps it out of the pool's return path for the rest of this run AND
            // marks it retained; it's freed when the pool is disposed (BufferPool tracks _allBuffers).
            if (!shapeCacheHit && CacheShapeReadbacks && node.OpType == "Shape" && node.OutputNames.Length == 1
                && nodeInputs.Length > 0 && nodeInputs[0] != null && nodeOutputs.Length > 0 && nodeOutputs[0] != null)
            {
                var sName = node.OutputNames[0];
                (_shapeBufferCache ??= new Dictionary<string, (Tensor Buf, int[] Dims)>())[sName] =
                    (nodeOutputs[0], (int[])nodeInputs[0]!.Shape.Clone());
                refCounts[sName] = int.MaxValue;
            }

            // DIAGNOSTIC probe: first-divergent-node hunt. See NodeProbeFirst64.
            // 🔴 Never inside a CUDA graph capture (SuppressDrains): its synchronize + readback is illegal mid-capture and INVALIDATES it, and the
            // catch below swallowed the error - Pipeline_ZipVoice_CaptureReplayFidelity's own probe killed the capture it was there to check
            // ("operation failed due to a previous error during capture" at the next node; found 2026-11-04 by tracing the stream's capture status).
            if (NodeProbeFirst64 != null && !SuppressDrains && nodeIdx >= NodeProbeFromIndex
                && nodeOutputs.Length > 0 && nodeOutputs[0] != null
                && node.OutputNames.Length > 0 && !string.IsNullOrEmpty(node.OutputNames[0]))
            {
                var probeT = nodeOutputs[0]!;
                int probeN = (int)Math.Min(MaxSmallReadbackElements, probeT.ElementCount);
                if (probeN > 0 && probeT.Data.Length > 0)
                {
                    try
                    {
                        var pstage = ReadbackStagingView(probeN);
                        _ew.Scale(probeT.Data.SubView(0, probeN), pstage, probeN, 1f);
                        await _accelerator.SynchronizeAsync();
                        NodeProbeFirst64[node.OutputNames[0]] =
                            await _readbackStaging!.CopyToHostAsync<float>(0, probeN);
                        if (NodeProbeCounts != null) NodeProbeCounts[node.OutputNames[0]] = probeT.ElementCount;
                        NodeProbeOrder?.Add(node.OutputNames[0]);
                    }
                    catch { /* a probe must never change whether the run succeeds */ }
                }
            }

            if (opProf != null) PhaseMark(5);
            // Capture small intermediate outputs as runtime constants.
            // Only sync+readback for truly small shape tensors (≤64 elements) that downstream
            // operators need for parameter resolution (Slice starts/ends, Reshape dims, Expand shapes).
            // Was ≤2048 with double-sync per node — killed GPT-2 perf with hundreds of unnecessary syncs.
            // Shape-cache hit already published its value above (no GPU output to read) — skip.
            // CUDA-graph capture: a readback (Allocate1D + SynchronizeAsync + CopyToHostAsync) is illegal
            // mid-capture. For a fixed input shape these values are constant and the warm passes already
            // seeded/consumed them; skip the whole readback loop during the capture pass.
            if (!shapeCacheHit && !SuppressDrains)
            for (int oi = 0; oi < nodeOutputs.Length; oi++)
            {
                var outTensor = nodeOutputs[oi];
                if (outTensor != null && outTensor.ElementCount > 0 && outTensor.ElementCount <= 64)
                {
                    var outName = oi < node.OutputNames.Length ? node.OutputNames[oi] : null;
                    // Static skip set: this output is feature/data that no value-needing op consumes
                    // (e.g. LayerNorm ReduceMean/Add/Sqrt intermediates) — the eager ≤64 readback was
                    // pure waste (token-dependent, so the warm cache can't help). See BuildReadbackSkipSet.
                    if (outName != null && _readbackSkipNames.Contains(outName))
                        continue;
                    if (outName != null && hostValues.Count > 0 && hostValues.TryGetValue(outName, out var asList) && Operators.ListValues.IsList(asList))
                        continue;       // a list: the tensor only stands in for it
                    // Runtime CPU shape interpreter resolved this output already (value in runtimeConstants) — skip
                    // the redundant GPU->CPU drain (DAv3-518's ~1400 of these are the WebGPU-dominant cost). In
                    // validate mode we DON'T skip: we read back + compare below to prove the CPU eval is correct.
                    if (outName != null && shapeInterpVals.ContainsKey(outName) && !ShapeInterpValidate)
                        continue;
                    // Skip the readback for pure-DATA producer ops whose small output is RoPE/positional FLOAT math
                    // (trig/reciprocal/pow/einsum, and float Range frequencies) — only consumed by GPU element-wise
                    // ops, never read as a CPU shape value. Their INPUTS are outputs of OTHER nodes and are read
                    // back normally, so Range still gets its scalars. Integer Range (indices) is NOT skipped.
                    if (shapeInterp && !ShapeInterpValidate && outName != null
                        && (node.OpType is "Cos" or "Sin" or "Reciprocal" or "Pow" or "Einsum" or "Sqrt" or "Erf"
                                or "Exp" or "Tanh" or "Sigmoid"
                            || (node.OpType == "Range" && !_integerTensorNames.Contains(outName))))
                        continue;
                    // Warm readback cache: value already seeded into runtimeConstants from the proven-
                    // stable set — skip the GPU round-trip entirely.
                    if (outName != null && warmReadback && _readbackStable!.ContainsKey(outName))
                        continue;
                    if (outName != null)
                    {
                        // Defensive null-check: outTensor.Data can be null on backends where
                        // BufferPool.Rent returned an empty tensor for a zero-or-degenerate
                        // shape (replaced to size-1 above), or where SubView is unsupported.
                        // Without this check, "outTensor.Data.SubView(...)" throws bare NRE
                        // and the capture-sync catch reports "Arg_NullReferenceException"
                        // with no clue which line trapped.
                        string captureStage = "init";
                        try
                        {
                            int elCount = outTensor.ElementCount;
                            if (CaptureTraceFile != null) { try { System.IO.File.AppendAllText(CaptureTraceFile, $"   -> READBACK-alloc[{elCount}] out={outName}\n"); } catch { } }
                            captureStage = $"alloc[{elCount}]";
                            var stage = ReadbackStagingView(elCount);   // pooled - see _readbackStaging
                            captureStage = $"data-subview[{elCount}]";
                            if (outTensor.Data.Length == 0)
                                throw new InvalidOperationException("outTensor.Data has zero length");
                            var srcView = outTensor.Data.SubView(0, elCount);
                            captureStage = $"copyfrom[{elCount}]";
                            // GPU→GPU copy via CopyFrom (native on all backends; preferred over Scale×1),
                            // then async readback via CopyToHostAsync(offset, count).
                            stage.CopyFrom(srcView);
                            captureStage = $"sync[{elCount}]";
                            var _rbSw = System.Diagnostics.Stopwatch.StartNew();
                            await _accelerator.SynchronizeAsync();
                            captureStage = $"copy-back[{elCount}]";
                            runtimeConstants[outName] = await _readbackStaging!.CopyToHostAsync<float>(0, elCount);
                            // Validation: the CPU shape interpreter claimed this value — confirm it matches the GPU
                            // truth. Any mismatch is a bug in TryComputeShapeOnCpu; log the first few loud.
                            if (ShapeInterpValidate && shapeInterpVals.TryGetValue(outName, out var cpuCheck))
                            {
                                var gpu = runtimeConstants[outName];
                                bool match = gpu.Length == cpuCheck.Length;
                                for (int c = 0; match && c < gpu.Length; c++)
                                    if (System.Math.Abs(gpu[c] - cpuCheck[c]) > 0.5f) match = false;
                                if (!match)
                                {
                                    LastRunShapeInterpMismatches++;
                                    if (LastRunShapeInterpMismatches <= 20)
                                        LastRunReadbackNames.Add($"SHAPEMISMATCH {node.OpType}:{outName} cpu=[{string.Join(",", cpuCheck)}] gpu=[{string.Join(",", gpu)}]");
                                }
                            }
                            _rbSw.Stop();
                            LastRunReadbackCount++;
                            LastRunReadbackMs += _rbSw.Elapsed.TotalMilliseconds;
                            // 🔴 SAY WHY, NOT JUST WHAT. A readback name alone cannot distinguish "the CPU
                            // interpreter has no case for this op" from "it has one and DECLINED" - and the
                            // fix is completely different: write a case, versus find the input it could not
                            // resolve. Chasing that difference by inspection cost a round of guessing on
                            // 2026-09-15, so the run now reports it. `resolvable` means the op is declared
                            // interpreter-resolvable but TryComputeShapeOnCpu still said no, which almost
                            // always means one of its INPUTS is not in runtimeConstants.
                            var whyRb = IsInterpreterResolvableOp(node)
                                ? "declined(inputs?)"
                                : "no-interp-case";
                            var inputsRb = node.InputNames.Length == 0
                                ? "-"
                                : string.Join("+", node.InputNames.Select(
                                    i => string.IsNullOrEmpty(i) ? "-" :
                                         (runtimeConstants.ContainsKey(i) ? "have" : "MISSING")));
                            LastRunReadbackNames.Add($"{node.OpType}:{outName} [{whyRb} in={inputsRb}]");
                            // Probing: record this run's value for cross-run stability comparison.
                            // ⚠️ A tainted value must never become a stability candidate. The probe's test is
                            // "identical across two runs", which a capture's identical warm passes satisfy for
                            // data-derived values too - that is exactly how ZipVoice's Euler `t` froze.
                            if (readbackThisRun != null && !IsInputTainted(outName))
                                readbackThisRun[outName] = runtimeConstants[outName];
                        }
                        catch (NotSupportedException) { /* Backend doesn't support async readback */ }
                        catch (Exception captureEx)
                        {
                            // The flush during runtime-const capture is the first sync after a
                            // queued kernel might fire its trap (Wasm divide-by-zero, WebGPU
                            // device error). We want the augmented
                            // throw because they're real graph-execution failures, not optimization
                            // hiccups. Inline-augment with op log; no wrapping because
                            // SpawnDev.UnitTesting.UnitTestRunner unwraps InnerException on
                            // report and would lose the augmentation.
                            var tailLen = Math.Min(40, _opLog.Count);
                            var tail = OpLogTail(40);
                            var exType = captureEx.GetType().Name;
                            string dataLenStr;
                            try { dataLenStr = outTensor.Data.Length.ToString(); } catch { dataLenStr = "(unreadable)"; }
                            var shape = outTensor.Shape != null ? string.Join(",", outTensor.Shape) : "(null shape)";
                            throw new Exception(
                                $"[GE capture-sync node {nodeIdx + 1} '{node.OpType}' out '{outName}' shape=[{shape}] dataLen={dataLenStr} stage={captureStage}] "
                                + $"{exType}: {captureEx.Message} || last {tailLen} ops: {tail}");
                        }
                    }
                }
            }

            // Capture intermediate values for debugging (when enabled). Not inside a CUDA graph capture: see the NodeProbeFirst64 note above.
            if (!shapeCacheHit && !SuppressDrains && CapturedOutputs != null && nodeOutputs.Length > 0 && nodeOutputs[0] != null)
            {
                var captureOutput = nodeOutputs[0];
                bool nameFiltered = CaptureOutputNames != null;
                if (nameFiltered && !CaptureOutputNames!.Contains(node.OutputNames[0]))
                    goto skipCapture;
                // Capture enough values to get a meaningful absMax (at least one full
                // channel for Conv outputs). 1024 covers most shape tensors and small features.
                // A name-filtered capture takes the FULL tensor (the caller wants this exact intermediate).
                int captureCount = nameFiltered ? captureOutput.ElementCount
                                                : Math.Min(CaptureMaxElements, captureOutput.ElementCount);
                if (captureCount > 0)
                {
                    try
                    {
                        await _accelerator.SynchronizeAsync();
                        using var capBuf = _accelerator.Allocate1D<float>(captureCount);
                        _ew.Scale(captureOutput.Data.SubView(0, captureCount), capBuf.View, captureCount, 1f);
                        await _accelerator.SynchronizeAsync();
                        var vals = await capBuf.CopyToHostAsync<float>(0, captureCount);
                        var key = $"{nodeIdx:D3}_{node.OpType}_{node.OutputNames[0]}";
                        CapturedOutputs[key] = vals;

                        // Sibling capture: per-node metadata keyed identically. Surfaces the
                        // op variant (input shapes, output shapes, attribute hints) that the
                        // captured float[] alone doesn't carry.
                        if (CapturedNodeInfo != null)
                        {
                            string FormatShapes(Tensor?[]? tensors) => tensors == null ? "null"
                                : string.Join(",", tensors.Select(t => t == null ? "(null)" : "[" + string.Join(",", t.Shape) + "]"));
                            string FormatOutShapes(int[][] shapes) => string.Join(",", shapes.Select(s => "[" + string.Join(",", s) + "]"));
                            string attrHint = "";
                            if (node.Attributes != null && node.Attributes.Count > 0)
                            {
                                attrHint = " | attrs: " + string.Join(",", node.Attributes.Take(8).Select(kv => kv.Key + "=" + (kv.Value?.ToString() ?? "null")));
                            }
                            CapturedNodeInfo[key] = $"in: [{string.Join(",", node.InputNames)}] shapes={FormatShapes(nodeInputs)} | out: [{string.Join(",", node.OutputNames)}] shapes={FormatOutShapes(node.OutputShapes)}{attrHint}";
                        }
                    }
                    catch { /* Don't crash on capture failure */ }
                }
                skipCapture: ;
            }

            // Mixed-precision: store eligible LARGE float feature-map outputs as low precision (half the held
            // bytes). The op ran fp32; convert its fp32 output to fp16 storage, move it to `halfTensors`, and
            // free the fp32 buffer. Runs AFTER the runtime-const/capture sections above (they read the fp32
            // output first). Guarded entirely off when ActivationDtype == F32 (→ byte-identical to the fp32
            // path). Excludes graph outputs (caller reads fp32), integer/shape/runtime-const + small tensors,
            // and retained (shape-cache) buffers. dtype seam: extend the convert/rent switch for bf16/fp8.
            if (ActivationDtype != ActivationPrecision.F32 && !shapeCacheHit)
            {
                EnsureConvert();
                for (int oi = 0; oi < node.OutputNames.Length; oi++)
                {
                    var outName = node.OutputNames[oi];
                    var outT = oi < nodeOutputs.Length ? nodeOutputs[oi] : null;
                    if (string.IsNullOrEmpty(outName) || outT == null || outT.ElementCount < 4096) continue;
                    if (_graph.OutputNames.Contains(outName) || _integerTensorNames.Contains(outName)
                        || runtimeConstants.ContainsKey(outName)) continue;
                    if (node.OpType is "Shape" or "ConstantOfShape" or "Cast" or "NonZero" or "Range") continue;
                    if (refCounts.TryGetValue(outName, out var orc) && orc >= int.MaxValue) continue; // retained
                    var half = _pool.RentHalf(outT.Shape, outName);              // ActivationDtype==F16 (only value today)
                    _convert!.FloatToHalf(outT.Data.SubView(0, outT.ElementCount), half.Data, outT.ElementCount);
                    halfTensors[outName] = half;
                    tensors.Remove(outName);                                     // consumers now read it from halfTensors
                    pendingReleases.Add(outT);                                   // free the fp32 buffer (deferred → ordered after the convert)
                    pendingReleaseBytes += (long)outT.ElementCount * sizeof(float);
                }
            }

            // Defer buffer release to sync points to prevent reuse while GPU is in-flight
            if (opProf != null) PhaseMark(8);
            ReleaseConsumedInputs(node);
            ReleaseDeadOutputs(node);
            // 🔴 Outputs the operator produced but the NODE does not name (an optional output the graph did not ask for: the
            // operator's InferOutputShapes reported more than the node declares, or the ONNX name is ""). Nothing can read them,
            // and they were never registered, so no lifetime path ever returned them: one leaked buffer per such node per run.
            // MEASURED 2026-11-04 (training graph, SoftmaxCrossEntropyLoss declares only `loss`; its optional log_prob [N, C] was
            // rented as "_anon_1" every run): +1 device allocation and +32 MiB per training step, without end. They also all shared
            // the name "_anon_{i}", so the pool's name table re-bound a live buffer (ML_TRACE_POOL: REBIND-LIVE '_anon_1').
            for (int oi = 0; oi < nodeOutputs.Length; oi++)
            {
                if (UnboundOutputName(node, oi) == null || nodeOutputs[oi] is not { } unbound) continue;
                if (ImmediateReleaseActive) _pool.Return(unbound);
                else { pendingReleases.Add(unbound); pendingReleaseBytes += (long)unbound.ElementCount * sizeof(float); }
            }

            if (opProf != null) PhaseMark(9);
            nodeIdx++;
            _opLog.Add((nodeIdx, node.OpType, null));

            // Flush GPU command buffer periodically (every SyncIntervalNodes, or early when the deferred-release
            // backlog exceeds MaxPendingReleaseBytes) and return the drained buffers. See DrainPointAsync.
            if (DrainDue()) await DrainPointAsync();
            if (ImmediateReleaseActive && !UseCaptureParamSlots && _pool.IdleOverLimit(_registry?.RetiredScratchBytes ?? 0))   // a run without a plan: see BufferPool.IdleLimit.cs
            {
                await _accelerator.SynchronizeAsync();
                _registry?.FreeRetiredScratch(); _pool.TrimIdle(); workSinceSubmit = 0;
            }

            // DIAGNOSTIC: stop early at requested node count to bisect failures.
            if (BreakAtNode.HasValue && nodeIdx >= BreakAtNode.Value)
                break;
        }
        if (opProf != null) { OpProfileMark(null); PhaseMark(-1); }
        if (foldRecord)
        {
            if (foldLoopIdx >= 0 && _foldNode![foldLoopIdx]) FoldKeep(foldLoopIdx);
            if (foldAbort)
            {
                _foldDisabled = true;   // left in _foldPendingBuffers: freed after a drain at the next forward
            }
            else
            {
                _foldTensors = foldTensorsRec;
                _foldValues = foldValuesRec;
                _foldInterp = foldInterpRec;
                _foldBuffers = _foldPendingBuffers;
                _foldPendingBuffers = null;
                _foldInputSig = foldSig;
                _foldReady = true;
            }
        }
        ScheduleNodeScratch(scratchNode);   // the last node's scratch; returned after the final sync below
        GiveLists(hostValues, inLists, pendingScratch.Add);

        // Final yield + sync. Skip the yield during capture: Task.Yield ALWAYS reschedules onto another
        // thread-pool thread, and cuStreamEndCapture must run on the thread that began the capture. With the
        // yield (and the drains) suppressed, the whole captured forward runs synchronously on one thread.
        if (!SuppressDrains)
            await Task.Yield();
        // ⚠️ THE FINAL SYNCHRONIZE IS SKIPPED FOR CUDA ONLY - see below.
        //
        // The rule it encodes is CUDA's: a host synchronize during `cuStreamBeginCapture` aborts the capture.
        // WebGPU has no such rule - a submit-and-wait mid-recording is legal, and the dispatch plan records
        // pipeline/bind-group/dimensions rather than encoder boundaries, so flushing between them changes
        // nothing about what is recorded.
        //
        // 🔴 APPLYING THE CUDA RULE TO WEBGPU CORRUPTED THE CAPTURE PASS. MEASURED 2026-09-03 on ZipVoice's
        // fm_decoder (Pipeline_ZipVoice_CaptureReplayFidelity): with SuppressDrains set and nothing else -
        // no capture, no replay - a forward disagreed with a plain forward in 16,900 of 16,900 values
        // (worst 0.716364), while each of the other capture-regime flags changed nothing, the missing
        // MID-forward synchronizes changed nothing, and the immediate buffer return changed nothing. What
        // was left is this: without the final SynchronizeAsync the caller reads the outputs before the
        // GPU has finished producing them. On WebGPU `Synchronize()` only FLUSHES; only the async form
        // awaits completion (Docs/async.md).
        //
        // The consequence was two days of "replay is unfaithful": the replay was faithful all along - it
        // was faithfully replaying a plan recorded from a forward that had been read too early.
        bool cudaCapture = SuppressDrains && _accelerator.AcceleratorType == AcceleratorType.Cuda;
        // SkipCompletionWait (opt-in, WebGPU only): SUBMIT the run instead of awaiting its completion. Safe there
        // because WebGPU has ONE queue: the caller's next dispatch / copy / readback (mapAsync) is ordered after this
        // run's work, and a deferred buffer returned below and re-rented later is only written by work ordered after
        // it too - SpawnDev.ILGPU flushes pending work before any immediate host write (FlushBeforeHostWrite), so even
        // a queue.writeBuffer lands after it. The Flush here is for THROUGHPUT: the GPU starts on this run now, while
        // the host prepares the next one. NOT the Wasm worker pool (no queue order); never during a capture (SuppressDrains).
        LastRunCompletionWaitSkipped = !SuppressDrains && (SkipCompletionWait && _accelerator.AcceleratorType == AcceleratorType.WebGPU || SkipCompletionWaitOnCuda && !CudaDrainsWait && _accelerator.AcceleratorType == AcceleratorType.Cuda);
        if (!cudaCapture)
        {
            _drainSw.Restart();
            if (LastRunCompletionWaitSkipped)
            {
                _accelerator.Flush();
            }
            else
            {
                try { await _accelerator.SynchronizeAsync(); }
                catch (Exception syncEx)
                {
                    var tailLen = Math.Min(40, _opLog.Count);
                    var tail = OpLogTail(40);
                    throw new Exception(
                        $"[GE final sync, {_opLog.Count} ops total] {syncEx.Message} || reclaims-this-process={Tensors.BufferPool.ReclaimFireCount} " +
                        $"({Tensors.BufferPool.ReclaimFreedBytes / 1048576.0:F0} MiB freed) || last {tailLen} ops: {tail}");
                }
                LastRunSyncDrainCount++; LastRunDeviceWaits++;
            }
            _drainSw.Stop(); LastRunSyncDrainMs += _drainSw.Elapsed.TotalMilliseconds;
            // Release any remaining deferred buffers
            foreach (var t in pendingReleases)
                _pool.Return(t);
            foreach (var h in pendingHalfReleases)
                _pool.ReturnHalf(h);
            foreach (var b in pendingScratch)
                _pool.ReturnScratch(b);
            pendingReleases.Clear();
            pendingHalfReleases.Clear();
            pendingScratch.Clear();
            // The TAIL backlog - whatever accumulated since the last periodic drain. Without this the
            // deferred-bytes total under-reports by up to one whole cap's worth on every run.
            LastRunDeferredReleaseBytes += pendingReleaseBytes;
            if (pendingReleaseBytes > LastRunPeakPendingReleaseBytes)
                LastRunPeakPendingReleaseBytes = pendingReleaseBytes;
        }

        // BREAK-LEAK RECLAIM (Tuvok 2026-07-11): a break-based PARTIAL run (the tiled VAE decode captures the
        // mid-block / a tiling boundary to CPU, then abandons the rest) leaves every buffer whose consumers are
        // PAST the break stranded LIVE — its refcount never reaches 0, so the pool can't reuse it and the next
        // gen re-allocates → a per-gen GPU leak that OOMs the 2nd SD-Turbo gen (up_blocks.2 conv_shortcut +
        // norm2 = 128 MiB/gen). After a break the caller only reads the CPU capture + graph outputs, so every
        // still-live working buffer (0 < rc < MaxValue; outputs/weights/inputs are pinned to MaxValue) is dead:
        // return it. _pool.Return no-ops for handed-off/aliased names (not owned in _namedBuffers), so this is
        // safe against the zero-copy Reshape handoffs. Not needed on a FULL run (refcounts reach 0 normally).
        if (BreakAtNode.HasValue && nodeIdx >= BreakAtNode.Value && !SuppressDrains)
        {
            foreach (var (nm, t) in tensors)
            {
                if (string.IsNullOrEmpty(nm)) continue;
                if (refCounts.TryGetValue(nm, out var rc) && rc > 0 && rc < int.MaxValue)
                {
                    _pool.Return(t);
                    refCounts[nm] = 0;   // mark released (so the leak diagnostic below reads clean)
                }
            }
            foreach (var (nm, h) in halfTensors)
            {
                if (string.IsNullOrEmpty(nm)) continue;
                if (refCounts.TryGetValue(nm, out var rc) && rc > 0 && rc < int.MaxValue)
                {
                    _pool.ReturnHalf(h);
                    refCounts[nm] = 0;
                }
            }
        }

        // DIAGNOSTIC (Tuvok 2026-07-11): a live pooled buffer whose refcount never hit 0 = a per-gen leak (the
        // SD-Turbo 2nd-gen OOM). Report large non-output/weight/input buffers still holding refCount > 0.
        if (LogLeakedBuffers)
        {
            foreach (var (nm, t) in tensors)
            {
                if (string.IsNullOrEmpty(nm) || _graph.OutputNames.Contains(nm) || _weights.ContainsKey(nm) || inputs.ContainsKey(nm)) continue;
                if (refCounts.TryGetValue(nm, out var rc) && rc > 0 && rc < int.MaxValue && (long)t.ElementCount * 4 >= 32L * 1024 * 1024)
                    Console.WriteLine($"[LEAKED] rc={rc} {(long)t.ElementCount * 4 / 1048576.0:F1}MiB {nm}");
            }
        }

        var results = new Dictionary<string, Tensor>();
        foreach (var name in _graph.OutputNames)
        {
            if (tensors.TryGetValue(name, out var tensor))
                results[name] = tensor;
        }

        // Remember this run's output buffers so the next decode step can recycle them (see the
        // CacheShapeReadbacks-gated Return at RunAsync start). Only the distinct output buffers —
        // an output that aliases an input/weight is excluded (its buffer isn't pool-owned).
        if (CacheShapeReadbacks)
            _priorRunOutputs = results.Values
                .Where(t => t.Name != null && !inputs.ContainsKey(t.Name) && !_weights.ContainsKey(t.Name))
                .ToList();

        // TurboQuant KV cache: intercept present.N.key/value outputs and quantize
        if (_kvCache != null && _presentKeyOutputToLayer != null && _presentValueOutputToLayer != null)
        {
            foreach (var layer in _kvCacheInfo!.Layers)
            {
                if (results.TryGetValue(layer.PresentKeyOutput, out var presentKey) &&
                    results.TryGetValue(layer.PresentValueOutput, out var presentValue))
                {
                    // Extract the LAST token's K/V from the present output
                    // present.N.key shape: [batch, heads, seqLen, headDim]
                    int vecDim = _kvCache.NumLayers > 0 ? presentKey.Shape[^1] * presentKey.Shape[^3] : 0;
                    if (vecDim <= 0) continue;
                    int seqLen = presentKey.Shape.Length >= 3 ? presentKey.Shape[^2] : 1;
                    int lastTokenOffset = (seqLen - 1) * vecDim;

                    if (lastTokenOffset >= 0 && lastTokenOffset + vecDim <= presentKey.ElementCount)
                    {
                        _kvCache.Append(layer.LayerIndex,
                            presentKey.Data.SubView(lastTokenOffset, vecDim),
                            presentValue.Data.SubView(lastTokenOffset, vecDim));
                    }
                }
            }
            _kvCache.AdvanceToken();
        }

        // Auto-detecting readback cache: finalize the proven-stable set from two probe runs.
        if (CacheShapeReadbacks && !_readbackStableFinalized && readbackThisRun != null)
        {
            if (_readbackProbe == null)
            {
                _readbackProbe = readbackThisRun; // first probe run — keep for comparison
            }
            else
            {
                // Second probe run (different input data): a readback is shape-derived (cache-safe)
                // iff its value is IDENTICAL across the two runs. Data-derived ones (input_ids when
                // seq≤64, etc.) differ and are excluded — they keep getting read back every call.
                var stable = new Dictionary<string, float[]>();
                foreach (var (k, v) in readbackThisRun)
                    if (_readbackProbe.TryGetValue(k, out var prev) && prev.Length == v.Length
                        && prev.AsSpan().SequenceEqual(v))
                        stable[k] = v;
                _readbackStable = stable;
                _readbackStableFinalized = true;
                _readbackProbe = null;
            }
        }

        // CUDA-graph capture: snapshot this warm pass's full runtimeConstants so the capture pass can seed it
        // (see the seed at RunAsync start) and thus skip every readback while eliding identically.
        // ⚠️ THE SEED MUST BE COMPLETE - do NOT filter it. An earlier attempt stripped input-tainted entries
        // here on the reasoning that a data-derived constant must not be frozen into a plan. That reasoning
        // is right about ELIDING and wrong about SEEDING, and the two are opposite in effect:
        //   * eliding a tainted node removes its dispatch, so a replay cannot recompute it   -> excluded
        //     (see IsInputTainted at the elide site);
        //   * the seed exists to make the CAPTURE PASS take the same decisions as the warm pass, which ran
        //     with readbacks enabled. Removing an entry makes the capture pass diverge from warm, which
        //     shifts the CaptureParamArena cursor and hands broadcast kernels another node's strides.
        // MEASURED 2026-09-03 with the filtered seed: the capture PASS itself (not the replay) disagreed
        // with a plain forward in 16,900 of 16,900 values.
        if (UseCaptureParamSlots && !SuppressDrains)
            _captureRuntimeSeed = new Dictionary<string, float[]>(runtimeConstants);

        _runSw.Stop(); LastRunTotalMs = _runSw.Elapsed.TotalMilliseconds;

        // Roll this run into the cumulative totals, so a caller measuring a whole multi-run pipeline
        // (Whisper's decode loop, ZipVoice's Euler steps) gets the sum rather than only the last step.
        CumulativeRunCount++;
        CumulativeTotalMs += LastRunTotalMs;
        CumulativeReadbackCount += LastRunReadbackCount;
        CumulativeReadbackMs += LastRunReadbackMs;
        CumulativeSyncDrainCount += LastRunSyncDrainCount;
        CumulativeSyncDrainMs += LastRunSyncDrainMs;

        return results;
    }

    /// <summary>
    /// Inject dequantized KV cache tensors into the input dictionary.
    /// Call this before RunAsync() for autoregressive generation steps 2+.
    /// If the model has no KV cache or the cache is empty, this is a no-op.
    /// </summary>
    public void InjectKVCacheInputs(Dictionary<string, Tensor> inputs)
    {
        if (_kvCache == null || !_kvCache.HasCache || _kvCacheInfo == null) return;

        foreach (var layer in _kvCacheInfo.Layers)
        {
            // Shape: [batch=1, heads, seqLen, headDim]
            var shape = layer.Shape != null ? (int[])layer.Shape.Clone() : new[] { 1, 12, _kvCache.CurrentSeqLen, 64 };
            if (shape.Length >= 3) shape[^2] = _kvCache.CurrentSeqLen; // Update seq dim

            inputs[layer.PastKeyInput] = _kvCache.GetDequantizedK(layer.LayerIndex, shape);
            inputs[layer.PastValueInput] = _kvCache.GetDequantizedV(layer.LayerIndex, shape);
        }

        // Set use_cache_branch if the model has it
        // NOTE: Do NOT use 'using' here — the buffer must survive until RunAsync reads it.
        // It is tracked by _kvCacheFlagBuf and disposed on next call or in Dispose().
        if (_kvCacheInfo.UseCacheBranchInput != null)
        {
            _kvCacheFlagBuf?.Dispose();
            _kvCacheFlagBuf = _accelerator.Allocate1D(new float[] { 1f });
            inputs[_kvCacheInfo.UseCacheBranchInput] = new Tensor(_kvCacheFlagBuf.View, new[] { 1 });
        }
    }

    /// <summary>
    /// Reset the KV cache (e.g., when starting a new generation sequence).
    /// </summary>
    public void ResetKVCache()
    {
        if (_kvCache != null)
        {
            _kvCache.Dispose();
            _kvCache = _kvCacheInfo != null ? new QuantizedKVCache(_accelerator, _kvCacheInfo) : null;
        }
    }

    /// <summary>
    /// A constant the optimizer folded out of the graph (CompiledGraph.OptimizerFoldedInitializers) and a node consumes
    /// as DATA has no weight in the caller's dictionary - its value lived only on the optimizer's copy of the graph, so
    /// every session path (load, recompile-for-shape) missed it: "Tensor 'val_25' not found (needed by Expand)". Upload
    /// those here, the one place every path goes through, into executor-owned buffers. The caller's dictionary is never
    /// mutated (a recompiled executor shares the session's): a copy is returned when anything was added.
    /// </summary>
    /// <summary>
    /// TopK's output shape when K (input[1]) is a runtime value: the compiler sized it by the axis length (an upper
    /// bound), so the real K must come from the runtime constants here. Null when there is nothing to override.
    /// Shared by RunCore and RunAsyncCore.
    /// </summary>
    static int[][]? TopKRuntimeShapes(CompiledNode node, Tensor?[] nodeInputs, Dictionary<string, float[]> runtimeConstants)
    {
        if (node.InputNames.Length < 2 || string.IsNullOrEmpty(node.InputNames[1])
            || nodeInputs.Length < 1 || nodeInputs[0] == null
            || !runtimeConstants.TryGetValue(node.InputNames[1], out var kv) || kv.Length == 0) return null;
        var outShape = Operators.TopKOperator.OutputShape(nodeInputs[0]!.Shape, node.Attributes, (int)kv[0]);
        return new[] { outShape, (int[])outShape.Clone() };
    }

    static Dictionary<string, Tensor> UploadOptimizerFoldedInitializers(Accelerator accelerator, CompiledGraph graph,
        Dictionary<string, Tensor> weights, out List<MemoryBuffer1D<float, Stride1D.Dense>>? owned)
    {
        owned = null;
        var folded = graph.OptimizerFoldedInitializers;
        if (folded == null || folded.Count == 0) return weights;
        Dictionary<string, Tensor>? merged = null;
        // the graph's outputs too: a result that follows from constants alone is folded into one, and no node may read it
        foreach (var (names, reader) in graph.Nodes.Select(n => (n.RefInputNames, n.OpType)).Append((graph.OutputNames, "the graph's outputs")))
            foreach (var name in names)
            {
                if (string.IsNullOrEmpty(name) || weights.ContainsKey(name) || (merged != null && merged.ContainsKey(name))) continue;
                if (!folded.TryGetValue(name, out var f)) continue;
                long count = 1;
                foreach (var d in f.Shape) count *= d;
                if (count != f.Values.Length)
                    throw new InvalidOperationException($"Optimizer-folded constant '{name}' has {f.Values.Length} values but shape " +
                        $"[{string.Join(",", f.Shape)}] (consumed by {reader}) - the fold that produced it is wrong.");
                var buf = accelerator.Allocate1D<float>(Math.Max(1, f.Values.Length));
                if (f.Values.Length > 0) buf.View.SubView(0, f.Values.Length).CopyFromCPU(f.Values);
                (owned ??= new()).Add(buf);
                merged ??= new Dictionary<string, Tensor>(weights);
                // Rank-0 (CompiledGraph.ScalarTensorNames) is a [] tensor at runtime, as every scalar weight is.
                bool scalar = graph.ScalarTensorNames != null && graph.ScalarTensorNames.Contains(name) && f.Values.Length == 1;
                merged[name] = new Tensor(buf.View, scalar ? Array.Empty<int>() : f.Shape, name);
            }
        return merged ?? weights;
    }

    /// <summary>
    /// The CPU side of <see cref="UploadOptimizerFoldedInitializers"/>: an op that reads a folded constant as a CPU
    /// value (Range's scalars, Reshape's target, ...) looks in the executor's constants, which came from the caller and
    /// so never held it either. RaCo-ALIKED: Range(Cast(0), Cast(1792), Cast(1)) with every Cast folded -> "Range:
    /// scalar inputs not available as runtime constants". Copy-on-write, as above.
    /// </summary>
    static Dictionary<string, float[]>? MergeOptimizerFoldedValues(CompiledGraph graph, Dictionary<string, float[]>? constantValues)
    {
        var folded = graph.OptimizerFoldedInitializers;
        if (folded == null || folded.Count == 0) return constantValues;
        Dictionary<string, float[]>? merged = null;
        foreach (var (name, f) in folded)
        {
            if (constantValues != null && constantValues.ContainsKey(name)) continue;
            merged ??= constantValues != null ? new Dictionary<string, float[]>(constantValues) : new Dictionary<string, float[]>();
            merged[name] = f.Values;
        }
        return merged ?? constantValues;
    }

    public void Dispose()
    {
        // ⚠️ Only if we made it. A shared pool outlives this executor by design - see the constructor.
        if (_ownsPool) _pool.Dispose();
        else _pool.ForgetPlannedReuse(this);   // a shared pool must not keep this executor's plan (and its slots) alive
        if (_optimizerFoldedBuffers != null)
        {
            foreach (var b in _optimizerFoldedBuffers) b.Dispose();
            _optimizerFoldedBuffers = null;
        }
        _kvCache?.Dispose();
        _kvCacheFlagBuf?.Dispose();
        _readbackStaging?.Dispose(); _readbackStaging = null;
        if (_retiredReadbackStaging != null)
        {
            foreach (var b in _retiredReadbackStaging) { try { b.Dispose(); } catch { } }
            _retiredReadbackStaging = null;
        }
        // Only ours - see the constructor. The registry disposes the shared ones.
        if (_ownsKernels)
        {
            _ew.Dispose();
            _precisionAware.Dispose();
            _normalization.Dispose();
        }
        _convert?.Dispose();

        // ── And the MANAGED heap, which on Blazor WASM is the scarce one ─────────────────────────────
        // ⚠️ Everything above frees DEVICE memory. These are .NET dictionaries of model constants as
        // float[] - a session builds one executor plus up to MaxShapeExecutors more, so whatever this
        // holds is held several times over per model.
        //
        // ⚠️ It matters because a disposed executor does not necessarily become unreachable: the browser
        // backends RETAIN Contexts and Accelerators (measured, never collected), so anything reachable
        // from one keeps its constants alive for the life of the page. Nulling turns a leaked executor
        // into an empty shell instead of a copy of the model's constants. MEASURED cost of not doing it:
        // a six-backend sweep died in the Wasm lane on "Garbage collector could not allocate 16384u bytes
        // of memory for major heap section", which kills the .NET runtime and the page with it.
        //
        // Nothing may read an executor after Dispose, so dropping these is safe.
        _cleanConstants = null;
        _baseTensors = null;
        DropFold();
        if (_foldPendingBuffers != null) { foreach (var b in _foldPendingBuffers) b.Dispose(); _foldPendingBuffers = null; }
        _captureRuntimeSeed = null;
        _readbackProbe = null;
        _readbackStable = null;
        _priorRunOutputs = null;
        // ⚠️ NOT _weights. That dictionary belongs to the InferenceSession and is handed to EVERY executor
        // it builds (the base one plus up to MaxShapeExecutors shape-specialised ones) BY REFERENCE.
        // Clearing it here empties it for the session and for every sibling executor still in use -
        // MEASURED as "Tensor 'c1w' not found (needed by Conv)" on all six backends. Dispose releases what
        // this object OWNS; a reference it was handed is not that.
    }

    /// <summary>Lazily create the fp32↔low-precision convert kernels (used only in mixed-precision mode).</summary>
    private void EnsureConvert() => _convert ??= new Kernels.PrecisionConvertKernels(_accelerator);

    // ── Mid-graph readback skip set ──────────────────────────────────────────────
    // The async executor eagerly reads back EVERY ≤64-elem node output into runtimeConstants so that
    // downstream value-consuming ops (Slice starts/ends, Reshape dims, Range bounds, Gather indices, …)
    // can resolve their parameters on the CPU. But many small outputs are pure feature DATA that NO op
    // ever reads as a value — most notably LayerNorm's per-row ReduceMean / Add(eps) / Sqrt intermediates
    // ([1, seq, 1], so ≤64 whenever seq≤64). Those are token-dependent (the warm shape-readback cache
    // can't elide them) so they were read back EVERY decode step — measured 53 readbacks ≈ 2.7s/step on
    // WebGPU GPT-2, a ~32% decode cost for values nothing consumes. We pre-compute, from the static graph,
    // the outputs whose readback is provably unnecessary and skip them.

    /// <summary>
    /// Every (op, input position) whose VALUE is read on the host. A small (≤64-element) node output is read
    /// back only if a value in this table - directly, or through the ops that compute it - depends on it
    /// (see <see cref="BuildReadbackSkipSet"/>). An op or position absent from the table needs no host value:
    /// its operator runs on the GPU tensor.
    /// </summary>
    /// <remarks>
    /// <para>
    /// 🔴 This is the rule "the host orchestrates, it does not process" (TJ, 2026-09-30) applied to readbacks.
    /// The previous rule pinned a readback unless it could PROVE the value unused - per-op lists of "value
    /// consumers" that covered every input position of Cast, Gather, Concat, ScatterND, Equal, Where... and a
    /// "feature-only" list for the rest. MEASURED on DAv3 Small 518 (uncaptured WebGPU): 57 readbacks per
    /// forward, each a GPU sync + mapAsync, ~330 ms of a 650 ms forward - and a closure over the real graph
    /// shows only THREE of those values feed anything that reads a host value (the rope Range limits and
    /// one Expand shape). The rest were RoPE frequencies, camera-decoder parameters and interpolation
    /// coordinates: data, read back only so an operator could take an opportunistic CPU path with them.
    /// </para>
    /// <para>
    /// Two kinds of entry:
    /// <list type="bullet">
    /// <item>SHAPE-DRIVING parameters - the value decides an output shape, a dispatch size or a loop count.
    /// That is orchestration and belongs on the host (shape, starts/ends, axes, repeats, sizes, k, depth).</item>
    /// <item>HOST-ONLY operator paths - ops whose Execute has NO correct GPU path when the value is absent,
    /// each verified by reading it: Tile's general N-D case throws, a 3+-input Einsum is CPU-only,
    /// and Clip falls back to +-infinity bounds. ⚠️ Each of these is a
    /// GPU kernel still owed, not a design choice: when one gets a kernel, delete its entry.</item>
    /// </list>
    /// Ops that read a value OPPORTUNISTICALLY (a CPU shortcut when the value happens to be present, a GPU path
    /// otherwise - Cast, Gather, Where, Expand, Pow, Not, GatherElements, ScatterND, Concat, Equal, ...) are
    /// deliberately NOT here: without the readback they take the GPU path, which is the point.
    /// </para>
    /// <para>
    /// Ops that fetch a value themselves through <c>OperatorInputReader</c> (If, Loop, the recurrent ops, the
    /// Sequence ops) do not depend on this table at all - they read the GPU tensor directly.
    /// </para>
    /// </remarks>
    private static readonly Dictionary<string, int[]> HostValueInputSlots = new(StringComparer.Ordinal)
    {
        // ── shape-driving parameters ──
        ["Reshape"] = new[] { 1 },
        ["Slice"] = new[] { 1, 2, 3, 4 },
        ["Expand"] = new[] { 1 },
        ["Resize"] = new[] { 1, 2, 3 },
        ["Upsample"] = new[] { 1 },
        ["Pad"] = new[] { 1, 2, 3 },
        ["Unsqueeze"] = new[] { 1 },
        ["Squeeze"] = new[] { 1 },
        ["Range"] = new[] { 0, 1, 2 },
        ["Tile"] = new[] { 0, 1 },          // [1] repeats; [0]: the general N-D tile is host-only (see remarks)
        ["ConstantOfShape"] = new[] { 0 },
        ["TopK"] = new[] { 1 },
        ["Split"] = new[] { 1 },
        ["SplitToSequence"] = new[] { 1 },
        ["ReduceSum"] = new[] { 1 },
        ["ReduceProd"] = new[] { 1 },
        ["ReduceMean"] = new[] { 1 },
        ["ReduceMax"] = new[] { 1 },
        ["ReduceMin"] = new[] { 1 },
        ["ReduceL1"] = new[] { 1 },
        ["ReduceL2"] = new[] { 1 },
        ["ReduceSumSquare"] = new[] { 1 },
        ["ReduceLogSum"] = new[] { 1 },
        ["ReduceLogSumExp"] = new[] { 1 },
        ["CumSum"] = new[] { 1 },
        ["CumProd"] = new[] { 1 },
        ["Trilu"] = new[] { 1 },
        // (NonZero is not here: it runs on the GPU and reads back only its count - see NonZeroOperator.)
        ["Compress"] = new[] { 1 },
        ["SequenceAt"] = new[] { 1 }, ["SequenceErase"] = new[] { 1 }, ["SequenceInsert"] = new[] { 2 },
        ["Unique"] = new[] { 0 },
        ["AffineGrid"] = new[] { 1 },
        ["GridSample"] = System.Array.Empty<int>(),
        ["HannWindow"] = new[] { 0 },
        ["HammingWindow"] = new[] { 0 },
        ["BlackmanWindow"] = new[] { 0 },
        ["DFT"] = new[] { 1, 2 },
        ["STFT"] = new[] { 1, 3 },
        ["Col2Im"] = new[] { 1, 2 },
        ["CropAndResize"] = new[] { 3 },
        ["com.microsoft.GatedDeltaNet"] = new[] { 10 },
        ["ConvTransposeWithDynamicPads"] = new[] { 2 },
        ["MelWeightMatrix"] = new[] { 0, 1, 2, 3, 4 },
        ["RelativePositionBias"] = new[] { 1, 2 }, ["GatherPacked"] = new[] { 0 }, ["MatMulPacked"] = new[] { 1 }, ["MatMulFpQ4"] = new[] { 1 }, ["GroupQueryAttention"] = new[] { 5, 6 }, ["MultiHeadLatentAttention"] = new[] { 3, 4 }, ["DecoderMaskedMultiHeadAttention"] = new[] { 7 }, ["SparseAttention"] = new[] { 5, 6, 7, 8 },
        ["Unpack"] = new[] { 1 },
        ["DequantizePacked"] = new[] { 0 },
        ["TfIdfVectorizer"] = new[] { 0 },
        ["ImageDecoder"] = new[] { 0 },
        ["Momentum"] = new[] { 0, 1 },
        ["Adagrad"] = new[] { 0, 1 },
        ["Adam"] = new[] { 0, 1 },
        // ── host-only operator paths (GPU kernels owed) ──
        ["OneHot"] = new[] { 1 },
        ["Clip"] = new[] { 1, 2 },
    };

    /// <summary>Ops whose output VALUE is a function of their input's SHAPE only, which the host always has - a
    /// needed value does not make their input needed.</summary>
    private static readonly HashSet<string> ShapeOnlyValueOps = new(StringComparer.Ordinal) { "Shape", "Size" };

    /// <summary>See <see cref="_hostValueGraphInputs"/>.</summary>
    private static string[] HostValueGraphInputs(CompiledGraph graph, Dictionary<string, Tensor> weights)
    {
        var graphInputs = new HashSet<string>(graph.InputNames, StringComparer.Ordinal);
        var found = new HashSet<string>(StringComparer.Ordinal);
        foreach (var node in graph.Nodes)
            for (int ii = 0; ii < node.InputNames.Length; ii++)
            {
                var name = node.InputNames[ii];
                if (!string.IsNullOrEmpty(name) && graphInputs.Contains(name) && !weights.ContainsKey(name)
                    && IsHostValueSlot(node, ii))
                    found.Add(name);
            }
        return found.ToArray();
    }

    /// <summary>Whether input <paramref name="index"/> of <paramref name="node"/> is read as a host value.</summary>
    private static bool IsHostValueSlot(CompiledNode node, int index)
    {
        return HostValueInputSlots.TryGetValue(node.OpType, out var slots) && System.Array.IndexOf(slots, index) >= 0;
    }

    /// <summary>
    /// The node outputs whose ≤64-element mid-graph readback is skipped: every output no host value depends on.
    /// </summary>
    /// <remarks>
    /// The needed set is seeded from <see cref="HostValueInputSlots"/> and closed BACKWARDS through every op:
    /// if a node's output value is needed, so are its inputs' values (the CPU shape interpreter computes it from
    /// them - or, if it cannot, the output itself is read back). The one exception is a shape-only op
    /// (<see cref="ShapeOnlyValueOps"/>): Shape's value is its input's shape, which needs no data. The graph is
    /// a DAG and the set only grows, so the loop terminates. Exact either way for every output kept; what
    /// changes is that nothing is read back unless something reads it.
    /// </remarks>
    private static HashSet<string> BuildReadbackSkipSet(CompiledGraph graph)
    {
        var needsValue = new HashSet<string>(StringComparer.Ordinal);
        foreach (var node in graph.Nodes)
            for (int ii = 0; ii < node.InputNames.Length; ii++)
            {
                var inp = node.InputNames[ii];
                if (!string.IsNullOrEmpty(inp) && IsHostValueSlot(node, ii))
                    needsValue.Add(inp);
            }
        bool grew = true;
        while (grew)
        {
            grew = false;
            for (int ni = graph.Nodes.Length - 1; ni >= 0; ni--)   // reverse topological: most of the closure in one pass
            {
                var node = graph.Nodes[ni];
                if (ShapeOnlyValueOps.Contains(node.OpType)) continue;
                bool outputNeeded = false;
                foreach (var o in node.OutputNames)
                    if (!string.IsNullOrEmpty(o) && needsValue.Contains(o)) { outputNeeded = true; break; }
                if (!outputNeeded) continue;
                foreach (var inp in node.InputNames)
                    if (!string.IsNullOrEmpty(inp) && needsValue.Add(inp)) grew = true;
            }
        }

        var skip = new HashSet<string>(StringComparer.Ordinal);
        foreach (var node in graph.Nodes)
            foreach (var o in node.OutputNames)
                if (!string.IsNullOrEmpty(o) && !needsValue.Contains(o))
                    skip.Add(o);
        return skip;
    }

    /// <summary>True when every one of a node's outputs is an EMPTY tensor.</summary>
    /// <remarks>
    /// An empty tensor is a legal ONNX shape - it is how a graph says "nothing to add here", such as a
    /// padding of length zero. There is no data to produce for one, and dispatching a kernel over a zero
    /// extent is at best wasted and at worst a divide-by-zero inside the operator.
    /// </remarks>
    private static bool AllOutputsEmpty(Tensor[] outputs)
    {
        if (outputs.Length == 0) return false;
        foreach (var t in outputs)
            if (t == null || t.ElementCount > 0) return false;
        return true;
    }

    /// <summary>
    /// The ONNX element type of every tensor, as far as the graph tells: from <see cref="CompiledGraph.InitializerDataTypes"/> (what the file declares), then from node to node.
    /// Every value is stored as a float, but what an operator gives can depend on the type: an integer Div truncates (<see cref="OnnxOpContext.AllInputsAreInteger"/>), a shift drops the bits its type
    /// has no room for (<see cref="OnnxOpContext.TypeOf"/>). A tensor whose type is not known is missing here.
    /// </summary>
    private static Dictionary<string, int> BuildTensorTypes(CompiledGraph graph)
    {
        var types = graph.InitializerDataTypes != null ? new Dictionary<string, int>(graph.InitializerDataTypes, StringComparer.Ordinal) : new Dictionary<string, int>(StringComparer.Ordinal);

        // The nodes are in topological order, so one pass gives nearly everything; the others are for a type that is only known further down.
        bool changed = true;
        for (int pass = 0; changed && pass < 8; pass++)
        {
            changed = false;
            foreach (var node in graph.Nodes)
            {
                int Of(int input) => input < node.InputNames.Length && !string.IsNullOrEmpty(node.InputNames[input]) && types.TryGetValue(node.InputNames[input], out int t) ? t : 0;
                void Set(int output, int type)
                {
                    if (type != 0 && output < node.OutputNames.Length && !string.IsNullOrEmpty(node.OutputNames[output]) && types.TryAdd(node.OutputNames[output], type)) changed = true;
                }
                void SetAll(int type) { for (int o = 0; o < node.OutputNames.Length; o++) Set(o, type); }
                int Attribute(string name)
                {
                    if (!node.Attributes.TryGetValue(name, out var v)) return 0;
                    try { return Convert.ToInt32(v); } catch { return 0; }
                }

                switch (node.OpType)
                {
                    case "Cast": SetAll(Attribute("to")); break;
                    case "CastLike": SetAll(Of(1)); break;
                    case "If": case "Loop": case "Scan": case "SequenceMap":
                        // a body declares what it gives (Loop's has its condition in front)
                        foreach (var attribute in node.Attributes.Values)
                            if (attribute is Onnx.OnnxGraphProto body)
                                for (int o = node.OpType == "Loop" ? 1 : 0, k = 0; o < body.Outputs.Count; o++, k++) Set(k, body.Outputs[o].ElementType);
                        break;
                    case "ArgMax": case "ArgMin": case "Shape": case "Size": case "NonZero":
                        SetAll(Onnx.OnnxDataType.INT64); break;
                    case "NonMaxSuppression": Set(0, Onnx.OnnxDataType.INT64); Set(1, Onnx.OnnxDataType.FLOAT); break;
                    case "Equal": case "Greater": case "GreaterOrEqual": case "Less": case "LessOrEqual": case "Not": case "And": case "Or": case "Xor": case "IsInf": case "IsNaN":
                        SetAll(Onnx.OnnxDataType.BOOL); break;
                    // Range was missing once, so an int64 arange and everything computed from it ran with FLOAT semantics (Div no longer truncated): RaCo-ALIKED's keypoint row/column
                    // split (2026-10-01).
                    case "Range": Set(0, Of(0)); break;
                    case "TopK": case "MaxPool": Set(0, Of(0)); Set(1, Onnx.OnnxDataType.INT64); break;
                    case "Unique": Set(0, Of(0)); for (int o = 1; o < 4; o++) Set(o, Onnx.OnnxDataType.INT64); break;
                    case "DynamicQuantizeLinear": Set(0, Onnx.OnnxDataType.UINT8); Set(1, Onnx.OnnxDataType.FLOAT); Set(2, Onnx.OnnxDataType.UINT8); break;
                    case "QuantizeLinear": Set(0, Of(2) != 0 ? Of(2) : Attribute("output_dtype") != 0 ? Attribute("output_dtype") : node.InputNames.Length > 2 && node.InputNames[2] != "" ? 0 : Onnx.OnnxDataType.UINT8); break;
                    case "MatMulInteger": case "ConvInteger": Set(0, Onnx.OnnxDataType.INT32); break;
                    case "ConstantOfShape": if (node.Attributes.TryGetValue("value", out var fill) && fill is long or int) Set(0, Onnx.OnnxDataType.INT64); break;
                    case "Where": SetAll(Of(1)); break;
                    // a list has the type of the tensors in it
                    case "SequenceEmpty": SetAll(Attribute("dtype") is > 0 and var made ? made : Onnx.OnnxDataType.FLOAT); break;
                    case "SequenceInsert": SetAll(Of(1) != 0 ? Of(1) : Of(0)); break;
                    case "SequenceConstruct": case "SequenceAt": case "SequenceErase": case "SplitToSequence": case "ConcatFromSequence": case "Optional": case "OptionalGetElement":
                        SetAll(Of(0)); break;
                    case "SequenceLength": SetAll(Onnx.OnnxDataType.INT64); break;
                    case "OptionalHasElement": SetAll(Onnx.OnnxDataType.BOOL); break;
                    case "OneHot": SetAll(Of(2)); break;
                    case "Dropout": Set(0, Of(0)); Set(1, Onnx.OnnxDataType.BOOL); break;
                    // what they give has the type of what they get
                    case "Reshape": case "Squeeze": case "Unsqueeze": case "Transpose": case "Identity": case "Tile": case "Expand": case "Pad": case "Flatten": case "Slice":
                    case "Gather": case "GatherND": case "GatherElements": case "Compress": case "Scatter": case "ScatterND": case "ScatterElements": case "TensorScatter": case "DepthToSpace":
                    case "SpaceToDepth": case "ReverseSequence": case "Concat": case "Split": case "Trilu": case "CenterCropPad": case "Neg": case "Abs": case "Sign": case "BitwiseNot": case "Relu":
                    case "Clip": case "CumSum": case "CumProd": case "ReduceSum": case "ReduceProd": case "ReduceMax": case "ReduceMin": case "ReduceMean": case "ReduceL1": case "ReduceL2":
                    case "ReduceSumSquare": case "Resize": case "Upsample": case "Pow": case "BitShift":
                        SetAll(Of(0)); break;
                    // integer only if every input is known to be; a number the optimizer put in has no type
                    case "Add": case "Sub": case "Mul": case "Div": case "Mod": case "Min": case "Max": case "Sum": case "Mean": case "BitwiseAnd": case "BitwiseOr": case "BitwiseXor":
                    {
                        int type = 0; bool integer = true;
                        for (int i = 0; i < node.InputNames.Length; i++)
                        {
                            if (string.IsNullOrEmpty(node.InputNames[i])) continue;
                            int t = Of(i);
                            if (!IsIntegerType(t)) { integer = false; if (t != 0) type = t; }
                            else if (integer) type = t;
                        }
                        Set(0, integer || !IsIntegerType(type) ? type : 0);
                        break;
                    }
                    // Conv, MatMul, Softmax, Exp, ... : floats, and nothing asks for the type of those
                }
            }
        }
        return types;
    }

    /// <summary>Whether an ONNX element type (<see cref="Onnx.OnnxDataType"/>) is an integer or a truth value.</summary>
    internal static bool IsIntegerType(int type) => type is 2 or 3 or 4 or 5 or 6 or 7 or 9 or 12 or 13 or 21 or 22 or 25 or 26;      // the last four: (U)INT4, (U)INT2

    /// <summary>
    /// Convert JsonElement attributes to CLR types (long[], string, long) for InferOutputShapes.
    /// Attributes are stored as JsonElement from graph compilation but operators expect typed values.
    /// </summary>
    private static Dictionary<string, object> ConvertAttributes(Dictionary<string, object>? attrs)
    {
        if (attrs == null) return new Dictionary<string, object>();
        var result = new Dictionary<string, object>();
        foreach (var (key, val) in attrs)
        {
            if (val is System.Text.Json.JsonElement je)
            {
                try
                {
                    if (je.ValueKind == System.Text.Json.JsonValueKind.Array)
                        result[key] = je.EnumerateArray().Select(e => e.GetInt64()).ToArray();
                    else if (je.ValueKind == System.Text.Json.JsonValueKind.Number)
                        result[key] = je.GetInt64();
                    else if (je.ValueKind == System.Text.Json.JsonValueKind.String)
                        result[key] = je.GetString() ?? "";
                    else
                        result[key] = val;
                }
                catch { result[key] = val; }
            }
            else
                result[key] = val; // Already CLR type
        }
        return result;
    }
}
