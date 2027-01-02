using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// High-level API for loading and running ONNX models on GPU.
///
/// Usage (from pre-extracted weights + graph JSON):
///   var session = await InferenceSession.CreateAsync(accelerator, httpClient, "models/my_model");
///   var output = session.Run("input", inputTensor);
///
/// The model directory should contain:
///   model_graph.json — Graph structure (nodes, inputs, outputs)
///   weights_fp16.bin — FP16 weight blob
///   manifest_fp16.json — Weight tensor manifest
/// </summary>
public partial class InferenceSession : IDisposable, IDeviceSized
{
    private readonly Accelerator _accelerator;
    private readonly OperatorRegistry _registry;
    /// <summary>The operators this session runs with (tests: which way one of them took).</summary>
    internal OperatorRegistry RegisteredOperators => _registry;
    /// <summary>The attention kernels of this session (tests read which of them served it).</summary>
    internal Kernels.FusedAttentionKernel FusedAttention => _registry.FusedAttention;
    private readonly GraphExecutor _executor;
    private readonly CompiledGraph _compiled;
    private readonly BufferPool _pool;
    /// <summary>Weight bytes uploaded straight from JS to the GPU (zero-copy, never entered the .NET heap) during
    /// this session's streaming load. 0 unless the model was loaded via a JS-backed stream on a browser backend.</summary>
    public long ZeroCopyWeightBytes => _pool?.ZeroCopyWeightBytes ?? 0;

    /// <summary>Bytes on the device of an ONNX model's weights of 2, 4 and 8 bits (MatMulNBits, GatherBlockQuantized) that stay as they are in the file; 0 if it has none.</summary>
    public long PackedWeightBytes => _registry.PackedWeights?.DeviceBytes ?? 0;
    private readonly Dictionary<string, Tensor> _weights;
    /// <summary>How many buffers the session owns beside the pool's: a GGUF model's matrices.</summary>
    internal int OwnedBuffers => _ownedBuffers?.Count ?? 0;
    private List<IDisposable>? _ownedBuffers; // Tracks buffers not managed by the pool (GGUF quantized bytes, etc.)

    // ── Dynamic-shape recompilation (shape specialization) ──
    // A model with dynamic input dims (e.g. a transformer decoder's sequence_length) is compiled
    // ONCE at its declared shape (dynamic dims → 1). Running it at a DIFFERENT shape (the prompt
    // length, then a growing decode sequence) needs every seq-dependent buffer re-sized. The
    // executor's per-node compiled shapes can't be patched correctly at runtime (the compiler
    // folds whole Shape→Gather→Concat→Reshape subgraphs with concrete dims; a runtime patch can't
    // reproduce that), so instead we RECOMPILE the graph at the actual input shape and run that —
    // identical to having pinned `inputShapes` to those dims. Compiled executors are cached per
    // input-shape signature (kernels are cached at the accelerator level, so recompile is pure CPU
    // shape inference; weights are shared, never re-uploaded). Null when recompilation isn't wired
    // for this load path (TFLite/GGUF/etc.) — those keep the single-executor behavior.
    private Graph.ModelGraph? _recompileGraph;             // graph structure (nodes/inputs/initializers)
    private Dictionary<string, int[]>? _recompileConstSeed;    // CLEAN ConstantData seed (pre-fold)
    private Dictionary<string, float[]>? _recompileFloatSeed;  // CLEAN FloatConstantData seed (pre-fold)
    private bool _recompileEnableOptimization = true;
    private readonly Dictionary<string, GraphExecutor> _shapeExecutors = new();
    private readonly List<string> _shapeExecutorLru = new();
    private const int MaxShapeExecutors = 3; // bound GPU memory: each holds its own intermediate pool

    /// <summary>Enable diagnostic logging to Console.</summary>
    public static bool VerboseLogging { get; set; }

    /// <summary>Diagnostic: log per-tensor weight-upload timing (only tensors &gt;50ms) + a stream-vs-.NET
    /// summary, to attribute a slow model load to torrent seek-back waits vs .NET materialization. Off by
    /// default (a healthy load is silent anyway). Enable from a consumer for a one-run load-perf trace.</summary>
    public static bool TraceWeightLoad { get; set; }

    /// <summary>
    /// The matrices of a GGUF model lie together in buffers of up to 256 MB on CUDA and OpenCL (default true). A driver rounds the memory of every buffer up, with CUDA to whole pieces of 2 MB: Qwen4 35B-A3B took 520 MB more than its weights have.
    /// False: a buffer for each, as before. Takes effect at the next load.
    /// </summary>
    public static bool ShareWeightBuffers { get; set; } = true;

    /// <summary>DIAGNOSTIC: wall-clock ms of the most recent per-shape recompile (Compile + executor
    /// build). 0 when the last Run hit the base/cached executor (no recompile). Lets the decode loop
    /// attribute per-step cost to CPU recompile vs GPU forward.</summary>
    public double LastRecompileMs { get; private set; }

    private bool _cacheShapeReadbacks;
    /// <summary>Cache the mid-graph shape-derived runtime-constant readbacks (the ≤64-elem shape/scalar
    /// tensors read back per node) so repeated same-shape inference skips ~643 GPU round-trips/forward
    /// (~7.8s on DistilGPT-2 WebGPU). Safe ONLY for models whose small captured tensors are shape-
    /// derived not data-derived — true for transformer decoders. Set by autoregressive pipelines
    /// before the decode loop. Default off; general inference is unchanged. See
    /// <see cref="GraphExecutor.CacheShapeReadbacks"/>.</summary>
    public bool CacheShapeReadbacks
    {
        get => _cacheShapeReadbacks;
        set
        {
            _cacheShapeReadbacks = value;
            _executor.CacheShapeReadbacks = value;
            foreach (var e in _shapeExecutors.Values) e.CacheShapeReadbacks = value;
            foreach (var e in DraftingExecutors) e.CacheShapeReadbacks = value; if (_assistant != null) _assistant.Model.CacheShapeReadbacks = value;
        }
    }

    /// <summary>DIAGNOSTIC: GPU intermediate-buffer count of the executor used by the most recent
    /// Run/RunAsync. A per-shape executor rebuilt each step starts fresh (re-allocating every
    /// intermediate buffer) — a high count that resets each step points the per-step cost at
    /// fresh-pool churn rather than CPU recompile or forward compute.</summary>
    public int LastExecutorBufferCount { get; private set; }

    /// <summary>
    /// True when a run at input shapes other than the compiled ones is recompiled for them (an executor per shape, the weights shared: see
    /// ResolveExecutor). False for load paths without a recompile graph (TFLite, GGUF, ...): there a different input shape runs the base executor.
    /// </summary>
    public bool SupportsShapeRecompile => _recompileGraph != null;

    /// <summary>Model input names and shapes.</summary>
    public string[] InputNames => _shownInputs ?? _compiled.InputNames;
    public Dictionary<string, int[]> InputShapes => _shownInputShapes ?? _compiled.InputShapes;

    /// <summary>Model output names and shapes.</summary>
    public string[] OutputNames => _shownOutputs ?? _compiled.OutputNames;
    public Dictionary<string, int[]> OutputShapes => _shownOutputShapes ?? _compiled.OutputShapes;

    /// <summary>Number of supported ONNX operators.</summary>
    public int SupportedOpCount => _registry.SupportedOps.Count;

    /// <summary>Number of nodes in the compiled graph.</summary>
    public int NodeCount => _compiled.Nodes.Length;

    /// <summary>Weights held as FP16 on the device (FP16 sources kept native, plus FP32 weights stored as FP16 under
    /// <see cref="WeightStorage.Half"/>). 0 on load paths that do not keep low-precision weights.</summary>
    public int HalfWeightCount { get; private init; }

    /// <summary>
    /// How many nodes of each op type survive into the COMPILED graph, most numerous first.
    /// </summary>
    /// <remarks>
    /// ⚠️ WHY IT IS NOT ENOUGH TO KNOW THE TOTAL. <see cref="NodeCount"/> says the decode step of
    /// whisper-tiny is 374 nodes; it cannot say whether the 271 <c>Constant</c> nodes the raw model carries
    /// are among them, and per-node orchestration is what this engine's browser cost IS. The offline probe
    /// (<c>tools/probe-compiled-nodes.cs</c>) can only model that, and its own remarks record three
    /// occasions where its answer disagreed with the running session - it never loads weights, so every
    /// constant-dependent decision in the optimizer takes its "value unknown" branch.
    /// <para>
    /// ⚠️ It also settles a question a PerOpSync profile cannot. That profile forces a device sync after
    /// every node, so every op type lands at the same ~4.3 ms and the ranking degenerates into a node
    /// COUNT wearing a millisecond label - which is how "Unsqueeze is 32.8% of the decode step" got read
    /// as a cost rather than as a census. This IS the census, exactly.
    /// </para>
    /// </remarks>
    public IReadOnlyList<(string OpType, int Count)> CompiledOpHistogram =>
        _compiled.Nodes.GroupBy(n => n.OpType)
            .Select(g => (OpType: g.Key, Count: g.Count()))
            .OrderByDescending(x => x.Count)
            .ThenBy(x => x.OpType, StringComparer.Ordinal)
            .ToArray();

    /// <summary>Number of weight tensors loaded.</summary>
    public int WeightCount => _weights.Count;

    /// <summary>Try to get a weight tensor by name (for diagnostics).</summary>
    public Tensor? TryGetWeight(string name)
        => _weights.TryGetValue(name, out var t) ? t : null;

    /// <summary>Get all weight tensor names (for diagnostics).</summary>
    public IEnumerable<string> GetWeightNames() => _weights.Keys;

    /// <summary>Distinct operator types used in this model.</summary>
    public string[] OperatorTypes => _compiled.Nodes.Select(n => n.OpType).Distinct().OrderBy(s => s).ToArray();

    /// <summary>Operator types in this model whose dispatches follow data read back during the run (<see cref="IOnnxOperator.DispatchDependsOnData"/>).
    /// Not empty = no recorded plan can replay this session, so every capture refuses it.</summary>
    public string[] DataDispatchedOperatorTypes =>
        _compiled.Nodes.Where(n => n.Operator.DispatchDependsOnData).Select(n => n.OpType).Distinct().OrderBy(s => s).ToArray();

    /// <summary>Get the OpType + first output name for a node by index. Diagnostic only.</summary>
    public (string opType, string outputName) GetNodeInfo(int idx)
    {
        if (idx < 0 || idx >= _compiled.Nodes.Length) return ("?", "?");
        var n = _compiled.Nodes[idx];
        return (n.OpType, n.OutputNames.Length > 0 ? n.OutputNames[0] : "?");
    }

    /// <summary>Full compiled-node view (OpType + input/output tensor names) by index — for the tiled VAE
    /// decoder's weight walk (map conv/γ/β tensor names to nodes). The arrays are the live node's; do not mutate.</summary>
    public (string opType, string[] inputs, string[] outputs) GetNode(int idx)
    {
        var n = _compiled.Nodes[idx];
        return (n.OpType, n.InputNames, n.OutputNames);
    }

    /// <summary>An attribute of node <paramref name="idx"/>, or null.</summary>
    internal object? NodeAttribute(int idx, string name) => _compiled.Nodes[idx].Attributes.GetValueOrDefault(name);

    /// <summary>Model name (from graph metadata).</summary>
    public string ModelName { get; private set; } = "";

    /// <summary>
    /// The parsed GGUF header this session was built from, or null if it was not built from a GGUF.
    /// <para>
    /// 🔴 MEASURED 2026-09-16, Qwen3-1.7B-Q8_0 on WebGPU. Without this, a model load parsed the header
    /// TWICE: <see cref="Pipelines.GgufTextGenerationPipeline"/> needs it for the tokenizer and chat
    /// format, this method needs it for the graph, and because the model was a LOCAL here the pipeline
    /// had no way to get it except to parse the same bytes again.
    /// <code>
    ///                          before                       after
    ///   header parses      2, 421 ms total              1, 220 ms total
    ///   "parse" stage      0.6 s                        0.3 s
    ///   WARM LOAD          2.8 s                        2.6 s
    /// </code>
    /// It also deletes the second live copy of the 303K-string vocab on the WASM heap.
    /// <para>
    /// ⚠️ How it stayed hidden: <c>GGUFParser.LastHeader*</c> describes ONE call, so the second parse
    /// overwrote the first one's numbers and a load that parsed twice reported the cost of parsing once.
    /// Only COUNTING the calls (<c>GGUFParser.TotalHeaderParses</c>) made it visible - the same lesson as
    /// "print bytes AND count" from the original per-field parse work.
    /// </para>
    /// </para>
    /// </summary>
    public GGUF.GGUFModel? GgufModel { get; private set; }

    /// <summary>Why the output of this session is no longer the model's own, or null (again after <see cref="ResetGGUFDecode"/>). Set (and written to the console, once a sequence) when the context of a GGUF model
    /// passes <see cref="GGUF.GGUFGraphBuilder.DenseAttentionLimit"/>: the model has a sparse attention that is not built, every position is attended instead.</summary>
    public string? ContextWarning { get; private set; }

    private int _denseAttentionLimit = int.MaxValue;   // kept by itself: GgufModel is null for a model loaded from bytes (it would hold on to them)

    private void CheckContextLength(long tokens)
    {
        if (tokens <= _denseAttentionLimit || ContextWarning != null) return;
        ContextWarning = $"{ModelName}: the context has passed {_denseAttentionLimit:N0} tokens. From there on this model attends only to a selection of its context (sparse attention). "
            + "That is not built for this model: every position is attended instead, so the output differs from the model's own.";
        Console.WriteLine($"[InferenceSession] WARNING: {ContextWarning}");
    }

    // input_ids is [1, seq] (seq = last dim); the multimodal inputs_embeds path is [1, seq, n_embd] (seq = the MIDDLE dim, not n_embd)
    private static int StepLength(Dictionary<string, Tensor> inputs) => inputs.TryGetValue("input_ids", out var t) ? t.Shape[^1]
        : inputs.TryGetValue("inputs_embeds", out var e) ? (e.Shape.Length >= 2 ? e.Shape[^2] : 1)
        : 1;

    /// <summary>Access to the underlying GraphExecutor (for KV cache management).</summary>
    public GraphExecutor Executor => _executor;

    /// <summary>
    /// Per-session override of the executor's periodic GPU drain cadence
    /// (<see cref="GraphExecutor.SyncIntervalNodes"/>). Null = the global default.
    /// </summary>
    /// <remarks>
    /// Set this for a graph of MANY SMALL nodes, where each periodic flush is round-trip latency the GPU
    /// has no work to overlap. Leave it alone for a graph with heavy per-node work, where the flush is
    /// pipelining and raising it is SLOWER. See <see cref="GraphExecutor.SyncIntervalNodesOverride"/> for
    /// the measurements on both sides.
    /// </remarks>
    public int? SyncIntervalNodesOverride
    {
        get => _syncIntervalNodesOverride;
        // ⚠️ Held on the SESSION, not just handed to the current executor. RecompileForShapes builds a
        // NEW GraphExecutor whenever an input shape changes, and a setting that lives only on the first
        // one silently stops applying the moment that happens - which for a variable-length model is
        // every call but the first. Cost me a measurement that read as "the override does nothing".
        set { _syncIntervalNodesOverride = value; _executor.SyncIntervalNodesOverride = value; }
    }

    private int? _syncIntervalNodesOverride;

    /// <summary>
    /// Per-session override of the executor's deferred-release byte budget
    /// (<see cref="GraphExecutor.MaxPendingReleaseBytes"/>). Null = the global default.
    /// </summary>
    /// <remarks>
    /// This is the drain trigger that fires at LONG shapes, independently of
    /// <see cref="SyncIntervalNodesOverride"/>: the node count is fixed but the intermediate SIZES grow
    /// with the input, so a fixed byte budget is hit proportionally more often. MEASURED on Kokoro/WebGPU
    /// 2026-09-15: 3 drains at 35 tokens, 15 at 180, 27 at 360. Raising it costs peak GPU memory - see
    /// <see cref="GraphExecutor.MaxPendingReleaseBytesOverride"/>.
    /// </remarks>
    public long? MaxPendingReleaseBytesOverride
    {
        get => _maxPendingReleaseBytesOverride;
        // ⚠️ Same reason as the cadence above: held on the SESSION so RecompileForShapes carries it.
        set { _maxPendingReleaseBytesOverride = value; _executor.MaxPendingReleaseBytesOverride = value; }
    }

    private long? _maxPendingReleaseBytesOverride;

    /// <summary>The accelerator this session runs on (used by the CUDA-graph capture path).</summary>
    public Accelerator Accelerator => _accelerator;

    private InferenceSession(Accelerator accelerator, OperatorRegistry registry,
        CompiledGraph compiled, GraphExecutor executor, BufferPool pool,
        Dictionary<string, Tensor> weights)
    {
        _accelerator = accelerator;
        _registry = registry;
        _compiled = compiled;
        _executor = executor;
        _pool = pool;
        _weights = weights;
    }

    /// <summary>
    /// Wire up dynamic-shape recompilation for this session. Called by the ONNX load paths, passing
    /// the <see cref="Graph.ModelGraph"/> plus SNAPSHOTS of its ConstantData/FloatConstantData taken
    /// BEFORE the first compile. The seeds matter because with optimization OFF (the NLP path),
    /// <see cref="GraphCompiler.Compile"/> folds constants directly onto the graph it is given — so
    /// after the base compile the graph's ConstantData holds seq=1 folded values. Each recompile
    /// resets the graph to these clean seeds first, then pins the actual input shapes. When a later
    /// Run/RunAsync supplies an input shape that differs from the compile-time shape, the session
    /// recompiles at the actual shape and runs that executor instead.
    /// </summary>
    private void EnableShapeRecompilation(Graph.ModelGraph graph,
        Dictionary<string, int[]>? constSeed, Dictionary<string, float[]>? floatSeed,
        bool enableOptimization)
    {
        _recompileGraph = graph;
        _recompileConstSeed = constSeed;
        _recompileFloatSeed = floatSeed;
        _recompileEnableOptimization = enableOptimization;
    }

    // ── Spliced input-conditioned Ifs (Onnx.IfSplice; merged decoders) ──
    private List<string>? _pinNames;                       // condition inputs of the spliced Ifs; null = none
    private Dictionary<string, bool>? _pins;               // the values the next run compiles / runs with
    private string? _basePinsKey;                          // the values the base executor was compiled with

    /// <summary>
    /// Compile a loaded graph. When the parser spliced an <c>If</c> on a graph input (<see cref="Onnx.IfSplice"/>), every condition value is
    /// compiled: the base compile (all false) builds the session's executor, and the LOAD VIEW (all variants' nodes) is what the loader reads to
    /// decide which weights to upload, so a weight only the other branch reads is still uploaded.
    /// </summary>
    private static (CompiledGraph Compiled, CompiledGraph LoadView, List<string>? Pins) CompileForLoad(
        OperatorRegistry registry, Graph.ModelGraph graph, bool enableOptimization)
    {
        if (!Onnx.IfSplice.HasPins(graph))
        {
            var c = new GraphCompiler(registry) { EnableOptimization = enableOptimization }.Compile(graph);
            return (c, c, null);
        }
        var pins = Onnx.IfSplice.PinNames(graph);
        var (baseCompiled, view, _) = Onnx.IfSplice.CompileVariants(graph, pins, pins.ToDictionary(p => p, _ => false, StringComparer.Ordinal),
            g => new GraphCompiler(registry) { EnableOptimization = enableOptimization }.Compile(g));
        return (baseCompiled, view, pins);
    }

    private void InitPins(List<string>? pinNames)
    {
        if (pinNames == null || pinNames.Count == 0) return;
        _pinNames = pinNames;
        _pins = pinNames.ToDictionary(p => p, _ => false, StringComparer.Ordinal);
        _basePinsKey = Onnx.IfSplice.Key(_pins);
    }

    /// <summary>
    /// The graph inputs that choose a branch of a spliced <c>If</c> (a merged decoder's <c>use_cache_branch</c>). Empty for every other model.
    /// Set them with <see cref="SetInputValue"/>; they are not passed as tensors.
    /// </summary>
    public IReadOnlyList<string> BranchInputs => _pinNames ?? (IReadOnlyList<string>)Array.Empty<string>();

    /// <summary>
    /// Set a branch-selecting graph input (see <see cref="BranchInputs"/>) on the host, for the runs that follow. Each value runs its own compiled
    /// graph (the chosen branch at top level, the weights shared), with no GPU read of the condition. A merged decoder: <c>false</c> for the prefill,
    /// <c>true</c> for the cached steps.
    /// </summary>
    public void SetInputValue(string name, bool value)
    {
        if (_pins == null || !_pins.ContainsKey(name))
            throw new ArgumentException($"'{name}' is not a branch-selecting input of this model (BranchInputs: [{string.Join(", ", BranchInputs)}]).", nameof(name));
        _pins[name] = value;
    }

    // A caller that passes a branch input as a TENSOR (the plain ONNX contract) still works: its value is read once and taken off the inputs.
    private Dictionary<string, Tensor> TakePinInputs(Dictionary<string, Tensor> inputs, float[]? values)
    {
        if (_pinNames == null) return inputs;
        Dictionary<string, Tensor>? rest = null;
        for (int i = 0; i < _pinNames.Count; i++)
        {
            if (!inputs.ContainsKey(_pinNames[i])) continue;
            rest ??= new Dictionary<string, Tensor>(inputs);
            rest.Remove(_pinNames[i]);
            if (values != null) _pins![_pinNames[i]] = values[i] != 0f;
        }
        return rest ?? inputs;
    }

    private Dictionary<string, Tensor> TakePinInputsSync(Dictionary<string, Tensor> inputs)
    {
        if (_pinNames == null || !_pinNames.Any(inputs.ContainsKey)) return inputs;
        var values = _pinNames.Select(p => inputs.TryGetValue(p, out var t) ? t.Data.SubView(0, 1).GetAsArray1D()[0] : 0f).ToArray();
        return TakePinInputs(inputs, values);
    }

    private async Task<Dictionary<string, Tensor>> TakePinInputsAsync(Dictionary<string, Tensor> inputs)
    {
        if (_pinNames == null || !_pinNames.Any(inputs.ContainsKey)) return inputs;
        var values = new float[_pinNames.Count];
        using var stage = _accelerator.Allocate1D<float>(1);   // only when a caller passes the condition as a tensor (SetInputValue needs none)
        for (int i = 0; i < _pinNames.Count; i++)
            if (inputs.TryGetValue(_pinNames[i], out var t))
            {
                stage.View.CopyFrom(t.Data.SubView(0, 1));
                values[i] = (await stage.CopyToHostAsync<float>(0, 1))[0];
            }
        return TakePinInputs(inputs, values);
    }

    private static bool ShapesEqual(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return false;
        return true;
    }

    /// <summary>
    /// Pick (or build) the executor whose compiled graph matches these input shapes. Returns the
    /// base executor when the inputs match the compile-time shapes (the common case: every shape-
    /// pinned/static model), or recompilation isn't wired. Otherwise returns a per-shape executor,
    /// recompiling + caching on first use of each distinct input-shape signature.
    /// </summary>
    private GraphExecutor ResolveExecutor(Dictionary<string, Tensor> inputs)
    {
        LastRecompileMs = 0; // set by RecompileForShapes on a cache miss; stays 0 for base/cached hits
        if (_recompileGraph == null) return _executor;

        // Match against the shapes the base graph was compiled for. If every supplied input matches
        // (or isn't a graph input), the base executor is already specialized for this call.
        bool differs = false;
        foreach (var (name, tensor) in inputs)
        {
            if (_compiled.CompiledInputShapes.TryGetValue(name, out var compiledShape)
                && !ShapesEqual(tensor.Shape, compiledShape))
            {
                differs = true;
                break;
            }
        }
        // a spliced If's branch values are part of what the base executor was compiled for
        string? pinsKey = _pins != null ? Onnx.IfSplice.Key(_pins) : null;
        if (pinsKey != null && pinsKey != _basePinsKey) differs = true;
        bool withPositions = _pastGraph != null && inputs.ContainsKey(DecodePositions);
        if (withPositions) differs = true;
        if (!differs) return _executor;

        var sig = string.Join("|", inputs.OrderBy(kv => kv.Key)
            .Select(kv => $"{kv.Key}:{string.Join(",", kv.Value.Shape)}"));
        if (pinsKey != null) sig += "|" + pinsKey;
        if (_shapeExecutors.TryGetValue(sig, out var cached))
        {
            _shapeExecutorLru.Remove(sig);
            _shapeExecutorLru.Add(sig);
            return cached;
        }

        var exec = withPositions ? CompileForShapes(_pastGraph!, _recompileConstSeed, _recompileFloatSeed, _pins, inputs) : RecompileForShapes(inputs);
        _shapeExecutors[sig] = exec;
        _shapeExecutorLru.Add(sig);
        // Bound GPU memory — each cached executor owns an intermediate buffer pool sized for its
        // sequence length. Evict the least-recently-used (the base executor is never in this cache).
        TrimExecutors(exec);
        return exec;
    }

    // the executors of parts that wait between two blocks (RunPartsTogetherAsync): a round can have more shapes than are kept
    private readonly HashSet<GraphExecutor> _executorsInUse = new();
    private void TrimExecutors(GraphExecutor? newest = null)
    {
        for (int i = 0; i < _shapeExecutorLru.Count && _shapeExecutorLru.Count > MaxShapeExecutors;)
        {
            string evict = _shapeExecutorLru[i]; var old = _shapeExecutors.GetValueOrDefault(evict);
            if (old != null && (_executorsInUse.Contains(old) || ReferenceEquals(old, newest))) { i++; continue; }
            _shapeExecutorLru.RemoveAt(i); if (old == null) continue;
            _shapeExecutors.Remove(evict); if (ReferenceEquals(_lastRunExecutor, old)) _lastRunExecutor = null; old.Dispose();
        }
    }

    /// <summary>
    /// Recompile <see cref="_recompileGraph"/> with the supplied input shapes pinned, and build an
    /// executor for it that SHARES this session's already-uploaded weights (no re-upload). The
    /// compiler clones the graph internally, so mutating the stored graph's input shapes here is
    /// safe and reused across recompiles.
    /// </summary>
    private GraphExecutor RecompileForShapes(Dictionary<string, Tensor> inputs) => CompileForShapes(_recompileGraph!, _recompileConstSeed, _recompileFloatSeed, _pins, inputs);

    // the same for any graph over this session's weights (the MTP block)
    private GraphExecutor CompileForShapes(ModelGraph graph, Dictionary<string, int[]>? constSeed, Dictionary<string, float[]>? floatSeed, IReadOnlyDictionary<string, bool>? pins, Dictionary<string, Tensor> inputs)
    {
        var recompileSw = System.Diagnostics.Stopwatch.StartNew();
        // Reset to the clean pre-fold constant seeds (the prior compile may have folded seq-specific
        // values onto the graph when optimization is off), then pin the actual input shapes.
        graph.ConstantData = constSeed != null ? new Dictionary<string, int[]>(constSeed) : new();
        graph.FloatConstantData = floatSeed != null ? new Dictionary<string, float[]>(floatSeed) : new();
        foreach (var inp in graph.Inputs)
            if (inputs.TryGetValue(inp.Name, out var t))
                inp.Shape = t.Shape.ToArray();

        var compiled = new GraphCompiler(_registry) { EnableOptimization = _recompileEnableOptimization }
            .Compile(pins != null ? Onnx.IfSplice.Resolve(graph, pins) : graph);   // a spliced If: this run's branch values
        // The recompiled executor must carry the SAME quantized byte-view map as the base executor:
        // quantized weights are session-lifetime GPU buffers (uploaded once at load), and without the
        // map every quantized MatMul/Gather silently falls back to the F32 path against a ShapeOnly
        // tensor's EMPTY view — a CUDA illegal memory access at the first quantized node. This was
        // the gemma4 multi-token (seq>1) fault: seq=1 matched the base compile shape and never
        // recompiled, so only recompiled (seq>1) executors faulted. 2026-06-12.
        // 🔴 THE SAME INTERMEDIATE POOL AS THE BASE EXECUTOR, and this is the difference between a model
        // that speaks faster than realtime and one that does not. Without it every recompile starts from
        // an EMPTY pool and re-allocates every intermediate from the device - and a model whose input
        // length changes on each call recompiles on each call, so it pays that every time.
        //
        // MEASURED on Kokoro in the demo's browser worker, the SAME sentence twice: a new shape cost
        // 1,491 device allocations and RTF 1.81x, the cache-hitting repeat cost 5 and RTF 0.75x. The pool
        // buckets by NextPowerOf2, so a 65-token run's buffers largely fit a 35-token one - there is
        // nothing shape-specific about them.
        //
        // ⚠️ Safe because these executors run one at a time (a session serialises its forwards) and every
        // Rent rebinds a name to the buffer it just handed out. The base executor keeps ownership: it
        // created the pool, it disposes it, and an evicted shape executor must not take it down with it.
        var exec = new GraphExecutor(_accelerator, compiled, _weights, floatSeed,
            quantizedWeights: _executor.QuantizedWeights, registry: _registry,
            sharedPool: _executor.Pool)
        {
            Format = _executor.Format,
            CacheShapeReadbacks = _cacheShapeReadbacks,
            ActivationDtype = _executor.ActivationDtype, // carry the activation precision to the recompiled executor
            // Carry the session's drain cadence too - see SyncIntervalNodesOverride.
            SyncIntervalNodesOverride = _syncIntervalNodesOverride,
            // ...and its deferred-release byte budget, for exactly the same reason. A variable-length
            // model recompiles on every new shape, which is precisely when the byte cap matters most.
            MaxPendingReleaseBytesOverride = _maxPendingReleaseBytesOverride,
        };
        recompileSw.Stop();
        LastRecompileMs = recompileSw.Elapsed.TotalMilliseconds;
        if (VerboseLogging)
            Console.WriteLine($"[InferenceSession] Recompiled for shapes [{string.Join("; ", inputs.Select(kv => $"{kv.Key}:[{string.Join(",", kv.Value.Shape)}]"))}] — {compiled.Nodes.Length} nodes in {LastRecompileMs:F0}ms");
        return exec;
    }

    /// <summary>
    /// Create an InferenceSession from pre-extracted model files.
    /// Loads graph JSON + weight manifest + weight blob from the given base path.
    /// </summary>
    /// <param name="onProgress">Optional progress callback: (stage, percent) where stage is
    /// "graph", "weights", "compile", "ready" and percent is 0-100.</param>
    public static async Task<InferenceSession> CreateAsync(
        Accelerator accelerator, HttpClient http, string basePath,
        Action<string, int>? onProgress = null)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        // Load graph
        onProgress?.Invoke("graph", 0);
        var graphJson = await http.GetStringAsync($"{basePath}/model_graph.json");
        var modelGraph = ModelGraph.FromJson(graphJson);
        onProgress?.Invoke("graph", 100);

        // Load weights
        onProgress?.Invoke("weights", 0);
        var weightLoader = new WeightLoader(accelerator, http);
        try { await weightLoader.LoadAsync(basePath, onProgress); } catch { weightLoader.Dispose(); throw; }
        onProgress?.Invoke("weights", 100);

        // Wasm/WebGL stage weights through the HOST, because a GPU->GPU SubView copy hits Wasm OOB and
        // WebGL peer-to-peer issues. Staging is still required; staging the WHOLE MODEL AT ONCE is not.
        //
        // ⚠️ This used to pre-fetch the entire master weight buffer into one float[] - the complete model
        // on the single-threaded WASM managed heap - and then use it only to slice out individual tensors,
        // plus a few hundred constants of <=64 elements each. MEASURED: it threw
        // "System.OutOfMemoryException at TypedArray.ReadBytes" loading SqueezeNet at the end of the 801-test
        // Wasm lane. It is the exact pattern the browser bulk-data rule exists to forbid: peak managed heap
        // scaled with MODEL SIZE, so it was a latent OOM for every larger model, not a lane flake.
        //
        // Each tensor is now read back on demand through the view overload, whose contract is a REAL partial
        // readback - only the view's byte range crosses the boundary (Wasm: a SharedArrayBuffer slice).
        // Peak managed heap becomes the LARGEST SINGLE TENSOR instead of the whole model.
        //
        // ⚠️ It must be the ArrayView overload. `CopyToHostAsync(buffer, offset, count)` reads the whole
        // buffer and then slices it on the host, which is the very thing being removed here.
        bool useCpuStaging = accelerator.AcceleratorType == AcceleratorType.Wasm ||
                             accelerator.AcceleratorType == AcceleratorType.WebGL;
        if (useCpuStaging)
            await accelerator.SynchronizeAsync();

        // Extract small constant values for shape inference AND runtime operator use.
        // Use ONE shared read buffer to avoid allocating hundreds of tiny GPU buffers.
        modelGraph.ConstantData ??= new Dictionary<string, int[]>();
        var constantFloatValues = new Dictionary<string, float[]>();
        {
            // Find max small tensor size, allocate one shared readback buffer
            int maxSmallElems = 0;
            foreach (var (name, shape) in modelGraph.Initializers)
            {
                int elems = TensorHelpers.ElementCount(shape);
                if (elems > 0 && elems <= 64 && weightLoader.TryGetView(name) != null)
                    maxSmallElems = Math.Max(maxSmallElems, elems);
            }

            if (maxSmallElems > 0)
            {
                using var readBuf = accelerator.Allocate1D<float>(maxSmallElems);
                foreach (var (name, shape) in modelGraph.Initializers)
                {
                    int elems = TensorHelpers.ElementCount(shape);
                    if (elems > 0 && elems <= 64)
                    {
                        var view = weightLoader.TryGetView(name);
                        if (view != null)
                        {
                            if (useCpuStaging)
                            {
                                // <=64 elements: at most 256 bytes cross the boundary per tensor.
                                var hostBuf = await view.Value.SubView(0, elems).CopyToHostAsync<float, Stride1D.Dense>();
                                constantFloatValues[name] = hostBuf;
                                // ⚠️ FloatConstantData TOO. ConstantData is int[] and truncates - a consumer that
                                // needs the exact value (strength reduction, Resize scale chains, an epsilon)
                                // must never be left with only the truncated copy. See GraphOptimizer.
                                modelGraph.ConstantData[name] = hostBuf.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                                modelGraph.FloatConstantData ??= new Dictionary<string, float[]>();
                                modelGraph.FloatConstantData[name] = hostBuf.ToArray();
                            }
                            else
                            {
                                // GPU→GPU copy via CopyFrom — uses native CopyBufferToBuffer on WebGPU.
                                // CopyFrom (GPU→GPU) works on ALL backends. Only CopyTo (GPU→CPU) throws
                                // on browser backends. CopyFrom is preferred over Scale(×1) here because
                                // it's a native GPU command with no kernel compilation overhead.
                                readBuf.View.SubView(0, elems).CopyFrom(view.Value.SubView(0, elems));
                                await accelerator.SynchronizeAsync();
                                var hostBuf = await readBuf.CopyToHostAsync<float>(0, elems);
                                constantFloatValues[name] = hostBuf;
                                // ⚠️ FloatConstantData TOO. ConstantData is int[] and truncates - a consumer that
                                // needs the exact value (strength reduction, Resize scale chains, an epsilon)
                                // must never be left with only the truncated copy. See GraphOptimizer.
                                modelGraph.ConstantData[name] = hostBuf.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                                modelGraph.FloatConstantData ??= new Dictionary<string, float[]>();
                                modelGraph.FloatConstantData[name] = hostBuf.ToArray();
                            }
                        }
                    }
                }
            }
        }

        // Compile graph
        await ShaderCacheStore.ImportOnceAsync(accelerator);   // compiling loads kernels (the BatchNorm fold): the stored shaders first (started before the parse)
        onProgress?.Invoke("compile", 0);
        var registry = new OperatorRegistry(accelerator);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        try
        {
        var compiler = new GraphCompiler(registry);
        var compiled = compiler.Compile(modelGraph);
        onProgress?.Invoke("compile", 100);

        // Create weight tensors from WeightLoader
        // Include both compiled initializer names AND all graph initializers
        // (Constant node outputs are stored as initializers by the extraction script)
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        var weights = new Dictionary<string, Tensor>();
        var allInitNames = new HashSet<string>(compiled.InitializerNames);
        foreach (var name in modelGraph.Initializers.Keys)
            allInitNames.Add(name);

        // Reuse pre-fetched CPU weights (already fetched before constant extraction)

        int loadedCount = 0;
        foreach (var name in allInitNames)
        {
            var view = weightLoader.TryGetView(name);
            if (view != null && weightLoader.Shapes.TryGetValue(name, out var shape))
            {
                // Copy each weight into its OWN buffer. WeightLoader uses a single
                // shared buffer with SubViews, but WebGPU doesn't allow binding the
                // same GPUBuffer to multiple storage slots in one kernel dispatch.
                int count = Tensors.TensorHelpers.ElementCount(shape);
                var ownBuf = accelerator.Allocate1D<float>(count);
                if (useCpuStaging)
                {
                    // Host staging, ONE TENSOR AT A TIME: only this tensor's bytes cross the boundary, and
                    // the array is collectable as soon as the upload completes.
                    var weightSlice = await view.Value.SubView(0, count).CopyToHostAsync<float, Stride1D.Dense>();
                    ownBuf.CopyFromCPU(weightSlice);
                }
                else
                {
                    // GPU→GPU copy via CopyFrom — native CopyBufferToBuffer on WebGPU,
                    // preferred over Scale(×1) (no kernel dispatch).
                    ownBuf.View.SubView(0, count).CopyFrom(view.Value.SubView(0, count));
                }
                weights[name] = new Tensor(ownBuf.View, shape, name);
                loadedCount++;
            }
        }
        // Log weight loading stats
        int missingCount = allInitNames.Count - loadedCount;
        if (VerboseLogging)
        {
            if (missingCount > 0)
            {
                var missing = allInitNames.Where(n => !weights.ContainsKey(n)).Take(5);
                if (VerboseLogging) Console.WriteLine($"[InferenceSession] WARNING: {missingCount} initializers not found in weights. First few: {string.Join(", ", missing)}");
            }
            if (VerboseLogging) Console.WriteLine($"[InferenceSession] Loaded {loadedCount}/{allInitNames.Count} weights, {compiled.Nodes.Length} nodes compiled");
        }

        // Create executor with pre-read constant values (avoids GPU→CPU readback during inference)
        // ⚠️ The registry MUST be passed: without it GraphExecutor._registry is null, so every operator
        // context has Registry == null, and SubgraphRunner.BuildExecutor bails immediately - which
        // silently disables ALL ONNX control flow (If/Loop/Scan) for every model loaded here. The
        // If then fell back to copying its CONDITION into the output.
        var executor = new GraphExecutor(accelerator, compiled, weights, constantFloatValues, registry: registry);
        onProgress?.Invoke("ready", 100);

        return new InferenceSession(accelerator, registry, compiled, executor, pool, weights)
        {
            ModelName = modelGraph.Name,
            // The weights are VIEWS into the loader's single buffer: the session owns it now. Nothing disposed it
            // before, so every session created here left the whole model's weights on the device (2026-10-03 audit).
            _ownedBuffers = new List<IDisposable> { weightLoader },
        };
        }
        catch
        {
            await FreeFailedLoadAsync(accelerator, registry, new IDisposable?[] { poolOnFailure, weightLoader });
            throw;
        }
    }

    /// <summary>
    /// Create an InferenceSession from a ModelGraph and pre-loaded weight tensors.
    /// For programmatic use without HTTP loading.
    /// </summary>
    public static InferenceSession Create(
        Accelerator accelerator, ModelGraph graph, Dictionary<string, Tensor> weights)
    {
        // Extract small constant values for shape inference (Reshape targets, etc.)
        // Only do sync CPU readback on desktop backends — browser backends require async.
        // Browser callers should use CreateAsync or CreateFromOnnxAsync instead.
        var constantFloatValues = new Dictionary<string, float[]>();
        bool canSyncCopy = accelerator.AcceleratorType != AcceleratorType.WebGPU
                        && accelerator.AcceleratorType != AcceleratorType.WebGL
                        && accelerator.AcceleratorType != AcceleratorType.Wasm;
        if (graph.ConstantData == null)
        {
            graph.ConstantData ??= new Dictionary<string, int[]>();
        }
        if (canSyncCopy)
        {
            foreach (var (name, shape) in graph.Initializers)
            {
                int elems = TensorHelpers.ElementCount(shape);
                if (elems > 0 && elems <= 64 && weights.TryGetValue(name, out var tensor))
                {
                    var hostBuf = new float[elems];
                    tensor.Data.SubView(0, elems).CopyToCPU(hostBuf);
                    accelerator.Synchronize();
                    constantFloatValues[name] = hostBuf;
                    // ⚠️ FloatConstantData TOO - see the note above; ConstantData is int[] and truncates.
                    graph.ConstantData[name] = hostBuf.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                    graph.FloatConstantData ??= new Dictionary<string, float[]>();
                    graph.FloatConstantData[name] = hostBuf.ToArray();
                }
            }
        }

        var registry = new OperatorRegistry(accelerator);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        try
        {
        var compiler = new GraphCompiler(registry);
        var compiled = compiler.Compile(graph);
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        // ⚠️ The registry MUST be passed: without it GraphExecutor._registry is null, so every operator
        // context has Registry == null, and SubgraphRunner.BuildExecutor bails immediately - which
        // silently disables ALL ONNX control flow (If/Loop/Scan) for every model loaded here. The
        // If then fell back to copying its CONDITION into the output.
        var executor = new GraphExecutor(accelerator, compiled, weights, constantFloatValues, registry: registry);
        return new InferenceSession(accelerator, registry, compiled, executor, pool, weights)
        {
            ModelName = graph.Name
        };
        }
        catch
        {
            try { poolOnFailure?.Dispose(); } catch { /* the build's own failure is the one to report */ }
            try { registry.Dispose(); } catch { }
            throw;
        }
    }

    /// <summary>
    /// Create an InferenceSession from any supported model file via HTTP.
    /// Auto-detects format from file extension (.onnx, .tflite) or magic bytes.
    /// </summary>
    /// <param name="inputShapes">Optional: override input shapes for models with dynamic dimensions.
    /// e.g. new Dictionary&lt;string, int[]&gt; { ["pixel_values"] = new[] { 1, 3, 518, 518 } }</param>
    public static async Task<InferenceSession> CreateFromFileAsync(
        Accelerator accelerator, HttpClient http, string modelUrl,
        Action<string, int>? onProgress = null,
        Dictionary<string, int[]>? inputShapes = null,
        bool enableOptimization = true)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        onProgress?.Invoke("download", 0);
        // browser: the bytes stay in JavaScript and the weights stream to the GPU (Hub.BrowserModelDownload); never the whole model in the .NET heap
        var jsStream = await Hub.BrowserModelDownload.TryOpenAsync(http, modelUrl, onProgress);
        if (jsStream != null)
        {
            onProgress?.Invoke("download", 100);
            return await FromOwnSourceAsync(jsStream, s => CreateFromStreamAsync(accelerator, s, onProgress, inputShapes, enableOptimization)).ConfigureAwait(false);
        }
        var bytes = await DownloadBytesChunkedAsync(http, modelUrl, onProgress);
        onProgress?.Invoke("download", 100);

        return CreateFromFile(accelerator, bytes, onProgress, inputShapes, enableOptimization);
    }

    /// <summary>
    /// Create an InferenceSession from raw model bytes.
    /// Auto-detects format from magic bytes: ONNX (protobuf) or TFLite (FlatBuffers).
    /// </summary>
    public static InferenceSession CreateFromFile(
        Accelerator accelerator, byte[] modelBytes,
        Action<string, int>? onProgress = null,
        Dictionary<string, int[]>? inputShapes = null,
        bool enableOptimization = true)
    {
        var format = DetectModelFormat(modelBytes);
        return format switch
        {
            ModelFormat.ONNX => CreateFromOnnx(accelerator, modelBytes, onProgress, inputShapes, enableOptimization),
            ModelFormat.TFLite => CreateFromTFLite(accelerator, modelBytes, onProgress),
            ModelFormat.GGUF => CreateFromGGUF(accelerator, modelBytes, onProgress),
            ModelFormat.SafeTensors => CreateFromSafeTensors(accelerator, modelBytes, onProgress),
            ModelFormat.PyTorch => CreateFromPyTorch(accelerator, modelBytes, onProgress),
            ModelFormat.CoreML => CreateFromCoreML(accelerator, modelBytes, onProgress),
            ModelFormat.TFGraphDef => CreateFromTFGraphDef(accelerator, modelBytes, onProgress, inputShapes == null ? null : new TensorFlow.TFGraphDefOptions { Inputs = inputShapes }),
            ModelFormat.TFSavedModel => CreateFromSavedModelAsync(accelerator, (path, _) => path == TensorFlow.TFSavedModel.FileName ? Task.FromResult<Stream>(new MemoryStream(modelBytes, false))
                : throw new NotSupportedException($"This saved_model.pb of TensorFlow keeps its weights in files beside it ('{path}' is the next one). Use InferenceSession.CreateFromSavedModelAsync, which opens them"), onProgress,
                new TensorFlow.TFSavedModelOptions { InputShapes = inputShapes }).GetAwaiter().GetResult(),
            _ => throw new NotSupportedException($"Unknown model format '{format}'. Supported: ONNX, TFLite, GGUF, SafeTensors, PyTorch, CoreML, TFGraphDef.")
        };
    }

    /// <summary>
    /// Bytes read to detect format from a stream — same prefix size as
    /// <see cref="Onnx.ModelInspectorHelper.InspectAsync"/>. Covers every magic-byte check without
    /// reading weight blobs.
    /// </summary>
    public const int StreamDetectPrefixBytes = 256;

    /// <summary>
    /// Largest model that may be drained into a managed <c>byte[]</c> when a format has no streaming
    /// create path yet (TFLite, SafeTensors, …). Larger files must wait for a format-specific stream
    /// loader — do NOT raise this to "fix" browser OOMs.
    /// </summary>
    public const long MaxByteArrayLoadFromStream = 256L * 1024 * 1024;

    /// <summary>
    /// Create an InferenceSession from a seekable model <see cref="Stream"/> — the browser path that
    /// matches what <see cref="Onnx.ModelInspectorHelper.InspectAsync"/> already does for inspection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Reads a short magic-byte prefix, detects the format, rewinds, then dispatches:
    /// </para>
    /// <list type="bullet">
    /// <item><see cref="ModelFormat.ONNX"/> → <see cref="CreateFromOnnxStreamAsync"/> (weights stream to GPU)</item>
    /// <item><see cref="ModelFormat.GGUF"/> → <see cref="CreateFromGGUFStreamAsync"/> (weights stream to GPU)</item>
    /// <item>Other inference formats → drain into <c>byte[]</c> then <see cref="CreateFromFile"/> when the
    /// file is at most <see cref="MaxByteArrayLoadFromStream"/> (those formats still lack a streaming
    /// create; the inspector already streams their headers). Larger files throw rather than OOM.</item>
    /// </list>
    /// <para>
    /// 🔴 Requires a <b>seekable</b> stream (OPFS / HubModelSource / MemoryStream / FileStream). ONNX and
    /// GGUF stream loaders seek to each weight; a forward-only HTTP body cannot be used here — cache it
    /// first (that is what <see cref="Hub.HubModelSource"/> does).
    /// </para>
    /// <para>
    /// 🔴 <b>Async-only I/O.</b> Detection and every format handler read exclusively via
    /// <see cref="Stream.ReadAsync(System.Memory{byte},CancellationToken)"/> — never sync
    /// <see cref="Stream.Read(byte[],int,int)"/>. That is mandatory for browser OPFS / Blob streams
    /// (<c>IJSReadStream</c> with <c>CanReadSync=false</c>): sync Read throws. <c>Seek</c> /
    /// <c>Position</c> are pointer math only on those streams (no I/O) and are safe. The ONNX/GGUF
    /// stream loaders already obey the same rule; this entry point must not break it at detect time.
    /// </para>
    /// </remarks>
    /// <param name="streamThreshold">Ignored (every ONNX weight streams, whatever its size); kept so existing calls compile.</param>
    public static async Task<InferenceSession> CreateFromStreamAsync(
        Accelerator accelerator, Stream stream,
        Action<string, int>? onProgress = null,
        Dictionary<string, int[]>? inputShapes = null,
        bool enableOptimization = true,
        int streamThreshold = 1024 * 1024,
        Stream? externalDataStream = null,
        CancellationToken ct = default,
        Action<Graph.ModelGraph>? prepareGraph = null,
        WeightStorage weightStorage = WeightStorage.Source)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        if (!stream.CanSeek)
            throw new ArgumentException(
                "CreateFromStreamAsync requires a seekable stream (format detection rewinds, and ONNX/GGUF "
                + "stream loaders seek to each weight). Use HubModelSource.OpenAsync / OPFS / MemoryStream / "
                + "FileStream — not a one-shot HTTP response body.", nameof(stream));

        onProgress?.Invoke("detect", 0);
        var format = await DetectModelFormatAsync(stream, ct).ConfigureAwait(false);
        onProgress?.Invoke("detect", 100);

        // Detection leaves Position at 0 when the stream is seekable (DetectModelFormatAsync rewinds).
        if (stream.Position != 0)
            stream.Seek(0, SeekOrigin.Begin);

        return format switch
        {
            ModelFormat.ONNX => await CreateFromOnnxStreamAsync(
                accelerator, stream, onProgress, inputShapes, enableOptimization, streamThreshold,
                externalDataStream, ct, prepareGraph, weightStorage).ConfigureAwait(false),

            ModelFormat.GGUF => await CreateFromGGUFStreamAsync(
                accelerator, stream, onProgress, ct).ConfigureAwait(false),

            ModelFormat.TFLite => await CreateFromTFLiteStreamAsync(accelerator, stream, onProgress, ct).ConfigureAwait(false),

            ModelFormat.SafeTensors or ModelFormat.PyTorch
                or ModelFormat.CoreML or ModelFormat.TFGraphDef or ModelFormat.TFSavedModel
                => await CreateFromFileAfterDrainAsync(
                    accelerator, stream, format, onProgress, inputShapes, enableOptimization, ct)
                    .ConfigureAwait(false),

            _ => throw new NotSupportedException(
                $"Streaming load does not support format '{format}'. Supported for auto-detect create: "
                + "ONNX, GGUF, TFLite (streamed), and SafeTensors / PyTorch / CoreML / TFGraphDef "
                + $"(drained when ≤ {MaxByteArrayLoadFromStream / (1024 * 1024)} MB)."),
        };
    }

    /// <summary>
    /// Detect model format from a stream by reading at most <see cref="StreamDetectPrefixBytes"/> —
    /// never the weight section. Rewinds a seekable stream to its start afterward.
    /// </summary>
    /// <remarks>
    /// Same contract as the Model Inspector: SafeTensors is probed prefix-tolerantly (a short buffer
    /// would otherwise fail <see cref="DetectModelFormat"/>'s header-size check and mis-detect).
    /// Prefix bytes are fetched with <see cref="Stream.ReadAsync(System.Memory{byte},CancellationToken)"/>
    /// only — safe on OPFS / Blob (<c>IJSReadStream</c>) where sync Read throws. Rewind uses Seek/
    /// Position (pointer math on those streams, not I/O).
    /// </remarks>
    public static async Task<ModelFormat> DetectModelFormatAsync(Stream stream, CancellationToken ct = default)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));

        long start = 0;
        if (stream.CanSeek)
            start = stream.Position;

        var prefix = new byte[StreamDetectPrefixBytes];
        // ReadAsync only — OPFS/Blob IJSReadStream rejects sync Stream.Read.
        int prefixLen = await ReadUpToAsync(stream, prefix, 0, prefix.Length, ct).ConfigureAwait(false);

        ModelFormat format;
        if (IsSafeTensorsPrefix(prefix, prefixLen))
            format = ModelFormat.SafeTensors;
        else
        {
            var detectBuf = prefixLen == prefix.Length ? prefix : prefix.AsSpan(0, prefixLen).ToArray();
            format = DetectModelFormat(detectBuf);
        }

        if (stream.CanSeek)
            stream.Seek(start, SeekOrigin.Begin); // pointer math on BlobStream/OPFS — not a sync read
        else if (prefixLen > 0)
            throw new NotSupportedException(
                "DetectModelFormatAsync consumed a prefix from a non-seekable stream and cannot rewind. "
                + "Pass a seekable stream (HubModelSource / OPFS / MemoryStream).");

        return format;
    }

    private static async Task<InferenceSession> CreateFromFileAfterDrainAsync(
        Accelerator accelerator, Stream stream, ModelFormat format,
        Action<string, int>? onProgress,
        Dictionary<string, int[]>? inputShapes,
        bool enableOptimization,
        CancellationToken ct)
    {
        long len = stream.CanSeek ? stream.Length - stream.Position : -1;
        if (len < 0)
            throw new NotSupportedException(
                $"{format} streaming create is not implemented yet, and the stream length is unknown so "
                + "it cannot be drained safely. Cache the file (HubModelSource) or use CreateFrom"
                + $"{format}(byte[]) for small models.");
        if (len > MaxByteArrayLoadFromStream)
            throw new NotSupportedException(
                $"{format} is {len:N0} bytes — streaming create for this format is not implemented yet, "
                + $"and draining more than {MaxByteArrayLoadFromStream / (1024 * 1024)} MB into a managed "
                + "byte[] is refused (browser WASM OOM). Use CreateFromOnnxStreamAsync / "
                + "CreateFromGGUFStreamAsync for large models, or wait for a streaming loader for "
                + $"{format}.");

        onProgress?.Invoke("download", 0);
        var bytes = new byte[len];
        int read = 0;
        while (read < bytes.Length)
        {
            // ReadAsync only — same OPFS/Blob constraint as DetectModelFormatAsync.
            int n = await stream.ReadAsync(bytes.AsMemory(read, bytes.Length - read), ct).ConfigureAwait(false);
            if (n == 0)
                throw new EndOfStreamException($"Expected {bytes.Length} bytes for {format}, got {read}.");
            read += n;
        }
        onProgress?.Invoke("download", 100);
        return CreateFromFile(accelerator, bytes, onProgress, inputShapes, enableOptimization);
    }

    /// <summary>A constant the graph gives a shape and the file no values is 0. Only a few numbers can be meant: the shape alone would otherwise take any amount of memory.</summary>
    internal static float[] NoValues(string name, int count) => count <= 64 ? new float[count] : throw new InvalidDataException($"ONNX: '{name}' has no values for {count:N0} places");

    private static bool IsSafeTensorsPrefix(byte[] prefix, int prefixLen)
    {
        // Mirror ModelInspectorHelper: headerSize as uint64 + '{' — do NOT require headerSize <
        // buffer.Length (that is what made short prefixes fail DetectModelFormat for large ST files).
        if (prefixLen < 9) return false;
        long headerSize = BitConverter.ToInt64(prefix, 0);
        if (headerSize < 2 || headerSize > 100_000_000L) return false;
        return prefix[8] == (byte)'{';
    }

    /// <summary>
    /// Fill <paramref name="buffer"/> using <see cref="Stream.ReadAsync(System.Memory{byte},CancellationToken)"/>
    /// only — never sync <see cref="Stream.Read(byte[],int,int)"/>. OPFS / Blob (<c>IJSReadStream</c>)
    /// throw on sync Read in the browser Window scope.
    /// </summary>
    private static async Task<int> ReadUpToAsync(Stream stream, byte[] buffer, int offset, int count, CancellationToken ct)
    {
        int total = 0;
        while (total < count)
        {
            int n = await stream.ReadAsync(buffer.AsMemory(offset + total, count - total), ct).ConfigureAwait(false);
            if (n == 0) break;
            total += n;
        }
        return total;
    }

    /// <summary>Detect model format from magic bytes.</summary>
    public static ModelFormat DetectModelFormat(byte[] data)
    {
        if (data.Length < 4) return ModelFormat.Unknown;

        // GGUF: bytes 0-3 = "GGUF"
        if (data[0] == 'G' && data[1] == 'G' && data[2] == 'U' && data[3] == 'F')
            return ModelFormat.GGUF;

        // TFLite: bytes 4-7 = "TFL3" (FlatBuffers file identifier)
        if (data.Length > 7 && data[4] == 'T' && data[5] == 'F' && data[6] == 'L' && data[7] == '3')
            return ModelFormat.TFLite;

        // ONNX: starts with protobuf varint field tag (typically 0x08 for field 1, varint type)
        // More reliable: check for the "onnx" or "pytorch" producer string within first 64 bytes.
        if (TensorFlow.TFSavedModel.StartsLike(data)) return ModelFormat.TFSavedModel;
        // Bound is data.Length - 3 (not - 4): the last valid 4-byte window [i..i+3] starts at
        // data.Length - 4, so the loop must allow i == data.Length - 4 (i.e. i < data.Length - 3).
        // The old "- 4" bound skipped that final window, so an "onnx" string sitting exactly at
        // offset 4 of a minimal 8-byte buffer was never scanned and the bytes fell through to the
        // 0x08 protobuf fallback (mis-detected as CoreML version 7).
        // CASE-INSENSITIVE: the producer string is whatever the exporter wrote. Microsoft's own onnxscript writes
        // "OnnxScript" (capital O), which the old exact-case match missed, so every onnxscript export (the Parakeet
        // log-mel preprocessor, nemo128.onnx) fell through to the 0x08 fallback and was parsed as CoreML.
        // (data[i] | 0x20) lower-cases an ASCII letter.
        for (int i = 0; i < Math.Min(64, data.Length - 3); i++)
        {
            if ((data[i] | 0x20) == 'o' && (data[i + 1] | 0x20) == 'n' && (data[i + 2] | 0x20) == 'n' && (data[i + 3] | 0x20) == 'x')
                return ModelFormat.ONNX;
            if ((data[i] | 0x20) == 'p' && (data[i + 1] | 0x20) == 'y' && (data[i + 2] | 0x20) == 't' && (data[i + 3] | 0x20) == 'o')
                return ModelFormat.ONNX; // pytorch producer
        }

        // glTF binary: "glTF" magic (0x46546C67)
        if (data[0] == 0x67 && data[1] == 0x6C && data[2] == 0x54 && data[3] == 0x46)
            return ModelFormat.GLTF;

        // SPZ: gzip header (0x1F 0x8B) — decompress and check for SPZ magic
        if (data[0] == 0x1F && data[1] == 0x8B && Formats.SPZParser.IsValidSPZ(data))
            return ModelFormat.SPZ;

        // PLY: starts with "ply\n"
        if (data[0] == 'p' && data[1] == 'l' && data[2] == 'y' && (data[3] == '\n' || data[3] == '\r'))
            return ModelFormat.PLY;

        // OBJ: starts with "# " (comment) or "v " (vertex) or "o " (object)
        if ((data[0] == '#' && data[1] == ' ') || (data[0] == 'v' && data[1] == ' ') || (data[0] == 'o' && data[1] == ' '))
            return ModelFormat.OBJ;

        // PyTorch: ZIP archive (PK header)
        if (PyTorch.PyTorchLoader.IsPyTorchCheckpoint(data))
            return ModelFormat.PyTorch;

        // SafeTensors: starts with uint64 header size, then '{'
        if (SafeTensors.SafeTensorsParser.IsSafeTensors(data))
            return ModelFormat.SafeTensors;

        // Fallback: if first byte is a protobuf field tag (0x08, 0x0A, etc.)
        // Could be ONNX, TF GraphDef, or CoreML — differentiate by structure
        if (data[0] == 0x08 || data[0] == 0x0A)
        {
            // CoreML: field 1 (specificationVersion) is varint tag 0x08, version in range 1-10
            if (CoreML.CoreMLParser.IsCoreML(data))
                return ModelFormat.CoreML;

            // a TensorFlow graph starts with a node, which has a name and an operator
            if (TensorFlow.TFGraphDefParser.StartsWithNode(data)) return ModelFormat.TFGraphDef;
            return ModelFormat.ONNX;
        }

        return ModelFormat.Unknown;
    }

    /// <summary>
    /// Create an InferenceSession from a HuggingFace Hub model with OPFS caching.
    /// Downloads the model on first call; subsequent calls load instantly from cache.
    /// <code>
    /// var hub = new ModelHub(js);
    /// var session = await InferenceSession.CreateFromHuggingFaceAsync(
    ///     accelerator, hub, "onnx-community/squeezenet1.1-7", "model.onnx");
    /// </code>
    /// </summary>
    /// <param name="accelerator">GPU accelerator to compile kernels on</param>
    /// <param name="hub">ModelHub instance (provides OPFS caching)</param>
    /// <param name="repoId">HuggingFace repository ID (e.g., "onnx-community/squeezenet1.1-7")</param>
    /// <param name="filename">File path within the repo (e.g., "model.onnx" or "onnx/model.onnx")</param>
    /// <param name="revision">Git revision (default: "main")</param>
    /// <param name="onProgress">Progress callback: (stage, percent)</param>
    /// <param name="inputShapes">Optional: override input shapes for models with dynamic dimensions</param>
    public static async Task<InferenceSession> CreateFromHuggingFaceAsync(
        Accelerator accelerator, Hub.ModelHub hub,
        string repoId, string filename, string revision = "main",
        Action<string, int>? onProgress = null,
        Dictionary<string, int[]>? inputShapes = null,
        HttpClient? http = null)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        _ = http;   // kept for signature compatibility; delivery no longer needs a separate HTTP client

        // ⚠️ BREAKING (2026-09-14): this used to take a WebTorrentClient and prefer a lazy-hash torrent.
        // Model delivery no longer depends on WebTorrent at all - ML does not reference it - so the torrent
        // branch is gone. For P2P delivery, reference SpawnDev.ILGPU.ML.WebTorrent and pass its
        // HubModelStream (an IModelSource) to a pipeline, or open the stream yourself and call
        // CreateFromStreamAsync (auto-detect) or CreateFromOnnxStreamAsync when you know it is ONNX.
        //
        // PREFER the streaming path: hub.OpenStreamAsync hands back an OPFS stream, which is an
        // IJSReadStream - so the graph structure is parsed from the stream and each weight is seeked to and
        // uploaded JS->GPU without the model ever landing on the .NET/WASM managed heap. hub.LoadAsync below
        // returns the whole file as a byte[]; for a 300 MB+ model that is the "bulk bytes stay in JS" rule
        // broken on every browser load, and it is what made loads OOM under memory pressure.
        //
        // External-data models (weights in a sibling .onnx_data file) still take the byte[] path: resolving
        // those needs the parsed model plus a second file, which the block below already handles.
        //
        // Auto-detect via CreateFromStreamAsync so a .gguf / .tflite opened through this helper still works —
        // the old path always called CreateFromOnnxStreamAsync and could only load ONNX.
#pragma warning disable CS0618 // the documented ModelHub fallback above - obsolete on purpose, kept working
        var hubStream = await hub.OpenStreamAsync(repoId, filename, revision).ConfigureAwait(false);
        if (hubStream != null)
        {
            bool keepHubStream = false;
            try
            {
                var streamFormat = await DetectModelFormatAsync(hubStream, CancellationToken.None).ConfigureAwait(false);
                if (streamFormat == ModelFormat.ONNX)
                {
                    // ONNX may declare external data — probe structure only, then either stream the single
                    // file or fall through to the byte[] + .onnx_data path below.
                    var probe = await Onnx.OnnxParser.ParseFromStreamAsync(hubStream, 1024 * 1024).ConfigureAwait(false);
                    if (!Onnx.OnnxLoader.HasExternalData(probe))
                    {
                        hubStream.Position = 0;
                        onProgress?.Invoke("download", 100);
                        return await CreateFromStreamAsync(accelerator, hubStream, onProgress, inputShapes)
                            .ConfigureAwait(false);
                    }
                    // External data: stream the weights file too (audit V2, 2026-11-30). This used to fall through to the byte[] path below, which
                    // loaded the model AND its whole .onnx_data file onto the managed heap. Only if the data file cannot be opened as a stream does
                    // it still fall through.
                    var dataStream = await hub.OpenStreamAsync(repoId, ExternalDataFileName(probe, filename), revision).ConfigureAwait(false);
                    if (dataStream != null)
                    {
                        await using (dataStream)
                        {
                            hubStream.Position = 0;
                            onProgress?.Invoke("download", 100);
                            return await CreateFromOnnxStreamAsync(accelerator, hubStream, onProgress, inputShapes, externalDataStream: dataStream)
                                .ConfigureAwait(false);
                        }
                    }
                }
                else
                {
                    hubStream.Position = 0;
                    onProgress?.Invoke("download", 100);
                    var fromHub = await CreateFromStreamAsync(accelerator, hubStream, onProgress, inputShapes)
                        .ConfigureAwait(false);
                    keepHubStream = fromHub.KeepSource(hubStream);
                    return fromHub;
                }
            }
            finally { if (!keepHubStream) await hubStream.DisposeAsync().ConfigureAwait(false); }
        }

        onProgress?.Invoke("download", 0);
        var bytes = await hub.LoadAsync(repoId, filename, revision);
        onProgress?.Invoke("download", 100);

        // Check if this ONNX model uses external data format
        byte[]? externalData = null;
        var format = DetectModelFormat(bytes);
        if (format == ModelFormat.ONNX)
        {
            // Quick parse to check for external data — lightweight since we only scan initializer headers
            var quickParse = Onnx.OnnxParser.Parse(bytes, zeroCopyThreshold: 1024 * 1024);
            if (Onnx.OnnxLoader.HasExternalData(quickParse))
            {
                // Download the external data file (typically model.onnx_data)
                var dataFilename = ExternalDataFileName(quickParse, filename);
                onProgress?.Invoke("download_data", 0);
                externalData = await hub.LoadAsync(repoId, dataFilename, revision);
                onProgress?.Invoke("download_data", 100);

                // Resolve external data in the already-parsed model
                Onnx.OnnxLoader.ResolveExternalData(quickParse, externalData);
                externalData = null; // Free memory — data is now in the tensors

                // Use the already-parsed model directly to avoid re-parsing
                return CreateFromOnnxParsed(accelerator, quickParse, onProgress, inputShapes);
            }
        }

        return CreateFromFile(accelerator, bytes, onProgress, inputShapes);
#pragma warning restore CS0618
    }

    /// <summary>The external-data file of an ONNX model: its first external initializer's "location", relative to the model file; else
    /// "&lt;model file&gt;_data" (model.onnx -&gt; model.onnx_data).</summary>
    private static string ExternalDataFileName(Onnx.OnnxModelProto model, string filename)
    {
        var firstExtInit = model.Graph.Initializers.FirstOrDefault(i => i.DataLocation == 1 && i.ExternalData != null);
        if (firstExtInit?.ExternalData?.TryGetValue("location", out var loc) == true && !string.IsNullOrEmpty(loc))
        {
            var dir = filename.Contains('/') ? filename[..filename.LastIndexOf('/')] + "/" : "";
            return dir + loc;
        }
        return filename + "_data";
    }

    /// <summary>
    /// Create an InferenceSession directly from a .onnx file loaded via HTTP.
    /// No Python extraction step needed — uses the native ONNX protobuf parser.
    /// </summary>
    public static async Task<InferenceSession> CreateFromOnnxAsync(
        Accelerator accelerator, HttpClient http, string onnxUrl,
        Action<string, int>? onProgress = null)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        onProgress?.Invoke("download", 0);
        // browser: the bytes stay in JavaScript and the weights stream to the GPU (Hub.BrowserModelDownload); never the whole model in the .NET heap
        var jsStream = await Hub.BrowserModelDownload.TryOpenAsync(http, onnxUrl, onProgress);
        if (jsStream != null)
        {
            onProgress?.Invoke("download", 100);
            return await FromOwnSourceAsync(jsStream, s => CreateFromStreamAsync(accelerator, s, onProgress)).ConfigureAwait(false);
        }
        var onnxBytes = await DownloadBytesChunkedAsync(http, onnxUrl, onProgress);
        onProgress?.Invoke("download", 100);

        return CreateFromOnnx(accelerator, onnxBytes, onProgress);
    }

    /// <summary>
    /// Apply caller-supplied input shape overrides, REFUSING any whose rank disagrees with the model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// 🔴 A RANK MISMATCH HERE IS SILENT, AND FATAL HUNDREDS OF NODES LATER. <c>inputShapes</c> exists to
    /// pin dynamic DIMENSIONS; it was never meant to change an input's RANK, and nothing checked. Dims are
    /// matched positionally, so a shape of the wrong rank feeds every value to the wrong axis and the model
    /// keeps running - until some unrelated operator finds two shapes that will not broadcast.
    /// </para>
    /// <para>
    /// ⚠️ MEASURED 2026-09-08. DAv3-Small declares
    /// <c>pixel_values: [batch_size, num_images, 3, height, width]</c> and four DA3 tests passed
    /// <c>[1, 3, 224, 224]</c>. <c>num_images</c> therefore received the CHANNEL COUNT, 3, and every
    /// downstream shape carried it: the visible failure was
    /// <c>Shapes [3,257,384] and [1,593,384] are not broadcastable</c> inside a position-embedding Add -
    /// 12 failures across all six backends, read for months as a decoder-head reassemble bug whose
    /// signature "batch=2304" is the same 3 (2304 = 3 x 768).
    /// </para>
    /// <para>
    /// Only the RANK is compared, never the values: pinning a symbolic dim to a concrete size is the entire
    /// point of this parameter, and the loader already stores unknown dims as 1 while keeping the rank. An
    /// input the model does not declare a shape for is left alone.
    /// </para>
    /// </remarks>
    private static void ApplyInputShapeOverrides(
        Onnx.OnnxModelInfo modelInfo, Dictionary<string, int[]>? inputShapes)
    {
        if (inputShapes == null) return;
        foreach (var (name, shape) in inputShapes)
        {
            if (shape is { Length: > 0 }
                && modelInfo.ValueShapes.TryGetValue(name, out var declared)
                && declared is { Length: > 0 }
                && declared.Length != shape.Length)
            {
                throw new ArgumentException(
                    $"inputShapes['{name}'] is rank {shape.Length} ([{string.Join(",", shape)}]) but the model "
                  + $"declares rank {declared.Length} ([{string.Join(",", declared)}]). inputShapes pins dynamic "
                  + "DIMENSIONS - it cannot change an input's RANK. Dims are matched positionally, so a shape "
                  + "of the wrong rank silently feeds each value to the wrong axis and fails much later in an "
                  + "unrelated operator. Pass a shape with the model's own rank.",
                    nameof(inputShapes));
            }
            modelInfo.ValueShapes[name] = shape;
        }
    }

    /// <summary>
    /// Create an InferenceSession directly from raw .onnx bytes.
    /// No Python extraction step needed — uses the native ONNX protobuf parser.
    /// </summary>
    /// <param name="inputShapes">Optional: override input shapes for models with dynamic dimensions.
    /// Pins dynamic DIMENSIONS only - a shape whose RANK differs from the model's is refused, loudly.</param>
    /// <param name="externalData">Optional: raw bytes of the external data file (model.onnx_data)
    /// for models that store weights in a separate file.</param>
    /// <param name="prepareGraph">
    /// Optional: adjust the parsed graph AFTER it is built and BEFORE it is compiled.
    /// </param>
    /// <remarks>
    /// ⭐ THE POINT IS TRUNCATION. A caller that can do part of a graph better than the GPU can - a
    /// post-processing tail that is a handful of scalar corrections, say - has no way to say so once the
    /// graph is compiled. Rewiring <see cref="Graph.ModelGraph.Outputs"/> here lets dead-node elimination
    /// drop everything downstream, so those nodes are never dispatched and, more importantly, never force
    /// the host readbacks that operators like NonZero/ScatterND require.
    /// ⚠️ The callback sees the graph BEFORE optimization, so anything it changes is subject to the same
    /// passes as the rest. It must leave the graph valid; nothing here re-validates it.
    /// </remarks>
    public static InferenceSession CreateFromOnnx(
        Accelerator accelerator, byte[] onnxBytes,
        Action<string, int>? onProgress = null,
        Dictionary<string, int[]>? inputShapes = null,
        bool enableOptimization = true,
        byte[]? externalData = null,
        Action<Graph.ModelGraph>? prepareGraph = null)
    {
        // Single-parse architecture: parse ONNX protobuf ONCE with zero-copy for large tensors.
        // The parsed model is kept in memory — graph info extracted for compilation,
        // then tensors streamed to GPU from the same parsed result.
        // Avoids scanning 652MB of protobuf twice (was the GPT-2 bottleneck).
        onProgress?.Invoke("parse", 0);
        var parsedModel = Onnx.OnnxParser.Parse(onnxBytes, zeroCopyThreshold: 1024 * 1024);
        Onnx.IfSplice.SpliceInputConditionedIfs(parsedModel.Graph);   // an If on a graph input (merged decoder) -> both branches at top level

        // Resolve external data if provided (models with separate weight files)
        if (externalData != null && Onnx.OnnxLoader.HasExternalData(parsedModel))
            Onnx.OnnxLoader.ResolveExternalData(parsedModel, externalData);

        var modelInfo = Onnx.OnnxLoader.ExtractModelInfoFromParsed(parsedModel);
        var cpuSmallWeights = new Dictionary<string, float[]>();
        foreach (var init in parsedModel.Graph.Initializers)
        {
            if (init.DataLocation == 1) continue;
            if (init.ElementCount <= 64)
                cpuSmallWeights[init.Name] = init.ToFloatArray();
        }
        foreach (var node in parsedModel.Graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Count > 0)
            {
                var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                if (valueAttr != null)
                {
                    if (valueAttr.T != null && valueAttr.T.ElementCount <= 64)
                        cpuSmallWeights[node.Outputs[0]] = valueAttr.T.ToFloatArray();
                    else if (valueAttr.T == null)
                    {
                        if (valueAttr.F != 0 || valueAttr.I != 0)
                            cpuSmallWeights[node.Outputs[0]] = new[] { valueAttr.F != 0 ? valueAttr.F : (float)valueAttr.I };
                    }
                }
            }
        }
        onProgress?.Invoke("parse", 100);

        // Apply input shape overrides (for models with dynamic dimensions)
        ApplyInputShapeOverrides(modelInfo, inputShapes);

        // Convert OnnxModelInfo → ModelGraph
        ModelGraph graph;
        try { graph = ConvertToModelGraph(modelInfo); }
        catch (Exception ex) { throw new InvalidOperationException($"ConvertToModelGraph failed: {ex.GetType().Name}: {ex.Message}", ex); }

        // Extract small constant values — data is already on CPU (from pass 1), no readback needed
        graph.ConstantData ??= new Dictionary<string, int[]>();
        var constantFloatValues = new Dictionary<string, float[]>();
        foreach (var (name, shape) in graph.Initializers)
        {
            int elems = TensorHelpers.ElementCount(shape);
            if (elems > 0 && elems <= 64 && cpuSmallWeights.TryGetValue(name, out var data))
            {
                constantFloatValues[name] = data;
                // Populate ConstantData and FloatConstantData for ALL small constants
                // (matching the 64-element cpuSmallWeights threshold). The old ≤16 limit
                // broke Upsample/Resize shape inference: scales computed via
                // Shape→Gather→Mul→Floor→Concat need FloatConstantData at every step.
                graph.ConstantData[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                graph.FloatConstantData ??= new Dictionary<string, float[]>();
                graph.FloatConstantData[name] = data.ToArray();
            }
        }

        // Pre-extract Pad node pads tensors so GraphExecutor never falls back to GPU readback at execute time.
        PreExtractPads(parsedModel, cpuSmallWeights, constantFloatValues, graph);

        // ⚠️ AFTER the constant seeding, not before: a caller adjusting the graph almost always needs to
        // READ a constant to decide (which initializer feeds what, what a scale is), and before this
        // point FloatConstantData is still empty.
        prepareGraph?.Invoke(graph);

        // Compile graph
        onProgress?.Invoke("compile", 0);
        var registry = new OperatorRegistry(accelerator);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        try
        {
        // Snapshot the CLEAN constant seeds before Compile folds seq-specific values onto the graph
        // (with optimization off, folding mutates `graph` directly). Used for dynamic-shape recompile.
        var _constSeed = graph.ConstantData != null ? new Dictionary<string, int[]>(graph.ConstantData) : null;
        var _floatSeed = graph.FloatConstantData != null ? new Dictionary<string, float[]>(graph.FloatConstantData) : null;
        var (compiled, loadView, pinNames) = CompileForLoad(registry, graph, enableOptimization);   // loadView: every branch variant (IfSplice)
        onProgress?.Invoke("compile", 100);

        // Pass 2: Stream weights to GPU — one tensor at a time, minimal CPU peak.
        // Re-enumerate the ONNX weight stream. Each tensor is uploaded to GPU immediately,
        // then the CPU float[] goes out of scope and can be collected.
        // GC between passes: free Pass 1 intermediates (cpuSmallWeights, modelInfo, etc.)
        // to maximize headroom for large tensor raw data in Pass 2.
        // Critical for browser WASM where 652MB onnxBytes + 147MB tensor = OOM without GC.
        cpuSmallWeights = null;
        GC.Collect();
        GC.WaitForPendingFinalizers();

        onProgress?.Invoke("upload", 0);
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        var packedWeights = registry.PackedWeights = Graph.PackedWeights.For(accelerator, loadView.Nodes, compiled.OutputNames, parsedModel.Graph.Initializers);   // weights of a few bits stay as they are in the file
        var gpuWeights = new Dictionary<string, Tensor>();
        int loaded = 0;

        // Stream weights to GPU from the already-parsed model (no second parse).
        // Small tensors: standard float[] path. Large tensors (>1M elements): chunked upload
        // via AllocatePermanentChunked — 1MB chunks, never allocates full float[] (fixes GPT-2 OOM).
        foreach (var (name, tensor) in Onnx.OnnxLoader.StreamTensorsFromParsed(parsedModel))
        {
            if (graph.Initializers.TryGetValue(name, out var shape))
            {
                int expectedElems = TensorHelpers.ElementCount(shape);
                if (packedWeights?.Takes(name) == true) { packedWeights.Add(tensor, name); gpuWeights[name] = Tensor.ShapeOnly(shape, name); }      // stays as it is in the file
                else if (tensor.ElementCount == 0 && expectedElems > 0)
                    gpuWeights[name] = pool.AllocatePermanent(NoValues(name, expectedElems), shape, name);
                else
                    gpuWeights[name] = pool.AllocatePermanentChunked(tensor, shape, name);
                loaded++;
            }
        }
        // Create tensors for optimizer-folded constants that aren't in the weight dictionary.
        // The optimizer adds these as initializers but they have no weight data — fill from ConstantData/FloatConstantData.
        foreach (var name in loadView.InitializerNames)
        {
            if (gpuWeights.ContainsKey(name)) continue;
            if (constantFloatValues.TryGetValue(name, out var fData))
            {
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fData.Length };
                gpuWeights[name] = pool.AllocatePermanent(fData, shape, name);
                loaded++;
            }
            else if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var fcdData))
            {
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fcdData.Length };
                gpuWeights[name] = pool.AllocatePermanent(fcdData, shape, name);
                loaded++;
            }
            else if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var iData))
            {
                var fVals = iData.Select(v => (float)v).ToArray();
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fVals.Length };
                gpuWeights[name] = pool.AllocatePermanent(fVals, shape, name);
                loaded++;
            }
        }
        onProgress?.Invoke("upload", 100);

        if (VerboseLogging) Console.WriteLine($"[InferenceSession] ONNX: {modelInfo.Name}, {compiled.Nodes.Length} nodes, {loaded} weights uploaded");

        var executor = new GraphExecutor(accelerator, compiled, gpuWeights, constantFloatValues, registry: registry);
        onProgress?.Invoke("ready", 100);

        var session = new InferenceSession(accelerator, registry, compiled, executor, pool, gpuWeights)
        {
            ModelName = modelInfo.Name
        };
        // Enable dynamic-shape recompilation: a later Run at a different input shape (e.g. a growing
        // decode sequence) recompiles the graph at that shape rather than mis-sizing buffers.
        session.EnableShapeRecompilation(graph, _constSeed, _floatSeed, enableOptimization);
        session.InitPins(pinNames);
        return session;
        }
        catch
        {
            try { poolOnFailure?.Dispose(); } catch { /* the build's own failure is the one to report */ }
            try { registry.Dispose(); } catch { }
            throw;
        }
    }

    /// <summary>
    /// Create an InferenceSession from an already-parsed ONNX model.
    /// Used when external data has been resolved in-place before compilation.
    /// </summary>
    private static InferenceSession CreateFromOnnxParsed(
        Accelerator accelerator, Onnx.OnnxModelProto parsedModel,
        Action<string, int>? onProgress = null,
        Dictionary<string, int[]>? inputShapes = null,
        bool enableOptimization = true)
    {
        onProgress?.Invoke("parse", 0);
        Onnx.IfSplice.SpliceInputConditionedIfs(parsedModel.Graph);   // an If on a graph input (merged decoder) -> both branches at top level
        var modelInfo = Onnx.OnnxLoader.ExtractModelInfoFromParsed(parsedModel);
        var cpuSmallWeights = new Dictionary<string, float[]>();
        foreach (var init in parsedModel.Graph.Initializers)
        {
            if (init.DataLocation == 1) continue;
            if (init.ElementCount <= 64)
                cpuSmallWeights[init.Name] = init.ToFloatArray();
        }
        foreach (var node in parsedModel.Graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Count > 0)
            {
                var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                if (valueAttr != null)
                {
                    if (valueAttr.T != null && valueAttr.T.ElementCount <= 64)
                        cpuSmallWeights[node.Outputs[0]] = valueAttr.T.ToFloatArray();
                    else if (valueAttr.T == null)
                    {
                        // Scalar Constant: "value" attribute with F (float) or I (int) field
                        // instead of T (tensor). Common in PyTorch-exported ONNX models.
                        if (valueAttr.F != 0 || valueAttr.I != 0)
                            cpuSmallWeights[node.Outputs[0]] = new[] { valueAttr.F != 0 ? valueAttr.F : (float)valueAttr.I };
                    }
                }
            }
        }
        onProgress?.Invoke("parse", 100);

        ApplyInputShapeOverrides(modelInfo, inputShapes);

        ModelGraph graph;
        try { graph = ConvertToModelGraph(modelInfo); }
        catch (Exception ex) { throw new InvalidOperationException($"ConvertToModelGraph failed: {ex.GetType().Name}: {ex.Message}", ex); }

        graph.ConstantData ??= new Dictionary<string, int[]>();
        var constantFloatValues = new Dictionary<string, float[]>();
        foreach (var (name, shape) in graph.Initializers)
        {
            int elems = TensorHelpers.ElementCount(shape);
            if (elems > 0 && elems <= 64 && cpuSmallWeights.TryGetValue(name, out var data))
            {
                constantFloatValues[name] = data;
                // Populate ConstantData and FloatConstantData for ALL small constants
                // (matching the 64-element cpuSmallWeights threshold). The old ≤16 limit
                // broke Upsample/Resize shape inference: scales computed via
                // Shape→Gather→Mul→Floor→Concat need FloatConstantData at every step.
                graph.ConstantData[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                graph.FloatConstantData ??= new Dictionary<string, float[]>();
                graph.FloatConstantData[name] = data.ToArray();
            }
        }

        // Pre-extract Pad node pads tensors so GraphExecutor never falls back to GPU readback at execute time.
        PreExtractPads(parsedModel, cpuSmallWeights, constantFloatValues, graph);


        onProgress?.Invoke("compile", 0);
        var registry = new OperatorRegistry(accelerator);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        try
        {
        // Snapshot the CLEAN constant seeds before Compile folds seq-specific values onto the graph
        // (with optimization off, folding mutates `graph` directly). Used for dynamic-shape recompile.
        var _constSeed = graph.ConstantData != null ? new Dictionary<string, int[]>(graph.ConstantData) : null;
        var _floatSeed = graph.FloatConstantData != null ? new Dictionary<string, float[]>(graph.FloatConstantData) : null;
        var (compiled, loadView, pinNames) = CompileForLoad(registry, graph, enableOptimization);   // loadView: every branch variant (IfSplice)
        onProgress?.Invoke("compile", 100);

        cpuSmallWeights = null;
        GC.Collect();
        GC.WaitForPendingFinalizers();

        onProgress?.Invoke("upload", 0);
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        var packedWeights = registry.PackedWeights = Graph.PackedWeights.For(accelerator, loadView.Nodes, compiled.OutputNames, parsedModel.Graph.Initializers);   // weights of a few bits stay as they are in the file
        var gpuWeights = new Dictionary<string, Tensor>();
        int loaded = 0;

        foreach (var (name, tensor) in Onnx.OnnxLoader.StreamTensorsFromParsed(parsedModel))
        {
            if (graph.Initializers.TryGetValue(name, out var shape))
            {
                int expectedElems = TensorHelpers.ElementCount(shape);
                if (packedWeights?.Takes(name) == true) { packedWeights.Add(tensor, name); gpuWeights[name] = Tensor.ShapeOnly(shape, name); }      // stays as it is in the file
                else if (tensor.ElementCount == 0 && expectedElems > 0)
                    gpuWeights[name] = pool.AllocatePermanent(NoValues(name, expectedElems), shape, name);
                else
                    gpuWeights[name] = pool.AllocatePermanentChunked(tensor, shape, name);
                loaded++;
            }
        }
        foreach (var name in loadView.InitializerNames)
        {
            if (gpuWeights.ContainsKey(name)) continue;
            if (constantFloatValues.TryGetValue(name, out var fData))
            {
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fData.Length };
                gpuWeights[name] = pool.AllocatePermanent(fData, shape, name);
                loaded++;
            }
            else if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var fcdData))
            {
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fcdData.Length };
                gpuWeights[name] = pool.AllocatePermanent(fcdData, shape, name);
                loaded++;
            }
            else if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var iData))
            {
                var fVals = iData.Select(v => (float)v).ToArray();
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fVals.Length };
                gpuWeights[name] = pool.AllocatePermanent(fVals, shape, name);
                loaded++;
            }
        }
        onProgress?.Invoke("upload", 100);

        if (VerboseLogging) Console.WriteLine($"[InferenceSession] ONNX (ext): {modelInfo.Name}, {compiled.Nodes.Length} nodes, {loaded} weights uploaded");

        var executor = new GraphExecutor(accelerator, compiled, gpuWeights, constantFloatValues, registry: registry);
        onProgress?.Invoke("ready", 100);

        var session = new InferenceSession(accelerator, registry, compiled, executor, pool, gpuWeights)
        {
            ModelName = modelInfo.Name
        };
        // Enable dynamic-shape recompilation: a later Run at a different input shape (e.g. a growing
        // decode sequence) recompiles the graph at that shape rather than mis-sizing buffers.
        session.EnableShapeRecompilation(graph, _constSeed, _floatSeed, enableOptimization);
        session.InitPins(pinNames);
        return session;
        }
        catch
        {
            try { poolOnFailure?.Dispose(); } catch { /* the build's own failure is the one to report */ }
            try { registry.Dispose(); } catch { }
            throw;
        }
    }

    /// <summary>
    /// Create an InferenceSession from a SEEKABLE ONNX stream WITHOUT holding the whole model in memory.
    /// The structure is parsed via <see cref="Onnx.OnnxParser.ParseFromStreamAsync"/> (weights recorded as
    /// stream offsets, never materialized), the graph is compiled, then each large weight is seeked to and
    /// uploaded to the GPU in 1 MB chunks — so a multi-GB model loads with a CPU peak of one chunk. The
    /// stream stays open for the duration of this call (the loader seeks back to each weight); the caller
    /// owns disposing it afterward. Foundation for loading a model directly from a <c>TorrentReadStream</c> /
    /// HTTP-Range / Blob source, and for sharded loading (a peer fetches only its shard's tensors).
    /// </summary>
    /// <param name="prepareGraph">
    /// Optional: adjust the parsed graph AFTER it is built and BEFORE it is compiled.
    /// </param>
    /// <remarks>
    /// ⭐ THE POINT IS TRUNCATION. A caller that can do part of a graph better than the GPU can - a
    /// post-processing tail that is a handful of scalar corrections, say - has no way to say so once the
    /// graph is compiled. Rewiring <see cref="Graph.ModelGraph.Outputs"/> here lets dead-node elimination
    /// drop everything downstream, so those nodes are never dispatched and, more importantly, never force
    /// the host readbacks that operators like NonZero/ScatterND require.
    /// ⚠️ The callback sees the graph BEFORE optimization, so anything it changes is subject to the same
    /// passes as the rest. It must leave the graph valid; nothing here re-validates it.
    /// </remarks>
    /// <param name="weightStorage"><see cref="WeightStorage.Half"/>: keep every FP32 weight that is consumed ONLY as
    /// the weight operand of a low-precision-capable op (FusedLinear / MatMul rank-2 / Gemm / Conv group=1) as FP16 on
    /// the device - half the bytes and half the weight bandwidth; compute stays FP32. Opt-in: FP16 weights round to an
    /// 11-bit significand. Default <see cref="WeightStorage.Source"/> keeps each weight in its file's precision.</param>
    /// <param name="streamThreshold">Ignored (every weight streams, whatever its size); kept so existing calls compile.</param>
    public static async Task<InferenceSession> CreateFromOnnxStreamAsync(
        Accelerator accelerator, Stream stream,
        Action<string, int>? onProgress = null,
        Dictionary<string, int[]>? inputShapes = null,
        bool enableOptimization = true,
        int streamThreshold = 1024 * 1024,
        Stream? externalDataStream = null,
        CancellationToken ct = default,
        Action<Graph.ModelGraph>? prepareGraph = null,
        WeightStorage weightStorage = WeightStorage.Source)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        // a seekable JS-backed source (the OPFS stream a page gets from ModelHub) is read through multi-MB windows: every weight and every parser refill was
        // its own async OPFS read (MobileNetV2: create 276-327 ms against 68-91 from memory; Hub.JSReadAheadStream). The caller still owns its stream.
        if (stream is SpawnDev.SpawnJS.Toolbox.IJSReadStream && stream.CanSeek && stream is not Hub.JSReadAheadStream)
        {
            using var readAhead = new Hub.JSReadAheadStream(stream, leaveOpen: true);
            return await CreateFromOnnxStreamCoreAsync(accelerator, readAhead, onProgress, inputShapes, enableOptimization, streamThreshold, externalDataStream, ct, prepareGraph, weightStorage).ConfigureAwait(false);
        }
        return await CreateFromOnnxStreamCoreAsync(accelerator, stream, onProgress, inputShapes, enableOptimization, streamThreshold, externalDataStream, ct, prepareGraph, weightStorage).ConfigureAwait(false);
    }

    /// <summary>
    /// Frees what a load that failed or was stopped had built. Conversions and transposes of the weights loaded so far may still be queued: they run first, so the memory is free when the caller gets the error
    /// (a buffer freed under queued work is legal on every backend since SpawnDev.ILGPU 5.4.35, but it goes only when that work is done).
    /// </summary>
    private static async Task FreeFailedLoadAsync(Accelerator accelerator, OperatorRegistry registry, params IEnumerable<IDisposable?>[] built)
    {
        await accelerator.SettleAsync().ConfigureAwait(false);
        foreach (var d in built.SelectMany(b => b).Append(registry.Pictures).Append(registry)) try { d?.Dispose(); } catch { }
    }

    private static async Task<InferenceSession> CreateFromOnnxStreamCoreAsync(
        Accelerator accelerator, Stream stream,
        Action<string, int>? onProgress,
        Dictionary<string, int[]>? inputShapes,
        bool enableOptimization,
        int streamThreshold,
        Stream? externalDataStream,
        CancellationToken ct,
        Action<Graph.ModelGraph>? prepareGraph,
        WeightStorage weightStorage)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        if (stream == null) throw new ArgumentNullException(nameof(stream));

        onProgress?.Invoke("parse", 0);
        var parsedModel = await Onnx.OnnxParser.ParseFromStreamAsync(stream, streamThreshold, ct).ConfigureAwait(false);
        Onnx.IfSplice.SpliceInputConditionedIfs(parsedModel.Graph);   // an If on a graph input (merged decoder) -> both branches at top level

        var modelInfo = Onnx.OnnxLoader.ExtractModelInfoFromParsed(parsedModel);
        var cpuSmallWeights = new Dictionary<string, float[]>();
        foreach (var init in parsedModel.Graph.Initializers)
        {
            if (init.DataLocation == 1) continue;
            if (init.ElementCount <= 64)
                cpuSmallWeights[init.Name] = init.ToFloatArray();
        }
        foreach (var node in parsedModel.Graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Count > 0)
            {
                var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                if (valueAttr != null)
                {
                    if (valueAttr.T != null && valueAttr.T.ElementCount <= 64)
                        cpuSmallWeights[node.Outputs[0]] = valueAttr.T.ToFloatArray();
                    else if (valueAttr.T == null)
                    {
                        if (valueAttr.F != 0 || valueAttr.I != 0)
                            cpuSmallWeights[node.Outputs[0]] = new[] { valueAttr.F != 0 ? valueAttr.F : (float)valueAttr.I };
                    }
                }
            }
        }
        onProgress?.Invoke("parse", 100);

        ApplyInputShapeOverrides(modelInfo, inputShapes);

        ModelGraph graph;
        try { graph = ConvertToModelGraph(modelInfo); }
        catch (Exception ex) { throw new InvalidOperationException($"ConvertToModelGraph failed: {ex.GetType().Name}: {ex.Message}", ex); }
        // FP16-stored weights of an FP32 model (W__fp16 -> Cast(to=FLOAT) -> W): load W once, upcast on the GPU, and
        // drop the Cast - otherwise it runs on every forward (MEASURED: VDA 2.4x slower, 611 vs 383 pool buffers).
        var upcastWeights = FoldWeightUpcastCasts(graph, parsedModel);

        graph.ConstantData ??= new Dictionary<string, int[]>();
        var constantFloatValues = new Dictionary<string, float[]>();
        foreach (var (name, shape) in graph.Initializers)
        {
            int elems = TensorHelpers.ElementCount(shape);
            if (elems > 0 && elems <= 64 && cpuSmallWeights.TryGetValue(name, out var data))
            {
                constantFloatValues[name] = data;
                graph.ConstantData[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                graph.FloatConstantData ??= new Dictionary<string, float[]>();
                graph.FloatConstantData[name] = data.ToArray();
            }
        }

        PreExtractPads(parsedModel, cpuSmallWeights, constantFloatValues, graph);

        // ⚠️ AFTER the constant seeding, not before: a caller adjusting the graph almost always needs to
        // READ a constant to decide (which initializer feeds what, what a scale is), and before this
        // point FloatConstantData is still empty.
        prepareGraph?.Invoke(graph);

        await ShaderCacheStore.ImportOnceAsync(accelerator);   // compiling loads kernels (the BatchNorm fold): the stored shaders first (started before the parse)
        onProgress?.Invoke("compile", 0);
        var registry = new OperatorRegistry(accelerator);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        try
        {
        // Snapshot the CLEAN constant seeds before Compile folds seq-specific values onto the graph
        // (with optimization off, folding mutates `graph` directly). Used for dynamic-shape recompile.
        var _constSeed = graph.ConstantData != null ? new Dictionary<string, int[]>(graph.ConstantData) : null;
        var _floatSeed = graph.FloatConstantData != null ? new Dictionary<string, float[]>(graph.FloatConstantData) : null;
        var (compiled, loadView, pinNames) = CompileForLoad(registry, graph, enableOptimization);   // loadView: every branch variant (IfSplice)
        onProgress?.Invoke("compile", 100);

        cpuSmallWeights = null;
        GC.Collect();
        GC.WaitForPendingFinalizers();

        onProgress?.Invoke("upload", 0);
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        var packedWeights = registry.PackedWeights = Graph.PackedWeights.For(accelerator, loadView.Nodes, compiled.OutputNames, parsedModel.Graph.Initializers);   // weights of a few bits stay as they are in the file
        var gpuWeights = new Dictionary<string, Tensor>();
        int loaded = 0;
        // Denominator for INCREMENTAL upload progress. This loop seeks+reads each weight from the stream,
        // so on a torrent/HTTP stream it IS the heavy multi-hundred-MB transfer. Without per-weight
        // progress the caller's bar sat frozen at the start of "upload" for the entire download, then
        // jumped to done — the "/text-gen stuck at 15%" report.
        int totalWeights = Math.Max(1, parsedModel.Graph.Initializers.Count);
        int lastUploadPct = -1;

        // ── f16 weight gating ──
        // An fp16 initializer is loaded as HALF (ILGPU.Half — half the GPU bytes) only if EVERY node that
        // consumes it does so as the WEIGHT operand (input index 1) of a HALF-CAPABLE op: MatMul, Gemm
        // (both transB layouts — native low-p + transposed-low-p kernels), or a standard NCHW group-1 Conv.
        // Anything else (shared weight, non-weight use, depthwise/grouped Conv, ConvTranspose — not wired for
        // half yet) keeps it fp32. The MatMul/Conv operator guards are
        // the runtime safety net: a mis-gated half weight throws clearly instead of corrupting. (Generic
        // kernels later will let the loader half ALL fp16 weights with no gating; until then, conservative.)
        var halfEligible = new HashSet<string>();
        var halfBlocked = new HashSet<string>();
        // Every initializer a compiled KERNEL actually consumes as an input. An initializer NOT in this set
        // is used only by CPU-side shape inference (a folded shape/scalar constant) or is unreferenced — it
        // needs NO GPU buffer, so its upload (a CopyFromCPU per tensor on WebGPU) is pure waste (Captain
        // 2026-07-05: "don't upload what the GPU never consumes"). We skip those below. CPU shape inference
        // reads its values from the SEPARATE cpuSmallWeights/ConstantData, so skipping the GPU upload is safe.
        var gpuConsumed = new HashSet<string>();
        // Diagnostic (VerboseLogging): for each blocked weight, the op-type(s) that force it off the native
        // low-p path — so we can see which op still needs a native low-p kernel to widen the gate.
        var blockingOps = new Dictionary<string, HashSet<string>>();
        foreach (var node in loadView.Nodes)   // every branch variant's consumers (IfSplice)
        {
            var ins = node.InputNames;
            for (int oi = 0; oi < ins.Length; oi++)
            {
                var inName = ins[oi];
                if (string.IsNullOrEmpty(inName)) continue;
                gpuConsumed.Add(inName);
                int convGroup = node.OpType == "Conv" && node.Attributes.TryGetValue("group", out var gv) && gv is long gl ? (int)gl : 1;
                // FusedLinear [A, W, bias]: W is input 1 and runs on LowPWeightDispatch.FusedLinear - claimed only when the
                // caller OPTED IN (WeightStorage.Half), so models with FP16-source weights keep today's path by default
                // (the low-p FusedLinear decodes each weight on load; MEASURED 3.7x slower on OpenCL than fp32).
                // A MatMul weight must be rank 2 - the broadcast-batched path has no low-precision kernel.
                bool okAsWeight = oi == 1 && (node.OpType == "MatMul" || node.OpType == "Gemm"
                    || (node.OpType == "FusedLinear" && weightStorage == WeightStorage.Half)
                    || (node.OpType == "Conv" && convGroup == 1));
                if (okAsWeight && node.OpType == "MatMul" && graph.Initializers.TryGetValue(inName, out var mmShape) && mmShape.Length != 2)
                    okAsWeight = false;
                // A half Conv weight runs only on the standard 2-D path (NCHW, rank-4 weight). A 1-D convolution (rank-3 weight: a conformer's
                // pointwise convs) has no low-precision kernel and would throw at execute time ("reached an unsupported path ... rank=3"):
                // it stays fp32. Found loading Parakeet's encoder with WeightStorage.Half.
                if (okAsWeight && node.OpType == "Conv" && graph.Initializers.TryGetValue(inName, out var cvShape) && cvShape.Length != 4)
                    okAsWeight = false;
                if (okAsWeight) halfEligible.Add(inName);
                else
                {
                    halfBlocked.Add(inName);
                    if (!blockingOps.TryGetValue(inName, out var ops)) blockingOps[inName] = ops = new HashSet<string>();
                    ops.Add($"{node.OpType}[in{oi}]");
                }
            }
        }
        halfEligible.ExceptWith(halfBlocked); // used EXCLUSIVELY as a half-capable weight operand
        int halfLoaded = 0;
        // no-needless-conversion diagnostic: fp16 weights forced to f32 because a consumer has no native low-p path.
        int blockedFp16Count = 0; long blockedFp16Elems = 0;
        var blockedByOp = new Dictionary<string, (int count, long elems)>();

        // Stream weights to GPU: large tensors are seeked to + chunk-uploaded straight from the stream
        // (never materialized); small/inline tensors use the in-memory chunked/standard path.
        // WeightLoadTrace: attribute a slow load to torrent seek-back waits (stream branch) vs .NET
        // materialization (chunked branch). Only anomalies (>50ms) log; a healthy load is silent.
        long _prevOff = -1; double _streamMs = 0, _chunkedMs = 0; int _nStream = 0, _nChunked = 0;
        int skippedCpuOnly = 0; long _maxChunkedBytes = 0;
        // Fail-loud (Geordi's ILGPU 4.17.2-local.8 guard, my ILGPU-side placement call): during weight
        // upload, ANY host CopyFromCPU over 1 MiB throws — i.e. a bulk weight that regressed onto the .NET
        // path instead of streaming JS-side. The largest LEGIT materialized constants are small (~308 B in most
        // graphs; YOLOv8n carries an 8,400-element int64 index tensor = 67,200 B, found by the per-model census
        // tests), so the limit is 1 MiB: far below any weight, above every constant seen; a regression (MB) screams
        // in PMT, and the census tests (WeightCensus_*) assert the total. ENFORCE ONLY when the
        // source is a browser zero-copy stream (IJSReadStream = the hub in production) — where zero-copy IS
        // available so a bulk CopyFromCPU is a genuine regression. A plain .NET stream (MemoryStream in
        // equivalence tests, or desktop) legitimately CopyFromCPUs (no zero-copy source), so don't guard it.
        bool _guardHostCopy = stream is SpawnDev.SpawnJS.Toolbox.IJSReadStream;
        if (_guardHostCopy) SpawnDev.ILGPU.BrowserBufferPolicy.StrictHostCopyMaxBytes = 1 << 20;
        try
        {
        foreach (var (sourceName, tensor) in Onnx.OnnxLoader.StreamTensorsFromParsed(parsedModel))
        {
            // a folded FP16 weight loads under its Cast's output name (FoldWeightUpcastCasts)
            var name = upcastWeights.TryGetValue(sourceName, out var castOutput) ? castOutput : sourceName;
            if (!graph.Initializers.TryGetValue(name, out var shape)) continue;
            // No compiled kernel consumes this initializer → it is a CPU-only shape/scalar constant (or
            // unreferenced). CPU shape inference already has its value (cpuSmallWeights); a GPU buffer +
            // upload would be pure waste (the many tiny CopyFromCPU on WebGPU). Skip it.
            if (!gpuConsumed.Contains(name)) { skippedCpuOnly++; continue; }
            int expectedElems = TensorHelpers.ElementCount(shape);
            long _t0 = TraceWeightLoad ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            string _branch;
            // fp16-source (dtype 10) weight, consumed exclusively by a half-capable op as its weight: keep
            // it fp16 on the GPU (half the bytes). Only fp16 SOURCE — never downcast a fp32 weight to fp16
            // (that would lose precision the model expects). Streaming path only (large weights = the win).
            // A FOLDED FP16 weight (an FP32 model storing it as FP16) is FP32 in the model's own terms: FP32 unless the
            // caller opted into WeightStorage.Half, exactly like an FP32 source.
            bool folded = upcastWeights.ContainsKey(sourceName);
            if (packedWeights?.Takes(name) == true)      // stays as it is in the file
            {
                _branch = "packed";
                if (tensor.RawDataStreamOffset >= 0) await packedWeights.AddAsync(name, stream, tensor.RawDataStreamOffset, tensor.RawDataLength, ct).ConfigureAwait(false); else packedWeights.Add(tensor, name);
                gpuWeights[name] = Tensor.ShapeOnly(shape, name);
            }
            else if (halfEligible.Contains(name) && tensor.RawDataStreamOffset >= 0
                && ((tensor.DataType == 10 && (!folded || weightStorage == WeightStorage.Half))
                    || (tensor.DataType == 1 && weightStorage == WeightStorage.Half)))
            {
                _branch = "half-stream";
                var halfW = await pool.AllocateHalfWeightFromStreamAsync(
                    stream, tensor.RawDataStreamOffset, tensor.RawDataLength, tensor.DataType, shape, name, ct).ConfigureAwait(false);
                gpuWeights[name] = Tensor.FromHalf(halfW);
                halfLoaded++;
            }
            else if (tensor.RawDataStreamOffset >= 0)
            {
                _branch = "f32-stream";
                if (tensor.DataType == 10 && !folded) // a BLOCKED fp16 weight: no native consumer -> downcast to f32 (the unpacking)
                {
                    blockedFp16Count++; blockedFp16Elems += expectedElems;
                    if (blockingOps.TryGetValue(name, out var bops))
                        foreach (var op in bops) { var c = blockedByOp.GetValueOrDefault(op); blockedByOp[op] = (c.count + 1, c.elems + expectedElems); }
                }
                gpuWeights[name] = await pool.AllocatePermanentFromStreamAsync(
                    stream, tensor.RawDataStreamOffset, tensor.RawDataLength, tensor.DataType, shape, name, ct).ConfigureAwait(false);
            }
            else if (tensor.ElementCount == 0 && expectedElems > 0)
            { _branch = "empty"; gpuWeights[name] = pool.AllocatePermanent(NoValues(name, expectedElems), shape, name); }
            else
            { _branch = "NET-chunked"; gpuWeights[name] = pool.AllocatePermanentChunked(tensor, shape, name); }
            loaded++;
            if (TraceWeightLoad)
            {
                double _ms = System.Diagnostics.Stopwatch.GetElapsedTime(_t0).TotalMilliseconds;
                long _off = tensor.RawDataStreamOffset;
                if (_branch == "NET-chunked" || _branch == "empty") { _chunkedMs += _ms; _nChunked++; _maxChunkedBytes = Math.Max(_maxChunkedBytes, (long)expectedElems * 4); } else { _streamMs += _ms; _nStream++; }
                if (_ms > 50)
                    Console.WriteLine($"[WL SLOW] {_branch,-11} off={_off,-11} dOff={(_prevOff >= 0 && _off >= 0 ? _off - _prevOff : 0),-11} bytes={tensor.RawDataLength,-9} dt={tensor.DataType} {_ms,7:F0}ms  {name}");
                if (_off >= 0) _prevOff = _off;
            }
            int uploadPct = (int)Math.Min(99, loaded * 100L / totalWeights);
            if (uploadPct != lastUploadPct) { lastUploadPct = uploadPct; onProgress?.Invoke("upload", uploadPct); }
        }
        }
        finally { if (_guardHostCopy) SpawnDev.ILGPU.BrowserBufferPolicy.StrictHostCopyMaxBytes = -1; }
        // Drain once + free the deferred fp16-upcast temp buffers (one drain for the whole load, not per weight).
        await pool.FlushPendingFp16ConvertsAsync().ConfigureAwait(false);
        if (TraceWeightLoad)
            Console.WriteLine($"[WL SUMMARY] stream(zero-copy)={_nStream} tensors {_streamMs:F0}ms | NET-chunked={_nChunked} tensors {_chunkedMs:F0}ms (maxMaterialized={_maxChunkedBytes}B) | skipped(CPU-only, no GPU upload)={skippedCpuOnly}  → time is in the larger bucket");
        if (VerboseLogging)
        {
            Console.WriteLine($"[InferenceSession] f16 weights: {halfLoaded} loaded as fp16 (half GPU bytes) of {halfEligible.Count} half-eligible; the rest fp32.");
            if (blockedFp16Count > 0)
            {
                double mb16 = blockedFp16Elems * 2 / 1048576.0, mb32 = blockedFp16Elems * 4 / 1048576.0;
                var top = string.Join(", ", blockedByOp.OrderByDescending(k => k.Value.elems)
                    .Take(8).Select(k => $"{k.Key} x{k.Value.count} ({k.Value.elems * 2 / 1048576.0:F1}MB)"));
                Console.WriteLine($"[InferenceSession] no-native-path: {blockedFp16Count} fp16 weights downcast to f32 " +
                    $"({mb16:F1}MB fp16 source -> {mb32:F1}MB f32 on GPU). Top blocking ops: {top}. " +
                    "Give these ops a native low-p path to keep their weights native.");
            }
        }

        // External-data weights (DataLocation==1 → a SEPARATE file, e.g. DAv3's model.onnx_data).
        // StreamTensorsFromParsed above skips these, so stream them here from the provided external-data stream
        // at their ONNX-recorded offsets — zero-copy JS→GPU (fp32 via CopyFromStreamAsync → CopyFromJS), never
        // the managed heap. Before this, external-data ONNX models (DAv3 + most onnx-community exports) could
        // ONLY load via the byte[] path (whole file into the WASM heap) — this is the JS-data-rule-compliant path.
        if (externalDataStream != null)
        {
            int extLoaded = 0; long extGiven = 0, extMost = long.MaxValue;           // tensors may share their bytes, and each of them gets a copy
            try { extMost = 4 * externalDataStream.Length + (1 << 20); } catch (NotSupportedException) { }
            foreach (var init in parsedModel.Graph.Initializers)
            {
                if (init.DataLocation != 1) continue;
                if (init.ExternalData == null)
                    throw new InvalidOperationException(
                        $"Initializer '{init.Name}' has data_location=EXTERNAL but no external_data entries were parsed. " +
                        "Streaming ONNX parser must parse TensorProto field 13 (external_data).");
                if (!graph.Initializers.TryGetValue(init.Name, out var shape)) continue;
                if (gpuWeights.ContainsKey(init.Name)) continue;
                int elems = TensorHelpers.ElementCount(shape);
                long extOffset = init.ExternalData.TryGetValue("offset", out var eo) && long.TryParse(eo, out var eov) ? eov : 0;
                long extLen = init.ExternalData.TryGetValue("length", out var el) && long.TryParse(el, out var elv)
                    ? elv : (long)elems * Onnx.OnnxTensorProto.GetBytesPerElement(init.DataType);
                if ((extGiven += Math.Max(0, extLen)) > extMost) throw new InvalidDataException("ONNX: the tensors are the same outside bytes over and over");
                // 🔴 THE SAME HALF-STORAGE RULE AS THE MAIN LOOP ABOVE. This loop used to load every external-data weight as fp32 and
                // never reach WeightStorage.Half, so for ANY model whose weights live in a .onnx_data file (Parakeet, Depth Anything V3,
                // most onnx-community exports) the opt-in silently did nothing: MEASURED, Parakeet TDT's fp32 and "fp16-stored" encoders
                // both sat at 3,011 MiB on the card. A weight consumed ONLY as the weight operand of a half-capable op is stored as fp16
                // (an fp32 one only when the caller opted in; an fp16-source one always, as in the main loop).
                if (packedWeights?.Takes(init.Name) == true)
                {
                    await packedWeights.AddAsync(init.Name, externalDataStream, extOffset, extLen, ct).ConfigureAwait(false);
                    gpuWeights[init.Name] = Tensor.ShapeOnly(shape, init.Name); loaded++; extLoaded++;
                    continue;
                }
                if (halfEligible.Contains(init.Name) && !upcastWeights.ContainsKey(init.Name)
                    && ((init.DataType == 10) || (init.DataType == 1 && weightStorage == WeightStorage.Half)))
                {
                    var halfW = await pool.AllocateHalfWeightFromStreamAsync(
                        externalDataStream, extOffset, extLen, init.DataType, shape, init.Name, ct).ConfigureAwait(false);
                    gpuWeights[init.Name] = Tensor.FromHalf(halfW);
                    halfLoaded++; loaded++; extLoaded++;
                    continue;
                }
                gpuWeights[init.Name] = await pool.AllocatePermanentFromStreamAsync(
                    externalDataStream, extOffset, extLen, init.DataType, shape, init.Name, ct).ConfigureAwait(false);
                loaded++; extLoaded++;
            }
            if (VerboseLogging) Console.WriteLine($"[InferenceSession] external-data (stream): {extLoaded} weights streamed from model.onnx_data (zero-copy)");
        }
        else if (parsedModel.Graph.Initializers.Any(i => i.DataLocation == 1))
        {
            var first = parsedModel.Graph.Initializers.First(i => i.DataLocation == 1).Name;
            throw new InvalidOperationException(
                $"Model has external-data initializers (e.g. '{first}') but no externalDataStream was provided. " +
                "Pass model.onnx_data via CreateFromOnnxStreamAsync(..., externalDataStream:) or CreateFromHubAsync.");
        }

        foreach (var name in loadView.InitializerNames)
        {
            if (gpuWeights.ContainsKey(name)) continue;
            if (constantFloatValues.TryGetValue(name, out var fData))
            {
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fData.Length };
                gpuWeights[name] = pool.AllocatePermanent(fData, shape, name);
                loaded++;
            }
            else if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var fcdData))
            {
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fcdData.Length };
                gpuWeights[name] = pool.AllocatePermanent(fcdData, shape, name);
                loaded++;
            }
            else if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var iData))
            {
                var fVals = iData.Select(v => (float)v).ToArray();
                var shape = graph.Initializers.TryGetValue(name, out var s) ? s : new[] { fVals.Length };
                gpuWeights[name] = pool.AllocatePermanent(fVals, shape, name);
                loaded++;
            }
        }

        // Fail loud: every initializer a compiled node reads as a REAL GPU tensor must be uploaded.
        // Missing external data (SpawnScene DAv3: silent null model.onnx_data) used to surface much later as
        // "Tensor '/backbone/Transpose_output_0' not found (needed by Resize) producerOp=NONE".
        AssertGpuConsumedInitializersUploaded(loadView, gpuWeights);

        onProgress?.Invoke("upload", 100);

        if (VerboseLogging) Console.WriteLine($"[InferenceSession] ONNX (stream): {modelInfo.Name}, {compiled.Nodes.Length} nodes, {loaded} weights uploaded");

        var executor = new GraphExecutor(accelerator, compiled, gpuWeights, constantFloatValues, registry: registry);
        onProgress?.Invoke("ready", 100);

        var session = new InferenceSession(accelerator, registry, compiled, executor, pool, gpuWeights)
        {
            ModelName = modelInfo.Name,
            HalfWeightCount = halfLoaded,
        };
        // Enable dynamic-shape recompilation: a later Run at a different input shape (e.g. a growing
        // decode sequence) recompiles the graph at that shape rather than mis-sizing buffers.
        session.EnableShapeRecompilation(graph, _constSeed, _floatSeed, enableOptimization);
        session.InitPins(pinNames);
        return session;
        }
        catch
        {
            await FreeFailedLoadAsync(accelerator, registry, new IDisposable?[] { poolOnFailure });
            throw;
        }
    }

    /// <summary>
    /// Every initializer a compiled node reads as a real GPU tensor (not a CPU shape-param slot) must be
    /// present in <paramref name="gpuWeights"/>. Catches missing external-data uploads at load time instead
    /// of a mid-forward "Tensor 'X' not found (producerOp=NONE)" on Resize/MatMul.
    /// </summary>
    private static void AssertGpuConsumedInitializersUploaded(
        CompiledGraph compiled, Dictionary<string, Tensor> gpuWeights)
    {
        foreach (var node in compiled.Nodes)
        {
            for (int i = 0; i < node.InputNames.Length; i++)
            {
                var name = node.InputNames[i];
                if (string.IsNullOrEmpty(name)) continue;
                if (IsOnnxShapeParamSlot(node.OpType, i)) continue;
                if (!compiled.InitializerNames.Contains(name)) continue;
                if (gpuWeights.ContainsKey(name)) continue;
                // A constant the optimizer folded has no weight here by design: the executor uploads it
                // (GraphExecutor.UploadOptimizerFoldedInitializers), on every load path.
                if (compiled.OptimizerFoldedInitializers?.ContainsKey(name) == true) continue;
                throw new InvalidOperationException(
                    $"GPU-consumed initializer '{name}' was not uploaded (needed by {node.OpType} as input[{i}]). " +
                    "Likely missing external data (model.onnx_data) or a stream-upload skip. " +
                    "For hub loads, ensure CreateFromHubAsync opened the external-data file (do not pass a silent null stream).");
            }
        }
    }

    // Mirrors GraphExecutor.IsShapeParamSlot — keep in sync. Shape-param inputs may live only in
    // ConstantData / runtimeConstants and need not be GPU buffers when unused as tensor data.
    private static bool IsOnnxShapeParamSlot(string opType, int slot) => opType switch
    {
        "Reshape" or "Expand" or "Unsqueeze" or "Squeeze" or "Tile" or "Pad" => slot == 1,
        "ConstantOfShape" => slot == 0,
        "Slice" => slot >= 1 && slot <= 4,
        "Resize" => slot >= 1 && slot <= 3,
        "Range" => slot >= 0 && slot <= 2,
        _ => false,
    };

    /// <summary>
    /// Convert OnnxModelInfo (from native parser) to ModelGraph (used by GraphCompiler).
    /// </summary>
    public static ModelGraph ConvertToModelGraph(Onnx.OnnxModelInfo info)
    {
        var graph = new ModelGraph
        {
            Name = info.Name,
            Inputs = info.InputNames.Select(name => new GraphValueInfo
            {
                Name = name,
                Shape = info.ValueShapes.TryGetValue(name, out var s) ? s : Array.Empty<int>()
            }).ToList(),
            Outputs = info.OutputNames.Select(name => new GraphValueInfo
            {
                Name = name,
                Shape = info.ValueShapes.TryGetValue(name, out var s) ? s : Array.Empty<int>()
            }).ToList(),
            Initializers = new Dictionary<string, int[]>(),
        };

        // Register initializer shapes
        foreach (var initName in info.InitializerNames)
        {
            if (info.ValueShapes.TryGetValue(initName, out var shape))
                graph.Initializers[initName] = shape;
        }

        // Carry ONNX-declared initializer dtypes forward. The runtime needs these
        // to honour integer-vs-float Div semantics (TF tf.floordiv exports as
        // Cast(int)→Div(int,int) and ONNX Div on integer dtypes truncates).
        if (info.InitializerDataTypes != null && info.InitializerDataTypes.Count > 0)
            graph.InitializerDataTypes = new Dictionary<string, int>(info.InitializerDataTypes);

        // Register Constant node outputs as initializers so their weight data gets uploaded to GPU.
        // OnnxLoader.ExtractWeights() already extracted the tensor data into cpuWeightsAll,
        // but without registering them here, the weight upload loop skips them.
        foreach (var node in info.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Length > 0)
            {
                var outputName = node.Outputs[0];
                if (!graph.Initializers.ContainsKey(outputName))
                {
                    // Get shape from ValueShapes if available, otherwise from the weight data size
                    if (info.ValueShapes.TryGetValue(outputName, out var constShape))
                        graph.Initializers[outputName] = constShape;
                    else
                        graph.Initializers[outputName] = new[] { 1 }; // Fallback — will be overridden by actual data
                }
            }
        }

        // ONNX rank-0 is recorded, never flattened away - see ModelGraph.ScalarTensorNames. The subgraph builder
        // (RemainingOperators.ConvertToModelGraph) always did this; the TOP-LEVEL graph never did, so every
        // Gather with a scalar index kept the gathered axis at top level. Hidden whenever the CPU shape interpreter
        // elides the whole chain; RaCo-ALIKED's [zeros_like(W-1), W-1] bound pair dispatches (CastLike/Expand) and
        // came out [2,1] instead of [2] (2026-10-01). Initializer and Constant shapes keep their ONNX dims here.
        graph.ScalarTensorNames = new HashSet<string>(StringComparer.Ordinal);
        foreach (var initName in info.InitializerNames)
            if (info.ValueShapes.TryGetValue(initName, out var initShape) && initShape.Length == 0)
                graph.ScalarTensorNames.Add(initName);
        foreach (var inputName in info.InputNames)
            if (info.ValueShapes.TryGetValue(inputName, out var inputShape) && inputShape.Length == 0)
                graph.ScalarTensorNames.Add(inputName);

        // Convert nodes
        foreach (var node in info.Nodes)
        {
            var graphNode = new GraphNode
            {
                OpType = node.OpType,
                Inputs = node.Inputs.ToList(),
                Outputs = node.Outputs.ToList(),
            };

            // Convert typed attributes to JsonElement-backed attributes
            // The GraphNode uses JsonElement for serialization compatibility,
            // but we have typed objects from the ONNX parser. Serialize and re-parse.
            // ONNX models can contain NaN/Infinity in attributes (e.g., min/max bounds),
            // so AllowNamedFloatingPointLiterals is required.
            if (node.Attributes.Count > 0)
            {
                var jsonDict = new Dictionary<string, System.Text.Json.JsonElement>();
                foreach (var (key, value) in node.Attributes)
                {
                    // A subgraph cannot round-trip through JSON: it serialises to an object and comes back
                    // as raw TEXT, which is how If/Loop/Scan silently stopped executing their branches.
                    // Carry it out of band instead. See GraphNode.RawAttributes.
                    if (value is Onnx.OnnxGraphProto)
                    {
                        (graphNode.RawAttributes ??= new Dictionary<string, object>())[key] = value;
                        continue;
                    }
                    jsonDict[key] = MLJson.ToElement(value, MLJson.NanSafe);
                }
                graphNode.Attributes = jsonDict;
            }

            graph.Nodes.Add(graphNode);
        }

        return graph;
    }

    /// <summary>
    /// Create an InferenceSession from a .tflite file loaded via HTTP.
    /// No Python extraction step needed — uses the native TFLite FlatBuffers parser.
    /// </summary>
    public static async Task<InferenceSession> CreateFromTFLiteAsync(
        Accelerator accelerator, HttpClient http, string tfliteUrl,
        Action<string, int>? onProgress = null)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        onProgress?.Invoke("download", 0);
        // browser: the bytes stay in JavaScript and the weights stream to the GPU (Hub.BrowserModelDownload); never the whole model in the .NET heap
        var jsStream = await Hub.BrowserModelDownload.TryOpenAsync(http, tfliteUrl, onProgress);
        if (jsStream != null)
        {
            onProgress?.Invoke("download", 100);
            return await FromOwnSourceAsync(jsStream, s => CreateFromStreamAsync(accelerator, s, onProgress)).ConfigureAwait(false);
        }
        var tfliteBytes = await DownloadBytesChunkedAsync(http, tfliteUrl, onProgress);
        onProgress?.Invoke("download", 100);

        return CreateFromTFLite(accelerator, tfliteBytes, onProgress);
    }

    /// <summary>
    /// Create an InferenceSession directly from raw .tflite bytes.
    /// Uses the native TFLite FlatBuffers parser — zero dependencies.
    /// </summary>
    public static InferenceSession CreateFromTFLite(
        Accelerator accelerator, byte[] tfliteBytes,
        Action<string, int>? onProgress = null)
    {
        // Parse TFLite FlatBuffers
        onProgress?.Invoke("parse", 0);
        var (graph, cpuWeightsAll) = TFLite.TFLiteLoader.LoadModel(tfliteBytes);
        onProgress?.Invoke("parse", 100);
        return BuildTensorFlow(accelerator, graph, cpuWeightsAll, onProgress);
    }

    /// <summary>
    /// Create an InferenceSession from a .tflite file in a seekable stream: its tables are read, then each weight goes to the GPU on its own (float32 from a browser
    /// stream without entering .NET). Async reads only, so an OPFS / Blob stream works. The caller keeps the stream.
    /// </summary>
    public static async Task<InferenceSession> CreateFromTFLiteStreamAsync(
        Accelerator accelerator, Stream stream, Action<string, int>? onProgress = null, CancellationToken ct = default)
    {
        if (!stream.CanSeek) throw new ArgumentException("needs a seekable stream", nameof(stream));
        onProgress?.Invoke("parse", 0);
        var (graph, weights, deferred, model) = await TFLite.TFLiteLoader.LoadFromStreamAsync(stream, ct).ConfigureAwait(false);
        onProgress?.Invoke("parse", 100);
        return await BuildTensorFlowAsync(accelerator, graph, weights, async (pool, gpuWeights) =>
        {
            int done = 0;
            foreach (var (name, tensor) in deferred)
            {
                int elements = model.ConstantElements(tensor), bytes = (int)TFLite.TFLiteModel.BytesOf(tensor.Type, elements);
                long offset = model.Buffers[tensor.BufferIndex].DataOffset;
                int onnxType = TFLite.TFLiteModel.IsQuantized(tensor) ? 0 : tensor.Type switch { TFLite.TFLiteTensorType.Float32 => 1, TFLite.TFLiteTensorType.Float16 => 10, TFLite.TFLiteTensorType.Int32 => 6, _ => 0 };
                gpuWeights[name] = onnxType != 0
                    ? await pool.AllocatePermanentFromStreamAsync(stream, offset, bytes, onnxType, tensor.Shape, name, ct).ConfigureAwait(false)
                    // quantized, and the rarer types: turned into real numbers here, one weight at a time
                    : pool.AllocatePermanent(TFLite.TFLiteModel.Decode(tensor, await TFLite.SparseFile.ReadExactlyAsync(stream, offset, bytes, ct).ConfigureAwait(false), 0, elements)!, tensor.Shape, name);
                onProgress?.Invoke("upload", 100 * ++done / deferred.Count);
            }
        }, onProgress).ConfigureAwait(false);
    }

    private static InferenceSession BuildTensorFlow(Accelerator accelerator, ModelGraph graph, Dictionary<string, float[]> weights, Action<string, int>? onProgress)
    {
        var build = BuildTensorFlowAsync(accelerator, graph, weights, null, onProgress); return build.IsCompleted ? build.GetAwaiter().GetResult() : throw new InvalidOperationException("a build without a stream does not wait");
    }

    /// <summary>The second half of the loaders of TensorFlow's files, those of TensorFlow Lite included. Without <paramref name="uploadRest"/> it completes synchronously.</summary>
    private static async Task<InferenceSession> BuildTensorFlowAsync(Accelerator accelerator, ModelGraph graph, Dictionary<string, float[]> cpuWeightsAll,
        Func<BufferPool, Dictionary<string, Tensor>, Task>? uploadRest, Action<string, int>? onProgress)
    {
        // Extract small constant values for shape inference
        graph.ConstantData ??= new Dictionary<string, int[]>();
        var constantFloatValues = new Dictionary<string, float[]>();
        foreach (var (name, shape) in graph.Initializers)
        {
            int elems = TensorHelpers.ElementCount(shape);
            if (elems > 0 && elems <= 64 && cpuWeightsAll.TryGetValue(name, out var data))
            {
                constantFloatValues[name] = data;
                graph.ConstantData[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                graph.FloatConstantData ??= new Dictionary<string, float[]>();
                graph.FloatConstantData[name] = data.ToArray();
            }
        }

        // Compile graph
        onProgress?.Invoke("compile", 0);
        var registry = new OperatorRegistry(accelerator);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        try
        {
        var compiled = new GraphCompiler(registry) { EnableOptimization = true }.Compile(graph);
        onProgress?.Invoke("compile", 100);

        // Upload weights to GPU
        onProgress?.Invoke("upload", 0);
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        var gpuWeights = new Dictionary<string, Tensor>();
        int loaded = 0;
        foreach (var (name, data) in cpuWeightsAll)
        {
            if (graph.Initializers.TryGetValue(name, out var shape))
            {
                gpuWeights[name] = pool.AllocatePermanent(data, shape, name);
                loaded++;
            }
        }
        if (uploadRest != null) await uploadRest(pool, gpuWeights).ConfigureAwait(false);
        loaded = gpuWeights.Count;
        onProgress?.Invoke("upload", 100);

        if (VerboseLogging) Console.WriteLine($"[InferenceSession] TensorFlow: {graph.Name}, {compiled.Nodes.Length} nodes, {loaded} weights uploaded");

        var executor = new GraphExecutor(accelerator, compiled, gpuWeights, constantFloatValues, registry: registry);
        onProgress?.Invoke("ready", 100);

        var session = new InferenceSession(accelerator, registry, compiled, executor, pool, gpuWeights) { ModelName = graph.Name }; session.UseVariables(graph);
        return session;
        }
        catch
        {
            try { if (poolOnFailure != null) await poolOnFailure.FlushPendingFp16ConvertsAsync(); } catch { }      // not FreeFailedLoadAsync: without a stream nothing here may wait
            try { poolOnFailure?.Dispose(); } catch { /* the build's own failure is the one to report */ }
            try { registry.Dispose(); } catch { }
            throw;
        }
    }

    /// <summary>
    /// Create an InferenceSession from a .gguf file loaded via HTTP.
    /// Parses GGUF metadata, constructs transformer graph, uploads weights.
    /// </summary>
    public static async Task<InferenceSession> CreateFromGGUFAsync(
        Accelerator accelerator, HttpClient http, string ggufUrl,
        Action<string, int>? onProgress = null)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        onProgress?.Invoke("download", 0);
        // browser: the bytes stay in JavaScript and the weights stream to the GPU (Hub.BrowserModelDownload); never the whole model in the .NET heap
        var jsStream = await Hub.BrowserModelDownload.TryOpenAsync(http, ggufUrl, onProgress);
        if (jsStream != null)
        {
            onProgress?.Invoke("download", 100);
            return await FromOwnSourceAsync(jsStream, s => CreateFromStreamAsync(accelerator, s, onProgress)).ConfigureAwait(false);
        }
        var ggufBytes = await DownloadBytesChunkedAsync(http, ggufUrl, onProgress);
        onProgress?.Invoke("download", 100);

        return CreateFromGGUF(accelerator, ggufBytes, onProgress);
    }

    /// <summary>
    /// Create an InferenceSession from raw .gguf bytes.
    /// Constructs the transformer graph from architecture metadata.
    /// Note: currently only supports F32/F16 weights. Quantized (Q4/Q8) requires dequantization kernels.
    /// </summary>
    public static InferenceSession CreateFromGGUF(
        Accelerator accelerator, byte[] ggufBytes,
        Action<string, int>? onProgress = null, bool acceptInputsEmbeds = false)
        => CreateFromGGUF(accelerator, ggufBytes, onProgress, acceptInputsEmbeds, graphTransform: null);

    /// <summary>
    /// <see cref="CreateFromGGUF(Accelerator, byte[], Action{string, int}?, bool)"/> with <paramref name="graphTransform"/> applied to the
    /// built graph and its f32 weights BEFORE compile and upload: initializers it adds to both are uploaded like any other weight (and
    /// reachable with <see cref="TryGetWeight"/>), nodes and inputs/outputs it adds are compiled, and shape recompiles reuse the
    /// transformed graph. The training path (<see cref="Training.GraphAutograd"/>) adds LoRA adapters and the backward pass here.
    /// </summary>
    /// <param name="expertCacheBytes">Mixture-of-experts models: the device memory for the routed experts. Null = all of them on the device when the model
    /// fits its free memory, otherwise a pool in what is left (desktop CUDA and AMD OpenCL report free memory; elsewhere only with
    /// <see cref="Accelerator.DeviceMemoryBudgetBytes"/>). A size = a pool of that size. 0 = always all on the device. With a pool every expert also stays in
    /// host memory, and the ones a token needs are uploaded when they are missing. The output is the same either way.</param>
    /// <param name="lastPositionLogits">True: one row of logits, the last position's; false: every position's. Null = <see cref="GGUF.GGUFGraphBuilder.EnableLastPositionLogits"/>.</param>
    public static InferenceSession CreateFromGGUF(
        Accelerator accelerator, byte[] ggufBytes,
        Action<string, int>? onProgress, bool acceptInputsEmbeds,
        Action<ModelGraph, Dictionary<string, float[]>>? graphTransform, long? expertCacheBytes = null, bool? lastPositionLogits = null)
    {
        // Parse GGUF
        onProgress?.Invoke("parse", 0);
        var ggufModel = GGUF.GGUFParser.Parse(ggufBytes);
        ggufModel.RequireTensorsWithin(ggufBytes.LongLength);
        ggufModel.RequireAllFiles();
        onProgress?.Invoke("parse", 100);

        // Build transformer graph from architecture metadata
        onProgress?.Invoke("build_graph", 0);
        var (graph, cpuWeightsAll, quantizedWeightsTyped, transposeOnUpload, lowPWeightsTyped) = GGUF.GGUFGraphBuilder.BuildGraph(ggufModel, acceptInputsEmbeds, lastPositionLogits);
        graphTransform?.Invoke(graph, cpuWeightsAll);
        if (GGUF.StepFusion.Enabled) GGUF.StepFusion.Apply(graph, cpuWeightsAll, accelerator.AcceleratorType != AcceleratorType.WebGL, Kernels.FusedDequantMatMul.OneLaunch(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), Kernels.FusedDequantMatMul.GatedTypes(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), Kernels.DenseRows.Joins(accelerator, quantizedWeightsTyped.ContainsKey), mixed: Kernels.FusedDequantMatMul.MixedLaunch(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), parts: true, normTurns: Kernels.NormalizationKernels.NormTurns && accelerator.AcceleratorType == AcceleratorType.Cuda);
        onProgress?.Invoke("build_graph", 100);

        // Extract small constant values
        graph.ConstantData ??= new Dictionary<string, int[]>();
        var constantFloatValues = new Dictionary<string, float[]>();
        foreach (var (name, shape) in graph.Initializers)
        {
            int elems = TensorHelpers.ElementCount(shape);
            if (elems > 0 && elems <= 64 && cpuWeightsAll.TryGetValue(name, out var data))
            {
                constantFloatValues[name] = data;
                graph.ConstantData[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                graph.FloatConstantData ??= new Dictionary<string, float[]>();
                graph.FloatConstantData[name] = data.ToArray();
            }
        }

        // Snapshot CLEAN (pre-fold) constants for dynamic-shape recompiles (see the streaming path).
        var constSeed = graph.ConstantData != null ? new Dictionary<string, int[]>(graph.ConstantData) : null;
        var floatSeed = graph.FloatConstantData != null ? new Dictionary<string, float[]>(graph.FloatConstantData) : null;

        // Compile graph
        onProgress?.Invoke("compile", 0);
        var registry = new OperatorRegistry(accelerator);
        // Qwen4: the PLE n-gram hash + row reads run on the host; the PLEEmbed node asks the registry for them.
        if (graph.Nodes.Any(n => n.OpType == "PLEEmbed")) registry.PleSource = GGUF.PleEmbedSource.TryCreate(ggufModel);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        Kernels.ExpertStore? experts = null;
        // declared out here: a load that ends early frees them too (they are not the pool's: gigabytes of a model stayed on the device until a garbage collection)
        var quantizedBuffers = new List<MemoryBuffer1D<byte, Stride1D.Dense>>(); // keep alive
        // Transpose-on-upload temps that must outlive this sync entry point on browser
        // backends (Synchronize() only flushes there) — owned by the session.
        var transposeTemps = new List<IDisposable>();
        // Native BF16/F16 linear-weight transposed buffers (FromLowP-backed) — owned by the session.
        var lowPBuffers = new List<IDisposable>(); var lowPOf = new Dictionary<string, IDisposable[]>();       // the second: whose they are, for a model with a graph that runs once
        try
        {
        var compiled = new GraphCompiler(registry) { EnableOptimization = true }.Compile(graph);
        onProgress?.Invoke("compile", 100);

        // Upload weights to GPU
        onProgress?.Invoke("upload", 0);
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        var gpuWeights = new Dictionary<string, Tensor>();
        var gpuQuantizedWeights = new Dictionary<string, ArrayView1D<byte, Stride1D.Dense>>();
        var quantizedTypes = new Dictionary<string, GGUF.GGMLType>();
        // Tied-embed aliases share one byte[]; dedupe by reference so the compressed
        // table is uploaded ONCE and serves both Gather and the LM-head MatMul.
        var uploadedQuant = new Dictionary<byte[], ArrayView1D<byte, Stride1D.Dense>>(
            ReferenceEqualityComparer.Instance);
        int loaded = 0; var loadedGraph = WithOnce(graph);
        experts = Kernels.ExpertStore.ForModel(accelerator, graph, ggufModel, quantizedWeightsTyped, expertCacheBytes);
        // a graph that somebody changes (training) reads its matrices in the file's order
        if (graphTransform == null) Kernels.InterleavedRows.Take16Bit(accelerator, loadedGraph, quantizedWeightsTyped, lowPWeightsTyped);
        var asHalf = Kernels.HalfWeights.Of(accelerator, loadedGraph);
        var inRows = graphTransform != null ? new() : Kernels.InterleavedRows.Of(accelerator, loadedGraph, quantizedWeightsTyped.Keys, n => quantizedWeightsTyped[n].Type, n => quantizedWeightsTyped[n].Bytes);
        using var ordered = new Kernels.InterleavedRows(accelerator);
        foreach (var (name, data) in cpuWeightsAll)
        {
            if (loadedGraph.Initializers.TryGetValue(name, out var shape))
            {
                if (experts?.Contains(name) == true)
                {
                    experts.Fill(name, quantizedWeightsTyped[name].Bytes);
                    quantizedTypes[name] = quantizedWeightsTyped[name].Type;
                    gpuWeights[name] = Tensor.ShapeOnly(shape, name);
                }
                else if (quantizedWeightsTyped.TryGetValue(name, out var qw))
                {
                    if (!uploadedQuant.TryGetValue(qw.Bytes, out var qView))
                    {
                        // Pad to a 4-byte multiple: the fused kernels read the bytes as
                        // packed int32 words (Cast<byte,int> truncates a ragged tail) and
                        // WebGPU requires 4-byte buffer sizes anyway.
                        int padded = (qw.Bytes.Length + 3) & ~3;
                        var qBuf = accelerator.Allocate1D<byte>(padded);
                        qBuf.View.SubView(0, qw.Bytes.Length).CopyFromCPU(qw.Bytes);
                        qView = qBuf.View;
                        quantizedBuffers.Add(qBuf);
                        uploadedQuant[qw.Bytes] = qView;
                        if (inRows.TryGetValue(name, out var size)) ordered.Interleave(qView, size.Outputs, size.Inputs, qw.Type);
                    }
                    gpuQuantizedWeights[name] = qView;
                    quantizedTypes[name] = inRows.ContainsKey(name) ? Kernels.InterleavedRows.Kept(qw.Type) : qw.Type;
                    // Shape-tracking entry only - the floats never exist. ShapeOnly
                    // carries no buffer (a full F32 rent here would be ~4GB for a
                    // gemma-class embedding) and fails loudly if any op reads .Data.
                    gpuWeights[name] = Tensor.ShapeOnly(shape, name);
                }
                else if (lowPWeightsTyped.TryGetValue(name, out var lp))
                {
                    // Native BF16/F16 linear weight: upload packed bytes, transpose in the element dtype to
                    // the declared [K, N], wrap as a FromLowP tensor (NO f32 upcast — half the VRAM). The
                    // src [N,K] byte temp is freed after the transpose (browser: outlive the sync entry).
                    int padded = (lp.Bytes.Length + 3) & ~3;
                    var srcBuf = accelerator.Allocate1D<byte>(padded);
                    srcBuf.View.SubView(0, lp.Bytes.Length).CopyFromCPU(lp.Bytes);
                    int ownedBefore = lowPBuffers.Count; gpuWeights[name] = WrapLowPWeight(accelerator, registry.Transpose, srcBuf, lp, shape, name, lowPBuffers, asHalf.Contains(name)); if (graph.Once != null) lowPOf[name] = lowPBuffers.Skip(ownedBefore).ToArray();
                    accelerator.Flush();
                    if (accelerator.AcceleratorType is AcceleratorType.Wasm
                        or AcceleratorType.WebGL or AcceleratorType.WebGPU)
                        transposeTemps.Add(srcBuf);
                    else
                        srcBuf.Dispose();
                }
                else if (data.Length > 0)
                {
                    if (transposeOnUpload.Contains(name))
                    {
                        // GGUF storage is [N rows][K contig] but the declared MatMul B is
                        // [K, N] row-major: one-time GPU transpose at load (never a CPU
                        // pass - unacceptable in interpreted Blazor WASM). shape = [K, N]
                        // declared; the raw floats are its reverse.
                        var temp = accelerator.Allocate1D(data); int ownedBefore = lowPBuffers.Count;
                        if (asHalf.Contains(name) && Kernels.HalfWeights.TryTake(accelerator, registry.Transpose, temp.View, shape, name, lowPBuffers) is { } half)
                        {
                            temp.Dispose(); gpuWeights[name] = half; if (graph.Once != null) lowPOf[name] = lowPBuffers.Skip(ownedBefore).ToArray(); loaded++; continue;
                        }
                        var final = pool.AllocatePermanent(shape, name);
                        registry.Transpose.Transpose(temp.View, final.Data,
                            new[] { shape[1], shape[0] }, new[] { 1, 0 });
                        // Flush so the transpose is no longer pending in a command encoder.
                        // Flush() (sync submit) is the 4.12.0 contract here — NOT Synchronize(),
                        // which now throws on browser (submit+wait is desktop-only). The intent was
                        // always submit-only, as the note below describes.
                        accelerator.Flush();
                        // On the BROWSER backends this only FLUSHES — it cannot drain
                        // in-flight work on the single Blazor thread, so the transpose may still
                        // be queued and the temp buffer must OUTLIVE this sync entry point.
                        // Disposing it here made the deferred Wasm dispatch read a freed
                        // SharedArrayBuffer region → "RangeError: offset is out of bounds" at
                        // the first real SynchronizeAsync (2026-06-12). Desktop Synchronize()
                        // drains, so there the temp can be freed immediately.
                        if (accelerator.AcceleratorType is AcceleratorType.Wasm
                            or AcceleratorType.WebGL or AcceleratorType.WebGPU)
                            transposeTemps.Add(temp);
                        else
                            temp.Dispose();
                        gpuWeights[name] = final;
                    }
                    else
                    {
                        gpuWeights[name] = pool.AllocatePermanent(data, shape, name);
                    }
                }
                loaded++;
            }
        }
        onProgress?.Invoke("upload", 100);

        int qCount = gpuQuantizedWeights.Count;
        if (VerboseLogging) Console.WriteLine($"[InferenceSession] GGUF: {ggufModel.Name} ({ggufModel.Architecture}), {compiled.Nodes.Length} nodes, {loaded} weights ({qCount} quantized, {uploadedQuant.Count} buffers), {ggufModel.BlockCount} layers");

        registry.QuantizedWeightTypes = quantizedTypes.Count > 0 ? quantizedTypes : null;
        if (graph.Once is { } once)
        {
            using var first = OnceExecutor(accelerator, registry, once, cpuWeightsAll, gpuWeights, gpuQuantizedWeights);
            KeepOnce(once, first.Run(new Dictionary<string, Tensor>()), pool, gpuWeights); accelerator.Flush();
            FreeOnce(graph, once, gpuWeights, gpuQuantizedWeights, quantizedBuffers, lowPBuffers, lowPOf);
        }
        var executor = new GraphExecutor(accelerator, compiled, gpuWeights, constantFloatValues,
            quantizedWeights: gpuQuantizedWeights.Count > 0 ? gpuQuantizedWeights : null);
        onProgress?.Invoke("ready", 100);

        var ownedDisposables = quantizedBuffers.Cast<IDisposable>().Concat(transposeTemps).Concat(lowPBuffers).ToList();
        if (experts != null) { experts.OpenFor(expertCacheBytes); registry.Experts = experts; ownedDisposables.Add(experts); }
        if (Kernels.ExpertRouting.EnabledOn(accelerator) && (registry.Routing = Kernels.ExpertRouting.ForModel(accelerator, graph, Operators.MoEOperator.FewTokens)) is { } routing) ownedDisposables.Add(routing);
        var session = new InferenceSession(accelerator, registry, compiled, executor, pool, gpuWeights)
        {
            ModelName = graph.Name,
            _denseAttentionLimit = GGUF.GGUFGraphBuilder.DenseAttentionLimit(ggufModel),
            _ownedBuffers = ownedDisposables.Count > 0 ? ownedDisposables : null
        };
        session.EnableShapeRecompilation(graph, constSeed, floatSeed, enableOptimization: true);
        session.ReadPromptsInParts(ggufModel, graph, lastPositionLogits); GGUF.GgufSupport.Warn(ggufModel);
        return session;
        }
        catch
        {
            try { poolOnFailure?.Dispose(); } catch { /* the build's own failure is the one to report */ }
            foreach (var built in quantizedBuffers.Cast<IDisposable>().Concat(transposeTemps).Concat(lowPBuffers)) try { built.Dispose(); } catch { }
            try { experts?.Dispose(); } catch { }
            try { registry.Dispose(); } catch { }
            throw;
        }
    }

    /// <summary>
    /// Create an InferenceSession from a .gguf FILE PATH by STREAMING — the only way to load a model larger
    /// than ~2 GB (a single byte[] caps there; gemma4:12b is 7 GB). Opens an async, seekable FileStream and
    /// delegates to <see cref="CreateFromGGUFStreamAsync"/>. The path may be any one file of a split model
    /// (name-00001-of-00003.gguf): the others are opened from the same folder. The files are closed when the load is
    /// done, or with the session when the model reads them during inference (<see cref="ReadsGgufSource"/>).
    /// </summary>
    public static async Task<InferenceSession> CreateFromGGUFFileAsync(
        Accelerator accelerator, string ggufPath,
        Action<string, int>? onProgress = null, CancellationToken ct = default, bool acceptInputsEmbeds = false,
        Action<ModelGraph, Dictionary<string, float[]>>? graphTransform = null, long? expertCacheBytes = null, bool? lastPositionLogits = null, int contextTokens = 4096, Kernels.KVCachePrecision kvPrecision = Kernels.KVCachePrecision.F16,
        bool withMtp = false, bool withPictures = false)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        return await FromOwnSourceAsync(GGUF.GGUFSplitStream.OpenFile(ggufPath), source => CreateFromGGUFStreamAsync(accelerator, source, onProgress, ct, acceptInputsEmbeds, graphTransform: graphTransform, expertCacheBytes: expertCacheBytes, lastPositionLogits: lastPositionLogits, contextTokens: contextTokens, kvPrecision: kvPrecision, withMtp: withMtp, withPictures: withPictures)).ConfigureAwait(false);
    }

    /// <summary>The session of a file opened for it: closed when the load is done, or with the session when the model reads it while it runs (<see cref="ReadsGgufSource"/>).</summary>
    internal static async Task<InferenceSession> FromOwnSourceAsync(Stream source, Func<Stream, Task<InferenceSession>> load)
    {
        bool keep = false;
        try
        {
            var session = await load(source).ConfigureAwait(false);
            keep = session.KeepSource(source);
            return session;
        }
        finally { if (!keep) await source.DisposeAsync().ConfigureAwait(false); }
    }

    /// <summary>Takes the file it was loaded from over, if it needs it any longer; false: the caller closes it.</summary>
    private bool KeepSource(Stream source)
    {
        if (ReadsGgufSource) (_ownedBuffers ??= new()).Add(source);
        return ReadsGgufSource;
    }

    /// <summary>True when the model reads its GGUF source during inference, not only while loading (Qwen4 gathers 16 rows of an 11.5 GB
    /// n-gram table per token; in a browser the experts of a model larger than the card stay in the file): the stream given to <see cref="CreateFromGGUFStreamAsync"/> must then stay open as long as the session.</summary>
    public bool ReadsGgufSource => _registry.PleSource != null || Experts?.FromFile == true;
    /// <inheritdoc cref="Operators.OperatorRegistry.PleStep"/>
    internal Operators.PleStep? PleStep { get => _registry.PleStep; set => _registry.PleStep = value; }
    internal GGUF.PleEmbedSource? PleSource => _registry.PleSource;
    internal int AlikeBlockSteps => (_registry.Resolve("BlockSelect") as Operators.BlockSelectOperator)?.AlikeSteps ?? 0;

    /// <summary>The routed experts of a model that keeps only part of them on the device; null when all of them are.</summary>
    internal Kernels.ExpertStore? Experts => _registry.Experts;
    /// <summary>The device side of the experts' choice; null: the host chooses.</summary>
    internal Kernels.ExpertRouting? Routing => _registry.Routing;
    /// <summary>Tensors rented from the session's pool and not given back.</summary>
    internal int LivePoolBuffers => _executor.Pool.RentedBuffers().Count;

    /// <summary>
    /// Create an InferenceSession from a SEEKABLE .gguf stream by STREAMING the weights to the GPU — never
    /// materializing the whole model as a byte[] (impossible past ~2 GB). The header is parsed async; small
    /// F32/F16 tensors (norms/scales) are read on demand; the bulk quantized weights (Q4_K/Q6_K, the 7 GB)
    /// stream tensor-by-tensor straight to GPU byte buffers via <see cref="BufferPool.AllocateQuantizedBytesFromStreamAsync"/>.
    /// The stream must outlive this call (it is read here) and be seekable; when <see cref="ReadsGgufSource"/> is true for the
    /// returned session it must outlive the session. A split model: <see cref="GGUF.GGUFSplitStream"/>. Mirrors <see cref="CreateFromGGUF"/>
    /// (byte[]); the only difference is the quantized upload path.
    /// </summary>
    /// <param name="expertCacheBytes">Mixture-of-experts models: the device memory for the routed experts. Null = all of them on the device when the model
    /// fits its free memory, otherwise a pool in what is left (desktop CUDA and AMD OpenCL report free memory; in a browser with WebGPU it is measured, <see cref="DeviceRoom"/>; elsewhere only with
    /// <see cref="Accelerator.DeviceMemoryBudgetBytes"/>). A size = a pool of that size. 0 = always all on the device. With a pool every expert also stays in
    /// host memory, and the ones a token needs are uploaded when they are missing; or in the model's file, in a browser and where host memory has no room for them (<see cref="ReadsGgufSource"/>). The output is the same either way.</param>
    /// <param name="lastPositionLogits">True: the logits output has one row, the last position's (all that sampling reads; every position's logits are
    /// 1 GB per 1,000 prompt tokens with a 248,320-token vocabulary). Null = <see cref="GGUF.GGUFGraphBuilder.EnableLastPositionLogits"/>.</param>
    /// <param name="contextTokens">The longest context the session is for: a pool of experts whose size is chosen here leaves room for the K/V store and state of that many tokens.</param>
    /// <param name="kvPrecision">What that K/V store will hold (<see cref="Kernels.GGUFDecodeKVCache"/>).</param>
    public static async Task<InferenceSession> CreateFromGGUFStreamAsync(
        Accelerator accelerator, Stream stream,
        Action<string, int>? onProgress = null, CancellationToken ct = default, bool acceptInputsEmbeds = false, GGUF.GGUFModel? parsedHeader = null,
        Action<ModelGraph, Dictionary<string, float[]>>? graphTransform = null, long? expertCacheBytes = null, bool? lastPositionLogits = null, int contextTokens = 4096, Kernels.KVCachePrecision kvPrecision = Kernels.KVCachePrecision.F16,
        bool withMtp = false, bool withPictures = false)
    {
        // before any kernel of the model is built, the stored ones too: a recorded step that can stop needs their sources
        if (Kernels.ExpertRouting.EnabledOn(accelerator) && accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web) await web.EnableStoppablePlansAsync().ConfigureAwait(false);
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);   // starts the stored shaders' import while the model parses; the first run awaits it before its kernels load (browser WebGPU; awaiting it here put its OPFS read ahead of the parse: ~72 ms of a return visit's create, Bones 2026-11-26)
        if (!stream.CanSeek)
            throw new ArgumentException("CreateFromGGUFStreamAsync requires a seekable stream.", nameof(stream));

        onProgress?.Invoke("parse", 0);
        // parsedHeader: the caller already parsed this stream's header (GgufGenerator.CreateAsync chose its engine from it): the bytes are not parsed twice
        var ggufModel = parsedHeader ?? await GGUF.GGUFParser.ParseHeaderAsync(stream, ct).ConfigureAwait(false);
        ggufModel.RequireAllFiles();
        ggufModel.SourceStream = stream;
        onProgress?.Invoke("parse", 100);

        onProgress?.Invoke("build_graph", 0);
        // The build RECORDS the tensors it consumes on the host (norms, biases, an F16 / F32 embedding table) instead of reading them: a sync
        // Stream.Read throws on an async-only browser stream. They are read async right after, and only they: the quantized and native F16 / BF16
        // linear weights stream to the device later. (Until 2026-11-29 every non-quantized tensor was pre-read into byte[] and kept: audit V1.)
        ggufModel.DeferredHostReads = new(); long building = System.Diagnostics.Stopwatch.GetTimestamp();
        withMtp &= GGUF.GGUFGraphBuilder.HasMtp(ggufModel);
        var (graph, cpuWeightsAll, quantizedWeightsTyped, transposeOnUpload, lowPWeightsTyped) = withMtp ? GGUF.GGUFGraphBuilder.BuildTrunkForMtp(ggufModel, lastPositionLogits, withPictures)
            : GGUF.GGUFGraphBuilder.BuildGraph(ggufModel, acceptInputsEmbeds, lastPositionLogits, withPictures);
        if (ggufModel.GivesHidden) graph.Outputs.Add(new GraphValueInfo { Name = GGUF.GGUFGraphBuilder.FinalHidden, Shape = new[] { 1, -1, (int)ggufModel.EmbeddingLength } });       // a draft model starts from it
        // The MTP block is a graph of its own; its weights load with the trunk's. "loaded" is what the upload and the expert store see: both graphs' nodes and weights.
        ModelGraph? mtpGraph = null; var loadedGraph = WithOnce(graph);
        if (withMtp)
        {
            var mtp = GGUF.GGUFGraphBuilder.BuildMtpGraph(ggufModel, withPictures); mtpGraph = mtp.Graph;
            foreach (var (n, w) in mtp.Weights) cpuWeightsAll.TryAdd(n, w);
            foreach (var (n, w) in mtp.QuantizedWeights) quantizedWeightsTyped.TryAdd(n, w);
            foreach (var (n, w) in mtp.LowPWeights) lowPWeightsTyped.TryAdd(n, w);
            transposeOnUpload.UnionWith(mtp.TransposeOnUpload);
            loadedGraph = new ModelGraph { Name = graph.Name }; loadedGraph.Nodes.AddRange(graph.Nodes); loadedGraph.Nodes.AddRange(mtpGraph.Nodes);
            foreach (var (n, shape) in graph.Initializers.Concat(mtpGraph.Initializers)) loadedGraph.Initializers.TryAdd(n, shape);
        }
        double built = System.Diagnostics.Stopwatch.GetElapsedTime(building).TotalMilliseconds;
        await ggufModel.FillDeferredHostReadsAsync(cpuWeightsAll, ct).ConfigureAwait(false);
        long fusing = System.Diagnostics.Stopwatch.GetTimestamp();
        graphTransform?.Invoke(graph, cpuWeightsAll);   // as CreateFromGGUF(..., graphTransform): before compile and upload
        if (GGUF.StepFusion.Enabled)
        {
            GGUF.StepFusion.Apply(graph, cpuWeightsAll, accelerator.AcceleratorType != AcceleratorType.WebGL, Kernels.FusedDequantMatMul.OneLaunch(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), Kernels.FusedDequantMatMul.GatedTypes(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), Kernels.DenseRows.Joins(accelerator, quantizedWeightsTyped.ContainsKey), mixed: Kernels.FusedDequantMatMul.MixedLaunch(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), parts: true, normTurns: Kernels.NormalizationKernels.NormTurns && accelerator.AcceleratorType == AcceleratorType.Cuda);
            if (TraceWeightLoad) Console.WriteLine($"[GGUF-WL] the graph        : built in {built:F0} ms, {GGUF.GGUFModel.LastHydrateTensors} small tensors read in {GGUF.GGUFModel.LastHydrateMs:F0} ms ({GGUF.GGUFModel.LastHydrateTogether} in one call), launches joined in {System.Diagnostics.Stopwatch.GetElapsedTime(fusing).TotalMilliseconds:F0} ms");
            if (mtpGraph != null) GGUF.StepFusion.Apply(mtpGraph, cpuWeightsAll, accelerator.AcceleratorType != AcceleratorType.WebGL, Kernels.FusedDequantMatMul.OneLaunch(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), Kernels.FusedDequantMatMul.GatedTypes(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), Kernels.DenseRows.Joins(accelerator, quantizedWeightsTyped.ContainsKey), mixed: Kernels.FusedDequantMatMul.MixedLaunch(accelerator, n => quantizedWeightsTyped.TryGetValue(n, out var q) ? q.Type : null), parts: true, normTurns: Kernels.NormalizationKernels.NormTurns && accelerator.AcceleratorType == AcceleratorType.Cuda);
        }
        onProgress?.Invoke("build_graph", 100);

        // Small constants (identical to CreateFromGGUF).
        graph.ConstantData ??= new Dictionary<string, int[]>();
        var constantFloatValues = new Dictionary<string, float[]>();
        foreach (var (name, shape) in graph.Initializers)
        {
            int elems = TensorHelpers.ElementCount(shape);
            if (elems > 0 && elems <= 64 && cpuWeightsAll.TryGetValue(name, out var data))
            {
                constantFloatValues[name] = data;
                graph.ConstantData[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                graph.FloatConstantData ??= new Dictionary<string, float[]>();
                graph.FloatConstantData[name] = data.ToArray();
            }
        }

        // Snapshot the CLEAN (pre-fold) constants so dynamic-shape recompiles reseed correctly (decoders
        // run at a growing seq length — without recompilation the graph stays pinned to the seq=1 compile
        // shape and silently ignores all but the first token).
        var constSeed = graph.ConstantData != null ? new Dictionary<string, int[]>(graph.ConstantData) : null;
        var floatSeed = graph.FloatConstantData != null ? new Dictionary<string, float[]>(graph.FloatConstantData) : null;

        await ShaderCacheStore.ImportOnceAsync(accelerator);   // compiling loads kernels (the BatchNorm fold): the stored shaders first (started before the parse)
        onProgress?.Invoke("compile", 0);
        var registry = new OperatorRegistry(accelerator);
        if (withPictures) registry.Pictures = new Kernels.ContextPictures(accelerator) { Sections = GGUF.GGUFGraphBuilder.RopeSections(ggufModel) is { } r ? (r[1], r[2]) : (0, 0), Interleaved = ggufModel.Architecture != "qwen2vl", CountedAsText = GGUF.GGUFGraphBuilder.RopeSections(ggufModel) == null, SeeThemselves = GGUF.GGUFGraphBuilder.PicturesSeeThemselves(ggufModel) };
        // Qwen4: the PLE n-gram hash + row reads run on the host; the PLEEmbed node asks the registry for them.
        if (graph.Nodes.Any(n => n.OpType == "PLEEmbed")) registry.PleSource = GGUF.PleEmbedSource.TryCreate(ggufModel);
        // 12-15 (Lore, SpawnGen on a BrowserStack Mac): a session build that fails part-way disposes what it built. Abandoned, the weight buffers
        // were finalized later (a GC in the NEXT load), releasing JS buffers an upload record still named; that load then failed at once
        // ("ilgpuWebGPUPlan.submitBatch: upload target ... is not held"). Disposed, each buffer submits its pending work first.
        BufferPool? poolOnFailure = null;
        Kernels.ExpertStore? experts = null;
        // declared out here: a load that ends early frees them too (they are not the pool's: gigabytes of a model stayed on the device until a garbage collection)
        var quantizedBuffers = new List<MemoryBuffer1D<byte, Stride1D.Dense>>();
        // Native BF16/F16 linear-weight transposed buffers (FromLowP-backed) — owned by the session.
        var lowPBuffers = new List<IDisposable>(); var lowPOf = new Dictionary<string, IDisposable[]>();       // the second: whose they are, for a model with a graph that runs once
        try
        {
        var compiled = new GraphCompiler(registry) { EnableOptimization = true }.Compile(graph);
        onProgress?.Invoke("compile", 100);

        onProgress?.Invoke("upload", 0);
        var pool = new BufferPool(accelerator);
        poolOnFailure = pool;
        var gpuWeights = new Dictionary<string, Tensor>();
        var gpuQuantizedWeights = new Dictionary<string, ArrayView1D<byte, Stride1D.Dense>>();
        var quantizedTypes = new Dictionary<string, GGUF.GGMLType>();
        // Dedup tied-embed aliases: stream-offset key (boxed long compares by value) for streamed tensors,
        // byte[] reference for any in-memory ones — one Dictionary<object,...> handles both.
        var uploadedQuant = new Dictionary<object, ArrayView1D<byte, Stride1D.Dense>>();
        int loaded = 0;

        // ── Weight-upload accounting (TraceWeightLoad) ──────────────────────────────────────────────
        // 🔴 THE QUESTION THIS ANSWERS: does any bulk weight cross into the .NET heap on its way to the
        // GPU? Rule 4 - browser bulk data stays in JS end to end; the WASM managed heap is small and the
        // crossing IS the cost. The ONNX loader has had this accounting for a while ([WL SUMMARY]); the
        // GGUF path had none, so a 6.87 GB model spending 343 s in "upload" was completely opaque.
        // 🔴 SPLIT READ FROM WRITE. Knowing the bulk path is zero-copy is not the same as knowing where
        // its time goes: BrowserStreamUpload reads a chunk from the torrent/OPFS stream and then hands it
        // to queue.writeBuffer, and only one of those is the bottleneck. The counters already exist -
        // BrowserBufferPolicy.TraceStreamUploadTiming - and were simply never switched on for a load.
        bool _wlTraceStream = TraceWeightLoad;
        if (_wlTraceStream)
        {
            SpawnDev.ILGPU.BrowserBufferPolicy.ResetStreamUploadTiming();
            SpawnDev.ILGPU.BrowserBufferPolicy.TraceStreamUploadTiming = true;
            // ⚠️ This used to also switch on WebTorrent's AsyncFSChunkStore / Torrent.EnsurePiece counters,
            // to attribute the stream READ to a ranged torrent-store read. Those counters left with the
            // WebTorrent dependency, and they measured a store the default path no longer uses - a model now
            // streams from a plain OPFS file, so there are no pieces to wait on and no chunk store in the
            // way. What remains (BrowserBufferPolicy's read-vs-write split below) is the part that was ever
            // transport-independent, and it still answers the question that matters: stream READ or GPU WRITE.
        }
        long _wlQuantBytes = 0, _wlLowPBytes = 0, _wlHostBytes = 0, _wlTransposeBytes = 0;
        int _wlQuantN = 0, _wlLowPN = 0, _wlHostN = 0, _wlTransposeN = 0, _wlDedup = 0;
        double _wlQuantMs = 0, _wlLowPMs = 0, _wlHostMs = 0, _wlTransposeMs = 0;
        var _wlHostWorst = new List<(string Name, long Bytes, double Ms)>();
        int _wlTotal = cpuWeightsAll.Count, _wlLastPct = -1;
        // with the MTP block: its own K/V store, and the trunk's residual of the parts of a prompt that run together
        long besides = !withMtp ? 0 : MtpBlock.DeviceBytes(ggufModel, contextTokens, kvPrecision);
        if (expertCacheBytes == null) await DeviceRoom.LimitAsync(accelerator, Kernels.ExpertStore.NeedOf(accelerator, loadedGraph, ggufModel, contextTokens, kvPrecision, besides), ct).ConfigureAwait(false);      // in a browser: how much is there?
        long freeBefore = 0, freeUploaded = 0; if (TraceWeightLoad) accelerator.TryGetFreeMemory(out freeBefore);
        experts = Kernels.ExpertStore.ForModel(accelerator, loadedGraph, ggufModel, quantizedWeightsTyped, expertCacheBytes, contextTokens, kvPrecision, besides,
            besidesLater: withMtp && contextTokens > Kernels.ExpertStore.FirstTokens ? MtpBlock.KvBytes(ggufModel, contextTokens, kvPrecision) - MtpBlock.KvBytes(ggufModel, Kernels.ExpertStore.FirstTokens, kvPrecision) : 0);
        if (graphTransform == null) Kernels.InterleavedRows.Take16Bit(accelerator, loadedGraph, quantizedWeightsTyped, lowPWeightsTyped);
        var asHalf = Kernels.HalfWeights.Of(accelerator, loadedGraph);
        var inRows = graphTransform != null ? new() : Kernels.InterleavedRows.Of(accelerator, loadedGraph, quantizedWeightsTyped.Keys, n => quantizedWeightsTyped[n].Type,
            n => quantizedWeightsTyped[n] is { StreamOffset: >= 0 } q ? q.StreamOffset : quantizedWeightsTyped[n].Bytes);
        using var ordered = new Kernels.InterleavedRows(accelerator);
        // those that only the graph that runs once needs are freed behind it, so they keep buffers of their own
        var together = WeightBlocks.For(accelerator, quantizedWeightsTyped.Where(w => w.Value.StreamOffset >= 0 && experts?.Contains(w.Key) != true && loadedGraph.Initializers.ContainsKey(w.Key) && (graph.Once == null || graph.Initializers.ContainsKey(w.Key))).Select(w => (w.Value.StreamOffset, w.Value.StreamByteSize)), quantizedBuffers);

        // in the order of the file: read over HTTP in the browser, a step back asks again for what was on its way (Qwen2.5 0.5B, 676 MB, took 2.9 GB in the graph's order)
        long Place(string name) => quantizedWeightsTyped.TryGetValue(name, out var q) ? q.StreamOffset : lowPWeightsTyped.TryGetValue(name, out var l) ? l.StreamOffset : -1;
        // the weights as the loop below will ask for them, but not those that are no whole number of 32-bit words: they come through .NET
        await using var weights = Hub.ReadAheadStream.Over(stream, cpuWeightsAll.Keys.Where(n => loadedGraph.Initializers.ContainsKey(n) && experts?.Contains(n) != true && Place(n) >= 0).OrderBy(Place)
            .Select(n => (At: Place(n), Bytes: quantizedWeightsTyped.TryGetValue(n, out var q) ? q.StreamByteSize : lowPWeightsTyped[n].StreamByteSize)).Where(w => w.Bytes % 4 == 0), BufferPool.StreamPiece, ct) is Hub.ReadAheadStream ahead ? ahead : null;
        var from = weights ?? stream;
        foreach (var (name, data) in cpuWeightsAll.OrderBy(w => Place(w.Key)))
        {
            long _wlT0 = System.Diagnostics.Stopwatch.GetTimestamp();
            if (!loadedGraph.Initializers.TryGetValue(name, out var shape)) continue;

            if (experts?.Contains(name) == true)
            {
                if (experts.StaysInFile) experts.LeaveInFile(name, ggufModel);
                else await using (var bytes = ggufModel.OpenTensorStream(name)) await experts.FillAsync(name, bytes, ct).ConfigureAwait(false);
                quantizedTypes[name] = quantizedWeightsTyped[name].Type;
                gpuWeights[name] = Tensor.ShapeOnly(shape, name);
            }
            else if (quantizedWeightsTyped.TryGetValue(name, out var qw))
            {
                object dedupKey = qw.StreamOffset >= 0 ? qw.StreamOffset : qw.Bytes;
                if (!uploadedQuant.TryGetValue(dedupKey, out var qView))
                {
                    MemoryBuffer1D<byte, Stride1D.Dense>? qBuf = null;
                    if (qw.StreamOffset >= 0 && together?.TryTake(qw.StreamOffset, qw.StreamByteSize, out qView) == true)
                        try { await pool.FillQuantizedBytesFromStreamAsync(qView, from, qw.StreamOffset, qw.StreamByteSize, ct).ConfigureAwait(false); }
                        catch (InvalidDataException ex) { throw new InvalidDataException($"quantized tensor '{name}' (type={qw.Type}, shape=[{string.Join(",", shape)}]): {ex.Message}", ex); }
                    else if (qw.StreamOffset >= 0)
                        try { qBuf = await pool.AllocateQuantizedBytesFromStreamAsync(from, qw.StreamOffset, qw.StreamByteSize, ct).ConfigureAwait(false); }
                        catch (InvalidDataException ex) { throw new InvalidDataException($"quantized tensor '{name}' (type={qw.Type}, shape=[{string.Join(",", shape)}]): {ex.Message}", ex); }
                    else
                    {
                        int padded = (qw.Bytes.Length + 3) & ~3;
                        qBuf = accelerator.Allocate1D<byte>(padded);
                        qBuf.View.SubView(0, qw.Bytes.Length).CopyFromCPU(qw.Bytes);
                    }
                    if (qBuf != null) { qView = qBuf.View; quantizedBuffers.Add(qBuf); }
                    uploadedQuant[dedupKey] = qView;
                    if (inRows.TryGetValue(name, out var size)) ordered.Interleave(qView, size.Outputs, size.Inputs, qw.Type);
                }
                else _wlDedup++;
                _wlQuantN++;
                _wlQuantBytes += qw.StreamOffset >= 0 ? qw.StreamByteSize : qw.Bytes.Length;
                _wlQuantMs += System.Diagnostics.Stopwatch.GetElapsedTime(_wlT0).TotalMilliseconds;
                gpuQuantizedWeights[name] = qView;
                quantizedTypes[name] = inRows.ContainsKey(name) ? Kernels.InterleavedRows.Kept(qw.Type) : qw.Type;
                gpuWeights[name] = Tensor.ShapeOnly(shape, name); // floats never exist (a Q6_K embed would be ~4 GB F32)
            }
            else if (lowPWeightsTyped.TryGetValue(name, out var lp))
            {
                // Native BF16/F16 linear weight: stream packed bytes straight to a GPU byte buffer, transpose
                // in the element dtype to the declared [K, N], wrap as a FromLowP tensor (NO f32 upcast = half
                // the VRAM + bandwidth). DRAIN before freeing the streamed byte temp (browser sync only flushes).
                MemoryBuffer1D<byte, Stride1D.Dense> srcBuf;
                try { srcBuf = await pool.AllocateQuantizedBytesFromStreamAsync(from, lp.StreamOffset, lp.StreamByteSize, ct).ConfigureAwait(false); }
                catch (InvalidDataException ex) { throw new InvalidDataException($"low-precision tensor '{name}' (shape=[{string.Join(",", shape)}]): {ex.Message}", ex); }
                int ownedBefore = lowPBuffers.Count; gpuWeights[name] = WrapLowPWeight(accelerator, registry.Transpose, srcBuf, lp, shape, name, lowPBuffers, asHalf.Contains(name)); if (graph.Once != null) lowPOf[name] = lowPBuffers.Skip(ownedBefore).ToArray();
                await accelerator.SynchronizeAsync().ConfigureAwait(false);
                srcBuf.Dispose();
                _wlLowPN++;
                _wlLowPBytes += lp.StreamByteSize;
                _wlLowPMs += System.Diagnostics.Stopwatch.GetElapsedTime(_wlT0).TotalMilliseconds;
            }
            else if (data.Length > 0)
            {
                if (transposeOnUpload.Contains(name))
                {
                    var temp = accelerator.Allocate1D(data); int ownedBefore = lowPBuffers.Count;
                    if (asHalf.Contains(name) && Kernels.HalfWeights.TryTake(accelerator, registry.Transpose, temp.View, shape, name, lowPBuffers) is { } half)
                    {
                        temp.Dispose(); gpuWeights[name] = half; if (graph.Once != null) lowPOf[name] = lowPBuffers.Skip(ownedBefore).ToArray(); loaded++; continue;
                    }
                    var final = pool.AllocatePermanent(shape, name);
                    registry.Transpose.Transpose(temp.View, final.Data, new[] { shape[1], shape[0] }, new[] { 1, 0 });
                    // DRAIN (not just flush) before disposing the temp: on browser backends a
                    // sync Synchronize() only flushes, so the transpose could still be in flight
                    // and a disposed temp becomes a freed-SharedArrayBuffer read (Wasm
                    // "RangeError: offset is out of bounds", 2026-06-12). This path is async —
                    // do it properly.
                    await accelerator.SynchronizeAsync().ConfigureAwait(false);
                    temp.Dispose();
                    gpuWeights[name] = final;
                    _wlTransposeN++;
                    _wlTransposeBytes += (long)data.Length * 4;
                    _wlTransposeMs += System.Diagnostics.Stopwatch.GetElapsedTime(_wlT0).TotalMilliseconds;
                }
                else
                {
                    gpuWeights[name] = pool.AllocatePermanent(data, shape, name);
                    _wlHostN++;
                    _wlHostBytes += (long)data.Length * 4;
                    var _hostMs = System.Diagnostics.Stopwatch.GetElapsedTime(_wlT0).TotalMilliseconds;
                    _wlHostMs += _hostMs;
                    if (TraceWeightLoad) _wlHostWorst.Add((name, (long)data.Length * 4, _hostMs));
                }
            }
            loaded++;

            // Per-weight progress. Without it "upload 0%" is followed by silence until "upload 100%",
            // which for a 12B model is nearly six minutes of nothing - indistinguishable from a hang.
            int _pct = _wlTotal > 0 ? (int)Math.Min(99, loaded * 100L / _wlTotal) : 0;
            if (_pct != _wlLastPct) { _wlLastPct = _pct; onProgress?.Invoke("upload", _pct); }
        }
        if (TraceWeightLoad)
        {
            double MB(long b) => b / 1048576.0; accelerator.TryGetFreeMemory(out freeUploaded);
            Console.WriteLine($"[GGUF-WL] device memory   : {MB(freeBefore):F0} MB free before the weights, {MB(freeUploaded):F0} behind them: {MB(freeBefore - freeUploaded):F0} MB for {MB(_wlQuantBytes + _wlLowPBytes + _wlHostBytes + _wlTransposeBytes):F0} MB of weights");
            Console.WriteLine($"[GGUF-WL] quantized-stream: {_wlQuantN,4} tensors {MB(_wlQuantBytes),9:F1} MB "
                + $"{_wlQuantMs,8:F0} ms  (zero-copy, {_wlDedup} tied aliases reused)");
            Console.WriteLine($"[GGUF-WL] lowp-stream     : {_wlLowPN,4} tensors {MB(_wlLowPBytes),9:F1} MB "
                + $"{_wlLowPMs,8:F0} ms  (zero-copy)");
            Console.WriteLine($"[GGUF-WL] host float[]    : {_wlHostN,4} tensors {MB(_wlHostBytes),9:F1} MB "
                + $"{_wlHostMs,8:F0} ms  <- MATERIALISED IN THE .NET HEAP");
            Console.WriteLine($"[GGUF-WL] host+transpose  : {_wlTransposeN,4} tensors {MB(_wlTransposeBytes),9:F1} MB "
                + $"{_wlTransposeMs,8:F0} ms  <- MATERIALISED IN THE .NET HEAP");
            foreach (var (n, b, ms) in _wlHostWorst.OrderByDescending(x => x.Bytes).Take(8))
                Console.WriteLine($"[GGUF-WL]   worst host copy: {MB(b),8:F1} MB {ms,7:F0} ms  {n}");
            Console.WriteLine($"[GGUF-WL] TOTAL host-materialised: {MB(_wlHostBytes + _wlTransposeBytes):F1} MB "
                + $"of {MB(_wlQuantBytes + _wlLowPBytes + _wlHostBytes + _wlTransposeBytes):F1} MB uploaded");

            // Where the zero-copy path actually spends itself: stream READ vs GPU WRITE.
            var _rd = SpawnDev.ILGPU.BrowserBufferPolicy.StreamReadMs;
            var _wr = SpawnDev.ILGPU.BrowserBufferPolicy.StreamWriteMs;
            var _by = SpawnDev.ILGPU.BrowserBufferPolicy.StreamBytes;
            var _ch = SpawnDev.ILGPU.BrowserBufferPolicy.StreamChunks;
            if (_ch == 0)
                Console.WriteLine("[GGUF-WL] zero-copy JS->GPU path NOT TAKEN (0 chunks) - the stream is "
                    + "not an IJSReadStream, so every byte went through the managed heap after all");
            else
            {
                Console.WriteLine($"[GGUF-WL] JS->GPU chunks: {_ch}, {MB(_by):F1} MB");
                Console.WriteLine($"[GGUF-WL]   stream READ (torrent/OPFS): {_rd,9:F0} ms "
                    + $"({MB(_by) / Math.Max(0.001, _rd / 1000.0),7:F1} MB/s)");
                Console.WriteLine($"[GGUF-WL]   GPU WRITE (writeBuffer)   : {_wr,9:F0} ms "
                    + $"({MB(_by) / Math.Max(0.001, _wr / 1000.0),7:F1} MB/s)");
                Console.WriteLine($"[GGUF-WL]   -> the bottleneck is the "
                    + (_rd > _wr ? "STREAM READ" : "GPU WRITE"));
            }
            // ⚠️ The per-read OPFS/torrent breakdown that used to print here (AsyncFSChunkStore read-call
            // counts, sync-handle open costs, ranged-read and piece-wait timings) came from WebTorrent's
            // chunk store. It left with the WebTorrent dependency, and it was measuring a store the default
            // delivery path no longer uses: a model now streams from a plain OPFS file, so there is no chunk
            // store and no piece to wait on. The read-vs-write split above is the transport-independent part
            // and is what actually names the bottleneck.
            SpawnDev.ILGPU.BrowserBufferPolicy.TraceStreamUploadTiming = false;
        }
        onProgress?.Invoke("upload", 100);

        if (VerboseLogging) Console.WriteLine($"[InferenceSession] GGUF(stream): {ggufModel.Name} ({ggufModel.Architecture}), {compiled.Nodes.Length} nodes, {loaded} weights ({gpuQuantizedWeights.Count} quantized, {uploadedQuant.Count} buffers), {ggufModel.BlockCount} layers");

        registry.QuantizedWeightTypes = quantizedTypes.Count > 0 ? quantizedTypes : null;
        if (graph.Once is { } once)
        {
            using var first = OnceExecutor(accelerator, registry, once, cpuWeightsAll, gpuWeights, gpuQuantizedWeights);
            KeepOnce(once, await first.RunAsync(new Dictionary<string, Tensor>()).ConfigureAwait(false), pool, gpuWeights); await accelerator.SynchronizeAsync().ConfigureAwait(false);
            FreeOnce(graph, once, gpuWeights, gpuQuantizedWeights, quantizedBuffers, lowPBuffers, lowPOf);
        }
        var executor = new GraphExecutor(accelerator, compiled, gpuWeights, constantFloatValues,
            quantizedWeights: gpuQuantizedWeights.Count > 0 ? gpuQuantizedWeights : null);
        if (TraceWeightLoad && experts != null && accelerator.TryGetFreeMemory(out long freeNow)) Console.WriteLine($"[GGUF-WL] before the pool  : {freeNow >> 20} MB free, {experts.Reserve >> 20} MB of it stay free ({besides >> 20} for the draft block)");
        if (experts != null) { experts.OpenFor(expertCacheBytes); registry.Experts = experts; }   // last: the pool takes what the rest of the model left
        onProgress?.Invoke("ready", 100);

        var session = new InferenceSession(accelerator, registry, compiled, executor, pool, gpuWeights)
        {
            ModelName = graph.Name,
            _ownedBuffers = (quantizedBuffers.Count > 0 || lowPBuffers.Count > 0)
                ? quantizedBuffers.Cast<IDisposable>().Concat(lowPBuffers).ToList() : null
        };
        if (experts != null) (session._ownedBuffers ??= new()).Add(experts);
        if (Kernels.ExpertRouting.EnabledOn(accelerator) && (registry.Routing = Kernels.ExpertRouting.ForModel(accelerator, loadedGraph, Operators.MoEOperator.FewTokens)) is { } routing) (session._ownedBuffers ??= new()).Add(routing);
        // Dynamic-shape recompilation: a Run at a growing decode length recompiles (CPU-only; GPU weights
        // are reused) rather than running the seq=1 compile shape and dropping all but the first token.
        session.EnableShapeRecompilation(graph, constSeed, floatSeed, enableOptimization: true);
        // Hand the parsed header to the caller so nobody has to parse these bytes a second time.
        session.GgufModel = ggufModel;
        session._denseAttentionLimit = GGUF.GGUFGraphBuilder.DenseAttentionLimit(ggufModel);
        session.ReadPromptsInParts(ggufModel, graph, lastPositionLogits); GGUF.GgufSupport.Warn(ggufModel);
        if (mtpGraph != null) { session._mtp = new MtpBlock(session, mtpGraph, cpuWeightsAll, ggufModel); session._checks = new CheckSteps(graph); session._registry.FusedDequant.RowsAlike = true; }
        return session;
        }
        catch
        {
            await FreeFailedLoadAsync(accelerator, registry, quantizedBuffers, lowPBuffers, new IDisposable?[] { poolOnFailure, experts });
            throw;
        }
    }

    // ═══════════════════════════════════════════════════════════
    //  Native low-precision (BF16/F16) GGUF linear-weight upload
    // ═══════════════════════════════════════════════════════════
    // The GGUF loader keeps BF16/F16 linear weights NATIVE end-to-end: a packed-bytes GPU buffer is
    // reinterpreted as ArrayView<T> (zero-copy Cast), transposed in the element dtype from the on-disk
    // [N rows][K] storage to the declared MatMul-B [K, N], and wrapped as a FromLowP tensor (no f32
    // buffer). The MatMul/Gemm operators read it via MatMulLowPWeight<T> and decode at the MAC — half the
    // VRAM + upload bandwidth of the old GetTensorFloat32 upcast (no-needless-conversion).

    /// <summary>Reinterpret a packed [N,K] byte buffer as <typeparamref name="T"/>, transpose to the
    /// declared [K, N], and wrap as a FromLowP tensor. The permanent transposed output buffer is added to
    /// <paramref name="owned"/>; the caller owns <paramref name="byteBuf"/> (free it AFTER the transpose
    /// has drained).</summary>
    private static Tensor WrapLowPTransposed<T>(Accelerator acc, Kernels.TransposeKernel transpose,
        MemoryBuffer1D<byte, Stride1D.Dense> byteBuf, int[] shapeKN, Tensors.TensorDataType dtype,
        string name, List<IDisposable> owned) where T : unmanaged
    {
        var srcNK = byteBuf.View.Cast<byte, T>();                       // zero-copy reinterpret, [N*K] elements
        var outBuf = acc.Allocate1D<T>((long)shapeKN[0] * shapeKN[1]);  // declared [K, N]
        // input declared as [N, K] = [shapeKN[1], shapeKN[0]]; perm [1,0] -> [K, N].
        transpose.Transpose(srcNK, outBuf.View, new[] { shapeKN[1], shapeKN[0] }, new[] { 1, 0 });
        owned.Add(outBuf);
        return Tensors.Tensor.FromLowP(outBuf.View, dtype, shapeKN, name);
    }

    /// <summary>Dispatch <see cref="WrapLowPTransposed{T}"/> on the native element dtype.</summary>
    private static Tensor WrapLowPWeight(Accelerator acc, Kernels.TransposeKernel transpose,
        MemoryBuffer1D<byte, Stride1D.Dense> byteBuf, GGUF.GGUFLowPWeight lp, int[] shape, string name,
        List<IDisposable> owned, bool asHalf = false) => lp.DType switch
        {
            Tensors.TensorDataType.BFloat16 when asHalf && Kernels.HalfWeights.TryTake(acc, transpose, byteBuf.View.Cast<byte, global::ILGPU.BFloat16>(), shape, name, owned) is { } half => half,
            Tensors.TensorDataType.BFloat16 => WrapLowPTransposed<global::ILGPU.BFloat16>(acc, transpose, byteBuf, shape, lp.DType, name, owned),
            Tensors.TensorDataType.Float16 => WrapLowPTransposed<global::ILGPU.Half>(acc, transpose, byteBuf, shape, lp.DType, name, owned),
            _ => throw new NotSupportedException($"GGUF native low-p weight '{name}': dtype {lp.DType} has no native upload path."),
        };

    // ═══════════════════════════════════════════════════════════
    //  SafeTensors
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Create from SafeTensors weights. Requires config.json for graph construction.
    /// If no config is provided, attempts to infer architecture from tensor names.
    /// </summary>
    public static InferenceSession CreateFromSafeTensors(
        Accelerator accelerator, byte[] safeTensorsBytes,
        Action<string, int>? onProgress = null,
        string? configJson = null)
    {
        onProgress?.Invoke("parse", 0);
        return CreateFromSafeTensorsFile(accelerator, SafeTensors.SafeTensorsParser.Parse(safeTensorsBytes), onProgress, configJson);
    }

    private static InferenceSession CreateFromSafeTensorsFile(Accelerator accelerator, SafeTensors.SafeTensorsFile stFile, Action<string, int>? onProgress, string? configJson)
    {
        // Parse config if provided, or create default
        var config = configJson != null
            ? Hub.HFModelConfig.Parse(configJson)
            : InferConfigFromTensors(stFile);

        onProgress?.Invoke("graph", 0);
        var graph = SafeTensors.SafeTensorsGraphBuilder.BuildGraph(config, stFile);

        onProgress?.Invoke("compile", 0);
        var registry = new Operators.OperatorRegistry(accelerator);
        var compiler = new Graph.GraphCompiler(registry);
        var compiled = compiler.Compile(graph);

        // Upload weights
        onProgress?.Invoke("upload", 0);
        var pool = new Tensors.BufferPool(accelerator);
        var weights = new Dictionary<string, Tensors.Tensor>();
        var constantFloatValues = new Dictionary<string, float[]>();

        foreach (var tensor in stFile.Tensors)
        {
            if (!compiled.InitializerNames.Contains(tensor.Name) &&
                !graph.Initializers.ContainsKey(tensor.Name)) continue;

            var data = stFile.GetTensorFloat32(tensor);
            if (data != null && data.Length > 0)
            {
                weights[tensor.Name] = pool.AllocatePermanent(data, tensor.Shape.Select(s => (int)s).ToArray(), tensor.Name);
                if (data.Length <= 64)
                    constantFloatValues[tensor.Name] = data;
            }
        }

        // Add scale constants for attention
        for (int L = 0; L < config.NumHiddenLayers; L++)
        {
            string scaleName = $"L{L}_scale";
            if (graph.Initializers.ContainsKey(scaleName))
            {
                float scale = 1f / MathF.Sqrt(config.HiddenSize / config.NumAttentionHeads);
                weights[scaleName] = pool.AllocatePermanent(new[] { scale }, new[] { 1 }, scaleName);
                constantFloatValues[scaleName] = new[] { scale };
            }
        }

        var executor = new Graph.GraphExecutor(accelerator, compiled, weights, constantFloatValues, registry: registry);
        onProgress?.Invoke("ready", 100);

        return new InferenceSession(accelerator, registry, compiled, executor, pool, weights)
        {
            ModelName = graph.Name
        };
    }

    /// <summary>Infer architecture config from tensor names when no config.json is available.</summary>
    private static Hub.HFModelConfig InferConfigFromTensors(SafeTensors.SafeTensorsFile stFile)
    {
        var config = new Hub.HFModelConfig();
        var names = stFile.Tensors.Select(t => t.Name).ToHashSet();

        // Detect model type from tensor naming pattern
        if (names.Any(n => n.StartsWith("model.layers.")))
            config.ModelType = "llama"; // LLaMA/Mistral naming
        else if (names.Any(n => n.StartsWith("transformer.h.")))
            config.ModelType = "gpt2";
        else if (names.Any(n => n.StartsWith("bert.")))
            config.ModelType = "bert";
        else
            config.ModelType = "llama"; // default

        // Count layers
        config.NumHiddenLayers = names
            .Where(n => n.Contains(".self_attn.q_proj.") || n.Contains(".attn.c_attn."))
            .Select(n => { var parts = n.Split('.'); for (int i = 0; i < parts.Length; i++) if (int.TryParse(parts[i], out var v)) return v; return -1; })
            .Where(v => v >= 0).DefaultIfEmpty(0).Max() + 1;

        // Infer hidden size from embedding weight
        var embedTensor = stFile.Tensors.FirstOrDefault(t =>
            t.Name == "model.embed_tokens.weight" || t.Name == "transformer.wte.weight");
        if (embedTensor != null && embedTensor.Shape.Length >= 2)
        {
            config.VocabSize = (int)embedTensor.Shape[0];
            config.HiddenSize = (int)embedTensor.Shape[1];
        }

        // Infer heads from Q projection shape
        var qTensor = stFile.Tensors.FirstOrDefault(t => t.Name.Contains("q_proj.weight"));
        if (qTensor != null && qTensor.Shape.Length >= 2)
            config.NumAttentionHeads = (int)(qTensor.Shape[0] / (config.HiddenSize / 128)); // rough estimate

        if (config.NumAttentionHeads <= 0)
            config.NumAttentionHeads = config.HiddenSize / 64; // fallback: 64-dim heads

        config.NumKeyValueHeads = config.NumAttentionHeads;
        config.IntermediateSize = config.HiddenSize * 4;
        config.ArchitectureFamily = "decoder";

        return config;
    }

    // ═══════════════════════════════════════════════════════════
    //  PyTorch
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Create from a PyTorch checkpoint (.pt, .pth, .bin), in the format of today or the one before PyTorch 1.6. No Python runs: the file's list of tensors is read, and its weights go the way of a SafeTensors file.
    /// Like there, the graph is built from config.json (given, or inside the archive); without one the architecture is inferred from the names of the tensors.
    /// </summary>
    public static InferenceSession CreateFromPyTorch(
        Accelerator accelerator, byte[] ptBytes,
        Action<string, int>? onProgress = null,
        string? configJson = null)
    {
        onProgress?.Invoke("parse", 0);
        var checkpoint = PyTorch.PyTorchLoader.Parse(ptBytes);
        return CreateFromSafeTensorsFile(accelerator, PyTorch.PyTorchLoader.ToSafeTensors(checkpoint), onProgress, configJson ?? checkpoint.ConfigJson);
    }

    // ═══════════════════════════════════════════════════════════
    //  CoreML
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Create from CoreML model (.mlmodel).
    /// Parses protobuf structure and extracts neural network layers.
    /// </summary>
    public static InferenceSession CreateFromCoreML(
        Accelerator accelerator, byte[] coremlBytes,
        Action<string, int>? onProgress = null)
    {
        onProgress?.Invoke("parse", 0);
        var model = CoreML.CoreMLParser.Parse(coremlBytes);

        onProgress?.Invoke("compile", 0);
        var registry = new Operators.OperatorRegistry(accelerator);

        // Build graph from CoreML layers — use actual model input/output names
        var graph = new Graph.ModelGraph { Name = $"CoreML (v{model.SpecVersion})" };

        // Use model's declared input names, or fall back to "input"
        string inputName = model.InputNames.Count > 0 ? model.InputNames[0] : "input";
        string outputName = model.OutputNames.Count > 0 ? model.OutputNames[0] : "output";

        // Infer input shape from first conv/linear layer's weight dimensions
        int[] inputShape = new[] { 1, 3, 224, 224 }; // default
        foreach (var layer in model.Layers)
        {
            if (layer.Weights != null && layer.LayerType is "convolution" or "innerProduct")
            {
                int wLen = layer.Weights.Length;
                // Conv weights are [outC, inC, kH, kW] — if sqrt is integer, likely a square kernel
                int sqLen = (int)Math.Sqrt(wLen);
                if (sqLen > 3) inputShape = new[] { 1, 3, 224, 224 };
                break;
            }
        }

        // Infer output shape from last layer's output count
        int[] outputShape = new[] { 1, 1000 }; // default for classifiers
        for (int i = model.Layers.Count - 1; i >= 0; i--)
        {
            if (model.Layers[i].Bias != null)
            {
                outputShape = new[] { 1, model.Layers[i].Bias.Length };
                break;
            }
        }

        graph.Inputs.Add(new Graph.GraphValueInfo { Name = inputName, Shape = inputShape });
        graph.Outputs.Add(new Graph.GraphValueInfo { Name = outputName, Shape = outputShape });

        // Map CoreML layers to ONNX operators
        string prev = inputName;
        for (int i = 0; i < model.Layers.Count; i++)
        {
            var layer = model.Layers[i];
            string outName = layer.Outputs.Count > 0 ? layer.Outputs[0] : $"layer_{i}_out";
            string inName = layer.Inputs.Count > 0 ? layer.Inputs[0] : prev;

            string? opType = layer.LayerType switch
            {
                "convolution" => "Conv",
                "innerProduct" => "MatMul",
                "batchnorm" => "BatchNormalization",
                "pooling" => "MaxPool",
                "softmax" => "Softmax",
                "activation" => "Relu",
                "add" => "Add",
                "multiply" => "Mul",
                "concat" => "Concat",
                "reshape" => "Reshape",
                "flatten" => "Flatten",
                "upsample" => "Resize",
                _ => "Identity"
            };

            graph.Nodes.Add(new Graph.GraphNode
            {
                OpType = opType,
                Inputs = new List<string> { inName },
                Outputs = new List<string> { outName }
            });
            prev = outName;
        }

        var compiler = new Graph.GraphCompiler(registry);
        var compiled = compiler.Compile(graph);
        var pool = new Tensors.BufferPool(accelerator);
        var weights = new Dictionary<string, Tensors.Tensor>();

        // Upload extracted weights from CoreML layers
        onProgress?.Invoke("upload", 0);
        for (int i = 0; i < model.Layers.Count; i++)
        {
            var layer = model.Layers[i];
            if (layer.Weights != null)
            {
                string wName = $"{layer.Name}.weight";
                weights[wName] = pool.AllocatePermanent(layer.Weights, new[] { layer.Weights.Length }, wName);
                graph.Initializers[wName] = new[] { layer.Weights.Length };
            }
            if (layer.Bias != null)
            {
                string bName = $"{layer.Name}.bias";
                weights[bName] = pool.AllocatePermanent(layer.Bias, new[] { layer.Bias.Length }, bName);
                graph.Initializers[bName] = new[] { layer.Bias.Length };
            }
        }

        var executor = new Graph.GraphExecutor(accelerator, compiled, weights, new Dictionary<string, float[]>(), registry: registry);
        onProgress?.Invoke("ready", 100);
        return new InferenceSession(accelerator, registry, compiled, executor, pool, weights) { ModelName = graph.Name };
    }

    // ═══════════════════════════════════════════════════════════
    //  TensorFlow GraphDef (.pb frozen graph)
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Create from a TensorFlow graph with its weights in it (a frozen <c>.pb</c>).
    /// </summary>
    /// <param name="options">The shapes of inputs that the file does not say, and which values are inputs and outputs.</param>
    public static InferenceSession CreateFromTFGraphDef(
        Accelerator accelerator, byte[] graphDefBytes,
        Action<string, int>? onProgress = null, TensorFlow.TFGraphDefOptions? options = null)
    {
        onProgress?.Invoke("parse", 0);
        var (graph, constants) = TensorFlow.TFGraphDefGraphBuilder.BuildGraph(TensorFlow.TFGraphDefParser.Parse(graphDefBytes), options);
        onProgress?.Invoke("parse", 100);
        return BuildTensorFlow(accelerator, graph, constants, onProgress);
    }

    /// <summary>
    /// Create from a TensorFlow SavedModel, the folder that <c>tf.saved_model.save</c> and Keras' <c>model.export</c> write. The inputs and outputs have the names of the signature. The weights that need no change go from the files to
    /// the device one by one; the files are closed after the load.
    /// </summary>
    /// <param name="open">Opens a file of the folder by its path in it, <c>saved_model.pb</c> or <c>variables/variables.index</c>. A stream that cannot seek is read as a whole.</param>
    /// <param name="options">The signature, where the model has several without a <c>serving_default</c>, and shapes the file does not say.</param>
    public static async Task<InferenceSession> CreateFromSavedModelAsync(Accelerator accelerator, Func<string, CancellationToken, Task<Stream>> open,
        Action<string, int>? onProgress = null, TensorFlow.TFSavedModelOptions? options = null, CancellationToken ct = default)
    {
        _ = ShaderCacheStore.WarmOnceAsync(accelerator);
        onProgress?.Invoke("parse", 0); options ??= new TensorFlow.TFSavedModelOptions(); await using var files = new TensorFlow.TFSavedModelFiles(open, ct);
        var (of, signature) = TensorFlow.TFSavedModel.Parse(await files.ReadWhole(TensorFlow.TFSavedModel.FileName).ConfigureAwait(false)).Choose(options);
        var (file, graphOptions) = await TensorFlow.TFSavedModel.Prepare(of, signature, options, files.Checkpoint).ConfigureAwait(false);
        var (graph, constants, later) = await TensorFlow.TFSavedModel.Convert(file, graphOptions, files.Load).ConfigureAwait(false);
        onProgress?.Invoke("parse", 100);
        return await BuildTensorFlowAsync(accelerator, graph, constants, later.Count == 0 ? null : async (pool, gpuWeights) =>
        {
            int done = 0;
            foreach (var (name, tensor) in later.OrderBy(l => l.Value.Stored!.Shard).ThenBy(l => l.Value.Stored!.Offset))
            {
                int onnxType = tensor.Stored!.Partitioned ? 0 : tensor.DataType switch { 1 => 1, 19 => 10, 3 => 6, _ => 0 };          // the types that go to the device as the file has them
                if (onnxType != 0) { var entry = tensor.Stored; gpuWeights[name] = await pool.AllocatePermanentFromStreamAsync(await files.Data(entry).ConfigureAwait(false), entry.Offset, entry.Size, onnxType, tensor.Shape, name, ct).ConfigureAwait(false); }
                else { long spread = 0; await files.Load(tensor).ConfigureAwait(false); gpuWeights[name] = pool.AllocatePermanent(tensor.Decode(ref spread), tensor.Shape, name); tensor.Content = default; }
                onProgress?.Invoke("upload", 100 * ++done / later.Count);
            }
        }, onProgress).ConfigureAwait(false);
    }

    /// <summary>Create from a TensorFlow SavedModel in a folder on this computer.</summary>
    public static Task<InferenceSession> CreateFromSavedModelAsync(Accelerator accelerator, string folder, Action<string, int>? onProgress = null, TensorFlow.TFSavedModelOptions? options = null, CancellationToken ct = default) =>
        CreateFromSavedModelAsync(accelerator, (path, _) => Task.FromResult<Stream>(new FileStream(Path.Combine(folder, path), FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, useAsync: true)), onProgress, options, ct);

    /// <summary>Create from a TensorFlow SavedModel on a server: <paramref name="folderUrl"/> is the address its <c>saved_model.pb</c> is under. In a browser the weights do not enter the .NET heap on their way to the device.</summary>
    public static Task<InferenceSession> CreateFromSavedModelAsync(Accelerator accelerator, HttpClient http, string folderUrl, Action<string, int>? onProgress = null, TensorFlow.TFSavedModelOptions? options = null, CancellationToken ct = default) =>
        CreateFromSavedModelAsync(accelerator, async (path, stop) =>
        {
            string url = folderUrl.TrimEnd('/') + "/" + path; return await Hub.BrowserModelDownload.TryOpenAsync(http, url, onProgress, stop).ConfigureAwait(false) ?? new MemoryStream(await DownloadBytesChunkedAsync(http, url, onProgress).ConfigureAwait(false), false);
        }, onProgress, options, ct);

    /// <summary>Run inference with named input tensors. Returns named output tensors.
    /// Recompiles for the actual input shape when it differs from the compile-time shape
    /// (dynamic-shape models such as autoregressive decoders).</summary>
    public Dictionary<string, Tensor> Run(Dictionary<string, Tensor> inputs)
    {
        inputs = WithVariables(TakePinInputsSync(inputs));
        var exec = ResolveExecutor(inputs);
        BeforeRun(exec, inputs);
        var result = exec.Run(inputs);
        TakeVariables(exec, result);
        LastExecutorBufferCount = exec.AllocatedBufferCount;
        _lastRunExecutor = exec;
        AfterRun(exec, result);
        return result;
    }

    // The executor whose pool owns the outputs of the most recent Run/RunAsync; ReturnOutputs routes
    // there, because a shape-recompiled executor has its OWN pool and the main one would not know
    // the names.
    private GraphExecutor? _lastRunExecutor;

    /// <summary>
    /// Give the outputs of the last <see cref="Run"/> / <see cref="RunAsync"/> back to the executor's
    /// pool. Outputs are pool-rented and pinned; outside the decode loop nothing returns them, so every
    /// forward otherwise leaks one full set (see <see cref="GraphExecutor.ReturnOutputs"/> for the
    /// measurement). Call once you have consumed them; the tensors are invalid afterwards. Aliased and
    /// already-returned names are no-ops.
    /// </summary>
    public void ReturnOutputs(Dictionary<string, Tensor> outputs)
    {
        // Returned now: never again at the next run (by then a buffer may be re-rented under the same name).
        if (_heldOutputs.Count > 0)
            _heldOutputs.RemoveAll(h => outputs.Values.Any(t => ReferenceEquals(t, h.Tensor)
                || (BufferOf(t) is { } b && ReferenceEquals(b, BufferOf(h.Tensor)))));
        (_lastRunExecutor ?? _executor).ReturnOutputs(outputs.Values);
    }

    /// <summary>
    /// Pins every pool this session's executors draw from (<see cref="BufferPool.Pin"/>) until the returned handle
    /// is disposed. A captured graph (CUDA graph, WebGPU plan) holds this for its whole life: it replays the
    /// intermediates it was recorded with, which sit in these pools' free buckets between replays, so neither
    /// <see cref="ReleaseWorkingMemory"/> nor a memory-pressure reclaim from another model may free them. The same
    /// goes for the scratch of the kernels (<see cref="OperatorRegistry.PinScratch"/>).
    /// </summary>
    internal IDisposable PinPools()
    {
        var pools = new HashSet<BufferPool> { _executor.Pool, _pool };
        foreach (var exec in _shapeExecutors.Values) pools.Add(exec.Pool);
        foreach (var p in pools) p.Pin();
        _registry.PinScratch(+1);
        return new PoolPins(pools, _registry);
    }

    private sealed class PoolPins(HashSet<BufferPool> pools, OperatorRegistry registry) : IDisposable
    {
        private int _disposed;
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            foreach (var p in pools) p.Unpin();
            registry.PinScratch(-1);
        }
    }

    /// <summary>
    /// Release the activation arena of every executor this session owns (main and per-shape) and
    /// return the bytes freed. Weights stay resident; the next run re-allocates its intermediates. For
    /// a model that is done for now but should not be unloaded - a depth model whose pose passes are
    /// finished while training starts on the same GPU - this is the difference between 3.9 GB and 0
    /// left behind (MEASURED 2026-09-23, DAv3 multi-view N=6, see <see cref="GraphExecutor.ReleaseWorkingMemory"/>).
    /// The scratch the kernels keep goes too (12-12: a once-a-prompt SD VAE decoder kept its Winograd scratch, beside a ~6 GB pool, on a full 12 GB card; 12-22: attention's split keys and values).
    /// What a captured graph replays with stays (<see cref="PinPools"/>).
    /// </summary>
    public long ReleaseWorkingMemory()
    {
        if (GraphExecutor.SuppressDrains) return 0;            // a capture window: nothing may be freed in it
        _pool.DrainBeforeFree();
        long freed = _registry.ScratchPinned ? 0 : ReleaseRetiredScratch();
        freed += _executor.ReleaseWorkingMemory();
        foreach (var exec in _shapeExecutors.Values) freed += exec.ReleaseWorkingMemory();
        foreach (var exec in DraftingExecutors) freed += exec.ReleaseWorkingMemory(); if (_assistant != null) freed += _assistant.Model.ReleaseWorkingMemory();
        freed += _pool.ReleaseFreeBuffers();
        return freed;
    }

    /// <summary>
    /// Free the kernels' replaced scratch buffers (FusedDequantMatMul, BackwardKernels): kept alive after a growth in case a queued launch still
    /// read them. Call only when every launch issued so far has finished (after a synchronizing readback). Returns the bytes freed.
    /// </summary>
    public long ReleaseRetiredScratch() => _registry.FusedDequant.ReleaseRetired() + _registry.Backward.ReleaseRetired();

    /// <summary>Bytes every executor's pool currently holds in its free buckets; what
    /// <see cref="ReleaseWorkingMemory"/> would free.</summary>
    public long PooledFreeBytes
    {
        get
        {
            long total = _executor.PooledFreeBytes + _pool.FreeBucketedBytes;
            foreach (var exec in _shapeExecutors.Values) total += exec.PooledFreeBytes;
            return total;
        }
    }

    /// <summary>
    /// WebGPU only, ON by default (since 2026-11-26; opt-in before; decode steps since 2027-01-01): a run ends with a SUBMIT instead of awaiting GPU completion
    /// (<see cref="Graph.GraphExecutor.SkipCompletionWait"/>). Everything stays ordered on the one WebGPU queue: further GPU work (a render pass, another session) runs after
    /// it, a readback (mapAsync) waits for it, pooled buffers are re-used only by work queued after it, and SpawnDev.ILGPU submits pending work before any host write. The
    /// completion wait was a second round trip before the readback's own: MEASURED (RTX 4070, Chrome, MobileNetV2 warm run with readback) 14.5 / 18.9 ms -> 11.7 / 16.3 ms,
    /// outputs identical; Firefox resolves the wait on a ~100 ms poll, so there it is the difference between ~10 and full-rate video. Set false where a run must have
    /// completed when RunAsync returns (timing a run without reading it, or attributing a device error to the run that caused it). Ignored on other backends.
    /// UPSTREAM: Chrome charges ~2.9 ms for any submit that is waited on (Chrome 159 / Edge 148; empty 0.1 ms; Node + Dawn 0.09-0.16 ms): its GPU process polls
    /// for finished work on delayed tasks. Tracked at https://issues.chromium.org/issues/40286576 (our numbers: comment 6); cause traced in
    /// https://issues.chromium.org/issues/42240322; rerun https://lostbeard.github.io/webgpu-wait-latency-test/ to see whether Chrome changed it.
    /// </summary>
    public bool SkipCompletionWait { get; set; } = true;
    /// <inheritdoc cref="Graph.GraphExecutor.SkipCompletionWaitOnCuda"/>
    internal bool SkipCompletionWaitOnCuda { get; set; }

    /// <summary>
    /// The graph's random operators output their distribution's mean instead of a sample (RandomNormal(Like): <c>mean</c>; RandomUniform(Like): the midpoint). For the
    /// Stable Diffusion VAE encoders exported to ONNX, which sample their posterior inside the graph, this is the deterministic encode (the posterior mean). Off by
    /// default. See <see cref="Operators.OperatorRegistry.RandomAtMean"/>.
    /// </summary>
    public bool RandomAtMean { get => _registry.RandomAtMean; set => _registry.RandomAtMean = value; }

    /// <summary>
    /// Null (default): random operators without their own <c>seed</c> attribute draw fresh values each run. Set: each is seeded from this value and its node, so the
    /// same seed repeats a run exactly. See <see cref="Operators.OperatorRegistry.RandomSeed"/>.
    /// </summary>
    public int? RandomSeed { get => _registry.RandomSeed; set => _registry.RandomSeed = value; }

    /// <summary>True when the most recent <see cref="RunAsync"/> submitted without awaiting completion (WebGPU only).</summary>
    public bool LastRunCompletionWaitSkipped => _lastRunExecutor?.LastRunCompletionWaitSkipped ?? false;

    /// <summary>Async inference — required for browser backends (WebGPU/WebGL/Wasm): a synchronous
    /// Synchronize() only flushes (dispatches) the GPU queue and returns without awaiting (it does NOT
    /// deadlock), so you must SynchronizeAsync() to await GPU completion before a readback. Periodically
    /// awaits to drain GPU commands. Recompiles for the actual input shape when it differs from the
    /// compile-time shape.</summary>
    public Task<Dictionary<string, Tensor>> RunAsync(Dictionary<string, Tensor> inputs) => RunAsync(inputs, null, default);

    /// <summary>
    /// The same for a run that may be cancelled between two of its blocks. <paramref name="lastOfBlock"/>: the operator that each block has once. With a token that can be cancelled the run waits for the device there: launches are queued within
    /// milliseconds, a cancelled run would still have all its work ahead of it. A cancelled run gives its buffers back and ends with <see cref="OperationCanceledException"/>.
    /// </summary>
    internal async Task<Dictionary<string, Tensor>> RunAsync(Dictionary<string, Tensor> inputs, string? lastOfBlock, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested(); CheckContextLength(StepLength(inputs));
        inputs = WithVariables(await TakePinInputsAsync(inputs));
        var exec = ResolveExecutor(inputs);
        BeforeRun(exec, inputs);
        GraphExecutor.RunPauses? looks = null;
        if (lastOfBlock != null && ct.CanBeCanceled)
        {
            var between = exec.CutsBetween(lastOfBlock).ToHashSet();
            looks = GraphExecutor.RunPauses.Looking(async node => { BeforePromptNode?.Invoke(0, node); if (between.Contains(node)) await _accelerator.SynchronizeAsync().ConfigureAwait(false); ct.ThrowIfCancellationRequested(); });
        }
        var result = await exec.RunWithPausesAsync(inputs, looks);
        TakeVariables(exec, result);
        LastExecutorBufferCount = exec.AllocatedBufferCount;
        _lastRunExecutor = exec;
        AfterRun(exec, result);
        return result;
    }

    /// <summary>
    /// Outputs stay valid until this session's NEXT run, and are given back to the pool then, except any passed back
    /// in as an input of that run (a decoder's present K/V becoming past K/V), which are kept until no run uses them.
    /// For callers that run a session in a loop and never call <see cref="ReturnOutputs"/>.
    /// </summary>
    /// <remarks>
    /// Graph outputs are rented like intermediates but never released by the executor (they are the results). A
    /// loop that runs again rents the same output names, and the previous outputs were left with nothing pointing at
    /// them. MEASURED 2026-10-12 (Vertex, one process): the language model's full-prompt 'logits' (229 MB each at
    /// ~450 tokens) leaked once per reply, 3.4 GB after a few minutes, plus Whisper's per-step 'present.*'. Before the
    /// pool returned by identity, a stale Return of the PREVIOUS 'logits' happened to free the newest one by name,
    /// which hid the leak and put a live buffer in the free bucket.
    /// Turning this on also stops the executor's own name-keyed prior-output recycling for this session: that one
    /// returned a previous output even when it was passed back in as an input of the run about to read it.
    /// </remarks>
    public bool OutputsLiveUntilNextRun { get; set; }

    private readonly List<(GraphExecutor Executor, Tensor Tensor)> _heldOutputs = new();

    private void BeforeRun(GraphExecutor exec, Dictionary<string, Tensor> inputs)
    {
        exec.SkipCompletionWait = SkipCompletionWait; exec.SkipCompletionWaitOnCuda = SkipCompletionWaitOnCuda;
        if (!OutputsLiveUntilNextRun) return;
        exec.ForgetPriorRunOutputs();
        if (_heldOutputs.Count == 0) return;
        var inUse = new HashSet<global::ILGPU.Runtime.MemoryBuffer>(ReferenceEqualityComparer.Instance);
        foreach (var t in inputs.Values)
            if (BufferOf(t) is { } b) inUse.Add(b);
        for (int i = _heldOutputs.Count - 1; i >= 0; i--)
        {
            var (owner, tensor) = _heldOutputs[i];
            if (BufferOf(tensor) is { } b && inUse.Contains(b)) continue;   // passed back in: keep it for now
            owner.ReturnOutputs(new[] { tensor });
            _heldOutputs.RemoveAt(i);
        }
    }

    private void AfterRun(GraphExecutor exec, Dictionary<string, Tensor> outputs)
    {
        // First successful run = this model's warm-up: its kernels are compiled, so free ILGPU's compiler caches once
        // (CompilerCachePolicy: browser backends by default). Owners with a longer warm-up defer it and release themselves.
        if (!DeferCompilerCacheRelease) CompilerCachePolicy.OnFirstRun(ref _compilerCachesReleased, _accelerator);
        if (!OutputsLiveUntilNextRun) return;
        foreach (var t in outputs.Values) _heldOutputs.Add((exec, t));
    }

    private bool _compilerCachesReleased;

    /// <summary>
    /// When true, this session does not release ILGPU's compiler caches after its first run (see <see cref="CompilerCachePolicy"/>):
    /// set by an owner whose warm-up continues past the session's first run (<see cref="Pipelines.GgufGenerator"/>: the prefill runs
    /// first, the decode kernels compile after it), which then calls <see cref="CompilerCachePolicy.ModelWarmedUp"/> itself.
    /// </summary>
    public bool DeferCompilerCacheRelease { get; set; }

    private static global::ILGPU.Runtime.MemoryBuffer? BufferOf(Tensor t) => RawBufferOf(t.Data);

    private static global::ILGPU.Runtime.MemoryBuffer? RawBufferOf<TView>(TView view) where TView : struct, global::ILGPU.IArrayView
    {
        try { return view.Buffer; } catch { return null; }
    }

    // ── GGUF incremental decode (full-precision KV-cache) ──
    private Kernels.GGUFDecodeKVCache? _decodeCache;
    /// <summary>The tokens the K/V store has room for; 0 without one.</summary>
    internal int DecodeCapacity => _decodeCache?.MaxSeqLen ?? 0;

    private const int GrowsBy = 4096;       // tokens: 86 MB of Qwen4 35B
    /// <summary>The tokens the K/V stores (the trunk's, and the one of a draft block) have memory for. All of <see cref="DecodeCapacity"/>, unless they grow with the chat (<see cref="Kernels.GGUFDecodeKVCache.Grows"/>).</summary>
    internal int MappedTokens => _decodeCache is not { Grows: true } kv ? DecodeCapacity : Math.Min(kv.MappedTokens, _mtp?.Kv is { Grows: true } own ? own.MappedTokens : int.MaxValue);
    internal bool StoreGrows => _decodeCache is { Grows: true };
    /// <summary>Writes that took memory nobody had asked for (<see cref="Kernels.GGUFDecodeKVCache.GrownUnasked"/>): 0, or a caller forgets <see cref="RoomForAsync"/>.</summary>
    internal int RowsUnasked => (_decodeCache?.GrownUnasked ?? 0) + (_mtp?.Kv?.GrownUnasked ?? 0);

    /// <summary>
    /// Memory for the K/V rows before <paramref name="end"/>, which the experts' pool gives (<see cref="Kernels.ExpertStore.LendAsync"/>). To be called wherever rows are written that may have none yet: a launch behind the mapped end breaks the
    /// accelerator. Before a prompt is cut into parts, for all its rows; before a step is recorded, for every cursor the recording serves; never while a prompt is between two blocks. Nothing but a comparison for a store that has them.
    /// </summary>
    internal Task RoomForAsync(long end, CancellationToken ct = default) => StoreGrows && end > MappedTokens && MappedTokens < DecodeCapacity ? GrowStoreAsync(end, ct) : Task.CompletedTask;

    /// <summary>Bytes of the chat's rows that <see cref="ShrinkStoreAsync"/> could give back to the pool.</summary>
    internal long ChatRowsHeld => StoreGrows && MappedTokens > Kernels.ExpertStore.FirstTokens ? Math.Max(0, -ChatRowsMore(Kernels.ExpertStore.FirstTokens)) : 0;
    /// <summary>What a chat of so many tokens takes more than the rows that are there now; less than 0: what comes back.</summary>
    internal long ChatRowsMore(int tokens) => !StoreGrows ? 0 : _decodeCache!.BytesMoreFor(tokens) + (_mtp?.Kv is { Grows: true } own ? own.BytesMoreFor(tokens) : 0);

    private async Task GrowStoreAsync(long end, CancellationToken ct)
    {
        var kv = _decodeCache!; var own = _mtp?.Kv is { Grows: true } o ? o : null; int to = (int)Math.Min(kv.MaxSeqLen, (end + GrowsBy - 1) / GrowsBy * GrowsBy);
        if (Experts is { } pool) await pool.LendAsync(kv.BytesToGrow(to) + (own?.BytesToGrow(to) ?? 0), ct).ConfigureAwait(false);
        kv.Grow(to); own?.Grow(to);
    }

    /// <summary>A context begins at 0 that is much shorter than the one before: the pool gets the memory back. Recordings that reach behind the new end no longer fit (<see cref="CudaDecodeCapture.Fits"/>) and are made again.</summary>
    /// <param name="least">Nothing happens for fewer tokens than this: a store that goes up and down with every short chat would cost more than it gives.</param>
    internal async Task ShrinkStoreAsync(int rows, CancellationToken ct, int least = 4 * GrowsBy)
    {
        int to = Math.Max(Kernels.ExpertStore.FirstTokens, (int)Math.Min(DecodeCapacity, ((long)rows + GrowsBy - 1) / GrowsBy * GrowsBy)); if (!StoreGrows || MappedTokens - to < least) return;
        await _accelerator.SynchronizeAsync().ConfigureAwait(false); long came = _decodeCache!.Shrink(to) + (_mtp?.Kv is { Grows: true } own ? own.Shrink(to) : 0);
        if (Experts is { } pool) await pool.ReturnAsync(came, ct).ConfigureAwait(false);
    }
    // LFM2 / short-conv mixer models also need a per-conv-layer conv-state cache (the KV cache only covers
    // attention). Auto-created in EnableGGUFDecode when the graph carries ShortConv nodes; null otherwise.
    private Kernels.ShortConvStateCache? _convStateCache;

    /// <summary>Tokens already cached (advances per <see cref="RunDecodeStepAsync(Dictionary{string, Tensor})"/>; 0 before prefill).</summary>
    public int DecodePastLen { get; private set; }

    /// <summary>The live conv-state cache (LFM2 / short-conv models), or null. Exposed for
    /// <see cref="WebGPUDecodeCapture"/>, which re-runs the decode graph at one cursor several times to
    /// discover its patch points and must snapshot/restore this SHIFT-REGISTER state around those probes -
    /// unlike the KV cache, re-running a cursor here is NOT idempotent.</summary>
    internal Kernels.ShortConvStateCache? ConvStateCache => _convStateCache;

    // Gated DeltaNet (Qwen3-Next / Qwen4) and PLE (Qwen4) blocks: scan state + conv histories. Auto-created in
    // EnableGGUFDecode when the graph carries such nodes; handed to the operators through the registry for the
    // duration of a decode-mode run.
    private Kernels.RecurrentStateCache? _recurrentState;

    /// <summary>The live recurrent-state cache (Gated DeltaNet / PLE models), or null. Like <see cref="ConvStateCache"/>
    /// it describes exactly one cursor (<see cref="Kernels.RecurrentStateCache.StatePos"/>): callers that move the
    /// cursor or run it twice must check that or snapshot/restore.</summary>
    internal Kernels.RecurrentStateCache? RecurrentState => _recurrentState;

    /// <summary>Enable incremental KV-cache decode with a caller-built full-precision cache (per-layer
    /// kvHeads/headDim matching the model's attention geometry). Turns the O(n^2) full-recompute decode
    /// into O(n): each step only computes the new token's K/V and attends it against the cached history.
    /// Resets the decode cursor. Gemma4 etc. via <see cref="GGUF.GGUFGraphBuilder"/> (FusedAttention nodes
    /// carry the "layer" tag the executor intercept needs).</summary>
    public void EnableGGUFDecode(Kernels.GGUFDecodeKVCache cache)
    {
        _decodeCache = cache ?? throw new ArgumentNullException(nameof(cache));
        DecodePastLen = 0; ForgetMarksBehind(0); ContextWarning = null;
        if (Experts is { } pool && cache.DeviceBytes > pool.KvReserve)
            Console.WriteLine($"[ExpertStore] WARNING: this K/V store ({cache.MaxSeqLen:N0} tokens, {cache.Precision}) takes {cache.DeviceBytes >> 20:N0} MB, the expert pool left room for {pool.KvReserve >> 20:N0}. When a card "
                + "runs out of free memory every token gets several times slower: pass the loader this store's contextTokens and kvPrecision.");
        // Short-conv mixer models (LFM2): decode needs a conv-state cache so ShortConv layers see the prior
        // L-1 tokens' history (else every 1-token decode step zero-pads and diverges from full-recompute).
        // Auto-detect from the graph; inert (never created) for pure-attention models like gemma/qwen.
        bool hasShortConv = _recompileGraph?.Nodes.Any(n => n.OpType == "ShortConv") ?? false;
        if (hasShortConv)
            (_convStateCache ??= new Kernels.ShortConvStateCache(_accelerator, _registry.ShortConv)).Reset();
        else { _convStateCache?.Dispose(); _convStateCache = null; }
        bool hasRecurrent = _recompileGraph?.Nodes.Any(n => n.OpType is "GatedDeltaNet" or "Mamba2" or "PLEConv" or "BlockSelect" or "CausalTaps") ?? false;
        if (hasRecurrent) { (_recurrentState ??= new Kernels.RecurrentStateCache(_accelerator)).Reset(); _recurrentState.MaxPositions = cache.MaxSeqLen; }
        else { _recurrentState?.Dispose(); _recurrentState = null; }
        _mtp?.Open(_accelerator, cache); ForgetRecordedRounds();
    }

    /// <summary>
    /// The pictures of the context that is decoded, all of them, the ones that have run too: their rows stand in the places of their tokens (<see cref="Kernels.ContextPictures"/>), and every token gets the rotary position it
    /// has beside them. For a session loaded with withPictures; set them before the run that has their tokens. <see cref="ResetGGUFDecode"/> forgets them.
    /// </summary>
    public void SetPictures(IReadOnlyList<Kernels.ContextPictures.Picture> pictures)
    {
        if (_registry.Pictures is { } p) p.Set(pictures);
        else if (pictures.Count > 0) throw new InvalidOperationException("The session was loaded without pictures (withPictures).");
    }
    /// <summary>Whether the session was loaded for pictures (<see cref="SetPictures"/>).</summary>
    public bool TakesPictures => _registry.Pictures != null;
    internal Kernels.ContextPictures? Pictures => _registry.Pictures;

    /// <summary>Reset the decode cursor to begin a fresh sequence (reuses the cache allocation).</summary>
    public void ResetGGUFDecode() { ForgetMarksBehind(0); _registry.Pictures?.Set(Array.Empty<Kernels.ContextPictures.Picture>()); DecodePastLen = 0; ContextWarning = null; _convStateCache?.Reset(); _recurrentState?.Reset(); if (_mtp != null) { _mtp.State?.Reset(); _mtp.Upto = 0; } }

    /// <summary>Set the decode cursor to <paramref name="p"/> WITHOUT clearing the KV-cache contents — the
    /// prefix-cache reuse path. When tokens 0..p-1 already hold the bit-identical K/V from a previous request
    /// (same tokens at the same absolute positions), set the cursor to p and prefill only the new suffix
    /// p..end: the suffix tokens are written at p and attend the cached 0..p-1 history + themselves, exactly
    /// as a fresh full prefill would. RoPE uses the absolute position (kv_offset = DecodePastLen), so the
    /// cached prefix's positions match and the result is token-identical to a full re-prefill. Leaves the
    /// executor in the same valid mid-decode state as <see cref="ResetGGUFDecode"/>, just at position p.</summary>
    public void SetGGUFDecodePastLen(int p)
    {
        if (_decodeCache == null)
            throw new InvalidOperationException("Call EnableGGUFDecode(cache) before SetGGUFDecodePastLen.");
        if (p < 0) throw new ArgumentOutOfRangeException(nameof(p));
        DecodePastLen = p; ForgetMarksBehind(p);
    }

    /// <summary>A recorded command plan ran the decode step at <paramref name="pastLen"/> (<see cref="WebGPUDecodeCapture"/>): the cursor and the states that describe one cursor only go on by a token. The states' operators do not run
    /// in a replay; left behind, the next chat turn could not go on from them and read its whole prompt again.</summary>
    internal void DecodeStepReplayed(int pastLen)
    {
        SetGGUFDecodePastLen(pastLen + 1);
        _convStateCache?.MovedTo(pastLen + 1); _recurrentState?.MovedTo(pastLen + 1);
    }

    /// <summary>What the pictures in the context add to the index of the token at <paramref name="at"/> to give its rotary position; 0 without pictures, null inside one.</summary>
    internal int? RotaryShift(int at) => _registry.Pictures is { Pictures.Count: > 0 } p ? p.Shift(at, 1) : 0;

    /// <summary>Detach the KV-cache: clears the session's reference and resets the cursor. Call before
    /// disposing the cache so the session never holds a dangling reference to freed GPU buffers.</summary>
    public void DisableGGUFDecode() { ForgetRecordedRounds(); _decodeCache = null; DecodePastLen = 0; FreeMarks(); ForgetStates(); _convStateCache?.Dispose(); _convStateCache = null; _recurrentState?.Dispose(); _recurrentState = null; _mtp?.Close(); }

    /// <summary>Run ONE decode/prefill step with the KV-cache active. The step's tokens are written at
    /// the current <see cref="DecodePastLen"/> and attended against all cached history; the cursor then
    /// advances by the input sequence length. Prefill = the first call with the full prompt (seq=N);
    /// subsequent calls feed exactly one new token (seq=1). The decode-mode flag is set on the resolved
    /// per-shape executor only for the duration of this run (cleared in finally) so normal runs are
    /// unaffected; the cache STATE persists on the session.</summary>
    public Task<Dictionary<string, Tensor>> RunDecodeStepAsync(Dictionary<string, Tensor> inputs) => RunDecodeStepAsync(inputs, default);

    /// <summary>
    /// <see cref="RunDecodeStepAsync(Dictionary{string, Tensor})"/> for a prompt that can be cancelled: it is queued at most about a fifth of a second ahead of the device (at least one node of the graph), and a cancelled one ends with an
    /// <see cref="OperationCanceledException"/>. What was read before stays: the tokens in the cache and, of a prompt in parts (<see cref="PromptChunk"/>), those of the parts that were complete. <see cref="DecodePastLen"/> says how
    /// many, and the next step goes on from there. A step of one token is not interrupted.
    /// </summary>
    public async Task<Dictionary<string, Tensor>> RunDecodeStepAsync(Dictionary<string, Tensor> inputs, CancellationToken ct)
    {
        if (StepLength(inputs) == 1) ct = default;
        ct.ThrowIfCancellationRequested();
        PromptPace.Begin();
        if (_decodeCache == null)
            throw new InvalidOperationException("Call EnableGGUFDecode(cache) before RunDecodeStepAsync.");
        CheckContextLength((long)DecodePastLen + StepLength(inputs));
        if (DecodePastLen == 0) await ShrinkStoreAsync(StepLength(inputs), ct);
        await RoomForAsync((long)DecodePastLen + StepLength(inputs), ct);
        var inside = _keepInside; if (_lastPositionLogits && (inside != null || StepLength(inputs) > (_parts == null ? PromptChunk : Math.Min(PromptChunk, PromptParts.Least))) && inputs.Count == 1 && inputs.TryGetValue("input_ids", out var ids))
        {
            // all parts but the last only leave their state behind: nobody reads their logits
            int all = ids.Shape[^1], at = 0, begin = DecodePastLen;
            int Cut(int rows) => _registry.Pictures is { } seen ? Math.Min(all, seen.PartEnd(begin + at, begin + at + rows) - begin) - at : rows;
            await using var rowsAhead = all > (_parts?.Next(all, PromptChunk) ?? PromptChunk) ? await ReadRowsAheadAsync(ids) : null;
            Dictionary<string, Tensor> Part(int n) { var shape = (int[])ids.Shape.Clone(); shape[^1] = n; return new() { ["input_ids"] = new Tensor(ids.Data.SubView(at, n), shape, "input_ids") }; }
            int together = PromptPartsTogether ?? Kernels.ExpertStore.PartsTogether;
            if (Experts != null && (together > 1 || inside != null))
                for (; ; )
                {
                    // a place to keep ends a part; the part behind it still belongs to this round, which has no more tokens for it. A part that does not fit is the next round's, not cut: the parts are those of reading up to each place first
                    var parts = new List<Dictionary<string, Tensor>>(); var marks = new List<int>(); int cuts = 0; long most = at + (long)together * PromptChunk;
                    while (at < all && parts.Count < together + cuts)
                    {
                        int next = inside?.Where(k => k.At > begin + at).Select(k => k.At - begin).DefaultIfEmpty(all).Min() ?? all;
                        int rows = Cut(Math.Min(PromptChunk, next - at)); if (parts.Count > 0 && at + rows > most) break;
                        parts.Add(Part(rows)); at += rows;
                        int place = inside?.Where(k => k.At == begin + at).Select(k => k.Mark).DefaultIfEmpty(-1).First() ?? -1; marks.Add(place); if (place >= 0) cuts++;
                    }
                    bool again = at < all; ct.ThrowIfCancellationRequested();
                    var outputs = await RunPartsTogetherAsync(parts.ToArray(), again, ct, marks);
                    if (!again) return outputs;
                    if (!OutputsLiveUntilNextRun) ReturnOutputs(outputs);
                }
            for (; ; )
            {
                int rows = Cut(_parts?.Next(all - at, PromptChunk) ?? Math.Min(PromptChunk, all - at)); long end = (long)DecodePastLen + rows; bool learns = _parts?.Learns(rows, end, PromptChunk) == true;
                PromptPace.TakeLongest(); _pacesPrompt = learns; Dictionary<string, Tensor> outputs; PromptPartBegins?.Invoke(at);
                try { outputs = await RunDecodePartAsync(Part(rows), ct); } finally { _pacesPrompt = false; }
                at += rows;
                if (learns) { await PromptPace.WaitAsync(); _parts!.Ran(rows, end, PromptChunk, PromptPace.TakeLongest()); }
                if (at == all) return outputs;
                if (!OutputsLiveUntilNextRun) ReturnOutputs(outputs);
            }
        }
        return await RunDecodePartAsync(inputs, ct);
    }

    /// <summary>How far ahead of the device a prompt that can be cancelled is queued.</summary>
    internal PromptPace PromptPace => _promptPace ??= new(_accelerator, firstWait: 16);      // about a block of a model
    private PromptPace? _promptPace;
    /// <summary>How many tokens this device reads in one part. Null: <see cref="PromptChunk"/> alone decides.</summary>
    internal PromptParts? Parts { get => _parts; set => _parts = value; }
    private PromptParts? _parts;
    private bool _pacesPrompt;      // a part runs whose time says how large the next one is

    private void ReadPromptsInParts(GGUF.GGUFModel model, ModelGraph graph, bool? lastPositionLogits)
    {
        _lastPositionLogits = lastPositionLogits ?? GGUF.GGUFGraphBuilder.EnableLastPositionLogits;
        PromptChunk = Kernels.ExpertStore.PromptChunk;
        if (!graph.Nodes.Any(n => n.OpType == "MoE")) _parts = PromptParts.For(_accelerator, model);      // a block with experts waits for the device anyway, to see which experts it needs
    }

    /// <summary>Tests: called before every node of a prompt that can be cancelled, with the position of the part's first token and the node's index.</summary>
    internal Action<int, int>? BeforePromptNode { get; set; }
    /// <summary>Tests: called before every part of a prompt, timed or not, with the place of its first token in the prompt.</summary>
    internal Action<int>? PromptPartBegins { get; set; }

    // The states that describe one cursor (short convolutions, Gated DeltaNet, ...) as they were before the part of a prompt that runs: a part that is cancelled has moved some of them on.
    private Kernels.ShortConvStateCache.Snapshot? _convBefore; private Kernels.RecurrentStateCache.Snapshot? _recurrentBefore;
    /// <summary>The position of what <see cref="SaveStates"/> copied last.</summary>
    internal int StatesSavedAt { get; private set; } = -1;
    /// <summary>Keeps the states as they are at the cursor, in place of what was saved before.</summary>
    internal void SaveStates() { StatesSavedAt = DecodePastLen; if (DecodePastLen > 0) { _convStateCache?.Save(ref _convBefore); _recurrentState?.Save(ref _recurrentBefore); } }
    /// <summary>The cursor and the states go back to <see cref="StatesSavedAt"/>, which is returned.</summary>
    internal int PutSavedStatesBack() { PutStatesBack(StatesSavedAt); return StatesSavedAt; }
    private void PutStatesBack(int start)
    {
        DecodePastLen = start;
        if (start == 0) { _convStateCache?.Reset(); _recurrentState?.Reset(); return; }
        if (_convBefore != null) _convStateCache?.RestoreSnapshot(_convBefore);
        if (_recurrentBefore != null) _recurrentState?.RestoreSnapshot(_recurrentBefore);
    }
    private void ForgetStates() { StatesSavedAt = -1; _convBefore?.Dispose(); _convBefore = null; _recurrentBefore?.Dispose(); _recurrentBefore = null; }

    /// <summary>Qwen4's n-gram rows of a prompt in parts, read from the file while its first parts run (<see cref="GGUF.PleEmbedSource.ReadAhead"/>).</summary>
    private async Task<IAsyncDisposable?> ReadRowsAheadAsync(Tensor ids)
    {
        if (_registry.PleSource is not { CanReadAhead: true } rows) return null;
        int n = ids.Shape[^1];
        using var read = _registry.Accelerator.Allocate1D<float>(n);
        read.View.CopyFrom(ids.Data.SubView(0, n));
        return rows.ReadAhead(Array.ConvertAll(await read.CopyToHostAsync<float>(0, n), v => (int)v), DecodePastLen, PromptChunk);
    }

    /// <summary>A prompt with more tokens than this runs in parts, one after another, when the graph gives the last position's logits only: the result is the same, and what a run needs
    /// on the device no longer grows with the prompt. The GGUF loader sets 1024. On a graphics card the parts may be smaller, as many tokens as the device reads without being busy for longer than about half a second with one launch:
    /// Windows resets a card that is busy for two seconds. With experts that are not all on the device, several parts pass the blocks together. If a later part fails, the cursor stays behind the parts that ran: call <see cref="ResetGGUFDecode"/>.</summary>
    public int PromptChunk { get; set; } = int.MaxValue;
    /// <summary>In place of <see cref="Kernels.ExpertStore.PartsTogether"/>, for the prompt that is read now.</summary>
    internal int? PromptPartsTogether { get; set; }
    private bool _lastPositionLogits;

    /// <summary>
    /// Parts of a prompt that take turns: all of them pass a block, then all pass the next, so experts that do not stay on the device are uploaded once for all of them
    /// (<see cref="Kernels.ExpertStore.PartsTogether"/>). Every state a block keeps between tokens is its own, so it sees the parts in order, as when one follows the other. Returns the last part's outputs.
    /// </summary>
    private async Task<Dictionary<string, Tensor>> RunPartsTogetherAsync(Dictionary<string, Tensor>[] parts, bool again, CancellationToken ct, List<int> marks)
    {
        if (!MtpFollows || _mtp == null || !OutputsLiveUntilNextRun)
        {
            var last = await RunPartsTogetherAsync(parts, again, null, ct, marks);
            if (MtpFollows) _assistant?.Note(last[GGUF.GGUFGraphBuilder.FinalHidden]);
            return last;
        }
        // the MTP block goes over the parts when none of their runs is paused any more
        var residuals = new List<(Tensor Ids, Tensor Residual, int Past)>();
        var result = await RunPartsTogetherAsync(parts, again, residuals, ct, marks);
        for (int p = 0; p < residuals.Count; p++)
        {
            var (ids, h, past) = residuals[p]; await FollowMtpAsync(ids, h, past).ConfigureAwait(false);
            if (marks[p] >= 0) KeepMtp(_marks[marks[p]], past + ids.Shape[^1]);
        }
        return result;
    }

    private async Task<Dictionary<string, Tensor>> RunPartsTogetherAsync(Dictionary<string, Tensor>[] parts, bool again, List<(Tensor Ids, Tensor Residual, int Past)>? residuals, CancellationToken ct, List<int> marks)
    {
        int start = DecodePastLen, total = parts.Sum(StepLength), node = GraphExecutor.CurrentRunNodeIndex; string? op = GraphExecutor.CurrentRunOpType;
        var runs = new List<PausedRun>(); BufferPool? pool = null; List<MemoryBuffer1D<float, Stride1D.Dense>>? sink = null;
        if (ct.CanBeCanceled) SaveStates();
        foreach (int m in marks) if (m >= 0) { _marks[m].At = -1; _marks[m].HasMtp = false; }      // until all blocks are past the place
        try
        {
            int at = start;
            foreach (var part in parts)
            {
                var exec = ResolveExecutor(part); _executorsInUse.Add(exec);
                if (pool == null) { pool = exec.Pool; sink = pool.SwapScratchSink(null); }
                BeforeRun(exec, part);
                runs.Add(new PausedRun(exec, part, at)); at += StepLength(part);
            }
            for (int stage = 0; ; stage++)
                for (int p = 0; p < runs.Count; p++)
                {
                    var run = runs[p]; int length = StepLength(run.Inputs);
                    BeforePromptNode?.Invoke(run.Past, stage);
                    ct.ThrowIfCancellationRequested();      // between two blocks: each reads back which experts it needs, so little is queued ahead
                    Experts!.BeginPart(p, runs.Count, again, run.Past + length - start, total);
                    run.Exec.DecodeKVCache = _decodeCache; run.Exec.ConvStateCache = _convStateCache; run.Exec.DecodePastLen = run.Past;
                    _registry.RecurrentState = _recurrentState;
                    var mark = marks[p] < 0 ? null : _marks[marks[p]]; if (mark != null) { _recurrentState?.BeginUsed(); _convStateCache?.BeginUsed(); }
                    var ended = await run.GoOnAsync();
                    if (mark != null) { _recurrentState?.SaveUsed(ref mark.Recurrent, run.Past + length); _convStateCache?.SaveUsed(ref mark.Conv, run.Past + length); }
                    if (ended is not { } result) continue;
                    if (mark != null) { mark.At = run.Past + length; KeptInside++; }
                    AfterRun(run.Exec, result);
                    LastExecutorBufferCount = run.Exec.AllocatedBufferCount;
                    DecodePastLen = run.Past + length;
                    residuals?.Add((run.Inputs["input_ids"], result[TrunkResidualName!], run.Past));
                    if (p == runs.Count - 1) return result;
                    if (!OutputsLiveUntilNextRun) run.Exec.ReturnOutputs(result.Values);      // nobody reads these logits
                }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            foreach (var run in runs) await run.StopAsync();
            PutStatesBack(start);
            throw;
        }
        catch
        {
            foreach (var run in runs) await run.StopAsync();
            _recurrentState?.Invalidate();      // some blocks are further than others: only a new sequence can follow
            DecodePastLen = start;
            throw;
        }
        finally
        {
            foreach (var run in runs) { run.Exec.DecodeKVCache = null; run.Exec.ConvStateCache = null; }
            _registry.RecurrentState = null; Experts!.EndParts(); _executorsInUse.Clear();
            pool?.SwapScratchSink(sink); GraphExecutor.CurrentRunNodeIndex = node; GraphExecutor.CurrentRunOpType = op;
        }
    }

    /// <summary>One part of <see cref="RunPartsTogetherAsync"/>: a run that stops between two blocks until it is told to go on.</summary>
    private sealed class PausedRun(GraphExecutor exec, Dictionary<string, Tensor> inputs, int past)
    {
        public GraphExecutor Exec => exec;
        public Dictionary<string, Tensor> Inputs => inputs;
        public int Past => past;
        private Task<Dictionary<string, Tensor>>? _run;
        private readonly TurnTaking _turns = new();

        /// <summary>Runs to the next pause (null) or to the end (the outputs).</summary>
        public async Task<Dictionary<string, Tensor>?> GoOnAsync()
        {
            var paused = _turns.NextPause();
            if (_run == null) _run = exec.RunWithPausesAsync(inputs, new(exec.CutsBetween("MoE").ToHashSet(), _turns.PauseAsync));
            else _turns.Go();
            return await Task.WhenAny(_run, paused) == _run ? await _run : null;
        }

        /// <summary>Another part failed: a run that waits gives its buffers back and ends.</summary>
        public async Task StopAsync()
        {
            if (_run == null || !_turns.Stop(new OperationCanceledException("another part of the prompt failed"))) return;
            try { await _run; } catch { }
        }
    }

    private async Task<Dictionary<string, Tensor>> RunDecodePartAsync(Dictionary<string, Tensor> inputs, CancellationToken ct)
    {
        int past = DecodePastLen;
        var outputs = await RunDecodePartAloneAsync(inputs, ct);
        if (MtpFollows) _assistant?.Note(outputs[GGUF.GGUFGraphBuilder.FinalHidden]);
        if (MtpFollows && _mtp != null) await FollowMtpAsync(inputs["input_ids"], outputs[TrunkResidualName!], past).ConfigureAwait(false);
        return outputs;
    }

    private async Task<Dictionary<string, Tensor>> RunDecodePartAloneAsync(Dictionary<string, Tensor> inputs, CancellationToken ct)
    {
        CheckStates();
        ct.ThrowIfCancellationRequested();
        int start = DecodePastLen, rows = StepLength(inputs);
        async ValueTask LookAsync(int node)
        {
            BeforePromptNode?.Invoke(start, node);
            if (node > 0) await PromptPace.LaunchedAsync(rows).ConfigureAwait(false);      // the node before this one
            else PromptPace.Prepared();
            ct.ThrowIfCancellationRequested();
        }
        inputs = await TakePinInputsAsync(inputs); bool looks = ct.CanBeCanceled || _pacesPrompt;
        var exec = ResolveExecutor(inputs);
        exec.DecodeKVCache = _decodeCache;
        exec.ConvStateCache = _convStateCache;   // LFM2 short-conv history (null for pure-attention models)
        exec.DecodePastLen = DecodePastLen;
        _registry.RecurrentState = _recurrentState;   // Gated DeltaNet / PLE state (null for models without them)
        try
        {
            if (ct.CanBeCanceled) SaveStates();
            BeforeRun(exec, inputs);
            var result = await (looks ? exec.RunWithPausesAsync(inputs, GraphExecutor.RunPauses.Looking(LookAsync)) : exec.RunAsync(inputs));
            AfterRun(exec, result);
            LastExecutorBufferCount = exec.AllocatedBufferCount;
            DecodePastLen += StepLength(inputs);   // the K/V cursor
            return result;
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested) { PutStatesBack(start); throw; }
        catch { LoseStates(); throw; }
        finally { exec.DecodeKVCache = null; exec.ConvStateCache = null; _registry.RecurrentState = null; }
    }

    /// <summary>A step failed half way: the states of some blocks are further than those of others, so nothing can go on from them. K/V rows go by position and stay right.</summary>
    internal void LoseStates() { _convStateCache?.MovedTo(-1); _recurrentState?.Invalidate(); }

    /// <summary>Before a step: throws after one that failed half way (<see cref="LoseStates"/>), until <see cref="ResetGGUFDecode"/>. At cursor 0 every state begins from zeros.</summary>
    internal void CheckStates()
    {
        if (DecodePastLen > 0 && (_recurrentState is { StatePos: < 0, NumStates: > 0 } || _convStateCache is { StatePos: < 0, NumLayers: > 0 }))
            throw new InvalidOperationException("The step before this one failed half way, and the model's states are between two tokens: call ResetGGUFDecode and run the context again.");
    }

    /// <summary>
    /// Transformers.js-style async inference. Inputs are <see cref="Tensors.Tensor{T}"/>
    /// (non-owning views — caller manages the underlying buffers, an
    /// <see cref="Tensors.OwnedTensor{T}"/> converts implicitly). Outputs are
    /// <see cref="Tensors.OwnedTensor{T}"/> wrapped in an
    /// <see cref="Tensors.OwnedTensorMap{T}"/>: the caller fully owns the returned
    /// buffers and disposes them by wrapping the map in <c>using</c>. Internally each
    /// output is copied off the executor's pool-managed buffer to a fresh
    /// caller-owned buffer, so subsequent inference runs cannot mutate previously-
    /// returned tensors.
    /// </summary>
    public async Task<Tensors.OwnedTensorMap<float>> RunOwnedAsync(
        IDictionary<string, Tensors.Tensor<float>> inputs)
    {
        if (inputs == null) throw new ArgumentNullException(nameof(inputs));

        // Convert generic Tensor<float> inputs back to the legacy non-generic Tensor
        // the executor accepts. Both wrap the same ArrayView<float, Stride1D.Dense>,
        // so this is metadata-only — no data movement.
        var legacyInputs = new Dictionary<string, Tensor>(inputs.Count);
        foreach (var kv in inputs)
            legacyInputs[kv.Key] = new Tensor(kv.Value.Data, kv.Value.Shape, kv.Value.Name);

        var executorOutputs = await _executor.RunAsync(legacyInputs);

        // Copy each output to a fresh caller-owned buffer. Tensors returned by the
        // executor view into pool-managed memory that may be reused by the next
        // RunAsync invocation — copying gives the caller buffers with independent
        // lifetimes. CopyFrom is a GPU-to-GPU copy on every backend, no host readback.
        var owned = new Dictionary<string, Tensors.OwnedTensor<float>>(executorOutputs.Count);
        foreach (var kv in executorOutputs)
        {
            var src = kv.Value;
            var buf = _accelerator.Allocate1D<float>(src.ElementCount);
            await buf.View.CopyFromAsync(src.Data);
            owned[kv.Key] = new Tensors.OwnedTensor<float>(buf, src.Shape, kv.Key);
        }
        await _accelerator.SynchronizeAsync();

        return new Tensors.OwnedTensorMap<float>(owned);
    }

    /// <summary>Run inference with a single input. Returns the first output tensor.</summary>
    public Tensor Run(string inputName, Tensor input)
    {
        var outputs = _executor.Run(new Dictionary<string, Tensor> { [inputName] = input });
        return outputs.Values.First();
    }

    /// <summary>Summary string for logging/display.</summary>
    public override string ToString()
    {
        var inShape = InputShapes.Count > 0 ? $"[{string.Join(",", InputShapes.Values.First())}]" : "?";
        var outShape = OutputShapes.Count > 0 ? $"[{string.Join(",", OutputShapes.Values.First())}]" : "?";
        return $"{ModelName}: {NodeCount} nodes, {WeightCount} weights, {string.Join("+", OperatorTypes)}, input={inShape} output={outShape}";
    }

    /// <summary>
    /// Download bytes by streaming the response in 1 MB chunks, reporting progress and yielding periodically so a
    /// long download does not freeze the UI. Streams on desktop AND in the browser.
    /// </summary>
    /// <remarks>
    /// ⚠️ Two stacked summaries used to sit here, and the second one claimed this "avoids OOM for large files in
    /// browser WASM". It did not. <c>HttpCompletionOption.ResponseHeadersRead</c> does nothing by itself in the
    /// browser, so the body was buffered whole into the managed heap - by DOUBLING - and a 329 MB model then
    /// OOM'd before reaching the chunk loop. The request now opts in to browser response streaming explicitly,
    /// which is what makes the claim true. See the comments in the body.
    /// <para>
    /// This still returns a <c>byte[]</c>, so ONE copy of the file does land on the managed heap. That is the
    /// method's contract and its callers'. Where a model can stay JS-side, prefer the streaming route
    /// (<c>HubModelStream</c> / <c>IJSReadStream</c>) over materialising it here.
    /// </para>
    /// </remarks>
    /// <param name="http">Client to download with.</param>
    /// <param name="url">Absolute URL of the file.</param>
    /// <param name="onProgress">Optional ("download", percent) callback.</param>
    /// <returns>The downloaded bytes.</returns>
    public static async Task<byte[]> DownloadBytesChunkedAsync(HttpClient http, string url,
        Action<string, int>? onProgress = null)
    {
        long? expectedLength = null;
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, url);
            // Revalidate rather than take an old cached copy of a file that may have been replaced at the same URL.
            Hub.BrowserCache.SetMode(request, "no-cache");

            // In the BROWSER, HttpCompletionOption.ResponseHeadersRead does NOTHING on its own: the fetch-based
            // handler buffers the whole body into the MANAGED heap unless the request explicitly opts in to
            // response streaming. Without this line ReadAsStreamAsync below lands in LoadIntoBufferAsync and a
            // 329 MB model is materialised whole - and grown by DOUBLING - before a single byte reaches the
            // chunk loop this method is named for. That is the OOM, and it is the standing "bulk bytes stay in
            // JS, never the .NET managed heap" rule broken on every browser model download.
            //
            // Set by the raw option key rather than Blazor's SetBrowserResponseStreamingEnabled extension, so
            // this library keeps taking no dependency on Microsoft.AspNetCore.Components.WebAssembly. The key is
            // exactly what that extension sets, verified against the shipped assembly. Off-browser handlers
            // ignore an unknown option, so this is a no-op on desktop.
            request.Options.Set(new HttpRequestOptionsKey<bool>("WebAssemblyEnableStreamingResponse"), true);

            using var response = await Hub.ModelsHost.SendAsync(http, request, HttpCompletionOption.ResponseHeadersRead);
            response.EnsureSuccessStatusCode();

            // Content-Length is a SIZE HINT, never where the body ends. With Content-Encoding (GitHub Pages gzips .onnx and .tflite) it is the COMPRESSED size and the
            // browser hands back DECODED bytes: MobileNetV2 14,246,826 bytes with Content-Length 13,120,039 (Bones, 2026-11-25), BlazeFace 229,746 with 199,050
            // (2026-09-27, then blamed on the browser cache and a service worker). Stopping at it returned a truncated model. Cross-origin the Content-Encoding
            // header itself is hidden (not CORS-safelisted), so a missing header proves nothing.
            var contentLength = response.Content.Headers.ContentLength;
            bool encoded = response.Content.Headers.ContentEncoding.Count > 0;
            expectedLength = encoded ? null : contentLength;
            using var stream = new Hub.StallLimitedStream(await response.Content.ReadAsStreamAsync(), Hub.StallLimitedStream.DefaultLimit, url);

            // If content length is known, read in 1MB chunks with progress
            if (contentLength.HasValue && contentLength.Value > 0)
            {
                var result = new byte[contentLength.Value];
                int totalRead = 0;
                int lastPercent = -1;
                int yieldCounter = 0;
                var buffer = new byte[1024 * 1024]; // 1MB chunks
                while (true)
                {
                    int read = await stream.ReadAsync(buffer, 0, buffer.Length);
                    if (read == 0) break;
                    if (totalRead + read > result.Length)      // more than the hint: a decoded body. Grow by a quarter: a model is megabytes, doubling wastes half of them
                        Array.Resize(ref result, (int)Math.Min(Array.MaxLength, Math.Max((long)totalRead + read, result.Length + (long)result.Length / 4 + buffer.Length)));
                    Buffer.BlockCopy(buffer, 0, result, totalRead, read);
                    totalRead += read;

                    int pct = (int)Math.Min(99, totalRead * 100L / contentLength.Value);   // 100 is reported when the body ended
                    if (pct != lastPercent)
                    {
                        lastPercent = pct;
                        onProgress?.Invoke("download", pct);
                    }

                    // Yield every 4MB to keep UI responsive
                    if (++yieldCounter % 4 == 0)
                        await Task.Yield();
                }

                // The stream ended. FEWER bytes than an unencoded Content-Length is a truncated body: fall through to a non-streaming, cache-busted GET below.
                // More bytes than it, or any count with Content-Encoding, is a decoded body (a truncated compressed stream fails in the decoder, not here).
                if (encoded || totalRead >= contentLength.Value)
                {
                    if (totalRead != result.Length) Array.Resize(ref result, totalRead);
                    onProgress?.Invoke("download", 100);
                    return result;
                }
            }
            else
            {
                // Unknown length: stream into expanding MemoryStream
                using var ms = new MemoryStream();
                var unknownBuffer = new byte[1024 * 1024];
                int unknownYield = 0;
                int bytesRead;
                while ((bytesRead = await stream.ReadAsync(unknownBuffer, 0, unknownBuffer.Length)) > 0)
                {
                    ms.Write(unknownBuffer, 0, bytesRead);
                    if (++unknownYield % 4 == 0)
                        await Task.Yield();
                }
                if (ms.Length > 0)
                    return ms.ToArray();
            }
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            // Streaming download not supported — fall through to ReadAsByteArrayAsync.
            //
            // An OutOfMemoryException is deliberately NOT caught here. The fallback below buffers the ENTIRE
            // body a second time, so swallowing an OOM meant retrying the allocation that just failed - it
            // turned one 329 MB allocation into two and reported the failure from the retry, hiding where the
            // memory actually went. If we are out of memory, say so at the point it happened.
            _ = ex;
        }

        // Fallback: non-streaming byte-array download. No WebAssemblyEnableStreamingResponse.
        // Cache-bust: a fresh request, not a copy of the short one.
        onProgress?.Invoke("download", 0);
        var fallbackUrl = url.Contains('?', StringComparison.Ordinal)
            ? url + "&_dl=" + DateTime.UtcNow.Ticks
            : url + "?_dl=" + DateTime.UtcNow.Ticks;
        using var fallbackRequest = new HttpRequestMessage(HttpMethod.Get, fallbackUrl);
        Hub.BrowserCache.SetMode(fallbackRequest, "no-store");
        using var fallbackResponse = await Hub.ModelsHost.SendAsync(http, fallbackRequest);
        fallbackResponse.EnsureSuccessStatusCode();
        var bytes = await fallbackResponse.Content.ReadAsByteArrayAsync();
        // as above: fewer bytes than an unencoded Content-Length is truncated; more, or any count with Content-Encoding, is a decoded body
        long? fallbackCl = fallbackResponse.Content.Headers.ContentEncoding.Count > 0 ? null : fallbackResponse.Content.Headers.ContentLength ?? expectedLength;
        // ... unless the browser hid the Content-Encoding (cross-origin) of a file that compressed to MORE than its size: a ranged probe is answered unencoded, so it has the real size
        if (fallbackCl.HasValue && bytes.Length < fallbackCl.Value && !(OperatingSystem.IsBrowser() && await Hub.ModelsHost.ProbeSizeAsync(http, url) == bytes.Length))
            throw new InvalidDataException($"Download of '{url}' truncated: got {bytes.Length} bytes, Content-Length {fallbackCl.Value}.");
        onProgress?.Invoke("download", 100);
        return bytes;
    }

    /// <summary>
    /// Bytes this session holds on the device now: its weights, the quantized / low-precision copies it owns, and the working buffers its executors keep between runs
    /// (each counted once), those of its draft model or draft block included. Not counted: scratch the operators' kernels keep for themselves, a decode KV cache passed in by the caller, and the accelerator's own staging.
    /// Right after loading it is exactly what the accelerator allocated for the session (<see cref="Accelerator.AllocatedDeviceBytes"/>, every backend); after runs, kernel scratch makes the
    /// session hold more than this (SqueezeNet: 73.5 % counted on CUDA, OpenCL and WebGPU). <see cref="ModelResidency"/> decides from the accelerator's own count when a budget is set, so the
    /// gap never lets it overfill the device. Test: <c>InferenceSession_DeviceBytes_MatchesTheAcceleratorsCount</c>.
    /// </summary>
    public long DeviceBytes
    {
        get
        {
            if (IsDisposed) return 0;
            var buffers = new HashSet<MemoryBuffer>(ReferenceEqualityComparer.Instance); CollectDeviceBuffers(buffers); CollectDraftingBuffers(buffers);
            long total = 0;
            foreach (var b in buffers) if (!b.IsDisposed) total += b.HeldBytes;
            return total + (_mtp?.Kv?.DeviceBytes ?? 0);
        }
    }

    private void CollectDeviceBuffers(HashSet<MemoryBuffer> buffers)
    {
        _pool.CollectDeviceBuffers(buffers);
        _executor.CollectDeviceBuffers(buffers);
        foreach (var exec in _shapeExecutors.Values) exec.CollectDeviceBuffers(buffers);
        if (_ownedBuffers != null)
            foreach (var owned in _ownedBuffers)
            {
                if (owned is MemoryBuffer mb) buffers.Add(Tensors.BufferPool.RawBuffer(mb));
                else if (owned is WeightLoader { DeviceBuffer: { } wb }) buffers.Add(Tensors.BufferPool.RawBuffer(wb));
                else if (owned is Kernels.ExpertStore experts) foreach (var eb in experts.DeviceBuffers) buffers.Add(Tensors.BufferPool.RawBuffer(eb));
            }
    }

    /// <summary>True once <see cref="Dispose"/> has run (its weights and buffers are freed).</summary>
    public bool IsDisposed { get; private set; }

    public void Dispose()
    {
        IsDisposed = true;
        _convStateCache?.Dispose(); _convStateCache = null;   // session-owned conv-state buffers (LFM2 decode)
        _recurrentState?.Dispose(); _recurrentState = null; ForgetStates(); FreeMarks();
        _mtp?.Dispose(); _mtp = null; _assistant?.Dispose(); _assistant = null; _checks?.Dispose(); _checks = null; FreeVariables();
        _executor.Dispose();
        // Dispose per-shape recompiled executors (each owns its own intermediate buffer pool).
        foreach (var exec in _shapeExecutors.Values)
            try { exec.Dispose(); } catch { }
        _shapeExecutors.Clear();
        _shapeExecutorLru.Clear();
        _pool.Dispose();
        _registry.Pictures?.Dispose();
        _registry.Dispose();
        // Dispose buffers not tracked by the pool (GGUF quantized bytes, etc.)
        if (_ownedBuffers != null)
            foreach (var buf in _ownedBuffers)
                try { buf.Dispose(); } catch { }

        // ── Release the MANAGED heap too, not just the GPU ───────────────────────────────────────────
        // ⚠️ Everything above frees DEVICE memory. These fields are .NET objects, and on Blazor WASM the
        // managed heap is the scarce one: `_recompileFloatSeed` is a dictionary of the model's weights as
        // float[], and `_recompileGraph` holds the graph with its initializers. A whole model, in managed
        // memory, per session.
        //
        // ⚠️ WHY NULLING MATTERS EVEN THOUGH Dispose ALREADY RAN. If a disposed session became unreachable
        // the GC would take these with it and this would be pointless. It does not: the browser backends
        // RETAIN Contexts and Accelerators (measured, ~0.9 MiB per test, never collected), so a session
        // reachable from a retained accelerator keeps its weights alive forever. Nulling breaks the chain
        // from the leaked object to the bulk data - the leak becomes an empty shell of a few bytes instead
        // of a model.
        //
        // ⚠️ MEASURED, and this is what it costs: a full six-backend PMT sweep died in the Wasm lane with
        // "Garbage collector could not allocate 16384u bytes of memory for major heap section", which kills
        // the .NET runtime outright and takes the page with it. The tests that happened to be running were
        // blamed; they were only the ones that asked for memory last.
        //
        // Safe here: the executors that were handed `_weights` were disposed above and hold their own
        // reference, so clearing the session's dictionary cannot pull the rug from under one. Nothing may
        // read a session after Dispose.
        _recompileGraph = _pastGraph = null;
        _recompileConstSeed = null;
        _recompileFloatSeed = null;
        // ⚠️ NOT _weights, for the same reason as GraphExecutor.Dispose: the executors were handed this
        // exact dictionary and a caller may still hold a session-derived object. The three fields above are
        // session-OWNED and are the large ones anyway - the weight seed is the model, the graph carries its
        // initializers. Emptying the shared map bought nothing and broke every backend.
    }

    // Pre-extract pads tensors (Pad opset >= 11) into runtime constants at session init.
    // Without this, GraphExecutor must GPU-readback each Pad node's pads tensor at execute time
    // (~50ms/Pad on Wasm) just to size the output buffer correctly. Pads are tiny (2*rank ints)
    // so safe to cache once at session creation. Closes StyleMosaic Wasm 2GiB cap by removing
    // per-execute readback allocation pressure. Geordi 2026-05-04 endorsed approach.
    /// <summary>
    /// Folds <c>Cast(to=FLOAT)</c> of an FP16 initializer into the weight itself: the pattern of an FP32 model whose
    /// weights are STORED as FP16 (tools/onnx-weights-fp16.py: <c>W__fp16 -> Cast -> W</c>). The Cast node is removed,
    /// its output becomes the initializer, and the loader streams the FP16 bytes under that name and upcasts them once
    /// on the GPU. Without this the Cast runs on every forward. Only a Cast that is the initializer's ONLY consumer and
    /// does not produce a graph output is folded. Returns source name -> Cast output name.
    /// </summary>
    internal static Dictionary<string, string> FoldWeightUpcastCasts(ModelGraph graph, Onnx.OnnxModelProto parsed)
    {
        var folded = new Dictionary<string, string>();
        var fp16 = new HashSet<string>(parsed.Graph.Initializers.Where(t => t.DataType == 10).Select(t => t.Name));
        if (fp16.Count == 0) return folded;
        var uses = new Dictionary<string, int>();
        foreach (var node in graph.Nodes)
            foreach (var input in node.Inputs)
                if (!string.IsNullOrEmpty(input)) uses[input] = uses.GetValueOrDefault(input) + 1;
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name));
        for (int i = graph.Nodes.Count - 1; i >= 0; i--)
        {
            var node = graph.Nodes[i];
            if (node.OpType != "Cast" || node.Inputs.Count != 1 || node.Outputs.Count != 1) continue;
            var source = node.Inputs[0];
            var output = node.Outputs[0];
            bool toFloat = node.Attributes != null && node.Attributes.TryGetValue("to", out var to)
                && to.ValueKind == System.Text.Json.JsonValueKind.Number && to.GetInt64() == 1;
            if (!toFloat || !fp16.Contains(source) || uses.GetValueOrDefault(source) != 1 || graphOutputs.Contains(output)
                || !graph.Initializers.TryGetValue(source, out var shape) || graph.Initializers.ContainsKey(output))
                continue;
            graph.Initializers[output] = shape;
            graph.Initializers.Remove(source);
            graph.Nodes.RemoveAt(i);
            folded[source] = output;
        }
        return folded;
    }

    private static void PreExtractPads(
        Onnx.OnnxModelProto parsedModel,
        Dictionary<string, float[]> cpuSmallWeights,
        Dictionary<string, float[]> constantFloatValues,
        Graph.ModelGraph graph)
    {
        foreach (var node in parsedModel.Graph.Nodes)
        {
            if (node.OpType != "Pad" || node.Inputs.Count < 2) continue;
            var padsName = node.Inputs[1];
            if (string.IsNullOrEmpty(padsName) || constantFloatValues.ContainsKey(padsName)) continue;

            float[]? padsData = null;
            // Layer 1: cpuSmallWeights covers <=64-elem initializers + Constant-node outputs already populated upstream.
            if (cpuSmallWeights.TryGetValue(padsName, out var fromSmall))
            {
                padsData = fromSmall;
            }
            else
            {
                // Layer 2: oversized initializer (defensive - pads are typically 2*rank ints, never >64 in practice).
                Onnx.OnnxTensorProto? init = null;
                foreach (var i in parsedModel.Graph.Initializers)
                {
                    if (i.Name == padsName) { init = i; break; }
                }
                if (init != null && init.DataLocation != 1)
                {
                    padsData = init.ToFloatArray();
                }
                else
                {
                    // Layer 3: Constant node output not captured upstream (defensive - Constant loop above already covers).
                    Onnx.OnnxNodeProto? constNode = null;
                    foreach (var n in parsedModel.Graph.Nodes)
                    {
                        if (n.OpType == "Constant" && n.Outputs.Count > 0 && n.Outputs[0] == padsName) { constNode = n; break; }
                    }
                    if (constNode != null)
                    {
                        var valueAttr = constNode.Attributes.FirstOrDefault(a => a.Name == "value");
                        if (valueAttr?.T != null)
                            padsData = valueAttr.T.ToFloatArray();
                    }
                }
            }

            if (padsData == null) continue;
            // Seed constantFloatValues only - that flows into runtimeConstants in GraphExecutor
            // and lets the runtime Pad shape resolver hit path 1. Do NOT mirror to
            // graph.ConstantData / graph.FloatConstantData; those feed the optimizer's
            // compile-time fold pass which is tested for tensors that are also in
            // graph.Initializers. Adding Constant-node-sourced entries there puts the
            // optimizer in a state it has not been validated against and tripped
            // StyleMosaic WebGPU regular-path execution at rc.24 (verified via bisect).
            constantFloatValues[padsName] = padsData;
        }
    }
}

/// <summary>Supported model file formats.</summary>
public enum ModelFormat
{
    Unknown,
    ONNX,
    TFLite,
    GGUF,
    SafeTensors,
    TFGraphDef,
    PyTorch,
    CoreML,
    SPZ,
    PLY,
    GLTF,
    OBJ,
    /// <summary>The <c>saved_model.pb</c> of a TensorFlow SavedModel, whose weights are in files beside it.</summary>
    TFSavedModel,
}
