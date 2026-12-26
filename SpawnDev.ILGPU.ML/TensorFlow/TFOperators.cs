using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TensorFlow;

/// <summary>
/// Turns the nodes of a TensorFlow graph into nodes with ONNX's operators. An operator without a translation is refused by name: a model with a hole in it gives numbers that look like results.
/// <para>Only what the outputs need is translated, from the outputs back, so input pipelines, savers and summaries in the file do not matter. The file states few shapes: those of the inputs and constants, from which the others follow
/// as far as a translation needs them (<see cref="Sides"/>, -1 where only the run knows). Shapes that a graph computes from known ones become constants (<see cref="Fold"/>).</para>
/// <para>Images stay in the order the file has them, channels last as a rule. The results are held against TensorFlow's own (<c>MLTestBase.TFGraphOpsTests</c>, tools/gen_tf_graph_ops.py).</para>
/// </summary>
internal sealed partial class TFOperators : NodeWriter
{
    /// <summary>What the graph, its functions and its bodies have in common.</summary>
    private sealed class Common(TFGraphDef file, ModelGraph graph, TFGraphDefOptions options, long most)
    {
        public readonly TFGraphDef File = file; public readonly ModelGraph Graph = graph; public readonly TFGraphDefOptions Options = options; public readonly long Most = most;

        /// <summary>TensorFlow's type and what is known of the shape, for every value by its name in the graph.</summary>
        public readonly Dictionary<string, (int Type, int[]? Shape)> Values = new(StringComparer.Ordinal);

        /// <summary>All values that do not depend on an input; and of small ones that do, the numbers that are known all the same (NaN for the others).</summary>
        public readonly Dictionary<string, float[]> Constants = new(StringComparer.Ordinal), Partly = new(StringComparer.Ordinal);
        public long Spent, Spread; public int Depth;

        /// <summary>The variables whose values stay in the checkpoint, by their names in the graph.</summary>
        public readonly Dictionary<string, TFTensor> Later = new(StringComparer.Ordinal);

        /// <summary>All numbers of a constant, null when it is none. For a variable that has not been read they are zeros: the conversion begins again when it has been.</summary>
        public float[]? NumbersOf(string value)
        {
            if (Constants.GetValueOrDefault(value) is { } known) return known; if (!Later.TryGetValue(value, out var stored)) return null; stored.Asked = true; return Constants[value] = new float[stored.Count];
        }

        /// <summary>The lists of the graph by the name of their value, the loops of version 1's kind, and what the lengths of lists were taken from.</summary>
        public readonly Dictionary<string, Kept> Lists = new(StringComparer.Ordinal); public readonly Dictionary<(Dictionary<string, TFNodeDef>, string), Frame> Frames = new(); public readonly Dictionary<string, object> Counted = new(StringComparer.Ordinal);

        /// <summary>What the shapes in the graph are of, and which side of which value a single number is.</summary>
        public readonly Dictionary<string, string> ShapeOf = new(StringComparer.Ordinal); public readonly Dictionary<string, (string Of, int Side)> Taken = new(StringComparer.Ordinal);
    }

    /// <summary>The nodes that see each other: those of the graph, or of one call of a function.</summary>
    private sealed class Scope
    {
        public readonly string Front; public readonly bool Function; public readonly Dictionary<string, TFNodeDef> Nodes = new(StringComparer.Ordinal); private readonly Scope? _around;

        /// <summary>For every node translated, the names of its outputs in the graph.</summary>
        public readonly Dictionary<string, string?[]> Done = new(StringComparer.Ordinal);
        private readonly HashSet<string> _read = new(StringComparer.Ordinal);

        /// <summary>The same nodes once more, for a branch or a step of a loop that stands between the others: some of them have another value there.</summary>
        public Scope(string front, Scope around) { Front = front; Function = around.Function; Nodes = around.Nodes; _read = around._read; _around = around; }
        public string?[]? Made(string node) => Done.TryGetValue(node, out var made) ? made : _around?.Made(node);

        public Scope(string front, bool function, List<TFNodeDef> nodes)
        {
            Front = front; Function = function;
            foreach (var node in nodes) if (!Nodes.TryAdd(node.Name, node)) throw new InvalidDataException($"TensorFlow: two nodes with the name '{node.Name}'");
            foreach (var node in nodes) foreach (string input in node.Inputs) Read(input);
        }

        public void Read(string reference) { var (node, output, control) = Reference(reference); if (!control) _read.Add(node + ":" + output); }
        public bool IsRead(string node, int output) => _read.Contains(node + ":" + output);

        /// <summary>A graph writes <c>node</c> or <c>node:2</c>; a function <c>argument</c> or <c>node:name of the output:2</c>; <c>^node</c> only sets an order.</summary>
        public (string Node, int Output, bool Control) Reference(string text)
        {
            if (text.StartsWith('^')) return (text[1..], 0, true); int a = text.IndexOf(':'); if (a < 0) return (text, 0, false);
            static int Number(string s) => int.TryParse(s, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int n) && n < 1 << 16 ? n : throw new InvalidDataException($"TensorFlow: the output number '{s}'");
            string node = text[..a]; int b = text.IndexOf(':', a + 1); if (b < 0 && !Function) return (node, Number(text[(a + 1)..]), false);
            string output = b < 0 ? text[(a + 1)..] : text[(a + 1)..b]; int first = Nodes.TryGetValue(node, out var n) && OutputNames.TryGetValue(n.Op, out var names) ? Array.IndexOf(names, output) : 0;
            return (node, Math.Max(first, 0) + (b < 0 ? 0 : Number(text[(b + 1)..])), false);
        }
    }

    /// <summary>The outputs of operators that have more than one with a name of its own. Functions name them, a graph counts them.</summary>
    private static readonly Dictionary<string, string[]> OutputNames = new(StringComparer.Ordinal)
    {
        ["FusedBatchNorm"] = new[] { "y", "batch_mean", "batch_variance", "reserve_space_1", "reserve_space_2" }, ["FusedBatchNormV2"] = new[] { "y", "batch_mean", "batch_variance", "reserve_space_1", "reserve_space_2" },
        ["FusedBatchNormV3"] = new[] { "y", "batch_mean", "batch_variance", "reserve_space_1", "reserve_space_2", "reserve_space_3" }, ["TopK"] = new[] { "values", "indices" }, ["TopKV2"] = new[] { "values", "indices" }, ["Unique"] = new[] { "y", "idx" },
        ["UniqueV2"] = new[] { "y", "idx" }, ["UniqueWithCounts"] = new[] { "y", "idx", "count" }, ["UniqueWithCountsV2"] = new[] { "y", "idx", "count" }, ["MaxPoolWithArgmax"] = new[] { "output", "argmax" }, ["ListDiff"] = new[] { "out", "idx" },
        ["NonMaxSuppressionV4"] = new[] { "selected_indices", "valid_outputs" }, ["NonMaxSuppressionV5"] = new[] { "selected_indices", "selected_scores", "valid_outputs" },
        ["CombinedNonMaxSuppression"] = new[] { "nmsed_boxes", "nmsed_scores", "nmsed_classes", "valid_detections" }, ["SoftmaxCrossEntropyWithLogits"] = new[] { "loss", "backprop" }, ["SparseSoftmaxCrossEntropyWithLogits"] = new[] { "loss", "backprop" },
        ["Switch"] = new[] { "output_false", "output_true" }, ["Merge"] = new[] { "output", "value_index" }, ["LSTMBlockCell"] = new[] { "i", "cs", "f", "o", "ci", "co", "h" }, ["BlockLSTM"] = new[] { "i", "cs", "f", "o", "ci", "co", "h" },
        ["BlockLSTMV2"] = new[] { "i", "cs", "f", "o", "ci", "co", "h" }, ["GRUBlockCell"] = new[] { "r", "u", "c", "h" }, ["CudnnRNN"] = new[] { "output", "output_h", "output_c", "reserve_space" },
        ["CudnnRNNV2"] = new[] { "output", "output_h", "output_c", "reserve_space", "host_reserved" }, ["CudnnRNNV3"] = new[] { "output", "output_h", "output_c", "reserve_space", "host_reserved" }, ["TensorListPopBack"] = new[] { "output_handle", "tensor" },
        ["BroadcastGradientArgs"] = new[] { "r0", "r1" }, ["RaggedRange"] = new[] { "rt_nested_splits", "rt_dense_values" }, ["SparseReshape"] = new[] { "output_indices", "output_shape" },
        ["SparseFillEmptyRows"] = new[] { "output_indices", "output_values", "empty_row_indicator", "reverse_index_map" }, ["CTCGreedyDecoder"] = new[] { "decoded_indices", "decoded_values", "decoded_shape", "log_probability" },
        ["Qr"] = new[] { "q", "r" }, ["Svd"] = new[] { "s", "u", "v" }, ["SelfAdjointEigV2"] = new[] { "e", "v" }, ["Lu"] = new[] { "lu", "p" }, ["LogMatrixDeterminant"] = new[] { "sign", "log_abs_determinant" },
    };

    private readonly Common _common; private readonly Scope _scope; private TFNodeDef _node = null!; private string[] _in = Array.Empty<string>(); private int _temporaries; private HashSet<string> _ends = new(StringComparer.Ordinal);

    private TFOperators(Common common, Scope scope, ModelGraph graph, Dictionary<string, float[]> weights) : base(graph, weights) { _common = common; _scope = scope; }

    /// <summary>The whole file as a graph, with its constants.</summary>
    public static (ModelGraph Graph, Dictionary<string, float[]> Constants) Build(TFGraphDef file, TFGraphDefOptions options) { var (graph, constants, _) = BuildWithLater(file, options); return (graph, constants); }

    /// <summary>The same, with the variables whose values nobody asked for: they are not among the constants.</summary>
    internal static (ModelGraph Graph, Dictionary<string, float[]> Constants, Dictionary<string, TFTensor> Later) BuildWithLater(TFGraphDef file, TFGraphDefOptions options)
    {
        var graph = new ModelGraph { Name = "TFGraphDef" }; var weights = new Dictionary<string, float[]>(StringComparer.Ordinal); long size = 1 << 28;
        foreach (var node in file.Nodes.Concat(file.Functions.Values.SelectMany(f => f.Nodes)))
            size += 64L * (256 + node.Name.Length + node.Inputs.Sum(i => (long)i.Length)) + (node.Attributes.TryGetValue("value", out var v) && v.Tensor is { } t ? 16L * (t.Content.Length + 4L * t.Values.Length + (t.Stored?.Size ?? 0)) : 0);
        var common = new Common(file, graph, options, size); new TFOperators(common, new Scope("", false, file.Nodes), graph, weights).Run(); return (graph, weights, common.Later);
    }

    // ── The graph's ends ──

    /// <summary>Nodes nobody reads that are no results: an order to do something, or something left over.</summary>
    private static bool IsResult(TFNodeDef node) => node.Op is not ("Const" or "Placeholder" or "PlaceholderV2" or "PlaceholderWithDefault" or "NoOp" or "Assert" or "Print" or "PrintV2" or "SaveV2" or "Save" or "SaveSlices" or "RestoreV2" or "Restore" or "ShardedFilename"
        or "MergeV2Checkpoints" or "ScalarSummary" or "HistogramSummary" or "ImageSummary" or "MergeSummary" or "VarHandleOp" or "VariableV2" or "Variable" or "Assign" or "AssignVariableOp" or "AssignSubVariableOp" or "AssignAddVariableOp" or "VarIsInitializedOp"
        or "InitializeTableV2" or "LookupTableImportV2");

    private void Run()
    {
        var options = _common.Options; var given = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (name, shape) in options.Inputs ?? new())
        {
            var (node, output, _) = _scope.Reference(name); if (!_scope.Nodes.TryGetValue(node, out var of)) throw new ArgumentException($"TensorFlow: the file has no node '{node}', which the inputs name");
            given[Plain(node, output)] = given.Count; if (of.Op is "Placeholder" or "PlaceholderV2") continue;       // its own translation takes the shape
            _node = of; Give(output, Ask(Plain(node, output), of.GetAttrType("dtype", of.GetAttrType("DstT", of.GetAttrType("T", 1))), shape));
        }

        string[] wanted;
        if (options.Outputs is { Length: > 0 } named) { wanted = named; foreach (string name in named) _scope.Read(name); }
        else
        {
            var read = _scope.Nodes.Values.SelectMany(n => n.Inputs).Select(i => _scope.Reference(i).Node).ToHashSet(StringComparer.Ordinal); var loose = _scope.Nodes.Values.Where(n => !read.Contains(n.Name)).ToArray();
            var ends = loose.Where(IsResult).ToArray(); if (_scope.Nodes.Values.Any(n => n.Op is "Switch" or "RefSwitch")) ends = ends.Where(n => Switches(n.Name).Count == 0).ToArray(); if (ends.Length == 0) ends = loose.Where(n => n.Op is "Const").ToArray(); _ends = ends.Select(n => n.Name).ToHashSet(StringComparer.Ordinal); wanted = ends.Select(n => n.Name).ToArray();
        }

        foreach (string name in wanted)
        {
            var (node, output, control) = _scope.Reference(name); if (control || !_scope.Nodes.ContainsKey(node)) throw new ArgumentException($"TensorFlow: the file has no node '{node}', which the outputs name"); Visit(node); var made = _scope.Done[node];
            foreach (int k in _ends.Contains(node) ? Enumerable.Range(0, made.Length).Where(i => made[i] != null) : new[] { output })
            {
                string value = ValueOf(node, k), as_ = Plain(node, k); var (type, shape) = _common.Values[value]; if (_graph.Outputs.Any(o => o.Name == as_)) continue;
                if (IsComplex(type)) { if (value != as_) { _graph.InitializerDataTypes![as_] = OnnxDataType.FLOAT; Add("Identity", new[] { value }, new[] { as_ }); } _graph.Outputs.Add(new GraphValueInfo { Name = as_, Shape = shape?.Append(2).ToArray() ?? Array.Empty<int>() }); continue; }
                if (OnnxOf(type) == 0) { if (_ends.Contains(node)) continue; throw new NotSupportedException($"TensorFlow: the output '{as_}' has values of the type {TFTensor.TypeName(type)}"); }
                if (value != as_) { Note(as_, type, shape); Add("Identity", new[] { value }, new[] { as_ }); }
                _graph.Outputs.Add(new GraphValueInfo { Name = as_, Shape = shape ?? Array.Empty<int>() });
            }
        }

        // the inputs the caller named, in that order, and then the others as the file has them
        var place = _scope.Nodes.Keys.Select((name, i) => (name, i)).ToDictionary(p => p.name, p => p.i + given.Count, StringComparer.Ordinal);
        _graph.Inputs = _graph.Inputs.OrderBy(i => given.TryGetValue(i.Name, out int k) ? k : place.GetValueOrDefault(_scope.Reference(i.Name).Node, int.MaxValue)).ToList(); Prune();
    }

    /// <summary>What a value of the graph is called outside: <c>node</c> for a node's first output, <c>node:1</c> for the next.</summary>
    private static string Plain(string node, int output) => output == 0 ? node : node + ":" + output;

    /// <summary>Constants that no node reads any more: the filters turned for another order of the dimensions, axes that became attributes.</summary>
    private void Prune()
    {
        var used = NamesIn(_graph); used.UnionWith(_graph.Outputs.Select(o => o.Name));
        foreach (string name in _weights.Keys.Concat(_common.Later.Keys).Where(name => !used.Contains(name)).ToArray()) { _weights.Remove(name); _common.Later.Remove(name); _graph.Initializers.Remove(name); _graph.InitializerDataTypes!.Remove(name); _graph.ScalarTensorNames!.Remove(name); }
    }

    private string Ask(string name, int type, int[]? shape)
    {
        if (OnnxOf(type) == 0) throw new NotSupportedException($"TensorFlow: the input '{name}' takes values of the type {TFTensor.TypeName(type)}. Name the value behind the part that reads them as the input (TFGraphDefOptions.Inputs)");
        if (shape == null) throw new NotSupportedException($"TensorFlow: the file does not say how many dimensions the input '{name}' has. Give its shape (inputShapes, or TFGraphDefOptions.Inputs)");
        if (shape.Length > MostSides) throw new InvalidDataException($"TensorFlow: the input '{name}' has {shape.Length} dimensions");
        _graph.Inputs.Add(new GraphValueInfo { Name = name, Shape = shape }); Note(name, type, shape); return name;
    }

    // ── From node to node ──

    /// <summary>Translates a node and everything it reads. Not recursive: a graph can be thousands of nodes deep.</summary>
    private void Visit(string name)
    {
        if (_scope.Made(name) != null) return; var open = new HashSet<string>(StringComparer.Ordinal); var stack = new Stack<(TFNodeDef Node, int Next)>(); Push(name);
        void Push(string node)
        {
            if (!_scope.Nodes.TryGetValue(node, out var found)) throw new InvalidDataException($"TensorFlow: no node '{node}'"); if (!open.Add(node)) throw new InvalidDataException($"TensorFlow: the node '{node}' reads its own output"); stack.Push((found, 0));
        }
        while (stack.TryPop(out var top))
        {
            int k = top.Next; if (k == top.Node.Inputs.Count || top.Node.Op is "Merge" or "RefMerge" or "Exit" or "RefExit") {       // these two find what they need themselves
                Convert(top.Node); open.Remove(top.Node.Name); continue; }
            stack.Push((top.Node, k + 1)); var (node, _, control) = _scope.Reference(top.Node.Inputs[k]); if (!control && _scope.Made(node) == null) Push(node);
        }
    }

    private string ValueOf(string node, int output) => _scope.Made(node) is { } made && output < made.Length && made[output] is { } value ? value
        : throw new NotSupportedException($"TensorFlow: output {output} of {(_scope.Nodes.TryGetValue(node, out var n) ? n.Op : "a node")} ('{node}') is not supported");

    private void Convert(TFNodeDef node)
    {
        var inputs = (node.Op is "Merge" or "RefMerge" or "Exit" or "RefExit" ? Enumerable.Empty<string>() : node.Inputs).Select(_scope.Reference).Where(r => !r.Control).Select(r => ValueOf(r.Node, r.Output)).ToArray(); _node = node; _in = inputs; _temporaries = 0; Spend(256 + 16L * inputs.Length + 2L * node.Name.Length);
        _scope.Done.TryAdd(node.Name, Array.Empty<string?>()); if (!Fold() && !Complexes()) Translate();
    }

    internal override void Spend(long bytes) { if ((_common.Spent += bytes) > _common.Most) throw new InvalidDataException("TensorFlow: the same functions over and over"); }
    protected override string Temporary() { string name = $"{_scope.Front}{_node.Name}/{_mark}~{_temporaries++}"; Spend(2 * name.Length + 64); return name; }

    // ── Reading a node ──

    private NotSupportedException No(string what) => new($"TensorFlow: {_node.Op} ('{_node.Name}'): {what} is not supported");
    private InvalidDataException Wrong(string what) => new($"TensorFlow: {_node.Op} ('{_node.Name}') {what}");
    private NotSupportedException NotTranslated() => _node.Op is "VarHandleOp" or "ReadVariableOp" or "VariableV2" or "Variable" or "RestoreV2" or "Restore"
        ? new($"TensorFlow: {_node.Op} ('{_node.Name}'): the weights are not in this file. Load the whole SavedModel (InferenceSession.CreateFromSavedModelAsync), or freeze the graph first: convert_variables_to_constants_v2, or convert_variables_to_constants of TensorFlow 1") : new($"TensorFlow: the operator {_node.Op} ('{_node.Name}') is not supported");

    /// <summary>The ONNX type a TensorFlow type has in the graph, 0 for one it cannot hold (text, complex numbers, handles).</summary>
    internal static int OnnxOf(int type) => type switch
    {
        1 or 2 or 14 or 19 => OnnxDataType.FLOAT, 3 or 13 => OnnxDataType.INT32, 4 or 12 => OnnxDataType.UINT8, 5 or 15 => OnnxDataType.INT16, 6 or 11 => OnnxDataType.INT8, 9 => OnnxDataType.INT64, 10 => OnnxDataType.BOOL, 16 or 17 => OnnxDataType.UINT16,
        22 => OnnxDataType.UINT32, 23 => OnnxDataType.UINT64, > 100 and < 124 => OnnxOf(type - 100), _ => 0,        // 101 and on: a reference to such a value
    };

    private const int Float = 1, Int32 = 3, Int64 = 9, Bool = 10;
    private bool Has(int k) => k < _in.Length;
    private string Value(int k) => k < _in.Length ? _in[k] : throw Wrong($"has no input {k}");
    private int Kind(int k) => _common.Values[Value(k)].Type;
    private string In(int k)
    {
        int type = Kind(k); if (_common.File.Changed?.Contains(_in[k]) == true) throw No($"the variable '{_in[k]}', which the model changes while it runs,");
        return OnnxOf(type) != 0 ? _in[k] : throw No($"an input of the type {TFTensor.TypeName(type)}");
    }
    private string[] All(int from = 0, int leave = 0) => Enumerable.Range(from, Math.Max(0, _in.Length - from - leave)).Select(In).ToArray();
    private int[]? Sides(int k) => _common.Values[Value(k)].Shape;
    private int Rank(int k) => Sides(k)?.Length ?? throw No($"an input {k} of which the file does not say how many dimensions it has: naming the shapes of the model's inputs may tell; without them it");
    private bool Whole(int k) => OnnxOf(Kind(k)) != OnnxDataType.FLOAT;
    private bool Wanted(int output) => _scope.IsRead(_node.Name, output) || _ends.Contains(_node.Name);
    private bool Flag(string name, bool otherwise = false) => _node.GetAttrBool(name, otherwise);
    private long Int(string name, long otherwise = 0) => _node.GetAttrInt(name, otherwise);
    private double Real(string name, double otherwise = 0) => _node.Attributes.TryGetValue(name, out var v) ? v.FloatValue : otherwise;

    /// <summary>All numbers of a constant input, null when it is none.</summary>
    private float[]? Fixed(int k) => _common.NumbersOf(Value(k));

    /// <summary>The numbers of a constant that stands for a shape, axes or the like; null when only the run knows them.</summary>
    private long[]? Few(int k) => Fixed(k) is not { } v ? null : v.Length > MostSides ? throw Wrong($"has {v.Length} values that stand for a shape") : Array.ConvertAll(v, x => (long)x);
    private long[] Few(int k, string what) => Few(k) ?? throw No($"{what} that only the run knows");
    private double One(int k, string what) => Fixed(k) is { Length: 1 } v ? v[0] : throw No($"{what} that only the run knows");

    /// <summary>The same with NaN for each number that only the run knows.</summary>
    private float[]? Partly(int k) => _common.Constants.GetValueOrDefault(Value(k)) is { Length: <= MostSides } v ? v : _common.Partly.GetValueOrDefault(Value(k));
    private int Axis(long axis, int rank) => (int)(axis < 0 ? axis + rank : axis) is var a && a >= 0 && a < Math.Max(rank, 1) ? a : throw Wrong($"has the axis {axis} of {rank} dimensions");

    // ── What a node gives ──

    private void Note(string name, int type, int[]? shape)
    {
        _common.Values[name] = (type, shape); int onnx = OnnxOf(type); if (onnx == 0) return; _graph.InitializerDataTypes![name] = onnx; if (shape is { Length: 0 }) _graph.ScalarTensorNames!.Add(name);
    }

    private void Give(int output, string value)
    {
        var made = _scope.Done.GetValueOrDefault(_node.Name) ?? Array.Empty<string?>(); if (made.Length <= output) Array.Resize(ref made, output + 1); made[output] = value; _scope.Done[_node.Name] = made;
    }

    private string Named(int output) => _scope.Front + Plain(_node.Name, output) + _half;

    /// <summary>The name a node writes an output to. The type is that of the first input unless given.</summary>
    private string Out(int[]? shape, int type = 0, int output = 0)
    {
        string name = Named(output); Note(name, type != 0 ? type : Kind(0), shape ?? Said(output)); Give(output, name); return name;
    }

    /// <summary>The shapes TensorFlow wrote beside the node, which hold for the inputs' shapes in the file.</summary>
    private int[]? Said(int output) => _node.Attributes.TryGetValue("_output_shapes", out var said) && said.Shapes is { } shapes && output < shapes.Length && shapes[output] is { } shape && shape.Length <= MostSides
        ? _common.Options.Inputs is { Count: > 0 } ? Array.ConvertAll(shape, _ => -1) : shape : null;

    /// <summary>The output is an input as it is.</summary>
    private void Same(int input = 0, int output = 0) => Give(output, Value(input));

    private string OutConstant(float[] values, int[] shape, int type, int output = 0)
    {
        string name = Out(shape, type, output); _weights[name] = values; _common.Constants[name] = values; _graph.Initializers[name] = shape; return name;
    }

    /// <summary>Element by element.</summary>
    private void One(string operation, params (string, object)[] attributes) => Do(operation, new[] { In(0) }, Out(Sides(0)), attributes);
    private void Two(string operation, int type = 0, params (string, object)[] attributes) => Do(operation, new[] { In(0), In(1) }, Out(Wide(0, 1), type), attributes);

    /// <summary>The shape of inputs that are spread over each other.</summary>
    private int[]? Wide(params int[] inputs)
    {
        int[]? y = Array.Empty<int>(); foreach (int k in inputs) y = Spread(y, Sides(k)); return y;
    }
    private int[]? Spread(int[]? a, int[]? b)
    {
        if (a == null || b == null) return null; if (a.Length < b.Length) (a, b) = (b, a); var y = (int[])a.Clone(); int from = a.Length - b.Length;
        for (int d = 0; d < b.Length; d++) { int p = a[from + d], q = b[d]; y[from + d] = p == 1 ? q : q == 1 ? p : p < 0 ? q : q < 0 || p == q ? p : throw Wrong($"gets [{string.Join(",", a)}] and [{string.Join(",", b)}], which do not fit"); }
        return y;
    }

    private static int[]? Unknown(int? rank) => rank is { } n ? Enumerable.Repeat(-1, n).ToArray() : null;
    private static int[]? With(int[]? shape, int axis, int side) { if (shape == null) return null; var y = (int[])shape.Clone(); y[axis] = side; return y; }

    private object Side(int k, int d) => Side(In(k), Sides(k), d);
    private static int Known(object side) => side is long n and >= 0 and <= int.MaxValue ? (int)n : -1;

    /// <summary>An input with its dimensions in another order: a constant is turned here, once, and not in every run.</summary>
    private string Turned(int k, int[] order, int[]? shape = null)
    {
        string x = In(k); if (Fixed(k) is not { } v || Sides(k) is not { } from || from.Length != order.Length || from.Any(d => d < 0)) { string y = Turn(x, L(order)); return shape == null ? y : Reshape(y, L(shape)); }
        int rank = order.Length; var to = Array.ConvertAll(order, d => from[d]); var step = new int[rank]; for (int d = rank - 1, s = 1; d >= 0; s *= from[d--]) step[d] = s; var by = Array.ConvertAll(order, d => step[d]);
        var all = new float[v.Length]; var at = new int[rank]; int inner = rank == 0 ? 1 : to[^1], apart = rank == 0 ? 0 : by[^1];
        for (int i = 0, p = 0; i < all.Length; i += inner)
        {
            for (int j = 0, q = p; j < inner; j++, q += apart) all[i + j] = v[q];
            for (int d = rank - 2; d >= 0; d--) { p += by[d]; if (++at[d] < to[d]) break; p -= by[d] * to[d]; at[d] = 0; }
        }
        return Constant(shape ?? to, all, OnnxOf(Kind(k)));
    }

    // ── Constants that a graph computes ──

    /// <summary>Shapes, axes and sizes that follow from what the file states are constants here, as TensorFlow's own optimizer makes them. Of a list that is known in part, such as a shape whose first side is the batch, the rest is kept in mind.</summary>
    private bool Fold()
    {
        float[]? y = null; int[]? shape = null; int type = Has(0) ? Kind(0) : 0; float[]? a = Has(0) ? Partly(0) : null, b = Has(1) ? Partly(1) : null; if (_node.Op is "Const" or "Placeholder") return false;
        static float Cut(float v) => v < 0 ? MathF.Ceiling(v) : MathF.Floor(v);
        void Pairs(Func<float, float, float> f)
        {
            if (a == null || b == null || a.Length != b.Length && a.Length != 1 && b.Length != 1 || Wide(0, 1) is not { Length: <= 1 } wide) return; int n = a.Length == 1 ? b.Length : a.Length; bool whole = Whole(0);
            y = new float[n]; for (int i = 0; i < n; i++) { float v = f(a[a.Length == 1 ? 0 : i], b[b.Length == 1 ? 0 : i]); y[i] = float.IsInfinity(v) ? float.NaN : whole ? Cut(v) : v; } shape = wide.Length == 0 ? wide : new[] { n };
        }
        void OverAll(Func<float, float, float> f, float start) { if (a != null && Sides(0) is { Length: 1 } && Has(1) && Few(1) is { Length: 1 } ax && ax[0] is 0 or -1) { y = new[] { a.Aggregate(start, f) }; shape = Flag("keep_dims") ? new[] { 1 } : Array.Empty<int>(); } }
        switch (_node.Op)
        {
            case "Shape": if (!IsComplex(type)) _common.ShapeOf[Named(0)] = Value(0); if (Sides(0) is { } s) { y = Array.ConvertAll(s, d => d < 0 ? float.NaN : d); shape = new[] { s.Length }; type = _node.GetAttrType("out_type", Int32); } break;
            case "Rank": if (Sides(0) is { } r) { y = new float[] { r.Length }; shape = Array.Empty<int>(); type = Int32; } break;
            case "Size": if (Sides(0) is { } z) { y = new[] { z.Aggregate(1f, (p, d) => p * (d < 0 ? float.NaN : d)) }; shape = Array.Empty<int>(); type = _node.GetAttrType("out_type", Int32); } break;
            case "Range":
                if (a is { Length: 1 } && b is { Length: 1 } && Has(2) && Partly(2) is { Length: 1 } step && step[0] != 0 && Math.Ceiling(((double)b[0] - a[0]) / step[0]) is <= MostSides and var count) { y = new float[Math.Max(0, (int)count)]; for (int i = 0; i < y.Length; i++) y[i] = a[0] + i * step[0]; shape = new[] { y.Length }; }
                break;
            case "Pack":
                if (Int("axis") is 0 or -1 && _in.Length <= MostSides && Enumerable.Range(0, _in.Length).All(k => Sides(k) is { Length: 0 }) && Enumerable.Range(0, _in.Length).Any(k => Partly(k) != null)) { y = Enumerable.Range(0, _in.Length).Select(k => Partly(k) is { Length: 1 } v ? v[0] : float.NaN).ToArray(); shape = new[] { y.Length }; }
                break;
            case "ConcatV2" or "Concat":
                {
                    var lists = Enumerable.Range(_node.Op == "Concat" ? 1 : 0, Math.Max(0, _in.Length - 1)).ToArray(); if (!lists.All(k => Sides(k) is { Length: 1 } one && (one[0] is >= 0 and <= MostSides)) || lists.All(k => Partly(k) == null)) break;
                    y = lists.SelectMany(k => Partly(k) ?? Enumerable.Repeat(float.NaN, Sides(k)![0])).ToArray(); shape = new[] { y.Length }; type = Kind(lists[0]); break;
                }
            case "Cast": if (a != null && Sides(0) is { Length: <= 1 } c) { type = _node.GetAttrType("DstT"); int to = OnnxOf(type); if (to is not (OnnxDataType.FLOAT or OnnxDataType.INT32 or OnnxDataType.INT64)) break; y = to == OnnxDataType.FLOAT ? a : Array.ConvertAll(a, Cut); shape = c.Length == 0 ? c : new[] { a.Length }; } break;
            case "SelectV2" or "Select":
                {
                    if (a == null || b == null || !Has(2) || Partly(2) is not { } other || Wide(0, 1, 2) is not { Length: <= 1 } wide) break; int many = wide.Length == 0 ? 1 : wide[0]; if (many < 0 || new[] { a, b, other }.Any(v => v.Length != 1 && v.Length != many)) break;
                    float At(float[] v, int i) => v[v.Length == 1 ? 0 : i]; y = new float[many]; for (int i = 0; i < many; i++) y[i] = float.IsNaN(At(a, i)) ? float.NaN : At(a, i) != 0 ? At(b, i) : At(other, i); shape = wide; type = Kind(1); break;
                }
            case "Add" or "AddV2": Pairs((p, q) => p + q); break;
            case "Sub": Pairs((p, q) => p - q); break;
            case "Mul": Pairs((p, q) => p * q); break;
            case "RealDiv": Pairs((p, q) => p / q); break;
            case "FloorDiv": Pairs((p, q) => MathF.Floor(p / q)); break;
            case "FloorMod": Pairs((p, q) => p - MathF.Floor(p / q) * q); break;
            case "Maximum": Pairs((p, q) => float.IsNaN(p) || float.IsNaN(q) ? float.NaN : MathF.Max(p, q)); break;
            case "Minimum": Pairs((p, q) => float.IsNaN(p) || float.IsNaN(q) ? float.NaN : MathF.Min(p, q)); break;
            case "Neg": if (a != null && Sides(0) is { Length: <= 1 } n) { y = Array.ConvertAll(a, v => -v); shape = n.Length == 0 ? n : new[] { a.Length }; } break;
            case "Prod": OverAll((p, q) => p * q, 1); break;
            case "Sum": OverAll((p, q) => p + q, 0); break;
            case "ExpandDims" or "Reshape" or "Squeeze":
                {
                    if (a == null) break; var given = _node.Op == "Squeeze" ? new[] { 0L } : Few(1); if (given == null) break; int[] was = Sides(0) ?? new[] { a.Length }; if (was.Length > 1) break;
                    if (_node.Op == "ExpandDims") { if (was.Length == 0) shape = new[] { 1 }; } else if (_node.Op == "Squeeze") { if (a.Length == 1) shape = Array.Empty<int>(); } else if (given.Length == 0 && a.Length == 1) shape = Array.Empty<int>(); else if (given.Length == 1 && (given[0] == -1 || given[0] == a.Length)) shape = new[] { a.Length };
                    if (shape != null) y = a; break;
                }
            case "StridedSlice":
                {
                    if (a == null || Sides(0) is not { Length: 1 } || Few(1) is not { Length: 1 } from || Few(2) is not { Length: 1 } to || Few(3) is not { Length: 1 } by || by[0] == 0 || (Int("ellipsis_mask") | Int("new_axis_mask")) != 0) break; int length = a.Length;
                    if ((Int("shrink_axis_mask") & 1) != 0) { long at = from[0] < 0 ? from[0] + length : from[0]; if (at < 0 || at >= length) throw Wrong($"takes element {from[0]} of {length}"); if (_common.ShapeOf.TryGetValue(Value(0), out var of)) _common.Taken[Named(0)] = (of, (int)at); y = new[] { a[at] }; shape = Array.Empty<int>(); break; }
                    long low = by[0] > 0 ? 0 : -1, high = by[0] > 0 ? length : length - 1; long Place(long v) => Math.Clamp(v < 0 ? v + length : v, low, high);
                    long start = (Int("begin_mask") & 1) != 0 ? by[0] > 0 ? 0 : length - 1 : Place(from[0]), stop = (Int("end_mask") & 1) != 0 ? by[0] > 0 ? length : -1 : Place(to[0]); var picked = new List<float>(); for (long i = start; by[0] > 0 ? i < stop : i > stop; i += by[0]) picked.Add(a[i]);
                    y = picked.ToArray(); shape = new[] { y.Length }; break;
                }
            case "Slice":
                if (a != null && Sides(0) is { Length: 1 } && Few(1) is { Length: 1 } first && Few(2) is { Length: 1 } size) { long f = first[0], m = size[0] < 0 ? a.Length - f : size[0]; if (f < 0 || m < 0 || f + m > a.Length) throw Wrong("takes more than there is"); y = a[(int)f..(int)(f + m)]; shape = new[] { y.Length }; }
                break;
            case "GatherV2" or "Gather":
                if (a != null && Sides(0) is { Length: 1 } && Few(1) is { } places && Sides(1) is { Length: <= 1 } form) { if (places.Any(p => p < 0 || p >= a.Length)) throw Wrong($"takes a place that is not among {a.Length}"); y = Array.ConvertAll(places, p => a[p]); shape = form.Length == 0 ? form : new[] { y.Length }; }
                break;
            case "Fill": if (Few(0) is { Length: <= 1 } dims && b is { Length: 1 } && (dims.Length == 0 || dims[0] is >= 0 and <= MostSides)) { y = Enumerable.Repeat(b[0], dims.Length == 0 ? 1 : (int)dims[0]).ToArray(); shape = dims.Length == 0 ? Array.Empty<int>() : new[] { y.Length }; type = Kind(1); } break;
        }
        if (y == null || shape == null || y.Length > MostSides || OnnxOf(type) == 0) return false;
        if (y.Any(float.IsNaN)) { if (y.Any(v => !float.IsNaN(v))) _common.Partly[Named(0)] = y; return false; }
        OutConstant(y, shape, type); return true;
    }
}
