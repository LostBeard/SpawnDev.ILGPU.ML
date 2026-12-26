using System.Runtime.ExceptionServices;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TensorFlow;

/// <summary>Which part of a SavedModel to use.</summary>
public class TFSavedModelOptions
{
    /// <summary>What to run of the model. Without it <c>serving_default</c>, or the only signature there is.</summary>
    public string? Signature { get; set; }

    /// <summary>The tags of the graph, where the file has several. Without them the graph with the tag <c>serve</c>.</summary>
    public string[]? Tags { get; set; }

    /// <summary>Shapes for inputs of which the file says none, by the signature's names; -1 for a dimension that changes from run to run.</summary>
    public Dictionary<string, int[]>? InputShapes { get; set; }
}

/// <summary>An input or output of a signature.</summary>
/// <param name="Value">The value in the graph, <c>node:0</c>.</param>
/// <param name="DataType">A TensorFlow <c>DataType</c>.</param>
/// <param name="Shape">The shape, -1 for a dimension that is not known; null when not even their number is.</param>
public sealed record TFSignatureValue(string Value, int DataType, int[]? Shape);

/// <summary>Something the model can be asked for: its inputs and outputs under names of their own.</summary>
public sealed class TFSignature
{
    public SortedDictionary<string, TFSignatureValue> Inputs { get; } = new(StringComparer.Ordinal);
    public SortedDictionary<string, TFSignatureValue> Outputs { get; } = new(StringComparer.Ordinal);
}

/// <summary>One graph of a SavedModel with its signatures.</summary>
public sealed class TFMetaGraph
{
    public List<string> Tags { get; } = new();
    public TFGraphDef Graph { get; internal set; } = new();
    public SortedDictionary<string, TFSignature> Signatures { get; } = new(StringComparer.Ordinal);
}

/// <summary>
/// What <c>saved_model.pb</c> holds: graphs, and which of their values are the inputs and outputs. The weights are in files beside it, <c>variables/variables.index</c> and <c>variables/variables.data-00000-of-00001</c> (<see cref="TFCheckpoint"/>).
/// <para>SavedModel { saved_model_schema_version = 1, meta_graphs = 2 }, MetaGraphDef { meta_info_def = 1 { tags = 4 }, graph_def = 2, signature_def = 5 }, SignatureDef { inputs = 1, outputs = 2 }, TensorInfo { name = 1, dtype = 2, tensor_shape = 3 }.</para>
/// </summary>
public sealed class TFSavedModel
{
    public const string FileName = "saved_model.pb", VariablesFront = "variables/variables";

    public List<TFMetaGraph> Graphs { get; } = new();

    /// <summary>Whether the start of a file is a SavedModel's: a version, and then a graph that begins with what it was made of.</summary>
    internal static bool StartsLike(ReadOnlySpan<byte> start)
    {
        try
        {
            var reader = new ProtobufReader(start); if (reader.ReadTag() != (1, 0) || reader.ReadVarint() != 1 || reader.ReadTag() != (2, 2)) return false; reader.ReadVarint();
            if (reader.ReadTag() != (1, 2)) return false; reader.ReadVarint(); var (field, wire) = reader.ReadTag(); return field is >= 2 and <= 8 && wire is 0 or 2;       // a Core ML file has an input's name there, in field 1
        }
        catch (InvalidOperationException) { return false; }
    }

    /// <summary>Reads <c>saved_model.pb</c>. Constants keep pointing into <paramref name="data"/>.</summary>
    public static TFSavedModel Parse(byte[] data)
    {
        var model = new TFSavedModel(); var reader = new ProtobufReader(data);
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag(); if (field != 2 || wire != 2) { reader.SkipField(wire); continue; }
            var meta = new TFMetaGraph(); var part = reader.ReadSubMessage();
            while (part.HasMore)
            {
                var (f, w) = part.ReadTag(); if (w != 2) { part.SkipField(w); continue; }
                if (f == 1) { var info = part.ReadSubMessage(); while (info.HasMore) { var (i, iw) = info.ReadTag(); if (i == 4 && iw == 2) meta.Tags.Add(info.ReadString()); else info.SkipField(iw); } }
                else if (f == 2) { var graph = part.ReadSubMessage(); meta.Graph = TFGraphDefParser.ParseGraph(ref graph, data); }
                else if (f == 5)
                {
                    string name = ""; var signature = new TFSignature(); var entry = part.ReadSubMessage();
                    while (entry.HasMore) { var (e, ew) = entry.ReadTag(); if (e == 1 && ew == 2) name = entry.ReadString(); else if (e == 2 && ew == 2) { var s = entry.ReadSubMessage(); ParseSignature(ref s, signature); } else entry.SkipField(ew); }
                    meta.Signatures[name] = signature;
                }
                else part.SkipField(w);
            }
            model.Graphs.Add(meta);
        }
        if (model.Graphs.Count == 0) throw new InvalidDataException("TensorFlow: the SavedModel holds no graph"); return model;
    }

    private static void ParseSignature(ref ProtobufReader reader, TFSignature signature)
    {
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag(); if (field is not (1 or 2) || wire != 2) { reader.SkipField(wire); continue; }
            string key = "", value = ""; int type = 0; int[]? shape = null; var entry = reader.ReadSubMessage();
            while (entry.HasMore)
            {
                var (e, ew) = entry.ReadTag(); if (e == 1 && ew == 2) { key = entry.ReadString(); continue; } if (e != 2 || ew != 2) { entry.SkipField(ew); continue; } var info = entry.ReadSubMessage();
                while (info.HasMore)
                {
                    var (i, iw) = info.ReadTag();
                    if (i == 1 && iw == 2) value = info.ReadString(); else if (i == 2 && iw == 0) type = info.ReadInt32(); else if (i == 3 && iw == 2) { var s = info.ReadSubMessage(); shape = TFGraphDefParser.ParseShape(ref s); } else info.SkipField(iw);
                }
            }
            (field == 1 ? signature.Inputs : signature.Outputs)[key] = new(value, type, shape);
        }
    }

    // ── One signature as a graph of its own ──

    internal (TFMetaGraph Graph, TFSignature Signature) Choose(TFSavedModelOptions options)
    {
        string All(IEnumerable<string> names) => string.Join(", ", names.Select(n => $"'{n}'"));
        var graphs = options.Tags is { } tags ? Graphs.Where(g => g.Tags.ToHashSet().SetEquals(tags)).ToArray() : Graphs.Count == 1 ? Graphs.ToArray() : Graphs.Where(g => g.Tags is ["serve"]).ToArray();
        if (graphs.Length != 1) throw new ArgumentException($"TensorFlow: the SavedModel has the graphs {string.Join("; ", Graphs.Select(g => All(g.Tags)))}. Name the tags of one of them (TFSavedModelOptions.Tags)");
        var graph = graphs[0]; var useful = graph.Signatures.Where(s => s.Value.Outputs.Count > 0 && s.Key != "__saved_model_init_op").Select(s => s.Key).ToArray();
        string? name = options.Signature ?? (useful.Contains("serving_default") ? "serving_default" : useful.Length == 1 ? useful[0] : null);
        if (name == null || !graph.Signatures.TryGetValue(name, out var signature)) throw new ArgumentException(name != null ? $"TensorFlow: the SavedModel has no signature '{name}', it has {All(useful)}"
            : useful.Length == 0 ? "TensorFlow: the SavedModel has no signature, so it does not say what its inputs and outputs are. Save it with signatures=..." : $"TensorFlow: the SavedModel has the signatures {All(useful)}. Name one (TFSavedModelOptions.Signature)");
        return (graph, signature);
    }

    /// <summary>The graph with an input and an output for each of the signature's, under the signature's names, and with constants in the place of its variables, whose values are still in the files.</summary>
    internal static async Task<(TFGraphDef Graph, TFGraphDefOptions Options)> Prepare(TFMetaGraph of, TFSignature signature, TFSavedModelOptions options, Func<Task<TFCheckpoint>> variables)
    {
        var nodes = of.Graph.Nodes; var taken = nodes.Select(n => n.Name).ToHashSet(StringComparer.Ordinal); var moved = new Dictionary<string, string>(StringComparer.Ordinal); var given = new Dictionary<(string, int), string>();
        string Own(string key)          // a node of the graph makes room for the name
        {
            string name = key.Replace(':', '_').TrimStart('^'); if (name.Length == 0) throw new InvalidDataException("TensorFlow: an input or output of the signature has no name");
            if (taken.Contains(name) && !moved.ContainsKey(name)) { string other = name + "/graph"; while (!taken.Add(other)) other += "_"; moved[name] = other; } return name;
        }
        string Renamed(string text) { var (node, output, control) = Point(text, false); return !control && given.TryGetValue((node, output), out var input) ? input : (control ? "^" : "") + moved.GetValueOrDefault(node, node) + (output > 0 ? ":" + output : ""); }

        var graph = new TFGraphDef { Functions = of.Graph.Functions }; var shapes = new Dictionary<string, int[]>(StringComparer.Ordinal); var results = new List<string>(); var ends = new List<TFNodeDef>();
        foreach (var (key, value) in signature.Inputs)
        {
            string name = Own(key); if (value.Value.Length == 0) throw new NotSupportedException($"TensorFlow: the input '{key}' is no single tensor (it is sparse or ragged)"); var (node, output, _) = Point(value.Value, false); if (!given.TryAdd((node, output), name)) throw new NotSupportedException($"TensorFlow: the inputs '{given[(node, output)]}' and '{key}' of the signature are the same value");
            graph.Nodes.Add(new TFNodeDef { Name = name, Op = "Placeholder", Attributes = { ["dtype"] = new TFAttrValue { DataType = value.DataType }, ["shape"] = new TFAttrValue { Shape = value.Shape } } });
            if (options.InputShapes?.TryGetValue(key, out var shape) == true) shapes[name] = shape;
        }
        foreach (string key in options.InputShapes?.Keys.Where(k => !signature.Inputs.ContainsKey(k)) ?? Array.Empty<string>()) throw new ArgumentException($"TensorFlow: the signature has no input '{key}', it has {string.Join(", ", signature.Inputs.Keys.Select(k => $"'{k}'"))}");
        foreach (var (key, value) in signature.Outputs)
        {
            string name = key; while (signature.Inputs.ContainsKey(name) || name != key && signature.Outputs.ContainsKey(name)) name += "_out"; name = Own(name);
            if (value.Value.Length == 0) throw new NotSupportedException($"TensorFlow: the output '{key}' is no single tensor (it is sparse or ragged)"); results.Add(name); ends.Add(new TFNodeDef { Name = name, Op = "Identity", Inputs = { value.Value }, Attributes = { ["T"] = new TFAttrValue { DataType = value.DataType } } });
        }
        foreach (var node in nodes) graph.Nodes.Add(new TFNodeDef { Name = moved.GetValueOrDefault(node.Name, node.Name), Op = node.Op, Inputs = node.Inputs.ConvertAll(Renamed), Attributes = node.Attributes });
        foreach (var end in ends) { end.Inputs[0] = Renamed(end.Inputs[0]); graph.Nodes.Add(end); }

        // what the outputs need, and what runs with it
        var byName = new Dictionary<string, TFNodeDef>(StringComparer.Ordinal); foreach (var node in graph.Nodes) if (!byName.TryAdd(node.Name, node)) throw new InvalidDataException($"TensorFlow: two nodes with the name '{node.Name}'");
        HashSet<string> Behind(bool order)
        {
            var found = new HashSet<string>(results, StringComparer.Ordinal); var open = new Stack<string>(results);
            while (open.TryPop(out var name)) if (byName.TryGetValue(name, out var node)) foreach (string input in node.Inputs) { var (n, _, control) = Point(input, false); if ((order || !control) && found.Add(n)) open.Push(n); }
            return found;
        }
        var needed = Behind(false); var used = graph.Nodes.Where(n => IsVariable(n) && needed.Contains(n.Name)).ToArray(); if (used.Length == 0) return (graph, new TFGraphDefOptions { Inputs = shapes, Outputs = results.ToArray() });
        var checkpoint = await variables().ConfigureAwait(false); var restored = new Walk(graph.Functions); restored.Of(graph.Nodes, null, 0); var runs = Behind(true); var running = new Walk(graph.Functions); running.Of(graph.Nodes.Where(n => runs.Contains(n.Name)).ToList(), null, 0, byName);
        graph.Changed = running.Changed;
        foreach (var node in used)
        {
            // the file says which value of the checkpoint is a variable's only by the nodes that would load it; a graph of version 1 names both alike
            string own = node.GetAttrString("shared_name") is { Length: > 0 } shared ? shared : node.Name; if (!restored.Keys.TryGetValue(node.Name, out var key)) key = own;
            if (!checkpoint.Entries.ContainsKey(key)) throw new InvalidDataException($"TensorFlow: the checkpoint has no value '{key}' for the variable '{node.Name}'"); var entry = checkpoint.Part(key, restored.Parts.GetValueOrDefault(node.Name, ""));
            int type = node.GetAttrType("dtype", entry.DataType); if (type != entry.DataType) throw new InvalidDataException($"TensorFlow: the variable '{node.Name}' is {TFTensor.TypeName(type)}, and its value in the checkpoint is {TFTensor.TypeName(entry.DataType)}");
            if (node.GetAttrShape("shape") is { } said && (said.Length != entry.Shape.Length || said.Zip(entry.Shape).Any(d => d.First >= 0 && d.First != d.Second))) throw new InvalidDataException($"TensorFlow: the variable '{node.Name}' has the shape ({string.Join(",", said)}), and its value in the checkpoint ({string.Join(",", entry.Shape)})");
            node.Op = "Const"; node.Inputs = new(); node.Attributes = new() { ["dtype"] = new TFAttrValue { DataType = type }, ["value"] = new TFAttrValue { Tensor = new TFTensor { DataType = type, Shape = entry.Shape, Stored = entry } } };
        }
        return (graph, new TFGraphDefOptions { Inputs = shapes, Outputs = results.ToArray() });
    }

    private static bool IsVariable(TFNodeDef node) => node.Op is "VarHandleOp" or "VariableV2" or "Variable";

    /// <summary>Which node and which of its outputs <c>node:2</c> is, in a function <c>node:name of the output:2</c>; <c>^node</c> only sets an order.</summary>
    private static (string Node, int Output, bool Control) Point(string text, bool function)
    {
        if (text.StartsWith('^')) return (text[1..], 0, true); int a = text.IndexOf(':'); if (a < 0) return (text, 0, false); string number = text[(text.LastIndexOf(':') + 1)..];
        return (text[..a], int.TryParse(number, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int output) ? output : function ? 0 : throw new InvalidDataException($"TensorFlow: the value '{text}'"), false);
    }

    /// <summary>Follows nodes through the functions they call, to what is written to the variables of the graph.</summary>
    private sealed class Walk(Dictionary<string, TFFunctionDef> functions)
    {
        /// <summary>For a variable, the key of the checkpoint's value that is assigned to it.</summary>
        public readonly Dictionary<string, string> Keys = new(StringComparer.Ordinal);

        /// <summary>Which part of that value it is, for a variable that is one.</summary>
        public readonly Dictionary<string, string> Parts = new(StringComparer.Ordinal);

        /// <summary>The variables that something else is written to.</summary>
        public readonly HashSet<string> Changed = new(StringComparer.Ordinal);
        private readonly Dictionary<string, bool> _writes = new(StringComparer.Ordinal); private long _steps;

        private static bool Writes(TFNodeDef node) => node.Op is "Assign" or "AssignAdd" or "AssignSub" || node.Op.StartsWith("Assign", StringComparison.Ordinal) && node.Op.EndsWith("VariableOp", StringComparison.Ordinal)
            || node.Op.StartsWith("ResourceScatter", StringComparison.Ordinal) || node.Op.StartsWith("ResourceApply", StringComparison.Ordinal) || node.Op.StartsWith("ResourceSparseApply", StringComparison.Ordinal)
            || node.Op.StartsWith("Apply", StringComparison.Ordinal) || node.Op.StartsWith("Scatter", StringComparison.Ordinal) && node.Op != "ScatterNd" || node.Op is "ResourceStridedSliceAssign" or "StridedSliceAssign";

        private static IEnumerable<string> Called(TFNodeDef node) => node.Attributes.Values.Where(a => a.Function != null).Select(a => a.Function!);

        /// <summary>Whether a function writes to a variable, itself or in one it calls.</summary>
        private bool Writes(string name)
        {
            if (_writes.TryGetValue(name, out bool known)) return known; _writes[name] = false; if (!functions.TryGetValue(name, out var function)) return false;
            return _writes[name] = function.Nodes.Any(n => Writes(n) || Called(n).Any(Writes));
        }

        /// <param name="arguments">In a function, the variable that an argument is, null for another value.</param>
        public void Of(List<TFNodeDef> nodes, Dictionary<string, string?>? arguments, int depth, Dictionary<string, TFNodeDef>? all = null)
        {
            if (depth > 64 || (_steps += nodes.Count) > 50_000_000) throw new InvalidDataException("TensorFlow: the functions of the file call each other without end");
            if (all == null) { all = new(StringComparer.Ordinal); foreach (var node in nodes) all.TryAdd(node.Name, node); } bool inside = arguments != null;
            TFNodeDef? Source(string text, out int output)          // behind nodes that hand on what they get
            {
                for (int i = 0; ; i++) { (string name, output, bool control) = Point(text, inside); if (control || !all.TryGetValue(name, out var node)) return null; if (node.Op is not ("Identity" or "RefIdentity" or "Enter" or "RefEnter") || node.Inputs.Count == 0 || i > 100) return node; text = node.Inputs[0]; }
            }
            string? Variable(string text)
            {
                for (int i = 0; i < 100; i++) { string name = Point(text, inside).Node; if (arguments != null && arguments.TryGetValue(name, out var outer)) return outer; if (!all.TryGetValue(name, out var node)) return null; if (IsVariable(node)) return name; if (node.Op is not ("Identity" or "RefIdentity" or "Enter" or "RefEnter") || node.Inputs.Count == 0) return null; text = node.Inputs[0]; }
                return null;
            }
            foreach (var node in nodes)
            {
                if (Writes(node) && node.Inputs.Count > 0 && Variable(node.Inputs[0]) is { } variable)
                {
                    if (node.Op is "Assign" or "AssignVariableOp" && node.Inputs.Count > 1 && Source(node.Inputs[1], out int k) is { Op: "RestoreV2" or "Restore", Inputs.Count: > 1 } restore)
                    {
                        string? Text(int input, bool last) => input < restore.Inputs.Count && Source(restore.Inputs[input], out _) is { Op: "Const" } list && list.Attributes.TryGetValue("value", out var value) && value.Tensor is { Texts: { Length: > 0 } texts } && (last || k < texts.Length) ? texts[Math.Min(k, texts.Length - 1)] : null;          // last: a list may leave out the end of itself when it repeats the text before
                        if (Text(1, false) is { } key && Keys.TryAdd(variable, key) && Text(2, true) is { Length: > 0 } part) Parts[variable] = part;
                    }
                    else Changed.Add(variable);
                }
                foreach (string name in Called(node).Where(Writes).Distinct().ToArray())
                {
                    var function = functions[name]; var inputs = node.Inputs.Where(i => !i.StartsWith('^')).Skip(node.Op is "If" or "StatelessIf" or "Case" or "StatelessCase" ? 1 : 0).ToArray(); var given = new Dictionary<string, string?>(StringComparer.Ordinal);
                    for (int i = 0; i < function.Inputs.Count; i++) given[function.Inputs[i].Name] = i < inputs.Length ? Variable(inputs[i]) : null; Of(function.Nodes, given, depth + 1);
                }
            }
        }
    }

    // ── The graph of this library ──

    /// <summary>
    /// Converts the graph. What it needs to see of the weights (the filters of convolutions, which are turned) is loaded; the names in the last result are the other weights, which can go from the file to the device.
    /// The first pass finds out which they are.
    /// </summary>
    internal static async Task<(ModelGraph Graph, Dictionary<string, float[]> Constants, Dictionary<string, TFTensor> Later)> Convert(TFGraphDef graph, TFGraphDefOptions options, Func<TFTensor, Task> load)
    {
        var variables = graph.Nodes.Select(n => n.Attributes.TryGetValue("value", out var v) ? v.Tensor : null).Where(t => t?.Stored != null).Select(t => t!).OrderBy(t => t.Stored!.Shard).ThenBy(t => t.Stored!.Offset).ToArray();
        foreach (var small in variables.Where(t => t.Stored!.Size <= 1024 && TFTensor.BytesOf(t.DataType) > 0)) await load(small).ConfigureAwait(false);
        while (true)
        {
            ExceptionDispatchInfo? wrong = null; (ModelGraph, Dictionary<string, float[]>, Dictionary<string, TFTensor>) made = default;
            try { made = TFOperators.BuildWithLater(graph, options); } catch (Exception ex) when (ex is not OutOfMemoryException) { wrong = ExceptionDispatchInfo.Capture(ex); }
            var asked = variables.Where(t => t.Asked && !t.Loaded).ToArray(); if (asked.Length == 0) { wrong?.Throw(); return made; }
            foreach (var tensor in asked) await load(tensor).ConfigureAwait(false);        // with zeros in their place, an error can be theirs: it counts only once they are there
        }
    }
}

/// <summary>The files of a SavedModel, each opened when it is needed.</summary>
internal sealed class TFSavedModelFiles(Func<string, CancellationToken, Task<Stream>> open, CancellationToken ct) : IAsyncDisposable
{
    private readonly Dictionary<int, Stream> _data = new(); private TFCheckpoint? _checkpoint;

    public async Task<byte[]> ReadWhole(string path)
    {
        await using var stream = await open(path, ct).ConfigureAwait(false); if (!stream.CanSeek) { using var all = new MemoryStream(); await stream.CopyToAsync(all, ct).ConfigureAwait(false); return all.ToArray(); }
        if (stream.Length > InferenceSession.MaxByteArrayLoadFromStream) throw new NotSupportedException($"TensorFlow: '{path}' has {stream.Length:N0} bytes. A graph of that size has its weights in it, and is not supported"); return await TFLite.SparseFile.ReadExactlyAsync(stream, 0, (int)stream.Length, ct).ConfigureAwait(false);
    }

    public async Task<TFCheckpoint> Checkpoint() => _checkpoint ??= TFCheckpoint.Parse(await ReadWhole(TFSavedModel.VariablesFront + ".index").ConfigureAwait(false));

    /// <summary>The data file with a value.</summary>
    public async Task<Stream> Data(TFCheckpointEntry entry)
    {
        if (!_data.TryGetValue(entry.Shard, out var stream))
        {
            string path = _checkpoint!.DataFile(TFSavedModel.VariablesFront, entry.Shard); stream = await open(path, ct).ConfigureAwait(false);
            if (!stream.CanSeek) { var all = new MemoryStream(); await using (stream) await stream.CopyToAsync(all, ct).ConfigureAwait(false); stream = all; } _data[entry.Shard] = stream;
        }
        if (entry.Size > int.MaxValue || entry.Offset > stream.Length - entry.Size) throw new InvalidDataException($"TensorFlow checkpoint: data file {entry.Shard} has {stream.Length:N0} bytes, and a value of {entry.Size:N0} should be at {entry.Offset:N0}"); return stream;
    }

    public async Task Load(TFTensor tensor)
    {
        tensor.Content = tensor.Stored!.Partitioned ? await tensor.Stored.Together(Read).ConfigureAwait(false) : await Read(tensor.Stored).ConfigureAwait(false); tensor.Loaded = true;
    }

    private async Task<byte[]> Read(TFCheckpointEntry entry)
    {
        var bytes = await TFLite.SparseFile.ReadExactlyAsync(await Data(entry).ConfigureAwait(false), entry.Offset, (int)entry.Size, ct).ConfigureAwait(false);
        if (TFCheckpoint.Crc(bytes) != entry.Crc) throw new InvalidDataException($"TensorFlow checkpoint: the value of ({string.Join(",", entry.Shape)}) at {entry.Offset:N0} in data file {entry.Shard} is damaged"); return bytes;
    }

    public async ValueTask DisposeAsync() { foreach (var stream in _data.Values) await stream.DisposeAsync().ConfigureAwait(false); _data.Clear(); }
}
