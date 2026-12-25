using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// Operators of ONNX Runtime (com.microsoft) that are nothing but several ONNX operators in one: they become those again before the graph is optimized, so the fusions of this library find what they look
/// for. Runs before a graph is compiled; a graph it has been through is left as it is.
/// </summary>
public static class ContribLowering
{
    /// <summary>The operators that exist only until <see cref="Lower"/> has run.</summary>
    public static readonly string[] OpTypes = { "SkipLayerNormalization", "SkipSimplifiedLayerNormalization", "BiasGelu", "FastGelu", "FusedConv", "FusedGemm", "DynamicQuantizeMatMul", "NhwcMaxPool",
        "GatedAdd", "ScaledSiLU", "ExpandDims", "SampleOp", "LinearAttentionGate", "QuantizeDequantizeLinear", "QAttention", "QGemm", "QEmbedLayerNormalization", "MatMulInteger16", "DynamicQuantizeLSTM",
        "GroupNorm", "SkipGroupNorm", "BiasSplitGelu", "BiasAdd", "BiasSoftmax", "NhwcConv", "Rfft", "Irfft", "GatedRelativePositionBias",
        "FusedMatMulActivation", "GemmFastGelu", "NhwcFusedConv", "MulInteger", "ReduceSumInteger", "TorchEmbedding", "IsAllFinite", "MatMulNBitsMlp", "MatMulNBitsQkv", "RouterGateUpProj",
        "BiasDropout", "BitmaskDropout", "BitmaskBiasDropout" };

    /// <summary>Set on a GatherBlockQuantized whose table is read in another shape than its own: the first dimension is the rows, all others together are a row.</summary>
    internal const string RowsFirst = "_rows_first";

    /// <summary>Set on an Attention whose first input holds queries, keys and values already multiplied with the weights.</summary>
    internal const string Projected = "_projected";

    /// <summary>
    /// A model whose first and last layer share their weights gives one of them the table through a Reshape. The operators take its bytes in any shape, so they read the initializer itself, and it can stay
    /// packed (<see cref="PackedWeights"/>).
    /// </summary>
    private static void ReadTablesDirectly(ModelGraph graph)
    {
        if (!graph.Nodes.Any(n => n.OpType is "MatMulNBits" or "GatherBlockQuantized")) return;
        var reshaped = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var n in graph.Nodes) if (n.OpType is "Reshape" or "Identity" or "Unsqueeze" or "Squeeze" or "Flatten" && n.Outputs.Count == 1 && graph.Initializers.ContainsKey(n.Inputs[0])) reshaped[n.Outputs[0]] = n.Inputs[0];
        if (reshaped.Count == 0) return;
        foreach (var n in graph.Nodes)
            if (n.OpType is "MatMulNBits" or "GatherBlockQuantized")
                for (int i = n.OpType == "MatMulNBits" ? 1 : 0; i < Math.Min(4, n.Inputs.Count); i++) if (!(n.OpType == "GatherBlockQuantized" && i == 1) && reshaped.TryGetValue(n.Inputs[i], out var table))
                    {
                        n.Inputs[i] = table;
                        if (n.OpType == "GatherBlockQuantized") (n.Attributes ??= new())[RowsFirst] = MLJson.ToElement(1L);
                    }
        var read = graph.Nodes.SelectMany(n => n.Inputs).Concat(graph.Outputs.Select(o => o.Name)).ToHashSet(StringComparer.Ordinal);
        graph.Nodes.RemoveAll(n => n.Outputs.Count == 1 && reshaped.ContainsKey(n.Outputs[0]) && !read.Contains(n.Outputs[0]));
    }

    private static readonly (string, JsonElement) ToChannels = ("perm", MLJson.ToElement(new long[] { 0, 3, 1, 2 })), FromChannels = ("perm", MLJson.ToElement(new long[] { 0, 2, 3, 1 }));

    /// <summary>Rewrites those nodes of <paramref name="graph"/> in place.</summary>
    public static void Lower(ModelGraph graph)
    {
        ReadTablesDirectly(graph);
        if (!graph.Nodes.Any(n => Array.IndexOf(OpTypes, n.OpType) >= 0)) return;
        var nodes = new List<GraphNode>(graph.Nodes.Count);
        foreach (var n in graph.Nodes)
        {
            if (Array.IndexOf(OpTypes, n.OpType) < 0) { nodes.Add(n); continue; }
            string In(int i) => i < n.Inputs.Count ? n.Inputs[i] : "";
            string Out(int i) => i < n.Outputs.Count ? n.Outputs[i] : "";
            string y = Out(0), prefix = n.Outputs.First(o => !string.IsNullOrEmpty(o));
            string Name(string part) => $"{prefix}__{part}";
            void Add(string op, string[] inputs, string output, params (string Name, JsonElement Value)[] attributes)
            {
                var given = inputs.ToList(); while (given.Count > 0 && given[^1] == "") given.RemoveAt(given.Count - 1);
                nodes.Add(new GraphNode { OpType = op, Inputs = given, Outputs = new List<string> { output }, Attributes = attributes.Length == 0 ? null : attributes.ToDictionary(a => a.Name, a => a.Value) });
            }
            JsonElement Number(string attribute, float otherwise) => n.Attributes?.TryGetValue(attribute, out var v) == true ? v : MLJson.ToElement(otherwise);
            long Whole(string attribute, long otherwise) => n.Attributes?.TryGetValue(attribute, out var v) == true ? v.GetInt64() : otherwise;
            (string, JsonElement)[] Without(params string[] left) => (n.Attributes ?? new()).Where(a => !left.Contains(a.Key)).Select(a => (a.Key, a.Value)).ToArray();
            // the activation at the end of a fused operator; its values are in the order in which ONNX lists its attributes
            void Activation(string from, float?[] values)
            {
                string kind = n.Attributes?.TryGetValue("activation", out var a) == true ? a.GetString() ?? "" : "";
                (string, JsonElement)[] Values(params string[] names) => names.Select((name, i) => (name, i < values.Length ? values[i] : null)).Where(v => v.Item2 != null).Select(v => (v.name, MLJson.ToElement(v.Item2!.Value))).ToArray();
                switch (kind)
                {
                    case "": Add("Identity", new[] { from }, y); break;
                    case "Relu" or "Sigmoid" or "Tanh" or "Softplus" or "Softsign": Add(kind, new[] { from }, y); break;
                    case "LeakyRelu" or "Elu" or "ThresholdedRelu": Add(kind, new[] { from }, y, Values("alpha")); break;
                    case "HardSigmoid": Add(kind, new[] { from }, y, Values("alpha", "beta")); break;
                    case "Clip": Add(kind, new[] { from }, y, Values("min", "max")); break;
                    default: throw new NotSupportedException($"{n.OpType} ({y}): the activation {kind} is not known");
                }
            }

            switch (n.OpType)
            {
                case "SkipLayerNormalization" or "SkipSimplifiedLayerNormalization":        // input, skip, gamma, [beta], [bias]; out, mean, inverse deviation, sum
                {
                    bool plain = n.OpType == "SkipLayerNormalization"; string bias = In(plain ? 4 : 3), sum = Out(3) != "" ? Out(3) : Name("sum");
                    if (Out(1) != "" || Out(2) != "") throw new NotSupportedException($"{n.OpType} ({prefix}): the mean and the deviation are outputs for training");
                    Add("Add", new[] { In(0), In(1) }, bias == "" ? sum : Name("skipped"));
                    if (bias != "") Add("Add", new[] { Name("skipped"), bias }, sum);
                    var how = new[] { ("axis", MLJson.ToElement(-1L)), ("epsilon", Number("epsilon", 1e-12f)) };
                    if (y == "") break;
                    if (plain) Add("LayerNormalization", new[] { sum, In(2), In(3) }, y, how);
                    else Add("RMSNormalization", new[] { sum, In(2) }, y, how);
                    break;
                }
                case "BiasGelu" or "FastGelu":
                {
                    if (In(1) != "") Add("Add", new[] { In(0), In(1) }, Name("biased"));
                    var from = In(1) != "" ? Name("biased") : In(0);
                    if (n.OpType == "FastGelu") Add("Gelu", new[] { from }, y, ("approximate", MLJson.ToElement("tanh"))); else Add("Gelu", new[] { from }, y);
                    break;
                }
                case "FusedConv":       // x, w, [b], [what is added before the activation]
                {
                    if (In(3) == "") Add("Conv", new[] { In(0), In(1), In(2) }, Name("conv"), Without("activation", "activation_params"));
                    else { Add("Conv", new[] { In(0), In(1), In(2) }, Name("alone"), Without("activation", "activation_params")); Add("Add", new[] { Name("alone"), In(3) }, Name("conv")); }
                    Activation(Name("conv"), n.Attributes?.TryGetValue("activation_params", out var p) == true ? p.EnumerateArray().Select(v => (float?)v.GetDouble()).ToArray() : Array.Empty<float?>());
                    break;
                }
                case "FusedGemm" or "FusedMatMulActivation":
                    float? Of(string name) => n.Attributes?.TryGetValue(name, out var v) == true ? (float)v.GetDouble() : null;
                    Add(n.OpType == "FusedGemm" ? "Gemm" : "FusedMatMul", new[] { In(0), In(1), In(2) }, Name("gemm"), Without("activation", "activation_alpha", "activation_beta", "activation_gamma", "activation_axis"));
                    Activation(Name("gemm"), new[] { Of("activation_alpha"), Of("activation_beta"), Of("activation_gamma") });
                    break;
                case "DynamicQuantizeMatMul":       // a, b, b scale, [b zero point], [bias]
                    nodes.Add(new GraphNode { OpType = "DynamicQuantizeLinear", Inputs = new List<string> { In(0) }, Outputs = new List<string> { Name("a"), Name("scale"), Name("zero") } });
                    if (graph.InitializerDataTypes != null) { graph.InitializerDataTypes[Name("a")] = Onnx.OnnxDataType.UINT8; graph.InitializerDataTypes[Name("zero")] = Onnx.OnnxDataType.UINT8; }
                    Add("MatMulIntegerToFloat", new[] { Name("a"), In(1), Name("scale"), In(2), Name("zero"), In(3), In(4) }, y);
                    break;
                case "GatedAdd":        // x, y, gate, [weight that makes the gate of an activation]
                    if (In(3) != "") { Add("MatMul", new[] { In(2), In(3) }, Name("score")); Add("Sigmoid", new[] { Name("score") }, Name("gate")); }
                    Add("Mul", new[] { In(1), In(3) != "" ? Name("gate") : In(2) }, Name("gated")); Add("Add", new[] { In(0), Name("gated") }, y);
                    break;
                case "ScaledSiLU":
                    if (In(1) != "") Add("Mul", new[] { In(0), In(1) }, Name("scaled")); else Add("Affine", new[] { In(0) }, Name("scaled"), ("alpha", Number("alpha", 1f)));
                    Add("SiLU", new[] { Name("scaled") }, y);
                    break;
                case "ExpandDims": Add("Unsqueeze", new[] { In(0), In(1) }, y); break;
                case "SampleOp": Add("Identity", new[] { In(0) }, y); break;
                case "LinearAttentionGate":     // a, bias, scale, [b]; decay, [beta]
                    if (y != "") { Add("Add", new[] { In(0), In(1) }, Name("biased")); Add("Softplus", new[] { Name("biased") }, Name("soft")); Add("Mul", new[] { Name("soft"), In(2) }, y); }
                    if (Out(1) != "") Add("Sigmoid", new[] { In(3) }, Out(1));
                    break;
                case "QuantizeDequantizeLinear":
                    Add("QuantizeLinear", new[] { In(0), In(1), In(2) }, Name("codes")); if (graph.InitializerDataTypes?.TryGetValue(In(2), out int type) == true) graph.InitializerDataTypes[Name("codes")] = type;
                    Add("DequantizeLinear", new[] { Name("codes"), In(1), In(2) }, y);
                    break;
                case "QAttention":      // x, weights, bias, x scale, weight scale, [mask], [x zero], [weight zero], [past]
                    Add("MatMulIntegerToFloat", new[] { In(0), In(1), In(3), In(4), In(6), In(7), In(2) }, Name("projected"));
                    nodes.Add(new GraphNode { OpType = "com.microsoft.Attention", Inputs = new List<string> { Name("projected"), "", "", In(5), In(8) }, Outputs = n.Outputs, Attributes = Without().Append((Projected, MLJson.ToElement(1L))).ToDictionary(a => a.Item1, a => a.Item2) });
                    break;
                case "QGemm":       // a, scale, zero, b, scale, zero, [c], [y scale], [y zero]; c counts in units of a scale x b scale x alpha
                {
                    string a = In(0), b = In(3);
                    string Turned(string from, string part)
                    {
                        Add("Transpose", new[] { from }, Name(part), ("perm", MLJson.ToElement(new long[] { 1, 0 }))); if (graph.InitializerDataTypes?.TryGetValue(from, out int t) == true) graph.InitializerDataTypes[Name(part)] = t; return Name(part);
                    }
                    if (n.Attributes?.TryGetValue("transA", out var ta) == true && ta.GetInt64() != 0) a = Turned(a, "a");
                    if (n.Attributes?.TryGetValue("transB", out var tb) == true && tb.GetInt64() != 0) b = Turned(b, "b");
                    Add("MatMulIntegerToFloat", new[] { a, b, In(1), In(4), In(2), In(5) }, Name("product")); string sum = Name("product");
                    if (In(6) != "")
                    {
                        Add("Cast", new[] { In(6) }, Name("c"), ("to", MLJson.ToElement(1L))); Add("Mul", new[] { Name("c"), In(1) }, Name("c1")); Add("Mul", new[] { Name("c1"), In(4) }, Name("c2")); Add("Add", new[] { sum, Name("c2") }, Name("sum")); sum = Name("sum");
                    }
                    Add("Affine", new[] { sum }, In(7) == "" ? y : Name("scaled"), ("alpha", Number("alpha", 1f)));
                    if (In(7) != "") Add("QuantizeLinear", new[] { Name("scaled"), In(7), In(8) }, y);
                    break;
                }
                case "QEmbedLayerNormalization":        // ids, segments, 5 tables, [mask], 5 scales, 5 zero points
                {
                    string Plain(int i) { if (In(2 + i) == "") return ""; Add("DequantizeLinear", new[] { In(2 + i), In(8 + i), In(13 + i) }, Name($"table{i}")); return Name($"table{i}"); }
                    var tables = Enumerable.Range(0, 5).Select(Plain).ToArray();
                    nodes.Add(new GraphNode { OpType = "EmbedLayerNormalization", Inputs = new List<string> { In(0), In(1), tables[0], tables[1], tables[2], tables[3], tables[4], In(7) }, Outputs = n.Outputs, Attributes = n.Attributes });
                    break;
                }
                case "MatMulInteger16": Add("MatMul", new[] { In(0), In(1) }, y); break;
                case "DynamicQuantizeLSTM":     // x, w, r, b, lengths, h, c, p, w scale, w zero, r scale, r zero. The weights as they are meant; x and h are not rounded to 8 bits, which ONNX Runtime does for its speed.
                {
                    string Plain(int weights, int scale, string part)
                    {
                        // one scale a direction, or one for each of the 4 x hidden columns
                        if (!graph.Initializers.TryGetValue(In(scale), out var shape)) throw new NotSupportedException($"{n.OpType} ({prefix}): the scales of the weights are not constants of the model");
                        var axes = ("axes", MLJson.ToElement(shape.Length == 2 ? new long[] { 1 } : new long[] { 1, 2 }));
                        Add("Cast", new[] { In(weights) }, Name(part + "codes"), ("to", MLJson.ToElement(1L))); string codes = Name(part + "codes");
                        if (In(scale + 1) != "") { Add("Cast", new[] { In(scale + 1) }, Name(part + "zero"), ("to", MLJson.ToElement(1L))); Add("Unsqueeze", new[] { Name(part + "zero") }, Name(part + "zeros"), axes); Add("Sub", new[] { codes, Name(part + "zeros") }, Name(part + "off")); codes = Name(part + "off"); }
                        Add("Unsqueeze", new[] { In(scale) }, Name(part + "scales"), axes); Add("Mul", new[] { codes, Name(part + "scales") }, Name(part + "plain")); Add("Transpose", new[] { Name(part + "plain") }, Name(part), ("perm", MLJson.ToElement(new long[] { 0, 2, 1 })));
                        return Name(part);
                    }
                    string w = Plain(1, 8, "w"), r = Plain(2, 10, "r");
                    nodes.Add(new GraphNode { OpType = "LSTM", Inputs = new List<string> { In(0), w, r, In(3), In(4), In(5), In(6), In(7) }, Outputs = n.Outputs, Attributes = n.Attributes });
                    break;
                }
                case "GroupNorm" or "SkipGroupNorm":        // x, gamma, beta, [skip, [bias]]; y, [the sum]
                {
                    bool last = Whole("channels_last", 1) != 0; string from = In(0);
                    if (n.OpType == "SkipGroupNorm") { from = Out(1) != "" ? Out(1) : Name("sum"); Add("SkipAdd", new[] { In(0), In(3), In(4) }, from, ("channels_last", MLJson.ToElement(last ? 1L : 0L))); }
                    if (y == "") break;
                    if (last) { Add("Transpose", new[] { from }, Name("turned"), ToChannels); from = Name("turned"); }
                    bool silu = Whole("activation", 0) switch { 0 => false, 1 => true, var other => throw new NotSupportedException($"{n.OpType} ({prefix}): activation {other}") }; string normed = last || silu ? Name("normed") : y;
                    Add("GroupNormalization", new[] { from, In(1), In(2) }, normed, ("num_groups", MLJson.ToElement(Whole("groups", 32))), ("epsilon", Number("epsilon", 1e-5f)));
                    if (silu) Add("SiLU", new[] { normed }, last ? Name("active") : y);
                    if (last) Add("Transpose", new[] { silu ? Name("active") : normed }, y, FromChannels);
                    break;
                }
                case "BiasSplitGelu":
                    Add("Add", new[] { In(0), In(1) }, Name("biased"));
                    nodes.Add(new GraphNode { OpType = "Split", Inputs = new List<string> { Name("biased") }, Outputs = new List<string> { Name("left"), Name("right") }, Attributes = new() { ["axis"] = MLJson.ToElement(-1L), ["num_outputs"] = MLJson.ToElement(2L) } });
                    Add("Gelu", new[] { Name("right") }, Name("gate")); Add("Mul", new[] { Name("left"), Name("gate") }, y);
                    break;
                case "BiasAdd": Add("Add", new[] { In(0), In(1) }, Name("biased")); Add("Add", new[] { Name("biased"), In(2) }, y); break;
                case "BiasSoftmax": Add("Add", new[] { In(0), In(1) }, Name("biased")); Add("Softmax", new[] { Name("biased") }, y, ("axis", MLJson.ToElement(Whole("axis", 1))), (Onnx.OnnxOpsets.FromAxisOn, MLJson.ToElement(1L))); break;
                case "NhwcConv":        // the weights have their channels last too
                    Add("Transpose", new[] { In(0) }, Name("turned"), ToChannels); Add("Transpose", new[] { In(1) }, Name("weights"), ToChannels);
                    Add("Conv", new[] { Name("turned"), Name("weights"), In(2) }, Name("conv"), Without()); Add("Transpose", new[] { Name("conv") }, y, FromChannels);
                    break;
                case "Rfft" or "Irfft":     // several dimensions: the last one is the one of which half is left out
                {
                    int dims = (int)Whole("signal_ndim", 1); bool back = n.OpType == "Irfft"; string from = In(0);
                    if (dims < 1 || Whole("normalized", 0) != 0 || Whole("onesided", 1) == 0) throw new NotSupportedException($"{n.OpType} ({prefix}): signal_ndim {dims}, normalized or two sided");
                    void Dft(string to, int axis, bool half) { Add("DFT", new[] { from }, to, ("axis", MLJson.ToElement((long)axis)), ("inverse", MLJson.ToElement(back ? 1L : 0L)), ("onesided", MLJson.ToElement(half ? 1L : 0L))); from = to; }
                    if (back)
                    {
                        for (int d = dims; d > 1; d--) Dft(Name($"over{d}"), -1 - d, false);
                        Dft(Name("signal"), -2, true); Add("Squeeze", new[] { from }, y, ("axes", MLJson.ToElement(new long[] { -1 })));
                    }
                    else
                    {
                        Add("Unsqueeze", new[] { from }, Name("real"), ("axes", MLJson.ToElement(new long[] { -1 }))); from = Name("real");
                        Dft(dims == 1 ? y : Name("over1"), -2, true); for (int d = 2; d <= dims; d++) Dft(d == dims ? y : Name($"over{d}"), -1 - d, false);
                    }
                    break;
                }
                case "GatedRelativePositionBias":       // queries, their bias, positions, weight, bias, eco_a, [token offsets]
                {
                    if (In(6) != "") throw new NotSupportedException($"{n.OpType} ({prefix}): token_offset (texts without their padding)");
                    Add("Add", new[] { In(0), In(1) }, Name("biased")); Add("Reshape", new[] { Name("biased") }, Name("split"), ("shape", MLJson.ToElement(new long[] { 0, 0, Whole("num_heads", 1), -1 })));
                    Add("Transpose", new[] { Name("split") }, Name("heads"), ("perm", MLJson.ToElement(new long[] { 0, 2, 1, 3 }))); Add("MatMul", new[] { Name("heads"), In(3) }, Name("product")); Add("Add", new[] { Name("product"), In(4) }, Name("linear"));
                    Add("Reshape", new[] { Name("linear") }, Name("pairs"), ("shape", MLJson.ToElement(new long[] { 0, 0, 0, 2, -1 }))); Add("ReduceSum", new[] { Name("pairs") }, Name("sums"), ("axes", MLJson.ToElement(new long[] { 4 })), ("keepdims", MLJson.ToElement(0L)));
                    Add("Sigmoid", new[] { Name("sums") }, Name("gates"));
                    nodes.Add(new GraphNode { OpType = "Split", Inputs = new List<string> { Name("gates") }, Outputs = new List<string> { Name("u"), Name("r") }, Attributes = new() { ["axis"] = MLJson.ToElement(3L), ["num_outputs"] = MLJson.ToElement(2L) } });
                    Add("Mul", new[] { Name("r"), In(5) }, Name("eco")); Add("Affine", new[] { Name("eco") }, Name("less"), ("beta", MLJson.ToElement(-1f))); Add("Mul", new[] { Name("u"), Name("less") }, Name("both"));
                    Add("Affine", new[] { Name("both") }, Name("gate"), ("beta", MLJson.ToElement(2f))); Add("Mul", new[] { In(2), Name("gate") }, y);
                    break;
                }
                case "NhwcFusedConv":       // x, w, [b], [what is added before the activation]; these weights lie as ONNX has them
                {
                    Add("Transpose", new[] { In(0) }, Name("turned"), ToChannels); Add("Conv", new[] { Name("turned"), In(1), In(2) }, Name("alone"), Without("activation", "activation_params"));
                    Add("Transpose", new[] { Name("alone") }, In(3) == "" ? Name("conv") : Name("back"), FromChannels); if (In(3) != "") Add("Add", new[] { Name("back"), In(3) }, Name("conv"));
                    Activation(Name("conv"), n.Attributes?.TryGetValue("activation_params", out var given) == true ? given.EnumerateArray().Select(v => (float?)v.GetDouble()).ToArray() : Array.Empty<float?>());
                    break;
                }
                case "GemmFastGelu":
                    Add("MatMul", new[] { In(0), In(1) }, Name("product")); if (In(2) != "") Add("Add", new[] { Name("product"), In(2) }, Name("biased"));
                    Add("Gelu", new[] { In(2) != "" ? Name("biased") : Name("product") }, y, ("approximate", MLJson.ToElement("tanh")));
                    break;
                case "MulInteger":      // a, [its zero point], b, [its zero point]
                {
                    string Off(int i)
                    {
                        Add("Cast", new[] { In(i) }, Name($"whole{i}"), ("to", MLJson.ToElement((long)Onnx.OnnxDataType.INT32))); if (In(i + 1) == "") return Name($"whole{i}");
                        Add("Cast", new[] { In(i + 1) }, Name($"zero{i}"), ("to", MLJson.ToElement((long)Onnx.OnnxDataType.INT32))); Add("Sub", new[] { Name($"whole{i}"), Name($"zero{i}") }, Name($"off{i}")); return Name($"off{i}");
                    }
                    string a = Off(0), b = Off(2); Add("Mul", new[] { a, b }, y);
                    break;
                }
                case "ReduceSumInteger": Add("Cast", new[] { In(0) }, Name("whole"), ("to", MLJson.ToElement((long)Onnx.OnnxDataType.INT32))); Add("ReduceSum", new[] { Name("whole") }, y, Without()); break;
                case "TorchEmbedding": Add("Gather", new[] { In(0), In(1) }, y, ("axis", MLJson.ToElement(0L))); break;       // what else there is concerns the gradients
                case "IsAllFinite":
                {
                    bool nan = Whole("isinf_only", 0) == 0, infinite = Whole("isnan_only", 0) == 0; string worst = "";
                    if (!nan && !infinite) throw new NotSupportedException($"{n.OpType} ({prefix}): isinf_only and isnan_only exclude each other");
                    for (int i = 0; i < n.Inputs.Count; i++)
                        foreach (string op in new[] { nan ? "IsNaN" : "", infinite ? "IsInf" : "" })
                        {
                            if (op == "") continue; string at = $"{op}{i}"; Add(op, new[] { In(i) }, Name(at)); Add("Cast", new[] { Name(at) }, Name(at + "is"), ("to", MLJson.ToElement(1L)));
                            Add("ReduceMax", new[] { Name(at + "is") }, Name(at + "any"), ("keepdims", MLJson.ToElement(0L)));
                            if (worst == "") worst = Name(at + "any"); else { Add("Max", new[] { worst, Name(at + "any") }, Name(at + "so")); worst = Name(at + "so"); }
                        }
                    Add("Cast", new[] { worst }, Name("wrong"), ("to", MLJson.ToElement((long)Onnx.OnnxDataType.BOOL))); Add("Not", new[] { Name("wrong") }, y);
                    break;
                }
                case "MatMulNBitsMlp" or "MatMulNBitsQkv":      // a, [skip], [scale of the norm], then codes, scales and [bias] of every product; [the sum] behind the outputs
                {
                    bool mlp = n.OpType == "MatMulNBitsMlp"; string from = In(0), kind = n.Attributes?.TryGetValue("activation", out var a) == true ? a.GetString() ?? "" : ""; int last = mlp ? 1 : 3;
                    if (mlp && !kind.Equals("silu", StringComparison.OrdinalIgnoreCase)) throw new NotSupportedException($"{n.OpType} ({prefix}): the activation {kind} is not known");
                    if (In(1) != "") { from = Out(last) != "" ? Out(last) : Name("sum"); Add("Add", new[] { In(0), In(1) }, from); }
                    if (In(2) != "") { Add("RMSNormalization", new[] { from, In(2) }, Name("normed"), ("axis", MLJson.ToElement(-1L)), ("epsilon", Number("epsilon", 1e-5f))); from = Name("normed"); }
                    void Product(int i, string to, string width) => Add("MatMulNBits", new[] { from, In(3 + 3 * i), In(4 + 3 * i), "", "", In(5 + 3 * i) }, to, Without("activation", "epsilon", "N", "Nq", "Nkv").Append(("N", MLJson.ToElement(Whole(width, 0)))).ToArray());
                    if (!mlp) { for (int i = 0; i < 3; i++) if (Out(i) != "") Product(i, Out(i), i == 0 ? "Nq" : "Nkv"); break; }
                    Product(0, Name("gate"), "N"); Product(1, Name("up"), "N"); Add("SwiGLU", new[] { Name("gate"), Name("up") }, y);
                    break;
                }
                case "RouterGateUpProj":        // one product: the scores of the experts, then gate and up of the expert that all share
                {
                    long scores = Whole("router_size", 0); string kind = n.Attributes?.TryGetValue("activation", out var a) == true ? a.GetString() ?? "" : "swiglu";
                    if (kind != "swiglu") throw new NotSupportedException($"{n.OpType} ({prefix}): the activation {kind} is not known");
                    Add("MatMul", new[] { In(0), In(1) }, Name("product"));
                    void Part(string to, long start, long end) => Add("Slice", new[] { Name("product") }, to, ("axes", MLJson.ToElement(new long[] { -1 })), ("starts", MLJson.ToElement(new[] { start })), ("ends", MLJson.ToElement(new[] { end })));
                    if (y != "") Part(y, 0, scores); if (Out(1) == "") break;
                    Part(Name("both"), scores, int.MaxValue); Add("com.microsoft.SwiGLU", new[] { Name("both") }, Out(1), Without("activation", "router_size"));
                    break;
                }
                case "BiasDropout" or "BitmaskDropout" or "BitmaskBiasDropout":        // data, [bias, residual], [ratio], [training]
                {
                    int ratio = n.OpType == "BitmaskDropout" ? 1 : 3; string from = In(0), rest = ratio == 3 ? In(2) : "";
                    if (n.OpType != "BiasDropout" && Out(1) != "") throw new NotSupportedException($"{n.OpType} ({prefix}): a mask of bits");
                    if (ratio == 3) { Add("Add", new[] { from, In(1) }, Name("biased")); from = Name("biased"); }
                    nodes.Add(new GraphNode { OpType = "Dropout", Inputs = new List<string> { from, In(ratio), In(ratio + 1) }, Outputs = new List<string> { rest == "" ? y : Name("dropped"), Out(1) }, Attributes = n.Attributes });
                    if (rest != "") Add("Add", new[] { Name("dropped"), rest }, y);
                    break;
                }
                case "NhwcMaxPool":
                    Add("Transpose", new[] { In(0) }, Name("turned"), ("perm", MLJson.ToElement(new long[] { 0, 3, 1, 2 }))); Add("MaxPool", new[] { Name("turned") }, Name("pooled"), Without());
                    Add("Transpose", new[] { Name("pooled") }, y, ("perm", MLJson.ToElement(new long[] { 0, 2, 3, 1 })));
                    break;
            }
        }
        graph.Nodes.Clear(); graph.Nodes.AddRange(nodes);
    }
}
