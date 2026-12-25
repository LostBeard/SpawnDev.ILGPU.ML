using System.Text.Json;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// ONNX's quantized operators as what the specification defines them to be: QLinearConv, QLinearMatMul and ONNX Runtime's QLinear* operators (com.microsoft) become DequantizeLinear, the ordinary operator and
/// QuantizeLinear, so groups, dilations, pads and scales per channel are those of the ordinary operator. Every QuantizeLinear gets the range of its output type, which is the zero point's: tensors are stored as
/// float32 here, so the operator cannot see it. Runs before a graph is compiled; a graph it has been through is left as it is.
/// One result is not ONNX Runtime's: its QLinearSoftmax multiplies by floor(1 / output scale), which is exact at 1/256, the scale its quantizer always writes, and up to a step low at others.
/// </summary>
public static class QuantizedLowering
{
    /// <summary>The operators that exist only until <see cref="Lower"/> has run.</summary>
    public static readonly string[] OpTypes = { "QLinearConv", "QLinearMatMul", "QLinearAdd", "QLinearMul", "QLinearSigmoid", "QLinearLeakyRelu", "QLinearAveragePool", "QLinearGlobalAveragePool", "QLinearReduceMean", "QLinearSoftmax",
        "QLinearConcat", "QLinearWhere" };

    /// <summary>The attributes of a QuantizeLinear node that hold the smallest and the largest value of its output type.</summary>
    internal const string MinAttribute = "_qmin", MaxAttribute = "_qmax";

    /// <summary>The attribute of a QuantizeLinear node whose output is a float type of 8 or 4 bits: that ONNX data type. Such an output has no range of whole numbers.</summary>
    internal const string TypeAttribute = "_qtype";

    /// <summary>Rewrites the quantized nodes of <paramref name="graph"/> in place.</summary>
    public static void Lower(ModelGraph graph)
    {
        if (!graph.Nodes.Any(n => n.OpType == "QuantizeLinear" && n.Attributes?.ContainsKey(MinAttribute) != true || Array.IndexOf(OpTypes, n.OpType) >= 0)) return;
        var producer = new Dictionary<string, GraphNode>(StringComparer.Ordinal);
        foreach (var n in graph.Nodes) foreach (var o in n.Outputs) if (!string.IsNullOrEmpty(o)) producer[o] = n;
        var nodes = new List<GraphNode>(graph.Nodes.Count);
        foreach (var n in graph.Nodes)
        {
            string In(int i) => i < n.Inputs.Count ? n.Inputs[i] : "";
            string y = n.Outputs.Count > 0 ? n.Outputs[0] : "";
            string Name(string part) => $"{y}__{part}";
            void Add(string op, string[] inputs, string output, Dictionary<string, JsonElement>? attributes = null) =>
                nodes.Add(new GraphNode { OpType = op, Inputs = inputs.ToList(), Outputs = new List<string> { output }, Attributes = attributes });
            // (x - zero point) * scale. A scale of two or more dimensions broadcasts like any tensor (QLinearMatMul's scale per row of a batch); one of a single dimension lies along the axis
            string Real(int x, string part, int axis)
            {
                string from = In(x), scale = In(x + 1), zero = In(x + 2), to = Name(part);
                if (graph.Initializers.TryGetValue(scale, out var shape) && shape.Length > 1 && shape.Any(d => d != 1))
                {
                    if (zero != "") { Add("Sub", new[] { from, zero }, to + "_centred"); from = to + "_centred"; }
                    Add("Mul", new[] { from, scale }, to);
                }
                else Add("DequantizeLinear", zero == "" ? new[] { from, scale } : new[] { from, scale, zero }, to, new() { ["axis"] = MLJson.ToElement((long)axis) });
                return to;
            }
            void Quantized(string from, int scale) => Add("QuantizeLinear", In(scale + 1) == "" ? new[] { from, In(scale) } : new[] { from, In(scale), In(scale + 1) }, y, Range(In(scale + 1), null));
            // the range of the type of zero point `zero`, else of output_dtype, else of uint8, ONNX's default
            Dictionary<string, JsonElement> Range(string zero, Dictionary<string, JsonElement>? given)
            {
                int type = OnnxDataType.UINT8;
                if (zero != "" && graph.InitializerDataTypes != null)       // no types at all: a graph that was stored without them
                {
                    if (graph.InitializerDataTypes.TryGetValue(zero, out int t)) type = t;
                    else if (producer.TryGetValue(zero, out var p) && p.OpType == "Cast" && p.Attributes?.TryGetValue("to", out var to) == true) type = to.GetInt32();
                    else if (!(p is { OpType: "DynamicQuantizeLinear" })) throw new NotSupportedException($"{n.OpType} ({y}): the type of zero point '{zero}' is not known, and with it the range of the output.");
                }
                else if (zero == "" && given?.TryGetValue("output_dtype", out var o) == true && o.GetInt32() != 0) type = o.GetInt32();
                var (min, max) = type switch
                {
                    OnnxDataType.UINT8 => (0, 255), OnnxDataType.INT8 => (-128, 127), OnnxDataType.UINT16 => (0, 65535), OnnxDataType.INT16 => (-32768, 32767), 21 /* UINT4 */ => (0, 15), 22 /* INT4 */ => (-8, 7),
                    25 /* UINT2 */ => (0, 3), 26 /* INT2 */ => (-2, 1), >= 17 and <= 20 or 23 /* FLOAT8*, FLOAT4E2M1 */ => (0, 0), _ => throw new NotSupportedException($"{n.OpType} ({y}): quantizing to ONNX data type {type} is not supported."),
                };
                var a = given == null ? new Dictionary<string, JsonElement>() : new Dictionary<string, JsonElement>(given);
                if (type is >= 17 and <= 20 or 23) a[TypeAttribute] = MLJson.ToElement((long)type);
                a[MinAttribute] = MLJson.ToElement((long)min); a[MaxAttribute] = MLJson.ToElement((long)max);
                return a;
            }

            switch (n.OpType)
            {
                case "QuantizeLinear":
                    if (n.Attributes?.ContainsKey(MinAttribute) != true) n.Attributes = Range(In(2), n.Attributes);
                    nodes.Add(n);
                    break;
                case "QLinearConv":         // x, scale, zero, w, scale, zero, y scale, zero, bias
                {
                    var inputs = new List<string> { Real(0, "x", 1), Real(3, "w", 0) };
                    if (In(8) != "")        // int32 in units of x scale * w scale
                    {
                        Add("Mul", new[] { In(1), In(4) }, Name("bias_scale"));
                        Add("DequantizeLinear", new[] { In(8), Name("bias_scale") }, Name("bias"), new() { ["axis"] = MLJson.ToElement(0L) });
                        inputs.Add(Name("bias"));
                    }
                    Add("Conv", inputs.ToArray(), Name("real"), n.Attributes); Quantized(Name("real"), 6);
                    break;
                }
                case "QLinearMatMul":       // a, scale, zero, b, scale, zero, y scale, zero; one scale a row of a, a column of b
                    Add("MatMul", new[] { Real(0, "a", -2), Real(3, "b", -1) }, Name("real")); Quantized(Name("real"), 6);
                    break;
                case "QLinearAdd" or "QLinearMul":
                    Add(n.OpType[7..], new[] { Real(0, "a", 1), Real(3, "b", 1) }, Name("real")); Quantized(Name("real"), 6);
                    break;
                case "QLinearSigmoid" or "QLinearLeakyRelu" or "QLinearAveragePool" or "QLinearGlobalAveragePool" or "QLinearReduceMean" or "QLinearSoftmax":      // x, scale, zero, y scale, zero
                    if (n.Attributes?.TryGetValue("channels_last", out var last) == true && last.GetInt32() != 0) throw new NotSupportedException($"{n.OpType} ({y}): channels_last is not supported.");
                    // before opset 13 a softmax ran over all dimensions from the axis on: the same for the last one
                    if (n.OpType == "QLinearSoftmax" && n.Attributes?.TryGetValue("opset", out var opset) == true && opset.GetInt32() < 13 && !(n.Attributes.TryGetValue("axis", out var over) && over.GetInt32() == -1))
                        throw new NotSupportedException($"{n.OpType} ({y}): the softmax of opset {opset.GetInt32()} is supported over the last dimension (axis -1) only.");
                    Add(n.OpType[7..], new[] { Real(0, "x", 1) }, Name("real"), n.Attributes); Quantized(Name("real"), 3);
                    break;
                case "QLinearConcat":       // y scale, zero, then x, scale, zero of each part
                    Add("Concat", Enumerable.Range(0, (n.Inputs.Count - 2) / 3).Select(i => Real(2 + 3 * i, $"x{i}", 1)).ToArray(), Name("real"), n.Attributes); Quantized(Name("real"), 0);
                    break;
                case "QLinearWhere":        // condition, x, scale, zero, y, scale, zero, z scale, zero
                    Add("Where", new[] { In(0), Real(1, "x", 1), Real(4, "y", 1) }, Name("real")); Quantized(Name("real"), 7);
                    break;
                default: nodes.Add(n); break;
            }
        }
        graph.Nodes.Clear(); graph.Nodes.AddRange(nodes);
    }
}
