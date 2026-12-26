using SpawnDev.ILGPU.ML.Onnx; // Reuse ProtobufReader

namespace SpawnDev.ILGPU.ML.TensorFlow;

/// <summary>
/// Zero-dependency TensorFlow GraphDef (.pb) parser.
/// Reuses the ProtobufReader from our ONNX parser to read the protocol buffers format.
///
/// GraphDef protobuf schema (tensorflow/core/framework/graph.proto, node_def.proto, attr_value.proto, tensor.proto, function.proto):
///   GraphDef { node: NodeDef[] = 1, library: FunctionDefLibrary = 2, versions: VersionDef = 4 }
///   NodeDef { name = 1, op = 2, input[] = 3, device = 4, attr: map[string, AttrValue] = 5 }
///   AttrValue { list = 1, s = 2, i = 3, f = 4, b = 5, type = 6, shape = 7, tensor = 8, placeholder = 9, func = 10 }
///
/// TensorFlow frozen graphs store everything in a single .pb file:
/// - Placeholder nodes = model inputs
/// - Const nodes = weights/biases (tensor data embedded in attr["value"])
/// - Operation nodes = computation graph
/// </summary>
public static class TFGraphDefParser
{
    /// <summary>
    /// Parse a TensorFlow frozen graph (.pb) from raw bytes. Constants keep pointing into <paramref name="data"/>.
    /// </summary>
    public static TFGraphDef Parse(byte[] data)
    {
        var reader = new ProtobufReader(data); return ParseGraph(ref reader, data);
    }

    internal static TFGraphDef ParseGraph(ref ProtobufReader reader, byte[] data)
    {
        var graph = new TFGraphDef();
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            if (field == 1 && wire == 2) { var node = reader.ReadSubMessage(); graph.Nodes.Add(ParseNodeDef(ref node, data)); }
            else if (field == 2 && wire == 2)
            {
                var library = reader.ReadSubMessage();
                while (library.HasMore)
                {
                    var (f, w) = library.ReadTag();
                    if (f == 1 && w == 2) { var function = library.ReadSubMessage(); var read = ParseFunction(ref function, data); graph.Functions[read.Name] = read; } else library.SkipField(w);
                }
            }
            else reader.SkipField(wire);
        }
        return graph;
    }

    /// <summary>Whether a file is a TensorFlow graph: it starts with a node.</summary>
    public static bool IsGraphDef(byte[] data) => StartsWithNode(data);

    /// <summary>
    /// Whether the start of a file is a GraphDef: its first node has a name and an operator, in this order. The beginning of the file is enough, however long the first node is.
    /// </summary>
    internal static bool StartsWithNode(ReadOnlySpan<byte> start)
    {
        try
        {
            var reader = new ProtobufReader(start); if (reader.ReadTag() != (1, 2)) return false; reader.ReadVarint();
            if (reader.ReadTag() != (1, 2)) return false; string name = reader.ReadString(); if (reader.ReadTag() != (2, 2)) return false; string op = reader.ReadString();
            return name.Length > 0 && op.Length > 1 && op.All(c => char.IsAsciiLetterOrDigit(c) || c is '_' or '>') && (char.IsAsciiLetterUpper(op[0]) || op[0] == '_');
        }
        catch (InvalidOperationException) { return false; }
    }

    /// <summary>Get a summary string.</summary>
    public static string GetSummary(TFGraphDef graph)
    {
        var ops = graph.Nodes.Where(n => n.Op != "Const" && n.Op != "Placeholder")
            .Select(n => n.Op).Distinct().OrderBy(s => s);
        int constCount = graph.Nodes.Count(n => n.Op == "Const");
        int inputCount = graph.Nodes.Count(n => n.Op == "Placeholder");
        return $"TF GraphDef: {graph.Nodes.Count} nodes ({inputCount} inputs, {constCount} consts), ops: {string.Join(", ", ops)}";
    }

    private static TFNodeDef ParseNodeDef(ref ProtobufReader reader, byte[] data)
    {
        var node = new TFNodeDef();
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            if (wire != 2) { reader.SkipField(wire); continue; }
            switch (field)
            {
                case 1: node.Name = reader.ReadString(); break;
                case 2: node.Op = reader.ReadString(); break;
                case 3: node.Inputs.Add(reader.ReadString()); break;
                case 5:
                    {
                        string? key = null; TFAttrValue? value = null; var entry = reader.ReadSubMessage();
                        while (entry.HasMore)
                        {
                            var (f, w) = entry.ReadTag();
                            if (f == 1 && w == 2) key = entry.ReadString(); else if (f == 2 && w == 2) { var v = entry.ReadSubMessage(); value = ParseAttrValue(ref v, data); } else entry.SkipField(w);
                        }
                        if (key != null) node.Attributes[key] = value ?? new TFAttrValue(); break;
                    }
                default: reader.SkipField(wire); break;
            }
        }
        return node;
    }

    private static TFFunctionDef ParseFunction(ref ProtobufReader reader, byte[] data)
    {
        var function = new TFFunctionDef();
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            if (wire != 2) { reader.SkipField(wire); continue; }
            switch (field)
            {
                case 1:       // signature: OpDef { name = 1, input_arg = 2, output_arg = 3 }, ArgDef { name = 1, type = 3 }
                    {
                        var signature = reader.ReadSubMessage();
                        while (signature.HasMore)
                        {
                            var (f, w) = signature.ReadTag();
                            if (f == 1 && w == 2) function.Name = signature.ReadString();
                            else if (f is 2 or 3 && w == 2)
                            {
                                string name = ""; int type = 0; var argument = signature.ReadSubMessage();
                                while (argument.HasMore) { var (af, aw) = argument.ReadTag(); if (af == 1 && aw == 2) name = argument.ReadString(); else if (af == 3 && aw == 0) type = argument.ReadInt32(); else argument.SkipField(aw); }
                                (f == 2 ? function.Inputs : function.Outputs).Add((name, type));
                            }
                            else signature.SkipField(w);
                        }
                        break;
                    }
                case 3: { var node = reader.ReadSubMessage(); function.Nodes.Add(ParseNodeDef(ref node, data)); break; }
                case 4:
                    {
                        string key = "", value = ""; var entry = reader.ReadSubMessage();
                        while (entry.HasMore) { var (f, w) = entry.ReadTag(); if (f == 1 && w == 2) key = entry.ReadString(); else if (f == 2 && w == 2) value = entry.ReadString(); else entry.SkipField(w); }
                        function.Returns[key] = value; break;
                    }
                default: reader.SkipField(wire); break;
            }
        }
        return function;
    }

    private static TFAttrValue ParseAttrValue(ref ProtobufReader reader, byte[] data)
    {
        var attr = new TFAttrValue();
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            switch (field, wire)
            {
                case (1, 2): { var list = reader.ReadSubMessage(); ParseList(ref list, attr); break; }
                case (2, 2): attr.StringValue = reader.ReadString(); break;
                case (3, 0): attr.IntValue = reader.ReadInt64(); break;
                case (4, 5): attr.FloatValue = reader.ReadFloat(); break;
                case (5, 0): attr.BoolValue = reader.ReadVarint() != 0; break;
                case (6, 0): attr.DataType = reader.ReadInt32(); break;
                case (7, 2): { var shape = reader.ReadSubMessage(); attr.Shape = ParseShape(ref shape); break; }
                case (8, 2): { var tensor = reader.ReadSubMessage(); attr.Tensor = ParseTensor(ref tensor, data); break; }
                case (10, 2): { var function = reader.ReadSubMessage(); attr.Function = ParseFunctionName(ref function); break; }
                default: reader.SkipField(wire); break;
            }
        }
        return attr;
    }

    /// <summary>A list of attributes. An empty one has no fields: which kind it is, is not known, and it is empty for each.</summary>
    private static void ParseList(ref ProtobufReader reader, TFAttrValue attr)
    {
        var ints = new List<long>(); var floats = new List<float>(); var bools = new List<bool>(); var strings = new List<string>(); var types = new List<int>(); var shapes = new List<int[]?>(); var functions = new List<string>();
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            switch (field, wire)
            {
                case (2, 2): strings.Add(reader.ReadString()); break;
                case (3, 0): ints.Add(reader.ReadInt64()); break;
                case (3, 2): ints.AddRange(reader.ReadPackedInt64s()); break;
                case (4, 5): floats.Add(reader.ReadFloat()); break;
                case (4, 2): floats.AddRange(reader.ReadPackedFloats()); break;
                case (5, 0): bools.Add(reader.ReadVarint() != 0); break;
                case (5, 2): foreach (long v in reader.ReadPackedInt64s()) bools.Add(v != 0); break;
                case (6, 0): types.Add(reader.ReadInt32()); break;
                case (6, 2): types.AddRange(reader.ReadPackedInt32s()); break;
                case (7, 2): { var shape = reader.ReadSubMessage(); shapes.Add(ParseShape(ref shape)); break; }
                case (9, 2): { var function = reader.ReadSubMessage(); functions.Add(ParseFunctionName(ref function)); break; }
                default: reader.SkipField(wire); break;
            }
        }
        attr.Ints = ints.ToArray(); attr.Floats = floats.ToArray(); attr.Bools = bools.ToArray(); attr.Strings = strings.ToArray(); attr.Types = types.ToArray(); attr.Shapes = shapes.ToArray(); attr.Functions = functions.ToArray();
    }

    private static string ParseFunctionName(ref ProtobufReader reader)
    {
        string name = ""; while (reader.HasMore) { var (f, w) = reader.ReadTag(); if (f == 1 && w == 2) name = reader.ReadString(); else reader.SkipField(w); }
        return name;
    }

    /// <summary>TensorShapeProto { dim = 2 { size = 1, name = 2 }, unknown_rank = 3 }. A size of 0 is the default, and not written.</summary>
    internal static int[]? ParseShape(ref ProtobufReader reader)
    {
        var dims = new List<int>(); bool unknown = false;
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            if (field == 2 && wire == 2)
            {
                long size = 0; var dim = reader.ReadSubMessage(); while (dim.HasMore) { var (f, w) = dim.ReadTag(); if (f == 1 && w == 0) size = dim.ReadInt64(); else dim.SkipField(w); }
                if (size > int.MaxValue) throw new InvalidDataException($"a TensorFlow shape with a dimension of {size}"); if (dims.Count >= Graph.NodeWriter.MostSides) throw new InvalidDataException("a TensorFlow shape without end");
                dims.Add(size < 0 ? -1 : (int)size);
            }
            else if (field == 3 && wire == 0) unknown = reader.ReadVarint() != 0;
            else reader.SkipField(wire);
        }
        return unknown ? null : dims.ToArray();
    }

    private static TFTensor ParseTensor(ref ProtobufReader reader, byte[] data)
    {
        var tensor = new TFTensor(); var values = new List<float>(); List<string>? texts = null;
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            switch (field, wire)
            {
                case (1, 0): tensor.DataType = reader.ReadInt32(); break;
                case (2, 2): { var shape = reader.ReadSubMessage(); tensor.Shape = ParseShape(ref shape) ?? throw new InvalidDataException("a TensorFlow constant without a shape"); break; }
                case (4, 2): { var (offset, length) = reader.ReadBytesReference(); tensor.Content = data.AsMemory(offset, length); break; }
                case (5 or 9, 5): values.Add(reader.ReadFloat()); break;                          // 9 and 12: complex numbers, the real and the imaginary part in turn
                case (8, 2): (texts ??= new()).Add(reader.ReadString()); break;
                case (5 or 9, 2): values.AddRange(reader.ReadPackedFloats()); break;
                case (6 or 12, 1): values.Add((float)reader.ReadDouble()); break;
                case (6 or 12, 2): foreach (double v in reader.ReadPackedDoubles()) values.Add((float)v); break;
                case (7 or 10 or 11 or 16, 0): values.Add(reader.ReadInt64()); break;             // int32 (and the smaller ones), int64, bool, uint32
                case (7 or 10 or 11 or 16, 2): foreach (long v in reader.ReadPackedInt64s()) values.Add(v); break;
                case (17, 0): values.Add(reader.ReadVarint()); break;
                case (17, 2): foreach (ulong v in reader.ReadPackedUInt64s()) values.Add(v); break;
                case (13, 0): values.Add(Half16(reader.ReadInt32(), tensor.DataType)); break;     // the type stands before the values
                case (13, 2): foreach (int v in reader.ReadPackedInt32s()) values.Add(Half16(v, tensor.DataType)); break;
                default: reader.SkipField(wire); break;
            }
        }
        tensor.Values = values.ToArray(); if (texts != null) tensor.Texts = texts.ToArray(); return tensor;
    }

    private static float Half16(int bits, int type) => type == 14 ? BitConverter.Int32BitsToSingle(bits << 16) : (float)BitConverter.UInt16BitsToHalf((ushort)bits);
}
