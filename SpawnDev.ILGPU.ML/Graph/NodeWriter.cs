using System.Text.Json;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>Writes nodes with ONNX's operators into a graph: what the converters of other model files (TensorFlow Lite, TensorFlow) have in common.</summary>
internal abstract class NodeWriter
{
    /// <summary>To the end of a dimension, whatever its length: a float holds it exactly.</summary>
    protected const int End = 1 << 30;

    /// <summary>No shape, permutation or axis list has more values.</summary>
    internal const int MostSides = 64;

    protected readonly ModelGraph _graph; protected readonly Dictionary<string, float[]> _weights;

    protected NodeWriter(ModelGraph graph, Dictionary<string, float[]> weights)
    {
        _graph = graph; _weights = weights; graph.InitializerDataTypes ??= new(StringComparer.Ordinal); graph.ScalarTensorNames ??= new(StringComparer.Ordinal);
    }

    /// <summary>A name for a value between two nodes.</summary>
    protected abstract string Temporary();

    /// <summary>Counts what is written, so that a small file cannot ask for a graph without end.</summary>
    internal abstract void Spend(long bytes);

    private static JsonElement Json(object value) => value switch
    {
        long v => MLJson.ToElement(v), int v => MLJson.ToElement((long)v), float v => MLJson.ToElement((double)v), double v => MLJson.ToElement(v), string v => MLJson.ToElement(v), long[] v => MLJson.ToElement(v),
        int[] v => MLJson.ToElement(Array.ConvertAll(v, x => (long)x)), string[] v => MLJson.ToElement(v), _ => throw new ArgumentException(value.GetType().Name),
    };

    protected void Add(string type, string[] inputs, string[] outputs, params (string Name, object Value)[] attributes)
    {
        Spend(256);
        _graph.Nodes.Add(new GraphNode { OpType = type, Inputs = inputs.ToList(), Outputs = outputs.ToList(), Attributes = attributes.Length == 0 ? null : attributes.ToDictionary(a => a.Name, a => Json(a.Value)) });
    }

    /// <summary>A node with one output, a new value unless <paramref name="output"/> names it.</summary>
    protected string Do(string type, string[] inputs, string? output = null, params (string Name, object Value)[] attributes) { output ??= Temporary(); Add(type, inputs, new[] { output }, attributes); return output; }

    protected string Constant(int[] shape, float[] values, int type = OnnxDataType.FLOAT)
    {
        string name = Temporary(); Spend(4L * values.Length); _weights[name] = values; _graph.Initializers[name] = shape; _graph.InitializerDataTypes![name] = type; if (shape.Length == 0) _graph.ScalarTensorNames!.Add(name); return name;
    }
    protected string Ints(params long[] values) => Constant(new[] { values.Length }, Array.ConvertAll(values, v => (float)v), OnnxDataType.INT64);
    protected string Number(double value, int type = OnnxDataType.FLOAT) => Constant(Array.Empty<int>(), new[] { (float)value }, type);
    protected string Reshape(string x, long[] shape, string? output = null) => Do("Reshape", new[] { x, Ints(shape) }, output, shape.Contains(0) ? new (string, object)[] { ("allowzero", 1L) } : Array.Empty<(string, object)>());
    protected string Turn(string x, long[] order, string? output = null) => Do("Transpose", new[] { x }, output, ("perm", order));
    protected string Slice(string x, long[] from, long[] to, long[] axes, long[]? steps = null, string? output = null) => Do("Slice", steps == null ? new[] { x, Ints(from), Ints(to), Ints(axes) } : new[] { x, Ints(from), Ints(to), Ints(axes), Ints(steps) }, output);
    protected static long[] L(params long[] v) => v;
    protected static long[] L(IEnumerable<int> v) => v.Select(x => (long)x).ToArray();

    /// <summary>What another writer wrote, as the graph of a branch or a loop. It reads the values around it by name.</summary>
    protected static OnnxGraphProto Body(string name, NodeWriter inner, (string Name, int Type, int[]? Shape)[] inputs, (string Value, int Type, int[]? Shape)[] results)
    {
        var graph = inner._graph; var body = new OnnxGraphProto { Name = name }; int count = 0;
        static OnnxValueInfoProto Value(string name, int type, int[]? shape) => new() { Name = name, ElemType = type, HasShape = shape != null, Shape = shape?.Select(d => new OnnxDimension { DimValue = d >= 0 ? d : null }).ToList() ?? new() };
        foreach (var (value, type, shape) in inputs) body.Inputs.Add(Value(value, type, shape));
        foreach (var (value, type, shape) in results) { string output = $"{name}/result{count++}"; inner.Add("Identity", new[] { value }, new[] { output }); body.Outputs.Add(Value(output, type, shape)); }
        var used = NamesIn(graph);
        foreach (var (value, type) in graph.InitializerDataTypes!) if (used.Contains(value) && !graph.Initializers.ContainsKey(value) && inputs.All(i => i.Name != value)) body.ValueInfo.Add(Value(value, type, null));
        foreach (var (value, shape) in graph.Initializers)
            if (used.Contains(value) && inner._weights.TryGetValue(value, out var data)) body.Initializers.Add(new OnnxTensorProto { Name = value, DataType = graph.InitializerDataTypes[value], Dims = graph.ScalarTensorNames!.Contains(value) ? Array.Empty<long>() : L(shape), FloatData = data });
        foreach (var node in graph.Nodes)
        {
            var proto = new OnnxNodeProto { OpType = node.OpType, Inputs = node.Inputs, Outputs = node.Outputs };
            foreach (var (key, value) in node.GetTypedAttributes())
                proto.Attributes.Add(value switch
                {
                    long v => new() { Name = key, Type = OnnxAttributeType.INT, I = v },
                    double v => new() { Name = key, Type = OnnxAttributeType.FLOAT, F = (float)v },
                    string v => new() { Name = key, Type = OnnxAttributeType.STRING, S = System.Text.Encoding.UTF8.GetBytes(v) },
                    long[] v => new() { Name = key, Type = OnnxAttributeType.INTS, Ints = v },
                    float[] v => new() { Name = key, Type = OnnxAttributeType.FLOATS, Floats = v },
                    string[] v => new() { Name = key, Type = OnnxAttributeType.STRINGS, Strings = v.Select(System.Text.Encoding.UTF8.GetBytes).ToList() },
                    OnnxGraphProto v => new OnnxAttributeProto { Name = key, Type = OnnxAttributeType.GRAPH, G = v },
                    _ => throw new InvalidOperationException($"{node.OpType}: {key} is a {value.GetType().Name}"),
                });
            body.Nodes.Add(proto);
        }
        return body;
    }

    /// <summary>Gives the node just written its bodies.</summary>
    protected void With(params (string Name, OnnxGraphProto Body)[] bodies) => _graph.Nodes[^1].RawAttributes = bodies.ToDictionary(b => b.Name, b => (object)b.Body);

    /// <summary>Every value that a node of the graph, or of a body in it, reads or writes.</summary>
    protected static HashSet<string> NamesIn(ModelGraph graph)
    {
        var used = new HashSet<string>(StringComparer.Ordinal);
        void Of(OnnxGraphProto body) { used.UnionWith(body.Outputs.Select(o => o.Name)); foreach (var node in body.Nodes) { used.UnionWith(node.Inputs); used.UnionWith(node.Outputs); foreach (var a in node.Attributes) if (a.G is { } inner) Of(inner); } }
        foreach (var node in graph.Nodes) { used.UnionWith(node.Inputs); used.UnionWith(node.Outputs); if (node.RawAttributes != null) foreach (var body in node.RawAttributes.Values.OfType<OnnxGraphProto>()) Of(body); }
        return used;
    }

    /// <summary>The quotient of whole numbers, rounded down: ONNX rounds to zero.</summary>
    protected string Floored(string a, string b, string? output = null) => Do("Div", new[] { Do("Sub", new[] { a, Do("Mod", new[] { a, b }) }), b }, output);

    /// <summary>The remainder of real numbers with the sign of the divisor.</summary>
    protected string FloorMod(string a, string b, string? output = null) => Do("Mod", new[] { Do("Add", new[] { Do("Mod", new[] { a, b }, null, ("fmod", 1L)), b }), b }, output, ("fmod", 1L));

    protected string Atan2(string y, string x, string? output = null)
    {
        string turn = Do("Where", new[] { Do("Less", new[] { y, Number(0) }), Number(-Math.PI), Number(Math.PI) }), atan = Do("Atan", new[] { Do("Div", new[] { y, x }) });
        string plain = Do("Where", new[] { Do("Less", new[] { x, Number(0) }), Do("Add", new[] { atan, turn }), atan });
        return Do("Where", new[] { Do("Equal", new[] { x, Number(0) }), Do("Mul", new[] { Do("Sign", new[] { y }), Number(Math.PI / 2) }), plain }, output);
    }

    /// <summary>A range moved so that zero is one of the values it is cut into, and the step between them.</summary>
    protected static (double Low, double High, double Step) Moved(double low, double high, int bits, bool narrow)
    {
        // in single precision, as TensorFlow does it: the place of zero can lie between two steps, and then the last bit decides
        float first = narrow ? 1 : 0, last = (1L << bits) - 1, step = ((float)high - (float)low) / (last - first); if (step == 0) return (0, 0, 0);
        float zero = first - (float)low / step; zero = zero < first ? first : zero > last ? last : MathF.Round(zero, MidpointRounding.AwayFromZero); return ((first - zero) * step, (last - zero) * step, step);
    }

    /// <summary>Rounds as a quantized model would, with the range moved so that zero is one of its values.</summary>
    protected string RoundedToRange(string x, double low, double high, int bits, bool narrow, string? output = null)
    {
        (low, high, double step) = Moved(low, high, bits, narrow); if (step == 0) return Do("Mul", new[] { x, Number(0) }, output);
        string steps = Do("Mul", new[] { Do("Sub", new[] { Do("Clip", new[] { x }, null, ("min", low), ("max", high)), Number(low) }), Number(1 / step) });
        return Do("Add", new[] { Do("Mul", new[] { Do("Floor", new[] { Do("Add", new[] { steps, Number(.5) }) }), Number(step) }), Number(low) }, output);
    }

    // ── Sides of a shape that may only be known in the run: a long, the name of a value with one element, or one that is written when something reads it ──

    protected string Cast(string x, int type, string? output = null) => Do("Cast", new[] { x }, output, ("to", (long)type));
    protected static object Later(Func<string> write) => new Lazy<string>(write);
    protected string Text(object side) => side is long n ? Ints(n) : side as string ?? ((Lazy<string>)side).Value;
    protected object Side(string x, int[]? shape, int d) => shape != null && shape[d < 0 ? d + shape.Length : d] is >= 0 and var n ? (long)n : Later(() => Slice(Do("Shape", new[] { x }), L(d), L(d == -1 ? End : d + 1), L(0)));
    protected object Times(object a, long b) => a is long n ? n * b : b == 1 ? a : Later(() => Do("Mul", new[] { Text(a), Ints(b) }));
    protected object Over(object a, long b) => a is long n ? n / b : b == 1 ? a : Later(() => Do("Div", new[] { Text(a), Ints(b) }));
    protected object Plus(object a, long b) => a is long n ? n + b : b == 0 ? a : Later(() => Do("Add", new[] { Text(a), Ints(b) }));
    protected object Product(object a, object b) => a is long n ? Times(b, n) : b is long m ? Times(a, m) : Later(() => Do("Mul", new[] { Text(a), Text(b) }));
    protected object Less(object a, object b) => a is long n && b is long m ? n - m : Later(() => Do("Sub", new[] { Text(a), Text(b) }));
    protected object Smaller(object a, object b) => a is long n && b is long m ? Math.Min(n, m) : Later(() => Do("Min", new[] { Text(a), Text(b) }));

    /// <summary>A shape of such sides as one value.</summary>
    protected string Sizes(params object[] sides)
    {
        var parts = new List<string>(); var run = new List<long>(); void Flush() { if (run.Count > 0) parts.Add(Ints(run.ToArray())); run.Clear(); }
        foreach (object side in sides) if (side is long n) run.Add(n); else { Flush(); parts.Add(Text(side)); }
        Flush(); return parts.Count == 0 ? Ints() : parts.Count == 1 ? parts[0] : Do("Concat", parts.ToArray(), null, ("axis", 0L));
    }

    protected string Shaped(string x, object[] sides, string? output = null)
    {
        if (sides.Count(s => s is not long) == 1 && sides.All(s => s is not long or > 0L)) sides = Array.ConvertAll(sides, s => s is long ? s : -1L);       // the one that is open follows from the others
        return sides.All(s => s is long) ? Reshape(x, Array.ConvertAll(sides, s => (long)s), output) : Do("Reshape", new[] { x, Sizes(sides) }, output, ("allowzero", 1L));
    }

    /// <summary>0, 1, 2, ... as many as <paramref name="n"/> says.</summary>
    protected string Count(object n, long[] shape, int type = OnnxDataType.INT64)
    {
        if (n is long and >= 0 and <= 1 << 20) { long all = (long)n; var v = new float[all]; for (int i = 0; i < all; i++) v[i] = i; return Constant(Array.ConvertAll(shape, s => (int)(s < 0 ? all : s)), v, type); }
        string y = Reshape(Do("Range", new[] { Number(0, OnnxDataType.INT64), Reshape(Text(n), L()), Number(1, OnnxDataType.INT64) }), shape); return type == OnnxDataType.INT64 ? y : Cast(y, type);
    }

    /// <summary>Space to batch and back: blocks of the picture become pictures of their own, which is how files wrote dilated convolutions.</summary>
    protected void Blocks(string x, int[] shape, long[] block, long[] edges, bool toBatch, string output)
    {
        int m = block.Length, rank = shape.Length; if (m < 1 || m >= rank || edges.Length != 2 * m || block.Any(b => b < 1) || edges.Any(e => e < 0)) throw new InvalidDataException("blocks that do not fit the picture"); long all = block.Aggregate(1L, (a, b) => checked(a * b));
        var side = Enumerable.Range(0, rank).Select(d => Side(x, shape, d)).ToArray(); var rest = side.Skip(1 + m).ToArray(); var ends = Enumerable.Range(2 * m + 1, rest.Length).Select(d => (long)d); var each = Enumerable.Range(0, m).ToArray();
        for (int d = 0; d < m; d++) if (side[1 + d] is long n && (toBatch ? (n + edges[2 * d] + edges[2 * d + 1]) % block[d] != 0 : n * block[d] < edges[2 * d] + edges[2 * d + 1])) throw new InvalidDataException("blocks that do not fit the picture");
        if (!toBatch && side[0] is long images && images % all != 0) throw new InvalidDataException("blocks that do not fit the picture");
        if (toBatch)
        {
            var size = each.Select(d => Over(Plus(side[1 + d], edges[2 * d] + edges[2 * d + 1]), block[d])).ToArray();
            if (edges.Any(e => e != 0)) x = Do("Pad", new[] { x, Ints(Enumerable.Range(0, 2 * rank).Select(i => i % rank is var d && d >= 1 && d <= m ? edges[2 * (d - 1) + i / rank] : 0).ToArray()) });
            string cut = Shaped(x, each.SelectMany(d => new[] { size[d], (object)block[d] }).Prepend(side[0]).Concat(rest).ToArray());
            Shaped(Turn(cut, each.Select(d => 2L + 2 * d).Append(0).Concat(each.Select(d => 1L + 2 * d)).Concat(ends).ToArray()), size.Prepend(Times(side[0], all)).Concat(rest).ToArray(), output);
            return;
        }
        string parts = Shaped(x, block.Select(b => (object)b).Append(Over(side[0], all)).Concat(side.Skip(1)).ToArray()); bool crops = edges.Any(e => e != 0);
        string whole = Turn(parts, L(m).Concat(each.SelectMany(d => new long[] { m + 1 + d, d })).Concat(ends).ToArray());
        whole = Shaped(whole, each.Select(d => Times(side[1 + d], block[d])).Prepend(Over(side[0], all)).Concat(rest).ToArray(), crops ? null : output);
        if (crops) Slice(whole, each.Select(d => edges[2 * d]).ToArray(), each.Select(d => edges[2 * d + 1] == 0 ? End : -edges[2 * d + 1]).ToArray(), each.Select(d => 1L + d).ToArray(), null, output);
    }

    /// <summary>Which places of a matrix are on its diagonal number <paramref name="k"/>: 0 is the main one, positive ones lie above it.</summary>
    private string OnDiagonal(object rows, object columns, long k)
    {
        string row = Count(rows, L(-1, 1)); return Do("Equal", new[] { k == 0 ? row : Do("Add", new[] { row, Number(k, OnnxDataType.INT64) }), Count(columns, L(1, -1)) });
    }

    /// <summary>A diagonal written into matrices, or, where <paramref name="onto"/> is a single value, into ones that have it everywhere else.</summary>
    protected string WithDiagonal(string onto, object rows, object columns, string diagonal, int rank, long k, string? output = null)
    {
        object behind = Less(k < 0 ? columns : rows, Smaller(k < 0 ? Plus(rows, k) : rows, k < 0 ? columns : Plus(columns, -k)));       // element i stands in row i, below the main diagonal in column i
        if (behind is not 0L) diagonal = Do("Pad", new[] { diagonal, Sizes(Enumerable.Repeat((object)0L, 2 * rank - 1).Append(behind).ToArray()) });
        return Do("Where", new[] { OnDiagonal(rows, columns, k), Do("Unsqueeze", new[] { diagonal, Ints(k < 0 ? -2 : -1) }), onto }, output);
    }

    protected string DiagonalOf(string x, object rows, object columns, long k, int type, string? output = null)
    {
        string line = Do("ReduceSum", new[] { Do("Where", new[] { OnDiagonal(rows, columns, k), x, Number(0, type) }), Ints(k < 0 ? -2 : -1) }, null, ("keepdims", 0L));
        return Do("Slice", new[] { line, Ints(0), Text(Smaller(k < 0 ? Plus(rows, k) : rows, k < 0 ? columns : Plus(columns, -k))), Ints(-1) }, output);
    }

    /// <summary>The shape two shapes, given as values with <paramref name="a"/> and <paramref name="b"/> elements, are spread to.</summary>
    protected void SpreadShapes(string left, int a, string right, int b, int type, string output)
    {
        int n = Math.Max(a, b); string Long(string x, int have) => have == n ? x : Do("Concat", new[] { Constant(new[] { n - have }, Enumerable.Repeat(1f, n - have).ToArray(), type), x }, null, ("axis", 0L));
        left = Long(left, a); right = Long(right, b); Do("Where", new[] { Do("Equal", new[] { left, Number(1, type) }), right, left }, output);
    }
}
