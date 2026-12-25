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

    /// <summary>Rounds as a quantized model would, with the range moved so that zero is one of its values.</summary>
    protected string RoundedToRange(string x, double low, double high, int bits, bool narrow, string? output = null)
    {
        double first = narrow ? 1 : 0, last = (1L << bits) - 1, scale = (high - low) / (last - first);
        double zero = first - low / scale; zero = zero < first ? first : zero > last ? last : Math.Round(zero, MidpointRounding.AwayFromZero); low = (first - zero) * scale; high = (last - zero) * scale;
        string steps = Do("Mul", new[] { Do("Sub", new[] { Do("Clip", new[] { x }, null, ("min", low), ("max", high)), Number(low) }), Number(1 / scale) });
        return Do("Add", new[] { Do("Mul", new[] { Do("Floor", new[] { Do("Add", new[] { steps, Number(.5) }) }), Number(scale) }), Number(low) }, output);
    }
}
