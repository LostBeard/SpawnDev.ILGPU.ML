using System.Text.Json;
using System.Text.Json.Serialization;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// JSON-serializable description of an ONNX computation graph.
/// Extracted from .onnx protobuf by a desktop tool or Python script.
/// Loaded at runtime for graph compilation and execution.
/// </summary>
public class ModelGraph
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    /// <summary>A graph without inputs that runs once, when the weights are on the device: each of its outputs is an initializer of this one, by name. Its own weights are freed after it, except those this graph uses too.</summary>
    [JsonIgnore]
    internal ModelGraph? Once { get; set; }

    [JsonPropertyName("inputs")]
    public List<GraphValueInfo> Inputs { get; set; } = new();

    [JsonPropertyName("outputs")]
    public List<GraphValueInfo> Outputs { get; set; } = new();

    [JsonPropertyName("nodes")]
    public List<GraphNode> Nodes { get; set; } = new();

    /// <summary>
    /// Constant/initializer tensor shapes. Maps tensor name → shape.
    /// The actual data is loaded separately via WeightLoader.
    /// </summary>
    [JsonPropertyName("initializers")]
    public Dictionary<string, int[]> Initializers { get; set; } = new();

    /// <summary>
    /// Constant data values for small tensors (e.g., Reshape target shapes).
    /// Maps tensor name → integer values. Populated from weights during
    /// InferenceSession creation for use in shape inference.
    /// Not serialized — populated at runtime.
    /// </summary>
    [JsonIgnore]
    public Dictionary<string, int[]>? ConstantData { get; set; }

    /// <summary>
    /// Float-precision constant data for compile-time arithmetic.
    /// Unlike ConstantData (int), this preserves fractional values like 0.5
    /// needed for Upsample scale factor computation (Mul, Div chains).
    /// Not serialized — populated at runtime.
    /// </summary>
    [JsonIgnore]
    public Dictionary<string, float[]>? FloatConstantData { get; set; }

    /// <summary>
    /// Names of tensors whose ONNX shape is RANK-0 (a true scalar, dims <c>()</c>).
    /// </summary>
    /// <remarks>
    /// ⚠️ Every scalar in this pipeline is STORED as a 1-element rank-1 buffer, because a shape is an
    /// <c>int[]</c> and "scalar as 1D" keeps allocation simple. That is fine for storage and wrong for
    /// SHAPE INFERENCE, because ONNX distinguishes rank-0 from rank-1: <c>Gather</c>'s output rank is
    /// <c>data.rank - 1 + indices.rank</c>, so a rank-0 index REMOVES the gathered axis while a rank-1
    /// <c>[1]</c> index KEEPS it as a size-1 dim. Collapsing both to <c>[1]</c> makes those two cases
    /// indistinguishable, and the length of the folded value cannot recover it - both have length 1.
    ///
    /// MEASURED on ZipVoice's fm_decoder positional-table branch: <c>Gather(Shape_1[rank 1], idx rank 0)</c>
    /// must be rank 0, so the following <c>Unsqueeze(axes=[0])</c> is <c>[1]</c> and the <c>Concat</c> that
    /// builds the table's dims is <c>[2]</c>. Reported as rank 1, the Unsqueeze became <c>[1,1]</c> and the
    /// Concat got <c>[[1,1];[1]]</c> - which the shape interpreter papered over with correct CPU VALUES
    /// while the GPU tensors carried the wrong rank, so the table came out subtly wrong (and only on some
    /// executions, depending on what the pool handed back).
    ///
    /// Storage is unchanged - only inference consults this.
    /// </remarks>
    [JsonIgnore]
    public HashSet<string>? ScalarTensorNames { get; set; }

    /// <summary>
    /// ONNX-declared data type per initializer / Constant-node output, graph input, graph output and value the
    /// file names (see <see cref="Onnx.OnnxDataType"/> codes). Lets the runtime apply
    /// integer-vs-float semantic differences (e.g. ONNX Div truncates toward
    /// zero on integer dtypes but does float division on FP dtypes) even
    /// though all storage in this pipeline is float32.
    /// Not serialized — populated at runtime from OnnxModelInfo.
    /// </summary>
    [JsonIgnore]
    public Dictionary<string, int>? InitializerDataTypes { get; set; }

    /// <summary>What the model keeps from one run to the next. Each is an input and, where a run changes it, an output of this graph; <see cref="InferenceSession"/> carries the value over and shows neither.</summary>
    [JsonIgnore]
    public List<GraphVariable>? Variables { get; set; }

    public static ModelGraph FromJson(string json)
        => MLJson.Deserialize<ModelGraph>(json) ?? throw new InvalidOperationException("Failed to parse model graph JSON");

    public string ToJson()
        => MLJson.Serialize(this, MLJson.Indented);
}

/// <summary>A value the model keeps from one run to the next: it is read under <c>Name</c>, and the run leaves it as <c>Next</c> (null: no run changes it).</summary>
/// <param name="Initial">What it is before the first run; null: zero.</param>
public sealed record GraphVariable(string Name, string? Next, int[] Shape, float[]? Initial);

/// <summary>Value (tensor) metadata: name and shape.</summary>
public class GraphValueInfo
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    [JsonPropertyName("shape")]
    public int[] Shape { get; set; } = Array.Empty<int>();
}

/// <summary>A single operation node in the graph.</summary>
public class GraphNode
{
    [JsonPropertyName("opType")]
    public string OpType { get; set; } = "";

    [JsonPropertyName("inputs")]
    public List<string> Inputs { get; set; } = new();

    [JsonPropertyName("outputs")]
    public List<string> Outputs { get; set; } = new();

    [JsonPropertyName("attributes")]
    public Dictionary<string, JsonElement>? Attributes { get; set; }

    /// <summary>
    /// Attributes that cannot survive a JSON round trip, keyed by attribute name. Subgraphs
    /// (<c>then_branch</c>, <c>else_branch</c>, <c>body</c>) are the only ones so far.
    /// </summary>
    /// <remarks>
    /// ⚠️ <see cref="Attributes"/> is <see cref="JsonElement"/> so a graph can be serialised, and the
    /// ONNX path reaches it by serialising each typed attribute and re-parsing. An <c>OnnxGraphProto</c>
    /// serialises to a JSON OBJECT, and <see cref="GetTypedAttributes"/> has no case for an object, so it
    /// fell through to <c>GetRawText()</c> - the subgraph arrived at the operator as a STRING.
    /// <para>
    /// That silently disabled ALL ONNX control flow. <c>IfOperator.Execute</c> tests
    /// <c>branchObj is OnnxGraphProto</c>, which was never true, so neither branch ever ran and the node
    /// emitted whatever its output buffer already held. MEASURED on ZipVoice's text encoder, whose
    /// relative positional-encoding table comes through a single If: onnxruntime returns [1999, 48] of
    /// sin/cos values, we returned the scalar 1.0, and every relative-position bias in all four layers
    /// was computed from it. <c>If</c> was listed in <c>BuiltinOpTypes</c> and had a complete-looking
    /// implementation the whole time.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public Dictionary<string, object>? RawAttributes { get; set; }

    /// <summary>
    /// A list as whole numbers if it holds nothing else, as floats if one of them is none (JSON has no literal for NaN and the infinities: they are written as text), else as text. A list of floats that
    /// all happen to be whole comes as whole numbers: whoever expects floats takes both.
    /// </summary>
    private static object List(JsonElement list)
    {
        static bool Special(JsonElement e) => e.ValueKind == JsonValueKind.String && e.GetString() is "NaN" or "Infinity" or "-Infinity";
        bool numbers = true, whole = true, any = false;
        foreach (var e in list.EnumerateArray())
        {
            if (e.ValueKind == JsonValueKind.Number) { any = true; whole &= e.TryGetInt64(out _); }
            else { whole = false; numbers &= Special(e); }
        }
        if (whole) return list.EnumerateArray().Select(e => e.GetInt64()).ToArray();
        if (!numbers || !any) return list.EnumerateArray().Select(e => e.GetString()!).ToArray();
        return list.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Number ? (float)e.GetDouble() : e.GetString() == "NaN" ? float.NaN : e.GetString() == "Infinity" ? float.PositiveInfinity : float.NegativeInfinity).ToArray();
    }

    /// <summary>Convert JSON attributes to typed dictionary for operator execution.</summary>
    public Dictionary<string, object> GetTypedAttributes()
    {
        var result = new Dictionary<string, object>();
        if (Attributes != null) foreach (var (key, elem) in Attributes)
        {
            result[key] = elem.ValueKind switch
            {
                JsonValueKind.Number when elem.TryGetInt64(out var l) => l,
                JsonValueKind.Number => elem.GetDouble(),
                JsonValueKind.String => elem.GetString()!,
                JsonValueKind.Array => List(elem),
                _ => elem.GetRawText()
            };
        }

        // Out-of-band attributes win: they are the ones JSON could not represent, and the JSON copy of a
        // subgraph is the raw text that used to be mistaken for its value.
        if (RawAttributes != null)
            foreach (var (key, value) in RawAttributes)
                result[key] = value;

        return result;
    }
}
