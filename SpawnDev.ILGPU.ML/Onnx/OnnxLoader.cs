using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Onnx;

/// <summary>
/// High-level ONNX model loader. Bridges the parsed protobuf model to
/// the existing ModelGraph + WeightStore architecture.
///
/// Usage:
/// <code>
/// var onnxBytes = await httpClient.GetByteArrayAsync("model.onnx");
/// var (graph, weights) = OnnxLoader.Load(onnxBytes, accelerator);
/// var session = new InferenceSession(accelerator, graph, weights);
/// </code>
///
/// This eliminates the need for the Python extract_onnx.py tool.
/// </summary>
public static class OnnxLoader
{
    /// <summary>
    /// Load an ONNX model from raw bytes.
    /// Returns the model graph info and weight store ready for InferenceSession.
    /// <para>
    /// MATERIALIZES THE WHOLE MODEL in the managed heap (parses every weight to <c>float[]</c>). In Blazor
    /// WASM prefer the streaming load path - <see cref="InferenceSession.CreateFromOnnxStreamAsync"/> over a
    /// seekable JS-backed <see cref="System.IO.Stream"/> (an <see cref="SpawnDev.SpawnJS.Toolbox.IJSReadStream"/>
    /// such as a WebTorrent piece stream / <c>HttpRangeStream</c> / <c>BlobStream</c>) - which streams each
    /// weight JS-side straight to the GPU via <c>CopyFromJS</c> without ever entering the .NET heap.
    /// </para>
    /// </summary>
    /// <param name="onnxBytes">Raw .onnx file bytes</param>
    /// <param name="accelerator">GPU accelerator for weight upload</param>
    /// <returns>Parsed model info + GPU weight store</returns>
    public static (OnnxModelInfo ModelInfo, Dictionary<string, float[]> Weights) LoadModel(byte[] onnxBytes)
    {
        // Parse protobuf
        var model = OnnxParser.Parse(onnxBytes);

        // Extract graph info
        var modelInfo = ExtractModelInfo(model);

        // Extract weights as float arrays
        var weights = ExtractWeights(model.Graph);

        return (modelInfo, weights);
    }

    /// <summary>
    /// Load model with streaming weight extraction — yields one weight at a time.
    /// Peak CPU memory: one tensor instead of all weights at once.
    /// For large models (GPT-2, CLIP) this prevents OOM during weight loading.
    /// </summary>
    public static (OnnxModelInfo ModelInfo, IEnumerable<(string Name, float[] Data)> WeightStream)
        LoadModelStreaming(byte[] onnxBytes)
    {
        var model = OnnxParser.Parse(onnxBytes);
        var modelInfo = ExtractModelInfo(model);

        IEnumerable<(string Name, float[] Data)> StreamWeights()
        {
            foreach (var init in model.Graph.Initializers)
            {
                if (init.DataLocation == 1) continue;
                yield return (init.Name, init.ToFloatArray());
            }

            foreach (var node in model.Graph.Nodes)
            {
                if (node.OpType == "Constant" && node.Outputs.Count > 0)
                {
                    var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                    if (valueAttr?.T != null)
                    {
                        var outputName = node.Outputs[0];
                        yield return (outputName, valueAttr.T.ToFloatArray());
                    }
                }
            }
        }

        return (modelInfo, StreamWeights());
    }

    /// <summary>
    /// Stream raw tensor protos without converting to float[].
    /// Enables chunked GPU upload without allocating the full tensor in managed memory.
    /// </summary>
    public static (OnnxModelInfo ModelInfo, IEnumerable<(string Name, OnnxTensorProto Tensor)> TensorStream)
        LoadModelStreamingRaw(byte[] onnxBytes)
    {
        // Zero-copy mode: tensors >1MB reference onnxBytes instead of copying raw_data.
        // Saves ~147MB per large tensor (critical for GPT-2 in browser WASM).
        var model = OnnxParser.Parse(onnxBytes, zeroCopyThreshold: 1024 * 1024);
        var modelInfo = ExtractModelInfo(model);

        IEnumerable<(string Name, OnnxTensorProto Tensor)> StreamTensors()
        {
            foreach (var init in model.Graph.Initializers)
            {
                if (init.DataLocation == 1) continue;
                yield return (init.Name, init);
            }

            foreach (var node in model.Graph.Nodes)
            {
                if (node.OpType == "Constant" && node.Outputs.Count > 0)
                {
                    var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                    if (valueAttr?.T != null)
                        yield return (node.Outputs[0], valueAttr.T);
                }
            }
        }

        return (modelInfo, StreamTensors());
    }

    /// <summary>
    /// Resolve external data for all initializers that reference an external file.
    /// After calling this, all tensors behave like normal embedded tensors.
    /// Call this before streaming weights if the model uses external data format.
    /// </summary>
    public static void ResolveExternalData(OnnxModelProto model, byte[] externalDataBytes)
    {
        long left = 4L * externalDataBytes.Length + (1 << 20);           // tensors may share their bytes, and each of them gets a copy
        foreach (var init in model.Graph.Initializers)
        {
            if (init.DataLocation != 1) continue;
            init.ResolveExternalData(externalDataBytes);
            if (init.DataLocation == 0 && (left -= init.RawData!.Length) < 0) throw new InvalidDataException("ONNX: the tensors are the same bytes over and over");
        }
    }

    /// <summary>
    /// Check if a parsed model has any initializers with external data.
    /// </summary>
    public static bool HasExternalData(OnnxModelProto model)
    {
        return model.Graph.Initializers.Any(i => i.DataLocation == 1);
    }

    /// <summary>
    /// Extract model info from an already-parsed OnnxModelProto.
    /// Avoids re-parsing when the model is already in memory.
    /// </summary>
    public static OnnxModelInfo ExtractModelInfoFromParsed(OnnxModelProto model)
    {
        return ExtractModelInfo(model);
    }

    /// <summary>
    /// Stream raw tensor protos from an already-parsed model.
    /// Avoids re-parsing 652MB of protobuf for the weight upload pass.
    /// </summary>
    public static IEnumerable<(string Name, OnnxTensorProto Tensor)> StreamTensorsFromParsed(OnnxModelProto model)
    {
        foreach (var init in model.Graph.Initializers)
        {
            if (init.DataLocation == 1) continue;
            yield return (init.Name, init);
        }

        foreach (var node in model.Graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Count > 0)
            {
                var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                if (valueAttr?.T != null)
                    yield return (node.Outputs[0], valueAttr.T);
            }
        }
    }

    /// <summary>
    /// Parse an ONNX file and return just the model info (no weights).
    /// Useful for inspecting a model before loading weights to GPU.
    /// <para>
    /// Although only the graph metadata is returned, this overload still reads the ENTIRE <paramref name="onnxBytes"/>
    /// into the managed heap to parse it. For metadata-only inspection of a large / remote model in Blazor WASM,
    /// use the streaming inspector (<see cref="ModelInspectorHelper"/> streaming APIs / <c>HubModelStream.InspectAsync</c>)
    /// or <see cref="OnnxParser.ParseFromStreamAsync"/> over a seekable stream - both SEEK PAST every weight blob,
    /// so only the few hundred KB of graph structure is ever read (never the weights).
    /// </para>
    /// </summary>
    public static OnnxModelInfo ParseModelInfo(byte[] onnxBytes)
    {
        var model = OnnxParser.Parse(onnxBytes);
        return ExtractModelInfo(model);
    }

    /// <summary>
    /// Get a summary of an ONNX model (for display/logging).
    /// <para>
    /// MATERIALIZES THE WHOLE MODEL in the managed heap. In Blazor WASM prefer the streaming inspector
    /// (<c>HubModelStream.InspectAsync</c> / <see cref="ModelInspectorHelper"/> streaming APIs), which reads
    /// only graph structure and seeks past every weight blob.
    /// </para>
    /// </summary>
    public static string GetModelSummary(byte[] onnxBytes)
    {
        var model = OnnxParser.Parse(onnxBytes);
        var graph = model.Graph;

        var opset = model.OpsetImports.FirstOrDefault(o => o.Domain == "")?.Version ?? 0;
        int totalParams = 0;
        long totalBytes = 0;
        foreach (var init in graph.Initializers)
        {
            totalParams += (int)init.ElementCount;
            totalBytes += init.RawData?.Length ?? 0;
        }

        var lines = new List<string>
        {
            $"Model: {graph.Name} (opset {opset}, IR v{model.IrVersion})",
            $"Producer: {model.ProducerName} {model.ProducerVersion}",
            $"Nodes: {graph.Nodes.Count}",
            $"Initializers: {graph.Initializers.Count} ({totalParams:N0} params, {totalBytes / 1024.0 / 1024.0:F1} MB)",
            $"Inputs: {string.Join(", ", graph.Inputs.Select(FormatValueInfo))}",
            $"Outputs: {string.Join(", ", graph.Outputs.Select(FormatValueInfo))}",
            "",
            "Op types used:",
        };

        var opCounts = graph.Nodes.GroupBy(n => n.OpType).OrderByDescending(g => g.Count());
        foreach (var group in opCounts)
        {
            lines.Add($"  {group.Key}: {group.Count()}");
        }

        return string.Join("\n", lines);
    }

    // ──────────────────────────────────────────────
    //  Internal conversion
    // ──────────────────────────────────────────────

    private static OnnxModelInfo ExtractModelInfo(OnnxModelProto model)
    {
        var graph = model.Graph;

        // Build node list
        var nodes = graph.Nodes.Select(n => new OnnxNodeInfo
        {
            Name = n.Name,
            OpType = OperatorName(n),
            Domain = n.Domain,
            Inputs = n.Inputs.ToArray(),
            Outputs = n.Outputs.ToArray(),
            Attributes = ConvertAttributes(n),
        }).ToList();

        // Graph inputs that are NOT initializers (true model inputs)
        var initNames = new HashSet<string>(graph.Initializers.Select(i => i.Name));
        var inputNames = graph.Inputs
            .Where(i => !initNames.Contains(i.Name))
            .Select(i => i.Name)
            .ToArray();

        var outputNames = graph.Outputs.Select(o => o.Name).ToArray();

        // Known shapes from value_info + inputs + outputs
        var shapes = new Dictionary<string, int[]>();
        // Model inputs: default dynamic dims to 1 (batch=1 is standard)
        foreach (var vi in graph.Inputs)
        {
            if (vi.HasShape || vi.Shape.Count > 0)      // no dimensions: a scalar
            {
                shapes[vi.Name] = vi.Shape.Select(d =>
                    d.DimValue.HasValue ? (int)d.DimValue.Value : 1).ToArray();
            }
        }
        // Outputs and intermediates: only include fully-resolved shapes
        // (let the compiler infer shapes for tensors with dynamic dims)
        foreach (var vi in graph.Outputs.Concat(graph.ValueInfo))
        {
            if (vi.Shape.Count > 0 && vi.Shape.All(d => d.DimValue.HasValue))
            {
                shapes[vi.Name] = vi.Shape.Select(d => (int)d.DimValue!.Value).ToArray();
            }
        }

        // Initializer shapes + declared ONNX data types (FLOAT, INT32, INT64, BOOL, ...)
        var initDataTypes = new Dictionary<string, int>();
        foreach (var value in graph.Inputs.Concat(graph.Outputs).Concat(graph.ValueInfo))
            if (value.ElementType != 0) initDataTypes[value.Name] = value.ElementType;
        foreach (var init in graph.Initializers)
        {
            shapes[init.Name] = init.Shape();
            initDataTypes[init.Name] = init.DataType;
        }

        // Register Constant node outputs as initializers (with shapes from their tensor data).
        // This ensures constant extraction picks them up for ConstantData propagation.
        foreach (var node in graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Count > 0)
            {
                var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                if (valueAttr?.T != null)
                {
                    var outputName = node.Outputs[0];
                    var tensorShape = valueAttr.T.Shape();
                    shapes[outputName] = tensorShape;            // its own: what value_info says of it is only a claim
                    if (!initNames.Contains(outputName))
                        initNames.Add(outputName);
                    if (!initDataTypes.ContainsKey(outputName))
                        initDataTypes[outputName] = valueAttr.T.DataType;
                }
            }
        }

        var opset = model.OpsetImports.FirstOrDefault(o => o.Domain == "")?.Version ?? 0;

        return new OnnxModelInfo
        {
            Name = graph.Name,
            Nodes = nodes,
            InputNames = inputNames,
            OutputNames = outputNames,
            ValueShapes = shapes,
            OpsetVersion = (int)opset,
            InitializerNames = initNames.ToArray(),
            InitializerDataTypes = initDataTypes,
        };
    }

    private static Dictionary<string, float[]> ExtractWeights(OnnxGraphProto graph)
    {
        var weights = new Dictionary<string, float[]>();
        foreach (var init in graph.Initializers)
        {
            if (init.DataLocation == 1) continue; // External data — skip for now
            weights[init.Name] = init.ToFloatArray();
        }

        // Extract Constant node tensor data into weights.
        // ONNX Constant nodes store data as a 'value' attribute (TensorProto).
        // Without this, Constant node outputs are missing from the weight dictionary
        // and ConstantData, breaking compile-time constant propagation chains
        // (e.g., Upsample scale factor computation: Shape→Gather→Mul→Floor→Concat).
        foreach (var node in graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Count > 0)
            {
                var valueAttr = node.Attributes.FirstOrDefault(a => a.Name == "value");
                if (valueAttr?.T != null)
                {
                    var outputName = node.Outputs[0];
                    if (!weights.ContainsKey(outputName))
                        weights[outputName] = valueAttr.T.ToFloatArray();
                }
            }
        }

        return weights;
    }

    /// <summary>Convert an ONNX attribute to a typed object for operator execution.</summary>
    public static object ConvertAttributePublic(OnnxAttributeProto attr) => ConvertAttribute(attr);

    /// <summary>A node's attributes for operator execution. A tensor of several values is a list of floats (the trees of ai.onnx.ml), but for Constant, whose value goes its own way.</summary>
    internal static Dictionary<string, object> ConvertAttributes(OnnxNodeProto node) => node.Attributes.ToDictionary(
        a => a.Name,
        a => a.Type == OnnxAttributeType.TENSOR && node.OpType != "Constant" && a.T is { } tensor && tensor.ToFloatArray() is { Length: > 1 } values ? values : ConvertAttribute(a));

    // ONNX, or this library for its own graphs, has an operator of the same name that is another one
    private static readonly string[] SameNameOtherMeaning = { "Attention", "RotaryEmbedding", "MoE", "GatedDeltaNet", "LinearAttention", "CausalConvWithState", "SwiGLU" };

    /// <summary>
    /// The name an operator is looked up by: its own, but for the few names that ONNX Runtime's domain and ONNX use for different operators. They read their inputs in another order, so one must
    /// never run as the other.
    /// </summary>
    internal static string OperatorName(OnnxNodeProto node) => node.Domain == "com.microsoft" && Array.IndexOf(SameNameOtherMeaning, node.OpType) >= 0 ? "com.microsoft." + node.OpType : node.OpType;

    private static object ConvertAttribute(OnnxAttributeProto attr)
    {
        return attr.Type switch
        {
            OnnxAttributeType.FLOAT => attr.F,
            OnnxAttributeType.INT => attr.I,
            OnnxAttributeType.STRING => attr.StringValue,
            OnnxAttributeType.TENSOR => ExtractTensorScalar(attr.T),
            OnnxAttributeType.GRAPH => attr.G ?? (object)attr.I, // Pass through GraphProto for If/Loop/Scan subgraphs
            OnnxAttributeType.FLOATS => attr.Floats ?? Array.Empty<float>(),
            OnnxAttributeType.INTS => attr.Ints ?? Array.Empty<long>(),
            OnnxAttributeType.STRINGS => attr.Strings?.Select(s => System.Text.Encoding.UTF8.GetString(s)).ToArray() ?? Array.Empty<string>(),
            _ => attr.I, // Default to int for unknown types
        };
    }

    /// <summary>
    /// Extract a scalar value from a TensorProto attribute.
    /// Used by ConstantOfShape (value attribute is a TensorProto containing a single scalar).
    /// </summary>
    private static object ExtractTensorScalar(OnnxTensorProto? tensor)
    {
        if (tensor == null) return 0.0;
        var floats = tensor.ToFloatArray();
        if (floats.Length > 0) return (double)floats[0];
        return 0.0;
    }

    private static string FormatValueInfo(OnnxValueInfoProto vi)
    {
        var shape = vi.Shape.Count > 0
            ? $"[{string.Join(",", vi.Shape.Select(d => d.ToString()))}]"
            : "[]";
        return $"{vi.Name}:{shape}";
    }
}

/// <summary>
/// Backend-agnostic model description extracted from ONNX protobuf.
/// Compatible with the existing ModelGraph JSON format — can be used
/// interchangeably with extract_onnx.py output.
/// </summary>
public class OnnxModelInfo
{
    public string Name { get; set; } = "";
    public List<OnnxNodeInfo> Nodes { get; set; } = new();
    public string[] InputNames { get; set; } = Array.Empty<string>();
    public string[] OutputNames { get; set; } = Array.Empty<string>();
    public Dictionary<string, int[]> ValueShapes { get; set; } = new();
    public int OpsetVersion { get; set; }
    public string[] InitializerNames { get; set; } = Array.Empty<string>();
    /// <summary>Maps initializer (and Constant-node output) name to its ONNX
    /// <see cref="OnnxDataType"/> code. Needed so the runtime can apply integer
    /// semantics (ONNX Div as floor/trunc division) to ops whose ONNX-declared
    /// inputs are integer-typed even though all storage in this pipeline is
    /// float32. Populated by OnnxLoader at parse time.</summary>
    public Dictionary<string, int> InitializerDataTypes { get; set; } = new();
}

/// <summary>A node in the model graph.</summary>
public class OnnxNodeInfo
{
    public string Name { get; set; } = "";
    public string OpType { get; set; } = "";
    public string Domain { get; set; } = "";
    public string[] Inputs { get; set; } = Array.Empty<string>();
    public string[] Outputs { get; set; } = Array.Empty<string>();
    public Dictionary<string, object> Attributes { get; set; } = new();
}
