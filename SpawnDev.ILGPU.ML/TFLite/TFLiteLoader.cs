using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.TFLite;

/// <summary>
/// Converts a parsed TFLiteModel into the shared ModelGraph IR + CPU weights.
/// This bridges TFLite models into the same compilation pipeline as ONNX.
///
/// Usage:
///   var tfliteBytes = await http.GetByteArrayAsync("model.tflite");
///   var (graph, weights) = TFLiteLoader.LoadModel(tfliteBytes);
///   var session = InferenceSession.CreateFromModelGraph(accelerator, graph, weights);
/// </summary>
public static class TFLiteLoader
{
    /// <summary>
    /// Load a TFLite model from raw bytes.
    /// Returns a ModelGraph + CPU weight dictionary ready for InferenceSession.
    /// </summary>
    public static (ModelGraph Graph, Dictionary<string, float[]> Weights) LoadModel(byte[] tfliteBytes)
    {
        var model = TFLiteParser.Parse(tfliteBytes);
        return ConvertToModelGraph(model);
    }

    /// <summary>A constant with more elements than this stays in the file until its upload; shapes, axes, paddings and the like are far smaller.</summary>
    private const int ResidentElements = 1024;

    /// <summary>
    /// The graph, its small constants, and where its weights are (<c>Deferred</c>), from a seekable stream: only the tables are read. Async reads only.
    /// </summary>
    internal static async Task<(ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, TFLiteTensor> Deferred, TFLiteModel Model)> LoadFromStreamAsync(
        Stream stream, CancellationToken ct)
    {
        var file = new SparseFile(stream.Length);
        await file.LoadAsync(stream, 0, 64 << 10, ct).ConfigureAwait(false);
        for (int pass = 0; ; pass++)
        {
            List<(int Offset, int Length)> ranges;
            try
            {
                var model = TFLiteParser.Parse(file);
                var deferred = new Dictionary<string, TFLiteTensor>();
                var (graph, weights) = ConvertToModelGraph(model, deferred);
                return (graph, weights, deferred, model);
            }
            catch (MissingBytesException ex) { ranges = ex.Ranges; }
            int added = 0;
            // one miss = the tables go on there: read ahead. Many = the buffers' scattered headers: a page each. Every pass parses from the start, and ordinary files need less than ten: after 16 each reads twice as far as the last, up to 16 MB.
            int ahead = pass < 16 ? 64 << 10 : 64 << (10 + Math.Min(pass - 15, 8));
            foreach (var (offset, length) in ranges) added += await file.LoadAsync(stream, offset, Math.Max(length, ranges.Count == 1 ? ahead : pass < 16 ? 0 : ahead / ranges.Count), ct).ConfigureAwait(false);
            if (added == 0) throw new InvalidDataException("TFLite: the parser asks for bytes it already has");
        }
    }

    /// <summary>
    /// Parse a TFLite file and return a summary string (for logging/display).
    /// </summary>
    public static string GetModelSummary(byte[] tfliteBytes)
    {
        var model = TFLiteParser.Parse(tfliteBytes);
        return TFLiteParser.GetSummary(model);
    }

    /// <summary>
    /// Convert a parsed TFLiteModel to ModelGraph + weight dictionary.
    /// </summary>
    public static (ModelGraph Graph, Dictionary<string, float[]> Weights) ConvertToModelGraph(TFLiteModel model) => ConvertToModelGraph(model, null);

    private static (ModelGraph Graph, Dictionary<string, float[]> Weights) ConvertToModelGraph(TFLiteModel model, Dictionary<string, TFLiteTensor>? deferred)
    {
        if (model.Subgraphs.Length == 0)
            throw new InvalidOperationException("TFLite model has no subgraphs");

        var sg = model.Subgraphs[0]; // the others are the bodies of control flow
        var graph = new ModelGraph { Name = model.Description.Length > 0 ? model.Description : "tflite_model" };
        var weights = new Dictionary<string, float[]>();

        var tensorNames = TFLiteOperators.NamesOf(sg); TFLiteTensor At(int i) => i >= 0 && i < sg.Tensors.Length ? sg.Tensors[i] : throw new InvalidDataException($"TFLite: there is no tensor {i}");
        var operators = new TFLiteOperators(model, sg, graph, weights, tensorNames);

        foreach (int i in sg.Inputs)
        {
            if (TFLiteOperators.IsConstant(model, At(i))) continue;
            graph.Inputs.Add(new GraphValueInfo { Name = tensorNames[i], Shape = sg.Tensors[i].Shape }); operators.Input(i);
        }
        foreach (int i in sg.Outputs) graph.Outputs.Add(new GraphValueInfo { Name = tensorNames[i], Shape = At(i).Shape });

        operators.Constants(deferred, ResidentElements);
        foreach (var op in sg.Operators) operators.Convert(op);
        operators.Finish();
        return (graph, weights);
    }
}
