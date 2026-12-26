using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.TensorFlow;

/// <summary>What of a TensorFlow graph to use as the model.</summary>
public class TFGraphDefOptions
{
    /// <summary>
    /// The inputs with their shapes, -1 for a dimension that changes from run to run. Needed for a placeholder whose shape the file does not say. The name of a value inside the graph makes that value an input, and what stands before it is left out:
    /// a graph that decodes a JPEG first is used from the picture on. <c>node</c> is a node's first output, <c>node:1</c> the next.
    /// </summary>
    public Dictionary<string, int[]>? Inputs { get; set; }

    /// <summary>The outputs. Without them they are the values that no other node reads.</summary>
    public string[]? Outputs { get; set; }
}

/// <summary>Makes a graph of this library from a TensorFlow graph (a frozen <c>.pb</c>): <c>Docs/tensorflow.md</c> says which operators there are.</summary>
public static class TFGraphDefGraphBuilder
{
    /// <summary>The graph, and its constants by name.</summary>
    /// <exception cref="NotSupportedException">The model needs an operator, or a form of one, that is not supported. The message names it and its node.</exception>
    public static (ModelGraph Graph, Dictionary<string, float[]> Constants) BuildGraph(TFGraphDef tfGraph, TFGraphDefOptions? options = null) => TFOperators.Build(tfGraph, options ?? new TFGraphDefOptions());
}
