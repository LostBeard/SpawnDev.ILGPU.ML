using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML;

// ModelGraph.Once: what a model computes from its weights alone, once behind the load (Dory 2.0: the vectors of each pass through its middle blocks).
public partial class InferenceSession
{
    /// <summary>The graph with the weights of its <see cref="ModelGraph.Once"/> beside its own, for the upload; the graph itself when it has none.</summary>
    private static ModelGraph WithOnce(ModelGraph graph)
    {
        if (graph.Once == null) return graph;
        var both = new ModelGraph { Name = graph.Name }; both.Nodes.AddRange(graph.Nodes); both.Nodes.AddRange(graph.Once.Nodes);
        foreach (var (name, shape) in graph.Initializers.Concat(graph.Once.Initializers)) both.Initializers.TryAdd(name, shape);
        return both;
    }

    private static GraphExecutor OnceExecutor(Accelerator accelerator, OperatorRegistry registry, ModelGraph once, Dictionary<string, float[]> host, Dictionary<string, Tensor> weights, Dictionary<string, ArrayView1D<byte, Stride1D.Dense>> quantized)
    {
        var small = once.Initializers.Where(i => TensorHelpers.ElementCount(i.Value) <= 64 && host.TryGetValue(i.Key, out var v) && v.Length > 0).ToDictionary(i => i.Key, i => host[i.Key]);
        return new GraphExecutor(accelerator, new GraphCompiler(registry) { EnableOptimization = true }.Compile(once), weights, small, quantizedWeights: quantized.Count > 0 ? quantized : null);
    }

    /// <summary>Its outputs become weights: copies, because the executor that made them goes.</summary>
    private static void KeepOnce(ModelGraph once, Dictionary<string, Tensor> made, BufferPool pool, Dictionary<string, Tensor> weights)
    {
        foreach (var output in once.Outputs)
        {
            var from = made[output.Name]; int count = TensorHelpers.ElementCount(output.Shape);
            if (from.ElementCount != count) throw new InvalidOperationException($"{once.Name}: {output.Name} has {from.ElementCount} values, not {count}");
            var kept = pool.AllocatePermanent(output.Shape, output.Name); kept.Data.SubView(0, count).CopyFrom(from.Data.SubView(0, count)); weights[output.Name] = kept;
        }
    }

    /// <summary>Frees the matrices that only <see cref="ModelGraph.Once"/> used (its vectors stay in the pool until the session goes: they are small).</summary>
    private static void FreeOnce(ModelGraph graph, ModelGraph once, Dictionary<string, Tensor> weights, Dictionary<string, ArrayView1D<byte, Stride1D.Dense>> quantized, List<MemoryBuffer1D<byte, Stride1D.Dense>> quantizedBuffers, List<IDisposable> lowPBuffers, Dictionary<string, IDisposable[]> lowPOf)
    {
        foreach (string name in once.Initializers.Keys.Where(n => !graph.Initializers.ContainsKey(n)))
        {
            if (quantized.Remove(name, out var bytes) && quantizedBuffers.Find(b => b.View.Equals(bytes)) is { } buffer && !quantized.Values.Any(v => v.Equals(bytes))) { quantizedBuffers.Remove(buffer); buffer.Dispose(); }
            if (lowPOf.Remove(name, out var own)) foreach (var half in own) { lowPBuffers.Remove(half); half.Dispose(); }
            weights.Remove(name);
        }
    }
}
