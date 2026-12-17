using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// GraphOptimizer.FuseMatMulIntegerToFloat: quantize_dynamic's linear layer (DynamicQuantizeLinear, MatMulInteger, Cast, Mul, Mul, Add) becomes one node after the
    /// quantization, with the results of the original nodes: with and without a bias, weight zero points 0 and not, a batched input. A layer whose product is also a graph
    /// output must stay as it is.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task Fusion_MatMulIntegerToFloat_MatchesTheOriginalNodes() => await RunTest(async accelerator =>
    {
        const int B = 2, M = 7, K = 12, N = 9;
        var rnd = new Random(31);
        var x = Enumerable.Range(0, B * M * K).Select(_ => (float)(rnd.NextDouble() * 3 - 1)).ToArray();
        foreach (var (bias, wzp, tap) in new[] { (true, 0f, false), (false, 0f, false), (true, 3f, false), (true, 0f, true) })
        {
            ModelGraph Build()
            {
                var g = new ModelGraph { Name = "q" };
                g.Inputs.Add(new GraphValueInfo { Name = "x", Shape = new[] { B, M, K } });
                GraphNode Node(string op, string[] i, string[] o, Dictionary<string, JsonElement>? a = null) => new() { OpType = op, Inputs = i.ToList(), Outputs = o.ToList(), Attributes = a };
                g.Nodes.Add(Node("DynamicQuantizeLinear", new[] { "x" }, new[] { "xq", "xs", "xz" }));
                g.Nodes.Add(Node("MatMulInteger", new[] { "xq", "w", "xz", "wz" }, new[] { "y" }));
                g.Nodes.Add(Node("Cast", new[] { "y" }, new[] { "c" }, new() { ["to"] = JsonDocument.Parse("1").RootElement.Clone() }));
                g.Nodes.Add(Node("Mul", new[] { "xs", "ws" }, new[] { "s" }));
                g.Nodes.Add(Node("Mul", new[] { "c", "s" }, new[] { "m" }));
                if (bias) g.Nodes.Add(Node("Add", new[] { "b", "m" }, new[] { "out" }));
                g.Outputs.Add(new GraphValueInfo { Name = bias ? "out" : "m", Shape = new[] { B, M, N } });
                if (tap) g.Outputs.Add(new GraphValueInfo { Name = "c", Shape = new[] { B, M, N } });
                g.Initializers["w"] = new[] { K, N }; g.Initializers["wz"] = Array.Empty<int>(); g.Initializers["ws"] = Array.Empty<int>(); if (bias) g.Initializers["b"] = new[] { N };
                return g;
            }
            var r2 = new Random(37);
            var weights = new Dictionary<string, float[]>
            {
                ["w"] = Enumerable.Range(0, K * N).Select(_ => (float)r2.Next(-127, 128)).ToArray(), ["wz"] = new[] { wzp }, ["ws"] = new[] { 0.0123f },
            };
            if (bias) weights["b"] = Enumerable.Range(0, N).Select(_ => (float)r2.NextDouble()).ToArray();
            async Task<float[]> Run(bool optimize)
            {
                var graph = Build();
                graph.FloatConstantData = weights.Where(w => w.Value.Length == 1).ToDictionary(w => w.Key, w => w.Value);
                using var registry = new OperatorRegistry(accelerator);
                var compiled = new GraphCompiler(registry) { EnableOptimization = optimize }.Compile(graph);
                var buffers = weights.ToDictionary(w => w.Key, w => accelerator.Allocate1D(w.Value));
                try
                {
                using var executor = new GraphExecutor(accelerator, compiled, buffers.ToDictionary(w => w.Key, w => new Tensor(w.Value.View, graph.Initializers[w.Key])), weights, registry: registry);
                using var xB = accelerator.Allocate1D(x);
                var o = await executor.RunAsync(new Dictionary<string, Tensor> { ["x"] = new Tensor(xB.View, new[] { B, M, K }) });
                var t = o[bias ? "out" : "m"];
                if (!t.Shape.SequenceEqual(new[] { B, M, N })) throw new Exception($"shape [{string.Join(",", t.Shape)}]");
                return await t.Data.SubView(0, t.ElementCount).CopyToHostAsync();
                }
                finally { foreach (var buffer in buffers.Values) buffer.Dispose(); }
            }
            var want = await Run(false); var got = await Run(true);
            string what = $"bias {bias}, weight zero point {wzp}, product read elsewhere {tap}";
            if (GraphOptimizer.LastMatMulIntegerFused != (tap ? 0 : 1)) throw new Exception($"{what}: {GraphOptimizer.LastMatMulIntegerFused} layers fused");
            int at = Enumerable.Range(0, want.Length).MaxBy(i => Math.Abs(got[i] - want[i]));
            if (want.All(v => v == 0) || !(Math.Abs(got[at] - want[at]) <= 2e-5f)) throw new Exception($"{what}: value {at} is {got[at]:G7}, the original nodes give {want[at]:G7}");
        }
    });
}
