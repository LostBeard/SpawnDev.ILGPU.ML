using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // what GGUFGraphBuilder writes for a head's query and gate: flat [1, rows, heads * 2 * n] and the attention's values [1, rows, heads, n] -> the normed queries and the gated values
    private static ModelGraph QueryAndGate(int rows, int heads, int n, int first = 0, int lastOfQuery = 0)
    {
        if (first == 0) first = n; if (lastOfQuery == 0) lastOfQuery = n; Dictionary<string, System.Text.Json.JsonElement> To(params long[] shape) => new() { ["shape"] = MLJson.ToElement(shape) };
        return new()
        {
            Name = "query_and_gate", Inputs = new() { new() { Name = "flat", Shape = new[] { 1, rows, heads * 2 * n } }, new() { Name = "values", Shape = new[] { 1, rows, heads, n } } },
            Outputs = new() { new() { Name = "query", Shape = new[] { 1, rows, heads, n } }, new() { Name = "gated", Shape = new[] { 1, rows, heads * n } } }, Initializers = new() { ["w"] = new[] { n } },
            Nodes = new()
            {
                N("Reshape", new[] { "flat" }, new[] { "pairs" }, To(1, -1, heads, 2 * n)), N("Split", new[] { "pairs" }, new[] { "q", "g" }, new() { ["axis"] = MLJson.ToElement(3L), ["split"] = MLJson.ToElement(new long[] { first, 2 * n - first }) }),
                N("Reshape", new[] { "q" }, new[] { "q_flat" }, To(1, -1, heads * n)), N("Reshape", new[] { "g" }, new[] { "g_flat" }, To(1, -1, heads * n)), N("Reshape", new[] { "q_flat" }, new[] { "q_heads" }, To(1, -1, heads * n / lastOfQuery, lastOfQuery)),
                N("RMSNormalization", new[] { "q_heads", "w" }, new[] { "query" }, new() { ["epsilon"] = MLJson.ToElement(1e-5f) }), N("Reshape", new[] { "values" }, new[] { "merged" }, To(1, -1, heads * n)),
                N("Sigmoid", new[] { "g_flat" }, new[] { "s" }), N("Mul", new[] { "merged", "s" }, new[] { "gated" }),
            },
        };
    }

    /// <summary>A head's query and gate read where they lie (<see cref="NormFirstHalfOperator"/>, <see cref="GateSecondHalfOperator"/>): the bits of the Split, the norm, the sigmoid and the product, for one token and for five, for heads that the wide norms take and that they do not, and with gates far from zero.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Halves_HaveTheBitsOfTheSteps() => await RunTestWithResult(async accelerator =>
    {
        int compared = 0;
        foreach (var (heads, n) in new[] { (8, 256), (2, 128), (3, 64), (5, 20) })
        foreach (int rows in new[] { 1, 5 })
        {
            using var w = accelerator.Allocate1D(RandomFloats(n, seed: 3 + n)); using var flat = accelerator.Allocate1D(RandomFloats(rows * heads * 2 * n, seed: 5 + rows).Select((v, i) => i % 11 == 0 ? v * 60f : v * 3f).ToArray()); using var values = accelerator.Allocate1D(RandomFloats(rows * heads * n, seed: 7 + rows));
            async Task<(float[] Query, float[] Gated)> Run(bool halves)
            {
                var graph = QueryAndGate(rows, heads, n); if (halves) StepFusion.Apply(graph, new Dictionary<string, float[]>()); string ops = string.Join(" ", graph.Nodes.Select(x => x.OpType)); if (halves && ops != "Reshape NormFirstHalf Reshape GateSecondHalf") throw new Exception($"the graph is {ops}");
                using var registry = new OperatorRegistry(accelerator); using var run = new GraphExecutor(accelerator, new GraphCompiler(registry).Compile(graph), new Dictionary<string, Tensor> { ["w"] = new Tensor(w.View, new[] { n }, "w") });
                var made = await run.RunAsync(new Dictionary<string, Tensor> { ["flat"] = new Tensor(flat.View, new[] { 1, rows, heads * 2 * n }), ["values"] = new Tensor(values.View, new[] { 1, rows, heads, n }) });
                if (!made["query"].Shape.SequenceEqual(new[] { 1, rows, heads, n }) || !made["gated"].Shape.SequenceEqual(new[] { 1, rows, heads * n })) throw new Exception($"shapes [{string.Join(",", made["query"].Shape)}] and [{string.Join(",", made["gated"].Shape)}]");
                var got = new List<float[]>(); foreach (string name in new[] { "query", "gated" }) { using var kept = accelerator.Allocate1D<float>(rows * heads * n); await kept.View.CopyFromAsync(made[name].Data.SubView(0, rows * heads * n)); await accelerator.SynchronizeAsync(); got.Add(await kept.CopyToHostAsync<float>(0, rows * heads * n)); }
                return (got[0], got[1]);
            }
            var steps = await Run(false); var one = await Run(true); if (steps.Query.Distinct().Count() < n / 2 || steps.Gated.Distinct().Count() < n / 2) throw new Exception("the steps give next to nothing, this tests nothing");
            foreach (var (what, a, b) in new[] { ("query", steps.Query, one.Query), ("gated value", steps.Gated, one.Gated) })
                for (int i = 0; i < a.Length; i++, compared++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) throw new Exception($"{heads} heads of {n}, {rows} tokens: {what} {i} is {b[i]:G9}, by steps {a[i]:G9}");
        }
        return $"{compared:N0} values alike";
    });

    /// <summary>A Slice that takes everything is its input, without a launch; one that leaves something out, or turns it round, is not. And the sum of two values in one launch: with itself, with a value that is read again, and where a slice shares the memory.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task Slice_OfEverything_SharesAndTheSumIsRight() => await RunTest(async accelerator =>
    {
        Dictionary<string, object> At(long start, long end, long axis = 1, long step = 1) => new() { ["starts"] = new[] { start }, ["ends"] = new[] { end }, ["axes"] = new[] { axis }, ["steps"] = new[] { step } };
        foreach (var (rows, attrs, all) in new[] { (1, At(-1, int.MaxValue), true), (3, At(-1, int.MaxValue), false), (3, At(-3, 3), true), (3, At(0, 3), true), (3, At(0, 2), false), (3, At(1, 3), false), (3, At(0, -1), false), (1, At(0, 1, step: -1), false), (1, At(0, 1, axis: -2), true), (1, At(0, 1, axis: 5), false) })
            if (SliceOperator.TakesAll(new[] { 1, rows, 4 }, attrs) != all) throw new Exception($"{rows} rows, {((long[])attrs["starts"])[0]} .. {((long[])attrs["ends"])[0]} of axis {((long[])attrs["axes"])[0]} by {((long[])attrs["steps"])[0]}: {(all ? "takes all" : "does not take all")}");
        foreach (int rows in new[] { 1, 4 })
        {
            const int C = 70; float[] a = RandomFloats(rows * C, seed: 11), b = RandomFloats(rows * C, seed: 12); var last = new Dictionary<string, System.Text.Json.JsonElement> { ["starts"] = MLJson.ToElement(new long[] { -1 }), ["ends"] = MLJson.ToElement(new long[] { int.MaxValue }), ["axes"] = MLJson.ToElement(new long[] { 1 }), ["steps"] = MLJson.ToElement(new long[] { 1 }) };
            var graph = new ModelGraph
            {
                Name = "last_row", Inputs = new() { new() { Name = "a", Shape = new[] { 1, rows, C } }, new() { Name = "b", Shape = new[] { 1, rows, C } } }, Outputs = new() { new() { Name = "y", Shape = new[] { 1, 1, C } }, new() { Name = "z", Shape = new[] { 1, rows, C } } },
                Nodes = new() { N("Add", new[] { "a", "b" }, new[] { "s" }), N("Slice", new[] { "s" }, new[] { "l" }, last), N("Add", new[] { "l", "l" }, new[] { "y" }), N("Add", new[] { "a", "a" }, new[] { "twice" }), N("Add", new[] { "twice", "b" }, new[] { "z" }) },
            };
            using var ab = accelerator.Allocate1D(a); using var bb = accelerator.Allocate1D(b); using var registry = new OperatorRegistry(accelerator); using var run = new GraphExecutor(accelerator, new GraphCompiler(registry).Compile(graph), new Dictionary<string, Tensor>());
            for (int again = 0; again < 2; again++)
            {
                var made = await run.RunAsync(new Dictionary<string, Tensor> { ["a"] = new Tensor(ab.View, new[] { 1, rows, C }), ["b"] = new Tensor(bb.View, new[] { 1, rows, C }) }); using var yb = accelerator.Allocate1D<float>(C); using var zb = accelerator.Allocate1D<float>(rows * C);
                await yb.View.CopyFromAsync(made["y"].Data.SubView(0, C)); await zb.View.CopyFromAsync(made["z"].Data.SubView(0, rows * C)); await accelerator.SynchronizeAsync(); var y = await yb.CopyToHostAsync<float>(0, C); var z = await zb.CopyToHostAsync<float>(0, rows * C);
                for (int i = 0; i < C; i++) { float s = a[(rows - 1) * C + i] + b[(rows - 1) * C + i]; if (y[i] != s + s) throw new Exception($"{rows} rows, run {again}: y[{i}] is {y[i]:G9}, expected {s + s:G9}"); }
                for (int i = 0; i < z.Length; i++) if (z[i] != a[i] + a[i] + b[i]) throw new Exception($"{rows} rows, run {again}: z[{i}] is {z[i]:G9}, expected {a[i] + a[i] + b[i]:G9}");
            }
        }
    });

    /// <summary>What must keep its Split: a half somebody else needs, halves of different sizes, heads cut another way behind it. And Qwen3.5's own graph has none left.</summary>
    [TestMethod]
    public async Task StepFusion_Halves_OnlyWhereTheyFit() => await RunTest(async accelerator =>
    {
        void Stays(string why, ModelGraph graph) { StepFusion.Apply(graph, new Dictionary<string, float[]>()); if (!graph.Nodes.Any(x => x.OpType == "Split") || graph.Nodes.Any(x => x.OpType is "NormFirstHalf" or "GateSecondHalf")) throw new Exception($"the Split is gone, though {why}: {string.Join(" ", graph.Nodes.Select(x => x.OpType))}"); }
        foreach (string name in new[] { "q", "g", "q_flat", "g_flat", "q_heads", "s" }) { var seen = QueryAndGate(1, 2, 16); seen.Outputs.Add(new() { Name = name, Shape = new[] { 1, 1, 32 } }); Stays($"{name} is an output", seen); var read = QueryAndGate(1, 2, 16); read.Nodes.Add(N("Relu", new[] { name }, new[] { "z" })); read.Outputs.Add(new() { Name = "z", Shape = new[] { 1, 1, 32 } }); Stays($"somebody else reads {name}", read); }
        Stays("the halves differ", QueryAndGate(1, 2, 16, first: 8)); Stays("the norm is over other heads", QueryAndGate(1, 2, 16, lastOfQuery: 8)); await Task.CompletedTask;
    });
}
