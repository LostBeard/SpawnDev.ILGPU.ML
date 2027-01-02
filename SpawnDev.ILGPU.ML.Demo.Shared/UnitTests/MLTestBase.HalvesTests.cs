using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Kernels;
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

    // the queries and keys of a block up to its attention: normed, then turned; pairs: the queries have their gates behind them
    private static ModelGraph NormedAndTurned(int rows, int qHeads, int kHeads, int n, bool pairs, bool factors, int interleaved = 0, int turned = 0, float stretch = 0f)
    {
        Dictionary<string, System.Text.Json.JsonElement> Turn(int heads) { var t = new Dictionary<string, System.Text.Json.JsonElement> { ["rope_base"] = MLJson.ToElement(1000000f), ["rotary_dim"] = MLJson.ToElement((long)(turned == 0 ? n : turned)), ["rows_per_position"] = MLJson.ToElement((long)heads), ["kv_offset"] = MLJson.ToElement(777L), ["interleaved"] = MLJson.ToElement((long)interleaved) }; if (stretch > 0) { t["stretch"] = MLJson.ToElement(stretch); t["stretch_every"] = MLJson.ToElement(64L); } return t; }
        var graph = pairs ? QueryAndGate(rows, qHeads, n) : new ModelGraph { Inputs = new() { new() { Name = "q_heads", Shape = new[] { 1, rows, qHeads, n } } }, Outputs = new(), Initializers = new() { ["w"] = new[] { n } }, Nodes = new() { N("RMSNormalization", new[] { "q_heads", "w" }, new[] { "query" }, new() { ["epsilon"] = MLJson.ToElement(1e-5f) }) } };
        graph.Name = "normed_and_turned"; graph.Outputs.RemoveAll(o => o.Name == "query"); graph.Inputs.Add(new() { Name = "k", Shape = new[] { 1, rows, kHeads, n } }); graph.Initializers["wk"] = new[] { n }; if (factors) graph.Initializers["f"] = new[] { n / 2 };
        string[] With(string x) => factors ? new[] { x, "f" } : new[] { x };
        graph.Nodes.Add(N("RMSNormalization", new[] { "k", "wk" }, new[] { "key" }, new() { ["epsilon"] = MLJson.ToElement(1e-6f) })); graph.Nodes.Add(N("RoPE", With("query"), new[] { "q_turned" }, Turn(qHeads))); graph.Nodes.Add(N("RoPE", With("key"), new[] { "k_turned" }, Turn(kHeads)));
        graph.Nodes.Add(N("FusedAttention", new[] { "q_turned", "k_turned", "k" }, new[] { "attended" }, new() { ["causal"] = MLJson.ToElement(1L) })); return graph;
    }

    /// <summary>A token's queries and keys normed and turned in one launch (<see cref="NormTurnPairOperator"/>): the bits of the two norms and of the turn (on OpenCL and WebGPU 1E-6 of the largest value), with and without the gate behind the query and factors, by both ways to add up the squares; for a prompt, for heads too small and for turns of another kind the single steps run and give the same.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> NormTurn_HasTheBitsOfTheSteps() => await RunTestWithResult(async accelerator =>
    {
        long launches = 0; int compared = 0; var (wideBefore, treeBefore) = (NormalizationKernels.WideNorms, NormalizationKernels.WideTreeNorms); bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda, cards = cuda || accelerator.AcceleratorType is AcceleratorType.OpenCL or AcceleratorType.WebGPU;
        try
        {
            foreach (bool tree in cards ? new[] { false, true } : new[] { false })
            foreach (var (rows, qh, kh, n, pairs, factors, interleaved, turned, stretch) in new[] { (1, 8, 2, 256, true, false, 0, 0, 0f), (1, 8, 2, 256, false, true, 0, 0, 0f), (3, 4, 1, 128, true, true, 0, 0, 0f), (1, 8, 4, 512, false, false, 0, 0, 0f), (20, 8, 2, 256, true, false, 0, 0, 0f), (1, 4, 2, 64, true, false, 0, 0, 0f), (1, 4, 2, 128, false, false, 1, 0, 0f), (1, 8, 2, 256, true, false, 0, 64, 0f), (2, 4, 2, 128, false, true, 0, 64, 0f), (1, 4, 2, 128, false, false, 0, 68, 0f), (1, 4, 2, 128, true, false, 0, 0, 0.1f) })
            {
                if (tree) { NormalizationKernels.WideNorms = false; NormalizationKernels.WideTreeNorms = true; } else (NormalizationKernels.WideNorms, NormalizationKernels.WideTreeNorms) = (wideBefore, treeBefore);
                int width = pairs ? 2 * n : n; using var w = accelerator.Allocate1D(RandomFloats(n, seed: 3 + n)); using var wk = accelerator.Allocate1D(RandomFloats(n, seed: 4 + n)); using var f = accelerator.Allocate1D(RandomFloats(n / 2, seed: 9).Select(v => 1.5f + v * 0.4f).ToArray());
                using var q = accelerator.Allocate1D(RandomFloats(rows * qh * width, seed: 5 + rows).Select(v => v * 3f).ToArray()); using var k = accelerator.Allocate1D(RandomFloats(rows * kh * n, seed: 6 + rows)); using var values = accelerator.Allocate1D(RandomFloats(rows * qh * n, seed: 7 + rows));
                var weights = new Dictionary<string, Tensor> { ["w"] = new Tensor(w.View, new[] { n }, "w"), ["wk"] = new Tensor(wk.View, new[] { n }, "wk") }; if (factors) weights["f"] = new Tensor(f.View, new[] { n / 2 }, "f");
                async Task<List<float[]>> Run(bool joined)
                {
                    var graph = NormedAndTurned(rows, qh, kh, n, pairs, factors, interleaved, turned, stretch); StepFusion.Apply(graph, new Dictionary<string, float[]>(), normTurns: joined); if (graph.Nodes.Count(x => x.OpType == "NormTurnPair") != (joined ? 1 : 0)) throw new Exception($"the graph is {string.Join(" ", graph.Nodes.Select(x => x.OpType))}");
                    graph.Nodes.RemoveAll(x => x.OpType == "FusedAttention"); graph.Outputs.Add(new() { Name = "q_turned", Shape = new[] { 1, rows, qh, n } }); graph.Outputs.Add(new() { Name = "k_turned", Shape = new[] { 1, rows, kh, n } });
                    var inputs = new Dictionary<string, Tensor> { ["k"] = new Tensor(k.View, new[] { 1, rows, kh, n }) }; if (pairs) { inputs["flat"] = new Tensor(q.View, new[] { 1, rows, qh * width }); inputs["values"] = new Tensor(values.View, new[] { 1, rows, qh, n }); } else inputs["q_heads"] = new Tensor(q.View, new[] { 1, rows, qh, n });
                    using var registry = new OperatorRegistry(accelerator); using var run = new GraphExecutor(accelerator, new GraphCompiler(registry).Compile(graph), weights); var made = await run.RunAsync(inputs); var got = new List<float[]>();
                    foreach (var (name, count) in new[] { ("q_turned", rows * qh * n), ("k_turned", rows * kh * n) }) { using var kept = accelerator.Allocate1D<float>(count); await kept.View.CopyFromAsync(made[name].Data.SubView(0, count)); await accelerator.SynchronizeAsync(); got.Add(await kept.CopyToHostAsync<float>(0, count)); }
                    long runs = registry.Normalization.NormTurnRuns, want = joined && (tree || cuda || accelerator.AcceleratorType == AcceleratorType.WebGPU) && rows < RoPEKernel.AnglesFirstPositions && n % 128 == 0 && interleaved == 0 && turned % 8 == 0 && stretch == 0 ? 1 : 0; if (runs != want) throw new Exception($"{rows} tokens, heads of {n}: {runs} launches for all three, expected {want}"); launches += runs; return got;
                }
                var steps = await Run(false); var one = await Run(true); string what = $"{rows} tokens, {qh} + {kh} heads of {n}{(pairs ? ", pairs" : "")}{(factors ? ", factors" : "")}{(tree ? ", by eights" : "")}"; if (steps.Any(s => s.Distinct().Count() < n / 2)) throw new Exception("the steps give next to nothing, this tests nothing");
                float most = steps.Max(s => s.Max(MathF.Abs));      // OpenCL and WebGPU may make one operation of a product and a sum, each kernel as its compiler likes
                for (int o = 0; o < 2; o++) for (int i = 0; i < steps[o].Length; i++, compared++) if (BitConverter.SingleToInt32Bits(steps[o][i]) != BitConverter.SingleToInt32Bits(one[o][i]) && (cuda || !cards || !(Math.Abs(steps[o][i] - one[o][i]) <= 1e-6f * most))) throw new Exception($"{what}: {(o == 0 ? "query" : "key")} value {i} is {one[o][i]:G9}, by steps {steps[o][i]:G9}");
            }
        }
        finally { (NormalizationKernels.WideNorms, NormalizationKernels.WideTreeNorms) = (wideBefore, treeBefore); }
        return $"{compared:N0} values alike, {launches} launches for all three";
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
