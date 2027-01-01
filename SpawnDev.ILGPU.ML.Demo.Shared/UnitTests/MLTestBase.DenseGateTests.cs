using System.Text.Json;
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
    // x [1, rows, K] times w [K, N], gelu, times the values start .. start + N of table [1, rows, T]
    private static ModelGraph PerLayerGate(int rows, int K, int width, int T, int start, string how, int axis = 2, int step = 1, int more = 0) => new()
    {
        Name = "per_layer_gate", Inputs = new() { new() { Name = "x", Shape = new[] { 1, rows, K } }, new() { Name = "table", Shape = new[] { 1, rows, T } } }, Outputs = new() { new() { Name = "y", Shape = new[] { 1, rows, width } } },
        Initializers = new() { ["w"] = new[] { K, width } },
        Nodes = new()
        {
            N("Slice", new[] { "table" }, new[] { "part" }, new() { ["starts"] = MLJson.ToElement(new long[] { start }), ["ends"] = MLJson.ToElement(new long[] { start + (width + more) * step }), ["axes"] = MLJson.ToElement(new long[] { axis }), ["steps"] = MLJson.ToElement(new long[] { step }) }),
            N("MatMul", new[] { "x", "w" }, new[] { "gate" }), N("Gelu", new[] { "gate" }, new[] { "bent" }, new() { ["approximate"] = MLJson.ToElement(how) }), N("Mul", new[] { "bent", "part" }, new[] { "y" }),
        },
    };

    /// <summary>Gemma 4's per-layer gate as one step (<see cref="StepFusion"/>, <see cref="DenseGateOperator"/>): the bits of the product, the slice and the GeGLU, for one row (one launch on CUDA, <see cref="DenseRows.TryRunGated"/>) and for
    /// three, and of the product with a GeGLU that reads its part of the table itself, with fp32, fp16 and bf16 matrices, with gates past the ends of the gelu, and nothing written past the end.</summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> DenseGate_HasTheBitsOfTheSteps() => await RunTestWithResult(async accelerator =>
    {
        bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda, low = accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU; int launches = 0, compared = 0;
        foreach (var (K, N, T, start) in new[] { (2560, 256, 1024, 512), (1536, 256, 768, 0), (300, 136, 700, 564), (64, 8, 56, 48) })
        foreach (string kind in low ? new[] { "fp32", "fp16", "bf16" } : new[] { "fp32" })
        {
            // some columns are large, so that gates lie past 10 and -10
            float[] w = RandomFloats(K * N, seed: 31 + N).Select((v, i) => v * (i % N % 7 == 0 ? 2f : 0.05f)).ToArray(); short[] bits = w.Select(v => kind == "bf16" ? (short)(BitConverter.SingleToInt32Bits(v) >> 16) : BitConverter.HalfToInt16Bits((System.Half)v)).ToArray();
            using var full = accelerator.Allocate1D(w); using var half = low ? accelerator.Allocate1D<short>(K * N) : null; half?.View.BaseView.CopyFromCPU(bits);
            Tensor weight = kind switch { "fp16" => Tensor.FromLowP(half!.View.Cast<short, global::ILGPU.Half>(), TensorDataType.Float16, new[] { K, N }, "w"), "bf16" => Tensor.FromLowP(half!.View.Cast<short, BFloat16>(), TensorDataType.BFloat16, new[] { K, N }, "w"), _ => new Tensor(full.View, new[] { K, N }, "w") };
            foreach (int rows in new[] { 1, 3 })
            foreach (string how in new[] { "tanh", "none" })
            {
                using var x = accelerator.Allocate1D(RandomFloats(rows * K, seed: 57 + rows)); using var table = accelerator.Allocate1D(RandomFloats(rows * T, seed: 58 + rows)); using var kept = accelerator.Allocate1D<float>(rows * N);
                async Task<float[]> Run(bool joined, bool parts = false)
                {
                    var graph = PerLayerGate(rows, K, N, T, start, how); StepFusion.Apply(graph, new Dictionary<string, float[]>(), dense: joined ? _ => true : null, parts: parts); string ops = string.Join(" ", graph.Nodes.Select(n => n.OpType));
                    if (ops != (joined ? "DenseGate" : parts ? "MatMul GeGLU" : "Slice MatMul GeGLU")) throw new Exception($"the graph is {ops}");
                    using var registry = new OperatorRegistry(accelerator); using var run = new GraphExecutor(accelerator, new GraphCompiler(registry).Compile(graph), new Dictionary<string, Tensor> { ["w"] = weight }); int before = DenseRows.GatedRuns;
                    var y = (await run.RunAsync(new Dictionary<string, Tensor> { ["x"] = new Tensor(x.View, new[] { 1, rows, K }), ["table"] = new Tensor(table.View, new[] { 1, rows, T }) }))["y"]; if (!y.Shape.SequenceEqual(new[] { 1, rows, N })) throw new Exception($"y is [{string.Join(",", y.Shape)}]");
                    int made = DenseRows.GatedRuns - before; if (made != (joined && cuda && rows == 1 && N > 8 ? 1 : 0)) throw new Exception($"{kind} {K} -> {N}, {rows} rows: {made} launches with the gate"); launches += made;
                    await kept.View.CopyFromAsync(y.Data.SubView(0, rows * N)); await accelerator.SynchronizeAsync(); return await kept.CopyToHostAsync<float>(0, rows * N);
                }
                float[] steps = await Run(false), one = await Run(true), apart = await Run(false, true); if (steps.Distinct().Count() < N / 2) throw new Exception("the steps give next to nothing, this tests nothing");
                for (int i = 0; i < steps.Length; i++) if (BitConverter.SingleToInt32Bits(steps[i]) != BitConverter.SingleToInt32Bits(one[i])) throw new Exception($"{kind} {K} -> {N}, {rows} rows, {how}: value {i} is {one[i]:G9}, by steps {steps[i]:G9}");
                for (int i = 0; i < steps.Length; i++) if (BitConverter.SingleToInt32Bits(steps[i]) != BitConverter.SingleToInt32Bits(apart[i])) throw new Exception($"{kind} {K} -> {N}, {rows} rows, {how}, the part read by the GeGLU: value {i} is {apart[i]:G9}, by steps {steps[i]:G9}");
                compared += steps.Length;
            }
            if (!cuda) continue;
            using var row = accelerator.Allocate1D(RandomFloats(K, seed: 61)); using var up = accelerator.Allocate1D(RandomFloats(N, seed: 62)); using var to = accelerator.Allocate1D(Enumerable.Repeat(-7f, N + 16).ToArray());
            if (new DenseRows(accelerator).TryRunGated(row.View, weight, up.View, to.View, K, N, true) != N > 8) throw new Exception($"{K} -> {N}: taken or not, the other way round");
            await accelerator.SynchronizeAsync(); if ((await to.CopyToHostAsync<float>(0, N + 16)).Skip(N).Any(v => v != -7f)) throw new Exception($"{kind} {K} -> {N}: written past the end");
        }
        return $"{compared:N0} values alike, {launches} launches with the gate";
    });

    /// <summary>What must stay three steps: a value somebody else needs, another axis, a stride, a part of another width, a matrix that is quantized.</summary>
    [TestMethod]
    public async Task StepFusion_PerLayerGate_OnlyWhereItFits() => await RunTest(async accelerator =>
    {
        void Stays(string why, ModelGraph graph, Func<string, bool>? dense = null)
        {
            StepFusion.Apply(graph, new Dictionary<string, float[]>(), dense: dense ?? (_ => true)); if (graph.Nodes.Any(n => n.OpType == "DenseGate")) throw new Exception($"joined, though {why}");
            if (dense != null || why.Contains("product") || why.Contains("wider")) return;      // these concern the product alone; the part of another width is refused when it runs
            StepFusion.Apply(graph, new Dictionary<string, float[]>(), parts: true); if (!graph.Nodes.Any(n => n.OpType == "Slice")) throw new Exception($"the GeGLU reads the table itself, though {why}");
        }
        var fits = PerLayerGate(1, 64, 16, 48, 16, "tanh"); StepFusion.Apply(fits, new Dictionary<string, float[]>(), dense: _ => true); var made = fits.Nodes.Single();
        if (made.OpType != "DenseGate" || !made.Inputs.SequenceEqual(new[] { "x", "w", "table" }) || made.Attributes!["start"].GetInt64() != 16 || made.Attributes["approximate"].GetString() != "tanh") throw new Exception($"{made.OpType} of {string.Join(" ", made.Inputs)}");
        var apart = PerLayerGate(1, 64, 16, 48, 16, "tanh"); StepFusion.Apply(apart, new Dictionary<string, float[]>(), parts: true); var act = apart.Nodes.Last();
        if (apart.Nodes.Count != 2 || act.OpType != "GeGLU" || !act.Inputs.SequenceEqual(new[] { "gate", "table" }) || act.Attributes!["start"].GetInt64() != 16 || act.Attributes["width"].GetInt64() != 16 || act.Attributes["approximate"].GetString() != "tanh") throw new Exception($"{act.OpType} of {string.Join(" ", act.Inputs)}");
        var product = PerLayerGate(1, 64, 16, 48, 16, "tanh"); product.Outputs.Add(new() { Name = "gate", Shape = new[] { 1, 1, 16 } }); Stays("the product is an output", product);
        var part = PerLayerGate(1, 64, 16, 48, 16, "tanh"); part.Nodes.Add(N("Relu", new[] { "part" }, new[] { "z" })); part.Outputs.Add(new() { Name = "z", Shape = new[] { 1, 1, 16 } }); Stays("somebody else reads the part", part);
        Stays("the slice is along the rows", PerLayerGate(1, 64, 16, 48, 0, "tanh", axis: 1)); Stays("the slice has a stride", PerLayerGate(1, 64, 16, 48, 0, "tanh", step: 2)); Stays("the slice has a stride and ends where it would without", PerLayerGate(1, 64, 16, 48, 0, "tanh", step: 2, more: -8)); Stays("the part is wider than the matrix", PerLayerGate(1, 64, 16, 48, 0, "tanh", more: 8));
        Stays("the matrix is quantized", PerLayerGate(1, 64, 16, 48, 16, "tanh"), name => name != "w"); await Task.CompletedTask;
    });
}
