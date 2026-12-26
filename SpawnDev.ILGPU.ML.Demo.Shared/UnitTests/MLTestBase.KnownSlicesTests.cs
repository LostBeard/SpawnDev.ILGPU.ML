using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Slices of values that are known before a run follow one rule in the optimizer, the compiler and the executor: several axes at once, backwards, from the end, past the end. The optimizer walked forwards whatever the step (a shape
    /// turned round came out empty), and the executor read a cut along two axes as one along the first.
    /// </summary>
    [TestMethod]
    public async Task Slice_OfKnownValues_FollowsOneRule() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; const long End = long.MaxValue, Front = long.MinValue; int[] six = { 0, 1, 2, 3, 4, 5 }, twelve = Enumerable.Range(0, 12).ToArray(), table = { 1, 2, 3, 1 };
        void Is(string what, int[] data, int[] shape, long[] starts, long[] ends, long[]? axes, long[]? steps, int[] want, int[] wantShape)
        {
            var got = SliceOperator.OfList(data, shape, starts, ends, axes, steps) ?? throw new Exception($"{what}: refused");
            if (!got.Values.SequenceEqual(want) || !got.Shape.SequenceEqual(wantShape)) throw new Exception($"{what}: [{string.Join(",", got.Values)}] of [{string.Join(",", got.Shape)}] instead of [{string.Join(",", want)}] of [{string.Join(",", wantShape)}]");
        }
        // the expected values are numpy's: np.arange(6)[::-1], np.arange(12).reshape(3,4)[2:0:-1, 1::2], ...
        Is("all backwards", six, new[] { 6 }, new[] { -1L }, new[] { Front }, null, new[] { -1L }, new[] { 5, 4, 3, 2, 1, 0 }, new[] { 6 }); Is("every second, backwards", six, new[] { 6 }, new[] { 4L }, new[] { 0L }, new[] { 0L }, new[] { -2L }, new[] { 4, 2 }, new[] { 2 });
        Is("from the end", six, new[] { 6 }, new[] { -2L }, new[] { End }, null, null, new[] { 4, 5 }, new[] { 2 }); Is("nothing", six, new[] { 6 }, new[] { 4L }, new[] { 2L }, null, null, Array.Empty<int>(), new[] { 0 });
        Is("a column", table, new[] { 2, 2 }, new[] { 0L, 1L }, new[] { End, 2L }, new[] { 0L, 1L }, null, new[] { 2, 1 }, new[] { 2, 1 }); Is("a row backwards", table, new[] { 2, 2 }, new[] { 0L, -1L }, new[] { 1L, Front }, new[] { 0L, 1L }, new[] { 1L, -1L }, new[] { 2, 1 }, new[] { 1, 2 });
        Is("rows backwards, every second column", twelve, new[] { 3, 4 }, new[] { 2L, 1L }, new[] { 0L, End }, new[] { 0L, 1L }, new[] { -1L, 2L }, new[] { 9, 11, 5, 7 }, new[] { 2, 2 }); Is("the axes the other way round", twelve, new[] { 3, 4 }, new[] { 1L, 2L }, new[] { End, 0L }, new[] { -1L, 0L }, new[] { 2L, -1L }, new[] { 9, 11, 5, 7 }, new[] { 2, 2 });
        if (SliceOperator.OfList(six, new[] { 5 }, new[] { 0L }, new[] { 1L }, null, null) != null || SliceOperator.OfList(six, new[] { 6 }, new[] { 0L }, new[] { 1L }, new[] { 1L }, null) != null || SliceOperator.OfList(six, new[] { 6 }, new[] { 0L }, new[] { 1L }, null, new[] { 0L }) != null)
            throw new Exception("a slice that does not fit was made");

        // a list of sides, backwards: the optimizer folds it, and the expected list is that list turned round
        var graph = new ModelGraph { Name = "turned" }; graph.Inputs.Add(new GraphValueInfo { Name = "x", Shape = new[] { 2, 3, 5 } }); graph.Outputs.Add(new GraphValueInfo { Name = "y", Shape = new[] { 5, 3, 2 } });
        graph.ConstantData = new(); graph.InitializerDataTypes = new();
        void Whole(string name, int value) { graph.Initializers[name] = new[] { 1 }; graph.ConstantData[name] = new[] { value }; graph.InitializerDataTypes![name] = OnnxDataType.INT64; }
        graph.Initializers["sides"] = new[] { 3 }; graph.ConstantData["sides"] = new[] { 2, 3, 5 }; graph.InitializerDataTypes["sides"] = OnnxDataType.INT64;
        Whole("start", -1); Whole("end", int.MinValue); Whole("axis", 0); Whole("step", -1);
        graph.Nodes.Add(new GraphNode { OpType = "Slice", Inputs = { "sides", "start", "end", "axis", "step" }, Outputs = { "turned" } });
        graph.Nodes.Add(new GraphNode { OpType = "Reshape", Inputs = { "x", "turned" }, Outputs = { "y" } });
        var done = GraphOptimizer.Optimize(graph); if (done.Nodes.Any(n => n.OpType == "Slice")) throw new Exception("the slice was not folded, so nothing was tested");
        if (!done.ConstantData!.TryGetValue("turned", out var turned) || !turned.SequenceEqual(new[] { 5, 3, 2 })) throw new Exception($"[2,3,5] backwards is [{string.Join(",", turned ?? Array.Empty<int>())}]");
    });

    /// <summary>Tables that are known before a run are put together along the axis of their Concat while the graph is compiled: a shape made that way (the pads of a list of sides) is right before the first run. They were always put one behind the other.</summary>
    [TestMethod]
    public async Task Concat_OfKnownTables_FollowsItsAxis() => await RunTest(async accelerator =>
    {
        await Task.CompletedTask; using var registry = new OperatorRegistry(accelerator);
        foreach (var (axis, want) in new[] { (0, new[] { 2, 3, 5, 7 }), (1, new[] { 2, 5, 3, 7 }), (-1, new[] { 2, 5, 3, 7 }) })
        {
            var graph = new ModelGraph { Name = "tables" }; graph.Inputs.Add(new GraphValueInfo { Name = "x", Shape = new[] { 210 } }); graph.Outputs.Add(new GraphValueInfo { Name = "y", Shape = Array.Empty<int>() }); graph.ConstantData = new(); graph.InitializerDataTypes = new();
            void Table(string name, int[] shape, params int[] values) { graph.Initializers[name] = shape; graph.ConstantData[name] = values; graph.InitializerDataTypes![name] = OnnxDataType.INT64; }
            Table("a", new[] { 2, 1 }, 2, 3); Table("b", new[] { 2, 1 }, 5, 7); Table("flat", new[] { 1 }, -1);
            graph.Nodes.Add(new GraphNode { OpType = "Concat", Inputs = { "a", "b" }, Outputs = { "both" }, Attributes = new() { ["axis"] = JsonDocument.Parse(axis.ToString()).RootElement } });
            graph.Nodes.Add(new GraphNode { OpType = "Reshape", Inputs = { "both", "flat" }, Outputs = { "sides" } }); graph.Nodes.Add(new GraphNode { OpType = "Reshape", Inputs = { "x", "sides" }, Outputs = { "y" } });
            var got = new GraphCompiler(registry).Compile(graph).Nodes.Single(n => n.OutputNames.Contains("y")).OutputShapes[0];
            if (!got.SequenceEqual(want)) throw new Exception($"axis {axis}: the shape [{string.Join(",", got)}] instead of [{string.Join(",", want)}]");
        }
    });
}
