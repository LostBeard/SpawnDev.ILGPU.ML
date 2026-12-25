using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// What the bodies of If, Loop and Scan have to get right, against ONNX Runtime (tools/gen_controlflow_bodies.py): a value of the graph around a body is this run's value, a result
// that only a body reads (or that is an output) survives the optimizer, a loop runs as often as it says (not at all, or without a count), states may change places or grow, Scan has
// axes and directions, integers stay integers in a body, a body sees the graph around the graph around it.
public abstract partial class MLTestBase
{
    private static Dictionary<string, (byte[] Model, (Dictionary<string, (int[] Shape, float[] Data)> In, Dictionary<string, (int[] Shape, float[] Data)> Out)[] Runs)>? _bodyCases;

    private async Task LoadBodyCases()
    {
        if (_bodyCases != null) return;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var doc = JsonDocument.Parse(await http.GetByteArrayAsync("references/controlflow/bodies.json"));
        static Dictionary<string, (int[], float[])> Tensors(JsonElement e) => e.EnumerateObject().ToDictionary(p => p.Name,
            p => (p.Value.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(), p.Value.GetProperty("data").EnumerateArray().Select(d => (float)d.GetDouble()).ToArray()));
        _bodyCases = doc.RootElement.EnumerateObject().ToDictionary(p => p.Name, p => (Convert.FromBase64String(p.Value.GetProperty("model").GetString()!),
            p.Value.GetProperty("runs").EnumerateArray().Select(r => (Tensors(r.GetProperty("inputs")), Tensors(r.GetProperty("outputs")))).ToArray()));
    }

    private async Task ControlFlowBodies(params string[] names) => await RunTest(async accelerator =>
    {
        await LoadBodyCases();
        using var unwritten = new UnwrittenMemory(0);                        // what the pool lends holds NaN: a value read after its buffer went back shows
        bool canBlock = accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Cuda or AcceleratorType.OpenCL;
        var wrong = new List<string>();
        foreach (var name in names)
            foreach (bool optimize in new[] { true, false })
                foreach (bool blocking in canBlock ? new[] { false, true } : new[] { false })
                {
                    var (model, runs) = _bodyCases![name];
                    string what = $"{name}, {(optimize ? "optimized" : "not optimized")}, {(blocking ? "Run" : "RunAsync")}";
                    using var session = InferenceSession.CreateFromOnnx(accelerator, model, inputShapes: runs[0].In.ToDictionary(i => i.Key, i => i.Value.Shape), enableOptimization: optimize);
                    for (int r = 0; r < runs.Length; r++)
                    {
                        var buffers = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
                        try
                        {
                            var inputs = new Dictionary<string, Tensor>();
                            foreach (var (n, (shape, data)) in runs[r].In) { var b = accelerator.Allocate1D(data); buffers.Add(b); inputs[n] = new Tensor(b.View, shape); }
                            var got = blocking ? session.Run(inputs) : await session.RunAsync(inputs);
                            foreach (var (n, (shape, data)) in runs[r].Out)
                            {
                                if (!got.TryGetValue(n, out var t)) { wrong.Add($"{what}, run {r}: no output {n}"); continue; }
                                if (!t.Shape.SequenceEqual(shape)) { wrong.Add($"{what}, run {r}: {n} is [{string.Join(",", t.Shape)}], want [{string.Join(",", shape)}]"); continue; }
                                if (data.Length == 0) continue;
                                using var copy = accelerator.Allocate1D<float>(data.Length); copy.View.CopyFrom(t.Data.SubView(0, data.Length)); var g = await copy.CopyToHostAsync<float>(0, data.Length);
                                int bad = Enumerable.Range(0, data.Length).FirstOrDefault(i => !(Math.Abs(g[i] - data[i]) <= 1e-5 * (1 + Math.Abs(data[i]))), -1);
                                if (bad >= 0) wrong.Add($"{what}, run {r}: {n}[{bad}] is {g[bad]}, want {data[bad]}");
                            }
                            session.ReturnOutputs(got);
                        }
                        catch (Exception e) when (e is not UnsupportedTestException) { wrong.Add($"{what}, run {r}: {e.GetType().Name}: {e.Message.Split('\n')[0]}"); break; }
                        finally { await accelerator.SynchronizeAsync(); foreach (var b in buffers) b.Dispose(); }
                    }
                }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} wrong: {string.Join("; ", wrong.Take(8))}");
    });

    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Body_SeesThisRunsValues() => ControlFlowBodies("value_changes", "integers_in_a_branch", "integers_in_a_computed_branch");

    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_WhatABodyOrTheCallerReads_IsNotFusedAway() => ControlFlowBodies("read_by_a_branch", "read_by_a_computed_branch", "inner_values_are_outputs");

    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Loop_RunsAsOftenAsItSays() => ControlFlowBodies("loop_steps", "loop_without_a_count");

    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Loop_StatesChangePlacesAndGrow() => ControlFlowBodies("loop_states_change_places", "loop_state_grows");

    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_IfInALoop_ReadsTheGraphAroundBoth() => ControlFlowBodies("if_in_a_loop");

    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Scan_AxesAndDirections() => ControlFlowBodies("scan_axes_0", "scan_axes_1", "scan_axes_2");

    /// <summary>An element of a list is taken, removed and put in at a place that the run computes on the device.</summary>
    [TestMethod]
    public Task ControlFlow_PlacesInAList_ComputedByTheRun() => ControlFlowBodies("places_in_a_list");

    /// <summary>An optional value out of a branch: it is as large as the branch that ran made it, not as the first one.</summary>
    [TestMethod]
    public Task ControlFlow_OptionalFromABranch() => ControlFlowBodies("an_optional_from_a_branch", "an_optional_list_from_a_branch");

    /// <summary>A loop puts a tensor into a list at every step; a list of a fixed length turns, while the body also reads the one it came from.</summary>
    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Lists_FromStepToStep() => ControlFlowBodies("a_loop_makes_a_list", "a_list_that_turns");

    /// <summary>One branch makes a list, the other hands on the one from outside.</summary>
    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Lists_FromABranch() => ControlFlowBodies("a_list_from_a_branch");

    /// <summary>Places counted from the end; every way SplitToSequence cuts and ConcatFromSequence joins, an empty piece and single numbers among them.</summary>
    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Lists_PlacesAndPieces() => ControlFlowBodies("places_from_the_end", "ways_to_cut");

    /// <summary>SequenceMap with a second list, a tensor for all steps and two results.</summary>
    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_SequenceMap_TwoListsAndATensor() => ControlFlowBodies("a_body_for_every_element");

    /// <summary>A loop whose only state begins empty: until 12-25 it was taken for a step with nothing to do.</summary>
    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Loop_AStateGrowsFromNothing() => ControlFlowBodies("a_state_grows_from_nothing");

    /// <summary>A Reshape to a shape without numbers makes a scalar; in a body this stopped the load.</summary>
    [TestMethod(Timeout = 180000)]
    public Task ControlFlow_Loop_ANumberMadeInTheBody() => ControlFlowBodies("a_number_made_in_a_body");

    /// <summary>A loop hands its buffers back, and so do lists: once warm, a run of the same shapes allocates nothing on the device.</summary>
    [TestMethod(Timeout = 180000)]
    public async Task ControlFlow_LoopAndScan_AllocateNothingOnceWarm() => await RunTest(async accelerator =>
    {
        await LoadBodyCases();
        foreach (var name in new[] { "loop_states_change_places", "scan_axes_1", "places_in_a_list", "an_optional_from_a_branch", "an_optional_list_from_a_branch", "a_loop_makes_a_list", "a_list_that_turns",
            "a_list_from_a_branch", "ways_to_cut", "a_body_for_every_element" })
        {
            var (model, runs) = _bodyCases![name];
            using var session = InferenceSession.CreateFromOnnx(accelerator, model, inputShapes: runs[0].In.ToDictionary(i => i.Key, i => i.Value.Shape));
            var buffers = runs[0].In.ToDictionary(i => i.Key, i => accelerator.Allocate1D(i.Value.Data));
            var inputs = runs[0].In.ToDictionary(i => i.Key, i => new Tensor(buffers[i.Key].View, i.Value.Shape));
            long before = 0, planned = 0;
            for (int run = 0; run < 8; run++)
            {
                if (run == 4) { before = BufferPool.TotalDeviceAllocations; planned = BufferPool.PlannedReuseAllocations; }
                session.ReturnOutputs(await session.RunAsync(inputs));
                await accelerator.SynchronizeAsync();
            }
            long more = BufferPool.TotalDeviceAllocations - before - (BufferPool.PlannedReuseAllocations - planned);
            foreach (var b in buffers.Values) b.Dispose();
            if (more != 0) throw new Exception($"{name}: 4 warm runs allocated {more} buffers");
        }
    });

    /// <summary>The report of the longest steps (<see cref="Graph.SlowSteps"/>): one line a run, which names the steps in the branch that ran and not the If around them, as many as asked for and the longest first; nothing when it is off.</summary>
    [TestMethod(Timeout = 180000)]
    public async Task<string> ControlFlow_SlowSteps_NamesTheLongestSteps_AlsoInABranch() => await RunTestWithResult(async accelerator =>
    {
        await LoadBodyCases(); var (model, runs) = _bodyCases!["read_by_a_computed_branch"]; var lines = new List<string>(); int before = Graph.SlowSteps.Report; var log = Graph.SlowSteps.Log;
        using var session = InferenceSession.CreateFromOnnx(accelerator, model, inputShapes: runs[0].In.ToDictionary(i => i.Key, i => i.Value.Shape));
        async Task Run(int r)
        {
            var buffers = new List<MemoryBuffer1D<float, Stride1D.Dense>>(); var inputs = new Dictionary<string, Tensor>();
            foreach (var (n, (shape, data)) in runs[r].In) { var b = accelerator.Allocate1D(data); buffers.Add(b); inputs[n] = new Tensor(b.View, shape); }
            session.ReturnOutputs(await session.RunAsync(inputs)); await accelerator.SynchronizeAsync(); foreach (var b in buffers) b.Dispose();
        }
        try
        {
            Graph.SlowSteps.Log = lines.Add; Graph.SlowSteps.Report = 100; await Run(0); await Run(1); Graph.SlowSteps.Report = 2; await Run(0); Graph.SlowSteps.Report = 0; await Run(0);
        }
        finally { Graph.SlowSteps.Report = before; Graph.SlowSteps.Log = log; }
        if (lines.Count != 3) throw new Exception($"{lines.Count} lines for three runs with the report and one without: {string.Join(" / ", lines)}");
        if (!lines[0].Contains(") Neg ") || lines[0].Contains(") Abs ") || !lines[1].Contains(") Abs ") || lines[1].Contains(") Neg ") || lines[0].Contains(") If ")) throw new Exception($"not the steps of the branch that ran: {lines[0]} / {lines[1]}");
        if (!lines[0].Contains("[4,6]")) throw new Exception($"no shapes: {lines[0]}");
        double[] Waited(string line) => line[(line.IndexOf("the longest: ") + 13)..].Split("; ").Select(s => double.Parse(s[..s.IndexOf(" ms")], System.Globalization.CultureInfo.CurrentCulture)).ToArray();
        double[] all = Waited(lines[0]), two = Waited(lines[2]); if (two.Length != 2 || all.Length < 4 || !all.SequenceEqual(all.OrderByDescending(v => v))) throw new Exception($"{two.Length} of 2 steps, or not the longest first: {string.Join(" ", all)}");
        return lines[2];
    });
}
