using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Node-scoped scratch: an UNNAMED <see cref="BufferPool.Rent"/> made while a graph node executes is handed back
/// after the node (on RunAsync's drain schedule, immediately on sync Run). Before, Return keyed on the name, so
/// every unnamed temp stayed allocated until the pool was disposed - DAv3 leaked 16 buffers per warm forward
/// through ConcatOperator's de-alias copy alone (2026-09-28). The heavy gate is
/// <c>DA3_WarmForward_AllocatesNothing</c>; these are the small graphs that run on every backend.
/// </summary>
public abstract partial class MLTestBase
{
    // [2, 300] -> one 600-element de-alias copy per Concat(x, x): bucket 1024, distinct from every other rent.
    const int ScratchRows = 2, ScratchCols = 300;

    [TestMethod]
    public async Task PoolScratch_ConcatSelf_WarmRunsAllocateNothing() => await RunTest(async accelerator =>
    {
        // y = Relu(Concat(x, x, axis=1)). The same tensor twice is what makes Concat take its de-alias copy.
        var graph = new ModelGraph
        {
            Name = "concat-self",
            Inputs = { new GraphValueInfo { Name = "x", Shape = new[] { ScratchRows, ScratchCols } } },
            Outputs = { new GraphValueInfo { Name = "y", Shape = new[] { ScratchRows, 2 * ScratchCols } } },
            Nodes =
            {
                new GraphNode { OpType = "Concat", Inputs = { "x", "x" }, Outputs = { "c" },
                    Attributes = new() { ["axis"] = JsonSerializer.SerializeToElement(1) } },
                new GraphNode { OpType = "Relu", Inputs = { "c" }, Outputs = { "y" } },
            },
        };
        var x = RandomFloats(ScratchRows * ScratchCols, seed: 41);
        var expected = new float[ScratchRows * 2 * ScratchCols];
        for (int r = 0; r < ScratchRows; r++)
            for (int c = 0; c < 2 * ScratchCols; c++)
                expected[r * 2 * ScratchCols + c] = MathF.Max(0f, x[r * ScratchCols + c % ScratchCols]);

        using var session = InferenceSession.Create(accelerator, graph, new Dictionary<string, Tensor>());
        using var xBuf = accelerator.Allocate1D(x);
        var feed = new Dictionary<string, Tensor> { ["x"] = new Tensor(xBuf.View, new[] { ScratchRows, ScratchCols }) };

        async Task Pass(bool sync, string tag)
        {
            var outs = sync ? session.Run(feed) : await session.RunAsync(feed);
            await accelerator.SynchronizeAsync();
            var y = outs["y"];
            AssertClose(expected, await y.Data.SubView(0, y.ElementCount).CopyToHostAsync(), 0f, $"{tag}: ");
            session.ReturnOutputs(outs);
        }

        foreach (bool sync in new[] { false, true })
        {
            string path = sync ? "Run" : "RunAsync";
            await Pass(sync, $"{path} warm 1");
            await Pass(sync, $"{path} warm 2");
            int settled = session.Executor.AllocatedBufferCount;
            for (int i = 0; i < 6; i++)
            {
                await Pass(sync, $"{path} pass {i + 3}");
                int now = session.Executor.AllocatedBufferCount;
                if (now != settled)
                    throw new Exception($"{path}: pool grew {settled} -> {now} buffers by pass {i + 3} - the Concat de-alias " +
                                        "scratch is not being returned");
            }
        }
    });

    /// <summary>y = b + f(a), and e = -x is an output too: when f throws, a, b, e, f's own output and its scratch buffer are rented.</summary>
    private sealed class ThrowsOnDemand : Operators.IOnnxOperator
    {
        public bool Throw;
        public string OpType => "TestThrowsOnDemand";
        public int[][] InferOutputShapes(int[][] inputShapes, Dictionary<string, object> attributes) => new[] { inputShapes[0] };
        public void Execute(Operators.OnnxOpContext ctx)
        {
            var scratch = ctx.Pool.Rent(ctx.Inputs[0].Shape);
            scratch.Data.SubView(0, ctx.Inputs[0].ElementCount).CopyFrom(ctx.Inputs[0].Data.SubView(0, ctx.Inputs[0].ElementCount));
            if (Throw) throw new IOException("the test's operator throws");
            ctx.Outputs[0].Data.SubView(0, ctx.Inputs[0].ElementCount).CopyFrom(scratch.Data.SubView(0, ctx.Inputs[0].ElementCount));
        }
    }

    /// <summary>A run that ends with an exception gives back everything it rented, on both paths (it kept every live tensor: a decode step that failed kept 2 to 8 buffers, for good),
    /// and the next run is right.</summary>
    [TestMethod]
    public async Task PoolScratch_ANodeThatThrows_LeavesNothingRented() => await RunTest(async accelerator =>
    {
        const int n = 700;
        var graph = new ModelGraph
        {
            Name = "throws",
            Inputs = { new GraphValueInfo { Name = "x", Shape = new[] { 1, n } } },
            Outputs = { new GraphValueInfo { Name = "e", Shape = new[] { 1, n } }, new GraphValueInfo { Name = "y", Shape = new[] { 1, n } } },
            Nodes =
            {
                new GraphNode { OpType = "Neg", Inputs = { "x" }, Outputs = { "e" } },
                new GraphNode { OpType = "Relu", Inputs = { "x" }, Outputs = { "a" } },
                new GraphNode { OpType = "Abs", Inputs = { "x" }, Outputs = { "b" } },
                new GraphNode { OpType = "TestThrowsOnDemand", Inputs = { "a" }, Outputs = { "f" } },
                new GraphNode { OpType = "Add", Inputs = { "b", "f" }, Outputs = { "y" } },
            },
        };
        var registry = new Operators.OperatorRegistry(accelerator); var op = new ThrowsOnDemand(); registry.Register(op);
        using var executor = new GraphExecutor(accelerator, new GraphCompiler(registry).Compile(graph), new Dictionary<string, Tensor>());
        var x = RandomFloats(n, seed: 43);
        using var xBuf = accelerator.Allocate1D(x);
        var feed = new Dictionary<string, Tensor> { ["x"] = new Tensor(xBuf.View, new[] { 1, n }, "x") };
        int Rented() => executor.Pool.RentedBuffers().Count;
        foreach (bool sync in new[] { false, true })
        {
            string path = sync ? "Run" : "RunAsync";
            async Task Good(string tag)
            {
                var outs = sync ? executor.Run(feed) : await executor.RunAsync(feed);
                await accelerator.SynchronizeAsync();
                AssertClose(x.Select(v => MathF.Abs(v) + MathF.Max(0f, v)).ToArray(), await outs["y"].Data.SubView(0, n).CopyToHostAsync(), 0f, $"{path}, {tag}, y: ");
                AssertClose(x.Select(v => -v).ToArray(), await outs["e"].Data.SubView(0, n).CopyToHostAsync(), 0f, $"{path}, {tag}, e: ");
                executor.ReturnOutputs(outs.Values);
            }
            await Good("first"); await Good("second");
            int before = Rented();
            for (int i = 0; i < 3; i++)
            {
                op.Throw = true;
                try { if (sync) executor.Run(feed); else await executor.RunAsync(feed); throw new Exception($"{path}: the operator did not throw"); }
                catch (Exception e) when (e.ToString().Contains("the test's operator throws")) { }
                finally { op.Throw = false; }
                if (Rented() != before) throw new Exception($"{path}: {Rented()} buffers are rented after failure {i + 1}, {before} before");
            }
            await Good("after three failures");
            if (Rented() != before) throw new Exception($"{path}: {Rented()} buffers are rented after the good run, {before} before");
        }
    });

    private sealed class CopyingUnsqueeze : Operators.IOnnxOperator
    {
        public int Runs;
        public string OpType => "Unsqueeze";
        public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0].Prepend(1).ToArray() };
        public void Execute(Operators.OnnxOpContext ctx) { Runs++; int n = ctx.Inputs[0].ElementCount; ctx.Outputs[0].Data.SubView(0, n).CopyFrom(ctx.Inputs[0].Data.SubView(0, n)); }
    }

    /// <summary>Two runs of one executor take turns (GraphExecutor.RunWithPausesAsync): both results are right, and each run also returns the scratch its nodes rent after the pause. The first
    /// one ends before the second goes on, and an ending run takes its list of scratch buffers with it. b lives over the pause and then only changes its shape: its buffer is handed on, not the one the
    /// other run has rented under the same name since (that would cost the other run a copy).</summary>
    [TestMethod]
    public async Task PoolScratch_RunsThatTakeTurns_ReturnTheirScratch() => await RunTest(async accelerator =>
    {
        const int n = 700, Runs = 2;
        var graph = new ModelGraph
        {
            Name = "turns",
            Inputs = { new GraphValueInfo { Name = "x", Shape = new[] { 1, n } } },
            Outputs = { new GraphValueInfo { Name = "y", Shape = new[] { 1, 1, n } } },
            Nodes =
            {
                new GraphNode { OpType = "Abs", Inputs = { "x" }, Outputs = { "b" } },
                new GraphNode { OpType = "TestThrowsOnDemand", Inputs = { "x" }, Outputs = { "f" } },
                new GraphNode { OpType = "TestThrowsOnDemand", Inputs = { "f" }, Outputs = { "g" } },
                new GraphNode { OpType = "Unsqueeze", Inputs = { "b" }, Outputs = { "c" }, Attributes = new() { ["axes"] = JsonSerializer.SerializeToElement(new[] { 0 }) } },
                new GraphNode { OpType = "Unsqueeze", Inputs = { "g" }, Outputs = { "h" }, Attributes = new() { ["axes"] = JsonSerializer.SerializeToElement(new[] { 0 }) } },
                new GraphNode { OpType = "Add", Inputs = { "c", "h" }, Outputs = { "y" } },
            },
        };
        var registry = new Operators.OperatorRegistry(accelerator); registry.Register(new ThrowsOnDemand());
        var copies = new CopyingUnsqueeze(); registry.Register(copies);                     // only runs when the executor could not hand the buffer on
        using var executor = new GraphExecutor(accelerator, new GraphCompiler(registry).Compile(graph), new Dictionary<string, Tensor>());
        var cuts = executor.CutsBetween("TestThrowsOnDemand").ToHashSet();
        if (cuts.Count != 1) throw new Exception($"{cuts.Count} pauses, expected one between the two nodes that rent scratch");
        var xs = Enumerable.Range(0, Runs).Select(r => RandomFloats(n, seed: 50 + r)).ToArray();
        var bufs = xs.Select(x => accelerator.Allocate1D(x)).ToArray();
        try
        {
            int before = -1;
            for (int pass = 0; pass < 4; pass++)
            {
                TaskCompletionSource[] Signals() => Enumerable.Range(0, Runs).Select(_ => new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously)).ToArray();
                var go = Signals(); var paused = Signals(); var runs = new Task<Dictionary<string, Tensor>>[Runs];
                var sink = executor.Pool.SwapScratchSink(null);
                try
                {
                    for (int r = 0; r < Runs; r++)
                    {
                        int me = r;
                        runs[r] = executor.RunWithPausesAsync(new() { ["x"] = new Tensor(bufs[r].View, new[] { 1, n }, "x") }, new(cuts, () => { paused[me].SetResult(); return go[me].Task; }));
                        await await Task.WhenAny(runs[r], paused[r].Task);
                        if (runs[r].IsCompleted) throw new Exception($"run {r} did not pause");
                    }
                    for (int r = 0; r < Runs; r++)
                    {
                        go[r].SetResult();
                        var outs = await runs[r];
                        await accelerator.SynchronizeAsync();
                        AssertClose(xs[r].Select(v => MathF.Abs(v) + v).ToArray(), await outs["y"].Data.SubView(0, n).CopyToHostAsync(), 0f, $"pass {pass}, run {r}: ");
                        executor.ReturnOutputs(outs.Values);
                    }
                }
                finally { executor.Pool.SwapScratchSink(sink); }
                int rented = executor.Pool.RentedBuffers().Count;
                if (before < 0) before = rented; else if (rented != before) throw new Exception($"{rented} buffers are rented after pass {pass}, {before} after the first");
                if (copies.Runs > 0) throw new Exception($"pass {pass}: {copies.Runs} buffers were copied to change their shape instead of handed on");
            }
        }
        finally { foreach (var buf in bufs) buf.Dispose(); }
    });

    [TestMethod]
    public async Task PoolScratch_EscapedSequencePieceIsNotRecycled() => await RunTest(async accelerator =>
    {
        // SplitToSequence's pieces are unnamed Rents that OUTLIVE their node inside a host Sequence. The two
        // Concats after it each take an unnamed de-alias copy of exactly the piece's size bucket, and the drain
        // runs after every node. If the piece were handed back as scratch, sync Run would recycle it into the
        // first Concat's copy at once; RunAsync defers it to the drain after that Concat, so the SECOND Concat
        // is the one that gets it. Either way SequenceAt would then read z or w instead of x.
        // ⚠️ The second Concat is load-bearing: with only one, RunAsync's freed piece is next rented as
        // SequenceAt's own output, which copies the piece onto itself and still reads x (red-checked).
        int n = 256;
        var graph = new ModelGraph
        {
            Name = "escaped-scratch",
            Inputs =
            {
                new GraphValueInfo { Name = "x", Shape = new[] { 1, n } },
                new GraphValueInfo { Name = "z", Shape = new[] { n } },
                new GraphValueInfo { Name = "w", Shape = new[] { n } },
            },
            Outputs =
            {
                new GraphValueInfo { Name = "piece", Shape = new[] { n } },
                new GraphValueInfo { Name = "zz", Shape = new[] { 2 * n } },
                new GraphValueInfo { Name = "ww", Shape = new[] { 2 * n } },
            },
            Nodes =
            {
                new GraphNode { OpType = "SplitToSequence", Inputs = { "x" }, Outputs = { "seq" },
                    Attributes = new() { ["axis"] = JsonSerializer.SerializeToElement(0), ["keepdims"] = JsonSerializer.SerializeToElement(0) } },
                new GraphNode { OpType = "Concat", Inputs = { "z", "z" }, Outputs = { "zz" },
                    Attributes = new() { ["axis"] = JsonSerializer.SerializeToElement(0) } },
                new GraphNode { OpType = "Concat", Inputs = { "w", "w" }, Outputs = { "ww" },
                    Attributes = new() { ["axis"] = JsonSerializer.SerializeToElement(0) } },
                new GraphNode { OpType = "SequenceAt", Inputs = { "seq" }, Outputs = { "piece" } },
            },
        };
        var x = RandomFloats(n, seed: 5);
        var z = RandomFloats(n, seed: 6);
        var w = RandomFloats(n, seed: 7);
        var expectedZZ = z.Concat(z).ToArray();
        var expectedWW = w.Concat(w).ToArray();

        using var session = InferenceSession.Create(accelerator, graph, new Dictionary<string, Tensor>());
        session.Executor.SyncIntervalNodesOverride = 1;
        using var xBuf = accelerator.Allocate1D(x);
        using var zBuf = accelerator.Allocate1D(z);
        using var wBuf = accelerator.Allocate1D(w);
        var feed = new Dictionary<string, Tensor>
        {
            ["x"] = new Tensor(xBuf.View, new[] { 1, n }),
            ["z"] = new Tensor(zBuf.View, new[] { n }),
            ["w"] = new Tensor(wBuf.View, new[] { n }),
        };

        foreach (bool sync in new[] { false, true })
            for (int i = 0; i < 3; i++)
            {
                string tag = $"{(sync ? "Run" : "RunAsync")} pass {i + 1}";
                var outs = sync ? session.Run(feed) : await session.RunAsync(feed);
                await accelerator.SynchronizeAsync();
                var piece = outs["piece"];
                AssertClose(x, await piece.Data.SubView(0, n).CopyToHostAsync(), 0f, $"{tag} piece: ");
                var zz = outs["zz"];
                AssertClose(expectedZZ, await zz.Data.SubView(0, 2 * n).CopyToHostAsync(), 0f, $"{tag} zz: ");
                var ww = outs["ww"];
                AssertClose(expectedWW, await ww.Data.SubView(0, 2 * n).CopyToHostAsync(), 0f, $"{tag} ww: ");
                session.ReturnOutputs(outs);
            }
    });
}
