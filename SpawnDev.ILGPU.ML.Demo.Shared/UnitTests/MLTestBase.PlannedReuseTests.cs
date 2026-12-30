using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Mirrors GraphExecutor.PlannedReuseEligible for a plain forward.
    private static bool PlannedReuseEligibleFor(Accelerator accelerator) => GraphExecutor.ImmediateRelease
        && (accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.CPU or AcceleratorType.Velocity
            || (GraphExecutor.PlannedReuseOnWebGPU && accelerator.AcceleratorType == AcceleratorType.WebGPU));

    private static ModelGraph PlannedReuseGraph(int n)
    {
        static Dictionary<string, JsonElement> Axis0() => new() { ["axis"] = JsonSerializer.SerializeToElement(0) };
        return new()
        {
            Name = "planned_reuse",
            Inputs = new() { new() { Name = "x", Shape = new[] { n } } },
            Outputs = new() { new() { Name = "y", Shape = new[] { 4 * n } } },
            Initializers = new(),
            Nodes = new()
            {
                N("Mul", new[] { "x", "x" }, new[] { "a" }),
                N("Add", new[] { "a", "x" }, new[] { "b" }),
                N("Concat", new[] { "b", "a" }, new[] { "c" }, Axis0()),
                N("Tanh", new[] { "c" }, new[] { "d" }),
                N("Concat", new[] { "d", "c" }, new[] { "f" }, Axis0()),
                N("Sigmoid", new[] { "f" }, new[] { "g" }),
                N("Mul", new[] { "g", "f" }, new[] { "h" }),
                N("Add", new[] { "h", "g" }, new[] { "y" }),
            },
        };
    }

    /// <summary>
    /// Two executors (the same graph at two sizes, as a session recompiles per input shape) share one pool and alternate: both stay bit-identical to
    /// planning off, and the second plan reuses the first plan's slot buffers (runs never overlap) instead of adding its own, so the pool's slot bytes
    /// after both plans equal those after the first. Eligible backends only. Added 2026-11-03.
    /// </summary>
    [TestMethod]
    public async Task PlannedReuse_TwoExecutorsOnePool_ShareSlots() => await RunTest(async accelerator =>
    {
        if (!PlannedReuseEligibleFor(accelerator))
            throw new UnsupportedTestException("planned reuse runs on CUDA / OpenCL / CPU / Velocity (and WebGPU with GraphExecutor.PlannedReuseOnWebGPU) with ImmediateRelease");
        const int big = 1 << 16, small = 1 << 15;
        var rng = new Random(5);
        var xv = Enumerable.Range(0, big).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        using var xBuf = accelerator.Allocate1D(xv);
        async Task<float[]> RunOnce(GraphExecutor ex, int n)
        {
            var outs = await ex.RunAsync(new Dictionary<string, Tensor> { ["x"] = new Tensor(xBuf.View.SubView(0, n), new[] { n }) });
            return await outs["y"].Data.SubView(0, 4 * n).CopyToHostAsync();
        }
        GraphExecutor Make(int n, BufferPool? pool) => new(accelerator, new GraphCompiler(new OperatorRegistry(accelerator)).Compile(PlannedReuseGraph(n)), new Dictionary<string, Tensor>(), sharedPool: pool);
        bool saved = BufferPool.PlannedReuse;
        try
        {
            BufferPool.PlannedReuse = false;
            float[] wantBig, wantSmall;
            using (var r = Make(big, null)) wantBig = await RunOnce(r, big);
            using (var r = Make(small, null)) wantSmall = await RunOnce(r, small);

            BufferPool.PlannedReuse = true;
            using var pool = new BufferPool(accelerator);
            using var exBig = Make(big, pool);
            using var exSmall = Make(small, pool);
            void Check(float[] got, float[] want, string what)
            {
                for (int i = 0; i < got.Length; i++)
                    if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i]))
                        throw new Exception($"{what}: y[{i}] = {got[i]:R}, planning off gives {want[i]:R}");
            }
            long plans0 = BufferPool.PlannedReusePlans, dev0 = BufferPool.PlannedReuseDeviations;
            for (int run = 1; run <= 4; run++) Check(await RunOnce(exBig, big), wantBig, $"big run {run}");
            long slotsAfterFirst = pool.PlannedSlotBytes;
            for (int run = 1; run <= 5; run++)
            {
                Check(await RunOnce(exSmall, small), wantSmall, $"small run {run}");
                Check(await RunOnce(exBig, big), wantBig, $"alternating big run {run}");
            }
            long plans = BufferPool.PlannedReusePlans - plans0, devs = BufferPool.PlannedReuseDeviations - dev0, slotsAfterBoth = pool.PlannedSlotBytes;
            if (plans != 2 || devs != 0 || slotsAfterFirst == 0 || slotsAfterBoth != slotsAfterFirst)
                throw new Exception($"plans +{plans}, deviations +{devs}, slot bytes {slotsAfterFirst} after the first plan, {slotsAfterBoth} after both (expected 2 plans, 0 deviations, equal slot bytes)");
            var line = $"{accelerator.AcceleratorType}: two executors alternating bit-identical; 2 plans sharing {slotsAfterBoth / 1024} KiB of slots";
            Console.WriteLine("[PlannedReuse] " + line);
            return line;
        }
        finally { BufferPool.PlannedReuse = saved; }
    });

    /// <summary>
    /// A captured graph writes buffers that lie free in the pool between its replays (<see cref="BufferPool.Pin"/>). Another executor on that pool, run until it is ready for a plan, must not free them while the capture is
    /// alive: the plan is built, and the buffers it replaces freed, only after <see cref="BufferPool.Unpin"/>. Qwen3.5 on WebGPU failed on this: "used in submit while destroyed". Added 2026-12-23.
    /// </summary>
    [TestMethod]
    public async Task PlannedReuse_WaitsWhileACapturedGraphNeedsThePool() => await RunTest(async accelerator =>
    {
        if (!PlannedReuseEligibleFor(accelerator)) throw new UnsupportedTestException("no planned reuse on this backend");
        const int n = 1 << 16;
        using var xBuf = accelerator.Allocate1D(RandomFloats(n, seed: 17)); bool saved = BufferPool.PlannedReuse;
        async Task<float[]> RunOnce(GraphExecutor ex) => await (await ex.RunAsync(new Dictionary<string, Tensor> { ["x"] = new Tensor(xBuf.View, new[] { n }) }))["y"].Data.SubView(0, 4 * n).CopyToHostAsync();
        try
        {
            BufferPool.PlannedReuse = true;
            using var pool = new BufferPool(accelerator);
            using var ex = new GraphExecutor(accelerator, new GraphCompiler(new OperatorRegistry(accelerator)).Compile(PlannedReuseGraph(n)), new Dictionary<string, Tensor>(), sharedPool: pool);
            // the intermediates of a capture: rented, given back, and still written by its replays. The graph below takes the same sizes.
            var rented = new[] { n, n, 2 * n, 2 * n }.Select((size, i) => pool.Rent(new[] { size }, $"captured{i}")).ToArray();
            var captured = rented.Select(t => ((IContiguousArrayView)t.Data.BaseView).Buffer).ToArray(); foreach (var t in rented) pool.Return(t);
            long plans = BufferPool.PlannedReusePlans; float[]? want = null;
            async Task Runs(int count, string when)
            {
                for (int run = 1; run <= count; run++) { var got = await RunOnce(ex); want ??= got; if (!got.AsSpan().SequenceEqual(want)) throw new Exception($"{when}, run {run}: other values than the first run's"); }
            }
            pool.Pin();
            try { await Runs(6, "pinned"); }
            finally { pool.Unpin(); }
            int freed = captured.Count(b => b.IsDisposed); long early = BufferPool.PlannedReusePlans - plans;
            if (freed > 0 || early > 0) throw new Exception($"{freed} of {captured.Length} buffers of the captured graph were freed while it was alive, {early} plans built");
            await Runs(3, "unpinned"); freed = captured.Count(b => b.IsDisposed);
            if (BufferPool.PlannedReusePlans - plans != 1 || freed == 0) throw new Exception($"after the capture: {BufferPool.PlannedReusePlans - plans} plans built (1 is right), {freed} of the replaced buffers freed (this graph's plan replaces them all)");
        }
        finally { BufferPool.PlannedReuse = saved; }
    });

    /// <summary>
    /// <see cref="BufferPool.PlannedReuse"/>: a graph whose intermediates have three sizes and overlapping lifetimes (x -> a, b -> concat [2N] -> tanh ->
    /// concat with a still-live [2N] -> [4N] -> sigmoid, mul, add) runs eight times on one executor with planning on; every output must equal the output
    /// of the same graph with planning off, bit for bit, while (on the eligible backends: CUDA, OpenCL, CPU, Velocity) a plan is built and later runs take
    /// their rents from its slots with no deviation. Red-check: let overlapping lifetimes share a slot (BuildPlanLocked's overlap test) - the output
    /// changes. Added 2026-11-03.
    /// </summary>
    [TestMethod]
    public async Task PlannedReuse_RepeatedRuns_BitIdenticalAndPlanned() => await RunTest(async accelerator =>
    {
        const int n = 1 << 16;
        var rng = new Random(11);
        var xv = Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        ModelGraph MakeGraph() => PlannedReuseGraph(n);
        using var xBuf = accelerator.Allocate1D(xv);
        var inputs = new Dictionary<string, Tensor> { ["x"] = new Tensor(xBuf.View, new[] { n }) };
        async Task<float[]> RunOnce(GraphExecutor ex)
        {
            var outs = await ex.RunAsync(inputs);
            return await outs["y"].Data.SubView(0, 4 * n).CopyToHostAsync();
        }

        bool saved = BufferPool.PlannedReuse;
        try
        {
            BufferPool.PlannedReuse = false;
            float[] want;
            using (var reference = new GraphExecutor(accelerator, new GraphCompiler(new OperatorRegistry(accelerator)).Compile(MakeGraph()), new Dictionary<string, Tensor>()))
                want = await RunOnce(reference);

            BufferPool.PlannedReuse = true;
            long plans0 = BufferPool.PlannedReusePlans, rents0 = BufferPool.PlannedReuseRents, dev0 = BufferPool.PlannedReuseDeviations;
            using var ex = new GraphExecutor(accelerator, new GraphCompiler(new OperatorRegistry(accelerator)).Compile(MakeGraph()), new Dictionary<string, Tensor>());
            for (int run = 1; run <= 8; run++)
            {
                var got = await RunOnce(ex);
                for (int i = 0; i < got.Length; i++)
                    if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i]))
                        throw new Exception($"run {run}: y[{i}] = {got[i]:R}, planning off gives {want[i]:R} (plans +{BufferPool.PlannedReusePlans - plans0}, planned rents +{BufferPool.PlannedReuseRents - rents0})");
            }
            long plans = BufferPool.PlannedReusePlans - plans0, rents = BufferPool.PlannedReuseRents - rents0, devs = BufferPool.PlannedReuseDeviations - dev0;
            bool eligible = PlannedReuseEligibleFor(accelerator);
            if (eligible && (plans != 1 || rents == 0 || devs != 0))
                throw new Exception($"{accelerator.AcceleratorType}: expected one plan serving rents with no deviation; plans +{plans}, planned rents +{rents}, deviations +{devs}");
            if (!eligible && (plans != 0 || rents != 0))
                throw new Exception($"{accelerator.AcceleratorType} is not eligible but planned: plans +{plans}, planned rents +{rents}");
            var line = $"{accelerator.AcceleratorType}: 8 runs bit-identical; plans +{plans}, planned rents +{rents}, deviations +{devs}, slots {ex.Pool.PlannedSlotBytes / 1024} KiB";
            Console.WriteLine("[PlannedReuse] " + line);
            return line;
        }
        finally { BufferPool.PlannedReuse = saved; }
    });

    /// <summary>
    /// The first run of a model has no plan and used to hold every size's own peak: with a limit for what lies idle it holds less, computes the same bits, and the plan still comes and serves the later runs without a deviation.
    /// A chain of sizes that double, each used once, is the case the buckets are worst at. Eligible backends only (the others return buffers another way). Added 2026-12-30.
    /// </summary>
    [TestMethod]
    public async Task IdleLimit_FirstRunHoldsLess_SameBits_PlanStillComes() => await RunTest(async accelerator =>
    {
        if (!PlannedReuseEligibleFor(accelerator)) throw new UnsupportedTestException($"{accelerator.AcceleratorType} has no planned reuse");
        const int n = 70_000, steps = 6;   // no power of two: the largest buffers (17.9 MB) then take a finer size than 32 MB
        Dictionary<string, JsonElement> Axis0() => new() { ["axis"] = JsonSerializer.SerializeToElement(0) };
        var nodes = new List<GraphNode>(); string last = "x";
        for (int k = 0; k < steps; k++) { nodes.Add(N("Tanh", new[] { last }, new[] { $"t{k}" })); nodes.Add(N("Concat", new[] { $"t{k}", $"t{k}" }, new[] { $"c{k}" }, Axis0())); last = $"c{k}"; }
        nodes.Add(N("ReduceMean", new[] { last }, new[] { "m" }, new() { ["keepdims"] = JsonSerializer.SerializeToElement(1) })); nodes.Add(N("Add", new[] { "x", "m" }, new[] { "y" }));
        ModelGraph MakeGraph() => new() { Name = "idle_limit", Inputs = new() { new() { Name = "x", Shape = new[] { n } } }, Outputs = new() { new() { Name = "y", Shape = new[] { n } } }, Initializers = new(), Nodes = nodes };
        var rng = new Random(12);
        using var xBuf = accelerator.Allocate1D(Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray());
        var inputs = new Dictionary<string, Tensor> { ["x"] = new Tensor(xBuf.View, new[] { n }) };
        async Task<(float[][] Runs, long FirstPeak, long Trims, long Plans, long Deviations)> Go(long limit)
        {
            BufferPool.IdleLimitBytes = limit; long trims = BufferPool.IdleTrims, plans = BufferPool.PlannedReusePlans, dev = BufferPool.PlannedReuseDeviations, peak = 0; var runs = new float[6][];
            using var ex = new GraphExecutor(accelerator, new GraphCompiler(new OperatorRegistry(accelerator)).Compile(MakeGraph()), new Dictionary<string, Tensor>());
            for (int r = 0; r < runs.Length; r++)
            {
                if (r == 0) BufferPool.ResetPeaks();
                runs[r] = await (await ex.RunAsync(inputs))["y"].Data.SubView(0, n).CopyToHostAsync();
                if (r == 0) peak = BufferPool.PeakTotalBytes;
            }
            return (runs, peak, BufferPool.IdleTrims - trims, BufferPool.PlannedReusePlans - plans, BufferPool.PlannedReuseDeviations - dev);
        }
        var (savedLimit, savedPeaks) = (BufferPool.IdleLimitBytes, BufferPool.TrackPeaks);
        try
        {
            BufferPool.TrackPeaks = true;
            var without = await Go(0); var with = await Go(4L << 20);
            if (without.Trims != 0) throw new Exception($"a limit of 0 must turn it off, but it disposed {without.Trims} times");
            if (with.Trims == 0) throw new Exception("the limit never disposed anything: the test does not reach the case");
            for (int r = 0; r < with.Runs.Length; r++)
                for (int i = 0; i < n; i++)
                    if (BitConverter.SingleToInt32Bits(with.Runs[r][i]) != BitConverter.SingleToInt32Bits(without.Runs[0][i])) throw new Exception($"run {r + 1}: y[{i}] = {with.Runs[r][i]:R}, without the limit {without.Runs[0][i]:R}");
            if (with.FirstPeak >= without.FirstPeak * 0.6) throw new Exception($"the first run holds {with.FirstPeak:N0} bytes with the limit and {without.FirstPeak:N0} without: expected under 60 %");
            if (with.Plans != 1 || with.Deviations != 0) throw new Exception($"plans {with.Plans} (expected 1), deviations {with.Deviations} (expected 0)");
            var line = $"{accelerator.AcceleratorType}: first run {without.FirstPeak >> 20} -> {with.FirstPeak >> 20} MiB, disposed {with.Trims} times, 6 runs the same bits, one plan";
            Console.WriteLine("[IdleLimit] " + line); return line;
        }
        finally { (BufferPool.IdleLimitBytes, BufferPool.TrackPeaks) = (savedLimit, savedPeaks); }
    });

    /// <summary>
    /// The limit for idle buffers is on by default on WebGPU and nowhere else, and never in WebKit, where destroying buffers in the middle of a long run ends the page (SD-Turbo in Safari on a Mac, 2026-12-30). Run on that graph with WebKit said to
    /// be there, nothing is disposed. Added 2026-12-30.
    /// </summary>
    [TestMethod]
    public async Task IdleLimit_IsOffInWebKit() => await RunTest(async accelerator =>
    {
        var saved = (DeviceRoom.WebKit, BufferPool.IdleLimitBytes); bool gpu = accelerator.AcceleratorType == AcceleratorType.WebGPU;
        try
        {
            BufferPool.IdleLimitBytes = null; using var pool = new BufferPool(accelerator);
            DeviceRoom.WebKit = false; if (pool.IdleLimit != (gpu ? BufferPool.DefaultIdleLimitBytes : 0)) throw new Exception($"{accelerator.AcceleratorType}: the limit is {pool.IdleLimit:N0} outside of WebKit");
            DeviceRoom.WebKit = true; if (pool.IdleLimit != 0) throw new Exception($"{accelerator.AcceleratorType}: the limit is {pool.IdleLimit:N0} in WebKit");
            // 96 MB returned and idle, three times the limit
            var held = Enumerable.Range(0, 3).Select(i => pool.Rent(new[] { 8 << 20 }, "idle" + i)).ToList(); foreach (var tensor in held) pool.Return(tensor);
            if (pool.IdleOverLimit() || pool.TrimIdle() != 0) throw new Exception("idle buffers are disposed in WebKit");
            DeviceRoom.WebKit = false; if (pool.IdleOverLimit() != gpu) throw new Exception($"{accelerator.AcceleratorType}: 96 MB idle, over the limit: {pool.IdleOverLimit()}");
            await accelerator.SynchronizeAsync(); long freed = pool.TrimIdle(); if (freed > 0 != gpu) throw new Exception($"{accelerator.AcceleratorType}: {freed:N0} bytes disposed outside of WebKit");
            return $"{accelerator.AcceleratorType}: off in WebKit, outside {freed >> 20} MB disposed";
        }
        finally { (DeviceRoom.WebKit, BufferPool.IdleLimitBytes) = saved; }
    });
}
