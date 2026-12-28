using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// ExpertRouter against a reference in double: which experts, in which order, their weights, and every int of the plan the expert products read. Expert counts below, at and above a group's
    /// threads; tokens whose logits have many equal values, also across the last place (the lower index wins), 0 and -0, and -infinity. Some blocks have experts that are not on the device: the
    /// step's first word must name the first such block, whichever order the blocks run in, and stay -1 when only experts are missing that nobody picked. A logit that is not a number stops the step.
    /// Working memory and results are filled with other values before, and what lies behind them must stay as it was.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task ExpertRouter_ChoosesAsTheHost() => RunTest(async accelerator =>
    {
        var router = new ExpertRouter(accelerator);
        if (!router.Supports(8, 2)) throw new UnsupportedTestException("no launch over several experts here: the host chooses");
        bool cpu = accelerator.AcceleratorType == AcceleratorType.CPU;
        const int Tail = 5, Filler = 0x5A5A5A5A; const float Scale = 1.25f;
        double worst = 0; int steps = 0;
        foreach (var (experts, topK, tokens, blocks) in cpu ? new[] { (6, 2, 2, 3), (70, 8, 1, 2) } : new[] { (8, 2, 1, 3), (32, 4, 3, 4), (64, 8, 1, 3), (256, 8, 1, 6), (256, 8, 8, 3), (300, 16, 2, 3), (512, 1, 1, 2), (5, 5, 2, 2) })
            foreach (string kind in new[] { "all there", "some missing", "missing but not picked", "not a number" })
            {
                string at = $"{topK} of {experts}, {tokens} tokens, {kind}"; var rng = new Random(experts * 31 + topK + tokens + kind.Length);
                var logits = new float[blocks][]; var picks = new int[blocks][]; var weights = new double[blocks][];
                for (int b = 0; b < blocks; b++)
                {
                    logits[b] = new float[tokens * experts]; picks[b] = new int[tokens * topK]; weights[b] = new double[tokens * topK];
                    for (int t = 0; t < tokens; t++)
                    {
                        var own = logits[b].AsSpan(t * experts, experts);
                        for (int e = 0; e < experts; e++)
                            own[e] = ((b + t) % 3) switch { 0 => (float)(rng.NextDouble() * 24 - 12), 1 => rng.Next(-6, 3) * 0.5f, _ => rng.Next(4) switch { 0 => 0f, 1 => -0f, 2 => float.NegativeInfinity, _ => -1e-3f * rng.Next(3) } };
                        own[rng.Next(experts)] = 2f;                                                                  // never only -infinity
                        var row = own.ToArray(); var chosen = Enumerable.Range(0, experts).OrderByDescending(e => (double)row[e]).ThenBy(e => e).Take(topK).ToArray();
                        double largest = row[chosen[0]], sum = chosen.Sum(e => Math.Exp(row[e] - largest)); Array.Sort(chosen);
                        for (int i = 0; i < topK; i++) { picks[b][t * topK + i] = chosen[i]; weights[b][t * topK + i] = Math.Exp(row[chosen[i]] - largest) / sum * Scale; }
                    }
                }
                // where gate, up and down of each expert lie; -1 three times: not on the device
                var places = Enumerable.Range(0, ExpertRouter.PlaceInts(blocks, experts)).Select(_ => rng.Next(1, 1 << 30)).ToArray(); int firstMissing = -1;
                void Remove(int b, int e) => places.AsSpan((b * experts + e) * ExpertRouter.PlacesOfExpert, ExpertRouter.PlacesOfExpert).Fill(-1);
                if (kind == "some missing") for (int b = blocks - 1; b >= 1; b -= 1 + b % 2) { Remove(b, picks[b][rng.Next(picks[b].Length)]); firstMissing = b; }
                if (kind == "missing but not picked") for (int b = 0; b < blocks; b++) foreach (int e in Enumerable.Range(0, experts).Except(picks[b]).Take(3)) Remove(b, e);
                int nanBlock = kind == "not a number" ? blocks - 1 : -1, nanToken = tokens - 1;
                if (nanBlock >= 0) { logits[nanBlock][nanToken * experts + rng.Next(experts)] = float.NaN; firstMissing = nanBlock; }

                int pairs = tokens * topK, planInts = (FusedDequantMatMul.ExpertDownPlanInts + FusedDequantMatMul.ExpertGateUpPlanInts) * pairs, stepInts = ExpertRouter.StepInts(blocks, tokens, topK);
                using var placeBuf = accelerator.Allocate1D(places);
                using var stepBuf = accelerator.Allocate1D(Enumerable.Repeat((uint)Filler, stepInts + Tail).Select((v, i) => i == 0 ? ExpertRouter.NothingMissing : v).ToArray());
                foreach (int b in Enumerable.Range(0, blocks).OrderBy(b => (b * 2 + 1) % (blocks + 1)))                // not in the order of the blocks
                {
                    using var logitBuf = accelerator.Allocate1D(logits[b]);
                    using var planBuf = accelerator.Allocate1D(Enumerable.Repeat(Filler, planInts + Tail).ToArray());
                    router.Route(logitBuf.View, placeBuf.View, stepBuf.View, planBuf.View, b, tokens, experts, topK, Scale);
                    var plan = await planBuf.CopyToHostAsync<int>(); steps++;
                    for (int i = planInts; i < plan.Length; i++) if (plan[i] != Filler) throw new Exception($"{at}, block {b}: int {i} behind the plan of {planInts} was written");
                    for (int p = 0; p < pairs; p++)
                    {
                        if (b == nanBlock && p / topK == nanToken) continue;                                            // not a number: nothing of this token is used
                        int place = (b * experts + picks[b][p]) * ExpertRouter.PlacesOfExpert;
                        int gate = Math.Max(places[place], 0), up = Math.Max(places[place + 1], 0), down = Math.Max(places[place + 2], 0);
                        // down: place, weight, row of act; then gate, up, row of x, factor (FusedDequantMatMul.ExpertDownPlanInts, ExpertGateUpPlanInts)
                        int[] got = { plan[p], plan[2 * pairs + p], plan[3 * pairs + p], plan[4 * pairs + p], plan[5 * pairs + p], plan[6 * pairs + p] }, want = { down, p, gate, up, p / topK, BitConverter.SingleToInt32Bits(1f) };
                        if (!got.SequenceEqual(want)) throw new Exception($"{at}, block {b}, pair {p}: down, row, gate, up, token, factor = {string.Join(", ", got)}, expected {string.Join(", ", want)}");
                        worst = Math.Max(worst, Math.Abs(BitConverter.Int32BitsToSingle(plan[pairs + p]) - weights[b][p]));
                    }
                }
                var step = await stepBuf.CopyToHostAsync<uint>();
                if ((int)step[0] != firstMissing) throw new Exception($"{at}: the step stops at block {(int)step[0]}, expected {firstMissing}");
                for (int i = stepInts; i < step.Length; i++) if (step[i] != Filler) throw new Exception($"{at}: int {i} behind the step was written");
                for (int b = 0; b < blocks; b++)
                    for (int t = 0; t < tokens; t++)
                    {
                        var row = step.AsSpan(ExpertRouter.StepAt(b, t, tokens, topK), 2 * topK); bool nan = b == nanBlock && t == nanToken;
                        for (int i = 0; i < topK; i++)
                        {
                            int want = nan ? -1 : picks[b][t * topK + i];
                            if ((int)row[i] != want) throw new Exception($"{at}, block {b}, token {t}: expert {i} is {(int)row[i]}, expected {want}");
                            if (!nan) worst = Math.Max(worst, Math.Abs(BitConverter.UInt32BitsToSingle(row[topK + i]) - weights[b][t * topK + i]));
                        }
                    }
            }
        Console.WriteLine($"[ExpertRouter] {accelerator.AcceleratorType}: {steps} blocks, largest error of a weight {worst:E1}");
        if (!(worst < 1.5e-6)) throw new Exception($"a weight is off by {worst:E2}");
    });

    /// <summary>
    /// An expert that left the pool and came back into another slot, with the device's table of places still at the old one: the router finds nothing missing and sends the products to the old slot, where another expert is by then.
    /// No count shows that. <see cref="ExpertRouting.SettleAsync"/> has to refuse the step; after <see cref="ExpertRouting.Update"/> the same step is right.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public Task ExpertRouter_AStepWithAnOldTable_IsRefused() => RunTest(async accelerator =>
    {
        const int Experts = 4, Bytes = 512;
        if (!new ExpertRouter(accelerator).Supports(Experts, 1)) throw new UnsupportedTestException("no launch over several experts here: the host chooses");
        string[] names = { "gate0", "up0", "down0" };
        using var store = new ExpertStore(accelerator, 1, Experts);
        foreach (var name in names) store.AddTensor(name, 0, Bytes);
        for (int i = 0; i < names.Length; i++) store.Fill(names[i], Enumerable.Range(0, Experts * Bytes).Select(k => (byte)(k / Bytes * 16 + i)).ToArray());
        store.Open(2 * names.Length * Bytes, 1); if (store.Slots != 2) throw new Exception($"{store.Slots} slots, this test needs 2");
        using var routing = new ExpertRouting(accelerator, new[] { names }, Experts, 1, 1); using var logits = accelerator.Allocate1D(new[] { 5f, 1f, 2f, 3f });      // the token picks expert 0
        async Task<(int Missing, long Down)> Route()
        {
            routing.Router.Route(logits.View, routing.Places, routing.Step, routing.Plan, 0, 1, Experts, 1, 1f); await accelerator.SynchronizeAsync();
            return ((int)(await routing.Step.SubView(0, 1).CopyToHostAsync())[0], (await routing.Plan.SubView(0, 1).CopyToHostAsync())[0] * (long)FusedDequantMatMul.ExpertUnit);
        }
        store.NextToken(1); store.EnsureResident(0, new[] { 0 }, new[] { 1 }); routing.Update(store); long before = store.OffsetOf("down0", 0);
        var fresh = await Route(); if (fresh != (-1, before)) throw new Exception($"the first step: {fresh}, expected nothing missing and place {before}");
        if (await routing.SettleAsync(store, 0, 1, 1) != -1) throw new Exception("the first step stopped");
        // other prompts run: until expert 0 is on the device again, but not where it was
        var rng = new Random(3); int moves = 0;
        while (!store.IsOnDevice(0, 0) || store.OffsetOf("down0", 0) == before)
        {
            if (++moves > 500) throw new Exception("expert 0 always came back into its old slot, this proves nothing");
            store.NextToken(1); store.EnsureResident(0, new[] { rng.Next(Experts) }, new[] { 1 });
        }
        await accelerator.SynchronizeAsync(); long now = store.OffsetOf("down0", 0);
        var old = await Route(); if (old != (-1, before)) throw new Exception($"with the old table: {old}, expected nothing missing and the old place {before}");
        bool refused = false; try { await routing.SettleAsync(store, 0, 1, 1); } catch (InvalidOperationException) { refused = true; }
        if (!refused) throw new Exception($"a step was accepted that read expert 0 at {before}; it is at {now}");
        routing.Update(store); var right = await Route(); if (right != (-1, now)) throw new Exception($"with the new table: {right}, expected nothing missing and place {now}");
        if (await routing.SettleAsync(store, 0, 1, 1) != -1) throw new Exception("the step with the new table stopped");
        Console.WriteLine($"[ExpertRouter] {accelerator.AcceleratorType}: expert 0 moved from {before} to {now} after {moves} steps; the step with the old table was refused");
    });

    private static void AddScaledTo(Index1D i, ArrayView1D<float, Stride1D.Dense> fresh, ArrayView1D<float, Stride1D.Dense> before, ArrayView1D<float, Stride1D.Dense> x, float scale) => x[i] = fresh[i] + scale * before[i];

    /// <summary>
    /// The MoE operator with its experts chosen on the device (<see cref="ExpertRouting"/>) against the host's choice, over steps of one and of several tokens through blocks that feed each other. Two
    /// ways: every block asks, or the whole step runs ahead and is settled afterwards, going on from the block that missed an expert - with an input that depends on the blocks before, so a wrong plan
    /// that was not repaired would be seen in the last block. All experts on the device, and a store that holds a few more than one block needs: there the device's choices must lead to exactly the
    /// hits and uploads the host's lead to. The outputs differ only by the rounding of the weights.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task MoE_ChosenOnTheDevice_MatchesTheHost() => ChosenOnTheDevice(looped: false);
    /// <summary>The same for a model that goes through some of its blocks several times (Inkling-2-Mini): every pass is a block of its own for the router, and all of them share the store's experts of the one block.</summary>
    [TestMethod(Timeout = 600000)]
    public Task MoE_ChosenOnTheDevice_LoopedBlocks_MatchTheHost() => ChosenOnTheDevice(looped: true);
    private Task ChosenOnTheDevice(bool looped) => RunTest(async accelerator =>
    {
        bool cpu = accelerator.AcceleratorType == AcceleratorType.CPU;
        if (!new ExpertRouter(accelerator).Supports(8, 2)) throw new UnsupportedTestException("no launch over several experts here: the host chooses");
        int nEmbd = 512, nFf = 256, nExpert = cpu ? 6 : 20, topK = cpu ? 2 : 4, matrix = nEmbd * nFf, blocks = cpu ? 2 : 4;
        int[] visits = !looped ? Enumerable.Range(0, blocks).ToArray() : cpu ? new[] { 0, 1, 1 } : new[] { 0, 1, 2, 1, 2, 3 }; int passes = visits.Length;
        int[] steps = cpu ? new[] { 1, 2, 1 } : new[] { 1, 1, 3, 1, MoEOperator.FewTokens, 2, 1, 1 };
        var mix = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(AddScaledTo);
        var report = new List<string>();
        foreach (var (gateUp, downType) in cpu || looped ? new[] { (GGMLType.Q4_K, GGMLType.Q6_K) } : new[] { (GGMLType.Q4_K, GGMLType.Q6_K), (GGMLType.IQ3_XXS, GGMLType.IQ3_S), (GGMLType.IQ2_XXS, GGMLType.Q3_K) })
        {
            var rng = new Random(700 + (int)gateUp); var types = new Dictionary<string, GGMLType>(); var file = new Dictionary<string, byte[]>();
            for (int b = 0; b < blocks; b++)
                foreach (var (part, type) in new[] { ("gate", gateUp), ("up", gateUp), ("down", downType) }) { types[$"{part}{b}"] = type; file[$"{part}{b}"] = MakeBlocks(type, nExpert * matrix, rng); }
            float[] Values(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();
            var fresh = steps.Select(T => Enumerable.Range(0, passes).Select(_ => Values(T * nEmbd, 2e-3f)).ToArray()).ToArray();
            using var none = accelerator.Allocate1D<float>(4);
            var routers = Enumerable.Range(0, blocks).Select(_ => accelerator.Allocate1D(Values(nExpert * nEmbd, 100f))).ToArray();
            var resident = file.ToDictionary(f => f.Key, f => AllocatePadded(accelerator, f.Value));
            float feed = 0f;                                                                                          // how much of a block's output goes into the next one's input
            try
            {
                async Task<(List<float[]> Outputs, long Hits, long Misses, int Stops)> Run(bool stored, bool routed, bool ahead)
                {
                    using var store = stored ? new ExpertStore(accelerator, blocks, nExpert) : null;
                    if (store != null)
                    {
                        foreach (var (name, bytes) in file) store.AddTensor(name, name[^1] - '0', bytes.Length / nExpert);
                        foreach (var (name, bytes) in file) store.Fill(name, bytes);
                        store.Open((nExpert + 3) * new[] { "gate0", "up0", "down0" }.Sum(n => (file[n].Length / nExpert + 255L) / 256 * 256), topK);
                    }
                    using var routing = routed ? new ExpertRouting(accelerator, visits.Select(b => new[] { $"gate{b}", $"up{b}", $"down{b}" }).ToArray(), nExpert, topK, MoEOperator.FewTokens) { Ahead = ahead } : null;
                    using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = types, Experts = store, Routing = routing };
                    using var moe = new MoEOperator(registry);
                    if (moe.DispatchDependsOnData == ahead) throw new Exception($"ahead: {ahead}, but the launches are said to depend on data: {moe.DispatchDependsOnData}");      // whether a step can be recorded
                    var pool = new BufferPool(accelerator); var outputs = new List<float[]>(); int stops = 0;
                    try
                    {
                        for (int s = 0; s < steps.Length; s++)
                        {
                            int T = steps[s], n = T * nEmbd;
                            var given = fresh[s].Select(f => accelerator.Allocate1D(f)).ToArray(); var x = given.Select(_ => accelerator.Allocate1D<float>(n)).ToArray(); var y = given.Select(_ => accelerator.Allocate1D<float>(n)).ToArray();
                            try
                            {
                                async Task Block(int v)
                                {
                                    int b = visits[v]; mix((Index1D)n, given[v].View, v == 0 ? given[1].View : y[v - 1].View, x[v].View, v == 0 ? 0f : feed);
                                    var blank = new Tensor(none.View, new[] { 1, 4 }, "blank");
                                    await moe.ExecuteAsync(new OnnxOpContext
                                    {
                                        Inputs = new Tensor[] { new(x[v].View, new[] { T, nEmbd }, "x"), new(routers[b].View, new[] { nExpert, nEmbd }, $"router{b}"), null!, blank, null!, blank, null!, blank, null! },
                                        Outputs = new[] { new Tensor(y[v].View, new[] { T, nEmbd }, "out") },
                                        Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["w_scale"] = 1.25f, ["act"] = "silu", ["visit"] = looped ? (long)v : -1L },
                                        Pool = pool, InputNames = new[] { "x", $"router{b}", "", $"gate{b}", "", $"up{b}", "", $"down{b}", "" }, Registry = registry,
                                        QuantizedWeights = store != null ? null : resident.ToDictionary(r => r.Key, r => (ArrayView1D<byte, Stride1D.Dense>)r.Value.View),
                                    });
                                    if (moe.LastRoute != (routed ? "routed" : "one-launch")) throw new Exception($"{gateUp} / {downType}, {T} tokens: ran {moe.LastRoute}");
                                }
                                for (int v = 0; v < passes; v++) await Block(v);
                                if (ahead)
                                    for (int first = 0, stop; (stop = await routing!.SettleAsync(store, first, passes, T)) >= 0; first = stop + 1)
                                    {
                                        stops++;
                                        for (int v = stop; v < passes; v++) await Block(v);
                                    }
                                await accelerator.SynchronizeAsync();
                                foreach (var o in y) outputs.Add(await o.CopyToHostAsync<float>());
                            }
                            finally { await accelerator.SynchronizeAsync(); foreach (var buffer in given.Concat(x).Concat(y)) buffer.Dispose(); }
                        }
                        return (outputs, store?.Hits ?? 0, store?.Misses ?? 0, stops);
                    }
                    finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
                }

                double largest = (await Run(false, false, false)).Outputs.Max(o => o.Max(v => Math.Abs((double)v)));
                feed = (float)(2e-3 / largest);
                foreach (bool stored in looped ? new[] { true } : new[] { false, true })
                {
                    var host = await Run(stored, false, false); double top = host.Outputs.Max(o => o.Max(v => Math.Abs((double)v)));
                    foreach (bool ahead in new[] { false, true })
                    {
                        var got = await Run(stored, true, ahead); double worst = 0;
                        string what = $"{gateUp} / {downType}, {(stored ? "store" : "all on the device")}, {(ahead ? "ahead" : "every block asks")}";
                        for (int o = 0; o < got.Outputs.Count; o++)
                            for (int i = 0; i < got.Outputs[o].Length; i++)
                            {
                                double off = Math.Abs((double)got.Outputs[o][i] - host.Outputs[o][i]) / top;
                                if (!(off < 1e-5)) throw new Exception($"{what}: step {o / passes}, block {o % passes}, value {i} is {got.Outputs[o][i]:G9}, with the host's choice {host.Outputs[o][i]:G9} (largest {top:G4})");
                                worst = Math.Max(worst, off);
                            }
                        if (got.Hits != host.Hits || got.Misses != host.Misses) throw new Exception($"{what}: {got.Hits} hits and {got.Misses} uploads, with the host's choice {host.Hits} and {host.Misses}");
                        if (stored && ahead && (got.Stops < steps.Length / 2 || got.Stops > steps.Length * passes)) throw new Exception($"{what}: the steps stopped {got.Stops} times");
                        if (!stored && got.Stops != 0) throw new Exception($"{what}: a step stopped although no expert can be missing");
                        report.Add($"{what}: worst {worst:E1}" + (stored ? $", {got.Misses} uploads, {got.Stops} stops" : ""));
                    }
                }
            }
            finally { foreach (var r in routers) r.Dispose(); foreach (var r in resident.Values) r.Dispose(); }
        }
        Console.WriteLine($"[MoE on the device] {steps.Length} steps of {string.Join(", ", steps)} tokens, {blocks} blocks. {string.Join("; ", report)}");
    });
}
