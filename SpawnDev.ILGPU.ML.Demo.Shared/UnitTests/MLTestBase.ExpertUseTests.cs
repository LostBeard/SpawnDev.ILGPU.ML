using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The slow use count of <see cref="ExpertSlotPolicy"/> from one visit to the next: it is saved as the decayed sum of the uses, comes back unchanged, fills the free slots with the experts used most (every part its own blocks'), counts
    /// no hit or miss, and decides what leaves when an expert nobody used takes a slot. Counts of another length are refused, and what is no positive number is left out.
    /// </summary>
    [TestMethod]
    public Task ExpertSlotPolicy_SlowCounts_ComeBackAtTheNextVisit()
    {
        const int Blocks = 3, Experts = 8, Tokens = 40; const double Slow = 64;
        ExpertSlotPolicy Pool(double weight = 1) => new(Experts, new[] { 0, 0, 1 }, new[] { 4, 2 }, 8, Slow, weight);
        var slots = new int[1]; var missed = new bool[1]; var want = new double[Blocks * Experts];
        // (block, expert, used every so many tokens): part 0 has 4 slots for five of them, part 1 has 2 for three
        var used = new[] { (0, 1, 1), (0, 4, 2), (1, 4, 3), (1, 0, 4), (0, 6, 9), (2, 7, 1), (2, 6, 2), (2, 3, 5) };
        var first = Pool();
        for (int t = 0; t < Tokens; t++)
        {
            foreach (var (b, e, every) in used) if (t % every == 0) { first.Admit(b, new[] { e }, slots, missed); want[b * Experts + e] += Math.Pow(2, (t - Tokens) / Slow); }
            first.NextToken();
        }
        var saved = first.SlowCounts();
        for (int k = 0; k < want.Length; k++) if (Math.Abs(saved[k] - want[k]) > 1e-5 * want[k]) throw new Exception($"block {k / Experts} expert {k % Experts}: slow count {saved[k]}, expected {want[k]}");

        var next = Pool(); next.AddSlowCounts(saved);
        if (!next.SlowCounts().AsSpan().SequenceEqual(saved)) throw new Exception("the counts changed on their way through a visit");
        var order = Enumerable.Range(0, want.Length).Where(k => want[k] > 0).OrderByDescending(k => want[k]).ToArray(); var absent = next.MostUsedAbsent();
        if (!absent.SequenceEqual(order)) throw new Exception($"most used: {string.Join(" ", absent)}, expected {string.Join(" ", order)}");
        var brought = new List<int>(); var given = new HashSet<int>();
        foreach (int k in absent) if (next.TryTakeFree(k / Experts, k % Experts, out int s)) { brought.Add(k); if (!given.Add(s) || next.SlotOf(k / Experts, k % Experts) != s) throw new Exception($"expert {k}: slot {s}"); }
        var expected = order.Where(k => k / Experts < 2).Take(4).Concat(order.Where(k => k / Experts == 2).Take(2)).Order().ToArray();
        if (!brought.Order().SequenceEqual(expected)) throw new Exception($"in the free slots: {string.Join(" ", brought.Order())}, expected {string.Join(" ", expected)}");
        if (next.Hits + next.Misses != 0) throw new Exception($"{next.Hits} hits and {next.Misses} misses for experts nobody asked for");
        if (next.TryTakeFree(0, 6, out _) || next.TryTakeFree(0, 1, out _)) throw new Exception("a slot was given although none is free, or to an expert that has one");

        // an expert nobody used takes the slot of the least used one of its part, and the most used one is a hit
        int least = order.Where(k => k / Experts < 2).Take(4).Last();
        if (next.Admit(1, new[] { 7 }, slots, missed) != 1 || next.SlotOf(least / Experts, least % Experts) >= 0 || next.Admit(0, new[] { 1 }, slots, missed) != 0)
            throw new Exception($"after a miss in a full pool block {least / Experts} expert {least % Experts}, used least, has slot {next.SlotOf(least / Experts, least % Experts)}, and the most used one has {next.SlotOf(0, 1)}");

        // counts that come when their experts have slots already decide too: all four were used once, at the same time
        var there = Pool(); foreach (int k in order.Where(k => k / Experts < 2).Take(4)) there.Admit(k / Experts, new[] { k % Experts }, slots, missed);
        there.AddSlowCounts(saved); there.Admit(1, new[] { 7 }, slots, missed);
        if (there.SlotOf(least / Experts, least % Experts) >= 0) throw new Exception($"block {least / Experts} expert {least % Experts}, used least in the visit before, stayed; block 0 expert 1, used most, has slot {there.SlotOf(0, 1)}");

        if (Pool(0) is var fastOnly) { fastOnly.AddSlowCounts(saved); if (fastOnly.MostUsedAbsent().Length != 0) throw new Exception("a slow count with weight 0 decides"); }
        bool refused = false; try { Pool().AddSlowCounts(saved.AsSpan(1)); } catch (ArgumentException) { refused = true; }
        if (!refused) throw new Exception("counts of another model were taken");
        var odd = (float[])saved.Clone(); odd[1] = float.NaN; odd[4] = -3; odd[12] = float.PositiveInfinity; var careful = Pool(); careful.AddSlowCounts(odd);
        if (!careful.MostUsedAbsent().SequenceEqual(order.Where(k => k is not (1 or 4 or 12)))) throw new Exception($"with three damaged counts: {string.Join(" ", careful.MostUsedAbsent())}");
        return Task.CompletedTask;
    }

    /// <summary>
    /// <see cref="ExpertStore.BringUsedAsync"/>: what a visit used (<see cref="ExpertStore.SaveUse"/>) is on the device at the next one before anybody asks, with its own bytes, whether the experts are in host memory or in the file. A stop
    /// is obeyed between two experts, an expert that cannot be read has no slot afterwards, a full pool takes no more, and a file that is damaged or from another model changes nothing.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ExpertStore_BringsBackWhatWasUsed() => await RunTest(async accelerator =>
    {
        const int Blocks = 2, Experts = 16, Parts = 3, Start = 96, Cell = 576, Slots = 6; int[] sizes = { 256, 300, 516 };
        static string Name(int b, int p) => $"blk.{b}.part{p}";
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ExpertBytesToInt);
        var file = new List<byte>(Enumerable.Repeat((byte)0xEE, Start)); var tensors = new List<GGUFTensorInfo>();
        for (int p = 0; p < Parts; p++)
            for (int b = 0; b < Blocks; b++)
            {
                while (file.Count % 32 != 0) file.Add(0xEE);
                tensors.Add(new GGUFTensorInfo { Name = Name(b, p), Dimensions = new long[] { sizes[p], Experts }, Type = GGMLType.I8, DataOffset = (ulong)(file.Count - Start) });
                for (int e = 0; e < Experts; e++) for (int i = 0; i < sizes[p]; i++) file.Add(ExpertByte(b, p, e, i));
            }
        // (block, expert, tokens that use it): seven experts for six slots
        var used = new[] { (0, 1, 8), (1, 2, 7), (0, 4, 5), (1, 3, 4), (0, 9, 3), (1, 11, 2), (1, 12, 1) };
        foreach (bool inFile in new[] { false, true })
        {
            using var stream = new LateRangesStream(file.ToArray()); var model = new GGUFModel { SourceStream = stream, DataStartOffset = Start, Tensors = tensors.ToArray() };
            ExpertStore Visit()
            {
                var s = new ExpertStore(accelerator, Blocks, Experts);
                for (int b = 0; b < Blocks; b++) for (int p = 0; p < Parts; p++) s.AddTensor(Name(b, p), b, sizes[p]);
                foreach (var t in tensors)
                    if (inFile) s.LeaveInFile(t.Name, model); else s.Fill(t.Name, file.GetRange(Start + (int)t.DataOffset, (int)(t.Dimensions[0] * Experts)).ToArray());
                s.Open(Slots * (256 + 512 + 768), 4);
                if (s.Slots != Slots || s.FromFile != inFile) throw new Exception($"{s.Slots} slots, in the file: {s.FromFile}");
                return s;
            }
            string There(ExpertStore s) => string.Join(" ", used.Where(u => s.IsOnDevice(u.Item1, u.Item2)).Select(u => $"{u.Item1}.{u.Item2}"));
            byte[] saved;
            using (var before = Visit())
            {
                for (int t = 0; t < 8; t++)
                {
                    for (int b = 0; b < Blocks; b++) if (used.Where(u => u.Item1 == b && u.Item3 > t).Select(u => u.Item2).ToArray() is { Length: > 0 } ids) await before.EnsureResidentAsync(b, ids);
                    before.NextToken();
                }
                saved = before.SaveUse();
                await accelerator.SynchronizeAsync();
            }
            string where = inFile ? "in the file" : "in host memory";
            using var store = Visit();
            var other = (byte[])saved.Clone(); other[8]++; var damaged = (byte[])saved.Clone(); damaged[0]++;
            if (store.LoadUse(other) || store.LoadUse(damaged) || store.LoadUse(saved.AsSpan(0, saved.Length - 4)) || store.LoadUse(default) || await store.BringUsedAsync() != 0) throw new Exception($"{where}: something else than this model's counts was taken");
            if (!store.LoadUse(saved)) throw new Exception($"{where}: the saved counts were refused");
            using (var stop = new CancellationTokenSource()) { stop.Cancel(); if (await store.BringUsedAsync(stop.Token) != 0 || There(store) != "") throw new Exception($"{where}: a filling that was stopped before it began brought {There(store)}"); }
            if (inFile)
            {
                // a stop while the second expert is read: two are there. Then the next one cannot be read
                using var stop = new CancellationTokenSource(); int from = stream.Calls; stream.OnCall = call => { if (call == from + 2) stop.Cancel(); };
                int n = await store.BringUsedAsync(stop.Token); stream.OnCall = null;
                if (n != 2 || There(store) != "0.1 1.2") throw new Exception($"stopped while the second expert was read: {n} brought, on the device {There(store)}");
                stream.FailAt = stream.Calls + 1; bool failed = false;
                try { await store.BringUsedAsync(); } catch (IOException) { failed = true; }
                if (!failed || There(store) != "0.1 1.2") throw new Exception($"an expert that could not be read (reported: {failed}): on the device {There(store)}");
            }
            int brought = await store.BringUsedAsync(); string there = There(store);
            if (brought != (inFile ? 4 : 6) || there != "0.1 1.2 0.4 1.3 0.9 1.11") throw new Exception($"{where}: {brought} brought, on the device {there}");
            if (await store.BringUsedAsync() != 0 || store.Misses != 0) throw new Exception($"{where}: a full pool took more, or {store.Misses} misses were counted");

            await store.EnsureResidentAsync(0, new[] { 1, 4, 9 }); await store.EnsureResidentAsync(1, new[] { 2, 3, 11 });
            if (store.Misses != 0 || store.Hits != 6) throw new Exception($"{where}: the next step had {store.Misses} misses and {store.Hits} hits");
            using var result = accelerator.Allocate1D<int>(Slots * Parts * Cell);
            for (int n = 0; n < Slots; n++) for (int p = 0; p < Parts; p++) kernel(sizes[p], store.View(Name(used[n].Item1, p), used[n].Item2), result.View.SubView((long)(n * Parts + p) * Cell, sizes[p]));
            await accelerator.SynchronizeAsync();
            var got = await result.CopyToHostAsync<int>(0, result.Length);
            for (int n = 0; n < Slots; n++)
                for (int p = 0; p < Parts; p++)
                    for (int i = 0; i < sizes[p]; i++)
                        if (got[(n * Parts + p) * Cell + i] != ExpertByte(used[n].Item1, p, used[n].Item2, i)) throw new Exception($"{where}: block {used[n].Item1} expert {used[n].Item2} tensor {p} byte {i} is {got[(n * Parts + p) * Cell + i]}, expected {ExpertByte(used[n].Item1, p, used[n].Item2, i)}");
        }
    });
}
