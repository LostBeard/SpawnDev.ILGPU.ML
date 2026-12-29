using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A pool in two parts begins from a list of popular experts (<see cref="ExpertSlotPolicy.StartFrom"/>): every part ends with the best of its own blocks, free slots go first, what is not among the best leaves although it was used a
    /// moment ago, what is stays where it is, an expert with 0 never comes, and the most popular come first over both parts. A stop halfway leaves a valid pool. Afterwards the least popular one leaves first, and one use counts more than the list.
    /// </summary>
    [TestMethod]
    public Task ExpertSlotPolicy_StartFromAList_HoldsTheMostPopular()
    {
        const int Blocks = 3, Experts = 8;
        // blocks 0 and 1 share a part of 5 slots, block 2 has one of 3
        ExpertSlotPolicy Pool() => new(Experts, new[] { 0, 0, 1 }, new[] { 5, 3 }); int Key(int b, int e) => b * Experts + e;
        var list = new byte[Blocks * Experts];
        foreach (var (b, e, v) in new[] { (0, 1, 250), (0, 2, 90), (0, 5, 90), (1, 0, 200), (1, 3, 120), (1, 4, 40), (1, 6, 3), (2, 7, 255), (2, 1, 100) }) list[Key(b, e)] = (byte)v;
        int[] best = { Key(0, 1), Key(1, 0), Key(1, 3), Key(0, 5), Key(0, 2) };                 // of part 0. Part 1 has only two experts with a value
        int[] Here(ExpertSlotPolicy p) => Enumerable.Range(0, list.Length).Where(k => p.SlotOf(k / Experts, k % Experts) >= 0).ToArray();
        void Same(string what, IEnumerable<int> got, IEnumerable<int> want) { if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(" ", got)}, expected {string.Join(" ", want)}"); }
        var slots = new int[4]; var missed = new bool[4];

        var empty = Pool(); var plan = empty.StartFrom(list);
        Same("into an empty pool come", plan.Select(x => x.Comes), new[] { Key(2, 7), Key(0, 1), Key(1, 0), Key(1, 3), Key(2, 1), Key(0, 5), Key(0, 2) }); Same("and leave", plan.Select(x => x.Leaves), Enumerable.Repeat(-1, 7));

        var pool = Pool(); pool.NextToken(50);
        for (int i = 0; i < 9; i++) pool.Admit(0, new[] { 1, 3 }, slots, missed);              // 1 is among the best, 3 is not on the list
        int stays = pool.SlotOf(0, 1); pool.Admit(1, new[] { 4 }, slots, missed); pool.Admit(2, new[] { 0, 2, 5 }, slots, missed); pool.TakeMoved();
        plan = pool.StartFrom(list); long asked = pool.Hits + pool.Misses;
        Same("come", plan.Select(x => x.Comes), new[] { Key(2, 7), Key(1, 0), Key(1, 3), Key(2, 1), Key(0, 5), Key(0, 2) });
        Same("leave", plan.Select(x => x.Leaves), new[] { Key(2, 0), -1, -1, Key(2, 2), Key(0, 3), Key(1, 4) });
        var given = new HashSet<int>();
        for (int i = 0; i < plan.Length; i++)
        {
            int s = pool.Exchange(plan[i]); if (!given.Add(s) || s == stays || pool.SlotOf(plan[i].Comes / Experts, plan[i].Comes % Experts) != s) throw new Exception($"expert {plan[i].Comes} was given slot {s}");
            if (i == 2) Same("after half of it", Here(pool), new[] { Key(0, 1), Key(0, 3), Key(1, 0), Key(1, 3), Key(1, 4), Key(2, 2), Key(2, 5), Key(2, 7) });
        }
        Same("at the end", Here(pool), best.Concat(new[] { Key(2, 1), Key(2, 5), Key(2, 7) }).Order());
        Same("moved", pool.TakeMoved().Order(), plan.SelectMany(x => new[] { x.Comes, x.Leaves }).Where(k => k >= 0).Order());
        if (pool.SlotOf(0, 1) != stays || pool.Hits + pool.Misses != asked) throw new Exception($"the expert that stays is in slot {pool.SlotOf(0, 1)}, was in {stays}; {pool.Hits + pool.Misses - asked} hits or misses for experts nobody asked for");
        if (pool.StartFrom(list).Length != 0) throw new Exception("a second start from the same list wants to move something");

        // the list on top of what was used: an expert off the list (as those of a block for drafts) stays with two uses against a popular one that counts one and a half, goes with one, and the list counts once until the clock moves
        var mixed = new ExpertSlotPolicy(1, 8, 3); var top = new byte[8]; top[1] = 255; top[2] = 128; top[3] = 40; int[] In(ExpertSlotPolicy p) => Enumerable.Range(0, 8).Where(e => p.SlotOf(0, e) >= 0).ToArray();
        mixed.Admit(0, new[] { 6, 7 }, slots, missed); mixed.Admit(0, new[] { 6 }, slots, missed); mixed.Admit(0, new[] { 6 }, slots, missed); foreach (var x in mixed.StartFrom(top, 3)) mixed.Exchange(x);
        Same("on top of what was used", In(mixed), new[] { 1, 2, 6 }); if (mixed.StartFrom(top, 3).Length != 0) throw new Exception("the list counted twice"); mixed.NextToken(); mixed.Admit(0, new[] { 3 }, slots, missed); Same("the next use", In(mixed), new[] { 1, 3, 6 });
        foreach (var x in mixed.StartFrom(top)) mixed.Exchange(x); Same("and forgotten", In(mixed), new[] { 1, 2, 3 });

        // equal values: the lower (block, expert) leaves first. Then block 0's expert 5, which one use now makes worth more than the most popular one
        pool.Admit(0, new[] { 5 }, slots, missed);
        foreach (var (comes, goes) in new[] { (7, Key(0, 2)), (5, Key(1, 3)), (2, Key(1, 0)), (1, Key(0, 1)) })
        {
            var before = Here(pool); pool.Admit(1, new[] { comes }, slots, missed);
            Same("for a new expert leaves", before.Except(Here(pool)), new[] { goes });
        }
        try { pool.StartFrom(new byte[list.Length - 1]); } catch (ArgumentException) { return Task.CompletedTask; }
        throw new Exception("a list of another size was taken");
    }

    /// <summary>
    /// The list in the library for Qwen4-35B-A3B (<see cref="ExpertPopularity"/>) on a real text that it was not made from (the C# text of <see cref="ExpertSlotPolicy_RealTrace_MatchesTheSimulator"/>), with a pool of 5,660 experts, 7 GB: it must save at
    /// least three of ten blocks with a missing expert in the first 50 tokens (measured: 1,385 -> 887; a list of plain texts alone, 819, knew no chat prompt, see <see cref="ExpertPopularity_Qwen4List_KnowsTheChatPrompt"/>). It is found by the name in the file, however that is written, and a model it does not fit gets none.
    /// </summary>
    [TestMethod]
    public async Task ExpertPopularity_Qwen4List_SavesStopsOnAnotherText()
    {
        const int T = 50, L = 40, K = 8, Experts = 256;
        var list = ExpertPopularity.Of("Qwen4-35B-A3B", L, Experts) ?? throw new Exception("no list for Qwen4-35B-A3B");
        if (list.Length != L * Experts || list.Max() != 255 || Enumerable.Range(0, L).Any(b => list.Skip(b * Experts).Take(Experts).Distinct().Count() < 32)) throw new Exception("this is no list of popular experts");
        if (ExpertPopularity.Of("qwen4 35b_a3b Instruct", L + 1, Experts) is not { } wide || !wide.AsSpan(0, list.Length).SequenceEqual(list) || wide.Skip(list.Length).Any(v => v != 0)) throw new Exception("with a block for drafts");
        if (ExpertPopularity.Of("Qwen3-30B-A3B", 48, 128) != null || ExpertPopularity.Of("Qwen4-35B-A3B", L, 128) != null || ExpertPopularity.Of("Qwen4-35B-A3B", 3, Experts) != null || ExpertPopularity.Of("unnamed", L, Experts) != null) throw new Exception("a list for a model it does not fit");

        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var trace = await http.GetByteArrayAsync("test-models/qwen4-routing-250x40x8.bin");
        int Stops(bool filled)
        {
            var policy = new ExpertSlotPolicy(L, Experts, 5660); var ids = new int[K]; var slots = new int[K]; var missed = new bool[K]; int stops = 0;
            if (filled) foreach (var x in policy.StartFrom(list)) policy.Exchange(x);
            for (int t = 0; t < T; t++)
            {
                for (int l = 0; l < L; l++) { for (int i = 0; i < K; i++) ids[i] = trace[(t * L + l) * K + i]; if (policy.Admit(l, ids, slots, missed) > 0) stops++; }
                policy.NextToken();
            }
            return stops;
        }
        int without = Stops(false), with = Stops(true); Console.WriteLine($"[ExpertPopularity] blocks with a missing expert in {T} tokens: {without} from an empty pool, {with} with the list");
        if (without != 1385 || with > 0.7 * without) throw new Exception($"{without} blocks with a missing expert from an empty pool (expected 1385), {with} with the list");
    }

    /// <summary>
    /// What a chat waits for before the first word: the experts its prompt needs and the pool lacks, about 1.5 ms each in Chrome. A list made of plain texts only knew nothing of the chat format every prompt begins with, and the first word came
    /// LATER with it than without. On the recorded prompt of a short conversation the list was not made from (33 tokens, 2,753 experts), 5,660 slots filled from the list lacked 1,003 with that list and lack 358 with this one: at most a quarter.
    /// </summary>
    [TestMethod]
    public async Task ExpertPopularity_Qwen4List_KnowsTheChatPrompt()
    {
        const int Prompt = 33, L = 40, K = 8, Experts = 256;
        var list = ExpertPopularity.Of("Qwen4-35B-A3B", L, Experts) ?? throw new Exception("no list for Qwen4-35B-A3B");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var trace = await http.GetByteArrayAsync("test-models/qwen4-routing-chat-49x40x8.bin");
        var policy = new ExpertSlotPolicy(L, Experts, 5660); foreach (var x in policy.StartFrom(list)) policy.Exchange(x);
        var needed = new HashSet<(int Block, int Expert)>(); for (int t = 0; t < Prompt; t++) for (int l = 0; l < L; l++) for (int i = 0; i < K; i++) needed.Add((l, trace[(t * L + l) * K + i]));
        int missing = needed.Count(x => policy.SlotOf(x.Block, x.Expert) < 0); Console.WriteLine($"[ExpertPopularity] a chat's first prompt needs {needed.Count} experts, {missing} are not in the pool");
        if (needed.Count != 2753 || missing > needed.Count / 4) throw new Exception($"{missing} of {needed.Count} experts (expected 2753) of a chat's first prompt are not in the pool");
    }

    /// <summary>
    /// <see cref="ExpertStore.BringPopularAsync"/>: after a warm-up the pool holds the popular experts, each with its own bytes, whether the experts are in host memory or in the file. A stop is obeyed between two experts, an expert that cannot be
    /// read has no slot afterwards, the next call goes on, and without a list nothing happens.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ExpertStore_BringsPopularExperts() => await RunTest(async accelerator =>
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
        // the six most popular, in this order, and one more
        var popular = new (int Block, int Expert)[] { (0, 1), (1, 2), (0, 4), (1, 3), (0, 9), (1, 11), (1, 12) }; var list = new byte[Blocks * Experts];
        for (int i = 0; i < popular.Length; i++) list[popular[i].Block * Experts + popular[i].Expert] = (byte)(250 - 20 * i);
        foreach (bool inFile in new[] { false, true })
        {
            string where = inFile ? "in the file" : "in host memory";
            using var stream = new LateRangesStream(file.ToArray()); var model = new GGUFModel { SourceStream = stream, DataStartOffset = Start, Tensors = tensors.ToArray() };
            using var store = new ExpertStore(accelerator, Blocks, Experts);
            for (int b = 0; b < Blocks; b++) for (int p = 0; p < Parts; p++) store.AddTensor(Name(b, p), b, sizes[p]);
            foreach (var t in tensors)
                if (inFile) store.LeaveInFile(t.Name, model); else store.Fill(t.Name, file.GetRange(Start + (int)t.DataOffset, (int)(t.Dimensions[0] * Experts)).ToArray());
            store.Open(Slots * (256 + 512 + 768), 2);
            if (store.Slots != Slots || store.FromFile != inFile) throw new Exception($"{store.Slots} slots, in the file: {store.FromFile}");
            string There() => string.Join(" ", Enumerable.Range(0, Blocks * Experts).Where(k => store.IsOnDevice(k / Experts, k % Experts)).Select(k => $"{k / Experts}.{k % Experts}"));
            void Expect(string what, int got, int want, string there) { if (got != want || There() != there) throw new Exception($"{where}, {what}: {got} brought, expected {want}; on the device {There()}, expected {there}"); }

            // the warm-up: five experts, one of them popular
            await store.EnsureResidentAsync(0, new[] { 4, 7 }); await store.EnsureResidentAsync(1, new[] { 0, 5 }); store.NextToken(); await store.EnsureResidentAsync(0, new[] { 4, 8 });
            Expect("without a list", await store.BringPopularAsync(), 0, "0.4 0.7 0.8 1.0 1.5");
            store.Popularity = list;
            using (var stop = new CancellationTokenSource()) { stop.Cancel(); Expect("stopped before it began", await store.BringPopularAsync(stop.Token), 0, "0.4 0.7 0.8 1.0 1.5"); }
            if (inFile)
            {
                // a stop while the second expert is read: two are there. Then the next one cannot be read
                using var stop = new CancellationTokenSource(); int from = stream.Calls; stream.OnCall = call => { if (call == from + 2) stop.Cancel(); };
                int n = await store.BringPopularAsync(stop.Token); stream.OnCall = null; Expect("stopped while the second was read", n, 2, "0.1 0.4 0.8 1.0 1.2 1.5");
                stream.FailAt = stream.Calls + 1; bool failed = false;
                try { await store.BringPopularAsync(); } catch (IOException) { failed = true; }
                Expect($"the next could not be read (reported: {failed})", failed ? 0 : -1, 0, "0.1 0.4 0.8 1.2 1.5");      // 1.0 made room: 0.8 was used later
            }
            long misses = store.Misses, hits = store.Hits;
            Expect("to the end", await store.BringPopularAsync(), inFile ? 3 : 5, "0.1 0.4 0.9 1.2 1.3 1.11"); Expect("once more", await store.BringPopularAsync(), 0, "0.1 0.4 0.9 1.2 1.3 1.11");
            await store.EnsureResidentAsync(0, new[] { 1, 4 }); await store.EnsureResidentAsync(1, new[] { 2, 3 }); await store.EnsureResidentAsync(0, new[] { 9 }); await store.EnsureResidentAsync(1, new[] { 11 });
            if (store.Misses != misses || store.Hits != hits + 6) throw new Exception($"{where}: the next steps had {store.Misses - misses} misses and {store.Hits - hits} hits");

            using var result = accelerator.Allocate1D<int>(Slots * Parts * Cell);
            for (int n = 0; n < Slots; n++) for (int p = 0; p < Parts; p++) kernel(sizes[p], store.View(Name(popular[n].Block, p), popular[n].Expert), result.View.SubView((long)(n * Parts + p) * Cell, sizes[p]));
            await accelerator.SynchronizeAsync();
            var got = await result.CopyToHostAsync<int>(0, result.Length);
            for (int n = 0; n < Slots; n++)
                for (int p = 0; p < Parts; p++)
                    for (int i = 0; i < sizes[p]; i++)
                        if (got[(n * Parts + p) * Cell + i] != ExpertByte(popular[n].Block, p, popular[n].Expert, i)) throw new Exception($"{where}: block {popular[n].Block} expert {popular[n].Expert} tensor {p} byte {i} is {got[(n * Parts + p) * Cell + i]}, expected {ExpertByte(popular[n].Block, p, popular[n].Expert, i)}");
        }
    });
}
