using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // byte i of one expert's tensor: every (block, tensor, expert) differs from every other in most bytes
    private static byte ExpertByte(int block, int part, int expert, int i) => (byte)((i * 7 + 1) * (block * 48 + part * 16 + expert + 1) + (i >> 3) + part);

    private static int ExpertWord(int block, int part, int expert, int i) => (block * 3 + part + 1) * 1_000_003 * (expert + 1) + i;
    private static void ExpertSample(Index1D i, ArrayView1D<int, Stride1D.Dense> src, ArrayView1D<int, Stride1D.Dense> dst, int step) => dst[i] = src[src.IntLength - 1 - i * step];
    private static void ExpertBusy(Index1D i, ArrayView1D<float, Stride1D.Dense> a, int loops)
    {
        float v = a[i];
        for (int k = 0; k < loops; k++) v = v * 0.999f + 0.5f;
        a[i] = v;
    }

    /// <summary>A step of several tokens says how many of them picked each expert, and the store keeps the ones picked by most: also when the uploads run beside the kernels (CUDA).</summary>
    [TestMethod]
    public Task ExpertStore_StepOfSeveralTokens_KeepsWhatMostPicked() => RunTest(async accelerator =>
    {
        foreach (bool beside in new[] { false, true })
        {
            using var store = new ExpertStore(accelerator, 1, 8);
            foreach (var name in new[] { "first", "last" }) store.AddTensor(name, 0, 256);
            foreach (var name in new[] { "first", "last" }) store.Fill(name, new byte[8 * 256]);
            store.Open(4 * 512, 4);
            if (store.Slots != 4) throw new Exception($"{store.Slots} slots, expected 4");
            void Step(int tokens, int[] experts, params int[] uses)
            {
                store.NextToken(tokens);
                if (!beside) store.EnsureResident(0, experts, uses, tokens);
                else if (store.TryAdmitBeside(0, experts, "last", out _, uses, tokens)) { store.JoinFirstPart(); store.JoinLastPart(); }
            }
            bool Here(int expert) { try { store.OffsetOf("first", expert); return true; } catch (InvalidOperationException) { return false; } }
            Step(4, new[] { 0, 1, 2 }, 4, 1, 2);
            Step(1, new[] { 5 }, 1);                    // the free slot
            Step(1, new[] { 5, 6 }, 1, 1);              // expert 1 goes: one use; by age alone it would be expert 0
            string here = string.Join(", ", Enumerable.Range(0, 8).Where(Here));
            await accelerator.SynchronizeAsync();
            if (here != "0, 2, 5, 6") throw new Exception($"experts {here} are on the device, expected 0, 2, 5, 6{(beside ? " (uploads beside the kernels)" : "")}");
        }
    });

    /// <summary>
    /// CUDA: a step's missing experts are uploaded on a second stream while the default stream computes (<see cref="ExpertStore.TryAdmitBeside"/>). 2 blocks x 12
    /// experts of 1.5 MB, 5 slots, 40 steps of 3, and nothing waits on the host. Each step starts with a kernel that keeps the device busy, so an upload that does
    /// not wait for the kernels before it overwrites a slot they still have to read; every read takes the END of its tensor first, so a kernel that does not wait
    /// for its upload finds the slot's old bytes. From page-locked and from pageable host memory, that by the driver's copy and through the ring (<see cref="UploadRing"/>), whose slots come round again
    /// while the busy device has not read them. Then: experts of a step that never finished are uploaded again.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task ExpertStore_UploadsBesideTheKernels_EveryReadSeesItsExpert() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("uploads on a second stream: CUDA only");
        const int Blocks = 2, Experts = 12, Parts = 3, Steps = 40, PerStep = 3, SlotCount = 5, Words = 131072, Samples = 64, Stride = Words / Samples;
        static string Name(int b, int p) => $"blk.{b}.part{p}";
        var read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(ExpertSample);
        var busy = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int>(ExpertBusy);
        using var work = accelerator.Allocate1D<float>(1 << 20);
        using var result = accelerator.Allocate1D<int>(Steps * PerStep * Parts * Samples);
        foreach (var (from, pageable, driver) in new[] { ("page-locked", false, false), ("pageable, the driver copies", true, true), ("pageable through the ring", true, false) })
        {
            using var store = new ExpertStore(accelerator, Blocks, Experts, halfLifeTokens: 0.5) { Pageable = pageable, DriverCopies = driver };
            for (int b = 0; b < Blocks; b++) for (int p = 0; p < Parts; p++) store.AddTensor(Name(b, p), b, Words * 4L);
            var words = new int[Experts * Words];
            for (int b = 0; b < Blocks; b++)
                for (int p = 0; p < Parts; p++)
                {
                    for (int e = 0; e < Experts; e++) for (int i = 0; i < Words; i++) words[e * Words + i] = ExpertWord(b, p, e, i);
                    store.Fill(Name(b, p), System.Runtime.InteropServices.MemoryMarshal.AsBytes<int>(words));
                }
            store.Open(SlotCount * 3L * Words * 4, PerStep);
            if (store.PageLockedBytes != (pageable ? 0 : store.HostBytes)) throw new Exception($"{store.PageLockedBytes} of {store.HostBytes} host bytes are page-locked");

            var rng = new Random(31);
            var picks = new int[Steps][];
            int mixed = 0;
            for (int s = 0; s < Steps; s++)
            {
                picks[s] = Enumerable.Range(0, Experts - 1).OrderBy(_ => rng.Next()).Take(PerStep).ToArray();
                if (s >= Blocks && s % 3 != 0) picks[s] = picks[s - Blocks].Take(1).Concat(picks[s].Where(e => e != picks[s - Blocks][0])).Take(PerStep).ToArray();     // one that may be there
            }
            for (int s = 0; s < Steps; s++)
            {
                int b = s % Blocks;
                busy((int)work.Length, work.View, 4000);
                void Read(int k, int p) => read(Samples, store.View(Name(b, p), picks[s][k]).Cast<byte, int>(), result.View.SubView((long)((s * PerStep + k) * Parts + p) * Samples, Samples), Stride);
                bool beside = false; ReadOnlySpan<bool> missed = default;
                if (s % 7 == 6) store.EnsureResident(b, picks[s]);                       // as a prompt that the pool is too small for does: on the default stream
                else beside = store.TryAdmitBeside(b, picks[s], Name(b, Parts - 1), out missed);
                if (beside)
                {
                    int there = 0;
                    for (int k = 0; k < PerStep; k++) if (!missed[k]) { there++; for (int p = 0; p < Parts - 1; p++) Read(k, p); }
                    if (there > 0) mixed++;
                    store.JoinFirstPart();
                    for (int k = 0; k < PerStep; k++) if (missed[k]) for (int p = 0; p < Parts - 1; p++) Read(k, p);
                    store.JoinLastPart();
                }
                for (int k = 0; k < PerStep; k++) for (int p = beside ? Parts - 1 : 0; p < Parts; p++) Read(k, p);
                store.NextToken();
            }
            await accelerator.SynchronizeAsync();
            var got = await result.CopyToHostAsync<int>(0, result.Length);
            for (int s = 0; s < Steps; s++)
                for (int k = 0; k < PerStep; k++)
                    for (int p = 0; p < Parts; p++)
                        for (int i = 0; i < Samples; i++)
                        {
                            int have = got[((s * PerStep + k) * Parts + p) * Samples + i], want = ExpertWord(s % Blocks, p, picks[s][k], Words - 1 - i * Stride);
                            if (have != want) throw new Exception($"{from}, step {s}: block {s % Blocks} expert {picks[s][k]} tensor {p} word {Words - 1 - i * Stride} reads {have}, expected {want}");
                        }
            if (store.StepsBeside < Steps / 2 || mixed < 5) throw new Exception($"{store.StepsBeside} of {Steps} steps uploaded beside the kernels, {mixed} of them had an expert there: the picks do not exercise it");

            if (store.RingBytes != (pageable && !driver ? store.UploadedBytes : 0)) throw new Exception($"{from}: {store.RingBytes} of {store.UploadedBytes} bytes went through the ring");

            // a step that ends between the calls: what it asked for was never confirmed, so it is missing again
            var never = new[] { Experts - 1, picks[^1][0] };
            if (!store.TryAdmitBeside(1, never, Name(1, Parts - 1), out var first) || !first[0]) throw new Exception($"expert {never[0]} was never asked for, yet it is on the device");
            if (!store.TryAdmitBeside(1, never, Name(1, Parts - 1), out var again) || !again[0]) throw new Exception("the experts of a step that never finished count as resident");
            store.JoinFirstPart(); store.JoinLastPart();
            for (int p = 0; p < Parts; p++) read(Samples, store.View(Name(1, p), never[0]).Cast<byte, int>(), result.View.SubView((long)p * Samples, Samples), Stride);
            await accelerator.SynchronizeAsync();
            got = await result.CopyToHostAsync<int>(0, Parts * Samples);
            for (int p = 0; p < Parts; p++) for (int i = 0; i < Samples; i++)
                if (got[p * Samples + i] != ExpertWord(1, p, never[0], Words - 1 - i * Stride)) throw new Exception($"after an unfinished step: tensor {p}, sample {i} reads {got[p * Samples + i]}");
            Console.WriteLine($"[ExpertStore beside] {from}: {store.StepsBeside} steps, {mixed} with an expert there, {store.Hits} hits, {store.Misses} misses");
        }
    });

    private static void ExpertBytesToInt(Index1D i, ArrayView1D<byte, Stride1D.Dense> src, ArrayView1D<int, Stride1D.Dense> dst) => dst[i] = src[i];

    /// <summary>
    /// A prompt's walk through the blocks (<see cref="ExpertStore.BeginPrompt"/>): 4 blocks x 8 experts of 3 x 512 KB, 20 slots. Three rounds of 3 parts that pass each block together, the last round
    /// with few experts, then a prompt in one piece that needs most experts and one that needs few, and two that need most again; batches of 2. Nothing is synchronized before the end, and up to the last three long kernels keep the default stream
    /// behind. CUDA uploads on its second stream, the next block's experts already beside this block's kernels: a missing wait on either side shows as the slot's old or next bytes. A pass that never
    /// ended leaves nothing marked as resident that was not written.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task ExpertStore_PromptWalk_EveryReadSeesItsExpert() => await RunTest(async accelerator =>
    {
        const int Blocks = 4, Experts = 8, Parts = 3, Batch = 2, SlotCount = 20, Words = 131072, Samples = 64, Stride = Words / Samples;
        var rounds = new (int Turns, int First, int Later)[] { (3, 6, 4), (3, 7, 4), (3, 3, 2), (1, 7, 0), (1, 3, 0), (1, 3, 0), (1, 7, 0), (1, 7, 0) };     // parts that take turns, and how many experts the first and the later ones need
        const int Quiet = 5;                                          // from this round on no long kernel holds the reads back: one that does not wait for an expert sent ahead comes too early
        static string Name(int b, int p) => $"blk.{b}.part{p}";
        bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda;
        var read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(ExpertSample);
        var busy = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int>(ExpertBusy);
        using var work = accelerator.Allocate1D<float>(cuda ? 1 << 20 : 1 << 12);
        int reads = rounds.Sum(r => Blocks * (r.First + (r.Turns - 1) * r.Later));
        using var result = accelerator.Allocate1D<int>(reads * Parts * Samples);
        ExpertStore Filled(bool pageable, bool driver)
        {
            var filled = new ExpertStore(accelerator, Blocks, Experts) { Pageable = pageable, DriverCopies = driver };
            for (int b = 0; b < Blocks; b++) for (int p = 0; p < Parts; p++) filled.AddTensor(Name(b, p), b, Words * 4L);
            var words = new int[Experts * Words];
            for (int b = 0; b < Blocks; b++)
                for (int p = 0; p < Parts; p++)
                {
                    for (int e = 0; e < Experts; e++) for (int i = 0; i < Words; i++) words[e * Words + i] = ExpertWord(b, p, e, i);
                    filled.Fill(Name(b, p), System.Runtime.InteropServices.MemoryMarshal.AsBytes<int>(words));
                }
            filled.Open(SlotCount * 3L * Words * 4, Batch);
            return filled;
        }
        foreach (var (from, pageable, driver) in cuda ? new[] { ("page-locked", false, false), ("pageable, the driver copies", true, true), ("pageable through the ring", true, false) } : new[] { ("host memory", true, true) })
        {
            using var store = Filled(pageable, driver);

            var rng = new Random(77); var order = new List<(int Round, int Turn, int Block, int Expert)>(); int distinct = 0, uploads = 0;
            for (int round = 0; round < rounds.Length; round++)
            {
                var (turns, firstNeeds, laterNeed) = rounds[round];
                for (int b = 0; b < Blocks; b++)
                {
                    var asked = new HashSet<int>();
                    for (int turn = 0; turn < turns; turn++)
                    {
                        var need = Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).Take(turn == 0 ? firstNeeds : laterNeed).Order().ToArray();
                        asked.UnionWith(need);
                        if (turns > 1) store.BeginPart(turn, turns, again: round < 2, (turn + 1) * 100, turns * 100); else if (b == 0) store.NextToken(100);
                        if (!store.BeginPrompt(b, need, need.Select(e => 1 + e * 5).ToArray(), 100)) throw new Exception($"{need.Length} experts, {store.Slots} slots: refused");
                        for (int at = 0; at < need.Length; at += Batch)
                        {
                            int to = Math.Min(need.Length, at + Batch);
                            if (round < Quiet) busy((int)work.Length, work.View, cuda ? 4000 : 50);
                            store.PromptBatch(to);
                            for (int k = at; k < to; k++)
                            {
                                for (int p = 0; p < Parts; p++) read(Samples, store.View(Name(b, p), need[k]).Cast<byte, int>(), result.View.SubView(((long)order.Count * Parts + p) * Samples, Samples), Stride);
                                order.Add((round, turn, b, need[k]));
                            }
                        }
                        store.EndPrompt();
                    }
                    distinct += asked.Count;
                }
                if (turns > 1) store.EndParts();
                if (round == Quiet) uploads = (int)(store.UploadedBytes / (3L * Words * 4)); else if (round > Quiet) distinct -= Blocks * firstNeeds;     // counted for the rounds with turns and few experts
            }
            await accelerator.SynchronizeAsync();
            var got = await result.CopyToHostAsync<int>(0, result.Length);
            for (int n = 0; n < order.Count; n++)
                for (int p = 0; p < Parts; p++)
                    for (int i = 0; i < Samples; i++)
                    {
                        var (round, turn, b, e) = order[n]; int have = got[(n * Parts + p) * Samples + i], want = ExpertWord(b, p, e, Words - 1 - i * Stride);
                        if (have != want) throw new Exception($"{from}, round {round} block {b} part {turn} expert {e} tensor {p} sample {i}: {have:X8}, expected {want:X8}");
                    }
            if (cuda && !pageable && (store.SentAheadUsed < 10 || store.SentAhead == store.SentAheadUsed)) throw new Exception($"{store.SentAhead} experts sent ahead, {store.SentAheadUsed} of them needed: the test wants right and wrong ones");
            if (store.RingBytes != (cuda && pageable && !driver ? store.UploadedBytes : 0)) throw new Exception($"{from}: {store.RingBytes} of {store.UploadedBytes} bytes went through the ring");
            if (pageable && uploads > distinct * 9 / 10) throw new Exception($"{uploads} uploads for {distinct} experts, counted once for all parts of a round: the walk keeps too little");

            // a pass that an exception ended: its experts count as resident, but the last ones were never sent. A new store: here all of them are missing
            using var fresh = Filled(pageable, driver);
            fresh.BeginPrompt(1, new[] { 0, 1, 2, 3, 4, 5, 6, 7 }, new[] { 1, 1, 1, 1, 1, 1, 1, 1 }, 100);
            fresh.PromptBatch(2);
            fresh.EnsureResident(1, new[] { 0, 5, 6, 7 });
            for (int k = 0; k < 4; k++) read(Samples, fresh.View(Name(1, 2), new[] { 0, 5, 6, 7 }[k]).Cast<byte, int>(), result.View.SubView((long)k * Samples, Samples), Stride);
            await accelerator.SynchronizeAsync();
            got = await result.CopyToHostAsync<int>(0, 4 * Samples);
            for (int i = 0; i < got.Length; i++)
                if (got[i] != ExpertWord(1, 2, new[] { 0, 5, 6, 7 }[i / Samples], Words - 1 - i % Samples * Stride)) throw new Exception($"after a pass that did not end: expert {new[] { 0, 5, 6, 7 }[i / Samples]} sample {i % Samples} is {got[i]:X8}");
            Console.WriteLine($"[ExpertStore walk] {from}: {order.Count} reads of {distinct} experts, {uploads} uploads, {store.SentAhead} of them before they were asked for, {store.SentAheadUsed} right");
        }

        // the next pass of the prompt, a batch of a prompt without a walk, or a decode step, that finds its experts still on their way: its reads are launched right behind the EndPrompt that sent them, on an idle default
        // stream, the last one sent first. A new store, so all eight of the next block are missing.
        if (cuda) foreach (string who in new[] { "the prompt's next pass", "a batch", "a decode step" })
        {
            using var store = Filled(pageable: false, driver: false);
            var all = Enumerable.Range(0, Experts).ToArray(); var once = all.Select(_ => 1).ToArray();
            for (int now = 0; now < Blocks; now += 2)
            {
                int next = now + 1; bool[] late = Array.Empty<bool>(); long before = store.SentAhead;
                store.NextToken(100);
                store.BeginPrompt(now, all, once, 100); store.PromptBatch(Experts);
                await accelerator.SynchronizeAsync();
                store.EndPrompt();
                if (store.SentAhead != before + Experts) throw new Exception($"{store.SentAhead - before} experts of block {next} were sent ahead, the test needs all {Experts} on their way");
                if (who == "a batch") store.EnsureResident(next, all);
                else if (who != "a decode step") { store.BeginPrompt(next, all, once, 100); store.PromptBatch(Experts); }
                else if (store.TryAdmitBeside(next, all, Name(next, Parts - 1), out var onTheWay)) late = onTheWay.ToArray();
                void Read(int e, int part) => read(Samples, store.View(Name(next, part), e).Cast<byte, int>(), result.View.SubView((long)((now / 2 * Experts + e) * Parts + part) * Samples, Samples), Stride);
                if (late.Length > 0)
                {
                    for (int e = Experts - 1; e >= 0; e--) if (!late[e]) for (int part = 0; part < Parts; part++) Read(e, part);
                    store.JoinFirstPart();
                    for (int e = Experts - 1; e >= 0; e--) if (late[e]) for (int part = 0; part < Parts - 1; part++) Read(e, part);
                    store.JoinLastPart();
                    for (int e = Experts - 1; e >= 0; e--) if (late[e]) Read(e, Parts - 1);
                }
                else for (int e = Experts - 1; e >= 0; e--) for (int part = 0; part < Parts; part++) Read(e, part);
                if (who == "the prompt's next pass") store.EndPrompt();
            }
            await accelerator.SynchronizeAsync();
            var got = await result.CopyToHostAsync<int>(0, Blocks / 2 * Experts * Parts * Samples);
            for (int i = 0; i < got.Length; i++)
            {
                int part = i / Samples % Parts, e = i / (Parts * Samples) % Experts, next = i / (Experts * Parts * Samples) * 2 + 1, want = ExpertWord(next, part, e, Words - 1 - i % Samples * Stride);
                if (got[i] != want) throw new Exception($"{who} right after experts were sent ahead: block {next} expert {e} tensor {part} sample {i % Samples} is {got[i]:X8}, expected {want:X8}");
            }
        }
    });

    /// <summary>
    /// The MoE expert store with a pool far smaller than the expert count: 3 blocks x 16 experts, 3 tensors a block with per-block sizes, 6 slots, 48
    /// steps of 2 experts. Every step's kernels read the experts through <see cref="ExpertStore.View"/> into their own part of the result, and NOTHING
    /// waits between steps, so slots are overwritten while earlier kernels that read them are still queued. An upload that overtakes one of those
    /// kernels, an expert left out, a wrong slot or a wrong offset all show as wrong bytes. Read back once, at the end.
    /// </summary>
    [TestMethod]
    public async Task ExpertStore_EvictsUnderQueuedKernels_EveryReadSeesItsExpert() => await RunTest(async accelerator =>
    {
        const int Blocks = 3, Experts = 16, Parts = 3, Steps = 48, PerStep = 2, SlotCount = 6;
        int[,] sizes = { { 300, 300, 516 }, { 260, 260, 260 }, { 300, 300, 516 } };       // bytes of one expert's tensor, by block and tensor
        const int NeverPicked = Experts - 1;
        static string Name(int b, int p) => $"blk.{b}.part{p}";

        using var store = new ExpertStore(accelerator, Blocks, Experts);
        for (int b = 0; b < Blocks; b++) for (int p = 0; p < Parts; p++) store.AddTensor(Name(b, p), b, sizes[b, p]);
        for (int b = 0; b < Blocks; b++)
            for (int p = 0; p < Parts; p++)
            {
                int n = sizes[b, p];
                var file = new byte[Experts * n];
                for (int e = 0; e < Experts; e++) for (int i = 0; i < n; i++) file[e * n + i] = ExpertByte(b, p, e, i);
                await store.FillAsync(Name(b, p), new MemoryStream(file));
            }
        const long SlotBytes = 512 + 512 + 768;                                          // each tensor starts at a multiple of 256
        store.Open(SlotCount * SlotBytes + 100, PerStep);
        if (store.SlotBytes != SlotBytes || store.Slots != SlotCount) throw new Exception($"{store.Slots} slots of {store.SlotBytes} bytes, expected {SlotCount} of {SlotBytes}");

        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ExpertBytesToInt);
        const int Cell = 576;                                                            // ints per read, padded: result ranges start 256-byte aligned
        using var result = accelerator.Allocate1D<int>(Steps * PerStep * Parts * Cell);
        var rng = new Random(12);
        var picks = new (int Block, int[] Ids)[Steps];
        for (int s = 0; s < Steps; s++)
        {
            int b = s % Blocks, e0 = rng.Next(NeverPicked), e1 = (e0 + 1 + rng.Next(NeverPicked - 1)) % NeverPicked;
            picks[s] = (b, new[] { e0, e1 });
            store.EnsureResident(b, picks[s].Ids);
            for (int k = 0; k < PerStep; k++)
                for (int p = 0; p < Parts; p++)
                {
                    int n = sizes[b, p];
                    kernel(n, store.View(Name(b, p), picks[s].Ids[k]), result.View.SubView((long)((s * PerStep + k) * Parts + p) * Cell, n));
                }
            if (b == Blocks - 1) store.NextToken();
        }
        await accelerator.SynchronizeAsync();
        var got = await result.CopyToHostAsync<int>(0, result.Length);
        for (int s = 0; s < Steps; s++)
            for (int k = 0; k < PerStep; k++)
                for (int p = 0; p < Parts; p++)
                {
                    var (b, ids) = picks[s];
                    int at = ((s * PerStep + k) * Parts + p) * Cell;
                    for (int i = 0; i < sizes[b, p]; i++)
                        if (got[at + i] != ExpertByte(b, p, ids[k], i))
                            throw new Exception($"step {s}: block {b} expert {ids[k]} tensor {p} byte {i} reads {got[at + i]}, expected {ExpertByte(b, p, ids[k], i)}");
                }
        // the pool must have been too small, or no slot was ever overwritten and the test proves nothing
        if (store.Misses <= SlotCount * 4 || store.Hits == 0) throw new Exception($"{store.Misses} misses and {store.Hits} hits: the picks do not exercise eviction");
        if (accelerator.AcceleratorType == AcceleratorType.Cuda && store.PageLockedBytes != store.HostBytes)
            throw new Exception($"{store.PageLockedBytes} of {store.HostBytes} host bytes are page-locked");

        // an expert no step asked for is refused, not read from whatever its last slot holds now
        try { store.View(Name(0, 0), NeverPicked); }
        catch (InvalidOperationException) { return; }
        throw new Exception($"block 0 expert {NeverPicked} was never made resident, View returned a slot");
    });
}
