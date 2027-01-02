using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Kernels;
using Uint8Array = SpawnDev.SpawnJS.JSObjects.Uint8Array;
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
    /// How a pool is divided (<see cref="ExpertStore.Divide"/>), with the expert sizes of Qwen4-35B UD-Q2_K_XL: every block has one part, with slots of its own experts' size; no part is larger than a device
    /// buffer; every block brings the same number of slots; hardly a byte is left over; and there is room for a quarter more experts than with one slot size. Too little memory for that, or one size: one part.
    /// </summary>
    [TestMethod]
    public Task ExpertStore_Divide_SlotsFitTheirBlocks()
    {
        const int Experts = 256; const long Buffer = 1984L << 20;
        var sizes = Enumerable.Range(0, 41).Select(b => b == 40 ? 1_769_472L : b % 5 < 3 && b < 40 ? 1_253_376L : 1_359_872L).ToArray();
        foreach (long gb in new[] { 3, 4, 6, 8, 12, 14 })
        {
            long bytes = gb << 30; var parts = ExpertStore.Divide(sizes, Experts, bytes, Buffer, 8);
            string all = $"{gb} GB: {string.Join(", ", parts.Select(p => $"{p.Slots} x {p.SlotBytes} for {p.Blocks.Length}"))}";
            if (!parts.SelectMany(p => p.Blocks).Order().SequenceEqual(Enumerable.Range(0, sizes.Length))) throw new Exception($"{all}: not every block has one part");
            foreach (var p in parts)
            {
                if (p.Blocks.Any(b => sizes[b] != p.SlotBytes)) throw new Exception($"{all}: a slot of {p.SlotBytes} bytes for experts of another size");
                if (p.SlotBytes * p.Slots > Buffer || p.Slots < 8 || p.Slots > Experts * p.Blocks.Length || Math.Abs(p.Slots / (double)p.Blocks.Length - Math.Min(Experts, bytes / (double)sizes.Sum())) > 1) throw new Exception($"{all}: {p.Slots} slots for {p.Blocks.Length} blocks");
            }
            long used = parts.Sum(p => p.SlotBytes * p.Slots), most = Math.Min(bytes, sizes.Sum() * Experts); int slots = parts.Sum(p => p.Slots);
            if (used > bytes || used < most - parts.Length * 2 * sizes.Max()) throw new Exception($"{all}: {used} of {most} bytes used");
            if (gb is > 4 and < 12 && slots < 1.25 * (bytes / sizes.Max())) throw new Exception($"{all}: {slots} experts, with one slot size {bytes / sizes.Max()}");
            if (gb == 8 && parts.Where(p => p.SlotBytes == 1_253_376).Any(p => p.Blocks.Zip(p.Blocks.Skip(1)).Any(x => x.First / 5 == x.Second / 5 && x.Second == x.First + 1))) throw new Exception($"{all}: neighbours share a buffer although there are several");
        }
        void One(string what, long[] sizes, long bytes, long maxBuffer, int least, params (int Blocks, long SlotBytes, int Slots)[] want)
        {
            var got = ExpertStore.Divide(sizes, 16, bytes, maxBuffer, least).Select(p => (p.Blocks.Length, p.SlotBytes, p.Slots)).ToArray();
            if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(", ", got)}, expected {string.Join(", ", want)}");
        }
        One("one size", new[] { 512L, 512, 512 }, 512 * 7 + 100, 1 << 20, 2, (3, 512, 7));
        One("two sizes", new[] { 512L, 256, 512 }, 512 * 20, 1 << 20, 2, (2, 512, 16), (1, 256, 8));
        One("two sizes, one of them raised to what a step needs", new[] { 512L, 256, 512 }, 512 * 6 + 256 * 4, 1 << 20, 4, (2, 512, 6), (1, 256, 4));
        One("too small for two sizes", new[] { 512L, 256, 512 }, 512 * 2 + 100, 1 << 20, 2, (3, 512, 2));
        One("a block without experts here", new[] { 512L, 0, 512 }, 512 * 100, 1 << 20, 2, (2, 512, 32));
        One("two buffers", new[] { 512L, 512, 512 }, 512 * 9, 512 * 6, 2, (2, 512, 6), (1, 512, 3));
        One("less than a step needs", new[] { 512L, 512 }, 512, 1 << 20, 2);
        return Task.CompletedTask;
    }

    /// <summary>A model file read in ranges, as a browser's cached file: the answers come late and out of order, call number <see cref="FailAt"/> fails, and from call <see cref="ClosedFrom"/> on it cannot read ranges any more (a file
    /// that is closed for a delete). On the desktop there are no JS arrays: it never can, and its bytes are read one range after another.</summary>
    private sealed class LateRangesStream(byte[] file) : MemoryStream(file, writable: false), IRangeReadStream
    {
        public int Calls, FailAt = -1, ClosedFrom = int.MaxValue;
        public Action<int>? OnCall;
        public Task<Uint8Array?> ReadRangesAsync(long[] offsets, int count, CancellationToken cancellationToken = default) => ReadRangesAsync(offsets, Array.ConvertAll(offsets, _ => count), cancellationToken);
        public async Task<Uint8Array?> ReadRangesAsync(long[] offsets, int[] counts, CancellationToken cancellationToken = default)
        {
            int call = ++Calls; OnCall?.Invoke(call);
            await Task.Delay(call * 7 % 5, cancellationToken);
            if (call == FailAt) throw new IOException("the test's file cannot be read now");
            if (call >= ClosedFrom || !OperatingSystem.IsBrowser()) return null;
            var all = new byte[counts.Sum()]; int done = 0;
            for (int i = 0; i < offsets.Length; i++) { file.AsSpan((int)offsets[i], counts[i]).CopyTo(all.AsSpan(done)); done += counts[i]; }
            return new Uint8Array(all);
        }
    }

    /// <summary>
    /// Experts that stay in the model's file (<see cref="ExpertStore.LeaveInFile"/>), read when a step needs them. 3 blocks x 16 experts of 3 tensors, a pool for 6: 48 steps of 2 experts, nothing waits for the kernels, so slots are
    /// written while earlier kernels that read them are queued. Then prompts that walk through the blocks in batches, with a pool for 40. Every sixth step's reading fails once: its experts must not count as being there. After
    /// step 36 the file reads no ranges any more. Every read's bytes are compared at the end.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ExpertStore_ExpertsInTheFile_EveryReadSeesItsExpert() => await RunTest(async accelerator =>
    {
        const int Blocks = 3, Experts = 16, Parts = 3, Start = 96, Cell = 576;
        static string Name(int b, int p) => $"blk.{b}.part{p}";
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ExpertBytesToInt);
        foreach (bool prompts in new[] { false, true })
        {
            // in a slot a tensor starts at a multiple of 256: of (256, 300, 516) the first two touch, of (256, 256, 516) all three, of (300, 300, 516) none
            int[,] sizes = prompts ? new[,] { { 256, 300, 516 }, { 256, 300, 516 }, { 256, 300, 516 } } : new[,] { { 300, 300, 516 }, { 256, 256, 516 }, { 300, 300, 516 } };
            var file = new List<byte>(Enumerable.Repeat((byte)0xEE, Start)); var tensors = new List<GGUFTensorInfo>();
            for (int p = 0; p < Parts; p++)
                for (int b = 0; b < Blocks; b++)
                {
                    while (file.Count % 32 != 0) file.Add(0xEE);
                    tensors.Add(new GGUFTensorInfo { Name = Name(b, p), Dimensions = new long[] { sizes[b, p], Experts }, Type = GGMLType.I8, DataOffset = (ulong)(file.Count - Start) });
                    for (int e = 0; e < Experts; e++) for (int i = 0; i < sizes[b, p]; i++) file.Add(ExpertByte(b, p, e, i));
                }
            using var stream = new LateRangesStream(file.ToArray());
            var model = new GGUFModel { SourceStream = stream, DataStartOffset = Start, Tensors = tensors.ToArray() };
            using var store = new ExpertStore(accelerator, Blocks, Experts);
            for (int b = 0; b < Blocks; b++) for (int p = 0; p < Parts; p++) store.AddTensor(Name(b, p), b, sizes[b, p]);
            for (int b = 0; b < Blocks; b++) for (int p = 0; p < Parts; p++) store.LeaveInFile(Name(b, p), model);
            store.Open(prompts ? 40 * 1536 : 6 * 1792, 2);
            if (!store.FromFile || store.HostBytes != 0) throw new Exception($"{store.HostBytes} bytes in host memory");
            try { store.EnsureResident(0, new[] { 1 }); throw new Exception("a step that does not wait was accepted"); } catch (InvalidOperationException) { }

            var order = new List<(int Block, int Expert)>(); int failed = 0;
            using var result = accelerator.Allocate1D<int>(140 * Parts * Cell);
            void Read(int b, int e)
            {
                for (int p = 0; p < Parts; p++) kernel(sizes[b, p], store.View(Name(b, p), e), result.View.SubView((long)(order.Count * Parts + p) * Cell, sizes[b, p]));
                order.Add((b, e));
            }
            // the step's read fails when wanted, of a prompt the second one; the caller tries again
            async Task Again(bool fail, Func<Task> step)
            {
                stream.FailAt = fail ? stream.Calls + (prompts ? 2 : 1) : -1;
                try { await step(); } catch (IOException) { failed++; await step(); }
            }
            var rng = new Random(21);
            if (!prompts)
                for (int s = 0; s < 48; s++)
                {
                    int b = s % Blocks; var ids = Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).Take(2).ToArray();
                    if (s == 36) stream.ClosedFrom = stream.Calls + 1;
                    await Again(s % 6 == 5, () => store.EnsureResidentAsync(b, ids));
                    foreach (int e in ids) Read(b, e);
                    if (b == Blocks - 1) store.NextToken();
                }
            else
                for (int round = 0; round < 3; round++)
                {
                    store.NextToken(100);
                    for (int b = 0; b < Blocks; b++)
                    {
                        var need = Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).Take(14).Order().ToArray();
                        await Again((round * Blocks + b) % 4 == 0, async () =>
                        {
                            int was = order.Count;
                            if (!store.BeginPrompt(b, need, need.Select(_ => 1).ToArray(), 100)) throw new Exception("no walk with 40 slots for 48 experts");
                            for (int at = 0; at < need.Length; at += 5)
                            {
                                try { await store.PromptBatchAsync(Math.Min(need.Length, at + 5)); }
                                catch (IOException) { order.RemoveRange(was, order.Count - was); throw; }
                                foreach (int e in need.Skip(at).Take(5)) Read(b, e);
                            }
                            store.EndPrompt();
                        });
                    }
                }
            await accelerator.SynchronizeAsync();
            var got = await result.CopyToHostAsync<int>(0, order.Count * Parts * Cell);
            for (int n = 0; n < order.Count; n++)
                for (int p = 0; p < Parts; p++)
                {
                    var (b, e) = order[n];
                    for (int i = 0; i < sizes[b, p]; i++)
                        if (got[(n * Parts + p) * Cell + i] != ExpertByte(b, p, e, i)) throw new Exception($"{(prompts ? "prompt" : "steps")}, read {n}: block {b} expert {e} tensor {p} byte {i} is {got[(n * Parts + p) * Cell + i]}, expected {ExpertByte(b, p, e, i)}");
                }
            int different = order.Distinct().Count();
            if (store.Misses <= different || failed < 2) throw new Exception($"{store.Misses} misses for {different} experts, {failed} failed reads: the picks do not exercise it");
        }
    });

    /// <summary>A prompt walks through a block (<see cref="ExpertStore.BeginPrompt"/>) when all experts of the block have a place in its part of the pool, and those of the next block too if it uses the same part.</summary>
    [TestMethod]
    public Task ExpertStore_PromptWalk_NeedsRoomForWholeBlocks() => RunTest(async accelerator =>
    {
        foreach (var (slots, perBuffer, walks) in new[] { (16, 16, true), (15, 16, false), (16, 8, true), (15, 8, false) })          // two blocks of 8 experts, in one buffer or in one each; the last: the second block has 7 slots
        {
            using var store = new ExpertStore(accelerator, 2, 8);
            for (int b = 0; b < 2; b++) { store.AddTensor($"first{b}", b, 256); store.AddTensor($"last{b}", b, 256); }
            for (int b = 0; b < 2; b++) { store.Fill($"first{b}", new byte[8 * 256]); store.Fill($"last{b}", new byte[8 * 256]); }
            ExpertStore.MaxPartBytes = perBuffer * 512;
            try { store.Open(slots * 512, 4); } finally { ExpertStore.MaxPartBytes = null; }
            string what = $"{string.Join(" + ", store.PoolParts.Select(p => p.Slots))} slots";
            if (store.PoolParts.Count != 16 / perBuffer) throw new Exception($"{what}, expected {16 / perBuffer} buffers");
            store.NextToken(100);
            bool began = store.BeginPrompt(1, new[] { 0, 1, 2 }, new[] { 1, 1, 1 }, 100);
            if (began) store.EndPrompt();
            await accelerator.SynchronizeAsync();
            if (began != walks) throw new Exception($"{what} for two blocks of 8 experts: the prompt {(began ? "walks" : "does not walk")}");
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
        ExpertStore Filled(bool pageable, bool driver, bool twoBuffers = false)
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
            if (twoBuffers) ExpertStore.MaxPartBytes = SlotCount / 2 * 3L * Words * 4;         // blocks 0 and 2 in one, 1 and 3 in the other
            try { filled.Open(SlotCount * 3L * Words * 4, Batch); } finally { ExpertStore.MaxPartBytes = null; }
            if (filled.PoolParts.Count != (twoBuffers ? 2 : 1)) throw new Exception($"{filled.PoolParts.Count} buffers");
            return filled;
        }
        foreach (var (from, pageable, driver) in cuda ? new[] { ("page-locked", false, false), ("pageable, the driver copies", true, true), ("pageable through the ring", true, false), ("page-locked, two buffers", false, false) } : new[] { ("host memory", true, true), ("host memory, two buffers", true, true) })
        {
            bool twoBuffers = from.EndsWith("two buffers"); using var store = Filled(pageable, driver, twoBuffers);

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
            using var fresh = Filled(pageable, driver, twoBuffers);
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
        const long SlotBytes = 512 + 512 + 768;                                          // each tensor starts at a multiple of 256

        // two parts whose slots have their blocks' size (blocks 0 and 2, block 1), and the first of them again in two buffers. One part: the other tests
        foreach (var (layout, poolBytes, maxPart, slots, poolParts) in new[] { ("two sizes", SlotCount * SlotBytes + 100, (long?)null, SlotCount, 2), ("three buffers", SlotCount * SlotBytes + 100, 2 * SlotBytes, SlotCount, 3) })
        try
        {
        ExpertStore.MaxPartBytes = maxPart; ExpertStore.FillAtOnce = maxPart == null ? 8 << 20 : 1000;      // all of a tensor in one read, and in many: 3 and 1 experts at once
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
        store.Open(poolBytes, PerStep);
        if (store.SlotBytes != SlotBytes || store.Slots != slots || store.PoolParts.Count != poolParts) throw new Exception($"{layout}: {store.Slots} slots in {store.PoolParts.Count} parts, the largest {store.SlotBytes} bytes; expected {slots} in {poolParts}, {SlotBytes}");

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
                            throw new Exception($"{layout}, step {s}: block {b} expert {ids[k]} tensor {p} byte {i} reads {got[at + i]}, expected {ExpertByte(b, p, ids[k], i)}");
                }
        // the pool must have been too small, or no slot was ever overwritten and the test proves nothing
        int different = picks.SelectMany(p => p.Ids.Select(e => (p.Block, e))).Distinct().Count();
        if (store.Misses <= different || store.Hits == 0) throw new Exception($"{layout}: {store.Misses} misses for {different} experts and {store.Hits} hits: the picks do not exercise eviction");
        if (accelerator.AcceleratorType == AcceleratorType.Cuda && store.PageLockedBytes != store.HostBytes)
            throw new Exception($"{store.PageLockedBytes} of {store.HostBytes} host bytes are page-locked");

        // an expert no step asked for is refused, not read from whatever its last slot holds now
        bool refused = false;
        try { store.View(Name(0, 0), NeverPicked); }
        catch (InvalidOperationException) { refused = true; }
        if (!refused) throw new Exception($"{layout}: block 0 expert {NeverPicked} was never made resident, View returned a slot");
        }
        finally { ExpertStore.MaxPartBytes = null; ExpertStore.FillAtOnce = 8 << 20; }
    });

    /// <summary>
    /// The pool has the memory of a chat's later rows until they come (<see cref="ExpertStore.LendAsync"/>, CUDA): what lies free goes first, then experts do, the pool and the chat together never have more than at the beginning, every read sees its
    /// expert, and when only one step's experts are left, a longer chat is refused and the pool is as large as before.
    /// </summary>
    [TestMethod]
    public async Task ExpertStore_TheChatTakesItsMemoryFromThePool() => await RunTest(async accelerator =>
    {
        const int Experts = 64, Unit = 1 << 20, PerStep = 2, Cell = 320; if (accelerator.AcceleratorType != AcceleratorType.Cuda || !accelerator.SupportsGrowingBuffers()) throw new UnsupportedTestException("no memory that grows in place");
        using var store = new ExpertStore(accelerator, 1, Experts); store.AddTensor("part", 0, Unit); var file = new byte[Experts * Unit]; for (int e = 0; e < Experts; e++) for (int i = 0; i < Unit; i++) file[e * Unit + i] = ExpertByte(0, 0, e, i);
        await store.FillAsync("part", new MemoryStream(file)); long began = accelerator.AllocatedDeviceBytes; store.Open(48L * Unit, PerStep); long limit = 50L * Unit, chat = 0; store.BeginLending(limit);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ExpertBytesToInt); using var seen = accelerator.Allocate1D<int>(Cell);
        async Task Reads(string when)
        {
            foreach (int e in new[] { 3, 40, 63 })
            {
                store.EnsureResident(0, new[] { e, e - 1 }); kernel(Cell, store.View("part", e).SubView(Unit - Cell, Cell), seen.View); await accelerator.SynchronizeAsync(); var got = await seen.CopyToHostAsync<int>(0, Cell);
                for (int i = 0; i < Cell; i++) if (got[i] != ExpertByte(0, 0, e, Unit - Cell + i)) throw new Exception($"{when}: expert {e}, byte {Unit - Cell + i} reads {got[i]}");
            }
            store.NextToken();
        }
        void Within(string when) { long held = accelerator.AllocatedDeviceBytes - began - seen.LengthInBytes; if (held + chat > limit) throw new Exception($"{when}: the pool holds {held >> 20} MB and the chat {chat >> 20}, {limit >> 20} are there for both"); }
        await Reads("at the beginning"); long full = store.DeviceBytes;
        await store.LendAsync(Unit); chat += Unit; if (store.DeviceBytes != full) throw new Exception("one MB was free, and the pool gave experts for it"); Within("behind the free MB");
        for (int i = 0; i < 4; i++) { await store.LendAsync(8L * Unit); chat += 8L * Unit; Within($"behind {chat >> 20} MB"); await Reads($"behind {chat >> 20} MB"); }
        if (store.DeviceBytes > full - 24L * Unit) throw new Exception($"the chat has {chat >> 20} MB, and the pool went from {full >> 20} to {store.DeviceBytes >> 20} only");
        // another 2^50 bytes are on no device: refused, and nothing is lost
        long had = store.DeviceBytes; bool refused = false; try { await store.LendAsync(1L << 50); } catch (InvalidOperationException) { refused = true; } if (!refused) throw new Exception("2^50 bytes were lent");
        if (store.DeviceBytes < had - 2L * Unit) throw new Exception($"behind a refusal the pool has {store.DeviceBytes >> 20} MB, {had >> 20} before"); Within("behind a refusal"); await Reads("behind a refusal");
        await store.ReturnAsync(chat); chat = 0; if (store.DeviceBytes < full - 4L * Unit) throw new Exception($"the chat gave everything back, and the pool has {store.DeviceBytes >> 20} of {full >> 20} MB"); Within("at the end"); await Reads("at the end");
    });

    /// <summary>
    /// A pool that gets another size between the steps (<see cref="ExpertStore.ResizeAsync"/>), smaller and larger in turn, in two parts. On CUDA with experts of half a MB, so that memory really goes and comes back at the pool's end, where it is: no expert that
    /// stays is uploaded again, and those of most use move to slots that stay. Every read has to see its expert, and a change that fails leaves the pool as it was. The other backends close the pool and open it again.
    /// </summary>
    [TestMethod]
    public async Task ExpertStore_AnotherSizeBetweenSteps_EveryReadSeesItsExpert() => await RunTest(async accelerator =>
    {
        const int Blocks = 3, Experts = 16, Steps = 60, PerStep = 2, Cell = 320; bool large = accelerator.AcceleratorType == AcceleratorType.Cuda; int unit = large ? 1 << 19 : 1 << 10;
        int[] sizes = { unit, unit / 2, unit }; static string Name(int b) => $"blk.{b}.part";
        using var store = new ExpertStore(accelerator, Blocks, Experts); for (int b = 0; b < Blocks; b++) store.AddTensor(Name(b), b, sizes[b]);
        for (int b = 0; b < Blocks; b++) { var file = new byte[Experts * sizes[b]]; for (int e = 0; e < Experts; e++) for (int i = 0; i < sizes[b]; i++) file[e * sizes[b] + i] = ExpertByte(b, 0, e, i); await store.FillAsync(Name(b), new MemoryStream(file)); }
        long before = accelerator.AllocatedDeviceBytes; store.Open(12L * unit * 5 / 2, PerStep); bool inPlace = large && accelerator.SupportsGrowingBuffers(); long most = 0, least = long.MaxValue;
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ExpertBytesToInt);
        using var result = accelerator.Allocate1D<int>(Steps * PerStep * Cell); before += result.LengthInBytes; var random = new Random(8); var picks = new (int Block, int[] Ids)[Steps]; int[] shares = { 3, 12, 2, 16, 7, 1, 14, 5 };
        for (int s = 0; s < Steps; s++)
        {
            int b = s % Blocks, first = Math.Min(random.Next(Experts), random.Next(Experts)); picks[s] = (b, new[] { first, (first + 1 + random.Next(Experts - 1)) % Experts }); store.EnsureResident(b, picks[s].Ids);
            for (int k = 0; k < PerStep; k++) kernel(Cell, store.View(Name(b), picks[s].Ids[k]).SubView(k == 0 ? 0 : sizes[b] - Cell, Cell), result.View.SubView((long)(s * PerStep + k) * Cell, Cell));
            if (b == Blocks - 1) store.NextToken(); if (s % 7 != 6) continue;
            long bytes = (long)(shares[s / 7 % shares.Length] * unit * 5 / 2); long uploads = store.UploadedBytes, had = store.DeviceBytes; int here = Here(), times = store.ResizedInPlace; await store.ResizeAsync(bytes); bool stays = store.ResizedInPlace > times /* not when the parts become one, or two again */; long held = accelerator.AllocatedDeviceBytes - before; most = Math.Max(most, held); least = Math.Min(least, held);
            if (store.DeviceBytes > bytes || store.DeviceBytes < bytes - 2 * unit) throw new Exception($"step {s}: a pool of {store.DeviceBytes} bytes, {bytes} were asked for");
            if (stays && store.DeviceBytes < had && (store.UploadedBytes != uploads || Here() != Math.Min(here, store.Slots) && store.PoolParts.Count == 1)) throw new Exception($"step {s}: {store.UploadedBytes - uploads} bytes came again, {Here()} of {here} experts stayed in {store.Slots} slots");
        }
        int Here() => Enumerable.Range(0, Blocks).Sum(b => Enumerable.Range(0, Experts).Count(e => store.IsOnDevice(b, e)));
        // memory for something else between two steps, and back again (all experts are 20 MB, and memory goes in pieces of 8): never less than a step needs, and nothing where the pool cannot change in place
        await store.ResizeAsync(40L * unit * 5 / 2); long all = accelerator.AllocatedDeviceBytes, gave = await store.GiveAsync(6L << 20); if (gave != all - accelerator.AllocatedDeviceBytes || inPlace != gave >= 6L << 20) throw new Exception($"6 MB were asked for, the pool gave {gave} bytes, the device has {all - accelerator.AllocatedDeviceBytes} more");
        if (inPlace)
        {
            long took = await store.TakeAsync(10L << 20); if (took <= 0 || took > 10L << 20 || store.DeviceBytes > 40L * unit * 5 / 2) throw new Exception($"10 MB were offered, the pool took {took} bytes");
            await store.GiveAsync(1L << 40); if (store.PoolParts.Any(p => p.Slots != PerStep)) throw new Exception($"the smallest pool has {string.Join(" + ", store.PoolParts.Select(p => p.Slots))} slots, a step needs {PerStep}");
            store.EnsureResident(1, new[] { 3, 4 }); store.EnsureResident(0, new[] { 5, 6 }); await store.TakeAsync(25L << 20);
        }
        // a change that fails: the same size as before, and the steps go on
        long size = store.DeviceBytes; bool refused = false; try { await store.ResizeAsync(size / 2, () => throw new IOException("on purpose")); } catch (IOException) { refused = true; } if (!refused || store.DeviceBytes != size) throw new Exception($"behind a change that failed: {store.DeviceBytes} of {size} bytes");
        store.EnsureResident(0, new[] { 1, 2 }); using var last = accelerator.Allocate1D<int>(Cell); kernel(Cell, store.View(Name(0), 2).SubView(0, Cell), last.View);
        await accelerator.SynchronizeAsync(); var got = await result.CopyToHostAsync<int>(0, result.Length); var end = await last.CopyToHostAsync<int>(0, Cell);
        for (int s = 0; s < Steps; s++) for (int k = 0; k < PerStep; k++) for (int i = 0; i < Cell; i++)
        {
            var (b, ids) = picks[s]; byte want = ExpertByte(b, 0, ids[k], (k == 0 ? 0 : sizes[b] - Cell) + i); int is_ = got[(s * PerStep + k) * Cell + i];
            if (is_ != want) throw new Exception($"step {s}: block {b} expert {ids[k]} byte {i} reads {is_}, expected {want}");
        }
        for (int i = 0; i < Cell; i++) if (end[i] != ExpertByte(0, 0, 2, i)) throw new Exception($"behind the change that failed: byte {i} reads {end[i]}");
        if (inPlace && (store.ResizedInPlace < 8 || most - least < 16 << 20)) throw new Exception($"{store.ResizedInPlace} changes in place, between {least >> 20} and {most >> 20} MB were held");
        if (!inPlace && store.ResizedInPlace != 0) throw new Exception("a pool of ordinary buffers changed in place");
        Console.WriteLine($"[experts] {accelerator.AcceleratorType}: {store.ResizedInPlace} changes in place, {least >> 10:N0} to {most >> 10:N0} KB held, {store.Misses} misses");
    });
}
