using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // byte i of one expert's tensor: every (block, tensor, expert) differs from every other in most bytes
    private static byte ExpertByte(int block, int part, int expert, int i) => (byte)((i * 7 + 1) * (block * 48 + part * 16 + expert + 1) + (i >> 3) + part);

    private static void ExpertBytesToInt(Index1D i, ArrayView1D<byte, Stride1D.Dense> src, ArrayView1D<int, Stride1D.Dense> dst) => dst[i] = src[i];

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
