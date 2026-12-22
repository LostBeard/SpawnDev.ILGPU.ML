using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>CopyToHostAsync(offset, count) gives the range, for 4-, 2- and 1-byte elements at any offset, and moves only the range: a few values out of a 32 MB buffer must not
    /// allocate anything near the buffer's size on the host. It copied the whole buffer and cut the range out, so a decode step paid for the longest prompt before it.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task CopyToHostAsync_Range_MovesOnlyTheRange() => await RunTest(async accelerator =>
    {
        const int N = 8 << 20;                                                              // 32 MB of fp32
        using var big = accelerator.Allocate1D<float>(N);
        var tail = Enumerable.Range(0, 1000).Select(i => i + 0.5f).ToArray();
        big.View.SubView(N - 1000, 1000).CopyFromCPU(tail);
        await accelerator.SynchronizeAsync();
        await big.CopyToHostAsync<float>(0, 4);                                             // the first call compiles and sets up staging
        long before = GC.GetTotalAllocatedBytes();
        for (int i = 0; i < 4; i++)
        {
            var got = await big.CopyToHostAsync<float>(N - 1000 + i * 7, 5);
            for (int k = 0; k < 5; k++) if (got.Length != 5 || got[k] != tail[i * 7 + k]) throw new Exception($"value {k} of the range at {N - 1000 + i * 7} is {(k < got.Length ? got[k] : float.NaN)}, expected {tail[i * 7 + k]}");
        }
        long moved = GC.GetTotalAllocatedBytes() - before;
        if (moved > 16L << 20) throw new Exception($"4 readbacks of 20 bytes allocated {moved / 1048576.0:F1} MB on the host: the whole buffer came along");

        async Task Small<T>(T[] values) where T : unmanaged, IEquatable<T>
        {
            using var b = accelerator.Allocate1D(values);
            await accelerator.SynchronizeAsync();
            foreach (var (offset, count) in new[] { (0, values.Length), (0, 3), (1, 5), (2, 2), (7, 9), (values.Length - 1, 1), (5, 0) })
            {
                var got = await b.CopyToHostAsync<T>(offset, count);
                if (!got.AsSpan().SequenceEqual(values.AsSpan(offset, count))) throw new Exception($"{typeof(T).Name}: {count} values from {offset} are wrong");
            }
        }
        await Small(Enumerable.Range(0, 40).Select(i => i * 3 - 7).ToArray());
        if (accelerator.AcceleratorType != AcceleratorType.WebGL)
        {
            await Small(Enumerable.Range(0, 40).Select(i => (short)(i * 3 - 7)).ToArray());
            await Small(Enumerable.Range(0, 40).Select(i => (byte)(i * 3)).ToArray());
        }
        Console.WriteLine($"[Readback] 4 ranges of 20 bytes out of 32 MB: {moved / 1024.0:F0} KB allocated on the host");
    });
}
