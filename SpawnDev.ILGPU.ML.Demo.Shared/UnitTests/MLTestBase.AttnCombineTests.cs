using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using IV = ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The split-K attention's chunk merge with a group per head (its value comes from a helper that waits in a loop) against the per-value kernel, which has no
    /// groups. Wasm, SpawnDev.ILGPU up to 5.4.80: a helper that is not inlined, returns a value and has a barrier in a loop gave up after (barriers written in it + 1)
    /// passes and returned an unfinished result without an error (Data, fixed in 5.4.81). No other test runs this helper there.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task GgufBatchDecoder_AttnCombineGroup_MatchesThePerValueKernel() => await RunTest(async accelerator =>
    {
        const int D = 64, H = 3, rows = 2, nch = 11, ck = 32, pos0 = 300;   // the last chunks are not live yet
        if (accelerator.AcceleratorType == AcceleratorType.WebGL || accelerator.MaxNumThreadsPerGroup < D) throw new UnsupportedTestException("groups of 64 with shared memory");
        var rnd = new Random(21);
        var part = new float[rows * H * nch * D]; for (int i = 0; i < part.Length; i++) part[i] = (float)(rnd.NextDouble() * 2 - 1);
        var ml = new float[rows * H * nch * 2];
        for (int i = 0; i < ml.Length; i += 2) { ml[i] = (float)(rnd.NextDouble() * 8 - 4); ml[i + 1] = i % 14 == 0 ? 0f : (float)(0.5 + rnd.NextDouble()); }   // some chunks without a key
        using var partB = accelerator.Allocate1D(part); using var mlB = accelerator.Allocate1D(ml); using var posB = accelerator.Allocate1D(new[] { pos0 });
        using var one = accelerator.Allocate1D<float>(rows * H * D); using var grouped = accelerator.Allocate1D<float>(rows * H * D);
        accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, IV, int, int, int, int, int>(GgufBatchDecoder.AttnCombineImpl)(
            rows * H * D, partB.View, mlB.View, one.View, posB.View, D, nch, ck, H, 0);
        accelerator.LoadStreamKernel<FV, FV, FV, IV, int, int, int, int>(GgufBatchDecoder.AttnCombineGroupImpl)(
            new KernelConfig(rows * H, D), partB.View, mlB.View, grouped.View, posB.View, nch, ck, H, 0);
        await accelerator.SynchronizeAsync();
        var want = await one.CopyToHostAsync<float>(0, rows * H * D); var got = await grouped.CopyToHostAsync<float>(0, rows * H * D);
        int at = Enumerable.Range(0, want.Length).MaxBy(i => float.IsNaN(got[i]) ? float.PositiveInfinity : Math.Abs(got[i] - want[i]));
        if (want.All(v => v == 0)) throw new Exception("the per-value kernel wrote zeros");
        if (!(Math.Abs(got[at] - want[at]) <= 1e-6f)) throw new Exception($"value {at}: the grouped merge gives {got[at]:G7}, the per-value kernel {want[at]:G7}");
    });
}
