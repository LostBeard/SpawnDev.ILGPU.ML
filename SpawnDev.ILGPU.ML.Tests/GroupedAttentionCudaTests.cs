using System.Diagnostics;
using SpawnDev.ILGPU.ML.Kernels;
using Xunit.Abstractions;

namespace SpawnDev.ILGPU.ML.Tests;

/// <summary>
/// The grouped-per-query attention against the register per-query kernel, on CUDA, with the KV cache in bfloat16 as a GGUF decode store keeps it: equal outputs, and the time of each at the
/// shapes of a chat turn (a one-token decode step, a short suffix, a long prefill). It pins the decision in FusedAttentionKernel.UseGrouped: the grouped kernel serves a few queries and
/// loses to the register kernel on many (39 ms against 18 per layer at 300 queries over 3,165 keys). Skipped where there is no CUDA device.
/// </summary>
[Collection("GroupedAttentionFlag")]
public class GroupedAttentionCudaTests(ITestOutputHelper output)
{
    private static float[] Random(int n, int seed, float scale)
    {
        var r = new System.Random(seed);
        var a = new float[n];
        for (var i = 0; i < n; i++) a[i] = ((float)r.NextDouble() * 2f - 1f) * scale;
        return a;
    }

    private static (float[] Out, double Ms) Run(Accelerator acc, bool grouped, float[] q, BFloat16[] k, BFloat16[] v, int nHeads, int kvHeads, int seqQ, int seqKV, int maxSeq, int kvOffset, int repeats, bool split = false, bool seqMajorKV = false, bool seqMajorQ = false, bool seqMajorOut = false)
    {
        const int D = 128;
        FusedAttentionKernel.EnableGroupedAttention = grouped;
        FusedAttentionKernel.EnableSplitKeys = split;
        var kernel = new FusedAttentionKernel(acc);
        using var qb = acc.Allocate1D(q);
        using var kb = acc.Allocate1D(k);
        using var vb = acc.Allocate1D(v);
        using var ob = acc.Allocate1D<float>(nHeads * seqQ * D);
        void Once() => kernel.ForwardStrided<BFloat16>(qb.View, kb.View, vb.View, ob.View, nHeads, kvHeads, seqQ, seqKV, D, causal: true, int.MaxValue / 2, kvOffset, 0f, maxSeq * D, seqMajorOut: seqMajorOut, seqMajorQ: seqMajorQ, seqMajorKV: seqMajorKV);
        Once();
        acc.Synchronize();
        var times = new List<double>();
        for (var i = 0; i < repeats; i++)
        {
            var sw = Stopwatch.StartNew();
            Once();
            acc.Synchronize();
            times.Add(sw.Elapsed.TotalMilliseconds);
        }
        times.Sort();
        return (ob.GetAsArray1D(), times[times.Count / 2]);
    }

    [Theory]
    [InlineData(1, 3165, 4096, true)]  // one decode step over a 3,165-token context, in the layout the graph really uses: K/V store, Q and output seq-major
    [InlineData(1, 3165, 4096)]       // one decode step over a 3,165-token context
    [InlineData(1, 4500, 4608)]       // and over 4,500 (past the grouped kernel's single-pass limit)
    [InlineData(4, 3165, 4096)]       // a few queries
    [InlineData(150, 3165, 4096)]     // a short suffix after a cached prompt
    [InlineData(300, 3165, 4096)]     // a long one
    public void GroupedAndRegisterAgree_AndTheTimesAreShown(int seqQ, int seqKV, int maxSeq, bool seqMajor = false)
    {
        var context = MLContext.CreateContext();
        var device = context.Devices.FirstOrDefault(d => d.AcceleratorType == AcceleratorType.Cuda);
        if (device == null) { output.WriteLine("no CUDA device: skipped"); context.Dispose(); return; }
        using var acc = device.CreateAccelerator(context);
        const int nHeads = 32, kvHeads = 8, D = 128;
        var q = Random(nHeads * seqQ * D, 1, 0.8f);
        var k = Random(kvHeads * maxSeq * D, 2, 0.8f).Select(x => (BFloat16)x).ToArray();
        var v = Random(kvHeads * maxSeq * D, 3, 1f).Select(x => (BFloat16)x).ToArray();
        var kvOffset = seqKV - seqQ;
        var reference = Run(acc, false, q, k, v, nHeads, kvHeads, seqQ, seqKV, maxSeq, kvOffset, 5, false, seqMajor, seqMajor, seqMajor);
        var grouped = Run(acc, true, q, k, v, nHeads, kvHeads, seqQ, seqKV, maxSeq, kvOffset, 5, false, seqMajor, seqMajor, seqMajor);
        var splitKeys = Run(acc, false, q, k, v, nHeads, kvHeads, seqQ, seqKV, maxSeq, kvOffset, 5, true, seqMajor, seqMajor, seqMajor);
        FusedAttentionKernel.EnableGroupedAttention = false;
        FusedAttentionKernel.EnableSplitKeys = true;
        var worst = 0f;
        for (var i = 0; i < reference.Out.Length; i++) worst = MathF.Max(worst, MathF.Abs(reference.Out[i] - grouped.Out[i]));
        var worstSplit = 0f;
        for (var i = 0; i < reference.Out.Length; i++) worstSplit = MathF.Max(worstSplit, MathF.Abs(reference.Out[i] - splitKeys.Out[i]));
        output.WriteLine($"q{seqQ} over {seqKV} keys: register {reference.Ms:0.00} ms, grouped {grouped.Ms:0.00} ms, split {splitKeys.Ms:0.00} ms; max |diff| grouped {worst:E2}, split {worstSplit:E2}");
        Assert.True(worst < 2e-4f, $"grouped max |diff| {worst:E3}");
        Assert.True(worstSplit < 2e-4f, $"split max |diff| {worstSplit:E3}");
        context.Dispose();
    }
}

[CollectionDefinition("GroupedAttentionFlag", DisableParallelization = true)]
public class GroupedAttentionFlagCollection { }
