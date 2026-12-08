using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Wan;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The Wan VAE's spatial attention with its queries in chunks (<see cref="WanKernels.SpatialAttention"/> rowsPerChunk: the N x N score buffer passed 2 GiB at Qwen-Image's native
    /// 1328x1328) against the whole run, on the GEMM path and the per-element path, with a ragged last chunk. Each row's scores, softmax and output depend on that row alone, so the
    /// outputs must agree to float rounding; the check also fails a chunk loop that skips or overlaps rows (red check: a stride of R + 1 leaves rows at zero).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Wan_SpatialAttention_ChunkedMatchesWhole() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // its row softmax writes a whole row from one thread (the 5.8.59 release gate's WebGL lane: "a store site ... wrote two different elements")
        const int N = 300, D = 64, R = 37;
        var rng = new Random(7);
        var qkv = new float[N * 3 * D];
        for (int i = 0; i < qkv.Length; i++) qkv[i] = (float)(rng.NextDouble() * 2 - 1);
        var wk = new WanKernels(accelerator);
        using var qkvB = accelerator.Allocate1D(qkv);
        using var scores = accelerator.Allocate1D<float>((long)N * N);
        using var q = accelerator.Allocate1D<float>(N * D); using var kT = accelerator.Allocate1D<float>(N * D); using var v = accelerator.Allocate1D<float>(N * D);
        var report = new List<string>();
        foreach (bool gemm in new[] { true, false })
        {
            using var whole = accelerator.Allocate1D<float>(N * D); using var chunked = accelerator.Allocate1D<float>(N * D);
            whole.View.CopyFromCPU(new float[N * D]); chunked.View.CopyFromCPU(new float[N * D]);
            ArrayView1D<float, Stride1D.Dense> Q(MemoryBuffer1D<float, Stride1D.Dense> b) => gemm ? b.View : default;
            wk.SpatialAttention(qkvB.View, scores.View, whole.View, N, D, Q(q), Q(kT), Q(v));
            wk.SpatialAttention(qkvB.View, scores.View, chunked.View, N, D, Q(q), Q(kT), Q(v), rowsPerChunk: R);
            await accelerator.SynchronizeAsync();
            var a = await whole.View.CopyToHostAsync(); var b = await chunked.View.CopyToHostAsync();
            double worst = 0, mag = 0;
            for (int i = 0; i < a.Length; i++) { worst = Math.Max(worst, Math.Abs(a[i] - b[i])); mag = Math.Max(mag, Math.Abs(a[i])); }
            report.Add($"{(gemm ? "GEMM" : "per-element")} path: max |d| {worst:E2} of {mag:F3}");
            if (!(worst <= 1e-5 && mag > 0.01)) throw new Exception("chunked attention differs from the whole: " + string.Join("; ", report));
        }
        Console.WriteLine("[Ltx] wan attention chunks " + accelerator.AcceleratorType + ": " + string.Join("; ", report));
        return string.Join("; ", report);
    });
}
