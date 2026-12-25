using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// What a model with experts pays for its routers: 40 blocks of GPU work, once with 256 values read back after every block (the host chooses the experts from them), once with a single readback at the end. The difference is
    /// the time that recorded steps could save if the device chose the experts itself. Lines start with [router readback].
    /// </summary>
    [TestMethod(Timeout = 120000, Category = "Benchmark")]
    public async Task RouterReadback_Benchmark() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("a measurement for the fast lanes");
        const int Blocks = 40, Values = 256, Rounds = 9;
        var busy = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int>(ExpertBusy);
        using var work = accelerator.Allocate1D<float>(1 << 18); using var read = accelerator.Allocate1D<float>(Values);
        var lines = new List<string>();
        foreach (int loops in new[] { 1, 200, 2000 })
        {
            async Task<double> Time(bool everyBlock)
            {
                var ms = new List<double>();
                for (int round = -2; round < Rounds; round++)                  // the first two warm up
                {
                    await accelerator.SynchronizeAsync();
                    long start = Stopwatch.GetTimestamp();
                    for (int b = 0; b < Blocks; b++)
                    {
                        busy((int)work.Length, work.View, loops);
                        if (!everyBlock && b < Blocks - 1) continue;
                        read.View.CopyFrom(work.View.SubView(0, Values));
                        await read.CopyToHostAsync<float>(0, Values);
                    }
                    if (round >= 0) ms.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                }
                return ms.Order().ElementAt(Rounds / 2);
            }
            double every = await Time(true), once = await Time(false);
            lines.Add($"work of {once / Blocks:F3} ms a block: {every:F1} ms with a readback a block, {once:F1} with one, {(every - once) / (Blocks - 1):F3} ms a readback");
        }
        Console.WriteLine($"[router readback] {accelerator.AcceleratorType}, {Blocks} blocks, {Values} values: {string.Join("; ", lines)}");
    });
}
