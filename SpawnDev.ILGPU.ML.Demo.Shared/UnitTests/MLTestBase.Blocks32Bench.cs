using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;
using System.Diagnostics;
using System.Globalization;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// How fast matrices of the types in blocks of 32 weights are multiplied, one row (a token written), eight and 32 (a prompt), by the kernels that read a weight at a time and by those that read 32 (<see cref="FusedDequantMatMul.PartsOf32"/>),
    /// with Q4_K beside them. In BrainSpawn on a GeForce 940MX a Qwen3 1.7B wrote 1.6 tokens/s in Q4_0 and 1.3 in IQ4_NL, 9.8 in Q4_K_M (Worf, 2026-12-26). Prints milliseconds a product; asserts nothing about speed.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "Benchmark")]
    public Task Benchmark_BlocksOf32_RowsAndTiles() => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("speed counts on CUDA, OpenCL and WebGPU");
        const int K = 2048, N = 6144; using var mul = new FusedDequantMatMul(accelerator); var was = FusedDequantMatMul.PartsOf32; var lines = new List<string>(); var rng = new Random(32);
        var x = new float[32 * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() - 0.5); using var input = accelerator.Allocate1D(x); using var output = accelerator.Allocate1D<float>(32L * N);
        async Task<double> Once(ArrayView1D<byte, Stride1D.Dense> weights, GGMLType type, int rows, int times)
        {
            var clock = Stopwatch.StartNew(); for (int i = 0; i < times; i++) mul.Forward(input.View.SubView(0, (long)rows * K), weights, output.View.SubView(0, (long)rows * N), rows, K, N, type); await accelerator.SynchronizeAsync(); return clock.Elapsed.TotalMilliseconds / times;
        }
        try
        {
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.IQ4_NL, GGMLType.MXFP4 })
            {
                using var weights = AllocatePadded(accelerator, MakeBlocks(type, K * N, rng)); var line = $"{type}:";
                foreach (int rows in new[] { 1, 8, 32 })
                {
                    var ways = type == GGMLType.Q4_K ? new[] { false } : new[] { false, true }; var took = ways.Select(_ => new List<double>()).ToArray(); var names = new string[ways.Length];
                    for (int round = 0; round < 6; round++)                                       // the ways in turn; the first round compiles
                        for (int w = 0; w < ways.Length; w++)
                        {
                            FusedDequantMatMul.PartsOf32 = ways[w]; int times = 4; double ms = await Once(weights.View, type, rows, times); if (round == 0) continue;
                            if (ms * times < 40) { times = (int)Math.Clamp(40 / Math.Max(ms, 1e-3), 4, 400); ms = await Once(weights.View, type, rows, times); }
                            took[w].Add(ms); names[w] = rows <= 8 && !ways[w] ? mul.LastRowsKernel : mul.LastGemmKernel;
                        }
                    line += $" {rows} rows " + string.Join(" / ", ways.Select((_, w) => took[w].Order().ElementAt(took[w].Count / 2).ToString("F3", CultureInfo.InvariantCulture) + (names[w].Length > 0 ? $" ({names[w]})" : ""))) + " ms;";
                }
                lines.Add(line);
            }
        }
        finally { FusedDequantMatMul.PartsOf32 = was; }
        string report = $"{accelerator.Name}, {K} x {N}, a weight at a time / 32 at a time. " + string.Join(" ", lines); Console.WriteLine("[Blocks32] " + report);
        if (Environment.GetEnvironmentVariable("ML_BENCH_REPORT") is { Length: > 0 } file) File.AppendAllText(file, $"{accelerator.AcceleratorType} {report}\n"); return report;
    });
}
