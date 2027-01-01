using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A prompt's rows on the kernels with 4 x 8 and 8 x 8 outputs a thread (<see cref="FusedDequantMatMul.PromptTiles"/>) beside the tiled kernel before them: the same sums in the same order, so the same bits, for
    /// rows and outputs that do not fill the last tile, and nothing written behind the outputs.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemm_PromptTiles_HaveTheBitsOfTheTiledKernel() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm || accelerator.MaxGroupSize.X < 256) throw new UnsupportedTestException("the kernels need shared memory and groups of 256 threads");
        using var simt = PinSimtGemm(); using var mm = new FusedDequantMatMul(accelerator); int? saved = FusedDequantMatMul.PromptTiles; bool forced = FusedDequantMatMul.ForceTiledGemm; int runs = 0;
        try
        {
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.MXFP4, GGMLType.IQ4_NL, GGMLType.Q8_0G, GGMLType.F16, GGMLType.BF16 }.Concat(QuadTypes).Distinct())
            {
                const int K = 512, N = 140; var rng = new Random((int)type + 5); using var wb = AllocatePadded(accelerator, MakeBlocks(type == GGMLType.Q8_0G ? GGMLType.Q8_0 : type, N * K, rng)); if (type == GGMLType.Q8_0G) mm.RepackQ8_0Grouped(wb.View, N * K / 256);
                foreach (int M in new[] { 33, 200 })
                {
                    using var xb = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray()); var got = new List<float[]>(); var names = new List<string>();
                    foreach (int tiles in new[] { 0, 4, 8 })
                    {
                        FusedDequantMatMul.PromptTiles = tiles; FusedDequantMatMul.ForceTiledGemm = tiles == 0; using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, M * N + 8).ToArray());
                        mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); await accelerator.SynchronizeAsync(); names.Add(mm.LastGemmKernel); got.Add(await ob.CopyToHostAsync<float>(0, M * N + 8));
                        if (tiles > 0 && mm.LastGemmKernel != $"tiles-{tiles}x8") throw new Exception($"{type}, {M} rows: {mm.LastGemmKernel} ran, not the kernel with {tiles} rows a thread");
                    }
                    for (int v = 1; v < got.Count; v++) for (int i = 0; i < got[0].Length; i++) if (got[v][i] != got[0][i]) throw new Exception($"{type}, {M} rows, {names[v]}: value {i} (row {i / N}, output {i % N}) is {got[v][i]:R}, {names[0]} gives {got[0][i]:R}");
                    if (got[0][M * N] != -7f) throw new Exception($"{type}: wrote behind its outputs"); runs++;
                }
            }
        }
        finally { FusedDequantMatMul.PromptTiles = saved; FusedDequantMatMul.ForceTiledGemm = forced; }
        Console.WriteLine($"[PromptTiles] {runs} products, the same bits");
    });

    /// <summary>How fast a prompt's rows are multiplied without tensor cores: the kernel a device takes by default beside the two of <see cref="FusedDequantMatMul.PromptTiles"/>, with the shapes of Qwen3 4B. Lines start with [PromptTiles].</summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_PromptTiles() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity || accelerator.MaxGroupSize.X < 256) throw new UnsupportedTestException("the kernels do not run here");
        using var simt = PinSimtGemm(); using var mm = new FusedDequantMatMul(accelerator); int? saved = FusedDequantMatMul.PromptTiles;
        try
        {
            foreach (var (type, K, N) in new[] { (GGMLType.Q4_K, 2560, 9728), (GGMLType.Q4_K, 9728, 2560), (GGMLType.Q4_K, 2560, 1024), (GGMLType.Q6_K, 9728, 2560), (GGMLType.Q8_0, 2048, 6144), (GGMLType.Q8_0G, 2048, 6144), (GGMLType.Q8_0G, 1024, 6144), (GGMLType.F16, 1024, 1024) })
            {
                var rng = new Random(3); using var wb = AllocatePadded(accelerator, MakeBlocks(type == GGMLType.Q8_0G ? GGMLType.Q8_0 : type, N * K, rng)); if (type == GGMLType.Q8_0G) mm.RepackQ8_0Grouped(wb.View, N * K / 256);
                foreach (int M in new[] { 64, 256, 512 })
                {
                    using var xb = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var ob = accelerator.Allocate1D<float>(M * N); var line = $"[PromptTiles] {accelerator.AcceleratorType} {type} {M,3} x {K,4} -> {N,4}:"; double first = 0;
                    foreach (int tiles in new[] { 0, 4, 8 })
                    {
                        FusedDequantMatMul.PromptTiles = tiles; double best = double.MaxValue; int calls = 3;
                        for (int r = 0; r < 4; r++) { await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) mm.Forward(xb.View, wb.View, ob.View, M, K, N, type); await accelerator.SynchronizeAsync(); if (r > 0) best = Math.Min(best, t.Elapsed.TotalMilliseconds / calls); }
                        if (tiles == 0) first = best; line += $" {mm.LastGemmKernel} {best:F2} ms ({(double)M * K * N / best / 1e9:F2} T/s{(tiles == 0 ? "" : $", {first / best:F2}x")})";
                    }
                    Console.WriteLine(line);
                }
            }
        }
        finally { FusedDequantMatMul.PromptTiles = saved; }
    });
}
