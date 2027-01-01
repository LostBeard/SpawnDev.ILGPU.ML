using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A product over weights of 16 bits on the 128 x 128 tile gives the bits it has on the 64 x 64 tile, for sizes that do not fill the last tiles too, and writes nothing behind its output.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> MatMulLowP_LargeTile_SameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL) || accelerator.MaxNumThreadsPerGroup < 256) throw new UnsupportedTestException("the tiles need a GPU with groups of 256 threads");
        int cases = 0; await Of<Half>(x => (Half)x); await Of<BFloat16>(x => (BFloat16)x); return $"{cases} products with the same bits on both tiles";

        async Task Of<T>(Func<float, T> stored) where T : unmanaged, System.Numerics.INumber<T>
        {
            bool? large = RegisterBlockedMatMul.LargeLowP; int least = RegisterBlockedMatMul.LargeTileMinGroups; var product = new RegisterBlockedMatMul(accelerator); var rnd = new Random(41);
            try
            {
                RegisterBlockedMatMul.LargeTileMinGroups = 1;
                foreach (var (M, K, N) in new[] { (128, 64, 256), (64, 16, 64), (130, 33, 300), (257, 1, 129), (100, 100, 1000) })
                {
                    using var a = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => rnd.NextSingle() * 2 - 1).ToArray()); using var b = accelerator.Allocate1D(Enumerable.Range(0, K * N).Select(_ => stored(rnd.NextSingle() * 2 - 1)).ToArray());
                    var got = new float[2][];
                    for (int way = 0; way < 2; way++)
                    {
                        RegisterBlockedMatMul.LargeLowP = way == 1; using var c = accelerator.Allocate1D(Enumerable.Repeat(-7f, M * N + 16).ToArray());
                        product.MatMulLowPWeight<T>(a.View, b.View, c.View.SubView(0, M * N), M, K, N); await accelerator.SynchronizeAsync(); got[way] = await c.CopyToHostAsync<float>(0, M * N + 16);
                    }
                    for (int i = 0; i < M * N + 16; i++)
                        if (BitConverter.SingleToInt32Bits(got[0][i]) != BitConverter.SingleToInt32Bits(got[1][i]) || (i >= M * N) != (got[1][i] == -7f)) throw new Exception($"{typeof(T).Name}, {M} x {K} x {N}: value {i} is {got[1][i]:R} on the large tile and {got[0][i]:R} on the small one");
                    cases++;
                }
            }
            finally { RegisterBlockedMatMul.LargeLowP = large; RegisterBlockedMatMul.LargeTileMinGroups = least; }
        }
    });

    /// <summary>Both tiles by turns, with the per-layer projection of Gemma 4 E2B and smaller products. Lines start with [LargeLowP].</summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_LargeLowP() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL) || accelerator.MaxNumThreadsPerGroup < 256) throw new UnsupportedTestException("the tiles need a GPU with groups of 256 threads");
        bool? large = RegisterBlockedMatMul.LargeLowP; int least = RegisterBlockedMatMul.LargeTileMinGroups; var product = new RegisterBlockedMatMul(accelerator); var rnd = new Random(43);
        try
        {
            RegisterBlockedMatMul.LargeTileMinGroups = 1;
            foreach (var (M, K, N) in new[] { (1024, 1536, 8960), (256, 1536, 8960), (64, 1536, 8960), (1024, 1280, 1280), (256, 768, 768), (128, 512, 512) })
            {
                using var a = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => rnd.NextSingle() * 2 - 1).ToArray()); using var b = accelerator.Allocate1D(Enumerable.Range(0, K * N).Select(_ => (Half)(rnd.NextSingle() * 2 - 1)).ToArray()); using var c = accelerator.Allocate1D<float>(M * N);
                var best = new double[] { 1e9, 1e9 }; int times = Math.Clamp((int)(4e10 / ((double)M * K * N)), 3, 60);
                for (int r = 0; r < 6; r++)
                    for (int i = 0; i < 2; i++)
                    {
                        int way = (r & 1) == 0 ? i : 1 - i; RegisterBlockedMatMul.LargeLowP = way == 1; await accelerator.SynchronizeAsync(); long t = System.Diagnostics.Stopwatch.GetTimestamp();
                        for (int n = 0; n < times; n++) product.MatMulLowPWeight<Half>(a.View, b.View, c.View, M, K, N);
                        await accelerator.SynchronizeAsync(); if (r > 0) best[way] = Math.Min(best[way], System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds / times);
                    }
                Console.WriteLine($"[LargeLowP] {accelerator.AcceleratorType} {M} x {K} x {N}: 64 x 64 {best[0] * 1000:F0} us, 128 x 128 {best[1] * 1000:F0} us ({best[0] / best[1]:F2}x)");
            }
        }
        finally { RegisterBlockedMatMul.LargeLowP = large; RegisterBlockedMatMul.LargeTileMinGroups = least; }
    });
}
