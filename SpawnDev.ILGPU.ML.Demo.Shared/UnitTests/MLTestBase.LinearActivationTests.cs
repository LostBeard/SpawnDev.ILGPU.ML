using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The fused linear's activation runs in a loop over outputs the thread has just stored (2026-12-16: one copy of its code in the shader instead of 64, see
    /// tools/gen_linear_large.py). It must see those stores: activation(None's output) on the host, for both tile sizes, must be what GELU / SiLU / ReLU return.
    /// Prints the time of None and GELU at Depth Anything's MLP shape: the loop's reads must stay a small part of the matmul.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task LinearActivation_LoopSeesItsOwnStores() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType is AcceleratorType.WebGL) throw new UnsupportedTestException("the register-blocked linear needs 256-thread groups");
        bool gpu = accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU;
        var (M, K, N) = gpu ? (3129, 384, 1536) : (150, 70, 140);
        var rnd = new Random(5);
        float[] R(int n, float s) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * s).ToArray();
        using var lin = new FusedLinearKernel(accelerator);
        using var x = accelerator.Allocate1D(R(M * K, 1)); using var w = accelerator.Allocate1D(R(K * N, 0.1f)); using var b = accelerator.Allocate1D(R(N, 0.5f));
        using var y = accelerator.Allocate1D<float>(M * N);
        int saved = FusedLinearKernel.LargeTileMinGroups;
        var report = new List<string>();
        try
        {
            foreach (int large in new[] { 0, int.MaxValue })
            {
                FusedLinearKernel.LargeTileMinGroups = large;
                var ms = new Dictionary<FusedActivation, double>(); var got = new Dictionary<FusedActivation, float[]>();
                foreach (var act in new[] { FusedActivation.None, FusedActivation.ReLU, FusedActivation.GELU, FusedActivation.SiLU })
                {
                    lin.Forward(x.View, w.View, b.View, y.View, M, K, N, act); await accelerator.SynchronizeAsync();   // compiles
                    int reps = gpu ? 20 : 1;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int r = 0; r < reps; r++) lin.Forward(x.View, w.View, b.View, y.View, M, K, N, act);
                    await accelerator.SynchronizeAsync();
                    ms[act] = sw.Elapsed.TotalMilliseconds / reps;
                    got[act] = await y.CopyToHostAsync<float>(0, M * N);
                }
                var none = got[FusedActivation.None];
                static double Erf(double z) { double t = 1 / (1 + 0.3275911 * Math.Abs(z)); double e = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.Exp(-z * z); return z < 0 ? -e : e; }
                foreach (var (act, f) in new (FusedActivation, Func<double, double>)[] { (FusedActivation.ReLU, v => Math.Max(v, 0)), (FusedActivation.SiLU, v => v / (1 + Math.Exp(-v))), (FusedActivation.GELU, v => 0.5 * v * (1 + Erf(v / Math.Sqrt(2)))) })
                {
                    double worst = 0; int at = 0;
                    for (int i = 0; i < none.Length; i++) { double d = Math.Abs(got[act][i] - f(none[i])); if (!(d <= worst)) { worst = d; at = i; } }
                    if (!(worst <= 2e-6)) throw new Exception($"{act}, {(large == 0 ? "128" : "64")} tiles: Y[{at}] is {got[act][at]:G7} for a sum of {none[at]:G7}, expected {f(none[at]):G7}");
                }
                report.Add($"{(large == 0 ? "128" : "64")} tiles: None {ms[FusedActivation.None]:F2} ms, GELU {ms[FusedActivation.GELU]:F2} ms");
            }
        }
        finally { FusedLinearKernel.LargeTileMinGroups = saved; }
        Console.WriteLine($"[LinearActivation] {accelerator.AcceleratorType} {M}x{K}x{N}: " + string.Join("; ", report));
    });
}
