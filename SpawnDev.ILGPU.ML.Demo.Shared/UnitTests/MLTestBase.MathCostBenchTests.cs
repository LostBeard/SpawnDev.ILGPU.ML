using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// ML's exp / tanh / pow hot paths at production sizes, timed (warm, best of 3): the A/B for SpawnDev.ILGPU 5.4.75's accurate default math (12-14,
    /// Data's third-opinion request). Attention does one exp per score (SD 1.5 768 self D40: 9216 x 9216 x 8; a D64 self-attention 4096 x 4096 x 16),
    /// softmax one per element (rows of 4096), SiLU one per element (16M), the GELU-tanh linear one tanh per output (4096 x 2048 -> 8192, against the
    /// same linear without the activation), PowScalar's general path (16M, exponent 2.5). A benchmark: it reports, it does not judge.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "Benchmark")]
    public async Task<string> MathCost_MLHotPaths_Bench() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL))
            throw new UnsupportedTestException("a GPU timing: WebGPU, CUDA, OpenCL");
        var dk = new DiTKernels(accelerator);
        var ew = new ElementWiseKernels(accelerator);
        using var sm = new SoftmaxKernel(accelerator);
        var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, uint>(LtxAttnFillImpl);
        var fillW = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<uint, Stride1D.Dense>, uint, float>(LtxBf16FillImpl);
        async Task<double> Time(Action run)
        {
            run(); await accelerator.SynchronizeAsync();                                            // warm (compile)
            // clocks: short synced bursts leave an NVIDIA GPU in a power-saving state (RTX 4070 measured at 210-615 MHz, P8/P5, through a whole
            // run of this bench, 2026-12-14: D40 attention read 32-34 ms against 17.8 at full clocks). Keep it busy ~1 s first so it reaches P0.
            var ramp = System.Diagnostics.Stopwatch.StartNew();
            while (ramp.ElapsedMilliseconds < 1000) { run(); await accelerator.SynchronizeAsync(); }
            double best = double.MaxValue;
            for (int rep = 0; rep < 5; rep++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                run(); await accelerator.SynchronizeAsync();
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
            }
            return best;
        }
        var notes = new List<string>();
        // attention: packed qkv self-attention, the DiT / SD layout
        foreach (var (N, H, D) in new[] { (9216, 8, 40), (4096, 16, 64) })
        {
            if (!dk.UsesFlashAttention(D)) { notes.Add($"attn D{D}: no flash kernel"); continue; }
            int C = H * D;
            using var qkv = accelerator.Allocate1D<float>((long)N * 3 * C); using var o = accelerator.Allocate1D<float>((long)N * C);
            fill((int)qkv.Length, qkv.View, 5u);
            double ms = await Time(() => dk.Attention(qkv.View, 3 * C, 0, qkv.View, 3 * C, C, 2 * C, default, o.View, N, N, H, D));
            notes.Add($"attn {N}x{N}x{H} D{D} {ms:F2} ms");
        }
        {
            const int rows = 4096, cols = 4096;
            using var s = accelerator.Allocate1D<float>((long)rows * cols);
            fill((int)s.Length, s.View, 6u);
            double ms = await Time(() => sm.Forward(s.View, rows, cols));
            notes.Add($"softmax {rows}x{cols} {ms:F2} ms");
        }
        {
            const int n = 1 << 24;
            using var x = accelerator.Allocate1D<float>(n); using var y = accelerator.Allocate1D<float>(n);
            fill(n, x.View, 7u);
            double silu = await Time(() => dk.Silu(x.View, y.View, n));
            double pw = await Time(() => ew.PowScalar(x.View, 2.5f, y.View, n));
            double sq = await Time(() => ew.PowScalar(x.View, 2f, y.View, n));
            notes.Add($"silu 16M {silu:F2} ms; pow^2.5 (general) 16M {pw:F2} ms; pow^2 16M {sq:F2} ms");
        }
        {
            const int M = 4096, K = 2048, Nn = 8192;
            using var x = accelerator.Allocate1D<float>((long)M * K); using var w = accelerator.Allocate1D<uint>((long)Nn * K / 2);
            using var b = accelerator.Allocate1D<uint>(Nn / 2); using var y = accelerator.Allocate1D<float>((long)M * Nn);
            fill((int)x.Length, x.View, 8u); fillW((int)w.Length, w.View, 9u, 1f / 45f); fillW((int)b.Length, b.View, 10u, 0.1f);
            var wv = w.View.Cast<uint, BFloat16>(); var bv = b.View.Cast<uint, BFloat16>();
            double plain = await Time(() => dk.Linear(x.View, wv, bv, y.View, M, K, Nn));
            double gelu = await Time(() => dk.Linear(x.View, wv, bv, y.View, M, K, Nn, DiTKernels.Act.GeluTanh));
            notes.Add($"linear 4096x2048->8192 {plain:F2} ms, +GELU-tanh {gelu:F2} ms");
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                // the A/B for the WebGPU tiled-GEMM form (12-15): TiledGemm's Vec kernels (lane stores into a vec4-read tile, scalar-backed by SpawnDev.ILGPU
                // 5.4.76 on WebGPU) against the VecW kernels the default takes there (A stored as whole F4s, B scalar); a DiTKernels of its own (the kernel is
                // chosen once, at first use)
                bool was = TiledGemm.EnableVecW;
                TiledGemm.EnableVecW = false;
                try
                {
                    var dkVec = new DiTKernels(accelerator);
                    double vecPlain = await Time(() => dkVec.Linear(x.View, wv, bv, y.View, M, K, Nn));
                    notes.Add($"linear with the Vec form (no VecW) {vecPlain:F2} ms");
                }
                finally { TiledGemm.EnableVecW = was; }
            }
            else if (accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL)
            {
                // the open measurement (12-15, Data: one kernel form unless one is impossible): the portable tiled GEMM (tensor cores off) in its Vec form
                // against VecW on CUDA / OpenCL; fresh DiTKernels each (the kernel is chosen at first use)
                bool tc = DiTKernels.EnableTensorCores, vw = TiledGemm.VecWOnCudaOpenCL;
                DiTKernels.EnableTensorCores = false;
                try
                {
                    TiledGemm.VecWOnCudaOpenCL = false;
                    var dkV = new DiTKernels(accelerator) { PreciseActivations = true };
                    double tV = await Time(() => dkV.Linear(x.View, wv, bv, y.View, M, K, Nn));
                    TiledGemm.VecWOnCudaOpenCL = true;
                    var dkW = new DiTKernels(accelerator) { PreciseActivations = true };
                    double tW = await Time(() => dkW.Linear(x.View, wv, bv, y.View, M, K, Nn));
                    notes.Add($"tiled-GEMM linear (no tensor cores) Vec {tV:F2} ms, VecW {tW:F2} ms");
                }
                finally { DiTKernels.EnableTensorCores = tc; TiledGemm.VecWOnCudaOpenCL = vw; }
            }
        }
        string line = $"{accelerator.AcceleratorType}: " + string.Join("; ", notes);
        Console.WriteLine("[MathCost] " + line);
        return line;
    });
}
