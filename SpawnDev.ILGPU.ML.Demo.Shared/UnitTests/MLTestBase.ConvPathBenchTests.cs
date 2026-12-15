using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Where the SD UNet's tensor-core attention time goes (DiTKernels.TryAttentionHeadMajor on MmaAttentionWidths, 12-08): pack (q copy at the scale ratio,
    /// k | v packing), prepare (key mean, three MaxAbs, split, per head), the kernel (per head), unpad; each phase synchronized (DiTKernels.PhaseMs), after a
    /// warm call, at SD 1.5 768 x 768 shapes for batch 1 (8 heads) and batch 4 (32 heads). The useful TFLOP/s counts 4 Sq Sk D a head once. CUDA sm_75+.
    /// </summary>
    [TestMethod]
    public async Task<string> Attn_WidthTensorCores_PhaseBreakdown() => await RunTest(async accelerator =>
    {
        if (!SpawnDev.ILGPU.ML.Kernels.CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        var dit = new Trellis2.DiTKernels(accelerator);
        var shapes = new (int Heads, int S, int D)[] { (8, 9216, 40), (8, 2304, 80), (8, 576, 160), (32, 9216, 40) };
        var rng = new Random(7);
        var lines = new List<string>();
        foreach (var (H, S, D) in shapes)
        {
            float[] R(long n) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
            long n = (long)H * S * D;
            using var q = accelerator.Allocate1D(R(n)); using var k = accelerator.Allocate1D(R(n)); using var v = accelerator.Allocate1D(R(n));
            using var o = accelerator.Allocate1D<float>(n);
            bool Run() => dit.TryAttentionHeadMajor(q.View, k.View, v.View, o.View, H, S, S, D, 0f);
            if (!Run()) throw new Exception($"D={D}: declined");
            await accelerator.SynchronizeAsync();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int r = 0; r < 3; r++) Run();
            await accelerator.SynchronizeAsync();
            double whole = sw.Elapsed.TotalMilliseconds / 3;
            Trellis2.DiTKernels.PhaseMs = new Dictionary<string, double>();
            for (int r = 0; r < 3; r++) Run();
            var ph = Trellis2.DiTKernels.PhaseMs; Trellis2.DiTKernels.PhaseMs = null;
            double tflop = 4.0 * S * S * D * H / 1e12;
            lines.Add($"{H}x{S} D{D} ({tflop * 1000:F0} GFLOP): {whole:F2} ms unsynced; " + string.Join(", ", ph.Select(p => $"{p.Key} {p.Value / 3:F2}"))
                + $"; kernel {tflop / (ph["kernel"] / 3 / 1000):F1} TFLOP/s");
        }
        Console.WriteLine("[AttnPhase] " + string.Join(" | ", lines));
        return string.Join(" | ", lines);
    });

    /// <summary>
    /// Is the portable conv limited by its im2col gather? (12-08: the 128x128 kernel took the browser's fused linear 249 -> 122 ms but its conv only 647 -> 445.)
    /// The large conv kernel and the large linear kernel timed at the SAME GEMM: a 3x3 conv inC -> outC at H x W is M = outC, K = 9 inC, N = H W; the linear
    /// runs X [H W, 9 inC] x W [9 inC, outC] (the same flops, the same tile math). A conv much slower per flop than the linear = the gather (each input read 9x
    /// from global) is the limit. Medians of 5 after a warm call, synced; prints "[ConvVsLinear] ...". Every backend with 256-thread groups.
    /// </summary>
    [TestMethod]
    public async Task<string> Bench_LargeConv_VsLargeLinear_SameGemm() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("256-thread groups");
        if (accelerator.AcceleratorType is AcceleratorType.Wasm or AcceleratorType.CPU) throw new UnsupportedTestException("a GPU benchmark (Wasm passed its 30 s timeout in the 5.8.59 release gate)");
        var conv = new Conv2DKernel(accelerator);
        using var lin = new Kernels.FusedLinearKernel(accelerator);
        int savedC = Conv2DKernel.LargeTileMinGroups, savedL = Kernels.FusedLinearKernel.LargeTileMinGroups;
        Conv2DKernel.LargeTileMinGroups = 0; Kernels.FusedLinearKernel.LargeTileMinGroups = 0;
        var shapes = new (int InC, int OutC, int H)[] { (320, 320, 96), (640, 640, 48), (1280, 1280, 24), (1280, 1280, 12) };   // 12^2: Winograd's small-N case (36 tiles in a 128-wide GEMM tile)
        var rng = new Random(9);
        var lines = new List<string>();
        try
        {
            foreach (var (inC, outC, H) in shapes)
            {
                if (OperatingSystem.IsBrowser() && (long)H * H * 9 * inC * 4 > 256L << 20) { lines.Add($"{inC}->{outC} {H}^2: skipped (linear X over 256 MB)"); continue; }
                float[] R(long n) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
                int K = 9 * inC, N = H * H;
                using var x = accelerator.Allocate1D(R((long)inC * H * H)); using var wc = accelerator.Allocate1D(R((long)outC * K)); using var bc = accelerator.Allocate1D(R(outC));
                using var yc = accelerator.Allocate1D<float>((long)outC * N);
                using var xl = accelerator.Allocate1D(R((long)N * K)); using var wl = accelerator.Allocate1D(R((long)K * outC)); using var yl = accelerator.Allocate1D<float>((long)N * outC);
                void Conv() => conv.ForwardPadded(x.View, wc.View, bc.View, yc.View, inC, H, H, outC, 3, 3, 1, 1, 1, 1, 1);
                void Lin() => lin.Forward(xl.View, wl.View, bc.View, yl.View, N, K, outC, Kernels.FusedActivation.None);
                bool clocksUp = false;
                async Task<double> Time(Action f)
                {
                    f(); await accelerator.SynchronizeAsync();
                    // ~1 s of work before the FIRST measurement: short synced bursts leave an NVIDIA GPU at P8/P5 clocks (see MathCost_MLHotPaths_Bench);
                    // once up, the back-to-back measurements keep it there (once a test: 30 s budget)
                    if (!clocksUp) { var ramp = System.Diagnostics.Stopwatch.StartNew(); while (ramp.ElapsedMilliseconds < 1000) { f(); await accelerator.SynchronizeAsync(); } clocksUp = true; }
                    var t = new List<double>();
                    for (int r = 0; r < 5; r++) { var sw = System.Diagnostics.Stopwatch.StartNew(); f(); await accelerator.SynchronizeAsync(); t.Add(sw.Elapsed.TotalMilliseconds); }
                    t.Sort(); return t[2];
                }
                bool savedPatch = Conv2DKernel.Use3x3PatchKernel, saved3x3 = Conv2DKernel.UseLarge3x3Kernel, savedTm = Conv2DKernel.UseLarge3x3TapMajor, savedWg = Conv2DKernel.UseWinograd3x3;
                double tp, tc, tl, tg, tt, tw, tmErr = 0, wgErr = 0;
                try
                {
                    Conv2DKernel.UseWinograd3x3 = false;   // the direct forms first; Winograd is timed below
                    Conv2DKernel.Use3x3PatchKernel = false;
                    tc = await Time(Conv); tl = await Time(Lin);
                    Conv2DKernel.Use3x3PatchKernel = true;
                    tp = await Time(Conv);
                    Conv2DKernel.Use3x3PatchKernel = false;
                    tc = Math.Min(tc, await Time(Conv)); tl = Math.Min(tl, await Time(Lin));
                    Conv2DKernel.Use3x3PatchKernel = true;
                    tp = Math.Min(tp, await Time(Conv));
                    Conv2DKernel.Use3x3PatchKernel = false; Conv2DKernel.UseLarge3x3Kernel = false;   // the large kernel's general form (runtime kH / kW)
                    tg = await Time(Conv); tg = Math.Min(tg, await Time(Conv));
                    var refOut = await yc.View.CopyToHostAsync();
                    Conv2DKernel.UseLarge3x3Kernel = true; Conv2DKernel.UseLarge3x3TapMajor = true;   // the tap-major experiment (another sum order: compared, not bitwise)
                    tt = await Time(Conv); tt = Math.Min(tt, await Time(Conv));
                    var tmOut = await yc.View.CopyToHostAsync();
                    double refMax = 1e-30;
                    for (int i = 0; i < refOut.Length; i++) { refMax = Math.Max(refMax, Math.Abs(refOut[i])); tmErr = Math.Max(tmErr, Math.Abs(tmOut[i] - refOut[i])); }
                    tmErr /= refMax;
                    if (!(tmErr < 1e-5)) throw new Exception($"tap-major conv {inC}->{outC} {H}^2: max |diff| / max |out| {tmErr:E2} against the (ic, tap) kernel");
                    Conv2DKernel.UseLarge3x3TapMajor = false; Conv2DKernel.UseWinograd3x3 = true;   // Winograd F(2x2, 3x3) (12-11)
                    tw = await Time(Conv); tw = Math.Min(tw, await Time(Conv));
                    var wgOut = await yc.View.CopyToHostAsync();
                    for (int i = 0; i < refOut.Length; i++) wgErr = Math.Max(wgErr, Math.Abs(wgOut[i] - refOut[i]));
                    wgErr /= refMax;
                    if (!(wgErr < 1e-5)) throw new Exception($"Winograd conv {inC}->{outC} {H}^2: max |diff| / max |out| {wgErr:E2} against the (ic, tap) kernel");
                }
                finally { Conv2DKernel.Use3x3PatchKernel = savedPatch; Conv2DKernel.UseLarge3x3Kernel = saved3x3; Conv2DKernel.UseLarge3x3TapMajor = savedTm; Conv2DKernel.UseWinograd3x3 = savedWg; }
                double gflop = 2.0 * outC * K * N / 1e9;
                lines.Add($"{inC}->{outC} {H}^2 ({gflop:F0} GFLOP): large conv {tc:F2} ms ({gflop / tc:F2} TFLOP/s; Winograd {tw:F2} ms = {tc / tw:F2}x, rel diff {wgErr:E1}; general form {tg:F2} ms; tap-major {tt:F2} ms = {gflop / tt:F2}, rel diff {tmErr:E1}), 3x3 patch conv {tp:F2} ms ({gflop / tp:F2}), "
                    + $"linear {tl:F2} ms ({gflop / tl:F2}); large/linear {tc / tl:F2}x, patch/linear {tp / tl:F2}x");
            }
        }
        finally { Conv2DKernel.LargeTileMinGroups = savedC; Kernels.FusedLinearKernel.LargeTileMinGroups = savedL; }
        var line = $"{accelerator.AcceleratorType}: " + string.Join("; ", lines);
        Console.WriteLine("[ConvVsLinear] " + line);
        return line;
    });

    /// <summary>
    /// Where an fp32-weight tensor-core convolution's time goes (Conv2DGemm.RunF32TensorCores, 12-08): each phase synchronized and timed (Conv2DGemm.PhaseMs)
    /// at the SD 1.5 UNet's 768 x 768 batch-1 shapes, after a warm call; the GEMM's TFLOP/s counts the three MMAs' useful flops once. The UNet's 97 convs
    /// were 151 ms of a 0.34 s call (RTX 4070), about 2x the GEMM rate alone would give. CUDA sm_80+.
    /// </summary>
    [TestMethod]
    public async Task<string> Conv_F32TensorCores_PhaseBreakdown() => await RunTest(async accelerator =>
    {
        using var conv = new Kernels.Conv2DGemm(accelerator);
        var shapes = new (int InC, int OutC, int H, int K)[] { (320, 320, 96, 3), (640, 640, 48, 3), (1280, 1280, 24, 3), (1280, 1280, 12, 3), (640, 320, 96, 1) };
        var rng = new Random(5);
        var lines = new List<string>();
        foreach (var (inC, outC, H, k) in shapes)
        {
            if (!conv.SupportsF32TensorCores(1, inC, H, H, outC, k, k, H, H)) throw new UnsupportedTestException("no fp32-weight tensor-core conv here");
            float[] R(long n) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
            using var x = accelerator.Allocate1D(R((long)inC * H * H)); using var w = accelerator.Allocate1D(R((long)outC * inC * k * k));
            using var b = accelerator.Allocate1D(R(outC)); using var y = accelerator.Allocate1D<float>((long)outC * H * H);
            int pad = k / 2;
            void Run() => conv.RunF32TensorCores<float>(x.View, w.View, b.View, y.View, 1, inC, H, H, outC, k, k, 1, 1, pad, pad, 1, 1, H, H);
            Run(); await accelerator.SynchronizeAsync();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int r = 0; r < 5; r++) Run();
            await accelerator.SynchronizeAsync();
            double whole = sw.Elapsed.TotalMilliseconds / 5;
            Kernels.Conv2DGemm.PhaseMs = new Dictionary<string, double>();
            try { for (int r = 0; r < 5; r++) Run(); } finally { }
            var ph = Kernels.Conv2DGemm.PhaseMs; Kernels.Conv2DGemm.PhaseMs = null;
            double gflop = 2.0 * H * H * outC * inC * k * k / 1e9;
            lines.Add($"{inC}->{outC} {H}^2 k{k} ({gflop:F1} GFLOP): {whole:F2} ms unsynced; " + string.Join(", ", ph.Select(p => $"{p.Key} {p.Value / 5:F2}"))
                + $"; GEMM {gflop / (ph["gemm"] / 5):F1} TFLOP/s");
        }
        Console.WriteLine("[ConvPhase] " + string.Join(" | ", lines));
        return string.Join(" | ", lines);
    });

    /// <summary>
    /// Where the fp32 convolution should leave the direct kernel for the tiled GEMM (<see cref="Kernels.Conv2DGemm.RunF32"/>): both paths timed (median of several, after a warm call) over
    /// MobileNetV2's pointwise convolutions, ResNet-sized 3x3 ones and SD-VAE-sized ones. MEASURED first on MobileNetV2 in the browser (2026-11-25): the tiled path made the model's
    /// second run 94 ms against 30 ms on the direct kernels, and its 308 KB shader is 3.9 s of Chrome's cold compile. A measurement: the rule comes from these numbers.
    /// </summary>
    [TestMethod(Timeout = 1800000)]
    public async Task<string> Conv_DirectVsTiled_Crossover() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the GPU backends the tiled GEMM runs on");
        var direct = new Conv2DKernel(accelerator);
        using var tiled = new Kernels.Conv2DGemm(accelerator);
        // (inC, outC, H, W, k): MobileNetV2 pointwise, ResNet 3x3, SD VAE 3x3
        var shapes = new (int InC, int OutC, int H, int W, int K)[]
        {
            (32, 16, 112, 112, 1), (96, 24, 56, 56, 1), (144, 32, 28, 28, 1), (192, 64, 14, 14, 1), (384, 96, 14, 14, 1), (576, 160, 7, 7, 1), (960, 320, 7, 7, 1), (320, 1280, 7, 7, 1),
            (64, 64, 56, 56, 3), (128, 128, 28, 28, 3), (256, 256, 14, 14, 3), (512, 512, 7, 7, 3),
            (128, 128, 128, 128, 3), (256, 256, 64, 64, 3), (512, 512, 64, 64, 3), (256, 256, 128, 128, 3),
            // a 768 x 768 SD VAE decode's high-resolution convs (12-07: the a420 SD 1.5 VAE's fp32 convs took 1182 ms on the direct kernel where the fp16-weight
            // export's took 380 ms on the GEMM; the heaviest, 256 -> 256 at 768^2, 148 vs 64 ms)
            (512, 512, 192, 192, 3), (256, 256, 384, 384, 3), (128, 128, 768, 768, 3), (256, 128, 768, 768, 3), (256, 256, 768, 768, 3),
        };
        const int reps = 11;
        var rng = new Random(11);
        var lines = new List<string>();
        foreach (var (inC, outC, H, W, k) in shapes)
        {
            // the browser's heap holds a few buffers of these at once: the 768^2 VAE shapes (600+ MB each) ran WebGPU out of memory (12-07); desktop lanes only
            if (OperatingSystem.IsBrowser() && (long)H * W * Math.Max(inC, outC) * 4 > 256L << 20) { lines.Add($"{inC}->{outC} {H}x{W} k{k}: skipped in the browser (buffers over 256 MB)"); continue; }
            int pad = k / 2;
            if (!tiled.SupportsExact(1, inC, H, W, outC, k, k, H, W)) { lines.Add($"{inC}->{outC} {H}x{W} k{k}: tiled path does not take it"); continue; }
            var xs = new float[inC * H * W]; for (int i = 0; i < xs.Length; i++) xs[i] = (float)(rng.NextDouble() * 2 - 1);
            var ws = new float[outC * inC * k * k]; for (int i = 0; i < ws.Length; i++) ws[i] = (float)((rng.NextDouble() * 2 - 1) * 0.05);
            var bs = new float[outC]; for (int i = 0; i < bs.Length; i++) bs[i] = (float)(rng.NextDouble() * 0.1);
            using var x = accelerator.Allocate1D(xs); using var w = accelerator.Allocate1D(ws); using var b = accelerator.Allocate1D(bs);
            using var yd = accelerator.Allocate1D<float>((long)outC * H * W); using var yt = accelerator.Allocate1D<float>((long)outC * H * W);
            void Direct() => direct.ForwardPadded(x.View, w.View, b.View, yd.View, inC, H, W, outC, k, k, 1, pad, pad, pad, pad);
            void Tiled() => tiled.RunF32<float>(x.View, w.View, b.View, yt.View, 1, inC, H, W, outC, k, k, 1, 1, pad, pad, 1, 1, H, W);
            async Task<double> Time(Action run)
            {
                run(); await accelerator.SynchronizeAsync();
                var t = new List<double>();
                for (int i = 0; i < reps; i++) { var sw = Stopwatch.StartNew(); run(); await accelerator.SynchronizeAsync(); t.Add(sw.Elapsed.TotalMilliseconds); }
                t.Sort(); return t[reps / 2];
            }
            // interleaved halves (direct, tiled, direct, tiled) so a clock or load drift does not favour one path
            double td1 = await Time(Direct), tt1 = await Time(Tiled), td2 = await Time(Direct), tt2 = await Time(Tiled);
            double td = Math.Min(td1, td2), tt = Math.Min(tt1, tt2);
            var a = await yd.View.CopyToHostAsync(); var c = await yt.View.CopyToHostAsync();
            // the largest difference against the output's own scale (per-element relative error is meaningless where sums cancel to near zero)
            double maxDiff = 0, maxMag = 0; for (int i = 0; i < a.Length; i++) { maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - c[i])); maxMag = Math.Max(maxMag, Math.Abs(a[i])); }
            double maxRel = maxDiff / Math.Max(maxMag, 1e-30);
            double gflop = 2.0 * H * W * outC * inC * k * k / 1e9;
            lines.Add($"{inC}->{outC} {H}x{W} k{k} ({gflop:F3} GFLOP): direct {td:F2} ms, tiled {tt:F2} ms ({(td / tt):F2}x), max diff {maxRel:E1} of the output's range");
            if (maxRel > 1e-5) throw new Exception($"the two paths disagree: {lines[^1]}");
        }
        var report = $"{accelerator.AcceleratorType} median of {reps}: " + string.Join("; ", lines);
        Console.WriteLine("[ConvPath] " + report);
        return report;
    });
}
