using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The 32x32-tile convolution kernel (<see cref="Conv2DKernel.SmallTileMaxGroups"/>) gives the 64x64 kernel's results BIT FOR BIT: the same k terms in the same order with
    /// the same fused multiply-adds per output. Shapes that hit every edge: sizes that are not multiples of the tile or of the 16-wide k block, asymmetric padding, stride 2,
    /// dilation 2, a batch of 2, 3x3 and 1x1 kernels, each activation.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ConvSmallTile_MatchesTheLargeTileKernel_BitForBit() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL)
            throw new UnsupportedTestException("the implicit-GEMM convolution needs 256-thread groups and shared memory");
        var conv = new Conv2DKernel(accelerator);
        // (batch, inC, H, W, outC, k, stride, pads t/l/b/r, dilation, activation)
        var cases = new (int B, int InC, int H, int W, int OutC, int K, int S, int Pt, int Pl, int Pb, int Pr, int D, int Act)[]
        {
            (1, 160, 7, 7, 960, 1, 1, 0, 0, 0, 0, 1, Conv2DKernel.ActNone),       // MobileNetV2's late pointwise: N = 49, the small grid
            (1, 320, 7, 7, 1280, 1, 1, 0, 0, 0, 0, 1, Conv2DKernel.ActRelu6),
            (1, 96, 14, 14, 576, 1, 1, 0, 0, 0, 0, 1, Conv2DKernel.ActRelu6),
            (1, 37, 11, 13, 45, 3, 1, 1, 1, 1, 1, 1, Conv2DKernel.ActRelu),       // nothing a multiple of anything
            (1, 24, 15, 15, 33, 3, 2, 0, 0, 1, 1, 1, Conv2DKernel.ActNone),       // stride 2, SAME pads [0,0,1,1]
            (2, 17, 9, 10, 20, 3, 1, 2, 2, 2, 2, 2, Conv2DKernel.ActRelu6),       // batch 2, dilation 2
            (1, 64, 5, 5, 70, 5, 1, 2, 1, 2, 3, 1, Conv2DKernel.ActRelu),         // 5x5, asymmetric pads
            (1, 320, 24, 24, 320, 3, 1, 1, 1, 1, 1, 1, Conv2DKernel.ActNone),     // SD UNet-like: several 128x128 tiles (the large kernel)
            (2, 45, 19, 23, 200, 3, 2, 0, 1, 1, 0, 1, Conv2DKernel.ActRelu),      // ragged 128 tiles, batch 2, stride 2, asymmetric pads
        };
        var rng = new Random(23);
        int savedSmall = Conv2DKernel.SmallTileMaxGroups, savedSmall1x1 = Conv2DKernel.SmallTileMaxGroups1x1, savedLarge = Conv2DKernel.LargeTileMinGroups;
        bool savedPatch = Conv2DKernel.Use3x3PatchKernel;
        int savedSplit = Conv2DKernel.LargeSplitKBelowGroups;
        Conv2DKernel.LargeSplitKBelowGroups = 0;
        bool savedWg = Conv2DKernel.UseWinograd3x3;
        Conv2DKernel.UseWinograd3x3 = false;   // Winograd is another algorithm (its own test, Conv_Winograd3x3_AtLeastAsAccurateAsDirect); the browser enables it   // split-K sums in another order by design (its own test, Conv_LargeSplitK_MatchesUnsplit); the browser enables it below 32 groups
        Conv2DKernel.Use3x3PatchKernel = false;     // the 64x64 / 32x32 / 128x128 comparisons first; the 3x3 patch kernel is compared below
        Conv2DKernel.SmallTileMaxGroups1x1 = int.MaxValue;   // the 1x1 shapes too
        var report = new List<string>();
        try
        {
            foreach (var (b, inC, h, w, outC, k, s, pt, pl, pb, pr, d, act) in cases)
            {
                int effK = d * (k - 1) + 1;
                int outH = (h + pt + pb - effK) / s + 1, outW = (w + pl + pr - effK) / s + 1;
                var xs = new float[b * inC * h * w]; for (int i = 0; i < xs.Length; i++) xs[i] = (float)(rng.NextDouble() * 2 - 1);
                var ws = new float[outC * inC * k * k]; for (int i = 0; i < ws.Length; i++) ws[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
                var bs = new float[outC]; for (int i = 0; i < bs.Length; i++) bs[i] = (float)(rng.NextDouble() - 0.5);
                using var x = accelerator.Allocate1D(xs); using var wt = accelerator.Allocate1D(ws); using var bias = accelerator.Allocate1D(bs);
                int outLen = b * outC * outH * outW;
                using var yLarge = accelerator.Allocate1D<float>(outLen); using var ySmall = accelerator.Allocate1D<float>(outLen);
                using var y128 = accelerator.Allocate1D<float>(outLen);
                Conv2DKernel.LargeTileMinGroups = int.MaxValue;     // the 64x64 and 32x32 kernels first
                Conv2DKernel.SmallTileMaxGroups = 0;
                conv.ForwardPadded(x.View, wt.View, bias.View, yLarge.View, inC, h, w, outC, k, k, s, pt, pl, pb, pr, d, d, b, s, act);
                Conv2DKernel.SmallTileMaxGroups = int.MaxValue;
                conv.ForwardPadded(x.View, wt.View, bias.View, ySmall.View, inC, h, w, outC, k, k, s, pt, pl, pb, pr, d, d, b, s, act);
                // the 128x128 / 8x8 kernel (12-08), wherever the 1x1 kernel does not take the shape
                Conv2DKernel.SmallTileMaxGroups = 0; Conv2DKernel.LargeTileMinGroups = 0;
                conv.ForwardPadded(x.View, wt.View, bias.View, y128.View, inC, h, w, outC, k, k, s, pt, pl, pb, pr, d, d, b, s, act);
                Conv2DKernel.LargeTileMinGroups = int.MaxValue;
                // the 3x3 patch kernel (12-08) where it applies (3x3, stride 1, dilation 1): against the 64x64 kernel
                if (k == 3 && s == 1 && d == 1)
                {
                    using var yPatch = accelerator.Allocate1D<float>(outLen);
                    Conv2DKernel.Use3x3PatchKernel = true;
                    conv.ForwardPadded(x.View, wt.View, bias.View, yPatch.View, inC, h, w, outC, k, k, s, pt, pl, pb, pr, d, d, b, s, act);
                    Conv2DKernel.Use3x3PatchKernel = false;
                    var lg = await yLarge.View.CopyToHostAsync(); var pt3 = await yPatch.View.CopyToHostAsync();
                    int differP = 0, firstP = -1;
                    for (int i = 0; i < outLen; i++) if (BitConverter.SingleToInt32Bits(lg[i]) != BitConverter.SingleToInt32Bits(pt3[i])) { differP++; if (firstP < 0) firstP = i; }
                    if (differP != 0) throw new Exception($"{inC}->{outC} {h}x{w} 3x3: {differP} of {outLen} outputs of the 3x3 patch kernel differ from the 64x64 kernel (first at {firstP}: {lg[firstP]:R} vs {pt3[firstP]:R})");
                }
                var large = await yLarge.View.CopyToHostAsync();
                var small = await ySmall.View.CopyToHostAsync();
                var big = await y128.View.CopyToHostAsync();
                int differ128 = 0; double maxD128 = 0, maxRef128 = 1e-30; int maxUlp128 = 0;
                for (int i = 0; i < outLen; i++)
                {
                    maxRef128 = Math.Max(maxRef128, Math.Abs(large[i]));
                    if (BitConverter.SingleToInt32Bits(large[i]) != BitConverter.SingleToInt32Bits(big[i]))
                    {
                        differ128++; maxD128 = Math.Max(maxD128, Math.Abs(large[i] - big[i]));
                        maxUlp128 = Math.Max(maxUlp128, Math.Abs(BitConverter.SingleToInt32Bits(large[i]) - BitConverter.SingleToInt32Bits(big[i])));
                    }
                }
                if (differ128 != 0) throw new Exception($"{inC}->{outC} {h}x{w} k{k}: {differ128} of {outLen} outputs of the 128x128 kernel differ from the 64x64 kernel (max |d| {maxD128:E2} of max |y| {maxRef128:E2}, up to {maxUlp128} ulp)");
                int differ = 0, first = -1;
                for (int i = 0; i < outLen; i++)
                    if (BitConverter.SingleToInt32Bits(large[i]) != BitConverter.SingleToInt32Bits(small[i])) { differ++; if (first < 0) first = i; }
                string name = $"b{b} {inC}->{outC} {h}x{w} k{k} s{s} pads {pt},{pl},{pb},{pr} d{d} act{act}";
                if (differ != 0)
                    throw new Exception($"{name}: {differ} of {outLen} outputs differ from the 64x64 kernel (first at {first}: {large[first]:R} vs {small[first]:R})");
                report.Add($"{name}: {outLen} identical");
            }
        }
        finally { Conv2DKernel.SmallTileMaxGroups = savedSmall; Conv2DKernel.SmallTileMaxGroups1x1 = savedSmall1x1; Conv2DKernel.LargeTileMinGroups = savedLarge; Conv2DKernel.Use3x3PatchKernel = savedPatch; Conv2DKernel.LargeSplitKBelowGroups = savedSplit; Conv2DKernel.UseWinograd3x3 = savedWg; }
        Console.WriteLine("[ConvSmallTile] " + string.Join("; ", report));
    });

    /// <summary>
    /// The 128x128 / 8x8 register-blocked fused linear (FusedLinearKernel.LargeTileMinGroups, tools/gen_linear_large.py, 12-08) against the 64x64 / 4x4 one:
    /// bit for bit (the same FMAs in the same order, the same epilogue) for every activation it fuses, at shapes with several 128 tiles and ragged edges
    /// (K not a multiple of the k block). Shapes are chosen so split-K does not take them. Every backend with 256-thread groups.
    /// </summary>
    [TestMethod]
    public async Task FusedLinear_LargeTile_MatchesRegBlocked_BitForBit() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL)
            throw new UnsupportedTestException("the register-blocked linear needs 256-thread groups");
        using var lin = new SpawnDev.ILGPU.ML.Kernels.FusedLinearKernel(accelerator);
        var cases = new (int M, int K, int N)[] { (300, 320, 1280), (130, 77, 200), (257, 640, 129) };
        var acts = new[] { SpawnDev.ILGPU.ML.Kernels.FusedActivation.None, SpawnDev.ILGPU.ML.Kernels.FusedActivation.ReLU, SpawnDev.ILGPU.ML.Kernels.FusedActivation.GELU, SpawnDev.ILGPU.ML.Kernels.FusedActivation.SiLU };
        var rng = new Random(41);
        int saved = SpawnDev.ILGPU.ML.Kernels.FusedLinearKernel.LargeTileMinGroups;
        var report = new List<string>();
        try
        {
            foreach (var (M, K, N) in cases)
            {
                var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
                var wt = new float[K * N]; for (int i = 0; i < wt.Length; i++) wt[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
                var b = new float[N]; for (int i = 0; i < N; i++) b[i] = (float)(rng.NextDouble() - 0.5);
                using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(wt); using var bb = accelerator.Allocate1D(b);
                using var y64 = accelerator.Allocate1D<float>(M * N); using var y128 = accelerator.Allocate1D<float>(M * N);
                foreach (var act in acts)
                {
                    SpawnDev.ILGPU.ML.Kernels.FusedLinearKernel.LargeTileMinGroups = int.MaxValue;
                    lin.Forward(xb.View, wb.View, bb.View, y64.View, M, K, N, act);
                    SpawnDev.ILGPU.ML.Kernels.FusedLinearKernel.LargeTileMinGroups = 0;
                    lin.Forward(xb.View, wb.View, bb.View, y128.View, M, K, N, act);
                    var r64 = await y64.View.CopyToHostAsync(); var r128 = await y128.View.CopyToHostAsync();
                    int differ = 0; for (int i = 0; i < r64.Length; i++) if (BitConverter.SingleToInt32Bits(r64[i]) != BitConverter.SingleToInt32Bits(r128[i])) differ++;
                    if (differ != 0) throw new Exception($"{M}x{K}x{N} {act}: {differ} of {r64.Length} outputs of the 128x128 kernel differ from the 64x64 one");
                    report.Add($"{M}x{K}x{N} {act}: identical");
                }
            }
        }
        finally { SpawnDev.ILGPU.ML.Kernels.FusedLinearKernel.LargeTileMinGroups = saved; }
        // the plain register-blocked MatMul's 128x128 kernel (RegisterBlockedMatMul.LargeTileMinGroups) against its 64x64 one, the same way
        var mm = new SpawnDev.ILGPU.ML.Kernels.RegisterBlockedMatMul(accelerator);
        int savedMm = SpawnDev.ILGPU.ML.Kernels.RegisterBlockedMatMul.LargeTileMinGroups;
        try
        {
            foreach (var (M, K, N) in cases)
            {
                var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
                var wt = new float[K * N]; for (int i = 0; i < wt.Length; i++) wt[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
                using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(wt);
                using var y64 = accelerator.Allocate1D<float>(M * N); using var y128 = accelerator.Allocate1D<float>(M * N);
                SpawnDev.ILGPU.ML.Kernels.RegisterBlockedMatMul.LargeTileMinGroups = int.MaxValue;
                mm.MatMul(xb.View, wb.View, y64.View, M, K, N);
                SpawnDev.ILGPU.ML.Kernels.RegisterBlockedMatMul.LargeTileMinGroups = 0;
                mm.MatMul(xb.View, wb.View, y128.View, M, K, N);
                var r64 = await y64.View.CopyToHostAsync(); var r128 = await y128.View.CopyToHostAsync();
                int differ = 0; for (int i = 0; i < r64.Length; i++) if (BitConverter.SingleToInt32Bits(r64[i]) != BitConverter.SingleToInt32Bits(r128[i])) differ++;
                if (differ != 0) throw new Exception($"MatMul {M}x{K}x{N}: {differ} of {r64.Length} outputs of the 128x128 kernel differ from the 64x64 one");
                report.Add($"MatMul {M}x{K}x{N}: identical");
            }
        }
        finally { SpawnDev.ILGPU.ML.Kernels.RegisterBlockedMatMul.LargeTileMinGroups = savedMm; }
        Console.WriteLine("[LinearLarge] " + string.Join("; ", report));
    });

    /// <summary>
    /// The 32x32-tile kernel against what MobileNetV2's small-grid convolutions take without it (the 64x64 kernel, or the 1x1 kernel where <see cref="Conv2DKernel.Use1x1Kernel"/>
    /// is on) on the desktop backends: 51 calls per sample queued between two syncs (the sync is amortised), medians of 9 samples, off and on alternated. A measurement.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> ConvSmallTile_DesktopAB() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("a desktop GPU measurement");
        var conv = new Conv2DKernel(accelerator);
        var shapes = new (int InC, int OutC, int HW, int K)[] { (160, 960, 7, 1), (960, 160, 7, 1), (320, 1280, 7, 1), (96, 576, 14, 1), (576, 96, 14, 1), (64, 384, 14, 1), (384, 64, 14, 1), (512, 512, 7, 3) };
        var rng = new Random(29);
        int saved = Conv2DKernel.SmallTileMaxGroups, saved1x1 = Conv2DKernel.SmallTileMaxGroups1x1;
        Conv2DKernel.SmallTileMaxGroups1x1 = int.MaxValue;   // measure every shape on the 32x32 kernel (the 1x1 limit is what this measures)
        var lines = new List<string>();
        try
        {
            foreach (var (inC, outC, hw, k) in shapes)
            {
                int pad = k / 2;
                var xs = new float[inC * hw * hw]; for (int i = 0; i < xs.Length; i++) xs[i] = (float)(rng.NextDouble() * 2 - 1);
                var ws = new float[outC * inC * k * k]; for (int i = 0; i < ws.Length; i++) ws[i] = (float)((rng.NextDouble() * 2 - 1) * 0.05);
                using var x = accelerator.Allocate1D(xs); using var w = accelerator.Allocate1D(ws); using var b = accelerator.Allocate1D<float>(outC); using var y = accelerator.Allocate1D<float>((long)outC * hw * hw);
                b.MemSetToZero();
                async Task<double> Sample(int maxGroups)
                {
                    Conv2DKernel.SmallTileMaxGroups = maxGroups;
                    conv.ForwardPadded(x.View, w.View, b.View, y.View, inC, hw, hw, outC, k, k, 1, pad, pad, pad, pad);
                    await accelerator.SynchronizeAsync();
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < 51; i++) conv.ForwardPadded(x.View, w.View, b.View, y.View, inC, hw, hw, outC, k, k, 1, pad, pad, pad, pad);
                    await accelerator.SynchronizeAsync();
                    return sw.Elapsed.TotalMilliseconds * 1000 / 51;
                }
                var off = new List<double>(); var on = new List<double>();
                for (int s = 0; s < 9; s++) { off.Add(await Sample(0)); on.Add(await Sample(int.MaxValue)); }
                off.Sort(); on.Sort();
                lines.Add($"{inC}->{outC} {hw}x{hw} k{k}: {off[4]:F1} / {on[4]:F1} us ({off[4] / on[4]:F2}x)");
            }
        }
        finally { Conv2DKernel.SmallTileMaxGroups = saved; Conv2DKernel.SmallTileMaxGroups1x1 = saved1x1; }
        var report = $"{accelerator.AcceleratorType} small-grid convolutions, without / with the 32x32-tile kernel (1x1 kernel {(Conv2DKernel.Use1x1Kernel ? "on" : "off")}): " + string.Join("; ", lines);
        Console.WriteLine("[ConvSmallTile] " + report);
        return report;
    });
}
