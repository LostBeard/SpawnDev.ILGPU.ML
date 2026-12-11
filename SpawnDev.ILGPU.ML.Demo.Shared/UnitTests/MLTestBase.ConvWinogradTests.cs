using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Winograd F(2x2, 3x3) (Conv2DKernel.UseWinograd3x3, 12-11) must be AT LEAST AS ACCURATE as the direct large kernel it replaces: both against an fp64 reference,
    /// on a fixed sample of outputs (the full fp64 conv is too slow in the browser's test host). Shapes: SD 1.5's 320 -> 320 (24 x 24), an odd one (64 -> 136,
    /// 13 x 11, batch 2, ReLU: partial 2x2 tiles at both edges, batches, the fused activation) and a pad-0 one (40 -> 72, 9 x 10). numpy (the plan's "Winograd"
    /// section) puts Winograd at 0.30-0.55x the direct max error; held here to max and RMS error no worse than direct's. It must really have run Winograd.
    /// </summary>
    [TestMethod]
    public async Task Conv_Winograd3x3_AtLeastAsAccurateAsDirect() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("256-thread groups");
        var conv = new Conv2DKernel(accelerator);
        bool savedWg = Conv2DKernel.UseWinograd3x3;
        int savedBelow = Conv2DKernel.LargeSplitKBelowGroups, savedMin = Conv2DKernel.LargeTileMinGroups, savedSmall = Conv2DKernel.SmallTileMaxGroups;
        var report = new List<string>();
        var rng = new Random(9090);
        float[] R(long n, double scale) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * scale); return a; }
        try
        {
            Conv2DKernel.LargeTileMinGroups = 0; Conv2DKernel.SmallTileMaxGroups = 0;   // every shape reaches the large route (where Winograd sits)
            Conv2DKernel.LargeSplitKBelowGroups = 0;                                     // the direct reference is the unsplit kernel
            var shapes = new (int InC, int OutC, int H, int W, int Batch, int Pad, int Act)[]
            {
                (320, 320, 24, 24, 1, 1, Conv2DKernel.ActNone),
                (64, 136, 13, 11, 2, 1, Conv2DKernel.ActRelu),
                (40, 72, 9, 10, 1, 0, Conv2DKernel.ActNone),
            };
            foreach (var (inC, outC, H, W, batch, pad, act) in shapes)
            {
                if (accelerator.AcceleratorType is AcceleratorType.Wasm or AcceleratorType.CPU && inC > 100) { report.Add($"{inC}->{outC} skipped on {accelerator.AcceleratorType} (size)"); continue; }
                int outH = H + 2 * pad - 2, outW = W + 2 * pad - 2;
                long outLen = (long)batch * outC * outH * outW;
                var hx = R((long)batch * inC * H * W, 1.0);
                var hw = R((long)outC * inC * 9, 1.0 / Math.Sqrt(inC * 9));
                var hb = R(outC, 0.1);
                using var x = accelerator.Allocate1D(hx);
                using var wt = accelerator.Allocate1D(hw);
                using var b = accelerator.Allocate1D(hb);
                using var yD = accelerator.Allocate1D<float>(outLen);
                using var yW = accelerator.Allocate1D<float>(outLen);
                Conv2DKernel.UseWinograd3x3 = false;
                conv.ForwardPadded(x.View, wt.View, b.View, yD.View, inC, H, W, outC, 3, 3, 1, pad, pad, pad, pad, batch: batch, activation: act);
                long before = conv.WinogradCalls;
                Conv2DKernel.UseWinograd3x3 = true;
                conv.ForwardPadded(x.View, wt.View, b.View, yW.View, inC, H, W, outC, 3, 3, 1, pad, pad, pad, pad, batch: batch, activation: act);
                long ran = conv.WinogradCalls - before;
                var dD = await yD.View.CopyToHostAsync(); var dW = await yW.View.CopyToHostAsync();
                if (ran != 1) throw new Exception($"{inC}->{outC} {H}x{W}: Winograd ran {ran} times (want 1) on {accelerator.AcceleratorType}");

                // fp64 reference on a fixed sample of outputs (every output when small)
                int samples = (int)Math.Min(outLen, 3000);
                var srng = new Random(4242);
                double eD = 0, eW = 0, sD = 0, sW = 0, sR = 0, maxRef = 1e-30;
                for (int s = 0; s < samples; s++)
                {
                    long idx = outLen <= 3000 ? s : (long)(srng.NextDouble() * outLen);
                    int ox = (int)(idx % outW); long r1 = idx / outW; int oy = (int)(r1 % outH); long r2 = r1 / outH; int oc = (int)(r2 % outC); int bi = (int)(r2 / outC);
                    double acc = hb[oc];
                    for (int ic = 0; ic < inC; ic++)
                        for (int ky = 0; ky < 3; ky++)
                        {
                            int iy = oy + ky - pad; if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < 3; kx++)
                            {
                                int ix = ox + kx - pad; if (ix < 0 || ix >= W) continue;
                                acc += (double)hw[((long)oc * inC + ic) * 9 + ky * 3 + kx] * hx[(((long)bi * inC + ic) * H + iy) * W + ix];
                            }
                        }
                    if (act == Conv2DKernel.ActRelu && acc < 0) acc = 0;
                    double ed = Math.Abs(dD[idx] - acc), ew = Math.Abs(dW[idx] - acc);
                    eD = Math.Max(eD, ed); eW = Math.Max(eW, ew); sD += ed * ed; sW += ew * ew; sR += acc * acc; maxRef = Math.Max(maxRef, Math.Abs(acc));
                }
                double rmsD = Math.Sqrt(sD / samples), rmsW = Math.Sqrt(sW / samples), rmsR = Math.Sqrt(sR / samples) + 1e-30;
                string line = $"{inC}->{outC} {H}x{W} b{batch} p{pad}: max err direct {eD / maxRef:E2} Winograd {eW / maxRef:E2}, rms direct {rmsD / rmsR:E2} Winograd {rmsW / rmsR:E2} ({samples} samples)";
                if (!(eW <= eD) || !(rmsW <= rmsD)) throw new Exception($"Winograd less accurate than direct on {accelerator.AcceleratorType}: {line}");
                report.Add(line);
            }
        }
        finally
        {
            Conv2DKernel.UseWinograd3x3 = savedWg; Conv2DKernel.LargeSplitKBelowGroups = savedBelow; Conv2DKernel.LargeTileMinGroups = savedMin; Conv2DKernel.SmallTileMaxGroups = savedSmall;
            conv.Dispose();
        }
        return string.Join("; ", report);
    });
}
