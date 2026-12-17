using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The large conv kernel's split-K (Conv2DKernel.LargeSplitKBelowGroups, 12-11: the browser's 12^2 SD convs ran 20 groups, ~1 TFLOP/s on an RTX 2060) against the same conv
    /// unsplit: the SD 1.5 12^2 shape (1280 -> 1280, 3x3) and an odd one (40 -> 136, 7 x 9, batch 2, stride 2, ReLU: partial tiles, batches, the fused activation).
    /// Forced on every backend (desktop leaves it off). Another sum order, so held to fp32 rounding (1e-5 of the largest value), and it must really have split.
    /// </summary>
    [TestMethod]
    public async Task Conv_LargeSplitK_MatchesUnsplit() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("256-thread groups");
        var conv = new Conv2DKernel(accelerator);
        int savedBelow = Conv2DKernel.LargeSplitKBelowGroups, savedMin = Conv2DKernel.LargeTileMinGroups, savedSmall = Conv2DKernel.SmallTileMaxGroups;
        bool savedWg = Conv2DKernel.UseWinograd3x3;
        bool savedOwn = Kernels.WasmGemm.Enabled;   // Wasm has its own convolutions (Conv2DKernel.Wasm*): off, so this route runs there too
        var report = new List<string>();
        var rng = new Random(7070);
        float[] R(long n) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
        try
        {
            Kernels.WasmGemm.Enabled = false;
            Conv2DKernel.UseWinograd3x3 = false;   // the direct large kernel's split-K (Winograd would take the stride-1 3x3 in the browser)
            Conv2DKernel.LargeTileMinGroups = 0; Conv2DKernel.SmallTileMaxGroups = 0;   // the browser's routing: tiny grids reach the large kernel (desktop sends them to the small-tile one)
            var shapes = new (int InC, int OutC, int H, int W, int Batch, int Stride, int Act)[] { (1280, 1280, 12, 12, 1, 1, Conv2DKernel.ActNone), (40, 136, 7, 9, 2, 2, Conv2DKernel.ActRelu) };
            foreach (var (inC, outC, H, W, batch, stride, act) in shapes)
            {
                if (accelerator.AcceleratorType is AcceleratorType.Wasm or AcceleratorType.CPU && inC > 256) { report.Add($"{inC}->{outC} skipped on {accelerator.AcceleratorType} (size)"); continue; }
                int outH = (H + 2 - 3) / stride + 1, outW = (W + 2 - 3) / stride + 1;
                using var x = accelerator.Allocate1D(R((long)batch * inC * H * W));
                using var wt = accelerator.Allocate1D(R((long)outC * inC * 9));
                using var b = accelerator.Allocate1D(R(outC));
                using var y0 = accelerator.Allocate1D<float>((long)batch * outC * outH * outW);
                using var y1 = accelerator.Allocate1D<float>((long)batch * outC * outH * outW);
                Conv2DKernel.LargeSplitKBelowGroups = 0;
                conv.ForwardPadded(x.View, wt.View, b.View, y0.View, inC, H, W, outC, 3, 3, stride, 1, 1, 1, 1, batch: batch, activation: act);
                long before = conv.LargeSplitKCalls;
                Conv2DKernel.LargeSplitKBelowGroups = 100000;
                conv.ForwardPadded(x.View, wt.View, b.View, y1.View, inC, H, W, outC, 3, 3, stride, 1, 1, 1, 1, batch: batch, activation: act);
                long splits = conv.LargeSplitKCalls - before;
                var a0 = await y0.View.CopyToHostAsync(); var a1 = await y1.View.CopyToHostAsync();
                double maxAbs = 0, maxRef = 1e-30; int differ = 0;
                for (int i = 0; i < a0.Length; i++) { maxRef = Math.Max(maxRef, Math.Abs(a0[i])); double d = Math.Abs(a0[i] - a1[i]); maxAbs = Math.Max(maxAbs, d); if (d != 0) differ++; }
                double rel = maxAbs / maxRef;
                if (splits != 1) throw new Exception($"{inC}->{outC} {H}x{W}: split-K ran {splits} times (want 1) on {accelerator.AcceleratorType}");
                if (!(rel < 1e-5)) throw new Exception($"{inC}->{outC} {H}x{W}: split-K vs unsplit max |d| / max |y| {rel:E2} on {accelerator.AcceleratorType}");
                report.Add($"{inC}->{outC} {H}x{W} b{batch} s{stride}: split-K vs unsplit {rel:E1} relative ({differ} of {a0.Length} values differ in the last bits)");
            }
        }
        finally { Kernels.WasmGemm.Enabled = savedOwn; Conv2DKernel.LargeSplitKBelowGroups = savedBelow; Conv2DKernel.LargeTileMinGroups = savedMin; Conv2DKernel.SmallTileMaxGroups = savedSmall; Conv2DKernel.UseWinograd3x3 = savedWg; conv.Dispose(); }
        return string.Join("; ", report);
    });
}
