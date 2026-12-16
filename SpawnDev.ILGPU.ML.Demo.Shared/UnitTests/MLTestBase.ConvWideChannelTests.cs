using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Convolutions over many input channels (SD's 1280-channel layers) against a float64 host reference, fp32 and fp16 weights: 3x3 padded, strided and
    /// dilated, 1x1, two images a batch, a fused ReLU. On WebGL these run in channel groups (Conv2DKernel.WebGLChunked.cs, 12-16: one thread summing all
    /// 11,520 products was silently aborted on an Apple GPU) and the test checks that path really ran; a narrow one must stay on the one-pass kernel.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Conv_WideChannels_MatchesReference() => await RunTest(async accelerator =>
    {
        using var conv = new Conv2DKernel(accelerator);
        var rng = new Random(1216);
        var notes = new List<string>();
        foreach (var (inC, outC, H, W, k, stride, pad, dil, batch, act) in new[]
        {
            (1280, 6, 5, 4, 3, 1, 1, 1, 1, Conv2DKernel.ActNone), (700, 5, 7, 6, 3, 2, 1, 1, 2, Conv2DKernel.ActRelu),
            (513, 3, 8, 7, 3, 1, 2, 2, 1, Conv2DKernel.ActNone), (2560, 4, 3, 5, 1, 1, 0, 1, 2, Conv2DKernel.ActNone), (16, 5, 6, 6, 3, 1, 1, 1, 1, Conv2DKernel.ActNone),
        })
        {
            float[] R(int n, double s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * s); return a; }
            int eff = dil * (k - 1) + 1, outH = (H + 2 * pad - eff) / stride + 1, outW = (W + 2 * pad - eff) / stride + 1, outLen = batch * outC * outH * outW;
            var x = R(batch * inC * H * W, 1); var b = R(outC, 0.5);
            var wh = Array.ConvertAll(R(outC * inC * k * k, 1 / Math.Sqrt(inC * k * k)), v => (global::ILGPU.Half)v);
            var w = Array.ConvertAll(wh, v => (float)v);   // the fp16 values exactly, so both weight types have one reference
            var want = new double[outLen];
            for (int n = 0, o = 0; n < batch; n++) for (int oc = 0; oc < outC; oc++) for (int oy = 0; oy < outH; oy++) for (int ox = 0; ox < outW; ox++, o++)
            {
                double s = b[oc];
                for (int ic = 0; ic < inC; ic++) for (int ky = 0; ky < k; ky++) for (int kx = 0; kx < k; kx++)
                {
                    int iy = oy * stride + ky * dil - pad, ix = ox * stride + kx * dil - pad;
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W) s += (double)x[((n * inC + ic) * H + iy) * W + ix] * w[((oc * inC + ic) * k + ky) * k + kx];
                }
                want[o] = s;
            }
            using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var bb = accelerator.Allocate1D(b);
            using var whb = accelerator.Allocate1D(wh); using var yb = accelerator.Allocate1D<float>(outLen);
            foreach (bool half in new[] { false, true })
            {
                if (half) conv.ForwardPaddedLowPWeight(xb.View, whb.View, bb.View, yb.View, inC, H, W, outC, k, k, stride, pad, pad, pad, pad, dil, dil, batch);
                else conv.ForwardPadded(xb.View, wb.View, bb.View, yb.View, inC, H, W, outC, k, k, stride, pad, pad, pad, pad, dil, dil, batch, activation: act);
                bool wide = inC * k * k > Conv2DKernel.WebGLSerialConvMax, gl = accelerator.AcceleratorType == AcceleratorType.WebGL;
                if (gl && conv.RanWebGLChunked != wide) throw new Exception($"{inC} channels {k}x{k}: channel groups {(conv.RanWebGLChunked ? "ran" : "did not run")}");
                var got = await yb.View.CopyToHostAsync();
                double worst = 0;
                for (int i = 0; i < outLen; i++) worst = Math.Max(worst, Math.Abs(got[i] - (!half && act == Conv2DKernel.ActRelu ? Math.Max(0, want[i]) : want[i])));
                if (worst > 2e-4) throw new Exception($"{inC}->{outC} {k}x{k} s{stride} d{dil} batch {batch} {(half ? "fp16" : "fp32")} weights: max error {worst:E2} on {BackendName}");
                notes.Add($"{inC}ch {k}x{k} {(half ? "fp16" : "fp32")} {worst:E1}");
            }
        }
        Console.WriteLine("[ConvWide] " + string.Join("; ", notes));
    });
}
