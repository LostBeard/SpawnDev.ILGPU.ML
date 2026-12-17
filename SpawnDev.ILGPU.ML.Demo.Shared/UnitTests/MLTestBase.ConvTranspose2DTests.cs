using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>The 2-D transposed convolution against the definition (every input spread over the kernel): strides above, at and below the kernel size, paddings, output
    /// paddings, uneven kernels and a batch. Its kernel computes which taps meet an input; one tap too many or too few shows at the edges.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task ConvTranspose2D_StridesPadsOutputPads_MatchesHost() => await RunTest(async accelerator =>
    {
        var rnd = new Random(53);
        float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        using var conv = new ConvTranspose2DKernel(accelerator);
        foreach (var (n, ic, h, w, oc, kh, kw, s, p, oph, opw) in new[]
        {
            (1, 3, 5, 7, 4, 4, 4, 2, 1, 0, 0), (1, 2, 6, 5, 3, 3, 3, 2, 1, 1, 1), (2, 3, 4, 6, 2, 2, 2, 2, 0, 0, 0), (1, 2, 5, 4, 3, 3, 3, 1, 1, 0, 0),
            (1, 2, 3, 4, 2, 2, 2, 3, 0, 1, 2), (1, 1, 1, 1, 2, 5, 5, 2, 2, 1, 0), (2, 2, 4, 3, 2, 5, 3, 3, 1, 2, 1), (1, 2, 3, 3, 1, 7, 7, 4, 3, 3, 2),
        })
        {
            int oh = (h - 1) * s - 2 * p + kh + oph, ow = (w - 1) * s - 2 * p + kw + opw;
            var x = R(n * ic * h * w); var k = R(ic * oc * kh * kw); var bias = R(oc); var want = new double[n * oc * oh * ow];
            for (int i = 0; i < want.Length; i++) want[i] = bias[i / (oh * ow) % oc];
            for (int i = 0; i < n; i++) for (int a = 0; a < ic; a++) for (int y = 0; y < h; y++) for (int q = 0; q < w; q++)
                for (int c = 0; c < oc; c++) for (int u = 0; u < kh; u++) for (int v = 0; v < kw; v++)
                {
                    int oy = y * s + u - p, ox = q * s + v - p;
                    if (oy >= 0 && oy < oh && ox >= 0 && ox < ow)
                        want[((i * oc + c) * oh + oy) * ow + ox] += (double)x[((i * ic + a) * h + y) * w + q] * k[((a * oc + c) * kh + u) * kw + v];
                }
            using var xB = accelerator.Allocate1D(x); using var kB = accelerator.Allocate1D(k); using var bB = accelerator.Allocate1D(bias); using var o = accelerator.Allocate1D<float>(want.Length);
            conv.Forward(xB.View, kB.View, bB.View, o.View, ic, h, w, oc, kh, kw, s, p, n, oph, opw);
            await CheckConv1D(accelerator, o, want, $"ConvTranspose2D n{n} {ic}->{oc} {h}x{w} k{kh}x{kw} s{s} p{p} output pads {oph},{opw}");
        }
    });
}
