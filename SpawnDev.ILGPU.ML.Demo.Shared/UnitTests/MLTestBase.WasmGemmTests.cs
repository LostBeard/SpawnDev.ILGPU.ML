using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Wasm's own matrix multiplies (WasmGemm) against the GPU kernels Wasm ran before: the same bits for plain, batched and fused multiplies, column counts that are
    /// no multiple of 8 included, and the time of both at shapes real models use.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task<string> WasmGemm_MatchesTheGpuKernels_BitForBit() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's matrix multiplies");
        var rnd = new Random(23);
        float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        var mm = new MatMulKernel(accelerator); using var lin = new FusedLinearKernel(accelerator);
        var notes = new List<string>();
        bool was = WasmGemm.Enabled;
        try
        {
            async Task Case(string what, int outputs, Action<ArrayView1D<float, Stride1D.Dense>> run, bool timed)
            {
                var got = new float[2][]; var ms = new double[2];
                using var o = accelerator.Allocate1D<float>(outputs);
                for (int own = 0; own < 2; own++)
                {
                    WasmGemm.Enabled = own == 1;
                    run(o.View); await accelerator.SynchronizeAsync();   // compiles
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    run(o.View); await accelerator.SynchronizeAsync();
                    ms[own] = sw.Elapsed.TotalMilliseconds;
                    got[own] = await o.CopyToHostAsync<float>(0, outputs);
                }
                int bad = 0; for (int i = 0; i < outputs; i++) if (BitConverter.SingleToInt32Bits(got[0][i]) != BitConverter.SingleToInt32Bits(got[1][i])) bad++;
                if (bad > 0 || got[1].All(v => v == 0)) throw new Exception($"{what}: {bad} of {outputs} outputs differ");
                if (timed) notes.Add($"{what}: GPU kernel {ms[0]:F0} ms, own {ms[1]:F0} ms");
                if (timed && ms[1] > 1.5 * ms[0]) throw new Exception($"{what}: Wasm's own kernel is slower ({ms[1]:F0} ms against {ms[0]:F0} ms)");
            }
            foreach (var (M, K, N, timed) in new[] { (1, 33, 70, false), (5, 17, 3, false), (70, 40, 77, false), (130, 64, 64, false), (15, 640, 1024, true), (400, 384, 1536, true), (512, 512, 512, true) })
            {
                using var a = accelerator.Allocate1D(R(M * K)); using var b = accelerator.Allocate1D(R(K * N)); using var bias = accelerator.Allocate1D(R(N));
                await Case($"MatMul {M}x{K}x{N}", M * N, o => mm.MatMul(a.View, b.View, o, M, K, N), timed);
                foreach (var act in timed ? new[] { FusedActivation.GELU } : new[] { FusedActivation.None, FusedActivation.ReLU, FusedActivation.GELU, FusedActivation.SiLU })
                    await Case($"Linear {act} {M}x{K}x{N}", M * N, o => lin.Forward(a.View, b.View, bias.View, o, M, K, N, act), timed);
            }
            using var A = accelerator.Allocate1D(R(3 * 20 * 31)); using var B = accelerator.Allocate1D(R(3 * 31 * 45));
            await Case("Batched 3x20x31x45", 3 * 20 * 45, o => mm.BatchedMatMul(A.View, B.View, o, 3, 20, 31, 45), false);
        }
        finally { WasmGemm.Enabled = was; }
        return string.Join("; ", notes);
    });

    /// <summary>Wasm's own NCHW convolution against the definition on the host (strides, dilations, uneven pads, batches, kernels wider than the input), and against the
    /// tiled GPU kernel Wasm ran before, for speed at shapes real models use.</summary>
    [TestMethod(Timeout = 180000)]
    public async Task<string> WasmConv_MatchesHost_AndBeatsTheGpuKernels() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's convolution");
        var rnd = new Random(29);
        float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        using var conv = new Conv2DKernel(accelerator);
        Conv2DKernel.ForceWasmConv = true;
        try {
        foreach (var (n, ic, h, w, oc, kh, kw, s, sw, dh, dw, t, l, b, r, act) in new[]
        {
            (1, 3, 12, 25, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 0), (2, 5, 9, 33, 3, 5, 2, 2, 1, 1, 2, 2, 0, 1, 3, 1), (1, 2, 7, 6, 2, 3, 9, 1, 1, 2, 1, 4, 5, 0, 5, 2), (1, 4, 1, 40, 6, 1, 7, 1, 3, 1, 2, 0, 9, 0, 4, 0),
            (3, 1, 16, 16, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0), (2, 6, 23, 19, 7, 3, 3, 2, 1, 2, 1, 2, 1, 0, 2, 1), (1, 5, 21, 121, 9, 3, 5, 1, 1, 1, 2, 1, 4, 1, 4, 2),
        })
        foreach (long copy in new[] { 0, 16L << 20, 1 })   // without the copy, with it in one piece, and one output row at a time
        {
            Conv2DKernel.WasmConvPacked = copy > 0; Conv2DKernel.WasmConvPackFloats = Math.Max(1, copy);
            int oh = (h + t + b - dh * (kh - 1) - 1) / s + 1, ow = (w + l + r - dw * (kw - 1) - 1) / sw + 1;
            var x = R(n * ic * h * w); var k = R(oc * ic * kh * kw); var bias = R(oc); var want = new double[n * oc * oh * ow];
            for (int i = 0; i < n; i++) for (int c = 0; c < oc; c++) for (int y = 0; y < oh; y++) for (int q = 0; q < ow; q++)
            {
                double sum = bias[c];
                for (int m = 0; m < ic; m++) for (int u = 0; u < kh; u++) for (int v = 0; v < kw; v++)
                {
                    int iy = y * s - t + u * dh, ix = q * sw - l + v * dw;
                    if (iy >= 0 && iy < h && ix >= 0 && ix < w) sum += (double)x[((i * ic + m) * h + iy) * w + ix] * k[((c * ic + m) * kh + u) * kw + v];
                }
                want[((i * oc + c) * oh + y) * ow + q] = act == 1 ? Math.Max(0, sum) : act == 2 ? Math.Clamp(sum, 0, 6) : sum;
            }
            using var xB = accelerator.Allocate1D(x); using var kB = accelerator.Allocate1D(k); using var bB = accelerator.Allocate1D(bias); using var o = accelerator.Allocate1D<float>(want.Length);
            conv.ForwardPadded(xB.View, kB.View, bB.View, o.View, ic, h, w, oc, kh, kw, s, t, l, b, r, dh, dw, n, sw, act);
            await CheckConv1D(accelerator, o, want, $"Conv2D n{n} {ic}->{oc} {h}x{w} k{kh}x{kw} s{s}x{sw} d{dh}x{dw} pads {t},{l},{b},{r} act {act}");
        }
        } finally { Conv2DKernel.ForceWasmConv = false; Conv2DKernel.WasmConvPackFloats = 16L << 20; Conv2DKernel.WasmConvPacked = null; }
        var notes = new List<string>(); bool was = WasmGemm.Enabled;
        try
        {
            foreach (var (ic, size, oc, k) in new[] { (64, 128, 64, 3), (256, 32, 256, 3), (32, 256, 32, 3), (256, 32, 512, 1), (16, 128, 32, 5) })
            {
                using var x = accelerator.Allocate1D(R(ic * size * size)); using var w = accelerator.Allocate1D(R(oc * ic * k * k)); using var b = accelerator.Allocate1D(R(oc));
                using var o = accelerator.Allocate1D<float>(oc * size * size);
                var ms = new double[2];
                for (int own = 0; own < 2; own++)
                {
                    WasmGemm.Enabled = own == 1; Conv2DKernel.ForceWasmConv = own == 1;
                    for (int pass = 0; pass < 2; pass++)   // the first compiles
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        conv.Forward(x.View, w.View, b.View, o.View, ic, size, size, oc, k, k, 1, k / 2); await accelerator.SynchronizeAsync();
                        ms[own] = sw.Elapsed.TotalMilliseconds;
                    }
                }
                bool applies = Conv2DKernel.WasmConvApplies(ic, k, k, size, size);
                notes.Add($"{ic}->{oc} {size}x{size} k{k}: GPU kernel {ms[0]:F0} ms, own {ms[1]:F0} ms ({(applies ? "own" : "GPU kernel")} is used)");
                if (applies && ms[1] > 1.5 * ms[0]) throw new Exception($"the routing picks the slower kernel: {notes[^1]}");
            }
        }
        finally { WasmGemm.Enabled = was; Conv2DKernel.ForceWasmConv = false; }
        return string.Join("; ", notes);
    });

    /// <summary>
    /// Wasm's packed convolution with fp16 activations and weights (the precision-aware path of SD-Turbo's VAE and UNet): against the definition in double on the same
    /// fp16 values, one fp16 rounding of the output allowed; and with fp32 activations and the same fp16 weights (fp32 output). Dilations, uneven pads, output channels that are no multiple of 4, the copy in one piece and a row at a time.
    /// Then the time at VAE shapes (run 249, before: ~6.8 s each on the emulated-group implicit GEMM).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> WasmConvHalf_MatchesHost() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's convolution");
        var rnd = new Random(31);
        global::ILGPU.Half[] H(int n) => Enumerable.Range(0, n).Select(_ => (global::ILGPU.Half)(float)(rnd.NextDouble() * 2 - 1)).ToArray();
        using var conv = new Conv2DKernel(accelerator);
        int before = Conv2DKernel.WasmPackedHalfCount;
        try
        {
            foreach (var (ic, h, w, oc, kh, kw, s, dh, dw, t, l, bo, r) in new[]
            {
                (3, 12, 25, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1), (5, 9, 33, 6, 5, 2, 2, 1, 2, 2, 0, 1, 3), (2, 7, 6, 3, 3, 9, 1, 2, 1, 4, 5, 0, 5), (8, 21, 40, 9, 3, 3, 1, 1, 1, 1, 1, 1, 1),
            })
            foreach (long copy in new[] { 16L << 20, 1 })
            {
                Conv2DKernel.WasmConvPacked = true; Conv2DKernel.WasmConvPackFloats = copy;
                int oh = (h + t + bo - dh * (kh - 1) - 1) / s + 1, ow = (w + l + r - dw * (kw - 1) - 1) + 1;
                var x = H(ic * h * w); var k = H(oc * ic * kh * kw); var bias = Enumerable.Range(0, oc).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
                var want = new double[oc * oh * ow];
                for (int c = 0; c < oc; c++) for (int y = 0; y < oh; y++) for (int q = 0; q < ow; q++)
                {
                    double sum = bias[c];
                    for (int m = 0; m < ic; m++) for (int u = 0; u < kh; u++) for (int v = 0; v < kw; v++)
                    {
                        int iy = y * s - t + u * dh, ix = q - l + v * dw;
                        if (iy >= 0 && iy < h && ix >= 0 && ix < w) sum += (double)(float)x[(m * h + iy) * w + ix] * (float)k[((c * ic + m) * kh + u) * kw + v];
                    }
                    want[(c * oh + y) * ow + q] = sum;
                }
                using var xB = accelerator.Allocate1D(x); using var kB = accelerator.Allocate1D(k); using var bB = accelerator.Allocate1D(bias);
                using var o = accelerator.Allocate1D<global::ILGPU.Half>(want.Length);
                string what = $"fp16 conv {ic}->{oc} {h}x{w} k{kh}x{kw} s{s} d{dh}x{dw} pads {t},{l},{bo},{r} copy {copy}";
                if (!conv.TryWasmPackedHalf(xB.View, kB.View, bB.View, o.View, ic, h, w, oc, kh, kw, s, 1, t, l, oh, ow, dh, dw)) throw new Exception($"{what}: did not take the route");
                var got = await o.CopyToHostAsync();
                for (int i = 0; i < want.Length; i++)
                {
                    double err = Math.Abs((float)got[i] - want[i]), tol = 2e-3 * Math.Max(1, Math.Abs(want[i]));   // one fp16 rounding (2^-11) and fp32 sums
                    if (!(err <= tol)) throw new Exception($"{what}: element {i} = {(float)got[i]}, want {want[i]:G6}");
                }
                // fp32 activations with the same fp16 weights (what SD-Turbo's VAE and UNet run): fp32 sums, no output rounding
                using var xF = accelerator.Allocate1D(x.Select(v => (float)v).ToArray()); using var oF = accelerator.Allocate1D<float>(want.Length);
                if (!conv.TryWasmPackedHalfWeight(xF.View, kB.View, bB.View, oF.View, 1, ic, h, w, oc, kh, kw, s, 1, t, l, oh, ow, dh, dw)) throw new Exception($"{what}, fp32 activations: did not take the route");
                var gotF = await oF.CopyToHostAsync();
                for (int i = 0; i < want.Length; i++)
                    if (!(Math.Abs(gotF[i] - want[i]) <= 1e-4 * Math.Max(1, Math.Abs(want[i])))) throw new Exception($"{what}, fp32 activations: element {i} = {gotF[i]}, want {want[i]:G6}");
            }
        }
        finally { Conv2DKernel.WasmConvPackFloats = 16L << 20; Conv2DKernel.WasmConvPacked = null; }
        if (Conv2DKernel.WasmPackedHalfCount - before != 16) throw new Exception($"the route counter moved {Conv2DKernel.WasmPackedHalfCount - before}, want 16");
        var notes = new List<string>();
        foreach (var (ic, size, oc) in new[] { (512, 32, 512), (512, 64, 512), (256, 128, 256), (128, 256, 128) })   // SD-Turbo's VAE decoder at 256x256
        {
            using var x = accelerator.Allocate1D(H(ic * size * size)); using var w = accelerator.Allocate1D(H(oc * ic * 9)); using var b = accelerator.Allocate1D(new float[oc]);
            using var o = accelerator.Allocate1D<global::ILGPU.Half>(oc * size * size);
            double ms = 0;
            for (int pass = 0; pass < 2; pass++)   // the first compiles
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                if (!conv.TryWasmPackedHalf(x.View, w.View, b.View, o.View, ic, size, size, oc, 3, 3, 1, 1, 1, 1, size, size, 1, 1)) throw new Exception($"{ic}->{oc} {size}x{size}: did not take the route");
                await accelerator.SynchronizeAsync(); ms = sw.Elapsed.TotalMilliseconds;
            }
            double gflop = 2.0 * ic * 9 * oc * size * size / 1e9;
            notes.Add($"{ic}->{oc} {size}x{size} 3x3: {ms:F0} ms ({gflop / (ms / 1000):F1} GFLOP/s)");
        }
        Console.WriteLine("[WasmConvHalf] " + string.Join("; ", notes));
        return string.Join("; ", notes);
    });

    /// <summary>Wasm's row-a-thread layer and RMS norms against the GPU kernels (a 256-thread group a row, emulated on CPU workers): same values, and faster.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> WasmNorms_MatchTheGpuKernels_AndAreFaster() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's normalizations");
        const int C = 384; var rnd = new Random(37); var notes = new List<string>();
        float[] R(int n, float add = 0) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 4 - 1.5) + add).ToArray();
        using var layer = new LayerNormKernel(accelerator); using var norms = new NormalizationKernels(accelerator);
        bool was = WasmGemm.Enabled;
        try
        {
            foreach (int rows in new[] { 1, 1370 })
            {
                using var a = accelerator.Allocate1D(R(rows * C)); using var b = accelerator.Allocate1D(R(rows * C)); using var g = accelerator.Allocate1D(R(C, 1)); using var h = accelerator.Allocate1D(R(C));
                using var o = accelerator.Allocate1D<float>(rows * C); using var sum = accelerator.Allocate1D<float>(rows * C);
                foreach (var (name, run) in new (string, Action)[]
                {
                    ("LayerNorm", () => layer.Forward(a.View, o.View, g.View, h.View, rows, C)),
                    ("RMSNorm", () => norms.RMSNorm(a.View, o.View, g.View, rows, C, 1e-6f)),
                    ("Add + RMSNorm", () => { if (!norms.AddRMSNormFused(a.View, b.View, sum.View, o.View, g.View, rows, C, 1e-6f, 1)) throw new Exception("AddRMSNormFused declined"); }),
                })
                {
                    var ms = new double[2]; var got = new float[2][];
                    for (int own = 0; own < 2; own++)
                    {
                        WasmGemm.Enabled = own == 1; ms[own] = double.MaxValue;
                        for (int pass = 0; pass < 5; pass++)   // the first compiles
                        {
                            var sw = System.Diagnostics.Stopwatch.StartNew(); run(); await accelerator.SynchronizeAsync();
                            if (pass > 0) ms[own] = Math.Min(ms[own], sw.Elapsed.TotalMilliseconds);
                        }
                        got[own] = await o.CopyToHostAsync<float>(0, rows * C);
                    }
                    float worst = 0; for (int i = 0; i < got[0].Length; i++) worst = Math.Max(worst, Math.Abs(got[0][i] - got[1][i]));
                    string note = $"{name} {rows}x{C}: GPU kernel {ms[0]:F1} ms, own {ms[1]:F1}"; notes.Add(note);
                    if (got[1].All(v => v == 0) || !(worst <= 2e-5f)) throw new Exception($"{note}: they differ by {worst:E2}");
                    if (ms[1] > 1.2 * ms[0]) throw new Exception($"{note}: the own kernel is slower");
                }
            }
        }
        finally { WasmGemm.Enabled = was; }
        return string.Join("; ", notes);
    });
}
