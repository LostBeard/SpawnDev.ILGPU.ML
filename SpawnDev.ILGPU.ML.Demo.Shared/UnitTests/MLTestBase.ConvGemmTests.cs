using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The implicit-GEMM 2D Conv (<see cref="Conv2DGemm"/>, fp16 weights, the path the SD VAE and UNet convolutions take) against a float64 CPU reference on the same fp16-rounded weights: a 3x3 same
    /// convolution, a stride-2 one with the asymmetric [0,0,1,1] padding of exported downsamplers, a dilated one, a 1x1 and a non-square-stride one, on a size that is not a tile multiple (17 x 23) with a
    /// batch of 2, with fp32 and with fp16 activations in and out. Relative RMS error must stay below 3e-3 (activations are rounded to fp16 inside the tensor-core path). Red check: a table that
    /// forgets the padding or the batch offset is off by far more.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Conv2DGemm_MatchesCpuReference() => await RunTest(accelerator => Conv2DGemmCheck(accelerator, false));

    /// <summary>The same shapes with fp32 WEIGHTS (the other vision models): the weight is split into a high and a low fp16 half and the convolution is two tiled GEMMs on fp32 activations, so it must match the float64 reference on the
    /// UNROUNDED weights to float precision: relative RMS below 2e-5 with fp32 activations (below 2e-3 with fp16 activations, whose rounding is the error then).</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Conv2DGemm_Fp32Weights_MatchesCpuReference() => await RunTest(accelerator => Conv2DGemmCheck(accelerator, true));

    /// <summary>
    /// The fp32-weight convolution on the tensor cores (Conv2DGemm.RunF32TensorCores, 12-08: fp16 hi + lo activations and weights, three MMAs a step): the same
    /// shapes plus a 128-channel one (several K tiles a tap), against the float64 reference on the unrounded weights; it must reach the portable split path's
    /// fp32-activation bound (relRMS below 2e-5). CUDA sm_80+ with inC a multiple of 32 (the others skip).
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Conv2DGemm_Fp32Weights_TensorCores_MatchesCpuReference() => await RunTest(accelerator => Conv2DGemmCheck(accelerator, true, tensorCores: true));

    /// <summary>The same with the GEMM split three ways along K (Conv2DGemm.ForceKSplits: the low-resolution SD blocks' split-K path, partials reduced in
    /// split order with the bias): the same bound.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Conv2DGemm_Fp32Weights_TensorCores_SplitK_MatchesCpuReference() => await RunTest(async accelerator =>
    {
        int saved = Conv2DGemm.ForceKSplits;
        Conv2DGemm.ForceKSplits = 3;
        try { return await Conv2DGemmCheck(accelerator, true, tensorCores: true); }
        finally { Conv2DGemm.ForceKSplits = saved; }
    });

    /// <summary>The Turing (sm_75, m16n8k8) kernels, forced on any tensor-core card, unsplit and split: the same bound, and no sm_80-only kernel may be loaded
    /// (an RTX 20 card's driver JIT rejects their PTX; the sm_89 JIT accepts it, which is how local.13's attention shipped one).</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Conv2DGemm_Fp32Weights_TensorCores_Sm75_MatchesCpuReference() => await RunTest(async accelerator =>
    {
        bool saved75 = Conv2DGemm.ForceSm75; int savedSplits = Conv2DGemm.ForceKSplits;
        Conv2DGemm.ForceSm75 = true;
        try
        {
            var r1 = await Conv2DGemmCheck(accelerator, true, tensorCores: true, assertNoSm80: true);
            Conv2DGemm.ForceKSplits = 3;
            var r2 = await Conv2DGemmCheck(accelerator, true, tensorCores: true, assertNoSm80: true);
            return r1 + "; split 3: " + r2;
        }
        finally { Conv2DGemm.ForceSm75 = saved75; Conv2DGemm.ForceKSplits = savedSplits; }
    });

    /// <summary>
    /// The dense fp32-weight linear on the tensor cores (Conv2DGemm.LinearF32TensorCores, 12-08: the ONNX FusedLinear path): y = x W + bias with W [K, N],
    /// against float64 on the unrounded values, relRMS below 2e-5 (the fp32-activation bound of the convolution tests). Shapes: SD 1.5's GEGLU projection
    /// (320 -> 2560) at a ragged row count, a 1280-wide square, and a small one crossing no tile. CUDA sm_80+.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Linear_Fp32Weights_TensorCores_MatchesCpuReference() => await RunTest(async accelerator =>
    {
        using var conv = new Conv2DGemm(accelerator);
        var cases = new (int M, int K, int N)[] { (150, 320, 2560), (77, 1280, 1280), (9, 64, 40), (256, 2560, 256) };
        var report = new List<string>();
        var rng = new Random(12);
        int savedSplits = Conv2DGemm.ForceKSplits; bool savedLies = Conv2DGemm.F32AsItLies, saved75 = Conv2DGemm.ForceSm75;
        try
        {
        // the weight read as it lies, on Turing's kernel too, and written out as fp16 hi and lo first; 0: the chosen split (none at these sizes on a big card), 3: the split-K path
        foreach (var (lies, turing) in new[] { (true, false), (true, true), (false, false) })
        foreach (int forced in new[] { 0, 3 })
        foreach (var (M, K, N) in cases)
        {
            Conv2DGemm.ForceKSplits = forced; Conv2DGemm.F32AsItLies = lies; Conv2DGemm.ForceSm75 = turing; long before = conv.LinearF32AsItLiesCalls;
            if (!conv.SupportsLinearF32TensorCores(M, K, N)) throw new UnsupportedTestException($"no tensor-core linear on {accelerator.AcceleratorType}");
            var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            var w = new float[K * N]; for (int i = 0; i < w.Length; i++) w[i] = (float)((rng.NextDouble() * 2 - 1) * 0.05);
            var b = new float[N]; for (int i = 0; i < N; i++) b[i] = (float)(rng.NextDouble() - 0.5);
            var want = new double[M * N];
            for (int m = 0; m < M; m++)
                for (int n = 0; n < N; n++)
                {
                    double acc = b[n];
                    for (int k = 0; k < K; k++) acc += (double)x[m * K + k] * w[k * N + n];
                    want[m * N + n] = acc;
                }
            using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var bb = accelerator.Allocate1D(b);
            using var yb = accelerator.Allocate1D<float>(M * N);
            conv.LinearF32TensorCores(xb.View, wb.View, true, bb.View, yb.View, M, K, N);
            if (conv.LinearF32AsItLiesCalls > before != (lies && M >= Conv2DGemm.LinearF16MinRows)) throw new Exception($"{M}x{K}x{N}: the weight was {(lies ? "written out first" : "read as it lies")}");
            var got = await yb.View.CopyToHostAsync();
            double se = 0, sr = 0; for (int i = 0; i < want.Length; i++) { double d = got[i] - want[i]; se += d * d; sr += want[i] * want[i]; }
            double rel = Math.Sqrt(se / Math.Max(1e-30, sr));
            report.Add($"{M}x{K}x{N}{(forced > 0 ? $" split {forced}" : "")}{(lies ? turing ? " as it lies, sm_75" : " as it lies" : "")}: relRMS {rel:E2}");
            if (!(rel < 2e-5)) throw new Exception($"{M}x{K}x{N}: relRMS {rel:E2}. " + string.Join("; ", report));
        }
        }
        finally { Conv2DGemm.ForceKSplits = savedSplits; Conv2DGemm.F32AsItLies = savedLies; Conv2DGemm.ForceSm75 = saved75; }
        Console.WriteLine("[ConvGemm] linear tensor cores: " + string.Join("; ", report));
        return string.Join("; ", report);
    });

    /// <summary>
    /// The ONNX MatMul operator with a shared 2-D fp32 weight (the bias-less Linear: SD's q / k / v projections) on the tensor-core linear route (12-08), via the
    /// registry: 2-D and batched (rank-3) activations at K a multiple of 32, and a K = 40 shape that must keep the portable kernel; all against float64,
    /// relRMS below 2e-5. Runs on every backend (only CUDA takes the tensor-core route; the others check the same operator).
    /// </summary>
    [TestMethod]
    public async Task Op_MatMul_SharedWeight_TensorCoreRoute_MatchesFloat64() => await RunTest(async accelerator =>
    {
        using var registry = new OperatorRegistry(accelerator);
        using var pool = new BufferPool(accelerator);
        var op = registry.Resolve("MatMul");
        var cases = new (int[] AShape, int K, int N)[] { (new[] { 150, 320 }, 320, 320), (new[] { 2, 77, 768 }, 768, 320), (new[] { 33, 40 }, 40, 64) };
        var rng = new Random(31);
        var report = new List<string>();
        foreach (var (aShape, K, N) in cases)
        {
            int rows = aShape.Aggregate(1, (x, y) => x * y) / K;
            var a = new float[rows * K]; for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
            var b = new float[K * N]; for (int i = 0; i < b.Length; i++) b[i] = (float)((rng.NextDouble() * 2 - 1) * 0.05);
            var at = pool.AllocatePermanent(a, aShape);
            var bt = pool.AllocatePermanent(b, new[] { K, N });
            var outShape = aShape.Take(aShape.Length - 1).Append(N).ToArray();
            var ot = pool.Rent(outShape);
            op.Execute(new OnnxOpContext { Inputs = new[] { at, bt }, Outputs = new[] { ot }, Attributes = new Dictionary<string, object>(), Pool = pool });
            await accelerator.SynchronizeAsync();
            var got = await ot.Data.SubView(0, (long)rows * N).CopyToHostAsync();
            double se = 0, sr = 0;
            for (int m = 0; m < rows; m++)
                for (int n = 0; n < N; n++)
                {
                    double w = 0; for (int k = 0; k < K; k++) w += (double)a[m * K + k] * b[k * N + n];
                    double d = got[m * N + n] - w; se += d * d; sr += w * w;
                }
            double rel = Math.Sqrt(se / Math.Max(1e-30, sr));
            report.Add($"[{string.Join(",", aShape)}] x [{K},{N}] (TC {registry.ConvGemm.SupportsLinearF32TensorCores(rows, K, N)}): relRMS {rel:E2}");
            if (!(rel < 2e-5)) throw new Exception($"MatMul {string.Join(",", aShape)} x {K},{N} on {accelerator.AcceleratorType}: relRMS {rel:E2}. " + string.Join("; ", report));
        }
        Console.WriteLine("[ConvGemm] MatMul op: " + string.Join("; ", report));
        return string.Join("; ", report);
    });

    private async Task<string> Conv2DGemmCheck(Accelerator accelerator, bool f32Weights, bool tensorCores = false, bool assertNoSm80 = false)
    {
        using var conv = new Conv2DGemm(accelerator);
        var cases = new (string Name, int N, int C, int H, int W, int O, int KH, int KW, int SH, int SW, int PT, int PL, int PB, int PR, int DH, int DW)[]
        {
            ("3x3 same", 2, 32, 17, 23, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1),
            ("3x3 stride 2, pads 0,0,1,1", 1, 40, 18, 22, 48, 3, 3, 2, 2, 0, 0, 1, 1, 1, 1),
            ("3x3 dilation 2", 1, 32, 19, 19, 32, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2),
            ("1x1", 2, 64, 9, 11, 32, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1),
            ("3x3 stride 2 x 1", 1, 32, 16, 20, 40, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1),
            ("3x3 128 -> 64", 1, 128, 12, 13, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1),
        };
        var rng = new Random(3);
        var report = new List<string>();
        int ran = 0;
        foreach (var c in cases)
        {
            int taps = c.KH * c.KW, effKH = c.DH * (c.KH - 1) + 1, effKW = c.DW * (c.KW - 1) + 1;
            int outH = (c.H + c.PT + c.PB - effKH) / c.SH + 1, outW = (c.W + c.PL + c.PR - effKW) / c.SW + 1;
            if (!(tensorCores ? conv.SupportsF32TensorCores(c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, outH, outW)
                : f32Weights ? conv.SupportsExact(c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, outH, outW) : conv.Supports(c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, outH, outW))) continue;
            ran++;
            var x = new float[(long)c.N * c.C * c.H * c.W]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            var w = new float[(long)c.O * c.C * taps]; for (int i = 0; i < w.Length; i++) w[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
            var bias = new float[c.O]; for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() - 0.5);
            using var wBuf = accelerator.Allocate1D(w); using var wHalf = accelerator.Allocate1D<global::ILGPU.Half>(w.Length);
            using var biasBuf = accelerator.Allocate1D(bias);
            var cvt = new PrecisionConvertKernels(accelerator);
            cvt.FloatToHalf(wBuf.View, wHalf.View, w.Length);
            // the weights the GEMM sees: fp16-rounded
            var wRounded = new float[w.Length]; for (int i = 0; i < w.Length; i++) wRounded[i] = f32Weights ? w[i] : (float)(System.Half)w[i];
            var xHalfRounded = new float[x.Length]; for (int i = 0; i < x.Length; i++) xHalfRounded[i] = (float)(System.Half)x[i];

            foreach (bool halfAct in new[] { false, true })
            {
                var xs = halfAct ? xHalfRounded : x;
                var want = new float[(long)c.N * c.O * outH * outW];
                for (int b = 0; b < c.N; b++)
                    for (int oc = 0; oc < c.O; oc++)
                        for (int oy = 0; oy < outH; oy++)
                            for (int ox = 0; ox < outW; ox++)
                            {
                                double sum = bias[oc];
                                for (int ic = 0; ic < c.C; ic++)
                                    for (int ky = 0; ky < c.KH; ky++)
                                    {
                                        int iy = oy * c.SH - c.PT + ky * c.DH; if (iy < 0 || iy >= c.H) continue;
                                        for (int kx = 0; kx < c.KW; kx++)
                                        {
                                            int ix = ox * c.SW - c.PL + kx * c.DW; if (ix < 0 || ix >= c.W) continue;
                                            sum += (double)xs[(((long)b * c.C + ic) * c.H + iy) * c.W + ix] * wRounded[((long)oc * c.C + ic) * taps + ky * c.KW + kx];
                                        }
                                    }
                                want[(((long)b * c.O + oc) * outH + oy) * outW + ox] = (float)sum;
                            }
                float[] got;
                if (!halfAct)
                {
                    using var xBuf = accelerator.Allocate1D(x); using var yBuf = accelerator.Allocate1D<float>(want.Length);
                    if (tensorCores) conv.RunF32TensorCores<float>(xBuf.View, wBuf.View, biasBuf.View, yBuf.View, c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, c.SH, c.SW, c.PT, c.PL, c.DH, c.DW, outH, outW);
                    else if (f32Weights) conv.RunF32<float>(xBuf.View, wBuf.View, biasBuf.View, yBuf.View, c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, c.SH, c.SW, c.PT, c.PL, c.DH, c.DW, outH, outW); else conv.Run<float>(xBuf.View, wHalf.View, biasBuf.View, yBuf.View, c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, c.SH, c.SW, c.PT, c.PL, c.DH, c.DW, outH, outW);
                    got = await yBuf.View.CopyToHostAsync();
                }
                else
                {
                    using var xf = accelerator.Allocate1D(x); using var xh = accelerator.Allocate1D<global::ILGPU.Half>(x.Length); using var yh = accelerator.Allocate1D<global::ILGPU.Half>(want.Length);
                    using var yf = accelerator.Allocate1D<float>(want.Length);
                    cvt.FloatToHalf(xf.View, xh.View, x.Length);
                    if (tensorCores) conv.RunF32TensorCores<global::ILGPU.Half>(xh.View, wBuf.View, biasBuf.View, yh.View, c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, c.SH, c.SW, c.PT, c.PL, c.DH, c.DW, outH, outW);
                    else if (f32Weights) conv.RunF32<global::ILGPU.Half>(xh.View, wBuf.View, biasBuf.View, yh.View, c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, c.SH, c.SW, c.PT, c.PL, c.DH, c.DW, outH, outW); else conv.Run<global::ILGPU.Half>(xh.View, wHalf.View, biasBuf.View, yh.View, c.N, c.C, c.H, c.W, c.O, c.KH, c.KW, c.SH, c.SW, c.PT, c.PL, c.DH, c.DW, outH, outW);
                    cvt.HalfToFloat(yh.View, yf.View, want.Length);
                    got = await yf.View.CopyToHostAsync();
                }
                double se = 0, sr = 0; for (int i = 0; i < want.Length; i++) { double d = got[i] - want[i]; se += d * d; sr += (double)want[i] * want[i]; }
                double rel = Math.Sqrt(se / Math.Max(1e-30, sr));
                report.Add($"{c.Name} {(halfAct ? "fp16" : "fp32")} activations: relRMS {rel:E2}");
                if (!(rel < (f32Weights ? (halfAct ? 2e-3 : 2e-5) : (halfAct ? 6e-3 : 3e-3)))) throw new Exception($"{c.Name} ({(halfAct ? "fp16" : "fp32")} activations) on {accelerator.AcceleratorType}: relRMS {rel:E2}");
            }
        }
        if (ran == 0) throw new UnsupportedTestException($"no GEMM path for these convolutions on {accelerator.AcceleratorType}");
        if (assertNoSm80 && conv.LoadedSm80Kernels) throw new Exception("the forced sm_75 path loaded an sm_80-only kernel");
        Console.WriteLine($"[ConvGemm] {(tensorCores ? "tensor cores " : "")}{(f32Weights ? "fp32 weights " : "")}{accelerator.AcceleratorType}: {string.Join("; ", report)}");
        return $"{ran} convolutions";
    }
}
