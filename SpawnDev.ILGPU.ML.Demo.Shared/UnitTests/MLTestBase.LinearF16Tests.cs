using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;
using GpuHalf = global::ILGPU.Half;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // y = x W + bias in float64 for the rounded weight, and the relative RMS of what was got.
    private static double LinearError(float[] x, GpuHalf[] w, float[] bias, float[] got, int M, int K, int N, Func<double, double>? act = null)
    {
        double off = 0, all = 0; var weights = new double[w.Length]; for (int i = 0; i < w.Length; i++) weights[i] = (double)(float)w[i];
        var row = new double[N];
        for (int m = 0; m < M; m++)
        {
            for (int n = 0; n < N; n++) row[n] = bias[n];
            for (int k = 0; k < K; k++) { double v = x[m * K + k]; for (int n = 0, at = k * N; n < N; n++, at++) row[n] += v * weights[at]; }
            for (int n = 0; n < N; n++) { double want = act == null ? row[n] : act(row[n]), d = got[m * N + n] - want; off += d * d; all += want * want; }
        }
        return Math.Sqrt(off / Math.Max(1e-300, all));
    }

    /// <summary>
    /// The fp16-weight linear on the tensor cores (<see cref="Conv2DGemm.TryLinearF16TensorCores"/>) against float64: ragged rows, inner sizes that end inside a tile (4304, the vision tower's, and 36), a tile's worth of columns
    /// and less, with and without the split along K, on the sm_80 kernel and the Turing one, whose run must load no sm_80 kernel. The bound is ten times what fp32 sums lose; without x's low halves the error is 1e-4. CUDA.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Linear_Fp16Weights_TensorCores_MatchFloat64() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        int splits = Conv2DGemm.ForceKSplits; bool turing = Conv2DGemm.ForceSm75; var wrong = new List<string>(); var report = new List<string>();
        try
        {
            foreach (var (M, K, N) in new[] { (150, 320, 1304), (77, 4304, 136), (129, 36, 40), (33, 1152, 256), (260, 64, 8) })
            {
                var rnd = new Random(M + K); var x = new float[M * K]; var w = new GpuHalf[K * N]; var bias = new float[N];
                for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * (i % 97 == 0 ? 8f : 1f);
                for (int i = 0; i < w.Length; i++) w[i] = (GpuHalf)(float)((rnd.NextDouble() * 2 - 1) * 0.05);
                for (int i = 0; i < N; i++) bias[i] = (float)(rnd.NextDouble() - 0.5);
                using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var bb = accelerator.Allocate1D(bias); using var yb = accelerator.Allocate1D<float>(M * N);
                foreach (bool sm75 in new[] { false, true })
                    foreach (int forced in new[] { 1, 3 })
                    {
                        Conv2DGemm.ForceKSplits = forced; Conv2DGemm.ForceSm75 = sm75; yb.MemSetToZero();
                        using var gemm = new Conv2DGemm(accelerator);
                        if (!gemm.TryLinearF16TensorCores(xb.View, wb.View, bb.View, yb.View, M, K, N)) throw new Exception($"{M} x {K} x {N}: declined");
                        double error = LinearError(x, w, bias, await yb.CopyToHostAsync<float>(), M, K, N); string row = $"{M} x {K} x {N}{(sm75 ? " Turing" : "")}{(forced > 1 ? " split" : "")}: {error:E1}";
                        report.Add(row); if (!(error < 2e-6)) wrong.Add(row);
                        if (sm75 && gemm.LoadedSm80Kernels) wrong.Add("the Turing run loaded an sm_80 kernel");
                    }
            }
        }
        finally { Conv2DGemm.ForceKSplits = splits; Conv2DGemm.ForceSm75 = turing; }
        Console.WriteLine("[LinearF16] " + string.Join("; ", report));
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// The MatMul and FusedLinear operators with an fp16 weight against float64: batched rows, a bias with every activation, an inner size that ends inside a tile, and shapes the tensor cores do not take (few rows, columns no
    /// multiple of 8). On CUDA the shapes meant for the tensor cores must have gone there, and only those. Every backend.
    /// </summary>
    [TestMethod]
    public async Task Op_Linear_Fp16Weight_MatchesFloat64_AndTakesTheTensorCores() => await RunTest(async accelerator =>
    {
        var wrong = new List<string>(); bool cuda = CudaCaps.TuringTensorCores(accelerator); using var registry = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator);
        double Gelu(double v) => v * 0.5 * (1 + Math.Sign(v) * (1 - Erfc(Math.Abs(v) / Math.Sqrt(2))));
        foreach (var (shape, K, N, op, activation, tensorCores) in new[]
        {
            (new[] { 2, 40, 72 }, 72, 48, "MatMul", "none", true), (new[] { 33, 80 }, 80, 136, "FusedLinear", "none", true), (new[] { 1, 40, 44 }, 44, 64, "FusedLinear", "gelu", true), (new[] { 35, 64 }, 64, 40, "FusedLinear", "silu", true),
            (new[] { 32, 64 }, 64, 24, "FusedLinear", "relu", true), (new[] { 34, 64 }, 64, 24, "FusedLinear", "sigmoid", true), (new[] { 34, 64 }, 64, 24, "FusedLinear", "tanh", true),
            (new[] { 16, 64 }, 64, 48, "MatMul", "none", true), (new[] { 15, 64 }, 64, 48, "MatMul", "none", false), (new[] { 40, 64 }, 64, 37, "MatMul", "none", false), (new[] { 40, 64 }, 64, 37, "FusedLinear", "gelu", false),
        })
        {
            int M = shape.Aggregate(1, (a, b) => a * b) / K; var rnd = new Random(M + N); var x = new float[M * K]; var w = new GpuHalf[K * N]; var bias = new float[N];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1);
            for (int i = 0; i < w.Length; i++) w[i] = (GpuHalf)(float)((rnd.NextDouble() * 2 - 1) * 0.3);
            if (op != "MatMul") for (int i = 0; i < N; i++) bias[i] = (float)(rnd.NextDouble() - 0.5);
            using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var bb = accelerator.Allocate1D(bias); using var yb = accelerator.Allocate1D<float>(M * N);
            var from = new List<Tensor> { new(xb.View, shape), Tensor.FromLowP(wb.View, TensorDataType.Float16, new[] { K, N }, "w") }; if (op != "MatMul") from.Add(new(bb.View, new[] { N }));
            long before = registry.ConvGemm.LinearF16Calls;
            registry.Resolve(op).Execute(new OnnxOpContext
            {
                Inputs = from.ToArray(), Outputs = new[] { new Tensor(yb.View, shape.Take(shape.Length - 1).Append(N).ToArray()) }, Pool = pool, InputNames = new[] { "x", "w", "b" },
                Attributes = op == "MatMul" ? new Dictionary<string, object>() : new Dictionary<string, object> { ["activation"] = activation },
            });
            await accelerator.SynchronizeAsync(); bool taken = registry.ConvGemm.LinearF16Calls > before;
            double error = LinearError(x, w, bias, await yb.CopyToHostAsync<float>(), M, K, N, activation switch
            { "gelu" => Gelu, "relu" => v => Math.Max(v, 0), "silu" => v => v / (1 + Math.Exp(-v)), "sigmoid" => v => 1 / (1 + Math.Exp(-v)), "tanh" => Math.Tanh, _ => null });
            if (!(error < 1e-5) || taken != (cuda && tensorCores)) wrong.Add($"{op} [{string.Join(",", shape)}] x [{K},{N}] {activation}: error {error:E1}, {(taken ? "" : "not ")}on the tensor cores");
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));

        // erfc by its continued fraction for large arguments, the series for small ones: float64 accuracy
        static double Erfc(double v)
        {
            if (v < 2) { double term = v, sum = v; for (int n = 1; n < 60; n++) { term *= -v * v / n; sum += term / (2 * n + 1); } return 1 - 2 / Math.Sqrt(Math.PI) * sum; }
            double f = v; for (int n = 60; n > 0; n--) f = v + n / 2.0 / f; return Math.Exp(-v * v) / (f * Math.Sqrt(Math.PI));
        }
    });

    /// <summary>
    /// A linear with an fp16 weight on the tensor cores, sm_80 and Turing kernels, against the fp32 product it replaces, by rows: from where on does it pay? The shapes of Qwen4's vision tower and of a ViT-B. Medians of 5
    /// after a warm call. CUDA. Lines start with [LinearF16].
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Linear_Fp16Weights_Benchmark() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        int least = Conv2DGemm.LinearF16MinRows; bool turing = Conv2DGemm.ForceSm75; Conv2DGemm.LinearF16MinRows = 1;
        var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, uint>(LtxAttnFillImpl);
        try
        {
            foreach (var (K, N) in new[] { (1152, 1152), (1152, 4304), (4304, 1152), (1152, 3456), (768, 3072), (768, 768) })
                foreach (int M in new[] { 1, 4, 8, 16, 32, 64, 128, 577, 2304 })
                {
                    using var x = accelerator.Allocate1D<float>(M * K); using var w = accelerator.Allocate1D<GpuHalf>(K * N); using var bias = accelerator.Allocate1D<float>(N); using var y = accelerator.Allocate1D<float>(M * N);
                    fill(M * K, x.View, 1); w.MemSetToZero(); bias.MemSetToZero(); using var gemm = new Conv2DGemm(accelerator); var fp32 = new MatMulKernel(accelerator);
                    async Task<double> Time(Action run)
                    {
                        var times = new List<double>(); int calls = 1;
                        for (int r = 0; r < 7; r++)
                        {
                            await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew();
                            for (int i = 0; i < calls; i++) run();
                            await accelerator.SynchronizeAsync(); double ms = t.Elapsed.TotalMilliseconds / calls;
                            if (r > 1) times.Add(ms); else if (r == 1) calls = Math.Clamp((int)(15 / Math.Max(ms, 0.02)), 1, 100);
                        }
                        times.Sort(); return times[2];
                    }
                    void TensorCores() { if (!gemm.TryLinearF16TensorCores(x.View, w.View, bias.View, y.View, M, K, N)) throw new Exception($"{M} x {K} x {N}: declined"); }
                    double was = await Time(() => fp32.MatMulLowPWeight(x.View, w.View, y.View, M, K, N)); Conv2DGemm.ForceSm75 = false; double now = await Time(TensorCores);
                    Conv2DGemm.ForceSm75 = true; double old = await Time(TensorCores); double gflop = 2.0 * M * K * N / 1e9;
                    Console.WriteLine($"[LinearF16] {M} rows, {K} -> {N}: {was:F3} -> {now:F3} ms ({was / now:F2}x, {gflop / now:F1} TFLOPS), Turing kernels {old:F3} ms");
                }
        }
        finally { Conv2DGemm.LinearF16MinRows = least; Conv2DGemm.ForceSm75 = turing; }
    });
}
