using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>Dav3Inference's transformer block (norm, attention, scale, sum; norm, GELU MLP, scale, sum) against the same in float64, with the fused attention and with the separate steps, 37 tokens.</summary>
    [TestMethod(Timeout = 180000)]
    public async Task TransformerBlock_MatchesFloat64() => await RunTest(async accelerator =>
    {
        const int T = 37, C = TransformerBlock.C, H = TransformerBlock.H, D = TransformerBlock.D, M = TransformerBlock.MLP_DIM; var rnd = new Random(42);
        float[] R(int n, double scale, double add = 0) => Enumerable.Range(0, n).Select(_ => (float)((rnd.NextDouble() * 2 - 1) * scale + add)).ToArray();
        float[] n1 = R(C, .3, 1), b1 = R(C, .1), qkv = R(C * 3 * C, .06), qkvB = R(3 * C, .1), proj = R(C * C, .06), projB = R(C, .1), s1 = R(C, .5, .6), n2 = R(C, .3, 1), b2 = R(C, .1), f1 = R(C * M, .05), f1B = R(M, .1), f2 = R(M * C, .05), f2B = R(C, .1), s2 = R(C, .5, .6), x = R(T * C, 1);

        double[] Norm(double[] v, float[] g, float[] b)
        {
            var o = new double[T * C];
            for (int t = 0; t < T; t++)
            {
                double mean = 0, var = 0; for (int c = 0; c < C; c++) mean += v[t * C + c] / C; for (int c = 0; c < C; c++) var += (v[t * C + c] - mean) * (v[t * C + c] - mean) / C;
                for (int c = 0; c < C; c++) o[t * C + c] = (v[t * C + c] - mean) / Math.Sqrt(var + 1e-6) * g[c] + b[c];
            }
            return o;
        }
        double[] Linear(double[] v, float[] w, float[] b, int K, int N)
        {
            var o = new double[T * N];
            for (int t = 0; t < T; t++) for (int n = 0; n < N; n++) o[t * N + n] = b[n];
            for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) { double a = v[t * K + k]; for (int n = 0; n < N; n++) o[t * N + n] += a * w[k * N + n]; }
            return o;
        }
        // a series of positive terms: exact to the last digits for every argument
        static double Erf64(double z) { double term = z, sum = z; for (int k = 1; k < 400 && Math.Abs(term) > 1e-18 * Math.Abs(sum); k++) sum += term *= 2 * z * z / (2 * k + 1); return 2 / Math.Sqrt(Math.PI) * Math.Exp(-z * z) * sum; }
        var h = x.Select(v => (double)v).ToArray(); var all = Linear(Norm(h, n1, b1), qkv, qkvB, C, 3 * C); var attended = new double[T * C];
        for (int head = 0; head < H; head++)
            for (int t = 0; t < T; t++)
            {
                double At(int part, int row, int d) => all[row * 3 * C + part * C + head * D + d];
                var score = new double[T]; for (int k = 0; k < T; k++) for (int d = 0; d < D; d++) score[k] += At(0, t, d) * At(1, k, d) / Math.Sqrt(D);
                double top = score.Max(), sum = score.Sum(v => Math.Exp(v - top));
                for (int k = 0; k < T; k++) for (int d = 0; d < D; d++) attended[t * C + head * D + d] += Math.Exp(score[k] - top) / sum * At(2, k, d);
            }
        var p = Linear(attended, proj, projB, C, C); for (int i = 0; i < h.Length; i++) h[i] += p[i] * s1[i % C];
        var hidden = Linear(Norm(h, n2, b2), f1, f1B, C, M);
        for (int i = 0; i < hidden.Length; i++) hidden[i] = hidden[i] * 0.5 * (1 + Erf64(hidden[i] / Math.Sqrt(2)));
        var f = Linear(hidden, f2, f2B, M, C); for (int i = 0; i < h.Length; i++) h[i] += f[i] * s2[i % C];

        var owned = new List<IDisposable>(); ArrayView1D<float, Stride1D.Dense> Put(float[] v) { var b = accelerator.Allocate1D(v); owned.Add(b); return b.View; }
        try
        {
            var weights = new TransformerBlock.BlockWeights
            {
                Norm1Weight = Put(n1), Norm1Bias = Put(b1), QkvWeight = Put(qkv), QkvBias = Put(qkvB), ProjWeight = Put(proj), ProjBias = Put(projB), Ls1Gamma = Put(s1),
                Norm2Weight = Put(n2), Norm2Bias = Put(b2), Fc1Weight = Put(f1), Fc1Bias = Put(f1B), Fc2Weight = Put(f2), Fc2Bias = Put(f2B), Ls2Gamma = Put(s2),
            };
            using var registry = new Operators.OperatorRegistry(accelerator); using var fused = new Kernels.FusedAttentionKernel(accelerator); using var buffers = new TransformerBlock.TempBuffers(accelerator, T);
            using var output = accelerator.Allocate1D<float>(T * C); var input = Put(x);
            foreach (bool one in new[] { false, true })
            {
                var block = new TransformerBlock(registry.MatMul, new LayerNormKernel(accelerator), new SoftmaxKernel(accelerator), registry.ElementWise, new AttentionKernels(accelerator), fused) { UseFusedAttention = one };
                block.Forward(input, output.View, weights, T, buffers); await accelerator.SynchronizeAsync(); var got = await output.CopyToHostAsync<float>(0, T * C);
                double worst = 0; int at = 0; for (int i = 0; i < got.Length; i++) { double e = Math.Abs(got[i] - h[i]); if (!(e <= worst)) { worst = e; at = i; } }
                double size = Math.Sqrt(h.Average(v => v * v)); Console.WriteLine($"[TransformerBlock] {accelerator.AcceleratorType}, fused attention {one}: largest difference {worst:E2}, values of rms {size:F2}");
                if (!(worst <= 2e-4 * size)) throw new Exception($"fused attention {one}: token {at / C}, value {at % C} is {got[at]:R}, float64 {h[at]:R}; rms {size:F2}");
            }
        }
        finally { foreach (var b in owned) b.Dispose(); }
    });
}
