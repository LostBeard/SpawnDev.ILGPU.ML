using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The kernels that reduce across a group (shared memory + barriers), each against a CPU oracle on EVERY lane - so on WebGL, which has no group reductions
    /// and stores one value per thread at its own index, their flat forms (Kernels.GroupReduce) are checked, and elsewhere the group forms. Data's scan for
    /// SpawnDev.ILGPU 5.4.63 (2026-12-01: WebGL now throws at launch where these used to compute wrong values silently): the per-head RMS norm (qwen3, both
    /// layouts, values outside the heads copied through), the SkinTokens bf16 GEMV, LTX's channel statistics (plain and affine), Gemma 3's normalised stack
    /// and the Q8_0 regrouping (4100 spans: past the flat form's 4096-span chunk).
    /// </summary>
    [TestMethod]
    public async Task GroupReduce_KernelsMatchOracle_OnEveryLane() => await RunTest(async accelerator =>
    {
        var rng = new Random(20261201);
        float[] Rand(int n, float s = 1f) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * s).ToArray();
        async Task<float[]> Host(MemoryBuffer1D<float, Stride1D.Dense> b) { await accelerator.SynchronizeAsync(); return await b.CopyToHostAsync<float>(0, b.Length); }
        var failures = new List<string>();
        void Close(string what, float[] got, double[] want, double rel)
        {
            for (int i = 0; i < want.Length; i++)
                if (Math.Abs(got[i] - want[i]) > rel * Math.Max(1, Math.Abs(want[i]))) { failures.Add($"{what}[{i}] = {got[i]}, want {want[i]:G7}"); return; }
        }
        string form = SpawnDev.ILGPU.ML.Kernels.GroupReduce.Supported(accelerator) ? "group" : "flat";
        // which forms ran, in the log (PMT_CONSOLE_LOG=[GroupReduce]): a red-check that forces the group forms on WebGL must be seen to have done so
        Console.WriteLine($"[GroupReduce] {BackendName}: {form} forms (group size limit {accelerator.MaxNumThreadsPerGroup})");

        // 1. per-head RMS norm: joined q|k (4 q heads + 2 k heads, then 40 values that are not heads) and one weight from a column offset
        {
            const int D = 64, rows = 3; const float eps = 1e-6f;
            using var hn = new SpawnDev.ILGPU.ML.Pipelines.HeadRmsNorm(accelerator, D, eps);
            foreach (var (heads, qHeads, off, stride) in new[] { (6, 4, 0, 6 * D + 40), (3, 3, 16, 16 + 3 * D + 8) })
            {
                var x = Rand(rows * stride, 3f); var wq = Rand(D); var wk = Rand(D);
                using var xb = accelerator.Allocate1D(x); using var wqb = accelerator.Allocate1D(wq); using var wkb = accelerator.Allocate1D(wk);
                hn.Run(xb.View, wqb.View, wkb.View, rows, stride, off, heads, qHeads);
                var want = x.Select(v => (double)v).ToArray();
                for (int r = 0; r < rows; r++)
                    for (int h = 0; h < heads; h++)
                    {
                        long b = (long)r * stride + off + h * D;
                        double ss = 0; for (int d = 0; d < D; d++) ss += (double)x[b + d] * x[b + d];
                        double inv = 1 / Math.Sqrt(ss / D + eps);
                        for (int d = 0; d < D; d++) want[b + d] = x[b + d] * inv * (h < qHeads ? wq[d] : wk[d]);
                    }
                Close($"HeadRmsNorm heads={heads} qHeads={qHeads} off={off}", await Host(xb), want, 1e-5);
            }
        }

        // 2. SkinTokens single-row bf16 GEMV with a bias
        {
            const int K = 200, N = 37;
            var x = Rand(K); var w = Rand(N * K).Select(v => (float)(BFloat16)v).ToArray(); var bias = Rand(N).Select(v => (float)(BFloat16)v).ToArray();
            using var xb = accelerator.Allocate1D(x);
            using var wb = accelerator.Allocate1D(w.Select(v => (BFloat16)v).ToArray());
            using var bb = accelerator.Allocate1D(bias.Select(v => (BFloat16)v).ToArray());
            using var ob = accelerator.Allocate1D<float>(N);
            new SpawnDev.ILGPU.ML.SkinTokens.SkinTokensKernels(accelerator).Gemv(xb.View, wb.View, bb.View, ob.View, K, N);
            var want = new double[N];
            for (int n = 0; n < N; n++) { double s = bias[n]; for (int k = 0; k < K; k++) s += (double)x[k] * w[n * K + k]; want[n] = s; }
            Close("SkinTokens Gemv", await Host(ob), want, 1e-4);
        }

        // 3. LTX channel statistics (mean, unbiased std per channel), plain and affine, strided
        {
            const int C = 5, count = 300;
            var x = Rand(C * count, 2f); var am = Rand(C); var asd = Rand(C).Select(v => 0.5f + Math.Abs(v)).ToArray();
            using var xb = accelerator.Allocate1D(x); using var amb = accelerator.Allocate1D(am); using var asb = accelerator.Allocate1D(asd);
            using var sb = accelerator.Allocate1D<float>(2 * C);
            var ltx = new SpawnDev.ILGPU.ML.Ltx.LtxKernels(accelerator);
            foreach (var affine in new[] { false, true })
            {
                ltx.ChannelStats(xb.View, sb.View, amb.View, asb.View, C, count, 1, C, affine);   // v = x[c + i * C]: strideC 1, strideV C
                var want = new double[2 * C];
                for (int c = 0; c < C; c++)
                {
                    var v = Enumerable.Range(0, count).Select(i => (double)x[c + i * C] * (affine ? asd[c] : 1) + (affine ? am[c] : 0)).ToArray();
                    double mean = v.Average(), var = v.Sum(t => (t - mean) * (t - mean)) / (count - 1);
                    want[2 * c] = mean; want[2 * c + 1] = Math.Sqrt(var);
                }
                Close($"LTX ChannelStats affine={affine}", await Host(sb), want, 1e-4);
            }
        }

        // 4. Gemma 3's normalised stack (per slot: sum, min, max, then the channel-major normalised copy)
        {
            const int S = 3, n = 7, C = 11; const float scale = 2f;
            var slots = Rand(S * n * C, 4f);
            using var slb = accelerator.Allocate1D(slots); using var stb = accelerator.Allocate1D<float>(3 * S); using var ob = accelerator.Allocate1D<float>(S * n * C);
            new SpawnDev.ILGPU.ML.Ltx2.Gemma3Kernels(accelerator).NormalisedStack(slb.View, stb.View, ob.View, S, n, C, scale);
            var want = new double[S * n * C];
            for (int s = 0; s < S; s++)
            {
                var v = slots.Skip(s * n * C).Take(n * C).ToArray();
                double mean = v.Sum(t => (double)t) / ((double)n * C + 1e-6), range = v.Max() - (double)v.Min();
                for (int t = 0; t < n; t++) for (int c = 0; c < C; c++)
                        want[(t * C + c) * S + s] = scale * (v[t * C + c] - mean) / (range + 1e-6);
            }
            Close("Gemma3 NormalisedStack", await Host(ob), want, 1e-4);
        }

        // 5. Q8_0 regrouped in place: 4100 spans of 272 bytes (8 fp16 scales then 256 int8) - byte exact
        {
            const int groups = 4100;
            var bytes = new byte[groups * 272]; rng.NextBytes(bytes);
            var want = new byte[bytes.Length];
            for (int g = 0; g < groups; g++)
                for (int b = 0; b < 8; b++)
                {
                    want[g * 272 + 2 * b] = bytes[g * 272 + 34 * b]; want[g * 272 + 2 * b + 1] = bytes[g * 272 + 34 * b + 1];
                    Buffer.BlockCopy(bytes, g * 272 + 34 * b + 2, want, g * 272 + 16 + 32 * b, 32);
                }
            using var wb = accelerator.Allocate1D(bytes);
            using var fused = new SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul(accelerator);
            fused.RepackQ8_0Grouped(wb.View, groups);
            await accelerator.SynchronizeAsync();
            var got = await wb.CopyToHostAsync<byte>(0, bytes.Length);
            for (int i = 0; i < want.Length; i++) if (got[i] != want[i]) { failures.Add($"RepackQ8_0Grouped byte {i} (span {i / 272}) = {got[i]}, want {want[i]}"); break; }
        }

        if (failures.Count > 0) throw new Exception($"[{form} forms] " + string.Join(" | ", failures));
        return $"head norm (2 layouts), bf16 GEMV, channel stats (2), normalised stack, Q8_0 regroup (4100 spans) match the CPU oracle - {form} forms ({BackendName})";
    });
}
