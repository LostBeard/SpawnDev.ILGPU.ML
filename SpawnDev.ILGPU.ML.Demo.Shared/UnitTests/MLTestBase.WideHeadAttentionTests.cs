using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="FusedAttentionKernel"/> with heads WIDER than 256 and the warp-shuffle register path off (what a WebGPU adapter without 32-lane subgroup
    /// shuffles gets, e.g. an RX 590 on SpawnDev.ILGPU 5.4.56, which reports its 64-wide subgroups): the per-query kernel now takes them with fewer threads a
    /// group. Before 2026-11-28 they fell to the per-element kernel (O(SQ * SKV * D^2)), and FLUX's VAE mid-block attention (one head of 512) hung that
    /// card's D3D12 device (Lore). Heads 512 and 384 (not a divisor of the shared array), odd query / key counts, two heads, against float64; then a timing of
    /// the per-query path against the per-element kernel at 1024 x 1024, D 512 (DisablePerQuery forces the latter).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_WideHeads_PerQueryMatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no workgroup shared memory: the per-query kernel does not run there");
        bool regWas = FusedAttentionKernel.EnableRegisterAttention, pqWas = FusedAttentionKernel.DisablePerQuery;
        var lines = new List<string>(); double worst = 0;
        try
        {
            FusedAttentionKernel.EnableRegisterAttention = false;
            using var fa = new FusedAttentionKernel(accelerator);
            var rng = new Random(23);
            foreach (int D in new[] { 512, 384 })
            {
                const int H = 2, SQ = 37, SK = 53;
                float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
                var q = R(H * SQ * D); var k = R(H * SK * D); var v = R(H * SK * D);
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v); using var ob = accelerator.Allocate1D<float>(H * SQ * D);
                fa.Forward(qb.View, kb.View, vb.View, ob.View, H, SQ, SK, D);
                await accelerator.SynchronizeAsync();
                var got = await ob.View.CopyToHostAsync();
                double num = 0, den = 0, scale = 1.0 / Math.Sqrt(D);
                var s = new double[SK];
                for (int h = 0; h < H; h++)
                    for (int i = 0; i < SQ; i++)
                    {
                        double mx = double.NegativeInfinity;
                        for (int j = 0; j < SK; j++) { double d = 0; for (int c = 0; c < D; c++) d += (double)q[(h * SQ + i) * D + c] * k[(h * SK + j) * D + c]; s[j] = d * scale; mx = Math.Max(mx, s[j]); }
                        double sum = 0; for (int j = 0; j < SK; j++) { s[j] = Math.Exp(s[j] - mx); sum += s[j]; }
                        for (int c = 0; c < D; c++)
                        {
                            double acc = 0; for (int j = 0; j < SK; j++) acc += s[j] * v[(h * SK + j) * D + c];
                            double want = acc / sum, diff = got[(h * SQ + i) * D + c] - want;
                            num += diff * diff; den += want * want;
                        }
                    }
                double e = Math.Sqrt(num / den);
                worst = Math.Max(worst, e);
                lines.Add($"D {D} (group {FusedAttentionKernel.PerQueryGroup(D)}): {e:E2} from float64");
            }
            // the cliff this removes: one head of 512 over 1024 x 1024
            if (accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)
            {
                const int D = 512, N = 1024;
                using var qb = accelerator.Allocate1D<float>(N * D); using var kb = accelerator.Allocate1D<float>(N * D); using var vb = accelerator.Allocate1D<float>(N * D); using var ob = accelerator.Allocate1D<float>(N * D);
                async Task<double> Time()
                {
                    fa.Forward(qb.View, kb.View, vb.View, ob.View, 1, N, N, D);
                    await accelerator.SynchronizeAsync();
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    fa.Forward(qb.View, kb.View, vb.View, ob.View, 1, N, N, D);
                    await accelerator.SynchronizeAsync();
                    return sw.Elapsed.TotalMilliseconds;
                }
                double tPq = await Time();
                FusedAttentionKernel.DisablePerQuery = true;
                double tEl = await Time();
                FusedAttentionKernel.DisablePerQuery = pqWas;
                lines.Add($"1024 x 1024, D 512: per-query {tPq:F1} ms, per-element (before) {tEl:F1} ms ({tEl / tPq:F0}x)");
            }
        }
        finally { FusedAttentionKernel.EnableRegisterAttention = regWas; FusedAttentionKernel.DisablePerQuery = pqWas; }
        string line = $"{accelerator.AcceleratorType}: " + string.Join("; ", lines);
        Console.WriteLine("[WideHead] " + line);
        Ur_Expect(worst < 2e-6, line);   // fp32 sums of 53 keys x 512 dims; the kernel's online softmax vs float64
        return line;
    });
}
