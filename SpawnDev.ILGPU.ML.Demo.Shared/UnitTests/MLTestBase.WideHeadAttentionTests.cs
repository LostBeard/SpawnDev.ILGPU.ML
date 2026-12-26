using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="FusedAttentionKernel"/> without the warp-shuffle register path (what an adapter without 32-lane subgroup shuffles gets: no subgroups,
    /// Intel's 8..32, llvmpipe; an RX 590 on SpawnDev.ILGPU 5.4.56 before the lanes check). Two shuffle-free kernels take those heads: the lane-split kernel
    /// (FusedAttentionLaneSplitImpl, D / 16 lanes a query, the cross-lane dot through shared memory) and the per-query kernel (a thread a query); before
    /// 2026-11-28 a head over 256 fell to the per-element kernel (O(SQ * SKV * D^2)) and FLUX's VAE mid-block attention (one head of 512) hung an RX 590.
    /// Both kernels against float64: heads 128 / 256 / 384 (D / 16 not a power of two) / 512 with odd query / key counts, and a causal grouped-query case
    /// (4 query heads on 2 kv heads). Then timings: 1024 x 1024 per head width, and the FLUX VAE tile (4096 x 4096, D 512).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_WideHeads_PerQueryMatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no workgroup shared memory: neither shuffle-free kernel runs there");
        bool regWas = FusedAttentionKernel.EnableRegisterAttention, pqWas = FusedAttentionKernel.DisablePerQuery, lsWas = FusedAttentionKernel.EnableLaneSplitAttention, ls4Was = FusedAttentionKernel.EnableLaneSplitVec4, splitWas = FusedAttentionKernel.EnableSplitKeys;
        var lines = new List<string>(); double worst = 0;
        try
        {
            FusedAttentionKernel.EnableRegisterAttention = FusedAttentionKernel.EnableSplitKeys = false;
            using var fa = new FusedAttentionKernel(accelerator);
            var rng = new Random(23);
            float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }

            async Task<double> Check(string kernel, int H, int KvH, int SQ, int SK, int D, bool causal)
            {
                var q = R(H * SQ * D); var k = R(KvH * SK * D); var v = R(KvH * SK * D);
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v); using var ob = accelerator.Allocate1D<float>(H * SQ * D);
                fa.Forward(qb.View, kb.View, vb.View, ob.View, H, KvH, SQ, SK, D, causal, int.MaxValue, 0, 0f);
                await accelerator.SynchronizeAsync();
                var got = await ob.View.CopyToHostAsync();
                double num = 0, den = 0, scale = 1.0 / Math.Sqrt(D);
                var s = new double[SK];
                for (int h = 0; h < H; h++)
                {
                    int kh = h / (H / KvH);
                    for (int i = 0; i < SQ; i++)
                    {
                        int last = causal ? Math.Min(i, SK - 1) : SK - 1;
                        double mx = double.NegativeInfinity;
                        for (int j = 0; j <= last; j++) { double d = 0; for (int c = 0; c < D; c++) d += (double)q[(h * SQ + i) * D + c] * k[(kh * SK + j) * D + c]; s[j] = d * scale; mx = Math.Max(mx, s[j]); }
                        double sum = 0; for (int j = 0; j <= last; j++) { s[j] = Math.Exp(s[j] - mx); sum += s[j]; }
                        for (int c = 0; c < D; c++)
                        {
                            double acc = 0; for (int j = 0; j <= last; j++) acc += s[j] * v[(kh * SK + j) * D + c];
                            double want = acc / sum, diff = got[(h * SQ + i) * D + c] - want;
                            num += diff * diff; den += want * want;
                        }
                    }
                }
                double e = Math.Sqrt(num / den);
                worst = Math.Max(worst, e);
                lines.Add($"{kernel} D {D}{(causal ? " causal GQA" : "")}: {e:E2}");
                return e;
            }

            // the lane-split kernel's F32 route (128-bit loads) against its scalar-load form: the same MAC order, so bit-identical
            {
                const int H = 2, SQ = 37, SK = 53, D = 512;
                var q = R(H * SQ * D); var k = R(H * SK * D); var v = R(H * SK * D);
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v);
                using var o1 = accelerator.Allocate1D<float>(H * SQ * D); using var o2 = accelerator.Allocate1D<float>(H * SQ * D);
                bool vecWas = FusedAttentionKernel.EnableLaneSplitVec4;
                FusedAttentionKernel.EnableLaneSplitAttention = true;
                FusedAttentionKernel.EnableLaneSplitVec4 = true; fa.Forward(qb.View, kb.View, vb.View, o1.View, H, SQ, SK, D);
                FusedAttentionKernel.EnableLaneSplitVec4 = false; fa.Forward(qb.View, kb.View, vb.View, o2.View, H, SQ, SK, D);
                FusedAttentionKernel.EnableLaneSplitVec4 = vecWas;
                await accelerator.SynchronizeAsync();
                var a = await o1.View.CopyToHostAsync(); var b = await o2.View.CopyToHostAsync();
                int diff = 0; for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) diff++;
                lines.Add($"lane-split vec4 vs scalar loads: {diff} of {a.Length} values differ");
                Ur_Expect(diff == 0, $"lane-split vec4 route differs from the scalar-load form in {diff} values");
            }

            foreach (bool laneSplit in new[] { true, false })
            {
                FusedAttentionKernel.EnableLaneSplitAttention = laneSplit;
                string name = laneSplit ? "lane-split" : "per-query";
                foreach (int D in new[] { 512, 384, 256, 128 })
                    await Check(name, 2, 2, 37, 53, D, false);
                await Check(name, 4, 2, 45, 45, 512, true);
                await Check(name, 4, 1, 45, 45, 576, true);
            }

            if (accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)
            {
                async Task<double> Time(int N, int D)
                {
                    using var qb = accelerator.Allocate1D<float>(N * D); using var kb = accelerator.Allocate1D<float>(N * D); using var vb = accelerator.Allocate1D<float>(N * D); using var ob = accelerator.Allocate1D<float>(N * D);
                    fa.Forward(qb.View, kb.View, vb.View, ob.View, 1, N, N, D);
                    await accelerator.SynchronizeAsync();
                    double best = double.MaxValue;
                    for (int rep = 0; rep < 3; rep++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        fa.Forward(qb.View, kb.View, vb.View, ob.View, 1, N, N, D);
                        await accelerator.SynchronizeAsync();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                    }
                    return best;
                }
                // the register (warp-shuffle) kernel too, where this device runs it: the yardstick a shuffle-free kernel is routed against
                bool regHere = regWas && global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffleLanes(accelerator, 32)
                    && accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.WebGPU;
                async Task<string> Row(int N, int D, bool perElement)
                {
                    FusedAttentionKernel.EnableLaneSplitAttention = true; double tLs = await Time(N, D);
                    FusedAttentionKernel.EnableLaneSplitVec4 = false; double tLsS = await Time(N, D); FusedAttentionKernel.EnableLaneSplitVec4 = true;
                    FusedAttentionKernel.EnableLaneSplitAttention = false; double tPq = await Time(N, D);
                    string line = $"{N} x {N}, D {D}: lane-split {tLs:F1} ms (scalar loads {tLsS:F1}), per-query {tPq:F1} ms";
                    if (regHere) { FusedAttentionKernel.EnableRegisterAttention = true; double tReg = await Time(N, D); FusedAttentionKernel.EnableRegisterAttention = false; line += $", register {tReg:F1} ms"; }
                    if (perElement) { FusedAttentionKernel.DisablePerQuery = true; double tEl = await Time(N, D); FusedAttentionKernel.DisablePerQuery = pqWas; line += $", per-element {tEl:F1} ms"; }
                    return line;
                }
                foreach (int D in new[] { 128, 256, 512 }) lines.Add(await Row(1024, D, D == 512));
                lines.Add("FLUX VAE tile " + await Row(4096, 512, false));
            }
        }
        finally { FusedAttentionKernel.EnableRegisterAttention = regWas; FusedAttentionKernel.DisablePerQuery = pqWas; FusedAttentionKernel.EnableLaneSplitAttention = lsWas; FusedAttentionKernel.EnableLaneSplitVec4 = ls4Was; FusedAttentionKernel.EnableSplitKeys = splitWas; }
        string all = $"{accelerator.AcceleratorType}: " + string.Join("; ", lines);
        Console.WriteLine("[WideHead] " + all);
        Ur_Expect(worst < 2e-6, all);   // fp32 sums of up to 53 keys x 512 dims; the kernels' online softmax vs float64
        return all;
    });
}
