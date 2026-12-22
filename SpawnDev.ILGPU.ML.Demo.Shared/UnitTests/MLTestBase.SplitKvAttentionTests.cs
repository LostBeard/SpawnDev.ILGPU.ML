using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The split-KV decode kernels (FusedAttentionKernel.SplitKv.cs) against attention computed here in float64: heads of 64, 128 and 256, one to four queries, chunks of 128 keys that end
    /// exactly, one early and one late, a sliding window, sinks, both store types and layouts, and key lists of several block sizes. The register kernel's own error is printed beside it.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task FusedAttention_SplitKv_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("the split-KV kernels run on CUDA");
        bool enabled = FusedAttentionKernel.EnableSplitKvDecode; int minKeys = FusedAttentionKernel.SplitKvMinKeys;
        using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(41);
        float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
        double worst = 0, worstRegister = 0; int cases = 0;
        try
        {
            foreach (var (H, KvH, D, seqQ, lengths, window, budget, block, sinks) in new[]
            {
                (32, 8, 128, 1, new[] { 1, 127, 128, 129, 700 }, 0, 0, 0, 0), (32, 8, 128, 4, new[] { 5, 260 }, 0, 0, 0, 0), (16, 1, 128, 1, new[] { 300 }, 100, 0, 0, 0),
                (16, 2, 256, 1, new[] { 1, 127, 128, 129, 2051 }, 0, 0, 0, 0), (8, 1, 256, 1, new[] { 640 }, 200, 0, 0, 0), (8, 2, 256, 2, new[] { 2, 385 }, 0, 0, 0, 0), (4, 4, 256, 4, new[] { 257 }, 90, 0, 0, 0),
                (16, 2, 256, 1, new[] { 2052, 2500 }, 0, 512, 4, 0), (16, 2, 256, 4, new[] { 300 }, 0, 40, 4, 0), (32, 8, 128, 3, new[] { 400, 401 }, 0, 32, 8, 0), (4, 2, 256, 2, new[] { 200 }, 0, 130, 1, 0),
                // a sink a head
                (32, 8, 128, 1, new[] { 300 }, 0, 0, 0, 32), (8, 2, 256, 2, new[] { 385 }, 0, 0, 0, 8), (8, 2, 256, 3, new[] { 385 }, 150, 0, 0, 8),
            })
                foreach (int seqKV in lengths)
                    foreach (bool low in new[] { false, true })
                    {
                        bool seqMajor = cases % 2 == 0; int maxSeq = seqKV + 3, kvOffset = seqKV - seqQ, eff = window > 0 ? window : int.MaxValue; float scale = 3f / MathF.Sqrt(D);
                        float[] q = R(H * seqQ * D), k = R(KvH * maxSeq * D), v = R(KvH * maxSeq * D);
                        if (low) { k = k.Select(x => (float)(BFloat16)x).ToArray(); v = v.Select(x => (float)(BFloat16)x).ToArray(); }
                        var list = new float[Math.Max(1, seqQ * budget)]; var keysOf = new List<int>[seqQ];
                        for (int s = 0; s < seqQ; s++)
                        {
                            int pos = kvOffset + s; keysOf[s] = new List<int>();
                            if (budget == 0) { for (int j = Math.Max(0, window > 0 ? pos - window + 1 : 0); j <= pos; j++) keysOf[s].Add(j); continue; }
                            int complete = (pos + 1) / block, need = Math.Min(budget, complete), at = 0;
                            for (int b = 0; b < budget; b++) list[s * budget + b] = 1e6f;                                     // entries past a query's own blocks are never to be read
                            for (int b = 0; b < complete && need > 0; b++) if (rnd.Next(complete - b) < need) { list[s * budget + at++] = b; need--; for (int j = 0; j < block; j++) keysOf[s].Add(b * block + j); }
                            for (int j = complete * block; j <= pos; j++) keysOf[s].Add(j);
                        }
                        int QAt(int h, int s) => (seqMajor ? s * H + h : h * seqQ + s) * D;
                        int KvAt(int h, int j) => (seqMajor ? j * KvH + h : h * maxSeq + j) * D;
                        var sink = R(Math.Max(1, sinks)).Select(x => x * 4).ToArray();
                        var want = new double[H * seqQ * D];
                        for (int h = 0; h < H; h++)
                            for (int s = 0; s < seqQ; s++)
                            {
                                var scores = keysOf[s].Select(j => { double x = 0; int a = QAt(h, s), b = KvAt(h / (H / KvH), j); for (int d = 0; d < D; d++) x += (double)q[a + d] * k[b + d]; return x * scale; }).ToArray();
                                double max = scores.Max(); if (sinks > 0) max = Math.Max(max, sink[h]);
                                double sum = scores.Sum(x => Math.Exp(x - max)) + (sinks > 0 ? Math.Exp(sink[h] - max) : 0);
                                for (int i = 0; i < scores.Length; i++) { double w = Math.Exp(scores[i] - max) / sum; int b = KvAt(h / (H / KvH), keysOf[s][i]), o = QAt(h, s); for (int d = 0; d < D; d++) want[o + d] += w * v[b + d]; }
                            }
                        using var qb = accelerator.Allocate1D(q); using var lb = accelerator.Allocate1D(list); using var ob = accelerator.Allocate1D<float>(H * seqQ * D);
                        using var kf = accelerator.Allocate1D(k); using var vf = accelerator.Allocate1D(v);
                        using var kl = accelerator.Allocate1D(k.Select(x => (BFloat16)x).ToArray()); using var vl = accelerator.Allocate1D(v.Select(x => (BFloat16)x).ToArray());
                        using var sb = accelerator.Allocate1D(sink); ArrayView1D<float, Stride1D.Dense>? sv = sinks > 0 ? sb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                        async Task<double> Error(bool split)
                        {
                            FusedAttentionKernel.EnableSplitKvDecode = split; FusedAttentionKernel.SplitKvMinKeys = 1;
                            long before = fa.SplitKvCalls; ArrayView1D<float, Stride1D.Dense>? l = budget > 0 ? lb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                            ob.MemSetToZero();
                            if (low) fa.ForwardStrided<BFloat16>(qb.View, kl.View, vl.View, ob.View, H, KvH, seqQ, seqKV, D, true, eff, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor, l, budget, block);
                            else fa.ForwardStrided<float>(qb.View, kf.View, vf.View, ob.View, H, KvH, seqQ, seqKV, D, true, eff, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor, l, budget, block);
                            await accelerator.SynchronizeAsync();
                            if (fa.SplitKvCalls - before != (split ? 1 : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, budget {budget}: the split kernels ran {fa.SplitKvCalls - before} times with the switch {(split ? "on" : "off")}");
                            var got = await ob.View.CopyToHostAsync(); double e = 0;
                            for (int row = 0; row < H * seqQ; row++)
                            {
                                double num = 0, den = 0; for (int d = row * D; d < (row + 1) * D; d++) { num += (got[d] - want[d]) * (got[d] - want[d]); den += want[d] * want[d]; }
                                double x = Math.Sqrt(num / den); e = Math.Max(e, double.IsNaN(x) ? double.PositiveInfinity : x);
                            }
                            return e;
                        }
                        double mine = await Error(true), register = await Error(false);
                        worst = Math.Max(worst, mine); worstRegister = Math.Max(worstRegister, register); cases++;
                        if (!(mine < 2e-6)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, window {window}, budget {budget} of {block}, {(low ? "bf16" : "fp32")}: {mine:E2} from float64 (the register kernel: {register:E2})");
                    }
            // Below the limit, or with more query rows than a block holds, the other kernels serve it
            FusedAttentionKernel.EnableSplitKvDecode = true; FusedAttentionKernel.SplitKvMinKeys = minKeys;
            long calls = fa.SplitKvCalls;
            using (var few = accelerator.Allocate1D(R(16 * 600 * 256))) using (var o = accelerator.Allocate1D<float>(16 * 600 * 256))
                foreach (var (H, seqQ, seqKV) in new[] { (8, 1, 511), (8, 2, 600), (16, 1, 600) })
                    fa.ForwardStrided<float>(few.View, few.View, few.View, o.View, H, 1, seqQ, seqKV, 256, true, int.MaxValue, seqKV - seqQ, 0f, 600 * 256, null, 0, true, true, true);
            await accelerator.SynchronizeAsync();
            if (fa.SplitKvCalls != calls) throw new Exception($"{fa.SplitKvCalls - calls} attentions the split kernels cannot serve ran on them");
        }
        finally { FusedAttentionKernel.EnableSplitKvDecode = enabled; FusedAttentionKernel.SplitKvMinKeys = minKeys; }
        Console.WriteLine($"[SplitKv] {cases} attentions, largest difference to float64: split {worst:E1}, register {worstRegister:E1}");
    });
}
