using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A prompt's attention over a list of key blocks on the tensor cores (FusedAttentionKernel.ListedCores.cs) against sums in fp64 over the same stored keys: the start of a text, every tail of an unfinished block, more blocks
    /// than the budget, one and eight heads that share keys, a group whose positions see different numbers of keys, both generations of cores. Nothing is written past the last position, and nonsense in the list reads nothing outside the store.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_KeyList_OnTensorCores_MatchesFp64() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("for CUDA cards with tensor cores");
        const int D = 256, block = 4, guard = 64; const float Guard = 12345f, NotRead = 1e6f;
        var rng = new Random(77); var lines = new List<string>(); double worst = 0;
        float Normal() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        bool? was = FusedAttentionKernel.ListedCores; bool turingWas = FusedDequantMatMul.ForceSm75Mma;
        using var fa = new FusedAttentionKernel(accelerator);
        try
        {
            foreach (var (H, KvH, R, p, budget) in new[] { (16, 2, 24, 0, 512), (16, 2, 21, 2500, 512), (16, 2, 10, 2045, 512), (8, 8, 9, 50, 4), (4, 2, 11, 33, 8), (3, 1, 13, 7, 3) })
            {
                int T = p + R, share = H / KvH; float scale = 1f / 16;
                var q = Enumerable.Range(0, R * H * D).Select(_ => Normal()).ToArray();
                var k = Enumerable.Range(0, T * KvH * D).Select(_ => (global::ILGPU.Half)Normal()).ToArray(); var v = Enumerable.Range(0, T * KvH * D).Select(_ => (global::ILGPU.Half)Normal()).ToArray();
                float[] kf = k.Select(x => (float)x).ToArray(), vf = v.Select(x => (float)x).ToArray();
                var list = Enumerable.Repeat(NotRead, R * budget).ToArray(); var seen = new int[R][];
                for (int r = 0; r < R; r++)
                {
                    int done = (p + r + 1) / block, n = Math.Min(budget, done);
                    var blocks = Enumerable.Range(0, done).OrderBy(_ => rng.Next()).Take(n).Order().ToArray();
                    for (int b = 0; b < n; b++) list[r * budget + b] = blocks[b];
                    seen[r] = blocks.SelectMany(b => Enumerable.Range(b * block, block)).Concat(Enumerable.Range(done * block, p + r + 1 - done * block)).ToArray();
                }
                var want = new double[R * H * D];
                Parallel.For(0, R * H, rh =>
                {
                    int r = rh / H, hk = rh % H / share, at = rh * D; var keys = seen[r]; var s = new double[keys.Length];
                    for (int i = 0; i < keys.Length; i++) { double sum = 0; int kb = (keys[i] * KvH + hk) * D; for (int d = 0; d < D; d++) sum += (double)q[at + d] * kf[kb + d]; s[i] = sum * scale; }
                    double top = s.Max(), all = 0;
                    for (int i = 0; i < keys.Length; i++) { double w = Math.Exp(s[i] - top); all += w; int vb = (keys[i] * KvH + hk) * D; for (int d = 0; d < D; d++) want[at + d] += w * vf[vb + d]; }
                    for (int d = 0; d < D; d++) want[at + d] /= all;
                });
                using var qb = accelerator.Allocate1D(q); using var kb2 = accelerator.Allocate1D(k); using var vb2 = accelerator.Allocate1D(v); using var lb = accelerator.Allocate1D(list);
                async Task<double> Error(string kernel, bool? cores, bool turing)
                {
                    FusedAttentionKernel.ListedCores = cores; FusedDequantMatMul.ForceSm75Mma = turing; long calls = fa.ListedCoresCalls;
                    using var o = accelerator.Allocate1D(Enumerable.Repeat(Guard, R * H * D + guard).ToArray());
                    fa.ForwardStrided<global::ILGPU.Half>(qb.View, kb2.View, vb2.View, o.View.SubView(0, R * H * D), H, KvH, R, T, D, true, int.MaxValue, p, scale, T * D, null, 0, true, true, true, lb.View, budget, block);
                    await accelerator.SynchronizeAsync(); var got = await o.View.CopyToHostAsync();
                    if (fa.ListedCoresCalls - calls != (cores == false ? 0 : 1)) throw new Exception($"{kernel}: {H} / {KvH} heads, {R} positions behind {p} keys ran on {fa.LastListedKernel}");
                    if (got.Skip(R * H * D).Any(x => x != Guard)) throw new Exception($"{kernel}: {H} / {KvH} heads, {R} positions behind {p} keys wrote past the last position");
                    double most = 0;        // of one head of one position
                    for (int rh = 0; rh < R * H; rh++)
                    {
                        double num = 0, den = 0; for (int d = 0; d < D; d++) { double x = want[rh * D + d], e = got[rh * D + d] - x; num += e * e; den += x * x; }
                        double err = Math.Sqrt(num / den); if (double.IsNaN(err)) err = double.PositiveInfinity; most = Math.Max(most, err);
                    }
                    return most;
                }
                double before = await Error("the kernel before", false, false), here = await Error("tensor cores", null, turingWas), old = await Error("tensor cores as on sm_75", true, true);
                worst = Math.Max(worst, Math.Max(here, old)); lines.Add($"{H}/{KvH} heads, {R} behind {p}, {budget} blocks: {here:E1}, as sm_75 {old:E1}, before {before:E1}");

                FusedAttentionKernel.ListedCores = true; FusedDequantMatMul.ForceSm75Mma = turingWas;
                using var bad = accelerator.Allocate1D(Enumerable.Range(0, R * budget).Select(i => (i % 4) switch { 0 => float.NaN, 1 => -1e8f, 2 => 1e30f, _ => float.NegativeInfinity }).ToArray()); using var junk = accelerator.Allocate1D<float>(R * H * D);
                fa.ForwardStrided<global::ILGPU.Half>(qb.View, kb2.View, vb2.View, junk.View, H, KvH, R, T, D, true, int.MaxValue, p, scale, T * D, null, 0, true, true, true, bad.View, budget, block);
                await accelerator.SynchronizeAsync(); if ((await junk.View.CopyToHostAsync()).Any(x => !float.IsFinite(x))) throw new Exception("a nonsense list gave numbers that are none: read outside the store?");
            }
        }
        finally { FusedAttentionKernel.ListedCores = was; FusedDequantMatMul.ForceSm75Mma = turingWas; }
        var text = $"[KeyList] tensor cores, largest difference to fp64 of a head: {string.Join("; ", lines)}"; Console.WriteLine(text);
        if (!(worst < 1e-3)) throw new Exception(text);      // queries and weights are rounded to fp16 (4.9E-4)
    });
}
