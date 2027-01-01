using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private static T[] Stored<T>(float[] a) where T : unmanaged => typeof(T) == typeof(Half) ? (T[])(object)a.Select(x => (Half)x).ToArray() : (T[])(object)a.Select(x => (BFloat16)x).ToArray();
    private static float Read<T>(T x) where T : unmanaged => typeof(T) == typeof(Half) ? (float)(Half)(object)x : (float)(BFloat16)(object)x;

    /// <summary>
    /// A prompt's attention in blocks (<see cref="PromptAttention"/>) against float64, over fp16 and bf16 stores: every head width, one to 32 heads on a K/V head, rows that do not fill the last group, prompts behind other tokens, windows
    /// shorter and longer than a tile and than the prompt, scores so far apart that a later key takes all the weight; with queries and weights in fp32 and in pairs of fp16 (<see cref="PromptAttention.Pairs"/>: the reference rounds the queries then, so that nothing but the weights' rounding is left); outputs that begin at a multiple of four values and at one that is none; what lies behind the last key in the store and around the outputs is not touched (NaN and -7 there).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> PromptAttention_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the kernels are for GPUs with groups");
        var report = new List<string>(); foreach (bool pairs in new[] { false, true }) { await Of<Half>(pairs); await Of<BFloat16>(pairs); } return string.Join("; ", report);

        async Task Of<T>(bool pairs) where T : unmanaged, System.Numerics.INumber<T>
        {
            bool? enabled = PromptAttention.Enabled, inPairs = PromptAttention.Pairs; int least = PromptAttention.MinQueries; using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(97); double worst = 0, most = pairs ? 5e-4 : 3e-5; int cases = 0;
            try
            {
                PromptAttention.Enabled = true; PromptAttention.MinQueries = 1; PromptAttention.Pairs = pairs;
                foreach (var (H, KvH, D, R, P, window, size) in new[]
                {
                    (9, 3, 64, 100, 0, 0, 2f), (4, 4, 64, 70, 77, 50, 2f), (14, 2, 64, 33, 5, 0, 2f), (2, 1, 64, 2, 0, 0, 2f), (32, 1, 64, 9, 120, 0, 2f),
                    (8, 2, 128, 129, 0, 0, 2f), (4, 1, 128, 40, 300, 0, 2f), (4, 2, 128, 130, 90, 100, 2f), (2, 1, 128, 66, 0, 16, 2f), (12, 2, 128, 21, 63, 0, 9f), (3, 3, 128, 65, 0, 1, 2f),
                    (4, 2, 256, 65, 0, 0, 2f), (8, 1, 256, 50, 190, 64, 2f), (8, 4, 256, 33, 400, 129, 5f), (2, 2, 256, 90, 3, 1, 2f),
                    (8, 1, 512, 70, 0, 0, 2f), (8, 2, 512, 65, 260, 0, 2f), (2, 2, 512, 33, 130, 40, 5f), (4, 1, 512, 9, 127, 1, 2f),
                })
                {
                    int keys = P + R, room = keys + 5, eff = window > 0 ? window : int.MaxValue; double sc = 1 / Math.Sqrt(D); int start = new[] { 0, 4, 1 }[cases % 3];      // where the output's view begins: the kernels in pairs write fours, and leave an output that does not begin on one to the others
                    float[] Values(int n, float most) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * most).ToArray();
                    var q = Values(R * H * D, size); var seen = pairs && start % 4 == 0 ? q.Select(x => (float)(Half)x).ToArray() : q; var kf = Values(room * KvH * D, size); var vf = Values(room * KvH * D, 2f); for (int i = 0; i < kf.Length; i += 97) { kf[i] = 0f; vf[i] = 0f; }
                    for (int i = keys * KvH * D; i < kf.Length; i++) kf[i] = vf[i] = float.NaN;
                    var k = Stored<T>(kf); var v = Stored<T>(vf); for (int i = 0; i < kf.Length; i++) { kf[i] = Read(k[i]); vf[i] = Read(v[i]); }
                    var want = new double[q.Length];
                    Parallel.For(0, H * R, row =>
                    {
                        int h = row / R, s = row % R, pos = P + s, first = window > 0 ? Math.Max(0, pos - window + 1) : 0, hk = h / (H / KvH), at = (s * H + h) * D; var score = new double[pos - first + 1];
                        for (int j = 0; j < score.Length; j++) { double x = 0; int b = ((first + j) * KvH + hk) * D; for (int d = 0; d < D; d++) x += (double)seen[at + d] * kf[b + d]; score[j] = x * sc; }
                        double max = score.Max(), sum = score.Sum(x => Math.Exp(x - max));
                        for (int j = 0; j < score.Length; j++) { double w = Math.Exp(score[j] - max) / sum; int b = ((first + j) * KvH + hk) * D; for (int d = 0; d < D; d++) want[at + d] += w * vf[b + d]; }
                    });
                    using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v); using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, q.Length + 64).ToArray()); long ran = fa.PromptBlockCalls;
                    fa.ForwardStrided<T>(qb.View, kb.View, vb.View, ob.View.SubView(start, q.Length), H, KvH, R, keys, D, true, eff, P, 0f, room * D, null, 0, true, true, true); await accelerator.SynchronizeAsync();
                    string what = $"{typeof(T).Name}{(pairs ? " in pairs" : "")}, {H}/{KvH} heads of {D}, {R} rows behind {P}, window {window}, output at {start}"; if (fa.PromptBlockCalls - ran != 1) throw new Exception($"{what}: did not run on these kernels");
                    var all64 = await ob.CopyToHostAsync<float>(0, q.Length + 64); for (int i = 0; i < all64.Length; i++) if ((i < start || i >= start + q.Length) && all64[i] != -7f) throw new Exception($"{what}: wrote outside of its outputs"); var got = all64.AsSpan(start, q.Length).ToArray();
                    for (int row = 0; row < H * R; row++)
                    {
                        double off = 0, all = 0; for (int d = row * D; d < (row + 1) * D; d++) { off += (got[d] - want[d]) * (got[d] - want[d]); all += want[d] * want[d]; }
                        double e = Math.Sqrt(off / all); if (!(e <= most)) throw new Exception($"{what}: row {row / H}, head {row % H} is off by {e:E2} of its length"); worst = Math.Max(worst, e);
                    }
                    cases++;
                }
            }
            finally { PromptAttention.Enabled = enabled; PromptAttention.MinQueries = least; PromptAttention.Pairs = inPairs; }
            report.Add($"{typeof(T).Name}{(pairs ? " in pairs" : "")}: {cases} attentions off by {worst:E1} of a row's length at most");
        }
    });

    /// <summary>How long a prompt's attention takes in blocks, with queries and weights in fp32 and in pairs of fp16, beside the kernels before, with the heads of the models we care about. Lines start with [PromptAttention].</summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_PromptAttention() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the kernels are for GPUs with groups");
        bool? enabled = PromptAttention.Enabled, flash = FusedAttentionKernel.FlashPrompts, inPairs = PromptAttention.Pairs; int least = PromptAttention.MinQueries; using var fa = new FusedAttentionKernel(accelerator);
        try
        {
            FusedAttentionKernel.FlashPrompts = false; PromptAttention.MinQueries = 1;
            foreach (var (name, H, KvH, D, window) in new[] { ("Qwen3 4B", 32, 8, 128, 0), ("SmolLM2 1.7B", 32, 32, 64, 0), ("Gemma 4 E2B, window", 8, 1, 256, 512), ("Gemma 4 E2B", 8, 1, 256, 0), ("Gemma 4 E2B, global", 8, 1, 512, 0), ("Gemma 4 E4B, global", 8, 2, 512, 0) })
                foreach (var (R, P) in new[] { (2, 256), (4, 256), (8, 256), (16, 256), (32, 256), (64, 256), (128, 256), (8, 2000), (32, 2000), (64, 2000), (128, 2000), (256, 0), (512, 1280), (512, 3072) })
                {
                    int keys = P + R; var rnd = new Random(5); Half[] Of(int n) => Enumerable.Range(0, n).Select(_ => (Half)(rnd.NextSingle() * 2 - 1)).ToArray();
                    using var qb = accelerator.Allocate1D(Enumerable.Range(0, R * H * D).Select(_ => rnd.NextSingle() * 2 - 1).ToArray()); using var kb = accelerator.Allocate1D(Of(keys * KvH * D)); using var vb = accelerator.Allocate1D(Of(keys * KvH * D)); using var ob = accelerator.Allocate1D<float>(R * H * D);
                    var ms = new double[] { 1e9, 1e9, 1e9 }; int times = Math.Clamp((int)(2e10 / ((double)R * keys * H * D)), 5, 60);
                    for (int r = 0; r < 5; r++)
                        for (int i = 0; i < 3; i++)
                        {
                            int way = (r & 1) == 0 ? i : 2 - i; PromptAttention.Enabled = way > 0; PromptAttention.Pairs = way == 2; await accelerator.SynchronizeAsync(); long t = System.Diagnostics.Stopwatch.GetTimestamp();
                            for (int n = 0; n < times; n++) fa.ForwardStrided<Half>(qb.View, kb.View, vb.View, ob.View, H, KvH, R, keys, D, true, window > 0 ? window : int.MaxValue, P, 0f, keys * D, null, 0, true, true, true);
                            await accelerator.SynchronizeAsync(); if (r > 0) ms[way] = Math.Min(ms[way], System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds / times);
                        }
                    Console.WriteLine($"[PromptAttention] {accelerator.AcceleratorType} {name}, {H}/{KvH} heads of {D}: {R} rows behind {P}: before {ms[0] * 1000:F0} us, in blocks {ms[1] * 1000:F0} us ({ms[0] / ms[1]:F2}x), in pairs {ms[2] * 1000:F0} us ({ms[1] / ms[2]:F2}x)");
                }
        }
        finally { PromptAttention.Enabled = enabled; FusedAttentionKernel.FlashPrompts = flash; PromptAttention.MinQueries = least; PromptAttention.Pairs = inPairs; }
    });
}
