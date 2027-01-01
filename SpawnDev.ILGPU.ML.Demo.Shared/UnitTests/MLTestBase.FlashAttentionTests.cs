using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;
using F16 = ILGPU.Half;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A prompt's attention on the tensor cores (<see cref="FusedAttentionKernel.FlashPrompts"/>) against float64, for sm_80 and for sm_75: every head width, rows that do not fill the last group, prompts behind other tokens, windows
    /// shorter and longer than a tile and than the prompt, K/V heads shared and not, and what lies behind the last key in the store is not read (NaN there). Queries and weights are rounded to fp16, so a row may be off by
    /// five thousandths of its length at most; the kernels before it are printed beside. Also on the kernels that read the store straight into registers (<see cref="PromptCores.Direct"/>), with the values added up in fp32 and in fp16: the latter as near as
    /// llama.cpp's, that is a relative rounding of 2^-11 at each of its additions, one for 16 keys, held to the sums of the weighted magnitudes.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_FlashPrompts_MatchFloat64() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("the kernels need CUDA's tensor cores");
        bool? flash = FusedAttentionKernel.FlashPrompts; bool sm75 = FusedDequantMatMul.ForceSm75Mma; using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(97); double worst = 0, before = 0, half = 0, exact = 0, halfApart = 0, exactApart = 0; int cases = 0; bool? direct = PromptCores.Direct; var rounding = FusedDequantMatMul.Rounding;
        try
        {
            foreach (var (H, KvH, D, R, P, window, scale) in new[]
            {
                (9, 3, 64, 200, 0, 0, 0f), (4, 4, 64, 130, 77, 50, 0f), (8, 2, 128, 129, 0, 0, 0f), (4, 1, 128, 40, 300, 0, 0f), (4, 2, 128, 260, 90, 100, 0f), (2, 1, 128, 128, 0, 16, 0f), (2, 1, 128, 530, 1501, 0, 0f), (3, 1, 64, 300, 1203, 777, .3f), (2, 2, 128, 5, 40, 3, .02f), (2, 1, 256, 170, 1100, 600, .05f), (2, 1, 512, 130, 900, 0, 0f),
                (4, 2, 256, 65, 0, 0, 0f), (4, 1, 256, 150, 190, 64, .1f), (8, 4, 256, 33, 400, 129, 0f), (2, 2, 256, 300, 3, 1, 0f), (2, 1, 512, 33, 0, 0, 0f), (4, 2, 512, 100, 150, 0, .07f), (2, 2, 512, 70, 90, 45, 0f),
            })
            {
                int keys = P + R, room = keys + 5, eff = window > 0 ? window : int.MaxValue; double sc = scale > 0 ? scale : 1 / Math.Sqrt(D);
                float[] Of(int n) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 4 - 2)).ToArray();
                var q = Of(R * H * D); var k = Of(room * KvH * D).Select(x => (Half)x).ToArray(); var v = Of(room * KvH * D).Select(x => (Half)x).ToArray(); var want = new double[q.Length]; var sizes = new double[q.Length];
                for (int i = keys * KvH * D; i < k.Length; i++) k[i] = v[i] = F16.NaN;
                Parallel.For(0, H * R, row =>
                {
                    int h = row / R, s = row % R, pos = P + s, first = window > 0 ? Math.Max(0, pos - window + 1) : 0, hk = h / (H / KvH), at = (s * H + h) * D; var score = new double[pos - first + 1];
                    for (int j = 0; j < score.Length; j++) { double x = 0; int b = ((first + j) * KvH + hk) * D; for (int d = 0; d < D; d++) x += (double)q[at + d] * (float)k[b + d]; score[j] = x * sc; }
                    double max = score.Max(), sum = score.Sum(x => Math.Exp(x - max));
                    for (int j = 0; j < score.Length; j++) { double w = Math.Exp(score[j] - max) / sum; int b = ((first + j) * KvH + hk) * D; for (int d = 0; d < D; d++) { want[at + d] += w * (float)v[b + d]; sizes[at + d] += w * Math.Abs((float)v[b + d]); } }
                });
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v);
                float[]? shared = null;
                foreach (int way in new[] { 0, 1, 2, 11, 12, 21, 22 })       // the kernels before, sm_80, sm_75; the same two straight into registers with sums in fp16 (11, 12) and in fp32 (21, 22)
                {
                    if (way % 10 == 1 && !CudaCaps.TensorCores(accelerator)) continue; PromptCores.Direct = way > 10; FusedDequantMatMul.Rounding = way > 20 ? ProductRounding.Exact : ProductRounding.LikeLlamaCpp; long straight = PromptCores.DirectCalls;
                    FusedAttentionKernel.FlashPrompts = way > 0; FusedDequantMatMul.ForceSm75Mma = way % 10 == 2; using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, q.Length + 64).ToArray()); long ran = fa.FlashCalls;
                    fa.ForwardStrided<Half>(qb.View, kb.View, vb.View, ob.View.SubView(0, q.Length), H, KvH, R, keys, D, true, eff, P, scale, room * D, null, 0, true, true, true); await accelerator.SynchronizeAsync();
                    string what = $"{H}/{KvH} heads of {D}, {R} rows behind {P}, window {window}, {(way == 0 ? "the kernels before" : way % 10 == 1 ? "sm_80" : "sm_75")}{(way > 20 ? ", straight, fp32 sums" : way > 10 ? ", straight, fp16 sums" : "")}";
                    if (fa.FlashCalls - ran != (way > 0 ? 1 : 0)) throw new Exception($"{what}: the tensor cores ran {fa.FlashCalls - ran} times"); if (PromptCores.DirectCalls - straight != (way > 10 ? 1 : 0)) throw new Exception($"{what}: read straight {PromptCores.DirectCalls - straight} times");
                    var got = await ob.CopyToHostAsync<float>(0, q.Length + 64); for (int i = q.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{what}: wrote behind its outputs");
                    if (way is 1 or 2) shared = got;
                    if (way > 10)       // how far the two forms are from the sums in fp32 through shared memory: only so it shows which of them ran
                    {
                        double apart = 0; for (int row = 0; row < H * R; row++) { double off = 0, all = 0; for (int d = row * D; d < (row + 1) * D; d++) { off += (got[d] - shared![d]) * (got[d] - shared[d]); all += sizes[d] * sizes[d]; } apart = Math.Max(apart, Math.Sqrt(off / all)); }
                        if (way > 20) exactApart = Math.Max(exactApart, apart); else halfApart = Math.Max(halfApart, apart);
                    }
                    double most = 0; int where = 0;
                    for (int row = 0; row < H * R; row++)
                    {
                        double off = 0, all = 0; for (int d = row * D; d < (row + 1) * D; d++) { off += (got[d] - want[d]) * (got[d] - want[d]); all += way is 11 or 12 ? sizes[d] * sizes[d] : want[d] * want[d]; }
                        double e = Math.Sqrt(off / all); if (double.IsNaN(e)) e = double.PositiveInfinity; if (e > most) { most = e; where = row; }
                    }
                    if (way == 0) before = Math.Max(before, most); else if (way > 20) exact = Math.Max(exact, most); else if (way > 10) half = Math.Max(half, most); else worst = Math.Max(worst, most); cases++;
                    if (most > 5e-3) throw new Exception($"{what}: row {where / H}, head {where % H} is off by {most:E2} of its length");
                }
            }
        }
        finally { FusedAttentionKernel.FlashPrompts = flash; FusedDequantMatMul.ForceSm75Mma = sm75; PromptCores.Direct = direct; FusedDequantMatMul.Rounding = rounding; }
        PromptCores.Direct = null; FusedDequantMatMul.Rounding = ProductRounding.LikeLlamaCpp; var cores = new PromptCores(accelerator); using (var qs = accelerator.Allocate1D<float>(4 * 128)) using (var store = accelerator.Allocate1D<Half>(1004 * 128)) using (var into = accelerator.Allocate1D<float>(4 * 128))
            foreach (var (old, behind) in new[] { (true, 1000), (false, 1000), (false, 100) })       // by itself: behind many keys, and not on Turing, where it takes longer
            {
                FusedDequantMatMul.ForceSm75Mma = old; long ran = PromptCores.DirectCalls; cores.Run(qs.View, store.View.BaseView.Cast<uint>(), store.View.BaseView.Cast<uint>(), into.View, 4, 1, 1, 128, behind, int.MaxValue, .1f); await accelerator.SynchronizeAsync();
                bool wanted = !old && behind == 1000 && CudaCaps.TensorCores(accelerator); if (PromptCores.DirectCalls > ran != wanted) throw new Exception($"by itself behind {behind} keys{(old ? " on Turing's instructions" : "")}: straight into registers {!wanted}");
            }
        if (exactApart > 3e-4 || halfApart < 6e-4) throw new Exception($"the form with fp32 sums is {exactApart:E2} from the kernels through shared memory, the one with fp16 sums {halfApart:E2}: do they run where they should?");
        Console.WriteLine($"[FlashAttention] from the kernels through shared memory: fp32 sums {exactApart:E2}, fp16 sums {halfApart:E2}"); Console.WriteLine($"[FlashAttention] straight, fp32 sums {exact:E2}, fp16 sums {half:E2} of the weighted magnitudes; {cases} attentions; furthest from float64, as a share of a row's length: {worst:E2}, the kernels before {before:E2}");
    });

    /// <summary>How long a prompt's attention takes: the kernels before beside the tensor cores, with the heads of the models we care about, for a part of a prompt behind others. Lines start with [FlashAttention].</summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_FlashPrompts() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("the kernels need CUDA's tensor cores");
        bool? flash = FusedAttentionKernel.FlashPrompts; using var fa = new FusedAttentionKernel(accelerator);
        try
        {
            foreach (var (name, H, KvH, D, window) in new[] { ("Ministral 3 3B", 32, 8, 128, 0), ("SmolLM2 1.7B", 32, 32, 64, 0), ("Gemma 3 4B", 8, 4, 256, 0), ("Gemma 3 4B, window", 8, 4, 256, 1024), ("Gemma 4 E4B, window", 8, 2, 256, 512), ("Gemma 4 E4B", 8, 2, 512, 0) })
                foreach (var (R, P) in new[] { (2, 256), (4, 256), (8, 256), (2, 4000), (8, 4000), (16, 256), (32, 256), (64, 256), (256, 0), (1024, 0), (1024, 3072) })
                {
                    int keys = P + R; var rnd = new Random(5); Half[] Of(int n) => Enumerable.Range(0, n).Select(_ => (Half)(rnd.NextSingle() * 2 - 1)).ToArray();
                    using var qb = accelerator.Allocate1D(Enumerable.Range(0, R * H * D).Select(_ => rnd.NextSingle() * 2 - 1).ToArray()); using var kb = accelerator.Allocate1D(Of(keys * KvH * D)); using var vb = accelerator.Allocate1D(Of(keys * KvH * D)); using var ob = accelerator.Allocate1D<float>(R * H * D);
                    var ms = new double[2];
                    foreach (int way in new[] { 0, 1 })
                    {
                        FusedAttentionKernel.FlashPrompts = way == 1; ms[way] = double.MaxValue;
                        for (int r = 0; r < 4; r++)
                        {
                            await accelerator.SynchronizeAsync(); long t = System.Diagnostics.Stopwatch.GetTimestamp();
                            for (int i = 0; i < 5; i++) fa.ForwardStrided<Half>(qb.View, kb.View, vb.View, ob.View, H, KvH, R, keys, D, true, window > 0 ? window : int.MaxValue, P, 0f, keys * D, null, 0, true, true, true);
                            await accelerator.SynchronizeAsync(); if (r > 0) ms[way] = Math.Min(ms[way], System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds / 5);
                        }
                    }
                    Console.WriteLine($"[FlashAttention] {name}, {H}/{KvH} heads of {D}: {R} rows behind {P}: before {ms[0]:F3} ms, tensor cores {ms[1]:F3} ms ({ms[0] / ms[1]:F2}x)");
                }
        }
        finally { FusedAttentionKernel.FlashPrompts = flash; }
    });
}
