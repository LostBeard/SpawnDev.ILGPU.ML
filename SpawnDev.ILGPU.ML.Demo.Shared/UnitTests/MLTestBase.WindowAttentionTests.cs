using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Causal attention with a sliding window: each query walks its window, not every key (FusedAttentionKernel.KeyList.cs, WindowKeys).

    /// <summary>
    /// Windowed attention against float64 on every kernel the device can take: a decode step, the first queries of a chat (their window starts before the first key), a part of a prompt,
    /// windows of 1 to 128, contexts shorter than the window in a longer store, grouped heads, sinks, both layouts and store types. The keys no query may see, and the store behind the
    /// context, are NaN: one that is read shows. With zeros there instead, walking all keys gives the same bits (the lane-split kernel sums in tiles of 16 keys that begin elsewhere: it is
    /// held to float64 only).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_Window_WalksItsKeysOnly() => await RunTest(async accelerator =>
    {
        using var fa = new FusedAttentionKernel(accelerator); var rng = new Random(57);
        float[] R(int n, float by = 1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * by; return a; }
        bool was = FusedAttentionKernel.EnableWindowKeys; double worst = 0; int runs = 0, bits = 0;
        try
        {
            await OnEachAttentionKernel(async kernels =>
            {
                int c = 0;
                foreach (var (H, KvH, D, kvOffset, seqQ, window, sinks, spare) in new[]
                {
                    (8, 2, 64, 299, 1, 128, 8, 4), (4, 4, 64, 0, 20, 7, 0, 0), (4, 2, 128, 130, 9, 32, 4, 4), (4, 1, 256, 140, 2, 33, 0, 4), (4, 2, 48, 40, 5, 1, 0, 4), (2, 2, 256, 3, 30, 17, 2, 4),
                    (4, 2, 64, 20, 1, 64, 0, 60), (4, 2, 128, 0, 12, 40, 4, 50), (2, 1, 256, 30, 3, 90, 0, 80), (4, 2, 48, 9, 2, 30, 0, 40),   // the window is longer than the context
                })
                {
                    bool seqMajor = c % 2 == 0, low = c++ % 3 == 1;
                    int seqKV = kvOffset + seqQ, maxSeq = seqKV + spare, firstSeen = Math.Max(0, kvOffset - window + 1); float scale = 3f / MathF.Sqrt(D);
                    float[] q = R(H * seqQ * D), k = R(KvH * maxSeq * D), v = R(KvH * maxSeq * D), sink = R(Math.Max(1, sinks), 3f);
                    if (low) { k = k.Select(x => (float)(BFloat16)x).ToArray(); v = v.Select(x => (float)(BFloat16)x).ToArray(); }
                    int QAt(int h, int s) => (seqMajor ? s * H + h : h * seqQ + s) * D;
                    int KvAt(int h, int j) => (seqMajor ? j * KvH + h : h * maxSeq + j) * D;
                    var want = new double[H * seqQ * D];
                    for (int h = 0; h < H; h++)
                        for (int s = 0; s < seqQ; s++)
                        {
                            int pos = kvOffset + s, first = Math.Max(0, pos - window + 1), g = h / (H / KvH), o = QAt(h, s);
                            var scores = Enumerable.Range(first, pos - first + 1).Select(j => { double x = 0; int b = KvAt(g, j); for (int d = 0; d < D; d++) x += (double)q[o + d] * k[b + d]; return x * scale; }).ToArray();
                            double max = scores.Max(); if (sinks > 0) max = Math.Max(max, sink[h]);
                            double sum = scores.Sum(x => Math.Exp(x - max)) + (sinks > 0 ? Math.Exp(sink[h] - max) : 0);
                            for (int i = 0; i < scores.Length; i++) { double w = Math.Exp(scores[i] - max) / sum; int b = KvAt(g, first + i); for (int d = 0; d < D; d++) want[o + d] += w * v[b + d]; }
                        }
                    using var qb = accelerator.Allocate1D(q); using var sb = accelerator.Allocate1D(sink); using var ob = accelerator.Allocate1D<float>(H * seqQ * D);
                    async Task<float[]> Run(bool walk, float unseen)
                    {
                        FusedAttentionKernel.EnableWindowKeys = walk;
                        float[] Store(float[] a) { a = (float[])a.Clone(); for (int h = 0; h < KvH; h++) for (int j = 0; j < maxSeq; j++) if (j < firstSeen || j >= seqKV) Array.Fill(a, unseen, KvAt(h, j), D); return a; }
                        long before = fa.WindowedCalls, split = fa.SplitKvCalls; ArrayView1D<float, Stride1D.Dense>? sv = sinks > 0 ? sb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                        ob.MemSetToZero();
                        float[] got;
                        if (low)
                        {
                            using var kb = accelerator.Allocate1D(Store(k).Select(x => (BFloat16)x).ToArray()); using var vb = accelerator.Allocate1D(Store(v).Select(x => (BFloat16)x).ToArray());
                            fa.ForwardStrided<BFloat16>(qb.View, kb.View, vb.View, ob.View, H, KvH, seqQ, seqKV, D, true, window, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor);
                            await accelerator.SynchronizeAsync(); got = await ob.CopyToHostAsync<float>(0, want.Length);
                        }
                        else
                        {
                            using var kb = accelerator.Allocate1D(Store(k)); using var vb = accelerator.Allocate1D(Store(v));
                            fa.ForwardStrided<float>(qb.View, kb.View, vb.View, ob.View, H, KvH, seqQ, seqKV, D, true, window, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor);
                            await accelerator.SynchronizeAsync(); got = await ob.CopyToHostAsync<float>(0, want.Length);
                        }
                        if (fa.WindowedCalls - before != (walk ? 1 : 0)) throw new Exception($"{kernels}, window {window} at {kvOffset}: {fa.WindowedCalls - before} attentions walked their window, wanted {(walk ? 1 : 0)}");
                        bool splits = kernels == "split" && walk && seqQ <= 4 && (D == 128 || D == 256);
                        if (walk && fa.SplitKvCalls - split != (splits ? 1 : 0)) throw new Exception($"{kernels}, {seqQ} queries, heads of {D}: the split kernels ran {fa.SplitKvCalls - split} times");
                        return got;
                    }
                    string what = $"{kernels}, {H} / {KvH} heads of {D}, {seqQ} queries at {kvOffset}, window {window}, {sinks} sinks, {(low ? "bf16" : "fp32")}, {(seqMajor ? "sequence" : "heads")} first";
                    var walked = await Run(true, float.NaN);
                    double num = 0, den = 0; for (int i = 0; i < want.Length; i++) { num += (walked[i] - want[i]) * (walked[i] - want[i]); den += want[i] * want[i]; }
                    double e = Math.Sqrt(num / den);
                    if (!(e < 1e-5)) throw new Exception($"{what}: {e:E2} from float64");
                    worst = Math.Max(worst, e); runs++;
                    if (kernels == "split" || (D >= 128 && kernels != "a thread a query")) continue;   // the split kernel, and maybe the lane-split one: sums in another order
                    var all = await Run(false, 0f);
                    for (int i = 0; i < all.Length; i++)
                        if (BitConverter.SingleToInt32Bits(all[i]) != BitConverter.SingleToInt32Bits(walked[i])) throw new Exception($"{what}: value {i} is {walked[i]:R}, {all[i]:R} when every key is walked");
                    bits += all.Length;
                }
            }, split: accelerator.AcceleratorType == AcceleratorType.Cuda);
        }
        finally { FusedAttentionKernel.EnableWindowKeys = was; }
        Console.WriteLine($"[Window] {accelerator.AcceleratorType}: {runs} attentions, largest difference to float64 {worst:E1}; {bits} values with the bits of all keys walked");
    });

    /// <summary>
    /// A decode plan captured while the context is still far below the window, replayed until it is well past it: every step has the logits of a session that decodes directly. Until
    /// 2026-12-22 the window was one of the values the capture fitted along the cursor, and it grew by 2 a token: a windowed block (Gemma) attended to its whole context, silently.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task WebGPUDecodeCapture_SlidingWindow_HoldsPastItsEnd() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("WebGPU");
        const int embd = 256, vocab = 32, ffn = 320, ctx = 64, window = 16, prompt = 3, total = 44;
        var rng = new Random(5); var tokens = Enumerable.Range(0, total).Select(_ => rng.Next(vocab)).ToArray();
        async Task<float[][]> Decode(int slidingWindow, bool capture)
        {
            var bytes = BuildTinyQuantizedLlamaGGUF(embd, vocab, ffn, ctx, new Random(9), slidingWindow: slidingWindow);
            using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
            using var kv = new GGUFDecodeKVCache(accelerator, new[] { 4 }, new[] { embd / 4 }, maxSeqLen: ctx, precision: KVCachePrecision.F32);
            session.EnableGGUFDecode(kv);
            WebGPUDecodeCapture? plan = null;
            try
            {
                using var ids = accelerator.Allocate1D<float>(prompt);
                async Task<float[]> Step(params int[] t)
                {
                    ids.View.SubView(0, t.Length).CopyFromCPU(t.Select(x => (float)x).ToArray());
                    return await Last(await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View.SubView(0, t.Length), new[] { 1, t.Length }, "input_ids") }));
                }
                static async Task<float[]> Last(IReadOnlyDictionary<string, Tensor> o)
                {
                    var l = o.TryGetValue("logits", out var x) ? x : o.Values.First();
                    return await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync();
                }
                var logits = new List<float[]> { await Step(tokens[..prompt]) };
                for (int p = prompt; p < total; p++)
                {
                    if (!capture) logits.Add(await Step(tokens[p]));
                    else if (plan == null)
                    {
                        plan = await WebGPUDecodeCapture.TryCaptureAsync(session, tokens[p]) ?? throw new Exception("the capture was refused");
                        logits.Add(await Last(plan.StepOutputs));
                    }
                    else logits.Add((float[])(await plan.PatchAndReadLogitsAsync(tokens[p], p)).Clone());
                }
                return logits.ToArray();
            }
            finally { plan?.Dispose(); session.DisableGGUFDecode(); }
        }
        static float Far(float[] a, float[] b) { float d = 0; for (int i = 0; i < a.Length; i++) { float x = MathF.Abs(a[i] - b[i]); d = x <= d ? d : x; } return d; }   // a NaN stays
        var direct = await Decode(window, false); var replayed = await Decode(window, true); var global = await Decode(0, false);
        float size = direct.Max(l => l.Max(MathF.Abs)), differs = Enumerable.Range(window + 1, total - prompt - window).Max(i => Far(direct[i], global[i]));
        if (!(differs > 0.01f * size)) throw new Exception($"the window changes the logits by {differs:G3} only (largest {size:G3}): this model cannot show the fault");
        float worst = 0;
        for (int i = 0; i < direct.Length; i++)
        {
            float d = Far(direct[i], replayed[i]);
            if (!(d <= 1e-4f * size)) throw new Exception($"context {prompt + i}, window {window}: a replayed step is {d:G3} from the direct one (largest logit {size:G3}; without a window {Far(direct[i], global[i]):G3})");
            worst = Math.Max(worst, d);
        }
        Console.WriteLine($"[Window] capture at {prompt} tokens, replayed to {total} with a window of {window}: largest difference {worst:G3} of {size:G3}; without the window it would be {differs:G3}");
    });
}
