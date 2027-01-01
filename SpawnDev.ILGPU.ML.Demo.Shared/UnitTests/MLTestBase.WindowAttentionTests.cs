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
                        long before = fa.WindowedCalls, split = fa.SplitKeysCalls; ArrayView1D<float, Stride1D.Dense>? sv = sinks > 0 ? sb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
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
                        if (fa.SplitKeysCalls - split != (kernels == "keys" ? 1 : 0)) throw new Exception($"{kernels}, {seqQ} queries, heads of {D}: the split kernels ran {fa.SplitKeysCalls - split} times");
                        return got;
                    }
                    string what = $"{kernels}, {H} / {KvH} heads of {D}, {seqQ} queries at {kvOffset}, window {window}, {sinks} sinks, {(low ? "bf16" : "fp32")}, {(seqMajor ? "sequence" : "heads")} first";
                    void Check(float[] got, string how)
                    {
                        double num = 0, den = 0; for (int i = 0; i < want.Length; i++) { num += (got[i] - want[i]) * (got[i] - want[i]); den += want[i] * want[i]; }
                        double e = Math.Sqrt(num / den);
                        if (!(e < 1e-5)) throw new Exception($"{what}, {how}: {e:E2} from float64");
                        worst = Math.Max(worst, e); runs++;
                    }
                    var walked = await Run(true, float.NaN); Check(walked, "its window walked");
                    var all = await Run(false, 0f); Check(all, "every key walked");
                    if (kernels is "rows" or "keys" or "processor" || (D >= 128 && kernels != "a thread a query")) continue;   // sums in tiles that begin elsewhere: these, and maybe the lane-split kernel
                    for (int i = 0; i < all.Length; i++)
                        if (BitConverter.SingleToInt32Bits(all[i]) != BitConverter.SingleToInt32Bits(walked[i])) throw new Exception($"{what}: value {i} is {walked[i]:R}, {all[i]:R} when every key is walked");
                    bits += all.Length;
                }
            }, keys: accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda, processor: accelerator.AcceleratorType == AcceleratorType.Velocity);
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
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda)) throw new UnsupportedTestException("steps are recorded on WebGPU and CUDA");
        const int window = 16, prompt = 3, total = 44;
        int minKeys = FusedAttentionKernel.SplitKeysMinKeys;
        try
        {
            foreach (int least in new[] { int.MaxValue, 1 })   // on the kernels for short stores, then on those that spread a step's keys over many groups
            {
                FusedAttentionKernel.SplitKeysMinKeys = least;
                var (direct, _) = await TinyDecode(accelerator, 64, prompt, total, window, false); var (replayed, spread) = await TinyDecode(accelerator, 64, prompt, total, window, true); var (global, _) = await TinyDecode(accelerator, 64, prompt, total, 0, false);
                if (spread > 0 != (least == 1)) throw new Exception($"{spread} attentions spread over groups with a limit of {least} keys");
                float size = direct.Max(l => l.Max(MathF.Abs)), differs = Enumerable.Range(window + 1, total - prompt - window).Max(i => Far(direct[i], global[i]));
                if (!(differs > 0.01f * size)) throw new Exception($"the window changes the logits by {differs:G3} only (largest {size:G3}): this model cannot show the fault");
                float worst = 0;
                for (int i = 0; i < direct.Length; i++)
                {
                    float d = Far(direct[i], replayed[i]);
                    if (!(d <= 1e-4f * size)) throw new Exception($"context {prompt + i}, window {window}: a replayed step is {d:G3} from the direct one (largest logit {size:G3}; without a window {Far(direct[i], global[i]):G3})");
                    worst = Math.Max(worst, d);
                }
                Console.WriteLine($"[Window] capture at {prompt} tokens, replayed to {total} with a window of {window}{(least == 1 ? ", keys spread over groups" : "")}: largest difference {worst:G3} of {size:G3}; without the window it would be {differs:G3}");
            }
        }
        finally { FusedAttentionKernel.SplitKeysMinKeys = minKeys; }
    });

    /// <summary>
    /// A decode plan captured while the context fills one chunk of 64 keys, replayed until it reaches the third: the launch keeps its number of groups, so it has to have groups for the keys
    /// that come later. Every step has the logits of a session that decodes directly without these kernels.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task WebGPUDecodeCapture_SplitKeys_ReachesLaterChunks() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda)) throw new UnsupportedTestException("steps are recorded on WebGPU and CUDA");
        const int ctx = 192, prompt = 58, total = 136;
        int minKeys = FusedAttentionKernel.SplitKeysMinKeys;
        try
        {
            FusedAttentionKernel.SplitKeysMinKeys = int.MaxValue; var (direct, none) = await TinyDecode(accelerator, ctx, prompt, total, 0, false);
            FusedAttentionKernel.SplitKeysMinKeys = 1; var (replayed, spread) = await TinyDecode(accelerator, ctx, prompt, total, 0, true);
            if (none != 0 || spread == 0) throw new Exception($"attentions spread over groups: {none} in the direct session (wanted none), {spread} in the captured one");
            float size = direct.Max(l => l.Max(MathF.Abs)), worst = 0;
            for (int i = 0; i < direct.Length; i++)
            {
                float d = Far(direct[i], replayed[i]);
                if (!(d <= 1e-4f * size)) throw new Exception($"context {prompt + i}: a replayed step is {d:G3} from the direct one (largest logit {size:G3})");
                worst = Math.Max(worst, d);
            }
            Console.WriteLine($"[SplitKeys] capture at {prompt} tokens, replayed to {total}: largest difference {worst:G3} of {size:G3}");
        }
        finally { FusedAttentionKernel.SplitKeysMinKeys = minKeys; }
    });

    private static float Far(float[] a, float[] b) { float d = 0; for (int i = 0; i < a.Length; i++) { float x = MathF.Abs(a[i] - b[i]); d = x <= d ? d : x; } return d; }   // a NaN stays

    /// <summary>The logits of a tiny model after a prompt and after each further token up to <paramref name="total"/>, decoded directly or by replaying a plan captured at the first; and how many attentions
    /// ran on the kernels that spread their keys over groups.</summary>
    private static async Task<(float[][] Logits, long Spread)> TinyDecode(Accelerator accelerator, int ctx, int prompt, int total, int slidingWindow, bool capture)
    {
        const int embd = 256, vocab = 32, ffn = 320;
        var rng = new Random(5); var tokens = Enumerable.Range(0, total).Select(_ => rng.Next(vocab)).ToArray();
        var bytes = BuildTinyQuantizedLlamaGGUF(embd, vocab, ffn, ctx, new Random(9), slidingWindow: slidingWindow);
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var kv = new GGUFDecodeKVCache(accelerator, new[] { 4 }, new[] { embd / 4 }, maxSeqLen: ctx, precision: KVCachePrecision.F32);
        session.EnableGGUFDecode(kv);
        IRecordedStep? plan = null; using var argmax = new GpuArgMax(accelerator); int first = CudaDecodeCapture.FirstKeys; CudaDecodeCapture.FirstKeys = 24;       // CUDA: a recording serves a length, then comes the next one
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
                if (plan != null && !plan.Fits(session)) { plan.Dispose(); plan = null; }
                if (!capture) logits.Add(await Step(tokens[p]));
                else if (plan == null)
                {
                    plan = await RecordStep(session, tokens[p], argmax) ?? throw new Exception($"the capture was refused: {CudaDecodeCapture.LastRefusal}");
                    logits.Add(await Last(plan.StepOutputs));
                }
                else logits.Add((float[])(await plan.PatchAndReadLogitsAsync(tokens[p], p)).Clone());
            }
            return (logits.ToArray(), session.FusedAttention.SplitKeysCalls);
        }
        finally { CudaDecodeCapture.FirstKeys = first; plan?.Dispose(); session.DisableGGUFDecode(); }
    }

    /// <summary>The step at the session's cursor recorded, on the device's own way.</summary>
    private static async Task<IRecordedStep?> RecordStep(InferenceSession session, int token, GpuArgMax argmax)
        => session.Accelerator.AcceleratorType == AcceleratorType.Cuda ? await CudaDecodeCapture.TryCaptureAsync(session, token, argmax) : await WebGPUDecodeCapture.TryCaptureAsync(session, token);

    /// <summary>
    /// A window without causality holds both ways (embeddinggemma): each query sees the keys less than the window away from it, before and behind. Against float64 on every kernel the device can take, with texts shorter than the
    /// window, as long as it, a little longer and much longer, grouped heads, sinks and both layouts. What a query must not see decides the result: the values grow with their position, so one key too many or too few shows.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_WindowBothWays_MatchesFloat64() => await RunTest(async accelerator =>
    {
        using var fa = new FusedAttentionKernel(accelerator); var rng = new Random(63); double worst = 0; int runs = 0;
        float[] R(int n, float by = 1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * by; return a; }
        await OnEachAttentionKernel(async kernels =>
        {
            int c = 0;
            foreach (var (H, KvH, D, n, window, sinks) in new[] { (3, 1, 256, 40, 9, 0), (4, 2, 64, 33, 33, 4), (4, 4, 64, 33, 32, 0), (4, 2, 48, 30, 20, 0), (2, 2, 128, 25, 1, 2), (4, 1, 64, 70, 17, 0), (2, 1, 64, 5, 9, 0) })
            {
                bool seqMajor = c++ % 2 == 0; float scale = 3f / MathF.Sqrt(D); float[] q = R(H * n * D), k = R(KvH * n * D), v = R(KvH * n * D), sink = R(Math.Max(1, sinks), 3f);
                int QAt(int h, int s) => (seqMajor ? s * H + h : h * n + s) * D; int KvAt(int h, int j) => (seqMajor ? j * KvH + h : h * n + j) * D;
                for (int h = 0; h < KvH; h++) for (int j = 0; j < n; j++) for (int d = 0; d < D; d++) v[KvAt(h, j) + d] += j;
                var want = new double[H * n * D];
                for (int h = 0; h < H; h++) for (int s = 0; s < n; s++)
                {
                    int first = Math.Max(0, s - window + 1), last = Math.Min(n - 1, s + window - 1), g = h / (H / KvH), o = QAt(h, s);
                    var scores = Enumerable.Range(first, last - first + 1).Select(j => { double x = 0; int b = KvAt(g, j); for (int d = 0; d < D; d++) x += (double)q[o + d] * k[b + d]; return x * scale; }).ToArray();
                    double max = scores.Max(); if (sinks > 0) max = Math.Max(max, sink[h]); double sum = scores.Sum(x => Math.Exp(x - max)) + (sinks > 0 ? Math.Exp(sink[h] - max) : 0);
                    for (int i = 0; i < scores.Length; i++) { double w = Math.Exp(scores[i] - max) / sum; int b = KvAt(g, first + i); for (int d = 0; d < D; d++) want[o + d] += w * v[b + d]; }
                }
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v); using var sb = accelerator.Allocate1D(sink); using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, want.Length + 8).ToArray());
                long before = fa.WindowedCalls;
                fa.ForwardStrided<float>(qb.View, kb.View, vb.View, ob.View.SubView(0, want.Length), H, KvH, n, n, D, false, window, 0, scale, n * D, sinks > 0 ? sb.View : (ArrayView1D<float, Stride1D.Dense>?)null, sinks, seqMajor, seqMajor, seqMajor);
                await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, want.Length + 8);
                string what = $"{kernels}, {H} / {KvH} heads of {D}, {n} positions, window {window}, {sinks} sinks, {(seqMajor ? "sequence" : "heads")} first";
                if (fa.WindowedCalls - before != (window < n ? 1 : 0)) throw new Exception($"{what}: {fa.WindowedCalls - before} attentions walked their window");
                for (int i = 0; i < want.Length; i++) { double off = Math.Abs(got[i] - want[i]); worst = Math.Max(worst, off); if (!(off <= 2e-3)) throw new Exception($"{what}: value {i} is {got[i]:G7}, float64 gives {want[i]:G7}"); }
                for (int i = want.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{what}: wrote behind its outputs");
                runs++;
            }
        });
        Console.WriteLine($"[WindowBothWays] {accelerator.AcceleratorType}: {runs} attentions, worst {worst:E1}");
    });

    /// <summary>
    /// A single query, the step of a chat model, against float64 on every kernel the device can take: few keys and many, a causal window that ends in the middle of eight keys, shared heads, sinks, both layouts, and a store with room behind the
    /// keys, whose numbers must not count. On the processor with its kernel for one query and without it, and with bf16 and fp16 keys and values.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_OneQuery_MatchesFloat64() => await RunTest(async accelerator =>
    {
        using var fa = new FusedAttentionKernel(accelerator); var rng = new Random(64); double worst = 0; int runs = 0; bool processor = accelerator.AcceleratorType == AcceleratorType.Velocity, own = FusedAttentionKernel.EnableProcessorOneQuery;
        float[] R(int n, float by = 1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * by; return a; }
        async Task Run<T>(string kernels, Func<float, T> store, Func<T, float> read) where T : unmanaged, System.Numerics.INumber<T>
        {
            int c = 0;
            foreach (var (H, KvH, D, keys, window, sinks) in new[] { (4, 2, 64, 1, 1000, 0), (3, 3, 8, 7, 1000, 0), (4, 1, 256, 8, 1000, 4), (4, 4, 64, 9, 1000, 0), (2, 1, 512, 33, 1000, 2), (4, 2, 64, 130, 1000, 0), (4, 2, 64, 130, 21, 4), (2, 2, 36, 19, 1000, 0), (8, 2, 32, 64, 5, 0) })
            {
                bool seqMajor = c++ % 2 == 0; int room = keys + 6; float scale = 3f / MathF.Sqrt(D); float[] q = R(H * D), kf = R(KvH * room * D), vf = R(KvH * room * D), sink = R(Math.Max(1, sinks), 3f);
                int KvAt(int h, int j) => (seqMajor ? j * KvH + h : h * room + j) * D;
                for (int h = 0; h < KvH; h++) for (int j = 0; j < room; j++) for (int d = 0; d < D; d++) if (j < keys) vf[KvAt(h, j) + d] += j % 16; else { kf[KvAt(h, j) + d] = 100f * Math.Sign(q[h * D + d]); vf[KvAt(h, j) + d] = 1000f; }
                var k = Array.ConvertAll(kf, x => store(x)); var v = Array.ConvertAll(vf, x => store(x)); var want = new double[H * D];
                for (int h = 0; h < H; h++)
                {
                    int first = Math.Max(0, keys - window), g = h / (H / KvH);
                    var scores = Enumerable.Range(first, keys - first).Select(j => { double x = 0; int b = KvAt(g, j); for (int d = 0; d < D; d++) x += (double)q[h * D + d] * read(k[b + d]); return x * scale; }).ToArray();
                    double max = scores.Max(); if (sinks > 0) max = Math.Max(max, sink[h]); double sum = scores.Sum(x => Math.Exp(x - max)) + (sinks > 0 ? Math.Exp(sink[h] - max) : 0);
                    for (int i = 0; i < scores.Length; i++) { double w = Math.Exp(scores[i] - max) / sum; int b = KvAt(g, first + i); for (int d = 0; d < D; d++) want[h * D + d] += w * read(v[b + d]); }
                }
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v); using var sb = accelerator.Allocate1D(sink); using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, want.Length + 8).ToArray());
                fa.ForwardStrided<T>(qb.View, kb.View, vb.View, ob.View.SubView(0, want.Length), H, KvH, 1, keys, D, true, window, keys - 1, scale, room * D, sinks > 0 ? sb.View : (ArrayView1D<float, Stride1D.Dense>?)null, sinks, seqMajor, seqMajor, seqMajor);
                await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, want.Length + 8);
                string what = $"{kernels}, {typeof(T).Name}, {H} / {KvH} heads of {D}, {keys} keys, window {window}, {sinks} sinks, {(seqMajor ? "sequence" : "heads")} first";
                for (int i = 0; i < want.Length; i++) { double off = Math.Abs(got[i] - want[i]); worst = Math.Max(worst, off); if (!(off <= 5e-4)) throw new Exception($"{what}: value {i} is {got[i]:G7}, float64 gives {want[i]:G7}"); }
                for (int i = want.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{what}: wrote behind its outputs");
                runs++;
            }
        }
        try
        {
            await OnEachAttentionKernel(async kernels =>
            {
                await Run<float>(kernels, x => x, x => x); if (kernels != "processor") return;
                foreach (bool one in new[] { true, false })
                {
                    FusedAttentionKernel.EnableProcessorOneQuery = one; string name = $"processor, a kernel for one query: {one}";
                    await Run<float>(name, x => x, x => x); await Run<BFloat16>(name, x => (BFloat16)x, x => (float)x); await Run<global::ILGPU.Half>(name, x => (global::ILGPU.Half)x, x => (float)x);
                }
            }, processor: processor);
        }
        finally { FusedAttentionKernel.EnableProcessorOneQuery = own; }
        Console.WriteLine($"[OneQuery] {accelerator.AcceleratorType}: {runs} attentions, worst {worst:E1}");
    });
}
