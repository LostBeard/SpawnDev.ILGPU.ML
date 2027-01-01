using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Whole prompts on the split kernels against float64, query by query: a prompt from its first token and a later part, Qwen4's heads with and without key lists (its real budget among them), gpt-oss' heads with
    /// sinks and window, an encoder's heads of 72 without a causal mask, sets of one to sixteen rows with a last one that is not full, more queries than a slice has, both store types and layouts.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_SplitKeys_Prompts_MatchFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("these kernels run on WebGPU, OpenCL and CUDA");
        const int encoder = -1;
        await AttentionAgainstFloat64(accelerator, new[]
            {
                (16, 2, 256, 40, new[] { 40, 300 }, 0, 0, 0, 0), (16, 2, 256, 33, new[] { 300 }, 0, 40, 4, 0), (16, 2, 256, 9, new[] { 2100 }, 0, 512, 4, 0),
                (64, 8, 64, 21, new[] { 21, 256 }, 0, 0, 0, 64), (64, 8, 64, 21, new[] { 300 }, 128, 0, 0, 64), (32, 8, 128, 13, new[] { 129 }, 0, 0, 0, 32), (8, 8, 128, 19, new[] { 150 }, 0, 0, 0, 0),
                (8, 2, 256, 30, new[] { 200 }, 50, 0, 0, 8), (16, 1, 128, 10, new[] { 140 }, 0, 0, 0, 0), (4, 4, 256, 12, new[] { 130 }, 0, 0, 0, 0), (32, 8, 128, 9, new[] { 260 }, 0, 20, 8, 0), (16, 2, 64, 11, new[] { 90 }, 0, 9, 8, 16),
                (4, 4, 72, 100, new[] { 100 }, encoder, 0, 0, 0), (2, 2, 72, 140, new[] { 140 }, encoder, 0, 0, 0), (4, 2, 48, 150, new[] { 150 }, 0, 0, 0, 0), (6, 2, 80, 131, new[] { 200 }, 0, 0, 0, 6),
                (4, 2, 32, 140, new[] { 140 }, 30, 0, 0, 0), (4, 2, 32, 135, new[] { 200 }, 0, 12, 4, 0),
                (20, 1, 576, 21, new[] { 90 }, 0, 0, 0, 0), (40, 2, 48, 33, new[] { 100 }, 0, 0, 0, 40), (17, 1, 32, 9, new[] { 130 }, 0, 0, 0, 0),        // more heads on a K/V head than a group serves
            },
            // too few keys: a prompt goes by today's keys on WebGPU too
            new[] { (8, 20, FusedAttentionKernel.SplitKeysMinKeys - 1) });

        bool? prompts = FusedAttentionKernel.EnableSplitKeysPrompts;
        try
        {
            FusedAttentionKernel.EnableSplitKeysPrompts = false;
            using var fa = new FusedAttentionKernel(accelerator); using var q = accelerator.Allocate1D<float>(4 * 9 * 64); using var k = accelerator.Allocate1D<float>(4 * 128 * 64); using var v = accelerator.Allocate1D<float>(4 * 128 * 64); using var o = accelerator.Allocate1D<float>(4 * 9 * 64);
            foreach (var (queries, served) in new[] { (9, 0), (8, 1) })
            {
                long before = fa.SplitKeysCalls;
                fa.ForwardStrided<float>(q.View.SubView(0, 4 * queries * 64), k.View, v.View, o.View.SubView(0, 4 * queries * 64), 4, 4, queries, 128, 64, true, int.MaxValue, 128 - queries, 0f, 128 * 64, null, 0, true, true, true);
                await accelerator.SynchronizeAsync();
                if (fa.SplitKeysCalls - before != served) throw new Exception($"prompts switched off, {queries} queries: {fa.SplitKeysCalls - before} attentions on the split kernels, wanted {served}");
            }
        }
        finally { FusedAttentionKernel.EnableSplitKeysPrompts = prompts; }
    });

    /// <summary>
    /// A prompt in slices has the bits of its queries one at a time: slices of 128 queries, of 125 (sets of five), smaller ones because the scratch of a slice is limited (2,300 keys), the triangle of a causal prompt,
    /// an encoder without a mask, a window, key lists, sinks; all launches issued without waiting, on one scratch.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_SplitKeys_APromptHasTheBitsOfSingleQueries() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("these kernels run on WebGPU, OpenCL and CUDA");
        int minKeys = FusedAttentionKernel.SplitKeysMinKeys; bool? prompts = FusedAttentionKernel.EnableSplitKeysPrompts; int shortSteps = FusedAttentionKernel.ShortStepKeys; bool longSteps = FusedAttentionKernel.LongSteps;
        try
        {
            FusedAttentionKernel.LongSteps = false;      // a query alone on the kernel of the prompts, not on CUDA's own for long contexts, which adds in another order
            FusedAttentionKernel.SplitKeysMinKeys = 1; FusedAttentionKernel.EnableSplitKeysPrompts = true; FusedAttentionKernel.ShortStepKeys = 0;     // the queries alone in chunks of 64 keys too, as the prompt
            using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(61);
            float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
            foreach (var (H, KvH, D, before, queries, causal, window, budget, sinks, seqMajor) in new[]
            {
                (4, 2, 64, 0, 300, true, 0, 0, 0, true), (6, 2, 64, 10, 260, true, 0, 0, 6, false), (16, 2, 256, 2160, 140, true, 0, 0, 0, true), (4, 4, 72, 0, 270, false, 0, 0, 0, false),
                (8, 2, 64, 90, 140, true, 70, 0, 8, true), (8, 2, 64, 100, 140, true, 0, 16, 0, true),
                // a window and lists longer than the keys the first slices have behind them: those slices walk fewer chunks
                (8, 2, 64, 0, 300, true, 290, 0, 0, true), (8, 2, 64, 8, 300, true, 0, 70, 0, true),
            })
            {
                const int block = 4; int keys = before + queries, eff = window > 0 ? window : int.MaxValue;
                using var q = accelerator.Allocate1D(R(H * queries * D)); using var k = accelerator.Allocate1D(R(KvH * keys * D)); using var v = accelerator.Allocate1D(R(KvH * keys * D));
                var list = new float[Math.Max(1, queries * budget)];
                for (int s = 0; s < queries; s++)
                    for (int b = 0; b < budget; b++) { int complete = (before + s + 1) / block, skip = Math.Max(0, complete - budget); list[s * budget + b] = b + skip < complete ? b + skip : 1e6f; }
                using var l = accelerator.Allocate1D(list); using var sink = accelerator.Allocate1D(R(Math.Max(1, sinks))); ArrayView1D<float, Stride1D.Dense>? sinkView = sinks > 0 ? sink.View : null;
                using var together = accelerator.Allocate1D<float>(H * queries * D); using var alone = accelerator.Allocate1D<float>(H * queries * D); using var row = accelerator.Allocate1D<float>(H * D);
                long ran = fa.SplitKeysCalls;
                fa.ForwardStrided<float>(q.View, k.View, v.View, together.View, H, KvH, queries, keys, D, causal, eff, before, 0f, keys * D, sinkView, sinks, seqMajor, seqMajor, seqMajor, budget > 0 ? l.View : null, budget, block);
                for (int s = 0; s < queries; s++)
                {
                    var one = q.View.SubView(s * H * D, H * D); int at = s;
                    if (!seqMajor)       // heads first: the query's rows lie apart
                    {
                        for (int h = 0; h < H; h++) row.View.SubView(h * D, D).CopyFrom(q.View.SubView((h * queries + s) * D, D));
                        one = row.View;
                    }
                    fa.ForwardStrided<float>(one, k.View, v.View, alone.View.SubView(s * H * D, H * D), H, KvH, 1, causal ? before + s + 1 : keys, D, causal, eff, before + s, 0f, keys * D, sinkView, sinks, true, true, seqMajor,
                        budget > 0 ? l.View.SubView(at * budget, budget) : null, budget, block);
                    if (s % 16 == 15) await accelerator.SynchronizeAsync();
                }
                if (fa.SplitKeysCalls - ran != queries + 1) throw new Exception($"{H}/{KvH} heads of {D}, {queries} queries after {before}: {fa.SplitKeysCalls - ran} of {queries + 1} attentions ran on the split kernels");
                await accelerator.SynchronizeAsync();
                var a = await together.View.CopyToHostAsync(); var o = await alone.View.CopyToHostAsync();
                if (o.All(x => x == 0f)) throw new Exception("only zeros");
                for (int s = 0; s < queries; s++)
                    for (int h = 0; h < H; h++)
                        for (int d = 0; d < D; d++)
                        {
                            float x = a[(seqMajor ? s * H + h : h * queries + s) * D + d], y = o[(s * H + h) * D + d];
                            if (BitConverter.SingleToInt32Bits(x) != BitConverter.SingleToInt32Bits(y))
                                throw new Exception($"{H}/{KvH} heads of {D}, window {window}, budget {budget}, causal {causal}: query {s} of {queries} after {before} keys, head {h}, value {d}: {x:R} in the prompt, {y:R} alone");
                        }
            }
        }
        finally { FusedAttentionKernel.SplitKeysMinKeys = minKeys; FusedAttentionKernel.EnableSplitKeysPrompts = prompts; FusedAttentionKernel.LongSteps = longSteps; FusedAttentionKernel.ShortStepKeys = shortSteps; }
    });

    /// <summary>Which prompts the split kernels take by themselves: those they were measured to be faster for (FusedAttention_Prompt_Benchmark), on each of the three backends.</summary>
    [TestMethod]
    public async Task FusedAttention_SplitKeys_PromptsGoWhereTheyAreFaster() => await RunTest(async accelerator =>
    {
        var type = accelerator.AcceleratorType; if (type is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("the split kernels run on WebGPU, OpenCL and CUDA");
        bool noShuffles = !global::SpawnDev.ILGPU.AcceleratorRequirementsExtensions.SupportsWarpShuffleLanes(accelerator, 32); if (FusedAttentionKernel.EnableSplitKeysPrompts != null) throw new UnsupportedTestException("GGUF_ATTN_SPLITKEYS_PROMPTS is set");
        using var fa = new FusedAttentionKernel(accelerator); using var _flash = PinNoFlashPrompts(); var wrong = new List<string>();
        const KVCachePrecision F32 = KVCachePrecision.F32, BF16 = KVCachePrecision.BF16, F16 = KVCachePrecision.F16; bool emulated = accelerator is not global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator { Backend.HasShaderF16: true };
        foreach (var (H, KvH, D, store, queries, keys, window, cuda, openCL, webGPU) in new[]
        {
            (12, 12, 64, F32, 197, 197, 0, false, true, noShuffles), (16, 16, 72, F32, 192, 192, 0, true, true, true), (16, 2, 256, BF16, 256, 256, 0, true, true, true), (16, 2, 256, BF16, 64, 64, 0, false, false, true),
            (4, 1, 256, BF16, 256, 256, 0, false, false, true), (64, 8, 64, BF16, 256, 1024, 128, true, true, true), (64, 8, 64, BF16, 64, 64, 0, false, true, true), (8, 8, 128, BF16, 1024, 1024, 0, true, true, true),
            (8, 8, 128, F32, 1024, 1024, 0, false, false, false), (64, 8, 64, F32, 1024, 1024, 0, false, true, noShuffles), (16, 2, 256, F32, 1024, 1024, 0, true, true, true), (4, 4, 256, BF16, 256, 1024, 128, false, false, true),
            (16, 2, 256, F32, 1024, 1024, 128, false, false, true), (32, 8, 128, BF16, 256, 1024, 128, true, true, true),
            // fp16: WebGPU's other kernels read it natively where the browser has shader-f16
            (64, 8, 64, F16, 1024, 1024, 0, true, true, noShuffles || emulated), (32, 8, 128, F16, 256, 256, 0, true, true, emulated), (32, 8, 128, F16, 1024, 1024, 0, true, true, true), (4, 1, 256, F16, 256, 256, 0, false, false, emulated),
            (16, 2, 256, F16, 256, 256, 0, true, true, true),
        })
        {
            using var q = accelerator.Allocate1D<float>(H * queries * D); using var o = accelerator.Allocate1D<float>(H * queries * D); long before = fa.SplitKeysCalls; int past = keys - queries, eff = window > 0 ? window : int.MaxValue;
            using var kf = accelerator.Allocate1D<float>(store == F32 ? KvH * keys * D : 1); using var vf = accelerator.Allocate1D<float>(kf.Length); using var kl = accelerator.Allocate1D<BFloat16>(store == BF16 ? KvH * keys * D : 1); using var vl = accelerator.Allocate1D<BFloat16>(kl.Length);
            using var kh = accelerator.Allocate1D<global::ILGPU.Half>(store == F16 ? KvH * keys * D : 1); using var vh = accelerator.Allocate1D<global::ILGPU.Half>(kh.Length);
            if (store == F16) fa.ForwardStrided<global::ILGPU.Half>(q.View, kh.View, vh.View, o.View, H, KvH, queries, keys, D, true, eff, past, 0f, keys * D, null, 0, true, true, true);
            else if (store == F32) fa.ForwardStrided<float>(q.View, kf.View, vf.View, o.View, H, KvH, queries, keys, D, true, eff, past, 0f, keys * D, null, 0, true, true, true);
            else fa.ForwardStrided<BFloat16>(q.View, kl.View, vl.View, o.View, H, KvH, queries, keys, D, true, eff, past, 0f, keys * D, null, 0, true, true, true);
            await accelerator.SynchronizeAsync();
            bool split = fa.SplitKeysCalls > before, want = type == AcceleratorType.Cuda ? cuda : type == AcceleratorType.OpenCL ? openCL : webGPU;
            if (split != want) wrong.Add($"{H}/{KvH} heads of {D}, {store}, {queries} queries, {keys} keys, window {window}: {(split ? "split" : "not split")}");
        }
        // a list of keys for each query, fp16: split everywhere, also where all keys are not (32/8 heads of 128 above)
        using (var q = accelerator.Allocate1D<float>(32 * 256 * 128)) using (var o = accelerator.Allocate1D<float>(32 * 256 * 128)) using (var list = accelerator.Allocate1D(BlockLists(256, 1024, 128)))
        using (var kh = accelerator.Allocate1D<global::ILGPU.Half>(8 * 1024 * 128)) using (var vh = accelerator.Allocate1D<global::ILGPU.Half>(8 * 1024 * 128))
        {
            long before = fa.SplitKeysCalls;
            fa.ForwardStrided<global::ILGPU.Half>(q.View, kh.View, vh.View, o.View, 32, 8, 256, 1024, 128, true, int.MaxValue, 768, 0f, 1024 * 128, null, 0, true, true, true, list.View, 128, 4);
            await accelerator.SynchronizeAsync(); if (fa.SplitKeysCalls == before) wrong.Add("32/8 heads of 128, F16, 256 queries, lists of 128 blocks: not split");
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// The time of a prompt's attention on the split kernels and on the ones it took before, by heads and length: where the first pay. Encoders (no mask) end with Qwen4's vision tower, 16 heads of 72 over the 2,304 patches of
    /// a 768 x 768 picture. Lines start with [PromptAttention].
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "Benchmark")]
    public async Task FusedAttention_Prompt_Benchmark() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("the split kernels run on WebGPU, OpenCL and CUDA");
        bool? prompts = FusedAttentionKernel.EnableSplitKeysPrompts; int minKeys = FusedAttentionKernel.SplitKeysMinKeys; bool register = FusedAttentionKernel.EnableRegisterAttention; double lost = 0, lostHalf = 0; using var _ = PinNoFlashPrompts();
        try
        {
            FusedAttentionKernel.SplitKeysMinKeys = 1;
            foreach (var (H, KvH, D, causal, low, window, budget, sizes) in new[]
            {
                // two and three heads on a K/V head, equal heads, stores of fp32, windows as long as Gemma 3's
                (4, 1, 256, true, true, 512, 0, new[] { (1024, 3000) }), (8, 4, 256, true, true, 1024, 0, new[] { (1024, 3000) }), (16, 2, 256, true, false, 128, 0, new[] { (1024, 1024) }), (32, 8, 128, true, false, 512, 0, new[] { (1024, 1024) }),
                (16, 8, 128, true, true, 0, 0, new[] { (256, 256), (1024, 1024) }), (8, 4, 256, true, true, 0, 0, new[] { (256, 256), (1024, 1024) }), (24, 8, 128, true, true, 0, 0, new[] { (256, 256), (1024, 1024) }),
                (8, 8, 128, true, true, 0, 0, new[] { (1024, 1024) }), (32, 8, 128, true, false, 0, 0, new[] { (256, 256), (1024, 1024) }), (16, 2, 256, true, false, 0, 0, new[] { (256, 256), (1024, 1024) }),
                (64, 8, 64, true, false, 0, 0, new[] { (256, 256), (1024, 1024) }), (8, 8, 128, false, false, 0, 0, new[] { (256, 256), (1024, 1024) }), (16, 8, 64, true, false, 0, 0, new[] { (1024, 1024) }),
                (32, 8, 128, true, true, 0, 0, new[] { (16, 16), (64, 64), (128, 128), (256, 256), (1024, 1024), (256, 3000) }), (16, 2, 256, true, true, 0, 0, new[] { (16, 16), (64, 64), (256, 256), (1024, 1024) }),
                (64, 8, 64, true, true, 0, 0, new[] { (64, 64), (256, 256), (1024, 1024) }), (64, 8, 64, true, true, 128, 0, new[] { (256, 1024) }), (4, 4, 256, true, true, 128, 0, new[] { (256, 1024) }),
                (4, 1, 256, true, true, 0, 0, new[] { (64, 64), (256, 256), (1772, 1772) }), (12, 12, 64, false, false, 0, 0, new[] { (16, 16), (64, 64), (197, 197), (1370, 1370) }), (6, 6, 64, false, false, 0, 0, new[] { (77, 77), (1500, 1500) }),
                (16, 16, 72, false, false, 0, 0, new[] { (192, 192), (2304, 2304) }), (16, 16, 80, false, false, 0, 0, new[] { (1024, 1024) }),
                // Qwen4's sparse attention: a list of 512 blocks of four keys for each query
                (16, 2, 256, true, true, 0, 512, new[] { (256, 3000), (1000, 3000) }), (16, 2, 256, true, false, 0, 512, new[] { (256, 3000), (1000, 3000) }), (32, 8, 128, true, false, 0, 128, new[] { (1000, 3000) }), (32, 8, 128, true, true, 0, 128, new[] { (256, 3000), (1000, 3000) }),
            })
                foreach (var (queries, keys, shuffles) in sizes.Select(s => (s.Item1, s.Item2, true)).Concat(accelerator.AcceleratorType == AcceleratorType.WebGPU ? sizes.Select(s => (s.Item1, s.Item2, false)) : Array.Empty<(int, int, bool)>()))
                {
                    FusedAttentionKernel.EnableRegisterAttention = shuffles && register;       // off: a browser without subgroups (Firefox, Safari)
                    using var fa = new FusedAttentionKernel(accelerator);
                    using var q = accelerator.Allocate1D<float>(H * queries * D); using var o = accelerator.Allocate1D<float>(H * queries * D); q.MemSetToZero();
                    using var kl = low ? accelerator.Allocate1D<BFloat16>(KvH * keys * D) : null; using var kf = low ? null : accelerator.Allocate1D<float>(KvH * keys * D); kl?.MemSetToZero(); kf?.MemSetToZero();
                    using var vl = low ? accelerator.Allocate1D<BFloat16>(KvH * keys * D) : null; using var vf = low ? null : accelerator.Allocate1D<float>(KvH * keys * D); vl?.MemSetToZero(); vf?.MemSetToZero();
                    using var list = budget > 0 ? accelerator.Allocate1D(BlockLists(queries, keys, budget)) : null; ArrayView1D<float, Stride1D.Dense>? listed = list?.View;
                    using var kh = low ? accelerator.Allocate1D<global::ILGPU.Half>(KvH * keys * D) : null; using var vh = low ? accelerator.Allocate1D<global::ILGPU.Half>(KvH * keys * D) : null; kh?.MemSetToZero(); vh?.MemSetToZero();
                    void Launch(bool half = false)
                    {
                        if (half) fa.ForwardStrided<global::ILGPU.Half>(q.View, kh!.View, vh!.View, o.View, H, KvH, queries, keys, D, causal, window > 0 ? window : int.MaxValue, causal ? keys - queries : 0, 0f, keys * D, null, 0, true, true, true, listed, budget, 4);
                        else if (low) fa.ForwardStrided<BFloat16>(q.View, kl!.View, vl!.View, o.View, H, KvH, queries, keys, D, causal, window > 0 ? window : int.MaxValue, causal ? keys - queries : 0, 0f, keys * D, null, 0, true, true, true, listed, budget, 4);
                        else fa.ForwardStrided<float>(q.View, kf!.View, vf!.View, o.View, H, KvH, queries, keys, D, causal, window > 0 ? window : int.MaxValue, causal ? keys - queries : 0, 0f, keys * D, null, 0, true, true, true, listed, budget, 4);
                    }
                    double first = 0;                                              // the first round of the last Time: one launch and what it had to compile
                    async Task<double> Time(bool split, bool half = false)
                    {
                        FusedAttentionKernel.EnableSplitKeysPrompts = split; long before = fa.SplitKeysCalls; double best = double.MaxValue; int calls = 1, runs = 0;
                        for (int r = 0; r < 4; r++)
                        {
                            await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew();
                            for (int i = 0; i < calls; i++, runs++) Launch(half);
                            await accelerator.SynchronizeAsync(); double ms = t.Elapsed.TotalMilliseconds / calls;
                            if (r > 0) best = Math.Min(best, ms); else first = ms;
                            if (r == 1) calls = Math.Clamp((int)(30 / Math.Max(ms, 0.05)), 1, 40);
                        }
                        if (fa.SplitKeysCalls - before != (split ? runs : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {queries} queries, {keys} keys: {fa.SplitKeysCalls - before} of {runs} attentions ran on the split kernels, wanted {split}");
                        return best;
                    }
                    double was = await Time(false), wasFirst = first, now = await Time(true), nowFirst = first; string fp16 = "";
                    if (low)
                    {
                        // each store twice, in turn: a clock that changed or another program in between is not to look like a difference between them
                        double halfWas = await Time(false, true), halfWasFirst = first, halfNow = await Time(true, true), halfNowFirst = first;
                        was = Math.Min(was, await Time(false)); now = Math.Min(now, await Time(true)); halfWas = Math.Min(halfWas, await Time(false, true)); halfNow = Math.Min(halfNow, await Time(true, true));
                        fp16 = $"; fp16 store {halfWas:F2} ms before, {halfNow:F2} ms split; first launches {wasFirst:F0} and {nowFirst:F0} ms, fp16 {halfWasFirst:F0} and {halfNowFirst:F0} ms";
                        FusedAttentionKernel.EnableSplitKeysPrompts = null; FusedAttentionKernel.SplitKeysMinKeys = minKeys; long halves = fa.SplitKeysCalls; Launch(true); await accelerator.SynchronizeAsync(); bool half = fa.SplitKeysCalls > halves; FusedAttentionKernel.SplitKeysMinKeys = 1;
                        if (half ? halfWas < halfNow : halfNow < halfWas) lostHalf += Math.Abs(halfWas - halfNow);
                        fp16 += $", its default takes {(half ? "split" : "before")}{((half ? halfWas < halfNow : halfNow < halfWas) ? ", the SLOWER one" : "")}";
                    }
                    FusedAttentionKernel.EnableSplitKeysPrompts = null; FusedAttentionKernel.SplitKeysMinKeys = minKeys; long ran = fa.SplitKeysCalls; Launch(); await accelerator.SynchronizeAsync(); bool taken = fa.SplitKeysCalls > ran; FusedAttentionKernel.SplitKeysMinKeys = 1;
                    if (taken ? was < now : now < was) lost += Math.Abs(was - now);
                    Console.WriteLine($"[PromptAttention] {accelerator.AcceleratorType} {H}/{KvH} heads of {D}, {(causal ? "causal" : "no mask")}{(window > 0 ? $", window {window}" : "")}{(budget > 0 ? $", lists of {budget} blocks" : "")}, {(low ? "bf16" : "fp32")}, {queries} queries, {keys} keys: {was:F2} ms before, {now:F2} ms split ({was / now:F2}x){(shuffles ? "" : ", no subgroups")}{fp16}; the default takes {(taken ? "split" : "before")}{((taken ? now / was : was / now) > 1.1 ? ", the SLOWER one" : "")}");
                }
        }
        finally { FusedAttentionKernel.EnableSplitKeysPrompts = prompts; FusedAttentionKernel.SplitKeysMinKeys = minKeys; FusedAttentionKernel.EnableRegisterAttention = register; }
        Console.WriteLine($"[PromptAttention] {accelerator.AcceleratorType}: the default's choices cost {lost:F1} ms over the best ones, fp16's {lostHalf:F1} ms, all rows together");
    });

    // ascending random blocks of four keys, each query's from those behind it
    private static float[] BlockLists(int queries, int keys, int budget)
    {
        var rnd = new Random(5); var lists = new float[queries * budget];
        for (int r = 0; r < queries; r++)
        {
            int seen = (keys - queries + r + 1) / 4, need = Math.Min(budget, seen), at = r * budget;
            for (int b = 0; b < seen && need > 0; b++) if (rnd.Next(seen - b) < need) { lists[at++] = b; need--; }
        }
        return lists;
    }

    /// <summary>
    /// The decode kernels without subgroups (FusedAttentionKernel.SplitKeys.cs) against float64: chunks of 64 keys that end exactly, one early and one late, one to sixteen query rows a group (also counts
    /// that are no multiple of four), steps of up to eight queries that need several groups a chunk, the last one not full, window, sinks and key lists, both store types and layouts.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_SplitKeys_MatchesFloat64() => await RunTest(async accelerator =>
    {
        var type = accelerator.AcceleratorType;
        if (type is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("these kernels run on WebGPU, OpenCL and CUDA");
        var attentions = new[]
        {
            (4, 2, 48, 1, new[] { 1, 63, 64, 65, 300 }, 0, 0, 0, 0), (12, 2, 80, 2, new[] { 130 }, 0, 0, 0, 12), (3, 1, 96, 1, new[] { 140 }, 70, 0, 0, 3), (5, 1, 8, 3, new[] { 200 }, 0, 20, 4, 0), (16, 1, 32, 1, new[] { 90 }, 0, 0, 0, 0),
            (12, 2, 80, 5, new[] { 200 }, 0, 0, 0, 12), (4, 2, 48, 8, new[] { 100 }, 0, 0, 0, 0), (6, 2, 96, 7, new[] { 150 }, 60, 0, 0, 0),
            (32, 8, 128, 1, new[] { 1, 64, 65, 700 }, 0, 0, 0, 0), (32, 8, 128, 4, new[] { 5, 130 }, 0, 0, 0, 0), (6, 2, 128, 1, new[] { 300 }, 100, 0, 0, 0), (16, 2, 256, 1, new[] { 127, 2051 }, 0, 0, 0, 0),
            (4, 4, 256, 4, new[] { 257 }, 90, 0, 0, 0), (16, 2, 256, 1, new[] { 2100 }, 0, 512, 4, 0), (16, 2, 256, 4, new[] { 300 }, 0, 40, 4, 0), (4, 2, 256, 2, new[] { 200 }, 0, 130, 1, 0),
            (64, 8, 64, 1, new[] { 1, 129, 1500 }, 0, 0, 0, 64), (64, 8, 64, 1, new[] { 640 }, 200, 0, 0, 64), (16, 2, 64, 2, new[] { 300 }, 0, 40, 4, 16), (10, 2, 64, 3, new[] { 100 }, 0, 0, 0, 10),
            (16, 2, 256, 3, new[] { 70, 300 }, 0, 0, 0, 0), (32, 8, 128, 8, new[] { 130 }, 0, 0, 0, 0), (16, 2, 256, 8, new[] { 2060 }, 0, 512, 4, 0), (64, 8, 64, 5, new[] { 200 }, 0, 0, 0, 64),
            (8, 1, 256, 1, new[] { 640 }, 200, 0, 0, 0), (8, 2, 256, 2, new[] { 385 }, 0, 0, 0, 8), (8, 2, 256, 3, new[] { 385 }, 150, 0, 0, 8), (32, 8, 128, 1, new[] { 300 }, 0, 0, 0, 32), (32, 8, 128, 3, new[] { 400, 401 }, 0, 32, 8, 0),
            // more heads on a K/V head than a group serves, and heads wider than a word for each thread: GLM-4.7-Flash, GigaChat 3.1
            (20, 1, 576, 1, new[] { 1, 65, 200 }, 0, 0, 0, 0), (32, 1, 576, 3, new[] { 130 }, 0, 0, 0, 0), (40, 2, 48, 1, new[] { 100 }, 0, 0, 0, 40), (40, 2, 48, 5, new[] { 100 }, 30, 0, 0, 0), (17, 1, 32, 2, new[] { 90 }, 0, 0, 0, 0), (2, 1, 1024, 2, new[] { 70 }, 0, 0, 0, 0),
        };
        // where today's length decides (not WebGPU: the room in the store does) not too few keys
        var not = new List<(int, int, int)>();
        if (type != AcceleratorType.WebGPU) not.Add((8, 1, FusedAttentionKernel.SplitKeysMinKeys - 1));
        int shortSteps = FusedAttentionKernel.ShortStepKeys;
        try { foreach (int most in new[] { int.MaxValue, 0 }) { FusedAttentionKernel.ShortStepKeys = most; await AttentionAgainstFloat64(accelerator, attentions, not.ToArray()); } }      // in chunks of 16 keys, then of 64
        finally { FusedAttentionKernel.ShortStepKeys = shortSteps; }

        // WebGPU: a store with room for fewer keys than the limit is not served, one with more is, whatever the context's length today
        if (type != AcceleratorType.WebGPU) return;
        using var fa = new FusedAttentionKernel(accelerator); using var q = accelerator.Allocate1D<float>(4 * 64); using var k = accelerator.Allocate1D<float>(4 * 256 * 64); using var v = accelerator.Allocate1D<float>(4 * 256 * 64);
        using var o = accelerator.Allocate1D<float>(4 * 64);
        foreach (var (room, served) in new[] { (FusedAttentionKernel.SplitKeysMinKeys - 1, 0), (FusedAttentionKernel.SplitKeysMinKeys, 1) })
        {
            long before = fa.SplitKeysCalls;
            fa.ForwardStrided<float>(q.View, k.View.SubView(0, 4 * room * 64), v.View.SubView(0, 4 * room * 64), o.View, 4, 4, 1, 10, 64, true, int.MaxValue, 9, 0f, room * 64, null, 0, true, true, true);
            await accelerator.SynchronizeAsync();
            if (fa.SplitKeysCalls - before != served) throw new Exception($"10 keys in a store for {room}: {fa.SplitKeysCalls - before} attentions on these kernels, wanted {served}");
        }
    });

    /// <summary>
    /// A step of two to eight queries (a check of drafted tokens) on the decode kernels without subgroups has the bits of the same queries one step at a time: the last chunk ends later for the step, keys a
    /// query must not see weigh nothing, and the groups are cut by what fits. Dense keys, a window and key lists; lengths where the step crosses into another chunk.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_SplitKeys_AStepHasTheBitsOfSingleQueries() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("these kernels run on WebGPU, OpenCL and CUDA");
        int minKeys = FusedAttentionKernel.SplitKeysMinKeys, shortSteps = FusedAttentionKernel.ShortStepKeys;
        try
        {
            FusedAttentionKernel.SplitKeysMinKeys = 1;
            using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(53);
            float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
            foreach (int most in new[] { int.MaxValue, 0 })     // chunks of 16 keys, then of 64
            foreach (var (H, KvH, D, before, window, budget, block, sinks) in new[]
            {
                (16, 2, 256, 60, 0, 0, 0, 0), (16, 2, 256, 253, 0, 0, 0, 16), (32, 8, 128, 126, 0, 0, 0, 0), (64, 8, 64, 190, 70, 0, 0, 64), (12, 2, 80, 62, 0, 0, 0, 0), (16, 2, 256, 2050, 0, 512, 4, 0), (16, 2, 256, 300, 0, 16, 4, 0),
            })
                foreach (int queries in new[] { 2, 3, 5, 8 })
                {
                    FusedAttentionKernel.ShortStepKeys = most; int room = before + 8, eff = window > 0 ? window : int.MaxValue;
                    using var q = accelerator.Allocate1D(R(H * queries * D)); using var k = accelerator.Allocate1D(R(KvH * room * D)); using var v = accelerator.Allocate1D(R(KvH * room * D));
                    var list = new float[Math.Max(1, queries * budget)];
                    for (int s = 0; s < queries; s++)
                        for (int b = 0; b < budget; b++) { int complete = (before + s + 1) / block, skip = Math.Max(0, complete - budget); list[s * budget + b] = b + skip < complete ? b + skip : 1e6f; }
                    using var l = accelerator.Allocate1D(list); using var sink = accelerator.Allocate1D(R(Math.Max(1, sinks)));
                    using var together = accelerator.Allocate1D<float>(H * queries * D); using var alone = accelerator.Allocate1D<float>(H * queries * D);
                    ArrayView1D<float, Stride1D.Dense>? sinkView = sinks > 0 ? sink.View : null;
                    long ran = fa.SplitKeysCalls;
                    void Run(ArrayView1D<float, Stride1D.Dense> to, int from, int count) => fa.ForwardStrided<float>(q.View.SubView(from * H * D, count * H * D), k.View, v.View, to.SubView(from * H * D, count * H * D), H, KvH, count,
                        before + from + count, D, true, eff, before + from, 0f, room * D, sinkView, sinks, true, true, true, budget > 0 ? l.View.SubView(from * budget, count * budget) : null, budget, block);
                    Run(together.View, 0, queries);
                    for (int s = 0; s < queries; s++) Run(alone.View, s, 1);
                    if (fa.SplitKeysCalls - ran != queries + 1) throw new Exception($"{H}/{KvH} heads of {D}, {queries} queries after {before}: {fa.SplitKeysCalls - ran} of {queries + 1} attentions ran on these kernels");
                    await accelerator.SynchronizeAsync();
                    var a = await together.View.CopyToHostAsync(); var o = await alone.View.CopyToHostAsync();
                    if (o.All(x => x == 0f)) throw new Exception("only zeros");
                    for (int i = 0; i < a.Length; i++)
                        if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(o[i]))
                            throw new Exception($"{H}/{KvH} heads of {D}, window {window}, budget {budget}, {(most == 0 ? 64 : 16)} keys a chunk: query {i / (H * D)} of {queries} after {before} keys, value {i}: {a[i]:R} in the step, {o[i]:R} alone");
                }
        }
        finally { FusedAttentionKernel.SplitKeysMinKeys = minKeys; FusedAttentionKernel.ShortStepKeys = shortSteps; }
    });

    /// <summary>
    /// The attentions of a decode loop, issued one after another without waiting while the context grows, as a chat issues them, on two layers that share the kernels' scratch and parameter slots: the same bits as with
    /// a wait after each. The scratch that follows the context leaves less behind than it holds: a replaced buffer is freed with the kernels only.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedAttention_GrowingContext_SameBitsWithoutWaiting_LittleLeftBehind() => await RunTest(async accelerator =>
    {
        bool split = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda; var rnd = new Random(59);
        float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
        foreach (var (H, KvH, D, room) in split ? new[] { (32, 8, 128, 2400), (16, 2, 256, 2400) } : new[] { (8, 2, 64, 700) })
        {
            using var q = accelerator.Allocate1D(R(H * 8 * D));
            using var k0 = accelerator.Allocate1D(R(KvH * room * D)); using var v0 = accelerator.Allocate1D(R(KvH * room * D)); using var k1 = accelerator.Allocate1D(R(KvH * room * D)); using var v1 = accelerator.Allocate1D(R(KvH * room * D));
            var steps = new List<(int Before, int Queries)>();
            for (int at = 100; at + 8 <= room; at += 37) steps.Add((at, steps.Count % 3 == 2 ? 8 : 1));
            int total = steps.Sum(s => 2 * H * s.Queries * D);
            async Task<float[]> Run(bool wait)
            {
                using var fa = new FusedAttentionKernel(accelerator); using var o = accelerator.Allocate1D<float>(total); int to = 0;
                foreach (var (before, n) in steps)
                    foreach (var (k, v) in new[] { (k0, v0), (k1, v1) })
                    {
                        fa.ForwardStrided<float>(q.View.SubView(0, H * n * D), k.View, v.View, o.View.SubView(to, H * n * D), H, KvH, n, before + n, D, true, int.MaxValue, before, 0f, room * D, null, 0, true, true, true);
                        to += H * n * D; if (wait) await accelerator.SynchronizeAsync();
                    }
                await accelerator.SynchronizeAsync();
                if (split && fa.SplitKeysCalls != 2 * steps.Count) throw new Exception($"{H}/{KvH} heads of {D}: {fa.SplitKeysCalls} of {2 * steps.Count} attentions ran on the split kernels");
                var (inUse, replaced) = fa.ContextScratch;
                if (replaced > inUse) throw new Exception($"{H}/{KvH} heads of {D}: {replaced:N0} values of replaced scratch are kept beside {inUse:N0} in use");
                return await o.View.CopyToHostAsync();
            }
            var want = await Run(true); var got = await Run(false);
            if (want.All(x => x == 0f)) throw new Exception("only zeros");
            for (int i = 0; i < got.Length; i++)
                if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{H}/{KvH} heads of {D}, value {i} of {total}: {got[i]:R} without waiting, {want[i]:R} with");
        }
    });

    /// <summary>
    /// The time of one decode step's attention (one query a head, bf16 store) with the keys spread over many groups and without, by context length: where the first begins to pay is
    /// <see cref="FusedAttentionKernel.SplitKeysMinKeys"/>. The last rows have few keys in a large store: on WebGPU the launch has groups for all of it. Lines start with [DecodeStep].
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task FusedAttention_DecodeStep_Benchmark() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("the split kernels run on WebGPU, OpenCL and CUDA");
        const int calls = 40, rounds = 4;
        bool keysWere = FusedAttentionKernel.EnableSplitKeys; int minKeys = FusedAttentionKernel.SplitKeysMinKeys;
        try
        {
            FusedAttentionKernel.SplitKeysMinKeys = 1;
            foreach (var (H, KvH, D) in new[] { (32, 8, 128), (16, 2, 256), (64, 8, 64), (12, 12, 64), (8, 1, 256), (8, 1, 512) })   // the last two: Gemma 4 E2B, 28 blocks with a window and 7 without
                foreach (var (queries, keys, room) in new[] { (1, 64, 64), (1, 128, 128), (1, 256, 256), (1, 300, 4096), (1, 512, 512), (1, 1024, 1024), (1, 4096, 4096), (1, 100, 4096), (1, 1000, 16384), (4, 1024, 1024), (8, 1024, 1024) })
                {
                    using var fa = new FusedAttentionKernel(accelerator);
                    using var q = accelerator.Allocate1D<float>(H * queries * D); using var o = accelerator.Allocate1D<float>(H * queries * D);
                    using var k = accelerator.Allocate1D<BFloat16>(KvH * room * D); using var v = accelerator.Allocate1D<BFloat16>(KvH * room * D);
                    using var kh = accelerator.Allocate1D<global::ILGPU.Half>(KvH * room * D); using var vh = accelerator.Allocate1D<global::ILGPU.Half>(KvH * room * D);
                    q.MemSetToZero(); k.MemSetToZero(); v.MemSetToZero(); kh.MemSetToZero(); vh.MemSetToZero();
                    async Task<double> Time(bool spread, bool half = false)
                    {
                        FusedAttentionKernel.EnableSplitKeys = spread; long before = fa.SplitKeysCalls; double best = double.MaxValue;
                        for (int r = 0; r < rounds; r++)
                        {
                            await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew();
                            for (int i = 0; i < calls; i++)
                                if (half) fa.ForwardStrided<global::ILGPU.Half>(q.View, kh.View, vh.View, o.View, H, KvH, queries, keys, D, true, int.MaxValue, keys - queries, 0f, room * D, null, 0, true, true, true);
                                else fa.ForwardStrided<BFloat16>(q.View, k.View, v.View, o.View, H, KvH, queries, keys, D, true, int.MaxValue, keys - queries, 0f, room * D, null, 0, true, true, true);
                            await accelerator.SynchronizeAsync();
                            if (r > 0) best = Math.Min(best, t.Elapsed.TotalMilliseconds * 1000 / calls);   // the first round compiles
                        }
                        long ran = fa.SplitKeysCalls - before;
                        if (ran != (spread ? rounds * calls : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {queries} queries, {keys} keys: {ran} of {rounds * calls} attentions ran on the split kernels, spread {spread}");
                        return best;
                    }
                    double whole = await Time(false), parts = await Time(true), wholeHalf = await Time(false, true), partsHalf = await Time(true, true);
                    Console.WriteLine($"[DecodeStep] {accelerator.AcceleratorType} {H}/{KvH} heads of {D}, {queries} queries, {keys} keys in a store for {room}: {whole:F0} us in one group a query, {parts:F0} us split keys ({whole / parts:F2}x); fp16 store {wholeHalf:F0}, {partsHalf:F0} us ({partsHalf / parts:F2} times bf16's)");
                }
        }
        finally { FusedAttentionKernel.EnableSplitKeys = keysWere; FusedAttentionKernel.SplitKeysMinKeys = minKeys; }
    });

    /// <summary>CUDA's step of one token over heads of 64 with keys of their own (SmolLM2) against float64: last chunks of 1 to 64 keys, the lanes' halves of 16 keys, a window that begins within a chunk, key lists, sinks, an encoder's single query.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task FusedAttention_OwnKeySteps_MatchFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("a kernel for CUDA");
        int shortSteps = FusedAttentionKernel.ShortStepKeys;
        try
        {
            FusedAttentionKernel.ShortStepKeys = -1;     // the rule by itself: this kernel at every length
            await AttentionAgainstFloat64(accelerator, new[]
            {
                (32, 32, 64, 1, new[] { 1, 2, 15, 17, 63, 64, 65, 130, 700, 2050 }, 0, 0, 0, 0), (5, 5, 64, 1, new[] { 40, 200 }, 0, 0, 0, 5), (8, 8, 64, 1, new[] { 90, 333 }, 70, 0, 0, 0), (8, 8, 64, 1, new[] { 90, 333 }, 0, 16, 4, 0), (3, 3, 64, 1, new[] { 77 }, -1, 0, 0, 0),
            }, Array.Empty<(int, int, int)>());
        }
        finally { FusedAttentionKernel.ShortStepKeys = shortSteps; }
    });

    /// <summary>The split kernels and the ones that would serve otherwise against float64. A window of -1: an encoder, every query sees every key.</summary>
    private static async Task AttentionAgainstFloat64(Accelerator accelerator,
        (int H, int KvH, int D, int SeqQ, int[] Lengths, int Window, int Budget, int Block, int Sinks)[] attentions, (int H, int SeqQ, int SeqKV)[] notServed)
    {
        bool keysWere = FusedAttentionKernel.EnableSplitKeys; int minKeys = FusedAttentionKernel.SplitKeysMinKeys; bool? prompts = FusedAttentionKernel.EnableSplitKeysPrompts, flash = FusedAttentionKernel.FlashPrompts;
        FusedAttentionKernel.FlashPrompts = false;      // the tensor cores have a test of their own
        using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(41);
        float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
        double worst = 0, worstRegister = 0; int cases = 0;
        try
        {
            foreach (var (H, KvH, D, seqQ, lengths, window, budget, block, sinks) in attentions)
                foreach (int seqKV in lengths)
                    foreach (var store in new[] { KVCachePrecision.F32, KVCachePrecision.BF16, KVCachePrecision.F16 })
                    {
                        int wanted = D == 576 ? 512 : D;        // keys that hold the values: what is behind them is not asked for
                        bool seqMajor = cases % 2 == 0, causal = window >= 0; int maxSeq = seqKV + 3, kvOffset = seqKV - seqQ, eff = window > 0 ? window : int.MaxValue; float scale = 3f / MathF.Sqrt(D);
                        float[] q = R(H * seqQ * D), k = R(KvH * maxSeq * D), v = R(KvH * maxSeq * D);
                        if (store == KVCachePrecision.BF16) { k = k.Select(x => (float)(BFloat16)x).ToArray(); v = v.Select(x => (float)(BFloat16)x).ToArray(); }
                        // some of the halves are subnormal: below 6.1e-5 a half has a decoding of its own
                        if (store == KVCachePrecision.F16) { k = k.Select((x, i) => (float)(global::ILGPU.Half)(i % 7 == 3 ? x * 5e-5f : x)).ToArray(); v = v.Select((x, i) => (float)(global::ILGPU.Half)(i % 5 == 2 ? x * 5e-5f : x)).ToArray(); }
                        var list = new float[Math.Max(1, seqQ * budget)]; var keysOf = new List<int>[seqQ];
                        for (int s = 0; s < seqQ; s++)
                        {
                            int pos = kvOffset + s; keysOf[s] = new List<int>();
                            if (!causal) { keysOf[s].AddRange(Enumerable.Range(0, seqKV)); continue; }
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
                        using var kh = accelerator.Allocate1D(k.Select(x => (global::ILGPU.Half)x).ToArray()); using var vh = accelerator.Allocate1D(v.Select(x => (global::ILGPU.Half)x).ToArray());
                        using var sb = accelerator.Allocate1D(sink); ArrayView1D<float, Stride1D.Dense>? sv = sinks > 0 ? sb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                        async Task<double> Error(bool split)
                        {
                            FusedAttentionKernel.EnableSplitKeys = split; FusedAttentionKernel.EnableSplitKeysPrompts = true; FusedAttentionKernel.SplitKeysMinKeys = 1;
                            long before = fa.SplitKeysCalls, longBefore = fa.LongStepCalls, ownBefore = fa.OwnKeyCalls; ArrayView1D<float, Stride1D.Dense>? l = budget > 0 ? lb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                            ob.MemSetToZero();
                            if (store == KVCachePrecision.BF16) fa.ForwardStrided<BFloat16>(qb.View, kl.View, vl.View, ob.View, H, KvH, seqQ, seqKV, D, causal, eff, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor, l, budget, block, wanted: wanted);
                            else if (store == KVCachePrecision.F16) fa.ForwardStrided<global::ILGPU.Half>(qb.View, kh.View, vh.View, ob.View, H, KvH, seqQ, seqKV, D, causal, eff, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor, l, budget, block, wanted: wanted);
                            else fa.ForwardStrided<float>(qb.View, kf.View, vf.View, ob.View, H, KvH, seqQ, seqKV, D, causal, eff, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor, l, budget, block, wanted: wanted);
                            await accelerator.SynchronizeAsync();
                            // CUDA: a step in chunks of 64 keys has a kernel of its own for most head widths
                            bool alone = seqQ == 1 && H == KvH && D == 64 && store != KVCachePrecision.F32;      // the kernel for these takes every length
                            bool far = split && accelerator.AcceleratorType == AcceleratorType.Cuda && seqQ <= 8 && (FusedAttentionKernel.ShortStepKeys == 0 || FusedAttentionKernel.ShortStepKeys < 0 && (alone || seqKV > 1024)) && D / (store == KVCachePrecision.F32 ? 4 : 8) is 8 or 16 or 32 or 64;
                            if (fa.LongStepCalls - longBefore != (far ? 1 : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, {store}: the kernel of long contexts ran {fa.LongStepCalls - longBefore} times, wanted {far}");
                            bool own = far && alone;
                            if (fa.OwnKeyCalls - ownBefore != (own ? 1 : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, {store}: the kernel for heads with keys of their own ran {fa.OwnKeyCalls - ownBefore} times, wanted {own}");
                            if (fa.SplitKeysCalls - before != (split ? 1 : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, budget {budget}: the split kernels ran {fa.SplitKeysCalls - before} times with the switch {(split ? "on" : "off")}");
                            var got = await ob.View.CopyToHostAsync(); double e = 0;
                            for (int row = 0; row < H * seqQ; row++)
                            {
                                double num = 0, den = 0; for (int d = row * D; d < row * D + wanted; d++) { num += (got[d] - want[d]) * (got[d] - want[d]); den += want[d] * want[d]; }
                                double x = Math.Sqrt(num / den); e = Math.Max(e, double.IsNaN(x) ? double.PositiveInfinity : x);
                            }
                            return e;
                        }
                        double mine = await Error(true); if (wanted < D) { var rest = await ob.View.CopyToHostAsync(); for (int i = 0; i < rest.Length; i++) if (i % D >= wanted && rest[i] != 0f) throw new Exception($"number {i % D} of a row of which {wanted} are wanted is {rest[i]}"); }
                        double register = await Error(false);
                        worst = Math.Max(worst, mine); worstRegister = Math.Max(worstRegister, register); cases++;
                        if (!(mine < 2e-6)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, window {window}, budget {budget} of {block}, {store}: {mine:E2} from float64 (the register kernel: {register:E2})");
                    }
            FusedAttentionKernel.EnableSplitKeys = true; FusedAttentionKernel.SplitKeysMinKeys = minKeys;
            long calls = fa.SplitKeysCalls;
            using (var qf = accelerator.Allocate1D(R(17 * 20 * 256))) using (var kf = accelerator.Allocate1D(R(600 * 256))) using (var vf = accelerator.Allocate1D(R(600 * 256))) using (var o = accelerator.Allocate1D<float>(17 * 20 * 256))
                foreach (var (H, seqQ, seqKV) in notServed)
                    fa.ForwardStrided<float>(qf.View, kf.View, vf.View, o.View, H, 1, seqQ, seqKV, 256, true, int.MaxValue, seqKV - seqQ, 0f, 600 * 256, null, 0, true, true, true);
            await accelerator.SynchronizeAsync();
            if (fa.SplitKeysCalls != calls) throw new Exception($"{fa.SplitKeysCalls - calls} attentions the split kernels cannot serve ran on them");
        }
        finally
        {
            FusedAttentionKernel.EnableSplitKeys = keysWere; FusedAttentionKernel.EnableSplitKeysPrompts = prompts; FusedAttentionKernel.SplitKeysMinKeys = minKeys; FusedAttentionKernel.FlashPrompts = flash;
        }
        Console.WriteLine($"[SplitAttention] {cases} attentions, largest difference to float64: split {worst:E1}, the kernels before {worstRegister:E1}");
    }
}
