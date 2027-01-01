using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// GGUF incremental KV-cache decode regression suite. Locks the equivalence the cache MUST hold:
/// feeding a sequence one token at a time through <see cref="InferenceSession.RunDecodeStepAsync(Dictionary{string, Tensor})"/>
/// (each step computes only the new token's K/V and attends it against the cached history with
/// kv_offset = pastLen, RoPE re-offset to the token's absolute position) produces the SAME logits,
/// per position, as a single full-recompute <see cref="InferenceSession.RunAsync"/> over the whole
/// sequence. If the cache write/read layout, the RoPE offset, or the FusedAttention kv_offset is
/// wrong, the incremental logits diverge from the full-recompute reference — caught here on every
/// backend the harness runs. The cache write/read is one async CopyFromAsync path (orders the copy
/// against the producing kernel on the Wasm worker pool), so this also proves browser parity.
/// </summary>
public partial class MLTestBase
{
    /// <summary>
    /// The KV PACK path's missing correctness gate: a sequence long enough to CROSS the pack's grow-only
    /// capacity boundary, checked against full-recompute.
    ///
    /// Why this was missing (2026-07-16): `GGUFDecodeKVCache.EnsurePackCapacity`/`EnsureBf16Scratch` seed at
    /// `Math.Min(64, maxSeqLen)` and double. Every existing decode gate uses ctx=64 with a 4-6 token sequence,
    /// so the capacity NEVER grows and the post-growth path was untested. It matters because the pack is the
    /// **WebGL+BF16-only** route (GraphExecutor.cs:2597 `stridedOk`) - every other backend feeds FusedAttention
    /// the strided store and never runs this code. Measured on the real LFM2: two identical generations agree
    /// while the pack capacity matches (both 64, both 256, both 4096) and DISAGREE when they differ (64 vs 128,
    /// i.e. after a growth) - so the buffer's CAPACITY is leaking into the result, which it must not (the live
    /// region is contiguous at offset 0 and PackedAsync returns SubView(0, live)).
    ///
    /// That evidence came from an A==B probe, which proves CONSISTENCY, not correctness - both runs can agree
    /// and both be wrong. THIS test is the correctness oracle: full-recompute is the reference, so if the pack
    /// path is wrong after a growth it fails here regardless of self-consistency. seqLen=70 > 64 forces exactly
    /// one growth (64 -> 128) mid-sequence.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task GGUFDecodeKVCache_BF16_AcrossPackGrowth_MatchesFullRecompute() => await RunTest(accelerator => AcrossPackGrowth(accelerator, KVCachePrecision.BF16));

    /// <summary>The same with an fp16 store: WebGL reads that through the pack as well.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task GGUFDecodeKVCache_F16_AcrossPackGrowth_MatchesFullRecompute() => await RunTest(accelerator => AcrossPackGrowth(accelerator, KVCachePrecision.F16));

    private static async Task AcrossPackGrowth(Accelerator accelerator, KVCachePrecision precision)
    {
        const int embd = 256, vocab = 32, ffn = 320, ctx = 256, seqLen = 70;   // 70 > 64 => one pack growth
        var bytes = BuildTinyQuantizedLlamaGGUF(embd, vocab, ffn, ctx, new Random(9));
        var model = GGUFParser.Parse(bytes);

        int nLayers = (int)model.BlockCount, nHeads = (int)model.AttentionHeadCount;
        int defNKV = (int)model.AttentionHeadCountKV; if (defNKV == 0) defNKV = nHeads;
        int defHd = embd / nHeads;
        var kvHeadsArr = new int[nLayers]; var hdArr = new int[nLayers];
        for (int L = 0; L < nLayers; L++)
        { var cfg = GGUFGraphBuilder.GetLayerAttnConfig(model, L, nHeads, defNKV, defHd); kvHeadsArr[L] = cfg.NKVHeads; hdArr[L] = cfg.HeadDim; }

        var rng = new Random(11);
        var seq = new float[seqLen];
        for (int i = 0; i < seqLen; i++) seq[i] = rng.Next(0, vocab);

        // Reference: ONE full-recompute forward over the whole sequence.
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var inFull = accelerator.Allocate1D(seq);
        var outFull = await session.RunAsync(new Dictionary<string, Tensor>
        { ["input_ids"] = new Tensor(inFull.View, new[] { 1, seqLen }, "input_ids") });
        var logitsFullT = outFull.TryGetValue("logits", out var lf) ? lf : outFull.Values.First();
        using var readFull = accelerator.Allocate1D<float>(seqLen * vocab);
        await readFull.View.CopyFromAsync(logitsFullT.Data.SubView(0, seqLen * vocab));
        await accelerator.SynchronizeAsync();
        var logitsFull = await readFull.CopyToHostAsync<float>(0, seqLen * vocab);

        // The 16-bit stores (BF16 is the production one) take the WebGL pack path, fp32 does not.
        using var kv = new GGUFDecodeKVCache(accelerator, kvHeadsArr, hdArr, maxSeqLen: ctx, precision: precision);
        session.EnableGGUFDecode(kv);
        try
        {
            for (int pos = 0; pos < seqLen; pos++)
            {
                using var inTok = accelerator.Allocate1D(new[] { seq[pos] });
                var outStep = await session.RunDecodeStepAsync(new Dictionary<string, Tensor>
                { ["input_ids"] = new Tensor(inTok.View, new[] { 1, 1 }, "input_ids") });
                var stepT = outStep.TryGetValue("logits", out var ls) ? ls : outStep.Values.First();
                using var readStep = accelerator.Allocate1D<float>(vocab);
                await readStep.View.CopyFromAsync(stepT.Data.SubView(0, vocab));
                await accelerator.SynchronizeAsync();
                var stepLogits = await readStep.CopyToHostAsync<float>(0, vocab);

                int argFull = 0, argKV = 0;
                for (int v = 1; v < vocab; v++)
                {
                    if (logitsFull[pos * vocab + v] > logitsFull[pos * vocab + argFull]) argFull = v;
                    if (stepLogits[v] > stepLogits[argKV]) argKV = v;
                }
                if (argFull != argKV)
                    throw new Exception($"[pack-growth] step {pos} (KV len {pos + 1}{(pos + 1 == 65 ? " - FIRST STEP PAST THE 64-TOKEN PACK SEED" : "")}): " +
                        $"decode argmax {argKV} != full-recompute argmax {argFull}. The pack path is WRONG after its " +
                        "grow-only capacity doubled (WebGL with a 16-bit store is the only one that runs it).");
                // ARGMAX-ONLY is the gate for BF16, deliberately. My first cut also checked logits at 6% and
                // failed at step 1 (KV len 2) on EVERY backend incl. CUDA - which cannot be the pack path, since
                // CUDA never runs it. That was bf16 STORE rounding on a random-weight model whose logits are
                // ~127: 0.4%/value compounds through attention past a 6% band. I had set the tolerance from an
                // assumption instead of from the data. The existing suite says the same thing: for BF16 "argmax
                // must still match EXACTLY (the real gate)". A capacity leak / layout bug causes GROSS
                // divergence (the real LFM2 symptom is attention returning exactly 0), which flips argmax far
                // outside any rounding - so argmax cannot hide one, and a tight logit band only produces noise.
            }
            Console.WriteLine($"[pack-growth] {precision}: decode == full-recompute for all {seqLen} positions across the 64->128 pack growth.");
        }
        finally { session.DisableGGUFDecode(); }
    }

    /// <summary>
    /// WebGL reading the 16-bit K/V stores where they lie (<see cref="Graph.GraphExecutor.WebGLReadsStoreInPlace"/>), against its packed fp32 copy of the same store: the logits of a prompt of 9 tokens and of 61 single ones behind it. WebGL.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task GGUFDecodeKVCache_WebGL_ReadsSixteenBitStoresInPlace() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL");
        const int embd = 256, vocab = 32, ffn = 320, ctx = 256, prompt = 9, total = 70; var bytes = BuildTinyQuantizedLlamaGGUF(embd, vocab, ffn, ctx, new Random(9)); var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(GGUFParser.Parse(bytes));
        var rng = new Random(11); var tokens = Enumerable.Range(0, total).Select(_ => (float)rng.Next(vocab)).ToArray(); var wrong = new List<string>(); using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        async Task<List<float[]>> Decode(KVCachePrecision precision, bool inPlace)
        {
            using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: ctx, precision: precision); session.EnableGGUFDecode(kv); Graph.GraphExecutor.WebGLReadsStoreInPlace = inPlace; var logits = new List<float[]>();
            try
            {
                for (int from = 0; from < total; from = from == 0 ? prompt : from + 1)
                {
                    int n = from == 0 ? prompt : 1; using var ids = accelerator.Allocate1D(tokens[from..(from + n)]);
                    var o = await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, n }, "input_ids") }); var l = o.TryGetValue("logits", out var x) ? x : o.Values.First();
                    logits.Add(await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync());
                }
                return logits;
            }
            finally { Graph.GraphExecutor.WebGLReadsStoreInPlace = false; session.DisableGGUFDecode(); }
        }
        foreach (var precision in new[] { KVCachePrecision.BF16, KVCachePrecision.F16 })
        {
            var packed = await Decode(precision, false); var inPlace = await Decode(precision, true); float size = packed.Max(l => l.Max(MathF.Abs)), worst = 0; int first = -1;
            for (int i = 0; i < packed.Count; i++) { float d = Far(packed[i], inPlace[i]); if (!(d <= 1e-4f * size) && first < 0) first = i; worst = d <= worst ? worst : d; }
            string line = $"[StoreInPlace] {precision}: largest difference to the packed copy {worst:G3} of {size:G3}{(first < 0 ? "" : $", first at step {first}")}"; Console.WriteLine(line); if (first >= 0) wrong.Add(line);
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// What a 16-bit store gives back is the value rounded once to its type, to the nearest and halves to the even one, bit for bit: ordinary values, ties, subnormal ones, and the ends of the range, past which a value is
    /// stored as the largest one and NaN stays NaN. Two blocks, two writes, the second behind the first. Every backend.
    /// </summary>
    [TestMethod]
    public async Task GGUFDecodeKVCache_SixteenBitStores_RoundOnce_AndClampAtTheirRange() => await RunTest(async accelerator =>
    {
        const int KvH = 2, D = 8, First = 5, Tokens = 7, Row = KvH * D; var rnd = new Random(3); var wrong = new List<string>();
        foreach (var precision in new[] { KVCachePrecision.F16, KVCachePrecision.BF16 })
        {
            bool half = precision == KVCachePrecision.F16; var values = new float[4 * Tokens * Row];        // K and V of two blocks
            for (int i = 0; i < values.Length; i++) values[i] = (float)((rnd.NextDouble() * 2 - 1) * Math.Pow(10, rnd.Next(-3, 4)));
            if (half)
                new[] { 65504f, 65519f, 65520f, 70000f, -1e9f, float.PositiveInfinity, float.NegativeInfinity, float.NaN, 0f, 6e-8f, -3.1e-5f, 6.1e-5f, 1f + 1f / 2048, 1f + 3f / 2048, 1f + 1f / 2048 + 1e-6f, 2e-8f }.CopyTo(values, 20);
            else new[] { 3e38f, -3e38f, float.NaN, 0f, 1f + 1f / 256, 1f + 3f / 256, 1f + 1f / 256 + 1e-5f }.CopyTo(values, 20);
            float Want(float v) => half ? (float)(System.Half)Math.Clamp(v, -65504f, 65504f) : (float)(BFloat16)v;
            using var kv = new GGUFDecodeKVCache(accelerator, new[] { KvH, KvH }, new[] { D, D }, maxSeqLen: 16, precision: precision);
            using var all = accelerator.Allocate1D(values);
            for (int block = 0; block < 2; block++)
                foreach (var (at, count) in new[] { (0, First), (First, Tokens - First) })
                {
                    using var k = accelerator.Allocate1D<float>(count * Row); using var v = accelerator.Allocate1D<float>(count * Row);
                    k.View.CopyFrom(all.View.SubView((2 * block * Tokens + at) * Row, count * Row)); v.View.CopyFrom(all.View.SubView(((2 * block + 1) * Tokens + at) * Row, count * Row));
                    await kv.WriteAsync(block, k.View, v.View, at, count); await accelerator.SynchronizeAsync();
                }
            for (int part = 0; part < 4; part++)
            {
                var view = part % 2 == 0 ? await kv.PackedKAsync(part / 2, Tokens) : await kv.PackedVAsync(part / 2, Tokens);
                await accelerator.SynchronizeAsync(); using var read = accelerator.Allocate1D<float>(Tokens * Row); await read.View.CopyFromAsync(view.SubView(0, Tokens * Row)); var got = await read.CopyToHostAsync<float>(0, Tokens * Row);
                for (int i = 0; i < got.Length; i++)
                {
                    float v = values[part * Tokens * Row + i], want = Want(v);
                    if (!(float.IsNaN(want) ? float.IsNaN(got[i]) : got[i] == want)) wrong.Add($"{precision} {(part % 2 == 0 ? "K" : "V")} of block {part / 2}, value {i}: {v:R} came back as {got[i]:R}, not {want:R}");
                }
            }
            long stores = 2L * 2 * 16 * Row * 2, scratch = 16L * Row * 2;
            if (kv.DeviceBytes < stores + scratch) wrong.Add($"{precision}: DeviceBytes {kv.DeviceBytes}, the stores and their scratch alone are {stores + scratch}");
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} values: {string.Join("; ", wrong.Take(8))}");
    });

    [TestMethod(Timeout = 120000, Category = "HeavyCpu")]
    public async Task GGUFDecodeKVCache_IncrementalMatchesFullRecompute() => await RunTest(async accelerator =>
    {
        // the SIMT GEMM route (see PinSimtGemm): this test is not about the f16 tensor-core GEMM
        using var _simt = PinSimtGemm(); using var _fp32 = PinFp32Rows();      // nor about rows whose inputs are rounded to 16 bits
        const int embd = 256, vocab = 32, ffn = 320, ctx = 64;
        // Reuse the tiny quantized llama GGUF from the recompile suite (same partial class). Its
        // FusedAttention nodes carry the "layer" tag the decode intercept needs; the cache is
        // arch-agnostic (works for any GGUF decoder, gemma4 included).
        var bytes = BuildTinyQuantizedLlamaGGUF(embd, vocab, ffn, ctx, new Random(7));
        var model = GGUFParser.Parse(bytes);

        int nLayers = (int)model.BlockCount, nHeads = (int)model.AttentionHeadCount;
        int defNKV = (int)model.AttentionHeadCountKV; if (defNKV == 0) defNKV = nHeads;
        int defHd = embd / nHeads;
        var kvHeadsArr = new int[nLayers]; var hdArr = new int[nLayers];
        for (int L = 0; L < nLayers; L++)
        { var cfg = GGUFGraphBuilder.GetLayerAttnConfig(model, L, nHeads, defNKV, defHd); kvHeadsArr[L] = cfg.NKVHeads; hdArr[L] = cfg.HeadDim; }

        var seq = new float[] { 3, 9, 21, 5 };

        // ── Reference: ONE full-recompute forward over the whole sequence ──
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var inFull = accelerator.Allocate1D(seq);
        var outFull = await session.RunAsync(new Dictionary<string, Tensor>
        { ["input_ids"] = new Tensor(inFull.View, new[] { 1, seq.Length }, "input_ids") });
        var logitsFullT = outFull.TryGetValue("logits", out var lf) ? lf : outFull.Values.First();
        if (logitsFullT.Shape[^1] != vocab) throw new Exception($"full logits last dim {logitsFullT.Shape[^1]}, want {vocab}");
        using var readFull = accelerator.Allocate1D<float>(seq.Length * vocab);
        await readFull.View.CopyFromAsync(logitsFullT.Data.SubView(0, seq.Length * vocab));
        await accelerator.SynchronizeAsync();
        var logitsFull = await readFull.CopyToHostAsync<float>(0, seq.Length * vocab);

        // ── KV-cache: feed the SAME tokens one at a time; each step's logits must match the
        //    corresponding position of the full-recompute run. Run BOTH storage precisions:
        //    • F32   — exact store, tight tolerance: the layout / kv_offset / RoPE-offset gate. bf16
        //              rounding would mask a subtle indexing bug here, so this mode keeps it sharp.
        //    • BF16  — production VRAM-halving store. Argmax must still match EXACTLY (the real gate);
        //              logits within bf16's ~0.4%/value rounding (a layout bug causes gross divergence
        //              + argmax flips, far outside this, so the loose tol still can't hide one). ──
        async Task RunPrecision(KVCachePrecision precision, float relTol, float absFloor)
        {
            using var kv = new GGUFDecodeKVCache(accelerator, kvHeadsArr, hdArr, maxSeqLen: ctx, precision: precision);
            session.EnableGGUFDecode(kv);
            try
            {
                for (int pos = 0; pos < seq.Length; pos++)
                {
                    using var inTok = accelerator.Allocate1D(new[] { seq[pos] });
                    var outStep = await session.RunDecodeStepAsync(new Dictionary<string, Tensor>
                    { ["input_ids"] = new Tensor(inTok.View, new[] { 1, 1 }, "input_ids") });
                    var stepT = outStep.TryGetValue("logits", out var ls) ? ls : outStep.Values.First();
                    int stepSeq = stepT.ElementCount / vocab;
                    if (stepSeq != 1) throw new Exception($"[{precision}] decode step {pos}: expected 1 logit position, got {stepSeq}");
                    using var readStep = accelerator.Allocate1D<float>(vocab);
                    await readStep.View.CopyFromAsync(stepT.Data.SubView(0, vocab));
                    await accelerator.SynchronizeAsync();
                    var stepLogits = await readStep.CopyToHostAsync<float>(0, vocab);

                    // argmax: STRICT in both modes — the top token must match the full forward exactly.
                    int argFull = 0, argKV = 0;
                    for (int v = 1; v < vocab; v++)
                    {
                        if (logitsFull[pos * vocab + v] > logitsFull[pos * vocab + argFull]) argFull = v;
                        if (stepLogits[v] > stepLogits[argKV]) argKV = v;
                    }
                    if (argFull != argKV)
                        throw new Exception($"[{precision}] decode step {pos}: KV argmax {argKV} != full-recompute argmax {argFull} " +
                            "— the incremental cache diverges from the full forward (layout / kv_offset / RoPE-offset bug).");
                    for (int v = 0; v < vocab; v++)
                    {
                        float fv = logitsFull[pos * vocab + v];
                        float tol = MathF.Max(absFloor, MathF.Abs(fv) * relTol);
                        if (MathF.Abs(stepLogits[v] - fv) > tol)
                            throw new Exception($"[{precision}] decode step {pos} vocab {v}: KV logit {stepLogits[v]} vs full {fv} (tol {tol}) " +
                                "— incremental decode is not numerically equivalent to full-recompute.");
                    }
                }
                Console.WriteLine($"[GGUFDecodeKVCache] {precision}: incremental decode == full-recompute for all {seq.Length} positions " +
                    $"({nLayers} layer(s), kvHeads={kvHeadsArr[0]}, hd={hdArr[0]}) — argmax + logits match.");
            }
            finally { session.DisableGGUFDecode(); }
        }

        await RunPrecision(KVCachePrecision.F32, relTol: 2e-3f, absFloor: 2e-3f);   // exact store: tight layout gate
        await RunPrecision(KVCachePrecision.BF16, relTol: 6e-2f, absFloor: 6e-2f);  // bf16 store: argmax-strict, bf16 tol
        await RunPrecision(KVCachePrecision.F16, relTol: 6e-2f / 8, absFloor: 6e-2f / 8);   // fp16: an eighth of bf16's rounding error
    });

    /// <summary>A generator's own graph computes one row of logits for a prompt, a session loaded without asking for that computes them all; the row is the last one.</summary>
    [TestMethod]
    public async Task GgufGenerator_ComputesTheLastPositionsLogitsOnly() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm();
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");   // a generator needs a model with a tokenizer
        var seq = new float[] { 3, 9, 21, 5, 17 };
        int vocab = 0;
        bool saved = GGUFGraphBuilder.EnableLastPositionLogits;
        try
        {
            GGUFGraphBuilder.EnableLastPositionLogits = false;   // the library's default, whatever the environment says
            async Task<float[]> Logits(InferenceSession session, bool decode)
            {
                using var ids = accelerator.Allocate1D(seq);
                var input = new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, seq.Length }, "input_ids") };
                var o = decode ? await session.RunDecodeStepAsync(input) : await session.RunAsync(input);   // a generator prefills with a decode step
                var t = o.TryGetValue("logits", out var l) ? l : o.Values.First();
                vocab = t.Shape[^1];
                using var read = accelerator.Allocate1D<float>(t.ElementCount);
                await read.View.CopyFromAsync(t.Data.SubView(0, t.ElementCount));
                await accelerator.SynchronizeAsync();
                return await read.CopyToHostAsync<float>(0, t.ElementCount);
            }
            void Same(string what, float[] got, float[] want, float tol)
            {
                if (got.Length != want.Length) throw new Exception($"{what}: {got.Length / vocab} rows of logits, expected 1");
                if (Array.IndexOf(want, want.Max()) != Array.IndexOf(got, got.Max())) throw new Exception($"{what}: a different top token");
                float worst = 0;
                for (int v = 0; v < vocab; v++)
                {
                    float e = Math.Abs(got[v] - want[v]) / Math.Max(1f, Math.Abs(want[v]));
                    if (!(e <= tol)) throw new Exception($"{what}: logit {v} is {got[v]:G9}, in the full output {want[v]:G9}");
                    worst = Math.Max(worst, e);
                }
                Console.WriteLine($"[last position] {what}: largest relative difference {worst:G3}");
            }

            float[] want;
            using (var stream = new MemoryStream(bytes))
            using (var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream))
            {
                var all = await Logits(session, decode: false);
                if (all.Length != seq.Length * vocab) throw new Exception($"the plain session gave {all.Length / vocab} rows of logits, expected {seq.Length}");
                want = all[^vocab..];
            }
            // another reduction order (a GEMV head), not other numbers: in one pass and as a decode step on an F32 K/V cache
            using (var stream = new MemoryStream(bytes))
            using (var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, lastPositionLogits: true))
            {
                Same("one pass", await Logits(session, decode: false), want, 1e-4f);
                var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(session.GgufModel!);
                using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: 64, precision: KVCachePrecision.F32);
                session.EnableGGUFDecode(kv);
                try { Same("decode step, F32 cache", await Logits(session, decode: true), want, 1e-4f); }
                finally { session.DisableGGUFDecode(); }
            }
            // the generator: its cache is BF16, which rounds the values the attention reads
            using (var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 64, engine: GgufEngine.Generator, ownsStream: true))
                Same("generator", await Logits(gen.Session, decode: true), want, 2e-2f);
        }
        finally { GGUFGraphBuilder.EnableLastPositionLogits = saved; }
    });

    /// <summary>
    /// Last-position-only logits (<see cref="GGUFGraphBuilder.EnableLastPositionLogits"/>): the graph slices the
    /// final hidden state to its LAST sequence position before output_norm + the LM head, so the head runs at M=1.
    /// For generation only the last token's logits are sampled, so the sliced graph's single logit row MUST equal
    /// the full-recompute graph's LAST position. argmax must match EXACTLY (the token actually sampled); the logit
    /// values agree within a loose tol because the M=1 head is a coalesced GEMV (different K-reduction order than
    /// the M=seq GEMM/per-element head — same numerics-order caveat as the tiled-GEMM A/B). All 6 backends; the
    /// Slice node also exercises the GGUF graph's last-position path on every backend.
    /// </summary>
    [TestMethod]
    public async Task<string> GGUFLastPositionLogits_MatchesFullLastPosition() => await RunTest(async accelerator =>
    {
        // the SIMT GEMM route (see PinSimtGemm): this test is not about the f16 tensor-core GEMM
        using var _simt = PinSimtGemm();
        using var _rows = PinFp32Rows();      // nor about the one-token kernel's 16-bit inputs (TokenRows, which has its own test against float64): one route is compared with another here
        const int embd = 256, vocab = 32, ffn = 320, ctx = 64;
        var bytes = BuildTinyQuantizedLlamaGGUF(embd, vocab, ffn, ctx, new Random(7));
        var seq = new float[] { 3, 9, 21, 5 };
        // Phase timings in the report (results JSON): the model is tiny, so this test's wall time is session creation +
        // kernel compile. 2026-11-08 it went 2.0 -> 5.5 s on CUDA / OpenCL and 3.3 -> 15.1 s on Velocity between ML on
        // SpawnDev.ILGPU 5.4.17 and 5.4.18; "full#2" re-runs the full graph with every kernel already compiled, so
        // full#1 - full#2 is the compile cost.
        var timings = new List<string>();

        async Task<float[]> LastLogits(bool lastPosOnly, string tag)
        {
            bool saved = GGUFGraphBuilder.EnableLastPositionLogits;
            try
            {
                GGUFGraphBuilder.EnableLastPositionLogits = lastPosOnly;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
                double createMs = sw.Elapsed.TotalMilliseconds;
                using var inBuf = accelerator.Allocate1D(seq);
                var outputs = await session.RunAsync(new Dictionary<string, Tensor>
                { ["input_ids"] = new Tensor(inBuf.View, new[] { 1, seq.Length }, "input_ids") });
                await accelerator.SynchronizeAsync();
                timings.Add($"{tag} create {createMs:F0} ms run {sw.Elapsed.TotalMilliseconds - createMs:F0} ms");
                var lt = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
                int outSeq = lt.ElementCount / vocab;
                if (lastPosOnly && outSeq != 1)
                    throw new Exception($"last-position graph produced {outSeq} logit rows, expected 1 ([1,1,vocab])");
                using var read = accelerator.Allocate1D<float>(vocab);
                await read.View.CopyFromAsync(lt.Data.SubView((long)(outSeq - 1) * vocab, vocab));
                await accelerator.SynchronizeAsync();
                return await read.CopyToHostAsync<float>(0, vocab);
            }
            finally { GGUFGraphBuilder.EnableLastPositionLogits = saved; }
        }

        var full = await LastLogits(lastPosOnly: false, "full#1"); // all positions, take the last
        var full2 = await LastLogits(lastPosOnly: false, "full#2"); // same graph again: kernels compiled
        var sliced = await LastLogits(lastPosOnly: true, "sliced"); // [1,1,vocab]
        for (int v = 0; v < vocab; v++)
            if (full2[v] != full[v])
                throw new Exception($"GGUFLastPositionLogits: the same full graph run twice differs at logit {v}: {full[v]} vs {full2[v]}");

        int argFull = 0, argSliced = 0;
        for (int v = 1; v < vocab; v++)
        {
            if (full[v] > full[argFull]) argFull = v;
            if (sliced[v] > sliced[argSliced]) argSliced = v;
        }
        if (argFull != argSliced)
            throw new Exception($"GGUFLastPositionLogits argmax {argSliced} != full-recompute last-position argmax {argFull}");

        float maxErr = 0;
        for (int v = 0; v < vocab; v++) maxErr = MathF.Max(maxErr, MathF.Abs(sliced[v] - full[v]));
        Console.WriteLine($"[GGUFLastPos] sliced last-position logits vs full[last]: argmax={argSliced}, maxErr={maxErr:E3}");
        if (maxErr > 1e-2f)
            throw new Exception($"GGUFLastPositionLogits maxErr={maxErr:E3} > 1e-2 — sliced last position differs from full-recompute last position");
        return $"argmax {argSliced}, maxErr {maxErr:E3}; " + string.Join("; ", timings);
    });
}
