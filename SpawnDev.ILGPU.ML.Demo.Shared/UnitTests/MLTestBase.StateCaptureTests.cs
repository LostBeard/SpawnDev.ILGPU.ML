using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.SpawnJS;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A tiny qwen35: block 0 = Gated DeltaNet (2 key heads and 4 value heads of 32, a convolution over 4 tokens), block 1 = gated attention (4 heads of 64), rotary sections for pictures.</summary>
    private static byte[] BuildTinyQwen35GGUF(int embd, int vocab, int ffn, int ctx, Random rng)
    {
        const int keyHeads = 2, valueHeads = 4, dim = 32, taps = 4; int channels = (2 * keyHeads + valueHeads) * dim, inner = valueHeads * dim;
        byte[] F32(int count, float center = 0f, float spread = 0.5f) { var b = new byte[count * 4]; for (int i = 0; i < count; i++) BitConverter.GetBytes(center + (float)(rng.NextDouble() - 0.5) * spread).CopyTo(b, i * 4); return b; }
        byte[] Q(GGMLType t, int k, int n) { int rb = RowBytes(t, k); var all = new byte[n * rb]; for (int r = 0; r < n; r++) Buffer.BlockCopy(MakeBlocks(t, k, rng), 0, all, r * rb, rb); return all; }
        var tensors = new List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>();
        void Linear(string name, int from, int to) { if (from % 256 == 0) tensors.Add((name, new long[] { from, to }, GGMLType.Q4_K, Q(GGMLType.Q4_K, from, to))); else tensors.Add((name, new long[] { from, to }, GGMLType.F32, F32(from * to, spread: 0.1f))); }
        void Raw(string name, float center, float spread, params long[] ne) => tensors.Add((name, ne, GGMLType.F32, F32((int)ne.Aggregate(1L, (a, b) => a * b), center, spread)));
        tensors.Add(("token_embd.weight", new long[] { embd, vocab }, GGMLType.Q6_K, Q(GGMLType.Q6_K, embd, vocab)));
        for (int l = 0; l < 2; l++)
        {
            string b = $"blk.{l}."; Raw(b + "attn_norm.weight", 1f, 0.2f, embd);
            if (l == 0)
            {
                Linear(b + "attn_qkv.weight", embd, channels); Linear(b + "attn_gate.weight", embd, inner);
                // the decay is exp(ssm_a * softplus(alpha + ssm_dt)): ssm_a is stored negative (-exp of the trained value), and alpha and beta stay about 1 (the random Q4_K weights are about 20)
                Raw(b + "ssm_alpha.weight", 0f, 0.1f, embd, valueHeads); Raw(b + "ssm_beta.weight", 0f, 0.1f, embd, valueHeads);
                Raw(b + "ssm_conv1d.weight", 0.3f, 1f, taps, channels); Raw(b + "ssm_a", -0.5f, 0.4f, valueHeads); Raw(b + "ssm_dt.bias", -2f, 0.5f, valueHeads); Raw(b + "ssm_norm.weight", 1f, 0.2f, dim); Linear(b + "ssm_out.weight", inner, embd);
            }
            else
            {
                Linear(b + "attn_q.weight", embd, 2 * embd); Linear(b + "attn_k.weight", embd, embd); Linear(b + "attn_v.weight", embd, embd); Linear(b + "attn_output.weight", embd, embd);
                Raw(b + "attn_q_norm.weight", 1f, 0.2f, embd / 4); Raw(b + "attn_k_norm.weight", 1f, 0.2f, embd / 4);
            }
            Raw(b + "post_attention_norm.weight", 1f, 0.2f, embd); Linear(b + "ffn_gate.weight", embd, ffn); Linear(b + "ffn_up.weight", embd, ffn); Linear(b + "ffn_down.weight", ffn, embd);
        }
        Raw("output_norm.weight", 1f, 0.2f, embd);
        return SerializeGGUF(tensors, new (string, object)[]
        {
            ("general.architecture", "qwen35"), ("general.name", "tiny-qwen35-test"), ("qwen35.embedding_length", (uint)embd), ("qwen35.block_count", 2u), ("qwen35.attention.head_count", 4u), ("qwen35.attention.head_count_kv", 4u),
            ("qwen35.vocab_size", (uint)vocab), ("qwen35.feed_forward_length", (uint)ffn), ("qwen35.context_length", (uint)ctx), ("qwen35.ssm.group_count", (uint)keyHeads), ("qwen35.ssm.state_size", (uint)dim),
            ("qwen35.ssm.inner_size", (uint)inner), ("qwen35.rope.dimension_sections", new[] { 11, 11, 10, 0 }),
        });
    }

    private enum StepsBy { Running, Replaying, RunningAfterAFailedCapture }

    /// <summary>The logits of a model with state after a prompt, after each token of an answer, after the next prompt (several tokens at once) and after each token of the next answer. After every step the state has to describe the
    /// session's cursor, or the next turn of a chat could not go on from it.</summary>
    private static async Task<float[][]> StatefulDecode(Accelerator accelerator, byte[] gguf, int vocab, int[] tokens, int prompt, int answered, int next, StepsBy by, Func<Task>? beforeReplay = null)
    {
        using var session = InferenceSession.CreateFromGGUF(accelerator, gguf); var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(GGUFParser.Parse(gguf));
        using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: tokens.Length, precision: KVCachePrecision.F32); session.EnableGGUFDecode(kv); IRecordedStep? plan = null; bool failed = false; using var argmax = new GpuArgMax(accelerator);
        try
        {
            using var ids = accelerator.Allocate1D<float>(tokens.Length); var logits = new List<float[]>();
            async Task<float[]> Last(IReadOnlyDictionary<string, Tensor> o) { var l = o.TryGetValue("logits", out var x) ? x : o.Values.First(); return await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); }
            async Task Run(int from, int to)
            {
                int n = to - from; ids.View.SubView(0, n).CopyFromCPU(tokens[from..to].Select(x => (float)x).ToArray());
                logits.Add(await Last(await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View.SubView(0, n), new[] { 1, n }, "input_ids") })));
            }
            async Task Step(int p)
            {
                if (by == StepsBy.RunningAfterAFailedCapture && !failed)
                {
                    failed = true; bool threw = false; WebGPUDecodeCapture.BeforeComparing = () => throw new InvalidOperationException("this capture is to fail");
                    try { await RecordStep(session, tokens[p], argmax); } catch (InvalidOperationException e) when (e.Message == "this capture is to fail") { threw = true; } finally { WebGPUDecodeCapture.BeforeComparing = null; }
                    if (!threw) throw new Exception("the capture did not fail");
                }
                if (by != StepsBy.Replaying) await Run(p, p + 1);
                else if (plan == null) { plan = await RecordStep(session, tokens[p], argmax) ?? throw new Exception($"the capture was refused: {CudaDecodeCapture.LastRefusal}"); logits.Add(await Last(plan.StepOutputs)); }
                else { if (beforeReplay != null) await beforeReplay(); logits.Add((float[])(await plan.PatchAndReadLogitsAsync(tokens[p], p)).Clone()); }
                int state = session.RecurrentState?.StatePos ?? session.ConvStateCache!.StatePos;
                if (session.DecodePastLen != p + 1 || state != p + 1) throw new Exception($"after token {p} the cursor is {session.DecodePastLen} and the state is at {state} ({by})");
            }
            await Run(0, prompt); for (int p = prompt; p < answered; p++) await Step(p);
            await Run(answered, answered + next); for (int p = answered + next; p < tokens.Length; p++) await Step(p);
            return logits.ToArray();
        }
        finally { plan?.Dispose(); session.DisableGGUFDecode(); }
    }

    /// <summary>
    /// Decoding by replaying a recorded step, for the models that keep state besides their K/V rows: Gated DeltaNet blocks (Qwen3.5, refused until 2026-12-23) and short convolutions (LFM2). Two turns of a chat have the logits of the
    /// session that runs every step, the state is at the cursor after each, and a capture that fails leaves the session where it was. WebGPU and, since 2026-12-29, CUDA.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task WebGPUDecodeCapture_ModelsWithState_MatchRunning() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda)) throw new UnsupportedTestException("steps are recorded on WebGPU and CUDA");
        const int embd = 256, vocab = 32, ffn = 320, total = 40, prompt = 7, answered = 22, next = 5; var rng = new Random(3); var tokens = Enumerable.Range(0, total).Select(_ => rng.Next(vocab)).ToArray(); var wrong = new List<string>();
        foreach (var (name, gguf) in new[] { ("qwen35", BuildTinyQwen35GGUF(embd, vocab, ffn, 64, new Random(21))), ("lfm2", BuildTinyLfm2GGUF(embd, vocab, ffn, 64, 3, new Random(11))) })
        {
            var running = await StatefulDecode(accelerator, gguf, vocab, tokens, prompt, answered, next, StepsBy.Running); float size = running.Max(l => l.Max(MathF.Abs)); string line = "";
            // the state has to matter, or none of this would show: the same tokens after another beginning
            var others = (int[])tokens.Clone(); for (int i = 0; i < prompt; i++) others[i] = (others[i] + 1 + i) % vocab; var elsewhere = await StatefulDecode(accelerator, gguf, vocab, others, prompt, answered, next, StepsBy.Running);
            if (!(Far(running[1], elsewhere[1]) > 0.01f * size)) { wrong.Add($"{name}: another prompt changes the logits by {Far(running[1], elsewhere[1]):G3} of {size:G3} only"); continue; }
            foreach (var by in new[] { StepsBy.Replaying, StepsBy.RunningAfterAFailedCapture })
            {
                try
                {
                    var got = await StatefulDecode(accelerator, gguf, vocab, tokens, prompt, answered, next, by); float worst = 0; if (got.Length != running.Length) throw new Exception($"{got.Length} steps, {running.Length} expected");
                    for (int i = 0; i < got.Length; i++) { float d = Far(running[i], got[i]); if (!(d <= 1e-4f * size)) throw new Exception($"step {i} is {d:G3} from running it (largest logit {size:G3})"); worst = Math.Max(worst, d); }
                    line += $", {by} {worst:G3}";
                }
                catch (Exception e) { wrong.Add($"{name}, {by}: {e.Message}"); }
            }
            Console.WriteLine($"[StateCapture] {name}: largest difference to running every step{line}, largest logit {size:G3}");
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// A recorded step that stops on the card and goes on where it stopped, with the kernels of real models (WebGPUStoppablePlan of SpawnDev.ILGPU; Qwen4 needs it: a block whose experts are not all on the card stops the step). Every
    /// replay but the first of each plan stops at about a third of many places chosen at random, and two turns of a chat have the logits of a session that runs every step. WebGPU.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task WebGPUDecodeCapture_StopsAndGoesOn_MatchesRunning() => await RunTest(async accelerator =>
    {
        if (accelerator is not SpawnDev.ILGPU.WebGPU.WebGPUAccelerator webGpu) throw new UnsupportedTestException("WebGPU");
        const int embd = 256, vocab = 32, ffn = 320, total = 40, prompt = 7, answered = 22, next = 5; var rng = new Random(5); var tokens = Enumerable.Range(0, total).Select(_ => rng.Next(vocab)).ToArray(); var js = SpawnJSRuntime.Instance; var wrong = new List<string>();
        await webGpu.EnableStoppablePlansAsync();
        using (var s = typeof(MLTestBase).Assembly.GetManifestResourceStream("stopping_replays.js") ?? throw new Exception("stopping_replays.js is not embedded"))
        {
            using var ms = new MemoryStream(); s.CopyTo(ms); using var module = await js.Import("data:text/javascript;base64," + Convert.ToBase64String(ms.ToArray()));
        }
        foreach (var (name, gguf) in new[] { ("qwen35", BuildTinyQwen35GGUF(embd, vocab, ffn, 64, new Random(21))), ("lfm2", BuildTinyLfm2GGUF(embd, vocab, ffn, 64, 3, new Random(11))) })
        {
            js.Call<SpawnDev.SpawnJS.JSObjects.GPUDevice, int, int, int>("ilgpuStoppingReplays.start", webGpu.NativeAccelerator.NativeDevice!, 77, 3); string stats = "";
            try
            {
                var got = await StatefulDecode(accelerator, gguf, vocab, tokens, prompt, answered, next, StepsBy.Replaying, async () => await js.CallAsync<int>("ilgpuStoppingReplays.ready")); stats = js.Call<string>("ilgpuStoppingReplays.stop");
                var running = await StatefulDecode(accelerator, gguf, vocab, tokens, prompt, answered, next, StepsBy.Running); float size = running.Max(l => l.Max(MathF.Abs)), worst = got.Zip(running).Max(p => Far(p.Second, p.First));
                Console.WriteLine($"[StateCapture] {name}, stopping: largest difference to running every step {worst:G3}, largest logit {size:G3}; {stats}");
                if (got.Length != running.Length || !(worst <= 1e-4f * size)) wrong.Add($"{name}: {worst:G3} from running every step (largest logit {size:G3}); {stats}");
                using var counts = System.Text.Json.JsonDocument.Parse(stats); int Count(string of) => counts.RootElement.GetProperty(of).GetInt32();
                if (Count("stops") < 2 * Count("replays") || Count("replays") < 20 || Count("copies") + Count("programs") < 5) wrong.Add($"{name}: hardly stopped, {stats}");
            }
            catch (Exception e) { wrong.Add($"{name}: {e.Message}"); }
            finally { js.Call<string>("ilgpuStoppingReplays.stop"); }
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// A recorded step holds the rotary position as the cursor plus a constant, which the pictures before it make. In a context with pictures of the same size it is right; without them it says that it does not fit
    /// (<see cref="WebGPUDecodeCapture.Fits"/>), and replayed all the same it is wrong. WebGPU.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task WebGPUDecodeCapture_Pictures_ThePlanKnowsWhereItFits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("WebGPU");
        const int embd = 256, vocab = 32, ffn = 320, prompt = 14, total = 20; var rng = new Random(4); var tokens = Enumerable.Range(0, total).Select(_ => rng.Next(vocab)).ToArray(); var gguf = BuildTinyQwen35GGUF(embd, vocab, ffn, 64, new Random(21));
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(gguf), withPictures: true); var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(GGUFParser.Parse(gguf));
        using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: 64, precision: KVCachePrecision.F32); session.EnableGGUFDecode(kv); WebGPUDecodeCapture? plan = null;
        using var ids = accelerator.Allocate1D<float>(total); using var one = accelerator.Allocate1D(Enumerable.Range(0, 8 * embd).Select(_ => (float)rng.NextDouble() - 0.5f).ToArray()); using var two = accelerator.Allocate1D(Enumerable.Range(0, 8 * embd).Select(_ => (float)rng.NextDouble() - 0.5f).ToArray());
        async Task<float[]> Last(IReadOnlyDictionary<string, Tensor> o) { var l = o.TryGetValue("logits", out var x) ? x : o.Values.First(); return await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); }
        async Task<float[]> Run(int from, int to)
        {
            int n = to - from; ids.View.SubView(0, n).CopyFromCPU(tokens[from..to].Select(x => (float)x).ToArray());
            return await Last(await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View.SubView(0, n), new[] { 1, n }, "input_ids") }));
        }
        async Task<List<float[]>> Context(MemoryBuffer1D<float, Stride1D.Dense>? picture, bool replay)
        {
            var logits = new List<float[]>(); session.ResetGGUFDecode(); session.SetPictures(picture == null ? Array.Empty<ContextPictures.Picture>() : new[] { new ContextPictures.Picture(3, 2, 4, picture.View) }); await Run(0, prompt);
            for (int p = prompt; p < total; p++)
                if (!replay) logits.Add(await Run(p, p + 1));
                else if (plan == null) { plan = await WebGPUDecodeCapture.TryCaptureAsync(session, tokens[p]) ?? throw new Exception("the capture was refused"); logits.Add(await Last(plan.StepOutputs)); }
                else
                {
                    if (plan.Fits(session) != (picture != null)) throw new Exception($"recorded behind a picture, now {(picture == null ? "without one" : "behind one of the same size")}: fits {plan.Fits(session)}");
                    logits.Add((float[])(await plan.PatchAndReadLogitsAsync(tokens[p], p)).Clone());
                }
            return logits;
        }
        try
        {
            // no plan can start with the first token of a context, or with a picture ahead of the cursor
            var early = new List<string>(); if (WebGPUDecodeCapture.CanStart(session)) early.Add("at the first token");
            session.SetPictures(new[] { new ContextPictures.Picture(3, 2, 4, one.View) }); await Run(0, 2); if (WebGPUDecodeCapture.CanStart(session)) early.Add("right before a picture");
            if (early.Count > 0) throw new Exception($"a capture may start {string.Join(" and ", early)}");
            var a = await Context(one, false); var b = await Context(two, false); var none = await Context(null, false); float size = a.Concat(b).Concat(none).Max(l => l.Max(MathF.Abs));
            float Off(List<float[]> x, List<float[]> y) => x.Zip(y).Max(p => Far(p.First, p.Second));
            float offA = Off(a, await Context(one, true)), offB = Off(b, await Context(two, true)), offNone = Off(none, await Context(null, true)), apart = Off(a, b);
            string line = $"[StateCapture] pictures: replayed behind the picture it was recorded with {offA:G3}, behind another {offB:G3}, without one {offNone:G3}; the two pictures' answers are {apart:G3} apart, largest logit {size:G3}"; Console.WriteLine(line);
            if (!(offA <= 1e-4f * size && offB <= 1e-4f * size && offNone > 1e-3f * size && apart > 1e-2f * size)) throw new Exception(line);
        }
        finally { plan?.Dispose(); session.DisableGGUFDecode(); }
    });
}
