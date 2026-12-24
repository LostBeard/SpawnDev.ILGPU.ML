using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A prompt that is cancelled while <see cref="GgufBatchDecoder"/> reads it: nothing more is queued, and the cache keeps the chunks that were complete, no more. The same prompt then goes on from
    /// there with the same logits, bit for bit, and another prompt that shares its beginning gets the tokens a fresh read gives. A token that is cancelled already changes nothing. How often the host waits
    /// for the device: at every layer when the device is slow for the limit, never when it is fast, never without a token that can be cancelled. Tiny Llama, chunks of 8.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufBatchDecoder_CancelledPrompt_GoesOnWhereItStopped() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the batch decoder's backends (CUDA, OpenCL, WebGPU)");
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf")), 64, 1, null);
        if (dec.Layers < 2) throw new Exception("the test needs a model with two layers");
        const int Chunk = 8, N = 40, New = 8; dec.PrefillChunk = Chunk; var none = new HashSet<int>(); int last = dec.Layers - 1;
        var prompt = Enumerable.Range(0, N).Select(i => (i * 37 + 5) % dec.Vocab).ToArray();
        var other = prompt[..20].Concat(Enumerable.Range(0, 20).Select(i => (i * 53 + 11) % dec.Vocab)).ToArray();      // shares 20 tokens: two chunks and a half
        if (other[20] == prompt[20]) throw new Exception("the two prompts share more than 20 tokens");
        async Task<int[]> Answer(int[] ids, bool reuse, CancellationToken ct = default) => (await dec.GenerateAsync(ids, 1, New, 0f, 1f, 1, none, ct: ct, reusePrefix: reuse))[0];
        async Task<float[]> Logits(int[] ids, bool reuse) { await dec.PrefillAsync(ids, 0f, reuse); return await dec.ReadLogitsAsync(); }
        var wantLogits = await Logits(prompt, false); var want = await Answer(prompt, false); var wantOther = await Answer(other, false);
        if (want.SequenceEqual(wantOther)) throw new Exception("both prompts have the same answer: the test would see nothing");
        if (dec.PromptWaits != 0) throw new Exception($"{dec.PromptWaits} waits in prompts nobody can cancel");

        var seen = new List<(int Position, int Layer)>();
        // reads `ids` and cancels right behind one layer of one chunk
        async Task Stop(int[] ids, int position, int layer)
        {
            using var stop = new CancellationTokenSource(); seen.Clear();
            dec.PromptLayerQueued = (p, l) => { seen.Add((p, l)); if (p == position && l == layer) stop.Cancel(); };
            try { await ExpectThrows<OperationCanceledException>($"cancelled at {position}, layer {layer}", () => Answer(ids, true, stop.Token)); }
            finally { dec.PromptLayerQueued = null; }
            if (seen.Count == 0 || seen[^1] != (position, layer)) throw new Exception($"cancelled at {position}, layer {layer}, but went on to {(seen.Count == 0 ? "nothing" : seen[^1].ToString())}");
        }
        void Kept(string what, int rows) { if (dec.LastReusedPrefix != rows) throw new Exception($"{what}: {dec.LastReusedPrefix} tokens were kept, expected {rows}"); }
        void Same<T>(string what, T[] got, T[] expected) where T : IEquatable<T> { if (!got.AsSpan().SequenceEqual(expected)) throw new Exception($"{what}: not what a fresh read gives"); }

        foreach (double limit in new[] { 0.0, 1e12 })      // the host waits at every layer; then, knowing the device, never
        {
            string at = $"at most {limit:G3} ms ahead, "; dec.MostAheadMs = limit;
            await Logits(prompt, false);                                  // leaves no beginning to keep
            await Stop(prompt, 16, 0);                                    // in the third chunk: two are complete
            Same(at + "the same prompt", await Logits(prompt, true), wantLogits); Kept(at + "the same prompt", 16);
            await Stop(prompt, 16, 0);
            Same(at + "another prompt", await Answer(other, true), wantOther); Kept(at + "another prompt", 16);      // it shares 20 tokens, but the third chunk is not whole
            await Answer(prompt, false); await Stop(other, 20, 0);        // in the first chunk behind a kept beginning: only that is left
            Same(at + "the prompt before", await Answer(prompt, true), want); Kept(at + "the prompt before", 20);
            await Answer(other, false); await Stop(prompt, 20 + Chunk, last);      // behind a chunk's last layer: it counts
            Same(at + "stopped between two chunks", await Answer(prompt, true), want); Kept(at + "stopped between two chunks", 20 + 2 * Chunk);
            using var over = new CancellationTokenSource(); over.Cancel();
            await ExpectThrows<OperationCanceledException>("a token that is cancelled already", () => Answer(other, true, over.Token));
            Same(at + "after a request that never began", await Answer(prompt, true), want); Kept(at + "after a request that never began", N - 1);
        }

        using var can = new CancellationTokenSource(); int layers = N / Chunk * dec.Layers;
        foreach (var (limit, waits) in new[] { (0.0, layers), (1e12, 0) })
        {
            dec.MostAheadMs = limit; int before = dec.PromptWaits;
            Same($"at most {limit:G3} ms ahead", await Answer(prompt, false, can.Token), want);
            if (dec.PromptWaits - before != waits) throw new Exception($"at most {limit:G3} ms ahead: {dec.PromptWaits - before} waits, expected {waits}");
        }
        Console.WriteLine($"[cancelled prompt] {accelerator.AcceleratorType}: {dec.Layers} layers, stops in and between chunks, the same answers");
    });

    /// <summary>
    /// The same for a session (<see cref="InferenceSession.RunDecodeStepAsync(Dictionary{string, Tensor}, CancellationToken)"/>), with a model that keeps K/V rows only, one with short convolutions and one with a Gated DeltaNet block:
    /// their states describe one position, and a part that is cancelled has moved some of them on. Cancelled in the third part of a prompt, in a prompt behind other tokens, and in the first part of all, the cursor and the states
    /// are where the part began, no buffer stays rented, and what is read next gives the bits of a read that nobody cancelled.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Session_CancelledPrompt_GoesOnWhereItStopped() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm(); var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        const int Embd = 256, Ffn = 320, Part = 8, N = 40; var report = new List<string>();
        foreach (var (name, gguf) in new[] { ("K/V rows", await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf")), ("short convolutions", BuildTinyLfm2GGUF(Embd, 32, Ffn, 64, 3, new Random(11))),
            ("Gated DeltaNet", BuildTinyQwen35GGUF(Embd, 32, Ffn, 64, new Random(21))) })
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL && name == "Gated DeltaNet") continue;      // needs several stores a thread
            if (accelerator.AcceleratorType == AcceleratorType.CPU && name != "K/V rows") continue;              // quantized products run in groups of 768 threads there: past 10 minutes
            using var stream = new MemoryStream(gguf); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, lastPositionLogits: true);
            var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(session.GgufModel!); using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: 64, precision: KVCachePrecision.F32); session.EnableGGUFDecode(kv);
            try
            {
                int vocab = 32, middle = session.NodeCount / 2;
                var prompt = Enumerable.Range(0, N).Select(i => (i * 7 + 5) % vocab).ToArray(); var other = Enumerable.Range(0, N / 2).Select(i => (i * 11 + 3) % vocab).ToArray();
                async Task<float[]> Read(int[] ids, CancellationToken ct = default)
                {
                    using var input = accelerator.Allocate1D(ids.Select(i => (float)i).ToArray());
                    try
                    {
                        var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") }, ct);
                        var l = o.TryGetValue("logits", out var x) ? x : o.Values.First(); int row = l.Shape[^1];
                        using var read = accelerator.Allocate1D<float>(row); await read.View.CopyFromAsync(l.Data.SubView(l.ElementCount - row, row)); await accelerator.SynchronizeAsync(); session.ReturnOutputs(o);
                        return await read.CopyToHostAsync<float>(0, row);
                    }
                    finally { await accelerator.SynchronizeAsync(); }
                }
                void At(string what, int position)
                {
                    int state = session.RecurrentState?.StatePos ?? session.ConvStateCache?.StatePos ?? position;
                    if (session.DecodePastLen != position || state != position) throw new Exception($"{name}, {what}: the cursor is {session.DecodePastLen} and the state at {state}, expected {position}");
                }
                void Same(string what, float[] got, float[] want)
                {
                    for (int i = 0; i < want.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{name}, {what}: logit {i} is {got[i]:G9}, without a cancel {want[i]:G9}");
                }
                var seen = new List<(int Position, int Node)>();
                async Task Stop(string what, int[] ids, int position, int kept)
                {
                    using var stop = new CancellationTokenSource(); seen.Clear(); int live = session.LivePoolBuffers; long deviations = BufferPool.PlannedReuseDeviations; (int, int) at = (-1, -1);
                    session.BeforePromptNode = (p, n) => { seen.Add((p, n)); if (p == position && n >= middle && !stop.IsCancellationRequested) { at = (p, n); stop.Cancel(); } };      // folded nodes are not visited
                    try { await ExpectThrows<OperationCanceledException>($"{name}, {what}", () => Read(ids, stop.Token)); } finally { session.BeforePromptNode = null; }
                    if (at.Item1 < 0 || seen[^1] != at) throw new Exception($"{name}, {what}: cancelled at {at}, but went on to {(seen.Count == 0 ? "nothing" : seen[^1].ToString())}");
                    if (BufferPool.PlannedReuseDeviations != deviations) throw new Exception($"{name}, {what}: the run counts as one that needs other buffers, three of those and the executor plans no more");
                    At(what, kept); if (session.LivePoolBuffers != live) throw new Exception($"{name}, {what}: {session.LivePoolBuffers} buffers are rented, {live} before");
                }

                // in parts: the parts before stay
                session.PromptChunk = Part; session.ResetGGUFDecode(); await Read(prompt); session.ResetGGUFDecode();      // twice: buffers that stay with the session are there from the first time
                var parts = await Read(prompt); var next = await Read(new[] { 9 });
                session.ResetGGUFDecode(); await Stop("in the third part", prompt, 2 * Part, 2 * Part);
                Same("the rest of the prompt", await Read(prompt[(2 * Part)..]), parts); At("the rest of the prompt", N); Same("a token behind it", await Read(new[] { 9 }), next);
                // in one piece behind other tokens: those stay, whatever follows
                session.PromptChunk = int.MaxValue; session.ResetGGUFDecode(); await Read(prompt[..12]); await Read(prompt[12..]); session.ResetGGUFDecode(); await Read(prompt[..12]); var want = await Read(other);
                if (want.SequenceEqual(parts)) throw new Exception($"{name}: two prompts with the same logits, this test would see nothing");
                session.ResetGGUFDecode(); await Read(prompt[..12]); await Stop("behind twelve tokens", prompt[12..], 12, 12); Same("other tokens behind the twelve", await Read(other), want);
                // the first part of all: nothing stays
                session.ResetGGUFDecode(); var fresh = await Read(prompt); session.ResetGGUFDecode(); await Stop("at the start", prompt, 0, 0); Same("the prompt again", await Read(prompt), fresh);

                // a token that is cancelled already changes nothing, and a step of one token does not look at it
                using var over = new CancellationTokenSource(); over.Cancel(); await ExpectThrows<OperationCanceledException>($"{name}: cancelled before it began", () => Read(other, over.Token)); At("cancelled before it began", N);
                await Read(new[] { 9 }, over.Token); At("one token", N + 1);

                // the host waits behind every node, or never once it knows the device; without a token nobody looks
                using var can = new CancellationTokenSource(); session.BeforePromptNode = (p, n) => seen.Add((p, n));
                try
                {
                    foreach (double limit in new[] { 0.0, 1e12 })
                    {
                        session.PromptPace.MostAheadMs = limit; seen.Clear(); int before = session.PromptPace.Waits; session.ResetGGUFDecode(); Same($"at most {limit:G3} ms ahead", await Read(prompt, can.Token), fresh);
                        int waits = session.PromptPace.Waits - before, launched = seen.Count(x => x.Node > 0);
                        if (launched < session.NodeCount / 2 || waits != (limit == 0 ? launched : 0)) throw new Exception($"{name}, at most {limit:G3} ms ahead: {waits} waits for {launched} nodes");
                    }
                    seen.Clear(); session.ResetGGUFDecode(); await Read(prompt); if (seen.Count > 0) throw new Exception($"{name}: {seen.Count} looks in a prompt nobody can cancel");
                }
                finally { session.BeforePromptNode = null; }
                report.Add($"{name}: {session.NodeCount} nodes");
            }
            finally { session.DisableGGUFDecode(); }
        }
        Console.WriteLine($"[cancelled prompt] {accelerator.AcceleratorType}, session: {string.Join(", ", report)}; the same bits");
    });

    /// <summary>A generator whose request is cancelled while the prompt is read, on the session engine and (CUDA, OpenCL, WebGPU) on the batch decoder: it says so and how much was read, keeps the parts that were complete, and the same
    /// prompt goes on from there with the same answer. A request that is cancelled before it begins has read nothing and loses nothing.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_CancelledPrompt_KeepsWhatWasRead() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm(); var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const int Part = 8, N = 40, New = 6;
        var bytes = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf"); bool both = accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU;
        foreach (var engine in both ? new[] { GgufEngine.Generator, GgufEngine.BatchDecoder } : new[] { GgufEngine.Generator })
        {
            using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 64, engine: engine, ownsStream: true); var dec = gen.BatchDecoder;
            if (gen.Engine != engine) throw new Exception($"asked for {engine}, got {gen.Engine}");
            if (dec != null) dec.PrefillChunk = Part; else gen.Session.PromptChunk = Part;
            var prompt = Enumerable.Range(0, N).Select(i => (i * 7 + 5) % 32).ToArray(); var other = prompt.Select(i => (i + 13) % 32).ToArray(); var config = new GenerationConfig { MaxNewTokens = New };
            var want = await gen.GenerateAsync(prompt, config); var wantOther = await gen.GenerateAsync(other, config);
            if (want.Stats!.PrefillTokens != N) throw new Exception($"{engine}: {want.Stats.PrefillTokens} tokens read of {N}");
            using var stop = new CancellationTokenSource(); int middle = dec != null ? 0 : gen.Session.NodeCount / 2;
            void Look(int p, int n) { if (p == 3 * Part && n >= middle) stop.Cancel(); }
            if (dec != null) dec.PromptLayerQueued = Look; else gen.Session.BeforePromptNode = Look;
            GenerationResult cut; try { cut = await gen.GenerateAsync(prompt, config, ct: stop.Token); } finally { if (dec != null) dec.PromptLayerQueued = null; else gen.Session.BeforePromptNode = null; }
            if (cut.Stop != StopReason.Cancelled || cut.GeneratedTokenIds.Length != 0 || cut.Stats!.PrefillTokens != 3 * Part) throw new Exception($"{engine}, cancelled in the fourth part: {cut.Stop}, {cut.GeneratedTokenIds.Length} tokens, {cut.Stats!.PrefillTokens} read");
            var never = await gen.GenerateAsync(other, config, ct: stop.Token); if (never.Stop != StopReason.Cancelled || never.Stats!.PrefillTokens != 0) throw new Exception($"{engine}, cancelled before it began: {never.Stop}, {never.Stats!.PrefillTokens} read");
            var again = await gen.GenerateAsync(prompt, config);
            if (gen.LastReusedPrefix != 3 * Part || !again.GeneratedTokenIds.SequenceEqual(want.GeneratedTokenIds)) throw new Exception($"{engine}, the prompt again: {gen.LastReusedPrefix} tokens kept, {string.Join(" ", again.GeneratedTokenIds)}, expected {string.Join(" ", want.GeneratedTokenIds)}");
            if (!(await gen.GenerateAsync(other, config)).GeneratedTokenIds.SequenceEqual(wantOther.GeneratedTokenIds)) throw new Exception($"{engine}: another prompt after it has another answer");
        }
    });
}
