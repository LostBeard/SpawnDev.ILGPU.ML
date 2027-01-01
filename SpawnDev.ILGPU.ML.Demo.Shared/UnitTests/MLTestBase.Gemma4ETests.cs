using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A tiny Gemma 4 E model (E2B / E4B: the last blocks attend over the keys and values of an earlier block of their kind, and every block adds an embedding of its own) against the float64 reference
    /// of tools/gemma4-ref/make_tiny_gemma4e.py, which agrees with llama.cpp: the logits of every position in one pass, one token at a time, after a prompt, after a reset, and for a prompt in parts.
    /// The window is shorter than the prompt. The sharing blocks have no store of their own and do not write into the one they read.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Gemma4E_TinyModel_MatchesReference() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"); var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma4e-tiny.expected.json")).RootElement;
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray(); var sources = expected.GetProperty("sources").EnumerateArray().Select(s => s.GetInt32()).ToArray();
        var want = expected.GetProperty("logits").EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray(); int vocab = want[0].Length, T = tokens.Length;

        // whose keys and values each block reads, who keeps a store, and that a sharing block only reads it
        var model = GGUFParser.Parse(bytes); var (heads, _) = GGUFGraphBuilder.GetKvCacheGeometry(model);
        var attention = GGUFGraphBuilder.BuildGraph(model).Graph.Nodes.Where(n => n.OpType == "FusedAttention").ToArray();
        if (attention.Length != sources.Length) throw new Exception($"{attention.Length} attention nodes for {sources.Length} blocks");
        for (int b = 0; b < sources.Length; b++)
        {
            bool shares = sources[b] != b; int source = GGUFGraphBuilder.KvSourceLayer(model, b), layer = attention[b].Attributes!["layer"].GetInt32();
            if (source != sources[b] || layer != sources[b]) throw new Exception($"block {b} reads the keys and values of block {source} (its node says {layer}), expected {sources[b]}");
            if (heads[b] > 0 == shares || attention[b].Attributes!.ContainsKey("kv_shared") != shares) throw new Exception($"block {b}, source {sources[b]}: {heads[b]} heads in a store of its own, marked as sharing: {attention[b].Attributes!.ContainsKey("kv_shared")}");
        }

        double worst = 0;
        void Compare(string what, int from, ReadOnlySpan<float> got)
        {
            for (int i = 0; i < got.Length; i++)
            {
                double off = Math.Abs((double)got[i] - want[from + i / vocab][i % vocab]);
                if (!(off < 3e-4)) throw new Exception($"{what}: position {from + i / vocab}, token {i % vocab}: {got[i]:G7}, expected {want[from + i / vocab][i % vocab]:G7}");
                worst = Math.Max(worst, off);
            }
        }
        async Task<float[]> Values(Dictionary<string, Tensor> outputs, int rows)
        {
            var logits = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
            if (logits.ElementCount < rows * vocab) throw new Exception($"{logits.ElementCount} logits, {rows} rows of {vocab} expected");
            using var read = accelerator.Allocate1D<float>(rows * vocab);
            await read.View.CopyFromAsync(logits.Data.SubView(0, rows * vocab)); await accelerator.SynchronizeAsync();
            return await read.CopyToHostAsync<float>(0, rows * vocab);
        }

        using (var session = InferenceSession.CreateFromGGUF(accelerator, bytes))
        {
            using (var ids = accelerator.Allocate1D(tokens))
                Compare("one pass", 0, await Values(await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, T }, "input_ids") }), T));
            using var kv = Qwen4KvCache(accelerator, bytes, 64);
            session.EnableGGUFDecode(kv);
            try
            {
                foreach (var (what, prompt) in new[] { ("token by token", 1), ("a prompt of 9, then single tokens", 9), ("again after a reset", 4) })
                {
                    session.ResetGGUFDecode();
                    Compare(what, 0, await Qwen4DecodeStep(accelerator, session, tokens[..prompt], vocab));
                    for (int pos = prompt; pos < T; pos++) Compare(what, pos, await Qwen4DecodeStep(accelerator, session, new[] { tokens[pos] }, vocab));
                }
            }
            finally { session.DisableGGUFDecode(); }
        }

        // from a stream, only the last position's logits, the prompt in parts: the per-layer embeddings of later parts are read ahead
        using var stream = new MemoryStream(bytes);
        using var streamed = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, lastPositionLogits: true);
        using (var ids = accelerator.Allocate1D(tokens))
            Compare("one pass, the last position", T - 1, await Values(await streamed.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, T }, "input_ids") }), 1));
        var cut = GGUF.GGUFGraphBuilder.BuildGraph(GGUF.GGUFParser.Parse(bytes), lastPositionLogits: true).Graph; int slices = cut.Nodes.Count(n => n.OpType == "Slice" && n.Outputs[0].EndsWith("_of_last_row"));
        if (slices != 2) throw new Exception($"{slices} slices before the blocks that share their K/V, not 2: they run for the whole prompt");
        using var store = Qwen4KvCache(accelerator, bytes, 64);
        streamed.EnableGGUFDecode(store);
        try
        {
            const int Prompt = 16;
            foreach (int part in new[] { int.MaxValue, 7, 1 })
            {
                streamed.ResetGGUFDecode(); streamed.PromptChunk = part;
                foreach (var (from, to) in new[] { (0, Prompt), (Prompt, Prompt + 1), (Prompt + 1, T) })
                {
                    using var ids = accelerator.Allocate1D(tokens[from..to]);
                    Compare($"prompt in parts of {part}", to - 1, await Values(await streamed.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, to - from }, "input_ids") }), 1));
                }
            }
        }
        finally { streamed.DisableGGUFDecode(); }
        Console.WriteLine($"[Gemma 4 E] {accelerator.AcceleratorType}: 1 pass, 3 decodes and 3 prompts in parts over {T} positions, largest error of a logit {worst:E1}");
    });

    /// <summary>
    /// A loader that opens the model's file itself, by address or from the hub, closes it after the load, but not for a model that goes on reading it, as this one does for the rows of each block's own embedding: then it closes with the session.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Gemma4E_LoadersKeepTheFileTheModelReads() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const string file = "gemma4e-tiny.gguf", address = "test-models/" + file;
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma4e-tiny.expected.json")).RootElement; var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = expected.GetProperty("logits").EnumerateArray().SelectMany(row => row.EnumerateArray().Select(v => v.GetSingle())).ToArray(); double worst = 0; var ways = new List<string>();
        async Task Check(string way, Func<Task<InferenceSession>> load)
        {
            using var session = await load(); using var ids = accelerator.Allocate1D(tokens); if (!session.ReadsGgufSource) throw new Exception($"{way}: this model does not read its file, so the test proves nothing");
            var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids") });
            var got = await ReadTensor(accelerator, outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First()); if (got.Length != want.Length) throw new Exception($"{way}: {got.Length} logits, {want.Length} expected");
            for (int i = 0; i < got.Length; i++) { double off = Math.Abs((double)got[i] - want[i]); worst = Math.Max(worst, off); if (!(off < 3e-4)) throw new Exception($"{way}: logit {i} is {got[i]:G7}, expected {want[i]:G7}"); }
            ways.Add(way);
        }
        await Check("CreateFromFileAsync", () => InferenceSession.CreateFromFileAsync(accelerator, http, address));
        await Check("CreateFromGGUFAsync", () => InferenceSession.CreateFromGGUFAsync(accelerator, http, address));
        if (OperatingSystem.IsBrowser())
        {
            // from the hub: the file is in the browser's storage already, under the hub's name for it, so nothing is fetched
            var js = RequireBrowserRuntime(); const string repo = "ilgpu-ml-test/keeps-its-file", key = "hf_ilgpu-ml-test_keeps-its-file_main_" + file; using var cache = new Hub.OpfsModelCache(js); using var hub = new Hub.ModelHub(js);
            if (await cache.IsAvailableAsync())
                try
                {
                    await cache.PutAsync(key, new MemoryStream(await http.GetByteArrayAsync(address)));
                    await Check("CreateFromHuggingFaceAsync", () => InferenceSession.CreateFromHuggingFaceAsync(accelerator, hub, repo, file));
                    if (await Hub.OpfsEntryStream.CloseReadersAsync(id => id.EndsWith(key))) throw new Exception("the session is gone, and its file is still open");
                }
                finally { await cache.RemoveAsync(key); }
        }
        Console.WriteLine($"[Gemma 4 E] {string.Join(", ", ways)}: largest error of a logit {worst:E1}");
    });

    /// <summary>
    /// The decode step of a Gemma 4 E model, recorded once and replayed for every later token (WebGPU): the rows of each block's own embedding depend on the token, which the host knows before the step, and the last blocks read the
    /// keys and values that an earlier block of the same step has just written. Recorded before the sliding window is full and behind it, against the float64 reference.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Gemma4E_RecordedStep_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda)) throw new UnsupportedTestException("steps are recorded on WebGPU and CUDA");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"); var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma4e-tiny.expected.json")).RootElement;
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
        var want = expected.GetProperty("logits").EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray(); int vocab = want[0].Length, T = tokens.Length; double worst = 0; int replayed = 0;
        void Compare(string what, int at, float[] got)
        {
            for (int i = 0; i < vocab; i++)
            {
                double off = Math.Abs((double)got[i] - want[at][i]); worst = Math.Max(worst, off);
                if (!(off < 3e-4)) throw new Exception($"{what}, position {at}, token {i}: {got[i]:G7}, expected {want[at][i]:G7}");
            }
        }
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes); using var kv = Qwen4KvCache(accelerator, bytes, 64);
        foreach (int start in new[] { 2, T / 2 })
        {
            session.EnableGGUFDecode(kv); IRecordedStep? plan = null; using var argmax = new Kernels.GpuArgMax(accelerator);
            try
            {
                await Qwen4DecodeStep(accelerator, session, tokens[..start].Select(t => (float)t).ToArray(), vocab);
                plan = await RecordStep(session, tokens[start], argmax) ?? throw new Exception($"the step was not recorded: {CudaDecodeCapture.LastRefusal}");
                var first = plan.StepOutputs.TryGetValue("logits", out var l) ? l : plan.StepOutputs.Values.First();
                Compare($"recorded at {start}", start, await first.Data.SubView(first.ElementCount - vocab, vocab).CopyToHostAsync());
                for (int p = start + 1; p < T; p++, replayed++) Compare($"recorded at {start}", p, await plan.PatchAndReadLogitsAsync(tokens[p], p));
            }
            finally { plan?.Dispose(); session.DisableGGUFDecode(); }
        }
        Console.WriteLine($"[Gemma 4 E] a recorded step replayed {replayed} times, largest error of a logit {worst:E1}");
    });
}
