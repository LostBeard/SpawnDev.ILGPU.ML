using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // test-models/gguf-kinds.json (tools/gguf-kinds/make_kind_models.py): a small model of every kind with random weights, and the log-probabilities llama.cpp computed with it. The weights are not in the file, both sides make them.
    private static float[] KindModelWeights(int number, int tensor, long count, double center, double spread)
    {
        var values = new float[count]; ulong first = ((ulong)number << 52) + ((ulong)tensor << 32);
        for (long i = 0; i < count; i++)
        {
            ulong z = unchecked((first + (ulong)i + 1) * 0x9E3779B97F4A7C15UL); z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL); z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL); z ^= z >> 31;
            values[i] = (float)(center + spread * ((z >> 40) / (double)(1 << 24) - .5));
        }
        return values;
    }

    /// <summary>The bytes of a model of the fixture, in the file format. <paramref name="written"/> writes its tensors in another way.</summary>
    private static byte[] KindModel(JsonElement model, Func<List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>, List<(string, long[], GGMLType, byte[])>>? written = null, params (string, object)[] more)
    {
        string kind = model.GetProperty("kind").GetString()!; int number = model.GetProperty("case").GetInt32(), place = 0; var tensors = new List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>();
        foreach (var t in model.GetProperty("tensors").EnumerateArray())
        {
            var ne = t[1].EnumerateArray().Select(d => d.GetInt64()).ToArray(); var values = KindModelWeights(number, place++, ne.Aggregate(1L, (a, b) => a * b), t[2].GetDouble(), t[3].GetDouble());
            tensors.Add((t[0].GetString()!, ne, GGMLType.F32, System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray()));
        }
        var keys = new List<(string, object)> { ("general.architecture", kind), ("general.name", model.GetProperty("name").GetString()!) };
        foreach (var k in model.GetProperty("meta").EnumerateObject())
            keys.Add((k.Name, k.Value.ValueKind switch { JsonValueKind.String => k.Value.GetString()!, JsonValueKind.True => true, JsonValueKind.False => false, JsonValueKind.Array => k.Value[0].ValueKind == JsonValueKind.Number ? (k.Value.EnumerateArray().Any(v => !v.TryGetInt32(out _)) ? (object)k.Value.EnumerateArray().Select(v => v.GetSingle()).ToArray() : Ints(k.Value)) : k.Value[0].ValueKind == JsonValueKind.String ? k.Value.EnumerateArray().Select(x => x.GetString()!).ToArray() : k.Value.EnumerateArray().Select(x => x.GetBoolean()).ToArray(), _ => k.Value.GetRawText().AsSpan().IndexOfAny('.', 'e', 'E') >= 0 ? k.Value.GetSingle() : k.Value.GetUInt32() }));
        keys.RemoveAll(k => more.Any(m => m.Item1 == k.Item1)); return SerializeGGUF(written?.Invoke(tensors) ?? tensors, keys.Concat(more).ToArray());
    }

    /// <summary>The fp32 matrices as fp16, which the batch decoder reads.</summary>
    private static List<(string, long[], GGMLType, byte[])> InF16(List<(string Name, long[] Ne, GGMLType Type, byte[] Data)> tensors) => tensors.Select(t => t.Type != GGMLType.F32 || t.Ne.Length < 2 ? t
        : (t.Name, t.Ne, GGMLType.F16, System.Runtime.InteropServices.MemoryMarshal.AsBytes(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(t.Data).ToArray().Select(v => (System.Half)v).ToArray().AsSpan()).ToArray())).ToList();

    /// <summary>The largest difference between llama.cpp's log-probabilities and the ones of these logits.</summary>
    private static double KindDistance(float[] logits, JsonElement expected)
    {
        double most = logits.Max(), sum = Math.Log(logits.Sum(x => Math.Exp(x - most))) + most, worst = 0; int i = 0;
        foreach (var e in expected.EnumerateArray()) { double d = Math.Abs(logits[i++] - sum - e.GetDouble()); worst = Math.Max(worst, double.IsNaN(d) ? double.PositiveInfinity : d); }
        return i == logits.Length ? worst : throw new Exception($"{logits.Length} logits for {i} values");
    }

    /// <summary>One model of the fixture: a short and a long prompt with the tokens that follow, read with kept keys and values, then once more all at once without them, then by the batch decoder where it takes the kind. Null when everything is llama.cpp's.</summary>
    private static async Task<string?> KindDiffers(Accelerator accelerator, JsonElement model, double tolerance, List<double> seen, bool lastOnly = false)
    {
        byte[] file = KindModel(model); var header = GGUFParser.Parse(file); var found = new List<string>(); int vocab = (int)header.VocabSize;
        var support = GgufSupport.Of(header); if (support.Missing.FirstOrDefault(m => !m.Contains("vocabulary") && !m.Contains("chat")) is { } missing) return missing;
        // a kind whose last blocks share their K/V once more with the last position's logits only: those blocks then run for that position alone (GGUFGraphBuilder.EnableLastRowBlocks)
        if (!lastOnly && GGUFGraphBuilder.FirstSharedLayer(header) != int.MaxValue && await KindDiffers(accelerator, model, tolerance, seen, true) is { } differs) return "last position only: " + differs;
        using var session = InferenceSession.CreateFromGGUF(accelerator, file, null, false, null, lastPositionLogits: lastOnly ? true : null); using var ids = accelerator.Allocate1D<float>(64);
        async Task<float[]> Last(IReadOnlyDictionary<string, Tensor> o) { var l = o["logits"]; return await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); }
        Dictionary<string, Tensor> Input(int[] tokens) { var view = ids.View.SubView(0, tokens.Length); view.CopyFromCPU(tokens.Select(t => (float)t).ToArray()); return new() { ["input_ids"] = new Tensor(view, new[] { 1, tokens.Length }, "input_ids") }; }
        foreach (var run in model.GetProperty("runs").EnumerateArray())
        {
            var prompt = Ints(run.GetProperty("prompt")); var steps = run.GetProperty("steps").EnumerateArray().ToArray(); var next = steps.Select(s => s.GetProperty("token").GetInt32()).ToArray(); var off = new List<double>(); int cut = model.TryGetProperty("cut", out var c) ? prompt.Length - c.GetInt32() : 0;       // where llama.cpp cut the prompt, for a model whose values depend on it
            using (var kv = GGUFDecodeKVCache.ForModel(accelerator, header, 256, KVCachePrecision.F32))
            {
                session.EnableGGUFDecode(kv);
                try { if (cut > 0) await session.RunDecodeStepAsync(Input(prompt[..cut])); for (int s = 0; s < steps.Length; s++) off.Add(KindDistance(await Last(await session.RunDecodeStepAsync(Input(s == 0 ? prompt[cut..] : new[] { next[s - 1] }))), steps[s].GetProperty("logprobs"))); }
                finally { session.DisableGGUFDecode(); }
            }
            if (cut == 0) { var whole = await session.RunAsync(Input(prompt.Concat(next.SkipLast(1)).ToArray())); off.Add(KindDistance(await Last(whole), steps[^1].GetProperty("logprobs"))); session.ReturnOutputs(whole); }
            byte[]? halves = GgufBatchDecoder.Kinds.Contains(GGUFParser.Parse(file).Architecture) ? KindModel(model, InF16) : null;
            if (halves != null && GgufBatchDecoder.Supports(GGUFParser.Parse(halves), out _) && accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)
            {
                using var decoder = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(halves), maxSeq: 64, maxBatch: 1); await decoder.PrefillAsync(prompt); var far = new List<double>();
                for (int s = 0; s < steps.Length; s++) { if (s > 0) await decoder.StepAsync(new[] { next[s - 1] }); far.Add(KindDistance((await decoder.ReadLogitsAsync())[..vocab], steps[s].GetProperty("logprobs"))); }
                if (far.Max() > 0.05) found.Add($"the batch decoder, {prompt.Length} tokens: {string.Join(" ", far.Select(d => d.ToString("G2", System.Globalization.CultureInfo.InvariantCulture)))}");      // the weights in fp16 alone move the other engine by up to 0.03
                Console.WriteLine($"[Kinds] the batch decoder too, {prompt.Length} tokens: {far.Max():G2}");
            }
            seen.AddRange(off); if (off.Max() > tolerance) found.Add($"{prompt.Length} tokens: {string.Join(" ", off.Select(d => d.ToString("G2", System.Globalization.CultureInfo.InvariantCulture)))}");
        }
        return found.Count == 0 ? null : string.Join(", ", found);
    }

    private async Task<string> KindsMatch(int part, int parts) => await RunKinds(part, parts, name => 1e-3);     // the Gemma kinds: of a llama.cpp without its table in half precision for GELU

    private async Task<string> RunKinds(int part, int parts, Func<string, double> tolerance)
    {
        string report = "";
        await RunTest(async accelerator =>
        {
            var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var models = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().Where((_, i) => i % parts == part).ToArray();
            var wrong = new List<string>();
            foreach (var model in models)
            {
                string name = model.GetProperty("name").GetString()!; string? differs; var seen = new List<double>();
                if (accelerator.AcceleratorType == AcceleratorType.WebGL && model.GetProperty("tensors").EnumerateArray().Any(t => new[] { ".ssm_alpha", ".ssm_ba.", ".ssm_f_a." }.Any(t[0].GetString()!.Contains))) { Console.WriteLine($"[Kinds] {name}: not on WebGL, a delta net needs several stores a thread"); continue; }
                var truncate = GGUFGraphBuilder.YarnTruncate; if (GGUFGraphBuilder.IsGptOss(model.GetProperty("kind").GetString()!)) GGUFGraphBuilder.YarnTruncate = true;        // llama.cpp rounds the range of its YaRN, OpenAI's own code does not, and nor do we
                try { differs = await KindDiffers(accelerator, model, tolerance(name), seen); } catch (Exception e) when (e is not UnsupportedTestException) { differs = $"{e.GetType().Name}: {e.Message}"; }
                finally { GGUFGraphBuilder.YarnTruncate = truncate; }
                if (differs != null) { wrong.Add($"{name}: {(differs.Length > 150 ? differs[..150] : differs)}"); Console.WriteLine($"[Kinds] WRONG {name}: {differs}"); } else Console.WriteLine($"[Kinds] same {name} ({seen.Max():G2})");
            }
            report = $"{models.Length} models"; if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {models.Length}: {string.Join("; ", wrong)}");
            if (models.Length < 3) throw new Exception($"only {models.Length} models");
        });
        return report;
    }

    /// <summary>A file whose numbers do not fit each other or its tensors is refused with a word on what is wrong, before anything is computed: groups of experts, delta nets by channel and latent attention.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task GgufKinds_NumbersThatDoNotFit_AreRefused() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); int seen = 0;
        var cases = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().ToDictionary(m => m.GetProperty("name").GetString()!);
        Task Build(string name, params (string, object)[] more) { byte[] file = KindModel(cases[name], null, more); ModelNeeds.GraphOf(GGUFParser.Parse(file), file.Length); return Task.CompletedTask; }
        foreach (string whole in new[] { "bailingmoe3", "kimi-linear", "hy_v3", "hy_v3, softmax, groups", "gemma3n" }) await Build(whole);
        async Task No<T>(string name, string says, string key, object value) where T : Exception { await Refuses<T>($"{name} with {key} = {value}", () => Build(name, ($"{cases[name].GetProperty("kind").GetString()}.{key}", value)), says); seen++; }
        foreach (int groups in new[] { 5, 24, 7000 }) await No<InvalidDataException>("bailingmoe3", "groups", "expert_group_count", groups);       // 12 experts, 3 of them chosen
        foreach (int best in new[] { 0, 5, -1 }) await No<InvalidDataException>("bailingmoe3", "groups", "expert_group_used_count", best);
        await No<InvalidDataException>("hy_v3", "groups", "expert_group_count", 2);        // the best 0 groups
        foreach (int channels in new[] { 0, -16, 1 << 20, 15 }) await No<InvalidDataException>("kimi-linear", channels == 15 ? "is [" : "kda.head_dim", "kda.head_dim", channels);
        foreach (int taps in new[] { 0, 65, 5 }) await No<InvalidDataException>("kimi-linear", taps == 5 ? "ssm_conv1d_q.weight" : "ssm.conv_kernel", "ssm.conv_kernel", taps);
        foreach (float least in new[] { 0f, 5f, float.NaN, float.NegativeInfinity }) await No<NotSupportedException>("bailingmoe3", "kda.gate_lower_bound", "kda.gate_lower_bound", least);
        await No<NotSupportedException>("bailingmoe3", "kda.safe_gate", "kda.safe_gate", false);
        foreach (int streams in new[] { 0, 1, 65, 5 }) await No<InvalidDataException>("gemma3n", streams == 5 ? "is [" : "altup.num_inputs", "altup.num_inputs", (uint)streams);
        await No<NotSupportedException>("gemma3n", "altup.active_idx", "altup.active_idx", 1u);
        foreach (int wide in new[] { 0, -256 }) await No<InvalidDataException>("gemma3n", "embedding_length_per_layer_input", "embedding_length_per_layer_input", wide);
        await No<InvalidDataException>("gemma3n", "no number for block 21", "activation_sparsity_scale", Enumerable.Repeat(1f, 21).ToArray());
        await No<InvalidDataException>("gemma3n", "for block 0", "activation_sparsity_scale", Enumerable.Repeat(float.NaN, 22).ToArray());
        if (seen != 28) throw new Exception($"{seen} files were tried");
        // Gemma 3n: the file says which blocks cut their gate, the first ten do where it does not
        int Cut(params (string, object)[] more) { byte[] file = KindModel(cases["gemma3n"], null, more); return ModelNeeds.GraphOf(GGUFParser.Parse(file), file.Length).Nodes.Count(n => n.OpType == "Relu"); }
        int Of(int blocks) => Cut(("gemma3n.activation_sparsity_scale", Enumerable.Range(0, 22).Select(l => l < blocks ? 1.6f : float.NegativeInfinity).ToArray()));
        if (Cut() != 10 || Of(0) != 0 || Of(3) != 3 || Of(22) != 22) throw new Exception($"gates cut: {Cut()} without the key, {Of(0)} of 0, {Of(3)} of 3, {Of(22)} of 22");
    });

    /// <summary>
    /// Mistral 3's queries grow in whole steps once a text is long (here from token 16 on): a text written token by token across two of those steps gives the logits of the same text read in one piece. The batch decoder records its steps and has to record
    /// them anew where the first one begins. Before that there is no launch for it.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufBatchDecoder_QueriesGrow_WhileWriting() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("the batch decoder runs on CUDA, OpenCL and WebGPU");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var model = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().Single(m => m.GetProperty("name").GetString() == "mistral3, yarn and a temperature");
        byte[] file = KindModel(model, InF16); int vocab = (int)GGUFParser.Parse(file).VocabSize; var text = Enumerable.Range(0, 40).Select(i => (i * 29 + 7) % vocab).ToArray(); double worst = 0;
        using var steps = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), maxSeq: 64, maxBatch: 1); using var whole = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), maxSeq: 64, maxBatch: 1);
        await steps.PrefillAsync(text[..9]);
        for (int n = 10; n <= text.Length; n++)
        {
            await steps.StepAsync(new[] { text[n - 1] }); await whole.PrefillAsync(text[..n]); var x = (await steps.ReadLogitsAsync())[..vocab]; var y = (await whole.ReadLogitsAsync())[..vocab];
            double off = x.Zip(y, (p, q) => (double)MathF.Abs(p - q)).Max(); worst = Math.Max(worst, off); if (!(off <= 0.02)) throw new Exception($"{accelerator.AcceleratorType}: {n} tokens, written one by one and read at once: {off:G3} apart");
            if (n <= 15 && steps.StretchLaunches + whole.StretchLaunches != 0) throw new Exception($"{n} tokens: queries stretched before token 16");
        }
        if (steps.StretchLaunches == 0 || whole.StretchLaunches == 0) throw new Exception("no queries stretched"); var (replays, captures) = steps.CaptureStats; if (replays > 0 && captures < 2) throw new Exception($"{captures} recording for the steps on both sides of token 16");
        Console.WriteLine($"[Kinds] {accelerator.AcceleratorType}: 10 to 40 tokens, worst {worst:G2}, {captures} recordings, {replays} replays");
    });

    /// <summary>
    /// A step is queued before the token in front of it is read, but not behind the last token an answer may have: only where a stop token could still end it there, one more is drawn to see that. The answers are the same either way.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufBatchDecoder_NoStepBehindTheLastToken() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("the batch decoder runs on CUDA, OpenCL and WebGPU");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var model = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().Single(m => m.GetProperty("name").GetString() == "mistral3, yarn and a temperature");
        byte[] file = KindModel(model, InF16); int vocab = (int)GGUFParser.Parse(file).VocabSize; var prompt = Enumerable.Range(0, 9).Select(i => (i * 29 + 7) % vocab).ToArray();
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), maxSeq: 64, maxBatch: 2);
        foreach (int answers in new[] { 1, 2 })
        {
            var longest = (await dec.GenerateAsync(prompt, answers, 24, 0f, 1f, 1, Array.Empty<int>()))[0]; int never = Enumerable.Range(0, vocab).First(t => !longest.Contains(t));
            foreach (int most in new[] { 1, 2, 3, 12 })
                foreach (bool mayEnd in new[] { false, true })
                {
                    var got = await dec.GenerateAsync(prompt, answers, most, 0f, 1f, 1, mayEnd ? new[] { never } : Array.Empty<int>()); int steps = dec.Position - prompt.Length; string what = $"{accelerator.AcceleratorType}, {answers} answers of {most}{(mayEnd ? " that a token could end" : "")}";
                    if (got.Any(a => !a.SequenceEqual(longest.Take(most)))) throw new Exception($"{what}: {string.Join(' ', got[0])}, as the beginning of a longer one {string.Join(' ', longest.Take(most))}");
                    if (steps != (mayEnd ? most : most - 1)) throw new Exception($"{what}: {steps} steps");
                }
        }
    });

    /// <summary>
    /// Small models of all kinds with random weights give the log-probabilities of llama.cpp, for prompts shorter and longer than their attention windows and for each token after them: every rule of a kind (its norms, scales, windows, rotary
    /// settings, experts) changes these numbers.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_1() => await KindsMatch(0, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_2() => await KindsMatch(1, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_3() => await KindsMatch(2, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_4() => await KindsMatch(3, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_5() => await KindsMatch(4, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_6() => await KindsMatch(5, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_7() => await KindsMatch(6, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_8() => await KindsMatch(7, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_9() => await KindsMatch(8, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_10() => await KindsMatch(9, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_11() => await KindsMatch(10, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_12() => await KindsMatch(11, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_13() => await KindsMatch(12, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_14() => await KindsMatch(13, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_15() => await KindsMatch(14, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_16() => await KindsMatch(15, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_17() => await KindsMatch(16, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_18() => await KindsMatch(17, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_19() => await KindsMatch(18, 20);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_20() => await KindsMatch(19, 20);
}
