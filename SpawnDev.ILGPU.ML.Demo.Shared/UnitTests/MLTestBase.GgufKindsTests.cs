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
    private static byte[] KindModel(JsonElement model, Func<List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>, List<(string, long[], GGMLType, byte[])>>? written = null)
    {
        string kind = model.GetProperty("kind").GetString()!; int number = model.GetProperty("case").GetInt32(), place = 0; var tensors = new List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>();
        foreach (var t in model.GetProperty("tensors").EnumerateArray())
        {
            var ne = t[1].EnumerateArray().Select(d => d.GetInt64()).ToArray(); var values = KindModelWeights(number, place++, ne.Aggregate(1L, (a, b) => a * b), t[2].GetDouble(), t[3].GetDouble());
            tensors.Add((t[0].GetString()!, ne, GGMLType.F32, System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray()));
        }
        var keys = new List<(string, object)> { ("general.architecture", kind), ("general.name", model.GetProperty("name").GetString()!) };
        foreach (var k in model.GetProperty("meta").EnumerateObject())
            keys.Add((k.Name, k.Value.ValueKind switch { JsonValueKind.String => k.Value.GetString()!, JsonValueKind.True => true, JsonValueKind.False => false, JsonValueKind.Array => k.Value[0].ValueKind == JsonValueKind.Number ? Ints(k.Value) : k.Value.EnumerateArray().Select(x => x.GetBoolean()).ToArray(), _ => k.Value.GetRawText().AsSpan().IndexOfAny('.', 'e', 'E') >= 0 ? k.Value.GetSingle() : k.Value.GetUInt32() }));
        return SerializeGGUF(written?.Invoke(tensors) ?? tensors, keys.ToArray());
    }

    /// <summary>The largest difference between llama.cpp's log-probabilities and the ones of these logits.</summary>
    private static double KindDistance(float[] logits, JsonElement expected)
    {
        double most = logits.Max(), sum = Math.Log(logits.Sum(x => Math.Exp(x - most))) + most, worst = 0; int i = 0;
        foreach (var e in expected.EnumerateArray()) { double d = Math.Abs(logits[i++] - sum - e.GetDouble()); worst = Math.Max(worst, double.IsNaN(d) ? double.PositiveInfinity : d); }
        return i == logits.Length ? worst : throw new Exception($"{logits.Length} logits for {i} values");
    }

    /// <summary>One model of the fixture: a short and a long prompt with the tokens that follow, read with kept keys and values, then once more all at once without them, then by the batch decoder where it takes the kind. Null when everything is llama.cpp's.</summary>
    private static async Task<string?> KindDiffers(Accelerator accelerator, JsonElement model, double tolerance, List<double> seen)
    {
        byte[] file = KindModel(model); var header = GGUFParser.Parse(file); var found = new List<string>(); int vocab = (int)header.VocabSize;
        var support = GgufSupport.Of(header); if (support.Missing.FirstOrDefault(m => !m.Contains("vocabulary") && !m.Contains("chat")) is { } missing) return missing;
        using var session = InferenceSession.CreateFromGGUF(accelerator, file); var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(header); using var ids = accelerator.Allocate1D<float>(64);
        async Task<float[]> Last(IReadOnlyDictionary<string, Tensor> o) { var l = o["logits"]; return await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); }
        Dictionary<string, Tensor> Input(int[] tokens) { var view = ids.View.SubView(0, tokens.Length); view.CopyFromCPU(tokens.Select(t => (float)t).ToArray()); return new() { ["input_ids"] = new Tensor(view, new[] { 1, tokens.Length }, "input_ids") }; }
        foreach (var run in model.GetProperty("runs").EnumerateArray())
        {
            var prompt = Ints(run.GetProperty("prompt")); var steps = run.GetProperty("steps").EnumerateArray().ToArray(); var next = steps.Select(s => s.GetProperty("token").GetInt32()).ToArray(); var off = new List<double>();
            using (var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: 256, precision: KVCachePrecision.F32))
            {
                session.EnableGGUFDecode(kv);
                try { for (int s = 0; s < steps.Length; s++) off.Add(KindDistance(await Last(await session.RunDecodeStepAsync(Input(s == 0 ? prompt : new[] { next[s - 1] }))), steps[s].GetProperty("logprobs"))); }
                finally { session.DisableGGUFDecode(); }
            }
            var whole = await session.RunAsync(Input(prompt.Concat(next.SkipLast(1)).ToArray())); off.Add(KindDistance(await Last(whole), steps[^1].GetProperty("logprobs"))); session.ReturnOutputs(whole);
            if (support.Engine == GgufEngine.BatchDecoder && accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)
            {
                using var decoder = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), maxSeq: 64, maxBatch: 1); await decoder.PrefillAsync(prompt);
                for (int s = 0; s < steps.Length; s++) { if (s > 0) await decoder.StepAsync(new[] { next[s - 1] }); off.Add(KindDistance((await decoder.ReadLogitsAsync())[..vocab], steps[s].GetProperty("logprobs"))); }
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
                if (accelerator.AcceleratorType == AcceleratorType.WebGL && model.GetProperty("tensors").EnumerateArray().Any(t => t[0].GetString()!.Contains(".ssm_alpha"))) { Console.WriteLine($"[Kinds] {name}: not on WebGL, a delta net needs several stores a thread"); continue; }
                var truncate = GGUFGraphBuilder.YarnTruncate; if (GGUFGraphBuilder.IsGptOss(model.GetProperty("kind").GetString()!)) GGUFGraphBuilder.YarnTruncate = true;        // llama.cpp rounds the range of its YaRN, OpenAI's own code does not, and nor do we
                try { differs = await KindDiffers(accelerator, model, tolerance(name), seen); } catch (Exception e) when (e is not UnsupportedTestException) { differs = $"{e.GetType().Name}: {e.Message}"; }
                finally { GGUFGraphBuilder.YarnTruncate = truncate; }
                if (differs != null) { wrong.Add($"{name}: {(differs.Length > 150 ? differs[..150] : differs)}"); Console.WriteLine($"[Kinds] WRONG {name}: {differs}"); } else Console.WriteLine($"[Kinds] same {name} ({seen.Max():G2})");
            }
            if (models.Length < 5) throw new Exception($"only {models.Length} models"); report = $"{models.Length} models";
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {models.Length}: {string.Join("; ", wrong)}");
        });
        return report;
    }

    /// <summary>
    /// Small models of all kinds with random weights give the log-probabilities of llama.cpp, for prompts shorter and longer than their attention windows and for each token after them: every rule of a kind (its norms, scales, windows, rotary
    /// settings, experts) changes these numbers.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_1() => await KindsMatch(0, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_2() => await KindsMatch(1, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_3() => await KindsMatch(2, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_4() => await KindsMatch(3, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_5() => await KindsMatch(4, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_6() => await KindsMatch(5, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_7() => await KindsMatch(6, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_8() => await KindsMatch(7, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_9() => await KindsMatch(8, 10);
    [TestMethod(Timeout = 300000)]
    public async Task GgufKinds_MatchLlamaCpp_10() => await KindsMatch(9, 10);
}
