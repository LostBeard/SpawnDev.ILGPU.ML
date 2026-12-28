using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // What a header says, a line for each key and tensor
    private static string[] HeaderLines(GGUFModel model)
    {
        static string Of(object value) => value switch { object[] list => "[" + string.Join(",", list.Select(Of)) + "]", string s => '"' + s + '"', bool b => b ? "true" : "false", _ => Convert.ToDouble(value, CultureInfo.InvariantCulture).ToString("R", CultureInfo.InvariantCulture) };
        return model.Metadata.Select(k => $"{k.Key} = {Of(k.Value)}").Concat(model.Tensors.Select(t => $"{t.Name} ({string.Join(",", t.Dimensions)}) {t.Type} at {t.DataOffset}")).OrderBy(l => l, StringComparer.Ordinal).ToArray();
    }

    /// <summary>
    /// Ollama's own converter used other names than llama.cpp's and left things out. Small models written both ways have to read the same, down to the last key and tensor, and so does what <see cref="GgufSupport"/> says about them; a file with
    /// llama.cpp's names stays as it is.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task GgufOllama_OldNames_ReadLikeLlamaCpps() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var wrong = new List<string>(); int seen = 0;
        async Task<Dictionary<string, JsonElement>> Cases(string file) => JsonDocument.Parse(await http.GetStringAsync("test-models/" + file)).RootElement.GetProperty("cases").EnumerateArray().ToDictionary(c => c.GetProperty("name").GetString()!);
        var kinds = await Cases("gguf-kinds.json"); var embeddings = await Cases("gguf-embeddings.json");

        // The model with other names: its kind, its keys (null: left out) and its tensors
        static JsonElement Old(JsonElement model, string kind, Func<string, string?> key, Func<string, string>? tensor = null)
        {
            var node = JsonNode.Parse(model.GetRawText())!.AsObject(); string was = (string)node["kind"]!; node["kind"] = kind; var meta = new JsonObject();
            foreach (var (name, value) in node["meta"]!.AsObject()) if (key(name) is { } now) meta[now.StartsWith(was + ".") ? kind + now[was.Length..] : now] = value?.DeepClone();
            node["meta"] = meta; foreach (var t in node["tensors"]!.AsArray()) t![0] = tensor?.Invoke((string)t[0]!) ?? (string)t[0]!;
            return JsonDocument.Parse(node.ToJsonString()).RootElement.Clone();
        }
        // more: what both files say beside the fixture; only: what the old one says and nobody reads
        void Same(string name, JsonElement model, JsonElement old, (string, object)[]? more = null, (string, object)[]? oldMore = null)
        {
            var want = GGUFParser.Parse(KindModel(model, null, more ?? Array.Empty<(string, object)>())); var got = GGUFParser.Parse(KindModel(old, null, oldMore ?? more ?? Array.Empty<(string, object)>())); seen++;
            var a = HeaderLines(want); var b = HeaderLines(got); var missing = a.Except(b).ToArray(); var extra = b.Except(a).ToArray();
            if (missing.Length + extra.Length > 0) { wrong.Add($"{name}: without {string.Join(" | ", missing.Take(4))}; but with {string.Join(" | ", extra.Take(4))}"); return; }
            var s = GgufSupport.Of(want); var t = GgufSupport.Of(got); if ((s.Kind, s.Standing, s.Engine) != (t.Kind, t.Standing, t.Engine) || !s.Missing.SequenceEqual(t.Missing)) wrong.Add($"{name}: {t} instead of {s}");
        }

        string M(string k) => "mistral3." + k; var ministral = kinds["mistral3, yarn and a temperature"];
        Same("mistral3", ministral, Old(ministral, "mistral3", k => k == M("rope.scaling.yarn_log_multiplier") ? M("rope.scaling.mscale_all_dim") : k == M("attention.temperature_scale") ? M("rope.scaling_beta") : k),
            new (string, object)[] { (M("rope.scaling.yarn_beta_fast"), 32f), (M("rope.scaling.yarn_beta_slow"), 1f), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "tekken") },
            new (string, object)[] { (M("rope.scaling.beta_fast"), 32f), (M("rope.scaling.beta_slow"), 1f), (M("rope.scaling.mscale"), .5f), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "default") });
        Same("mistral3, one multiplier", ministral, Old(ministral, "mistral3", k => k == M("rope.scaling.yarn_log_multiplier") ? M("rope.scaling.mscale") : k == M("attention.temperature_scale") ? M("rope.scaling_beta") : k));
        var gemma = kinds["gemma3, linear rope scaling"]; string G(string k) => "gemma3." + k;
        Same("gemma3", gemma, Old(gemma, "gemma3", k => k == G("rope.freq_base") ? G("rope.global.freq_base") : k == G("attention.layer_norm_rms_epsilon") || k.StartsWith(G("rope.scaling.")) ? null : k),
            new (string, object)[] { (G("context_length"), 131072), (G("attention.layer_norm_rms_epsilon"), 1e-6f), (G("rope.freq_base_swa"), 5000f) }, new (string, object)[] { (G("context_length"), 131072), (G("rope.local.freq_base"), 5000f) });
        Same("gemma3, a small one", kinds["gemma3"], Old(kinds["gemma3"], "gemma3", k => k == G("rope.freq_base") || k == G("attention.layer_norm_rms_epsilon") ? null : k), new (string, object)[] { (G("attention.layer_norm_rms_epsilon"), 1e-6f) }, Array.Empty<(string, object)>());
        Same("olmo3", kinds["olmo2"], Old(kinds["olmo2"], "olmo3", k => k));
        var nemotron = kinds["nemotron_h_moe, narrow experts, other numbers in each block"];
        Same("nemotron_h_moe", nemotron, Old(nemotron, "nemotron_h_moe", k => k.EndsWith("moe_latent_size") ? null : k, t => t.Replace("ffn_latent_down", "ffn_latent_in").Replace("ffn_latent_up", "ffn_latent_out")));
        var next = kinds["qwen3next"]; Same("qwen3next", next, Old(next, "qwen3next", k => k), null, new (string, object)[] { ("qwen3next.attention.head_count_kv", new[] { 0, 0, 0, 2 }) });
        var experts = kinds["gemma4, experts"]; Same("gemma4", experts, Old(experts, "gemma4", k => k), new (string, object)[] { ("tokenizer.ggml.model", "gemma4") }, new (string, object)[] { ("tokenizer.ggml.model", "llama") });
        var vectors = embeddings["gemma-embedding"];
        Same("embeddinggemma", vectors, Old(vectors, "gemma3", k => k.Contains(".dense_") || k.EndsWith("freq_base_swa") ? null : k, t => t.Replace("dense_2", "dense.0").Replace("dense_3", "dense.1") is var n && n == "output_norm.weight" ? "norm.weight" : n),
            null, new (string, object)[] { ("gemma3.attention.causal", false), ("gemma3.attention.sliding_window_pattern", new[] { true, false }) });

        // the table of replacements as letters of base 64, and what is none
        var bert = embeddings["bert, first row"]; byte[] table = Enumerable.Range(0, 50).Select(i => (byte)(i * 37)).ToArray(); string[] Letters(string text) => text.Select(c => c.ToString()).ToArray(); const string Map = "tokenizer.ggml.precompiled_charsmap";
        Same("bert", bert, bert, new (string, object)[] { (Map, table.Select(b => (int)b).ToArray()) }, new (string, object)[] { (Map, Letters(Convert.ToBase64String(table))) });
        await Refuses<InvalidDataException>("a table that is no base 64", () => { GGUFParser.Parse(KindModel(bert, null, (Map, Letters("so*")))); return Task.CompletedTask; }, "base 64");

        // the word split a vocabulary has where the file names none, and only there
        void Split(string what, string kind, string? given, string? want, params (int, string)[] tokens)
        {
            var words = Enumerable.Range(0, tokens.Length == 0 ? 4 : tokens.Max(t => t.Item1) + 1).Select(i => $"w{i}").ToArray(); foreach (var (id, text) in tokens) words[id] = text;
            var keys = new List<(string, object)> { ("general.architecture", kind), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.tokens", words) }; if (given != null) keys.Add(("tokenizer.ggml.pre", given));
            string? got = GGUFParser.Parse(SerializeGGUF(new(), keys.ToArray())).GetMetadataString("tokenizer.ggml.pre"); seen++; if (got != want) wrong.Add($"{what}: words split like {got ?? "nothing"} instead of {want ?? "nothing"}");
        }
        (int, string)[] third = { (128006, "<|start_header_id|>"), (128009, "<|eot_id|>") };
        Split("Llama 3", "llama", "default", "llama-bpe", third); Split("Llama 3 without a word", "llama", null, "llama-bpe", third); Split("Llama 3, named", "llama", "smaug-bpe", "smaug-bpe", third); Split("another llama", "llama", "default", "default");
        Split("another llama of that size", "llama", null, null, (128009, "w")); Split("gpt-oss", "gptoss", null, "gpt-4o"); Split("LFM2", "lfm2", "default", "lfm2"); Split("LFM2, named", "lfm2", "lfm2", "lfm2"); Split("Ministral of llama.cpp", "mistral3", "default", "default");

        // numbers and lists that make no sense are read as they are or refused, never more than that
        foreach (object heads in new object[] { new[] { "a", "b" }, new[] { float.NaN }, new[] { -3, 0 }, new[] { float.MaxValue } })
        {
            var kv = GGUFParser.Parse(KindModel(next, null, ("qwen3next.attention.head_count_kv", heads))).Metadata["qwen3next.attention.head_count_kv"]; seen++; if (kv is not (2 or int.MaxValue)) wrong.Add($"heads: {kv}");
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong)); if (seen != 23) throw new Exception($"{seen} comparisons");
    });
}
