using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // test-models/gguf-embeddings.json (tools/gguf-kinds/make_embedding_models.py): a small model of every kind that makes vectors, and what a numpy model that agrees with llama.cpp computes with it.
    // The file has no vocabulary: BERT's kinds get [PAD] [UNK] [CLS] [SEP] and 92 characters that are words, the others <unk> <s> </s> and 93.
    private static byte[] EmbeddingModel(JsonElement model, params (string, object)[] more)
    {
        bool bert = model.GetProperty("kind").GetString()!.Contains("bert") && model.GetProperty("kind").GetString() != "eurobert"; string[] marks = bert ? new[] { "[PAD]", "[UNK]", "[CLS]", "[SEP]" } : new[] { "<unk>", "<s>", "</s>" };
        var tokens = marks.Concat(Enumerable.Range(0, 96 - marks.Length).Select(i => (bert ? "\u2581" : "") + (char)(0x4e00 + i))).ToArray(); var types = tokens.Select((_, i) => i >= marks.Length ? 1 : i == (bert ? 1 : 0) ? 2 : 3).ToArray();
        var keys = new List<(string, object)> { ("tokenizer.ggml.model", bert ? "bert" : "llama"), ("tokenizer.ggml.tokens", tokens), ("tokenizer.ggml.token_type", types), ("tokenizer.ggml.bos_token_id", bert ? 2u : 1u), ("tokenizer.ggml.unknown_token_id", bert ? 1u : 0u) };
        if (bert) keys.Add(("tokenizer.ggml.seperator_token_id", 3u)); else { keys.Add(("tokenizer.ggml.scores", tokens.Select((_, i) => (float)-i).ToArray())); keys.Add(("tokenizer.ggml.eos_token_id", 2u)); }
        return KindModel(model, null, keys.Concat(more).ToArray());
    }

    private async Task<JsonElement[]> EmbeddingCases()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); return JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-embeddings.json")).RootElement.GetProperty("cases").EnumerateArray().ToArray();
    }

    private static GgufPooling? EmbeddingPooling(JsonElement c) => c.GetProperty("pooling").ValueKind == JsonValueKind.Number ? (GgufPooling)c.GetProperty("pooling").GetInt32() : null;

    /// <summary>
    /// Every kind of model that makes vectors of texts gives the reference's values, at two lengths and for a pair of texts: BERT's blocks with their tables and marks of two texts, nomic-bert's turned and gated ones, jina-bert-v2's with scores that fall with the distance, those with experts, Gemma's with windows to both sides and
    /// the layers behind them, EuroBERT, Qwen3, a model that writes text, and rerankers with one and with more labels. The distance is a share of the vector's largest value; the tanh form of BERT's GELU would be off by 1.6e-4 at least.
    /// </summary>
    [TestMethod]
    public async Task GgufEmbeddings_MatchTheReference_1() => await EmbeddingsMatch(0, 4);
    [TestMethod]
    public async Task GgufEmbeddings_MatchTheReference_2() => await EmbeddingsMatch(1, 4);
    [TestMethod]
    public async Task GgufEmbeddings_MatchTheReference_3() => await EmbeddingsMatch(2, 4);
    [TestMethod]
    public async Task GgufEmbeddings_MatchTheReference_4() => await EmbeddingsMatch(3, 4);
    private async Task EmbeddingsMatch(int part, int parts) => await RunTest(async accelerator =>
    {
        var cases = await EmbeddingCases(); if (cases.Length != 16) throw new Exception($"{cases.Length} models"); var wrong = new List<string>(); var seen = new List<string>();
        for (int c = part; c < cases.Length; c += parts)
        {
            string name = cases[c].GetProperty("name").GetString()!; byte[] file = EmbeddingModel(cases[c]); var given = EmbeddingPooling(cases[c]); var support = GgufSupport.Of(GGUFParser.Parse(file)); bool ranks = name.Contains("rerank") || name.Contains("labels");
            var task = given != null ? GgufTask.Text : ranks ? GgufTask.Ranking : GgufTask.Embedding; if (!support.Runs || support.Task != task) { wrong.Add($"{name}: {support.Task}, {support.Text} {string.Join(", ", support.Missing)}"); continue; }
            using var embedder = await GgufEmbedder.CreateAsync(accelerator, new MemoryStream(file), pooling: given, normalize: false);
            var runs = cases[c].GetProperty("runs").EnumerateArray().ToArray(); var values = runs.Select(r => r.GetProperty("values").EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray(); if (embedder.Ranks != ranks || embedder.Width != values[0].Length) { wrong.Add($"{name}: {embedder.Pooling}, {embedder.Width} values"); continue; }
            var got = await embedder.ManyAsync(runs.Length, i => (Ints(runs[i].GetProperty("ids")), runs[i].TryGetProperty("parts", out var p) ? Ints(p) : null), default);
            var off = got.Select((g, i) => g.Select((x, k) => float.IsFinite(x) ? Math.Abs(x - values[i][k]) : double.PositiveInfinity).Max() / values[i].Max(Math.Abs)).ToArray(); string text = $"{name}: {string.Join(" ", off.Select(d => d.ToString("G2", System.Globalization.CultureInfo.InvariantCulture)))}";
            seen.Add(text); if (off.Max() > 5e-5) wrong.Add(text);
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong)); return string.Join("; ", seen);
    });

    /// <summary>
    /// Scores that fall with the distance between query and key, each head by a slope of its own (ALiBi), against float64: for texts that see everything and for causal ones behind kept keys and with a window, heads that share keys, numbers of heads that are no power of two.
    /// </summary>
    [TestMethod]
    public async Task FusedAttention_SlopesByDistance_MatchFloat64() => await RunTest(async accelerator =>
    {
        float[] eight = SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel.DistanceSlopes(8, 8f), twelve = SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel.DistanceSlopes(12, 8f), one = SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel.DistanceSlopes(1, 8f);
        Sf(eight.Select((s, i) => s == MathF.Pow(2, -(i + 1))).All(x => x) && twelve[..8].SequenceEqual(eight) && twelve[8..].Select((s, i) => MathF.Abs(s - MathF.Pow(2, -.5f - i)) < 1e-6f).All(x => x) && one[0] == 1f / 256, $"slopes: {string.Join(" ", twelve)}");
        using var kernel = new SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel(accelerator); double worst = 0; int seed = 90;
        foreach (var (heads, kvHeads, width, rows, keys, window, rowsFirst) in new[] { (6, 6, 16, 20, 20, -1, true), (4, 2, 8, 5, 30, 0, false), (12, 12, 32, 40, 40, -1, true), (4, 4, 16, 10, 50, 16, true), (8, 8, 16, 3, 70, -1, false) })
        {
            bool causal = window >= 0; int before = causal ? keys - rows : 0; float scale = 2f / MathF.Sqrt(width); var slopes = SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel.DistanceSlopes(heads, 8f);
            float[] q = RandomFloats(heads * rows * width, seed++, 1f), k = RandomFloats(kvHeads * keys * width, seed++, 1f), v = RandomFloats(kvHeads * keys * width, seed++, 1f); var want = new double[q.Length];
            int QAt(int h, int s) => (rowsFirst ? s * heads + h : h * rows + s) * width; int KAt(int h, int j) => (rowsFirst ? j * kvHeads + h : h * keys + j) * width;
            for (int h = 0; h < heads; h++)
                for (int s = 0; s < rows; s++)
                {
                    int at = before + s; var seen = Enumerable.Range(0, keys).Where(j => !causal || j <= at && (window == 0 || j > at - window)).ToArray();
                    var scores = seen.Select(j => { double x = 0; for (int d = 0; d < width; d++) x += (double)q[QAt(h, s) + d] * k[KAt(h * kvHeads / heads, j) + d]; return Math.Exp(x * scale - (double)slopes[h] * Math.Abs(at - j)); }).ToArray(); double sum = scores.Sum();
                    for (int i = 0; i < seen.Length; i++) for (int d = 0; d < width; d++) want[QAt(h, s) + d] += scores[i] / sum * v[KAt(h * kvHeads / heads, seen[i]) + d];
                }
            using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v); using var sb = accelerator.Allocate1D(slopes); using var ob = accelerator.Allocate1D(Enumerable.Repeat(77f, q.Length).ToArray());
            kernel.ForwardStrided<float>(qb.View, kb.View, vb.View, ob.View, heads, kvHeads, rows, keys, width, causal, window > 0 ? window : int.MaxValue, before, scale, keys * width, seqMajorOut: rowsFirst, seqMajorQ: rowsFirst, seqMajorKV: rowsFirst, slopes: sb.View);
            var got = await ob.View.CopyToHostAsync(); double off = got.Select((x, i) => float.IsFinite(x) ? Math.Abs(x - want[i]) : double.PositiveInfinity).Max(); worst = Math.Max(worst, off);
            if (off > 2e-5) throw new Exception($"{heads} heads, {rows} rows, {keys} keys, window {window}: {off:G3} off");
        }
        return $"at most {worst:G2} off";
    });

    private static async Task Refuses<T>(string what, Func<Task> act, string says = "") where T : Exception { string told = await ExpectThrows<T>(what, act); Sf(told.Contains(says), $"{what}: '{told}' does not name '{says}'"); }

    private static double Farthest(float[] got, float[] want) => got.Length == want.Length ? got.Zip(want, (a, b) => float.IsFinite(a) ? (double)Math.Abs(a - b) : double.PositiveInfinity).Max() / want.Max(Math.Abs) : throw new Exception($"{got.Length} values for {want.Length}");

    /// <summary>The way from a text: the model's marks around it, too long a text cut, vectors of length 1, several texts as each alone and at once from several callers, into a view on the device, and what a model is not made for refused with the way to go.</summary>
    [TestMethod]
    public async Task GgufEmbedder_FromATextToItsVector() => await RunTest(async accelerator =>
    {
        var cases = await EmbeddingCases(); byte[] file = EmbeddingModel(cases[0]); string[] texts = { "\u4e01\u4e05\u4e09", "\u4e10", string.Concat(Enumerable.Range(0, 90).Select(i => (char)(0x4e00 + i))), "", "\u4e01\u4e05\u4e0a" };
        using var plain = await GgufEmbedder.CreateAsync(accelerator, new MemoryStream(file), normalize: false); using var embedder = await GgufEmbedder.CreateAsync(accelerator, new MemoryStream(file), maxTokens: 20);
        Sf(plain.MaxTokens == 64 && embedder.MaxTokens == 20, $"the longest texts: {plain.MaxTokens}, {embedder.MaxTokens}"); Sf(embedder.Tokenizer.Encode(texts[0]).SequenceEqual(new[] { 2, 5, 9, 13, 3 }), "the marks around a text");
        var ids = texts.Select(t => embedder.Tokenizer.Encode(t, 20)).ToArray(); Sf(ids[2].Length == 20 && ids[2][^1] == 3 && ids[2][^2] == 4 + 17 && ids[3].SequenceEqual(new[] { 2, 3 }), "a text cut, and an empty one");
        var raw = await plain.ManyAsync(texts.Length, i => (ids[i], null), default); var want = raw.Select(v => { double n = Math.Sqrt(v.Sum(x => (double)x * x)); return v.Select(x => (float)(x / n)).ToArray(); }).ToArray();
        var all = await embedder.EmbedAsync(texts); double off = 0; void Same(float[] got, int i, string what) { double d = Farthest(got, want[i]); off = Math.Max(off, d); Sf(d < 5e-6, $"{what}: text {i} is off by {d:G3}"); }
        for (int i = 0; i < texts.Length; i++) { Same(all[i], i, "several texts"); Same(await embedder.EmbedAsync(texts[i]), i, "a text alone"); }
        var together = await Task.WhenAll(Enumerable.Range(0, texts.Length).Select(i => embedder.EmbedAsync(texts[i]))); for (int i = 0; i < texts.Length; i++) Same(together[i], i, "callers at once");
        using (var there = accelerator.Allocate1D<float>(64 + embedder.Width + 8))
        {
            there.View.CopyFromCPU(Enumerable.Repeat(-7f, 64 + embedder.Width + 8).ToArray()); await embedder.EmbedAsync(texts[1], there.View.SubView(64, embedder.Width + 8)); var read = await there.View.CopyToHostAsync(); Same(read[64..(64 + embedder.Width)], 1, "on the device");
            Sf(read[..64].Concat(read[^8..]).All(v => v == -7f), "values beside the vector"); await Refuses<ArgumentException>("too small a view", () => embedder.EmbedAsync(texts[1], there.View.SubView(0, embedder.Width - 1)));
        }
        Sf((await embedder.EmbedAsync(Array.Empty<string>())).Length == 0, "no texts"); await Refuses<InvalidOperationException>("scores of a model for vectors", () => embedder.ScoreAsync("\u4e01", "\u4e05")); await Refuses<InvalidOperationException>("its judgement", () => embedder.JudgeAsync("\u4e01", new[] { "\u4e05" }));

        // a pair of texts changes the row of types, and a text alone behind it has the first one again
        int[] pair = ids[0].Concat(new[] { 7, 8, 3 }).ToArray(), second = { 0, 0, 0, 0, 0, 1, 1, 1 }; var turns = await plain.ManyAsync(4, i => i == 1 ? (pair, second) : i == 2 ? (pair, null) : (ids[0], null), default);
        Sf(Farthest(turns[0], raw[0]) < 1e-6 && Farthest(turns[3], raw[0]) < 1e-6, "a text alone behind a pair"); Sf(Farthest(turns[1], turns[2]) > 1e-3, "the second text of a pair");

        await Refuses<NotSupportedException>("writing with a model for vectors", () => GgufGenerator.CreateAsync(accelerator, new MemoryStream(file)), "GgufEmbedder"); byte[] writes = EmbeddingModel(cases[11]);
        await Refuses<NotSupportedException>("vectors of a model that says nothing of them", () => GgufEmbedder.CreateAsync(accelerator, new MemoryStream(writes)), "pooling"); await Refuses<ArgumentOutOfRangeException>("no room for a text", () => GgufEmbedder.CreateAsync(accelerator, new MemoryStream(file), maxTokens: 3));
        return $"vectors of 5 texts off by {off:G2} at most";
    });

    /// <summary>A reranker's scores: those of each pair's tokens, in the documents' order, with the names of its labels; a text of the file's own around the two where it has one.</summary>
    [TestMethod]
    public async Task GgufEmbedder_ScoresOfARerankerFollowThePairs() => await RunTest(async accelerator =>
    {
        var cases = await EmbeddingCases(); string query = "\u4e01\u4e05\u4e09"; string[] documents = { "\u4e10\u4e11", "\u4e05", query, "" }; var seen = new List<string>();
        foreach (int c in new[] { 2, 3, 10 })
        {
            var more = c == 10 ? new (string, object)[] { ("tokenizer.chat_template.rerank", "\u4e20{query}\u4e21{document}</s>"), ("tokenizer.ggml.add_bos_token", true) } : Array.Empty<(string, object)>();
            using var ranker = await GgufEmbedder.CreateAsync(accelerator, new MemoryStream(EmbeddingModel(cases[c], more))); string name = cases[c].GetProperty("name").GetString()!; Sf(ranker.Ranks, $"{name}: {ranker.Pooling}");
            var pairs = documents.Select(d => ranker.Tokenizer.EncodePair(query, d)).ToArray(); int[] first = c == 10 ? new[] { 3 + 0x20, 4, 8, 12, 3 + 0x21, 3 + 0x10, 3 + 0x11, 2 } : new[] { 2, 5, 9, 13, 3, 4 + 0x10, 4 + 0x11, 3 }; Sf(pairs[0].Ids.SequenceEqual(first), $"{name}: the tokens of a pair are {string.Join(" ", pairs[0].Ids)}");
            Sf(pairs[0].Parts.SequenceEqual(c == 10 ? new int[8] : new[] { 0, 0, 0, 0, 0, 1, 1, 1 }), $"{name}: the second text"); var want = await ranker.ManyAsync(documents.Length, i => pairs[i], default); var all = await ranker.JudgeAsync(query, documents); var scores = await ranker.ScoreAsync(query, documents);
            for (int i = 0; i < documents.Length; i++) { Sf(Farthest(all[i], want[i]) < 1e-6 && scores[i] == all[i][0], $"{name}: document {i}: {scores[i]}, {string.Join(" ", all[i])} for {string.Join(" ", want[i])}"); if (c == 10) Sf(Math.Abs(all[i].Sum() - 1) < 1e-5, $"{name}: the shares sum to {all[i].Sum()}"); }
            Sf(await ranker.ScoreAsync(query, documents[1]) is var alone && Math.Abs(alone - scores[1]) <= 1e-6 * Math.Abs(scores[1]), $"{name}: a document alone"); Sf(scores.Distinct().Count() == 4, $"{name}: scores {string.Join(" ", scores)}");
            string[] labels = c == 2 ? Array.Empty<string>() : c == 3 ? new[] { "label 0", "label 1", "label 2" } : new[] { "yes", "no" }; Sf(ranker.Labels.SequenceEqual(labels) && (await ranker.ScoreAsync(query, Array.Empty<string>())).Length == 0, $"{name}: labels {string.Join(" ", ranker.Labels)}");
            await Refuses<InvalidOperationException>("a vector of a reranker", () => ranker.EmbedAsync(query), "ScoreAsync"); seen.Add($"{name}: {string.Join(" ", scores.Select(s => s.ToString("G3", System.Globalization.CultureInfo.InvariantCulture)))}");
        }
        return string.Join("; ", seen);
    });

    private static GGUFModel VocabularyOf(JsonElement c, params (string Key, object Value)[] more)
    {
        var model = GGUFParser.Parse(BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1))); foreach (string key in model.Metadata.Keys.Where(k => k.StartsWith("tokenizer.")).ToArray()) model.Metadata.Remove(key);
        foreach (var k in c.GetProperty("keys").EnumerateObject()) model.Metadata[k.Name] = k.Value.ValueKind switch { JsonValueKind.String => k.Value.GetString()!, JsonValueKind.True => true, JsonValueKind.False => false, _ => (uint)k.Value.GetInt32() };
        model.Metadata["tokenizer.ggml.tokens"] = c.GetProperty("tokens").EnumerateArray().Select(t => t.GetString()!).ToArray(); model.Metadata["tokenizer.ggml.token_type"] = Ints(c.GetProperty("types")); if (c.TryGetProperty("scores", out var scores)) model.Metadata["tokenizer.ggml.scores"] = scores.EnumerateArray().Select(s => s.GetSingle()).ToArray();
        if (c.TryGetProperty("charsmap", out var map)) model.Metadata["tokenizer.ggml.precompiled_charsmap"] = map.GetBytesFromBase64(); foreach (var (key, value) in more) model.Metadata[key] = value; return model;
    }

    /// <summary>
    /// BERT's word pieces as Hugging Face's tokenizers cut them, and XLM-RoBERTa's unigrams with a table of character replacements as sentencepiece does: test-models/embedding-tokenizers.json (tools/gguf-kinds/make_embedding_tokenizers.py), 154 texts with
    /// accents written in one and in two characters, white space of every sort, control characters, full-width letters, ligatures, emoji, words without spaces and words that are too long.
    /// </summary>
    [TestMethod]
    public async Task EmbeddingTokenizer_MatchesTheOriginals() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var wrong = new List<string>(); int seen = 0;
        foreach (var c in JsonDocument.Parse(await http.GetStringAsync("test-models/embedding-tokenizers.json")).RootElement.GetProperty("cases").EnumerateArray())
        {
            var model = VocabularyOf(c); var t = EmbeddingTokenizer.FromGGUF(model); var tokens = model.GetMetadataStringArray("tokenizer.ggml.tokens")!; bool bert = model.GetMetadataString("tokenizer.ggml.model") == "bert"; string Shown(int[] ids) => string.Join("|", ids.Select(i => tokens[i]));
            foreach (var x in c.GetProperty("texts").EnumerateArray())
            {
                string text = x[0].GetString()!; int[] want = Ints(x[1]), got = t.Words.Encode(text); seen++; if (!got.SequenceEqual(want)) { wrong.Add($"{c.GetProperty("name").GetString()} {JsonSerializer.Serialize(text)}: {Shown(got)} for {Shown(want)}"); continue; }
                if (!t.Encode(text).SequenceEqual(want.Prepend(bert ? 2 : 0).Append(bert ? 3 : 2))) wrong.Add($"{text}: the marks {Shown(t.Encode(text))}");
            }
        }
        if (seen != 154) throw new Exception($"{seen} texts"); if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {seen}: {string.Join("; ", wrong)}");
    });

    /// <summary>The tokens of two texts: each kind's marks between them, the longer one cut first, a mark's name inside a text as text, and a text of the file's own around them, where only the document gives way.</summary>
    [TestMethod]
    public async Task EmbeddingTokenizer_PairsAndCuts() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var cases = JsonDocument.Parse(await http.GetStringAsync("test-models/embedding-tokenizers.json")).RootElement.GetProperty("cases").EnumerateArray().ToArray(); string q = "the harbour", d = "the lights were burning when the boat came in";
        void Is(string what, int[] got, IEnumerable<int> want) { if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(" ", got)} for {string.Join(" ", want)}"); }
        foreach (int c in new[] { 0, 2 })
        {
            var t = EmbeddingTokenizer.FromGGUF(VocabularyOf(cases[c])); int[] a = t.Words.Encode(q), b = t.Words.Encode(d), front = { c == 0 ? 2 : 0 }, end = { c == 0 ? 3 : 2 }, between = c == 0 ? end : new[] { 2, 2 }; int marks = 2 + between.Length; string kind = c == 0 ? "word pieces" : "unigrams"; Sf(b.Length > a.Length + 4, "the document is the longer one");
            int[] Pair(int[] x, int[] y) => front.Concat(x).Concat(between).Concat(y).Concat(end).ToArray(); var (ids, parts) = t.EncodePair(q, d); Is(kind, ids, Pair(a, b)); Is($"{kind}, the second text", parts, Enumerable.Repeat(0, 1 + a.Length + between.Length).Concat(Enumerable.Repeat(1, b.Length + 1)));
            Is($"{kind}, exactly as long", t.EncodePair(q, d, ids.Length).Ids, ids); Is($"{kind}, the document cut", t.EncodePair(q, d, ids.Length - 3).Ids, Pair(a, b[..^3])); Is($"{kind}, the longer query cut", t.EncodePair(d, q, ids.Length - 3).Ids, Pair(b[..^3], a));
            Is($"{kind}, both cut", t.EncodePair(q, d, marks + 5).Ids, Pair(a[..2], b[..3])); Is($"{kind}, both cut the other way", t.EncodePair(d, q, marks + 5).Ids, Pair(b[..3], a[..2])); await Refuses<ArgumentOutOfRangeException>("no room", () => Task.FromResult(t.EncodePair(q, d, marks + 1)));
            Is($"{kind}, a text cut", t.Encode(d, 6), front.Concat(b[..4]).Concat(end)); foreach (string mark in new[] { "[SEP]", "[CLS]", "</s>", "<s>" }) Sf(!t.Words.Encode($"a {mark} b").Any(i => i == front[0] || i == end[0]), $"{kind}: {mark} in a text is a mark");
        }

        // a file's own text for a pair: control tokens where it writes them, none that the two texts write, and the document shortened by characters
        string[] tokens = { "<unk>", "<s>", "</s>", "<|in|>", "<|out|>", "{", "}", "q", "d", ":", "a", "b", "<", ">", "|", "i", "n", "\U0001F600" }; int[] types = { 2, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        var own = EmbeddingTokenizer.FromGGUF(ModelWithTemplate(null, tokens, types, ("tokenizer.ggml.bos_token_id", 1u), ("tokenizer.ggml.eos_token_id", 2u), ("tokenizer.ggml.add_bos_token", true), ("tokenizer.ggml.add_eos_token", true), ("tokenizer.chat_template.rerank", "<|in|>q:{query}d:{document}<|out|>{q}{")));
        int[] Told(string query, string document) => new[] { 3, 7, 9 }.Concat(own.Words.Encode(query)).Concat(new[] { 8, 9 }).Concat(own.Words.Encode(document)).Concat(new[] { 4, 5, 7, 6, 5 }).ToArray();
        Is("the file's own text", own.EncodePair("ab", "ba").Ids, new[] { 3, 7, 9, 10, 11, 8, 9, 11, 10, 4, 5, 7, 6, 5 }); Is("its parts", own.EncodePair("ab", "ba").Parts, new int[14]); Is("no texts", own.EncodePair("", "").Ids, new[] { 3, 7, 9, 8, 9, 4, 5, 7, 6, 5 });
        Is("a mark in the query", own.EncodePair("<|in|>", "a").Ids, new[] { 3, 7, 9, 12, 14, 15, 16, 14, 13, 8, 9, 10, 4, 5, 7, 6, 5 }); Is("a place's name in the query", own.EncodePair("{d", "{q").Ids, Told("{d", "{q"));
        Is("a document cut", own.EncodePair("ab", "abababab", 15).Ids, Told("ab", "aba")); Is("a document cut to nothing", own.EncodePair("ab", "abab", 12).Ids, Told("ab", "")); Is("no half of a character", own.EncodePair("ab", "\U0001F600\U0001F600\U0001F600", 14).Ids, Told("ab", "\U0001F600\U0001F600"));
        await Refuses<ArgumentException>("too long a query", () => Task.FromResult(own.EncodePair("ababab", "a", 12)), "query alone"); Is("a text alone has the marks of the model", own.Encode("ab"), new[] { 1, 10, 11, 2 });
    });

    /// <summary>What a file is for is read from its header, so that a list of models can leave out those that write nothing; and what a model for vectors needs has no room for keys and values.</summary>
    [TestMethod]
    public async Task GgufSupport_KnowsWhatAModelIsFor() => await RunPureTest(async () =>
    {
        var cases = await EmbeddingCases(); foreach (string kind in new[] { "bert", "nomic-bert", "nomic-bert-moe", "eurobert", "gemma-embedding", "gemma-embedding2", "jina-bert-v2" }) Sf(GgufSupport.TaskOfKind(kind) == GgufTask.Embedding && GgufSupport.OfKind(kind) != GgufStanding.NotSupported, kind);
        foreach (string kind in new[] { "qwen3", "llama", "gemma3" }) Sf(GgufSupport.TaskOfKind(kind) == GgufTask.Text, kind);
        var bert = GgufSupport.Of(GGUFParser.Parse(EmbeddingModel(cases[0]))); Sf(bert.Runs && bert.Task == GgufTask.Embedding && bert.Text.Contains("search by meaning") && bert.EngineReason.Contains("GgufEmbedder"), $"bert: {bert.Task} {bert.Text} {bert.EngineReason}");
        var ranker = GgufSupport.Of(GGUFParser.Parse(EmbeddingModel(cases[10]))); Sf(ranker.Runs && ranker.Task == GgufTask.Ranking && ranker.Text.Contains("sorting search results"), $"a reranker: {ranker.Task} {ranker.Text}");
        var writes = GgufSupport.Of(GGUFParser.Parse(EmbeddingModel(cases[11]))); Sf(writes.Runs && writes.Task == GgufTask.Text, $"a model that writes: {writes.Task} {writes.Text}"); var both = GgufSupport.Of(GGUFParser.Parse(EmbeddingModel(cases[11], ("qwen2.attention.causal", false)))); Sf(!both.Runs, "a model that writes and sees what comes after a token");
        // what converters leave out of a file is said, and it runs all the same
        foreach (var (at, says) in new[] { (5, (string?)null), (6, "dense_2"), (7, null), (12, "behind its experts") })
        {
            var s = GgufSupport.Of(GGUFParser.Parse(EmbeddingModel(cases[at]))); Sf(s.Runs && s.Standing == GgufStanding.Checked && (says == null ? s.Missing.Count == 0 : s.Missing.Count == 1 && s.Missing[0].Contains(says)), $"case {at}: {s}, '{string.Join("; ", s.Missing)}'");
        }
        byte[] file = EmbeddingModel(cases[9]); var model = GGUFParser.Parse(file); long small = ModelNeeds.Of(model, file.Length, 64).WorkBytes; Sf(small < 65L << 20, $"{small} bytes of work for a text of 64 tokens"); model.Metadata.Remove("qwen3.pooling_type"); Sf(ModelNeeds.Of(model, file.Length, 64).WorkBytes != small && model.Pooling == null, "keys and values of the same model as one that writes");
    });
}
