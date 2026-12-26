using System.Text.Json;
using ILGPU;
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
    // Vision towers of GGUF models beside Qwen's (MLTestBase.Qwen3VisionTests.cs): small towers and small language models with random weights. The expected values are those of the originals in transformers, in double precision:
    // test-models/gguf-vision.json, made by tools/gguf-kinds/make_vision_models.py. Its language models' weights were checked against llama.cpp on the same kind without pictures.

    private async Task<JsonElement> VisionCases()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); return JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-vision.json")).RootElement;
    }

    /// <summary>A picture of the fixture: RGB, made from its number as the generator makes it.</summary>
    private static byte[] PictureOf(int number, int width, int height) => KindModelWeights(3500 + number, 0, 3L * width * height, .5, 1).Select(v => (byte)Math.Min(255, (int)(v * 256))).ToArray();

    /// <summary>
    /// The rows of pictures through each tower: a wide one, a tall one and a single line of blocks as they are, then one that is made larger and one that is made smaller first, in the size and with the filter of the original's own image
    /// processor. Few pixels of a resized picture may be a level or two off (its filter counts in 16-bit whole numbers), so those rows have a wider tolerance.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task VisionTowers_MatchTheOriginals() => await RunTest(async accelerator =>
    {
        var wrong = new List<string>(); var report = new List<string>(); int seen = 0;
        foreach (var t in (await VisionCases()).GetProperty("towers").EnumerateArray())
        {
            string name = t.GetProperty("name").GetString()!; using var tower = await GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(KindModel(t))); double exact = 0, resized = 0;
            foreach (var p in t.GetProperty("pictures").EnumerateArray())
            {
                int width = p.GetProperty("width").GetInt32(), height = p.GetProperty("height").GetInt32(); bool asItIs = !p.TryGetProperty("fit", out var fit); string what = $"{name}, {width} x {height}"; seen++;
                if (!asItIs)
                {
                    tower.MaxTokens = p.GetProperty("most").GetInt32(); var size = tower.FitSize(width, height);
                    if (size != (fit[0].GetInt32(), fit[1].GetInt32())) { wrong.Add($"{what}: resized to {size}, the original takes {fit}"); continue; }
                }
                var rgb = PictureOf(p.GetProperty("picture").GetInt32(), width, height); using var encoded = asItIs ? await tower.EncodeExactAsync(rgb, width, height) : await tower.EncodeAsync(rgb, width, height);
                var want = p.GetProperty("rows").EnumerateArray().Select(v => v.GetSingle()).ToArray(); var some = asItIs ? Enumerable.Range(0, encoded.Tokens).ToArray() : Ints(p.GetProperty("some")); var got = await encoded.Rows.CopyToHostAsync();
                if (want.Length != some.Length * tower.Width || some.Max() >= encoded.Tokens) { wrong.Add($"{what}: {encoded.TokenRows} x {encoded.TokenColumns} rows of {tower.Width} for {want.Length} values"); continue; }
                double far = 0; for (int i = 0; i < want.Length; i++) { double d = Math.Abs(got[some[i / tower.Width] * tower.Width + i % tower.Width] - want[i]); far = double.IsNaN(d) ? double.PositiveInfinity : Math.Max(far, d); }
                if (asItIs) exact = Math.Max(exact, far); else resized = Math.Max(resized, far); if (far > (asItIs ? 1e-4 : .05)) wrong.Add($"{what}: {far:G3} apart");
            }
            report.Add($"{name}: {exact:G2}, resized {resized:G2}");
        }
        string all = string.Join("; ", report); Console.WriteLine($"[vision] {accelerator.AcceleratorType}: {all}"); await VisionReport($"{accelerator.AcceleratorType} towers: {all}");
        if (wrong.Count > 0) throw new Exception($"{string.Join("; ", wrong)} ({all})"); if (seen != 10) throw new Exception($"{seen} pictures");
    });

    private static async Task VisionReport(string line) { if (!OperatingSystem.IsBrowser() && Environment.GetEnvironmentVariable("ONNX_NODE_REPORT") is { Length: > 0 } where) await File.AppendAllTextAsync(where + "-vision.txt", line + "\n"); }

    /// <summary>The size a picture is brought to: transformers' get_aspect_ratio_preserving_size for ordinary, very wide, very tall and tiny pictures and every number of rows the models know.</summary>
    [TestMethod]
    public async Task VisionTowers_Gemma4Size_IsTheOriginals() => await RunPureTest(async () =>
    {
        int seen = 0;
        foreach (var row in (await VisionCases()).GetProperty("sizes").EnumerateArray())
        {
            var v = Ints(row); var got = Gemma4VisionEncoder.FitSize(v[0], v[1], 48, v[2]); seen++; if (got != (v[3], v[4])) throw new Exception($"{v[0]} x {v[1]} with {v[2]} rows at most: {got.Width} x {got.Height}, the original gives {v[3]} x {v[4]}");
        }
        if (seen != 9) throw new Exception($"{seen} sizes");
        await Refuses<ArgumentException>("no pixels", () => { Gemma4VisionEncoder.FitSize(0, 5, 48, 280); return Task.CompletedTask; });
    });

    /// <summary>
    /// A picture in a language model's prompt: the log-probabilities behind the prompt and after each of three more tokens. Once a model with embeddings of its own for every block, where a picture is read like words, and once one whose blocks with a window
    /// let a picture's tokens see all of it (20 tokens, the window has 16). The prompt in one run, in parts that would end inside the picture, and everything in one run without kept keys and values.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task VisionTowers_PictureInAPrompt_MatchesTheOriginal() => await RunTest(async accelerator =>
    {
        var all = await VisionCases(); var wrong = new List<string>(); var report = new List<string>(); int seen = 0;
        foreach (var talk in all.GetProperty("talks").EnumerateArray())
        {
            string name = talk.GetProperty("name").GetString()!; byte[] file = KindModel(talk); var header = GGUFParser.Parse(file); int vocab = (int)header.VocabSize; bool both = talk.GetProperty("both").GetBoolean();
            if (GGUFGraphBuilder.PicturesSeeThemselves(header) != both) { wrong.Add($"{name}: a picture's tokens see {(both ? "only what came before" : "each other")}"); continue; }
            using var tower = await GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(KindModel(all.GetProperty("towers")[talk.GetProperty("tower").GetInt32()])));
            int width = talk.GetProperty("width").GetInt32(), height = talk.GetProperty("height").GetInt32(); using var picture = await tower.EncodeExactAsync(PictureOf(talk.GetProperty("picture").GetInt32(), width, height), width, height);
            int[] head = Ints(talk.GetProperty("head")), steps = Ints(talk.GetProperty("steps")), prompt = head.Concat(new int[picture.Tokens]).Concat(Ints(talk.GetProperty("tail"))).ToArray(); var want = talk.GetProperty("logprobs").EnumerateArray().ToArray();
            using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(file), lastPositionLogits: true, withPictures: true); using var ids = accelerator.Allocate1D<float>(64);
            var places = new[] { new ContextPictures.Picture(head.Length, picture.TokenRows, picture.TokenColumns, picture.Rows) }; var begins = new List<int>(); session.PromptPartBegins = begins.Add;
            Dictionary<string, Tensor> Input(int[] tokens) { var view = ids.View.SubView(0, tokens.Length); view.CopyFromCPU(tokens.Select(t => (float)t).ToArray()); return new() { ["input_ids"] = new Tensor(view, new[] { 1, tokens.Length }, "input_ids") }; }
            async Task Compare(string how, IReadOnlyDictionary<string, Tensor> o, int at)
            {
                var l = o["logits"]; double far = KindDistance(await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(), want[at]); report.Add(far.ToString("G2", System.Globalization.CultureInfo.InvariantCulture)); seen++;
                if (far > 1e-3) wrong.Add($"{name}, {how}, step {at}: {far:G3} apart");
            }
            foreach (int part in new[] { int.MaxValue, 7 })
            {
                using var kv = GGUFDecodeKVCache.ForModel(accelerator, header, 64, KVCachePrecision.F32); session.EnableGGUFDecode(kv); session.SetPictures(places); session.PromptChunk = part; begins.Clear();
                try { for (int s = 0; s < want.Length; s++) await Compare(part == 7 ? "in parts" : "in one run", await session.RunDecodeStepAsync(Input(s == 0 ? prompt : new[] { steps[s - 1] })), s); }
                finally { session.DisableGGUFDecode(); }
                // 29 tokens, the picture is 4 to 23: where its tokens see each other a part begins and ends with it
                if (part == 7 && !begins.SequenceEqual(both ? new[] { 0, 4, 24 } : new[] { 0, 7, 14, 21, 28 })) wrong.Add($"{name}: the parts begin at {string.Join(", ", begins)}");
            }
            session.PromptChunk = int.MaxValue; session.SetPictures(places); var whole = await session.RunAsync(Input(prompt.Concat(steps).ToArray())); await Compare("without kept keys", whole, want.Length - 1); session.ReturnOutputs(whole); report.Add("|");
        }
        string shown = string.Join(" ", report); Console.WriteLine($"[vision] {accelerator.AcceleratorType}: {shown}"); await VisionReport($"{accelerator.AcceleratorType} talks: {shown}");
        if (wrong.Count > 0) throw new Exception($"{string.Join("; ", wrong)} ({shown})"); if (seen != 18) throw new Exception($"{seen} comparisons");
    });

    /// <summary>
    /// What an application calls: the generator loads model and tower, puts the marks around a picture that the chat template leaves out and the pad token's id in its places, and answers with the tokens that the same prompt gives
    /// step by step in a session. Asked about a second picture of the same size and then about the first again, it answers each from its own rows.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task VisionTowers_TheGenerator_PutsAPictureInItsPlace() => await RunTest(async accelerator =>
    {
        var all = await VisionCases(); var tokens = Enumerable.Range(0, 96).Select(i => i switch { 0 => "<pad>", 1 => "<bos>", 2 => "<eos>", 91 => "<|image>", 92 => "<image|>", 94 => "<|image|>", _ => ((char)(0x4E00 + i)).ToString() }).ToArray();
        foreach (var talk in all.GetProperty("talks").EnumerateArray())
        {
            string name = talk.GetProperty("name").GetString()!; byte[] towerFile = KindModel(all.GetProperty("towers")[talk.GetProperty("tower").GetInt32()]), file = KindModel(talk, null, ("tokenizer.ggml.model", "llama"), ("tokenizer.ggml.tokens", tokens),
                ("tokenizer.ggml.scores", tokens.Select((_, i) => -(float)i).ToArray()), ("tokenizer.ggml.token_type", tokens.Select(t => t.Length > 1 ? 3 : 1).ToArray()), ("tokenizer.ggml.bos_token_id", 1u), ("tokenizer.ggml.eos_token_id", 2u));
            using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), 128, mmproj: new MemoryStream(towerFile), kvPrecision: KVCachePrecision.F32); if (gen.Vision is not Gemma4VisionEncoder tower) throw new Exception($"{name}: the tower is {gen.Vision}");
            int width = talk.GetProperty("width").GetInt32(), height = talk.GetProperty("height").GetInt32(); int[] head = Ints(talk.GetProperty("head")), tail = Ints(talk.GetProperty("tail")), prompt = head.Append(94).Concat(tail).ToArray(); tower.MaxTokens = 20;
            using var first = await tower.EncodeAsync(PictureOf(71, width, height), width, height); using var second = await tower.EncodeAsync(PictureOf(72, width, height), width, height);
            var (ids, _, places) = gen.PlacePictures(prompt, new[] { first }); var want = head.Append(91).Concat(new int[20]).Append(92).Concat(tail).ToArray();
            if (!ids.SequenceEqual(want) || places.Count != 1 || (places[0].Start, places[0].Rows, places[0].Columns) != (head.Length + 1, 4, 5)) throw new Exception($"{name}: the prompt became {string.Join(" ", ids)} with {string.Join(", ", places)}");

            using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(file), lastPositionLogits: true, withPictures: true); int vocab = tokens.Length; using var input = accelerator.Allocate1D<float>(64); var answers = new List<string>();
            foreach (var picture in new[] { first, second, first })
            {
                using var kv = GGUFDecodeKVCache.ForModel(accelerator, GGUFParser.Parse(file), 64, KVCachePrecision.F32); session.EnableGGUFDecode(kv); session.SetPictures(new[] { places[0] with { Values = picture.Rows } }); var step = ids; var expected = new List<int>();
                try
                {
                    while (expected.Count < 5)
                    {
                        var view = input.View.SubView(0, step.Length); view.CopyFromCPU(step.Select(t => (float)t).ToArray()); var l = (await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(view, new[] { 1, step.Length }, "input_ids") }))["logits"];
                        var row = await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); int best = Array.IndexOf(row, row.Max()); if (best == 2) break; expected.Add(best); step = new[] { best };
                    }
                }
                finally { session.DisableGGUFDecode(); }
                var got = (await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 5 }, pictures: new[] { picture })).GeneratedTokenIds.TakeWhile(t => t != 2).ToArray(); answers.Add(string.Join(" ", got));
                if (!got.SequenceEqual(expected)) throw new Exception($"{name}, question {answers.Count}: {answers[^1]}, step by step {string.Join(" ", expected)}");
            }
            if (answers[0] != answers[2]) throw new Exception($"{name}: the first picture gives {answers[0]}, asked again {answers[2]}"); if (answers[0] == answers[1]) throw new Exception($"{name}: both pictures give {answers[0]}: this tests nothing"); await VisionReport($"{accelerator.AcceleratorType} {name}: {string.Join(", ", answers)}");
        }
    });

    /// <summary>A tower whose numbers do not fit each other or its tensors is refused with a word on what is wrong, before anything is computed.</summary>
    [TestMethod]
    public async Task VisionTowers_NumbersThatDoNotFit_AreRefused() => await RunPureTest(async () =>
    {
        var tower = (await VisionCases()).GetProperty("towers")[1]; int seen = 0;
        Task Build(Func<List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>, List<(string, long[], GGMLType, byte[])>>? written, params (string, object)[] more) { GGUFGraphBuilder.BuildGraph(GGUFParser.Parse(KindModel(tower, written, more))); return Task.CompletedTask; }
        await Build(null);
        async Task No(string says, string key, object value) { await Refuses<InvalidDataException>($"{key} = {value}", () => Build(null, ($"clip.vision.{key}", value)), says); seen++; }
        foreach (int n in new[] { 0, -4, 5 }) await No("heads", "attention.head_count", n);
        foreach (int n in new[] { 0, -1, 17 }) await No("patches", "projector.scale_factor", n);
        foreach (int n in new[] { 0, -4, 1 << 20 }) await No("patches", "patch_size", n);
        await No("is [", "embedding_length", 32u); await No("is [", "feed_forward_length", 32u); await No("is [", "patch_size", 8u);
        foreach (string name in new[] { "v.position_embd.weight", "mm.input_projection.weight", "v.std_scale", "v.blk.1.attn_k_norm.weight" }) { await Refuses<InvalidDataException>($"without {name}", () => Build(t => t.Where(x => x.Name != name).ToList()), name); seen++; }
        if (seen != 16) throw new Exception($"{seen} files were tried");
        if (GGUFGraphBuilder.IsVisionTower(GGUFParser.Parse(KindModel(tower, null, ("clip.vision.projector_type", "resampler"))))) throw new Exception("a tower with another projector is taken for one of ours");
    });

    /// <summary>Gemma 4's prompt for a chat with pictures: each stands in front of its message's text, where Google's templates put a picture that a message begins with.</summary>
    [TestMethod]
    public async Task Gemma4Chat_PicturesStandBeforeTheirText() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; string[] marks = { "<bos>", "<|turn>", "<turn|>", "<|image|>", "<|think|>", "<|channel>", "<channel|>" }; const string want = "<bos><|turn>user\n<|image|>Hi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\n<|image|><|image|>And these?<turn|>\n<|turn>model\n";
        var pieces = marks.Concat(want.Distinct().Select(c => c == ' ' ? "\u2581" : c.ToString())).ToArray(); var tok = new SentencePieceTokenizer(pieces, new float[pieces.Length]) { AddSpacePrefix = false };
        string Shown(int[] ids) => string.Concat(ids.Select(i => i < 0 ? "?" : pieces[i])).Replace('\u2581', ' '); var messages = new[] { ("user", "Hi"), ("assistant", "Hello!"), ("user", "And these?") };
        string got = Shown(ChatTemplates.BuildGemma4MultiTurnPromptTokens(tok, messages, thinking: false, pictures: new[] { 1, 0, 2 })); if (got != want) throw new Exception($"got\n{got}\nexpected\n{want}");
        got = Shown(ChatTemplates.BuildGemma4MultiTurnPromptTokens(tok, messages, thinking: false)); if (got != want.Replace("<|image|>", "")) throw new Exception($"without pictures\n{got}");
    });
}
