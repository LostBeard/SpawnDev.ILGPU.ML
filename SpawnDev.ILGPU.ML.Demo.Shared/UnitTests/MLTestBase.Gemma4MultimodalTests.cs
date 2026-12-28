using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // a Gemma 4 with toy sizes and random weights: blocks with a window of 5 around a global one, the control tokens, and letters, digits and words t0.. as vocabulary. Its embeddings are small, those of the control tokens most of all:
    // they are the head too, and at full size a token's own row wins, so that <channel|> follows <channel|> and every answer is empty
    private static byte[] TinyGemma4(int seed)
    {
        const int d = 64, heads = 4, kv = 2, head = 16, ff = 96, blocks = 3; var rng = new Random(seed);
        var pieces = new List<string> { "<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>", "<|image>", "<image|>", "<|audio>", "<audio|>" }; int control = pieces.Count;
        pieces.AddRange(new[] { "\n", "\u2581", ".", "?" }); pieces.AddRange("abcdefghijklmnopqrstuvwxyzBW0123456789".Select(c => c.ToString())); while (pieces.Count < 256) pieces.Add($"t{pieces.Count}");
        byte[] Values(int count, double scale, double mean = 0)
        {
            var b = new byte[count * 4];
            for (int i = 0; i < count; i++) BitConverter.TryWriteBytes(b.AsSpan(4 * i), (float)(mean + scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble())));
            return b;
        }
        var t = new List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>();
        void Matrix(string name, int width, int rows) => t.Add((name + ".weight", new long[] { width, rows }, GGMLType.F32, Values(width * rows, 1 / Math.Sqrt(width))));
        void Gains(string name, int n, double scale = 0.2, double mean = 1) => t.Add((name + ".weight", new long[] { n }, GGMLType.F32, Values(n, scale, mean)));
        t.Add(("token_embd.weight", new long[] { d, pieces.Count }, GGMLType.F32, Values(control * d, 0.06 / Math.Sqrt(d)).Concat(Values((pieces.Count - control) * d, 0.3 / Math.Sqrt(d))).ToArray())); Gains("output_norm", d);
        for (int i = 0; i < blocks; i++)
        {
            string b = $"blk.{i}."; Matrix(b + "attn_q", d, heads * head); Matrix(b + "attn_k", d, kv * head); Matrix(b + "attn_v", d, kv * head); Matrix(b + "attn_output", heads * head, d);
            Gains(b + "attn_q_norm", head, mean: 1.2); Gains(b + "attn_k_norm", head, mean: 1.2);
            foreach (var n in new[] { "attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm" }) Gains(b + n, d);
            Matrix(b + "ffn_gate", d, ff); Matrix(b + "ffn_up", d, ff); Matrix(b + "ffn_down", ff, d); Gains(b + "layer_output_scale", 1, 0.1, 0.9);
        }
        const string a = "gemma4";
        return SerializeGGUF(t, new (string, object)[]
        {
            ("general.architecture", a), (a + ".context_length", 512u), (a + ".embedding_length", (uint)d), (a + ".block_count", (uint)blocks), (a + ".feed_forward_length", (uint)ff),
            (a + ".attention.head_count", (uint)heads), (a + ".attention.head_count_kv", (uint)kv), (a + ".attention.key_length", (uint)head), (a + ".attention.value_length", (uint)head),
            (a + ".attention.key_length_swa", (uint)head), (a + ".attention.value_length_swa", (uint)head), (a + ".attention.sliding_window", 5u), (a + ".attention.sliding_window_pattern", new[] { true, false, true }),
            (a + ".attention.layer_norm_rms_epsilon", 1e-6f), (a + ".rope.freq_base", 1e6f), (a + ".rope.freq_base_swa", 1e4f), (a + ".rope.dimension_count", (uint)head), (a + ".rope.dimension_count_swa", (uint)head), (a + ".final_logit_softcapping", 30f),
            ("tokenizer.ggml.model", a), ("tokenizer.ggml.tokens", pieces.ToArray()), ("tokenizer.ggml.scores", new float[pieces.Count]), ("tokenizer.ggml.token_type", pieces.Select((_, i) => i < control ? 3 : 1).ToArray()),
            ("tokenizer.ggml.bos_token_id", 2u), ("tokenizer.ggml.eos_token_id", 1u), ("tokenizer.ggml.unknown_token_id", 3u), ("tokenizer.ggml.padding_token_id", 0u), ("tokenizer.ggml.add_space_prefix", false),
            ("tokenizer.chat_template", "{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}{%- endif -%}"),
        });
    }

    // the projector of the 12B for it: patches and sound frames of the real sizes, a small width
    private static byte[] TinyGemma4Projector(int seed)
    {
        const int d = 64, patch = Gemma4ImagePreprocessor.PatchLen, frame = Gemma4AudioPreprocessor.FrameLen, places = 64; var rng = new Random(seed); var t = new List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>();
        void Add(string name, double scale, double mean, params long[] ne)
        {
            var b = new byte[4 * ne.Aggregate(1L, (x, y) => x * y)];
            for (int i = 0; i < b.Length; i += 4) BitConverter.TryWriteBytes(b.AsSpan(i), (float)(mean + scale * (2 * rng.NextDouble() - 1)));
            t.Add((name, ne, GGMLType.F32, b));
        }
        Add("v.patch_embd.weight", 0.02, 0, patch, d); Add("v.patch_embd.bias", 0.05, 0, d);
        foreach (var (n, size) in new[] { (1, patch), (2, d), (3, d) }) { Add($"v.patch_norm.{n}.weight", 0.2, 1, size); Add($"v.patch_norm.{n}.bias", 0.05, 0, size); }
        Add("v.position_embd.weight", 0.5, 0, d, places, 2); Add("mm.input_projection.weight", 0.2, 0, d, d); Add("mm.a.input_projection.weight", 0.2, 0, frame, d);
        return SerializeGGUF(t, new (string, object)[] { ("general.architecture", "clip"), ("clip.has_vision_encoder", 1u), ("clip.has_audio_encoder", 1u), ("clip.vision.projection_dim", (uint)d), ("clip.audio.embedding_length", (uint)frame) });
    }

    /// <summary>
    /// Gemma 4 with sound, pictures and text: a prompt read in steps of many rows gives the answers it gives row by row, over two questions in one conversation, and it is read in those steps. The text rows are checked against the
    /// path every other model takes (token ids into the graph).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Gemma4Multimodal_PromptInSteps_SameAnswers() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        byte[] text = TinyGemma4(5), projector = TinyGemma4Projector(6); var rng = new Random(7);
        float[] Sound(int frames) { var s = new float[frames * Gemma4AudioPreprocessor.FrameLen]; for (int i = 0; i < s.Length; i++) s[i] = (float)(0.5 * Math.Sin(i * (0.02 + 1e-6 * i)) + 0.2 * (rng.NextDouble() - 0.5)); return s; }
        var picture = new byte[240 * 240 * 3]; for (int i = 0; i < picture.Length; i++) picture[i] = (byte)(i * 31 / 240 + rng.Next(60));
        var images = new[] { new ImageInput(picture, 240, 240) }; var sounds = new[] { Sound(70) }; var later = new[] { Sound(9) };
        const string first = "t100 what is t117 and t241?", second = "now t99 t180.", system = "Be brief.";
        using var pipe = await Gemma4MultimodalPipeline.CreateFromStreamsAsync(accelerator, () => Task.FromResult<Stream>(new MemoryStream(text)), new MemoryStream(projector), 512);
        if (!pipe.EmptyThoughtWhenThinkingOff) throw new Exception("the template's empty thought block was not found");

        var answers = new Dictionary<int, string[]>(); var steps = new List<int>(); pipe.OnStep = steps.Add; var seen = new List<string>();
        foreach (int most in new[] { 1, 8, 64 })
        {
            pipe.PrefillChunk = most; steps.Clear();
            var chat = pipe.StartChat(thinking: false, systemPrompt: system);
            string one = await chat.SendAsync(first, images, sounds, maxNewTokens: 8); var read = steps.ToArray(); steps.Clear();
            string two = await chat.SendAsync(second, null, later, maxNewTokens: 8);
            answers[most] = new[] { one, two }; seen.Add($"{most}: \"{one}\" \"{two}\" in {read.Length} and {steps.Count} steps");
            int rows = read.Sum(), largest = read.Max();
            if (largest != most || rows < 130 || (most == 64 && (read.Take(2).Any(n => n != 64) || read.Length > 16))) throw new Exception($"steps of up to {most}: {string.Join(" ", read)}");
        }
        Console.WriteLine($"[Gemma4Multimodal] {accelerator.AcceleratorType}: {string.Join("; ", seen)}");
        if (answers.Values.SelectMany(a => a).Any(a => a.Length == 0) || answers[1][0] == answers[1][1]) throw new Exception($"answers that test nothing: {string.Join("; ", seen)}");
        foreach (int most in new[] { 8, 64 }) if (!answers[most].SequenceEqual(answers[1])) throw new Exception($"steps of {most} give another answer than single rows: {string.Join("; ", seen)}");

        // without media: the same prompt as token ids
        pipe.PrefillChunk = 16; string alone = await pipe.GenerateAsync(first, maxNewTokens: 8, thinking: true, systemPrompt: system);
        using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(text), 512, engine: GgufEngine.Generator);
        var ids = ChatTemplates.BuildGemma4PromptTokens(pipe.Tokenizer, system, first, thinking: true); var want = (await gen.GenerateFirstTokenIdsAsync(ids, new GenerationConfig { MaxNewTokens = 8 })).ids;
        if (alone != pipe.Tokenizer.Decode(want)) throw new Exception($"text alone: \"{alone}\", from token ids \"{pipe.Tokenizer.Decode(want)}\"");
    });

    /// <summary>The sizes of the steps: the largest that fits of the limit and its halves, single rows for what is left of fewer than 8, and every row exactly once.</summary>
    [TestMethod]
    public async Task Gemma4Multimodal_StepSizes() => await RunPureTest(async () =>
    {
        await Task.CompletedTask;
        string Steps(int rows, int most) { var s = new List<int>(); for (int at = 0; at < rows; at += s[^1]) s.Add(Gemma4MultimodalPipeline.StepRows(rows - at, most)); if (s.Sum() != rows) throw new Exception($"{rows} rows in steps of {s.Sum()}"); return string.Join(" ", s); }
        foreach (var (rows, most, want) in new[] { (147, 64, "64 64 16 1 1 1"), (64, 64, "64"), (63, 64, "32 16 8 1 1 1 1 1 1 1"), (3, 1, "1 1 1"), (3, 0, "1 1 1"), (3, -5, "1 1 1"), (30, 20, "20 10"), (17, 8, "8 8 1"), (9, 7, "1 1 1 1 1 1 1 1 1") })
            if (Steps(rows, most) != want) throw new Exception($"{rows} rows in steps of up to {most}: {Steps(rows, most)}, expected {want}");
    });
}
