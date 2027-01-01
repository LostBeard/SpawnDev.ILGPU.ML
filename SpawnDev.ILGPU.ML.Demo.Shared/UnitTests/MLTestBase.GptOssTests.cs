using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // gpt-oss on a tiny model with the real structure (tools/gptoss-ref/make_tiny_gptoss.py): a windowed and a global block, heads that do not tile the embedding, attention sinks, YaRN, MXFP4 experts
    // with biases. The logits come from numpy, from the formulas of OpenAI's own torch/model.py; the same code reproduces llama.cpp on one- and two-block cuts of gpt-oss-20b (with llama.cpp's rounding).
    // Until 2026-12-22 a file with llama.cpp's names lost its sinks without a word, and no file had YaRN or the windows.

    /// <summary>Both kinds of file, in one pass and decoding from prompts below and above the window, with all experts on the device, with a pool of 5 slots for 16 experts, and with a prompt in parts.
    /// The CPU lane, where all of it takes 266 s on a 4-core PC, decodes one file after one prompt and takes the pool with the prompt in parts only.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task GptOss_TinyModel_MatchesReference() => await RunTest(accelerator => GptOssTiny(accelerator, true));

    /// <summary>The same as a chat runs it on CUDA, where one to 15 rows are rounded to 16 bits (<see cref="FusedDequantMatMul.Row16"/>, <see cref="FusedDequantMatMul.TokenRows"/>): the rounding may add to the error, not more.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task GptOss_TinyModel_Rows16_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("rows in 16 bits run on CUDA");
        await GptOssTiny(accelerator, false);
    });

    private async Task GptOssTiny(Accelerator accelerator, bool fp32Rows)
    {
        using var _simt = PinSimtGemm(); using var _rows = fp32Rows ? PinFp32Rows() : null; float limit = fp32Rows ? 1f : 4f;
        bool few = accelerator.AcceleratorType == AcceleratorType.CPU;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/gptoss-tiny.expected.json")).RootElement;
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        int vocab = want[0].Length, T = tokens.Length, window = expected.GetProperty("window").GetInt32(); float worst = 0f;
        void Compare(string what, int from, float[] got)
        {
            for (int i = 0; i < got.Length; i++)
            {
                float w = want[from + i / vocab][i % vocab], error = MathF.Abs(got[i] - w); worst = MathF.Max(worst, error);
                if (!(error <= limit * (2e-4f + 1e-4f * MathF.Abs(w)))) throw new Exception($"{what}: position {from + i / vocab}, token {i % vocab}: logit {got[i]:G7}, the reference gives {w:G7}");
            }
        }
        async Task<float[]> Read(Dictionary<string, Tensor> o, int rows)
        {
            using var read = accelerator.Allocate1D<float>(rows * vocab);
            await read.View.CopyFromAsync((o.TryGetValue("logits", out var l) ? l : o.Values.First()).Data.SubView(0, rows * vocab));
            await accelerator.SynchronizeAsync();
            return await read.CopyToHostAsync<float>(0, rows * vocab);
        }
        foreach (string file in new[] { "gptoss-tiny.gguf", "gptoss-tiny-ollama.gguf" })
        {
            var bytes = await http.GetByteArrayAsync("test-models/" + file);
            using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
            using (var ids = accelerator.Allocate1D(tokens))
                Compare($"{file}, one pass", 0, await Read(await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, T }, "input_ids") }), T));
            if (few && file != "gptoss-tiny.gguf") continue;
            using var kv = Qwen4KvCache(accelerator, bytes, 40);
            session.EnableGGUFDecode(kv);
            try
            {
                foreach (int prompt in few ? new[] { window - 1 } : new[] { 1, window - 1, window + 5 })
                {
                    session.ResetGGUFDecode();
                    Compare($"{file}, prompt of {prompt}", 0, await Qwen4DecodeStep(accelerator, session, tokens[..prompt], vocab));
                    for (int pos = prompt; pos < T; pos++) Compare($"{file}, decode after a prompt of {prompt}", pos, await Qwen4DecodeStep(accelerator, session, new[] { tokens[pos] }, vocab));
                }
            }
            finally { session.DisableGGUFDecode(); }
        }

        {
            var bytes = await http.GetByteArrayAsync("test-models/gptoss-tiny.gguf");
            long slot;
            using (var stream = new MemoryStream(bytes)) using (var probe = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: 1 << 24)) slot = probe.Experts!.SlotBytes;
            using var file = new MemoryStream(bytes);
            using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, file, expertCacheBytes: 5 * slot + 17, lastPositionLogits: true);
            if (session.Experts!.Slots != 5) throw new Exception($"{session.Experts.Slots} slots, expected 5");
            using var kv = Qwen4KvCache(accelerator, bytes, 40);
            session.EnableGGUFDecode(kv);
            try
            {
                foreach (int part in few ? new[] { 7 } : new[] { int.MaxValue, 7 })
                {
                    session.ResetGGUFDecode(); session.PromptChunk = part;
                    async Task<float[]> Step(float[] t)
                    {
                        using var ids = accelerator.Allocate1D(t);
                        return await Read(await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, t.Length }, "input_ids") }), 1);
                    }
                    string what = part == 7 ? "5 slots, prompt in parts of 7" : "5 slots, prompt in one piece";
                    Compare(what, 21, await Step(tokens[..22]));
                    for (int pos = 22; pos < T; pos++) Compare(what, pos, await Step(new[] { tokens[pos] }));
                }
            }
            finally { session.DisableGGUFDecode(); }
        }
        Console.WriteLine($"[gpt-oss tiny] both files, one pass, {(few ? 1 : 3)} decodes, and a pool of 5 slots, rows in {(fp32Rows ? "fp32" : "16 bits")}: largest error {worst:G3}");
    }

    /// <summary>GGUFGraphBuilder.UnusedTensors: nothing to report for the tiny models, and by name every tensor the graph has no place for, here one that goes by a wrong name.</summary>
    [TestMethod]
    public async Task GGUF_TensorsTheGraphDoesNotUse_AreReported() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        List<string> Unused(byte[] file) { var m = GGUFParser.Parse(file); return GGUFGraphBuilder.UnusedTensors(m, GGUFGraphBuilder.BuildGraph(m).Graph); }
        foreach (string file in new[] { "gptoss-tiny.gguf", "gptoss-tiny-ollama.gguf", "qwen4exp-tiny.gguf" })
            if (Unused(await http.GetByteArrayAsync("test-models/" + file)) is { Count: > 0 } none) throw new Exception($"{file}: {string.Join(", ", none)}");
        var bytes = await http.GetByteArrayAsync("test-models/gptoss-tiny.gguf");
        var name = System.Text.Encoding.UTF8.GetBytes("blk.1.attn_q.bias"); int at = bytes.AsSpan().IndexOf(name);
        if (at < 0) throw new Exception("gptoss-tiny.gguf: blk.1.attn_q.bias is not where it was");
        bytes[at + "blk.1.attn_".Length] = (byte)'x';
        var one = Unused(bytes);
        if (one.Count != 1 || one[0] != "blk.1.attn_x.bias") throw new Exception($"reported: {string.Join(", ", one)}");
    });

    /// <summary>GGUFGraphBuilder.RopeScaling: gpt-oss' YaRN table without rounding (OpenAI's config.json) under both names, the rounded one every other model gets, "linear" for Gemma 3's global blocks only, and none without a type.</summary>
    [TestMethod]
    public async Task RopeScaling_YarnAndLinear() => await RunTest(async accelerator =>
    {
        await Task.CompletedTask;   // metadata only
        var saved = GGUFGraphBuilder.YarnTruncate; GGUFGraphBuilder.YarnTruncate = null;
        try
        {
            GGUFModel Model(string arch, string? type, float factor, params (string, object)[] more) => GGUFParser.Parse(BuildMetadataOnlyGGUF(new (string, object)[]
            {
                ("general.architecture", arch), ($"{arch}.block_count", 12u), ($"{arch}.embedding_length", 2880u), ($"{arch}.attention.head_count", 64u), ($"{arch}.attention.head_count_kv", 8u),
                ($"{arch}.attention.key_length", 64u), ($"{arch}.attention.sliding_window", 128u), ($"{arch}.rope.freq_base", 150000f), ($"{arch}.rope.scaling.factor", factor),
            }.Concat(type != null ? new (string, object)[] { ($"{arch}.rope.scaling.type", type) } : Array.Empty<(string, object)>()).Concat(more.Select(m => ($"{arch}.{m.Item1}", m.Item2))).ToArray()));
            GGUFGraphBuilder.LayerAttnConfig Layer(GGUFModel m, int l) => GGUFGraphBuilder.GetLayerAttnConfig(m, l, nHeads: 64, defaultNKV: 8, defaultHeadDim: 45);
            void Table(string what, (float[]? Factors, float Magnitude) got, float[] from7, float magnitude)
            {
                if (got.Factors is not { Length: 32 } f || MathF.Abs(got.Magnitude - magnitude) > 1e-5f) throw new Exception($"{what}: {got.Factors?.Length} factors, magnitude {got.Magnitude}, expected 32 and {magnitude}");
                for (int i = 0; i < 32; i++)
                {
                    float w = i < 7 ? 1f : i - 7 < from7.Length ? from7[i - 7] : 32f;
                    if (MathF.Abs(f[i] - w) > 2e-5f * w) throw new Exception($"{what}: factor {i} is {f[i]}, expected {w}");
                }
            }
            float[] exact = { 1f, 1f, 1.1043f, 1.24775f, 1.43403f, 1.68569f, 2.04449f, 2.59733f, 3.55994f, 5.65625f, 13.7575f, 32f };
            float[] rounded = { 1f, 1f, 1.10727f, 1.24031f, 1.40969f, 1.63265f, 1.93939f, 2.38806f, 3.1068f, 4.44444f, 7.80488f, 32f };
            var original = ("rope.scaling.original_context_length", (object)4096u);
            foreach (var m in new[] { Model("gpt-oss", "yarn", 32f, original), Model("gptoss", null, 32f, original), Model("gptoss", null, 32f, ("rope.scaling.original_context_length", 0u)) })
                foreach (int l in new[] { 0, 1, 10, 11 })
                {
                    var cfg = Layer(m, l);
                    if (cfg.IsGlobal != (l % 2 == 1) || cfg.Window != (l % 2 == 1 ? 0 : 128)) throw new Exception($"{m.Architecture} block {l}: window {cfg.Window}");
                    Table($"{m.Architecture} block {l}", GGUFGraphBuilder.RopeScaling(m, cfg), exact, 1.3465736f);
                }
            var qwen = Model("qwen2", "yarn", 32f, original);
            Table("qwen2 with YaRN", GGUFGraphBuilder.RopeScaling(qwen, Layer(qwen, 0)), rounded, 1.3465736f);
            var gemma = Model("gemma3", "linear", 8f);
            for (int l = 0; l < 12; l++)
            {
                var (f, magnitude) = GGUFGraphBuilder.RopeScaling(gemma, Layer(gemma, l));
                if (magnitude != 1f || (f != null) != (l % 6 == 5) || f?.Any(x => x != 8f) == true) throw new Exception($"gemma3 block {l}: {(f == null ? "no factors" : $"factors from {f[0]}")}, magnitude {magnitude}");
            }
            var none = Model("qwen2", null, 32f);
            if (GGUFGraphBuilder.RopeScaling(none, Layer(none, 0)).Factors != null) throw new Exception("a factor without a type is not a scaling");
        }
        finally { GGUFGraphBuilder.YarnTruncate = saved; }
    });
}
