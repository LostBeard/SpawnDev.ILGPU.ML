using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Qwen3Tts;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The Qwen3-TTS talker through <see cref="Qwen3TtsGguf.TalkerView"/> and the qwen3 graph with <c>inputs_embeds</c>: one prefill of 5 rows
    /// gives the codec-head logits of every position. test-models/qwen3tts-tiny-talker.gguf is a tiny talker with random weights in cstr's layout
    /// (2 layers, hidden 64, 4 query / 2 KV heads of 32, so heads × head_dim is not the hidden size, as in the real 16 × 128 vs 1024; FFN 96;
    /// codec head 48). The expected logits are from QwenTtsPort's plain-C# reference talker (fp32), which matched the official model's ONNX
    /// export on the real weights; the generator is QwenTtsPort's "fixture-talker" command.
    /// </summary>
    [TestMethod]
    public async Task Qwen3TtsTalker_TinyPrefill_MatchesReference() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen3tts-tiny-talker.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3tts-tiny-talker.expected.json")).RootElement;
        int seq = expected.GetProperty("seq").GetInt32(), hidden = expected.GetProperty("hidden").GetInt32(), vocab = expected.GetProperty("vocab").GetInt32();
        float[] Floats(string name) => expected.GetProperty(name).EnumerateArray().Select(v => v.GetSingle()).ToArray();

        using var stream = new MemoryStream(bytes, writable: false);
        var view = Qwen3TtsGguf.TalkerView(await GGUFParser.ParseHeaderAsync(stream));
        if (view.EmbeddingLength != hidden || view.VocabSize != vocab || view.BlockCount != 2)
            throw new Exception($"talker view: hidden {view.EmbeddingLength}, vocab {view.VocabSize}, {view.BlockCount} layers; want {hidden}, {vocab}, 2");
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, acceptInputsEmbeds: true, parsedHeader: view, lastPositionLogits: false);

        using var x = accelerator.Allocate1D(Floats("inputs_embeds"));
        var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["inputs_embeds"] = new Tensor(x.View, new[] { 1, seq, hidden }, "inputs_embeds") });
        var logits = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
        float err = await AssertCloseGpu(accelerator, logits.Data.SubView(0, seq * vocab), Floats("logits"), 1e-4f, "[tiny talker prefill] ");
        Console.WriteLine($"[Qwen3TtsTalker] {seq} positions x {vocab} codec logits, max error {err:G3}");
        return $"{seq} positions x {vocab} codec logits, max error {err:G3}";
    });
}
