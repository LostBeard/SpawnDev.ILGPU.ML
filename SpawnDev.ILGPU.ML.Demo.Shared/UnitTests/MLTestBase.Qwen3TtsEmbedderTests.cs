using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Qwen3Tts;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The talker's input rows on the device (<see cref="Qwen3TtsEmbedder"/>): projected text rows (Q8_0 text table 40 x 96 through a Q8_0 projection
    /// 96 -> 128 -> 64 with biases) and codec rows (Q8_0 48 x 64), from test-models/qwen3tts-tiny-talker.gguf. The widths all differ, so a text row
    /// read as wide as the talker (the bug the reference had on the 0.6B until 2026-12-28) cannot pass. Expected rows: QwenTtsPort's TalkerModel over
    /// the dequantized file.
    /// </summary>
    [TestMethod]
    public async Task Qwen3TtsEmbedder_TinyRows_MatchReference() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen3tts-tiny-talker.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3tts-tiny-talker.expected.json")).RootElement;
        int hidden = expected.GetProperty("hidden").GetInt32();
        float[] Floats(string name) => expected.GetProperty(name).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        float[] Ids(string name) => expected.GetProperty(name).EnumerateArray().Select(v => (float)v.GetInt32()).ToArray();

        using var stream = new MemoryStream(bytes, writable: false);
        using var embedder = await Qwen3TtsEmbedder.LoadAsync(accelerator, stream);
        if (embedder.Hidden != hidden || embedder.TextHidden != expected.GetProperty("text_hidden").GetInt32())
            throw new Exception($"embedder widths: hidden {embedder.Hidden}, text {embedder.TextHidden}");

        var textIds = Ids("text_ids"); var codecIds = Ids("codec_ids");
        using var tIds = accelerator.Allocate1D(textIds);
        using var cIds = accelerator.Allocate1D(codecIds);
        using var tOut = accelerator.Allocate1D<float>(textIds.Length * hidden);
        using var cOut = accelerator.Allocate1D<float>(codecIds.Length * hidden);
        embedder.TextRows(tIds.View, textIds.Length, tOut.View);
        embedder.CodecRows(cIds.View, codecIds.Length, cOut.View);
        float et = await AssertCloseGpu(accelerator, tOut.View, Floats("text_rows"), 1e-4f, "[text rows] ");
        float ec = await AssertCloseGpu(accelerator, cOut.View, Floats("codec_rows"), 1e-5f, "[codec rows] ");
        Console.WriteLine($"[Qwen3TtsEmbedder] {textIds.Length} text rows (96 -> 128 -> 64) max error {et:G3}, {codecIds.Length} codec rows max error {ec:G3}");
        return $"text {et:G3}, codec {ec:G3}";
    });
}
