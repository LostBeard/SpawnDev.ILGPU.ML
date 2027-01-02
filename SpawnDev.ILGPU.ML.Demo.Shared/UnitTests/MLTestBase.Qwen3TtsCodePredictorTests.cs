using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Qwen3Tts;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// One code-predictor frame (<see cref="Qwen3TtsCodePredictor"/>), greedy: from the tiny talker's normed hidden state and a codebook-0 row, the 15
    /// steps' logits (head g over the final norm) and codes equal the reference's (a 2-layer code_pred stack in F32, 15 heads and 15 codec tables of 32
    /// codes in Q8_0; test-models/qwen3tts-tiny-talker.*). F32 K/V. A wrong head, table or feedback order changes the codes.
    /// </summary>
    [TestMethod]
    public async Task Qwen3TtsCodePredictor_TinyFrame_MatchesReference() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen3tts-tiny-talker.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3tts-tiny-talker.expected.json")).RootElement;
        float[] Floats(string name) => expected.GetProperty(name).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        int vocab = expected.GetProperty("cp_vocab").GetInt32();
        var wantCodes = expected.GetProperty("cp_codes").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var wantLogits = Floats("cp_logits");

        using var stream = new MemoryStream(bytes, writable: false);
        using var cp = await Qwen3TtsCodePredictor.LoadAsync(accelerator, stream, kvPrecision: KVCachePrecision.F32);
        if (cp.Groups != wantCodes.Length || cp.Vocab != vocab) throw new Exception($"code predictor: {cp.Groups} groups of {cp.Vocab}, want {wantCodes.Length} of {vocab}");
        using var hidden = accelerator.Allocate1D(Floats("cp_hidden"));
        using var code0 = accelerator.Allocate1D(Floats("cp_code0_row"));
        var seen = new float[cp.Groups][];
        var codes = await cp.PredictAsync(hidden.View, code0.View, (logits, step) =>
        {
            seen[step] = logits;
            return Array.IndexOf(logits, logits.Max());
        });
        float worst = 0;
        for (int g = 0; g < cp.Groups; g++)
        {
            var want = wantLogits.AsSpan(g * vocab, vocab).ToArray();
            AssertClose(want, seen[g], 1e-4f, $"[step {g} (codebook {g + 1}) logits] ");
            worst = Math.Max(worst, want.Select((v, i) => MathF.Abs(v - seen[g][i])).Max());
        }
        if (!codes.SequenceEqual(wantCodes)) throw new Exception($"codes [{string.Join(",", codes)}], reference [{string.Join(",", wantCodes)}]");
        Console.WriteLine($"[Qwen3TtsCodePredictor] 15 greedy steps: codes equal the reference ({string.Join(",", codes)}), logits max error {worst:G3}");
        return $"15/15 codes, logits {worst:G3}";
    });
}
