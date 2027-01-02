using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Qwen3Tts;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The whole pipeline on the real files (cstr's 0.6B CustomVoice Q8_0 and tokenizer-12hz Q8_0): one English line as Vivian, seed 1. Each part is
    /// checked against the reference on its own (tokenizer, talker, embedder, code predictor, codec); this checks they work together. The talker
    /// must end the line with codec_eos well before the frame limit, at a length that fits the line (about 2.2 to 13 s for 14 words), every code
    /// must be in range, and the audio must be frames x 1920 samples with no NaN, a speaking level and no clipping. The same seed twice must give
    /// the same codes; the second run is warm and gives the speed (80 ms of speech per frame is real time).
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "HeavyModel")]
    public async Task Qwen3TtsPipeline_CustomVoice06B_Speaks() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var hub = new ModelsHostStreamLoader(http);
        var talkerSrc = await hub.OpenAsync("cstr/qwen3-tts-0.6b-customvoice-GGUF", "qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf");
        var codecSrc = await hub.OpenAsync("cstr/qwen3-tts-tokenizer-12hz-GGUF", "qwen3-tts-tokenizer-12hz-q8_0.gguf");
        using var talkerStream = talkerSrc.Stream;
        using var codecStream = codecSrc.Stream;
        var load = System.Diagnostics.Stopwatch.StartNew();
        using var tts = await Qwen3TtsPipeline.LoadAsync(accelerator, talkerStream, codecStream, maxPositions: 512);
        double loadS = load.Elapsed.TotalSeconds;
        if (!tts.Speakers.Contains("vivian")) throw new Exception($"no vivian among the speakers: {string.Join(", ", tts.Speakers)}");

        const string line = "Hello! This is Vivian, speaking from SpawnDev's own kernels for the very first time.";
        const int maxFrames = 250, words = 14;
        var codes = await tts.GenerateCodesAsync(line, "vivian", language: "english", seed: 1, maxFrames: maxFrames);
        int frames = codes[0].Length;
        if (codes.Length != tts.Codec.Codebooks) throw new Exception($"{codes.Length} codebooks, the codec reads {tts.Codec.Codebooks}");
        if (codes.Any(c => c.Length != frames)) throw new Exception("the codebooks have different lengths");
        if (frames >= maxFrames) throw new Exception($"no codec_eos in {maxFrames} frames: the talker did not end the line");
        if (frames < words * 2 || frames > words * 12)
            throw new Exception($"{frames} frames ({frames * 0.08:F2} s) for a {words}-word line: outside 2 to 12 frames a word");
        for (int q = 0; q < codes.Length; q++)
            for (int t = 0; t < frames; t++)
                if (codes[q][t] < 0 || codes[q][t] >= tts.Codec.CodebookSize) throw new Exception($"code [{q}][{t}] = {codes[q][t]} is out of range");

        var wav = await tts.Codec.DecodeAsync(codes);
        if (wav.Length != frames * tts.Codec.SamplesPerFrame) throw new Exception($"{wav.Length} samples for {frames} frames of {tts.Codec.SamplesPerFrame}");
        if (wav.Any(float.IsNaN)) throw new Exception("the audio has NaN");
        double rms = Math.Sqrt(wav.Average(v => (double)v * v));
        int clipped = wav.Count(v => MathF.Abs(v) >= 0.999f);
        if (rms < 0.01 || rms > 0.5) throw new Exception($"RMS {rms:F4}: not a speaking level");
        if (clipped > wav.Length / 1000) throw new Exception($"{clipped} of {wav.Length} samples clipped");

        var warm = System.Diagnostics.Stopwatch.StartNew();
        var again = await tts.GenerateCodesAsync(line, "vivian", language: "english", seed: 1, maxFrames: maxFrames);
        double ms = warm.Elapsed.TotalMilliseconds;
        if (again[0].Length != frames || !codes.Zip(again).All(p => p.First.SequenceEqual(p.Second)))
            throw new Exception($"the same seed gave different codes the second time ({again[0].Length} frames, first run {frames})");

        string report = $"{accelerator.AcceleratorType}: {frames} frames ({frames * 0.08:F2} s), RMS {rms:F3}, {clipped} clipped; load {loadS:F1} s, " +
            $"warm codes {ms / frames:F1} ms/frame (RTF {ms / (frames * 80.0):F2})";
        Console.WriteLine($"[Qwen3TtsPipeline] {report}");
        return report;
    });
}
