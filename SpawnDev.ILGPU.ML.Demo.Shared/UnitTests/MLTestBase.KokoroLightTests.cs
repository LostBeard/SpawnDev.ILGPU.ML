using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The regular gate speaks: /tts's own path (the hub's JS stream, no model bytes in .NET), one short sentence, on its default backend. Every other test that
    /// runs Kokoro is HeavyModel, so no release gate ran one (2026-12-16: Text to Speech turned out to fail on every Mac).
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Pipeline_Kokoro_SpeaksOneSentence_AsTheDemoDoes() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("the /tts page's default backend (WebGPU)");
        var js = SpawnDev.SpawnJS.SpawnJSRuntime.Instance;
        var http = GetHttpClient();
        if (js == null || !js.IsBrowser || http == null) throw new UnsupportedTestException("a browser test");
        var voice = KokoroVoicePack.FromBytes("af_heart", await http.GetByteArrayAsync($"{KokoroModelsBase}/voices/af_heart.bin"));
        using var hub = new Hub.ModelHub(js);
        await using var stream = await hub.OpenStreamAsync(KokoroVoicePack.VoiceRepoId, "onnx/model.onnx");
        if (stream == null) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var pipeline = await KokoroPipeline.CreateFromStreamAsync(accelerator, stream);
        var audio = await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice);
        float peak = audio.Samples.Length == 0 ? 0 : audio.Samples.Max(MathF.Abs);
        double seconds = audio.Samples.Length / (double)audio.SampleRate;
        Console.WriteLine($"[Kokoro] light: {seconds:F2} s of speech, peak {peak:F3}");
        if (seconds < 0.5 || !(peak is > 0.05f and <= 2f)) throw new Exception($"Kokoro spoke {seconds:F2} s with a peak of {peak:F4}");
    });
}
