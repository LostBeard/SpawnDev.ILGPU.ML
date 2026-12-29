using System.Text.Json;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Qwen3Tts;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The speech-tokenizer decoder (<see cref="Qwen3TtsCodec"/>): 16 codebooks × 10 frames of codes → the waveform equals the reference's (QwenTtsPort's
    /// CodecDecoder, 54 dB against Qwen's ONNX on the real weights). Tiny random weights in cstr's tokenizer layout (test-models/qwen3tts-tiny-codec.*): the
    /// real structure (split RVQ, causal convs, a 2-layer windowed transformer whose 4-frame window is shorter than the 10 frames, two ×2 transposed convs +
    /// ConvNeXt, two Snake blocks at rates 2 and 3 with dilated residual units), 24 samples per frame, none of them at the clamp. Linear layers Q8_0.
    /// </summary>
    [TestMethod]
    public async Task Qwen3TtsCodec_TinyDecode_MatchesReference() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen3tts-tiny-codec.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3tts-tiny-codec.expected.json")).RootElement;
        int Q = expected.GetProperty("codebooks").GetInt32(), T = expected.GetProperty("frames").GetInt32(), spf = expected.GetProperty("samples_per_frame").GetInt32();
        var flat = expected.GetProperty("codes").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var codes = Enumerable.Range(0, Q).Select(q => flat.AsSpan(q * T, T).ToArray()).ToArray();
        var want = expected.GetProperty("wav").EnumerateArray().Select(v => v.GetSingle()).ToArray();

        using var stream = new MemoryStream(bytes, writable: false);
        using var codec = await Qwen3TtsCodec.LoadAsync(accelerator, stream);
        if (codec.Codebooks != Q || codec.SamplesPerFrame != spf)
            throw new Exception($"codec: {codec.Codebooks} codebooks, {codec.SamplesPerFrame} samples per frame; the fixture has {Q} and {spf}");
        var wav = await codec.DecodeAsync(codes);
        if (wav.Length != want.Length) throw new Exception($"{wav.Length} samples, the reference gave {want.Length}");
        AssertClose(want, wav, 1e-4f, "[waveform] ");
        float err = want.Select((v, i) => MathF.Abs(v - wav[i])).Max();
        Console.WriteLine($"[Qwen3TtsCodec] {T} frames -> {wav.Length} samples, max error {err:G3} (max |x| {want.Max(MathF.Abs):G3})");
        return $"{wav.Length} samples, max error {err:G3}";
    });

    /// <summary>
    /// The real decoder: cstr's qwen3-tts-tokenizer-12hz GGUF (F16 convolutions, Q8_0 linears) on 96 frames of seeded random codes (more than the 72-frame
    /// attention window) against the reference decoder run on the SAME numbers (cstr's tensors dequantized and rewritten in the reference's layout;
    /// test-models/qwen3tts-codec-12hz.expected.bin: int 16, int 96, the codes [q][t], then 184,320 floats). (sakasegawa's Q8_0 conversion of the same model
    /// decodes 28 dB away from cstr's: the files differ, not the code). Also times a second, warm decode: speech is 12.5 frames a second, so
    /// 96 frames are 7.68 s of audio.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task Qwen3TtsCodec_Tokenizer12Hz_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bin = await http.GetByteArrayAsync("test-models/qwen3tts-codec-12hz.expected.bin");
        int Q = BitConverter.ToInt32(bin, 0), T = BitConverter.ToInt32(bin, 4);
        var codes = Enumerable.Range(0, Q).Select(q => Enumerable.Range(0, T).Select(t => BitConverter.ToInt32(bin, 8 + 4 * (q * T + t))).ToArray()).ToArray();
        int wavAt = 8 + 4 * Q * T;
        var want = new float[(bin.Length - wavAt) / 4];
        Buffer.BlockCopy(bin, wavAt, want, 0, want.Length * 4);

        var hub = new ModelsHostStreamLoader(http);
        var src = await hub.OpenAsync("cstr/qwen3-tts-tokenizer-12hz-GGUF", "qwen3-tts-tokenizer-12hz-q8_0.gguf");
        using var stream = src.Stream;
        var load = System.Diagnostics.Stopwatch.StartNew();
        using var codec = await Qwen3TtsCodec.LoadAsync(accelerator, stream);
        double loadS = load.Elapsed.TotalSeconds;
        if (codec.Codebooks != Q || codec.SamplesPerFrame * T != want.Length)
            throw new Exception($"codec: {codec.Codebooks} codebooks × {codec.SamplesPerFrame} samples per frame; the reference has {Q} and {want.Length / T}");
        var wav = await codec.DecodeAsync(codes);
        var warm = System.Diagnostics.Stopwatch.StartNew();
        var again = await codec.DecodeAsync(codes);
        double ms = warm.Elapsed.TotalMilliseconds;

        float err = 0; double sig = 0, noise = 0;
        for (int i = 0; i < want.Length; i++) { float d = wav[i] - want[i]; err = MathF.Max(err, MathF.Abs(d)); sig += want[i] * (double)want[i]; noise += d * (double)d; }
        double snr = 10 * Math.Log10(sig / Math.Max(noise, 1e-30));
        float rerun = wav.Select((v, i) => MathF.Abs(v - again[i])).Max();
        Console.WriteLine($"[Qwen3TtsCodec] real 12 Hz decoder: {T} frames -> {wav.Length} samples, max error {err:G3}, SNR {snr:F1} dB vs the reference; " +
            $"load {loadS:F1} s, warm decode {ms:F0} ms ({T * 80.0 / ms:F1}x real time), second run differs by {rerun:G3}");
        AssertClose(want, wav, 2e-3f, "[waveform] ");
        return $"max error {err:G3}, {snr:F1} dB, {T * 80.0 / ms:F1}x real time";
    });
}
