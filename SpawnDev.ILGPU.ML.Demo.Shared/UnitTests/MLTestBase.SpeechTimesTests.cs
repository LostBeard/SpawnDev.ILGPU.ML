using System.Text;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>When each sentence was said, for subtitles: the rules for Whisper's time tokens, and both pipelines on speech whose times are known because it was put together here.</summary>
public abstract partial class MLTestBase
{
    /// <summary>Each of the rules of Whisper's own decoder, on rows of logits made for it: 10 words, the end at 10, something else at 11 and 12, 101 times from 13 on.</summary>
    [TestMethod]
    public Task SpeechTimes_Whisper_FollowsTheRules()
    {
        const int Eot = 10, Begin = 13;
        int Next(int[] said, float word, params (int Token, float Value)[] rest)
        {
            var row = Enumerable.Repeat(-30f, 104).ToArray(); foreach (var (token, value) in rest) row[token - Eot] = value;
            return WhisperTimes.Next(said, Eot, Begin, 7, word, row);
        }
        void Is(int want, int got, string rule) { if (got != want) throw new Exception($"{rule}: {got}, expected {want}"); }
        int T(int i) => Begin + i;
        Is(T(20), Next([], 9f, (T(20), 1f), (T(80), 5f), (Eot, 8f)), "a time first, within the first second");
        Is(7, Next([T(0)], 1f, (T(20), 9f)), "words behind the time a sentence begins at");
        Is(Eot, Next([T(0)], 1f, (Eot, 2f)), "or the end");
        Is(7, Next([T(0), 3], 5f, (T(20), 2f), (11, 20f)), "a word that is likelier than all times; tokens of other kinds never");
        Is(T(20), Next([T(0), 3], 5f, (T(20), 4.5f), (T(21), 4.5f)), "a time where all of them together are likelier");
        Is(T(30), Next([T(0), 3, 4], 1f, (T(0), 9f), (T(30), 5f)), "a sentence ends after it began");
        Is(T(30), Next([T(0), 3, T(30)], 9f, (T(30), 2f), (T(10), 8f)), "behind an end comes the next begin, at the same moment or later");
        Is(Eot, Next([T(0), 3, T(30)], 9f, (T(30), 2f), (Eot, 4f)), "or the end of the text");
        Is(7, Next([T(0), 3, T(30), T(30)], 1f, (T(40), 9f)), "and behind both, words");
        Is(T(31), Next([T(0), 3, T(30), T(30), 4], 1f, (T(30), 9f), (T(31), 5f)), "the second sentence ends after it began");

        var all = WhisperTimes.Segments([T(2), 3, 4, T(30), T(45), 5, 11, 6, T(100), T(100)], Eot, Begin, 1.9, w => string.Join(' ', w));
        string got = string.Join("; ", all.Select(s => FormattableString.Invariant($"{s.StartTimeSeconds:F2} {s.EndTimeSeconds:F2} {s.Text}"))), want = "0.04 0.60 3 4; 0.90 1.90 5 6";
        if (got != want) throw new Exception($"sentences: {got}, expected {want}");
        all = WhisperTimes.Segments([T(2), 3], Eot, Begin, 1.9, w => string.Join(' ', w));
        if (all.Length != 1 || all[0].EndTimeSeconds != 1.9) throw new Exception("a sentence whose end was not written does not end with the sound");
        return Task.CompletedTask;
    }

    /// <summary>The best of a part of a row and the values behind it, in one read: what the rules ask for.</summary>
    [TestMethod]
    public Task SpeechTimes_TheBestWord_AndTheRest() => RunTest(async accelerator =>
    {
        const int Words = 50257, All = 51865; var rng = new Random(7); var row = Enumerable.Range(0, All).Select(_ => rng.NextSingle() * 20 - 15).ToArray(); row[All - 3] = 99f;
        using var buffer = accelerator.Allocate1D(row); using var argmax = new GpuArgMax(accelerator);
        for (int round = 0; round < 2; round++)
        {
            int n = round == 0 ? Words : 300; var (index, value, rest) = await argmax.ArgMaxWithAsync(buffer.View.SubView(0, All), n, buffer.View.SubView(n, All - n));
            int want = Enumerable.Range(0, n).MaxBy(i => row[i]);
            if (index != want || value != row[want]) throw new Exception($"of {n}: {index} ({value:G9}), expected {want} ({row[want]:G9})");
            if (!rest.AsSpan().SequenceEqual(row.AsSpan(n))) throw new Exception($"the {All - n} values behind them are not the row's");
        }
    });

    // The clip, two seconds of nothing, the clip again: 4 s of "All LibriVox recordings are in the public domain." from 0 and from 6 s on
    private async Task<(float[] Sound, double Second)> TwoSentencesAsync()
    {
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var clip = WavDecoder.DecodeWavFile(await assets.GetByteArrayAsync("test-audio/librivox-public-domain.wav")) ?? throw new Exception("could not decode test-audio/librivox-public-domain.wav");
        return ([.. clip, .. new float[32000], .. clip], clip.Length / 16000.0 + 2);
    }

    /// <summary>A sentence may end <paramref name="late"/> seconds after its last word.</summary>
    private static string CheckTimes(TranscriptionSegment[] said, double second, double late = 0.5)
    {
        string report = string.Join("; ", said.Select(s => FormattableString.Invariant($"{s.StartTimeSeconds:F2} to {s.EndTimeSeconds:F2} s \"{s.Text}\""))); Console.WriteLine("[SpeechTimes] " + report);
        if (said.Length != 2) throw new Exception($"{said.Length} sentences instead of 2: {report}");
        for (int i = 0; i < 2; i++)
        {
            double from = i * second, to = from + second - 2;
            if (!said[i].Text.Contains("recordings are in the public domain", StringComparison.OrdinalIgnoreCase)) throw new Exception($"sentence {i + 1} has other words: {report}");
            if (said[i].StartTimeSeconds < from - 0.3 || said[i].StartTimeSeconds > from + 0.8 || said[i].EndTimeSeconds < to - 1 || said[i].EndTimeSeconds > to + late) throw new Exception(FormattableString.Invariant($"sentence {i + 1} was said between {from:F2} and {to:F2} s: {report}"));
        }
        return report;
    }

    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task Pipeline_Whisper_Timestamps_TwoSentences() => await RunTest(async accelerator =>
    {
        var (sound, second) = await TwoSentencesAsync();
        using var http = CreateHuggingFaceHttpClient(); var hf = new HuggingFaceClient(http); var repo = ModelHub.KnownModels.WhisperTiny;
        Task<Stream> Get(string file) => OpenModelStreamAsync(http, HuggingFaceClient.GetDownloadUrl(repo, file));
        await using var encoderBytes = await Get("onnx/encoder_model.onnx"); await using var mergedBytes = await Get(ModelHub.KnownFiles.OnnxDecoderModelMerged);
        using var encoder = await SessionFromStreamAsync(accelerator, encoderBytes); using var decoder = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, mergedBytes);
        using var pipeline = new SpeechRecognitionPipeline(encoder, decoder, accelerator); pipeline.LoadTokenizer(Encoding.UTF8.GetString(await hf.DownloadFileAsync(repo, "tokenizer.json")));
        if ((await pipeline.TranscribeAsync(sound, 16000)).Segments.Length != 0) throw new Exception("times that nobody asked for");
        pipeline.Timestamps = true;
        var result = await pipeline.TranscribeAsync(sound, 16000); string report = CheckTimes(result.Segments, second, 1.1);      // OpenAI's own program says 0.00 to 5.00 and 6.00 to 11.00 here (Whisper tiny hears the end a second late), and the second is cut where the sound ends
        if (result.Text.Contains("<|") || result.Text.Count(c => c == '.') != 2) throw new Exception($"the text beside the times: {result.Text}");
        return report;
    });

    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Pipeline_Parakeet_Timestamps_TwoSentences() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException($"{accelerator.AcceleratorType}: the 2.4 GB fp32 Parakeet encoder is desktop GPU only");
        var (sound, second) = await TwoSentencesAsync();
        using var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan }; var source = new HttpClientModelSource(http);
        async Task<InferenceSession> Open(string file, string? dataFile = null)
        {
            await using var graph = await source.OpenAsync(ParakeetRepo, file); if (dataFile == null) return await InferenceSession.CreateFromOnnxStreamAsync(accelerator, graph);
            await using var data = await source.OpenAsync(ParakeetRepo, dataFile); return await InferenceSession.CreateFromOnnxStreamAsync(accelerator, graph, externalDataStream: data);
        }
        var pre = await Open("nemo128.onnx"); var enc = await Open("encoder-model.onnx", "encoder-model.onnx.data"); var dec = await Open("decoder_joint-model.onnx"); string vocabulary;
        await using (var v = await source.OpenAsync(ParakeetRepo, "vocab.txt")) using (var reader = new StreamReader(v)) vocabulary = await reader.ReadToEndAsync();
        using var pipeline = new ParakeetTdtPipeline(pre, enc, dec, accelerator, ParakeetTdtPipeline.ParseVocabulary(vocabulary));
        return CheckTimes((await pipeline.TranscribeAsync(sound, 16000)).Segments, second);
    });
}
