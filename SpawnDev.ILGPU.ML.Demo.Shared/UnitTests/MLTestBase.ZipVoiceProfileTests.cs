using System.Text;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A measurement, not a gate: which nodes one ZipVoice synthesis spends its time in (a sync after every node; of the decoder's steps the last one counts), by
    /// operator and the 25 slowest with their shapes. Written for WebGL (2026-12-17: 87 s for 3 s of speech, the decoder 95% of it; WebGPU 5 s).
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel,WasmHeavy")]
    public async Task<string> Profile_ZipVoice_SlowestNodes() => await RunTest(async accelerator =>
    {
        RequireShippableTtsBackend(accelerator);
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var reference = WavDecoder.DecodeWavFile(await assets.GetByteArrayAsync("test-audio/librivox-public-domain.wav")) ?? throw new Exception("no reference voice");
        using var http = CreateHuggingFaceHttpClient();
        Task<byte[]> Get(string url) => InferenceSession.DownloadBytesChunkedAsync(http, url);
        var tokenizer = ZipVoiceTokenizer.CreateFromTokens(Encoding.UTF8.GetString(await Get(HuggingFaceClient.GetDownloadUrl(ZipVoiceRepo, "zipvoice_distill/tokens.txt"))));
        await using var encoder = await OpenModelStreamAsync(http, HuggingFaceClient.GetDownloadUrl(ZipVoiceRepo, "zipvoice_distill/text_encoder_int8.onnx"));
        await using var decoder = await OpenModelStreamAsync(http, HuggingFaceClient.GetDownloadUrl(ZipVoiceRepo, "zipvoice_distill/fm_decoder_int8.onnx"));
        await using var vocoder = await OpenModelStreamAsync(http, ArchiveMemberUrl(VocoderArchive, VocoderMember));
        using var graphs = await ZipVoiceGraphsFromStreamsAsync(accelerator, encoder, decoder, vocoder);
        using var pipeline = new ZipVoicePipeline(graphs) { NoiseSeed = 20260903 };
        const string line = "Paint the sockets in the wall dull green.";
        var plain = System.Diagnostics.Stopwatch.StartNew();
        await pipeline.SpeakAsync(line, LibrivoxTranscript, reference, 16000, tokenizer);
        plain.Stop();
        bool was = GraphExecutor.PerOpSync;
        try
        {
            GraphExecutor.PerOpSync = true; GraphExecutor.CapturedNodeTimingsMs = new();
            await pipeline.SpeakAsync(line, LibrivoxTranscript, reference, 16000, tokenizer);
            var ms = GraphExecutor.CapturedNodeTimingsMs; GraphExecutor.CapturedNodeTimingsMs = null; GraphExecutor.PerOpSync = was;
            GraphExecutor.CapturedNodeInfo = new(); GraphExecutor.CapturedOutputs = new();
            static string Op(string key) => key.Split('_') is { Length: > 1 } p ? p[1] : key;
            string ops = string.Join("  ", ms.GroupBy(k => Op(k.Key)).OrderByDescending(g => g.Sum(k => k.Value)).Take(16).Select(g => $"{g.Key}={g.Sum(k => k.Value):F0}ms/{g.Count()}"));
            string nodes = string.Join("\n", ms.OrderByDescending(k => k.Value).Take(25).Select(k => $"  {k.Value,8:F0} ms  {k.Key}"));
            return $"{accelerator.AcceleratorType}: the first synthesis {plain.ElapsedMilliseconds} ms; {ms.Count} nodes, {ms.Values.Sum():F0} ms with a sync each\nBY OP: {ops}\n{nodes}";
        }
        finally { GraphExecutor.PerOpSync = was; GraphExecutor.CapturedNodeTimingsMs = null; GraphExecutor.CapturedNodeInfo = null; GraphExecutor.CapturedOutputs = null; }
    });
}
