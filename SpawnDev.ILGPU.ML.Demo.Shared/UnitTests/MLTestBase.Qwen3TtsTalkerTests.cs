using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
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

    /// <summary>
    /// The talker generating frame by frame: <c>inputs_embeds</c> through <see cref="InferenceSession.RunDecodeStepAsync"/> with a K/V cache, a
    /// 3-row prefill and then one row at a time. Attention is causal, so each step's last-position logits must equal that row of the full prefill
    /// above (the same fixture). F32 K/V, so the cache adds no rounding of its own.
    /// </summary>
    [TestMethod]
    public async Task Qwen3TtsTalker_TinyDecodeSteps_MatchPrefill() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen3tts-tiny-talker.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3tts-tiny-talker.expected.json")).RootElement;
        int seq = expected.GetProperty("seq").GetInt32(), hidden = expected.GetProperty("hidden").GetInt32(), vocab = expected.GetProperty("vocab").GetInt32();
        float[] Floats(string name) => expected.GetProperty(name).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var want = Floats("logits");

        using var stream = new MemoryStream(bytes, writable: false);
        var view = Qwen3TtsGguf.TalkerView(await GGUFParser.ParseHeaderAsync(stream));
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, acceptInputsEmbeds: true, parsedHeader: view, lastPositionLogits: true);
        using var cache = GGUFDecodeKVCache.ForModel(accelerator, view, maxSeqLen: 16, KVCachePrecision.F32);
        session.EnableGGUFDecode(cache);
        try
        {
            using var x = accelerator.Allocate1D(Floats("inputs_embeds"));
            float worst = 0;
            foreach (var (from, rows) in new[] { (0, 3), (3, 1), (4, 1) })
            {
                var outputs = await session.RunDecodeStepAsync(new Dictionary<string, Tensor>
                {
                    ["inputs_embeds"] = new Tensor(x.View.SubView(from * hidden, rows * hidden), new[] { 1, rows, hidden }, "inputs_embeds"),
                });
                var logits = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
                int last = from + rows - 1;
                worst = Math.Max(worst, await AssertCloseGpu(accelerator, logits.Data.SubView(0, vocab), want.AsSpan(last * vocab, vocab).ToArray(), 1e-4f,
                    $"[decode step of {rows} row(s) at {from}, logits of row {last}] "));
            }
            if (session.DecodePastLen != seq) throw new Exception($"the cursor is at {session.DecodePastLen} after {seq} rows");
            Console.WriteLine($"[Qwen3TtsTalker] prefill 3 + 2 decode steps match the full prefill, max error {worst:G3}");
            return $"prefill 3 + 2 decode steps, max error {worst:G3}";
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// What the real talker costs per frame (cstr's 0.6B CustomVoice, Q8_0, 28 layers x 1024): a 32-row prefill, then 64 single-row decode steps
    /// after 4 warm-up steps, each step's codec logits read back to the host as a pipeline must (it samples codebook 0 from them). Speech runs at
    /// 12.5 frames a second, so real time leaves 80 ms per frame for the talker, the code predictor and the codec together. The rows are random:
    /// the time does not depend on them. F16 K/V, the default.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel,Benchmark")]
    public async Task Qwen3TtsTalker_CustomVoice06B_DecodeSpeed() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var hub = new ModelsHostStreamLoader(http);
        var src = await hub.OpenAsync("cstr/qwen3-tts-0.6b-customvoice-GGUF", "qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf");
        using var stream = src.Stream;
        var view = Qwen3TtsGguf.TalkerView(await GGUFParser.ParseHeaderAsync(stream));
        var load = System.Diagnostics.Stopwatch.StartNew();
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, acceptInputsEmbeds: true, parsedHeader: view, lastPositionLogits: true);
        load.Stop();
        int hidden = (int)view.EmbeddingLength, vocab = (int)view.VocabSize;
        const int prompt = 32, warm = 4, steps = 64;
        using var cache = GGUFDecodeKVCache.ForModel(accelerator, view, maxSeqLen: 256);
        session.EnableGGUFDecode(cache);
        try
        {
            var rng = new Random(1);
            var rows = new float[(prompt + warm + steps) * hidden];
            for (int i = 0; i < rows.Length; i++) rows[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
            using var x = accelerator.Allocate1D(rows);
            async Task<float[]> Step(int from, int n)
            {
                var outputs = await session.RunDecodeStepAsync(new Dictionary<string, Tensor>
                {
                    ["inputs_embeds"] = new Tensor(x.View.SubView(from * hidden, n * hidden), new[] { 1, n, hidden }, "inputs_embeds"),
                });
                var logits = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
                return await SpawnDev.ILGPU.SpawnDevContextExtensions.CopyToHostAsync<float>(logits.Data.SubView(0, vocab));
            }
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var first = await Step(0, prompt);
            double prefillMs = sw.Elapsed.TotalMilliseconds;
            if (first.Any(float.IsNaN)) throw new Exception("the prefill's logits have NaN");
            for (int i = 0; i < warm; i++) await Step(prompt + i, 1);
            sw.Restart();
            for (int i = 0; i < steps; i++) await Step(prompt + warm + i, 1);
            double perStep = sw.Elapsed.TotalMilliseconds / steps;
            string report = $"{accelerator.AcceleratorType}: load {load.Elapsed.TotalSeconds:F1} s, prefill {prompt} rows {prefillMs:F0} ms, decode {perStep:F1} ms/frame " +
                $"({80 / perStep:F1}x real time for the talker alone)";
            Console.WriteLine($"[Qwen3TtsTalker] {report}");
            return report;
        }
        finally { session.DisableGGUFDecode(); }
    });
}
