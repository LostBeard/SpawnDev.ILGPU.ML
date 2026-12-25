using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// The keys and values an ONNX decoder keeps from token to token (Pipelines/DecoderPast.cs, TextGenerationPipeline). The tiny GPT-2 models and ONNX Runtime's tokens and
// logits come from tools/gen_tiny_gpt2_merged.py: one that counts positions from the length of its past, one that is given them, and a decoder with a past alone.
public abstract partial class MLTestBase
{
    private static readonly string[] TinyDecoders = { "tiny_merged", "tiny_merged_positions", "tiny_past" };

    private sealed record TinyCase(int[] Prompt, int[] Tokens, float[][] Logits);

    private static async Task<TinyCase[]> TinyDecoderCases(HttpClient http)
    {
        using var doc = JsonDocument.Parse(await http.GetStringAsync("references/gpt2/tiny_merged.json"));
        return doc.RootElement.GetProperty("cases").EnumerateArray().Select(c => new TinyCase(
            c.GetProperty("prompt").EnumerateArray().Select(x => x.GetInt32()).ToArray(), c.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
            c.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(x => x.GetSingle()).ToArray()).ToArray())).ToArray();
    }

    private static async Task ExpectLogits(ArrayView1D<float, Stride1D.Dense> got, float[] want, Accelerator accelerator, string what)
    {
        using var copy = accelerator.Allocate1D<float>(got.Length); copy.View.CopyFrom(got);
        var g = await copy.CopyToHostAsync<float>(0, got.Length);
        if (g.Length != want.Length) throw new Exception($"{what}: {g.Length} logits, want {want.Length}");
        for (int i = 0; i < g.Length; i++)
            if (!(MathF.Abs(g[i] - want[i]) < 5e-3f)) throw new Exception($"{what}: logit {i} is {g[i]}, ONNX Runtime gives {want[i]}");
    }

    /// <summary>
    /// Every token's logits are ONNX Runtime's, with a past of a fixed size and with one that grows, for each kind of export; and with the fixed size no token after
    /// the first compiles the graph again. The first case repeats a token six times: a value that was the same in two steps must not be taken for a constant.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task TextGen_Past_LogitsMatchOnnxRuntime() => await RunTest(accelerator => PastLogits(accelerator, optimize: false));

    /// <summary>The same with the graph optimizer, which fuses the layer norms, the GELU and the attention's products.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task TextGen_Past_LogitsMatchOnnxRuntime_Optimized() => await RunTest(accelerator => PastLogits(accelerator, optimize: true));

    private async Task PastLogits(Accelerator accelerator, bool optimize)
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var cases = await TinyDecoderCases(http);
        foreach (var name in TinyDecoders)
        {
            var bytes = await http.GetByteArrayAsync($"references/gpt2/{name}.onnx");
            foreach (bool growing in new[] { false, true })
            {
                using var session = InferenceSession.CreateFromFile(accelerator, bytes, enableOptimization: optimize);
                session.OutputsLiveUntilNextRun = true; session.CacheShapeReadbacks = true;
                using var past = DecoderPast.For(session, accelerator, growing) ?? throw new Exception($"{name}: no decoder with a past?");
                if (past.MaxLength != 80) throw new Exception($"{name}: {past.MaxLength} positions, want 80");
                foreach (var c in growing ? cases.Skip(1).Take(1) : cases)
                {
                    int steps = growing ? 6 : c.Tokens.Length, compiled = 0;
                    past.Begin(c.Prompt.Length + c.Tokens.Length);
                    for (int s = 0; s < steps; s++)
                    {
                        var logits = await past.ReadAsync(s == 0 ? c.Prompt : new[] { c.Tokens[s - 1] });
                        if (s > 1 && session.LastRecompileMs > 0) compiled++;
                        await ExpectLogits(logits, c.Logits[s], accelerator, $"{name}{(growing ? ", growing" : "")}, prompt of {c.Prompt.Length}, step {s}");
                    }
                    if (!growing && compiled > 0) throw new Exception($"{name}, prompt of {c.Prompt.Length}: the graph was compiled again in {compiled} of {steps - 2} steps");
                }
            }
        }
    }

    /// <summary>A text read in pieces, and one that goes on to the last position, give what one run over the whole text gives.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task TextGen_Past_InPieces_AndToTheEnd() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var c = (await TinyDecoderCases(http))[2];
        foreach (var name in new[] { "tiny_merged", "tiny_past" })
        {
            using var session = InferenceSession.CreateFromFile(accelerator, await http.GetByteArrayAsync($"references/gpt2/{name}.onnx"), enableOptimization: false);
            session.OutputsLiveUntilNextRun = true;
            using var past = DecoderPast.For(session, accelerator)!;
            past.Begin(50);                                                       // 64 rows: a second piece may have 80 - 64 = 16 tokens
            await past.ReadAsync(c.Prompt.Take(20).ToArray());
            await ExpectLogits(await past.ReadAsync(c.Prompt.Skip(20).ToArray()), c.Logits[0], accelerator, $"{name}: 20 tokens and then 17");
            if (past.Length != 37) throw new Exception($"{past.Length} tokens read, want 37");
            bool refused = false; try { await past.ReadAsync(new int[64 - 37 + 1]); } catch (InvalidOperationException) { refused = true; }
            if (!refused || past.Length != 37) throw new Exception($"28 tokens where there is room for 27: refused {refused}, {past.Length} tokens read");

            // to the end: token for token what the growing past gives, and not one too many
            using var pipeline = new TextGenerationPipeline(session, accelerator);
            var all = await pipeline.GenerateAsync(c.Prompt, maxNewTokens: 100);
            if (!pipeline.KeepsPast || all.GeneratedTokenCount != 80 - 37) throw new Exception($"{all.GeneratedTokenCount} tokens (past kept: {pipeline.KeepsPast}), want {80 - 37}");
            past.Begin(80); var text = c.Prompt.Concat(all.GeneratedTokenIds).ToArray();
            var last = await past.ReadAsync(text.Take(79).ToArray());              // the whole text in one run
            using var argmax = new Kernels.GpuArgMax(accelerator);
            int best = await argmax.ArgMaxAsync(last, (int)last.Length);
            if (best != text[79]) throw new Exception($"the last token is {text[79]} step by step and {best} in one run");
        }
    });

    /// <summary>The pipeline gives ONNX Runtime's tokens, prompt after prompt on one session, and drawing with a seed gives the same text with a fixed and a growing past.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task TextGen_Past_PipelineMatchesOnnxRuntime() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var cases = await TinyDecoderCases(http); var bytes = await http.GetByteArrayAsync("references/gpt2/tiny_merged.onnx");
        using var pipeline = new TextGenerationPipeline(InferenceSession.CreateFromFile(accelerator, bytes, enableOptimization: false), accelerator);
        foreach (var c in cases.Concat(cases.Take(2)))
        {
            var r = await pipeline.GenerateAsync(c.Prompt, maxNewTokens: 30);
            if (!r.GeneratedTokenIds.SequenceEqual(c.Tokens)) throw new Exception($"prompt of {c.Prompt.Length}: [{string.Join(",", r.GeneratedTokenIds)}], ONNX Runtime gives [{string.Join(",", c.Tokens)}]");
        }
        var draw = new Preprocessing.GenerationConfig { Strategy = "top_p", TopP = 0.95f, Temperature = 1.2f, RepetitionPenalty = 1.2f, Seed = 5 };
        using var growing = new TextGenerationPipeline(InferenceSession.CreateFromFile(accelerator, bytes, enableOptimization: false), accelerator) { GrowingPast = true };
        var a = await pipeline.GenerateAsync(cases[1].Prompt, 8, draw); var b = await growing.GenerateAsync(cases[1].Prompt, 8, draw);
        if (!a.GeneratedTokenIds.SequenceEqual(b.GeneratedTokenIds)) throw new Exception($"drawn: [{string.Join(",", a.GeneratedTokenIds)}] with a fixed past, [{string.Join(",", b.GeneratedTokenIds)}] with a growing one");
        if (a.GeneratedTokenIds.SequenceEqual(cases[1].Tokens.Take(8))) throw new Exception("drawing gave the greedy text");
    });

    /// <summary>DistilGPT-2 as /text-gen loads it: ONNX Runtime's greedy tokens with the past and without, and what a token costs.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task<string> TextGen_Past_DistilGPT2() => await RunTestWithResult(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var doc = JsonDocument.Parse(await http.GetStringAsync("references/gpt2/distilgpt2_greedy.json"));
        var prompt = doc.RootElement.GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var want = doc.RootElement.GetProperty("generated_ids").EnumerateArray().Select(e => e.GetInt32()).Skip(prompt.Length).ToArray();
        var report = new List<string>();
        await using var file = await OpenModelStreamAsync(http, HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "onnx/decoder_model_merged.onnx"));
        foreach (bool optimize in new[] { true, false })
        {
            file.Position = 0;
            using var session = await SessionFromStreamAsync(accelerator, file, enableOptimization: optimize);
            foreach (bool? growing in optimize ? new bool?[] { null } : new bool?[] { null, true, false })
            {
                var pipeline = new TextGenerationPipeline(session, accelerator) { GrowingPast = growing };      // not disposed: the session goes on
                int n = growing == false ? 4 : want.Length;
                for (int again = 0; again < 2; again++)
                {
                    var r = await pipeline.GenerateAsync(prompt, growing == null && again == 1 ? 100 : n);
                    if (!r.GeneratedTokenIds.Take(n).SequenceEqual(want.Take(n))) throw new Exception($"growing: {growing}: [{string.Join(",", r.GeneratedTokenIds)}], ONNX Runtime gives [{string.Join(",", want)}]");
                    report.Add($"{(optimize ? "optimized, " : "")}{(growing == null ? "fixed past" : growing == true ? "growing past" : "no past")}: {r.GeneratedTokenCount} tokens, {r.InferenceTimeMs / r.GeneratedTokenCount:F0} ms each; {pipeline.StepTimings[^1]}");
                }
            }
        }
        return string.Join("\n", report);
    });
}
