using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A measurement, not a gate: decode speed of a model that runs on the graph session (every architecture but qwen2, qwen3 and llama, which have the batch decoder) with a decode step's keys spread over
    /// many groups (<see cref="FusedAttentionKernel.EnableSplitKeys"/>) and without, after a short prompt and after one of about 1,800 tokens, twice in turn. Gemma 3 270M, the AI Chat page's: 18 blocks of
    /// 4 heads of 256 on one K/V head, most of them with a window of 512 keys. WebGPU replays its captured step. Lines start with [GraphDecodeRate].
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task Bench_Gemma3_270M_GraphDecodeRate() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("the split kernels run on WebGPU, OpenCL and CUDA");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var m = await new ModelsHostStreamLoader(http).OpenAsync("ggml-org/gemma-3-270m-it-GGUF", "gemma-3-270m-it-Q8_0.gguf", deselect: false);
        bool keys = FusedAttentionKernel.EnableSplitKeys, prefix = GgufGenerator.EnablePrefixCache;
        var report = new List<string>();
        await using (m.Stream)
            try
            {
                GgufGenerator.EnablePrefixCache = false;
                var gguf = await SpawnDev.ILGPU.ML.GGUF.GGUFParser.ParseHeaderAsync(m.Stream);
                var tok = SentencePieceTokenizer.FromGGUF(gguf)!;
                const string ask = "Write a long story about a lighthouse keeper and a storm.";
                string filler = string.Join(" ", Enumerable.Range(0, 1750).Select(i => new[] { "the", "keeper", "watched", "storm", "light", "over", "grey", "water" }[i % 8])) + "\n\n";
                foreach (bool spread in new[] { false, true, false, true })
                {
                    FusedAttentionKernel.EnableSplitKeys = spread;
                    m.Stream.Seek(0, SeekOrigin.Begin);
                    using var gen = await GgufGenerator.CreateAsync(accelerator, m.Stream, 4096, gguf, engine: GgufEngine.Generator);     // a new one each time: a captured step keeps the kernels it was captured with
                    gen.EnableWebGPUDecodeCapture = true;      // as AI Chat decodes
                    foreach (var (length, text) in new[] { ("short", ask), ("long", filler + ask) })
                    {
                        var (ids, _) = ChatTemplates.BuildChatPrompt(gguf, tok, new List<(string, string)> { ("user", text) }, thinking: false);
                        await gen.GenerateAsync(ids, new GenerationConfig { Strategy = "greedy", MaxNewTokens = 96 }, stopTokenIds: Array.Empty<int>());     // as long as the timed one: compiles all kernels (some only serve from 64 keys on), and captures on WebGPU
                        var r = await gen.GenerateAsync(ids, new GenerationConfig { Strategy = "greedy", MaxNewTokens = 96 }, stopTokenIds: Array.Empty<int>());     // to the end, whatever it writes
                        var s = r.Stats ?? throw new Exception("no statistics");
                        if (s.GeneratedTokens < 32) throw new Exception($"only {s.GeneratedTokens} tokens: too few to time");
                        if (accelerator.AcceleratorType == AcceleratorType.WebGPU && gen.DecodeCaptureInfo == null) throw new Exception("the decode step was not captured: this would time another path than the one that ships");
                        string line = $"{accelerator.AcceleratorType} Gemma 3 270M, {length} prompt ({ids.Length} tokens), keys spread {(spread ? "on " : "off")}: {(s.TotalMs - s.TimeToFirstTokenMs) / (s.GeneratedTokens - 1):F2} ms a token over {s.GeneratedTokens}, first token after {s.TimeToFirstTokenMs:F0} ms";
                        Console.WriteLine($"[GraphDecodeRate] {line}"); report.Add(line);
                    }
                }
            }
            finally { FusedAttentionKernel.EnableSplitKeys = keys; GgufGenerator.EnablePrefixCache = prefix; }
        return string.Join("; ", report);
    });
}
