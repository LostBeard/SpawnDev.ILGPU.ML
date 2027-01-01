using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>Qwen3 4B (Q4_K_M, 2.5 GB) in a browser: the norms of the q and k heads in the launch that turns and stores them (<see cref="GgufBatchDecoder.JoinNorms"/>) and in one of their own give the same greedy answers, token by token. Lines start with [JoinNorms 4B].</summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task<string> Qwen3_4B_JoinNorms_SameAnswers() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("a real model in a browser: WebGPU");
        var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-bench-e2b" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var hub = new HubModelSource(cache, GetHttpClient()); var (prefix, budget) = (GgufGenerator.EnablePrefixCache, accelerator.DeviceMemoryBudgetBytes); int tokens = 0;
        try
        {
            GgufGenerator.EnablePrefixCache = false; accelerator.DeviceMemoryBudgetBytes ??= 9L << 30;
            using var g = await GgufGenerator.CreateAsync(accelerator, await hub.OpenGgufAsync("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"), 2048, ownsStream: true, drafts: false); await g.RestOfTheLoad;
            var dec = g.BatchDecoder ?? throw new Exception($"no batch decoder but {g.Engine}"); if (!dec.JoinNorms) throw new Exception("JoinNorms is off by default");
            foreach (string ask in new[] { "Why is the sky blue? Answer in three sentences.", "Name ten rivers in Europe with their length in kilometres.", "Write a C# method that reverses a linked list, with a short explanation." })
            {
                var (ids, stops) = ChatTemplates.BuildChatPrompt(g.Gguf, g.Tokenizer, new[] { ("user", ask) }, thinking: false); int[]? first = null;
                foreach (bool join in new[] { true, false, true })
                {
                    dec.JoinNorms = !join; dec.JoinNorms = join; /* a change drops the recorded step: a replayed one issues no launches to count */ long before = dec.JoinedNorms; var r = await g.GenerateAsync(ids, new GenerationConfig { MaxNewTokens = 200, Strategy = "greedy" }, stopTokenIds: stops); var got = r.GeneratedTokenIds; long ran = dec.JoinedNorms - before;
                    Console.WriteLine($"[JoinNorms 4B] {(join ? "joined" : "apart")}: {got.Length} tokens, {r.Stats!.DecodeTokensPerSecond:F1} a second, joined launches issued {ran}: {g.Tokenizer.Decode(got).ReplaceLineEndings(" ")[..Math.Min(140, g.Tokenizer.Decode(got).Length)]}");
                    if (ran > 0 != join) throw new Exception($"{(join ? "joined" : "apart")}: {ran} joined launches"); if (got.Length < 20) throw new Exception($"only {got.Length} tokens"); tokens += got.Length;
                    if (first == null) first = got; else if (!got.SequenceEqual(first)) { int at = got.Zip(first).TakeWhile(p => p.First == p.Second).Count(); throw new Exception($"'{ask}' {(join ? "joined" : "apart")}: token {at} of {got.Length} is another one"); }
                }
            }
        }
        finally { GgufGenerator.EnablePrefixCache = prefix; accelerator.DeviceMemoryBudgetBytes = budget; }
        return $"{tokens} tokens in 9 answers, the same with joined norms and without";
    });
}
