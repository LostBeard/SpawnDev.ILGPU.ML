using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Reading and writing in the browser as tools/llm-bench/against_the_bar.py measures them on the desktop (DemoConsole GGUFSPEED): a context of 8,192, made-up tokens (ids 1,000 to 20,000, new ones every round), greedy, the end of
    // the text ignored, no drafts, 128 written, the median of 8 rounds after 3 to warm up. The browser's bar is our own desktop speed on the same card (Plans/fast-enough-2026-12-29.md).
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma3_4B_ChatSpeed_Benchmark() => ChatSpeedAsync("unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q4_K_M.gguf", "Gemma 3 4B Q4_K_M");
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E2B_ChatSpeed_Benchmark() => ChatSpeedAsync("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf", "Gemma 4 E2B Q4_0");
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E4B_ChatSpeed_Benchmark() => ChatSpeedAsync("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", "Gemma 4 E4B Q4_K_M");
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Qwen3_4B_ChatSpeed_Benchmark() => ChatSpeedAsync("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "Qwen3 4B Q4_K_M");
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Qwen35_08B_ChatSpeed_Benchmark() => ChatSpeedAsync("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5 0.8B Q4_K_M");

    private Task ChatSpeedAsync(string repo, string file, string name) => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("the browser's side of the table: WebGPU");
        var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-bench-e2b" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var hub = new HubModelSource(cache, GetHttpClient()); var (budget, prefix) = (accelerator.DeviceMemoryBudgetBytes, GgufGenerator.EnablePrefixCache);
        try
        {
            accelerator.DeviceMemoryBudgetBytes ??= 9L << 30; GgufGenerator.EnablePrefixCache = false; const int Written = 128, Warm = 3, Rounds = 8;
            using var g = await GgufGenerator.CreateAsync(accelerator, await hub.OpenGgufAsync(repo, file), 8192, ownsStream: true, drafts: false); await g.RestOfTheLoad;
            foreach (int read in new[] { 256, 4000 })
            {
                var rng = new Random(read); var reads = new List<double>(); var writes = new List<double>(); var first = new List<double>();
                for (int round = 0; round < Warm + Rounds; round++)
                {
                    var s = (await g.GenerateAsync(Enumerable.Range(0, read).Select(_ => rng.Next(1000, 20000)).ToArray(), new GenerationConfig { MaxNewTokens = Written, Strategy = "greedy", IgnoreEos = true })).Stats!;
                    if (s.PrefillTokens != read || s.GeneratedTokens != Written) throw new Exception($"{name}: read {s.PrefillTokens} of {read}, wrote {s.GeneratedTokens} of {Written}");
                    if (round >= Warm) { reads.Add(s.PrefillTokensPerSecond); writes.Add(s.DecodeTokensPerSecond); first.Add(s.TimeToFirstTokenMs); }
                }
                static string Middle(List<double> l, string format) { var o = l.Order().ToArray(); return $"{((o[(o.Length - 1) / 2] + o[o.Length / 2]) / 2).ToString(format)} ({o[0].ToString(format)} to {o[^1].ToString(format)})"; }
                Console.WriteLine($"[ChatSpeed] {name}, {read} read, {Written} written: reads {Middle(reads, "F0")} tok/s, writes {Middle(writes, "F1")} tok/s, first token after {Middle(first, "F0")} ms, in order {string.Join(" ", first.Select(ms => ms.ToString("F0")))}");
            }
        }
        finally { (accelerator.DeviceMemoryBudgetBytes, GgufGenerator.EnablePrefixCache) = (budget, prefix); }
    });
}
