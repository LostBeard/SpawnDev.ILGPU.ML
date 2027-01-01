using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A prompt of 1,024 tokens in a browser: tokens a second, and the device time by kernel and number of groups, with products that round their inputs to 16 bits (<see cref="ProductRounding.Exact"/>) and to 8 (<see cref="ProductRounding.LikeLlamaCpp"/>).
    /// A launch is a pass of its own while it is timed, so the sum is more than the prompt takes. Lines start with [Prompt E4B].
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E4B_Prompt_ByKernel_Benchmark() => PromptByKernelAsync("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", "E4B");
    /// <summary>The same with Gemma 4 E2B Q4_0.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E2B_Prompt_ByKernel_Benchmark() => PromptByKernelAsync("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf", "E2B");
    /// <summary>The same with Qwen3 4B Q4_K_M, which the batch decoder runs.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Qwen3_4B_Prompt_ByKernel_Benchmark() => PromptByKernelAsync("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "Qwen3 4B");

    /// <summary>4,000 tokens, where the browser is furthest behind the desktop: as in <see cref="Qwen3_4B_ChatSpeed_Benchmark"/>, and only with the default rounding.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Qwen3_4B_LongPrompt_ByKernel_Benchmark() => PromptByKernelAsync("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "Qwen3 4B", length: 4000);
    /// <summary>The same with Gemma 4 E2B Q4_0.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E2B_LongPrompt_ByKernel_Benchmark() => PromptByKernelAsync("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf", "E2B", length: 4000);

    /// <summary>Short prompts, as a turn of a chat has them, by turns: the time to the first token with 16 to 256 tokens read, and the launches of one of 40 by kernel.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E4B_ShortPrompts_Benchmark() => PromptByKernelAsync("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", "E4B", true);
    /// <summary>The same with Gemma 4 E2B Q4_0.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E2B_ShortPrompts_Benchmark() => PromptByKernelAsync("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf", "E2B", true);
    /// <summary>The same with Qwen3 4B Q4_K_M, which the batch decoder runs.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Qwen3_4B_ShortPrompts_Benchmark() => PromptByKernelAsync("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "Qwen3 4B", true);

    private Task PromptByKernelAsync(string repo, string file, string name, bool shortOnes = false, int length = 1024) => RunTest(async accelerator =>
    {
        if (accelerator is not WebGPUAccelerator device) throw new UnsupportedTestException("device times by launch: WebGPU");
        var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-bench-e2b" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var hub = new HubModelSource(cache, GetHttpClient()); var (rounding, budget, prefix, timed) = (FusedDequantMatMul.Rounding, accelerator.DeviceMemoryBudgetBytes, GgufGenerator.EnablePrefixCache, WebGPUBackend.EnableDispatchTimestamps);
        try
        {
            accelerator.DeviceMemoryBudgetBytes ??= 9L << 30; GgufGenerator.EnablePrefixCache = false;
            using var g = await GgufGenerator.CreateAsync(accelerator, await hub.OpenGgufAsync(repo, file), length > 1024 ? 8192 : 2048, ownsStream: true, drafts: false); await g.RestOfTheLoad;
            var (ids, stops) = ChatTemplates.BuildChatPrompt(g.Gguf, g.Tokenizer, new[] { ("user", string.Join(" ", Enumerable.Range(1, 260).Select(k => $"Item {k} costs {k * 7 % 90} dollars.")) + " Which item costs most?") }, thinking: false); ids = ids.Take(1024).ToArray();
            if (length > 1024) { var rng = new Random(length); ids = Enumerable.Range(0, length).Select(_ => rng.Next(1000, 20000)).ToArray(); }
            if (shortOnes)
            {
                int[] lengths = { 16, 24, 32, 40, 64, 100, 256 }; var times = lengths.ToDictionary(n => n, _ => new List<double>());
                async Task<double> FirstAsync(int n) => (await g.GenerateAsync(ids[..n], new GenerationConfig { MaxNewTokens = 2, IgnoreEos = true }, stopTokenIds: stops)).Stats!.TimeToFirstTokenMs;
                for (int round = 0; round < 7; round++) foreach (int n in lengths) { double ms = await FirstAsync(n); if (round > 1) times[n].Add(ms); }
                Console.WriteLine($"[Short {name}] " + string.Join(", ", lengths.Select(n => { var l = times[n].Order().ToArray(); return $"{n} tokens {l[l.Length / 2]:F1} ms ({n * 1000 / l[l.Length / 2]:F0} a second)"; })));
                if (!device.NativeAccelerator.HasTimestampQuery) return;
                await device.DrainDispatchTimestampsAsync(); WebGPUBackend.EnableDispatchTimestamps = true; await FirstAsync(40); var launches = await device.DrainDispatchTimestampsAsync(); WebGPUBackend.EnableDispatchTimestamps = false;
                Console.WriteLine($"[Short {name}] 40 tokens: {launches.Dispatches.Count} launches, {launches.TotalGpuNs / 1e6:F1} ms{(launches.Error == null ? "" : ", " + launches.Error)}");
                foreach (var k in launches.Dispatches.GroupBy(d => $"{d.Kernel} {d.WorkgroupsX}x{d.WorkgroupsY}x{d.WorkgroupsZ} of {d.GroupSize}").Select(k => (k.Key, Count: k.Count(), Ms: k.Sum(d => d.GpuNs) / 1e6)).OrderByDescending(k => k.Ms).Take(26)) Console.WriteLine($"[Short {name}]   {k.Ms,7:F2} ms {k.Count,4}x {k.Ms * 1000 / k.Count,7:F0} us  {k.Key}");
                return;
            }
            async Task<double> ReadAsync() => (await g.GenerateAsync(ids, new GenerationConfig { MaxNewTokens = 2, IgnoreEos = true }, stopTokenIds: stops)).Stats!.PrefillTokensPerSecond;
            var speeds = new Dictionary<ProductRounding, double>();
            for (int round = 0; round < 4; round++)
                foreach (var kind in length > 1024 ? new[] { ProductRounding.LikeLlamaCpp } : new[] { ProductRounding.Exact, ProductRounding.LikeLlamaCpp }) { FusedDequantMatMul.Rounding = kind; double speed = await ReadAsync(); if (round > 0) speeds[kind] = Math.Max(speed, speeds.GetValueOrDefault(kind)); }
            foreach (var (kind, speed) in speeds)
            {
                FusedDequantMatMul.Rounding = kind; Console.WriteLine($"[Prompt {name}] {kind}: {ids.Length} tokens at {speed:F0} a second, {ids.Length * 1000 / speed:F0} ms"); if (!device.NativeAccelerator.HasTimestampQuery) continue;
                await ReadAsync(); await device.DrainDispatchTimestampsAsync(); WebGPUBackend.EnableDispatchTimestamps = true; await ReadAsync(); var report = await device.DrainDispatchTimestampsAsync(); WebGPUBackend.EnableDispatchTimestamps = false;
                Console.WriteLine($"[Prompt {name}] {kind}: {report.Dispatches.Count} launches, {report.TotalGpuNs / 1e6:F0} ms{(report.Error == null ? "" : ", " + report.Error)}");
                foreach (var k in report.Dispatches.GroupBy(d => $"{d.Kernel} {d.WorkgroupsX}x{d.WorkgroupsY}x{d.WorkgroupsZ} of {d.GroupSize}").Select(k => (k.Key, Count: k.Count(), Ms: k.Sum(d => d.GpuNs) / 1e6)).OrderByDescending(k => k.Ms).Take(26)) Console.WriteLine($"[Prompt {name}]   {k.Ms,7:F2} ms {k.Count,4}x {k.Ms * 1000 / k.Count,7:F0} us  {k.Key}");
            }
        }
        finally { (FusedDequantMatMul.Rounding, accelerator.DeviceMemoryBudgetBytes, GgufGenerator.EnablePrefixCache, WebGPUBackend.EnableDispatchTimestamps) = (rounding, budget, prefix, timed); }
    });
}
