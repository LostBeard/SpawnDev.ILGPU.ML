using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;
using System.Diagnostics;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A measurement, both engines on Qwen3-0.6B Q8_0: what a token that can be cancelled costs a prompt of 3,000 tokens (alternating with prompts nobody can cancel, medians), and how long after a cancel the request ends. The cancel
    /// comes from a timer, as a click on a page does: in a browser it is only seen when the page gets a turn, so the time counts from when the timer was due. Browser lanes print it with PMT_CONSOLE_LOG=CancelBench.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task Bench_CancelledPrompt_CostAndLatency() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("CUDA, OpenCL and WebGPU");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const int N = 3000, Rounds = 5; var notes = new List<string>(); bool saved = GgufGenerator.EnablePrefixCache; GgufGenerator.EnablePrefixCache = false;
        try
        {
        foreach (var engine in new[] { GgufEngine.Generator, GgufEngine.BatchDecoder })
        {
            var src = await new ModelsHostStreamLoader(http).OpenAsync("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", deselect: false);
            using var gen = await GgufGenerator.CreateAsync(accelerator, src.Stream, 4096, engine: engine);
            var prompt = gen.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The lighthouse keeper watched the storm roll in over the grey water, counting the waves and the seconds between the flashes of light. ", 200)))[..N];
            var one = new GenerationConfig { MaxNewTokens = 1 }; using var can = new CancellationTokenSource(); int Waits() => gen.BatchDecoder?.PromptWaits ?? gen.Session.PromptPace.Waits;
            async Task<double> Time(CancellationToken ct) { var sw = Stopwatch.StartNew(); await gen.GenerateAsync(prompt, one, ct: ct); return sw.Elapsed.TotalMilliseconds; }
            for (int warm = 0; warm < 3; warm++) await Time(warm == 1 ? can.Token : default);      // kernels, and the executor's buffer plan (from its third run on)
            var without = new List<double>(); var with = new List<double>(); int before = Waits();
            for (int r = 0; r < Rounds; r++) { without.Add(await Time(default)); with.Add(await Time(can.Token)); }
            without.Sort(); with.Sort(); double prompted = without[Rounds / 2];
            var late = new List<string>();
            foreach (double part in new[] { 0.1, 0.4, 0.7 })
            {
                double due = prompted * part; using var stop = new CancellationTokenSource(); var sw = Stopwatch.StartNew(); stop.CancelAfter(TimeSpan.FromMilliseconds(due));
                var cut = await gen.GenerateAsync(prompt, one, ct: stop.Token); double ended = sw.Elapsed.TotalMilliseconds; await accelerator.SynchronizeAsync();
                late.Add($"due at {due:F0} ms, ended {ended - due:F0} ms later (device idle {sw.Elapsed.TotalMilliseconds - due:F0}), {cut.Stop}, {cut.Stats!.PrefillTokens} read");
            }
            notes.Add($"{engine}: {N} tokens {prompted:F0} ms ({without[0]:F0}-{without[^1]:F0}), can be cancelled {with[Rounds / 2]:F0} ms ({with[0]:F0}-{with[^1]:F0}), {(Waits() - before) / (double)Rounds:F1} waits a prompt; {string.Join("; ", late)}");
        }
        }
        finally { GgufGenerator.EnablePrefixCache = saved; }
        var report = $"{accelerator.AcceleratorType}: " + string.Join(" | ", notes);
        Console.WriteLine("[CancelBench] " + report);
        return report;
    });
}
