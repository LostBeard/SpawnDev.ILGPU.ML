using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Where SD-Turbo's time goes on this device, from the pipeline's progress events: the text encoder (cold: includes the kernel compiles and weight upload of the first run), each UNet step and the
    /// VAE decode, for a cold 1-step run, a warm 1-step run with another seed and a warm 4-step run, at 512x512. Prints a table (<c>[SDTurboTimings]</c> lines); fails only when a stage is missing.
    /// A perf data point for comparing devices (an RX 590 on OpenCL measured UNet 7 s per step, VAE decode 13 s). Desktop GPU; streams the 2.5 GB set from the models host.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task SDTurbo_StageTimings() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("GPU lanes only");
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");
        var load = System.Diagnostics.Stopwatch.StartNew();
        using var pipe = await ImageGenerationPipeline.CreateAsync(accelerator, new ModelsHostStreamLoader(http), Hub.ModelHub.KnownModels.SDTurbo);
        double loadMs = load.Elapsed.TotalMilliseconds;
        pipe.GuidanceScale = 0f; pipe.Width = 512; pipe.Height = 512;
        var lines = new List<string>();
        foreach (var (label, steps, seed) in new[] { ("cold, 1 step", 1, 42), ("warm, 1 step, new seed", 1, 43), ("warm, 4 steps", 4, 44) })
        {
            pipe.NumInferenceSteps = steps; pipe.Seed = seed;
            var stamps = new List<(int Step, double Ms)>();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            void Handler(int step, int total) => stamps.Add((step, sw.Elapsed.TotalMilliseconds));
            pipe.OnProgress += Handler;
            try { await pipe.RunAsync(new ImageGenerationInput { Prompt = "a photo of a red apple on a wooden table" }); }
            finally { pipe.OnProgress -= Handler; }
            double total = sw.Elapsed.TotalMilliseconds;
            // events: 0 after the text encoder, 1..steps after each UNet step, steps + 1 after the UNet loop, steps + 2 after the VAE decode
            double Ms(int step) => stamps.FirstOrDefault(s => s.Step == step).Ms;
            if (stamps.Count < steps + 2) throw new Exception($"{label}: only {stamps.Count} progress events");
            double text = Ms(0), unet = (Ms(steps) - Ms(0)), vae = total - Ms(steps);
            lines.Add($"{label}: text encode {text:F0} ms, UNet {unet:F0} ms ({unet / steps:F0} ms per step), VAE decode and the rest {vae:F0} ms, total {total:F0} ms");
        }
        Console.WriteLine($"[SDTurboTimings] {accelerator.Name} ({accelerator.AcceleratorType}) 512x512: checkpoint load {loadMs:F0} ms");
        foreach (var l in lines) Console.WriteLine("[SDTurboTimings] " + l);
        return string.Join(" | ", lines);
    });

    /// <summary>
    /// SD-Turbo on the browser lanes without a GPU path of their own (Wasm; WebGL too), for the /generate page's fallback: one cold 1-step picture at
    /// 256x256, each stage printed the moment it ends (<c>[SDTurboWasm]</c>), so a run that does not finish still shows how far it got and how fast.
    /// 2026-12-21 probe (run 247): the whole set loads on Wasm in 94 s (the July out-of-memory exit is gone), then no 512x512 picture within 500 s.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task SDTurbo_StageTimings_Browser() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Wasm or AcceleratorType.WebGL))
            throw new UnsupportedTestException("the browser fallback lanes (Wasm, WebGL); GPU lanes: SDTurbo_StageTimings");
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");
        var clock = System.Diagnostics.Stopwatch.StartNew();
        using var pipe = await ImageGenerationPipeline.CreateAsync(accelerator, new ModelsHostStreamLoader(http), Hub.ModelHub.KnownModels.SDTurbo);
        double loadMs = clock.Elapsed.TotalMilliseconds;
        Console.WriteLine($"[SDTurboWasm] {accelerator.AcceleratorType}: checkpoint load {loadMs:F0} ms");
        pipe.GuidanceScale = 0f; pipe.Width = 256; pipe.Height = 256; pipe.NumInferenceSteps = 1; pipe.Seed = 42;
        var run = System.Diagnostics.Stopwatch.StartNew(); double last = 0;
        // events mark a stage STARTING: 0 the text encoder, 1 the UNet step, 2 the VAE decode, 3 the picture done (ImageGenerationPipeline.RunAsync)
        void Handler(int step, int total)
        {
            double now = run.Elapsed.TotalMilliseconds;
            Console.WriteLine($"[SDTurboWasm] event {step} of {total} at {now:F0} ms (+{now - last:F0} ms)");
            last = now;
        }
        pipe.OnProgress += Handler;
        try { await pipe.RunAsync(new ImageGenerationInput { Prompt = "a photo of a red apple on a wooden table" }); }
        finally { pipe.OnProgress -= Handler; }
        string line = $"{accelerator.AcceleratorType} 256x256, 1 step: load {loadMs:F0} ms, picture {run.Elapsed.TotalMilliseconds:F0} ms";
        Console.WriteLine("[SDTurboWasm] " + line);
        return line;
    });

    /// <summary>
    /// The same 256x256 1-step SD-Turbo picture as <see cref="SDTurbo_StageTimings_Browser"/>, with a sync after every node: where the browser fallback lanes'
    /// time goes, by operator and the 25 slowest nodes (<c>[SDTurboWasm]</c>). Its own test so each stays inside the harness's 600 s per test.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task SDTurbo_NodeProfile_Browser() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Wasm or AcceleratorType.WebGL))
            throw new UnsupportedTestException("the browser fallback lanes (Wasm, WebGL)");
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");
        using var pipe = await ImageGenerationPipeline.CreateAsync(accelerator, new ModelsHostStreamLoader(http), Hub.ModelHub.KnownModels.SDTurbo);
        pipe.GuidanceScale = 0f; pipe.Width = 256; pipe.Height = 256; pipe.NumInferenceSteps = 1;
        bool was = Graph.GraphExecutor.PerOpSync;
        try
        {
            Graph.GraphExecutor.PerOpSync = true; Graph.GraphExecutor.CapturedNodeTimingsMs = new();
            pipe.Seed = 43;
            await pipe.RunAsync(new ImageGenerationInput { Prompt = "a photo of a red apple on a wooden table" });
            var ms = Graph.GraphExecutor.CapturedNodeTimingsMs;
            static string Op(string key) => key.Split('_') is { Length: > 1 } p ? p[1] : key;
            foreach (var g in ms.GroupBy(k => Op(k.Key)).OrderByDescending(g => g.Sum(k => k.Value)).Take(16))
                Console.WriteLine($"[SDTurboWasm] op {g.Key}: {g.Sum(k => k.Value):F0} ms in {g.Count()} nodes");
            foreach (var k in ms.OrderByDescending(k => k.Value).Take(25))
                Console.WriteLine($"[SDTurboWasm] node {k.Value,8:F0} ms  {k.Key}");
            Console.WriteLine($"[SDTurboWasm] profiled: {ms.Count} nodes, {ms.Values.Sum():F0} ms with a sync each");
        }
        finally { Graph.GraphExecutor.PerOpSync = was; Graph.GraphExecutor.CapturedNodeTimingsMs = null; }
        return "profiled (see [SDTurboWasm] lines)";
    });
}
