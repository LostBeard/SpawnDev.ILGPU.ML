using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;
using System.Diagnostics;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private sealed class OneNumber(double u) : Random { public override double NextDouble() => u; protected override double Sample() => u; }

    /// <summary>
    /// The device's draw (<see cref="DeviceSampler"/>) against the same draw worked out here in float64: rows with one clear token, with hundreds and thousands of likely ones and with many equal ones; top-p from 0.3 to 1 and top-k from 1 to 4,096. The token's
    /// share of the nucleus, best first, has to hold the uniform that was given, up to what float sums are off. The host is left a draw only where more than <see cref="DeviceSampler.WideCap"/> tokens are in it, and each one past 64 candidates without the wide draw.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> DeviceSampler_DrawsFromWideNuclei() => await RunTestWithResult(async accelerator =>
    {
        if (!DeviceSampler.Supports(accelerator)) throw new UnsupportedTestException("no atomic operations"); bool slow = accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Wasm || accelerator.GetType().Name.Contains("Velocity");
        using var sampler = new DeviceSampler(accelerator); var rng = new Random(11); int narrow = 0, wide = 0, left = 0, widest = 0, others = 0; double worst = 0; bool saved = DeviceSampler.Wide;
        try
        {
            foreach (int V in slow ? new[] { 20000 } : new[] { 20000, 151936, 248320 })
            {
                using var row = accelerator.Allocate1D<float>(V); using var fed = accelerator.Allocate1D<float>(1);
                foreach (var (shape, spread, steps) in new[] { ("clear", 2.5, 0), ("wide", 4.0, 0), ("equal ones", 3.0, 8), ("flat", 0.3, 0) })
                {
                    var logits = new float[V]; for (int i = 0; i < V; i++) { double g = Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()); g *= spread; logits[i] = (float)(steps > 0 ? Math.Round(g * steps) / steps : g); }
                    if (shape == "clear") for (int i = 0; i < 5; i++) logits[rng.Next(V)] = 22 - i; logits[3] = float.NegativeInfinity; row.CopyFromCPU(logits);
                    foreach (var (way, p, k, t) in new[] { (DeviceSampler.Strategy.TopP, 0.95f, 0, 0.8f), (DeviceSampler.Strategy.TopP, 0.3f, 0, 0.6f), (DeviceSampler.Strategy.TopP, 0.99f, 0, 0.5f), (DeviceSampler.Strategy.TopP, 1f, 0, 0.3f), (DeviceSampler.Strategy.TopK, 1f, 40, 1f), (DeviceSampler.Strategy.TopK, 1f, 65, 0.8f), (DeviceSampler.Strategy.TopK, 1f, 1000, 1.5f), (DeviceSampler.Strategy.TopK, 1f, 4096, 1f) })
                    {
                        double max = logits.Max(); var order = Enumerable.Range(0, V).Where(i => logits[i] >= max - 20.0 * t).OrderByDescending(i => logits[i]).ThenBy(i => i).ToArray(); var mass = order.Select(i => Math.Exp((logits[i] - max) / t)).ToArray();
                        double total = mass.Sum(), keep = 0; int held = 0; if (way == DeviceSampler.Strategy.TopK) for (; held < Math.Min(k, order.Length); held++) keep += mass[held]; else while (held < order.Length && keep < p * total * (1 - 1e-7)) keep += mass[held++];
                        foreach (double u in new[] { 0.0, rng.NextDouble(), rng.NextDouble(), 0.9999 })
                        {
                            sampler.Stage(way, t, p, k, u, ReadOnlySpan<int>.Empty, 1f); int got = await sampler.SampleAsync(row.View, V, fed.View); string what = $"{V} values, {shape}, {way} {(k > 0 ? k : p)} at {t}, u {u:F4}: {got}, {held} tokens in it";
                            if (got < 0) { left++; if (held <= DeviceSampler.WideCap * 9 / 10 - 200) throw new Exception($"{what}: left to the host"); continue; }
                            if ((int)(await fed.CopyToHostAsync())[0] != got) throw new Exception($"{what}: another token went on to the next step");
                            int rank = Array.IndexOf(order, got); if (rank < 0) throw new Exception($"{what}: not one of the likely ones"); double below = 0; for (int r = 0; r < rank; r++) below += mass[r];
                            double off = Math.Max(0, Math.Max(below / keep - (float)u, (float)u - (below + mass[rank]) / keep)); worst = Math.Max(worst, off); if (off > 2e-5) throw new Exception($"{what}: rank {rank} has the shares from {below / keep:F7} to {(below + mass[rank]) / keep:F7}");
                            int host = way == DeviceSampler.Strategy.TopK ? TextGenerationSampler.TopK(logits, k, t, new OneNumber(u)) : TextGenerationSampler.TopP(logits, p, t, new OneNumber(u)); int hostRank = Array.IndexOf(order, host);
                            double between = Math.Abs(below - mass.Take(hostRank).Sum()) / keep - mass[Math.Min(rank, hostRank)] / keep; if (host != got && logits[host] != logits[got]) { others++; if (between > 2e-5) throw new Exception($"{what}: rank {rank}, the host's {hostRank}, {between:E1} of the nucleus between them"); }
                            if (held > TopKKernels.K) { wide++; widest = Math.Max(widest, held); } else narrow++;
                        }
                    }
                }
                DeviceSampler.Wide = false; sampler.Stage(DeviceSampler.Strategy.TopK, 1f, 1f, 1000, .5, ReadOnlySpan<int>.Empty, 1f); if (await sampler.SampleAsync(row.View, V) >= 0) throw new Exception("1,000 candidates without the wide draw"); DeviceSampler.Wide = saved;
            }
        }
        finally { DeviceSampler.Wide = saved; }
        if (wide < 40 || narrow < 20) throw new Exception($"{wide} wide and {narrow} narrow draws: this tests too little");
        string line = $"[device draw] {accelerator.AcceleratorType}: {narrow} from the candidates, {wide} from up to {widest} tokens, {left} left to the host, {others} on an edge where the host takes a neighbour; shares off by {worst:E1} at most"; Console.WriteLine(line); return line;
    });

    /// <summary>
    /// The single-sequence engine's device draw (<see cref="GgufGenerator.DeviceSampling"/>: penalty, candidates and draw on the device, one int read per
    /// token) against the host draw (<see cref="TextGenerationSampler"/> on the logits read back): Qwen2.5-0.5B and Qwen3-0.6B (Q8_0), seeded top-p (the
    /// /ai-chat config), seeded top-k, and greedy with a repetition penalty; the same text on CUDA, OpenCL and WebGPU (decode capture on, the production
    /// chat path). Also prints each arm's decode rate (the second request of a pipeline, so the first-request kernel compiles are out of it).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task GGUF_DeviceSampling_MatchesHostSampler() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the device-sampling gate runs on the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var hub = new ModelsHostStreamLoader(http);
        var warm = new List<(string, string)> { ("user", "Say hello.") };
        var messages = new List<(string, string)> { ("user", "Write a short paragraph about why the sky is blue.") };
        var configs = new (string Name, GenerationConfig Cfg)[]
        {
            ("top_p", new GenerationConfig { MaxNewTokens = 96, Strategy = "top_p", TopP = 0.9f, Temperature = 0.7f, RepetitionPenalty = 1.15f, Seed = 1234 }),
            ("top_k", new GenerationConfig { MaxNewTokens = 96, Strategy = "top_k", TopK = 40, Temperature = 0.8f, RepetitionPenalty = 1.1f, Seed = 7 }),
            ("greedy+penalty", new GenerationConfig { MaxNewTokens = 96, Strategy = "greedy", RepetitionPenalty = 1.3f }),
        };
        var notes = new List<string>();
        bool ok = true;
        foreach (var (repo, file) in new[] { ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf"), ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf") })
        {
            (int Device, int Fallbacks) counts = default;
            double rate = 0, greedyRate = 0;
            async Task<List<(string Text, int Tokens, double Ms)>> Arm(bool device)
            {
                var m = await hub.OpenAsync(repo, file, deselect: false);
                await using (m.Stream)
                using (var pipe = await GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, m.Stream, maxSeqLen: 512, engine: SpawnDev.ILGPU.ML.Pipelines.GgufEngine.Generator))
                {
                    if (accelerator.AcceleratorType == AcceleratorType.WebGPU) pipe.EnableWebGPUDecodeCapture = true;
                    pipe.DeviceSampling = device;
                    var outs = new List<(string, int, double)>();
                    // warm: the decode graph, the capture and the sampler kernels compile here, not inside the timed requests
                    await pipe.GenerateAsync(warm, new GenerationConfig { MaxNewTokens = 8, Strategy = "greedy" }, thinking: false);
                    await pipe.GenerateAsync(warm, new GenerationConfig { MaxNewTokens = 8, Strategy = "top_p", TopP = 0.9f, Temperature = 0.7f, RepetitionPenalty = 1.1f, Seed = 1 }, thinking: false);
                    foreach (var (_, cfg) in configs)
                    {
                        int n = 0;
                        var sw = Stopwatch.StartNew();
                        var text = await pipe.GenerateAsync(messages, cfg, thinking: false, onToken: (_, _) => { n++; return Task.CompletedTask; });
                        sw.Stop();
                        outs.Add((text, n, sw.Elapsed.TotalMilliseconds));
                    }
                    // the decode rate: a long top-p + penalty request (the /ai-chat config), first token to last (no prefill), best of two
                    rate = 0;
                    var longCfg = new GenerationConfig { MaxNewTokens = 256, Strategy = "top_p", TopP = 0.9f, Temperature = 0.7f, RepetitionPenalty = 1.15f, Seed = 99 };
                    var story = new List<(string, string)> { ("user", "Write a long story about a lighthouse keeper and a storm.") };
                    for (int rep = 0; rep < 2; rep++)
                    {
                        int n = 0; var sw = new Stopwatch(); double firstMs = 0;
                        sw.Start();
                        await pipe.GenerateAsync(story, longCfg, thinking: false, onToken: (_, _) => { if (n++ == 0) firstMs = sw.Elapsed.TotalMilliseconds; return Task.CompletedTask; });
                        double decodeMs = sw.Elapsed.TotalMilliseconds - firstMs;
                        if (n > 1) rate = Math.Max(rate, (n - 1) * 1000.0 / decodeMs);
                    }
                    // the reference: plain greedy (the capture's folded argmax, one fence) on the same prompt
                    greedyRate = 0;
                    for (int rep = 0; rep < 2; rep++)
                    {
                        int n = 0; var sw = Stopwatch.StartNew(); double firstMs = 0;
                        await pipe.GenerateAsync(story, new GenerationConfig { MaxNewTokens = 256, Strategy = "greedy" }, thinking: false, onToken: (_, _) => { if (n++ == 0) firstMs = sw.Elapsed.TotalMilliseconds; return Task.CompletedTask; });
                        if (n > 1) greedyRate = Math.Max(greedyRate, (n - 1) * 1000.0 / (sw.Elapsed.TotalMilliseconds - firstMs));
                    }
                    counts = pipe.DeviceSamplerCounts;
                    return outs;
                }
            }
            var host = await Arm(false);
            double hostRate = rate;
            if (counts.Device != 0) { ok = false; notes.Add($"{file}: the host arm drew {counts.Device} tokens on the device"); }
            var dev = await Arm(true);
            double devRate = rate;
            notes.Add($"{file} decode rate (top_p + penalty, 256 tokens): host draw {hostRate:F1} tok/s, device draw {devRate:F1} tok/s (greedy, no penalty: {greedyRate:F1})");
            int devTokens = dev.Sum(d => d.Tokens);
            // the device arm must have drawn its tokens on the device (a silent host fallback would make the comparison trivial)
            if (counts.Device < devTokens - counts.Fallbacks) { ok = false; notes.Add($"{file}: only {counts.Device} of {devTokens} tokens drawn on the device ({counts.Fallbacks} fallbacks)"); }
            notes.Add($"{file}: device draws {counts.Device}, host fallbacks {counts.Fallbacks}");
            for (int c = 0; c < configs.Length; c++)
            {
                bool same = host[c].Text == dev[c].Text;
                ok &= same;
                int diverge = 0;
                while (diverge < Math.Min(host[c].Text.Length, dev[c].Text.Length) && host[c].Text[diverge] == dev[c].Text[diverge]) diverge++;
                notes.Add($"{file} {configs[c].Name}: {(same ? "identical" : $"DIFFERS at char {diverge}")} host {host[c].Ms:F0} ms / device {dev[c].Ms:F0} ms" +
                    (same ? $" | {Clip(dev[c].Text)}" : $" | host: {Clip(host[c].Text[Math.Max(0, diverge - 20)..])} | device: {Clip(dev[c].Text[Math.Max(0, diverge - 20)..])}"));
            }
        }
        var report = $"{accelerator.AcceleratorType}: " + string.Join(" || ", notes);
        Console.WriteLine("[DeviceSampling] " + report);
        if (!ok) throw new Exception(report);
        return report;

        static string Clip(string s) { s = s.Trim().Replace('\n', ' '); return s[..Math.Min(80, s.Length)]; }
    });
}
