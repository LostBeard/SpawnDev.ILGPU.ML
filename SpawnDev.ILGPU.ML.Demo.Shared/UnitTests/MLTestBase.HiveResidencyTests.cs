using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Training;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// What SpawnDev.Hive's managed residency needs from ML (Data, Hive M1, 2026-11-29): a chat model's real size on the device (GgufGenerator / GgufTextGenerationPipeline /
/// GgufBatchDecoder / LoraRuntime implement IDeviceSized, so ModelResidency stops measuring them by the device's growth), and LoRA strength (LoraAdapterSet.Strength).
/// </summary>
public abstract partial class MLTestBase
{
    /// <summary>
    /// GgufGenerator.DeviceBytes on both engines, with and without a LoRA adapter, against the accelerator's own count of what the load allocated (ILGPU AllocatedDeviceBytes):
    /// never more than the load added, and at least 90 % of it (what is left out is scratch inside kernel objects). Tiny F16 llama, max sequence 256 (the KV cache, sized
    /// for the whole sequence up front, is a real share of it). After Dispose the accelerator gets the bytes back.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_DeviceBytes_MatchTheAcceleratorsCount() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("both GGUF engines (the batch decoder's backends: CUDA, OpenCL, WebGPU)");
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var gguf = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");
        LoraAdapterSet set;
        using (var trainer = GgufLoraTrainer.Create(accelerator, gguf, new LoraOptions { Targets = new[] { "attn_q", "attn_v", "ffn_up" }, Rank = 4, Alpha = 8, Seed = 2 }))
            set = new LoraAdapterSet(await trainer.GetAdaptersAsync(), 4, 8);
        await accelerator.SynchronizeAsync();
        var notes = new List<string>();
        foreach (var engine in new[] { GgufEngine.BatchDecoder, GgufEngine.Generator })
            foreach (var lora in new[] { null, set })
            {
                long before = accelerator.AllocatedDeviceBytes;
                var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(gguf), 256, engine: engine, lora: lora);
                await accelerator.SynchronizeAsync();
                long grew = accelerator.AllocatedDeviceBytes - before, said = gen.DeviceBytes;
                string what = $"{engine}{(lora != null ? " + LoRA" : "")}";
                notes.Add($"{what}: {said / 1024} KiB of {grew / 1024} KiB allocated ({100.0 * said / Math.Max(1, grew):F1} %)");
                gen.Dispose();
                await accelerator.SynchronizeAsync();
                long back = accelerator.AllocatedDeviceBytes - before;
                if (said > grew) throw new Exception($"{what}: DeviceBytes {said} is more than the load allocated ({grew}): " + string.Join("; ", notes));
                if (said < 0.9 * grew) throw new Exception($"{what}: DeviceBytes {said} misses more than 10 % of what the load allocated ({grew}): " + string.Join("; ", notes));
                if (back > grew / 100) throw new Exception($"{what}: {back} bytes still allocated after Dispose");
            }
        var line = $"{accelerator.AcceleratorType}: " + string.Join("; ", notes);
        Console.WriteLine("[Hive] " + line);
        return line;
    });

    /// <summary>
    /// GenerationResult.Stats on both GGUF engines (SpawnDev.Hive averages them per resident model): present; prefilled + reused = the prompt; 0 &lt;
    /// time to first token &lt;= total; generated tokens match the result. A second call whose prompt starts with the first prompt + its answer reuses that
    /// prefix (the prefix cache) and prefills only the rest. Tiny F16 llama, greedy.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_Stats_SplitPrefillAndDecode() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("both GGUF engines (the batch decoder's backends: CUDA, OpenCL, WebGPU)");
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var gguf = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");
        var cfg = new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { Strategy = "greedy", MaxNewTokens = 8 };
        var notes = new List<string>();
        foreach (var engine in new[] { GgufEngine.BatchDecoder, GgufEngine.Generator })
        {
            using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(gguf), 128, engine: engine);
            var prompt = Enumerable.Range(0, 20).Select(i => (i * 37 + 11) % 200 + 3).ToArray();
            var r1 = await gen.GenerateAsync(prompt, cfg);
            var s1 = r1.Stats ?? throw new Exception($"{engine}: no Stats on the result");
            var prompt2 = prompt.Concat(r1.GeneratedTokenIds).Concat(new[] { 5, 6, 7 }).ToArray();
            var r2 = await gen.GenerateAsync(prompt2, cfg);
            var s2 = r2.Stats ?? throw new Exception($"{engine}: no Stats on the second result");
            notes.Add($"{engine}: first prefill {s1.PrefillTokens} (+{s1.ReusedPrefixTokens} reused) TTFT {s1.TimeToFirstTokenMs:F1} ms, {s1.GeneratedTokens} tokens in {s1.TotalMs:F1} ms "
                + $"({s1.DecodeTokensPerSecond:F0} tok/s); second prefill {s2.PrefillTokens} (+{s2.ReusedPrefixTokens} reused) TTFT {s2.TimeToFirstTokenMs:F1} ms");
            foreach (var (s, r, p, what) in new[] { (s1, r1, prompt, "first"), (s2, r2, prompt2, "second") })
            {
                if (s.PrefillTokens + s.ReusedPrefixTokens != p.Length) throw new Exception($"{engine} {what}: prefilled {s.PrefillTokens} + reused {s.ReusedPrefixTokens} != prompt {p.Length}");
                if (!(s.TimeToFirstTokenMs > 0 && s.TimeToFirstTokenMs <= s.TotalMs)) throw new Exception($"{engine} {what}: TTFT {s.TimeToFirstTokenMs} ms, total {s.TotalMs} ms");
                if (s.GeneratedTokens != r.GeneratedTokens) throw new Exception($"{engine} {what}: Stats say {s.GeneratedTokens} tokens, the result {r.GeneratedTokens}");
            }
            if (s1.ReusedPrefixTokens != 0) throw new Exception($"{engine}: the first call reused {s1.ReusedPrefixTokens} tokens of a fresh cache");
            if (s2.ReusedPrefixTokens < prompt.Length) throw new Exception($"{engine}: the second call reused {s2.ReusedPrefixTokens} tokens; its prompt starts with the first call's {prompt.Length}-token prompt + answer");
        }
        var line = $"{accelerator.AcceleratorType}: " + string.Join("; ", notes);
        Console.WriteLine("[Hive] " + line);
        return line;
    });

    /// <summary>
    /// LoRA strength (LoraAdapterSet.Strength, LoraRuntime.Strength): 0 gives the base model's logits bit for bit and 1 the default adapter's, on the batch decoder; at 0.5 the
    /// two engines (the batch decoder's LoraRuntime scale, the session engine's graph alpha) generate the same greedy tokens, and those differ from both the base and the full
    /// adapter (so the half-strength comparison is not vacuous). Tiny F16 llama with nonzero B matrices.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Lora_Strength_ScalesTheDeltaOnBothEngines() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the batch decoder's backends (CUDA, OpenCL, WebGPU), to compare the two engines");
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var gguf = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");
        const int rank = 4; const float alpha = 8f;
        Dictionary<string, float[]> adapters; int vocab;
        using (var trainer = GgufLoraTrainer.Create(accelerator, gguf, new LoraOptions { Targets = new[] { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" }, Rank = rank, Alpha = alpha, Seed = 9 }))
        {
            var rng0 = new Random(13);
            adapters = await trainer.GetAdaptersAsync();
            foreach (var k in adapters.Keys.Where(k => k.EndsWith("lora_B.weight")).ToList())
                adapters[k] = adapters[k].Select(_ => (float)((rng0.NextDouble() * 2 - 1) * 0.3)).ToArray();
            vocab = trainer.VocabSize;
        }
        var rng = new Random(17);
        var ids = Enumerable.Range(0, 12).Select(_ => rng.Next(0, vocab)).ToArray();

        // logits on the batch decoder: strength 0 = base, strength 1 = the default runtime, bit for bit
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(gguf), 64, 1, null);
        async Task<float[]> Logits(LoraRuntime? l) { dec.Lora = l; await dec.PrefillAsync(ids); return await dec.ReadLogitsAsync(); }
        var baseLogits = await Logits(null);
        using var full = new LoraRuntime(accelerator, adapters, rank, alpha);
        using var one = new LoraRuntime(accelerator, adapters, rank, alpha, 1f);
        using var zero = new LoraRuntime(accelerator, adapters, rank, alpha, 0f);
        var lFull = await Logits(full); var lOne = await Logits(one); var lZero = await Logits(zero);
        dec.Lora = null;
        if (!lZero.SequenceEqual(baseLogits)) throw new Exception($"strength 0 is not the base model: max |diff| {lZero.Zip(baseLogits, (a, b) => Math.Abs(a - b)).Max():E2}");
        if (!lOne.SequenceEqual(lFull)) throw new Exception($"strength 1 differs from the default adapter: max |diff| {lOne.Zip(lFull, (a, b) => Math.Abs(a - b)).Max():E2}");
        if (full.Scale != alpha / rank || one.Strength != 1f || zero.Scale != 0f) throw new Exception($"scales: default {full.Scale}, strength 1 {one.Scale}, strength 0 {zero.Scale}");

        // generation at half strength: both engines agree, and differ from the base and the full adapter
        var cfg = new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { Strategy = "greedy", MaxNewTokens = 8 };
        var set = new LoraAdapterSet(adapters, rank, alpha);
        async Task<int[]> Gen(GgufEngine engine, LoraAdapterSet? lora)
        {
            using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(gguf), 64, engine: engine, lora: lora);
            return (await gen.GenerateAsync(ids, cfg)).GeneratedTokenIds;
        }
        var half = set with { Strength = 0.5f };
        var batchHalf = await Gen(GgufEngine.BatchDecoder, half);
        var sessionHalf = await Gen(GgufEngine.Generator, half);
        var batchFull = await Gen(GgufEngine.BatchDecoder, set);
        var batchBase = await Gen(GgufEngine.BatchDecoder, null);
        var line = $"{accelerator.AcceleratorType}: strength 0 = base and strength 1 = default (bitwise); half strength: batch [{string.Join(",", batchHalf)}], session [{string.Join(",", sessionHalf)}], "
            + $"full [{string.Join(",", batchFull)}], base [{string.Join(",", batchBase)}]";
        Console.WriteLine("[Hive] " + line);
        if (!batchHalf.SequenceEqual(sessionHalf)) throw new Exception("the two engines apply strength 0.5 differently: " + line);
        if (batchHalf.SequenceEqual(batchFull) && batchHalf.SequenceEqual(batchBase)) throw new Exception("half strength equals both the full adapter and the base: the comparison proves nothing: " + line);
        return line;
    });
}
