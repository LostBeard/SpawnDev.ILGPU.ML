using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Training;
using SpawnDev.UnitTesting;
using global::ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private static async Task<byte[]> TinyLlamaAsync(MLTestBase t)
    {
        var assets = t.GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        return await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");
    }

    /// <summary>
    /// <see cref="GgufBatchDecoder.Rewind"/> and <see cref="GgufBatchDecoder.VerifyAsync"/>, the two engine pieces of speculative decoding. Rewind: prefill, step
    /// a, b, c, rewind two rows, step e, f: the logits equal a fresh prefill + a, e, f bit for bit (the cache is position-addressed: the rows of b and c are
    /// forgotten, not copied over). Verify: one forward over [a, e, f] gives each row the token a step-by-step run picks after the same tokens.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufBatchDecoder_RewindAndVerify_MatchStepByStep() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the batch decoder's fast backends (CUDA, OpenCL, WebGPU)");
        var gguf = await TinyLlamaAsync(this);
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(gguf), 128, 8, null);
        var rng = new Random(5);
        var ids = Enumerable.Range(0, 12).Select(_ => rng.Next(0, dec.Vocab)).ToArray();
        int a = rng.Next(dec.Vocab), b = rng.Next(dec.Vocab), c = rng.Next(dec.Vocab), e = rng.Next(dec.Vocab), f = rng.Next(dec.Vocab);

        await dec.PrefillAsync(ids);
        foreach (var x in new[] { a, b, c }) await dec.StepAsync(new[] { x });
        dec.Rewind(dec.Position - 2);
        if (dec.Position != ids.Length + 1) throw new Exception($"after the rewind: position {dec.Position}, want {ids.Length + 1}");
        await dec.StepAsync(new[] { e }); await dec.StepAsync(new[] { f });
        var rewound = await dec.ReadLogitsAsync();

        await dec.PrefillAsync(ids);
        var stepTok = new List<int>();
        foreach (var x in new[] { a, e, f }) { await dec.StepAsync(new[] { x }); stepTok.Add(await dec.SampleAsync(0, 1f, rng)); }
        var fresh = await dec.ReadLogitsAsync();
        if (!rewound.SequenceEqual(fresh)) throw new Exception($"rewind: logits differ from a fresh run, max |diff| {rewound.Zip(fresh, (u, v) => Math.Abs(u - v)).Max():E2}");

        await dec.PrefillAsync(ids);
        var verTok = await dec.VerifyAsync(new[] { a, e, f });
        if (dec.Position != ids.Length + 3) throw new Exception($"after the check: position {dec.Position}, want {ids.Length + 3}");
        var line = $"{accelerator.AcceleratorType}: rewind = fresh run (bitwise, {fresh.Length} logits); one-forward check [{string.Join(",", verTok)}], step by step [{string.Join(",", stepTok)}]";
        Console.WriteLine("[Speculative] " + line);
        if (!verTok.SequenceEqual(stepTok)) throw new Exception(line);
        return line;
    });

    /// <summary>
    /// <see cref="SpeculativeGenerator"/> (greedy) produces EXACTLY the target's own greedy tokens (<see cref="GgufBatchDecoder.GenerateAsync"/>), token for token:
    /// with the same model as its draft (every proposal accepted) and with a draft that disagrees often (the same model plus a random LoRA), at k = 1, 4
    /// and 7 (the check's rows up to MaxBatch). Red check: the LoRA draft's own greedy output differs from the target's (else it would not test rejection).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task SpeculativeGenerator_Greedy_EqualsTheTargetsGreedy() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the batch decoder's fast backends (CUDA, OpenCL, WebGPU)");
        var gguf = await TinyLlamaAsync(this);
        const int rank = 4; const float alpha = 8f, maxNew = 40;
        Dictionary<string, float[]> adapters;
        using (var trainer = GgufLoraTrainer.Create(accelerator, gguf, new LoraOptions { Targets = new[] { "attn_q", "attn_v", "ffn_up" }, Rank = rank, Alpha = alpha, Seed = 3 }))
        {
            var r0 = new Random(21);
            adapters = await trainer.GetAdaptersAsync();
            foreach (var key in adapters.Keys.Where(key => key.EndsWith("lora_B.weight")).ToList())
                adapters[key] = adapters[key].Select(_ => (float)((r0.NextDouble() * 2 - 1) * 0.2)).ToArray();
        }
        using var target = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(gguf), 128, 8, null);
        using var same = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(gguf), 128, 8, null);
        using var other = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(gguf), 128, 8, null);
        using var lora = new LoraRuntime(accelerator, adapters, rank, alpha);
        other.Lora = lora;
        var rng = new Random(8);
        var prompt = Enumerable.Range(0, 10).Select(_ => rng.Next(0, target.Vocab)).ToArray();
        var none = Array.Empty<int>();
        var want = (await target.GenerateAsync(prompt, 1, (int)maxNew, 0f, 1f, 1, none))[0];
        var otherOwn = (await other.GenerateAsync(prompt, 1, (int)maxNew, 0f, 1f, 1, none))[0];
        if (otherOwn.SequenceEqual(want)) throw new Exception("the LoRA draft's own greedy output equals the target's: it would not test a rejection");

        var report = new List<string>();
        bool ok = true;
        foreach (var (name, draft) in new[] { ("same", same), ("lora", other) })
            foreach (int k in new[] { 1, 4, 7 })
            {
                var spec = new SpeculativeGenerator(target, draft, k);
                var got = await spec.GenerateAsync(prompt, (int)maxNew, none);
                bool eq = got.SequenceEqual(want);
                if (name == "same" && spec.LastStats.Accepted != spec.LastStats.Proposed) eq = false;   // the same model accepts every proposal
                ok &= eq;
                report.Add($"{name} k={k}: {(eq ? "=" : "DIFFERS")} ({spec.LastStats.Rounds} target forwards for {got.Length} tokens, accepted {spec.LastStats.Accepted}/{spec.LastStats.Proposed})"
                    + (got.SequenceEqual(want) ? "" : $" got [{string.Join(",", got)}]"));
            }
        var line = $"{accelerator.AcceleratorType}: want [{string.Join(",", want)}] | " + string.Join(" | ", report);
        Console.WriteLine("[Speculative] " + line);
        if (!ok) throw new Exception(line);
        return line;
    });
}
