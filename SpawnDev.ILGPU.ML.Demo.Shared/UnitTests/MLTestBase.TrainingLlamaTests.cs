using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Training milestone M1 (Plans/training-autograd-lora-2026-11-04.md): a tiny f32 llama GGUF with GQA and its float64 torch
/// reference (tools/gen_tiny_llama_train_reference.py -> wwwroot/test-train/). Forward parity first: gradients are only
/// meaningful against a forward that already matches.
/// </summary>
public abstract partial class MLTestBase
{
    private async Task<(byte[] Gguf, JsonDocument Ref)> LoadTinyLlamaTrainFixture()
    {
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var gguf = await assets.GetByteArrayAsync("test-train/tiny-llama-train.gguf");
        var json = JsonDocument.Parse(await assets.GetStringAsync("test-train/tiny-llama-train-ref.json"));
        return (gguf, json);
    }

    /// <summary>
    /// The engine's llama forward on the tiny GGUF equals the float64 torch reference's base-model logits at every position
    /// (llama.cpp layout: permuted q/k with adjacent-pair rope, GQA 4:2, RMSNorm, SwiGLU, untied LM head). Added 2026-11-04.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_ForwardMatchesTorch() => await RunTest(async accelerator =>
    {
        var (gguf, refDoc) = await LoadTinyLlamaTrainFixture();
        using var _ = refDoc;
        var root = refDoc.RootElement;
        int vocab = root.GetProperty("config").GetProperty("vocab").GetInt32();
        var tokens = root.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = root.GetProperty("logits_base").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        using var session = InferenceSession.CreateFromGGUF(accelerator, gguf);
        using var ids = accelerator.Allocate1D(tokens);
        var outs = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids") });
        var logitsT = outs.TryGetValue("logits", out var lt) ? lt : outs.Values.First();
        int n = tokens.Length * vocab;
        if (logitsT.ElementCount < n) throw new Exception($"logits has {logitsT.ElementCount} values, expected {n} (all positions)");
        var got = await logitsT.Data.SubView(0, n).CopyToHostAsync();
        double worst = 0; int at = 0;
        for (int i = 0; i < n; i++)
        {
            double d = Math.Abs(got[i] - want[i]);
            if (d > worst) { worst = d; at = i; }
        }
        double scale = want.Max(Math.Abs);
        var line = $"{accelerator.AcceleratorType}: logits max |diff| {worst:E2} (max |logit| {scale:F2}) at position {at / vocab}, token {at % vocab}";
        Console.WriteLine("[Training] " + line);
        if (worst > 2e-4 * Math.Max(1, scale)) throw new Exception("forward does not match the torch reference: " + line);
        return line;
    });

    /// <summary>
    /// THE M1 gate: a LoRA training step through the graph autograd (GraphAutograd + GgufLoraTrainer) on the tiny llama equals float64
    /// torch with the same adapters (rank 4 on q and v, PEFT semantics): the masked next-token loss, every adapter gradient, and the
    /// adapters after one AdamW step. Added 2026-11-04.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_LoraStepMatchesTorch() => await RunTest(accelerator => TinyLlamaLoraStepCheck(accelerator, checkpoint: false));

    /// <summary>The M1 gate with per-layer activation checkpointing (LoraOptions.CheckpointLayers): the recomputed backward must equal torch exactly as the kept one does.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_LoraStepMatchesTorch_Checkpointed() => await RunTest(accelerator => TinyLlamaLoraStepCheck(accelerator, checkpoint: true));

    /// <summary>The M1 gate with the LM head and loss on the labelled positions only (LoraOptions.LossOnLabeledPositionsOnly) and checkpointing: same loss and gradients.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_LoraStepMatchesTorch_LabeledOnly() => await RunTest(accelerator => TinyLlamaLoraStepCheck(accelerator, checkpoint: true, labeledOnly: true));

    /// <summary>The same with the head's logits formed for three rows at a time: what a long answer and a large vocabulary come to. Same loss, gradients and step as torch's.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_LoraStepMatchesTorch_HeadInParts() => await RunTest(async accelerator =>
    {
        foreach (var (rows, vocab, bytes, want) in new[] { (825, 151936, 64L << 20, 104), (5, 151936, 64L << 20, 5), (825, 151936, 4L * 151936 * 7, 7), (10, 1000, 1L, 1), (100, 320, 4L * 320 * 20, 16) })
        {
            long was = Operators.HeadLossAndGradOperator.PartBytes; Operators.HeadLossAndGradOperator.PartBytes = bytes;
            try { int got = Operators.HeadLossAndGradOperator.RowsPerPart(rows, vocab); if (got != want) throw new Exception($"{rows} rows of {vocab} words in {bytes} bytes: parts of {got}, expected {want}"); }
            finally { Operators.HeadLossAndGradOperator.PartBytes = was; }
        }
        return await TinyLlamaLoraStepCheck(accelerator, checkpoint: true, labeledOnly: true, headRows: 3);
    });

    /// <summary>
    /// The head's operator by itself, against double precision: 40 rows of 256 words in parts of 8, of 7 with a rest of 5, and all at once give the mean loss and every row's gradient, and the pool then holds the logits of one part instead of all.
    /// (The tiny model cannot show that: the pool rounds up to powers of two, and there 3 rows take what 5 do.)
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Training_HeadLossAndGrad_HoldsOnePart() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("the loss on labelled rows is not trained on WebGL (GatherRowsGrad scatters)");
        const int R = 40, K = 16, C = 256; var rng = new Random(5); float[] Noise(int n, double size) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() - 0.5) * size)).ToArray();
        float[] h = Noise(R * K, 4), w = Noise(K * C, 2), labels = Enumerable.Range(0, R).Select(_ => (float)rng.Next(C)).ToArray(); double loss = 0; var gradient = new double[R * K];
        for (int r = 0; r < R; r++)
        {
            var z = new double[C]; for (int c = 0; c < C; c++) for (int k = 0; k < K; k++) z[c] += (double)h[r * K + k] * w[k * C + c];
            double most = z.Max(), sum = z.Sum(v => Math.Exp(v - most)); int label = (int)labels[r]; loss += (Math.Log(sum) + most - z[label]) / R;
            for (int k = 0; k < K; k++) for (int c = 0; c < C; c++) gradient[r * K + k] += (Math.Exp(z[c] - most) / sum - (c == label ? 1 : 0)) / R * w[k * C + c];
        }
        double scale = gradient.Max(g => Math.Abs(g)); var held = new List<long>(); var notes = new List<string>(); long was = Operators.HeadLossAndGradOperator.PartBytes;
        using var registry = new Operators.OperatorRegistry(accelerator); using var hB = accelerator.Allocate1D(h); using var wB = accelerator.Allocate1D(w); using var labelB = accelerator.Allocate1D(labels);
        try
        {
            foreach (int rows in new[] { 8, 7, R })
            {
                Operators.HeadLossAndGradOperator.PartBytes = 4L * C * rows; using var lossB = accelerator.Allocate1D<float>(1); using var gradientB = accelerator.Allocate1D<float>(R * K);
                var ctx = MakeOpCtx(accelerator, [new Tensor(hB.View, [1, R, K]), new Tensor(wB.View, [K, C]), new Tensor(labelB.View, [R])], [new Tensor(lossB.View, [1]), new Tensor(gradientB.View, [1, R, K])], registry: registry);
                using var pool = ctx.Pool; registry.Resolve("HeadLossAndGrad").Execute(ctx); await accelerator.SynchronizeAsync(); held.Add(pool.FreeBucketedBytes);
                double lossOff = Math.Abs((await lossB.CopyToHostAsync<float>(0, 1))[0] - loss); var got = await gradientB.CopyToHostAsync<float>(0, R * K); double off = got.Select((g, i) => Math.Abs(g - gradient[i])).Max();
                notes.Add($"parts of {rows}: loss off by {lossOff:E1} of {loss:F3}, gradient by {off / scale:E1}, {held[^1]:N0} bytes held");
                if (!(lossOff <= 3e-5 * loss && off <= 3e-5 * scale)) throw new Exception("not the loss and gradient of double precision: " + string.Join("; ", notes));
            }
        }
        finally { Operators.HeadLossAndGradOperator.PartBytes = was; }
        if (held[2] - held[0] < 4L * C * (R - 8)) throw new Exception("parts save no memory: " + string.Join("; ", notes));
        return string.Join("; ", notes);
    });

    /// <summary>A trainer from a stream that can only be read asynchronously, as a file in a browser is, begins where the one from the bytes begins: same loss, same gradients.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_FromAStream_IsTheSameTrainer() => await RunTest(async accelerator =>
    {
        var (gguf, refDoc) = await LoadTinyLlamaTrainFixture(); using var _ = refDoc; var tokens = refDoc.RootElement.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
        var labels = tokens.Select((_, t) => t < tokens.Length - 1 ? tokens[t + 1] : -100).ToArray(); var options = new SpawnDev.ILGPU.ML.Training.LoraOptions { Targets = new[] { "attn_q", "attn_v" }, Rank = 4, Seed = 3 };
        using var bytes = SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.Create(accelerator, gguf, options); float want = await bytes.StepAsync(tokens, labels, update: false); var gradients = await bytes.GetGradientsAsync();
        var file = new AsyncReads(gguf); var stages = new List<string>(); SpawnDev.ILGPU.ML.Training.GgufLoraTrainer streamed;
        await using (file) streamed = await SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.CreateFromStreamAsync(accelerator, file, options, (stage, _) => stages.Add(stage));      // closed before the first step
        using (streamed)
        {
            float loss = await streamed.StepAsync(tokens, labels, update: false); if (loss != want) throw new Exception($"loss {loss} from the stream, {want} from the bytes");
            foreach (var (name, g) in await streamed.GetGradientsAsync()) if (!g.SequenceEqual(gradients[name])) throw new Exception($"{name}: another gradient");
            if (stages.Count == 0 || gradients.Values.All(g => g.All(v => v == 0))) throw new Exception($"{stages.Count} progress reports, or no gradient at all: this tests nothing");
        }
    });

    /// <summary>Training reads every position's logits, also in an app that asked for the last position's only (what generating text needs).</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_IgnoresTheLastPositionSwitch() => await RunTest(async accelerator =>
    {
        var (gguf, refDoc) = await LoadTinyLlamaTrainFixture(); using var _ = refDoc; var tokens = refDoc.RootElement.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
        var labels = tokens.Select((_, t) => t < tokens.Length - 1 ? tokens[t + 1] : -100).ToArray(); var options = new SpawnDev.ILGPU.ML.Training.LoraOptions { Targets = new[] { "attn_q", "attn_v" }, Rank = 4, Seed = 3 };
        var losses = new List<float>(); bool was = GGUF.GGUFGraphBuilder.EnableLastPositionLogits;
        try
        {
            foreach (var (last, stream) in new[] { (false, false), (true, false), (true, true) })
            {
                GGUF.GGUFGraphBuilder.EnableLastPositionLogits = last;
                using var trainer = stream ? await SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.CreateFromStreamAsync(accelerator, new MemoryStream(gguf, writable: false), options) : SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.Create(accelerator, gguf, options);
                losses.Add(await trainer.StepAsync(tokens, labels, update: false));
            }
        }
        finally { GGUF.GGUFGraphBuilder.EnableLastPositionLogits = was; }
        if (losses.Any(l => l != losses[0] || !(l > 0))) throw new Exception($"losses {string.Join(", ", losses)}: the switch reaches the training graph");
    });

    /// <summary>A trainer that cannot be built (rank 1 on this model: its adapters would be 64 values, which the loader keeps as constants) gives the model back.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_ARefusedRank_GivesTheModelBack() => await RunTest(async accelerator =>
    {
        var (gguf, refDoc) = await LoadTinyLlamaTrainFixture(); using var _ = refDoc; long Held() => accelerator.AllocatedDeviceBytes;
        var options = new SpawnDev.ILGPU.ML.Training.LoraOptions { Targets = new[] { "attn_q", "attn_v" }, Rank = 1 }; await accelerator.SynchronizeAsync(); long before = Held(); string? why = null;
        foreach (bool stream in new[] { false, true })
        {
            try { using var t = stream ? await SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.CreateFromStreamAsync(accelerator, new MemoryStream(gguf, writable: false), options) : SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.Create(accelerator, gguf, options); }
            catch (NotSupportedException ex) { why = ex.Message; }
            if (why?.Contains("LoRA tensors must exceed 64") != true) throw new Exception($"ended with {why ?? "a trainer"}: this tests nothing");
            await accelerator.SynchronizeAsync(); long left = Held() - before;
            if (left >= 16_000) throw new Exception($"{left} bytes are still on the device after a trainer that was refused ({(stream ? "stream" : "bytes")}, a file of {gguf.Length})");
        }
    });

    private async Task<string> TinyLlamaLoraStepCheck(Accelerator accelerator, bool checkpoint, bool labeledOnly = false, int headRows = 0)
    {
        long partBytes = Operators.HeadLossAndGradOperator.PartBytes;
        try { return await TinyLlamaLoraStepCheckIn(accelerator, checkpoint, labeledOnly, headRows); }
        finally { Operators.HeadLossAndGradOperator.PartBytes = partBytes; }
    }

    private async Task<string> TinyLlamaLoraStepCheckIn(Accelerator accelerator, bool checkpoint, bool labeledOnly, int headRows)
    {
        if (labeledOnly && accelerator.AcceleratorType == AcceleratorType.WebGL)
            throw new UnsupportedTestException("the labelled-positions loss scatters rows (GatherRowsGrad), which WebGL cannot");
        var (gguf, refDoc) = await LoadTinyLlamaTrainFixture();
        using var _ = refDoc;
        var root = refDoc.RootElement;
        var cfg = root.GetProperty("config");
        var tokens = root.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
        int lossFrom = root.GetProperty("loss_from").GetInt32();
        var labels = new int[tokens.Length];
        for (int t = 0; t < tokens.Length; t++) labels[t] = t >= lossFrom && t < tokens.Length - 1 ? tokens[t + 1] : -100;
        var lora = root.GetProperty("lora").EnumerateObject().ToDictionary(p => p.Name, p => p.Value);
        float[] Arr(JsonElement e, string key) => e.GetProperty(key).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var initial = lora.ToDictionary(kv => kv.Key, kv => Arr(kv.Value, "value"));
        var options = new SpawnDev.ILGPU.ML.Training.LoraOptions
        {
            Targets = new[] { "attn_q", "attn_v" },
            Rank = cfg.GetProperty("rank").GetInt32(), Alpha = cfg.GetProperty("alpha").GetSingle(),
            LearningRate = cfg.GetProperty("lr").GetSingle(), Beta1 = cfg.GetProperty("beta1").GetSingle(), Beta2 = cfg.GetProperty("beta2").GetSingle(),
            Epsilon = cfg.GetProperty("adam_eps").GetSingle(), WeightDecay = cfg.GetProperty("weight_decay").GetSingle(),
            Initial = initial,
            CheckpointLayers = checkpoint,
            LossOnLabeledPositionsOnly = labeledOnly,
        };
        using var trainer = SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.Create(accelerator, gguf, options);
        if (headRows > 0)
        {
            Operators.HeadLossAndGradOperator.PartBytes = 4L * trainer.VocabSize * headRows; int marked = labels.Count(l => l != -100);
            if (marked <= headRows) throw new Exception($"{marked} labelled rows in parts of {headRows}: this tests nothing");
        }
        if (trainer.Adapters.Count != lora.Count / 2) throw new Exception($"{trainer.Adapters.Count} adapters, expected {lora.Count / 2}");

        float loss = await trainer.StepAsync(tokens, labels, update: true);
        double wantLoss = root.GetProperty("loss").GetDouble();
        var notes = new List<string> { $"loss {loss:F6} (torch {wantLoss:F6})" };
        if (Math.Abs(loss - wantLoss) > 1e-4 * Math.Max(1, Math.Abs(wantLoss))) throw new Exception("loss differs from torch: " + notes[0]);

        var grads = await trainer.GetGradientsAsync();
        var after = await trainer.GetAdaptersAsync();
        double worstGrad = 0, worstAfter = 0; string atGrad = "", atAfter = "";
        foreach (var (name, e) in lora)
        {
            var wantG = Arr(e, "grad"); var g = grads[name];
            double scale = Math.Max(1e-3, wantG.Max(Math.Abs));
            for (int i = 0; i < wantG.Length; i++) { double d = Math.Abs(g[i] - wantG[i]) / scale; if (d > worstGrad) { worstGrad = d; atGrad = $"{name}[{i}] {g[i]:G6} vs {wantG[i]:G6}"; } }
            var wantA = Arr(e, "after_adamw"); var a = after[name];
            for (int i = 0; i < wantA.Length; i++) { double d = Math.Abs(a[i] - wantA[i]); if (d > worstAfter) { worstAfter = d; atAfter = $"{name}[{i}] {a[i]:G6} vs {wantA[i]:G6}"; } }
        }
        notes.Add($"adapter grads max relative diff {worstGrad:E2} ({atGrad})");
        notes.Add($"after AdamW max |diff| {worstAfter:E2} ({atAfter})");
        var line = $"{accelerator.AcceleratorType}{(checkpoint ? " checkpointed" : "")}{(labeledOnly ? " labeled-only" : "")}: " + string.Join("; ", notes);
        Console.WriteLine("[Training] " + line);
        if (worstGrad > 1e-3) throw new Exception("adapter gradients differ from torch: " + line);
        // One AdamW step moves each element by ~lr (1e-2) in the gradient's sign direction; a sign error or a wrong bias correction is ~1e-2.
        if (worstAfter > 1e-4) throw new Exception("AdamW step differs from torch: " + line);

        // PEFT files: save, read back with the engine's safetensors parser, equal to the live adapters; a trainer started from the file
        // reproduces the same forward loss (no update) as the trained one.
        var (st, configJson) = await trainer.SaveAdaptersAsync("tiny-llama-train");
        var loaded = SpawnDev.ILGPU.ML.Training.LoraAdapterFile.ReadSafeTensors(st);
        foreach (var (name, v) in after)
            if (!loaded.TryGetValue(name, out var l) || !l.SequenceEqual(v)) throw new Exception($"safetensors round trip changed {name}");
        using var cfgDoc = JsonDocument.Parse(configJson);
        if (cfgDoc.RootElement.GetProperty("r").GetInt32() != options.Rank || cfgDoc.RootElement.GetProperty("peft_type").GetString() != "LORA")
            throw new Exception("adapter_config.json: " + configJson);
        float lossTrained = await trainer.StepAsync(tokens, labels, update: false);
        options.Initial = loaded;
        using (var reloaded = SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.Create(accelerator, gguf, options))
        {
            float lossReloaded = await reloaded.StepAsync(tokens, labels, update: false);
            if (lossReloaded != lossTrained) throw new Exception($"reloaded adapters give loss {lossReloaded}, the trained ones {lossTrained}");
            line += $"; saved {st.Length} B PEFT safetensors, reloaded loss {lossReloaded:F6} == trained";
        }
        return line;
    }

    /// <summary>
    /// Gradient accumulation (GgufLoraTrainer.AccumulateAsync / ApplyAsync): accumulating the same sequence twice and applying is one AdamW step on
    /// the mean of two identical gradients, which is the gradient itself exactly (2g * 0.5 = g in float), so the adapters after it must equal
    /// torch's single step, as StepAsync's do. Added 2026-11-04.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Training_TinyLlama_AccumulateTwiceEqualsOneStep() => await RunTest(async accelerator =>
    {
        var (gguf, refDoc) = await LoadTinyLlamaTrainFixture();
        using var _ = refDoc;
        var root = refDoc.RootElement;
        var cfg = root.GetProperty("config");
        var tokens = root.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
        int lossFrom = root.GetProperty("loss_from").GetInt32();
        var labels = tokens.Select((_, t) => t >= lossFrom && t < tokens.Length - 1 ? tokens[t + 1] : -100).ToArray();
        var lora = root.GetProperty("lora").EnumerateObject().ToDictionary(p => p.Name, p => p.Value);
        float[] Arr(JsonElement e, string key) => e.GetProperty(key).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var options = new SpawnDev.ILGPU.ML.Training.LoraOptions
        {
            Targets = new[] { "attn_q", "attn_v" },
            Rank = cfg.GetProperty("rank").GetInt32(), Alpha = cfg.GetProperty("alpha").GetSingle(),
            LearningRate = cfg.GetProperty("lr").GetSingle(), Beta1 = cfg.GetProperty("beta1").GetSingle(), Beta2 = cfg.GetProperty("beta2").GetSingle(),
            Epsilon = cfg.GetProperty("adam_eps").GetSingle(), WeightDecay = cfg.GetProperty("weight_decay").GetSingle(),
            Initial = lora.ToDictionary(kv => kv.Key, kv => Arr(kv.Value, "value")),
        };
        using var trainer = SpawnDev.ILGPU.ML.Training.GgufLoraTrainer.Create(accelerator, gguf, options);
        float l1 = await trainer.AccumulateAsync(tokens, labels);
        float l2 = await trainer.AccumulateAsync(tokens, labels);
        if (l1 != l2) throw new Exception($"the same sequence gave two losses before any update: {l1} vs {l2}");
        if (trainer.AccumulatedSequences != 2) throw new Exception($"AccumulatedSequences {trainer.AccumulatedSequences}");
        await trainer.ApplyAsync();
        var after = await trainer.GetAdaptersAsync();
        double worst = 0;
        foreach (var (name, e) in lora)
        {
            var want = Arr(e, "after_adamw"); var got = after[name];
            for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(got[i] - want[i]));
        }
        var line = $"{accelerator.AcceleratorType}: loss {l1:F6} x2, after accumulate+apply max |diff| vs torch's step {worst:E2}";
        if (worst > 1e-4) throw new Exception("accumulated step differs from torch's single step: " + line);
        if (trainer.Step != 1 || trainer.AccumulatedSequences != 0) throw new Exception($"Step {trainer.Step}, AccumulatedSequences {trainer.AccumulatedSequences} after ApplyAsync");
        return line;
    });
}

// a file of a browser: there is no synchronous Read
file sealed class AsyncReads(byte[] bytes) : MemoryStream(bytes)
{
    public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException("read synchronously");
    public override int Read(Span<byte> buffer) => throw new NotSupportedException("read synchronously");
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken ct) => Task.FromResult(Take(buffer.AsSpan(offset, count)));
    public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken ct = default) => new(Take(buffer.Span));
    private int Take(Span<byte> to) { int n = (int)Math.Min(to.Length, Length - Position); bytes.AsSpan((int)Position, n).CopyTo(to); Position += n; return n; }
}
