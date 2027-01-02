using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="GgufGenerator.StepsAhead"/>: a chat has the same tokens whether a step is queued before its token was read or after. Greedy, with a penalty, drawn, and drawn where the device has to leave the draw to the host; answers
    /// that end at their length, at a stop token, at a cancel, with an exception from the caller and with the end of the context, each while a step is queued, and the question after each. Models: K/V rows alone (llama), states of one cursor (LFM2, Qwen3.5), and
    /// Qwen4 with its per-layer table and experts, where the token has to pass through the host. And llama on the batch engine (<see cref="GgufBatchDecoder.StepsAhead"/>), whose steps always run ahead on WebGPU and which draws everything on the device.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task<string> GgufGenerator_StepsAhead_SameTokens() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda)) throw new UnsupportedTestException("steps are queued ahead where they are recorded: WebGPU, CUDA");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        const int Long = 28, Context = 256; bool saved = GgufGenerator.EnablePrefixCache, wide = Kernels.DeviceSampler.Wide; var report = new List<string>();
        var prompt = Enumerable.Range(0, 24).Select(i => 8 + 5 * i % 23).ToArray();
        // Random weights often say the same two tokens in turn, and a stale token would hardly show in that: weights whose greedy answer has more to say.
        async Task<byte[]> Talkative(Func<Random, byte[]> build, int seed)
        {
            int best = 0; byte[] of = [];
            for (int s = seed; s < seed + 24 && best < 8; s++)
            {
                var file = WithVocabulary(build(new Random(s))); using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), Context, ownsStream: true, drafts: false, engine: GgufEngine.Generator); gen.StepsAhead = false;
                int kinds = (await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = Long, IgnoreEos = true })).GeneratedTokenIds!.Distinct().Count(); if (kinds > best) (best, of) = (kinds, file);
            }
            return best >= 3 ? of : throw new Exception($"no weights whose answer has 3 different tokens, the best have {best}");
        }
        const string Batch = "llama, batch engine";
        var models = new (string Name, byte[] File, bool States, bool Host)[]
        {
            ("llama", await Talkative(r => BuildTinyQuantizedLlamaGGUF(256, 32, 320, 256, r), 7), false, false), (Batch, await Talkative(r => BuildTinyQuantizedLlamaGGUF(256, 32, 512, 256, r, table: GGMLType.Q6_K), 7), false, false),
            ("lfm2", await Talkative(r => BuildTinyLfm2GGUF(256, 32, 320, 256, 3, r), 11), true, false),
            ("qwen35", await Talkative(r => BuildTinyQwen35GGUF(256, 32, 320, 256, r), 21), true, false),
            ("qwen4", await http.GetByteArrayAsync("test-models/qwen4exp-tiny.gguf"), true, true),
        };
        var ways = new (string Name, GenerationConfig Config, bool Draws)[]
        {
            ("greedy", new() { MaxNewTokens = Long, IgnoreEos = true }, false),
            ("greedy with a penalty", new() { MaxNewTokens = Long, IgnoreEos = true, RepetitionPenalty = 1.3f, RepeatLastN = 8 }, true),
            ("top-p with a penalty", new() { MaxNewTokens = Long, IgnoreEos = true, Strategy = "top_p", TopP = 0.95f, Temperature = 1.5f, RepetitionPenalty = 1.1f, Seed = 5 }, true),
            ("top-k that the device leaves to the host", new() { MaxNewTokens = Long, IgnoreEos = true, Strategy = "top_k", TopK = 1000, Temperature = 1.5f, Seed = 9 }, true),
        };
        try
        {
            GgufGenerator.EnablePrefixCache = true;
            foreach (var (model, file, states, host) in models)
                foreach (var (way, config, draws) in ways)
                {
                    Kernels.DeviceSampler.Wide = !way.Contains("leaves to the host"); bool batch = model == Batch, always = batch && accelerator.AcceleratorType == AcceleratorType.WebGPU; var engine = batch ? GgufEngine.BatchDecoder : GgufEngine.Generator;
                    // One chat of five questions. `stopAt`: the token that ends the second answer; it is chosen in the run without steps ahead.
                    async Task<(List<string> Answers, int Ahead, int ForNothing, int Fallbacks, int StopAt, int Kept)> Chat(bool ahead, int stopAt)
                    {
                        using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), Context, ownsStream: true, drafts: false, engine: engine);
                        gen.StepsAhead = ahead; var answers = new List<string>(); int most = 0, nothing = 0, kept = 0; var context = prompt.ToList();
                        async Task<GenerationResult> Ask(string what, IReadOnlyList<int>? stops = null, CancellationToken ct = default, Func<string, Task>? each = null)
                        {
                            var r = await gen.GenerateAsync(context.ToArray(), config, stopTokenIds: stops, onDelta: each, ct: ct); most = Math.Max(most, gen.StepsRunAhead); nothing += gen.StepsAheadForNothing; if (what == "the question after it") kept = gen.LastReusedPrefix;
                            answers.Add($"{what}: {r.Stop}, went on from {(states ? "-" : gen.LastReusedPrefix)}, {string.Join(' ', r.GeneratedTokenIds!)}"); context.AddRange(r.GeneratedTokenIds!); if (r.StopTokenId is { } s) context.Add(s); context.AddRange(new[] { 9, 14, 21 }); return r;
                        }
                        await Ask("to its length");
                        if (stopAt < 0)
                        {
                            // the token that comes up latest for the first time in the second answer, said by a generator of its own
                            using var other = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), Context, ownsStream: true, drafts: false, engine: engine); other.StepsAhead = false;
                            var said2 = (await other.GenerateAsync(context.ToArray(), config)).GeneratedTokenIds!.ToList(); stopAt = said2.Distinct().MaxBy(t => said2.IndexOf(t));
                        }
                        await Ask("to a stop token", new[] { stopAt }); await Ask("the question after it");
                        int said = 0; using (var cancel = new CancellationTokenSource()) await Ask("cancelled", ct: cancel.Token, each: _ => { if (++said == 11) cancel.Cancel(); return Task.CompletedTask; });
                        await Ask("the question after the cancel"); said = 0;
                        try { await gen.GenerateAsync(context.ToArray(), config, onDelta: _ => ++said == 11 ? throw new InvalidDataException("the reader is gone") : Task.CompletedTask); answers.Add("nobody threw"); } catch (InvalidDataException) { }
                        await Ask("the question after the exception");
                        // as far as the generator goes: one token less than the store has rows, behind a prompt that is cut when it leaves less than 64
                        int read = Math.Min(context.Count, Context - 1 - 64); config.MaxNewTokens = 2 * Context; GenerationResult last;
                        try { last = await Ask("to the end of the context"); } finally { config.MaxNewTokens = Long; }
                        if (read + last.GeneratedTokenIds!.Count() != Context - 1) throw new Exception($"{model}, {way}: the last answer has {last.GeneratedTokenIds!.Count()} tokens behind {read} of {Context}, this tests nothing");
                        return (answers, most, nothing, gen.DeviceSamplerFallbacks, stopAt, kept);
                    }
                    var one = await Chat(false, -1); var two = await Chat(true, one.StopAt);
                    for (int i = 0; i < one.Answers.Count; i++) if (one.Answers[i] != two.Answers[i]) throw new Exception($"{model}, {way}: waiting for each token\n  {one.Answers[i]}\nsteps ahead\n  {two.Answers[i]}");
                    if (one.Answers.Any(a => a.StartsWith("nobody")) || !one.Answers[1].Contains("StopToken") || !one.Answers[3].Contains("Cancelled")) throw new Exception($"{model}, {way}: an answer did not end the way it was to end, this tests nothing: {string.Join(" | ", one.Answers)}");
                    bool leftToHost = !batch && config.TopK > 256 && config.Strategy == "top_k"; if (!host && leftToHost != (two.Fallbacks > 0)) throw new Exception($"{model}, {way}: the host drew {two.Fallbacks} tokens");
                    int least = host || leftToHost ? 0 : Long - 6; bool none = host;
                    if (one.Ahead != 0 && !always || none && two.Ahead != 0 || two.Ahead < least) throw new Exception($"{model}, {way}: {two.Ahead} steps ran ahead ({one.Ahead} when none were to), at least {least} expected");
                    if (one.ForNothing != 0 || leftToHost && !none != (two.ForNothing > 0)) throw new Exception($"{model}, {way}: {two.ForNothing} steps were thrown away ({one.ForNothing} when none were to run ahead)");
                    // Behind a stop token the states are one token further when a step was queued: that token is part of the next question, so nothing is read twice.
                    if (one.Kept == 0 || two.Kept < one.Kept) throw new Exception($"{model}, {way}: the question after the stop token goes on from {two.Kept} tokens, and from {one.Kept} when each token is waited for");
                    report.Add($"{model} {way}: {two.Ahead}, thrown away {two.ForNothing}, kept behind a stop {one.Kept}/{two.Kept}");
                }
        }
        finally { GgufGenerator.EnablePrefixCache = saved; Kernels.DeviceSampler.Wide = wide; }
        string line = $"[steps ahead] same tokens; most steps ahead in one answer: {string.Join("; ", report)}"; Console.WriteLine(line); return line;
    });
}
