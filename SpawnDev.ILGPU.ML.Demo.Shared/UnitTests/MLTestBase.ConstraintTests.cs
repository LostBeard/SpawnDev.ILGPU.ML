using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // A form given as a rule over what was written so far. `everyRow`: it calls every drawn token a misfit, so that each one comes from a row whose unfitting tokens were left out: what the answer has to be.
    private sealed class RuleForm(Func<IReadOnlyList<int>, int, bool> rule, bool everyRow = false) : TokenConstraint
    {
        public readonly List<int> Written = new(); public int Misfits;
        public override bool Fits(int token) { bool fits = !everyRow && rule(Written, token); if (!fits) Misfits++; return fits; }
        public override void Add(int token) { if (!rule(Written, token)) throw new Exception($"token {token} was written at place {Written.Count} and does not fit"); Written.Add(token); }
        public override void LeaveOut(Span<float> logits) { for (int i = 0; i < logits.Length; i++) if (!rule(Written, i)) logits[i] = float.NegativeInfinity; }
    }
    private static bool Con_Batches(Accelerator a) => a.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU;
    // every matrix in blocks: the batch engine reads none in F32
    private static byte[] Con_BatchModel() => WithVocabulary(BuildTinyQuantizedLlamaGGUF(256, 32, 512, 256, new Random(7), table: GGMLType.Q6_K));
    // two tokens of five fit, others at each place, and at every seventh place a single one
    private static bool Con_Narrow(IReadOnlyList<int> said, int token) => said.Count % 7 == 5 ? token == 3 + said.Count % 20 : (token + 2 * said.Count) % 5 < 2;
    // everything fits but at places 13 and 14: long enough for steps to run ahead, and then one of them was for nothing
    private static bool Con_Seldom(IReadOnlyList<int> said, int token) => said.Count is not (13 or 14) || token == 4 + said.Count;

    /// <summary>
    /// <see cref="GenerationConfig.Constraint"/>, both engines: every token fits; a greedy answer (with and without a penalty) is the one that comes from leaving out what does not fit at EVERY step, and each of its tokens is the best
    /// fitting one of a fresh prompt; a form that everything fits changes nothing, drawn answers included; an answer ends where the form lets it end and nowhere else; a form that nothing fits ends the answer with an exception; and the question
    /// after each is answered as by a new generator. Models: K/V rows alone (llama), where steps run ahead and are taken back, and states of one cursor (LFM2), where none may.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task<string> GgufGenerator_Constraint_HoldsTheAnswerToItsForm() => await RunTestWithResult(async accelerator =>
    {
        const int Long = 24, Context = 256; bool saved = GgufGenerator.EnablePrefixCache, few = accelerator.AcceleratorType == AcceleratorType.CPU; var report = new List<string>();
        var prompt = Enumerable.Range(0, 24).Select(i => 8 + 5 * i % 23).ToArray();
        bool records = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.Cuda;
        var models = new List<(string Name, byte[] File, GgufEngine Engine, bool States)>
        {
            ("llama", WithVocabulary(BuildTinyQuantizedLlamaGGUF(256, 32, 320, Context, new Random(7))), GgufEngine.Generator, false),
            ("lfm2", WithVocabulary(BuildTinyLfm2GGUF(256, 32, 320, Context, 3, new Random(11))), GgufEngine.Generator, true),
        };
        if (Con_Batches(accelerator)) models.Insert(1, ("llama, batch engine", Con_BatchModel(), GgufEngine.BatchDecoder, false));
        var ways = new (string Name, Func<GenerationConfig> Config, bool Greedy)[]
        {
            ("greedy", () => new() { MaxNewTokens = Long, IgnoreEos = true }, true),
            ("greedy with a penalty", () => new() { MaxNewTokens = Long, IgnoreEos = true, RepetitionPenalty = 1.6f, RepeatLastN = 8 }, true),
            ("top-p with a penalty", () => new() { MaxNewTokens = Long, IgnoreEos = true, Strategy = "top_p", TopP = 0.95f, Temperature = 1.5f, RepetitionPenalty = 1.1f, Seed = 5 }, false),
            ("top-k that the device leaves to the host", () => new() { MaxNewTokens = Long, IgnoreEos = true, Strategy = "top_k", TopK = 1000, Temperature = 1.5f, Seed = 9 }, false),
        };
        if (few) { ways = ways[1..2]; models.RemoveRange(1, models.Count - 1); }      // the CPU accelerator takes minutes for all of them
        static string Said(IEnumerable<int> tokens) => string.Join(' ', tokens);
        try
        {
            GgufGenerator.EnablePrefixCache = true;
            foreach (var (model, file, engine, states) in models)
            {
                Task<GgufGenerator> New() => GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), Context, ownsStream: true, drafts: false, engine: engine);
                using var gen = await New(); using var fresh = await New();
                int misfits = 0, thrownAway = 0, ahead = 0; bool batch = engine == GgufEngine.BatchDecoder;

                async Task<(int[] Tokens, RuleForm Form, GenerationResult Result)> Ask(GgufGenerator g, int[] ids, Func<GenerationConfig> config, Func<IReadOnlyList<int>, int, bool> rule, bool everyRow = false, int? stop = null, int? length = null)
                {
                    var form = new RuleForm(rule, everyRow); var c = config(); c.Constraint = form; if (length is { } l) c.MaxNewTokens = l;
                    var r = await g.GenerateAsync(ids, c, stopTokenIds: stop is { } s ? new[] { s } : null);
                    var want = r.StopTokenId is { } end ? r.GeneratedTokenIds.Append(end) : r.GeneratedTokenIds;
                    if (!form.Written.SequenceEqual(want)) throw new Exception($"{model}: the form was given {Said(form.Written)}, the answer is {Said(want)}");
                    if (g.TokensDrawnAgain != form.Misfits && !(batch && g.TokensDrawnAgain == form.Misfits - 1)) throw new Exception($"{model}: {form.Misfits} misfits, {g.TokensDrawnAgain} tokens drawn again");      // the batch engine draws one token past the length
                    return (r.GeneratedTokenIds, form, r);
                }
                // the question after an answer goes on from the rows that answer left
                async Task After(string what, int[] ids, IEnumerable<int> answer)
                {
                    if (few) return;
                    var next = ids.Concat(answer).Concat(new[] { 9, 14, 21 }).ToArray(); GenerationConfig C() => new() { MaxNewTokens = 6, IgnoreEos = true };
                    var got = await gen.GenerateAsync(next, C()); int reused = gen.LastReusedPrefix; GgufGenerator.EnablePrefixCache = false; var want = await fresh.GenerateAsync(next, C()); GgufGenerator.EnablePrefixCache = true;
                    if (!got.GeneratedTokenIds.SequenceEqual(want.GeneratedTokenIds)) throw new Exception($"{model}, the question after {what}: {Said(got.GeneratedTokenIds)}, a new generator says {Said(want.GeneratedTokenIds)}");
                    if (!states && reused == 0) throw new Exception($"{model}, the question after {what} read everything again");
                }

                foreach (var (way, config, greedy) in ways)
                {
                    foreach (var (rule, name) in new (Func<IReadOnlyList<int>, int, bool>, string)[] { (Con_Narrow, "narrow"), (Con_Seldom, "seldom") })
                    {
                        string what = $"{way}, {name} form"; var (got, form, _) = await Ask(gen, prompt, config, rule); misfits += form.Misfits; thrownAway += gen.StepsAheadForNothing; ahead += gen.StepsRunAhead;
                        if (got.Length != Long) throw new Exception($"{model}, {what}: {got.Length} tokens");
                        if (form.Misfits == 0) throw new Exception($"{model}, {what}: every drawn token fitted, this tests nothing");
                        if (states && gen.StepsRunAhead != 0) throw new Exception($"{model}, {what}: {gen.StepsRunAhead} steps ran ahead of a token that might not fit, in a model that cannot take one back");
                        await After(what, prompt, got);
                        if (!greedy) continue;
                        var (masked, _, _) = await Ask(gen, prompt, config, rule, everyRow: true);
                        if (!got.SequenceEqual(masked)) throw new Exception($"{model}, {what}: {Said(got)}, and with every row masked {Said(masked)}");
                        if (config().RepetitionPenalty != 1f || few) continue;
                        // the same, token by token, from a prompt that is read anew: nothing recorded, no step ahead, no rows kept
                        GgufGenerator.EnablePrefixCache = false;
                        foreach (int i in new[] { 1, 5, 13, 14, Long - 1 })
                        {
                            var (one, _, _) = await Ask(fresh, prompt.Concat(got[..i]).ToArray(), config, (said, t) => rule(got[..i].Concat(said).ToArray(), t), everyRow: true, length: 1);
                            if (one[0] != got[i]) throw new Exception($"{model}, {what}: token {i} is {got[i]}, the best fitting one behind the {i} before it is {one[0]}");
                        }
                        GgufGenerator.EnablePrefixCache = true;
                    }
                    var open = await gen.GenerateAsync(prompt, config()); var (same, all, _) = await Ask(gen, prompt, config, (_, _) => true);
                    if (all.Misfits != 0 || !same.SequenceEqual(open.GeneratedTokenIds)) throw new Exception($"{model}, {way}: with a form that everything fits {Said(same)}, without one {Said(open.GeneratedTokenIds)}");
                }

                // where an answer ends: `stop` fits at place 12 alone, and nothing else does there; the model would say it sooner, or not at all
                var plain = ways[0].Config; int stop = (await gen.GenerateAsync(prompt, plain())).GeneratedTokenIds[2]; bool Ends(IReadOnlyList<int> said, int token) => (token == stop) == (said.Count == 12);
                foreach (var (way, config, _) in ways)
                {
                    var (got, _, r) = await Ask(gen, prompt, config, Ends, stop: stop);
                    if (got.Length != 12 || r.Stop != StopReason.StopToken || r.StopTokenId != stop) throw new Exception($"{model}, {way}: the form ends at 12 tokens, the answer has {got.Length} and ended with {r.Stop} {r.StopTokenId}");
                    await After($"{way}, a stop token", prompt, got.Append(stop));
                }
                var (cut, _, atLength) = await Ask(gen, prompt, plain, Ends, stop: stop, length: 8); if (cut.Length != 8 || atLength.Stop != StopReason.Length) throw new Exception($"{model}: {cut.Length} tokens of 8, ended with {atLength.Stop}");

                // nothing fits at place 5
                try { await Ask(gen, prompt, plain, (said, _) => said.Count != 5); throw new Exception($"{model}: an answer that cannot go on went on"); } catch (InvalidOperationException e) when (e.Message.Contains("no token fits")) { }
                var anew = await gen.GenerateAsync(prompt, plain()); GgufGenerator.EnablePrefixCache = false; var expected = await fresh.GenerateAsync(prompt, plain()); GgufGenerator.EnablePrefixCache = true;
                if (!anew.GeneratedTokenIds.SequenceEqual(expected.GeneratedTokenIds)) throw new Exception($"{model}: behind an answer that could not go on {Said(anew.GeneratedTokenIds)}, a new generator says {Said(expected.GeneratedTokenIds)}");

                if (records && model == "llama" && (ahead == 0 || thrownAway == 0)) throw new Exception($"{model}: {ahead} steps ran ahead, {thrownAway} of them for nothing: taking one back was not tested");
                report.Add($"{model}: {misfits} misfits, {ahead} steps ahead, {thrownAway} thrown away");
            }
        }
        finally { GgufGenerator.EnablePrefixCache = saved; }
        string line = $"[constraint] {string.Join("; ", report)}"; Console.WriteLine(line); return line;
    });

    /// <summary>The batch engine with three answers at once, each held to a form of its own: every token fits its own answer's form, and the greedy answers are those that come from leaving out what does not fit at every step.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task GgufBatchDecoder_Constraints_OneForEachSequence() => await RunTest(async accelerator =>
    {
        if (!Con_Batches(accelerator)) throw new UnsupportedTestException("the batch engine runs on CUDA, OpenCL and WebGPU");
        var file = Con_BatchModel(); var prompt = Enumerable.Range(0, 24).Select(i => 8 + 5 * i % 23).ToArray();
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), 256, 3);
        var rules = new Func<IReadOnlyList<int>, int, bool>[] { Con_Narrow, (said, t) => (t + said.Count) % 3 == 1, Con_Seldom };
        foreach (var (what, temperature, penalty) in new[] { ("greedy", 0f, 1f), ("greedy with a penalty", 0f, 1.6f), ("drawn, with a penalty", 1.4f, 1.2f) })
        {
            async Task<(int[][] Answers, RuleForm[] Forms)> Run(bool everyRow)
            {
                var forms = rules.Select(r => new RuleForm(r, everyRow)).ToArray();
                var answers = await dec.GenerateAsync(prompt, 3, 20, temperature, 0.95f, 5, Array.Empty<int>(), repetitionPenalty: penalty, repeatLastN: 8, constraints: forms);
                for (int s = 0; s < 3; s++) if (answers[s].Length != 20 || !answers[s].SequenceEqual(forms[s].Written)) throw new Exception($"{what}: answer {s} is {string.Join(' ', answers[s])}, its form was given {string.Join(' ', forms[s].Written)}");
                return (answers, forms);
            }
            var (got, held) = await Run(false); if (held.Any(f => f.Misfits == 0)) throw new Exception($"{what}: misfits {string.Join(", ", held.Select(f => f.Misfits))}, this tests nothing");
            if (temperature > 0f) continue;
            var (masked, _) = await Run(true);
            for (int s = 0; s < 3; s++) if (!got[s].SequenceEqual(masked[s])) throw new Exception($"{what}, answer {s}: {string.Join(' ', got[s])}, and with every row masked {string.Join(' ', masked[s])}");
            // a token that was drawn again has to reach the device, for the next step and for the penalty: both runs above would lose it alike, the way that draws on the host does not
            if (!dec.DeviceSampling) continue;
            dec.DeviceSampling = false; int[][] host; try { (host, _) = await Run(false); } finally { dec.DeviceSampling = true; }
            for (int s = 0; s < 3; s++) if (!got[s].SequenceEqual(host[s])) throw new Exception($"{what}, answer {s}: {string.Join(' ', got[s])}, drawn on the host {string.Join(' ', host[s])}");
        }
        var one = new RuleForm(Con_Narrow);
        try { await dec.GenerateAsync(prompt, 2, 4, 0f, 1f, 1, Array.Empty<int>(), constraints: new[] { one, one }); throw new Exception("two answers shared a form"); } catch (ArgumentException) { }
    });

    /// <summary>The ONNX text pipeline with a form: greedy answers are those that come from leaving out what does not fit at every step, drawn ones fit too, a form that everything fits changes nothing, and the end token ends the answer where the form allows it.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task TextGen_Constraint_HoldsTheAnswerToItsForm() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var c = (await TinyDecoderCases(http))[1];
        using var pipeline = new TextGenerationPipeline(InferenceSession.CreateFromFile(accelerator, await http.GetByteArrayAsync("references/gpt2/tiny_merged.onnx"), enableOptimization: false), accelerator);
        async Task<(int[] Tokens, RuleForm Form)> Ask(GenerationConfig config, Func<IReadOnlyList<int>, int, bool> rule, bool everyRow = false)
        {
            var form = new RuleForm(rule, everyRow); config.Constraint = form; var r = await pipeline.GenerateAsync(c.Prompt, 16, config);
            if (!form.Written.Take(r.GeneratedTokenCount).SequenceEqual(r.GeneratedTokenIds)) throw new Exception($"the form was given {string.Join(' ', form.Written)}, the answer is {string.Join(' ', r.GeneratedTokenIds)}");
            return (r.GeneratedTokenIds.ToArray(), form);
        }
        GenerationConfig Greedy() => new() { Strategy = "greedy" }; GenerationConfig Drawn() => new() { Strategy = "top_p", TopP = 0.95f, Temperature = 1.2f, RepetitionPenalty = 1.2f, Seed = 5 };
        foreach (var rule in new Func<IReadOnlyList<int>, int, bool>[] { Con_Narrow, Con_Seldom })
        {
            var (got, form) = await Ask(Greedy(), rule); var (masked, _) = await Ask(Greedy(), rule, everyRow: true); var (drawn, its) = await Ask(Drawn(), rule);
            if (got.Length != 16 || drawn.Length != 16 || form.Misfits == 0 || its.Misfits == 0) throw new Exception($"{got.Length} and {drawn.Length} tokens, {form.Misfits} and {its.Misfits} misfits: this tests nothing");
            if (!got.SequenceEqual(masked)) throw new Exception($"{string.Join(' ', got)}, and with every row masked {string.Join(' ', masked)}");
        }
        foreach (var config in new[] { Greedy, Drawn })
        {
            var open = await pipeline.GenerateAsync(c.Prompt, 16, config()); var (same, all) = await Ask(config(), (_, _) => true);
            if (all.Misfits != 0 || !same.SequenceEqual(open.GeneratedTokenIds)) throw new Exception($"with a form that everything fits {string.Join(' ', same)}, without one {string.Join(' ', open.GeneratedTokenIds)}");
        }
        const int End = 7; var ends = Greedy(); ends.EosTokenId = End; var (cut, last) = await Ask(ends, (said, t) => (t == End) == (said.Count == 5));
        if (cut.Length != 5 || last.Written.Count != 6 || last.Written[^1] != End) throw new Exception($"the form ends at 5 tokens: {string.Join(' ', cut)}, it was given {string.Join(' ', last.Written)}");
    });

    /// <summary>With drafts, right ones and wrong ones, an answer that is held to a form is the one without drafts: greedy and with a penalty, on CUDA also with recorded rounds.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Gemma4Draft_Constraint_SameAnswers() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"); var small = await http.GetByteArrayAsync("test-models/gemma4e-tiny-draft.gguf");
        using var plain = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: false, draftModel: new MemoryStream(small));
        using var drafted = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, draftModel: new MemoryStream(small));
        var rnd = new Random(11); int fewest = InferenceSession.MtpRounds.FewestTokensToRecordFor, right = 0, misfits = 0; bool saved = GgufGenerator.EnablePrefixCache;
        try
        {
            GgufGenerator.EnablePrefixCache = false;
            foreach (bool recorded in accelerator.AcceleratorType == AcceleratorType.Cuda && CudaDecodeCapture.Enabled ? new[] { false, true } : new[] { false })
                foreach (float penalty in new[] { 1f, 1.6f })
                    foreach (var (rule, name) in new (Func<IReadOnlyList<int>, int, bool>, string)[] { (Con_Narrow, "narrow"), (Con_Seldom, "seldom") })
                    {
                        InferenceSession.MtpRounds.FewestTokensToRecordFor = recorded ? 1 : int.MaxValue; var prompt = Enumerable.Range(0, 24).Select(_ => rnd.Next(4, 260)).ToArray();
                        async Task<int[]> Run(GgufGenerator g)
                        {
                            var form = new RuleForm(rule); var r = await g.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 24, IgnoreEos = true, RepetitionPenalty = penalty, Constraint = form });
                            if (!form.Written.Take(24).SequenceEqual(r.GeneratedTokenIds)) throw new Exception($"{name} form: it was given {string.Join(' ', form.Written)}, the answer is {string.Join(' ', r.GeneratedTokenIds)}");
                            misfits += form.Misfits; return r.GeneratedTokenIds;
                        }
                        var want = await Run(plain);
                        drafted.ConfigureRounds = r => { r.Oracle = p => p - prompt.Length is >= 0 and < 24 and var i && i % 5 != 4 ? want[i] : 7; r.Most = 4; r.Weighs = false; };
                        var got = await Run(drafted); if (!got.SequenceEqual(want)) throw new Exception($"{name} form, penalty {penalty}{(recorded ? ", recorded" : "")}: {string.Join(' ', got)}, without drafts {string.Join(' ', want)}");
                        right += drafted.LastDrafts?.Right ?? 0;
                    }
            if (right < 20 || misfits < 20) throw new Exception($"{right} right drafts, {misfits} misfits: this tests nothing");
        }
        finally { InferenceSession.MtpRounds.FewestTokensToRecordFor = fewest; GgufGenerator.EnablePrefixCache = saved; }
        Console.WriteLine($"[constraint] {accelerator.AcceleratorType}: {right} right drafts, {misfits} misfits");
    });
}
