using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A tiny draft model for the tiny Gemma 4 E model (gemma4-assistant: blocks with queries only, over the big model's keys and values) against the float64 reference of tools/gemma4-ref/make_tiny_gemma4e.py: three drafts in a row behind 1, 4, 9 and
    /// 17 tokens, windowed blocks behind their window's end too. From the wrong hidden row, or one position off, a logit differs by more than 2 there.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Gemma4Draft_TinyModel_MatchesReference() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm(); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"); var small = await http.GetByteArrayAsync("test-models/gemma4e-tiny-draft.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma4e-tiny-draft.expected.json")).RootElement; var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();

        var model = GGUFParser.Parse(bytes); model.GivesHidden = true; var drafts = GGUFParser.Parse(small);
        try { GGUFGraphBuilder.BuildGraph(drafts); throw new Exception("a draft model was built without the model it drafts for"); } catch (NotSupportedException) { }
        if (GGUFGraphBuilder.WhyDraftModelDoesNotFit(drafts, model) is { } why) throw new Exception($"the model's own draft model does not fit: {why}");
        if (GGUFGraphBuilder.WhyDraftModelDoesNotFit(model, model) == null) throw new Exception("a Gemma 4 passes for a draft model");
        if (GGUFGraphBuilder.WhyDraftModelDoesNotFit(drafts, drafts) == null) throw new Exception("a draft model passes for the model it drafts for");
        drafts.DraftsFor = model; using var stream = new MemoryStream(bytes); using var other = new MemoryStream(small);
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, parsedHeader: model, lastPositionLogits: true); session.OutputsLiveUntilNextRun = true;
        session.AttachDraftModel(await InferenceSession.CreateFromGGUFStreamAsync(accelerator, other, parsedHeader: drafts));
        using var kv = Qwen4KvCache(accelerator, bytes, 64); session.EnableGGUFDecode(kv); double worst = 0; int compared = 0;
        try
        {
            foreach (var round in expected.GetProperty("rounds").EnumerateArray())
            {
                int fed = round.GetProperty("fed").GetInt32(); var ids = round.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray(); var want = round.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
                session.ResetGGUFDecode(); if (session.DraftsReady) throw new Exception("drafts can follow an empty context");
                using var prompt = accelerator.Allocate1D(tokens[..fed]); session.MtpFollows = true;
                await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(prompt.View, new[] { 1, fed }, "input_ids") }); session.MtpFollows = false;
                if (!session.DraftsReady) throw new Exception($"no drafts can follow {fed} tokens");
                var row = session.Drafter!.LastRow!; var h = new Tensor(row.View, new[] { 1, 1, (int)row.Length }, "h");
                for (int d = 0; d < ids.Length; d++)
                {
                    var (logits, own) = d == 0 ? await session.Drafter.FirstAsync(new[] { ids[0] }, h, fed) : await session.Drafter.MoreAsync(ids[d], h, fed, fed + d); h = own;
                    var got = await ReadTensor(accelerator, logits); if (got.Length != want[d].Length) throw new Exception($"{got.Length} logits, {want[d].Length} expected");
                    for (int i = 0; i < got.Length; i++)
                    {
                        double off = Math.Abs((double)got[i] - want[d][i]); worst = Math.Max(worst, off); compared++;
                        if (!(off < 3e-4)) throw new Exception($"behind {fed} tokens, draft {d}: logit {i} is {got[i]:G7}, expected {want[d][i]:G7}");
                    }
                }
            }
        }
        finally { session.DisableGGUFDecode(); }
        Console.WriteLine($"[Gemma 4 draft] {accelerator.AcceleratorType}: {compared} logits of 12 drafts, largest error {worst:E1}");
    });

    /// <summary>
    /// Answers with a draft model beside the big one are those without, wherever in a round they end (length, stop token), with drafts that are often right, never right, and the draft model's own; the prompt in one piece and in parts; and the next
    /// question goes on from where the answer ended. On CUDA and WebGPU once more with recorded rounds: the chain of drafts and the check are replayed there. Loaded with drafts: false, nothing drafts.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Gemma4Draft_Generator_SameAnswers() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"); var small = await http.GetByteArrayAsync("test-models/gemma4e-tiny-draft.gguf");
        long? budget = accelerator.DeviceMemoryBudgetBytes; accelerator.DeviceMemoryBudgetBytes ??= 2L << 30;      // as a page sets it: the per-layer table goes to the device then, and steps run ahead
        using var plain = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: false, draftModel: new MemoryStream(small));
        using var drafted = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, draftModel: new MemoryStream(small));
        if (plain.Session.HasDrafts || !drafted.Session.HasDrafts) throw new Exception("the draft model loads unless drafts is false");
        if (drafted.DeviceBytes <= plain.DeviceBytes) throw new Exception($"DeviceBytes does not count the draft model: {drafted.DeviceBytes:N0} with it, {plain.DeviceBytes:N0} without");
        bool few = accelerator.AcceleratorType == AcceleratorType.CPU, saved = Pipelines.GgufGenerator.EnablePrefixCache; var rnd = new Random(11); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rnd.Next(4, 260)).ToArray(); int right = 0, own = 0, answers = 0, fewest = InferenceSession.MtpRounds.FewestTokensToRecordFor;
        bool records = accelerator.AcceleratorType == AcceleratorType.Cuda && CudaDecodeCapture.Enabled || accelerator.AcceleratorType == AcceleratorType.WebGPU;
        try
        {
            async Task<int[]> Run(Pipelines.GgufGenerator g, bool reuse, int[] prompt, int count, int[]? stop = null)
            {
                Pipelines.GgufGenerator.EnablePrefixCache = reuse;
                return (await g.GenerateAsync(prompt, new Preprocessing.GenerationConfig { MaxNewTokens = count, IgnoreEos = true }, stopTokenIds: stop)).GeneratedTokenIds;
            }
            foreach (var (chunk, recorded) in few ? new[] { (7, false) } : records ? new[] { (int.MaxValue, false), (7, false), (7, true) } : new[] { (int.MaxValue, false), (7, false) })
            {
                InferenceSession.MtpRounds.FewestTokensToRecordFor = recorded ? 1 : int.MaxValue; drafted.Session.PromptChunk = chunk; int[] prompt, want; int fresh;
                // an answer with a token at 5 or later that it has not had before: where a stop there ends the second round
                int tries = 0; do { prompt = Ids(24); want = await Run(plain, false, prompt, 16); fresh = Enumerable.Range(5, 10).FirstOrDefault(i => !want[..i].Contains(want[i]), -1); } while (fresh < 0 && ++tries < 20);
                if (fresh < 0) throw new Exception($"every answer repeats itself, the last: {string.Join(" ", want)}");
                foreach (var (count, stops) in few ? new[] { (4, -1), (16, 5) } : new[] { (1, -1), (2, -1), (4, -1), (5, -1), (6, -1), (16, 5), (16, -1) })
                {
                    int stopAt = stops < 0 ? -1 : fresh; string what = $"parts of {chunk}{(recorded ? ", recorded" : "")}, " + (stopAt < 0 ? $"{count} tokens" : $"stop at token {stopAt}"); int[]? stop = stopAt < 0 ? null : new[] { want[stopAt] }; int length = stopAt < 0 ? count : stopAt;
                    drafted.ConfigureRounds = r => { r.Oracle = p => p - prompt.Length is >= 0 and < 16 and var i && i % 5 != 4 ? want[i] : 7; r.Most = 4; r.Weighs = false; };
                    var got = await Run(drafted, true, prompt, count, stop); if (!got.SequenceEqual(want[..length])) throw new Exception($"{what}: {string.Join(" ", got)}, without drafts {string.Join(" ", want[..length])}");
                    if (drafted.LastDrafts is not { } d) throw new Exception($"{what}: no drafts");
                    right += d.Right; answers++; int held = prompt.Length + (stopAt < 0 ? length - 1 : length); if (drafted.Session.DecodePastLen != held) throw new Exception($"{what}: the cursor is at {drafted.Session.DecodePastLen}, expected {held}");
                    // the next question: on from there, with the draft model's own drafts, however unsure it is
                    var next = prompt.Concat(got).Concat(Ids(6)).ToArray(); drafted.ConfigureRounds = r => { r.Sure = 0; r.Most = 3; r.Weighs = false; };
                    var after = await Run(drafted, true, next, 5); if (drafted.LastReusedPrefix != held) throw new Exception($"{what}, next question: {drafted.LastReusedPrefix} tokens reused, expected {held}");
                    own += drafted.LastDrafts?.Drafted ?? 0; var plainNext = await Run(plain, false, next, 5); if (!after.SequenceEqual(plainNext)) throw new Exception($"{what}, next question: {string.Join(" ", after)}, without drafts {string.Join(" ", plainNext)}");
                }
                // rounds that weigh what drafts bring: always wrong ones, right ones, the draft model's own; the first ones have to stop some time where the steps are recorded, the others go on
                if (!few)
                {
                    prompt = Ids(24); want = await Run(plain, false, prompt, 90); InferenceSession.MtpRounds? rounds = null; var probes = new List<(int Fed, int[] Drafts)>();
                    foreach (string drafts in new[] { "wrong", "right", "own" })
                    {
                        drafted.ConfigureRounds = r => { r.Oracle = drafts == "own" ? null : p => drafts == "right" && p - prompt.Length is >= 0 and < 90 and var i ? want[i] : want.Contains(7) ? 3 : 7; rounds = r; r.ProbeLog = probes; };
                        var got = await Run(drafted, false, prompt, 90); if (!got.SequenceEqual(want)) throw new Exception($"parts of {chunk}{(recorded ? ", recorded" : "")}, weighed, {drafts} drafts: {string.Join(" ", got)}, without drafts {string.Join(" ", want)}");
                        if (drafts == "right" ? rounds!.Right + rounds.ProbesRight < (recorded ? 4 : 30) :      // recorded, the steps of so small a model are shorter than its drafts
                             drafts == "wrong" && (rounds!.Right > 0 && !want.Contains(3) || recorded && (rounds.Paused < 12 || rounds.Probes == 0 || rounds.ProbesRight > 0 && !want.Contains(3)))) throw new Exception($"parts of {chunk}{(recorded ? ", recorded" : "")}, {drafts} drafts: {rounds!.Right} right of {rounds.Drafted}, {rounds.Paused} rounds without, {rounds.Unchecked} unchecked, {rounds.ProbesRight} drafts of {rounds.Probes} probes right, {drafted.StepsRunAhead} steps ahead, table on the device: {drafted.Session.PleSource?.Table != null}");
                        Console.WriteLine($"[Gemma 4 draft] {accelerator.AcceleratorType}{(recorded ? ", recorded" : "")}, {drafts} drafts: {rounds!.Steps} rounds for 90 tokens, {rounds.Right} right of {rounds.Drafted}, {rounds.Paused} rounds without, {rounds.Unchecked} unchecked, {rounds.ProbesRight} drafts of {rounds.Probes} probes right, {drafted.StepsRunAhead} steps ahead, table on the device: {drafted.Session.PleSource?.Table != null}");
                    }
                    // a probe between two steps drafts what a round at the same place does
                    foreach (var (fed, made) in probes.DistinctBy(p => p.Fed).Take(4))
                    {
                        var log = new List<int>(); drafted.ConfigureRounds = r => { r.Weighs = false; r.Sure = 0; r.Log = log; }; await Run(drafted, false, prompt.Concat(want[..(fed - prompt.Length)]).ToArray(), 8);
                        if (!log.Take(4).SequenceEqual(made)) throw new Exception($"the probe at {fed} drafted {string.Join(" ", made)}, a round there {string.Join(" ", log.Take(4))}");
                    }
                    if (probes.Count > 0) Console.WriteLine($"[Gemma 4 draft] {accelerator.AcceleratorType}: {probes.Count} probes, drafts as those of a round");
                }
                if (drafted.Session.RecordedRounds > 0 != recorded) throw new Exception($"{drafted.Session.RecordedRounds} recordings with recorded = {recorded} ({CudaDecodeCapture.LastRefusal})");
            }
            if (right < answers || own < answers) throw new Exception($"{right} right drafts and {own} of the draft model's own in {answers} answers test little");
            Console.WriteLine($"[Gemma 4 draft] {accelerator.AcceleratorType}: {answers} answers and their next questions are those without drafts; {right} drafts were right, {own} the draft model's own");
        }
        finally { accelerator.DeviceMemoryBudgetBytes = budget; Pipelines.GgufGenerator.EnablePrefixCache = saved; InferenceSession.MtpRounds.FewestTokensToRecordFor = fewest; }
    });

    /// <summary>
    /// A recording that fails (the card full for a moment because speech or embeddings load beside the chat) ends neither the answer nor all later recordings: the answers are those of a session that records nothing, and the next one is recorded,
    /// with drafts and without. After three failures nothing tries again. CUDA and WebGPU.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task RecordedStep_Failing_AnswersAndRecordsLater() => await RunTest(async accelerator =>
    {
        if (!(accelerator.AcceleratorType == AcceleratorType.Cuda && CudaDecodeCapture.Enabled || accelerator.AcceleratorType == AcceleratorType.WebGPU)) throw new UnsupportedTestException("recordings of the chat's step and of drafts: CUDA, WebGPU");
        using var _simt = PinSimtGemm(); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"); var small = await http.GetByteArrayAsync("test-models/gemma4e-tiny-draft.gguf");
        var rnd = new Random(5); var prompt = Enumerable.Range(0, 24).Select(_ => rnd.Next(4, 260)).ToArray(); int fewest = InferenceSession.MtpRounds.FewestTokensToRecordFor; bool prefix = Pipelines.GgufGenerator.EnablePrefixCache;
        try
        {
            InferenceSession.MtpRounds.FewestTokensToRecordFor = 1; Pipelines.GgufGenerator.EnablePrefixCache = false;
            foreach (bool drafts in new[] { false, true })
            {
                async Task<Pipelines.GgufGenerator> New() { var g = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: drafts, draftModel: new MemoryStream(small)); g.EnableWebGPUDecodeCapture = true; g.ConfigureRounds = r => { r.Sure = 0; r.Most = 3; r.Weighs = false; }; return g; }
                async Task<int[]> Run(Pipelines.GgufGenerator g) => (await g.GenerateAsync(prompt, new Preprocessing.GenerationConfig { MaxNewTokens = 24, IgnoreEos = true })).GeneratedTokenIds;
                using var plain = await New(); plain.EnableWebGPUDecodeCapture = false; if (drafts) InferenceSession.MtpRounds.FewestTokensToRecordFor = int.MaxValue; var want = await Run(plain); InferenceSession.MtpRounds.FewestTokensToRecordFor = 1;
                foreach (int failing in new[] { 1, 3 })
                {
                    using var g = await New(); int failed = 0; string what = $"{(drafts ? "with" : "without")} drafts, {failing} answers whose recording fails";
                    bool Records() => drafts ? g.Session.RecordedRounds > 0 : g.HasRecordedStep;
                    for (int answer = 0; answer <= failing; answer++)
                    {
                        WebGPUDecodeCapture.BeforeComparing = answer < failing ? () => { failed++; throw new InvalidOperationException("the card is full (test)"); } : null; int before = failed;
                        var got = await Run(g); if (!got.SequenceEqual(want)) throw new Exception($"{what}, answer {answer}: {string.Join(" ", got)}, without recordings {string.Join(" ", want)}");
                        if (answer < failing && (failed == before || Records())) throw new Exception($"{what}, answer {answer}: {failed - before} recordings failed, one is there: {Records()}");
                    }
                    if (Records() != (failing < 3)) throw new Exception($"{what}: afterwards a recording is there: {Records()} ({CudaDecodeCapture.LastRefusal})");
                }
            }
        }
        finally { WebGPUDecodeCapture.BeforeComparing = null; InferenceSession.MtpRounds.FewestTokensToRecordFor = fewest; Pipelines.GgufGenerator.EnablePrefixCache = prefix; }
    });
}
