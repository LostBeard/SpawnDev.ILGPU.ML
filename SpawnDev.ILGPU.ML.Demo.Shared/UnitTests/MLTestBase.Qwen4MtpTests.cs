using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Qwen4's MTP block (speculative decoding) on test-models/qwen4exp-tiny-mtp.gguf: the tiny model's structure with a block behind the trunk and a sparse attention that selects from 12 tokens on. The expected
    // values come from numpy (tools/qwen4exp-ref/make_synthetic_gguf.py --mtp); the same code agrees with a cut of the real model, and there the block gets as many tokens right as llama.cpp's.

    private async Task<(InferenceSession Session, Kernels.GGUFDecodeKVCache Kv, JsonElement Expected, int[] Tokens)> LoadQwen4Mtp(Accelerator accelerator, bool lastPositionLogits = true, bool pictures = false)
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync(pictures ? "test-models/qwen4exp-tiny-mtp-pictures.expected.json" : "test-models/qwen4exp-tiny-mtp.expected.json")).RootElement;
        var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(bytes), lastPositionLogits: lastPositionLogits, withMtp: true, withPictures: pictures);
        if (!session.HasMtp) throw new Exception("the MTP block was not loaded");
        session.OutputsLiveUntilNextRun = true;
        var kv = Qwen4KvCache(accelerator, bytes, 64);
        session.EnableGGUFDecode(kv);
        return (session, kv, expected, expected.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray());
    }

    private static async Task<float[]> ReadTensor(Accelerator accelerator, Tensor t)
    {
        using var read = accelerator.Allocate1D<float>(t.ElementCount);
        await read.View.CopyFromAsync(t.Data.SubView(0, t.ElementCount));
        await accelerator.SynchronizeAsync();
        return await read.CopyToHostAsync<float>(0, t.ElementCount);
    }

    /// <summary>The block's logits at every position against numpy: a token at a time from the trunk's residual one position earlier, the whole text in one pass, and three drafts in a row from its own residual,
    /// twice, with the state taken back in between.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Mtp_Block_MatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (session, kv, expected, tokens) = await LoadQwen4Mtp(accelerator);
        using var _s = session; using var _k = kv;
        var want = Qwen4Logits(expected); var drafts = expected.GetProperty("drafts").EnumerateArray().Select(t => t.GetInt32()).ToArray();
        int T = tokens.Length; float worst = 0f;
        try
        {
            Tensor Ids(MemoryBuffer1D<float, Stride1D.Dense> b) => new(b.View, new[] { 1, (int)b.Length }, "input_ids");
            using var all = accelerator.Allocate1D(tokens.Select(t => (float)t).ToArray());
            var h = await ReadTensor(accelerator, (await session.RunDecodeStepAsync(new() { ["input_ids"] = Ids(all) }))[session.TrunkResidualName!]);
            int wide = h.Length / T;
            using var before = accelerator.Allocate1D(new float[wide].Concat(h[..^wide]).ToArray());
            for (int p = 0; p < T; p++)
            {
                using var one = accelerator.Allocate1D(new[] { (float)tokens[p] });
                var (l, _) = await session.RunMtpAsync(Ids(one), new Tensor(before.View.SubView((long)p * wide, wide), new[] { 1, 1, wide }, "h"), p);
                worst = MathF.Max(worst, Qwen4CompareLogits("MTP, token by token", p, await ReadTensor(accelerator, l), want[p], 0f));
            }
            session.ResetGGUFDecode();
            var (logits, own) = await session.RunMtpAsync(Ids(all), new Tensor(before.View, new[] { 1, T, wide }, "h"), 0);
            var row = await ReadTensor(accelerator, logits);
            worst = MathF.Max(worst, Qwen4CompareLogits("MTP, one pass", T - 1, row, want[T - 1], 0f));
            var last = (await ReadTensor(accelerator, own))[^wide..];
            session.KeepMtp();
            foreach (string round in new[] { "first", "second" })
            {
                var x = last; var l = row;
                for (int k = 0; k < drafts.Length; k++)
                {
                    int top = Array.IndexOf(l, l.Max());
                    if (top != drafts[k]) throw new Exception($"{round} time, draft {k}: {top}, the reference drafts {drafts[k]}");
                    if (k + 1 == drafts.Length) break;
                    using var one = accelerator.Allocate1D(new[] { (float)top }); using var from = accelerator.Allocate1D(x);
                    var (dl, dh) = await session.RunMtpAsync(Ids(one), new Tensor(from.View, new[] { 1, 1, wide }, "h"), T + k);
                    l = await ReadTensor(accelerator, dl); x = await ReadTensor(accelerator, dh);
                }
                session.TakeBackMtp();
            }
            Console.WriteLine($"[qwen4 mtp] {T} positions and {drafts.Length} drafts match the reference, largest error {worst:G3}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// A check step of several tokens has the logits those tokens have one by one, and when its last ones are taken back nothing of them is left: conv histories, scan state, n-gram memory, K/V rows, block keys and
    /// block sums. Steps that end inside a block of the sparse attention and on its border, kept whole, in part and not at all, one after another.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Mtp_CheckStep_TakenBack_LeavesNoTrace() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (session, kv, _, tokens) = await LoadQwen4Mtp(accelerator);
        using var _s = session; using var _k = kv;
        const int prefix = 6; float worst = 0f; int sameBits = 0, compared = 0;
        try
        {
            async Task<Dictionary<string, Tensor>> Feed(int[] t, bool check)
            {
                using var ids = accelerator.Allocate1D(t.Select(i => (float)i).ToArray());
                var x = new Tensor(ids.View, new[] { 1, t.Length }, "input_ids");
                return check ? await session.RunCheckStepAsync(x) : await session.RunDecodeStepAsync(new() { ["input_ids"] = x });
            }
            await Feed(tokens[..prefix], false);
            var plain = new List<float[]>();
            for (int p = prefix; p < tokens.Length; p++) plain.Add(await ReadTensor(accelerator, (await Feed(new[] { tokens[p] }, false))["logits"]));
            int vocab = plain[0].Length;
            session.ResetGGUFDecode();
            await Feed(tokens[..prefix], false);
            int at = prefix;
            void Compare(string what, ReadOnlySpan<float> got, int p)
            {
                worst = MathF.Max(worst, Qwen4CompareLogits(what, p, got, plain[p - prefix], 0f)); compared++;
                if (System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(got).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(plain[p - prefix]))) sameBits++;
            }
            foreach (var (size, keep) in new[] { (5, 2), (3, 0), (4, 4), (2, 1), (8, 3), (6, 1) })
            {
                var step = Enumerable.Range(0, size).Select(i => i < keep ? tokens[at + i] : (tokens[Math.Min(at + i, tokens.Length - 1)] * 7 + 5) % 500).ToArray();
                var l = await ReadTensor(accelerator, (await Feed(step, true))["logits"]);
                if (l.Length != size * vocab) throw new Exception($"{l.Length / vocab} rows of logits for a check step of {size}");
                for (int i = 0; i < keep; i++) Compare($"check step of {size} that keeps {keep}", l.AsSpan(i * vocab, vocab), at + i);
                session.TakeBackDecode(size, keep); at += keep;
                if (session.DecodePastLen != at || session.RecurrentState!.StatePos != at) throw new Exception($"after {keep} of {size}: cursor {session.DecodePastLen}, state {session.RecurrentState.StatePos}, expected {at}");
                Compare($"the token after {keep} of {size}", await ReadTensor(accelerator, (await Feed(new[] { tokens[at] }, false))["logits"]), at); at++;
            }
            if (at < 20) throw new Exception($"the test only reached position {at}");
            Console.WriteLine($"[qwen4 mtp] 6 check steps, {compared} rows equal the plain steps', {sameBits} of them bit for bit, largest difference {worst:G3}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>Generation with drafts gives exactly the plain greedy tokens: with the block's own threshold, and when it drafts all it may however unsure it is, so nearly every draft is wrong and taken back.
    /// The CPU lane takes one of the four settings and fewer tokens.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Mtp_Rounds_GiveTheGreedyTokens() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (session, kv, _, tokens) = await LoadQwen4Mtp(accelerator);
        using var _s = session; using var _k = kv;
        bool few = accelerator.AcceleratorType == AcceleratorType.CPU;       // all of it takes 466 s on a 4-core PC
        const int prompt = 9; int count = few ? 8 : 30; var report = new List<string>();
        try
        {
            var plain = new List<int>();
            var feed = tokens[..prompt];
            while (plain.Count < count)
            {
                using var ids = accelerator.Allocate1D(feed.Select(i => (float)i).ToArray());
                var l = await ReadTensor(accelerator, (await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, feed.Length }, "input_ids") }))["logits"]);
                plain.Add(Array.IndexOf(l, l.Max())); feed = new[] { plain[^1] };
            }
            foreach (var (sure, most) in few ? new[] { (0.0, 3) } : new[] { (0.9, 4), (0.0, 1), (0.0, 4), (0.0, 7) })
            {
                session.ResetGGUFDecode();
                var rounds = new InferenceSession.MtpRounds(session) { Sure = sure, Most = most };
                var got = new List<int> { await rounds.StartAsync(tokens[..prompt]) };
                while (got.Count < count) got.AddRange(await rounds.NextAsync());
                for (int i = 0; i < count; i++) if (got[i] != plain[i]) throw new Exception($"sure {sure}, up to {most} drafts: token {i} is {got[i]}, plain greedy gives {plain[i]} ({string.Join(" ", got.Take(i + 1))})");
                if (sure == 0 && rounds.Drafted != rounds.Steps * most) throw new Exception($"{rounds.Drafted} drafts in {rounds.Steps} steps, expected {most} each");
                report.Add($"sure {sure}, up to {most}: {rounds.Steps} steps, {rounds.Right} of {rounds.Drafted} drafts right");
            }
            Console.WriteLine($"[qwen4 mtp] {count} tokens as plain greedy: {string.Join("; ", report)}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// What a check step of several tokens and a draft cost against a step of one token, on the tiny model: its products are nothing, so this is what issuing a graph's dispatches costs on each backend. Neither
    /// is captured on WebGPU (experts and recurrent state refuse it), plain decoding of this architecture runs directly there too. Lines [qwen4 mtp].
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Qwen4Mtp_StepCost_Benchmark() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("the cost of dispatches matters on the GPU backends");
        using var _simt = PinSimtGemm();
        var (session, kv, _, tokens) = await LoadQwen4Mtp(accelerator);
        using var _s = session; using var _k = kv;
        const int prompt = 9, warm = 4, runs = 20; var clock = new System.Diagnostics.Stopwatch(); var line = new List<string>();
        try
        {
            foreach (int m in new[] { 1, 2, 5, 8 })
            {
                var ms = new List<double>();
                using var first = accelerator.Allocate1D(tokens[..prompt].Select(i => (float)i).ToArray()); using var ids = accelerator.Allocate1D(tokens[..m].Select(i => (float)i).ToArray());
                var x = new Tensor(ids.View, new[] { 1, m }, "input_ids");
                for (int i = 0; i < warm + runs; i++)
                {
                    if (i == 0 || session.DecodePastLen + m > 26) { session.ResetGGUFDecode(); await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(first.View, new[] { 1, prompt }, "input_ids") }); await accelerator.SynchronizeAsync(); }
                    clock.Restart();
                    if (m == 1) await session.RunDecodeStepAsync(new() { ["input_ids"] = x }); else await session.RunCheckStepAsync(x);
                    await accelerator.SynchronizeAsync();
                    if (i >= warm) ms.Add(clock.Elapsed.TotalMilliseconds);
                }
                ms.Sort(); line.Add($"{m} token{(m > 1 ? "s" : "")} {ms[ms.Count / 2]:F1}");
            }
            session.ResetGGUFDecode();
            var rounds = new InferenceSession.MtpRounds(session) { Sure = 0, Most = 3 }; await rounds.StartAsync(tokens[..prompt]);
            for (int i = 0; i < warm; i++) await rounds.NextAsync();
            // medians: a first use of some kernel took 3.5 s of a round in the browser
            var firsts = new List<double>(); var mores = new List<double>(); var backs = new List<double>();
            for (int i = 0; i < 11; i++)
            {
                double f = rounds.FirstDraftMs, more = rounds.MoreDraftsMs, back = rounds.TakeBackMs;
                await rounds.NextAsync();
                firsts.Add(rounds.FirstDraftMs - f); mores.Add((rounds.MoreDraftsMs - more) / 3); backs.Add(rounds.TakeBackMs - back);
            }
            double Median(List<double> l) => l.OrderBy(v => v).ElementAt(l.Count / 2);
            Console.WriteLine($"[qwen4 mtp] {accelerator.AcceleratorType}, ms a step: {string.Join(", ", line)}; the first draft {Median(firsts):F1}, each more {Median(mores):F1}, taking back {Median(backs):F1}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// GgufGenerator with drafts, many of them right: the answers of plain greedy decoding, whatever place of a round they end at (length, stop token), with prompts in one piece and in parts. The next prompt goes
    /// on from where the answer ended, as after plain decoding, and the block then drafts what it drafts after a prompt it has read whole: nothing is missing in its own store.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Mtp_Generator_GoesOnAfterAnyRound() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf");
        using var plain = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: false);
        using var drafted = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: true);
        if (plain.Session.HasMtp || !drafted.Session.HasMtp) throw new Exception("the block loads when it is asked for, and only then");
        bool few = accelerator.AcceleratorType == AcceleratorType.CPU, saved = Pipelines.GgufGenerator.EnablePrefixCache;
        var rnd = new Random(11); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rnd.Next(4, 512)).ToArray();      // 3 is the EOS
        int right = 0, answers = 0;
        try
        {
            async Task<Pipelines.GenerationResult> Run(Pipelines.GgufGenerator g, bool reuse, int[] prompt, int count, int[]? stop = null)
            {
                Pipelines.GgufGenerator.EnablePrefixCache = reuse;
                return await g.GenerateAsync(prompt, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = count }, stopTokenIds: stop);
            }
            foreach (int chunk in few ? new[] { 7 } : new[] { int.MaxValue, 7 })
            {
                drafted.Session.PromptChunk = chunk;
                var prompt = Ids(24);
                var want = (await Run(plain, false, prompt, 16)).GeneratedTokenIds;
                if (want.Length != 16) throw new Exception("the tiny model ended its answer early: another seed");
                // how the answers end: after so many tokens, or at a stop token that is the answer's n-th
                foreach (var (count, stopAt) in few ? new[] { (4, -1), (16, 5) } : new[] { (1, -1), (2, -1), (3, -1), (4, -1), (5, -1), (6, -1), (16, 5), (16, 6), (16, -1) })
                {
                    string what = $"parts of {chunk}, " + (stopAt < 0 ? $"{count} tokens" : $"stop at token {stopAt}");
                    int[]? stop = stopAt < 0 ? null : new[] { want[stopAt] }; int length = stopAt < 0 ? count : Array.IndexOf(want, want[stopAt]);
                    // of the drafts for the answer every fifth is wrong; behind the answer they are all wrong
                    drafted.ConfigureRounds = r => { r.Oracle = p => p - prompt.Length is >= 0 and < 16 and var i && i % 5 != 4 ? want[i] : 7; r.Most = 4; };
                    var got = await Run(drafted, true, prompt, count, stop);
                    if (!got.GeneratedTokenIds.SequenceEqual(want[..length])) throw new Exception($"{what}: {string.Join(" ", got.GeneratedTokenIds)}, plain greedy gives {string.Join(" ", want[..length])}");
                    if (drafted.LastDrafts is not { } d) throw new Exception($"{what}: no drafts");
                    right += d.Right; answers++;
                    // nothing is computed behind the answer's end: each step gives its right drafts and one token more, and the answer uses all of them (the first token is the prompt's; a stop token counts)
                    int needed = stopAt < 0 ? length - 1 : length;
                    if (d.Steps + d.Right != needed) throw new Exception($"{what}: {d.Steps} steps with {d.Right} right drafts give {d.Steps + d.Right} tokens, the answer takes {needed} after the first");
                    int held = prompt.Length + (stopAt < 0 ? length - 1 : length);
                    if (drafted.Session.DecodePastLen != held || drafted.Session.RecurrentState!.StatePos != held || !drafted.Session.MtpReady) throw new Exception($"{what}: cursor {drafted.Session.DecodePastLen}, state {drafted.Session.RecurrentState.StatePos}, the block keeps up: {drafted.Session.MtpReady}; expected {held}");
                    // the follow-up with the block's own drafts, all wrong here: on from where the generator stands, then once more from an empty state
                    var next = prompt.Concat(got.GeneratedTokenIds).Concat(Ids(6)).ToArray(); var logs = new[] { new List<int>(), new List<int>() }; var again = new List<int[]>();
                    foreach (bool reuse in new[] { true, false })
                    {
                        drafted.ConfigureRounds = r => { r.Sure = 0; r.Most = 3; r.Log = logs[reuse ? 0 : 1]; };
                        again.Add((await Run(drafted, reuse, next, 5)).GeneratedTokenIds);
                        if (reuse && drafted.LastReusedPrefix != held) throw new Exception($"{what}, follow-up: reused {drafted.LastReusedPrefix} tokens, expected {held}");
                    }
                    var plainNext = (await Run(plain, false, next, 5)).GeneratedTokenIds;
                    foreach (var a in again) if (!a.SequenceEqual(plainNext)) throw new Exception($"{what}, follow-up: {string.Join(" ", a)}, plain greedy gives {string.Join(" ", plainNext)}");
                    if (logs[0].Count == 0 || !logs[0].SequenceEqual(logs[1])) throw new Exception($"{what}, follow-up: the block drafts {string.Join(" ", logs[0])}, after reading everything {string.Join(" ", logs[1])}");
                }
            }
            if (right < answers) throw new Exception($"{right} drafts were right in {answers} answers: the test does not test much");
            Console.WriteLine($"[qwen4 mtp] {answers} answers and their follow-ups as plain greedy, {right} right drafts");
        }
        finally { Pipelines.GgufGenerator.EnablePrefixCache = saved; }
    });

    /// <summary>
    /// Sampled answers with drafts have the tokens of sampled answers without, for the same seed: top-k, top-p and a repetition penalty (whose window has to include the tokens of the round that is being chosen), drawn
    /// on the device and on the host. Every token takes one random number, so one draw too many or too few would change all that follow.
    /// Red-checked with the penalty's window without the round's tokens (few candidates and a strong penalty, or it goes unnoticed) and with one more random number now and then.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Mtp_Sampling_SameTokensForTheSameSeed() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf");
        using var plain = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: false);
        using var drafted = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: true);
        bool few = accelerator.AcceleratorType == AcceleratorType.CPU, saved = Pipelines.GgufGenerator.EnablePrefixCache; const int count = 24;
        var rnd = new Random(12); var prompt = Enumerable.Range(0, 14).Select(_ => rnd.Next(4, 512)).ToArray(); int right = 0, wrong = 0; var greedy = new List<int>();
        Preprocessing.GenerationConfig Config(string? strategy, float penalty, int seed) => new() { MaxNewTokens = count, Strategy = strategy, TopK = penalty > 1 ? 2 : 6, TopP = 0.02f, Temperature = 1.1f, RepetitionPenalty = penalty, RepeatLastN = 8, Seed = seed };
        try
        {
            Pipelines.GgufGenerator.EnablePrefixCache = false;
            foreach (bool device in few ? new[] { false } : new[] { true, false })
                foreach (var (strategy, penalty) in few ? new[] { ("top_k", 3f) } : new[] { ("top_k", 3f), (null, 1.6f), ("top_k", 1f), ("top_p", 1f) })
                {
                    plain.DeviceSampling = drafted.DeviceSampling = device;
                    var config = Config(strategy, penalty, 40 + (int)(penalty * 10)); string what = $"{strategy ?? "greedy"}, penalty {penalty}, drawn on the {(device ? "device" : "host")}";
                    var want = (await plain.GenerateAsync(prompt, config)).GeneratedTokenIds;
                    if (want.Length < 12 || want.Distinct().Count() < 6) throw new Exception($"{what}: {string.Join(" ", want)}: an answer that tests little");
                    drafted.ConfigureRounds = r => r.Oracle = p => p - prompt.Length is >= 0 and var i && i < want.Length && i % 5 != 4 ? want[i] : 7;
                    var got = (await drafted.GenerateAsync(prompt, config)).GeneratedTokenIds;
                    if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(" ", got)}, without drafts {string.Join(" ", want)}");
                    if (drafted.LastDrafts is not { } d) throw new Exception($"{what}: no drafts");
                    right += d.Right; wrong += d.Drafted - d.Right;
                }
            if (right < 12 || wrong == 0) throw new Exception($"{right} right and {wrong} wrong drafts test little");
            Console.WriteLine($"[qwen4 mtp] sampled answers with and without drafts are the same, {right} right and {wrong} wrong drafts");
        }
        finally { Pipelines.GgufGenerator.EnablePrefixCache = saved; }
    });

    /// <summary>
    /// GgufGenerator loads and uses the block by itself only where drafts change nothing but the speed: on CUDA with the shaped kernels for several rows. True asks for it everywhere, false never gets it, and a file
    /// without the block loads as ever. The answers are the same in all cases.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Mtp_Drafts_OnByThemselvesOnlyWhereTokensStay() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var with = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); var without = await http.GetByteArrayAsync("test-models/qwen4exp-tiny.gguf");
        bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda, few = accelerator.AcceleratorType == AcceleratorType.CPU; bool? saved = Kernels.FusedDequantMatMul.ShapedRows;
        var rnd = new Random(13); var prompt = Enumerable.Range(0, 9).Select(_ => rnd.Next(4, 512)).ToArray(); int[]? want = null; int[]? wantDrawn = null;
        try
        {
            foreach (var (shaped, drafts, expected) in new (bool?, bool?, bool)[] { (null, false, false), (null, null, cuda), (true, null, cuda), (false, null, false), (false, true, true) })
            {
                if (few && shaped != null && drafts == null) continue;       // the switch decides about drafts on CUDA only, and a step takes 0.7 s here
                Kernels.FusedDequantMatMul.ShapedRows = shaped; string what = $"shaped rows {shaped?.ToString() ?? "null"}, drafts {drafts?.ToString() ?? "null"}";
                using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(with), 64, ownsStream: true, drafts: drafts);
                if (gen.Session.HasMtp != expected) throw new Exception($"{what}: the block is {(expected ? "not " : "")}loaded");
                if (gen.Session.RegisteredOperators.FusedDequant.RowsAlike != expected) throw new Exception($"{what}: rows alike {!expected}");
                gen.ConfigureRounds = r => r.Sure = 0;       // the tiny model's block is never sure
                async Task<int[]> Answer(string? strategy) => (await gen.GenerateAsync(prompt, new Preprocessing.GenerationConfig { MaxNewTokens = few ? 6 : 12, Strategy = strategy, TopK = 6, Seed = 5 })).GeneratedTokenIds;
                var got = await Answer("greedy");
                if ((gen.LastDrafts is { Drafted: > 0 }) != expected) throw new Exception($"{what}: {gen.LastDrafts?.Drafted ?? 0} drafts");
                want ??= got; if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(" ", got)}, without drafts {string.Join(" ", want)}");
                if (few) continue;
                var drawn = await Answer("top_k");
                wantDrawn ??= drawn; if (!drawn.SequenceEqual(wantDrawn)) throw new Exception($"{what}, sampled: {string.Join(" ", drawn)}, without drafts {string.Join(" ", wantDrawn)}");
            }
            Kernels.FusedDequantMatMul.ShapedRows = true;
            foreach (bool? drafts in few ? new bool?[] { true } : new bool?[] { null, true })
            {
                using var none = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(without), 64, ownsStream: true, drafts: drafts);
                if (none.Session.HasMtp) throw new Exception("a block in a file that has none");
                if ((await none.GenerateAsync(prompt, new Preprocessing.GenerationConfig { MaxNewTokens = 3 })).GeneratedTokenIds.Length == 0 || none.LastDrafts != null) throw new Exception($"no answer from a file without the block (drafts {drafts})");
            }
            Console.WriteLine($"[qwen4 mtp] {accelerator.AcceleratorType}: drafts by themselves: {(cuda ? "unless the shaped rows are off" : "never")}");
        }
        finally { Kernels.FusedDequantMatMul.ShapedRows = saved; }
    });
}
