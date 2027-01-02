using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The states of the models that have some (Gated DeltaNet, short convolutions, Qwen4 with its n-gram convolution and sparse attention) kept at two places of a prompt: from each of them the rest of the prompt and the tokens after it
    /// have the bits they had the first time, in whatever order the places are gone back to, and what was kept behind the place is forgotten. With the states of another place they do not, so the comparison means something.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task KeptStates_GoOnFromThem_SameBits() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm();
        var models = new List<(string Name, byte[] File, int Vocab)>();
        bool wide = accelerator.AcceleratorType != AcceleratorType.CPU;        // wide quantized products run in groups of 768 threads there: past 10 minutes. A step of the tiny Qwen4 takes 0.7 s
        if (wide) models.Add(("lfm2", BuildTinyLfm2GGUF(256, 32, 320, 64, 3, new Random(11)), 32));
        if (accelerator.AcceleratorType != AcceleratorType.WebGL)
        {
            if (wide) models.Add(("qwen35", BuildTinyQwen35GGUF(256, 32, 320, 64, new Random(21)), 32));
            models.Add(("qwen4", await (GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available")).GetByteArrayAsync($"test-models/qwen4exp-{(wide ? "wide" : "tiny")}.gguf"), 512));
        }
        await StatesGoOn(accelerator, models);
    });

    /// <summary>What <see cref="KeptStates_GoOnFromThem_SameBits"/> asks, of a state beside the heads of each block (Falcon-H1) and of a model that has nothing else (Mamba 2).</summary>
    [TestMethod(Timeout = 300000)]
    public async Task KeptStates_OfMamba2_SameBits() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var cases = System.Text.Json.JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().ToArray();
        await StatesGoOn(accelerator, new[] { "falcon-h1", "mamba2" }.Select(name => (name, KindModel(cases.Single(c => c.GetProperty("name").GetString() == name)), 96)).ToList());
    });

    private static async Task StatesGoOn(Accelerator accelerator, List<(string Name, byte[] File, int Vocab)> models)
    {
        const int First = 12, Second = 21, Prompt = 27, Total = 32; var report = new List<string>();
        foreach (var (name, file, vocab) in models)
        {
            using var stream = new MemoryStream(file); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, lastPositionLogits: false); var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(GGUFParser.Parse(file));
            using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: 64, precision: KVCachePrecision.F32); session.EnableGGUFDecode(kv);
            using var ids = accelerator.Allocate1D<float>(Total); var rng = new Random(5); var tokens = Enumerable.Range(0, Total).Select(_ => rng.Next(8, vocab)).ToArray();
            try
            {
                Tensor Upload(int[] x) { ids.View.SubView(0, x.Length).CopyFromCPU(x.Select(t => (float)t).ToArray()); return new Tensor(ids.View.SubView(0, x.Length), new[] { 1, x.Length }, "input_ids"); }
                // every position's logits: a short convolution's state reaches two tokens far, and what the last token sees of those through attention can round to nothing
                async Task<float[]> Logits(Dictionary<string, Tensor> o, int rows) { var l = o.TryGetValue("logits", out var t) ? t : o.Values.First(); if (l.ElementCount != rows * vocab) throw new Exception($"{name}: {l.ElementCount} logits for {rows} positions"); return await l.Data.SubView(0, rows * vocab).CopyToHostAsync(); }
                // the rest of the prompt from the cursor on, and the tokens behind it one by one
                async Task<List<float[]>> Read(params (int At, int Mark)[] keep)
                {
                    int from = session.DecodePastLen; var logits = new List<float[]>();
                    int cut = keep.Select(k => k.At).Where(at => at > from && at < Prompt).DefaultIfEmpty(from).Max();       // where the last piece begins
                    if (from < Prompt) logits.Add(await Logits(await session.RunPromptAsync(tokens[from..Prompt], keep, Upload, x => session.RunDecodeStepAsync(x)), Prompt - cut));
                    for (int p = Math.Max(from, Prompt); p < Total; p++) logits.Add(await Logits(await session.RunDecodeStepAsync(new() { ["input_ids"] = Upload(new[] { tokens[p] }) }), 1));
                    return logits;
                }
                static bool Same(List<float[]> a, List<float[]> b) => a.Count == b.Count && a.Zip(b).All(p => p.First.AsSpan().SequenceEqual(p.Second));
                void Marks(string what, int first, int second) { if (session.KeptAt(0) != first || session.KeptAt(1) != second) throw new Exception($"{name}, {what}: kept at {session.KeptAt(0)} and {session.KeptAt(1)}, expected {first} and {second}"); }
                void Goes(string what, int common, int to) { int got = session.GoOnFrom(common); if (got != to || session.DecodePastLen != to) throw new Exception($"{name}, {what}: goes on from {got}, the cursor is at {session.DecodePastLen}, expected {to}"); }

                var want = await Read((First, 0), (Second, 1)); Marks("after the prompt", First, Second);
                if (want.Any(l => l.Any(v => !float.IsFinite(v)))) throw new Exception($"{name}: a logit is no number");
                Goes("where the states are", Total, Total); Marks("where the states are", First, Second);
                Goes("behind the second place", Second + 3, Second); if (!Same(await Read(), want)) throw new Exception($"{name}: other bits from the second place");
                // the same rows with the states of the end: this has to show
                session.SetGGUFDecodePastLen(Second); if (Same(await Read(), want)) throw new Exception($"{name}: the states do not matter here, so this test sees nothing");
                Goes("the second place itself", Second, Second); if (!Same(await Read(), want)) throw new Exception($"{name}: other bits from the second place, after a run with wrong states");
                Goes("before the second place", Second - 2, First); Marks("before the second place", First, -1); if (!Same(await Read((Second, 1)), want)) throw new Exception($"{name}: other bits from the first place"); Marks("read on from the first", First, Second);
                Goes("before both", First - 1, 0); Marks("before both", -1, -1); if (!Same(await Read((First, 0), (Second, 1)), want)) throw new Exception($"{name}: other bits from the start");
                // a place where the cursor is: kept before anything is read, and nothing is cut
                Goes("from the start, once more", 0, 0); await Read((First, 0), (Second, 1)); Goes("the second place, to keep it again", Second, Second); var tail = await Read((Second, 2)); if (session.KeptAt(2) != Second) throw new Exception($"{name}: kept at {session.KeptAt(2)}, the cursor was at {Second}");
                session.KeepStates(1); Goes("the third place", Second + 1, Second); if (!Same(tail, want) || !Same(await Read(), want)) throw new Exception($"{name}: other bits from the third place");
                // a place at the end of the prompt cuts nothing
                Goes("from the start", 0, 0); var whole = await Read((First, 0), (Prompt, 1)); Marks("the end of the prompt", First, Prompt); Goes("behind the prompt", Prompt + 2, Prompt); if (!Same(await Read(), whole[1..])) throw new Exception($"{name}: other bits behind the prompt");
                session.ResetGGUFDecode(); Marks("after a reset", -1, -1);
                report.Add(name);
            }
            finally { session.DisableGGUFDecode(); }
        }
        Console.WriteLine($"[kept states] {accelerator.AcceleratorType}: {string.Join(", ", report)}, the same bits from every place");
    }

    /// <summary>
    /// Conversations through the generator, on tiny Qwen4s (with drafts, without, and with recorded steps on WebGPU): a new conversation reads its system text no second time, not even behind one that was so long that sparse attention had
    /// begun to choose and the recorded step was another; the last question in other words, in a chat or behind a long text, reads that question and no more; a history that is not what was generated (a dropped reasoning block, an answer that was edited) costs the last answer and no more; the answers are those of a generator that reads
    /// everything each time, and so are the drafts.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task GgufGenerator_KeptStates_ReadNoSystemTextTwice() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); const int Lead = 20, Answer = 16; bool saved = GgufGenerator.EnablePrefixCache; var report = new List<string>();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        try
        {
            foreach (var (file, drafts) in new[] { ("qwen4exp-tiny-mtp.gguf", false), ("qwen4exp-tiny-mtp.gguf", true), ("qwen4exp-wide.gguf", false) })
            {
                var bytes = await http.GetByteArrayAsync("test-models/" + file); string name = file + (drafts ? " with drafts" : "");
                bool few = accelerator.AcceleratorType == AcceleratorType.CPU; if (few && (drafts || file.Contains("wide"))) continue;      // 0.7 s a step there: one model, one kind of prompt
                using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: drafts); using var whole = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, ownsStream: true, drafts: drafts);
                whole.EnableWebGPUDecodeCapture = false; gen.FewestSystemTokensToKeep = Lead;
                bool oneKind = few || accelerator.AcceleratorType == AcceleratorType.Wasm && file.Contains("wide");      // (all of it: 332 s in Wasm on a busy six-core PC)
                foreach (int header in oneKind ? new[] { 0 } : new[] { 0, 3 })      // the last tokens of a prompt that the next one does not repeat: none (Qwen4), a reasoning block (Qwen3.5)
                {
                    gen.PlacesToGoOn = p => (Lead, p.Length - header); var rnd = new Random(40 + header); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rnd.Next(8, 512)).ToArray(); var system = Ids(Lead);
                    async Task<int[]> Ask(string what, int[] prompt, int reused)
                    {
                        var logs = new[] { new List<int>(), new List<int>() }; var got = new List<int[]>();
                        foreach (var (g, i) in new[] { (gen, 0), (whole, 1) })
                        {
                            GgufGenerator.EnablePrefixCache = i == 0; if (drafts) g.ConfigureRounds = r => { r.Sure = 0; r.Most = 3; r.Log = logs[i]; };
                            got.Add((await g.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = Answer })).GeneratedTokenIds);
                        }
                        if (gen.LastReusedPrefix != reused) throw new Exception($"{name}, {what}: went on from {gen.LastReusedPrefix} of {prompt.Length} tokens, expected {reused}");
                        if (!got[0].SequenceEqual(got[1])) throw new Exception($"{name}, {what}: {string.Join(" ", got[0])}, reading everything gives {string.Join(" ", got[1])}");
                        if (drafts && (logs[0].Count == 0 || !logs[0].SequenceEqual(logs[1]))) throw new Exception($"{name}, {what}: drafts {string.Join(" ", logs[0])}, after reading everything {string.Join(" ", logs[1])}");
                        return got[0];
                    }
                    var one = system.Concat(Ids(13)).ToArray(); await Ask("the first conversation", one, 0);
                    var two = system.Concat(Ids(12)).ToArray(); var said = await Ask("a new conversation", two, Lead);
                    // the next prompt has another answer in the place of the one that was given
                    var edited = Ids(6); edited[0] = header > 0 ? 8 + (two[^header] - 7) % 500 : said.Length > 0 ? 8 + (said[0] + 1) % 500 : 9; var three = two[..^header].Concat(edited).Concat(Ids(7)).ToArray(); var more = await Ask("another answer in the history", three, two.Length - header);
                    // and one that has it as it was given goes on where the answer ended
                    int held = gen.Session.DecodePastLen; var four = three.Concat(more).Concat(Ids(5)).ToArray(); await Ask("the answer in the history", four, held);
                    // the last question in other words, twice: the answer before it is not read again
                    for (int again = 1; again <= 2; again++) { var words = Ids(5); words[0] = 8 + (four[^5] - 8 + again) % 500; await Ask($"the last question in other words, {again}", four[..^5].Concat(words).ToArray(), held); }
                    // a long text with its question at the end: another question reads the end again and no more
                    gen.LongRead = 24; gen.QuestionTokens = 6; var text = system.Concat(Ids(33)).ToArray(); await Ask("a long text", text, Lead);
                    var asked = (int[])text.Clone(); asked[^4] = 8 + (asked[^4] + 1) % 500; await Ask("another question about it", asked, text.Length - 6);
                    gen.LongRead = 2048; gen.QuestionTokens = 256;
                    await Ask("a new conversation behind a long one", system.Concat(Ids(11)).ToArray(), Lead);
                    var other = (int[])system.Clone(); other[3] = 8 + (other[3] + 1) % 500; await Ask("another system text", other.Concat(Ids(9)).ToArray(), 0);
                    await Ask("a new conversation with that one", other.Concat(Ids(10)).ToArray(), Lead);
                }
                if (accelerator.AcceleratorType == AcceleratorType.WebGPU && file.Contains("wide") && !gen.EnableWebGPUDecodeCapture) throw new Exception($"{name}: the steps were not recorded");
                report.Add(name);
            }
        }
        finally { GgufGenerator.EnablePrefixCache = saved; }
        Console.WriteLine($"[kept states] {accelerator.AcceleratorType}, conversations: {string.Join(", ", report)}");
    });

    /// <summary>
    /// Experts that are not all on the device: the places of a prompt are kept while its parts pass the blocks together, without a pass of their own. The logits, the answers behind every place and the drafts are those of reading up to each place first; with
    /// small parts, with one large part (as with memory lent by the pool), with two places in one part, and after a prompt that was given up between two blocks.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> KeptStates_InsideAPrompt_SameBits() => await RunTestWithResult(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); var notes = new List<string>(); bool few = accelerator.AcceleratorType == AcceleratorType.CPU;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf");
        foreach (bool drafts in few ? new[] { true } : new[] { false, true })
        {
            using var g = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 256, ownsStream: true, drafts: drafts, expertCacheBytes: 1 << 16); var session = g.Session; if (session.Experts is not { HoldsAll: false }) throw new Exception("every expert is on the device: nothing is kept inside");
            var rnd = new Random(11); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rnd.Next(8, 512)).ToArray(); var system = Ids(20); g.FewestSystemTokensToKeep = 16; g.LongRead = 24; g.QuestionTokens = 5; g.PlacesToGoOn = p => (20, p.Length);
            var text = system.Concat(Ids(57)).ToArray(); var asked = (int[])text.Clone(); asked[^3] = 8 + (asked[^3] + 1) % 500; var other = system.Concat(Ids(30)).ToArray(); var wrong = Ids(77);
            foreach (var (chunk, together) in few ? new[] { (12, 4) } : new[] { (12, 4), (7, 3), (96, 1) })
            {
                session.PromptChunk = chunk; session.PromptPartsTogether = together; var all = new List<string>(); int kept = 0;
                foreach (bool inside in new[] { false, true })
                {
                    session.KeepsInside = inside; int before = session.KeptInside; var said = new List<string>(); var log = new List<int>(); session.ResetGGUFDecode(); g.ConfigureRounds = r => { r.Sure = 0; r.Most = 3; r.Log = log; };
                    async Task Ask(string what, int[] prompt, int from)
                    {
                        var r = await g.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = few ? 3 : 10, IgnoreEos = true }); if (g.LastReusedPrefix != from) throw new Exception($"drafts {drafts}, parts of {chunk}, inside {inside}, {what}: went on from {g.LastReusedPrefix}, expected {from}");
                        said.Add(string.Join(" ", r.GeneratedTokenIds));
                    }
                    await Ask("a long text", text, 0); await Ask("another question", asked, 72); if (!few) await Ask("the first question again", text, 72); await Ask("another conversation", other, 20);
                    using (var stop = new CancellationTokenSource())
                    {
                        // given up when some blocks are past the places and others are not: none of them may be used afterwards
                        session.BeforePromptNode = (_, stage) => { if (stage == 2) stop.Cancel(); }; var r = await g.GenerateAsync(wrong, new GenerationConfig { MaxNewTokens = 10 }, ct: stop.Token); session.BeforePromptNode = null;
                        if (r.Stop != StopReason.Cancelled) throw new Exception($"not cancelled: {r.Stop}"); await Ask("behind a prompt given up", wrong, inside ? 0 : g.LastReusedPrefix);
                    }
                    if (drafts) { if (log.Count == 0) throw new Exception("no drafts"); said.Add("drafts " + string.Join(" ", log)); } all.Add(string.Join("; ", said)); kept = session.KeptInside - before; if (kept > 0 != inside) throw new Exception($"{kept} places kept inside, switched {inside}");

                    // the scores themselves, behind the prompt and behind each place
                    var scores = new List<float[]>(); session.ResetGGUFDecode(); using var ids = accelerator.Allocate1D<float>(128);
                    Tensor Upload(int[] x) { ids.View.SubView(0, x.Length).CopyFromCPU(x.Select(t => (float)t).ToArray()); return new Tensor(ids.View.SubView(0, x.Length), new[] { 1, x.Length }, "input_ids"); }
                    async Task Read(int[] tokens, params (int, int)[] keep) { var o = await session.RunPromptAsync(tokens, keep, Upload, x => session.RunDecodeStepAsync(x)); var l = o["logits"]; scores.Add(await l.Data.SubView(l.ElementCount - l.Shape[^1], l.Shape[^1]).CopyToHostAsync()); if (!session.OutputsLiveUntilNextRun) session.ReturnOutputs(o); }
                    await Read(text, (20, 0), (23, 1), (72, 2)); if (session.KeptAt(0) != 20 || session.KeptAt(1) != 23 || session.KeptAt(2) != 72) throw new Exception($"kept at {session.KeptAt(0)}, {session.KeptAt(1)}, {session.KeptAt(2)}");
                    foreach (int place in few ? new[] { 23 } : new[] { 72, 23, 20 }) { int at = session.GoOnFrom(place); if (at != place) throw new Exception($"goes on from {at}, expected {place}"); await Read(asked[place..]); }
                    if (!few) { session.ResetGGUFDecode(); await Read(asked, (72, 2)); } all.Add(string.Join(",", scores.Select(s => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(s.AsSpan())))[..16])));
                    if (scores.Any(s => s.Any(v => !float.IsFinite(v)))) throw new Exception("a score is no number");
                }
                if (all[0] != all[2] || all[1] != all[3]) throw new Exception($"drafts {drafts}, parts of {chunk}, {together} together: {all[2]} | {all[3]}, with a pass for every place {all[0]} | {all[1]}"); notes.Add($"{(drafts ? "drafts, " : "")}{chunk} x {together}: {kept} places");
            }
        }
        return string.Join("; ", notes);
    });

    /// <summary>Where the states of a prompt are kept, against what the next prompt really has in common with it: Qwen4's own template (an earlier answer with its reasoning, and without) and Qwen3.5's, which leaves the reasoning out of
    /// earlier turns. The first place is the end of the system turns, the second is never behind what the next prompt repeats, and with Qwen4 it is the whole prompt.</summary>
    [TestMethod]
    public async Task ChatTemplates_PlacesToGoOn_AreRepeatedByTheNextPrompt() => await RunPureTest(async () =>
    {
        const string qwen35 = @"<|im_start|> content.split('</think>') {%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is true %}{{- '<think>\n' }}{%- else %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}";
        var small = new GGUFModel(); small.Metadata["tokenizer.chat_template"] = qwen35; small.Metadata["general.architecture"] = "qwen35"; var (big, _) = await LoadBpeFixture();
        foreach (var (name, model, tok) in new[] { ("Qwen4", big, SentencePieceTokenizer.FromGGUF(big)!), ("Qwen3.5", small, SentencePieceTokenizer.FromGGUF(big)!) })
        {
            var format = ChatTemplates.DetectChatFormat(model); int Id(string t) => tok.TryGetId(t, out int id) ? id : throw new Exception($"no {t}");
            foreach (bool thinking in new[] { true, false })
            {
                int[] Build(params (string, string)[] m) => ChatTemplates.BuildChatPrompt(model, tok, m, thinking).PromptIds;
                static int Common(int[] a, int[] b) { int n = 0; while (n < a.Length && n < b.Length && a[n] == b[n]) n++; return n; }
                var asked = Build(("system", "Be brief"), ("user", "Hi")); var (system, prompt) = ChatTemplates.PlacesToGoOn(tok, format, asked); string what = $"{name}, thinking {thinking}";
                // the system turns end where the user's begins
                int turns = asked.Take(system).Count(t => t == Id("<|im_start|>")), user = tok.Encode("user\n")[0]; if (system < 3 || asked[system] != Id("<|im_start|>") || asked[system + 1] != user || turns != (name == "Qwen4" ? 2 : 1)) throw new Exception($"{what}: the system turns end at {system} ({turns} turns)");
                if (Common(asked, Build(("system", "Be brief"), ("user", "why"))) < system) throw new Exception($"{what}: another conversation does not have the first {system} tokens");
                foreach (string answer in thinking ? new[] { "<think>why</think>Yes", "Yes" } : new[] { "Yes" })
                {
                    int same = Common(asked, Build(("system", "Be brief"), ("user", "Hi"), ("assistant", answer), ("user", "why")));
                    if (prompt > same) throw new Exception($"{what}, answer '{answer}': kept at {prompt} of {asked.Length}, the next prompt repeats {same}");
                }
                if (name == "Qwen4" ? prompt != asked.Length : asked[prompt] != Id("<think>")) throw new Exception($"{what}: kept at {prompt} of {asked.Length}");
                var bare = Build(("user", "Hi")); int own = ChatTemplates.PlacesToGoOn(tok, format, bare).System;      // Qwen4 has a first turn of its own
                if (bare.Take(own).Count(t => t == Id("<|im_start|>")) != (name == "Qwen4" ? 1 : 0)) throw new Exception($"{what}: a place behind a system text that is not there");
            }
        }
        if (ChatTemplates.PlacesToGoOn(SentencePieceTokenizer.FromGGUF(big)!, ChatTemplates.ChatFormat.Unknown, new[] { 5, 6, 7 }) != (0, 3)) throw new Exception("a model without these turns: the whole prompt and nothing else");
    });

    /// <summary>LFM2 with a system text: <see cref="GgufTextGenerationPipeline.WarmUpAsync"/> reads it, the first conversation and the next one go on behind it, with the answers of a fresh start.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel,WasmHeavy")]
    public async Task<string> Lfm2_SystemText_IsReadInTheWarmUp() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("a real model: the GPU lanes");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); bool saved = GgufGenerator.EnablePrefixCache; using var cts = new CancellationTokenSource(TimeSpan.FromMinutes(12));
        var file = await new ModelsHostStreamLoader(http).OpenAsync("LiquidAI/LFM2-1.2B-GGUF", "LFM2-1.2B-Q4_K_M.gguf", deselect: false, cts.Token); await using var stream = file.Stream; var lines = new List<string>();
        using var pipe = await GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, stream, maxSeqLen: 1024, ct: cts.Token); var gen = pipe.Generator; var greedy = new GenerationConfig { MaxNewTokens = 24 };
        string system = "You are the assistant of a shop for bicycles. " + string.Concat(Enumerable.Repeat("The shop is open from nine to six. It sells and repairs bicycles, and it lends them by the day. ", 12));
        try
        {
            GgufGenerator.EnablePrefixCache = true; await pipe.WarmUpAsync(greedy, system: system, ct: cts.Token);
            foreach (string question in new[] { "When do you open?", "Can I borrow a bicycle?" })
            {
                var messages = new[] { ("system", system), ("user", question) }; var ids = ChatTemplates.BuildChatPrompt(gen.Gguf, pipe.Tokenizer, messages).PromptIds; int text = ChatTemplates.PlacesToGoOn(pipe.Tokenizer, ChatTemplates.DetectChatFormat(gen.Gguf), ids).System;
                GgufGenerator.EnablePrefixCache = true; var on = await pipe.GenerateAsync(messages, greedy, ct: cts.Token); int reused = gen.LastReusedPrefix; if (text < 200 || reused != text) throw new Exception($"'{question}': went on from token {reused} of {ids.Length}, the system text ends at {text}");
                // from the start, on a session that keeps nothing: the marks go with it, so the next question needs the warm-up again
                GgufGenerator.EnablePrefixCache = false; var fresh = await pipe.GenerateAsync(messages, greedy, ct: cts.Token); if (on != fresh || on.Length < 10) throw new Exception($"'{question}': '{on}', from a fresh start '{fresh}'");
                GgufGenerator.EnablePrefixCache = true; await pipe.WarmUpAsync(greedy, system: system, ct: cts.Token); lines.Add($"'{on.Trim()}'");
            }
            await pipe.GenerateAsync(new[] { ("system", system), ("user", "When do you open?") }, greedy, ct: cts.Token); await pipe.GenerateAsync(new[] { ("system", system), ("user", "What do you sell?") }, greedy, ct: cts.Token);
            if (gen.LastReusedPrefix < 200) throw new Exception($"the second of two conversations went on from token {gen.LastReusedPrefix}");
            string line = $"[kept states] {accelerator.AcceleratorType}, LFM2: {string.Join("; ", lines)}"; Console.WriteLine(line); return line;
        }
        finally { GgufGenerator.EnablePrefixCache = saved; }
    });

    /// <summary>
    /// Data, 12-28: Qwen3.5 9B left 52,690,944 bytes on the device when it was unloaded, one copy of its recurrent states: the ones kept at the end of the prompt. Models with states of one cursor, each loaded, asked and unloaded several times,
    /// leave nothing.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_Unloaded_LeavesNothingOnTheDevice() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const int Lead = 20; bool few = accelerator.AcceleratorType == AcceleratorType.CPU, saved = GgufGenerator.EnablePrefixCache; var report = new List<string>(); long all = 0;
        var qwen4 = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); var prompt = Enumerable.Range(0, 32).Select(i => 8 + 5 * i % 23).ToArray();
        var models = new List<(string Name, byte[] File, bool Drafts)> { ("lfm2", WithVocabulary(BuildTinyLfm2GGUF(256, 32, 320, 128, 3, new Random(11))), false), ("qwen35", WithVocabulary(BuildTinyQwen35GGUF(256, 32, 320, 128, new Random(21))), false) };
        if (!few) models.AddRange(new[] { ("qwen4", qwen4, false), ("qwen4 with drafts", qwen4, true) });
        try
        {
            GgufGenerator.EnablePrefixCache = true;
            foreach (var (name, file, drafts) in models)
            {
                int kept = 0;
                long left = await LeftBehind(accelerator, few ? 1 : 3, async () =>
                {
                    using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), 64, ownsStream: true, drafts: drafts, engine: GgufEngine.Generator); gen.FewestSystemTokensToKeep = Lead; gen.PlacesToGoOn = p => (Lead, p.Length);
                    await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 4 }); kept = Math.Max(gen.Session.KeptAt(0), gen.Session.KeptAt(1));
                });
                if (kept < Lead) throw new Exception($"{name}: no states were kept, this tests nothing"); all += Math.Max(left, 0); report.Add($"{name} {left}");
            }
        }
        finally { GgufGenerator.EnablePrefixCache = saved; }
        Console.WriteLine($"[Unloaded] {accelerator.AcceleratorType}, bytes left: {string.Join(", ", report)}"); if (all > 0) throw new Exception($"bytes left on the device: {string.Join(", ", report)}");
    });

    /// <summary>
    /// The matrices of a model lie together in few buffers on CUDA and OpenCL (<see cref="InferenceSession.ShareWeightBuffers"/>): the same tokens and the same log-probabilities as with a buffer for each, and nothing left behind. Elsewhere the setting changes nothing.
    /// Then the places themselves: full buffers, one matrix too large for them, tied weights, multiples of 256 bytes, no two in one place.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufWeights_ShareBuffers_SameBits() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); bool shares = accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL, saved = InferenceSession.ShareWeightBuffers;
        var prompt = Enumerable.Range(0, 32).Select(i => 8 + 5 * i % 23).ToArray(); var report = new List<string>();
        try
        {
            foreach (string name in new[] { "qwen4exp-tiny.gguf", "qwen4exp-tiny-mtp.gguf", "gptoss-tiny.gguf" })
            {
                var file = await http.GetByteArrayAsync("test-models/" + name); var said = new List<int[]>(); var buffers = new List<int>(); var rows = new List<float[]>();
                foreach (bool on in new[] { false, true })
                {
                    InferenceSession.ShareWeightBuffers = on;
                    long left = await LeftBehind(accelerator, 1, async () =>
                    {
                        using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), 64, ownsStream: true, engine: GgufEngine.Generator); var r = await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 8 }); said.Add(r.GeneratedTokenIds); buffers.Add(gen.Session.OwnedBuffers);
                        gen.Session.ResetGGUFDecode(); using var x = accelerator.Allocate1D(prompt.Select(i => (float)i).ToArray()); var l = (await gen.Session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(x.View, new[] { 1, prompt.Length }, "input_ids") }))["logits"];
                        using var read = accelerator.Allocate1D<float>(l.Shape[^1]); read.View.CopyFrom(l.Data.SubView(l.ElementCount - read.Length, read.Length)); await accelerator.SynchronizeAsync(); rows.Add(await read.CopyToHostAsync<float>(0, read.Length));
                    });
                    if (left > 0) throw new Exception($"{name}, shared {on}: {left} bytes left on the device");
                }
                int half = said.Count / 2; if (said.Any(s => !s.SequenceEqual(said[0]))) throw new Exception($"{name}: other tokens: {string.Join(" / ", said.Select(s => string.Join(" ", s)))}");
                for (int i = 1; i < rows.Count; i++) for (int k = 0; k < rows[0].Length; k++) if (BitConverter.SingleToInt32Bits(rows[i][k]) != BitConverter.SingleToInt32Bits(rows[0][k])) throw new Exception($"{name}, load {i} of {rows.Count}, logit {k}: {rows[i][k]:R} instead of {rows[0][k]:R}");
                if (buffers[0] < 4 || (shares ? buffers[half] >= buffers[0] : buffers[half] != buffers[0])) throw new Exception($"{name}: {buffers[0]} buffers alone, {buffers[half]} shared"); report.Add($"{name} {buffers[0]} -> {buffers[half]}");
            }
            InferenceSession.ShareWeightBuffers = true; var owned = new List<MemoryBuffer1D<byte, Stride1D.Dense>>(); const int Most = (int)WeightBlocks.Most;
            try
            {
                var places = WeightBlocks.For(accelerator, new[] { (9L << 30, 1001), (5L, 70), (5L, 70), (100L, Most), (1L << 30, Most - 100), (2L << 30, 300), (3L << 30, Most + 1), (4L << 30, 0) }, owned);
                if ((places != null) != shares) throw new Exception($"places on {accelerator.AcceleratorType}: {places != null}");
                if (places != null)
                {
                    if (places.Count != 4) throw new Exception($"{places.Count} buffers for them"); if (places.TryTake(3L << 30, Most + 1, out _) || places.TryTake(4L << 30, 0, out _) || places.TryTake(5, 71 + 4, out _) || owned.Count != 0) throw new Exception("a place for a matrix that has none, or a buffer before it is needed");
                    if (!places.TryTake(2L << 30, 300, out var a) || !places.TryTake(9L << 30, 1001, out var b) || !places.TryTake(2L << 30, 300, out var again) || owned.Count != 1) throw new Exception($"two small ones: {owned.Count} buffers");
                    if (a.Length != 300 || b.Length != 1004 || owned[0].Length != 512 + 1004 || !again.Equals(a)) throw new Exception($"{a.Length} and {b.Length} bytes in {owned[0].Length}");
                    a.CopyFromCPU(Enumerable.Repeat((byte)1, 300).ToArray()); b.CopyFromCPU(Enumerable.Repeat((byte)2, 1004).ToArray()); var all = owned[0].GetAsArray1D(); if (all.Take(300).Any(v => v != 1) || all.Skip(512).Any(v => v != 2)) throw new Exception("the two share a place");
                }
            }
            finally { foreach (var buffer in owned) buffer.Dispose(); }
        }
        finally { InferenceSession.ShareWeightBuffers = saved; }
        Console.WriteLine($"[Weights] {accelerator.AcceleratorType}, buffers: {string.Join(", ", report)}");
    });
}
