using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The engine learns with its first prompts how many tokens this device reads in one part, and a prompt read in other parts adds up in another order (logits move by about 0.005). Before two ways are compared bit for bit, the prompt is
    /// read until its parts are the same twice.
    /// </summary>
    private static async Task ReadUntilPartsSettle(GgufBatchDecoder dec, int[] ids)
    {
        var before = new List<int>(); var parts = new List<int>(); var saved = dec.PromptPartBegins; int same = 0;
        try
        {
            dec.PromptPartBegins = parts.Add;
            for (int i = 0; i < 10 && same < 3; i++) { parts.Clear(); await dec.PrefillAsync(ids, 0f); same = parts.SequenceEqual(before) ? same + 1 : 0; before = parts.ToList(); }
        }
        finally { dec.PromptPartBegins = saved; }
        if (same < 3) throw new Exception("the parts of a prompt still change after ten reads: " + string.Join(", ", before));
    }

    /// <summary>
    /// <see cref="GgufBatchDecoder"/>'s prefix reuse (<c>reusePrefix</c>: a chat's next turn re-sends the conversation, only the new part is prefilled) against a
    /// full prefill of the same prompt, Qwen2.5-0.5B: turn 2 of a conversation (greedy, and seeded top-p + penalty on device draws: a draw depends on the seed,
    /// the sequence and the position, so both must give the same tokens), the same prompt asked again (the reuse stops one token short: the last token's logits
    /// start the answer), a turn after a generation ended early by <c>shouldContinue</c> (the cache record of a short answer), and two sequences (sequence 0's
    /// region is the one reused). Token for token equal; the reused row counts must be what the conversation implies. A sampled answer may part where the draw lies on the edge between two tokens
    /// (<c>AtAnEdge</c>): a prompt read in parts of other lengths adds up in another order, which moves the logits by about 0.001 (as another product kernel does, with nothing reused), at most 0.02.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task GgufBatchDecoder_PrefixReuse_MatchesFullPrefill() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var hub = new ModelsHostStreamLoader(http);
        var src = await hub.OpenAsync("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf", deselect: false);
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, src.Stream, maxSeq: 1024, maxBatch: 2);
        if (accelerator.AcceleratorType == AcceleratorType.WebGPU) dec.CaptureWebGPU = true;
        var tok = SentencePieceTokenizer.FromGGUF(dec.Model)!;
        string Text(int[] t) { var d = tok.CreateStreamingDecoder(); var sb = new System.Text.StringBuilder(); foreach (var x in t) sb.Append(d.Push(x)); sb.Append(d.Finish()); return sb.ToString(); }
        (int[] Ids, HashSet<int> Stops) Prompt(List<(string, string)> m)
        {
            var (ids, stops) = ChatTemplates.BuildChatPrompt(dec.Model, tok, m, thinking: false);
            var set = stops.ToHashSet(); if (tok.EosId >= 0) set.Add(tok.EosId);
            return (ids, set);
        }
        var notes = new List<string>();
        bool ok = true;
        void Check(string name, int[] reused, int[] full, int keptRows, Func<int, bool> keptOk, string? edge = null)
        {
            bool same = reused.SequenceEqual(full), kept = keptOk(keptRows);
            ok &= (same || edge != null) && kept;
            if (edge != null) name += $" (the draw lies on an edge: {edge})";
            int at = 0; while (at < Math.Min(reused.Length, full.Length) && reused[at] == full[at]) at++;
            notes.Add($"{name}: {(same ? "identical" : $"DIFFERS at token {at}")} ({reused.Length} tokens), kept {keptRows} rows{(kept ? "" : " (WRONG)")}" +
                (same ? "" : $" | reused: {Text(reused)[..Math.Min(80, Text(reused).Length)]} | full: {Text(full)[..Math.Min(80, Text(full).Length)]}"));
        }

        // the answers part where one token's share of the draw ends and the other's begins, within 0.002 of the number drawn; null: they are the same, or part anywhere else
        async Task<string?> AtAnEdge(int[] prompt, int[] reused, int[] full, float T, float P, float pen, int seed)
        {
            int at = 0; while (at < Math.Min(reused.Length, full.Length) && reused[at] == full[at]) at++;
            if (T <= 0f || at == Math.Min(reused.Length, full.Length)) return null;
            await dec.PrefillAsync(prompt, 0f, false); for (int i = 0; i < at; i++) await dec.StepAsync(new[] { full[i] });
            var row = (await dec.ReadLogitsAsync())[..dec.Vocab]; double u = GgufBatchDecoder.DrawUniform(seed, 0, dec.Position); TextGenerationSampler.ApplyRepetitionPenalty(row, full[..at], pen);
            var a = DrawInterval(row, 0, dec.Vocab, T, P, full[at]); var b = DrawInterval(row, 0, dec.Vocab, T, P, reused[at]);
            string say = $"token {at}, {u:F5} between {a.Lo:F5} to {a.Hi:F5} and {b.Lo:F5} to {b.Hi:F5}"; if (Near(a.Lo, a.Hi) && Near(b.Lo, b.Hi)) return say;
            bool Near(double lo, double hi) => hi > lo && u >= lo - 0.002 && u <= hi + 0.002;
            notes.Add("NOT on an edge: " + say); return null;
        }

        foreach (var (mode, T, P, pen) in new[] { ("greedy", 0f, 1f, 1f), ("top-p 0.9 T 0.7 + penalty 1.15", 0.7f, 0.9f, 1.15f) })
        {
            // turn 1, then turn 2 with the answer and a new question appended
            var turn1 = new List<(string, string)> { ("user", "Name a large mammal that lives in the ocean.") };
            var (p1, stops) = Prompt(turn1);
            var a1 = (await dec.GenerateAsync(p1, 1, 40, T, P, 7, stops, repetitionPenalty: pen, reusePrefix: true))[0];
            var turn2 = new List<(string, string)>(turn1) { ("assistant", Text(a1)), ("user", "How much does it weigh?") };
            var (p2, _) = Prompt(turn2);
            var b = (await dec.GenerateAsync(p2, 1, 40, T, P, 7, stops, repetitionPenalty: pen, reusePrefix: true))[0];
            int kept2 = dec.LastReusedPrefix;
            var bFull = (await dec.GenerateAsync(p2, 1, 40, T, P, 7, stops, repetitionPenalty: pen, reusePrefix: false))[0];
            // the same prompt again: everything but the last token is reused
            var again = (await dec.GenerateAsync(p2, 1, 40, T, P, 7, stops, repetitionPenalty: pen, reusePrefix: true))[0];
            int keptAgain = dec.LastReusedPrefix;
            // AtAnEdge reads the prompt itself, so only now. Turn 2 shares turn 1's prompt at least (the answer's re-tokenised text may differ from its tokens past some point)
            Check($"{mode}, turn 2", b, bFull, kept2, k => k >= p1.Length && k < p2.Length, await AtAnEdge(p2, b, bFull, T, P, pen, 7));
            Check($"{mode}, same prompt again", again, bFull, keptAgain, k => k == p2.Length - 1, await AtAnEdge(p2, again, bFull, T, P, pen, 7));
        }

        // a generation ended early by shouldContinue, then a turn that reuses its rows
        {
            var t1 = new List<(string, string)> { ("user", "Count from one to twenty in words.") };
            var (p1, stops) = Prompt(t1);
            var shortA = (await dec.GenerateAsync(p1, 1, 60, 0f, 1f, 1, stops, reusePrefix: true, shouldContinue: (_, _) => ValueTask.FromResult(false)))[0];
            bool stoppedAtOne = shortA.Length == 1;
            int taken = 0;
            var five = (await dec.GenerateAsync(p1, 1, 60, 0f, 1f, 1, stops, reusePrefix: true, shouldContinue: (_, _) => ValueTask.FromResult(++taken < 5)))[0];
            bool stoppedAtFive = five.Length == 5;
            ok &= stoppedAtOne && stoppedAtFive;
            notes.Add($"shouldContinue: {(stoppedAtOne && stoppedAtFive ? "ended the generations at 1 and 5 tokens" : $"WRONG ({shortA.Length}, {five.Length} tokens)")}");
            var t2 = new List<(string, string)>(t1) { ("assistant", Text(five)), ("user", "Now in French.") };
            var (p2, _) = Prompt(t2);
            var r = (await dec.GenerateAsync(p2, 1, 30, 0f, 1f, 1, stops, reusePrefix: true))[0];
            int kept = dec.LastReusedPrefix;
            var f = (await dec.GenerateAsync(p2, 1, 30, 0f, 1f, 1, stops, reusePrefix: false))[0];
            Check("after a short answer", r, f, kept, k => k >= p1.Length && k < p2.Length);
        }

        // a generation ended by shouldContinue (as a stop string ends one) on host draws: its last token was never fed (no step is queued ahead), so its
        // row is unwritten; a next prompt that is the last prompt plus the answer's exact tokens plus more reuses right up to that token and must NOT claim it
        {
            bool devDraws = dec.DeviceSampling;
            dec.DeviceSampling = false;
            try
            {
                var t1 = new List<(string, string)> { ("user", "List five fruits.") };
                var (p1, stops) = Prompt(t1);
                int n = 0;
                var a = (await dec.GenerateAsync(p1, 1, 24, 0f, 1f, 1, stops, reusePrefix: true, shouldContinue: (_, _) => ValueTask.FromResult(++n < 6)))[0];
                var p2 = p1.Concat(a).Concat(tok.Encode(" And five vegetables?")).ToArray();
                var r = (await dec.GenerateAsync(p2, 1, 24, 0f, 1f, 1, stops, reusePrefix: true))[0];
                int kept = dec.LastReusedPrefix;
                var f = (await dec.GenerateAsync(p2, 1, 24, 0f, 1f, 1, stops, reusePrefix: false))[0];
                Check("host draws, a stopped answer's exact tokens continued", r, f, kept, k => a.Length == 6 && k == p1.Length + a.Length - 1);
            }
            finally { dec.DeviceSampling = devDraws; }
        }

        // two sequences: sequence 0's region holds the conversation that is reused
        {
            var t1 = new List<(string, string)> { ("user", "Give me one word for happy.") };
            var (p1, stops) = Prompt(t1);
            var two = await dec.GenerateAsync(p1, 2, 20, 0f, 1f, 1, stops, reusePrefix: true);
            var t2 = new List<(string, string)>(t1) { ("assistant", Text(two[0])), ("user", "And one for sad?") };
            var (p2, _) = Prompt(t2);
            var r = (await dec.GenerateAsync(p2, 1, 20, 0f, 1f, 1, stops, reusePrefix: true))[0];
            int kept = dec.LastReusedPrefix;
            var f = (await dec.GenerateAsync(p2, 1, 20, 0f, 1f, 1, stops, reusePrefix: false))[0];
            Check("after two sequences", r, f, kept, k => k >= p1.Length && k < p2.Length);
        }

        var report = $"{accelerator.AcceleratorType}: " + string.Join(" | ", notes);
        Console.WriteLine("[BatchPrefix] " + report);
        if (!ok) throw new Exception(report);
        return report;
    });

    /// <summary>
    /// <see cref="GgufBatchDecoder"/>'s top-k draw (<c>SampleAsync(row, topP, rng, topK)</c>: from the candidates up to <see cref="GgufBatchDecoder.Candidates"/>,
    /// the whole row past them) against <see cref="GgufBatchDecoder.SampleLogits(float[], int, int, float, float, double, int)"/> on the same logits with the same
    /// uniform: Qwen2.5-0.5B's prefill logits for a chat prompt, k 1, 2, 3, 5, 40, 64 and 100 (past the candidates), T 0.7 and 1.5, 200 uniforms each. Exactly equal
    /// (the candidates are the row's own values).
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task GgufBatchDecoder_TopK_MatchesHostSampler() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var hub = new ModelsHostStreamLoader(http);
        var src = await hub.OpenAsync("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf", deselect: false);
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, src.Stream, maxSeq: 512, maxBatch: 1);
        var tok = SentencePieceTokenizer.FromGGUF(dec.Model)!;
        var (ids, _) = ChatTemplates.BuildChatPrompt(dec.Model, tok, new List<(string, string)> { ("user", "Name three primary colors and say why they are called primary.") }, thinking: false);
        var notes = new List<string>();
        bool ok = true;
        foreach (float T in new[] { 0.7f, 1.5f })
        {
            await dec.PrefillAsync(ids, T);
            var row = await dec.ReadLogitsAsync();
            foreach (int k in new[] { 1, 2, 3, 5, 40, 64, 100 })
            {
                int bad = 0, distinct = 0; var seen = new HashSet<int>();
                for (int i = 0; i < 200; i++)
                {
                    int got = await dec.SampleAsync(0, 1f, new Random(1000 + i), k);
                    int want = GgufBatchDecoder.SampleLogits(row, 0, row.Length, T, 1f, new Random(1000 + i).NextDouble(), k);
                    if (got != want) bad++;
                    if (seen.Add(got)) distinct++;
                }
                ok &= bad == 0;
                notes.Add($"T {T} k {k}: {(bad == 0 ? "equal" : $"{bad} of 200 WRONG")} ({distinct} distinct tokens)");
            }
        }
        var report = $"{accelerator.AcceleratorType}: " + string.Join("; ", notes);
        Console.WriteLine("[BatchTopK] " + report);
        if (!ok) throw new Exception(report);
        return report;
    });

    /// <summary>Where the memory has an end (an iPhone), a prompt is read in parts that fit what is left, and what was read before costs nothing more. (The memory is checked in the browser: the tensor cores' products hold more, 23 MB where 14 were counted.) In one part this prompt works with more than 100 MB.</summary>
    [TestMethod(Timeout = 300_000)]
    public async Task GgufBatchDecoder_PromptWithinBudget_StaysInside() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var src = await new ModelsHostStreamLoader(http).OpenAsync("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf", deselect: false);
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, src.Stream, maxSeq: 2048, maxBatch: 1);
        var ids = Enumerable.Range(0, 1300).Select(i => 300 + i * 37 % 20000).ToArray(); var parts = new List<int>(); dec.PromptPartBegins = parts.Add;
        var before = accelerator.DeviceMemoryBudgetBytes;
        try
        {
            await dec.PrefillAsync(ids[..8], 0f); parts.Clear();       // kernels and small buffers
            long start = accelerator.AllocatedDeviceBytes, room = 150 * dec.PromptBytesPerRow; accelerator.DeviceMemoryBudgetBytes = start + room; dec.PromptWithinBudget = true;
            await dec.PrefillAsync(ids, 0f); await accelerator.SynchronizeAsync();
            long held = accelerator.AllocatedDeviceBytes - start; var logits = await dec.ReadLogitsAsync(); var small = parts.ToArray(); parts.Clear();
            await dec.PrefillAsync(ids.Reverse().ToArray(), 0f); var again = parts.ToArray(); parts.Clear();
            accelerator.DeviceMemoryBudgetBytes = null; int all = dec.PromptRowsThatFit();
            string told = $"{dec.PromptBytesPerRow >> 10} KB a row; {small.Length} parts, the second from {small.ElementAtOrDefault(1)}; {held >> 20} MB more held, {room >> 20} allowed";
            Console.WriteLine($"[WithinBudget] {accelerator.AcceleratorType}: {told}");
            if (small.Length < 2 || small.Zip(small.Skip(1), (a, b) => b - a).Any(n => n > 128) || held > room && accelerator.AcceleratorType == AcceleratorType.WebGPU || again.Length != small.Length || all != int.MaxValue || logits.Any(float.IsNaN)) throw new Exception(told + $"; then {again.Length} parts; {all} rows without a budget");
        }
        finally { accelerator.DeviceMemoryBudgetBytes = before; }
    });

    /// <summary>
    /// <see cref="GgufBatchDecoder.PrefillChunk"/>: a ~700-token prompt prefilled as one forward, in 256-row chunks and in 64-row chunks (each chunk its own
    /// WebGPU submission), then 32 greedy tokens: the same tokens, and the prefill's last-row logits within 1e-3. Then a turn whose new part (~700 tokens) runs
    /// in chunks over a reused prefix: the same tokens as a full one-forward prefill. Qwen3-0.6B. Added after SpawnDev.AI lost the WebGPU device on a ~600-token
    /// turn over a ~3k history prefilled as one forward (2026-11-01).
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task GgufBatchDecoder_ChunkedPrefill_MatchesOneForward() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var hub = new ModelsHostStreamLoader(http);
        var src = await hub.OpenAsync("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", deselect: false);
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, src.Stream, maxSeq: 2048, maxBatch: 1);
        var tok = SentencePieceTokenizer.FromGGUF(dec.Model)!;
        var text = string.Concat(Enumerable.Repeat("The lighthouse keeper watched the storm roll in over the grey water, counting the waves and the seconds between the flashes. ", 30));
        var (ids, stops) = ChatTemplates.BuildChatPrompt(dec.Model, tok, new List<(string, string)> { ("user", text + "Summarise this in one sentence.") }, thinking: false);
        var stopSet = stops.ToHashSet(); if (tok.EosId >= 0) stopSet.Add(tok.EosId);
        var notes = new List<string> { $"prompt {ids.Length} tokens" };
        bool ok = true;
        // f32 GEMMs (the Q8_0 tensor-core prefill off): this compares chunkings, and a chunk below the tensor-core row threshold takes the f32 GEMM while the
        // one forward takes the f16 one (MEASURED 2026-11-06: last-row logits 0.0316 apart). The Q8_0 tensor-core GEMM is gated on its own
        // (Gemm_MmaQ8_0_MatchesOracle_AndIsTaken).
        // A product is not shared among the cores either: how it is cut over K goes by the number of rows, and with it the order of its sum (MEASURED 2026-12-30, Q8_0 in the packed kernels:
        // 0.0227 apart with the sharing, 0 without it).
        // An RTX 20 card unpacks Q8_0 inside its tensor cores whatever EnableMmaQ8 says (Packed16; RTX 2060: 0.0341 apart, 2026-12-30).
        // More than 320 rows of Q8_0 are rounded to 8 bits, as llama.cpp does, and fewer to 16 (2027-01-01: 0.0453 apart, and so in 5.8.89): the exact products here. The attention's tensor cores sum in an order that goes by the rows, too (0.0105).
        var rounding = Kernels.FusedDequantMatMul.Rounding; Kernels.FusedDequantMatMul.Rounding = Kernels.ProductRounding.Exact; dec.FlashMma = false;
        // The browser's kernels for prompts take their inputs (products) or their queries and keys (attention) in 16-bit floats, and how many rows there are decides whether they run (0.0148 apart in Chrome, 2027-01-01). Each has its own test.
        var prompts = (Kernels.FusedDequantMatMul.PromptDots, Kernels.PromptAttention.Enabled); (Kernels.FusedDequantMatMul.PromptDots, Kernels.PromptAttention.Enabled) = (false, false);
        var saved = (Kernels.FusedDequantMatMul.EnableMmaQ8, Kernels.FusedDequantMatMul.EvenTiles, Kernels.FusedDequantMatMul.KqSplitK, Kernels.FusedDequantMatMul.Packed16);
        (Kernels.FusedDequantMatMul.EnableMmaQ8, Kernels.FusedDequantMatMul.EvenTiles, Kernels.FusedDequantMatMul.KqSplitK, Kernels.FusedDequantMatMul.Packed16) = (false, false, false, 0);
        try
        {
        async Task<(int[] Tokens, float[] Logits)> Run(int chunk)
        {
            dec.PrefillChunk = chunk;
            await dec.PrefillAsync(ids, 0f);
            var logits = await dec.ReadLogitsAsync();
            var t = (await dec.GenerateAsync(ids, 1, 32, 0f, 1f, 1, stopSet))[0];
            return (t, logits);
        }
        var one = await Run(100000);
        foreach (int chunk in new[] { 256, 64 })
        {
            var r = await Run(chunk);
            float d = 0; for (int i = 0; i < one.Logits.Length; i++) d = Math.Max(d, Math.Abs(one.Logits[i] - r.Logits[i]));
            bool same = r.Tokens.SequenceEqual(one.Tokens) && d <= 1e-3f;
            ok &= same;
            notes.Add($"chunks of {chunk}: {(same ? "same tokens" : "DIFFERS")}, last-row logits max |diff| {d:G3}");
        }
        // a turn whose long new part runs in chunks over a reused prefix
        dec.PrefillChunk = 256;
        var a1 = (await dec.GenerateAsync(ids, 1, 16, 0f, 1f, 1, stopSet, reusePrefix: true))[0];
        var (ids2, _) = ChatTemplates.BuildChatPrompt(dec.Model, tok, new List<(string, string)> { ("user", text + "Summarise this in one sentence."),
            ("assistant", tok.Decode(a1)), ("user", text + "Now count the sentences.") }, thinking: false);
        var reused = (await dec.GenerateAsync(ids2, 1, 24, 0f, 1f, 1, stopSet, reusePrefix: true))[0];
        int kept = dec.LastReusedPrefix;
        dec.PrefillChunk = 100000;
        var full = (await dec.GenerateAsync(ids2, 1, 24, 0f, 1f, 1, stopSet, reusePrefix: false))[0];
        bool turnOk = reused.SequenceEqual(full) && kept > 0 && ids2.Length - kept > 256;
        ok &= turnOk;
        notes.Add($"turn 2: {ids2.Length - kept} new over {kept} reused in chunks of 256: {(turnOk ? "same tokens as one full forward" : "DIFFERS")}");
        }
        finally { (Kernels.FusedDequantMatMul.EnableMmaQ8, Kernels.FusedDequantMatMul.EvenTiles, Kernels.FusedDequantMatMul.KqSplitK, Kernels.FusedDequantMatMul.Packed16) = saved; Kernels.FusedDequantMatMul.Rounding = rounding; (Kernels.FusedDequantMatMul.PromptDots, Kernels.PromptAttention.Enabled) = prompts; }
        var report = $"{accelerator.AcceleratorType}: " + string.Join("; ", notes);
        Console.WriteLine("[ChunkedPrefill] " + report);
        if (!ok) throw new Exception(report);
        return report;
    });

    /// <summary>
    /// <see cref="GgufBatchDecoder.FlashPrefill"/> (the prefill's tiled attention) against the three-kernel path it replaced for prefills: Qwen3-0.6B (head width
    /// 128) and Qwen2.5-0.5B (64, two kv heads for fourteen query heads), a ~740-token prompt prefilled in one forward, then a second ~770-token part over it
    /// (rows that start past position 0); the last row's logits within 1e-3 and the same 24 greedy tokens. Both tiled kernels are checked, each by the route it
    /// reports (<see cref="GgufBatchDecoder.LastFlashKernel"/>): the grouped-query kernel (<see cref="GgufBatchDecoder.FlashGqa"/>, 2026-11-02: G = 2 and G = 7,
    /// the latter with idle query vectors in each block) and the older one.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task GgufBatchDecoder_FlashPrefill_MatchesThreeKernelPath() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var hub = new ModelsHostStreamLoader(http);
        var notes = new List<string>();
        bool ok = true;
        var text = string.Concat(Enumerable.Repeat("The lighthouse keeper watched the storm roll in over the grey water, counting the waves and the seconds between the flashes. ", 30));
        // F32 caches: this compares two attention kernels, so their inputs must not carry 16-bit rounding. Each run computes its own prefill; with F16 caches a
        // layer's float-order difference (1e-7) moves the next layer's K / V across F16 rounding boundaries (a 1e-3 step), MEASURED 2026-11-02 at 4-7e-3 in the
        // logits. The F16 cache is gated on its own (GgufBatchDecoder_HalfKvCache_MatchesF32).
        bool halfSaved = GgufBatchDecoder.HalfKvCache;
        GgufBatchDecoder.HalfKvCache = false;
        // f32 GEMMs too, for the same reason: with the Q8_0 tensor-core prefill (f16 operands) the two attention kernels' float-order difference crosses f16
        // rounding boundaries in the next layer's GEMM input (MEASURED 2026-11-06: 0.007-0.022 in the logits; the packed kernels of 2026-12-29 the same, 0.012). The GEMM is gated on its own.
        bool mmaQ8Saved = Kernels.FusedDequantMatMul.EnableMmaQ8; int? packed16Saved = Kernels.FusedDequantMatMul.Packed16;
        Kernels.FusedDequantMatMul.EnableMmaQ8 = false; Kernels.FusedDequantMatMul.Packed16 = 0;
        // (and products that round their inputs to 8 bits, the default since 5.8.89, carry such a difference over the boundaries of those: exact products here, and not the browser's prompt kernels, whose inputs are
        // 16-bit floats: 2.4e-3 in Chrome, 2027-01-01)
        var roundingSaved = Kernels.FusedDequantMatMul.Rounding; Kernels.FusedDequantMatMul.Rounding = Kernels.ProductRounding.Exact; bool? dotsSaved = Kernels.FusedDequantMatMul.PromptDots; Kernels.FusedDequantMatMul.PromptDots = false;
        try
        {
        foreach (var (repo, file) in new[] { ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf"), ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf") })
        {
            var src = await hub.OpenAsync(repo, file, deselect: false);
            using var dec = await GgufBatchDecoder.CreateAsync(accelerator, src.Stream, maxSeq: 2048, maxBatch: 1);
            dec.PrefillChunk = 100000;
            var tok = SentencePieceTokenizer.FromGGUF(dec.Model)!;
            var (ids, stops) = ChatTemplates.BuildChatPrompt(dec.Model, tok, new List<(string, string)> { ("user", text + "Summarise this in one sentence.") }, thinking: false);
            var stopSet = stops.ToHashSet(); if (tok.EosId >= 0) stopSet.Add(tok.EosId);
            var more = tok.Encode(text + " And again, briefly.");
            async Task<(float[] L1, float[] L2, int[] T, string? K)> Run(bool flash, bool gqa)
            {
                dec.FlashPrefill = flash;
                dec.FlashGqa = gqa;
                await dec.PrefillAsync(ids, 0f);
                string? kernel = dec.LastFlashKernel;
                var l1 = await dec.ReadLogitsAsync();
                var t = (await dec.GenerateAsync(ids, 1, 24, 0f, 1f, 1, stopSet, reusePrefix: false))[0];
                var all = ids.Concat(t).Concat(more).ToArray();
                await dec.GenerateAsync(ids, 1, 24, 0f, 1f, 1, stopSet, reusePrefix: false);
                await dec.PrefillAsync(all, 0f, reusePrefix: true);                      // the second part over the first's rows
                var l2 = await dec.ReadLogitsAsync();
                return (l1, l2, t, kernel);
            }
            static float Diff(float[] a, float[] b) { float d = 0; for (int i = 0; i < a.Length; i++) d = Math.Max(d, Math.Abs(a[i] - b[i])); return d; }
            var three = await Run(false, false);
            // both tiled kernels against the three-kernel path: the grouped-query one (default; G = 2 with D = 128 on qwen3-0.6b, G = 7 with D = 64 and idle query
            // vectors on qwen2.5-0.5b) and the older one; each must be the kernel that ran
            foreach (var (gqa, want) in new[] { (true, "gqa-tiled"), (false, "tiled") })
            {
                var flash = await Run(true, gqa);
                float d1 = Diff(flash.L1, three.L1), d2 = Diff(flash.L2, three.L2);
                bool good = d1 <= 1e-3f && d2 <= 1e-3f && flash.T.SequenceEqual(three.T) && flash.K == want;
                ok &= good;
                notes.Add($"{file} {flash.K ?? "none"}: prompt {ids.Length}, logits max |diff| {d1:G3}, second part ({more.Length} over the first) {d2:G3}, tokens {(flash.T.SequenceEqual(three.T) ? "same" : "DIFFER")}{(flash.K == want ? "" : $" (wanted {want})")}{(good ? "" : " (WRONG)")}");
            }
            dec.FlashGqa = true;
        }
        }
        finally { GgufBatchDecoder.HalfKvCache = halfSaved; Kernels.FusedDequantMatMul.EnableMmaQ8 = mmaQ8Saved; Kernels.FusedDequantMatMul.Packed16 = packed16Saved; Kernels.FusedDequantMatMul.Rounding = roundingSaved; Kernels.FusedDequantMatMul.PromptDots = dotsSaved; }
        var report = $"{accelerator.AcceleratorType}: " + string.Join("; ", notes);
        Console.WriteLine("[FlashPrefill] " + report);
        if (!ok) throw new Exception(report);
        return report;
    });
}
