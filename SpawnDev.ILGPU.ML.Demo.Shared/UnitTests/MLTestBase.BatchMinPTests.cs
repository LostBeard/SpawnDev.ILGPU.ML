using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>The penalties rest inside a tool call (<see cref="GenerationConfig.PenaltyRestFrom"/>): the rule on the host, and the decoder's penalty kernel following it row by row.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task GgufBatchDecoder_PenaltiesRestInsideAToolCall() => await RunTest(async accelerator =>
    {
        const int Open = 7, Close = 8, Best = 100, Second = 200, V = 5000;
        // what was said, the two tokens, and what the next token is penalised for (null: the penalties rest)
        var cases = new (int[] Said, int? From, int? To, int[]? Window)[]
        {
            (new[] { Best }, Open, Close, new[] { Best }), (new[] { Best, Open }, Open, Close, null), (new[] { Open, Best, Best }, Open, Close, null), (new[] { Open, Best, Close }, Open, Close, new int[0]),
            (new[] { Open, Second, Close, Best }, Open, Close, new[] { Best }), (new[] { Best, Open, Second, Close }, Open, Close, new[] { Best }), (new[] { Open, Close, Best, Open, Best }, Open, Close, null),
            (new[] { Close, Best }, Open, Close, new[] { Close, Best }), (new[] { Open, Best, Close }, Open, null, null), (new[] { Open, Best }, null, Close, new[] { Open, Best }), (new[] { Best, Open }, Open, Open, new[] { Best }),
        };
        foreach (var (said, from, to, want) in cases)
        {
            var window = TextGenerationSampler.PenaltyWindow(said, 0, from, to, out bool rests);
            if (rests != (want == null) || !window.SequenceEqual(want ?? new int[0])) throw new Exception($"[{string.Join(",", said)}] from {from} to {to}: window [{string.Join(",", window)}], rests {rests}");
        }
        if (!TextGenerationSampler.PenaltyWindow(new[] { 1, 2, Open, 3, Close, 4 }, 2, Open, Close, out _).SequenceEqual(new[] { 2, 4 })) throw new Exception("the last two outside the call are 2 and 4");
        if (TextGenerationSampler.PenaltyWindow(new int[0], 64, Open, Close, out bool atStart).Length != 0 || atStart) throw new Exception("nothing said yet: nothing rests");
        if (!GgufBatchDecoder.SupportsDeviceDraws(accelerator)) return;      // the host draws there, by the rule above
        foreach (var setting in cases.GroupBy(c => (c.From, c.To)))
        {
            var rows = setting.ToArray(); var logits = new float[rows.Length * V];
            for (int r = 0; r < rows.Length; r++) { logits[r * V + Best] = 10f; logits[r * V + Second] = 9f; }
            foreach (var (penalty, presence) in new[] { (2f, 0f), (1f, 3f) })
            {
                var got = await GgufBatchDecoder.DrawRowsAsync(accelerator, logits, rows.Length, V, 0f, 1f, 1, 5, windows: rows.Select(c => c.Said).ToArray(), repetitionPenalty: penalty, presencePenalty: presence, penaltyRestFrom: setting.Key.From, penaltyRestTo: setting.Key.To);
                for (int r = 0; r < rows.Length; r++)
                    if (got[r] != (rows[r].Window?.Contains(Best) == true ? Second : Best)) throw new Exception($"[{string.Join(",", rows[r].Said)}] from {setting.Key.From} to {setting.Key.To}, penalty {penalty}, presence {presence}: drew {got[r]}");
            }
        }
    });

    /// <summary>
    /// Min-p and the presence penalty in <see cref="GgufBatchDecoder"/>'s device draws (<see cref="GgufBatchDecoder.DrawRowsAsync"/>) against the host sampler with the same uniform
    /// (<see cref="TextGenerationSampler.ApplyRepetitionPenalty"/> + <see cref="TextGenerationSampler.ApplyPresencePenalty"/> on each row's window, then
    /// <see cref="GgufBatchDecoder.SampleLogits(float[], int, int, float, float, double, int, float)"/>), 64 rows of 50,003 tokens per case: min-p on the candidates path (sharp rows, and top-k), the
    /// same with the whole-row path forced, a flat row whose nucleus is wider than the candidates (the whole-row path's own min-p cut), and penalties with min-p. Every case
    /// must also change some draw against the same case without min-p / presence (it is exercised). ComfyUI's TextGenerate sampling mode has both (SpawnGen's ask). Min-p 1 (the top of
    /// ComfyUI's range) must also equal the argmax on every row, on both paths.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufBatchDecoder_MinPAndPresence_MatchHostSampler() => await RunTest(async accelerator =>
    {
        if (!GgufBatchDecoder.SupportsDeviceDraws(accelerator)) throw new UnsupportedTestException("device draws need groups of 256 threads");
        const int V = 50003, R = 64, Pos = 777;
        var rng = new Random(23);
        float Gauss() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        float[] Rows(float sigma) { var a = new float[R * V]; for (int i = 0; i < a.Length; i++) a[i] = sigma * Gauss(); return a; }
        var notes = new List<string>();
        bool ok = true;
        async Task Case(string name, float[] lg, float T, float topP, float minP, bool force, int seed, int[][]? windows = null, float penalty = 1f, float presence = 0f, bool greedy = false, int topK = 0, bool? shortPath = false)
        {
            var got = await GgufBatchDecoder.DrawRowsAsync(accelerator, lg, R, V, T, topP, seed, Pos, force, windows, penalty, 0, 0, topK, minP, presence);
            var plain = await GgufBatchDecoder.DrawRowsAsync(accelerator, lg, R, V, T, topP, seed, Pos, force, windows, 1f, 0, 0, topK, 0f, 0f);
            var hl = (float[])lg.Clone();
            if (windows != null)
            {
                var row = new float[V];
                for (int r = 0; r < R; r++)
                {
                    Array.Copy(hl, (long)r * V, row, 0, V);
                    TextGenerationSampler.ApplyRepetitionPenalty(row, windows[r], penalty);
                    TextGenerationSampler.ApplyPresencePenalty(row, windows[r], presence);
                    Array.Copy(row, 0, hl, (long)r * V, V);
                }
            }
            int eq = 0, changed = 0, argmax = 0; var bad = new List<string>();
            for (int r = 0; r < R; r++)
            {
                double u = GgufBatchDecoder.DrawUniform(seed, r, Pos);
                int want = GgufBatchDecoder.SampleLogits(hl, r, V, T, topP, u, topK, minP);
                if (got[r] == want) eq++; else if (bad.Count < 3) bad.Add($"[row {r}: host {want}, device {got[r]}]");
                if (got[r] != plain[r]) changed++;
                int best = 0; long o = (long)r * V;
                for (int i = 1; i < V; i++) if (hl[o + i] > hl[o + best]) best = i;
                if (got[r] == best) argmax++;
            }
            // the path a case is named after: a draw stays on the candidates when they hold the nucleus (or the k best); else, and when forced, the whole row is read. Until 12-24 no case stayed there
            int stay = 0;
            for (int r = 0; r < R && !force; r++)
            {
                if (topK > 0) { if (topK <= GgufBatchDecoder.Candidates) stay++; continue; }
                var top = new PriorityQueue<float, float>(); float max = float.NegativeInfinity; double total = 0, held = 0; long o = (long)r * V;
                for (int i = 0; i < V; i++) max = Math.Max(max, hl[o + i]);
                for (int i = 0; i < V; i++) { float v = hl[o + i]; total += Math.Exp((v - max) / T); if (top.Count < GgufBatchDecoder.Candidates) top.Enqueue(v, v); else if (v > top.Peek()) top.EnqueueDequeue(v, v); }
                while (top.TryDequeue(out float v, out _)) held += Math.Exp((v - max) / T);
                if (held > 1.001 * topP * total) stay++;
            }
            bool caseOk = eq == R && changed > 0 && (!greedy || argmax == R) && (shortPath is bool all ? stay == (all ? R : 0) : stay > 0 && stay < R);      // null: some rows on each path
            if (greedy) name += $" ({argmax}/{R} = greedy)";
            ok &= caseOk;
            notes.Add($"{name}: {eq}/{R} equal, {stay} on the candidates, {changed} draws changed by min-p / presence" + (bad.Count > 0 ? " " + string.Join(" ", bad) : ""));
        }
        var rnd = Rows(4f);
        await Case("T 1, min-p 0.05 (nucleus past the candidates)", rnd, 1f, 1f, 0.05f, false, 31);
        await Case("same, whole row forced", rnd, 1f, 1f, 0.05f, true, 32);
        await Case("T 1, top-p 0.9 then min-p 0.3 (both paths)", rnd, 1f, 0.9f, 0.3f, false, 33, shortPath: null);
        // min-p 1 (ComfyUI's widget and HF's MinPLogitsWarper take [0, 1]; SpawnGen hit "[0, 1)" at 1): only the best token stays, so the draw is greedy on both paths
        await Case("T 2, min-p 1 (nucleus past the candidates)", rnd, 2f, 1f, 1f, false, 37, greedy: true);
        await Case("T 2, min-p 1, whole row forced", rnd, 2f, 1f, 1f, true, 38, greedy: true);
        // the short path, which ordinary chats take: a few tokens hold nearly all the mass, or top-k keeps no more than the candidates
        var sharp = Rows(10f);
        await Case("sharp, top-p 0.9 then min-p 0.3 (candidates)", sharp, 1f, 0.9f, 0.3f, false, 39, shortPath: true);
        await Case("top-k 40, top-p 0.95, min-p 0.2 (candidates)", rnd, 1f, 0.95f, 0.2f, false, 40, topK: 40, shortPath: true);
        await Case("sharp, min-p 1 (candidates)", sharp, 1f, 0.9f, 1f, false, 41, greedy: true, shortPath: true);
        var flat = Rows(1f);
        await Case("flat T 1.5, top-p 0.99 then min-p 0.5 (nucleus past the candidates)", flat, 1.5f, 0.99f, 0.5f, false, 34);
        // penalties: each row's window holds the row's 8 best tokens (so the penalties move the draw), repeated
        var windows = new int[R][];
        for (int r = 0; r < R; r++)
        {
            var best = Enumerable.Range(0, V).OrderByDescending(i => rnd[(long)r * V + i]).Take(8).ToArray();
            windows[r] = best.Concat(best).ToArray();
        }
        await Case("repetition 1.1 + presence 1.5, min-p 0.05", rnd, 1f, 1f, 0.05f, false, 35, windows, 1.1f, 1.5f);
        await Case("presence 2.0 alone, whole row forced", rnd, 1f, 0.95f, 0f, true, 36, windows, 1f, 2f);
        var report = $"{accelerator.AcceleratorType}: " + string.Join("; ", notes);
        Console.WriteLine("[BatchMinP] " + report);
        if (!ok) throw new Exception(report);
        return report;
    });
}
