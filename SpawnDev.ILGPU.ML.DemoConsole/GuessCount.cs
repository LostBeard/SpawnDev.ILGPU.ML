using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// How many tokens of an answer could be read from the chat itself? The next tokens are guessed as those that followed the last few tokens where these stood before (in the question, the history or the answer so far), the model
/// checks all guesses in one step and keeps those it would have written itself. Counted on answers a model really gives, before anything is built: the answer does not depend on the guesses, so one answer is enough for every rule.
/// GGUFGUESS &lt;model.gguf&gt; &lt;questions file&gt; [CUDA|OPENCL] [new=&lt;tokens&gt;]. The file: "=== kind" before every question.
/// </summary>
static class GuessCount
{
    /// <summary>Steps an answer takes, guesses sent and guesses kept: the last <paramref name="most"/> down to <paramref name="least"/> tokens are looked for, the latest place counts, up to <paramref name="guesses"/> tokens are taken from behind it.</summary>
    public static (int Steps, int Sent, int Kept, int StepsWith) Count(int[] question, int[] answer, int least, int most, int guesses)
    {
        var all = question.Concat(answer).ToArray(); int at = question.Length + 1, steps = 0, sent = 0, kept = 0, with = 0;      // the first token comes from reading the question
        while (at < all.Length)
        {
            int from = Find(all, at, least, most), n = 0, good = 0;
            // all guesses are known tokens: a place close to the end gives fewer
            if (from >= 0) n = Math.Min(guesses, at - from);
            while (good < n && at + good < all.Length && all[from + good] == all[at + good]) good++;
            steps++; sent += n; kept += good; if (n > 0) with++; at += good + 1;
        }
        return (steps, sent, kept, with);
    }

    // where the tokens before `at` stood last before, longest first: the place behind them, or -1
    private static int Find(int[] all, int at, int least, int most)
    {
        for (int n = Math.Min(most, at - 1); n >= least; n--)
            for (int end = at - 1; end >= n; end--)
            {
                int same = 0; while (same < n && all[end - 1 - same] == all[at - 1 - same]) same++;
                if (same == n) return end;
            }
        return -1;
    }

    public static async Task<int> Run(string[] args)
    {
        // a repeated text: after its first round everything is guessed; a text without repetition: nothing
        var once = Enumerable.Range(0, 40).ToArray(); var (s1, n1, k1, _) = Count(once, once, 2, 4, 4); if (k1 != 31 || s1 != 9 || n1 < k1) throw new Exception($"a repeated text: {s1} steps, {n1} sent, {k1} kept");
        var (s2, n2, k2, _) = Count(once, once.Select(i => i + 100).ToArray(), 1, 4, 4); if (s2 != 39 || n2 != 0 || k2 != 0) throw new Exception($"a new text: {s2} steps, {n2} sent, {k2} kept");
        int most = int.Parse(args.FirstOrDefault(a => a.StartsWith("new="))?[4..] ?? "400"); using var ctx = MLContext.Create().ToContext();
        using var acc = ctx.Devices.First(d => d.AcceleratorType == (args.Contains("OPENCL") ? AcceleratorType.OpenCL : AcceleratorType.Cuda)).CreateAccelerator(ctx);
        using var gen = await GgufGenerator.CreateAsync(acc, SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]), 4096, ownsStream: true, engine: GgufEngine.Generator); var model = gen.Session.GgufModel!; Console.WriteLine($"# {Path.GetFileName(args[1])} on {acc.Name}, answers of {most} tokens at most, greedy");
        var rules = new (int Least, int Guesses)[] { (Least: 1, Guesses: 3), (2, 1), (2, 3), (2, 7), (3, 3), (3, 7) }; var sums = rules.Select(_ => (Steps: 0, Sent: 0, Kept: 0, With: 0)).ToArray(); int written = 0;
        foreach (var part in File.ReadAllText(args[2]).ReplaceLineEndings("\n").Split("=== ", StringSplitOptions.RemoveEmptyEntries))
        {
            int line = part.IndexOf('\n'); string kind = part[..line].Trim(), question = part[(line + 1)..].Trim(); var (ids, stops) = ChatTemplates.BuildChatPrompt(model, gen.Tokenizer, new List<(string, string)> { ("user", question) }, thinking: false);
            var r = await gen.GenerateAsync(ids, new GenerationConfig { MaxNewTokens = most, Strategy = "greedy", EosTokenId = stops.Length > 0 ? stops[0] : -1 }, stopTokenIds: stops); var answer = r.GeneratedTokenIds.TakeWhile(t => !stops.Contains(t)).ToArray(); written += Math.Max(0, answer.Length - 1);
            Console.WriteLine($"{kind,-22} {ids.Length,5} read, {answer.Length,4} written; tokens a step: " + string.Join(", ", rules.Select((rule, i) =>
            {
                var c = Count(ids, answer, rule.Least, 4, rule.Guesses); sums[i] = (sums[i].Steps + c.Steps, sums[i].Sent + c.Sent, sums[i].Kept + c.Kept, sums[i].With + c.StepsWith);
                return $"{rule.Least}+/{rule.Guesses} {(c.Steps == 0 ? 0 : (answer.Length - 1.0) / c.Steps):F2}";
            })) + $" | {gen.Tokenizer.Decode(answer.Take(24).ToArray()).ReplaceLineEndings(" ")}");
        }
        Console.WriteLine("all answers together (rule = at least so many equal tokens / at most so many guesses):");
        for (int i = 0; i < rules.Length; i++) Console.WriteLine($"  {rules[i].Least}+/{rules[i].Guesses}: {(double)written / Math.Max(1, sums[i].Steps):F2} tokens a step; {100.0 * sums[i].With / Math.Max(1, sums[i].Steps):F0} % of the steps carry guesses, {(double)sums[i].Sent / Math.Max(1, sums[i].With):F1} each, {100.0 * sums[i].Kept / Math.Max(1, sums[i].Sent):F0} % of the guesses are right");
        return 0;
    }
}
