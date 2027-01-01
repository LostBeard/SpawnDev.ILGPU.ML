using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>Answers with a draft model beside a chat model, against the same answers without: GGUFDRAFTS &lt;model.gguf&gt; &lt;draft.gguf&gt; [tokens=256] [context=2048] [OPENCL] [ways=sure:most,...] [first | cold: the answers right after loading, with and without the warm-up]. For each text the tokens a second (without the prompt), how many
/// drafts were right, where the rounds' time went, and from which token on the answers differ, if they do.</summary>
internal static class DraftSpeed
{
    static readonly (string Name, string Question)[] Texts =
    {
        ("text", "Write a text about the sea, in about 250 words."), ("code", "Write a C# class for a stack of integers with Push, Pop, Peek and Count, with comments, and a short program that uses it."),
        ("facts", "Explain in detail how a bicycle stays upright, and list the parts of a bicycle with what each is for."), ("german", "Schreibe eine kurze Geschichte über einen Leuchtturmwärter und seinen Hund."),
    };

    public static async Task<int> RunAsync(string[] args)
    {
        string? Of(string name) => args.FirstOrDefault(a => a.StartsWith(name + "="))?[(name.Length + 1)..];
        int tokens = int.Parse(Of("tokens") ?? "256"), context = int.Parse(Of("context") ?? "2048");
        var ways = (Of("ways") ?? "auto:4,0:4").Split(',').Select(w => w.Split(':')).Select(w => (Sure: w[0] == "auto" ? -1 : double.Parse(w[0], System.Globalization.CultureInfo.InvariantCulture), Most: int.Parse(w[1]))).ToArray();
        using var ctx = MLContext.Create().ToContext(); using var acc = args.Contains("OPENCL") ? ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.OpenCL).CreateAccelerator(ctx) : ctx.CreateCudaAccelerator(0);
        using var small = File.OpenRead(args[2]); var clock = System.Diagnostics.Stopwatch.StartNew();
        using var gen = await GgufGenerator.CreateAsync(acc, GGUFSplitStream.OpenFile(args[1]), context, ownsStream: true, draftModel: small);
        Console.WriteLine($"# {gen.Gguf.Name} on {acc.Name} ({acc.AcceleratorType}), loaded in {clock.Elapsed.TotalSeconds:F1} s, {tokens} tokens an answer, greedy");
        GgufGenerator.EnablePrefixCache = false;
        async Task<GenerationResult> Answer(string question, int most)
        {
            var (prompt, _) = ChatTemplates.BuildChatPrompt(gen.Gguf, gen.Tokenizer, new[] { ("user", question) }, false);
            return await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = most, Strategy = "greedy", IgnoreEos = true });
        }
        static double Speed(GenerationResult r) => r.Stats!.DecodeTokensPerSecond;
        // "first": what a user sees after loading: the warm-up (or none: "cold"), then each text once with drafts as they are by default
        if (args.Contains("first") || args.Contains("cold"))
        {
            clock.Restart(); if (!args.Contains("cold")) await Answer("Tell me in three sentences what you can do.", Math.Max(16, gen.TokensToKnowRounds));      // as GgufTextGenerationPipeline.WarmUpAsync
             Console.WriteLine(args.Contains("cold") ? "  no warm-up" : $"  warm-up {clock.Elapsed.TotalSeconds:F1} s");
            for (int turn = 0; turn < 2; turn++) foreach (var (name, question) in Texts) { var a = await Answer(question, tokens); Console.WriteLine($"  answer {turn * Texts.Length + Array.FindIndex(Texts, t => t.Name == name) + 1} ({name}): {Speed(a),6:F1} tok/s"); }
            return 0;
        }
        gen.UseDrafts = false; await Answer("Say hello.", 40); gen.UseDrafts = true; gen.ConfigureRounds = r => { r.Sure = 0; r.Weighs = false; }; await Answer("Say hello.", 40);      // kernels and recorded steps
        var totals = new double[ways.Length + 1];
        foreach (var (name, question) in Texts)
        {
            gen.UseDrafts = false; var plain = await Answer(question, tokens); totals[0] += 1 / Speed(plain);
            Console.WriteLine($"{name,-7} without drafts {Speed(plain),6:F1} tok/s: {plain.Text[..Math.Min(70, plain.Text.Length)].ReplaceLineEndings(" ")}");
            gen.UseDrafts = true;
            for (int w = 0; w < ways.Length; w++)
            {
                InferenceSession.MtpRounds? rounds = null; var (sure, most) = ways[w]; gen.ConfigureRounds = r => { r.Weighs = sure < 0; r.Sure = sure; r.Most = most; rounds = r; };
                var a = await Answer(question, tokens); totals[w + 1] += 1 / Speed(a); int same = 0; while (same < a.GeneratedTokenIds.Length && a.GeneratedTokenIds[same] == plain.GeneratedTokenIds[same]) same++;
                double n = Math.Max(1, rounds!.Steps);
                Console.WriteLine($"        {(sure < 0 ? $"weighed most {most}, {rounds!.Paused} without, {rounds.Unchecked} unchecked" : $"sure {sure:F2} most {most}")} {Speed(a),6:F1} tok/s, {tokens / n:F2} tokens a round, {rounds.Right} of {rounds.Drafted} right ({100.0 * rounds.Right / Math.Max(1, rounds.Drafted):F0} %); ms a round: first draft {rounds.FirstDraftMs / n:F2}, others {rounds.MoreDraftsMs / n:F2}, check {rounds.CheckMs / n:F2}, reading it {rounds.ReadCheckMs / n:F2}"
                    + (same == a.GeneratedTokenIds.Length ? "; same tokens" : $"; other tokens from {same} on"));
            }
        }
        Console.WriteLine($"# all texts: without {Texts.Length / totals[0]:F1} tok/s; " + string.Join(", ", ways.Select((w, i) => $"{w.Sure:F2}:{w.Most} {Texts.Length / totals[i + 1]:F1} ({totals[0] / totals[i + 1]:F2} x)")));
        return 0;
    }
}
