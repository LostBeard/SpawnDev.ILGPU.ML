using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// GGUFDRAWS &lt;model.gguf&gt; [new=256] [rounds=3] [temperature=0.8] [top=0.95] [penalty=1.1]: how fast a model writes a story when its tokens are drawn, as in a chat, against the best token each time. By turns, in one process: as it is; without the draw from more
/// than 64 tokens on the device (<see cref="DeviceSampler.Wide"/>); and without steps ahead. Tokens a second, and how many draws were left to the host.
/// </summary>
internal static class DrawSpeed
{
    public static async Task<int> RunAsync(string[] args)
    {
        string path = args[1]; using var context = MLContext.Create().ToContext(); using var accelerator = context.CreateCudaAccelerator(0);
        float Of(string name, float or) => args.FirstOrDefault(a => a.StartsWith(name + "=")) is { } a ? float.Parse(a[(name.Length + 1)..], System.Globalization.CultureInfo.InvariantCulture) : or;
        int most = (int)Of("new", 256), rounds = (int)Of("rounds", 3); bool prefix = GgufGenerator.EnablePrefixCache; GgufGenerator.EnablePrefixCache = false;
        try
        {
            using var gen = await GgufGenerator.CreateAsync(accelerator, File.OpenRead(path), 4096, ownsStream: true, drafts: false); await gen.RestOfTheLoad;
            var (ids, _) = ChatTemplates.BuildChatPrompt(gen.Gguf, gen.Tokenizer, new[] { ("user", "Write a short story about a lighthouse keeper who finds a letter in a bottle, with some dialogue.") }, thinking: false);
            var ways = new (string Name, bool Draws, bool Wide, bool Ahead)[] { ("best token", false, true, true), ("drawn", true, true, true), ("drawn, 64 candidates", true, false, true), ("drawn, no step ahead", true, true, false), ("drawn, as before both", true, false, false) };
            var seen = ways.Select(_ => new List<double>()).ToArray(); var host = new int[ways.Length]; var said = new string[ways.Length];
            for (int round = 0; round <= rounds; round++)
                for (int w = 0; w < ways.Length; w++)
                {
                    var (_, draws, wide, ahead) = ways[w]; DeviceSampler.Wide = wide; gen.StepsAhead = ahead; int before = gen.DeviceSamplerFallbacks;
                    var r = await gen.GenerateAsync(ids, new GenerationConfig { MaxNewTokens = most, Strategy = draws ? "top_p" : "greedy", TopP = Of("top", 0.95f), Temperature = Of("temperature", 0.8f), RepetitionPenalty = draws ? Of("penalty", 1.1f) : 1f, Seed = 7, IgnoreEos = true });
                    if (round > 0) seen[w].Add(r.Stats!.DecodeTokensPerSecond); host[w] = gen.DeviceSamplerFallbacks - before; said[w] = string.Join(' ', r.GeneratedTokenIds!);
                }
            Console.WriteLine($"{Path.GetFileName(path)}, {ids.Length} tokens read, {most} written, {gen.Engine}:");
            for (int w = 0; w < ways.Length; w++) { var l = seen[w].Order().ToArray(); Console.WriteLine($"  {ways[w].Name,-24} {l[l.Length / 2],7:F1} tok/s ({l[0]:F1} to {l[^1]:F1}), {host[w]} drawn by the host{(w > 1 ? said[w] == said[1] ? ", same text" : ", another text" : "")}"); }
        }
        finally { DeviceSampler.Wide = true; GgufGenerator.EnablePrefixCache = prefix; }
        return 0;
    }
}
