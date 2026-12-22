using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Prefix reuse with a model whose state describes ONE position (Gated DeltaNet scan and conv history, Qwen4's PLE history), through the real generator on
    /// the tiny Qwen4. K/V rows can be reused from any position, this state only where the last turn ended:
    /// the same prompt again and a prompt that shares only its beginning must prefill from zero, a follow-up that continues the last turn may reuse it, and
    /// each must give the tokens of a generator that never reuses anything.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_RecurrentState_ReusesThePrefixOnlyWhereItEnded()
    {
        await RecurrentPrefixReuse(promptChunk: null, topK: null);
        await RecurrentPrefixReuse(promptChunk: 5, topK: 8);                                 // prompts in parts that end inside a block, on a model that has to choose its blocks
    }

    private async Task RecurrentPrefixReuse(int? promptChunk, uint? topK) => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan
        using var _simt = PinSimtGemm();
        var (gguf, _) = await LoadQwen4Tiny();
        if (topK is uint k) gguf = Qwen4WithTopK(gguf, k);
        bool saved = GgufGenerator.EnablePrefixCache;
        try
        {
            using var fresh = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(gguf), maxSeqLen: 128, ownsStream: true);
            using var reusing = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(gguf), maxSeqLen: 128, ownsStream: true);
            fresh.Session.PromptChunk = int.MaxValue;
            if (promptChunk is int part) reusing.Session.PromptChunk = part;
            var rnd = new Random(9);
            int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rnd.Next(4, 512)).ToArray();   // 3 is the EOS
            async Task<int[]> Run(GgufGenerator g, bool prefixCache, int[] prompt)
            {
                GgufGenerator.EnablePrefixCache = prefixCache;
                return (await g.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 6 })).GeneratedTokenIds;
            }
            async Task<int[]> Turn(string what, int[] prompt, int reused)
            {
                var want = await Run(fresh, false, prompt);
                var got = await Run(reusing, true, prompt);
                if (reusing.LastReusedPrefix != reused) throw new Exception($"{what}: reused {reusing.LastReusedPrefix} tokens, expected {reused}");
                if (!got.SequenceEqual(want)) throw new Exception($"{what}: tokens {string.Join(",", got)}, without any reuse {string.Join(",", want)}");
                return got;
            }

            var first = Ids(24);
            var answer = await Turn("first turn", first, 0);
            if (answer.Length != 6) throw new Exception($"the first turn stopped after {answer.Length} tokens: no follow-up to test");
            await Turn("the same prompt again", first, 0);
            // the last sampled token was never fed back: the state stands after the fifth
            var followUp = first.Concat(answer).Concat(Ids(7)).ToArray();
            await Turn("a follow-up", followUp, first.Length + answer.Length - 1);
            var edited = first[..20].Concat(Ids(9)).ToArray();
            var other = await Turn("a prompt that shares 20 tokens", edited, 0);
            if (other.SequenceEqual(answer)) throw new Exception("the prompts give the same tokens: this test cannot see a wrong state");
            Console.WriteLine($"[qwen4exp reuse] reuse only for the follow-up ({first.Length + answer.Length - 1} tokens); all four turns equal a run without reuse{(promptChunk is int n ? $" and in one piece, with prompts in parts of {n}" : "")}");
        }
        finally { GgufGenerator.EnablePrefixCache = saved; }
    });
}
