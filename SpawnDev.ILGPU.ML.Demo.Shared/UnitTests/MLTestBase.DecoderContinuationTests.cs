using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="SentencePieceTokenizer.CreateStreamingDecoder(bool)"/> / <see cref="SentencePieceTokenizer.Decode(int[], bool)"/> with continuation (Data,
    /// for SpawnDev.Hive resuming a partial reply on another peer): on a SentencePiece vocab a fresh stream drops the first word-start marker's space and a
    /// continuation keeps it (the space between the partial and the resumed text), streaming and whole-run alike, also when the first token is a
    /// multi-byte glyph held back across pushes; a byte-level BPE vocab decodes the same either way. Host only (no device).
    /// </summary>
    [TestMethod]
    public async Task SentencePiece_Continuation_KeepsTheJoiningSpace() => await RunTest(async accelerator =>
    {
        await Task.CompletedTask;
        if (accelerator.AcceleratorType != global::ILGPU.Runtime.AcceleratorType.CPU) throw new UnsupportedTestException("host-only tokenizer test: the CPU lane runs it");
        // SentencePiece (llama-2 style): ▁ marks a word start; <0xC3><0xA9> is "é" as two byte-fallback tokens
        var tokens = new[] { "<unk>", "<s>", "</s>", "▁Hello", "▁world", "▁caf", "<0xC3>", "<0xA9>", "▁" };
        var types = new[] { 2, 3, 3, 1, 1, 1, 6, 6, 1 };
        var sp = new SentencePieceTokenizer(tokens, new float[tokens.Length], types);
        string Stream(SentencePieceStreamingDecoder d, params int[] ids) { var s = ""; foreach (var id in ids) s += d.Push(id); return s + d.Finish(); }
        var checks = new List<(string What, string Got, string Want)>
        {
            ("stream fresh", Stream(sp.CreateStreamingDecoder(), 3, 4), "Hello world"),
            ("stream continuation", Stream(sp.CreateStreamingDecoder(continuation: true), 3, 4), " Hello world"),
            ("Decode fresh", sp.Decode(new[] { 3, 4 }), "Hello world"),
            ("Decode continuation", sp.Decode(new[] { 3, 4 }, continuation: true), " Hello world"),
            ("stream continuation, glyph first", Stream(sp.CreateStreamingDecoder(continuation: true), 8, 6, 7), " é"),
            ("stream fresh, glyph first", Stream(sp.CreateStreamingDecoder(), 8, 6, 7), "é"),
            ("stream continuation mid-word", Stream(sp.CreateStreamingDecoder(continuation: true), 5, 6, 7), " café"),
        };
        // byte-level BPE: spaces are explicit (Ġ), so continuation changes nothing
        var bpeTokens = new[] { "<unk>", "ĠHello", "Ġworld", "Hi" };
        var bpe = new SentencePieceTokenizer(bpeTokens, new float[bpeTokens.Length], new[] { 2, 1, 1, 1 }, byteLevelBpe: true, merges: null);
        checks.Add(("BPE fresh", Stream(bpe.CreateStreamingDecoder(), 1, 2), " Hello world"));
        checks.Add(("BPE continuation", Stream(bpe.CreateStreamingDecoder(continuation: true), 1, 2), " Hello world"));
        checks.Add(("BPE no leading space", Stream(bpe.CreateStreamingDecoder(continuation: true), 3, 2), "Hi world"));
        // the generator's text stream (GenerationConfig.Continuation reaches it on both GGUF engines): what a caller's onDelta receives, and the final text
        async Task<(string Deltas, string Text)> ViaTextStream(bool continuation, params int[] ids)
        {
            var deltas = new System.Text.StringBuilder();
            var ts = new SpawnDev.ILGPU.ML.Pipelines.TextStream(sp, null, d => { deltas.Append(d); return Task.CompletedTask; }, continuation);
            foreach (var id in ids) await ts.PushAsync(id);
            await ts.FinishAsync();
            return (deltas.ToString(), ts.Text);
        }
        var fresh = await ViaTextStream(false, 3, 4); var resumed = await ViaTextStream(true, 3, 4);
        checks.Add(("TextStream fresh deltas", fresh.Deltas, "Hello world")); checks.Add(("TextStream fresh text", fresh.Text, "Hello world"));
        checks.Add(("TextStream continuation deltas", resumed.Deltas, " Hello world")); checks.Add(("TextStream continuation text", resumed.Text, " Hello world"));
        var bad = checks.Where(c => c.Got != c.Want).Select(c => $"{c.What}: got \"{c.Got}\", want \"{c.Want}\"").ToList();
        if (bad.Count > 0) throw new Exception(string.Join("; ", bad));
        return $"{checks.Count} decodes as expected (fresh drops, continuation keeps the joining space; byte-level BPE unchanged)";
    });
}
