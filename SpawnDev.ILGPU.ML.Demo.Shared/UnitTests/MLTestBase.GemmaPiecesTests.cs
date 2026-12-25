using System.Text.Json;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // test-models/gemma4-pieces.gguf and gemma3-pieces.gguf: the real vocabularies of Gemma 4 (cut to its first 12,000 merges) and Gemma 3 (its best 6,000 pieces), metadata only. The expected ids are llama.cpp's
    // own on those files, and Hugging Face's tokenizers (Gemma 4) and sentencepiece (Gemma 3) give the same for all 65 texts (tools/qwen4exp-ref/make_gemma_tokenizer_fixture.py).
    /// <summary>
    /// Gemma 4's pieces are put together in the order of its merges (its scores are all -1000), and Gemma 3's runs of spaces, which the file writes as user-defined pieces of real spaces, are found. Decoding gives the text
    /// back exactly, at once and token by token, with the spaces it begins with.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GemmaPieces_MatchLlamaCpp() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma-pieces.expected.json")).RootElement;
        var texts = expected.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToArray(); var wrong = new List<string>(); int checks = 0;
        foreach (var name in new[] { "gemma4", "gemma3" })
        {
            var model = GGUFParser.Parse(await http.GetByteArrayAsync($"test-models/{name}-pieces.gguf")); var tok = SentencePieceTokenizer.FromGGUF(model)!;
            var want = expected.GetProperty("ids").GetProperty(name).EnumerateArray().Select(Ints).ToArray(); if (want.Length != texts.Length) throw new Exception($"{name}: {want.Length} lists of ids for {texts.Length} texts");
            for (int i = 0; i < texts.Length; i++)
            {
                var got = tok.Encode(texts[i]); checks++;
                if (!got.SequenceEqual(want[i])) { wrong.Add($"{name} \"{texts[i][..Math.Min(40, texts[i].Length)]}\": {Pieces(model, got)} instead of {Pieces(model, want[i])}"); continue; }
                if (tok.Decode(got) != texts[i]) wrong.Add($"{name}: \"{texts[i]}\" came back as \"{tok.Decode(got)}\"");
                var stream = tok.CreateStreamingDecoder(); var told = string.Concat(got.Select(stream.Push)) + stream.Finish(); if (told != texts[i]) wrong.Add($"{name}: \"{texts[i]}\" was told token by token as \"{told}\"");
            }
            // the fixture tells the difference: without the merges, or without the types that mark the runs of spaces, some of these texts get other ids
            if (!model.Metadata.Remove(name == "gemma4" ? "tokenizer.ggml.merges" : "tokenizer.ggml.token_type")) throw new Exception($"{name}: the file has no such list");
            var blind = SentencePieceTokenizer.FromGGUF(model)!; int others = Enumerable.Range(0, texts.Length).Count(i => !blind.Encode(texts[i]).SequenceEqual(want[i])); if (others < 5) throw new Exception($"{name}: only {others} texts need the list");
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {checks}: {string.Join("; ", wrong.Take(6))}");
    });
}
