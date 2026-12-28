using System.Text.Json;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // test-models/bpe-pre.gguf: the real Qwen4 vocabulary cut to its first 6000 merges, with its chat template. The expected ids are
    // llama.cpp's own /tokenize and /apply-template on that very file (tools/qwen4exp-ref/make_tokenizer_fixture.py), once per
    // tokenizer.ggml.pre value. The texts are the ones a missing or wrong word split gets wrong: digit runs, line ends, contractions,
    // combining marks, CJK, characters outside the BMP, special tokens written in text.
    private async Task<(GGUFModel Model, JsonElement Expected)> LoadBpeFixture()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var gguf = GGUFParser.Parse(await http.GetByteArrayAsync("test-models/bpe-pre.gguf"));
        return (gguf, JsonDocument.Parse(await http.GetStringAsync("test-models/bpe-pre.expected.json")).RootElement);
    }

    private static int[] Ints(JsonElement a) => a.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static string Pieces(GGUFModel m, IEnumerable<int> ids)
    {
        var tokens = m.GetMetadataStringArray("tokenizer.ggml.tokens")!;
        return string.Join("|", ids.Select(i => tokens[i]));
    }

    /// <summary>Byte-level BPE gives llama.cpp's ids for every text under every pre-tokenizer in the fixture, and decodes back to the text (one of them puts letters and accents together first).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task BpePreTokenizer_MatchesLlamaCpp() => await RunPureTest(async () =>
    {
        var (model, expected) = await LoadBpeFixture();
        var texts = expected.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToArray();
        var wrong = new List<string>(); int checks = 0;
        foreach (var pre in expected.GetProperty("ids").EnumerateObject())
        {
            model.Metadata["tokenizer.ggml.pre"] = pre.Name;
            var tok = SentencePieceTokenizer.FromGGUF(model)!;
            int i = 0;
            foreach (var want in pre.Value.EnumerateArray())
            {
                var text = texts[i++]; checks++;
                var got = tok.Encode(text);
                if (!got.SequenceEqual(Ints(want))) wrong.Add($"{pre.Name} {JsonSerializer.Serialize(text)}: got {Pieces(model, got)}, llama.cpp {Pieces(model, Ints(want))}");
                else if (tok.Decode(got) != BpePreTokenizer.For(pre.Name).Prepare(text)) wrong.Add($"{pre.Name} {JsonSerializer.Serialize(text)}: decodes to {JsonSerializer.Serialize(tok.Decode(got))}");
            }
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {checks} differ:\n" + string.Join("\n", wrong.Take(25)));
        Console.WriteLine($"[BpePre] {checks} texts x pre-tokenizers give llama.cpp's ids");
    });

    /// <summary>
    /// The pieces themselves, where the small vocabulary of the fixture has no merge that would show a wrong cut: letters above U+FFFF that have two cases and ones that have none, white space in falling powers of two, and the full stops of
    /// Chinese. The lengths are those of llama.cpp's expressions, read with Python's <c>regex</c>.
    /// </summary>
    [TestMethod]
    public async Task BpePreTokenizer_CutsWhereLlamaCppDoes() => await RunPureTest(async () =>
    {
        await Task.CompletedTask;
        foreach (var (pre, text, want) in new[]
        {
            ("deepseek-llm", "\U00010400\u01BB \U0001D400\u01BB c\U00010428", "2 5 2 2"), ("jais-2", "x" + new string(' ', 300) + "y" + new string(' ', 600), "1 256 32 8 2 1 2 512 64 16 8"),
            ("bloom", "\u4F60\u597D\u3002\u4E16\u754C\u3002 \u4F60\u3002\u597D", "2 1 2 1 2 1 1"), ("viking", "\u4F60\u3002\u4E16 12\u20263", "1 1 1 1 1 1 1 1"),
        })
            if (string.Join(" ", BpePreTokenizer.For(pre).Split(text).Select(p => p.Length)) is var got && got != want) throw new Exception($"{pre}: pieces of {got} characters, llama.cpp cuts {want}");
    });

    [TestMethod]
    public async Task BpePreTokenizer_UnknownName_IsRefused() => await RunPureTest(async () =>
    {
        var (model, _) = await LoadBpeFixture();
        model.Metadata["tokenizer.ggml.pre"] = "no-such-pre";
        try { SentencePieceTokenizer.FromGGUF(model); }
        catch (NotSupportedException ex) when (ex.Message.Contains("no-such-pre")) { return; }
        throw new Exception("an unknown pre-tokenizer was accepted");
    });
}
