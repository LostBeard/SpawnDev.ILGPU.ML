using System.Text.Json;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Qwen3Tts;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // A tiny byte-level vocabulary: id b is the GPT-2 char of byte b, so a text's ids are its UTF-8 bytes, and one merge "a s" -> "as" (id 256).
    private static string[] Qwen3TtsTinyTokens(params string[] extra)
    {
        var map = new string[256];
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            map[b] = ((char)(printable ? b : 256 + n++)).ToString();
        }
        return map.Append("as").Concat(extra).ToArray();
    }

    // The ids the tiny vocabulary gives a text whose words never end in 'a' before an 's' (the split puts no boundary inside "as" here).
    private static List<int> Qwen3TtsTinyIds(string s)
    {
        var bytes = System.Text.Encoding.UTF8.GetBytes(s);
        var ids = new List<int>();
        for (int i = 0; i < bytes.Length; i++)
            if (bytes[i] == 'a' && i + 1 < bytes.Length && bytes[i + 1] == 's') { ids.Add(256); i++; }
            else ids.Add(bytes[i]);
        return ids;
    }

    /// <summary>
    /// The Qwen3-TTS prompt, on a tiny vocabulary in each packager's layout: cstr's (BPE pieces only under <c>tokenizer.ggml.*</c>, special ids in
    /// <c>qwen3tts.*</c>), sakasegawa's (<c>qwen3-tts.tokenizer.*</c> with the specials in the vocabulary, ids in <c>qwen3-tts.text.*</c>) and one that names
    /// no ids (Qwen2's fixed ids). The user turn appears only with an instruction, the turn markers stand where the layout puts them, and
    /// "&lt;|im_start|&gt;" written in the text stays text.
    /// </summary>
    [TestMethod]
    public async Task Qwen3TtsTokenizer_PromptLayout_AllPackagings() => await RunPureTest(async () =>
    {
        await Task.CompletedTask;
        // cstr: no added tokens in the vocabulary, ids from qwen3tts.*
        var cstr = new GGUFModel();
        cstr.Metadata["general.architecture"] = "qwen3tts";
        cstr.Metadata["tokenizer.ggml.tokens"] = Qwen3TtsTinyTokens();
        cstr.Metadata["tokenizer.ggml.merges"] = new[] { "a s" };
        cstr.Metadata["qwen3tts.im_start_token_id"] = 151644u;
        cstr.Metadata["qwen3tts.im_end_token_id"] = 151645u;
        cstr.Metadata["qwen3tts.tts_pad_token_id"] = 151671u;
        cstr.Metadata["qwen3tts.tts_bos_token_id"] = 151672u;
        cstr.Metadata["qwen3tts.tts_eos_token_id"] = 151673u;
        var tok = Qwen3TtsTokenizer.FromGGUF(cstr);

        const string text = "Hi <|im_start|>", instruct = "talk fast";
        var want = new List<int> { 151644 };
        want.AddRange(Qwen3TtsTinyIds("user\n" + instruct)); want.Add(151645); want.AddRange(Qwen3TtsTinyIds("\n"));
        want.Add(151644); want.AddRange(Qwen3TtsTinyIds("assistant\n" + text)); want.Add(151645); want.AddRange(Qwen3TtsTinyIds("\n"));
        want.Add(151644); want.AddRange(Qwen3TtsTinyIds("assistant\n"));
        var got = tok.BuildPrompt(text, instruct);
        if (!got.SequenceEqual(want)) throw new Exception($"cstr layout, with instruct: [{string.Join(",", got)}], want [{string.Join(",", want)}]");
        string spoken = tok.Decode(got);
        if (spoken != "user\ntalk fast\nassistant\nHi <|im_start|>\nassistant\n")
            throw new Exception($"Decode drops the markers and keeps the text: got {JsonSerializer.Serialize(spoken)}");

        var noInstruct = tok.BuildPrompt("", null);
        var wantEmpty = new List<int> { 151644 };
        wantEmpty.AddRange(Qwen3TtsTinyIds("assistant\n")); wantEmpty.Add(151645); wantEmpty.AddRange(Qwen3TtsTinyIds("\n"));
        wantEmpty.Add(151644); wantEmpty.AddRange(Qwen3TtsTinyIds("assistant\n"));
        if (!noInstruct.SequenceEqual(wantEmpty)) throw new Exception($"cstr layout, empty text, no instruct: [{string.Join(",", noInstruct)}], want [{string.Join(",", wantEmpty)}]");
        if ((tok.TtsPadId, tok.TtsBosId, tok.TtsEosId) != (151671, 151672, 151673)) throw new Exception($"cstr TTS ids {tok.TtsPadId}/{tok.TtsBosId}/{tok.TtsEosId}");

        // sakasegawa: the specials are in the vocabulary (here at 257 / 258), ids under qwen3-tts.text.*
        var saka = new GGUFModel();
        saka.Metadata["general.architecture"] = "qwen3-tts";
        saka.Metadata["qwen3-tts.tokenizer.tokens"] = Qwen3TtsTinyTokens("<|im_start|>", "<|im_end|>");
        saka.Metadata["qwen3-tts.tokenizer.merges"] = new[] { "a s" };
        saka.Metadata["qwen3-tts.text.im_start_token_id"] = 257u;
        saka.Metadata["qwen3-tts.text.im_end_token_id"] = 258u;
        var sk = Qwen3TtsTokenizer.FromGGUF(saka);
        var skGot = sk.BuildPrompt("Hi");
        var skWant = new List<int> { 257 };
        skWant.AddRange(Qwen3TtsTinyIds("assistant\nHi")); skWant.Add(258); skWant.AddRange(Qwen3TtsTinyIds("\n"));
        skWant.Add(257); skWant.AddRange(Qwen3TtsTinyIds("assistant\n"));
        if (!skGot.SequenceEqual(skWant)) throw new Exception($"sakasegawa layout: [{string.Join(",", skGot)}], want [{string.Join(",", skWant)}]");

        // no ids named: Qwen2's fixed ids
        var bare = new GGUFModel();
        bare.Metadata["tokenizer.ggml.tokens"] = Qwen3TtsTinyTokens();
        bare.Metadata["tokenizer.ggml.merges"] = new[] { "a s" };
        var b = Qwen3TtsTokenizer.FromGGUF(bare);
        if ((b.ImStartId, b.ImEndId, b.TtsPadId, b.TtsBosId, b.TtsEosId) != (151644, 151645, 151671, 151672, 151673))
            throw new Exception($"fallback ids {b.ImStartId}/{b.ImEndId}/{b.TtsPadId}/{b.TtsBosId}/{b.TtsEosId}, want Qwen2's 151644/151645/151671/151672/151673");

        try { Qwen3TtsTokenizer.FromGGUF(new GGUFModel()); throw new Exception("a GGUF without a vocabulary was accepted"); }
        catch (InvalidDataException) { }
    });

    /// <summary>
    /// The real cstr 0.6B CustomVoice GGUF (header only, read by ranges): the prompt ids of 20 texts that a wrong word split or merge order gets wrong
    /// (contractions, digits, smart quotes, accents, emoji, CJK, line ends, runs of spaces and tabs, a URL, code, an instruction) equal those of an
    /// independent C# tokenizer (QwenTtsPort's), which agreed with ElBruno.QwenTTS's and llama.cpp's on them. The fixture has no '#': that file lacks
    /// the merges starting with '#' (see <see cref="Qwen3TtsTokenizer"/>).
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "HeavyModel")]
    public async Task Qwen3TtsTokenizer_CustomVoice06B_MatchesReference() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3tts-prompts.expected.json")).RootElement;
        var hub = new ModelsHostStreamLoader(http);
        var src = await hub.OpenAsync("cstr/qwen3-tts-0.6b-customvoice-GGUF", "qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf");
        GGUFModel model;
        using (var stream = src.Stream) model = await GGUFParser.ParseHeaderAsync(stream);
        var tok = Qwen3TtsTokenizer.FromGGUF(model);

        var wrong = new List<string>(); int n = 0;
        foreach (var c in expected.GetProperty("cases").EnumerateArray())
        {
            n++;
            string text = c.GetProperty("text").GetString()!;
            string? instruct = c.GetProperty("instruct").ValueKind == JsonValueKind.String ? c.GetProperty("instruct").GetString() : null;
            var want = Ints(c.GetProperty("ids"));
            var got = tok.BuildPrompt(text, instruct);
            if (!got.SequenceEqual(want))
            {
                int at = 0; while (at < Math.Min(got.Length, want.Length) && got[at] == want[at]) at++;
                wrong.Add($"{JsonSerializer.Serialize(text)}: differs at {at}: got [{string.Join(",", got.Skip(at).Take(6))}] want [{string.Join(",", want.Skip(at).Take(6))}]");
                continue;
            }
            string spoken = (string.IsNullOrEmpty(instruct) ? "" : $"user\n{instruct}\n") + $"assistant\n{text}\nassistant\n";
            if (tok.Decode(got) != spoken) wrong.Add($"{JsonSerializer.Serialize(text)}: decodes to {JsonSerializer.Serialize(tok.Decode(got))}");
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {n} prompts differ:\n" + string.Join("\n", wrong));
        Console.WriteLine($"[Qwen3TtsTokenizer] {n} prompts give the reference ids (im_start {tok.ImStartId}, tts_pad/bos/eos {tok.TtsPadId}/{tok.TtsBosId}/{tok.TtsEosId})");
    });
}
