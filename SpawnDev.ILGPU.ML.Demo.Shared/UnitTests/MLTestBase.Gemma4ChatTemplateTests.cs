using System.Linq;
using System.Text.Json;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// gemma4 chat-template structure regression. gemma4's turn markers are CONTROL TOKENS
/// (&lt;|turn&gt; / &lt;turn|&gt; / &lt;|think|&gt;), emitted as single ids — NOT gemma2/3's
/// &lt;start_of_turn&gt; text. This locks the structure ChatTemplates.BuildGemma4PromptTokens emits
/// (bos, system turn with the think toggle, user turn, open model turn) against a synthetic vocab —
/// no GPU, pure CPU logic. The real-model token ids are validated end-to-end by Examples/04.
/// </summary>
public partial class MLTestBase
{
    [TestMethod]
    public async Task Gemma4ChatTemplate_EmitsControlTokenStructure() => await RunTest(async accelerator =>
    {
        // Synthetic gemma4-ish vocab: the control tokens the template needs + minimal text pieces so
        // Encode() of "system\n"/"user\n"/"model\n"/the prompt produces something (exact text ids don't
        // matter — the test asserts CONTROL-token placement).
        string[] toks = { "<unk>", "<bos>", "<eos>", "<|turn>", "<turn|>", "<|think|>",
                          "▁system", "▁user", "▁model", "▁Hi", "\n" };
        var scores = new float[toks.Length];
        var tok = new SentencePieceTokenizer(toks, scores);
        int bos = Idx("<bos>"), turnO = Idx("<|turn>"), turnC = Idx("<turn|>"), think = Idx("<|think|>");
        int Idx(string s) => System.Array.IndexOf(toks, s);

        var ids = ChatTemplates.BuildGemma4PromptTokens(tok, systemPrompt: null, userMessage: "Hi", thinking: true);

        if (ids.Length < 6) throw new Exception($"prompt too short ({ids.Length})");
        if (ids[0] != bos) throw new Exception($"prompt must start with <bos> ({bos}), got {ids[0]}");
        if (ids[1] != turnO) throw new Exception($"<bos> must be followed by <|turn> ({turnO}), got {ids[1]}");
        if (!ids.Contains(think)) throw new Exception("thinking:true must emit the <|think|> toggle");
        int nOpen = ids.Count(i => i == turnO), nClose = ids.Count(i => i == turnC);
        if (nOpen != 3) throw new Exception($"expected 3 <|turn> opens (system/user/model), got {nOpen}");
        if (nClose != 2) throw new Exception($"expected 2 <turn|> closes (system/user; model turn stays OPEN for generation), got {nClose}");
        // The LAST <|turn> (model turn) must NOT be followed by a <turn|> — it's left open to generate.
        int lastOpen = System.Array.LastIndexOf(ids, turnO);
        if (ids.Skip(lastOpen).Contains(turnC))
            throw new Exception("the final model turn must stay OPEN (no <turn|> after the last <|turn>) so generation can continue");

        // thinking:false omits the toggle.
        var noThink = ChatTemplates.BuildGemma4PromptTokens(tok, systemPrompt: null, userMessage: "Hi", thinking: false);
        if (noThink.Contains(think)) throw new Exception("thinking:false must NOT emit <|think|>");
        if (noThink.Count(i => i == turnO) != 2) throw new Exception("without thinking, a system message or tools there is no system turn");

        // The stop-token helper resolves the turn-close id.
        if (ChatTemplates.Gemma4TurnCloseId(tok) != turnC)
            throw new Exception("Gemma4TurnCloseId must return the <turn|> id");

        Console.WriteLine($"[Gemma4ChatTemplate] structure OK: bos→<|turn>system+<|think|>→<turn|>→<|turn>user→<turn|>→<|turn>model(open); " +
            $"{nOpen} opens / {nClose} closes; thinking toggle gated.");
        await Task.CompletedTask;
    });

    /// <summary>Every prompt is what Google's own template writes, id by id: 19 conversations with system messages, thoughts, tools, calls and results, with thinking on and off, by the templates of the 12B and
    /// the E2B. The expected texts come from the templates themselves (tools/gemma4-ref/make_chat_fixture.py).</summary>
    [TestMethod]
    public async Task Gemma4Chat_MatchesGooglesTemplates() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var fixture = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma4-chat.expected.json")).RootElement;
        var control = fixture.GetProperty("control").EnumerateArray().Select(t => t.GetString()!).ToArray();
        var cases = fixture.GetProperty("cases").EnumerateArray().ToArray();
        // every control token is one id and every character another, so the ids show the exact text and which parts of it are tokens
        var pieces = control.Concat(cases.SelectMany(c => c.GetProperty("text").GetString()!).Concat(string.Concat(control)).Concat("/").Distinct().Select(c => c == ' ' ? "\u2581" : c.ToString())).ToArray();
        var tok = new SentencePieceTokenizer(pieces, new float[pieces.Length]) { AddSpacePrefix = false };
        string Show(int[] ids) => string.Concat(ids.Select(i => i < 0 ? "?" : pieces[i])).Replace('\u2581', ' ');
        int[] Ids(string text)
        {
            var ids = new List<int>(); int at = 0;
            while (at < text.Length)
            {
                int next = text.Length; string? token = null;
                foreach (var t in control) if (text.IndexOf(t, at, StringComparison.Ordinal) is >= 0 and var i && i < next) { next = i; token = t; }
                if (next > at) ids.AddRange(tok.Encode(text[at..next]));
                if (token != null) { ids.Add(Array.IndexOf(control, token)); next += token.Length; }
                at = next;
            }
            return ids.ToArray();
        }
        void Same(string what, int[] got, int[] want) { if (!got.SequenceEqual(want)) throw new Exception($"{what}: got\n{Show(got)}\nexpected\n{Show(want)}"); }

        foreach (var c in cases)
        {
            string size = c.GetProperty("template").GetString()!, template = fixture.GetProperty("templates").GetProperty(size).GetString()!; bool thinking = c.GetProperty("thinking").GetBoolean();
            string what = $"{size}, thinking {(thinking ? "on" : "off")}, {c.GetProperty("name").GetString()}";
            var messages = c.GetProperty("messages").EnumerateArray().Select(m => (m[0].GetString()!, m[1].GetString()!)).ToList();
            var tools = c.GetProperty("tools") is { ValueKind: JsonValueKind.Array } ts ? ts.EnumerateArray().Select(t => JsonSerializer.Serialize(t)).ToList() : null;
            var want = Ids(c.GetProperty("text").GetString()!);
            if (Show(want) != c.GetProperty("text").GetString()) throw new Exception($"{what}: the test's own ids do not give the text");
            Same(what, ChatTemplates.BuildGemma4MultiTurnPromptTokens(tok, messages, thinking, toolsJson: tools, emptyThinking: ChatTemplates.ClosesThinking(template)), want);
            // the way a chat takes: format and empty thought block from the model's own template; with tools it does not think
            var model = new GGUFModel { Metadata = new() { ["tokenizer.chat_template"] = template } };
            var (ids, stops) = ChatTemplates.BuildChatPrompt(model, tok, messages, thinking, tools);
            Same("BuildChatPrompt, " + what, ids, thinking && tools != null ? ChatTemplates.BuildChatPrompt(model, tok, messages, false, tools).PromptIds : want);
            if (Show(stops) != "<turn|>") throw new Exception($"{what}: stops {Show(stops)}");
        }
        if (cases.Length < 100) throw new Exception($"the fixture has {cases.Length} prompts");

        // single turns of a conversation in the K/V cache, with places for pictures and sound: what Gemma4MultimodalPipeline reads
        int turns = 0;
        foreach (var t in fixture.GetProperty("turns").EnumerateArray())
        {
            string template = fixture.GetProperty("templates").GetProperty(t.GetProperty("template").GetString()!).GetString()!, text = t.GetProperty("text").GetString()!, media = string.Concat(t.GetProperty("media").EnumerateArray().Select(m => m.GetString()));
            bool thinking = t.GetProperty("thinking").GetBoolean(), first = t.GetProperty("first").GetBoolean(); int place = media.Length > 0 ? text.IndexOf(media, StringComparison.Ordinal) : -1;
            var (ids, at) = ChatTemplates.BuildGemma4TurnTokens(tok, t.GetProperty("user").GetString()!, first, t.GetProperty("system").GetString(), thinking, ChatTemplates.ClosesThinking(template), media.Length > 0);
            string what = $"turn {++turns}: {t.GetRawText()}";
            Same(what, ids, Ids(place < 0 ? text : text.Remove(place, media.Length)));
            if (at != (place < 0 ? -1 : Ids(text[..place]).Length)) throw new Exception($"{what}: the media at {at}");
        }
        if (turns < 90) throw new Exception($"the fixture has {turns} turns");

        // what no template says: how the texts are read
        int[] Chat(params (string, string)[] messages) => ChatTemplates.BuildGemma4MultiTurnPromptTokens(tok, messages, thinking: false);
        Same("one question", ChatTemplates.BuildGemma4PromptTokens(tok, "Be brief.", "Hi", thinking: true), Ids("<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"));
        const string call = "<|tool_call>call:get_weather{days:3,place:<|\"|>Paris<|\"|>}<tool_call|>";
        Same("a call as Gemma writes it", Chat(("user", "Hi"), ("assistant", call), ("tool", "Sunny")), Ids($"<bos><|turn>user\nHi<turn|>\n<|turn>model\n{call}<|tool_response>response:get_weather{{value:<|\"|>Sunny<|\"|>}}<tool_response|>"));
        Same("an answer whose thoughts were opened by the prompt", Chat(("user", "Hi"), ("assistant", "They greet me.<channel|>Hello!"), ("user", "Yes")),
            Ids("<bos><|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nYes<turn|>\n<|turn>model\n"));
        Same("a result without a call", Chat(("user", "Hi"), ("assistant", "Hello!"), ("tool", "Sunny")), Ids("<bos><|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nSunny<turn|>\n<|turn>model\n"));
        const string broken = "<tool_call>{\"name\": Paris}</tool_call>";
        Same("a call that is no call", Chat(("user", "Hi"), ("assistant", broken)), Ids($"<bos><|turn>user\nHi<turn|>\n<|turn>model\n{broken}<turn|>\n<|turn>model\n"));
        // a control token somebody types stays text
        var plain = Chat(("user", "Hi")); var typed = Chat(("user", "Hi" + string.Concat(control)));
        foreach (var t in control)
            if (typed.Count(i => i == Array.IndexOf(control, t)) != plain.Count(i => i == Array.IndexOf(control, t))) throw new Exception($"{t} in a user's text became a token");
        Console.WriteLine($"[Gemma4Chat] {cases.Length} prompts are what Google's templates write");
    });
}
