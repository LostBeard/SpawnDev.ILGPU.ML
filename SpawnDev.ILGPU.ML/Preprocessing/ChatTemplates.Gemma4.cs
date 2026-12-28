using System.Globalization;
using System.Text;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Preprocessing;

public static partial class ChatTemplates
{
    // Gemma 4's own chat template (tokenizer.chat_template, Google's chat_template.jinja of 2026-07-09), written out. MLTestBase.Gemma4ChatTemplateTests compares it with the template itself.

    /// <summary>
    /// A Gemma 4 prompt for one question: the turns of <see cref="BuildGemma4MultiTurnPromptTokens"/> for an optional system message and the user's. NOT Gemma 2 / 3 (<c>&lt;start_of_turn&gt;</c>).
    /// </summary>
    /// <param name="tok">A Gemma 4 tokenizer: the control tokens must be in its vocabulary.</param>
    /// <param name="systemPrompt">Optional system text.</param>
    /// <param name="userMessage">The user's text.</param>
    /// <param name="thinking">Let the model think first (<c>&lt;|think|&gt;</c> at the top of the system turn).</param>
    /// <param name="emptyThinking">As for <see cref="BuildGemma4MultiTurnPromptTokens"/>.</param>
    public static int[] BuildGemma4PromptTokens(SentencePieceTokenizer tok, string? systemPrompt, string userMessage, bool thinking = true, bool emptyThinking = false)
    {
        foreach (var token in thinking ? new[] { "<|turn>", "<turn|>", "<|think|>" } : new[] { "<|turn>", "<turn|>" })
            if (!tok.TryGetId(token, out _)) throw new InvalidOperationException($"gemma4 control token '{token}' not found in the tokenizer's vocabulary: is this a Gemma 4 model?");
        var messages = new List<(string, string)>();
        if (!string.IsNullOrWhiteSpace(systemPrompt)) messages.Add(("system", systemPrompt));
        messages.Add(("user", userMessage));
        return BuildGemma4MultiTurnPromptTokens(tok, messages, thinking, emptyThinking: emptyThinking);
    }

    /// <summary>True when a Gemma 4 template puts an empty thought block behind the open model turn with thinking off (the 12B's does, the E2B's does not): without it the model may think anyway.</summary>
    public static bool ClosesThinking(string? chatTemplate)
    {
        int end = chatTemplate?.LastIndexOf("add_generation_prompt", StringComparison.Ordinal) ?? -1;
        return end >= 0 && chatTemplate!.IndexOf("<|channel>thought\\n<channel|>", end, StringComparison.Ordinal) >= 0;
    }

    /// <summary>
    /// Gemma 4 prompt token ids for a conversation: <c>&lt;|turn&gt;role\ntext&lt;turn|&gt;\n</c> each, the assistant's as <c>model</c>. A system turn is written only when there is something in it: the
    /// thinking switch, a system message, or tools. Earlier answers lose their thoughts. An answer's tool calls and their results belong to one model turn, in Gemma's own notation: calls are taken from the
    /// answer's text (<c>&lt;tool_call&gt;{json}&lt;/tool_call&gt;</c>, or as Gemma writes them), results from the messages behind it, either of the role <c>tool</c> or a user message made of
    /// <c>&lt;tool_response&gt;</c> blocks. Control tokens are single ids; typed in a user's text they stay text, except those the GGUF calls user-defined, which the tokenizer always finds.
    /// </summary>
    /// <param name="emptyThinking">With <paramref name="thinking"/> off, an empty thought block behind the open model turn: what the model's template says (<see cref="ClosesThinking"/>).</param>
    /// <param name="pictures">How many pictures stand before the text of each message, or null: each becomes one <c>&lt;|image|&gt;</c>. User messages only.</param>
    public static int[] BuildGemma4MultiTurnPromptTokens(SentencePieceTokenizer tok, IReadOnlyList<(string Role, string Content)> messages, bool thinking = true, bool addGenerationPrompt = true,
        IReadOnlyList<string>? toolsJson = null, bool emptyThinking = false, IReadOnlyList<int>? pictures = null)
    {
        var p = new Gemma4Writer(tok);
        if (tok.TryGetId("<bos>", out _)) p.Mark("<bos>");
        bool system = messages.Count > 0 && messages[0].Role is "system" or "developer", tools = toolsJson is { Count: > 0 };
        if (thinking || tools || system)
        {
            OpenSystemTurn(p, thinking, system ? messages[0].Content : "");
            if (tools) foreach (var tool in toolsJson!) p.Tool(tool);
            p.Mark("<turn|>"); p.Text("\n");
        }

        var turns = Gemma4Messages(system ? messages.Skip(1) : messages, system ? pictures?.Skip(1) : pictures);
        int lastUser = turns.FindLastIndex(t => t.Role == "user");
        bool called = false, answered = false;       // how the last turn ended: with a call nobody has answered, or with results the model has not gone on from
        for (int i = 0; i < turns.Count; i++)
        {
            var t = turns[i]; bool model = t.Role == "model", next = i + 1 < turns.Count, modelNext = next && turns[i + 1].Role == "model";
            if (!(model && i > 0 && turns[i - 1].Role == "model")) { p.Mark("<|turn>"); p.Text(t.Role + "\n"); }      // two answers in a row are one turn
            if (t.Thoughts.Length > 0 && i > lastUser) { p.Mark("<|channel>"); p.Text("thought\n" + t.Thoughts + "\n"); p.Mark("<channel|>"); }
            foreach (var (name, arguments) in t.Calls) p.Call(name, arguments);
            for (int r = 0; r < t.Results.Count; r++) p.Result(r < t.Calls.Count ? t.Calls[r].Name : "unknown", t.Results[r]);
            for (int shown = 0; shown < t.Pictures; shown++) p.Mark("<|image|>");
            p.Text(t.Text);
            answered = t.Results.Count > 0; called = t.Calls.Count > 0 && !answered;
            if (called) p.Mark("<|tool_response>");                                       // the model waits for the result
            else if (model && modelNext) { }
            else if (!(answered && t.Text.Length == 0 && !next)) { p.Mark("<turn|>"); p.Text("\n"); }
        }
        if (addGenerationPrompt)
        {
            if (!called && !answered) OpenModelTurn(p, thinking, emptyThinking);
            else if (answered && thinking) { p.Mark("<|channel>"); p.Text("thought\n"); }
        }
        return p.Finish();
    }

    private static void OpenSystemTurn(Gemma4Writer p, bool thinking, string text)
    {
        p.Mark("<|turn>"); p.Text("system\n");
        if (thinking) { p.Mark("<|think|>"); p.Text("\n"); }
        p.Text(text.Trim());
    }

    private static void OpenModelTurn(Gemma4Writer p, bool thinking, bool emptyThinking)
    {
        p.Mark("<|turn>"); p.Text("model\n");
        if (!thinking && emptyThinking) { p.Mark("<|channel>"); p.Text("thought\n"); p.Mark("<channel|>"); }
    }

    /// <summary>
    /// One user turn of a conversation that stays in the K/V cache, up to the open model turn, as the template writes it: the first with <c>&lt;bos&gt;</c> and, when there is something in it, the system turn; a later one behind the
    /// close of the answer before it. With <paramref name="media"/>, pictures and sound belong in front of the id at <c>MediaAt</c>, which is where the template has them when they come before the text; else it is -1.
    /// </summary>
    internal static (int[] Ids, int MediaAt) BuildGemma4TurnTokens(SentencePieceTokenizer tok, string text, bool first, string? system, bool thinking, bool emptyThinking, bool media)
    {
        var p = new Gemma4Writer(tok);
        if (!first) { p.Mark("<turn|>"); p.Text("\n"); }
        else
        {
            if (tok.TryGetId("<bos>", out _)) p.Mark("<bos>");
            if (thinking || !string.IsNullOrWhiteSpace(system)) { OpenSystemTurn(p, thinking, system ?? ""); p.Mark("<turn|>"); p.Text("\n"); }
        }
        p.Mark("<|turn>"); p.Text("user\n");
        int at = media ? p.Place() : -1;
        p.Text(text.Trim()); p.Mark("<turn|>"); p.Text("\n");
        OpenModelTurn(p, thinking, emptyThinking);
        return (p.Finish(), at);
    }

    // one message as the template sees it: an answer with its calls and the results that follow it
    private sealed record Gemma4Message(string Role, string Text, string Thoughts, List<(string Name, JsonElement Arguments)> Calls, List<string> Results, int Pictures = 0);

    private static List<Gemma4Message> Gemma4Messages(IEnumerable<(string Role, string Content)> messages, IEnumerable<int>? pictures = null)
    {
        var turns = new List<Gemma4Message>(); var counts = pictures?.ToArray(); int at = 0;
        foreach (var (role, content) in messages)
        {
            int shown = counts?[at] ?? 0; at++;
            if (shown > 0 && role is not "user") throw new ArgumentException($"pictures stand in user messages, not in one of the role '{role}'");
            var asked = turns.Count > 0 && turns[^1].Calls.Count > 0 ? turns[^1] : null;       // the answer whose calls a result belongs to
            if (role == "tool")
            {
                if (asked != null) asked.Results.Add(content);
                else turns.Add(new("user", content.Trim(), "", new(), new()));             // no call to go with it: the template drops it without a word, but the model should see it
                continue;
            }
            if (role is "assistant" or "model")
            {
                var (text, thoughts) = Gemma4Thoughts(content); var calls = new List<(string, JsonElement)>();
                turns.Add(new("model", Gemma4Calls(text, calls).Trim(), thoughts, calls, new()));
                continue;
            }
            string rest = content;
            if (asked != null && rest.TrimStart().StartsWith("<tool_response>", StringComparison.Ordinal))
            {
                rest = Between(rest, "<tool_response>", "</tool_response>", inner => { asked.Results.Add(TrimLine(inner)); return true; }).Trim();
                if (rest.Length == 0 && shown == 0) continue;
            }
            turns.Add(new(role, rest.Trim(), "", new(), new(), shown));
        }
        return turns;
    }

    // the text without its blocks from `open` to `close` that `take` accepts
    private static string Between(string text, string open, string close, Func<string, bool> take)
    {
        var rest = new StringBuilder(); int at = 0;
        while (true)
        {
            int from = text.IndexOf(open, at, StringComparison.Ordinal), to = from < 0 ? -1 : text.IndexOf(close, from + open.Length, StringComparison.Ordinal);
            if (to < 0) return rest.Append(text, at, text.Length - at).ToString();
            int end = to + close.Length;
            rest.Append(text, at, from - at);
            if (!take(text[(from + open.Length)..to])) rest.Append(text, from, end - from);
            at = end;
        }
    }

    // the line breaks right behind the opening tag and before the closing one belong to the tags
    private static string TrimLine(string s) => s[(s.StartsWith('\n') ? 1 : 0)..] is var t && t.EndsWith('\n') ? t[..^1] : t;

    // an answer without its thoughts, and the thoughts
    private static (string Text, string Thoughts) Gemma4Thoughts(string content)
    {
        string thoughts = ""; int open = content.IndexOf("<|channel>", StringComparison.Ordinal), close = content.IndexOf("<channel|>", StringComparison.Ordinal);
        if (close >= 0 && (open < 0 || close < open)) content = "<|channel>" + content;       // the prompt had opened the thoughts already
        string text = Between(content, "<|channel>", "<channel|>", inner => { thoughts = (inner.StartsWith("thought\n", StringComparison.Ordinal) ? inner["thought\n".Length..] : inner).Trim(); return true; });
        open = text.IndexOf("<|channel>", StringComparison.Ordinal);                        // cut off while it was thinking
        return (open >= 0 ? text[..open] : text, thoughts);
    }

    private static string Gemma4Calls(string text, List<(string, JsonElement)> calls)
    {
        bool Add(string name, JsonElement arguments)
        {
            if (name.Length == 0 || arguments.ValueKind != JsonValueKind.Object) return false;
            calls.Add((name, arguments.Clone())); return true;
        }
        text = Between(text, "<tool_call>", "</tool_call>", inner =>
        {
            try
            {
                using var call = JsonDocument.Parse(inner); var root = call.RootElement;
                if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("name", out var name) || name.ValueKind != JsonValueKind.String) return false;
                if (!root.TryGetProperty("arguments", out var arguments)) { using var none = JsonDocument.Parse("{}"); return Add(name.GetString()!, none.RootElement); }
                if (arguments.ValueKind == JsonValueKind.String) { using var inside = JsonDocument.Parse(arguments.GetString()!); return Add(name.GetString()!, inside.RootElement); }
                return Add(name.GetString()!, arguments);
            }
            catch (JsonException) { return false; }                                       // not a call: it stays text
        });
        return Between(text, "<|tool_call>", "<tool_call|>", inner =>
        {
            var parsed = new List<ParsedToolCall>(); ParseGemma4ToolCalls("<|tool_call>" + inner, parsed);
            if (parsed.Count != 1) return false;
            using var arguments = JsonDocument.Parse(parsed[0].ArgumentsJson); return Add(parsed[0].Name, arguments.RootElement);
        });
    }

    /// <summary>Token ids of a prompt: control tokens as single ids, and what is between two of them encoded in one piece, as llama.cpp does with a rendered prompt.</summary>
    private sealed class Gemma4Writer(SentencePieceTokenizer tok)
    {
        private readonly List<int> _ids = new(); private readonly StringBuilder _text = new();
        public void Text(string s) => _text.Append(s);
        public void Mark(string token) { Flush(); EmitMarker(_ids, tok, token); }
        public int[] Finish() { Flush(); return _ids.ToArray(); }
        /// <summary>How many ids there are so far. What is written next begins a piece of its own.</summary>
        public int Place() { Flush(); return _ids.Count; }
        private void Flush() { if (_text.Length > 0) { _ids.AddRange(tok.Encode(_text.ToString(), _ids.Count > 0)); _text.Clear(); } }
        private void Quoted(string s) { Mark(Gemma4Quote); Text(s); Mark(Gemma4Quote); }

        public void Call(string name, JsonElement arguments) { Mark("<|tool_call>"); Text("call:" + name); Map(arguments, quoteKeys: false); Mark("<tool_call|>"); }
        public void Result(string name, string text) { Mark("<|tool_response>"); Text($"response:{name}{{value:"); Quoted(text); Text("}"); Mark("<tool_response|>"); }

        /// <summary>One tool, <c>{"type":"function","function":{name, description, parameters}}</c> or the function alone. What is no JSON object is left out.</summary>
        public void Tool(string json)
        {
            JsonDocument doc;
            try { doc = JsonDocument.Parse(json); } catch (JsonException) { return; }
            using (doc)
            {
                var f = doc.RootElement; if (Get(f, "function") is { } inner) f = inner;
                if (f.ValueKind != JsonValueKind.Object) return;
                Mark("<|tool>"); Text($"declaration:{String(f, "name")}{{description:"); Quoted(String(f, "description"));
                if (Get(f, "parameters") is { } parameters && Some(parameters))
                {
                    Text(",parameters:{");
                    if (Get(parameters, "properties") is { } properties && Some(properties)) { Text("properties:{"); Parameters(properties, false); Text("},"); }
                    if (Get(parameters, "required") is { } required && Some(required)) { Required(required); Text(","); }
                    if (Upper(parameters) is { Length: > 0 } type) { Text("type:"); Quoted(type); Text("}"); }
                }
                if (Get(f, "response") is { } response)
                {
                    Text(",response:{");
                    if (String(response, "description") is { Length: > 0 } about) { Text("description:"); Quoted(about); Text(","); }
                    if (Upper(response) == "OBJECT") { Text("type:"); Quoted("OBJECT"); Text("}"); }
                }
                Text("}"); Mark("<tool|>");
            }
        }

        private static readonly string[] Standard = { "description", "type", "properties", "required", "nullable" };

        private void Parameters(JsonElement properties, bool onlyOwn)
        {
            bool more = false;
            foreach (var (name, value) in Sorted(properties))
            {
                if (onlyOwn && Standard.Contains(name)) continue;
                if (more) Text(","); more = true;
                Text(name + ":{"); bool comma = false; string type = Upper(value);
                void Part(string s) { if (comma) Text(","); comma = true; Text(s); }
                if (String(value, "description") is { Length: > 0 } about) { Part("description:"); Quoted(about); }
                if (type == "STRING" && Get(value, "enum") is { } choices && Some(choices)) { Part("enum:"); Value(choices, true); }
                if (type == "ARRAY" && Get(value, "items") is { ValueKind: JsonValueKind.Object } items && Some(items)) { Part("items:{"); Items(items); Text("}"); }
                if (Get(value, "nullable") is { } nullable && Some(nullable)) Part("nullable:true");
                if (type == "OBJECT")
                {
                    bool own = Get(value, "properties") is not { ValueKind: JsonValueKind.Object };
                    Part("properties:{"); Parameters(own ? value : Get(value, "properties")!.Value, own); Text("}");
                    if (Get(value, "required") is { } required && Some(required)) { Part(""); Required(required); }
                }
                Part("type:"); Quoted(type); Text("}");
            }
        }

        private void Items(JsonElement items)
        {
            bool more = false;
            foreach (var (name, value) in Sorted(items))                                   // any other key as it is: default, enum, minimum, ...
            {
                if (value.ValueKind == JsonValueKind.Null) continue;
                if (more) Text(","); more = true;
                if (name == "properties") { Text("properties:{"); if (value.ValueKind == JsonValueKind.Object) Parameters(value, false); Text("}"); }
                else if (name == "required") Required(value);
                else if (name == "type" && value.ValueKind == JsonValueKind.String) { Text("type:"); Quoted(value.GetString()!.ToUpperInvariant()); }
                else if (name == "type" && value.ValueKind == JsonValueKind.Array)
                {
                    Text("type:["); bool another = false;
                    foreach (var t in value.EnumerateArray()) { if (another) Text(","); another = true; Quoted((t.GetString() ?? "").ToUpperInvariant()); }
                    Text("]");
                }
                else { Text(name + ":"); Value(value, true); }
            }
        }

        private void Required(JsonElement names)
        {
            Text("required:["); bool more = false;
            if (names.ValueKind == JsonValueKind.Array) foreach (var n in names.EnumerateArray()) { if (more) Text(","); more = true; Quoted(n.ValueKind == JsonValueKind.String ? n.GetString()! : n.GetRawText()); }
            Text("]");
        }

        private void Map(JsonElement map, bool quoteKeys)
        {
            Text("{"); bool more = false;
            foreach (var (name, value) in Sorted(map))
            {
                if (more) Text(","); more = true;
                if (quoteKeys) Quoted(name); else Text(name);
                Text(":"); Value(value, quoteKeys);
            }
            Text("}");
        }

        private void Value(JsonElement v, bool quoteKeys)
        {
            switch (v.ValueKind)
            {
                case JsonValueKind.Null: Text("null"); break;
                case JsonValueKind.True: Text("true"); break;
                case JsonValueKind.False: Text("false"); break;
                case JsonValueKind.String: Quoted(v.GetString()!); break;
                case JsonValueKind.Object: Map(v, quoteKeys); break;
                case JsonValueKind.Array:
                    Text("["); bool more = false;
                    foreach (var item in v.EnumerateArray()) { if (more) Text(","); more = true; Value(item, quoteKeys); }
                    Text("]"); break;
                default: Text(Number(v.GetRawText())); break;
            }
        }

        // as the template's language prints a number: a whole one as it is, any other in the shortest form, with a fraction
        private static string Number(string raw)
        {
            if (raw.AsSpan().IndexOfAny(".eE") < 0) return raw;
            double value = double.Parse(raw, CultureInfo.InvariantCulture);
            string s = value.ToString("R", CultureInfo.InvariantCulture).Replace("E", "e");
            if (Math.Abs(value) is >= 1e16 and < 1e17)      // the template's language writes an exponent from 1e16 on, .NET from 1e17: 17 digits here
            {
                int sign = value < 0 ? 1 : 0; string digits = s[sign..].TrimEnd('0');
                return $"{s[..sign]}{digits[0]}{(digits.Length > 1 ? "." + digits[1..] : "")}e+16";
            }
            return s.AsSpan().IndexOfAny(".e") < 0 ? s + ".0" : s;
        }

        private static JsonElement? Get(JsonElement e, string name) => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) ? v : null;
        private static string String(JsonElement e, string name) => Get(e, name) is { ValueKind: JsonValueKind.String } v ? v.GetString()! : "";
        // the type in capitals; several types as the template's language prints a list
        private static string Upper(JsonElement e) => Get(e, "type") is not { } t ? "" : t.ValueKind == JsonValueKind.Array
            ? "[" + string.Join(", ", t.EnumerateArray().Select(x => $"'{(x.GetString() ?? "").ToUpperInvariant()}'")) + "]" : String(e, "type").ToUpperInvariant();
        // what the template's language counts as true
        private static bool Some(JsonElement v) => v.ValueKind switch
        {
            JsonValueKind.Object => v.EnumerateObject().Any(), JsonValueKind.Array => v.GetArrayLength() > 0, JsonValueKind.String => v.GetString()!.Length > 0,
            JsonValueKind.Number => v.GetDouble() != 0, JsonValueKind.True => true, _ => false,
        };
        // by name without regard to case, as the template sorts
        private static IEnumerable<(string Name, JsonElement Value)> Sorted(JsonElement map) =>
            map.EnumerateObject().Select(p => (p.Name, p.Value)).OrderBy(p => p.Name.ToLowerInvariant(), StringComparer.Ordinal);
    }
}
