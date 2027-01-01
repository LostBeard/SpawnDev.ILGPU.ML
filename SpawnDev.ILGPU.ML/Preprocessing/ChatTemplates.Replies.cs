using System.Globalization;
using System.Text;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Preprocessing;

public static partial class ChatTemplates
{
    /// <summary>
    /// An answer in its parts: reasoning, text and tool calls, in whatever form the model writes them (<see cref="ChatReplyReader"/> has the list). For an answer that is still being written, use <see cref="ReaderFor"/>.
    /// </summary>
    /// <param name="text">The answer as the tokenizer decodes it.</param>
    /// <param name="toolsJson">The tools the model was offered, as they went into the prompt; null when there were none.</param>
    /// <param name="promptEnd">What of the prompt the answer goes on with (<see cref="EndOfPrompt"/>). Many templates open the reasoning themselves; without this, reasoning that never ends is taken for the answer.</param>
    public static ChatReply ReadReply(string text, IReadOnlyList<string>? toolsJson = null, string promptEnd = "")
    {
        var reader = new ChatReplyReader(toolsJson, promptEnd); reader.Push(text); return reader.Finish().Reply;
    }

    /// <summary>
    /// A reader for the answer to one prompt of this model. It knows where the prompt left off, and takes only those marks for marks that this model has: another model's <c>&lt;|start|&gt;</c> in an answer is text.
    /// </summary>
    public static ChatReplyReader ReaderFor(GGUF.GGUFModel model, SentencePieceTokenizer tok, IReadOnlyList<int> promptIds, IReadOnlyList<string>? toolsJson = null)
    {
        string template = model.GetMetadataString("tokenizer.chat_template") ?? "";
        return new ChatReplyReader(toolsJson, EndOfPrompt(tok, promptIds), toolsJson != null, mark => tok.TryGetId(mark, out _) || template.Contains(mark, StringComparison.Ordinal));
    }

    /// <summary>The text of a prompt behind its last control token that is no mark of a reply: what the answer goes on with, for example <c>assistant\n&lt;think&gt;\n</c>.</summary>
    public static string EndOfPrompt(SentencePieceTokenizer tok, IReadOnlyList<int> promptIds)
    {
        int at = promptIds.Count, least = Math.Max(0, promptIds.Count - 64); while (at > least && !tok.HidesInReplies(promptIds[at - 1])) at--;
        return tok.Decode(promptIds.Skip(at).ToArray(), continuation: true);
    }

    /// <summary>The tool calls of a reply, in every form <see cref="ChatReplyReader"/> knows, and also one that stands there as bare JSON or in Python. Calls that cannot be read are left out; a reply without calls gives an empty list.
    /// <see cref="ReadReply"/> gives the text beside the calls as well, and says when a call could not be read.</summary>
    public static List<ParsedToolCall> ParseToolCalls(string text) => ParseToolCalls(text, null);

    /// <summary><see cref="ParseToolCalls(string)"/> with the tools that were offered: some forms write every value as plain text (Qwen3.5, GLM), so the parameter's declared type says whether <c>12</c> is a number or a string.</summary>
    public static List<ParsedToolCall> ParseToolCalls(string text, IReadOnlyList<string>? toolsJson)
    {
        var reader = new ChatReplyReader(toolsJson, "", bare: true, null); reader.Push(text); return new(reader.Finish().Reply.Calls);
    }

    /// <summary>True when the whole text is Llama-style pythonic tool calls (and nothing else) - then a reply has
    /// no natural-language part to show or speak once the calls are taken out.</summary>
    public static bool IsOnlyPythonicCalls(string text) => PythonCalls.Read(StripCodeFences(text), new());

    // ---- tools and values ----

    // {"type":"function","function":{...}} (OpenAI), or the inner object alone
    private static JsonElement FunctionOf(JsonElement tool) => tool.ValueKind == JsonValueKind.Object && tool.TryGetProperty("function", out var inner) && inner.ValueKind == JsonValueKind.Object ? inner : tool;
    private static string? TextOf(JsonElement e, string name) => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    /// <summary>The name of a tool out of its declaration; null when it has none.</summary>
    internal static string? NameOfTool(string toolJson) { try { using var d = JsonDocument.Parse(toolJson); return TextOf(FunctionOf(d.RootElement), "name"); } catch (JsonException) { return null; } }

    // the types a parameter may have, by its declaration; empty when nothing is known of it
    private static HashSet<string> TypesOf(IReadOnlyList<string>? toolsJson, string function, string parameter)
    {
        var types = new HashSet<string>(StringComparer.Ordinal); if (toolsJson == null) return types;
        foreach (var t in toolsJson)
            try
            {
                using var d = JsonDocument.Parse(t); var f = FunctionOf(d.RootElement); if (TextOf(f, "name") != function) continue;
                if ((f.TryGetProperty("parameters", out var ps) || f.TryGetProperty("input_schema", out ps)) && ps.ValueKind == JsonValueKind.Object && ps.TryGetProperty("properties", out var all) && all.ValueKind == JsonValueKind.Object && all.TryGetProperty(parameter, out var p)) Add(p, 0);
                break;
            }
            catch (JsonException) { }
        return types;

        void Add(JsonElement p, int depth) => AddTypes(p, types, depth);
    }

    private static void AddTypes(JsonElement p, HashSet<string> types, int depth)
    {
        if (p.ValueKind != JsonValueKind.Object || depth > 8) return;
        if (p.TryGetProperty("type", out var type)) { if (type.ValueKind == JsonValueKind.String) types.Add(type.GetString()!); else if (type.ValueKind == JsonValueKind.Array) foreach (var one in type.EnumerateArray()) if (one.ValueKind == JsonValueKind.String) types.Add(one.GetString()!); }
        else if (p.TryGetProperty("enum", out var values) && values.ValueKind == JsonValueKind.Array) { foreach (var one in values.EnumerateArray()) if (one.ValueKind is JsonValueKind.String or JsonValueKind.Null) types.Add(one.ValueKind == JsonValueKind.String ? "string" : "null"); }
        foreach (string any in new[] { "anyOf", "oneOf", "allOf" }) if (p.TryGetProperty(any, out var list) && list.ValueKind == JsonValueKind.Array) foreach (var one in list.EnumerateArray()) AddTypes(one, types, depth + 1);
    }

    /// <summary>
    /// An argument that a model wrote as plain text, as JSON. A parameter declared as a string stays text, whatever it looks like. Any other takes its JSON value when it is one; <c>True</c>, <c>False</c> and <c>None</c>, which templates in Python
    /// write for earlier calls and models therefore repeat, are the values they mean; the rest is text.
    /// </summary>
    /// <param name="text">The model itself said that it is text.</param>
    internal static string ValueOf(IReadOnlyList<string>? toolsJson, string function, string parameter, string value, bool text = false)
    {
        var types = TypesOf(toolsJson, function, parameter); string bare = value.Trim(); var o = new StringBuilder();
        if (types.Contains("null") && bare is "null" or "None" && types.Count > 0) return "null";
        if (!text && !types.Contains("string"))
        {
            try { using var d = JsonDocument.Parse(value); return d.RootElement.GetRawText(); } catch (JsonException) { }
            if (bare is "True" or "False" or "None") return bare == "True" ? "true" : bare == "False" ? "false" : "null";
        }
        AppendPythonString(o, value); return o.ToString();
    }

    /// <summary>
    /// A call whose arguments have the types that the tool declares: Llama 3.2 writes <c>"days": "2"</c> for a whole number and a list as the text of one, in most of its calls. A text becomes the value it spells when the parameter
    /// takes no text and does take that value, at any depth. Everything else stays as the model wrote it: a wrong value is for the tool to refuse.
    /// </summary>
    internal static ParsedToolCall WithDeclaredTypes(IReadOnlyList<string>? toolsJson, ParsedToolCall call)
    {
        if (toolsJson == null) return call;
        foreach (var t in toolsJson)
            try
            {
                using var d = JsonDocument.Parse(t); var f = FunctionOf(d.RootElement); if (TextOf(f, "name") != call.Name) continue; if (!f.TryGetProperty("parameters", out var schema) && !f.TryGetProperty("input_schema", out schema)) return call;
                using var args = JsonDocument.Parse(call.ArgumentsJson); using var o = new MemoryStream(); bool changed = false;
                using (var w = new Utf8JsonWriter(o, new JsonWriterOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping })) Write(w, schema, args.RootElement, ref changed);
                return changed ? call with { ArgumentsJson = Encoding.UTF8.GetString(o.ToArray()) } : call;
            }
            catch (JsonException) { }
        return call;

        static void Write(Utf8JsonWriter w, JsonElement schema, JsonElement value, ref bool changed)
        {
            bool known = schema.ValueKind == JsonValueKind.Object;
            if (known && value.ValueKind == JsonValueKind.String)
            {
                var types = new HashSet<string>(StringComparer.Ordinal); AddTypes(schema, types, 0);
                if (types.Count > 0 && !types.Contains("string"))
                {
                    string text = value.GetString()!; if (text.Trim() is "True" or "False") text = text.ToLowerInvariant(); JsonDocument? spelled = null; try { spelled = JsonDocument.Parse(text); } catch (JsonException) { }
                    using (spelled) if (spelled != null && Takes(types, spelled.RootElement)) { changed = true; Write(w, schema, spelled.RootElement, ref changed); return; }
                }
            }
            else if (known && value.ValueKind == JsonValueKind.Object && schema.TryGetProperty("properties", out var all) && all.ValueKind == JsonValueKind.Object)
            {
                w.WriteStartObject(); foreach (var p in value.EnumerateObject()) { w.WritePropertyName(p.Name); if (all.TryGetProperty(p.Name, out var own)) Write(w, own, p.Value, ref changed); else p.Value.WriteTo(w); }
                w.WriteEndObject(); return;
            }
            else if (known && value.ValueKind == JsonValueKind.Array && schema.TryGetProperty("items", out var items))
            {
                w.WriteStartArray(); foreach (var one in value.EnumerateArray()) Write(w, items, one, ref changed); w.WriteEndArray(); return;
            }
            value.WriteTo(w);
        }

        static bool Takes(HashSet<string> types, JsonElement value) => value.ValueKind switch
        {
            JsonValueKind.Number => types.Contains("number") || types.Contains("integer") && value.TryGetDouble(out double n) && n == Math.Floor(n), JsonValueKind.True or JsonValueKind.False => types.Contains("boolean"),
            JsonValueKind.Array => types.Contains("array"), JsonValueKind.Object => types.Contains("object"), JsonValueKind.Null => types.Contains("null"), _ => false,
        };
    }

    // ---- one call ----

    /// <summary>
    /// Calls in doubled braces, <c>{{"name": ..., "arguments": {...}}}</c>, with single ones, and without the closing braces that are too many behind them. Qwen2.5's template shows the form to the model that way (a slip of its authors), and the
    /// 1.5B writes nearly every call like it, with any number of braces at the end. The text itself when there are none: an object cannot begin with an object, so nothing that is JSON is changed.
    /// </summary>
    internal static string SingleBraces(string text)
    {
        StringBuilder? o = null; int done = 0, at = 0;
        while ((at = text.IndexOf('{', at)) >= 0)
        {
            int second = Skip(at + 1); if (second >= text.Length || text[second] != '{' || string.CompareOrdinal(text, Skip(second + 1), "\"name\"", 0, 6) != 0) { at++; continue; }
            (o ??= new()).Append(text, done, at - done); int length = 0; foreach (var first in JsonObjects(text[second..])) { length = first.Length; break; }
            if (length == 0) { o.Append(text, second, text.Length - second); return o.ToString(); }                            // braces are missing, not left over
            o.Append(text, second, length); at = second + length; while (Skip(at) is var next && next < text.Length && text[next] == '}') at = next + 1; done = at;
        }
        return o == null ? text : o.Append(text, done, text.Length - done).ToString();
        int Skip(int i) { while (i < text.Length && char.IsWhiteSpace(text[i])) i++; return i; }
    }

    /// <summary>
    /// JSON whose strings have what small models leave in them: a line end or tab as such (Qwen3 with source code), and <c>\&lt;</c>, <c>\&gt;</c> or <c>\'</c>, which JSON does not know and which can only mean the character (Ministral 3 with
    /// <c>\&lt;/p&gt;</c>). Any other unknown escape stays, and the text is none then: whether <c>\w</c> is a folder or part of a pattern nobody can say, and beside it a <c>\n</c> would be a line end that was meant as a folder, too.
    /// </summary>
    internal static string MendStrings(string json)
    {
        StringBuilder? o = null; bool inside = false;
        for (int i = 0; i < json.Length; i++)
        {
            char c = json[i];
            if (c == '"') inside = !inside;
            else if (inside && c < ' ') { (o ??= new(json, 0, i, json.Length + 16)).Append(c switch { '\n' => "\\n", '\r' => "\\r", '\t' => "\\t", _ => $"\\u{(int)c:x4}" }); continue; }
            else if (inside && c == '\\' && i + 1 < json.Length)
            {
                char next = json[++i]; if (next is '<' or '>' or '\'') (o ??= new(json, 0, i - 1, json.Length + 16)).Append(next); else if (next < ' ') { (o ??= new(json, 0, i - 1, json.Length + 16)).Append("\\\\"); i--; } else o?.Append(c).Append(next);
                continue;
            }
            o?.Append(c);
        }
        return o?.ToString() ?? json;
    }

    /// <summary>
    /// JSON whose brackets close in the wrong order, or not at all: where one does not fit, the one that is due is written, and a comma before it goes. Qwen3 0.6B ends a call whose last argument is a list with <c>"]}]}</c>, every time
    /// (Worf, 2027-01-01). Null when a string stays open, and when something follows behind the end: then more is wrong than brackets. Whether the result says what the model meant is for the caller to judge.
    /// </summary>
    internal static string? MendBrackets(string json)
    {
        json = MendStrings(json.Trim()); var due = new Stack<char>(); var o = new StringBuilder(json.Length + 4); bool inside = false; int at = 0;
        for (; at < json.Length && (due.Count > 0 || at == 0); at++)
        {
            char c = json[at];
            if (inside) { if (c == '\\' && at + 1 < json.Length) { o.Append(c); c = json[++at]; } else if (c == '"') inside = false; }
            else if (c is '}' or ']') { if (due.Count == 0) return null; Close(); continue; }
            else if (c == '"') inside = true; else if (c is '{' or '[') due.Push(c == '{' ? '}' : ']');
            o.Append(c);
        }
        if (inside || json.AsSpan(at).ContainsAnyExcept("}] \n\r\t")) return null;       // behind the end only brackets may be left over
        while (due.Count > 0) Close();
        return o.ToString();
        void Close() { int end = o.Length; while (end > 0 && char.IsWhiteSpace(o[end - 1])) end--; if (end > 0 && o[end - 1] == ',') o.Length = end - 1; o.Append(due.Pop()); }
    }

    /// <summary>The text of a whole JSON object, with its strings mended where they need it; null when it is none. Nothing is closed that is open.</summary>
    internal static string? ObjectOf(string text)
    {
        foreach (string one in new[] { text, MendStrings(text) })
            try { using var d = JsonDocument.Parse(one, new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip }); return d.RootElement.ValueKind == JsonValueKind.Object ? Strict(d.RootElement) : null; } catch (JsonException) { }
        return null;
    }

    /// <summary>
    /// A call written as a JSON object: <c>name</c> with <c>arguments</c>, <c>parameters</c> or <c>args</c>, also inside a <c>function</c>, the arguments an object or, as some models write them, the text of one. False when it is not that.
    /// </summary>
    internal static bool TryAddToolCall(string json, List<ParsedToolCall> calls)
    {
        using var d = ParseLenient(json); if (d == null) return false; var call = FunctionOf(d.RootElement); if (call.ValueKind != JsonValueKind.Object) return false;
        string? name = TextOf(call, "name") ?? TextOf(call, "function"); if (string.IsNullOrEmpty(name)) return false;
        if (!HasArguments(call, out var args)) { calls.Add(new(name, "{}")); return true; }
        if (args.ValueKind == JsonValueKind.String)
        {
            string inside = args.GetString()!; if (string.IsNullOrWhiteSpace(inside)) { calls.Add(new(name, "{}")); return true; }
            using var own = ParseLenient(inside); if (own == null || own.RootElement.ValueKind != JsonValueKind.Object) return false; calls.Add(new(name, Strict(own.RootElement))); return true;
        }
        if (args.ValueKind == JsonValueKind.Null || args.ValueKind == JsonValueKind.Array && args.GetArrayLength() == 0) { calls.Add(new(name, "{}")); return true; }
        if (args.ValueKind != JsonValueKind.Object) return false; calls.Add(new(name, Strict(args))); return true;
    }

    private static bool HasArguments(JsonElement call, out JsonElement args) => call.TryGetProperty("arguments", out args) || call.TryGetProperty("parameters", out args) || call.TryGetProperty("args", out args);

    /// <summary>
    /// The call at the end of a text that lacks its last braces, where nothing says that the model had finished it: small models forget them, and a reply that reached its limit of tokens looks alike. So it counts only when its arguments are whole:
    /// then nothing that runs is missing. Where it begins and how long it is, or (-1, 0).
    /// </summary>
    internal static (int At, int Length) TryAddOpenCall(string text, List<ParsedToolCall> calls)
    {
        int start = OpenObject(text); if (start < 0) return (-1, 0); string open = text[start..].TrimEnd(); if (open.EndsWith("```", StringComparison.Ordinal)) open = open[..^3].TrimEnd();
        int written = open.Length; open = MendStrings(open); string whole = CloseOpenJson(open); using var d = ParseLenient(whole); if (d == null) return (-1, 0); var call = FunctionOf(d.RootElement); if (call.ValueKind != JsonValueKind.Object || !HasArguments(call, out var args)) return (-1, 0);
        string raw = args.GetRawText(); return whole.LastIndexOf(raw, StringComparison.Ordinal) + raw.Length <= open.Length && TryAddToolCall(whole, calls) ? (start, written) : (-1, 0);
    }

    // where the object begins that the text leaves open, outside of any string; or -1
    private static int OpenObject(string text)
    {
        int depth = 0, start = 0; bool inside = false, escaped = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i]; if (inside) { if (escaped) escaped = false; else if (c == '\\') escaped = true; else if (c == '"') inside = false; }
            else if (c == '"') inside = depth > 0; else if (c == '{') { if (depth++ == 0) start = i; } else if (c == '}' && depth > 0) depth--;
        }
        return depth > 0 && !inside ? start : -1;
    }

    // as the model wrote it, unless it has something that only a lenient reader takes (a comma before a brace)
    private static string Strict(JsonElement e)
    {
        string raw = e.GetRawText(); try { using var d = JsonDocument.Parse(raw); return raw; } catch (JsonException) { }
        using var o = new MemoryStream(); using (var w = new Utf8JsonWriter(o, new JsonWriterOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping })) e.WriteTo(w); return Encoding.UTF8.GetString(o.ToArray());
    }

    // <function=name>\n<parameter=key>\nvalue\n</parameter>\n...</function> (Qwen3.5, Qwen4, Seed). One newline on each side of a value belongs to the format. False when it is cut short: not a call to run
    internal static bool TryAddXmlToolCall(string block, IReadOnlyList<string>? toolsJson, List<ParsedToolCall> calls)
    {
        int nameEnd = block.IndexOf('>'); if (nameEnd < 0) return false; string name = block["<function=".Length..nameEnd].Trim(); if (name.Length == 0) return false;
        const string open = "<parameter=", close = "</parameter>"; var args = new StringBuilder("{");
        for (int i = nameEnd + 1; block.IndexOf(open, i, StringComparison.Ordinal) is >= 0 and int s;)
        {
            int k = block.IndexOf('>', s), e = k < 0 ? -1 : block.IndexOf(close, k, StringComparison.Ordinal); if (e < 0) return false;
            string key = block[(s + open.Length)..k].Trim(), value = block[(k + 1)..e]; if (value.StartsWith('\n')) value = value[1..]; if (value.EndsWith('\n')) value = value[..^1];
            if (args.Length > 1) args.Append(", "); AppendPythonString(args, key); args.Append(": ").Append(ValueOf(toolsJson, name, key, value)); i = e + close.Length;
        }
        calls.Add(new(name, args.Append('}').ToString())); return true;
    }

    /// <summary>The balanced <c>{...}</c> of a text that are in no other: where each begins and how long it is. Braces in the strings of an object do not count; a quote outside of all of them is only a quote.</summary>
    internal static IEnumerable<(int At, int Length)> JsonObjects(string text)
    {
        int depth = 0, start = 0; bool inside = false, escaped = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (inside) { if (escaped) escaped = false; else if (c == '\\') escaped = true; else if (c == '"') inside = false; }
            else if (c == '"') inside = depth > 0;
            else if (c == '{') { if (depth++ == 0) start = i; }
            else if (c == '}' && depth > 0 && --depth == 0) yield return (start, i - start + 1);
        }
    }

    /// <summary>
    /// Calls in Python: optional <c>[ ]</c> around <c>name(key=value, ...)</c>, one after the other. LFM2.5 writes them between marks, Llama 3 as the whole reply. Values are Python's literals (strings with their escapes, numbers, True, False,
    /// None, lists, tuples, dictionaries), and JSON's true, false and null.
    /// </summary>
    private sealed class PythonCalls
    {
        private readonly string _s; private int _i;
        private PythonCalls(string text) => _s = text;
        private bool More => _i < _s.Length;
        private void Blank() { while (More && char.IsWhiteSpace(_s[_i])) _i++; }
        private bool Is(char c) { if (!More || _s[_i] != c) return false; _i++; return true; }

        /// <summary>Adds the calls when the text is nothing but calls; else false, and nothing is added.</summary>
        public static bool Read(string text, List<ParsedToolCall> calls)
        {
            text = text.Trim(); if (text.StartsWith("<|python_tag|>", StringComparison.Ordinal)) text = text["<|python_tag|>".Length..].Trim(); if (text.StartsWith('[') && text.EndsWith(']')) text = text[1..^1].Trim();
            var p = new PythonCalls(text); var found = new List<ParsedToolCall>(); while (p.More) { if (!p.Call(found)) return false; while (p.More && (char.IsWhiteSpace(text[p._i]) || text[p._i] is ',' or ';')) p._i++; }
            calls.AddRange(found); return found.Count > 0;
        }

        private bool Call(List<ParsedToolCall> calls)
        {
            int n = _i; while (More && (char.IsLetterOrDigit(_s[_i]) || _s[_i] is '_' or '.' or '-')) _i++; if (_i == n || !char.IsLetter(_s[n]) && _s[n] != '_') return false; string name = _s[n.._i]; if (!Is('(')) return false;
            var o = new StringBuilder("{"); var keys = new HashSet<string>(StringComparer.Ordinal);
            while (true)
            {
                Blank(); if (Is(')')) break; int k = _i; while (More && (char.IsLetterOrDigit(_s[_i]) || _s[_i] == '_')) _i++; if (_i == k) return false; string key = _s[k.._i]; if (!keys.Add(key)) return false;
                Blank(); if (!Is('=')) return false; if (o.Length > 1) o.Append(','); AppendPythonString(o, key); o.Append(':'); if (!Value(o, 0)) return false; Blank(); if (Is(',')) continue; if (Is(')')) break; return false;
            }
            calls.Add(new(name, o.Append('}').ToString())); return true;
        }

        private bool Value(StringBuilder o, int depth)
        {
            Blank(); if (!More || depth > MostGemmaDepth) return false; char c = _s[_i];
            if (c is '\'' or '"') { if (Text() is not { } text) return false; AppendPythonString(o, text); return true; }
            if (c is '[' or '(')
            {
                char end = c == '[' ? ']' : ')'; _i++; o.Append('['); for (bool first = true; ; first = false) { Blank(); if (Is(end)) break; if (!first) o.Append(','); if (!Value(o, depth + 1)) return false; Blank(); if (Is(',')) continue; if (Is(end)) break; return false; }
                o.Append(']'); return true;
            }
            if (c == '{')
            {
                _i++; o.Append('{'); var keys = new HashSet<string>(StringComparer.Ordinal);
                for (bool first = true; ; first = false)
                {
                    Blank(); if (Is('}')) break; if (!More || _s[_i] is not ('\'' or '"') || Text() is not { } key || !keys.Add(key)) return false; if (!first) o.Append(','); AppendPythonString(o, key); Blank(); if (!Is(':')) return false; o.Append(':');
                    if (!Value(o, depth + 1)) return false; Blank(); if (Is(',')) continue; if (Is('}')) break; return false;
                }
                o.Append('}'); return true;
            }
            int v = _i; while (More && !char.IsWhiteSpace(_s[_i]) && _s[_i] is not (',' or ')' or ']' or '}' or ':')) _i++; string word = _s[v.._i];
            switch (word) { case "True" or "true": o.Append("true"); return true; case "False" or "false": o.Append("false"); return true; case "None" or "null": o.Append("null"); return true; }
            if (long.TryParse(word, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long whole)) { o.Append(whole.ToString(CultureInfo.InvariantCulture)); return true; }
            if (word.Length == 0 || word.Any(d => !(char.IsAsciiDigit(d) || d is '.' or '-' or '+' or 'e' or 'E')) || !double.TryParse(word, NumberStyles.Float, CultureInfo.InvariantCulture, out double number) || !double.IsFinite(number)) return false;
            o.Append(number.ToString("R", CultureInfo.InvariantCulture)); return true;
        }

        // a string in one or three quotes; null when it does not end
        private string? Text()
        {
            char q = _s[_i]; string end = string.CompareOrdinal(_s, _i, new string(q, 3), 0, 3) == 0 ? new string(q, 3) : q.ToString(); _i += end.Length; var o = new StringBuilder();
            while (More)
            {
                if (string.CompareOrdinal(_s, _i, end, 0, end.Length) == 0) { _i += end.Length; return o.ToString(); }
                char c = _s[_i++]; if (c != '\\' || !More) { o.Append(c); continue; } c = _s[_i++];
                int digits = c switch { 'x' => 2, 'u' => 4, 'U' => 8, _ => 0 };
                if (digits > 0)
                {
                    if (_i + digits > _s.Length || !uint.TryParse(_s.AsSpan(_i, digits), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out uint code) || code > 0x10FFFF) return null;
                    _i += digits; if (code > 0xFFFF) o.Append(char.ConvertFromUtf32((int)code)); else o.Append((char)code); continue;
                }
                switch (c)
                {
                    case 'n': o.Append('\n'); break; case 't': o.Append('\t'); break; case 'r': o.Append('\r'); break; case 'b': o.Append('\b'); break; case 'f': o.Append('\f'); break; case 'v': o.Append('\v'); break; case 'a': o.Append('\a'); break; case '0': o.Append('\0'); break;
                    case '\n': break; case '\\' or '\'' or '"' or '/': o.Append(c); break; default: o.Append('\\').Append(c); break;
                }
            }
            return null;
        }
    }

    /// <summary>Reads calls in Python: <see cref="PythonCalls"/>.</summary>
    internal static bool TryParsePythonicCalls(string text, List<ParsedToolCall> calls) => PythonCalls.Read(text, calls);
}
