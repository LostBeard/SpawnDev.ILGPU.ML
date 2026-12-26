using System.Runtime.CompilerServices;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Preprocessing;

public static partial class ChatTemplates
{
    private sealed class Own(JinjaTemplate? template, string? fault) { public JinjaTemplate? Template => template; public string? Fault => fault; }
    private static readonly ConditionalWeakTable<GGUF.GGUFModel, Own> _own = new();

    /// <summary>The file's template, read once for a model; null when there is none or this engine does not read it (<paramref name="fault"/>).</summary>
    internal static JinjaTemplate? OwnTemplate(GGUF.GGUFModel model, out string? fault)
    {
        var own = _own.GetValue(model, static m =>
        {
            if (m.GetMetadataString("tokenizer.chat_template") is not { } source || string.IsNullOrWhiteSpace(source)) return new(null, null);
            try { return new(JinjaTemplate.Parse(source), null); } catch (JinjaException e) { return new(null, e.Message); }
        });
        fault = own.Fault; return own.Template;
    }

    /// <summary>The prompt as the file's own template writes it, with the ids that end an answer. What came with the conversation is never read as a control token, whatever is written in it.</summary>
    /// <param name="pictures">How many pictures stand before the text of each message, or null: the template gets them as parts of the message, and has to write one <c>&lt;|image_pad|&gt;</c> for each.</param>
    /// <exception cref="NotSupportedException">The template does not take this conversation; the message says what it objects to.</exception>
    internal static (int[] PromptIds, int[] StopTokenIds) BuildOwnPrompt(GGUF.GGUFModel model, SentencePieceTokenizer tok, IReadOnlyList<(string Role, string Content)> messages, bool thinking, IReadOnlyList<string>? toolsJson, DateTime? now = null,
        IReadOnlyList<int>? pictures = null)
    {
        var text = RenderOwn(model, tok, messages, thinking, toolsJson, now, pictures); var ids = EncodeOwn(model, tok, text);
        if (pictures?.Sum() is > 0 and int shown && (!tok.TryGetId("<|image_pad|>", out int picture) || ids.Count(i => i == picture) != shown)) throw new NotSupportedException($"{model.Name}: its chat template does not write the pictures");
        if (AddsBos(model) && tok.BosId >= 0 && (ids.Count == 0 || ids[0] != tok.BosId)) ids.Insert(0, tok.BosId);
        return (ids.ToArray(), EndsOfAnswer(model, tok));
    }

    /// <summary>
    /// The text of the prompt. Not every template takes every conversation: some refuse a system message or leave it out, some want user and assistant in turn, some read a message as a list of parts, some know no tools. The conversation is
    /// written for them then: the system text in front of the first user message, neighbours of one role as one message, texts as parts, tools as a system text and their results as user messages. An earlier answer is taken apart
    /// into what templates ask for: its reasoning (up to <c>&lt;/think&gt;</c>), its text and its tool calls.
    /// </summary>
    internal static JinjaText RenderOwn(GGUF.GGUFModel model, SentencePieceTokenizer tok, IReadOnlyList<(string Role, string Content)> messages, bool thinking, IReadOnlyList<string>? toolsJson, DateTime? now = null, IReadOnlyList<int>? pictures = null)
    {
        var template = OwnTemplate(model, out var fault) ?? throw new NotSupportedException($"{model.Name}: {(fault == null ? "the file has no chat template" : "its chat template cannot be read here: " + fault)}");
        string source = model.GetMetadataString("tokenizer.chat_template")!; if (pictures?.Any(n => n > 0) != true) pictures = null; if (toolsJson is { Count: 0 }) toolsJson = null;
        // the first of these that the template reads gets the reasoning of an earlier answer; one that reads none has it in the text, as it came
        string? thoughts = source.Contains("reasoning_content", StringComparison.Ordinal) ? "reasoning_content" : source.Contains(".thinking", StringComparison.Ordinal) || source.Contains("'thinking'", StringComparison.Ordinal) ? "thinking" : null;
        bool takesCalls = source.Contains("tool_calls", StringComparison.Ordinal), answers = messages.Any(m => m.Role == "assistant"); JinjaException? first = null;
        for (int told = toolsJson == null || !source.Contains("tools", StringComparison.Ordinal) ? 1 : 0; told < 2; told++)          // 1: the tools as a system text
        {
            var tools = told == 0 ? toolsJson!.Select(t => { using var d = JsonDocument.Parse(t); return JinjaValue.OfJson(d.RootElement); }).ToList() : null; var names = tools?.Select(NameOf).ToList();
            var talk = told == 1 && toolsJson != null ? WithTools(messages, toolsJson) : messages; var shown = pictures != null && talk.Count > messages.Count ? pictures.Prepend(0).ToArray() : pictures;
            foreach (var form in shown == null ? Forms(talk) : new[] { talk })
                foreach (var (parts, empty, asText, joined) in Ways)
                {
                    if ((empty || joined) && !(answers && first?.Raised == true) || (asText || joined) && !takesCalls || joined && thoughts == null) continue;
                    JinjaText? text = null; try { text = Render(form, tools, shown, parts, empty, asText, joined); } catch (JinjaException e) { first ??= e; }
                    if (text != null && Holds(text, form, names)) return text;
                }
        }
        throw new NotSupportedException($"{model.Name}: its chat template does not take this conversation{(first == null ? ": it leaves messages out" : first.Raised ? $", it says: {first.Message}" : $": {first.Message}")}", first);

        // parts: every text as a list of parts; empty: an answer without reasoning says so; asText: the arguments of a call as a text; joined: the text in front of a call belongs to the reasoning (gpt-oss takes only one of them)
        JinjaText Render(IReadOnlyList<(string Role, string Content)> form, List<object?>? tools, IReadOnlyList<int>? shown, bool parts, bool empty, bool asText, bool joined)
        {
            var all = new List<object?>(form.Count); var open = new Queue<(string Id, string Name)>(); int calls = 0;
            for (int i = 0; i < form.Count; i++)
            {
                var (role, content) = form[i]; var m = new JinjaMap(); m["role"] = JinjaText.Of(role, !role.All(c => char.IsAsciiLetter(c) || c == '_')); int before = shown?[i] ?? 0; List<ParsedToolCall>? made = null;
                if (role == "assistant")
                {
                    string? thought = null; if (thoughts != null && content.IndexOf("</think>", StringComparison.Ordinal) is >= 0 and int end)
                    {
                        thought = content[..end].Trim(); content = content[(end + "</think>".Length)..].TrimStart('\n', '\r'); if (thought.StartsWith("<think>", StringComparison.Ordinal)) thought = thought["<think>".Length..].TrimStart();
                    }
                    if (takesCalls) made = TakeCalls(ref content, toolsJson); if (joined && made != null && thought != null && content.Length > 0) { thought = $"{thought}\n\n{content}"; content = ""; }
                    if (thought != null || empty) m[thoughts ?? "thinking"] = JinjaText.Of(thought ?? "", true);
                }
                object? what = JinjaText.Of(content, true);
                if (parts || before > 0)
                {
                    var list = new List<object?>(); for (int p = 0; p < before; p++) { var picture = new JinjaMap(); picture["type"] = new JinjaText("image"); list.Add(picture); }
                    var part = new JinjaMap(); part["type"] = new JinjaText("text"); part["text"] = what; list.Add(part); what = list;
                }
                m["content"] = what;
                if (made != null)
                {
                    var list = new List<object?>(); foreach (var call in made)
                    {
                        string id = $"call{++calls:D5}"; open.Enqueue((id, call.Name)); var function = new JinjaMap(); function["name"] = JinjaText.Of(call.Name, true);       // nine letters and digits: Mistral's templates want them so
                        if (asText) function["arguments"] = JinjaText.Of(call.ArgumentsJson, true); else { using var d = JsonDocument.Parse(call.ArgumentsJson); function["arguments"] = JinjaValue.OfJson(d.RootElement); }
                        var one = new JinjaMap(); one["id"] = new JinjaText(id); one["type"] = new JinjaText("function"); one["function"] = function; list.Add(one);
                    }
                    m["tool_calls"] = list;
                }
                if (role == "tool") { if (!open.TryDequeue(out var call)) call = ($"call{++calls:D5}", ""); m["tool_call_id"] = new JinjaText(call.Id); if (call.Name.Length > 0) m["name"] = JinjaText.Of(call.Name, true); }
                all.Add(m);
            }
            string Token(int id) => id >= 0 && id < tok.VocabSize ? tok.PieceOf(id) : "";
            var given = new Dictionary<string, object?> { ["messages"] = all, ["add_generation_prompt"] = true, ["enable_thinking"] = thinking, ["bos_token"] = new JinjaText(Token(tok.BosId)), ["eos_token"] = new JinjaText(Token(tok.EosId)), ["tools"] = tools, ["documents"] = null };
            return template.Render(given, now);
        }
    }
    private static readonly (bool Parts, bool Empty, bool AsText, bool Joined)[] Ways =
    {
        (false, false, false, false), (true, false, false, false), (false, false, true, false), (true, false, true, false), (false, true, false, false), (true, true, false, false), (false, true, true, false), (true, true, true, false),
        (false, false, false, true), (false, false, true, true),
    };

    private static string NameOf(object? tool)
    {
        if (tool is JinjaMap m && m.TryGet("function", out var inner) && inner is JinjaMap f) m = f; else if (tool is JinjaMap own) m = own; else return "";
        return m.TryGet("name", out var name) && name is JinjaText t ? t.Value : "";
    }

    // the calls of an earlier answer, taken out of its text; null when it has none, or one that cannot be read (the text stays as it is then)
    private static List<ParsedToolCall>? TakeCalls(ref string said, IReadOnlyList<string>? toolsJson)
    {
        var calls = new List<ParsedToolCall>(); var rest = new System.Text.StringBuilder(); int at = 0;
        while (true)
        {
            int json = said.IndexOf("<tool_call>", at, StringComparison.Ordinal), gemma = said.IndexOf("<|tool_call>", at, StringComparison.Ordinal), start = json < 0 ? gemma : gemma < 0 ? json : Math.Min(json, gemma); if (start < 0) break;
            string close = start == json ? "</tool_call>" : "<tool_call|>"; int to = said.IndexOf(close, start, StringComparison.Ordinal); if (to < 0) return null; to += close.Length;
            var found = ParseToolCalls(said[start..to], toolsJson); if (found.Count == 0) return null; foreach (var call in found) if (!IsObject(call.ArgumentsJson)) return null;
            calls.AddRange(found); rest.Append(said, at, start - at); at = to;
        }
        if (calls.Count == 0) return null; said = rest.Append(said, at, said.Length - at).ToString().Trim(); return calls;
        static bool IsObject(string json) { try { using var d = JsonDocument.Parse(json); return d.RootElement.ValueKind == JsonValueKind.Object; } catch (JsonException) { return false; } }
    }

    // for a template without tools: they stand in the system text, as ChatML has them
    private static IReadOnlyList<(string Role, string Content)> WithTools(IReadOnlyList<(string Role, string Content)> messages, IReadOnlyList<string> toolsJson)
    {
        bool has = messages.Count > 0 && messages[0].Role == "system"; var talk = new List<(string Role, string Content)>(messages.Count + 1) { ("system", BuildToolSystem(ChatFormat.ChatML, has ? messages[0].Content : null, toolsJson).TrimStart('\n')) };
        talk.AddRange(has ? messages.Skip(1) : messages); return talk;
    }

    // the last message of the user, every system message, every result of a tool and the name of every tool must be in the prompt (templates trim what they write, and some write a result as JSON)
    private static bool Holds(JinjaText text, IReadOnlyList<(string Role, string Content)> form, List<string>? tools)
    {
        int last = -1; for (int i = 0; i < form.Count; i++) if (form[i].Role == "user") last = i;
        for (int i = 0; i < form.Count; i++)
        {
            if (i != last && form[i].Role is not ("system" or "developer" or "tool") || text.Value.Contains(form[i].Content.Trim(), StringComparison.Ordinal)) continue;
            if (form[i].Role != "tool" || !text.Value.Contains(form[i].Content.Trim().Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "\\r").Replace("\t", "\\t"), StringComparison.Ordinal)) return false;
        }
        return tools == null || tools.All(t => text.Value.Contains(t, StringComparison.Ordinal));
    }

    private static IEnumerable<IReadOnlyList<(string Role, string Content)>> Forms(IReadOnlyList<(string Role, string Content)> messages)
    {
        yield return messages; var form = messages;
        if (form.Any(m => m.Role == "tool")) { form = form.Select(m => m.Role == "tool" ? ("user", $"<tool_response>\n{m.Content}\n</tool_response>") : m).ToArray(); yield return form; }
        int user = -1; for (int i = 0; i < form.Count && user < 0; i++) if (form[i].Role == "user") user = i;
        if (user >= 0 && form.Any(m => m.Role is "system" or "developer"))
        {
            string system = string.Join("\n\n", form.Where(m => m.Role is "system" or "developer").Select(m => m.Content).Where(c => !string.IsNullOrWhiteSpace(c)));
            form = form.Select((m, i) => i == user && system.Length > 0 ? (m.Role, system + "\n\n" + m.Content) : m).Where(m => m.Role is not ("system" or "developer")).ToArray(); yield return form;
        }
        var joined = new List<(string Role, string Content)>(); foreach (var m in form) if (joined.Count > 0 && joined[^1].Role == m.Role) joined[^1] = (m.Role, joined[^1].Content + "\n\n" + m.Content); else joined.Add(m);
        if (joined.Count < form.Count) yield return joined;
    }

    /// <summary>The tokens of a prompt: control tokens where the template wrote them, user-defined pieces (which are text) everywhere, the rest as words. As llama.cpp does it, the white space behind Phi-3's control tokens belongs to them.</summary>
    internal static List<int> EncodeOwn(GGUF.GGUFModel model, SentencePieceTokenizer tok, JinjaText text)
    {
        var ids = new List<int>(); string s = text.Value; int plain = 0; bool eats = (model.GetMetadataString("general.name") ?? "").ToLowerInvariant() is var name && (name.Contains("phi-3") || name.Contains("phi3"));
        for (int i = 0; i < s.Length;)
        {
            if (tok.SpecialAt(s, i, control: true) is not { } piece || text.Given is { } given && given.IndexOf('1', i, piece.Text.Length) >= 0) { if (text.Given == null || tok.SpecialAt(s, i, control: false) is not { } own) { i++; continue; } piece = own; }
            if (i > plain) ids.AddRange(tok.Encode(s[plain..i])); ids.Add(piece.Id); i += piece.Text.Length;
            if (eats && piece.Text is not ("<unk>" or "<s>" or "<|endoftext|>")) while (i < s.Length && JinjaText.Blank(s[i])) i++;
            plain = i;
        }
        if (plain < s.Length) ids.AddRange(tok.Encode(s[plain..])); return ids;
    }

    // names of tokens that end an answer, as llama.cpp knows them
    private static readonly string[] Ends = { "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>", "<\uFF5Cend\u2581of\u2581sentence\uFF5C>", "[e~[", "<|ifm|im_end|>" };
    /// <summary>The tokens that end an answer: the file's own, and those of the names above. (gpt-oss ends a part of an answer with <c>&lt;|end|&gt;</c>, not the answer.)</summary>
    internal static int[] EndsOfAnswer(GGUF.GGUFModel model, SentencePieceTokenizer tok)
    {
        var ids = new List<int>(); void Add(int id) { if (id >= 0 && id < tok.VocabSize && !ids.Contains(id)) ids.Add(id); }
        Add(tok.EosId); foreach (string key in new[] { "eot", "eom" }) Add((int)model.GetMetadataInt($"tokenizer.ggml.{key}_token_id", -1));
        bool parts = tok.TryGetId("<|return|>", out _) && tok.TryGetId("<|call|>", out _) || tok.TryGetId("<|calls|>", out _) && tok.TryGetId("<|flush|>", out _);
        foreach (string end in Ends) if (!(parts && end == "<|end|>") && tok.TryGetId(end, out int id)) Add(id);
        return ids.ToArray();
    }

    /// <summary>Whether a text begins with the BOS token: what the file says, and without a word of it what llama.cpp takes for its sort of tokenizer.</summary>
    internal static bool AddsBos(GGUF.GGUFModel model)
    {
        if (model.Metadata.TryGetValue("tokenizer.ggml.add_bos_token", out var v) && v is not null) return Convert.ToBoolean(v);
        return model.GetMetadataString("tokenizer.ggml.model") != "gpt2" || model.GetMetadataString("tokenizer.ggml.pre") is "llama3" or "llama-v3" or "llama-bpe" or "falcon3" or "falcon-h1" or "midm-2.0" or "lfm2" or "tekken" or "tekken-num3" or "pixtral" or "chameleon";
    }
}
