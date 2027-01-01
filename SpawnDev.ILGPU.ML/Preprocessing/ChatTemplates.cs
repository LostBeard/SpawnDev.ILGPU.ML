namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// Chat message templates for instruct-tuned LLMs.
/// Each model family uses a different prompt format — using the wrong format
/// produces garbage output even from a correct model.
/// </summary>
public static partial class ChatTemplates
{
    /// <summary>
    /// Format a conversation for Phi-3 Mini Instruct.
    /// Format: &lt;|user|&gt;\n{msg}&lt;|end|&gt;\n&lt;|assistant|&gt;\n
    /// </summary>
    public static string FormatPhi3(string systemPrompt, IEnumerable<(string Role, string Content)> messages)
    {
        var sb = new System.Text.StringBuilder();

        if (!string.IsNullOrWhiteSpace(systemPrompt))
        {
            sb.AppendLine("<|system|>");
            sb.AppendLine(systemPrompt);
            sb.AppendLine("<|end|>");
        }

        foreach (var (role, content) in messages)
        {
            sb.AppendLine(role == "user" ? "<|user|>" : "<|assistant|>");
            sb.AppendLine(content);
            sb.AppendLine("<|end|>");
        }

        sb.AppendLine("<|assistant|>");
        return sb.ToString();
    }

    /// <summary>
    /// Format a conversation for ChatML (used by many models).
    /// Format: &lt;|im_start|&gt;role\ncontent&lt;|im_end|&gt;
    /// </summary>
    public static string FormatChatML(string systemPrompt, IEnumerable<(string Role, string Content)> messages)
    {
        var sb = new System.Text.StringBuilder();

        if (!string.IsNullOrWhiteSpace(systemPrompt))
        {
            sb.AppendLine("<|im_start|>system");
            sb.AppendLine(systemPrompt);
            sb.AppendLine("<|im_end|>");
        }

        foreach (var (role, content) in messages)
        {
            sb.AppendLine($"<|im_start|>{role}");
            sb.AppendLine(content);
            sb.AppendLine("<|im_end|>");
        }

        sb.AppendLine("<|im_start|>assistant");
        return sb.ToString();
    }

    /// <summary>
    /// Format a conversation for LLaMA 2/3 Chat.
    /// Format: [INST] &lt;&lt;SYS&gt;&gt;\n{system}\n&lt;&lt;/SYS&gt;&gt;\n\n{user} [/INST]
    /// </summary>
    public static string FormatLlama(string systemPrompt, IEnumerable<(string Role, string Content)> messages)
    {
        var sb = new System.Text.StringBuilder();
        bool firstUser = true;

        foreach (var (role, content) in messages)
        {
            if (role == "user")
            {
                sb.Append("[INST] ");
                if (firstUser && !string.IsNullOrWhiteSpace(systemPrompt))
                {
                    sb.AppendLine($"<<SYS>>\n{systemPrompt}\n<</SYS>>\n");
                    firstUser = false;
                }
                sb.Append(content);
                sb.Append(" [/INST] ");
            }
            else
            {
                sb.Append(content);
                sb.Append(" ");
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Simple prompt format for base models (GPT-2, DistilGPT-2).
    /// No special tokens — just concatenate the conversation.
    /// </summary>
    public static string FormatSimple(string systemPrompt, string userMessage, string characterName)
    {
        if (!string.IsNullOrWhiteSpace(systemPrompt))
            return $"{systemPrompt}\nUser: {userMessage}\n{characterName}:";
        return $"User: {userMessage}\n{characterName}:";
    }

    /// <summary>The gemma4 turn-close control token id (<c>&lt;turn|&gt;</c>) — the stop token for a
    /// gemma4 generation loop. -1 if absent.</summary>
    public static int Gemma4TurnCloseId(SentencePieceTokenizer tok) => tok.TryGetId("<turn|>", out var v) ? v : -1;

    // ── General multi-turn chat-prompt building (token-level, control tokens as single ids) ──────────
    // Maps an OpenAI/Ollama/Anthropic messages[] list to the model's prompt format. We DETECT the format
    // from the model's own tokenizer.chat_template (ChatML / Llama3 / gemma4), and emit the structural
    // markers (<|im_start|>, <|eot_id|>, …) as SINGLE vocab ids when present (else as encoded text), so
    // greedy sub-word matching can't fracture them. That is the second choice: the template itself is run as it
    // stands in the file wherever it can be (ChatTemplates.Own.cs).

    /// <summary>Whose turns a model knows. The prompt itself is written by the file's own template wherever it can be read (<see cref="BuildChatPrompt"/>).</summary>
    public enum ChatFormat
    {
        /// <summary>No chat template in the file, or one that cannot be read here: ChatML is written, which may not be what the model was trained with.</summary>
        Unknown,
        /// <summary>ChatML: <c>&lt;|im_start|&gt;role\ncontent&lt;|im_end|&gt;\n</c> (qwen, many others).</summary>
        ChatML,
        /// <summary>Llama 3: <c>&lt;|start_header_id|&gt;role&lt;|end_header_id|&gt;\n\ncontent&lt;|eot_id|&gt;</c>.</summary>
        Llama3,
        /// <summary>gemma4 turn format (control tokens <c>&lt;|turn&gt;</c> / <c>&lt;turn|&gt;</c>).</summary>
        Gemma4,
        /// <summary>gemma / gemma2 / gemma3 turn format: <c>&lt;start_of_turn&gt;role\ncontent&lt;end_of_turn&gt;\n</c>
        /// (role "model" for the assistant; no system role — a system message folds into the first user turn).</summary>
        Gemma,
        /// <summary>Qwen4: ChatML turns behind a fixed first system turn (reasoning effort, tools), a <c>&lt;think&gt;</c> block in every
        /// assistant turn, XML-style tool calls (<see cref="BuildQwen4PromptTokens"/>).</summary>
        Qwen4,
        /// <summary>None of these; the file's own Jinja template can be read (Mistral, Phi-3, Granite, OLMo, EXAONE, GLM, gpt-oss and many more).</summary>
        Template,
    }

    /// <summary>Detect the chat format from the model's GGUF <c>tokenizer.chat_template</c> + architecture.</summary>
    public static ChatFormat DetectChatFormat(GGUF.GGUFModel model) =>
        Named(model.GetMetadataString("tokenizer.chat_template") ?? "", model.Architecture ?? "") ?? (OwnTemplate(model, out _) != null ? ChatFormat.Template : ChatFormat.Unknown);

    /// <summary>The same from a template's text, before any file is read: Hugging Face reports the template of a GGUF repository as <c>gguf.chat_template</c> and the architecture as <c>gguf.architecture</c>.</summary>
    /// <param name="chatTemplate">The Jinja template; null or empty when there is none.</param>
    /// <param name="architecture">The file's <c>general.architecture</c>. It decides for the Gemma models only.</param>
    /// <param name="fault">With <see cref="ChatFormat.Unknown"/>: what the template has that is not read here, or null when there is no template. Chats are written as ChatML then, which the model may not know.</param>
    public static ChatFormat DetectChatFormat(string? chatTemplate, string? architecture, out string? fault)
    {
        fault = null; if (Named(chatTemplate ?? "", architecture ?? "") is { } format) return format;
        if (string.IsNullOrWhiteSpace(chatTemplate)) return ChatFormat.Unknown;
        try { JinjaTemplate.Parse(chatTemplate); return ChatFormat.Template; } catch (JinjaException e) { fault = e.Message; return ChatFormat.Unknown; }
    }

    // the formats that are built in, by a token of theirs
    private static ChatFormat? Named(string t, string arch)
    {
        if (arch.StartsWith("gemma4") || t.Contains("<|turn>") || t.Contains("<turn|>"))
            return ChatFormat.Gemma4;
        // gemma / gemma2 / gemma3 use the <start_of_turn> template (NOT ChatML — they have no <|im_start|>, so a
        // ChatML prompt byte-splits into garbage). Detect by the template or the (non-gemma4) gemma architecture.
        if (t.Contains("<start_of_turn>") || arch.StartsWith("gemma"))
            return ChatFormat.Gemma;
        if (t.Contains("<|im_start|>") && t.Contains("Reasoning effort is set to ") && !OpensThinking(t)) return ChatFormat.Qwen4;      // Qwen3.8 has the words too, and turns like Qwen3.5's
        if (t.Contains("<|im_start|>")) return ChatFormat.ChatML;
        if (t.Contains("<|start_header_id|>")) return ChatFormat.Llama3;
        return null;
    }

    /// <summary>
    /// Where the states of a recurrent model are worth keeping while a prompt is read, so that a later prompt can go on from there (as the number of tokens before the place): behind the leading system turns, with which the next
    /// conversation begins as well, and as far as this conversation's next prompt is sure to repeat this one. That is all of it where a template writes an earlier answer behind the very tokens the prompt ended with (Qwen4 with and
    /// without reasoning, plain ChatML), and up to the reasoning block where earlier turns are written without one (Qwen3.5). 0: no such place. It looks at the tokens only, so it holds for prompts built elsewhere too.
    /// </summary>
    internal static (int System, int Prompt) PlacesToGoOn(SentencePieceTokenizer tok, ChatFormat format, IReadOnlyList<int> ids)
    {
        if (format is not (ChatFormat.ChatML or ChatFormat.Qwen4) || !tok.TryGetId("<|im_start|>", out int turn)) return (0, ids.Count);
        int systemRole = tok.Encode("system\n", true)[0], developerRole = tok.Encode("developer\n", true)[0], system = 0, last = -1;
        bool leading = true, any = false;       // still in the system turns, and there was one
        for (int i = 0; i < ids.Count; i++)
        {
            if (ids[i] != turn) continue;
            last = i;
            if (!leading) continue;
            if (i + 1 < ids.Count && (ids[i + 1] == systemRole || ids[i + 1] == developerRole)) any = true;
            else { leading = false; if (any) system = i; }
        }
        int prompt = ids.Count;
        if (format == ChatFormat.ChatML && last >= 0 && tok.TryGetId("<think>", out int think))
            for (int i = last + 1; i < ids.Count; i++) if (ids[i] == think) { prompt = i; break; }
        return (system, prompt);
    }

    private static void EmitMarker(List<int> ids, SentencePieceTokenizer tok, string marker)
    {
        if (tok.TryGetId(marker, out var id)) ids.Add(id);   // single special-token id (the correct path)
        else ids.AddRange(tok.Encode(marker, ids.Count > 0));               // fallback: encode the literal text
    }

    /// <summary>True when a ChatML template can turn reasoning off (Qwen3's <c>enable_thinking</c> switch, which emits an empty <c>&lt;think&gt;</c> block).</summary>
    public static bool HasThinkingSwitch(string? chatTemplate) => chatTemplate != null && chatTemplate.Contains("enable_thinking", StringComparison.Ordinal);

    /// <summary>True when a ChatML template ends the prompt inside an open <c>&lt;think&gt;\n</c> with thinking on (Qwen3.5) or always (QwQ, the Qwen3 Thinking models, which have no
    /// <see cref="HasThinkingSwitch"/>): the reply then starts with its reasoning and has only the closing tag. Qwen3's template leaves the tag to the model. What counts is a string of the template that ends with it,
    /// alone or behind the turn's <c>assistant\n</c>.</summary>
    public static bool OpensThinking(string? chatTemplate)
    {
        int end = chatTemplate?.LastIndexOf("add_generation_prompt", StringComparison.Ordinal) ?? -1;
        return end >= 0 && (chatTemplate!.IndexOf("<think>\\n'", end, StringComparison.Ordinal) >= 0 || chatTemplate.IndexOf("<think>\\n\"", end, StringComparison.Ordinal) >= 0);
    }

    /// <summary>Earlier answers without their reasoning, as templates that split it off write them (Qwen3, Qwen3.5: <c>content.split('&lt;/think&gt;')</c>): everything up to the last <c>&lt;/think&gt;</c> goes. Answers behind the
    /// last user message stay, their turn is still running.</summary>
    private static IReadOnlyList<(string Role, string Content)> WithoutPastReasoning(string? chatTemplate, IReadOnlyList<(string Role, string Content)> messages)
    {
        const string close = "</think>";
        if (chatTemplate == null || !chatTemplate.Contains("split('</think>')", StringComparison.Ordinal) || !messages.Any(m => m.Role == "assistant" && m.Content.Contains(close, StringComparison.Ordinal))) return messages;
        int last = messages.Count - 1; while (last >= 0 && messages[last].Role != "user") last--;
        return messages.Select((m, i) => m.Role == "assistant" && i < last && m.Content.LastIndexOf(close, StringComparison.Ordinal) is >= 0 and int at ? (m.Role, m.Content[(at + close.Length)..].Trim()) : m).ToArray();
    }

    /// <summary>Build ChatML prompt token ids for a multi-turn conversation.</summary>
    /// <param name="emptyThinking">After the generation prompt, an empty reasoning block (<c>&lt;think&gt;\n\n&lt;/think&gt;\n\n</c>): what Qwen3's template emits for
    /// <c>enable_thinking=false</c>, so the model answers directly instead of reasoning first.</param>
    /// <param name="pictures">How many pictures stand before the text of each message, or null: each becomes <c>&lt;|vision_start|&gt;&lt;|image_pad|&gt;&lt;|vision_end|&gt;</c> (Qwen3.5). User messages only.</param>
    /// <param name="openThinking">After the generation prompt an open <c>&lt;think&gt;\n</c> (<see cref="OpensThinking"/>). Not together with <paramref name="emptyThinking"/>.</param>
    public static int[] BuildChatMLPromptTokens(SentencePieceTokenizer tok,
        IReadOnlyList<(string Role, string Content)> messages, bool addGenerationPrompt = true, bool emptyThinking = false, IReadOnlyList<int>? pictures = null, bool openThinking = false)
    {
        if (emptyThinking && openThinking) throw new ArgumentException("an empty reasoning block or an open one, not both", nameof(openThinking));
        if (pictures != null && pictures.Count != messages.Count) throw new ArgumentException($"{messages.Count} messages, picture counts for {pictures.Count}", nameof(pictures));
        var ids = new List<int>(); int turn = -1;
        foreach (var (role, content) in messages)
        {
            EmitMarker(ids, tok, "<|im_start|>"); int shown = pictures?[++turn] ?? 0;
            if (shown > 0)
            {
                if (role != "user") throw new ArgumentException($"ChatML: pictures in a message of role '{role}'", nameof(pictures));
                ids.AddRange(tok.Encode("user\n", ids.Count > 0));
                for (int i = 0; i < shown; i++) { EmitMarker(ids, tok, "<|vision_start|>"); EmitMarker(ids, tok, "<|image_pad|>"); EmitMarker(ids, tok, "<|vision_end|>"); }
                ids.AddRange(tok.Encode(content, ids.Count > 0));
            }
            else ids.AddRange(tok.Encode($"{role}\n{content}", ids.Count > 0));
            EmitMarker(ids, tok, "<|im_end|>");
            ids.AddRange(tok.Encode("\n", ids.Count > 0));
        }
        if (addGenerationPrompt) { EmitMarker(ids, tok, "<|im_start|>"); ids.AddRange(tok.Encode("assistant\n", ids.Count > 0)); }
        if (addGenerationPrompt && openThinking) { EmitMarker(ids, tok, "<think>"); ids.AddRange(tok.Encode("\n", ids.Count > 0)); }
        if (addGenerationPrompt && emptyThinking)
        {
            EmitMarker(ids, tok, "<think>"); ids.AddRange(tok.Encode("\n\n", ids.Count > 0));
            EmitMarker(ids, tok, "</think>"); ids.AddRange(tok.Encode("\n\n", ids.Count > 0));
        }
        return ids.ToArray();
    }

    /// <summary>
    /// Build a Qwen4 prompt exactly as the model's own template does (checked id by id against llama.cpp's rendering of it). The first turn is
    /// always <c>system\nReasoning effort is set to high.</c> (<c>off</c> without thinking) plus the tools; the conversation's own system message
    /// is a turn of its own after it. Every assistant turn is <c>&lt;think&gt;reasoning&lt;/think&gt;answer</c>, and the prompt ends inside an open
    /// <c>&lt;think&gt;</c> (closed at once without thinking), so a reply starts with its reasoning. An assistant message may carry that reasoning:
    /// everything up to <c>&lt;/think&gt;</c>.
    /// </summary>
    /// <param name="pictures">How many pictures stand before the text of each message, or null: each becomes <c>&lt;|vision_start|&gt;&lt;|image_pad|&gt;&lt;|vision_end|&gt;</c>. User messages only.</param>
    public static int[] BuildQwen4PromptTokens(SentencePieceTokenizer tok, IReadOnlyList<(string Role, string Content)> messages,
        bool thinking = true, IReadOnlyList<string>? toolsJson = null, bool addGenerationPrompt = true, IReadOnlyList<int>? pictures = null)
    {
        if (pictures != null && pictures.Count != messages.Count) throw new ArgumentException($"{messages.Count} messages, picture counts for {pictures.Count}", nameof(pictures));
        int turn = -1;
        var ids = new List<int>();
        void Mark(string marker) => EmitMarker(ids, tok, marker);
        void Text(string text) => ids.AddRange(tok.Encode(text, ids.Count > 0));   // data: a "<think>" written in a message stays text
        // the model's own output, or the template's: its tool-call tags are the real tokens
        void Tagged(string text)
        {
            while (true)
            {
                int open = text.IndexOf("<tool_call>", StringComparison.Ordinal), close = text.IndexOf("</tool_call>", StringComparison.Ordinal);
                bool isOpen = open >= 0 && (close < 0 || open < close);
                int at = isOpen ? open : close;
                if (at < 0) { Text(text); return; }
                string tag = isOpen ? "<tool_call>" : "</tool_call>";
                Text(text[..at]); Mark(tag);
                text = text[(at + tag.Length)..];
            }
        }

        // Text is encoded segment by segment between markers, as llama.cpp does with the rendered prompt: a segment is one Encode call.
        var first = new System.Text.StringBuilder("system\nReasoning effort is set to ").Append(thinking ? "high" : "off").Append('.');
        Mark("<|im_start|>");
        if (toolsJson is { Count: > 0 })
        {
            first.Append("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            foreach (var t in toolsJson) { AppendQwen4Tool(first, t); first.Append('\n'); }
            Text(first.Append("</tools>\n\nIf you choose to call a function, use exactly this format:\n").ToString());
            Tagged("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        else Text(first.ToString());
        Mark("<|im_end|>"); Text("\n");

        foreach (var (role, content) in messages)
        {
            Mark("<|im_start|>"); int shown = pictures?[++turn] ?? 0;
            if (shown > 0 && role != "user") throw new ArgumentException($"Qwen4 chat: pictures in a message of role '{role}'", nameof(pictures));
            switch (role)
            {
                case "user" when shown > 0:
                    Text("user\n");
                    for (int i = 0; i < shown; i++) { Mark("<|vision_start|>"); Mark("<|image_pad|>"); Mark("<|vision_end|>"); }
                    Text(content); break;
                case "system" or "developer": Text("system\n" + content); break;
                case "user": Text("user\n" + content); break;
                case "tool": Text("tool\n" + content + "\n"); break;
                case "assistant":
                    string reasoning = "", answer = content;
                    int end = content.IndexOf("</think>", StringComparison.Ordinal);
                    if (end >= 0)
                    {
                        reasoning = content[..end].Trim(); answer = content[(end + "</think>".Length)..];
                        if (reasoning.StartsWith("<think>", StringComparison.Ordinal)) reasoning = reasoning["<think>".Length..].Trim();
                    }
                    Text("assistant\n"); Mark("<think>"); Text(reasoning); Mark("</think>"); Tagged(answer.Trim());
                    break;
                default: throw new ArgumentException($"Qwen4 chat: unknown role '{role}' (system, developer, user, assistant, tool).", nameof(messages));
            }
            Mark("<|im_end|>"); Text("\n");
        }
        if (addGenerationPrompt)
        {
            Mark("<|im_start|>"); Text("assistant\n"); Mark("<think>");
            if (!thinking) Mark("</think>");
        }
        return ids.ToArray();
    }

    // One tool as the template writes it: {"type": "function", "function": {...}} (the wrapper added when the client sent only the function),
    // serialized like Python's json.dumps(ensure_ascii=False), which is what the model was trained on.
    private static void AppendQwen4Tool(System.Text.StringBuilder sb, string toolJson)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(toolJson);
        var tool = doc.RootElement;
        if (tool.ValueKind != System.Text.Json.JsonValueKind.Object) throw new ArgumentException("Qwen4 chat: a tool must be a JSON object.");
        bool hasFunction = tool.TryGetProperty("function", out var function);
        if (hasFunction && tool.TryGetProperty("type", out var type) && type.ValueKind == System.Text.Json.JsonValueKind.String && type.GetString() == "function") { AppendPythonJson(sb, tool); return; }
        sb.Append("{\"type\": \"function\", \"function\": ");
        AppendPythonJson(sb, hasFunction ? function : tool);
        sb.Append('}');
    }

    private static void AppendPythonJson(System.Text.StringBuilder sb, System.Text.Json.JsonElement e)
    {
        bool first = true;
        switch (e.ValueKind)
        {
            case System.Text.Json.JsonValueKind.Object:
                sb.Append('{');
                foreach (var p in e.EnumerateObject())
                {
                    if (!first) sb.Append(", ");
                    first = false;
                    AppendPythonString(sb, p.Name); sb.Append(": "); AppendPythonJson(sb, p.Value);
                }
                sb.Append('}');
                break;
            case System.Text.Json.JsonValueKind.Array:
                sb.Append('[');
                foreach (var v in e.EnumerateArray())
                {
                    if (!first) sb.Append(", ");
                    first = false;
                    AppendPythonJson(sb, v);
                }
                sb.Append(']');
                break;
            case System.Text.Json.JsonValueKind.String: AppendPythonString(sb, e.GetString()!); break;
            default: sb.Append(e.GetRawText()); break;
        }
    }

    internal static void AppendPythonString(System.Text.StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (char c in s)
            sb.Append(c switch
            {
                '"' => "\\\"", '\\' => "\\\\", '\n' => "\\n", '\r' => "\\r", '\t' => "\\t", '\b' => "\\b", '\f' => "\\f",
                < ' ' => $"\\u{(int)c:x4}",
                _ => c.ToString(),
            });
        sb.Append('"');
    }

    /// <summary>Build gemma / gemma2 / gemma3 prompt token ids: <c>&lt;bos&gt;</c> then per turn
    /// <c>&lt;start_of_turn&gt;role\ncontent&lt;end_of_turn&gt;\n</c> (assistant → "model"). Gemma has no system
    /// role, so a leading system message is folded into the first user turn (the standard gemma convention).</summary>
    /// <param name="pictures">How many pictures stand before the text of each message, or null: each becomes <c>&lt;start_of_image&gt;</c> (Gemma 3), behind the system text as in its own template. User messages only.</param>
    public static int[] BuildGemmaPromptTokens(SentencePieceTokenizer tok,
        IReadOnlyList<(string Role, string Content)> messages, bool addGenerationPrompt = true, IReadOnlyList<int>? pictures = null)
    {
        if (pictures != null && pictures.Count != messages.Count) throw new ArgumentException($"{messages.Count} messages, picture counts for {pictures.Count}", nameof(pictures));
        int turn = -1;
        var ids = new List<int>();
        EmitMarker(ids, tok, "<bos>");
        string? pendingSystem = null;
        foreach (var (role, content) in messages)
        {
            int shown = pictures?[++turn] ?? 0; if (shown > 0 && role != "user") throw new ArgumentException($"Gemma: pictures in a message of role '{role}'", nameof(pictures));
            if (role == "system") { pendingSystem = pendingSystem == null ? content : pendingSystem + "\n\n" + content; continue; }
            string gemmaRole = role == "assistant" ? "model" : "user";
            string text = content;
            if (gemmaRole == "user" && pendingSystem != null) { text = pendingSystem + "\n\n" + content; pendingSystem = null; }
            EmitMarker(ids, tok, "<start_of_turn>");
            if (shown == 0) ids.AddRange(tok.Encode($"{gemmaRole}\n{text}", ids.Count > 0));
            else
            {
                ids.AddRange(tok.Encode($"{gemmaRole}\n{text[..^content.Length]}", ids.Count > 0)); for (int i = 0; i < shown; i++) EmitMarker(ids, tok, "<start_of_image>");
                if (content.Length > 0) ids.AddRange(tok.Encode(content, ids.Count > 0));
            }
            EmitMarker(ids, tok, "<end_of_turn>");
            ids.AddRange(tok.Encode("\n", ids.Count > 0));
        }
        if (addGenerationPrompt) { EmitMarker(ids, tok, "<start_of_turn>"); ids.AddRange(tok.Encode("model\n", ids.Count > 0)); }
        return ids.ToArray();
    }

    /// <summary>Build Llama 3 prompt token ids for a multi-turn conversation.</summary>
    public static int[] BuildLlama3PromptTokens(SentencePieceTokenizer tok,
        IReadOnlyList<(string Role, string Content)> messages, bool addGenerationPrompt = true)
    {
        var ids = new List<int>();
        EmitMarker(ids, tok, "<|begin_of_text|>");
        foreach (var (role, content) in messages)
        {
            EmitMarker(ids, tok, "<|start_header_id|>");
            ids.AddRange(tok.Encode(role, ids.Count > 0));
            EmitMarker(ids, tok, "<|end_header_id|>");
            ids.AddRange(tok.Encode("\n\n" + content, ids.Count > 0));
            EmitMarker(ids, tok, "<|eot_id|>");
        }
        if (addGenerationPrompt)
        {
            EmitMarker(ids, tok, "<|start_header_id|>");
            ids.AddRange(tok.Encode("assistant", ids.Count > 0));
            EmitMarker(ids, tok, "<|end_header_id|>");
            ids.AddRange(tok.Encode("\n\n", ids.Count > 0));
        }
        return ids.ToArray();
    }

    /// <summary>
    /// Build the prompt token ids for a multi-turn conversation in the model's own format, plus the stop
    /// token id(s) that end an assistant turn for that format. The file's own Jinja template writes it; the formats built in
    /// here (<see cref="DetectChatFormat(GGUF.GGUFModel)"/>) are for a file without one, for one that cannot be read here and for a
    /// conversation it does not take, ChatML (the most common) when nothing is known.
    /// The returned stop ids should be added to the generator's stop set alongside EOS.
    /// </summary>
    /// <param name="pictures">How many pictures stand before the text of each message, or null. For models that take them (<see cref="GGUF.GGUFGraphBuilder.TakesPictures"/>); each is one token in the prompt (<c>&lt;|image_pad|&gt;</c>, Gemma 4: <c>&lt;|image|&gt;</c>), which the generator makes as many as the picture has rows.</param>
    public static (int[] PromptIds, int[] StopTokenIds) BuildChatPrompt(GGUF.GGUFModel model,
        SentencePieceTokenizer tok, IReadOnlyList<(string Role, string Content)> messages, bool thinking = true,
        IReadOnlyList<string>? toolsJson = null, IReadOnlyList<int>? pictures = null)
    {
        var format = DetectChatFormat(model);
        if (pictures != null && pictures.Count != messages.Count) throw new ArgumentException($"{messages.Count} messages, picture counts for {pictures.Count}", nameof(pictures));
        if (pictures?.Any(n => n > 0) != true) pictures = null;
        else if (!GGUF.GGUFGraphBuilder.TakesPictures(model)) throw new NotSupportedException($"{model.Architecture}: this model takes no pictures here");
        bool hasTools = toolsJson != null && toolsJson.Count > 0;

        // The file's own template first: it is what the model was trained with, and what other engines run. The forms below are for a file without one, for one that is not read here and for a conversation it does not take.
        // (2026-12-25, 94 templates of popular files: Qwen3.8 was written as Qwen4, LFM2-8B-A1B got a piece of its template as its system text, LFM2.5-24B no BOS.)
        NotSupportedException? refused = null;
        if (OwnTemplate(model, out _) != null)
            try { return BuildOwnPrompt(model, tok, messages, thinking && !(format == ChatFormat.Gemma4 && hasTools), hasTools ? toolsJson : null, pictures: pictures); }
            catch (NotSupportedException e) when (format != ChatFormat.Template) { refused = e; }

        var built = BuildKnownForm(model, tok, messages, format, thinking, toolsJson, hasTools, pictures);
        // a form that knows no pictures must not leave them out in silence: until 2026-12-29 only the generator noticed, and what it said (a prompt with 0 places) told nothing of the cause
        if (pictures?.Sum() is int shown && (!tok.TryGetId(GGUF.GGUFGraphBuilder.PictureToken(model), out int picture) || built.PromptIds.Count(i => i == picture) != shown))
            throw new NotSupportedException($"{model.Name}: no chat template writes its pictures ({refused?.Message ?? "the file has none that can be read here"}; the built-in form {format} does not either)", refused);
        return built;
    }

    // the forms built in here, for a conversation that the file's own template does not write
    private static (int[] PromptIds, int[] StopTokenIds) BuildKnownForm(GGUF.GGUFModel model, SentencePieceTokenizer tok, IReadOnlyList<(string Role, string Content)> messages, ChatFormat format, bool thinking, IReadOnlyList<string>? toolsJson,
        bool hasTools, IReadOnlyList<int>? pictures)
    {

        // gemma4 injects tools at the TOKEN level in its own declaration DSL (see
        // BuildGemma4MultiTurnPromptTokens) — NOT the ChatML system-message convention — so route it before
        // the BuildToolSystem injection below. Disable thinking when tools are present: gemma4's verbose
        // <|channel>thought reasoning bloats the output and can truncate a long tool call before its closing
        // args (dropping required params), so a tool turn must emit the call directly and compactly.
        if (format == ChatFormat.Gemma4)
            return (BuildGemma4MultiTurnPromptTokens(tok, messages, thinking && !hasTools, toolsJson: hasTools ? toolsJson : null, emptyThinking: ClosesThinking(model.GetMetadataString("tokenizer.chat_template")), pictures: pictures),
                    Ids(tok, "<turn|>"));
        if (format == ChatFormat.Qwen4)   // its own first system turn and tool section: nothing below applies
            return (BuildQwen4PromptTokens(tok, messages, thinking, hasTools ? toolsJson : null, pictures: pictures), Ids(tok, "<|im_end|>"));

        // what a tool returned: Llama 3 has a role of its own for it, the others read it in a turn of the user
        if (messages.Any(m => m.Role == "tool")) messages = messages.Select(m => m.Role != "tool" ? m : format == ChatFormat.Llama3 ? ("ipython", m.Content) : ("user", $"<tool_response>\n{m.Content}\n</tool_response>")).ToArray();

        // Inject the model's DEFAULT system prompt (from its tokenizer.chat_template) when the conversation has
        // none. Some instruct models were tuned to ALWAYS carry a system message and DEGENERATE (loop) without it
        // — SmolLM2 ("You are a helpful AI assistant named SmolLM, trained by Hugging Face") is the case that
        // surfaced this. Their template emits a literal default system when messages[0].role != 'system'; we mirror
        // it. (Ollama applies the template, so it always had this; our hardcoded ChatML path was dropping it.)
        if (!messages.Any(m => string.Equals(m.Role, "system", StringComparison.OrdinalIgnoreCase))
            && TryGetDefaultSystemPrompt(model, format, out var defSys))
        {
            var withSys = new List<(string Role, string Content)>(messages.Count + 1) { ("system", defSys) };
            withSys.AddRange(messages);
            messages = withSys; pictures = pictures?.Prepend(0).ToArray();
        }

        // ChatML / Llama3: advertise the tools in the system message (qwen <tools>/<tool_call> convention).
        // The generated text is later scanned by ParseToolCalls.
        if (hasTools)
        {
            var aug = new List<(string Role, string Content)>(messages);
            string? sys = aug.Count > 0 && aug[0].Role == "system" ? aug[0].Content : null;
            string toolSys = BuildToolSystem(format, sys, toolsJson!);
            if (aug.Count > 0 && aug[0].Role == "system") aug[0] = ("system", toolSys);
            else { aug.Insert(0, ("system", toolSys)); pictures = pictures?.Prepend(0).ToArray(); }
            messages = aug;
        }

        switch (format)
        {
            case ChatFormat.Gemma:
                return (BuildGemmaPromptTokens(tok, messages, pictures: pictures),
                        Ids(tok, "<end_of_turn>"));
            case ChatFormat.Llama3:
                return (BuildLlama3PromptTokens(tok, messages),
                        Ids(tok, "<|eot_id|>", "<|eom_id|>"));
            case ChatFormat.ChatML:
            default:
                // thinking=false on a template with the switch (Qwen3's enable_thinking) = its empty reasoning block; until 2026-10-31 the flag reached only gemma4, so
                // Qwen3 reasoned whatever a caller asked
                var template = model.GetMetadataString("tokenizer.chat_template");
                var chatmlIds = BuildChatMLPromptTokens(tok, WithoutPastReasoning(template, messages), emptyThinking: !thinking && HasThinkingSwitch(template), pictures: pictures, openThinking: (thinking || !HasThinkingSwitch(template)) && OpensThinking(template));
                // Most ChatML models are BOS-less (qwen2.5/qwen3/smollm2 begin at <|im_start|>), but some
                // declare their own BOS via add_bos_token (LFM2: add_bos_token=true, <|startoftext|>=1).
                // A missing BOS puts the model OFF its training distribution -> coherent for a token or two
                // then degenerate garbage. Honor the GGUF's own add_bos_token so the prompt matches training.
                // See feedback-missing-bos-looks-like-a-numerical-bug (same trap, production chat path).
                if (AddsBos(model) && tok.BosId >= 0)
                    chatmlIds = Prepend(tok.BosId, chatmlIds);
                return (chatmlIds, Ids(tok, "<|im_end|>"));
        }

        static int[] Ids(SentencePieceTokenizer tok, params string[] markers)
        {
            var list = new List<int>();
            foreach (var m in markers) if (tok.TryGetId(m, out var id)) list.Add(id);
            return list.ToArray();
        }
    }

    private static int[] Prepend(int id, int[] rest)
    {
        var outArr = new int[rest.Length + 1];
        outArr[0] = id;
        System.Array.Copy(rest, 0, outArr, 1, rest.Length);
        return outArr;
    }

    /// <summary>Extract the model's DEFAULT system prompt from its <c>tokenizer.chat_template</c> — the LITERAL
    /// system block the template emits when the conversation has no system message (e.g. SmolLM2's
    /// "You are a helpful AI assistant named SmolLM, trained by Hugging Face"). Returns false if the template has
    /// no such literal default. ChatML: <c>&lt;|im_start|&gt;system\n{TEXT}&lt;|im_end|&gt;</c>; Llama3:
    /// <c>&lt;|start_header_id|&gt;system&lt;|end_header_id|&gt;\n\n{TEXT}&lt;|eot_id|&gt;</c>.</summary>
    internal static bool TryGetDefaultSystemPrompt(GGUF.GGUFModel model, ChatFormat format, out string sys)
    {
        sys = "";
        var t = model.GetMetadataString("tokenizer.chat_template") ?? "";
        if (t.Length == 0) return false;

        var (open, close) = format switch
        {
            ChatFormat.ChatML => ("<|im_start|>system", "<|im_end|>"),
            ChatFormat.Llama3 => ("<|start_header_id|>system<|end_header_id|>", "<|eot_id|>"),
            _ => ("", ""),
        };
        if (open.Length == 0) return false;

        // the first system block: its opening with a blank behind it, up to the next end. (Not a regular expression: a template of many blanks takes one the square of its length.)
        int at = t.IndexOf(open, StringComparison.Ordinal);
        while (at >= 0 && !(at + open.Length < t.Length && char.IsWhiteSpace(t[at + open.Length]))) at = t.IndexOf(open, at + 1, StringComparison.Ordinal);
        if (at < 0) return false;
        at += open.Length;
        int to = t.IndexOf(close, at, StringComparison.Ordinal);
        if (to < 0) return false;
        var text = t[at..to];
        // The template's LITERAL default is pure text; the per-message system block uses Jinja variables. Reject any
        // capture that carries Jinja so we never mistake the message-loop block for a default.
        if (text.Contains("{{") || text.Contains("{%") || text.Contains("message[") || text.Contains("' +") || text.Contains("+ '") || text.Contains("\" +") || text.Contains("+ \""))
            return false;
        sys = text.Trim('\n', '\r', ' ', '\t');
        return sys.Length > 0;
    }

    // ── Tool / function-calling (v2) ─────────────────────────────────────────────────────────────────
    /// <summary>A tool call parsed from a model's generated text. <see cref="ArgumentsJson"/> is the raw JSON
    /// of the arguments (an object), ready to forward as the OpenAI <c>arguments</c> string or the Anthropic
    /// <c>input</c> object.</summary>
    public readonly record struct ParsedToolCall(string Name, string ArgumentsJson);

    /// <summary>Build the system-message content that advertises the available <paramref name="toolsJson"/>
    /// (each already a serialized tool definition) in the model's tool-calling format. ChatML (qwen) uses the
    /// <c>&lt;tools&gt;</c>/<c>&lt;tool_call&gt;</c> convention; other formats reuse it as a reasonable default
    /// until their own tool format is wired.</summary>
    public static string BuildToolSystem(ChatFormat format, string? systemContent, IReadOnlyList<string> toolsJson)
    {
        // Mirror the model's OWN native tool template (qwen2.5 chat_template) as closely as possible — the exact
        // wording drives elicitation. The critical clause is "with NO other text. Do not include any backticks":
        // without it qwen2.5-coder tends to EXPLAIN the call in prose (and even write the function as code)
        // instead of emitting the tool-call JSON. Each tool entry is forwarded verbatim — the client already
        // sends the full {"type":"function","function":{…}} object the template expects.
        var sb = new System.Text.StringBuilder();
        if (!string.IsNullOrWhiteSpace(systemContent)) { sb.Append(systemContent); sb.Append('\n'); }
        sb.Append("\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n");
        sb.Append("You are provided with function signatures within <tools></tools>:\n<tools>");
        foreach (var t in toolsJson) { sb.Append('\n'); sb.Append(t); }
        sb.Append("\n</tools>\n\nFor each function call, return a json object with function name and arguments ");
        sb.Append("within <tool_call></tool_call> with NO other text. Do not include any backticks or ```json.\n");
        sb.Append("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        return sb.ToString();
    }

    /// <summary>
    /// Parses a tool call's JSON the way small models write it: strings with a real line end or tab in them (<see cref="MendStrings"/>), a trailing comma before a closing brace (<c>"material": "", }}</c>, llama3.1:8b) is allowed, and a call cut short by its own
    /// closing tag with braces left open (<c>{"name": "build_shape", "arguments": {"shape": "castle"} &lt;/tool_call&gt;</c>, ministral-3:8b) is closed first. Null when it still is not JSON.
    /// </summary>
    internal static System.Text.Json.JsonDocument? ParseLenient(string json)
    {
        var options = new System.Text.Json.JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = System.Text.Json.JsonCommentHandling.Skip };
        try { return System.Text.Json.JsonDocument.Parse(json, options); }
        catch (System.Text.Json.JsonException) { }
        var mended = MendStrings(json);
        if (mended != json)
            try { return System.Text.Json.JsonDocument.Parse(mended, options); }
            catch (System.Text.Json.JsonException) { }
        var repaired = CloseOpenJson(mended);
        if (repaired == mended) return null;
        try { return System.Text.Json.JsonDocument.Parse(repaired, options); }
        catch (System.Text.Json.JsonException) { return null; }
    }

    /// <summary>Adds the closing quote, brackets and braces a JSON text left open (string-aware); the text unchanged when nothing is open.</summary>
    public static string CloseOpenJson(string json)
    {
        var stack = new Stack<char>();
        bool inStr = false, esc = false;
        foreach (var ch in json)
        {
            if (inStr)
            {
                if (esc) esc = false;
                else if (ch == '\\') esc = true;
                else if (ch == '"') inStr = false;
                continue;
            }
            switch (ch)
            {
                case '"': inStr = true; break;
                case '{': stack.Push('}'); break;
                case '[': stack.Push(']'); break;
                case '}' or ']': if (stack.Count > 0) stack.Pop(); break;
            }
        }
        if (!inStr && stack.Count == 0) return json;
        var sb = new System.Text.StringBuilder(json);
        if (inStr) sb.Append('"');
        while (stack.Count > 0) sb.Append(stack.Pop());
        return sb.ToString();
    }

    /// <summary>Remove markdown code fences (<c>```json … ```</c> / <c>``` … ```</c>), keeping inner content, so a
    /// fenced tool-call JSON is still parseable. No-op when the text has no fences.</summary>
    internal static string StripCodeFences(string text)
    {
        if (text.IndexOf("```", StringComparison.Ordinal) < 0) return text;
        var sb = new System.Text.StringBuilder(text.Length);
        int i = 0, nl = 0;
        while (i < text.Length)
        {
            int f = text.IndexOf("```", i, StringComparison.Ordinal);
            if (f < 0) { sb.Append(text, i, text.Length - i); break; }
            sb.Append(text, i, f - i);
            if (nl >= 0 && nl < f + 3) nl = text.IndexOf('\n', f + 3);                 // skip an optional language tag on the fence line
            int afterFence = nl < 0 ? f + 3 : nl + 1;
            int closeFence = text.IndexOf("```", afterFence, StringComparison.Ordinal);
            if (closeFence < 0) { sb.Append(text, afterFence, text.Length - afterFence); break; }
            sb.Append(text, afterFence, closeFence - afterFence);
            i = closeFence + 3;
        }
        return sb.ToString();
    }

    // ── gemma4 native tool-call parsing ──────────────────────────────────────────────────────────────
    private const int MostGemmaDepth = 60;         // what System.Text.Json reads again afterwards goes to 64
    private const string Gemma4Quote = "<|\"|>";   // gemma4's string-quote control token

    /// <summary>Extract gemma4 tool calls from generated text. Each is
    /// <c>&lt;|tool_call&gt;call:NAME{key:&lt;|"|&gt;val&lt;|"|&gt;,key:bare,…}&lt;tool_call|&gt;</c>; the args
    /// DSL is converted to a JSON object string so the result matches the ChatML path's shape.</summary>
    internal static void ParseGemma4ToolCalls(string text, List<ParsedToolCall> calls, bool wholeOnly = false)
    {
        const string open = "<|tool_call>call:";
        int i = 0;
        while (true)
        {
            int s = text.IndexOf(open, i, StringComparison.Ordinal);
            if (s < 0) break;
            int ns = s + open.Length;
            int brace = text.IndexOf('{', ns);
            if (brace < 0) break;
            string name = text.Substring(ns, brace - ns).Trim();
            var (json, next, whole) = ParseGemmaObject(text, brace);
            if (json != null && name.Length > 0 && (whole || !wholeOnly)) calls.Add(new ParsedToolCall(name, json));
            i = next > s ? next : ns;
        }
    }

    /// <summary>Parse a gemma DSL object starting at <c>text[pos]=='{'</c> into a JSON object string.
    /// Returns the JSON, the index just past the matching <c>}</c>, and whether there is one.</summary>
    private static (string?, int, bool) ParseGemmaObject(string t, int pos, int depth = 0)
    {
        if (pos >= t.Length || t[pos] != '{') return (null, pos, false);
        var sb = new System.Text.StringBuilder("{");
        int i = pos + 1;
        bool first = true;
        while (i < t.Length && t[i] != '}')
        {
            while (i < t.Length && (char.IsWhiteSpace(t[i]) || t[i] == ',')) i++;
            if (i >= t.Length || t[i] == '}') break;
            int colon = t.IndexOf(':', i);
            if (colon < 0) break;
            string key = t.Substring(i, colon - i).Trim();
            i = colon + 1;
            var (vjson, vnext) = ParseGemmaValue(t, i, depth + 1);
            i = vnext;
            if (key.Length == 0) continue;
            if (!first) sb.Append(',');
            first = false;
            sb.Append(MLJson.Serialize<string>(key)).Append(':').Append(vjson);
        }
        bool whole = i < t.Length && t[i] == '}'; if (whole) i++;
        sb.Append('}');
        return (sb.ToString(), i, whole);
    }

    /// <summary>Parse a single gemma DSL value (object / array / <c>&lt;|"|&gt;</c>-quoted string / bare
    /// number|bool|null) into a JSON value string. Returns the JSON and the index past the value.</summary>
    private static (string, int) ParseGemmaValue(string t, int i, int depth)
    {
        if (depth > MostGemmaDepth) return ("null", t.Length);       // no arguments anybody asked for; each level costs a call, and a full stack ends the process
        while (i < t.Length && char.IsWhiteSpace(t[i])) i++;
        if (i < t.Length && t[i] == '{') { var (o, n, _) = ParseGemmaObject(t, i, depth); return (o ?? "{}", n); }
        if (i < t.Length && t[i] == '[')
        {
            var sb = new System.Text.StringBuilder("[");
            i++; bool first = true;
            while (i < t.Length && t[i] != ']')
            {
                while (i < t.Length && (char.IsWhiteSpace(t[i]) || t[i] == ',')) i++;
                if (i >= t.Length || t[i] is ']' or '}') break;       // a list the model forgot to close ends with the object around it
                var (v, n) = ParseGemmaValue(t, i, depth + 1);
                if (!first) sb.Append(','); first = false;
                sb.Append(v); i = n;
            }
            if (i < t.Length && t[i] == ']') i++;
            sb.Append(']');
            return (sb.ToString(), i);
        }
        int q = Gemma4Quote.Length;
        if (i + q <= t.Length && string.CompareOrdinal(t, i, Gemma4Quote, 0, q) == 0)
        {
            int start = i + q;
            int end = t.IndexOf(Gemma4Quote, start, StringComparison.Ordinal);
            if (end < 0) end = t.Length;
            string raw = t.Substring(start, end - start);
            return (MLJson.Serialize<string>(raw), end < t.Length ? end + q : end);
        }
        // bareword: number / true / false / null (else fall back to a JSON string)
        int j = i;
        while (j < t.Length && t[j] != ',' && t[j] != '}' && t[j] != ']') j++;
        string w = t.Substring(i, j - i).Trim();
        if (w == "true" || w == "false" || w == "null") return (w, j);
        if (double.TryParse(w, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out _)) return (w, j);
        return (MLJson.Serialize<string>(w), j);
    }
}
