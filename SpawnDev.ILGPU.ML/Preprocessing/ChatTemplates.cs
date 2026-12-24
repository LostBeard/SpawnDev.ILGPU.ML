namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// Chat message templates for instruct-tuned LLMs.
/// Each model family uses a different prompt format — using the wrong format
/// produces garbage output even from a correct model.
/// </summary>
public static class ChatTemplates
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

    /// <summary>
    /// Build a gemma4 chat prompt as TOKEN IDS (not a string). gemma4's turn structure uses CONTROL
    /// tokens — <c>&lt;bos&gt;</c>, turn-open <c>&lt;|turn&gt;</c>, turn-close <c>&lt;turn|&gt;</c>, and the
    /// thinking toggle <c>&lt;|think|&gt;</c> — which must be emitted as SINGLE vocab ids, not as their
    /// literal text run through sub-word tokenization. From the model's <c>tokenizer.chat_template</c>:
    /// <code>
    /// &lt;bos&gt; &lt;|turn&gt;system\n &lt;|think|&gt;\n &lt;turn|&gt;\n  &lt;|turn&gt;user\n{prompt}&lt;turn|&gt;\n  &lt;|turn&gt;model\n
    /// </code>
    /// The <c>&lt;|think|&gt;</c> at the top of the first system turn arms the thinking model; pass
    /// <paramref name="thinking"/>=false to omit it. NOT gemma2/3 (those use <c>&lt;start_of_turn&gt;</c>).
    /// Returns the prompt ids ready to feed to the decode loop; generation appends from there and stops
    /// on the turn-close token (<c>&lt;turn|&gt;</c>).
    /// </summary>
    /// <param name="tok">A gemma4 SentencePiece tokenizer (control-token ids resolved via TryGetId).</param>
    /// <param name="systemPrompt">Optional system text placed in the system turn (after the think toggle).</param>
    /// <param name="userMessage">The user prompt.</param>
    /// <param name="thinking">Emit the <c>&lt;|think|&gt;</c> toggle (default true — gemma4 is a thinking model).</param>
    public static int[] BuildGemma4PromptTokens(SentencePieceTokenizer tok, string? systemPrompt, string userMessage, bool thinking = true)
    {
        int Id(string s) => tok.TryGetId(s, out var v) ? v
            : throw new InvalidOperationException($"gemma4 control token '{s}' not found in the tokenizer vocab — is this actually a gemma4 model?");
        int bos = tok.TryGetId("<bos>", out var b) ? b : -1;
        int turnO = Id("<|turn>"), turnC = Id("<turn|>");

        var ids = new List<int>();
        if (bos >= 0) ids.Add(bos);
        // System turn (carries the thinking toggle + optional system text).
        ids.Add(turnO); ids.AddRange(tok.Encode("system\n"));
        if (thinking) ids.Add(Id("<|think|>"));
        if (!string.IsNullOrWhiteSpace(systemPrompt)) ids.AddRange(tok.Encode(systemPrompt));
        ids.AddRange(tok.Encode("\n")); ids.Add(turnC); ids.AddRange(tok.Encode("\n"));
        // User turn.
        ids.Add(turnO); ids.AddRange(tok.Encode("user\n" + userMessage)); ids.Add(turnC); ids.AddRange(tok.Encode("\n"));
        // Generation prompt — model turn left open for the assistant to complete.
        ids.Add(turnO); ids.AddRange(tok.Encode("model\n"));
        return ids.ToArray();
    }

    /// <summary>The gemma4 turn-close control token id (<c>&lt;turn|&gt;</c>) — the stop token for a
    /// gemma4 generation loop. -1 if absent.</summary>
    public static int Gemma4TurnCloseId(SentencePieceTokenizer tok) => tok.TryGetId("<turn|>", out var v) ? v : -1;

    // ── General multi-turn chat-prompt building (token-level, control tokens as single ids) ──────────
    // Maps an OpenAI/Ollama/Anthropic messages[] list to the model's prompt format. We DETECT the format
    // from the model's own tokenizer.chat_template (ChatML / Llama3 / gemma4), and emit the structural
    // markers (<|im_start|>, <|eot_id|>, …) as SINGLE vocab ids when present (else as encoded text), so
    // greedy sub-word matching can't fracture them. (v1: text only — tool_call branches of the templates
    // are phase 2. Full Jinja2-from-GGUF rendering is the tracked generalization beyond these families.)

    /// <summary>The chat prompt format detected for a model.</summary>
    public enum ChatFormat
    {
        /// <summary>Unknown / unsupported — caller should fall back (we use ChatML best-effort).</summary>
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
    }

    /// <summary>Detect the chat format from the model's GGUF <c>tokenizer.chat_template</c> + architecture.</summary>
    public static ChatFormat DetectChatFormat(GGUF.GGUFModel model)
    {
        var t = model.GetMetadataString("tokenizer.chat_template") ?? "";
        var arch = model.Architecture ?? "";
        if (arch.StartsWith("gemma4") || t.Contains("<|turn>") || t.Contains("<turn|>"))
            return ChatFormat.Gemma4;
        // gemma / gemma2 / gemma3 use the <start_of_turn> template (NOT ChatML — they have no <|im_start|>, so a
        // ChatML prompt byte-splits into garbage). Detect by the template or the (non-gemma4) gemma architecture.
        if (t.Contains("<start_of_turn>") || arch.StartsWith("gemma"))
            return ChatFormat.Gemma;
        if (t.Contains("<|im_start|>") && t.Contains("Reasoning effort is set to ")) return ChatFormat.Qwen4;
        if (t.Contains("<|im_start|>")) return ChatFormat.ChatML;
        if (t.Contains("<|start_header_id|>")) return ChatFormat.Llama3;
        return ChatFormat.Unknown;
    }

    /// <summary>
    /// Where the states of a recurrent model are worth keeping while a prompt is read, so that a later prompt can go on from there (as the number of tokens before the place): behind the leading system turns, with which the next
    /// conversation begins as well, and as far as this conversation's next prompt is sure to repeat this one. That is all of it where a template writes an earlier answer behind the very tokens the prompt ended with (Qwen4 with and
    /// without reasoning, plain ChatML), and up to the reasoning block where earlier turns are written without one (Qwen3.5). 0: no such place. It looks at the tokens only, so it holds for prompts built elsewhere too.
    /// </summary>
    internal static (int System, int Prompt) PlacesToGoOn(SentencePieceTokenizer tok, ChatFormat format, IReadOnlyList<int> ids)
    {
        if (format is not (ChatFormat.ChatML or ChatFormat.Qwen4) || !tok.TryGetId("<|im_start|>", out int turn)) return (0, ids.Count);
        int systemRole = tok.Encode("system\n")[0], developerRole = tok.Encode("developer\n")[0], system = 0, last = -1;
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
        else ids.AddRange(tok.Encode(marker));               // fallback: encode the literal text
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
                ids.AddRange(tok.Encode("user\n"));
                for (int i = 0; i < shown; i++) { EmitMarker(ids, tok, "<|vision_start|>"); EmitMarker(ids, tok, "<|image_pad|>"); EmitMarker(ids, tok, "<|vision_end|>"); }
                ids.AddRange(tok.Encode(content));
            }
            else ids.AddRange(tok.Encode($"{role}\n{content}"));
            EmitMarker(ids, tok, "<|im_end|>");
            ids.AddRange(tok.Encode("\n"));
        }
        if (addGenerationPrompt) { EmitMarker(ids, tok, "<|im_start|>"); ids.AddRange(tok.Encode("assistant\n")); }
        if (addGenerationPrompt && openThinking) { EmitMarker(ids, tok, "<think>"); ids.AddRange(tok.Encode("\n")); }
        if (addGenerationPrompt && emptyThinking)
        {
            EmitMarker(ids, tok, "<think>"); ids.AddRange(tok.Encode("\n\n"));
            EmitMarker(ids, tok, "</think>"); ids.AddRange(tok.Encode("\n\n"));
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
        void Text(string text) => ids.AddRange(tok.Encode(text));   // data: a "<think>" written in a message stays text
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

    private static void AppendPythonString(System.Text.StringBuilder sb, string s)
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
    public static int[] BuildGemmaPromptTokens(SentencePieceTokenizer tok,
        IReadOnlyList<(string Role, string Content)> messages, bool addGenerationPrompt = true)
    {
        var ids = new List<int>();
        EmitMarker(ids, tok, "<bos>");
        string? pendingSystem = null;
        foreach (var (role, content) in messages)
        {
            if (role == "system") { pendingSystem = pendingSystem == null ? content : pendingSystem + "\n\n" + content; continue; }
            string gemmaRole = role == "assistant" ? "model" : "user";
            string text = content;
            if (gemmaRole == "user" && pendingSystem != null) { text = pendingSystem + "\n\n" + content; pendingSystem = null; }
            EmitMarker(ids, tok, "<start_of_turn>");
            ids.AddRange(tok.Encode($"{gemmaRole}\n{text}"));
            EmitMarker(ids, tok, "<end_of_turn>");
            ids.AddRange(tok.Encode("\n"));
        }
        if (addGenerationPrompt) { EmitMarker(ids, tok, "<start_of_turn>"); ids.AddRange(tok.Encode("model\n")); }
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
            ids.AddRange(tok.Encode(role));
            EmitMarker(ids, tok, "<|end_header_id|>");
            ids.AddRange(tok.Encode("\n\n" + content));
            EmitMarker(ids, tok, "<|eot_id|>");
        }
        if (addGenerationPrompt)
        {
            EmitMarker(ids, tok, "<|start_header_id|>");
            ids.AddRange(tok.Encode("assistant"));
            EmitMarker(ids, tok, "<|end_header_id|>");
            ids.AddRange(tok.Encode("\n\n"));
        }
        return ids.ToArray();
    }

    /// <summary>Build gemma4 prompt token ids for a multi-turn conversation (per-turn
    /// <c>&lt;|turn&gt;role\ncontent&lt;turn|&gt;\n</c>; the thinking toggle arms the first turn).</summary>
    public static int[] BuildGemma4MultiTurnPromptTokens(SentencePieceTokenizer tok,
        IReadOnlyList<(string Role, string Content)> messages, bool thinking = true, bool addGenerationPrompt = true,
        IReadOnlyList<string>? toolsJson = null)
    {
        int Id(string s) => tok.TryGetId(s, out var v) ? v : -1;
        int bos = Id("<bos>"), turnO = Id("<|turn>"), turnC = Id("<turn|>"), think = Id("<|think|>");
        var ids = new List<int>();
        if (bos >= 0) ids.Add(bos);
        bool armed = false;
        int startIdx = 0;

        // Native gemma4 tool injection. gemma4 does NOT use the ChatML <tools>/<tool_call> convention — it
        // expects tool signatures inside a leading system turn as <|tool>declaration:NAME{…}<tool|> blocks
        // (its own DSL, with <|"|> as the string-quote control token), and it EMITS calls as
        // <|tool_call>call:NAME{…}<tool_call|>. We build that system turn up front; the thinking toggle is
        // armed here so the message loop doesn't double-emit it. (No tools → identical to prior behavior.)
        if (toolsJson != null && toolsJson.Count > 0)
        {
            if (turnO >= 0) ids.Add(turnO);
            ids.AddRange(tok.Encode("system\n"));
            if (thinking && think >= 0) { ids.Add(think); ids.AddRange(tok.Encode("\n")); armed = true; }
            if (messages.Count > 0 && (messages[0].Role == "system" || messages[0].Role == "developer"))
            {
                ids.AddRange(tok.Encode(messages[0].Content.Trim()));
                startIdx = 1;
            }
            foreach (var t in toolsJson)
            {
                EmitMarker(ids, tok, "<|tool>");
                EmitGemma4ToolDecl(ids, tok, t);
                EmitMarker(ids, tok, "<tool|>");
            }
            if (turnC >= 0) ids.Add(turnC);
            ids.AddRange(tok.Encode("\n"));
        }

        for (int mi = startIdx; mi < messages.Count; mi++)
        {
            var (role, content) = messages[mi];
            if (turnO >= 0) ids.Add(turnO);
            ids.AddRange(tok.Encode($"{role}\n"));
            if (!armed && thinking && think >= 0) { ids.Add(think); armed = true; }
            ids.AddRange(tok.Encode(content));
            ids.AddRange(tok.Encode("\n"));
            if (turnC >= 0) ids.Add(turnC);
            ids.AddRange(tok.Encode("\n"));
        }
        if (addGenerationPrompt) { if (turnO >= 0) ids.Add(turnO); ids.AddRange(tok.Encode("model\n")); }
        return ids.ToArray();
    }

    /// <summary>Emit one tool's gemma4 <c>declaration:NAME{…}</c> DSL (a port of the model's
    /// <c>format_function_declaration</c> Jinja macro). <paramref name="toolJson"/> is the full
    /// <c>{"type":"function","function":{name,description,parameters}}</c> object the client sent. String
    /// literals are wrapped in the <c>&lt;|"|&gt;</c> quote token. Covers the common scalar-parameter shape
    /// (string/number/boolean/integer); nested object/array params fall back to their bare type name.</summary>
    private static void EmitGemma4ToolDecl(List<int> ids, SentencePieceTokenizer tok, string toolJson)
    {
        void Txt(string s) { if (!string.IsNullOrEmpty(s)) ids.AddRange(tok.Encode(s)); }
        void Quote(string s) { EmitMarker(ids, tok, "<|\"|>"); if (!string.IsNullOrEmpty(s)) ids.AddRange(tok.Encode(s)); EmitMarker(ids, tok, "<|\"|>"); }

        System.Text.Json.JsonElement fn;
        System.Text.Json.JsonDocument? doc = null;
        try
        {
            doc = System.Text.Json.JsonDocument.Parse(toolJson);
            var root = doc.RootElement;
            fn = root.TryGetProperty("function", out var f) ? f : root;
        }
        catch { doc?.Dispose(); return; }

        using (doc)
        {
            string name = fn.TryGetProperty("name", out var n) ? n.GetString() ?? "" : "";
            string desc = fn.TryGetProperty("description", out var d) ? d.GetString() ?? "" : "";
            Txt("declaration:" + name + "{description:");
            Quote(desc);
            if (fn.TryGetProperty("parameters", out var p) && p.ValueKind == System.Text.Json.JsonValueKind.Object)
            {
                Txt(",parameters:{");
                if (p.TryGetProperty("properties", out var props) && props.ValueKind == System.Text.Json.JsonValueKind.Object)
                {
                    var keys = new List<string>();
                    foreach (var pr in props.EnumerateObject()) keys.Add(pr.Name);
                    if (keys.Count > 0)
                    {
                        keys.Sort(StringComparer.Ordinal);   // gemma renders properties in dictsort order
                        Txt("properties:{");
                        for (int i = 0; i < keys.Count; i++)
                        {
                            var pv = props.GetProperty(keys[i]);
                            Txt(keys[i] + ":{");
                            bool comma = false;
                            if (pv.TryGetProperty("description", out var pd) && pd.ValueKind == System.Text.Json.JsonValueKind.String)
                            { Txt("description:"); Quote(pd.GetString() ?? ""); comma = true; }
                            if (comma) Txt(",");
                            string pt = pv.TryGetProperty("type", out var ptv) && ptv.ValueKind == System.Text.Json.JsonValueKind.String ? ptv.GetString() ?? "string" : "string";
                            Txt("type:"); Quote(pt.ToUpperInvariant()); Txt("}");
                            if (i < keys.Count - 1) Txt(",");
                        }
                        Txt("},");
                    }
                }
                if (p.TryGetProperty("required", out var req) && req.ValueKind == System.Text.Json.JsonValueKind.Array && req.GetArrayLength() > 0)
                {
                    Txt("required:[");
                    int ri = 0, rc = req.GetArrayLength();
                    foreach (var r in req.EnumerateArray()) { Quote(r.GetString() ?? ""); if (++ri < rc) Txt(","); }
                    Txt("],");
                }
                string ptype = p.TryGetProperty("type", out var ptt) && ptt.ValueKind == System.Text.Json.JsonValueKind.String ? ptt.GetString() ?? "object" : "object";
                Txt("type:"); Quote(ptype.ToUpperInvariant()); Txt("}");
            }
            Txt("}");
        }
    }

    /// <summary>
    /// Build the prompt token ids for a multi-turn conversation in the model's own format, plus the stop
    /// token id(s) that end an assistant turn for that format. Dispatches on <see cref="DetectChatFormat"/>;
    /// unknown formats fall back to ChatML (the most common). The returned stop ids should be added to the
    /// generator's stop set alongside EOS.
    /// </summary>
    /// <param name="pictures">How many pictures stand before the text of each message, or null. For models that take them (<see cref="GGUF.GGUFGraphBuilder.TakesPictures"/>); each is one <c>&lt;|image_pad|&gt;</c>.</param>
    public static (int[] PromptIds, int[] StopTokenIds) BuildChatPrompt(GGUF.GGUFModel model,
        SentencePieceTokenizer tok, IReadOnlyList<(string Role, string Content)> messages, bool thinking = true,
        IReadOnlyList<string>? toolsJson = null, IReadOnlyList<int>? pictures = null)
    {
        var format = DetectChatFormat(model);
        if (pictures != null && pictures.Count != messages.Count) throw new ArgumentException($"{messages.Count} messages, picture counts for {pictures.Count}", nameof(pictures));
        if (pictures?.Any(n => n > 0) != true) pictures = null;
        else if (!GGUF.GGUFGraphBuilder.TakesPictures(model)) throw new NotSupportedException($"{model.Architecture}: this model takes no pictures here");
        bool hasTools = toolsJson != null && toolsJson.Count > 0;

        // gemma4 injects tools at the TOKEN level in its own declaration DSL (see
        // BuildGemma4MultiTurnPromptTokens) — NOT the ChatML system-message convention — so route it before
        // the BuildToolSystem injection below. Disable thinking when tools are present: gemma4's verbose
        // <|channel>thought reasoning bloats the output and can truncate a long tool call before its closing
        // args (dropping required params), so a tool turn must emit the call directly and compactly.
        if (format == ChatFormat.Gemma4)
            return (BuildGemma4MultiTurnPromptTokens(tok, messages, thinking && !hasTools, toolsJson: hasTools ? toolsJson : null),
                    Ids(tok, "<turn|>"));
        if (format == ChatFormat.Qwen4)   // its own first system turn and tool section: nothing below applies
            return (BuildQwen4PromptTokens(tok, messages, thinking, hasTools ? toolsJson : null, pictures: pictures), Ids(tok, "<|im_end|>"));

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
                return (BuildGemmaPromptTokens(tok, messages),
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
                if (ModelAddsBos(model) && tok.BosId >= 0)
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

    /// <summary>True when the GGUF declares <c>tokenizer.ggml.add_bos_token = true</c> (the model was trained
    /// with its BOS prepended). Stored as a bool in the metadata dict; absent -> false (BOS-less, the ChatML
    /// default). Used to conditionally prepend the BOS on the ChatML path (LFM2 needs it, qwen does not).</summary>
    private static bool ModelAddsBos(GGUF.GGUFModel model)
        => model.Metadata.TryGetValue("tokenizer.ggml.add_bos_token", out var v)
           && v is not null && Convert.ToBoolean(v);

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
    private static bool TryGetDefaultSystemPrompt(GGUF.GGUFModel model, ChatFormat format, out string sys)
    {
        sys = "";
        var t = model.GetMetadataString("tokenizer.chat_template") ?? "";
        if (t.Length == 0) return false;

        var pattern = format switch
        {
            ChatFormat.ChatML => @"<\|im_start\|>system\s+(.*?)<\|im_end\|>",
            ChatFormat.Llama3 => @"<\|start_header_id\|>system<\|end_header_id\|>\s+(.*?)<\|eot_id\|>",
            _ => null,
        };
        if (pattern == null) return false;

        var m = System.Text.RegularExpressions.Regex.Match(t, pattern, System.Text.RegularExpressions.RegexOptions.Singleline);
        if (!m.Success) return false;
        var text = m.Groups[1].Value;
        // The template's LITERAL default is pure text; the per-message system block uses Jinja variables. Reject any
        // capture that carries Jinja so we never mistake the message-loop block for a default.
        if (text.Contains("{{") || text.Contains("{%") || text.Contains("message[") || text.Contains("' +") || text.Contains("+ '"))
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

    /// <summary>Extract tool calls from generated text. Handles the <c>&lt;tool_call&gt;{json}&lt;/tool_call&gt;</c>
    /// convention (ChatML/qwen, and the default used by <see cref="BuildToolSystem"/>). Malformed blocks are
    /// skipped. Returns an empty list when the model produced plain text.</summary>
    public static List<ParsedToolCall> ParseToolCalls(string text) => ParseToolCalls(text, null);

    /// <summary><see cref="ParseToolCalls(string)"/> with the tools that were offered: the XML-style calls of Qwen3.5 / Qwen4 write every value as
    /// plain text, so the parameter's declared type says whether <c>12</c> is a number or a string.</summary>
    public static List<ParsedToolCall> ParseToolCalls(string text, IReadOnlyList<string>? toolsJson)
    {
        var calls = new List<ParsedToolCall>();

        // gemma4 native emission: <|tool_call>call:NAME{key:<|"|>val<|"|>,…}<tool_call|> — its own DSL, not
        // JSON or the ChatML <tool_call> convention. Handle it first when present.
        if (text.Contains("<|tool_call>call:", StringComparison.Ordinal))
        {
            ParseGemma4ToolCalls(text, calls);
            if (calls.Count > 0) return calls;
        }

        const string open = "<tool_call>", close = "</tool_call>";
        int i = 0;
        while (true)
        {
            int s = text.IndexOf(open, i, StringComparison.Ordinal);
            if (s < 0) break;
            int e = text.IndexOf(close, s + open.Length, StringComparison.Ordinal);
            if (e < 0) break;
            var block = text.Substring(s + open.Length, e - s - open.Length).Trim();
            if (block.StartsWith("<function=", StringComparison.Ordinal)) TryAddXmlToolCall(block, toolsJson, calls);
            else TryAddToolCall(block, calls);
            i = e + close.Length;
        }

        // Fallback: the model emitted the call(s) as BARE JSON with no <tool_call> wrapper. qwen2.5-coder does
        // this frequently even under its OWN native template (verified against Ollama: tool call lands in
        // message.content, message.tool_calls is null). ParseToolCalls is only invoked in a tool-calling
        // context (callers pass tools), so scanning for {"name","arguments"} objects here is safe and lets us
        // return STRUCTURED tool_calls where Ollama leaks raw text. Strip markdown fences, then take each
        // balanced top-level JSON object that looks like a call.
        if (calls.Count == 0)
            foreach (var obj in ExtractTopLevelJsonObjects(StripCodeFences(text)))
                TryAddToolCall(obj, calls);

        // Fallback: Llama 3.x's PYTHONIC form, `come_here(player='Aubri')` or `[a(x=1), b()]`, which llama3.1:8b
        // emits as plain text now and then (measured 2026-10-11 in Vertex: the call was spoken, nothing ran).
        // Only when the WHOLE reply is nothing but such calls, so prose with parentheses is never taken for one.
        if (calls.Count == 0)
            TryParsePythonicCalls(StripCodeFences(text), calls);

        return calls;
    }

    /// <summary>True when the whole text is Llama-style pythonic tool calls (and nothing else) - then a reply has
    /// no natural-language part to show or speak once the calls are taken out.</summary>
    public static bool IsOnlyPythonicCalls(string text)
    {
        var calls = new List<ParsedToolCall>();
        TryParsePythonicCalls(StripCodeFences(text), calls);
        return calls.Count > 0;
    }

    /// <summary>
    /// Parse a reply that is ONLY pythonic calls: optional <c>[ ]</c> around comma-separated <c>name(k=v, ...)</c>,
    /// values being quoted strings, numbers, True/False/true/false or None. Anything else (prose, an unknown value
    /// form) adds nothing.
    /// </summary>
    private static void TryParsePythonicCalls(string text, List<ParsedToolCall> calls)
    {
        var s = text.Trim();
        if (s.StartsWith("<|python_tag|>", StringComparison.Ordinal)) s = s["<|python_tag|>".Length..].Trim();
        if (s.StartsWith('[') && s.EndsWith(']')) s = s[1..^1].Trim();
        if (s.Length == 0) return;
        var found = new List<ParsedToolCall>();
        int i = 0;
        while (i < s.Length)
        {
            // name
            int n0 = i;
            while (i < s.Length && (char.IsLetterOrDigit(s[i]) || s[i] is '_' or '.')) i++;
            if (i == n0 || !char.IsLetter(s[n0]) && s[n0] != '_') return;
            string name = s[n0..i];
            if (i >= s.Length || s[i] != '(') return;
            i++;
            var args = new System.Text.Json.Nodes.JsonObject();
            while (true)
            {
                while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
                if (i < s.Length && s[i] == ')') { i++; break; }
                int k0 = i;
                while (i < s.Length && (char.IsLetterOrDigit(s[i]) || s[i] == '_')) i++;
                if (i == k0) return;
                string key = s[k0..i];
                while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
                if (i >= s.Length || s[i] != '=') return;
                i++;
                while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
                if (i >= s.Length) return;
                System.Text.Json.Nodes.JsonNode? value;
                if (s[i] is '\'' or '"')
                {
                    char q = s[i++];
                    var sb = new System.Text.StringBuilder();
                    while (i < s.Length && s[i] != q)
                    {
                        if (s[i] == '\\' && i + 1 < s.Length) { sb.Append(s[i + 1]); i += 2; continue; }
                        sb.Append(s[i++]);
                    }
                    if (i >= s.Length) return;
                    i++;
                    value = System.Text.Json.Nodes.JsonValue.Create(sb.ToString());
                }
                else
                {
                    int v0 = i;
                    while (i < s.Length && s[i] is not (',' or ')') && !char.IsWhiteSpace(s[i])) i++;
                    var raw = s[v0..i];
                    if (raw is "True" or "true") value = System.Text.Json.Nodes.JsonValue.Create(true);
                    else if (raw is "False" or "false") value = System.Text.Json.Nodes.JsonValue.Create(false);
                    else if (raw is "None" or "null") value = null;
                    else if (long.TryParse(raw, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var l)) value = System.Text.Json.Nodes.JsonValue.Create(l);
                    else if (double.TryParse(raw, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var d)) value = System.Text.Json.Nodes.JsonValue.Create(d);
                    else return;
                }
                args[key] = value;
                while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
                if (i < s.Length && s[i] == ',') { i++; continue; }
                if (i < s.Length && s[i] == ')') { i++; break; }
                return;
            }
            found.Add(new ParsedToolCall(name, args.ToJsonString()));
            while (i < s.Length && (char.IsWhiteSpace(s[i]) || s[i] is ',' or ';')) i++;
        }
        calls.AddRange(found);
    }

    /// <summary>Parse one JSON object as a <c>{"name","arguments"}</c> tool call and append it if valid.
    /// Requires a non-empty string <c>name</c>; accepts <c>arguments</c> or <c>parameters</c> as the args object
    /// (defaults to <c>{}</c>). Malformed/non-matching JSON is silently skipped.</summary>
    // <function=name>\n<parameter=key>\nvalue\n</parameter>\n...</function> (Qwen3.5 / Qwen4 templates). One newline on each side of a value belongs
    // to the format. A parameter declared as a string stays text; any other takes its JSON value when it is one, else text.
    private static void TryAddXmlToolCall(string block, IReadOnlyList<string>? toolsJson, List<ParsedToolCall> calls)
    {
        int nameEnd = block.IndexOf('>');
        if (nameEnd < 0) return;
        string name = block["<function=".Length..nameEnd].Trim();
        if (name.Length == 0) return;
        var args = new System.Text.StringBuilder("{");
        const string open = "<parameter=", close = "</parameter>";
        for (int i = nameEnd + 1; ;)
        {
            int s = block.IndexOf(open, i, StringComparison.Ordinal);
            if (s < 0) break;
            int k = block.IndexOf('>', s);
            int e = k < 0 ? -1 : block.IndexOf(close, k, StringComparison.Ordinal);
            if (e < 0) return;   // cut short: not a call to run
            string key = block[(s + open.Length)..k].Trim(), value = block[(k + 1)..e];
            if (value.StartsWith('\n')) value = value[1..];
            if (value.EndsWith('\n')) value = value[..^1];
            string? json = null;
            if (!IsDeclaredString(toolsJson, name, key))
                try { using var doc = System.Text.Json.JsonDocument.Parse(value); json = doc.RootElement.GetRawText(); }
                catch (System.Text.Json.JsonException) { }
            if (args.Length > 1) args.Append(", ");
            AppendPythonString(args, key); args.Append(": ");
            if (json != null) args.Append(json); else AppendPythonString(args, value);
            i = e + close.Length;
        }
        calls.Add(new ParsedToolCall(name, args.Append('}').ToString()));
    }

    private static bool IsDeclaredString(IReadOnlyList<string>? toolsJson, string function, string parameter)
    {
        if (toolsJson == null) return false;
        foreach (var t in toolsJson)
            try
            {
                using var doc = System.Text.Json.JsonDocument.Parse(t);
                var f = doc.RootElement.TryGetProperty("function", out var inner) ? inner : doc.RootElement;
                if (f.TryGetProperty("name", out var n) && n.GetString() == function && f.TryGetProperty("parameters", out var ps) && ps.TryGetProperty("properties", out var props)
                    && props.TryGetProperty(parameter, out var p) && p.TryGetProperty("type", out var type))
                    return type.ValueKind == System.Text.Json.JsonValueKind.String && type.GetString() == "string";
            }
            catch (Exception ex) when (ex is System.Text.Json.JsonException or InvalidOperationException) { }
        return false;
    }

    private static void TryAddToolCall(string json, List<ParsedToolCall> calls)
    {
        try
        {
            using var doc = ParseLenient(json);
            if (doc == null) return;
            var root = doc.RootElement;
            if (root.ValueKind != System.Text.Json.JsonValueKind.Object) return;
            string name = root.TryGetProperty("name", out var n) && n.ValueKind == System.Text.Json.JsonValueKind.String
                ? (n.GetString() ?? "") : "";
            if (string.IsNullOrEmpty(name)) return;
            string args = root.TryGetProperty("arguments", out var a) ? a.GetRawText()
                        : root.TryGetProperty("parameters", out var p) ? p.GetRawText() : "{}";
            calls.Add(new ParsedToolCall(name, args));
        }
        catch { /* skip a malformed block rather than fail the whole response */ }
    }

    /// <summary>
    /// Parses a tool call's JSON the way small models write it: a trailing comma before a closing brace (<c>"material": "", }}</c>, llama3.1:8b) is allowed, and a call cut short by its own
    /// closing tag with braces left open (<c>{"name": "build_shape", "arguments": {"shape": "castle"} &lt;/tool_call&gt;</c>, ministral-3:8b) is closed first. Null when it still is not JSON.
    /// </summary>
    internal static System.Text.Json.JsonDocument? ParseLenient(string json)
    {
        var options = new System.Text.Json.JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = System.Text.Json.JsonCommentHandling.Skip };
        try { return System.Text.Json.JsonDocument.Parse(json, options); }
        catch (System.Text.Json.JsonException) { }
        var repaired = CloseOpenJson(json);
        if (repaired == json) return null;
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
    private static string StripCodeFences(string text)
    {
        if (text.IndexOf("```", StringComparison.Ordinal) < 0) return text;
        var sb = new System.Text.StringBuilder(text.Length);
        int i = 0;
        while (i < text.Length)
        {
            int f = text.IndexOf("```", i, StringComparison.Ordinal);
            if (f < 0) { sb.Append(text, i, text.Length - i); break; }
            sb.Append(text, i, f - i);
            int nl = text.IndexOf('\n', f + 3);                 // skip an optional language tag on the fence line
            int afterFence = nl < 0 ? f + 3 : nl + 1;
            int closeFence = text.IndexOf("```", afterFence, StringComparison.Ordinal);
            if (closeFence < 0) { sb.Append(text, afterFence, text.Length - afterFence); break; }
            sb.Append(text, afterFence, closeFence - afterFence);
            i = closeFence + 3;
        }
        return sb.ToString();
    }

    /// <summary>Yield each balanced top-level <c>{…}</c> run in <paramref name="text"/>. String-aware: braces and
    /// quotes inside JSON string literals are ignored, so embedded prose/braces don't break extraction.</summary>
    private static IEnumerable<string> ExtractTopLevelJsonObjects(string text)
    {
        int depth = 0, start = -1; bool inStr = false, esc = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (inStr)
            {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') inStr = false;
                continue;
            }
            if (c == '"') inStr = true;
            else if (c == '{') { if (depth++ == 0) start = i; }
            else if (c == '}' && depth > 0 && --depth == 0 && start >= 0)
            {
                yield return text.Substring(start, i - start + 1);
                start = -1;
            }
        }
    }

    // ── gemma4 native tool-call parsing ──────────────────────────────────────────────────────────────
    private const string Gemma4Quote = "<|\"|>";   // gemma4's string-quote control token

    /// <summary>Extract gemma4 tool calls from generated text. Each is
    /// <c>&lt;|tool_call&gt;call:NAME{key:&lt;|"|&gt;val&lt;|"|&gt;,key:bare,…}&lt;tool_call|&gt;</c>; the args
    /// DSL is converted to a JSON object string so the result matches the ChatML path's shape.</summary>
    private static void ParseGemma4ToolCalls(string text, List<ParsedToolCall> calls)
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
            var (json, next) = ParseGemmaObject(text, brace);
            if (json != null && name.Length > 0) calls.Add(new ParsedToolCall(name, json));
            i = next > s ? next : ns;
        }
    }

    /// <summary>Parse a gemma DSL object starting at <c>text[pos]=='{'</c> into a JSON object string.
    /// Returns the JSON and the index just past the matching <c>}</c>.</summary>
    private static (string?, int) ParseGemmaObject(string t, int pos)
    {
        if (pos >= t.Length || t[pos] != '{') return (null, pos);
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
            var (vjson, vnext) = ParseGemmaValue(t, i);
            i = vnext;
            if (key.Length == 0) continue;
            if (!first) sb.Append(',');
            first = false;
            sb.Append(MLJson.Serialize<string>(key)).Append(':').Append(vjson);
        }
        if (i < t.Length && t[i] == '}') i++;
        sb.Append('}');
        return (sb.ToString(), i);
    }

    /// <summary>Parse a single gemma DSL value (object / array / <c>&lt;|"|&gt;</c>-quoted string / bare
    /// number|bool|null) into a JSON value string. Returns the JSON and the index past the value.</summary>
    private static (string, int) ParseGemmaValue(string t, int i)
    {
        while (i < t.Length && char.IsWhiteSpace(t[i])) i++;
        if (i < t.Length && t[i] == '{') { var (o, n) = ParseGemmaObject(t, i); return (o ?? "{}", n); }
        if (i < t.Length && t[i] == '[')
        {
            var sb = new System.Text.StringBuilder("[");
            i++; bool first = true;
            while (i < t.Length && t[i] != ']')
            {
                while (i < t.Length && (char.IsWhiteSpace(t[i]) || t[i] == ',')) i++;
                if (i >= t.Length || t[i] == ']') break;
                var (v, n) = ParseGemmaValue(t, i);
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
