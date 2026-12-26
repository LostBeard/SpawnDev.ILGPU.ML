using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Routing;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;

namespace OllamaServer.Console.Api;

/// <summary>
/// Maps the Ollama-compatible HTTP surface: OpenAI-compat (/v1/chat/completions SSE, /v1/models), Ollama
/// native (/api/chat NDJSON, /api/tags, /api/version), and Anthropic Messages (/v1/messages SSE +
/// count_tokens) for Claude CLI. All three drive the one <see cref="ModelRegistry"/>. v1 = text only.
/// </summary>
public static class ServerEndpoints
{
    private static readonly JsonSerializerOptions J = new(JsonSerializerDefaults.Web);

    // Protocol-shaped error responses (so a client probing an unknown model gets a clean 404 it understands,
    // not an opaque 500). The server stays up either way.
    private static IResult OpenAiError(string msg, int code) =>
        Results.Json(new { error = new { message = msg, type = "invalid_request_error", code = "model_not_found" } }, J, statusCode: code);
    private static IResult OllamaError(string msg, int code) => Results.Json(new { error = msg }, J, statusCode: code);
    private static IResult AnthropicError(string msg, int code) =>
        Results.Json(new { type = "error", error = new { type = "not_found_error", message = msg } }, J, statusCode: code);

    public static void MapOllamaApi(this IEndpointRouteBuilder app, ModelRegistry registry)
    {
        // ── Liveness / version ────────────────────────────────────────────────────────────────────
        app.MapGet("/", () => Results.Text("Ollama is running (SpawnDev.ILGPU.ML)"));
        app.MapMethods("/", new[] { "HEAD" }, () => Results.Ok()); // Claude CLI / clients ping HEAD for liveness
        app.MapGet("/api/version", () => Results.Json(new { version = "0.1.0-spawndev" }, J));

        // ── Model listing ─────────────────────────────────────────────────────────────────────────
        app.MapGet("/api/tags", () =>
        {
            var models = registry.Store.List().Select(m => new
            {
                name = m.Name,
                model = m.Name,
                size = m.GgufSize,
                details = new { family = "gguf", parameter_size = "", quantization_level = "" },
            });
            return Results.Json(new { models }, J);
        });
        app.MapGet("/v1/models", () =>
        {
            var data = registry.Store.List().Select(m => new
            { id = m.Name, @object = "model", created = 0, owned_by = "spawndev-ilgpu-ml" });
            return Results.Json(new { @object = "list", data }, J);
        });

        // ── Ollama: POST /api/show (model metadata) ─────────────────────────────────────────────────
        // Ollama clients (e.g. the Pi agentic CLI's ollama provider) call /api/show to resolve a model's
        // capabilities + context length BEFORE generating. Without it (was 404) those clients never start
        // inference. We parse the GGUF header (metadata only — cheap, no weights) for arch/ctx/vocab.
        app.MapPost("/api/show", async (HttpContext ctx) =>
        {
            var req = await ReadJsonAsync(ctx);
            string name = GetString(req, "model") ?? GetString(req, "name") ?? "";
            var m = registry.Store.Resolve(name);
            if (m == null) return OllamaError($"model '{name}' not found", StatusCodes.Status404NotFound);

            string arch = "gguf"; long ctxLen = 0; long vocab = 0;
            try
            {
                await using var hs = File.OpenRead(m.GgufPath);
                var gm = await SpawnDev.ILGPU.ML.GGUF.GGUFParser.ParseHeaderAsync(hs);
                if (!string.IsNullOrEmpty(gm.Architecture)) arch = gm.Architecture;
                ctxLen = gm.ContextLength;
                vocab = gm.VocabSize;
            }
            catch { /* fall back to generic metadata if the header can't be read */ }

            // quantization_level best-effort from the display name (e.g. "...-q4_K_M" → "Q4_K_M").
            string quant = "";
            var qm = System.Text.RegularExpressions.Regex.Match(m.Name, @"[Qq]\d(?:_[A-Za-z0-9]+)*");
            if (qm.Success) quant = qm.Value.ToUpperInvariant();

            var modelInfo = new Dictionary<string, object> { ["general.architecture"] = arch };
            if (ctxLen > 0) modelInfo[$"{arch}.context_length"] = ctxLen;
            if (vocab > 0) modelInfo[$"{arch}.vocab_size"] = vocab;

            var caps = new List<string> { "completion", "tools" };
            if (m.MmprojPath != null) caps.Add("vision");

            return Results.Json(new
            {
                license = "",
                modelfile = $"# Modelfile for {m.Name}\nFROM {m.GgufPath}",
                parameters = "",
                template = "",
                details = new
                {
                    parent_model = "",
                    format = "gguf",
                    family = arch,
                    families = new[] { arch },
                    parameter_size = "",
                    quantization_level = quant,
                },
                model_info = modelInfo,
                capabilities = caps,
            }, J);
        });

        // ── OpenAI: POST /v1/chat/completions ───────────────────────────────────────────────────────
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            var req = await ReadJsonAsync(ctx);
            string model = GetString(req, "model") ?? "";
            if (registry.Store.Resolve(model) == null) return OpenAiError($"model '{model}' not found in the Ollama cache", StatusCodes.Status404NotFound);
            var messages = ParseMessages(req, "messages");
            bool stream = GetBool(req, "stream") ?? false;
            var cfg = ReadOpenAiConfig(req);
            var stops = GetStringArray(req, "stop");
            var tools = GetTools(req);
            string id = "chatcmpl-" + Guid.NewGuid().ToString("N")[..24];
            long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            bool thinking = OpenAiThinks(req);
            if (!stream)
            {
                var (reply, res) = await Generate(registry, model, messages, cfg, stops, ctx.RequestAborted, tools, thinking);
                var message = new Dictionary<string, object?> { ["role"] = "assistant", ["content"] = reply.Calls.Count > 0 && TextOf(reply).Length == 0 ? null : TextOf(reply) };
                if (reply.Reasoning.Length > 0) message["reasoning"] = reply.Reasoning;
                if (reply.Calls.Count > 0) message["tool_calls"] = OpenAiCalls(reply);
                return Results.Json(new
                {
                    id, @object = "chat.completion", created, model,
                    choices = new[] { new { index = 0, message, finish_reason = reply.Calls.Count > 0 ? "tool_calls" : FinishReason(res) } },
                    usage = new { prompt_tokens = res.PromptTokens, completion_tokens = res.GeneratedTokens, total_tokens = res.PromptTokens + res.GeneratedTokens },
                }, J);
            }

            await StartSse(ctx);
            Task Chunk(object delta, string? finish = null) => WriteSse(ctx, new { id, @object = "chat.completion.chunk", created, model, choices = new[] { new { index = 0, delta, finish_reason = finish } } });
            await Chunk(new { role = "assistant", content = "" });
            var (reply2, res2) = await Generate(registry, model, messages, cfg, stops, ctx.RequestAborted, tools, thinking, async (reasoning, text) =>
            {
                if (reasoning.Length > 0) await Chunk(new { reasoning });
                if (text.Length > 0) await Chunk(new { content = text });
            });
            if (reply2.Calls.Count > 0) await Chunk(new { tool_calls = OpenAiCalls(reply2) });
            await Chunk(new { }, reply2.Calls.Count > 0 ? "tool_calls" : FinishReason(res2));
            await ctx.Response.WriteAsync("data: [DONE]\n\n");
            return Results.Empty;
        });

        // ── Ollama: POST /api/chat (NDJSON) ──────────────────────────────────────────────────────────
        app.MapPost("/api/chat", async (HttpContext ctx) =>
        {
            var req = await ReadJsonAsync(ctx);
            string model = GetString(req, "model") ?? "";
            if (registry.Store.Resolve(model) == null) return OllamaError($"model '{model}' not found", StatusCodes.Status404NotFound);
            var messages = ParseMessages(req, "messages");
            bool stream = GetBool(req, "stream") ?? true; // Ollama defaults to streaming
            var cfg = ReadOllamaOptions(req);
            string created = DateTimeOffset.UtcNow.ToString("o");

            // Reasoning, text and tool calls each have their place in Ollama's message: thinking, content, tool_calls (with the arguments as an object, unlike OpenAI's text).
            var chatTools = GetTools(req);
            bool thinking = OllamaThinks(req);
            static Dictionary<string, object?> Message(string reasoning, string text, IReadOnlyList<ChatTemplates.ParsedToolCall>? calls = null)
            {
                var m = new Dictionary<string, object?> { ["role"] = "assistant", ["content"] = text };
                if (reasoning.Length > 0) m["thinking"] = reasoning;
                if (calls is { Count: > 0 }) m["tool_calls"] = calls.Select(tc => new { function = new { name = tc.Name, arguments = ParseJsonOrEmpty(tc.ArgumentsJson) } }).ToArray();
                return m;
            }
            if (!stream)
            {
                var (reply, res) = await Generate(registry, model, messages, cfg, null, ctx.RequestAborted, chatTools, thinking);
                return Results.Json(new { model, created_at = created, message = Message(reply.Reasoning, TextOf(reply), reply.Calls), done = true, done_reason = FinishReason(res) }, J);
            }

            ctx.Response.ContentType = "application/x-ndjson";
            Task Part(Dictionary<string, object?> message) => WriteNdjson(ctx, new { model, created_at = created, message, done = false });
            var (reply2, res2) = await Generate(registry, model, messages, cfg, null, ctx.RequestAborted, chatTools, thinking, (reasoning, text) => Part(Message(reasoning, text)));
            if (reply2.Calls.Count > 0) await Part(Message("", "", reply2.Calls));
            await WriteNdjson(ctx, new { model, created_at = created, message = Message("", ""), done = true, done_reason = FinishReason(res2) });
            return Results.Empty;
        });
        app.MapPost("/api/generate", async (HttpContext ctx) =>
        {
            var req = await ReadJsonAsync(ctx);
            string model = GetString(req, "model") ?? "";
            if (registry.Store.Resolve(model) == null) return OllamaError($"model '{model}' not found", StatusCodes.Status404NotFound);
            string prompt = GetString(req, "prompt") ?? "";
            bool stream = GetBool(req, "stream") ?? true;
            var cfg = ReadOllamaOptions(req);
            var messages = new List<(string, string)> { ("user", prompt) };
            string created = DateTimeOffset.UtcNow.ToString("o");
            if (!stream)
            {
                var (reply, res) = await Generate(registry, model, messages, cfg, null, ctx.RequestAborted, null, OllamaThinks(req));
                return Results.Json(new { model, created_at = created, response = TextOf(reply), thinking = reply.Reasoning, done = true, done_reason = FinishReason(res) }, J);
            }
            ctx.Response.ContentType = "application/x-ndjson";
            var (_, res2) = await Generate(registry, model, messages, cfg, null, ctx.RequestAborted, null, OllamaThinks(req),
                (reasoning, text) => WriteNdjson(ctx, reasoning.Length > 0 ? new { model, created_at = created, response = text, thinking = reasoning, done = false } : (object)new { model, created_at = created, response = text, done = false }));
            await WriteNdjson(ctx, new { model, created_at = created, response = "", done = true, done_reason = FinishReason(res2) });
            return Results.Empty;
        });

        // ── Anthropic Messages: POST /v1/messages (SSE) + count_tokens — for Claude CLI ────────────────
        app.MapPost("/v1/messages/count_tokens", async (HttpContext ctx) =>
        {
            var req = await ReadJsonAsync(ctx);
            string model = GetString(req, "model") ?? registry.Store.List().FirstOrDefault()?.Name ?? "";
            var messages = ParseMessages(req, "messages");
            int n = await CountTokens(registry, model, messages, ctx.RequestAborted);
            return Results.Json(new { input_tokens = n }, J);
        });
        app.MapPost("/v1/messages", async (HttpContext ctx) =>
        {
            var req = await ReadJsonAsync(ctx);
            string model = GetString(req, "model") ?? "";
            if (registry.Store.Resolve(model) == null) return AnthropicError($"model '{model}' not found in the Ollama cache", StatusCodes.Status404NotFound);
            var messages = ParseMessages(req, "messages", anthropicSystem: GetString(req, "system"));
            bool stream = GetBool(req, "stream") ?? false;
            var cfg = ReadAnthropicConfig(req);
            var stops = GetStringArray(req, "stop_sequences");
            var tools = GetTools(req);
            string id = "msg_" + Guid.NewGuid().ToString("N")[..24];

            // Reasoning only when the client asked for it, as this protocol has it; its blocks come first, then the text, then one tool_use block a call.
            bool thinking = req.TryGetProperty("thinking", out var th) && GetString(th, "type") is "enabled" or "adaptive";
            object ToolUse(ChatTemplates.ParsedToolCall call, bool empty) => new { type = "tool_use", id = "toolu_" + Guid.NewGuid().ToString("N")[..20], name = call.Name, input = ParseJsonOrEmpty(empty ? "{}" : call.ArgumentsJson) };
            if (!stream)
            {
                var (reply, res) = await Generate(registry, model, messages, cfg, stops, ctx.RequestAborted, tools, thinking);
                var content = new List<object>(); string text = TextOf(reply);
                if (thinking && reply.Reasoning.Length > 0) content.Add(new { type = "thinking", thinking = reply.Reasoning, signature = "" });
                if (text.Length > 0 || reply.Calls.Count == 0) content.Add(new { type = "text", text });
                content.AddRange(reply.Calls.Select(call => ToolUse(call, false)));
                return Results.Json(new
                {
                    id, type = "message", role = "assistant", model, content,
                    stop_reason = reply.Calls.Count > 0 ? "tool_use" : AnthropicStop(res), stop_sequence = (string?)null,
                    usage = new { input_tokens = res.PromptTokens, output_tokens = res.GeneratedTokens },
                }, J);
            }

            // Everything goes out as it is generated: Claude CLI gives up when nothing comes for the length of a prompt and an answer, and a client that goes away ends the generation with the write that fails.
            await StartSse(ctx);
            await WriteSseEvent(ctx, "message_start", new { type = "message_start", message = new { id, type = "message", role = "assistant", model, content = Array.Empty<object>(), stop_reason = (string?)null, stop_sequence = (string?)null, usage = new { input_tokens = 0, output_tokens = 0 } } });
            int index = -1; string? open = null;
            async Task Close() { if (open != null) await WriteSseEvent(ctx, "content_block_stop", new { type = "content_block_stop", index }); open = null; }
            async Task Open(string kind, object block) { await Close(); index++; open = kind; await WriteSseEvent(ctx, "content_block_start", new { type = "content_block_start", index, content_block = block }); }
            Task Delta(object delta) => WriteSseEvent(ctx, "content_block_delta", new { type = "content_block_delta", index, delta });
            var (reply2, res2) = await Generate(registry, model, messages, cfg, stops, ctx.RequestAborted, tools, thinking, async (reasoning, text) =>
            {
                if (reasoning.Length > 0 && !thinking) await WriteSseEvent(ctx, "ping", new { type = "ping" });         // the model thinks all the same: a sign of life, not its thoughts
                else if (reasoning.Length > 0)
                {
                    if (open != "thinking") await Open("thinking", new { type = "thinking", thinking = "", signature = "" });
                    await Delta(new { type = "thinking_delta", thinking = reasoning });
                }
                if (text.Length == 0) return;
                if (open != "text") await Open("text", new { type = "text", text = "" });
                await Delta(new { type = "text_delta", text });
            });
            foreach (var call in reply2.Calls)
            {
                await Open("tool_use", ToolUse(call, true));
                await Delta(new { type = "input_json_delta", partial_json = call.ArgumentsJson });
            }
            if (index < 0) await Open("text", new { type = "text", text = "" });
            await Close();
            await WriteSseEvent(ctx, "message_delta", new { type = "message_delta", delta = new { stop_reason = reply2.Calls.Count > 0 ? "tool_use" : AnthropicStop(res2), stop_sequence = (string?)null }, usage = new { input_tokens = res2.PromptTokens, output_tokens = res2.GeneratedTokens } });
            await WriteSseEvent(ctx, "message_stop", new { type = "message_stop" });
            return Results.Empty;
        });
    }

    // ── Generation bridge ────────────────────────────────────────────────────────────────────────
    // One answer, in its parts: ChatReplyReader knows the form this model gives reasoning and tool calls. onPiece gets more reasoning and more text as they come; the calls stand in the reply.
    private static async Task<(ChatReply Reply, GenerationResult Res)> Generate(ModelRegistry registry, string model, List<(string, string)> messages, GenerationConfig cfg,
        string[]? stops, CancellationToken ct, IReadOnlyList<string>? tools, bool thinking, Func<string, string, Task>? onPiece = null)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var lease = await registry.AcquireAsync(model, ct);
        var lm = lease.Model;
        var (promptIds, stopIds) = ChatTemplates.BuildChatPrompt(lm.Gguf, lm.Tokenizer, messages, thinking, tools);
        var reader = ChatTemplates.ReaderFor(lm.Gguf, lm.Tokenizer, promptIds, tools);
        long buildMs = sw.ElapsedMilliseconds, firstMs = -1;
        // a text that has gone out cannot be taken back in these protocols, so what comes again as reasoning is left out
        Task Give(ChatReplyReader.Piece p) => onPiece == null || p.Answer.Length == 0 && (p.Reasoning.Length == 0 || p.TakeBack) ? Task.CompletedTask : onPiece(p.TakeBack ? "" : p.Reasoning, p.Answer);
        var res = await lm.Generator.GenerateAsync(promptIds, cfg, stops, stopIds, delta => { if (firstMs < 0) firstMs = sw.ElapsedMilliseconds; return Give(reader.Push(delta)); }, ct);
        var (reply, last) = reader.Finish();
        await Give(last);
        if (reply.UnreadCalls.Length > 0 && onPiece != null) await onPiece("", reply.UnreadCalls);
        LogPerf(onPiece == null ? "once" : "stream", promptIds.Length, buildMs, firstMs, sw.ElapsedMilliseconds, res, lm.Generator.LastReusedPrefix);
        return (reply, res);
    }

    // The text for the client. A call that cannot be read (cut short by the token limit, for example) is shown as it came rather than left out.
    private static string TextOf(ChatReply reply) => reply.Answer + reply.UnreadCalls;

    private static object[] OpenAiCalls(ChatReply reply) =>
        reply.Calls.Select((tc, index) => (object)new { index, id = $"call_{index}_{Guid.NewGuid().ToString("N")[..8]}", type = "function", function = new { name = tc.Name, arguments = tc.ArgumentsJson } }).ToArray();

    // Whether the model may think first. OpenAI: reasoning_effort (or reasoning.effort) "none" says no, and so does the chat_template_kwargs.enable_thinking that llama.cpp and vLLM take. Ollama: think false.
    private static bool OpenAiThinks(JsonElement req) =>
        (GetString(req, "reasoning_effort") ?? (req.TryGetProperty("reasoning", out var r) && r.ValueKind == JsonValueKind.Object ? GetString(r, "effort") : null)) != "none"
        && !(req.TryGetProperty("chat_template_kwargs", out var k) && k.ValueKind == JsonValueKind.Object && GetBool(k, "enable_thinking") == false);
    private static bool OllamaThinks(JsonElement req) => GetBool(req, "think") != false;

    // Extract tool definitions from a request as raw JSON strings (each is forwarded into the prompt verbatim).
    private static List<string>? GetTools(JsonElement req)
    {
        if (!req.TryGetProperty("tools", out var t) || t.ValueKind != JsonValueKind.Array || t.GetArrayLength() == 0) return null;
        var list = new List<string>();
        foreach (var tool in t.EnumerateArray()) list.Add(tool.GetRawText());
        return list;
    }

    // Parse a tool-arguments JSON string into a JsonElement (the Anthropic tool_use `input` is an object, not a
    // string). Detached via Clone so it survives the JsonDocument dispose. Falls back to {} on malformed input.
    private static JsonElement ParseJsonOrEmpty(string json)
    {
        try { using var d = JsonDocument.Parse(json); return d.RootElement.Clone(); }
        catch { using var d = JsonDocument.Parse("{}"); return d.RootElement.Clone(); }
    }

    // Records prompt size + prefill/decode split so the bottleneck is MEASURED, not guessed. firstMs = wall at
    // the first streamed token (≈ lease + prompt-build + prefill); decode = the rest. Written to %TEMP%.
    private static readonly string PerfLog = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "claude-cli-perf.log");
    private static void LogPerf(string path, int promptTokens, long buildMs, long firstMs, long totalMs,
        GenerationResult? res, int reusedPrefix = 0)
    {
        try
        {
            int gen = res?.GeneratedTokens ?? 0;
            long prefillMs = firstMs >= 0 ? firstMs : totalMs;     // time to first token (build + prefill)
            long decodeMs = firstMs >= 0 ? Math.Max(0, totalMs - firstMs) : 0;
            double decTps = decodeMs > 0 && gen > 1 ? (gen - 1) * 1000.0 / decodeMs : 0;
            // reused = KV-prefix-cache hit (tokens reused from the previous turn); prefilled = the new suffix
            // actually run through the forward pass this turn. On an agentic client re-sending a near-identical
            // prompt, reused should be most of promptTokens turn-over-turn → TTFT collapses to the suffix cost.
            int prefilled = Math.Max(0, promptTokens - reusedPrefix);
            System.IO.File.AppendAllText(PerfLog,
                $"[{DateTime.Now:HH:mm:ss}] {path,-6} prompt={promptTokens,6}tok  reused={reusedPrefix,6}tok  prefilled={prefilled,6}tok  " +
                $"build+prefill(TTFT)={prefillMs,7}ms  decode={decodeMs,7}ms  gen={gen,5}tok  decode={decTps,6:F1}tok/s  total={totalMs,7}ms  stop={res?.Stop}\n");
        }
        catch { }
    }

    private static async Task<int> CountTokens(ModelRegistry registry, string model, List<(string, string)> messages, CancellationToken ct)
    {
        using var lease = await registry.AcquireAsync(model, ct);
        var lm = lease.Model;
        var (promptIds, _) = ChatTemplates.BuildChatPrompt(lm.Gguf, lm.Tokenizer, messages);
        return promptIds.Length;
    }

    // ── SSE / NDJSON writers ───────────────────────────────────────────────────────────────────────
    private static async Task StartSse(HttpContext ctx)
    {
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers.CacheControl = "no-cache";
        await ctx.Response.Body.FlushAsync();
    }
    private static async Task WriteSse(HttpContext ctx, object payload)
    {
        await ctx.Response.WriteAsync($"data: {JsonSerializer.Serialize(payload, J)}\n\n");
        await ctx.Response.Body.FlushAsync();
    }
    private static async Task WriteSseEvent(HttpContext ctx, string evt, object payload)
    {
        await ctx.Response.WriteAsync($"event: {evt}\ndata: {JsonSerializer.Serialize(payload, J)}\n\n");
        await ctx.Response.Body.FlushAsync();
    }
    private static async Task WriteNdjson(HttpContext ctx, object payload)
    {
        await ctx.Response.WriteAsync(JsonSerializer.Serialize(payload, J) + "\n");
        await ctx.Response.Body.FlushAsync();
    }

    // ── Request parsing ────────────────────────────────────────────────────────────────────────────
    private static async Task<JsonElement> ReadJsonAsync(HttpContext ctx)
    {
        using var doc = await JsonDocument.ParseAsync(ctx.Request.Body, default, ctx.RequestAborted);
        return doc.RootElement.Clone();
    }
    private static string? GetString(JsonElement e, string name)
        => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
    private static bool? GetBool(JsonElement e, string name)
        => e.TryGetProperty(name, out var v) && (v.ValueKind == JsonValueKind.True || v.ValueKind == JsonValueKind.False) ? v.GetBoolean() : null;
    private static int? GetInt(JsonElement e, string name)
        => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;
    private static float? GetFloat(JsonElement e, string name)
        => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : null;
    private static string[]? GetStringArray(JsonElement e, string name)
    {
        if (!e.TryGetProperty(name, out var v)) return null;
        if (v.ValueKind == JsonValueKind.String) return new[] { v.GetString()! };
        if (v.ValueKind == JsonValueKind.Array) return v.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!).ToArray();
        return null;
    }

    // messages[] → (role, content). An assistant's earlier calls and thoughts go into its text between tags: ChatTemplates takes them out again and gives them to the model's own template. A tool's result is a message of role "tool".
    private static List<(string, string)> ParseMessages(JsonElement req, string name, string? anthropicSystem = null)
    {
        var list = new List<(string, string)>();
        if (!string.IsNullOrEmpty(anthropicSystem)) list.Add(("system", anthropicSystem));
        if (!req.TryGetProperty(name, out var msgs) || msgs.ValueKind != JsonValueKind.Array) return list;
        foreach (var m in msgs.EnumerateArray())
        {
            string role = GetString(m, "role") ?? "user"; var text = new StringBuilder(); bool results = false;
            if (role == "assistant" && (GetString(m, "reasoning") ?? GetString(m, "reasoning_content") ?? GetString(m, "thinking")) is { Length: > 0 } thought) text.Append($"<think>\n{thought}\n</think>\n\n");
            if (m.TryGetProperty("content", out var c))
            {
                if (c.ValueKind == JsonValueKind.String) text.Append(c.GetString());
                else if (c.ValueKind == JsonValueKind.Array)
                    foreach (var block in c.EnumerateArray())
                        switch (GetString(block, "type"))
                        {
                            case "thinking": text.Append($"<think>\n{GetString(block, "thinking")}\n</think>\n\n"); break;
                            case "tool_use": AppendCall(text, GetString(block, "name"), block.TryGetProperty("input", out var input) ? input : default); break;
                            case "tool_result": list.Add(("tool", block.TryGetProperty("content", out var result) ? TextIn(result) : "")); results = true; break;
                            default: text.Append(GetString(block, "text")); break;
                        }
            }
            if (role == "assistant" && m.TryGetProperty("tool_calls", out var calls) && calls.ValueKind == JsonValueKind.Array)
                foreach (var call in calls.EnumerateArray())
                    if (call.TryGetProperty("function", out var fn)) AppendCall(text, GetString(fn, "name"), fn.TryGetProperty("arguments", out var args) ? args : default);
            if (text.Length > 0 || !results) list.Add((role, text.ToString()));
        }
        return list;
    }
    private static void AppendCall(StringBuilder text, string? name, JsonElement arguments) =>
        text.Append($"\n<tool_call>\n{{\"name\": {JsonSerializer.Serialize(name ?? "")}, \"arguments\": {arguments.ValueKind switch { JsonValueKind.String => arguments.GetString(), JsonValueKind.Object => arguments.GetRawText(), _ => "{}" }}}}\n</tool_call>");
    private static string TextIn(JsonElement content) =>
        content.ValueKind == JsonValueKind.String ? content.GetString()! : content.ValueKind == JsonValueKind.Array ? string.Concat(content.EnumerateArray().Select(b => GetString(b, "text"))) : "";

    // Cap requested output tokens — agentic clients ask for huge values (Claude CLI: 32000) that a small local
    // model would either ramble into or that wouldn't fit the context. At ~90ms/tok the cap bounds the worst-case
    // response time (1024 tokens ≈ 90s). Override via OLLAMA_MAX_OUTPUT (set by run-claude-cli.bat).
    private static readonly int MaxOutputTokens =
        int.TryParse(Environment.GetEnvironmentVariable("OLLAMA_MAX_OUTPUT"), out var mo) && mo > 0 ? mo : 1024;

    private static GenerationConfig ReadOpenAiConfig(JsonElement req)
    {
        var cfg = new GenerationConfig { MaxNewTokens = Math.Min(GetInt(req, "max_tokens") ?? GetInt(req, "max_completion_tokens") ?? 512, MaxOutputTokens) };
        ApplySampling(cfg, GetFloat(req, "temperature"), GetFloat(req, "top_p"), null, GetInt(req, "seed"));
        return cfg;
    }
    private static GenerationConfig ReadAnthropicConfig(JsonElement req)
    {
        var cfg = new GenerationConfig { MaxNewTokens = Math.Min(GetInt(req, "max_tokens") ?? 512, MaxOutputTokens) };
        ApplySampling(cfg, GetFloat(req, "temperature"), GetFloat(req, "top_p"), GetInt(req, "top_k"), null);
        return cfg;
    }
    private static GenerationConfig ReadOllamaOptions(JsonElement req)
    {
        var cfg = new GenerationConfig { MaxNewTokens = 512 };
        if (req.TryGetProperty("options", out var o) && o.ValueKind == JsonValueKind.Object)
        {
            cfg.MaxNewTokens = Math.Min(GetInt(o, "num_predict") ?? 512, MaxOutputTokens);
            ApplySampling(cfg, GetFloat(o, "temperature"), GetFloat(o, "top_p"), GetInt(o, "top_k"), GetInt(o, "seed"));
        }
        return cfg;
    }
    private static void ApplySampling(GenerationConfig cfg, float? temp, float? topP, int? topK, int? seed)
    {
        if (seed is int s) cfg.Seed = s;
        // temp<=0 → greedy (argmax). Else pick top_p (default) or top_k if explicitly set.
        if (temp is float t && t > 0)
        {
            cfg.Temperature = t;
            if (topK is int k && k > 0) { cfg.Strategy = "top_k"; cfg.TopK = k; }
            else { cfg.Strategy = "top_p"; cfg.TopP = topP ?? 1.0f; }
        }
        else cfg.Strategy = "greedy";
    }

    private static string FinishReason(GenerationResult res) => res.Stop == StopReason.Length ? "length" : "stop";
    private static string AnthropicStop(GenerationResult res) => res.Stop == StopReason.Length ? "max_tokens" : "end_turn";
}
