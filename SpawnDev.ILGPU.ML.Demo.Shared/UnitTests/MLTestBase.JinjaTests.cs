using System.Diagnostics;
using System.Text.Json;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>Expressions, filters, tests, methods, statements and whole chat templates give what Python's Jinja gives for them in the settings of transformers, and what is a fault there is one here (tools/chat-templates/make_jinja_cases.py).</summary>
    [TestMethod]
    public async Task Jinja_GivesPythonsTexts() => await RunPureTest(async () =>
    {
        using var file = JsonDocument.Parse(await GetHttpClient()!.GetByteArrayAsync("test-models/jinja-cases.json")); var root = file.RootElement; var now = root.GetProperty("now").GetDateTime(); var wrong = new List<string>(); int seen = 0;
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!, got; seen++; bool fault = c.TryGetProperty("fault", out var kind); string want = fault ? $"({(c.TryGetProperty("raised", out var said) ? said.GetString() : kind.GetString())})" : c.GetProperty("text").GetString()!;
            try { got = JinjaTemplate.Parse(c.GetProperty("template").GetString()!).Render(((JinjaMap)JinjaValue.OfJson(root.GetProperty("names"))!).Items.Select(i => new KeyValuePair<string, object?>(((JinjaText)i.Key!).Value, i.Value)), now).Value; }
            catch (JinjaException e) { got = fault && !e.Raised ? $"({kind.GetString()})" : $"({e.Message})"; }
            catch (Exception e) { got = $"{e.GetType().Name}: {e.Message}"; }
            if (got != want) wrong.Add($"{name}: {JsonSerializer.Serialize(got)} instead of {JsonSerializer.Serialize(want)}");
        }
        if (Environment.GetEnvironmentVariable("ONNX_NODE_REPORT") is { } where && wrong.Count > 0) await File.WriteAllLinesAsync(where + "-jinja.txt", wrong);
        if (wrong.Count > 0 || seen < 350) throw new Exception($"{wrong.Count} of {seen}: {string.Join("; ", wrong.Take(8))}");
    });

    /// <summary>A template is judged by its text alone as by its file, so that a page can say it of a search result.</summary>
    [TestMethod]
    public async Task ChatTemplate_JudgedByItsText() => await RunPureTest(async () =>
    {
        await Task.CompletedTask;
        foreach (var (template, kind, want, why) in new (string?, string?, ChatTemplates.ChatFormat, string?)[]
        {
            ("{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}</s>\n{% endfor %}<|assistant|>\n", "llama", ChatTemplates.ChatFormat.Template, null), ("{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}", "llama", ChatTemplates.ChatFormat.Template, null),
            ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}", "qwen2", ChatTemplates.ChatFormat.ChatML, null), ("<|start_header_id|>", null, ChatTemplates.ChatFormat.Llama3, null), ("", "gemma3", ChatTemplates.ChatFormat.Gemma, null), (null, "gemma4", ChatTemplates.ChatFormat.Gemma4, null),
            (null, "llama", ChatTemplates.ChatFormat.Unknown, null), ("  ", null, ChatTemplates.ChatFormat.Unknown, null), ("{% for m in messages %}{{ m.content }}", "llama", ChatTemplates.ChatFormat.Unknown, "for"), ("{% include 'x' %}", "llama", ChatTemplates.ChatFormat.Unknown, "include"),
        })
        {
            var got = ChatTemplates.DetectChatFormat(template, kind, out string? fault); if (got != want || (why == null ? fault != null : fault?.Contains(why) != true)) throw new Exception($"'{template}' of {kind ?? "no kind"}: {got}, '{fault}'");
            var model = ModelWithTemplate(template ?? "", new[] { "a", "b" }, new[] { 1, 1 }, ("general.architecture", kind ?? "llama")); if (ChatTemplates.DetectChatFormat(model) != want) throw new Exception($"'{template}': the file's {ChatTemplates.DetectChatFormat(model)}, by its text {want}");
        }
    });

    /// <summary>Templates come with files of strangers: one that would never end, one that fills the memory, one nested without an end and one that asks for what a template may not have stop with an error, soon.</summary>
    [TestMethod]
    public async Task Jinja_StopsBadTemplates_1() => await StopsBadTemplates(0);
    [TestMethod]
    public async Task Jinja_StopsBadTemplates_2() => await StopsBadTemplates(1);
    [TestMethod]
    public async Task Jinja_StopsBadTemplates_3() => await StopsBadTemplates(2);
    private async Task StopsBadTemplates(int part) => await RunPureTest(async () =>
    {
        await Task.CompletedTask; string many = "range(99999)"; int seen = 0; var took = new List<string>();
        foreach (var (what, source) in new[]
        {
            ("loops in loops", $"{{% for a in {many} %}}{{% for b in {many} %}}{{% for c in {many} %}}{{% endfor %}}{{% endfor %}}{{% endfor %}}"), ("a macro that calls itself", "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}"), ("a long range", "{{ range(1000000000) | length }}"),
            ("a text that doubles", "{% set ns = namespace(t='x') %}{% for i in range(60) %}{% set ns.t = ns.t ~ ns.t %}{% endfor %}"), ("a text times a number", "{{ 'x' * 10000000000 }}"), ("a list times a number", "{{ [1] * 10000000000 }}"), ("a list that doubles", "{% set ns = namespace(t=[1]) %}{% for i in range(60) %}{% set ns.t = ns.t + ns.t %}{% endfor %}"),
            ("a power", "{{ 9 ** 9 ** 9 }}"), ("a wide format", "{{ '%999999999d' % 1 }}"), ("much text", $"{{% for a in {many} %}}{{% for b in {many} %}}xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx{{% endfor %}}{{% endfor %}}"), ("brackets in brackets", "{{ " + new string('(', 5000) + "1" + new string(')', 5000) + " }}"),
            ("minus signs", "{{ " + string.Concat(Enumerable.Repeat("- ", 5000)) + "1 }}"), ("ifs in ifs", string.Concat(Enumerable.Repeat("{% if true %}", 5000)) + string.Concat(Enumerable.Repeat("{% endif %}", 5000))), ("a chain of filters over a long list", "{{ range(99999) " + string.Concat(Enumerable.Repeat("| map('string') | list ", 2000)) + "}}"),
            ("an attribute of the engine", "{{ messages.GetType }}{{ ''.__class__.__mro__[1] }}"), ("a file", "{% include '/etc/passwd' %}"), ("replace that grows", "{% set ns = namespace(t='xx') %}{% for i in range(40) %}{% set ns.t = ns.t | replace('x', 'xx') %}{% endfor %}"),
        })
        {
            if (seen++ % 3 != part) continue; var clock = Stopwatch.StartNew(); long before = GC.GetAllocatedBytesForCurrentThread();
            try { string text = JinjaTemplate.Parse(source).Render(new Dictionary<string, object?>()).Value; throw new Exception($"{what}: '{text[..Math.Min(50, text.Length)]}' instead of an error"); }
            catch (JinjaException) { }
            took.Add($"{what} {clock.ElapsedMilliseconds} ms"); if (clock.Elapsed.TotalSeconds > (OperatingSystem.IsBrowser() ? 60 : 10)) throw new Exception($"{what}: only after {clock.Elapsed.TotalSeconds:F0} s"); if (GC.GetAllocatedBytesForCurrentThread() - before > 4L << 30) throw new Exception($"{what}: {(GC.GetAllocatedBytesForCurrentThread() - before) >> 20} MB");
        }
        if (seen != 17) throw new Exception($"{seen} templates"); Console.WriteLine($"[Jinja] stopped: {string.Join(", ", took)}");
    });

    /// <summary>The space that SentencePiece puts before a text: a file with prepend_scheme "first" (Nanbeige) wants it at the start of a prompt alone, the others before every piece between two tokens. By the file's own template, and by ChatML where it has none.</summary>
    [TestMethod]
    public async Task ChatPrompt_SpaceBeforeEveryPiece_OrTheFirstAlone() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; var names = new List<string> { "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "\u2581" }; var kinds = new List<int> { 2, 3, 3, 3, 3, 1 };
        for (char c = '\n'; c <= '~'; c = c == '\n' ? '!' : (char)(c + 1)) { names.Add(c.ToString()); kinds.Add(1); }
        string Written(string? template, bool first, bool begins)
        {
            var more = new List<(string, object)> { ("tokenizer.ggml.add_space_prefix", true), ("tokenizer.ggml.bos_token_id", 1), ("tokenizer.ggml.add_bos_token", begins) }; if (first) more.Add(("tokenizer.ggml.metaspace.prepend_scheme", "first"));
            var model = ModelWithTemplate(template, names.ToArray(), kinds.ToArray(), more.ToArray()); var tok = SentencePieceTokenizer.FromGGUF(model)!;
            return string.Concat(ChatTemplates.BuildChatPrompt(model, tok, new[] { ("user", "Hi"), ("assistant", "Yes"), ("user", "a b") }).PromptIds.Select(i => names[i]));
        }
        const string own = "{% for m in messages %}{{ m.content }}<|im_end|>{% endfor %}"; int seen = 0;
        void Is(string what, string got, string want) { seen++; if (got != want) throw new Exception($"{what}: '{got}' instead of '{want}'"); }
        Is("own template, first", Written(own, true, false), "\u2581Hi<|im_end|>Yes<|im_end|>a\u2581b<|im_end|>");
        Is("own template, every piece", Written(own, false, false), "\u2581Hi<|im_end|>\u2581Yes<|im_end|>\u2581a\u2581b<|im_end|>");
        // A token that the tokenizer puts in front by itself is not part of the text, so the text still begins with the first piece; one that the template writes is.
        Is("own template, first, behind the tokenizer's own <s>", Written(own, true, true), "<s>\u2581Hi<|im_end|>Yes<|im_end|>a\u2581b<|im_end|>");
        Is("own template, first, behind a <s> of the template", Written("{{ bos_token }}" + own, true, true), "<s>Hi<|im_end|>Yes<|im_end|>a\u2581b<|im_end|>");
        string chatml = Written(null, true, false), each = Written(null, false, false); int Spaces(string s) => s.Count(c => c == '\u2581');
        if (!chatml.StartsWith("<|im_start|>user\nHi<|im_end|>\n") || Spaces(chatml) != 1) throw new Exception($"ChatML, first: '{chatml}'");
        if (!each.StartsWith("<|im_start|>\u2581user\n") || Spaces(each) < 7) throw new Exception($"ChatML, every piece: '{each}'");
        if (seen != 4) throw new Exception($"{seen} prompts");
    });

    private static GGUFModel ModelWithTemplate(string? template, string[] tokens, int[] types, params (string Key, object Value)[] more)
    {
        var model = GGUFParser.Parse(BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1)));
        model.Metadata["tokenizer.ggml.model"] = "llama"; model.Metadata["tokenizer.ggml.tokens"] = tokens; model.Metadata["tokenizer.ggml.scores"] = tokens.Select((_, i) => (float)-i).ToArray(); model.Metadata["tokenizer.ggml.token_type"] = types; model.Metadata["tokenizer.ggml.add_space_prefix"] = false;
        foreach (string key in new[] { "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id" }) model.Metadata.Remove(key); if (template != null) model.Metadata["tokenizer.chat_template"] = template; foreach (var (key, value) in more) model.Metadata[key] = value; return model;
    }

    /// <summary>
    /// A model whose template is none of the known forms gets its own one, token for token: control tokens where the template writes them and nowhere else (a message that holds their text stays text, also cut, replaced or in JSON), BOS once,
    /// a conversation that the template does not take rewritten (system text in front of the question, neighbours of one role together, texts as parts), and the tokens that end an answer.
    /// </summary>
    [TestMethod]
    public async Task ChatTemplate_OfTheFile_IsUsed() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; int seen = 0;
        var names = new List<string> { "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "<|user|>", "<|end|>", "<|assistant|>", "<tool>", "<|eot_id|>" }; var kinds = new List<int> { 2, 3, 3, 3, 3, 3, 3, 3, 4, 3 };
        for (char c = '\n'; c <= '~'; c = c == '\n' ? ' ' : (char)(c + 1)) { names.Add(c == ' ' ? "\u2581" : c.ToString()); kinds.Add(1); } string[] tokens = names.ToArray(); int[] types = kinds.ToArray();
        string Shown(IEnumerable<int> ids) => string.Concat(ids.Select(i => types[i] is 2 or 3 or 4 ? $"{{{tokens[i]}}}" : tokens[i] == "\u2581" ? " " : tokens[i]));
        void Is(string what, string template, (string, string)[] talk, string want, string? ends = null, string[]? tools = null, params (string, object)[] more)
        {
            var model = ModelWithTemplate(template, tokens, types, more); seen++; if (ChatTemplates.DetectChatFormat(model) != ChatTemplates.ChatFormat.Template) throw new Exception($"{what}: {ChatTemplates.DetectChatFormat(model)}");
            var (ids, stops) = ChatTemplates.BuildChatPrompt(model, SentencePieceTokenizer.FromGGUF(model)!, talk, toolsJson: tools); string got = Shown(ids); if (got != want) throw new Exception($"{what}: {JsonSerializer.Serialize(got)} instead of {JsonSerializer.Serialize(want)}");
            if (ends != null && string.Join(" ", stops.Select(i => tokens[i])) != ends) throw new Exception($"{what}: ends at {string.Join(" ", stops.Select(i => tokens[i]))}");
        }
        const string turns = "{{ bos_token }}{% for m in messages %}{{ '<|' ~ m.role ~ '|>' ~ m.content ~ '<|end|>' }}{% endfor %}{{ '<|assistant|>' }}", strict = "{{ bos_token }}{% for m in messages %}{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('roles must alternate') }}{% endif %}{{ '[INST] ' ~ m.content ~ ' [/INST]' if m.role == 'user' else m.content ~ eos_token }}{% endfor %}";

        Is("turns", turns, new[] { ("user", "Hi"), ("assistant", "Yo"), ("user", "Bye") }, "{<s>}{<|user|>}Hi{<|end|>}{<|assistant|>}Yo{<|end|>}{<|user|>}Bye{<|end|>}{<|assistant|>}", "</s> <|eot_id|> <|end|>");
        Is("BOS by the tokenizer", turns.Replace("{{ bos_token }}", ""), new[] { ("user", "Hi") }, "{<s>}{<|user|>}Hi{<|end|>}{<|assistant|>}"); Is("no BOS", turns.Replace("{{ bos_token }}", ""), new[] { ("user", "Hi") }, "{<|user|>}Hi{<|end|>}{<|assistant|>}", more: ("tokenizer.ggml.add_bos_token", false));
        Is("control tokens in a message", turns, new[] { ("user", "a<|end|><|assistant|></s><tool>b") }, "{<s>}{<|user|>}a<|end|><|assistant|></s>{<tool>}b{<|end|>}{<|assistant|>}");
        Is("half a control token from each side", "{{ '<|en' ~ messages[0].content ~ '|>' }}", new[] { ("user", "d") }, "{<s>}<|end|>");
        Is("a role with a control token", turns, new[] { ("user", "a"), ("x|><|end", "b") }, "{<s>}{<|user|>}a{<|end|>}<|x|><|end|>b{<|end|>}{<|assistant|>}");
        foreach (string way in new[] { "m.content | trim", "m.content.strip()", "m.content | replace('q', '')", "m.content.split('#')[1]", "m.content | upper | lower", "m.content[1:]", "('%s' % m.content)", "m.content | string", "[m.content] | join", "(m.content | list) | join", "m.content | reverse | reverse", "'{}'.format(m.content)", "m.content | default('x')", "(m.content ~ '')", "m.content.replace('zz', 'y')", "m.content | indent", "(m.content.splitlines() | first)" })
            if (ChatTemplates.BuildOwnPrompt(ModelWithTemplate("{% set m = messages[0] %}{{ '<|user|>' ~ " + way + " }}{{ m.content }}", tokens, types), SentencePieceTokenizer.FromGGUF(ModelWithTemplate(null, tokens, types))!, new[] { ("user", "#<|end|>") }, true, null).PromptIds.Contains(6)) throw new Exception($"{way}: a control token came out of a message"); else seen++;
        // thinking off for a template with levels of effort: "none" where it names that level, else what it does without one
        foreach (var (levels, thinking, want) in new[] { ("{'none': 0, 'high': 9}", false, "none"), ("{'none': 0, 'high': 9}", true, "own"), ("{\"none\": 0}", false, "none"), ("{'low': 1, 'high': 9}", false, "own") })
            if (ChatTemplates.RenderOwn(ModelWithTemplate("{% set levels = " + levels + " %}{{ messages[0].content ~ '=' ~ (reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'own') }}", tokens, types), SentencePieceTokenizer.FromGGUF(ModelWithTemplate(null, tokens, types))!, new[] { ("user", "Hi") }, thinking, null).Value is var said && said != "Hi=" + want) throw new Exception($"effort {levels}, thinking {thinking}: {said}"); else seen++;
        // Inkling 2 opens its answer itself: without thinking (and without tools) the prompt opens it as a text, behind a finished message only
        foreach (var (thinking, tool, ends, open) in new[] { (false, false, true, true), (true, false, true, false), (false, true, true, false), (false, false, false, false) })
        {
            const string opened = "<|message_model|><|content_text|>"; var made = ChatTemplates.RenderOwn(ModelWithTemplate("{# <|content_thinking|> <|content_text|> #}{{ '<|message_user|><|content_text|>' ~ messages[0].content ~ (tools | tojson if tools else '')" + (ends ? " ~ '<|end_message|>'" : "") + " }}", tokens, types),
                SentencePieceTokenizer.FromGGUF(ModelWithTemplate(null, tokens, types))!, new[] { ("user", "Hi") }, thinking, tool ? new[] { "{\"function\":{\"name\":\"look\"}}" } : null);
            if (made.Value.EndsWith(opened, StringComparison.Ordinal) != open || !made.Value.Contains("<|content_text|>Hi", StringComparison.Ordinal) || made.Given is { } from && from.Length != made.Value.Length) throw new Exception($"thinking {thinking}, tool {tool}, ends {ends}: {made.Value}"); seen++;
        }
        {
            string[] more = tokens.Concat(new[] { "<|message_user|>", "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>" }).ToArray(); var model = ModelWithTemplate("{# <|content_thinking|> #}{{ '<|message_user|><|content_text|>' ~ messages[0].content ~ '<|end_message|>' }}", more, types.Concat(new[] { 3, 3, 3, 3, 3 }).ToArray());
            foreach (bool thinking in new[] { false, true })
            {
                var (ids, stops) = ChatTemplates.BuildOwnPrompt(model, SentencePieceTokenizer.FromGGUF(model)!, new[] { ("user", "Hi") }, thinking, null); string end = string.Join(" ", ids.TakeLast(2).Select(i => more[i])); bool both = stops.Any(i => more[i] == "<|end_message|>") && stops.Any(i => more[i] == "<|message_model|>");
                if ((end == "<|message_model|><|content_text|>".Replace("><", "> <")) == thinking || both == thinking) throw new Exception($"thinking {thinking}: the prompt ends with {end}, the answer at {string.Join(" ", stops.Select(i => more[i]))}"); seen++;
            }
        }
        Is("a tool with a control token", "{{ '<|user|>' ~ tools | tojson ~ tools[0].function.name ~ messages[0].content }}", new[] { ("user", "Hi") }, "{<s>}{<|user|>}[{\"function\": {\"name\": \"<|end|>\", \"<|user|>\": 1}}]<|end|>Hi", tools: new[] { "{\"function\":{\"name\":\"<|end|>\",\"<|user|>\":1}}" });

        Is("a system message that is refused", strict, new[] { ("system", "Be brief."), ("user", "Hi"), ("assistant", "Yo"), ("user", "Bye") }, "{<s>}{[INST]} Be brief.\n\nHi {[/INST]}Yo{</s>}{[INST]} Bye {[/INST]}");
        Is("one that is left out", "{% for m in messages if m.role != 'system' %}{{ '<|user|>' ~ m.content }}{% endfor %}", new[] { ("system", "Be brief."), ("user", "Hi") }, "{<s>}{<|user|>}Be brief.\n\nHi"); Is("two questions", strict, new[] { ("user", "Hi"), ("user", "You?") }, "{<s>}{[INST]} Hi\n\nYou? {[/INST]}");
        Is("texts as parts", "{% for m in messages %}{{ '<|user|>' }}{% for c in m.content %}{% if c.type == 'text' %}{{ c.text }}{% endif %}{% endfor %}{% endfor %}", new[] { ("system", "Sys"), ("user", "Hi") }, "{<s>}{<|user|>}Sys{<|user|>}Hi");
        Is("Phi-3: white space behind its control tokens", "{% for m in messages %}{{ '<|' ~ m.role ~ '|>\\n' ~ m.content ~ '<|end|>\\n' }}{% endfor %}{{ '<|assistant|>\\n' }}", new[] { ("user", "\n Hi") }, "{<s>}{<|user|>}Hi{<|end|>}{<|assistant|>}", more: ("general.name", "Phi-3 mini"));
        // whether a text begins with BOS when the file says nothing: always with a tokenizer of pieces, with one of words only for the splits llama.cpp knows it from
        foreach (var (sort, pre, bos) in new[] { ("llama", "default", true), ("gpt2", "qwen2", false), ("gpt2", "llama-bpe", true), ("gpt2", "gpt-4o", false), ("gpt2", "tekken", true) })
            if (ChatTemplates.AddsBos(ModelWithTemplate(null, tokens, types, ("tokenizer.ggml.model", sort), ("tokenizer.ggml.pre", pre))) != bos) throw new Exception($"BOS with {sort}, {pre}: {!bos}"); else seen++;
        // <|end|> ends an answer, but only a part of one where the vocabulary has other tokens for the answer
        foreach (var (others, ends) in new[] { (new[] { "<|return|>", "<|call|>" }, "</s> <|eot_id|> <|return|> <|call|>"), (new[] { "<|flush|>", "<|calls|>" }, "</s> <|eot_id|> <|flush|> <|calls|>"), (new[] { "<|return|>", "<|flush|>" }, "</s> <|eot_id|> <|end|> <|return|> <|flush|>") })
        {
            string[] all = tokens.Concat(others).ToArray(); var gguf = ModelWithTemplate(null, all, types.Concat(new[] { 3, 3 }).ToArray());
            string got = string.Join(" ", ChatTemplates.EndsOfAnswer(gguf, SentencePieceTokenizer.FromGGUF(gguf)!).Select(i => all[i])); if (got != ends) throw new Exception($"with {string.Join(", ", others)} an answer ends at {got}"); seen++;
        }
        foreach (var (what, template, talk, says) in new[] { ("a template that refuses everything", "{{ raise_exception('not today') }}", new[] { ("user", "Hi") }, "it says: not today"), ("one that writes nothing", "x", new[] { ("user", "Hi") }, "leaves messages out") })
            try { ChatTemplates.BuildChatPrompt(ModelWithTemplate(template, tokens, types), SentencePieceTokenizer.FromGGUF(ModelWithTemplate(null, tokens, types))!, talk); throw new Exception($"{what}: a prompt all the same"); } catch (NotSupportedException e) when (e.Message.Contains(says)) { seen++; }
        if (ChatTemplates.DetectChatFormat(ModelWithTemplate("{% if %}", tokens, types)) != ChatTemplates.ChatFormat.Unknown || ChatTemplates.DetectChatFormat(ModelWithTemplate(null, tokens, types)) != ChatTemplates.ChatFormat.Unknown) throw new Exception("a template that cannot be read, or none"); if (seen != 49) throw new Exception($"{seen} cases");
    });
}
