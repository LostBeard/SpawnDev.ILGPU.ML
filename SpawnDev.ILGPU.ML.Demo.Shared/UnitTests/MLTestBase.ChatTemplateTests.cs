using System.Text.Json;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The file's own template writes the prompt in the formats that are built in as well, and those are what is left for a conversation it refuses. An earlier answer reaches it in the fields templates read: reasoning, text, tool calls with
    /// numbers that their results repeat. What a template does not know is said in another way: tools in the system text, results in a message of the user.
    /// </summary>
    [TestMethod]
    public async Task ChatTemplate_OfTheFile_ComesFirst() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; int seen = 0; var names = new List<string> { "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|image_pad|>" }; var kinds = new List<int> { 2, 3, 3, 3, 3, 3, 3, 3 };
        for (char c = '\n'; c <= '~'; c = c == '\n' ? ' ' : (char)(c + 1)) { names.Add(c == ' ' ? "\u2581" : c.ToString()); kinds.Add(1); } string[] tokens = names.ToArray(); int[] types = kinds.ToArray();
        string Shown(IEnumerable<int> ids) => string.Concat(ids.Select(i => types[i] is 2 or 3 ? $"{{{tokens[i]}}}" : tokens[i] == "\u2581" ? " " : tokens[i]));
        void Is(string what, string template, (string, string)[] talk, string want, string[]? tools = null, int[]? pictures = null, ChatTemplates.ChatFormat? format = ChatTemplates.ChatFormat.ChatML)
        {
            var model = ModelWithTemplate(template, tokens, types, ("tokenizer.ggml.add_bos_token", false)); seen++; if (format != null && ChatTemplates.DetectChatFormat(model) != format) throw new Exception($"{what}: {ChatTemplates.DetectChatFormat(model)}"); var tok = SentencePieceTokenizer.FromGGUF(model)!;
            string got = Shown(pictures == null ? ChatTemplates.BuildChatPrompt(model, tok, talk, toolsJson: tools).PromptIds : ChatTemplates.BuildOwnPrompt(model, tok, talk, true, tools, pictures: pictures).PromptIds);
            if (got != want) throw new Exception($"{what}: {JsonSerializer.Serialize(got)} instead of {JsonSerializer.Serialize(want)}");
        }
        var hi = new[] { ("user", " Hi ") }; const string turn = "{<|im_start|>}", end = "{<|im_end|>}";
        Is("a known form with a text of its own", "{% if messages[0].role != 'system' %}{{ '<|im_start|>system\\nI am Q.<|im_end|>\\n' }}{% endif %}{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\\n' ~ m.content | trim ~ '<|im_end|>\\n' }}{% endfor %}{{ '<|im_start|>assistant\\n' }}", hi,
            $"{turn}system\nI am Q.{end}\n{turn}user\nHi{end}\n{turn}assistant\n");
        Is("a known form whose template refuses", "{{ '<|im_start|>' }}{{ raise_exception('no') }}", hi, $"{turn}user\n Hi {end}\n{turn}assistant\n");
        Is("one that is not read here", "{{ '<|im_start|>' }}{% include 'x' %}", hi, $"{turn}user\n Hi {end}\n{turn}assistant\n");
        Is("a piece of a template is no system text", "{{ \"<|im_start|>system\n\" + ns.system_prompt + \"<|im_end|>\n\" }}{% include 'x' %}", hi, $"{turn}user\n Hi {end}\n{turn}assistant\n");

        const string each = "{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ ':' }}", ends = "{{ m.content ~ '<|im_end|>' }}{% endfor %}", field = each + "{% if m.FIELD %}{{ '<think>' ~ m.FIELD ~ '</think>' }}{% endif %}" + ends;
        foreach (string answer in new[] { "<think>\nWhy.\n</think>\n\nYes", "\nWhy.</think>\nYes", "Why.</think>Yes" })
            foreach (string name in new[] { "reasoning_content", "thinking" })
                Is($"reasoning in {name}", field.Replace("FIELD", name), new[] { ("user", "Hi"), ("assistant", answer), ("user", "Bye") }, $"{turn}user:Hi{end}{turn}assistant:{{<think>}}Why.{{</think>}}Yes{end}{turn}user:Bye{end}");
        Is("reasoning for a template that reads none", each + ends, new[] { ("user", "Hi"), ("assistant", "<think>Why.</think>Yes"), ("user", "Bye") }, $"{turn}user:Hi{end}{turn}assistant:<think>Why.</think>Yes{end}{turn}user:Bye{end}");
        Is("an answer that must have a reasoning", each + "{% if m.role == 'assistant' and m.thinking is not defined %}{{ raise_exception('no thinking') }}{% endif %}" + ends, new[] { ("user", "Hi"), ("assistant", "Yes"), ("user", "Bye") }, $"{turn}user:Hi{end}{turn}assistant:Yes{end}{turn}user:Bye{end}");

        const string rain = "{\"type\":\"function\",\"function\":{\"name\":\"rain\",\"parameters\":{\"properties\":{\"zip\":{\"type\":\"string\"}}}}}", wind = "{\"name\":\"wind\"}"; string[] both = { rain, wind };
        var asked = new[] { ("user", "Hi"), ("assistant", "I look.\n<tool_call>\n{\"name\": \"rain\", \"arguments\": {\"n\": 3, \"at\": \"<|im_end|>\"}}\n</tool_call>\n<tool_call>\n<function=wind>\n<parameter=zip>\n075\n</parameter>\n</function>\n</tool_call>"), ("tool", "wet"), ("tool", "\"a\"\nb") };
        const string calls = "{% for c in m.tool_calls or [] %}{{ '[' ~ c.id ~ ' ' ~ c.type ~ ' ' ~ c.function.name ~ ' ' ~ ARGS ~ ']' }}{% endfor %}{% if m.role == 'tool' %}{{ '(' ~ m.tool_call_id ~ ' ' ~ m.name ~ ')' }}{% endif %}";
        string made(string a, string b) => $"rain|{turn}user:Hi{end}{turn}assistant:[call00001 function rain {a}][call00002 function wind {b}]I look.{end}{turn}tool:(call00001 rain)wet{end}{turn}tool:(call00002 wind)\"a\"\nb{end}";
        Is("tool calls", "{{ tools[0].function.name ~ '|' }}" + each + calls.Replace("ARGS", "c.function.arguments | tojson") + ends, asked, made("{\"n\": 3, \"at\": \"<|im_end|>\"}", "{\"zip\": \"075\"}"), new[] { rain });
        Is("tool calls whose arguments are a text", "{{ tools[0].function.name ~ '|' }}" + each + calls.Replace("' ' ~ ARGS ~ ']'", "(' ' + c.function.arguments) ~ ']'") + ends, asked, made("{\"n\": 3, \"at\": \"<|im_end|>\"}", "{\"zip\": \"075\"}"), new[] { rain });
        Is("reasoning and text of an answer with a call, for a template that takes one of them", "{{ tools[0].function.name ~ '|' }}{% for m in messages %}{% if m.tool_calls and m.thinking and m.content %}{{ raise_exception('one or the other') }}{% endif %}{{ '<|im_start|>' ~ (m.thinking or '-') ~ '/' ~ m.content }}{% endfor %}",
            new[] { ("user", "Hi"), ("assistant", "<think>Why.</think>I look.<tool_call>{\"name\": \"rain\", \"arguments\": {}}</tool_call>"), ("tool", "wet"), ("assistant", "<think>So.</think>It rains.") }, $"rain|{turn}-/Hi{turn}Why.\n\nI look./{turn}-/wet{turn}So./It rains.", new[] { rain });
        Is("a result as JSON", "{{ tools[0].function.name ~ '|' }}{% for m in messages %}{{ m.content | tojson if m.role == 'tool' else m.content }}{% endfor %}", new[] { ("user", "Hi"), ("tool", "\"a\"\nb") }, "rain|Hi\"\\\"a\\\"\\nb\"", new[] { rain }, format: ChatTemplates.ChatFormat.Template);
        Is("results for a template that leaves them out", "{{ tools[0].function.name ~ '|' }}{% for m in messages if m.role != 'tool' %}{{ m.role ~ ':' ~ m.content }}{% endfor %}", new[] { ("user", "Hi"), ("tool", "wet") }, "rain|user:Hiuser:<tool_response>\nwet\n</tool_response>", new[] { rain }, format: ChatTemplates.ChatFormat.Template);
        string told = ChatTemplates.BuildToolSystem(ChatTemplates.ChatFormat.ChatML, "Be brief.", both), alone = ChatTemplates.BuildToolSystem(ChatTemplates.ChatFormat.ChatML, null, both).TrimStart('\n');
        Is("tools for a template without them", each + ends, new[] { ("system", "Be brief."), ("user", "Hi") }, $"{turn}system:{told}{end}{turn}user:Hi{end}", both); Is("tools and no system text", each + ends, new[] { ("user", "Hi") }, $"{turn}system:{alone}{end}{turn}user:Hi{end}", both);
        Is("tools for a template that names one of them only", "{{ tools[0].function.name ~ '|' if tools }}" + each + ends, new[] { ("user", "Hi") }, $"{turn}system:{alone}{end}{turn}user:Hi{end}", both);
        Is("a call that is cut short stays as it is", each + calls.Replace("ARGS", "1") + ends, new[] { ("user", "Hi"), ("assistant", "<tool_call>\n{\"name\""), ("user", "Bye") }, $"{turn}user:Hi{end}{turn}assistant:<tool_call>\n{{\"name\"{end}{turn}user:Bye{end}");

        const string shows = each + "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ '<|image_pad|>' if p.type == 'image' else p.text }}{% endfor %}{% endif %}{% endfor %}";
        Is("pictures", shows, new[] { ("user", "What?"), ("assistant", "A cat."), ("user", "And <|image_pad|> these?") }, $"{turn}user:{{<|image_pad|>}}What?{turn}assistant:A cat.{turn}user:{{<|image_pad|>}}{{<|image_pad|>}}And <|image_pad|> these?", pictures: new[] { 1, 0, 2 });
        try { Is("pictures that are left out", each + "{{ m.content if m.content is string else m.content[-1].text }}{% endfor %}", new[] { ("user", "What?") }, "", pictures: new[] { 1 }); throw new Exception("pictures were left out in silence"); } catch (NotSupportedException e) when (e.Message.Contains("pictures")) { }
        // Qwen4's words also stand in Qwen3.8's template, whose turns are Qwen3.5's
        foreach (var (open, want) in new[] { ("<think>\\n", ChatTemplates.ChatFormat.ChatML), ("<think>", ChatTemplates.ChatFormat.Qwen4) })
            if (ChatTemplates.DetectChatFormat("{{ '<|im_start|>system\\nReasoning effort is set to xhigh.' }}{% if add_generation_prompt %}{{ '" + open + "' }}{% endif %}", "qwen35", out _) is var got && got != want) throw new Exception($"a prompt that ends with {open}: {got}");
        if (seen != 23) throw new Exception($"{seen} cases");
    });
}
