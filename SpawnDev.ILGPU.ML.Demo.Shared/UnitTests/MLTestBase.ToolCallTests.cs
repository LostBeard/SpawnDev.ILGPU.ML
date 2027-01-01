using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// ChatTemplates.ParseToolCalls: the shapes models really write tool calls in, and prose it must leave alone. Seen in Vertex: ministral-3:8b left out the closing brace before the closing tag and llama3.1:8b wrote a comma
    /// before the closing braces (2026-10-16), each time the call was thrown away; llama3.1:8b answered with a pythonic call and nothing else, and nothing ran (2026-10-11).
    /// </summary>
    [TestMethod]
    public async Task ToolCalls_AreParsedAsModelsWriteThem_ProseNever() => await RunTest(async accelerator =>
    {
        foreach (var (text, want) in new (string, (string Name, string? Arguments)[])[]
        {
            ("<tool_call>\n{\"name\": \"come_here\", \"arguments\": {\"player\": \"Aubri\"}}\n</tool_call>", new (string, string?)[] { ("come_here", "{\"player\": \"Aubri\"}") }),
            ("<tool_call> {\"name\": \"build_shape\", \"arguments\": {\"shape\": \"castle\"} </tool_call>", new (string, string?)[] { ("build_shape", "{\"shape\": \"castle\"}") }),
            ("<tool_call>\n{\"name\": \"build_shape\", \"arguments\": {\"shape\": \"house\", \"size\": 5, \"material\": \"\", }}\n</tool_call>", new (string, string?)[] { ("build_shape", null) }),
            // qwen3:0.6b in BrainSpawn (2026-12-27): the last brace is missing, without tags or with the first one only. Cut short inside a string it is no call: what would run is not what the model meant
            ("{\"name\": \"calculate\", \"arguments\": {\"expression\": \"(1234 * 5678)\"}", new (string, string?)[] { ("calculate", "{\"expression\": \"(1234 * 5678)\"}") }), ("<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"(1234 * 5678)\"}", new (string, string?)[] { ("calculate", "{\"expression\": \"(1234 * 5678)\"}") }), ("<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"(1234 * 5678)\"}\n</tool_call>", new (string, string?)[] { ("calculate", "{\"expression\": \"(1234 * 5678)\"}") }),
            ("{\"name\": \"calculate\", \"arguments\": {\"expression\": \"(1234 * 56", Array.Empty<(string, string?)>()), ("<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"(1234 * 56", Array.Empty<(string, string?)>()),
            ("come_here(player='Aubri')", new (string, string?)[] { ("come_here", "{\"player\":\"Aubri\"}") }),
            ("[collect(block=\"dirt\", count=3), stop(), eat(now=True, why=None, speed=1.5)]",
                new (string, string?)[] { ("collect", "{\"block\":\"dirt\",\"count\":3}"), ("stop", "{}"), ("eat", "{\"now\":true,\"why\":null,\"speed\":1.5}") }),
            ("I'm on my way (almost there)!", Array.Empty<(string, string?)>()), ("Sure! come_here(player='Aubri') is what I would do.", Array.Empty<(string, string?)>()), ("That costs f(x) = 2x.", Array.Empty<(string, string?)>()),
            ("print(hello world)", Array.Empty<(string, string?)>()), ("Hi Aubri, how are you?", Array.Empty<(string, string?)>()),
        })
        {
            var calls = ChatTemplates.ParseToolCalls(text);
            if (calls.Count != want.Length) throw new Exception($"{calls.Count} calls in place of {want.Length} in: {text}");
            for (int i = 0; i < want.Length; i++)
                if (calls[i].Name != want[i].Name || want[i].Arguments is { } arguments && calls[i].ArgumentsJson != arguments) throw new Exception($"call {i} is {calls[i].Name} {calls[i].ArgumentsJson} in: {text}");
        }
        foreach (var (json, want) in new[] { ("{\"a\": [1, 2", "{\"a\": [1, 2]}"), ("{\"a\": \"x", "{\"a\": \"x\"}"), ("{\"a\": \"brace } inside\"", "{\"a\": \"brace } inside\"}"), ("{\"a\": 1}", "{\"a\": 1}") })
            if (ChatTemplates.CloseOpenJson(json) != want) throw new Exception($"{json} was closed as {ChatTemplates.CloseOpenJson(json)}");
        // the whole reply, or it is no pythonic call
        foreach (var (reply, only) in new[] { ("come_here(player='Aubri')", true), ("[stop(), eat()]", true), ("On my way! come_here(player='Aubri')", false), ("<tool_call>{\"name\": \"stop\"}</tool_call>", false) })
            if (ChatTemplates.IsOnlyPythonicCalls(reply) != only) throw new Exception($"IsOnlyPythonicCalls is {!only} for: {reply}");
        await Task.CompletedTask;
    });

    /// <summary>
    /// What 8 small models wrote for 960 calls (SpawnDev.AI's tool-count, 2026-12-30): the right call in a slightly wrong notation, which was thrown away or reached the tool with the wrong types. Read whole and letter by letter, and what stays
    /// unreadable: a call that is cut short, and an escape whose meaning is open.
    /// </summary>
    [TestMethod]
    public async Task ToolCalls_SlipsOfSmallModels_AreMended() => await RunTest(async accelerator =>
    {
        string[] tools =
        [
            """{"type":"function","function":{"name":"set_light","parameters":{"type":"object","properties":{"room":{"type":"string"},"brightness":{"type":"integer"}}}}}""",
            """{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"}}}}}""",
            """{"name":"add_items","input_schema":{"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"amount":{"type":"number"}}}},"note":{"anyOf":[{"type":"string"},{"type":"null"}]},"now":{"type":["boolean","null"]}}}}""",
        ];
        const string Light = """{"room": "hall", "brightness": 27}""", Page = """{"path": "C:\\work\\a.txt", "text": "<p class=\"note\">It's 1 o'clock</p>\n<br>"}""";
        foreach (var (text, name, arguments) in new (string, string?, string?)[]
        {
            // Qwen2.5 1.5B and Coder 1.5B, as their templates show it: the right number of braces at the end, one too many, two too many, one too few; without marks, in a fence, two calls
            ("<tool_call>\n{{\"name\": \"set_light\", \"arguments\": " + Light + "}}\n</tool_call>", "set_light", Light), ("<tool_call>\n{{\"name\": \"set_light\", \"arguments\": " + Light + "}\n</tool_call>", "set_light", Light),
            ("<tool_call>\n{{\"name\": \"set_light\", \"arguments\": " + Light + "}}}\n</tool_call>", "set_light", Light), ("<tool_call>\n{{\"name\": \"set_light\", \"arguments\": " + Light + "\n</tool_call>", "set_light", Light),
            ("{{\"name\": \"set_light\", \"arguments\": " + Light + "}}", "set_light", Light), ("```json\n{ {\"name\": \"set_light\", \"arguments\": " + Light + "} }\n```", "set_light", Light),
            ("<tool_call>\n{{\"name\": \"set_light\", \"arguments\": " + Light + "}}\n</tool_call>\n<tool_call>\n{{\"name\": \"set_light\", \"arguments\": " + Light + "}}\n</tool_call>", "set_light set_light", Light),
            // Qwen3: a tab and a line end as such in a string
            ("<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a\", \"text\": \"if x:\\n\tprint(\\\"{\\\")\nend\"}}\n</tool_call>", "write_file", """{"path": "a", "text": "if x:\n\tprint(\"{\")\nend"}"""),
            // a command over two lines: the backslash and the line end behind it are both meant (found by Tuvok)
            ("<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a\", \"text\": \"gcc a.c \\\n -o a\"}}\n</tool_call>", "write_file", """{"path": "a", "text": "gcc a.c \\\n -o a"}"""),
            // Ministral 3: \< in a string, and its own form of a call
            ("[TOOL_CALLS]write_file[ARGS]" + Page.Replace("</p>", "\\</p>"), "write_file", Page), ("<tool_call>{\"name\": \"write_file\", \"arguments\": " + Page.Replace("'", "\\'") + "}</tool_call>", "write_file", Page),
            // Llama 3.2: values as text, also a list; what the tool takes as text stays text, what spells no such value stays as it is
            ("{\"name\": \"set_light\", \"parameters\": {\"room\": \"12\", \"brightness\": \"27\"}}", "set_light", """{"room":"12","brightness":27}"""),
            ("{\"name\": \"set_light\", \"parameters\": {\"room\": \"hall\", \"brightness\": \"27 percent\"}}", "set_light", """{"room": "hall", "brightness": "27 percent"}"""),
            ("{\"name\": \"set_light\", \"parameters\": {\"room\": \"hall\", \"brightness\": \"2.5\"}}", "set_light", """{"room": "hall", "brightness": "2.5"}"""),
            ("{\"name\": \"add_items\", \"parameters\": {\"items\": \"[{\\\"name\\\": \\\"5\\\", \\\"amount\\\": \\\"2.5\\\"}]\", \"note\": \"null\", \"now\": \"True\", \"more\": \"1\"}}", "add_items", """{"items":[{"name":"5","amount":2.5}],"note":"null","now":true,"more":"1"}"""),
            // no call: cut short inside a string, and an escape that may be a folder or a part of a pattern
            ("<tool_call>\n{{\"name\": \"set_light\", \"arguments\": {\"room\": \"ha", null, null), ("<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"C:\\work\\new.txt\", \"text\": \"\"}}\n</tool_call>", null, null),
            // Qwen3 0.6B (Worf, 2027-01-01): the last brackets in the wrong order; a comma before one of them; a brace in place of a bracket in the middle
            ("<tool_call>{\"name\": \"add_items\", \"arguments\": {\"note\": \"a }] b\", \"more\": [\"A. calm\", \"B. wild\"}]}</tool_call>", "add_items", """{"note": "a }] b", "more": ["A. calm", "B. wild"]}"""),
            ("<tool_call>{\"name\": \"add_items\", \"arguments\": {\"note\": \"a\", \"more\": [1, 2,}]}</tool_call>", "add_items", """{"note": "a", "more": [1, 2]}"""),
            ("<tool_call>{\"name\": \"add_items\", \"arguments\": {\"items\": [{\"name\": \"x\"], \"note\": \"a\"}}</tool_call>", null, null),
            // the same for a tool that nobody offered, with words behind it, and cut short: no call
            ("<tool_call>{\"name\": \"ask_user\", \"arguments\": {\"more\": [\"A\", \"B\"}]}</tool_call>", null, null), ("<tool_call>{\"name\": \"add_items\", \"arguments\": {\"more\": [\"A\"}]} and so on</tool_call>", null, null),
            ("<tool_call>{\"name\": \"add_items\", \"arguments\": {\"more\": [\"A\", \"B\"}", null, null),
            // words about braces
            ("Write {{name}} there, or {{ \"title\": 1 }}.", "", null),
        })
            foreach (bool slowly in new[] { false, true })
            {
                var reader = new ChatReplyReader(tools, ""); string shown = ""; void Take(ChatReplyReader.Piece piece) => shown = (piece.TakeBack ? "" : shown) + piece.Answer;
                if (slowly) foreach (char c in text) Take(reader.Push(c.ToString())); else Take(reader.Push(text)); var (reply, last) = reader.Finish(); Take(last);
                string names = string.Join(" ", reply.Calls.Select(c => c.Name)), where = $"{(slowly ? "letter by letter" : "whole")}: {text}";
                if (names != (name ?? "")) throw new Exception($"calls '{names}' in place of '{name}', {where}");
                foreach (var call in reply.Calls) if (call.ArgumentsJson != arguments) throw new Exception($"{call.ArgumentsJson} in place of {arguments}, {where}");
                if ((reply.UnreadCalls.Length > 0) != (name == null)) throw new Exception($"unread: '{reply.UnreadCalls}', {where}");
                if (reply.Answer != (name == "" ? text : "") || shown != reply.Answer) throw new Exception($"answer '{reply.Answer}', shown '{shown}', {where}");
            }
        foreach (var (json, want) in new[] { ("{\"a\": \"x\\\\<\\n\"}", null), ("{\"a\":\n\t1}", null), ("{\"a\": \"\u0001\"}", "{\"a\": \"\\u0001\"}"), ("{\"a\": \"\\\n\"}", "{\"a\": \"\\\\\\n\"}") })
            if (ChatTemplates.MendStrings(json) != (want ?? json)) throw new Exception($"{json} was mended as {ChatTemplates.MendStrings(json)}");
        await Task.CompletedTask;
    });
}
