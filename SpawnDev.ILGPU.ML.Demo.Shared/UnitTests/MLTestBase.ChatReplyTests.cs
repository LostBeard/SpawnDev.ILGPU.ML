using System.Text;
using System.Text.Json.Nodes;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private static readonly string[] ReplyTools =
    {
        "{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"place\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"},\"fine\":{\"type\":\"boolean\"},\"zip\":{\"type\":\"string\"},\"note\":{\"type\":[\"string\",\"null\"]},\"unit\":{\"enum\":[\"C\",\"1\"]},\"of\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]},\"list\":{\"type\":\"array\"}}}}}",
        "{\"name\":\"stop\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}}",
    };
    private const string ReplyArgs = "{\"place\": \"Oslo\", \"days\": 3, \"fine\": true}";

    /// <param name="Late">The text of the call comes as a piece before it is known for one, and is only missing in the finished reply.</param>
    /// <param name="Tools">Whether the model was offered tools.</param>
    private sealed record ReplyCase(string What, string Text, string Reasoning, string Answer, (string Name, string Args)[]? Calls = null, string PromptEnd = "", string Unread = "", bool Thinking = false, bool Late = false, bool Tools = true);

    private static List<ReplyCase> ReplyCases()
    {
        var one = new[] { ("weather", ReplyArgs) }; var two = new[] { ("weather", ReplyArgs), ("stop", "{}") }; const string Json = "{\"name\": \"weather\", \"arguments\": " + ReplyArgs + "}", Stop = "{\"name\": \"stop\", \"arguments\": {}}";
        const string Xml = "<function=weather>\n<parameter=place>\nOslo\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=fine>\nTrue\n</parameter>\n</function>", Keys = "<arg_key>place</arg_key><arg_value>Oslo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value><arg_key>fine</arg_key><arg_value>true</arg_value>";
        string Dsml(string calls, string space) => $"<｜DSML｜{calls}>\n<｜DSML｜{space}invoke name=\"weather\">\n<｜DSML｜{space}parameter name=\"place\" string=\"true\">Oslo</｜DSML｜{space}parameter>\n<｜DSML｜{space}parameter name=\"days\" string=\"false\">3</｜DSML｜{space}parameter>\n<｜DSML｜{space}parameter name=\"fine\" string=\"false\">true</｜DSML｜{space}parameter>\n</｜DSML｜{space}invoke>\n<｜DSML｜{space}invoke name=\"stop\">\n</｜DSML｜{space}invoke>\n</｜DSML｜{calls}>";
        string Xm(string v) => $"<tool_call>\n<function=weather>\n{v}</function>\n</tool_call>"; string P(string k, string v) => $"<parameter={k}>\n{v}\n</parameter>\n";
        const string Hm = "Let me think.\nTwo lines.", Yes = "I look it up.";
        return new()
        {
            // no marks: the text as it is
            new("a plain answer", "  Hello there.\n\nHow are you?\n", "", "  Hello there.\n\nHow are you?\n"), new("nothing", "", "", ""), new("only white space", " \n", "", " \n"),
            new("brackets and marks of others that are none", "a < b, [1], <b>x</b>, <think, <|end|> and [TOOL", "", "a < b, [1], <b>x</b>, <think, <|end|> and [TOOL"), new("a name and a bracket", "Weather (today) is fine: f(x) = 2x.", "", "Weather (today) is fine: f(x) = 2x."),
            // <think>
            new("a thought", "<think>\n" + Hm + "\n</think>\n\nYes.\n", Hm, "Yes."), new("the prompt opened it", Hm + "\n</think>\n\nYes.", Hm, "Yes.", PromptEnd: "assistant\n<think>\n"), new("the prompt did, and nobody said so", Hm + "\n</think>\n\nYes.", Hm, "Yes."),
            new("the prompt closed it again", "Yes.", "", "Yes.", PromptEnd: "assistant\n<think>\n\n</think>\n\n"), new("an empty one", "<think>\n\n</think>\n\nYes.", "", "Yes."), new("a second end of the thought", "<think>\n" + Hm + "\n</think>\n\nOne.</think> Two.", Hm, "One. Two."), new("no end", Hm, Hm, "", PromptEnd: "assistant\n<think>", Thinking: true), new("no end, opened by the model", "<think>" + Hm, Hm, "", Thinking: true),
            new("two", "<think>a</think>One.<think>b\n</think>\nTwo.", "a\n\nb", "One.\nTwo."), new("the end twice", "<think>a</think>\n</think>\nYes.", "a", "Yes."), new("Mistral", "[THINK]" + Hm + "[/THINK]Yes.", Hm, "Yes."), new("Seed", "<seed:think>\n" + Hm + "</seed:think>Yes.", Hm, "Yes."),
            new("K2", "<ifm|think_fast>\n" + Hm + "\n</ifm|think_fast>\nYes.", Hm, "Yes."), new("Gemma", "<|channel>thought\n" + Hm + "<channel|>Yes.", Hm, "Yes."), new("Gemma, empty", "<|channel>thought\n<channel|>Yes.", "", "Yes."), new("Gemma, opened by the prompt", Hm + "<channel|>Yes.", Hm, "Yes.", PromptEnd: "model\n<|channel>thought\n"),
            // messages
            new("gpt-oss", "<|channel|>analysis<|message|>" + Hm + "<|end|><|start|>assistant<|channel|>final<|message|>Yes.<|return|>", Hm, "Yes.", PromptEnd: "<|start|>assistant"), new("gpt-oss, as it is decoded", "<|channel|>analysis<|message|>" + Hm + "<|start|>assistant<|channel|>final<|message|>Yes.", Hm, "Yes.", PromptEnd: "<|start|>assistant"),
            new("gpt-oss, no prompt known", "<|channel|>analysis<|message|>" + Hm + "<|start|>assistant<|channel|>final<|message|>Yes.", Hm, "Yes."),
            new("gpt-oss, a call", "<|channel|>analysis<|message|>" + Hm + "<|start|>assistant<|channel|>commentary<|message|>" + Yes + "<|start|>assistant to=functions.weather<|channel|>commentary json<|message|>" + ReplyArgs, Hm, Yes, one, "<|start|>assistant"),
            new("gpt-oss, the receiver behind the channel", "<|channel|>commentary to=functions.weather <|constrain|>json<|message|>" + ReplyArgs + "<|call|>", "", "", one, "<|start|>assistant"), new("gpt-oss, the receiver first", " to=functions.weather<|channel|>commentary json<|message|>" + ReplyArgs, "", "", one, "<|start|>assistant"),
            new("gpt-oss, the receiver first, no prompt known", " to=functions.weather<|channel|>commentary json<|message|>" + ReplyArgs, "", "", one), new("gpt-oss, a call in the analysis", "<|channel|>analysis to=functions.stop<|message|>{}", "", "", new[] { ("stop", "{}") }, "<|start|>assistant"),
            new("gpt-oss, no arguments that can be read", "<|channel|>commentary to=functions.weather<|message|>Oslo", "", "", null, "<|start|>assistant", "weatherOslo"), new("gpt-oss, the prompt began the answer", "Yes.", "", "Yes.", PromptEnd: "<|start|>assistant<|channel|>final<|message|>"),
            new("Muse", " to=self<|message|>" + Hm + "<|eom|><|start|>assistant to=commentary<|message|>" + Yes + "<|eom|><|start|>assistant to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n<atem:parameter name=\"place\">Oslo</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n<atem:parameter name=\"fine\">True</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", Hm, Yes, one, "<|start|>assistant"),
            new("Inkling", "<|content_thinking|>" + Hm + "<|end_message|><|message_model|><|content_text|>" + Yes + "<|message_model|>weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":" + ReplyArgs + "}<|end_message|><|message_model|>stop<|content_invoke_tool_json|>{\"name\":\"stop\",\"args\":{}}", Hm, Yes, two, "<|message_model|>"),
            new("Inkling, a call in words", "<|message_model|>shell<|content_invoke_tool_text|>ls -la", "", "", null, "", "shellls -la"), new("two answers", "<|channel|>commentary<|message|>One.<|start|>assistant<|channel|>final<|message|>Two.", "", "One.\n\nTwo.", PromptEnd: "<|start|>assistant"),
            new("and about the second mark alone", "The text comes behind the mark <|message|> and ends with <|end|>.", "", "The text comes behind the mark <|message|> and ends with <|end|>."), new("somebody writes about messages", "In this format a turn begins with <|start|> and the text comes behind <|message|>, as you see.", "", "In this format a turn begins with <|start|> and the text comes behind <|message|>, as you see."),
            // calls
            new("ChatML", Yes + "\n<tool_call>\n" + Json + "\n</tool_call>\n<tool_call>\n" + Stop + "\n</tool_call>", "", Yes, two), new("ChatML behind a thought", Hm + "\n</think>\n\n<tool_call>\n" + Json + "\n</tool_call>", Hm, "", one, "<think>\n"), new("text around a call", "One.\n<tool_call>" + Json + "</tool_call>\nTwo.", "", "One.\n\nTwo.", one),
            new("arguments as a text", "<tool_call>{\"name\":\"weather\",\"arguments\":\"" + ReplyArgs.Replace("\"", "\\\"") + "\"}</tool_call>", "", "", one), new("a function in it", "<tool_call>{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"parameters\":" + ReplyArgs + "}}</tool_call>", "", "", one), new("a list in one block", "<tool_call>[" + Json + ", " + Stop + "]</tool_call>", "", "", two),
            new("a comma too many", "<tool_call>{\"name\": \"weather\", \"arguments\": {\"place\": \"Oslo\", \"days\": 3, \"fine\": true, }}</tool_call>", "", "", one), new("a brace too few", "<tool_call>{\"name\": \"weather\", \"arguments\": " + ReplyArgs + "</tool_call>", "", "", one), new("the end is missing, the call is whole", "<tool_call>\n" + Json, "", "", one),
            new("cut short", Yes + "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"place\": \"Os", "", Yes, null, "", "<tool_call>{\"name\": \"weather\", \"arguments\": {\"place\": \"Os"), new("the second one cut short", "<tool_call>" + Stop + "</tool_call><tool_call>{\"na", "", "", new[] { ("stop", "{}") }, "", "<tool_call>{\"na"),
            new("no call in it", "<tool_call>Oslo, please!</tool_call>", "", "", null, "", "<tool_call>Oslo, please!</tool_call>"), new("arguments that are none", "<tool_call>{\"name\": \"weather\", \"arguments\": 3}</tool_call>", "", "", null, "", "<tool_call>{\"name\": \"weather\", \"arguments\": 3}</tool_call>"),
            new("Qwen3.5", "<think>\n" + Hm + "\n</think>\n\n" + Yes + "\n\n<tool_call>\n" + Xml + "\n</tool_call>\n<tool_call>\n<function=stop>\n</function>\n</tool_call>", Hm, Yes, two), new("in one line", "<tool_call><function=weather><parameter=place>Oslo</parameter><parameter=days>3</parameter><parameter=fine>true</parameter></function></tool_call>", "", "", one),
            new("the first tag forgotten", Yes + "\n" + Xml + "\n</tool_call>", "", Yes, one), new("two functions in one block", "<tool_call>\n" + Xml + "\n<function=stop>\n</function>\n</tool_call>", "", "", two), new("Qwen3.5, cut short", "<tool_call>\n<function=weather>\n<parameter=place>\nOs", "", "", null, "", "<tool_call><function=weather>\n<parameter=place>\nOs"),
            new("Seed", "<seed:tool_call>\n<function=weather>\n<parameter=place>Oslo</parameter>\n<parameter=days>3</parameter>\n<parameter=fine>true</parameter>\n</function>\n</seed:tool_call>", "", "", one), new("Llama's functions", "<function=weather>" + ReplyArgs + "</function>", "", "", one),
            new("GLM", "<think>" + Hm + "</think>" + Yes + "<tool_call>weather" + Keys + "</tool_call><tool_call>stop</tool_call>", Hm, Yes, two), new("GLM in lines", "<tool_call>weather\n" + Keys.Replace("><", ">\n<") + "\n</tool_call>", "", "", one), new("GLM, a value forgotten", "<tool_call>weather<arg_key>place</arg_key><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>", "", "", null, "", "<tool_call>weather<arg_key>place</arg_key><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"),
            new("K2", "<ifm|tool_calls>\n<ifm|tool_call>weather\n" + Keys.Replace("<arg", "<ifm|arg").Replace("</arg", "</ifm|arg").Replace("</ifm|arg_key><ifm|arg_value>Oslo", "</ifm|arg_key>\n<ifm|arg_type>string</ifm|arg_type>\n<ifm|arg_value>Oslo") + "\n</ifm|tool_call>\n<ifm|tool_call>stop\n</ifm|tool_call>\n</ifm|tool_calls>", "", "", two),
            new("DeepSeek 4.1", Hm + "</think>" + Yes + "\n\n" + Dsml(" calls", " "), Hm, Yes, two, "<think>"), new("DeepSeek 3.2", Yes + "\n\n" + Dsml("function_calls", ""), "", Yes, two),
            new("DeepSeek V3", "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather\n```json\n" + ReplyArgs + "\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>stop\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>", "", "", two), new("DeepSeek V3.1", "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>weather<｜tool▁sep｜>" + ReplyArgs + "<｜tool▁call▁end｜><｜tool▁calls▁end｜>", "", "", one),
            new("LFM2.5", "<|tool_call_start|>[weather(place='Oslo', days=3, fine=True), stop()]<|tool_call_end|>" + Yes, "", Yes, two), new("Mistral", Yes + "[TOOL_CALLS]weather[ARGS]" + ReplyArgs + "[TOOL_CALLS]stop[ARGS]{}", "", Yes, two), new("Mistral with ids", "[TOOL_CALLS]weather[CALL_ID]abc123def[ARGS]" + ReplyArgs, "", "", one), new("Mistral, a list", "[TOOL_CALLS] [" + Json + ", " + Stop + "]", "", "", two),
            new("Mistral, cut short", "[TOOL_CALLS]weather[ARGS]{\"pla", "", "", null, "", "[TOOL_CALLS]weather[ARGS]{\"pla"), new("Granite 3, Phi-4", "<|tool_call|>[" + Json + "]<|/tool_call|>", "", "", one), new("Gemma 4", Yes + "<|tool_call>call:weather{place:<|\"|>Oslo<|\"|>,days:3,fine:true}<tool_call|><|tool_call>call:stop{}<tool_call|>", "", Yes, two),
            new("Llama 3", "<|python_tag|>{\"name\": \"weather\", \"parameters\": " + ReplyArgs + "}", "", "", one), new("Llama 3 in Python", "<|python_tag|>weather(place=\"Oslo\", days=3, fine=True)", "", "", one),
            // without marks
            new("bare JSON", Json, "", "", one), new("bare JSON, fenced", "```json\n" + Json + "\n```", "", "", one), new("two of them", Json + "\n" + Stop, "", "", two), new("bare JSON behind a thought", "<think>a</think>\n" + Json, "a", "", one), new("Python", "weather(place='Oslo', days=3, fine=True)", "", "", one), new("Python in a list", "[weather(place='Oslo', days=3, fine=True), stop()]", "", "", two),
            new("bare JSON and more", Json + "\nI wait.", "", "I wait.", one), new("bare JSON at the end", "I look:\n```json\n" + Json + "\n```\nOne moment.", "", "I look:\n\nOne moment.", one, Late: true), new("no marks, a brace too few", Json[..^1], "", "", one),
            new("no marks, a brace too few, fenced", "```json\n" + Json[..^1] + "\n```", "", "", one), new("no marks, the second one lacks a brace", Stop + "\n" + Json[..^1] + "\n", "", "", new[] { two[1], two[0] }), new("no marks, a brace too few behind text", "I look:\n" + Json[..^1], "", "I look:", one, Late: true),
            new("no marks, cut short in its arguments", Json[..^2], "", Json[..^2]), new("no marks, cut short behind an object in its arguments", "{\"name\": \"weather\", \"arguments\": {\"place\": {\"a\": 1}", "", "{\"name\": \"weather\", \"arguments\": {\"place\": {\"a\": 1}"),
            new("no marks, a brace too few, nobody offered it", "{\"name\": \"order\", \"arguments\": {}", "", "{\"name\": \"order\", \"arguments\": {}"), new("no marks, cut short before its arguments", "{\"name\": \"weather\"", "", "{\"name\": \"weather\""),
            new("the end and a brace are missing", "<tool_call>\n" + Json[..^1], "", "", one), new("the end is missing, cut short in its arguments", "<tool_call>" + Json[..^2], "", "", null, "", "<tool_call>" + Json[..^2]), new("arguments as a text, a brace too few", "{\"name\":\"weather\",\"arguments\":\"" + ReplyArgs.Replace("\"", "\\\"") + "\"", "", "", one),
            new("Inkling, cut short", "<|message_model|>weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":{\"place\":\"Os", "", "", null, "", "weather{\"name\":\"weather\",\"args\":{\"place\":\"Os"), new("Gemma 4, cut short behind an object", "<|tool_call>call:weather{place:{a:1}", "", "", null, "", "<|tool_call>call:weather{place:{a:1}"),
            new("a tool that nobody offered", "{\"name\": \"order\", \"arguments\": {}}", "", "{\"name\": \"order\", \"arguments\": {}}"), new("an answer in JSON", "{\"a\": [1, 2]}", "", "{\"a\": [1, 2]}"),
            new("a function that is no tool", "print(x=1)", "", "print(x=1)"), new("nobody asked for calls", Json, "", Json, Tools: false), new("nobody did, and it calls", "<tool_call>" + Json + "</tool_call>", "", "", one, Tools: false),
            new("the thought was not closed", Hm + "\n<tool_call>\n" + Json + "\n</tool_call>", Hm, "", one, "<think>\n", Late: true), new("the thought was not closed, two calls", Hm + "\n<tool_call>\n" + Json + "\n</tool_call>\n<tool_call>" + Stop + "</tool_call>", Hm, "", two, "<think>\n", Late: true),
            new("a call in a thought is none", "<think>Shall I write <tool_call>" + Json + "</tool_call>? No.</think>No.", "Shall I write <tool_call>" + Json + "</tool_call>? No.", "No."),
            // values
            new("a text that looks like a number", Xm(P("zip", "01234") + P("place", "12345") + P("note", "None") + P("unit", "1") + P("of", "7") + P("list", "[1, \"a\"]") + P("days", "three") + P("fine", "False")), "", "", new[] { ("weather", "{\"zip\":\"01234\",\"place\":\"12345\",\"note\":null,\"unit\":\"1\",\"of\":\"7\",\"list\":[1,\"a\"],\"days\":\"three\",\"fine\":false}") }),
            new("lines, quotes and white space in a text", Xm(P("place", "  a \"b\"\n\n<i>\\n</i>\t\n")), "", "", new[] { ("weather", "{\"place\":\"  a \\\"b\\\"\\n\\n<i>\\\\n</i>\\t\\n\"}") }), new("an unknown parameter", Xm(P("more", "5") + P("other", "None") + P("text", "five")), "", "", new[] { ("weather", "{\"more\":5,\"other\":null,\"text\":\"five\"}") }),
            new("no declaration", Xm(P("zip", "12")).Replace("weather", "order"), "", "", new[] { ("order", "{\"zip\":12}") }), new("DSML says that it is a text", "<｜DSML｜function_calls><｜DSML｜invoke name=\"weather\"><｜DSML｜parameter name=\"days\" string=\"true\">3</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>", "", "", new[] { ("weather", "{\"days\":\"3\"}") }),
            new("Python's values", "<|tool_call_start|>[weather(place='it\\'s\\n\\u00e5\\x41\\U0001F600 \\\\ \\d', list=[1, -2.5, (3,), {'a': None, \"b\": [], 'c': {}}, 1e3], note=\"\"\"a \"b\"\nc\"\"\", zip='')]<|tool_call_end|>", "", "", new[] { ("weather", "{\"place\":\"it's\\n\\u00e5A\\ud83d\\ude00 \\\\ \\\\d\",\"list\":[1,-2.5,[3],{\"a\":null,\"b\":[],\"c\":{}},1000],\"note\":\"a \\\"b\\\"\\nc\",\"zip\":\"\"}") }),
            new("Python that is none", "<|tool_call_start|>[weather(place=Oslo)]<|tool_call_end|>", "", "", null, "", "<|tool_call_start|>[weather(place=Oslo)]<|tool_call_end|>"),
        };
    }

    /// <summary>
    /// A reply in its parts, in every form that chat templates of published models have for reasoning and tool calls: read whole, letter by letter, and in two pieces cut at every place. The pieces must add up to the finished reply, and nothing may be
    /// lost: what cannot be read is named.
    /// </summary>
    [TestMethod]
    public async Task ChatReply_EveryForm_IsReadInItsParts() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; int seen = 0; var wrong = new List<string>();
        foreach (var c in ReplyCases())
        {
            var tools = c.Tools ? ReplyTools : null; seen++;
            try
            {
                Check(c, "whole", ChatTemplates.ReadReply(c.Text, tools, c.PromptEnd)); Check(c, "letter by letter", Pieces(c, c.Text.Select(l => l.ToString())));
                for (int cut = 0; cut <= c.Text.Length; cut++) Check(c, $"cut at {cut}", Pieces(c, new[] { c.Text[..cut], c.Text[cut..] }));
            }
            catch (Exception e) { wrong.Add(e.Message); }

            ChatReply Pieces(ReplyCase c, IEnumerable<string> texts)
            {
                var reader = new ChatReplyReader(tools, c.PromptEnd); string reasoning = "", answer = ""; void Add(ChatReplyReader.Piece p) { if (p.TakeBack) answer = ""; reasoning += p.Reasoning; answer += p.Answer; }
                foreach (string text in texts) Add(reader.Push(text)); var (reply, last) = reader.Finish(); Add(last); if (!c.Late && (reasoning != reply.Reasoning || answer != reply.Answer)) throw new Exception($"{c.What}: the pieces give {Show(reasoning)} and {Show(answer)}, the reply {Show(reply.Reasoning)} and {Show(reply.Answer)}");
                return reply;
            }
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {seen}: " + string.Join(" | ", wrong));
        Console.WriteLine($"[ChatReply] {seen} replies, each whole, by letters and cut at every place"); if (seen < 80) throw new Exception($"only {seen} replies");

        static string Show(string s) => "'" + s.Replace("\n", "\\n") + "'";
        static void Check(ReplyCase c, string how, ChatReply got)
        {
            string at = $"{c.What}, {how}: "; if (got.Reasoning != c.Reasoning) throw new Exception(at + $"the reasoning is {Show(got.Reasoning)}, expected {Show(c.Reasoning)}"); if (got.Answer != c.Answer) throw new Exception(at + $"the answer is {Show(got.Answer)}, expected {Show(c.Answer)}");
            if (got.UnreadCalls != c.Unread) throw new Exception(at + $"unread is {Show(got.UnreadCalls)}, expected {Show(c.Unread)}"); if (got.StillReasoning != c.Thinking) throw new Exception(at + $"still reasoning: {got.StillReasoning}"); if (got.Text != c.Text) throw new Exception(at + $"the text is {Show(got.Text)}"); var want = c.Calls ?? Array.Empty<(string Name, string Args)>();
            if (got.Calls.Count != want.Length) throw new Exception(at + $"{got.Calls.Count} calls instead of {want.Length}: {string.Join(", ", got.Calls)}");
            for (int i = 0; i < want.Length; i++) if (got.Calls[i].Name != want[i].Name || !JsonNode.DeepEquals(JsonNode.Parse(got.Calls[i].ArgumentsJson), JsonNode.Parse(want[i].Args))) throw new Exception(at + $"call {i} is {got.Calls[i].Name} {got.Calls[i].ArgumentsJson}, expected {want[i].Name} {want[i].Args}");
        }
    });

    /// <summary>An answer comes while it is written, also where tools are offered: only what can still become a mark or a call waits, and with a prompt that opened the reasoning nothing is ever taken back.</summary>
    [TestMethod]
    public async Task ChatReply_AnAnswerDoesNotWait() => await RunPureTest(async () =>
    {
        await Task.CompletedTask;
        foreach (string start in new[] { "That ", "Weather in ", "Wea ", "Hello, ", "[1] ", "`x` ", "1. " })
        {
            var reader = new ChatReplyReader(ReplyTools); string got = reader.Push(start).Answer; if (got != start.TrimEnd()) throw new Exception($"'{start}' gives '{got}'"); got = reader.Push("and more <").Answer; if (got != " and more") throw new Exception($"behind '{start}': '{got}'");
            got = reader.Push("b>").Answer; if (got != " <b>") throw new Exception($"no mark, behind '{start}': '{got}'");
        }
        var thinking = new ChatReplyReader(ReplyTools, "<think>\n"); if (thinking.Push("Let me") is not { Reasoning: "Let me", Answer: "", TakeBack: false } || thinking.Push(" see.\n</thi") is not { Reasoning: " see.", TakeBack: false } || thinking.Push("nk>\n\nYes") is not { Reasoning: "", Answer: "Yes", TakeBack: false }) throw new Exception("a thought that the prompt opened");
        var blind = new ChatReplyReader(); if (blind.Push("Let me see.") is not { Answer: "Let me see.", TakeBack: false } || blind.Push("\n</think>\n\nYes") is not { Reasoning: "Let me see.", Answer: "Yes", TakeBack: true } || blind.Push(".").TakeBack) throw new Exception("a thought that nobody knew of");
    });

    /// <summary>What a model writes when it goes wrong, or a stranger puts into a text: many marks, brackets without an end, deep nesting. Each is read in one pass, so a text ten times as long takes ten times as long, and none ends the process.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ChatReply_LongTextsOfMarks_AreReadInOnePass() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; int times = OperatingSystem.IsBrowser() ? 2_000 : 40_000; var clock = System.Diagnostics.Stopwatch.StartNew();
        foreach (string part in new[]
        {
            "<think>", "</think>", "<think>a</think>b", "<tool_call>", "</tool_call>", "<tool_call></tool_call>", "<function=", "<function=f>", "<function=f><parameter=a>", "<function=f></function>", "<|start|>", "<|start|>a<|message|>b", "<|channel|>analysis<|message|>", "<|channel|>", "<|message|>", "a b c d e f <|message|>", "[TOOL_CALLS]", "[TOOL_CALLS]a[ARGS]{",
            "<|tool_call>call:a{", "<|tool_call>call:a{b:[", "invoke name=\"", "<atem:function_calls><atem:invoke name=\"a\">", "<｜DSML｜function_calls>", "<｜DSML｜invoke name=\"a\">", "<arg_key>", "<tool_call>a<arg_key>b</arg_key>", "{", "{\"a\":", "{}", "[", "\"", "a(", "a(b=[", "<|tool_call_start|>[a(b=(", "<", "<|channel>", " ", "\n<", "```json", "<｜tool▁call▁begin｜>",
        })
        {
            string text = new StringBuilder().Insert(0, part, times).ToString(); long t = clock.ElapsedMilliseconds; foreach (string before in new[] { "", "<tool_call>", "<think>", "<tool_call>{\"name\":\"stop\",\"arguments\":" })
            {
                var reply = ChatTemplates.ReadReply(before + text, ReplyTools); if (reply.Calls.Count > times) throw new Exception($"'{before}' and {times} times '{part}': {reply.Calls.Count} calls");
            }
            if (clock.ElapsedMilliseconds - t is > 4000 and var ms) throw new Exception($"{times} times '{part}' took {ms} ms");
        }
    });

    /// <summary>
    /// A reader made for a model: marks that are control tokens of its vocabulary come through the tokenizer, the ends of turns do not; a user-defined piece of a byte-level vocabulary is written as it is; the end of the prompt says whether a thought
    /// is open; and the marks of other models are words here.
    /// </summary>
    [TestMethod]
    public async Task ChatReply_ReaderForAModel() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; string[] tokens = { "<|im_start|>", "<|im_end|>", "<think>", "</think>", "assistant", "\u010a", "Hm", "Yes", "[TOOL_CALLS]", "[ARGS]", "stop", "{}", "  ", "\uFF5CDSML\uFF5C", "\u0120<|start|>", "<|start|>x" }; int[] types = { 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 1, 1, 4, 4, 1, 1 };
        var model = ModelWithTemplate("{{ '[TOOL_CALLS]' }}", tokens, types, ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2"), ("tokenizer.ggml.merges", new[] { "H m" })); var tok = SentencePieceTokenizer.FromGGUF(model)!; int Id(string t) => Array.IndexOf(tokens, t);
        foreach (var (token, text) in new[] { ("<|im_start|>", ""), ("<|im_end|>", ""), ("<think>", "<think>"), ("[TOOL_CALLS]", "[TOOL_CALLS]"), ("[ARGS]", "[ARGS]"), ("\u010a", "\n"), ("  ", "  "), ("\uFF5CDSML\uFF5C", "\uFF5CDSML\uFF5C"), ("\u0120<|start|>", " <|start|>") })
            if (tok.Decode(new[] { Id(token) }) != text) throw new Exception($"{token} is decoded as '{tok.Decode(new[] { Id(token) })}'");
        int[] prompt = { Id("Hm"), Id("<think>"), Id("<|im_end|>"), Id("<|im_start|>"), Id("assistant"), Id("\u010a"), Id("<think>"), Id("\u010a") }; if (ChatTemplates.EndOfPrompt(tok, prompt) != "assistant\n<think>\n" || ChatTemplates.EndOfPrompt(tok, prompt[..4]) != "") throw new Exception($"the prompt ends with '{ChatTemplates.EndOfPrompt(tok, prompt)}'");
        ChatReply Read(int[] prompt, params string[] reply) { var reader = ChatTemplates.ReaderFor(model, tok, prompt, ReplyTools); var stream = tok.CreateStreamingDecoder(); foreach (string t in reply) reader.Push(stream.Push(Id(t))); reader.Push(stream.Finish()); return reader.Finish().Reply; }
        var open = Read(prompt, "Hm", "\u010a", "</think>", "\u010a", "Yes", "[TOOL_CALLS]", "stop", "[ARGS]", "{}", "<|im_end|>"); if (open is not { Reasoning: "Hm", Answer: "Yes", Calls: [{ Name: "stop", ArgumentsJson: "{}" }], UnreadCalls: "" }) throw new Exception($"{open}, {string.Join(", ", open.Calls)}, unread '{open.UnreadCalls}'");
        var words = Read(prompt[..6], "Yes", "\u0120<|start|>", "Hm", "<|start|>x"); if (words.Answer != "Yes <|start|>Hm<|start|>x" || words.Reasoning != "") throw new Exception($"another model's mark: {words}");
    });

    /// <summary>What a template writes behind the assistant's text ends an answer, whatever its name: an end mark nobody knows, or the mark that begins the next turn. A mark that ends one message of several does not, and neither does a word.</summary>
    [TestMethod]
    public async Task ChatReply_TheTemplateSaysWhatEndsAnAnswer() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; string[] tokens = { "<unk>", "<s>", "</s>", "<|over|>", "<|user|>", "<|assistant|>", "<|end|>", "<|message|>", "a", "[/over]" }; int[] types = { 2, 3, 3, 3, 3, 3, 3, 3, 1, 1 };
        foreach (var (what, template, want) in new[]
        {
            ("a mark nobody knows", "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% if m.role == 'assistant' %}<|over|>{% endif %}{% endfor %}<|assistant|>", "</s> <|end|> <|over|>"), ("the next turn, on a new line", "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}<|assistant|>", "</s> <|end|> <|user|>"),
            ("the known one", "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}</s>{% endfor %}", "</s> <|end|>"), ("a word", "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}[/over]{% endfor %}", "</s> <|end|>"),
            ("messages", "{% for m in messages %}<|{{ m.role }}|><|message|>{{ m.content }}<|over|>{% endfor %}", "</s> <|end|>"), ("no such conversation", "{% if messages | length > 1 %}{{ raise_exception('one at a time') }}{% endif %}{{ messages[0].content }}<|over|>", "</s> <|end|>"),
        })
        {
            var model = ModelWithTemplate(template, tokens, types, ("tokenizer.ggml.eos_token_id", 2)); var tok = SentencePieceTokenizer.FromGGUF(model)!;
            for (int again = 0; again < 2; again++) { string got = string.Join(" ", ChatTemplates.BuildChatPrompt(model, tok, new[] { ("user", "a") }).StopTokenIds.Select(i => tokens[i])); if (got != want) throw new Exception($"{what}: '{got}' instead of '{want}'"); }
        }
        // a file whose end of a text is a plain word: the number is wrong when the template ends an answer with a mark, and stays when it does not
        foreach (var (end, want) in new[] { ("<|over|>", "<|over|>"), ("[/over]", "a") })
            if (SentencePieceTokenizer.FromGGUF(ModelWithTemplate("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}" + end + "{% endfor %}<|assistant|>", tokens, types, ("tokenizer.ggml.eos_token_id", 8)))!.EosId is var id && tokens[id] != want)
                throw new Exception($"the file names the word 'a' as the end, the template writes {end}: {tokens[id]}");
    });

    /// <summary>What a tool returned, for a file whose template cannot be read: the format built in for it writes the result where such a model looks for it, and never as a role that it does not have.</summary>
    [TestMethod]
    public async Task ChatReply_ResultsOfTools_InTheBuiltInFormats() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; var names = new List<string> { "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<start_of_turn>", "<end_of_turn>" }; var kinds = new List<int> { 2, 3, 3, 3, 3, 3, 3, 3, 3, 3 };
        for (char c = '\n'; c <= '~'; c = c == '\n' ? ' ' : (char)(c + 1)) { names.Add(c == ' ' ? "\u2581" : c.ToString()); kinds.Add(1); } string[] tokens = names.ToArray();
        foreach (var (mark, format, want) in new[]
        {
            ("<|im_start|>", ChatTemplates.ChatFormat.ChatML, "<|im_start|>user\n<tool_response>\nwet\n</tool_response><|im_end|>"), ("<|start_header_id|>", ChatTemplates.ChatFormat.Llama3, "<|start_header_id|>ipython<|end_header_id|>\n\nwet<|eot_id|>"),
            ("<start_of_turn>", ChatTemplates.ChatFormat.Gemma, "<start_of_turn>user\n<tool_response>\nwet\n</tool_response><end_of_turn>"),
        })
        {
            var model = ModelWithTemplate(mark + "{% no such thing %}", tokens, kinds.ToArray(), ("tokenizer.ggml.bos_token_id", 1), ("tokenizer.ggml.eos_token_id", 2)); var tok = SentencePieceTokenizer.FromGGUF(model)!; if (ChatTemplates.DetectChatFormat(model) != format) throw new Exception($"{mark} is {ChatTemplates.DetectChatFormat(model)}");
            string text = string.Concat(ChatTemplates.BuildChatPrompt(model, tok, new[] { ("user", "Hi"), ("assistant", "I look."), ("tool", "wet") }).PromptIds.Select(i => tokens[i].Replace('\u2581', ' ')));
            if (!text.Contains(want, StringComparison.Ordinal)) throw new Exception($"{format}: the result is not there as '{want.Replace("\n", "\\n")}': '{text.Replace("\n", "\\n")}'");
        }
    });

    /// <summary>
    /// The pipeline gives a reply in its parts while it is written. A tiny model with random weights writes a jumble of words and marks, so every sort of piece comes up: together they are the reply, and the reply is what a reader finds in the text
    /// that the same seed gives without it.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task ChatReply_ThePipelineGivesItsParts() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("the generator does not run on WebGL"); string[] marks = { "<think>", "</think>", "<tool_call>", "</tool_call>" };
        string[] tokens = Enumerable.Range(0, 256).Select(i => i < 3 ? new[] { "<unk>", "<s>", "</s>" }[i] : i < 7 ? marks[i - 3] : i % 6 == 0 ? $"<{marks[i / 6 % 4][1..^1]}>" : i % 6 == 1 ? "{\"name\":\"stop\",\"arguments\":{}}" : $"\u2581w{i}").ToArray(); int[] types = tokens.Select((_, i) => i < 7 ? 3 : 1).ToArray();
        const int Embd = 32, Ffn = 48; var rng = new Random(9); (string, long[], GGMLType, byte[]) F32(string name, float center, float spread, params long[] ne)
        {
            var data = new float[ne.Aggregate(1L, (n, d) => n * d)]; for (int i = 0; i < data.Length; i++) data[i] = center + spread * (rng.NextSingle() - 0.5f); return (name, ne, GGMLType.F32, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        }
        var tensors = new List<(string, long[], GGMLType, byte[])> { F32("token_embd.weight", 0, 1, Embd, 256), F32("blk.0.attn_norm.weight", 1, 0.2f, Embd), F32("blk.0.ffn_norm.weight", 1, 0.2f, Embd), F32("output_norm.weight", 1, 0.2f, Embd), F32("blk.0.ffn_gate.weight", 0, 0.5f, Embd, Ffn), F32("blk.0.ffn_up.weight", 0, 0.5f, Embd, Ffn), F32("blk.0.ffn_down.weight", 0, 0.5f, Ffn, Embd) };
        foreach (string part in new[] { "q", "k", "v", "output" }) tensors.Add(F32($"blk.0.attn_{part}.weight", 0, 0.5f, Embd, Embd));
        byte[] bytes = SerializeGGUF(tensors, new (string, object)[] { ("general.architecture", "llama"), ("llama.embedding_length", (uint)Embd), ("llama.block_count", 1u), ("llama.attention.head_count", 4u), ("llama.attention.head_count_kv", 4u), ("llama.vocab_size", 256u), ("llama.feed_forward_length", (uint)Ffn), ("llama.context_length", 128u), ("tokenizer.ggml.model", "llama"), ("tokenizer.ggml.tokens", tokens), ("tokenizer.ggml.scores", tokens.Select((_, i) => (float)-i).ToArray()), ("tokenizer.ggml.token_type", types),
            ("tokenizer.ggml.bos_token_id", 1u), ("tokenizer.ggml.eos_token_id", 2u), ("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}<think>") });
        using var file = new MemoryStream(bytes); using var pipe = await GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, file, maxSeqLen: 128); int pieces = 0, thoughts = 0, answers = 0, calls = 0; bool keeps = GgufGenerator.EnablePrefixCache; GgufGenerator.EnablePrefixCache = false;        // the same prompt, computed the same way each time
        try { for (int seed = 1; seed <= 3; seed++) await One(seed); } finally { GgufGenerator.EnablePrefixCache = keeps; }
        Console.WriteLine($"[ChatReply] {pieces} pieces, {thoughts} and {answers} characters, {calls} calls"); if (pieces < 20 || thoughts == 0 || answers == 0) throw new Exception($"{pieces} pieces, {thoughts} characters of reasoning, {answers} of answers: nothing was tested");

        async Task One(int seed)
        {
            GenerationConfig Config() => new() { Strategy = "top_p", TopP = 1f, Temperature = 3f, Seed = seed, MaxNewTokens = 24 }; var talk = new[] { ("user", "w10 w11") }; string reasoning = "", answer = ""; bool late = false;
            string plain = await pipe.GenerateAsync(talk, Config()), same = (await pipe.ReplyAsync(talk, Config())).Text; if (same != plain) throw new Exception($"seed {seed}: the reply is '{same}', the text '{plain}'");
            var got = await pipe.ReplyAsync(talk, Config(), toolsJson: ReplyTools, onPiece: p => { if (p.TakeBack) answer = ""; reasoning += p.Reasoning; answer += p.Answer; pieces++; return Task.CompletedTask; }); var still = await pipe.ReplyAsync(talk, Config(), toolsJson: ReplyTools);        // with tools the prompt is another one: they stand in it
            string raw = got.Text; var want = ChatTemplates.ReadReply(raw, ReplyTools, "<think>");
            foreach (var (what, r) in new[] { ("with pieces", got), ("without", still) }) if (r.Reasoning != want.Reasoning || r.Answer != want.Answer || r.UnreadCalls != want.UnreadCalls || r.Text != raw || !r.Calls.SequenceEqual(want.Calls)) throw new Exception($"seed {seed}, {what}: {r}; the text '{raw}' says {want}");
            late = got.Calls.Count > 0 && (reasoning != got.Reasoning || answer.Replace("{\"name\":\"stop\",\"arguments\":{}}", "") == got.Answer); if (!late && (reasoning != got.Reasoning || answer != got.Answer)) throw new Exception($"seed {seed}: the pieces give '{reasoning}' and '{answer}', the reply {got}"); thoughts += got.Reasoning.Length; answers += got.Answer.Length; calls += got.Calls.Count;
        }
    });

    /// <summary>
    /// An earlier reply goes into the prompt in its parts, whatever form it has. What the template has no place for stays in the text as it came, and so does what cannot be read.
    /// </summary>
    [TestMethod]
    public async Task ChatReply_EarlierReplies_AreTakenApart() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; const string Call = "<tool_call>\n{\"name\": \"stop\", \"arguments\": {}}\n</tool_call>", Oss = "<|channel|>analysis<|message|>Hm.<|start|>assistant to=functions.stop<|channel|>commentary json<|message|>{}";
        foreach (var (what, reply, thoughts, calls, thought, said, made) in new (string, string, bool, bool, string?, string, int)[]
        {
            ("text", "  Yes. \n", true, true, null, "  Yes. \n", 0), ("a thought", "<think>\nHm.\n</think>\n\nYes. \n", true, true, "Hm.", "Yes. \n", 0), ("a thought the prompt opened", "Hm.\n</think>\n\nYes.", true, true, "Hm.", "Yes.", 0), ("an empty thought", "<think>\n\n</think>\n\nYes.", true, true, "", "Yes.", 0),
            ("no place for thoughts", "<think>\nHm.\n</think>\n\nYes.", false, true, null, "<think>\nHm.\n</think>\n\nYes.", 0), ("no place for thoughts, a call", "<think>\nHm.\n</think>\n\nYes.\n" + Call, false, true, null, "<think>\nHm.\n</think>\n\nYes.", 1), ("everything", "Hm.\n</think>\n\nYes.\n" + Call, true, true, "Hm.", "Yes.", 1),
            ("no place for calls", "Yes.\n" + Call, true, false, null, "Yes.\n" + Call, 0), ("a call that cannot be read", "Yes.\n<tool_call>\n{\"na", true, true, null, "Yes.\n<tool_call>\n{\"na", 0), ("Mistral", "[THINK]Hm.[/THINK]Yes.[TOOL_CALLS]stop[ARGS]{}", true, true, "Hm.", "Yes.", 1), ("bare JSON is text", "{\"name\": \"stop\", \"arguments\": {}}", true, true, null, "{\"name\": \"stop\", \"arguments\": {}}", 0),
            ("messages", Oss, true, true, "Hm.", "", 1), ("messages, no place for thoughts", Oss, false, true, null, Oss, 0), ("messages, no place for calls", Oss, true, false, null, Oss, 0),
        })
        {
            var got = ChatReplyReader.TakeApart(reply, thoughts, calls, ReplyTools); if (got.Reasoning != thought || got.Said != said || (got.Calls?.Count ?? 0) != made) throw new Exception($"{what}: reasoning '{got.Reasoning ?? "none"}', text '{got.Said}', {got.Calls?.Count ?? 0} calls; expected '{thought ?? "none"}', '{said}', {made}");
        }
    });
}
