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
}
