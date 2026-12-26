using SpawnDev.ILGPU.ML.TensorFlow;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// TensorFlow graphs: a small .pb for each operator and option, with what TensorFlow gives for it (tools/gen_tf_graph_ops.py). The runner is the one of TensorFlow Lite's files.
public abstract partial class MLTestBase
{
    private Task<string> GraphOperators(int part) => CasesOf("TensorFlow", "tensorflow/tf_ops", part, 3, (accelerator, c) => InferenceSession.CreateFromTFGraphDef(accelerator, c.Model, null, new TFGraphDefOptions { Inputs = c.Shapes, Outputs = c.Named }));

    [TestMethod(Timeout = 600000)] public Task<string> TFGraph_Operators_1() => GraphOperators(0);
    [TestMethod(Timeout = 600000)] public Task<string> TFGraph_Operators_2() => GraphOperators(1);
    [TestMethod(Timeout = 600000)] public Task<string> TFGraph_Operators_3() => GraphOperators(2);

    /// <summary>What has no translation is refused by the names of its operator and node when the model is loaded, a graph whose weights are elsewhere with the way to get one that has them, and names that the caller gives and the file does not have.</summary>
    [TestMethod]
    public async Task TFGraph_WhatCannotRun_IsRefusedByName() => await RunPureTest(async () =>
    {
        static TFNodeDef Node(string name, string op, params string[] inputs) => new() { Name = name, Op = op, Inputs = inputs.ToList(), Attributes = new() { ["dtype"] = new() { DataType = 1 }, ["T"] = new() { DataType = 1 }, ["shape"] = new() { Shape = new[] { 2 } } } };
        static TFGraphDef Graph(params TFNodeDef[] nodes) => new() { Nodes = nodes.Prepend(Node("x", "Placeholder")).ToList() };
        static Exception? Refused(TFGraphDef graph, TFGraphDefOptions? options = null) { try { TFGraphDefGraphBuilder.BuildGraph(graph, options); return null; } catch (Exception e) { return e; } }
        void Check<T>(string what, Exception? got, params string[] words) where T : Exception { if (got is not T || !words.All(w => got.Message.Contains(w))) throw new Exception($"{what}: {got?.GetType().Name ?? "not refused"} {got?.Message}"); }
        Check<NotSupportedException>("an unknown operator", Refused(Graph(Node("y", "MyOwnOp", "x"))), "MyOwnOp", "'y'");
        Check<NotSupportedException>("an unknown operator inside", Refused(Graph(Node("y", "MyOwnOp", "x"), Node("z", "Relu", "y"))), "MyOwnOp", "'y'");
        foreach (var op in new[] { "VarHandleOp", "VariableV2" }) Check<NotSupportedException>(op, Refused(Graph(Node("w", op), Node("y", "AddV2", "x", "w"))), op, "'w'", "CreateFromSavedModelAsync", "convert_variables_to_constants_v2");
        Check<InvalidDataException>("a node that is not there", Refused(Graph(Node("y", "Relu", "nowhere"))), "'nowhere'"); Check<InvalidDataException>("a circle", Refused(Graph(Node("y", "Relu", "z"), Node("z", "Relu", "y"), Node("end", "Relu", "z"))), "its own output");
        Check<ArgumentException>("an output that is not there", Refused(Graph(Node("y", "Relu", "x")), new() { Outputs = new[] { "logits" } }), "'logits'"); Check<ArgumentException>("an input that is not there", Refused(Graph(Node("y", "Relu", "x")), new() { Inputs = new() { ["image"] = new[] { 1 } } }), "'image'");
        var open = Node("x", "Placeholder"); open.Attributes["shape"] = new() { Shape = null }; Check<NotSupportedException>("an input without a shape", Refused(new() { Nodes = new() { open, Node("y", "Relu", "x") } }), "'x'", "TFGraphDefOptions.Inputs");
        if (Refused(new() { Nodes = new() { open, Node("y", "Relu", "x") } }, new() { Inputs = new() { ["x"] = new[] { -1, 3 } } }) is { } not) throw new Exception($"with its shape given it is still refused: {not.Message}");
        // what no output needs is not translated
        if (Refused(Graph(Node("y", "Relu", "x"), Node("own", "MyOwnOp", "x")), new() { Outputs = new[] { "y" } }) is { } needless) throw new Exception($"a node beside the outputs stops the load: {needless.Message}");
        await Task.CompletedTask;
    });

    /// <summary>
    /// A constant stands in the field of its type, as one packed list or value by value: complex numbers as pairs, bfloat16 and float16 as the bits of 16-bit numbers. The files of the other tests have such constants only as raw bytes, which TensorFlow
    /// writes for whole arrays.
    /// </summary>
    [TestMethod]
    public async Task TFGraph_Constants_AreReadFromTheFieldOfTheirType() => await RunPureTest(async () =>
    {
        static byte[] Number(ulong v) { var b = new List<byte>(); while (v > 127) { b.Add((byte)(v & 127 | 128)); v >>= 7; } b.Add((byte)v); return b.ToArray(); }
        static byte[] Whole(int field, ulong v) => Number((ulong)field << 3).Concat(Number(v)).ToArray();
        static byte[] Bytes(int field, params byte[][] parts) { var all = parts.SelectMany(p => p).ToArray(); return Number((ulong)field << 3 | 2).Concat(Number((ulong)all.Length)).Concat(all).ToArray(); }
        static byte[] Text(int field, string s) => Bytes(field, System.Text.Encoding.UTF8.GetBytes(s));
        static float[] Read(int type, params byte[][] fields)
        {
            var tensor = Bytes(8, new[] { Whole(1, (ulong)type), Bytes(2, Bytes(2, Whole(1, 2))) }.Concat(fields).ToArray());
            var graph = TFGraphDefParser.Parse(Bytes(1, Text(1, "c"), Text(2, "Const"), Bytes(5, Text(1, "value"), Bytes(2, tensor)))); return graph.Nodes.Single().Attributes["value"].Tensor!.Values;
        }
        static byte[] Singles(params float[] v) => v.SelectMany(BitConverter.GetBytes).ToArray(); static byte[] Doubles(params double[] v) => v.SelectMany(BitConverter.GetBytes).ToArray();
        void Is(string what, float[] got, params float[] want) { if (!got.SequenceEqual(want)) throw new Exception($"{what}: [{string.Join(", ", got)}] instead of [{string.Join(", ", want)}]"); }
        const int Single = 1, Complex64 = 8, BFloat16 = 14, Complex128 = 18, Half = 19;
        Is("float", Read(Single, Bytes(5, Singles(1.5f, -2f))), 1.5f, -2f); Is("float, one by one", Read(Single, Number(5 << 3 | 5), Singles(1.5f), Number(5 << 3 | 5), Singles(-2f)), 1.5f, -2f);
        Is("complex", Read(Complex64, Bytes(9, Singles(1f, 2f, 3f, 4f))), 1f, 2f, 3f, 4f); Is("complex of doubles", Read(Complex128, Bytes(12, Doubles(1, 2, 3, 4))), 1f, 2f, 3f, 4f);
        // 1.5 and -2: 0x3FC0 and 0xC000 as the upper half of a float, 0x3E00 and 0xC000 as a half
        Is("bfloat16", Read(BFloat16, Bytes(13, Number(0x3FC0), Number(0xC000))), 1.5f, -2f); Is("bfloat16, one by one", Read(BFloat16, Whole(13, 0x3FC0), Whole(13, 0xC000)), 1.5f, -2f); Is("half", Read(Half, Bytes(13, Number(0x3E00), Number(0xC000))), 1.5f, -2f);
        await Task.CompletedTask;
    });
}
