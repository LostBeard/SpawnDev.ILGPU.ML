using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Audit V13 (Plans/merged-decoder-if-splice-2026-12-01.md): an <c>If</c> whose condition is a GRAPH INPUT (a merged decoder's
    /// <c>use_cache_branch</c>) is spliced at load into both branches at top level, and each condition value runs its own compiled graph with the
    /// weights shared. A minimal model written here: outer weight W [128], bool input c, If(c) then { t = X * K (K a 128-element Constant inside
    /// the branch); Y = t + W } else { t = X - W; Y = t } - both branches name their intermediate `t`, so the splice's name prefixes are exercised.
    /// Checks, on the byte[] and the stream loader: BranchInputs = [c]; SetInputValue(c, true / false / true) gives the exact values; a caller passing
    /// c as a TENSOR (the plain ONNX contract) gets the same; no If runs (IfOperator census stays 0). Every backend.
    /// </summary>
    [TestMethod]
    public async Task IfSplice_InputConditionedIf_RunsBothBranchesExactly() => await RunTest(async accelerator =>
    {
        const int n = 128;
        var x = Enumerable.Range(0, n).Select(i => (i - 40) * 0.5f).ToArray();
        var w = Enumerable.Range(0, n).Select(i => (i % 7) - 3f).ToArray();
        var k = Enumerable.Range(0, n).Select(i => (i % 5) * 0.25f).ToArray();
        var wantThen = Enumerable.Range(0, n).Select(i => x[i] * k[i] + w[i]).ToArray();
        var wantElse = Enumerable.Range(0, n).Select(i => x[i] - w[i]).ToArray();
        var model = IfModel(n, w, k);

        var failures = new List<string>();
        using var xBuf = accelerator.Allocate1D(x);
        using var oneBuf = accelerator.Allocate1D(new[] { 1f });
        using var zeroBuf = accelerator.Allocate1D(new[] { 0f });
        async Task<float[]> RunY(InferenceSession s, Dictionary<string, Tensor> inputs)
        {
            var y = (await s.RunAsync(inputs))["Y"];
            using var copy = accelerator.Allocate1D<float>(n);
            copy.View.CopyFrom(y.Data.SubView(0, n));
            return await copy.CopyToHostAsync<float>(0, n);
        }
        void Check(string what, float[] got, float[] want)
        {
            for (int i = 0; i < n; i++) if (got[i] != want[i]) { failures.Add($"{what}: Y[{i}] = {got[i]}, want {want[i]}"); return; }
        }

        SpawnDev.ILGPU.ML.Operators.IfOperator.ResetBranchCensus();
        foreach (var (label, open) in new (string, Func<Task<InferenceSession>>)[]
        {
            ("byte[]", () => Task.FromResult(InferenceSession.CreateFromFile(accelerator, model))),
            ("stream", async () => await InferenceSession.CreateFromOnnxStreamAsync(accelerator, new MemoryStream(model, writable: false))),
        })
        {
            using var s = await open();
            if (!s.BranchInputs.SequenceEqual(new[] { "c" })) { failures.Add($"{label}: BranchInputs = [{string.Join(",", s.BranchInputs)}], want [c]"); continue; }
            var xOnly = new Dictionary<string, Tensor> { ["X"] = new Tensor(xBuf.View, new[] { n }) };
            s.SetInputValue("c", true);  Check($"{label} SetInputValue(true)", await RunY(s, xOnly), wantThen);
            s.SetInputValue("c", false); Check($"{label} SetInputValue(false)", await RunY(s, xOnly), wantElse);
            s.SetInputValue("c", true);  Check($"{label} SetInputValue(true) again", await RunY(s, xOnly), wantThen);
            // the plain ONNX contract: c passed as a tensor
            Check($"{label} c as tensor 0", await RunY(s, new() { ["X"] = new Tensor(xBuf.View, new[] { n }), ["c"] = new Tensor(zeroBuf.View, new[] { 1 }) }), wantElse);
            Check($"{label} c as tensor 1", await RunY(s, new() { ["X"] = new Tensor(xBuf.View, new[] { n }), ["c"] = new Tensor(oneBuf.View, new[] { 1 }) }), wantThen);
        }
        int ifRuns = SpawnDev.ILGPU.ML.Operators.IfOperator.ThenBranchCount + SpawnDev.ILGPU.ML.Operators.IfOperator.ElseBranchCount;
        if (ifRuns != 0) failures.Add($"the If ran {ifRuns} time(s): it should have been spliced away");
        if (failures.Count > 0) throw new Exception(string.Join(" | ", failures));
        return $"input-conditioned If spliced: both branches exact via SetInputValue and via a tensor, byte[] + stream loaders ({BackendName})";
    });

    // ---- a minimal ONNX model with one If on a bool graph input (opset 13) ----
    private static byte[] IfModel(int n, float[] w, float[] k)
    {
        static void Varint(List<byte> o, ulong v) { while (v >= 0x80) { o.Add((byte)(v | 0x80)); v >>= 7; } o.Add((byte)v); }
        static void Tag(List<byte> o, int field, int wire) => Varint(o, (ulong)((field << 3) | wire));
        static void Bytes(List<byte> o, int field, byte[] b) { Tag(o, field, 2); Varint(o, (ulong)b.Length); o.AddRange(b); }
        static void Str(List<byte> o, int field, string s) => Bytes(o, field, System.Text.Encoding.UTF8.GetBytes(s));
        static void Int(List<byte> o, int field, long v) { Tag(o, field, 0); Varint(o, (ulong)v); }
        static byte[] Msg(Action<List<byte>> build) { var o = new List<byte>(); build(o); return o.ToArray(); }
        byte[] ValueInfo(string name, int elemType, int dim) => Msg(v =>
        {
            Str(v, 1, name);
            Bytes(v, 2, Msg(t => Bytes(t, 1, Msg(tt => { Int(tt, 1, elemType); Bytes(tt, 2, Msg(s => Bytes(s, 1, Msg(d => Int(d, 1, dim))))); }))));
        });
        byte[] FloatTensor(string name, float[] vals) => Msg(t => { Int(t, 1, vals.Length); Int(t, 2, 1); Str(t, 8, name); Bytes(t, 9, vals.SelectMany(BitConverter.GetBytes).ToArray()); });
        byte[] Node(string op, string name, string[] ins, string[] outs, params byte[][] attrs) => Msg(nd =>
        {
            foreach (var i in ins) Str(nd, 1, i);
            foreach (var o in outs) Str(nd, 2, o);
            Str(nd, 3, name); Str(nd, 4, op);
            foreach (var a in attrs) Bytes(nd, 5, a);
        });
        byte[] GraphAttr(string attrName, byte[] graph) => Msg(a => { Str(a, 1, attrName); Bytes(a, 6, graph); Int(a, 20, 5); });   // type GRAPH
        byte[] TensorAttr(byte[] tensor) => Msg(a => { Str(a, 1, "value"); Bytes(a, 5, tensor); Int(a, 20, 4); });                  // type TENSOR

        var thenG = Msg(g =>
        {
            Bytes(g, 1, Node("Constant", "k_const", Array.Empty<string>(), new[] { "K" }, TensorAttr(FloatTensor("K", k))));
            Bytes(g, 1, Node("Mul", "then_mul", new[] { "X", "K" }, new[] { "t" }));
            Bytes(g, 1, Node("Add", "then_add", new[] { "t", "W" }, new[] { "y_then" }));
            Str(g, 2, "then");
            Bytes(g, 12, ValueInfo("y_then", 1, n));
        });
        var elseG = Msg(g =>
        {
            Bytes(g, 1, Node("Sub", "else_sub", new[] { "X", "W" }, new[] { "t" }));
            Bytes(g, 1, Node("Identity", "else_id", new[] { "t" }, new[] { "y_else" }));
            Str(g, 2, "else");
            Bytes(g, 12, ValueInfo("y_else", 1, n));
        });
        var ifNode = Node("If", "the_if", new[] { "c" }, new[] { "Y" }, GraphAttr("then_branch", thenG), GraphAttr("else_branch", elseG));
        var graph = Msg(g =>
        {
            Bytes(g, 1, ifNode); Str(g, 2, "g");
            Bytes(g, 5, FloatTensor("W", w));
            Bytes(g, 11, ValueInfo("X", 1, n)); Bytes(g, 11, ValueInfo("c", 9, 1));
            Bytes(g, 12, ValueInfo("Y", 1, n));
        });
        return Msg(m => { Int(m, 1, 8); Bytes(m, 7, graph); Bytes(m, 8, Msg(op => { Str(op, 1, ""); Int(op, 2, 13); })); });
    }
}
