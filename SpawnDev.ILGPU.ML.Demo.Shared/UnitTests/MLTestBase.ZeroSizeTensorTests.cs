using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Zero-size tensors (ONNX allows a 0 dimension; SAM 2's prompt decoder takes input_boxes [1,0,4] when there is no box and computes a dozen
    /// nodes on it). Found 2026-12-01: the broadcast rule took Max(0, 1) = 1, the compiler read a 0 input dim as "dynamic" (-> 1), compile-time
    /// zeros were rounded up to 1, and the run-time Reshape / Expand / element-wise / Range overrides all refused or inflated zeros - so the empty
    /// box became one box of garbage on WebGPU and a divide-by-zero on CUDA / OpenCL. A minimal model written here, B [1,0,4] (empty) and
    /// X [1,2,4]: S = Shape(Reshape(Add(B, 1), [1,-1,2,2])) must be [1,0,2,2]; C = Concat(B, X, axis 1) must be X; RC = Concat(Cast(Range(0,
    /// Shape(B)[1], 1)), [5]) must be [5] (an empty Range). Every backend.
    /// </summary>
    [TestMethod]
    public async Task ZeroSize_EmptyTensorsFlowThroughShapeAndConcat() => await RunTest(async accelerator =>
    {
        var model = ZeroSizeModel();
        var x = Enumerable.Range(0, 8).Select(i => i * 1.5f - 2f).ToArray();
        using var xBuf = accelerator.Allocate1D(x);
        using var bBuf = accelerator.Allocate1D<float>(1);   // backing for the empty input
        using var session = InferenceSession.CreateFromFile(accelerator, model);
        var outs = await session.RunAsync(new Dictionary<string, Tensor>
        {
            ["B"] = new Tensor(bBuf.View, new[] { 1, 0, 4 }),
            ["X"] = new Tensor(xBuf.View, new[] { 1, 2, 4 }),
        });
        async Task<float[]> Read(Tensor t, int n)
        {
            if (n == 0) return Array.Empty<float>();
            using var c = accelerator.Allocate1D<float>(n);
            c.View.CopyFrom(t.Data.SubView(0, n));
            return await c.CopyToHostAsync<float>(0, n);
        }
        var failures = new List<string>();
        var s = await Read(outs["S"], outs["S"].ElementCount);
        if (!s.SequenceEqual(new[] { 1f, 0f, 2f, 2f })) failures.Add($"S = Shape(Reshape(Add(B,1), [1,-1,2,2])) = [{string.Join(",", s)}], want [1,0,2,2]");
        var c = outs["C"];
        if (!c.Shape.SequenceEqual(new[] { 1, 2, 4 })) failures.Add($"C = Concat(B, X) has shape [{string.Join(",", c.Shape)}], want [1,2,4]");
        else { var cv = await Read(c, 8); if (!cv.SequenceEqual(x)) failures.Add($"C = [{string.Join(",", cv)}], want X [{string.Join(",", x)}]"); }
        var rc = outs["RC"];
        var rcv = await Read(rc, rc.ElementCount);
        if (!rcv.SequenceEqual(new[] { 5f })) failures.Add($"RC = Concat(Cast(Range(0, 0, 1)), [5]) = [{string.Join(",", rcv)}] (shape [{string.Join(",", rc.Shape)}]), want [5]");
        if (failures.Count > 0) throw new Exception(string.Join(" | ", failures));
        return $"an empty [1,0,4] input flows through Add / Reshape / Shape / Concat / Range ({BackendName})";
    });

    // ---- a minimal ONNX model with an empty input (opset 13) ----
    private static byte[] ZeroSizeModel()
    {
        static void Varint(List<byte> o, ulong v) { while (v >= 0x80) { o.Add((byte)(v | 0x80)); v >>= 7; } o.Add((byte)v); }
        static void Tag(List<byte> o, int field, int wire) => Varint(o, (ulong)((field << 3) | wire));
        static void Bytes(List<byte> o, int field, byte[] b) { Tag(o, field, 2); Varint(o, (ulong)b.Length); o.AddRange(b); }
        static void Str(List<byte> o, int field, string s) => Bytes(o, field, System.Text.Encoding.UTF8.GetBytes(s));
        static void Int(List<byte> o, int field, long v) { Tag(o, field, 0); Varint(o, (ulong)v); }
        static byte[] Msg(Action<List<byte>> build) { var o = new List<byte>(); build(o); return o.ToArray(); }
        byte[] ValueInfo(string name, int elemType, params int[] dims) => Msg(v =>
        {
            Str(v, 1, name);
            Bytes(v, 2, Msg(t => Bytes(t, 1, Msg(tt => { Int(tt, 1, elemType); Bytes(tt, 2, Msg(s => { foreach (var d in dims) Bytes(s, 1, Msg(dd => Int(dd, 1, d))); })); }))));
        });
        byte[] I64Tensor(string name, long[] dims, long[] vals) => Msg(t => { foreach (var d in dims) Int(t, 1, d); Int(t, 2, 7); Str(t, 8, name); Bytes(t, 9, vals.SelectMany(BitConverter.GetBytes).ToArray()); });
        byte[] F32Tensor(string name, long[] dims, float[] vals) => Msg(t => { foreach (var d in dims) Int(t, 1, d); Int(t, 2, 1); Str(t, 8, name); Bytes(t, 9, vals.SelectMany(BitConverter.GetBytes).ToArray()); });
        byte[] IntAttr(string n, long v) => Msg(a => { Str(a, 1, n); Int(a, 3, v); Int(a, 20, 2); });   // type INT
        byte[] Node(string op, string[] ins, string[] outs, params byte[][] attrs) => Msg(nd =>
        {
            foreach (var i in ins) Str(nd, 1, i);
            foreach (var o in outs) Str(nd, 2, o);
            Str(nd, 3, op + "_" + outs[0]); Str(nd, 4, op);
            foreach (var a in attrs) Bytes(nd, 5, a);
        });
        var graph = Msg(g =>
        {
            Bytes(g, 1, Node("Add", new[] { "B", "one" }, new[] { "A" }));
            Bytes(g, 1, Node("Reshape", new[] { "A", "target" }, new[] { "R" }));
            Bytes(g, 1, Node("Shape", new[] { "R" }, new[] { "S_i" }));
            Bytes(g, 1, Node("Cast", new[] { "S_i" }, new[] { "S" }, IntAttr("to", 1)));
            Bytes(g, 1, Node("Concat", new[] { "B", "X" }, new[] { "C" }, IntAttr("axis", 1)));
            Bytes(g, 1, Node("Shape", new[] { "B" }, new[] { "B_shape" }));
            Bytes(g, 1, Node("Gather", new[] { "B_shape", "idx1" }, new[] { "n" }, IntAttr("axis", 0)));
            Bytes(g, 1, Node("Range", new[] { "zero", "n", "step" }, new[] { "rng" }));
            Bytes(g, 1, Node("Cast", new[] { "rng" }, new[] { "rng_f" }, IntAttr("to", 1)));
            Bytes(g, 1, Node("Concat", new[] { "rng_f", "five" }, new[] { "RC" }, IntAttr("axis", 0)));
            Str(g, 2, "zero_size");
            Bytes(g, 5, F32Tensor("one", Array.Empty<long>(), new[] { 1f }));
            Bytes(g, 5, I64Tensor("target", new long[] { 4 }, new long[] { 1, -1, 2, 2 }));
            Bytes(g, 5, I64Tensor("idx1", Array.Empty<long>(), new long[] { 1 }));
            Bytes(g, 5, I64Tensor("zero", Array.Empty<long>(), new long[] { 0 }));
            Bytes(g, 5, I64Tensor("step", Array.Empty<long>(), new long[] { 1 }));
            Bytes(g, 5, F32Tensor("five", new long[] { 1 }, new[] { 5f }));
            Bytes(g, 11, ValueInfo("B", 1, 1, 0, 4)); Bytes(g, 11, ValueInfo("X", 1, 1, 2, 4));
            Bytes(g, 12, ValueInfo("S", 1, 4)); Bytes(g, 12, ValueInfo("C", 1, 1, 2, 4)); Bytes(g, 12, ValueInfo("RC", 1, 1));
        });
        return Msg(m => { Int(m, 1, 8); Bytes(m, 7, graph); Bytes(m, 8, Msg(op => { Str(op, 1, ""); Int(op, 2, 13); })); });
    }
}
