using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Audit V3 (2026-11-30): the ONNX stream parser hands BFLOAT16 (16) and FP8 (17 E4M3, 19 E5M2, 18 E4M3FNUZ, 20 E5M2FNUZ) initializers a stream offset
    /// instead of reading them into RawData (the managed heap), and the streamed session gets their exact values. A minimal model per dtype, Y = X + W with a
    /// 128-element W, written here (no ONNX writer in the library); X = 0, so Y must equal W's decoded values exactly. Every backend.
    /// </summary>
    [TestMethod]
    public async Task OnnxStream_LowPInitializers_StreamAndLoadExactly() => await RunTest(async accelerator =>
    {
        const int n = 128;
        var cases = new (int DType, string Name, byte[] Raw, float[] Want)[]
        {
            (16, "BFLOAT16", Bytes16(Enumerable.Range(0, n).Select(i => (ushort)(BitConverter.SingleToUInt32Bits((i - 64) * 0.25f) >> 16))), Enumerable.Range(0, n).Select(i => (i - 64) * 0.25f).ToArray()),
            (17, "FP8E4M3", Fp8Bytes(n, b => b != 0x7F && b != 0xFF), null!),
            (19, "FP8E5M2", Fp8Bytes(n, b => (b & 0x7C) != 0x7C), null!),
            (18, "FP8E4M3FNUZ", Fp8Bytes(n, b => b != 0x80), null!),
            (20, "FP8E5M2FNUZ", Fp8Bytes(n, b => b != 0x80), null!),
            (2, "UINT8", Fp8Bytes(n, _ => true), null!),            // UINT8 streams since SpawnDev.ILGPU 5.4.62
            (6, "INT32", Enumerable.Range(0, n).SelectMany(i => BitConverter.GetBytes(i * 977 - 50000)).ToArray(), null!),   // audit V3: large integer / mask initializers
            (7, "INT64", Enumerable.Range(0, n).SelectMany(i => BitConverter.GetBytes((long)(i * 977 - 50000))).ToArray(), null!),
            (9, "BOOL", Enumerable.Range(0, n).Select(i => (byte)(i % 3)).ToArray(), null!),
        };
        for (int c = 1; c < cases.Length; c++)
        {
            var raw = cases[c].Raw;
            cases[c].Want = cases[c].DType switch
            {
                17 => raw.Select(b => (float)Float8E4M3.FromRawBits(b)).ToArray(),
                19 => raw.Select(b => (float)Float8E5M2.FromRawBits(b)).ToArray(),
                18 => raw.Select(b => SpawnDev.ILGPU.ML.Onnx.Fp8Fnuz.E4M3FnuzToFloat(b)).ToArray(),
                2 => raw.Select(b => (float)b).ToArray(),
                6 => Enumerable.Range(0, n).Select(i => (float)BitConverter.ToInt32(raw, i * 4)).ToArray(),
                7 => Enumerable.Range(0, n).Select(i => (float)BitConverter.ToInt64(raw, i * 8)).ToArray(),
                9 => raw.Select(b => b != 0 ? 1f : 0f).ToArray(),
                _ => raw.Select(b => SpawnDev.ILGPU.ML.Onnx.Fp8Fnuz.E5M2FnuzToFloat(b)).ToArray(),
            };
        }
        var failures = new List<string>();
        using var xBuf = accelerator.Allocate1D(new float[n]);
        foreach (var (dtype, name, raw, want) in cases)
        {
            var model = AddModelWithInitializer(dtype, raw, n);
            using (var probe = new MemoryStream(model, writable: false))
            {
                var parsed = await SpawnDev.ILGPU.ML.Onnx.OnnxParser.ParseFromStreamAsync(probe, 1024 * 1024);
                var w = parsed.Graph.Initializers.Single(t => t.Name == "W");
                if (w.RawData != null || w.RawDataStreamOffset < 0) { failures.Add($"{name}: the parser materialised W (RawData {(w.RawData == null ? "null" : w.RawData.Length + " B")}, offset {w.RawDataStreamOffset})"); continue; }
            }
            using var ms = new MemoryStream(model, writable: false);
            using var session = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, ms);
            var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["X"] = new Tensor(xBuf.View, new[] { n }) });
            var y = outputs["Y"];
            using var copy = accelerator.Allocate1D<float>(n);
            copy.View.CopyFrom(y.Data.SubView(0, n));
            var got = await copy.CopyToHostAsync<float>(0, n);
            for (int i = 0; i < n; i++)
                // exact, except that +0 and -0 are equal: X + W with X = +0 turns a -0 weight (fp8 0x80) into +0 (IEEE), which says nothing about the load
                if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i]) && !(got[i] == 0f && want[i] == 0f) && !(float.IsNaN(got[i]) && float.IsNaN(want[i])))
                { failures.Add($"{name}: element {i} got {got[i]}, want {want[i]}"); break; }
        }
        if (failures.Count > 0) throw new Exception(string.Join(" | ", failures));
        return $"BFLOAT16 + 4 FP8 + UINT8 + INT32 / INT64 / BOOL initializers streamed by the parser and loaded exactly ({BackendName})";
    });

/// <summary>
    /// Audit V3, Constant nodes (2026-12-01): a big Constant node's value tensor streams like an initializer. The stream parser field-walks the node,
    /// gives the tensor a stream offset and turns the Constant into an initializer of the same name; the session gets its exact values. Y = X + W with
    /// W from a 128-element Constant, X = 0, per dtype (FLOAT, FLOAT16, INT64, BOOL); the last case also lists W as a graph output (an initializer
    /// that is itself an output). Every backend.
    /// </summary>
    [TestMethod]
    public async Task OnnxStream_ConstantNodeTensors_StreamAndLoadExactly() => await RunTest(async accelerator =>
    {
        const int n = 128;
        var f = Enumerable.Range(0, n).Select(i => (i - 50) * 0.375f).ToArray();
        var cases = new (int DType, string Name, byte[] Raw, float[] Want, bool WOut)[]
        {
            (1, "FLOAT", f.SelectMany(BitConverter.GetBytes).ToArray(), f, false),
            (10, "FLOAT16", f.SelectMany(v => BitConverter.GetBytes(BitConverter.HalfToUInt16Bits((System.Half)v))).ToArray(), f.Select(v => (float)(System.Half)v).ToArray(), false),
            (7, "INT64", Enumerable.Range(0, n).SelectMany(i => BitConverter.GetBytes((long)(i * 31 - 999))).ToArray(), Enumerable.Range(0, n).Select(i => (float)(i * 31 - 999)).ToArray(), false),
            (9, "BOOL", Enumerable.Range(0, n).Select(i => (byte)(i % 3)).ToArray(), Enumerable.Range(0, n).Select(i => i % 3 != 0 ? 1f : 0f).ToArray(), false),
            (1, "FLOAT, W also a graph output", f.SelectMany(BitConverter.GetBytes).ToArray(), f, true),
        };
        var failures = new List<string>();
        using var xBuf = accelerator.Allocate1D(new float[n]);
        async Task<float[]> Read(Tensor t)
        {
            using var copy = accelerator.Allocate1D<float>(n);
            copy.View.CopyFrom(t.Data.SubView(0, n));
            return await copy.CopyToHostAsync<float>(0, n);
        }
        foreach (var (dtype, name, raw, want, wOut) in cases)
        {
            var model = AddModelWithInitializer(dtype, raw, n, asConstant: true, wIsOutput: wOut);
            using (var probe = new MemoryStream(model, writable: false))
            {
                var parsed = await SpawnDev.ILGPU.ML.Onnx.OnnxParser.ParseFromStreamAsync(probe, 1024 * 1024);
                var w = parsed.Graph.Initializers.SingleOrDefault(t => t.Name == "W");
                if (w == null || w.RawData != null || w.RawDataStreamOffset < 0 || parsed.Graph.Nodes.Any(nd => nd.OpType == "Constant"))
                { failures.Add($"{name}: the Constant was not streamed ({(w == null ? "no initializer W" : $"RawData {(w.RawData == null ? "null" : w.RawData.Length + " B")}, offset {w.RawDataStreamOffset}")}, {parsed.Graph.Nodes.Count(nd => nd.OpType == "Constant")} Constant node(s) left)"); continue; }
            }
            using var ms = new MemoryStream(model, writable: false);
            using var session = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, ms);
            var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["X"] = new Tensor(xBuf.View, new[] { n }) });
            var got = await Read(outputs["Y"]);
            for (int i = 0; i < n; i++) if (got[i] != want[i]) { failures.Add($"{name}: Y[{i}] got {got[i]}, want {want[i]}"); break; }
            if (wOut)
            {
                if (!outputs.TryGetValue("W", out var wt)) failures.Add($"{name}: no W output");
                else { var gw = await Read(wt); for (int i = 0; i < n; i++) if (gw[i] != want[i]) { failures.Add($"{name}: W[{i}] got {gw[i]}, want {want[i]}"); break; } }
            }
        }
        if (failures.Count > 0) throw new Exception(string.Join(" | ", failures));
        return $"Constant-node FLOAT / FLOAT16 / INT64 / BOOL tensors streamed and loaded exactly, incl. one that is a graph output ({BackendName})";
    });

    private static byte[] Bytes16(IEnumerable<ushort> values) { var l = new List<byte>(); foreach (var v in values) { l.Add((byte)v); l.Add((byte)(v >> 8)); } return l.ToArray(); }

    // n fp8 bytes walking the code space (both signs), skipping the encodings `ok` rejects (NaN / inf)
    private static byte[] Fp8Bytes(int n, Func<byte, bool> ok)
    {
        var l = new List<byte>();
        for (int b = 0; l.Count < n; b = (b + 7) & 0xFF) if (ok((byte)b)) l.Add((byte)b);
        return l.ToArray();
    }

    // ---- a minimal ONNX ModelProto: input X float[n], initializer W (dtype, raw bytes), Y = Add(X, W), opset 13 ----
    private static byte[] AddModelWithInitializer(int dtype, byte[] raw, int n, bool asConstant = false, bool wIsOutput = false, bool twice = false)      // twice: Y = X + W + W2, W2 the same values
    {
        static void Varint(List<byte> o, ulong v) { while (v >= 0x80) { o.Add((byte)(v | 0x80)); v >>= 7; } o.Add((byte)v); }
        static void Tag(List<byte> o, int field, int wire) => Varint(o, (ulong)((field << 3) | wire));
        static void Bytes(List<byte> o, int field, byte[] b) { Tag(o, field, 2); Varint(o, (ulong)b.Length); o.AddRange(b); }
        static void Str(List<byte> o, int field, string s) => Bytes(o, field, System.Text.Encoding.UTF8.GetBytes(s));
        static void Int(List<byte> o, int field, long v) { Tag(o, field, 0); Varint(o, (ulong)v); }
        static byte[] Msg(Action<List<byte>> build) { var o = new List<byte>(); build(o); return o.ToArray(); }
        byte[] ValueInfo(string name) => Msg(v =>
        {
            Str(v, 1, name);
            Bytes(v, 2, Msg(t => Bytes(t, 1, Msg(tt => { Int(tt, 1, 1); Bytes(tt, 2, Msg(s => Bytes(s, 1, Msg(d => Int(d, 1, n))))); }))));
        });
        byte[] Tensor(string name) => Msg(t => { Int(t, 1, n); Int(t, 2, dtype); Str(t, 8, name); Bytes(t, 9, raw); });
        var tensor = Tensor("W");      // dims, data_type, name, raw_data (in that order)
        byte[] Add(string a, string b, string to, string name) => Msg(nd => { Str(nd, 1, a); Str(nd, 1, b); Str(nd, 2, to); Str(nd, 3, name); Str(nd, 4, "Add"); });
        var node = Add("X", "W", twice ? "XW" : "Y", "add");
        // W as a Constant node instead of an initializer: attribute { name: value, t: tensor, type: TENSOR (4) }
        var constNode = Msg(nd => { Str(nd, 2, "W"); Str(nd, 3, "w_const"); Str(nd, 4, "Constant"); Bytes(nd, 5, Msg(a => { Str(a, 1, "value"); Bytes(a, 5, tensor); Int(a, 20, 4); })); });
        var graph = Msg(g =>
        {
            if (asConstant) Bytes(g, 1, constNode);
            Bytes(g, 1, node); if (twice) Bytes(g, 1, Add("XW", "W2", "Y", "add2")); Str(g, 2, "g");
            if (!asConstant) Bytes(g, 5, tensor);
            if (twice) Bytes(g, 5, Tensor("W2"));
            Bytes(g, 11, ValueInfo("X")); Bytes(g, 12, ValueInfo("Y"));
            if (wIsOutput) Bytes(g, 12, ValueInfo("W"));
        });
        return Msg(m => { Int(m, 1, 8); Bytes(m, 7, graph); Bytes(m, 8, Msg(op => { Str(op, 1, ""); Int(op, 2, 13); })); });
    }
}
