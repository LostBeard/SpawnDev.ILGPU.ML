using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// ONNX's quantized operators give ONNX Runtime's integers, value for value (references/quantized, tools/gen_quantized_reference.py): QLinearConv with groups, dilations, unequal pads and strides, a bias and a scale a
    /// channel; QLinearMatMul of a batch and with a scale a column; ONNX Runtime's own QLinear* operators; QuantizeLinear and DequantizeLinear with a scale an index of any axis, in blocks, to int8, uint8 and int16.
    /// Until 2026-12-22 QuantizeLinear cut int8 off at 0, QLinearConv ran on the raw integers and QLinearMatMul did not round.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task QuantizedOperators_MatchOnnxRuntime()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var models = new List<(string Name, byte[] Model, JsonDocument Reference)>();
        foreach (string name in new[] { "qconv_plain", "qconv_group", "qconv_depthwise", "qmatmul_batch", "qmatmul_columns", "qadd", "qmul", "qsigmoid", "qleakyrelu", "qavgpool", "qglobalavgpool", "qconcat", "qsoftmax", "qwhere", "q_axis0", "q_axis1", "q_blocks", "q_int16", "q_int4", "q_uint4" })
            models.Add((name, await http.GetByteArrayAsync($"references/quantized/{name}.onnx"), JsonDocument.Parse(await http.GetStringAsync($"references/quantized/{name}.json"))));
        await RunTest(async accelerator =>
        {
            var wrong = new List<string>();
            foreach (var (name, model, reference) in models)
            {
                (int[] Shape, float[] Data) Of(string kind, string tensor)
                {
                    var t = reference.RootElement.GetProperty(kind).GetProperty(tensor);
                    return (t.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray(), t.GetProperty("data").EnumerateArray().Select(FixtureFloat).ToArray());
                }
                var (shape, x) = Of("inputs", "X");
                using var session = InferenceSession.CreateFromFile(accelerator, model, inputShapes: new Dictionary<string, int[]> { ["X"] = shape });
                using var input = accelerator.Allocate1D(x);
                var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["X"] = new Tensor(input.View, shape) });
                foreach (var (tensor, tolerance) in new[] { ("Q", 0f), ("Y", 1e-5f) })
                {
                    var (wantShape, want) = Of("outputs", tensor); var got = outputs[tensor];
                    if (!got.Shape.SequenceEqual(wantShape)) { wrong.Add($"{name} {tensor}: shape [{string.Join(", ", got.Shape)}], ONNX Runtime has [{string.Join(", ", wantShape)}]"); continue; }
                    using var host = accelerator.Allocate1D<float>(want.Length);
                    await host.View.CopyFromAsync(got.Data.SubView(0, want.Length)); await accelerator.SynchronizeAsync();
                    var values = await host.CopyToHostAsync<float>(0, want.Length);
                    var off = Enumerable.Range(0, want.Length).Where(i => !(MathF.Abs(values[i] - want[i]) <= tolerance * MathF.Max(1f, MathF.Abs(want[i])))).ToArray();
                    if (off.Length > 0) wrong.Add($"{name} {tensor}: {off.Length} of {want.Length} differ, first {off[0]}: {values[off[0]]:R}, ONNX Runtime {want[off[0]]:R}");
                }
                session.ReturnOutputs(outputs);
                // what an operator rents for itself goes back: the runs after the second take no new buffers, but for the ones the pool makes once when it plans its reuse
                long second = 0;
                for (int run = 2; run <= 5; run++)
                {
                    session.ReturnOutputs(await session.RunAsync(new Dictionary<string, Tensor> { ["X"] = new Tensor(input.View, shape) })); await accelerator.SynchronizeAsync();
                    long made = BufferPool.TotalDeviceAllocations - BufferPool.PlannedReuseAllocations; if (run == 2) second = made; else if (made > second) { wrong.Add($"{name}: run {run} allocated {made - second} buffers"); break; }
                }
            }
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} faults in {models.Count} models on {BackendName}: {string.Join("; ", wrong)}");
        });
    }

    /// <summary>Every integer type a quantized model stores its constants in is read, its ends included. Until 2026-12-23 the 16-bit, the unsigned and the packed 4- and 2-bit types were refused at load.</summary>
    [TestMethod]
    public async Task QuantizedOperators_IntegerInitializers_AreRead() => await RunTest(async accelerator =>
    {
        void Check<T>(int type, T[] values, Func<T, float> want) where T : unmanaged
        {
            var tensor = new Onnx.OnnxTensorProto { Name = $"type {type}", DataType = type, Dims = new long[] { values.Length }, RawData = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray() };
            if (!tensor.ToFloatArray().SequenceEqual(values.Select(want))) throw new Exception($"{typeof(T).Name}: {string.Join(", ", tensor.ToFloatArray())}, stored are {string.Join(", ", values)}");
        }
        Check(2, new byte[] { 0, 1, 128, 255 }, v => v); Check(3, new sbyte[] { -128, -1, 0, 127 }, v => v); Check(4, new ushort[] { 0, 1, 32768, 65535 }, v => v); Check(5, new short[] { -32768, -1, 0, 32767 }, v => v);
        Check(6, new[] { int.MinValue, -1, 0, 77 }, v => v); Check(7, new[] { -(1L << 40), -1, 0, 77 }, v => v); Check(12, new uint[] { 0, 1, 1u << 31, uint.MaxValue }, v => v); Check(13, new ulong[] { 0, 1, 1UL << 63, 77 }, v => v);
        // several values in a byte, the first in the lowest bits; an odd count leaves the end of the last byte unused. In raw_data, and in int32_data with a byte in each entry
        foreach (var (type, bytes, want) in new[]
        {
            (21, new byte[] { 0xF0, 0x98, 0x07 }, new float[] { 0, 15, 8, 9, 7 }), (22, new byte[] { 0xF0, 0x98, 0x07 }, new float[] { 0, -1, -8, -7, 7 }),
            (25, new byte[] { 0b11100100, 0b10 }, new float[] { 0, 1, 2, 3, 2 }), (26, new byte[] { 0b11100100, 0b10 }, new float[] { 0, 1, -2, -1, -2 }),
        })
            foreach (bool raw in new[] { true, false })
            {
                var tensor = new Onnx.OnnxTensorProto { Name = $"type {type}", DataType = type, Dims = new long[] { want.Length }, RawData = raw ? bytes : null, Int32Data = raw ? null : bytes.Select(b => (int)b).ToArray() };
                if (!tensor.ToFloatArray().SequenceEqual(want)) throw new Exception($"type {type}, raw_data {raw}: {string.Join(", ", tensor.ToFloatArray())}, stored are {string.Join(", ", want)}");
            }
        // uint64_data, through both parsers: a graph (field 7) with one initializer (field 5): dims 3, type UINT64, name "u", 1, 300 and 2^63 as varints
        byte[] big = { 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01 }, init = new byte[] { 0x08, 3, 0x10, 13, 0x42, 1, (byte)'u', 0x5A, 13, 1, 0xAC, 0x02 }.Concat(big).ToArray();
        byte[] graph = new byte[] { 0x2A, (byte)init.Length }.Concat(init).ToArray(), file = new byte[] { 0x3A, (byte)graph.Length }.Concat(graph).ToArray();
        var parsed = new[] { Onnx.OnnxParser.Parse(file), await Onnx.OnnxParser.ParseFromStreamAsync(new MemoryStream(file)) };
        foreach (var model in parsed)
            if (!model.Graph.Initializers.Single().ToFloatArray().SequenceEqual(new[] { 1f, 300f, 9223372036854775808f })) throw new Exception($"uint64_data: {string.Join(", ", model.Graph.Initializers.Single().ToFloatArray())}");
    });

    /// <summary>A zero point whose type is not known is refused with its name: the range of the output hangs on it. A graph stored without any types keeps ONNX's default, uint8.</summary>
    [TestMethod]
    public async Task QuantizedLowering_RefusesAnUnknownType() => await RunTest(async accelerator =>
    {
        Graph.ModelGraph Make(Dictionary<string, int>? types) => new()
        {
            Name = "q", Inputs = { new() { Name = "x", Shape = new[] { 4 } }, new() { Name = "z", Shape = new[] { 1 } } }, Outputs = { new() { Name = "y", Shape = new[] { 4 } } },
            Initializers = { ["s"] = new[] { 1 } }, InitializerDataTypes = types, Nodes = { new() { OpType = "QuantizeLinear", Inputs = { "x", "s", "z" }, Outputs = { "y" } } },
        };
        long Max(Graph.ModelGraph g) { Graph.QuantizedLowering.Lower(g); return (long)g.Nodes[0].GetTypedAttributes()["_qmax"]; }
        if (Max(Make(null)) != 255) throw new Exception("without types: not uint8");
        if (Max(Make(new() { ["s"] = 1, ["z"] = 3 })) != 127) throw new Exception("int8 zero point: not int8");
        try { Max(Make(new() { ["s"] = 1 })); } catch (NotSupportedException e) when (e.Message.Contains("'z'")) { await Task.CompletedTask; return; }
        throw new Exception("a zero point of unknown type was taken");
    });
}
