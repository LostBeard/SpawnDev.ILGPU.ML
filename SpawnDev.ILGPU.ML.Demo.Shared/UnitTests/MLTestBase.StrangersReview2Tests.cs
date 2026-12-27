using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Formats;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.PyTorch;
using SpawnDev.ILGPU.ML.SafeTensors;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.TFLite;
using SpawnDev.ILGPU.ML.UniRig;
using SpawnDev.UnitTesting;
using System.Text;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // the parts of a protobuf file
    private static byte[] SfVarint(long value) { ulong v = (ulong)value; var o = new List<byte>(); while (v >= 0x80) { o.Add((byte)(v | 0x80)); v >>= 7; } o.Add((byte)v); return o.ToArray(); }
    private static byte[] SfField(int field, params byte[][] data) { byte[] all = [.. data.SelectMany(d => d)]; return [.. SfVarint(field << 3 | 2), .. SfVarint(all.Length), .. all]; }
    private static byte[] SfText(int field, string text) => SfField(field, Encoding.ASCII.GetBytes(text));
    private static byte[] SfNumber(int field, long value) => [.. SfVarint(field << 3), .. SfVarint(value)];

    /// <summary>A qwen3 model of 2 layers, 8 values wide, with 2 heads of 4 (1 for keys and values), after <paramref name="numbers"/> and <paramref name="sides"/> have changed it.</summary>
    private static GGUFModel SfQwen(Action<Dictionary<string, ulong>>? numbers = null, Action<Dictionary<string, long[]>>? sides = null, string arch = "qwen3")
    {
        var n = new Dictionary<string, ulong> { ["block_count"] = 2, ["embedding_length"] = 8, ["attention.head_count"] = 2, ["attention.head_count_kv"] = 1, ["attention.key_length"] = 4, ["feed_forward_length"] = 16 };
        var t = new Dictionary<string, long[]> { ["token_embd.weight"] = [8, 10], ["output_norm.weight"] = [8] };
        foreach (string p in new[] { "blk.0.", "blk.1." })
            foreach (var (name, dims) in new (string, long[])[] { ("attn_norm", [8]), ("ffn_norm", [8]), ("attn_q", [8, 8]), ("attn_k", [8, 4]), ("attn_v", [8, 4]), ("attn_output", [8, 8]), ("attn_q_norm", [4]), ("attn_k_norm", [4]), ("ffn_gate", [8, 16]), ("ffn_up", [8, 16]), ("ffn_down", [16, 8]) }) t[p + name + ".weight"] = dims;
        numbers?.Invoke(n); sides?.Invoke(t); ulong at = 0; var tensors = new List<(string, long[], GGMLType, ulong)>();
        foreach (var (name, dims) in t) { tensors.Add((name, dims, GGMLType.F32, at)); at += ((ulong)dims.Aggregate(4L, (x, y) => x * y) + 31) / 32 * 32; }
        return GGUFParser.Parse(SfGguf(n.Select(v => ($"{arch}.{v.Key}", v.Value)).ToArray(), tensors.ToArray(), new byte[at], arch));
    }

    /// <summary>Heads and widths are numbers in a GGUF file's metadata, and caches and kernels go by them: tensors of other sides are refused before the device gives memory or reads behind the end of a buffer. Names are looked up in a table.</summary>
    [TestMethod]
    public async Task StrangersFiles_HeadsAndSides() => await RunPureTest(async () =>
    {
        static string? Why(GGUFModel m) => GgufBatchDecoder.SidesFit(m, out string reason) ? null : reason;
        void Fine(string what, GGUFModel m) { Sf(Why(m) == null, $"{what}: {Why(m)}"); int nodes = GGUFGraphBuilder.BuildGraph(m).Graph.Nodes.Count; Sf(nodes > 20, $"{what}: {nodes} nodes"); }
        Fine("an ordinary model", SfQwen()); Fine("one without norms of the heads", SfQwen(null, t => { foreach (string k in t.Keys.Where(k => k.Contains("_q_norm") || k.Contains("_k_norm")).ToList()) t.Remove(k); }));
        Fine("one with a head and biases of its own", SfQwen(null, t => { t["output.weight"] = [8, 10]; t["blk.0.attn_q.bias"] = [8]; t["blk.1.attn_v.bias"] = [4]; }));

        foreach (var (key, value) in new (string, ulong)[] { ("block_count", 3), ("block_count", 5000), ("embedding_length", 16), ("embedding_length", 1ul << 32), ("attention.head_count", 0), ("attention.head_count", 4), ("attention.head_count_kv", 0), ("attention.head_count_kv", 2), ("attention.head_count_kv", 3), ("attention.head_count_kv", 1ul << 40),
            ("attention.key_length", 8), ("attention.key_length", (1ul << 32) + 4), ("feed_forward_length", 32), ("feed_forward_length", 0) }) Sf(Why(SfQwen(n => n[key] = value)) != null, $"{key} of {value}: fits");
        // heads x width that counts past 2^64 and comes out at 8 again: every tensor has the right sides, and a cache would be made for a million heads
        ulong million = (1 << 20) + 1, width; do { million += 2; width = million; for (int i = 0; i < 6; i++) width *= 2 - million * width; width *= 8; } while (width >> 62 != 0);
        Sf(million * width == 8 && Why(SfQwen(n => { n["attention.head_count"] = n["attention.head_count_kv"] = million; n["attention.key_length"] = width; }, t =>
        {
            foreach (string p in new[] { "blk.0.", "blk.1." }) { t.Remove(p + "attn_q_norm.weight"); t.Remove(p + "attn_k_norm.weight"); t[p + "attn_k.weight"] = t[p + "attn_v.weight"] = [8, 8]; }
        })) != null, $"{million} heads of {width}: fits");
        foreach (string name in SfQwen().Tensors.Select(t => t.Name).Where(n => n.StartsWith("blk.1.") || n == "output_norm.weight"))
        {
            Sf(Why(SfQwen(null, t => t[name] = [.. t[name][..^1], t[name][^1] / 2]))?.Contains(name) == true, $"half of {name}: fits"); Sf(Why(SfQwen(null, t => t.Remove(name)))?.Contains(name) == true, $"without {name}: fits");
        }
        foreach (var (name, dims) in new (string, long[])[] { ("token_embd.weight", [4, 10]), ("token_embd.weight", [8, 0]), ("output.weight", [8, 9]), ("blk.1.attn_q.bias", [4]), ("blk.0.attn_k.bias", [8]), ("blk.0.attn_v.bias", [2]), ("blk.1.ffn_down.weight", [8, 16]) }) Sf(Why(SfQwen(null, t => t[name] = dims)) != null, $"{name} of ({string.Join(", ", dims)}): fits");

        int Many = OperatingSystem.IsBrowser() ? 20_000 : 200_000; string[] names = Enumerable.Range(0, Many).Select(i => $"blk.{i:D9}.attn_norm.weight").ToArray(); var gguf = new GGUFModel { Tensors = names.Select(n => new GGUFTensorInfo { Name = n }).ToArray() }; var st = new SafeTensorsFile { Tensors = names.Select(n => new SafeTensorInfo { Name = n }).ToArray() };
        Sf(await SfRead("a name looked up again and again in a GGUF file", () => names.Count(n => gguf.FindTensor(n)?.Name == n), 96 << 20) == Many, "GGUF names"); Sf(await SfRead("a name looked up again and again in a SafeTensors file", () => names.Count(st.HasTensor), 96 << 20) == Many, "SafeTensors names");
        gguf.Tensors = gguf.Tensors[..1]; st.Tensors = st.Tensors[..1]; Sf(gguf.FindTensor(names[0]) != null && gguf.FindTensor(names[1]) == null && st.HasTensor(names[0]) && !st.HasTensor(names[1]), "names after the tensors were replaced");
    });

    /// <summary>The same for the graph of a model and the caches made by its heads: what the metadata says is compared with the tensors of each layer, for norms and biases as well.</summary>
    [TestMethod]
    public async Task StrangersFiles_GraphSides() => await RunPureTest(async () =>
    {
        foreach (var (key, value) in new (string, ulong)[] { ("attention.head_count_kv", 1 << 20), ("attention.head_count_kv", 2), ("attention.key_length", 1 << 18), ("attention.head_count", 3), ("attention.head_count", 0), ("attention.head_count", 1ul << 32), ("rope.dimension_count", 8) }) await SfRefused($"a graph with {key} of {value}", () => GGUFGraphBuilder.BuildGraph(SfQwen(n => n[key] = value)));
        foreach (var (name, dims) in new (string, long[])[] { ("output_norm.weight", [4]), ("blk.1.ffn_norm.weight", [4]), ("blk.1.attn_q_norm.weight", [2]), ("blk.1.attn_v.weight", [8, 2]), ("blk.1.attn_q.weight", [8, 16]), ("blk.1.attn_k.weight", [8, 2, 1]) }) await SfRefused($"a graph with {name} of ({string.Join(", ", dims)})", () => GGUFGraphBuilder.BuildGraph(SfQwen(null, t => t[name] = dims)));
        await SfRefused("a cache for a million heads", () => GGUFGraphBuilder.GetLayerAttnConfig(SfQwen(n => n["attention.head_count_kv"] = 1 << 20), 1, 2, 1, 4)); await SfRefused("a cache for heads and no tensors", () => GGUFGraphBuilder.GetLayerAttnConfig(new GGUFModel(), 0, 2, 1 << 20, 4));
        var list = SfQwen(); list.Metadata["qwen3.attention.head_count"] = new[] { 2, 2 }; await SfRefused("a graph with a list of head counts", () => GGUFGraphBuilder.BuildGraph(list)); Sf(!GgufSupport.Of(list).Runs, "the header check of a list of head counts");
        Sf(list.GetMetadataInt("qwen3.attention.head_count", 7) == 7 && list.GetMetadataFloat("qwen3.attention.head_count", 7) == 7 && list.GetMetadataIntArray("qwen3.attention.head_count") is [2, 2], "a list in the metadata is no number");
        foreach (string none in new[] { "embedding_length", "attention.head_count", "patch_size" })
        {
            var tower = GGUFParser.Parse(SfGguf(new (string, ulong)[] { ("embedding_length", 8), ("attention.head_count", 2), ("patch_size", 2), ("block_count", 1) }.Where(n => n.Item1 != none).Select(n => ("clip.vision." + n.Item1, n.Item2)).ToArray(), [], [], "clip"));
            tower.Metadata["clip.projector_type"] = "qwen3vl_merger"; await SfRefused($"a vision tower without {none}", () => GGUFGraphBuilder.BuildGraph(tower));
        }
        await SfRefused("a bias of 4 for a norm of 8", () => GGUFGraphBuilder.BuildGraph(SfQwen(null, t => t["output_norm.bias"] = [4], "gpt2")));
    });

    /// <summary>ONNX: what a file says of a constant's shape is not the constant's shape, a node says what it does, a condition with a long name does not name everything in its branches, and inputs are told from weights in one go.</summary>
    [TestMethod]
    public async Task StrangersFiles_OnnxClaims() => await RunPureTest(async () =>
    {
        byte[] two = SfField(1, SfText(2, "c"), SfText(4, "Constant"), SfField(5, SfText(1, "value"), SfField(5, SfField(1, SfVarint(2)), SfNumber(2, 1), SfField(9, new byte[8])), SfNumber(20, 4))), claim = SfField(13, SfText(1, "c"), SfField(2, SfField(1, SfNumber(1, 1), SfField(2, SfField(1, SfNumber(1, 1 << 30))))));
        var (info, weights) = OnnxLoader.LoadModel(SfField(7, two, claim)); Sf(info.ValueShapes["c"] is [2] && weights["c"].Length == 2, $"a constant of 2 values that is said to have 2^30: ({string.Join(", ", info.ValueShapes["c"])})");
        await SfRefused("nodes that do nothing", () => OnnxLoader.LoadModel(SfField(7, two, SfField(1), SfField(1)))); await SfRefused("nodes that do nothing, streamed", () => OnnxParser.ParseFromStreamAsync(new MemoryStream(SfField(7, two, SfField(1)))).GetAwaiter().GetResult());
        Sf(InferenceSession.NoValues("w", 64).Length == 64, "a few zeros"); await SfRefused("65 values that are not there", () => InferenceSession.NoValues("w", 65));

        static OnnxGraphProto Branch(int nodes) => new() { Nodes = Enumerable.Range(0, nodes).Select(i => new OnnxNodeProto { OpType = "Relu", Name = $"n{i}", Inputs = ["x"], Outputs = [$"y{i}"] }).ToList(), Outputs = [new OnnxValueInfoProto { Name = "y0" }] };
        static OnnxGraphProto Conditional(string condition, int nodes) => new() { Inputs = [new OnnxValueInfoProto { Name = condition }], Nodes = [new OnnxNodeProto { OpType = "If", Name = "choice", Inputs = [condition], Outputs = ["y"],
            Attributes = [new OnnxAttributeProto { Name = "then_branch", Type = OnnxAttributeType.GRAPH, G = Branch(nodes) }, new OnnxAttributeProto { Name = "else_branch", Type = OnnxAttributeType.GRAPH, G = Branch(nodes) }] }] };
        var g = Conditional("cond", 2); Sf(IfSplice.SpliceInputConditionedIfs(g) is ["cond"] && g.Nodes.Count == 5 && g.Nodes[0].Name == "cond=1::n0" && g.Nodes[4].Inputs.SequenceEqual(["cond", "cond=1::y0", "cond=0::y0"]), $"a condition: {string.Join(" ", g.Nodes.Select(n => n.Name))}");
        string name = new('c', 100_000); g = Conditional(name, 200); await SfRead("a condition with a name of 100,000 letters", () => IfSplice.SpliceInputConditionedIfs(g), 4 << 20); Sf(g.Nodes.Count == 401 && g.Nodes[^1].Inputs[0] == name && g.Nodes[^1].Inputs[1] == g.Nodes[0].Outputs[0] && g.Nodes[0].Outputs[0] != g.Nodes[200].Outputs[0], "the branches of a condition with a long name");

        int many = OperatingSystem.IsBrowser() ? 100 : 100_000; using var s = new MemoryStream(); for (int i = 0; i < many; i++) { s.Write(SfField(11, SfText(1, $"input{i:D9}"))); s.Write(SfField(5, SfField(1, SfVarint(0)), SfNumber(2, 1), SfText(8, $"weight{i:D8}"))); }
        s.Write(SfField(11, SfText(1, "weight00000001"))); byte[] file = SfField(7, two, s.ToArray()); var seen = await SfRead($"{many:N0} inputs and as many weights", () => ModelInspectorHelper.InspectOnnx(file), 1L << 30); Sf(seen.Inputs.Length == many, $"{seen.Inputs.Length} inputs of {many}");
    });

    /// <summary>TensorFlow Lite: the numbers of a shape, a permutation or an axis are read again for each operator that has them, and names are made for each operator.</summary>
    [TestMethod]
    public async Task StrangersFiles_OperatorsOverAndOver() => await RunPureTest(async () =>
    {
        static TFLiteTensor Of(string name, TFLiteTensorType type, int buffer, params int[] shape) => new() { Name = name, Type = type, Shape = shape, BufferIndex = buffer };
        static ModelGraphNodes Nodes(int code, byte[] raw, TFLiteTensor[] tensors, params TFLiteOperator[] operators) => ModelGraphNodes.Of(TFLiteLoader.ConvertToModelGraph(new TFLiteModel { RawData = raw, OperatorCodes = [new TFLiteOperatorCode { BuiltinCode = code }], Buffers = [new TFLiteBuffer { DataOffset = 0, DataLength = raw.Length }, new TFLiteBuffer()], Subgraphs = [new TFLiteSubGraph { Tensors = tensors, Operators = operators, Inputs = [0], Outputs = [2] }] }));
        foreach (var (code, what, numbers) in new[] { (22, "a shape", new[] { 1, 4 }), (39, "a permutation", new[] { 1, 0 }), (70, "an axis", new[] { 0, 3 }) })
        {
            ModelGraphNodes With(int count) => Nodes(code, Enumerable.Range(0, count).SelectMany(i => BitConverter.GetBytes(i < 2 ? numbers[i] : 0)).ToArray(), [Of("x", TFLiteTensorType.Float32, 1, 2, 2), Of("numbers", TFLiteTensorType.Int32, 0, count), Of("y", TFLiteTensorType.Float32, 1, 2, 2)], new TFLiteOperator { Inputs = [0, 1], Outputs = [2], BuiltinOptionsOffset = 4 });
            Sf(With(2).Holds(numbers), $"{what} of 2 numbers"); await SfRefused($"{what} of 1,000 numbers", () => With(1000));
        }
        // ReshapeOptions { new_shape }: the table's list of fields at 4, the table at 12, the numbers at 20
        static byte[] Options(int count) { using var s = new MemoryStream(); using var w = new BinaryWriter(s); w.Write(0); w.Write((short)6); w.Write((short)8); w.Write((short)4); w.Write((short)0); w.Write(8); w.Write(4); w.Write(count); for (int i = 0; i < count; i++) w.Write(i + 3); return s.ToArray(); }
        static ModelGraphNodes Reshape(int count) => Nodes(22, Options(count), [Of("x", TFLiteTensorType.Float32, 1, 3, 4), Of("none", TFLiteTensorType.Float32, 1, 1), Of("y", TFLiteTensorType.Float32, 1, 3, 4)], new TFLiteOperator { Inputs = [0], Outputs = [2], BuiltinOptionsOffset = 12 });
        Sf(Reshape(2).Holds([3, 4]), "a shape in the operator's options"); await SfRefused("1,000 numbers in the operator's options", () => Reshape(1000));
        var same = new TFLiteOperator { Inputs = [0, 1, 3], Outputs = [2] }; string longName = new('y', 5000);
        await SfRefused("one operator 20,000 times", () => Nodes(9, new byte[16], [Of("x", TFLiteTensorType.Float32, 1, 1, 2), Of("w", TFLiteTensorType.Float32, 0, 2, 2), Of(longName, TFLiteTensorType.Float32, 1, 1, 2), Of("b", TFLiteTensorType.Float32, 0, 2)], Enumerable.Repeat(same, 20_000).ToArray()), 64 << 20);
        // MAX_POOL_2D with an activation, whose name is made from the last of its outputs: options with the activation in field 5
        byte[] pool = [0, 0, 0, 0, 16, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 16, 0, 0, 0, 1, 0, 0, 0]; var pooled = new TFLiteOperator { Inputs = [0], Outputs = [1, 2], BuiltinOptionsOffset = 20 }; TFLiteTensor[] ends = [Of("x", TFLiteTensorType.Float32, 1, 1, 2, 2, 1), Of("y", TFLiteTensorType.Float32, 1, 1, 1, 1, 1), Of(longName, TFLiteTensorType.Float32, 1, 1, 1, 1, 1)];
        Sf(Nodes(17, pool, ends, pooled).All.Any(n => n.OpType == "Relu"), "a pool with an activation"); await SfRefused("one pool with a second output 20,000 times", () => Nodes(17, pool, ends, Enumerable.Repeat(pooled, 20_000).ToArray()), 64 << 20);

    });

    /// <summary>
    /// PyTorch: every command that leaves nothing a tensor needs, with its bytes (most hold a full stop, which ends a pickle where a command is expected), in front of a tensor: the tensor is found behind it. Lengths that are not true and names put
    /// together from one another over and over are refused, and a long name that fifty tensors share is there once.
    /// </summary>
    [TestMethod]
    public async Task StrangersFiles_PickleCommands() => await RunPureTest(async () =>
    {
        static byte[] Four(int n) => BitConverter.GetBytes(n); static byte[] Eight(long n) => BitConverter.GetBytes(n); static byte[] Word(string s) => [0x8C, (byte)s.Length, .. Encoding.ASCII.GetBytes(s)]; static byte[] Class(string module, string name) => [(byte)'c', .. Encoding.ASCII.GetBytes($"{module}\n{name}\n")];
        // torch._utils._rebuild_tensor_v2(a storage of one float, 0, (1, 1), (1, 1), False, None)
        static byte[] Tensor(byte[] key) => [.. Class("torch._utils", "_rebuild_tensor_v2"), 0x28, 0x28, .. Word("storage"), .. Class("torch", "FloatStorage"), .. key, .. Word("cpu"), 0x4B, 1, 0x74, 0x51, 0x4B, 0, 0x4B, 1, 0x4B, 1, 0x86, 0x4B, 1, 0x4B, 1, 0x86, 0x89, 0x4E, 0x74, 0x52];
        byte[] rest = [0x7D, .. Word("w"), .. Tensor(Word("a")), 0x73, 0x2E];
        foreach (var (what, command) in new (string, byte[])[] { ("nothing", []), ("a frame", [0x95, .. Eight(0x2E2E)]), ("BINBYTES", [0x42, .. Four(3), 0x2E, 0x2E, 0x2E]), ("BINSTRING", [0x54, .. Four(2), 0x2E, 0x2E]), ("SHORT_BINBYTES", [0x43, 2, 0x2E, 0x2E]), ("SHORT_BINSTRING", [0x55, 1, 0x2E]),
            ("BINUNICODE8", [0x8D, .. Eight(1), 0x2E]), ("BINBYTES8", [0x8E, .. Eight(2), 0x2E, 0x2E]), ("BYTEARRAY8", [0x96, .. Eight(1), 0x2E]), ("EXT1", [0x82, 0x2E]), ("EXT2", [0x83, 0x2E, 0x2E]), ("EXT4", [0x84, 0x2E, 0x2E, 0x2E, 0x2E]), ("LONG1", [0x8A, 1, 0x2E]), ("LONG4", [0x8B, .. Four(1), 0x2E]),
            ("BININT2", [0x4D, 0x2E, 0x2E]), ("BINFLOAT", [0x47, .. Eight(0x2E2E2E2E2E2E2E2E)]), ("FLOAT", [.. "F1.5\n"u8]), ("INT", [.. "I7\n"u8]), ("LONG", [.. "L7L\n"u8]), ("STRING", [.. "S'.'\n"u8]), ("UNICODE", [.. "V.\n"u8]), ("INST", [.. "(ia.b\n.c\n"u8]), ("PUT and GET", [.. "Np3\n0g3\n"u8]),
            ("DUP", [0x4E, 0x32]), ("POP_MARK", [0x28, 0x4E, 0x31]), ("EMPTY_SET", [0x8F]), ("FROZENSET", [0x28, 0x91]), ("a buffer outside", [0x97, 0x98]) })
            Sf(PickleReader.ReadTensors([0x80, 4, .. command, .. rest]) is [{ Name: "w", StorageKey: "a", Shape.Length: 2 }], $"a tensor behind {what}");
        await SfRefused("PERSID", () => PickleReader.ReadTensors([0x80, 0, .. "P.\n"u8, .. rest])); await SfRefused("2 GB of bytes that are not there", () => PickleReader.ReadTensors([0x80, 4, 0x42, .. Four(int.MaxValue), .. rest])); await SfRefused("fewer than no bytes", () => PickleReader.ReadTensors([0x80, 4, 0x8E, .. Eight(-9), .. rest]));

        byte[] Named(int letters, int levels) => [0x80, 2, 0x58, .. Four(letters), .. Enumerable.Repeat((byte)'k', letters), 0x71, 0, .. Enumerable.Repeat(new byte[] { 0x7D, 0x68, 0 }, levels).SelectMany(b => b), .. Tensor(Word("a")), .. Enumerable.Repeat((byte)0x73, levels), 0x2E];
        Sf(PickleReader.ReadTensors(Named(5000, 3)) is [{ Name.Length: 15002 }], "a name of three long parts"); var deep = Named(100_000, 60); await SfRefused("sixty names of 100,000 letters inside one another", () => PickleReader.ReadTensors(deep), 16 << 20);
        byte[] Stored(string key) => [0x80, 2, 0x58, .. Four(key.Length), .. Encoding.ASCII.GetBytes(key), 0x71, 0, 0x7D, .. Enumerable.Range(0, 50).SelectMany(i => (byte[])[0x8C, 2, (byte)'w', (byte)(48 + i), .. Tensor([0x68, 0]), 0x73]), 0x2E];
        Sf(PickleReader.ReadTensors(Stored("7")) is { Count: 50 } many && many.All(t => t.StorageKey == "7"), "fifty tensors of one storage"); var one = Stored(new string('a', 300_000)); await SfRead("fifty tensors of a storage with a long name", () => PickleReader.ReadTensors(one).Count == 50, 8 << 20);
    });

    private sealed record ModelGraphNodes(List<SpawnDev.ILGPU.ML.Graph.GraphNode> All, Dictionary<string, float[]> Constants)
    {
        public static ModelGraphNodes Of((SpawnDev.ILGPU.ML.Graph.ModelGraph Graph, Dictionary<string, float[]> Weights) made) => new(made.Graph.Nodes, made.Weights);

        /// <summary>Whether an operator is given exactly these numbers, as an attribute or as a constant.</summary>
        public bool Holds(int[] numbers) => All.Any(n => n.Inputs.Any(i => Constants.TryGetValue(i, out var c) && c.SequenceEqual(numbers.Select(v => (float)v)))
            || n.GetTypedAttributes().Any(a => a.Value is long[] v && v.SequenceEqual(numbers.Select(x => (long)x))));
    }

    /// <summary>A file of which only the length is known.</summary>
    private sealed class SfLong(long length) : MemoryStream { public override long Length => length; }

    /// <summary>
    /// Weights beside an ONNX file: tensors above 2 GB and those without a length of their own load, places behind the end and types nobody can stream are refused before memory is taken, and so are many copies of the same bytes.
    /// </summary>
    [TestMethod]
    public async Task StrangersFiles_OutsideWeights() => await RunTest(async accelerator =>
    {
        BufferPool.RequireBytes("w", 800_000_000, 3_200_000_000, 1, new SfLong(4L << 30), 1L << 29); BufferPool.RequireBytes("none", 0, 0, 1, new MemoryStream(), 0);
        foreach (var (what, count, length, at) in new[] { ("a start before the file", 4, 16L, -16L), ("one byte past the end", 4, 16L, 49L), ("a place that wraps around", 4, 16L, long.MaxValue), ("a length that wraps around", 4, long.MaxValue, 32L), ("fewer bytes than values", 5, 16L, 0L), ("a length below 0", 0, -1L, 0L) })
            await SfRefused(what, () => { BufferPool.RequireBytes("w", count, length, 1, new MemoryStream(new byte[64]), at); return null; });
        string? unknown = null; try { BufferPool.RequireBytes("w", 4, 16, 14, new MemoryStream(new byte[64]), 0); } catch (NotSupportedException e) { unknown = e.Message; } Sf(unknown != null, "complex numbers can be streamed");

        // y = x + w (+ others), the weights in a second file
        static byte[] Outside(string name, int type, int count, long at, long? length) => SfField(5, SfField(1, SfVarint(count)), SfNumber(2, type), SfText(8, name), SfField(13, SfText(1, "location"), SfText(2, "w.bin")), SfField(13, SfText(1, "offset"), SfText(2, $"{at}")), length is { } n ? SfField(13, SfText(1, "length"), SfText(2, $"{n}")) : [], SfNumber(14, 1));
        static byte[] Value(int field, string name, int count) => SfField(field, SfText(1, name), SfField(2, SfField(1, SfNumber(1, 1), SfField(2, SfField(1, SfNumber(1, count))))));
        static byte[] Sum(int count, params byte[][] tensors) => [.. SfNumber(1, 8), .. SfField(7, [.. Enumerable.Range(0, tensors.Length).Select(i => SfField(1, SfText(1, i == 0 ? "x" : $"s{i}"), SfText(1, $"w{i}"), SfText(2, i == tensors.Length - 1 ? "y" : $"s{i + 1}"), SfText(3, $"add{i}"), SfText(4, "Add"))), SfText(2, "g"), .. tensors, Value(11, "x", count), Value(12, "y", count)]), .. SfField(8, SfNumber(2, 17))];
        async Task<float[]> Run(byte[] model, byte[] outside, int count)
        {
            using var session = await InferenceSession.CreateFromStreamAsync(accelerator, new MemoryStream(model), inputShapes: new() { ["x"] = [count] }, externalDataStream: new MemoryStream(outside));
            using var x = accelerator.Allocate1D(Enumerable.Range(0, count).Select(i => i + 0.5f).ToArray()); var y = (await session.RunAsync(new Dictionary<string, Tensor> { ["x"] = new Tensor(x.View, [count]) }))["y"];
            using var host = accelerator.Allocate1D<float>(count); host.View.CopyFrom(y.Data.SubView(0, count)); await accelerator.SynchronizeAsync(); return await host.CopyToHostAsync<float>();
        }
        byte[] numbers = [.. new byte[8], .. new long[] { 5, -7, 1 << 20 }.SelectMany(BitConverter.GetBytes)];
        foreach (long? length in new long?[] { 24, null }) { var y = await Run(Sum(3, Outside("w0", 7, 3, 8, length)), numbers, 3); Sf(y is [5.5f, -5.5f, 1048578.5f], $"whole numbers from a second file, length {length?.ToString() ?? "not given"}: {string.Join(" ", y)}"); }
        const int Values = 50_000; var ones = new byte[Values * 4]; for (int i = 0; i < Values; i++) BitConverter.TryWriteBytes(ones.AsSpan(i * 4), 1f);
        var twice = await Run(Sum(Values, Outside("w0", 1, Values, 0, ones.Length), Outside("w1", 1, Values, 0, ones.Length)), ones, Values); Sf(twice[0] == 2.5f && twice[^1] == Values + 1.5f, $"two weights of the same bytes: {twice[0]} {twice[^1]}");
        string? how = null; try { await Run(Sum(Values, Enumerable.Range(0, 40).Select(i => Outside($"w{i}", 1, Values, 0, ones.Length)).ToArray()), ones, Values); } catch (InvalidDataException e) { how = e.Message; } Sf(how?.Contains("over and over") == true, $"forty weights of the same bytes: {how ?? "loaded"}");

    });

    /// <summary>An embedding without width, a joint that is in a skeleton twice; and what other programs write: a GLB without its length, one with bytes behind its text, a WAV file whose length was never filled in.</summary>
    [TestMethod]
    public async Task StrangersFiles_NeverFilledIn() => await RunPureTest(async () =>
    {
        static byte[] Hf(long rows, long width)
        {
            var parts = new List<string>(); long at = 0; void Add(string name, params long[] shape) { long bytes = shape.Aggregate(4L, (a, b) => a * b); parts.Add($"'model.{name}.weight':{{'dtype':'F32','shape':[{string.Join(",", shape)}],'data_offsets':[{at},{at += bytes}]}}"); }
            Add("embed_tokens", rows, width); Add("norm", width); foreach (var (n, s) in new (string, long[])[] { ("self_attn.q_norm", [4]), ("self_attn.k_norm", [4]), ("self_attn.q_proj", [8, width]), ("self_attn.k_proj", [4, width]), ("mlp.gate_proj", [16, width]) }) Add("layers.0." + n, s);
            return SfSafeTensors("{" + string.Join(",", parts) + "}", new byte[at]);
        }
        static GGUFModel Read(byte[] file) => SafeTensorsGguf.FromHfQwen3Async(new MemoryStream(file), "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}").GetAwaiter().GetResult();
        Sf(Read(Hf(10, 8)).EmbeddingLength == 8, "a small Qwen3"); await SfRefused("20 million rows of nothing", () => Read(Hf(20_000_000, 0)));

        static byte[] Skinned(string joints) => SfGlb("{'asset':{'version':'2.0'},'skins':[{'joints':[" + joints + "]}],'nodes':[{'children':[1]},{'translation':[1,2,3]}]}", new byte[4]);
        Sf(RiggedGlb.ReadSkeleton(Skinned("0,1")).Parents is [-1, 0], "a skeleton of two joints"); await SfRefused("a joint that is there twice", () => RiggedGlb.ReadSkeleton(Skinned("0,1,1")));
        byte[] triangle = SfGlb("{'asset':{'version':'2.0'},'buffers':[{'byteLength':36}],'meshes':[{'primitives':[{'attributes':{'POSITION':0}}]}],'accessors':[{'bufferView':0,'componentType':5126,'count':3,'type':'VEC3'}],'bufferViews':[{'buffer':0,'byteLength':36}]}", new byte[36]);
        triangle.AsSpan(8, 4).Clear(); Sf(GLTFLoader.LoadGLB(triangle).Indices is [0, 1, 2], "a GLB whose length was never filled in");
        int text = 20 + BitConverter.ToInt32(triangle, 12); byte[] alone = [.. triangle[..text], .. Enumerable.Repeat((byte)0xEE, 21)]; BitConverter.TryWriteBytes(alone.AsSpan(8), text); Sf(GLTFLoader.Chunks(alone) is { Bin: null } c && c.Json.Length == text - 20, "a GLB of text alone, with bytes behind its end");
        BitConverter.TryWriteBytes(alone.AsSpan(8), alone.Length); await SfRefused("a chunk inside the GLB that is longer than it", () => GLTFLoader.Chunks(alone));

        static byte[] Wav(params byte[] after) => [.. "RIFF"u8, 0, 0, 0, 0, .. "WAVEfmt "u8, 16, 0, 0, 0, 1, 0, 1, 0, 0x80, 0x3E, 0, 0, 0, 0x7D, 0, 0, 2, 0, 16, 0, .. "data"u8, 0, 0, 0, 0, .. after];
        Sf(WavDecoder.DecodeWavFile(Wav(0, 64, 0, 192)) is [0.5f, -0.5f], "a WAV file whose length was never filled in"); Sf(WavDecoder.DecodeWavFile(Wav([.. "LIST"u8, 4, 0, 0, 0, 1, 2, 3, 4])) == null, "a WAV file without sound, and a list behind it");
    });
}
