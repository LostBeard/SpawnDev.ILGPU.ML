using System.IO.Compression;
using System.Text;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Animation;
using SpawnDev.ILGPU.ML.Formats;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.PyTorch;
using SpawnDev.ILGPU.ML.SafeTensors;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.TFLite;
using SpawnDev.ILGPU.ML.UniRig;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A GGUF file: whole numbers of its metadata, its tensors, their bytes.</summary>
    private static byte[] SfGguf((string Key, ulong Value)[] numbers, (string Name, long[] Dims, GGMLType Type, ulong Offset)[] tensors, byte[] data, string arch = "llama")
    {
        using var s = new MemoryStream(); using var w = new BinaryWriter(s); void Text(string t) { w.Write((ulong)t.Length); w.Write(Encoding.ASCII.GetBytes(t)); }
        w.Write(0x46554747u); w.Write(3u); w.Write((ulong)tensors.Length); w.Write((ulong)numbers.Length + 1); Text("general.architecture"); w.Write((uint)GGUFValueType.String); Text(arch);
        foreach (var (key, value) in numbers) { Text(key); w.Write((uint)GGUFValueType.UInt64); w.Write(value); }
        foreach (var (name, dims, type, offset) in tensors) { Text(name); w.Write((uint)dims.Length); foreach (long d in dims) w.Write((ulong)d); w.Write((uint)type); w.Write(offset); }
        while (s.Length % 32 != 0) w.Write((byte)0); w.Write(data); return s.ToArray();
    }

    private static byte[] SfSafeTensors(string header, byte[] data) { var h = Encoding.UTF8.GetBytes(header.Replace('\'', '"')); return [.. BitConverter.GetBytes((long)h.Length), .. h, .. data]; }

    /// <summary>How many layers a model has is a number in its file, or in the name of one tensor: 2 billion of them built a graph until the memory was gone.</summary>
    [TestMethod]
    public async Task StrangersFiles_Layers() => await RunPureTest(async () =>
    {
        var one = SafeTensorsParser.Parse(SfSafeTensors("{'model.layers.0.self_attn.q_proj.weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}", new byte[4]));
        static HFModelConfig Config(int layers, string family) => new() { ModelType = family == "encoder" ? "bert" : family == "vision" ? "vit" : "llama", ArchitectureFamily = family, NumHiddenLayers = layers, HiddenSize = 64, NumAttentionHeads = 1, NumKeyValueHeads = 1, IntermediateSize = 64, VocabSize = 8 };
        foreach (string family in new[] { "decoder", "encoder", "vision" })
        {
            int few = SafeTensorsGraphBuilder.BuildGraph(Config(1, family), one).Nodes.Count, more = SafeTensorsGraphBuilder.BuildGraph(Config(3, family), one).Nodes.Count; Sf(more > few, $"{family}: 3 layers have {more} nodes, 1 has {few}");
            foreach (int layers in new[] { 20_000, int.MaxValue }) await SfRefused($"{family} of {layers:N0} layers and one tensor", () => SafeTensorsGraphBuilder.BuildGraph(Config(layers, family), one));
        }
        foreach (ulong layers in new[] { 20_000ul, 1ul << 31, (1ul << 32) + 1, ulong.MaxValue })
        {
            var model = GGUFParser.Parse(SfGguf([("llama.block_count", layers), ("llama.embedding_length", 64), ("llama.attention.head_count", 1)], [], []));
            // ulong.MaxValue is no number for a long and reads as "not there"
            if (layers < long.MaxValue) { string? how = null; try { GGUFGraphBuilder.BuildGraph(model); } catch (InvalidDataException e) { how = e.Message; } Sf(how?.Contains("layers") == true, $"GGUF of {layers:N0} layers: {how ?? "built"}"); }
        }
        await Task.CompletedTask;
    });

    /// <summary>The tensors of a GGUF file lie in the file: offsets that lead before its start, sides whose product wraps around, more values than there are bytes, and a hundred tensors of the same ones are refused before memory is taken.</summary>
    [TestMethod]
    public async Task StrangersFiles_GgufTensors() => await RunPureTest(async () =>
    {
        float[] want = [1.5f, -2, 3, 4]; var data = new byte[64]; Buffer.BlockCopy(want, 0, data, 32, 16);
        GGUFModel Streamed(byte[] file) { var m = GGUFParser.ParseHeader(new MemoryStream(file)); m.SourceStream = new MemoryStream(file); return m; }
        byte[] One(ulong offset, params long[] dims) => SfGguf([], [("t", dims, GGMLType.F32, offset)], data);

        var good = SfGguf([], [("a", [8], GGMLType.F32, 0), ("b", [2, 2], GGMLType.F32, 32), ("tied", [4], GGMLType.F32, 32), ("none", [0, 5], GGMLType.F32, 64), ("new", [1 << 20], (GGMLType)77, 0)], data);
        foreach (var (how, m) in new[] { ("whole", GGUFParser.Parse(good)), ("streamed", Streamed(good)) })
            for (int i = 1; i < 3; i++) Sf(m.GetTensorFloat32(m.Tensors[i])?.AsSpan().SequenceEqual(want) == true, $"{how}: tensor '{m.Tensors[i].Name}' is not what was written");

        await SfRefused("an offset that is negative as a long", () => GGUFParser.Parse(One(unchecked((ulong)-(1L << 40)), 4)));
        foreach (long[] dims in new long[][] { [1L << 40], [-4, -4], [1 << 30, 1 << 30], [1 << 30, 1 << 30, 1 << 30, 16] }) await SfRefused($"a tensor of ({string.Join(", ", dims)})", () => GGUFParser.Parse(One(0, dims)));
        foreach (var (what, file) in new[] { ("65536 x 65536 values", One(0, 65536, 65536)), ("one value past the end", One(32, 9)), ("a start past the end", One(1 << 20, 4)) })
        {
            var whole = GGUFParser.Parse(file); Sf(whole.GetTensorFloat32(whole.Tensors[0]) == null && whole.GetTensorRawBytes(whole.Tensors[0]) == null, $"{what}: values came out");
            await SfRefused(what + ", streamed", () => Streamed(file), 17 << 20);
        }
        var same = SfGguf([], Enumerable.Range(0, 100).Select(i => ($"t{i}", new long[] { 16384 }, GGMLType.F32, 0ul)).ToArray(), new byte[65536]);
        await SfRefused("100 tensors of the same bytes", () => Streamed(same), 17 << 20);
        string? said = null; try { await MmprojModel.LoadHeaderAsync(new MemoryStream(SfGguf([], [("t", [1 << 20], GGMLType.F32, 0)], data, "clip"))); } catch (Exception e) { said = e.Message; }
        Sf(said?.Contains("the file ends at") == true, $"a projector with 4 MB of shape: {said ?? "read"}");
    });

    /// <summary>TensorFlow Lite: a shape its buffer has no values for, a buffer that many tensors name, one small list of tables read over and over. PyTorch: names that double with every step, marks that are not there, shapes no storage holds.</summary>
    [TestMethod]
    public async Task StrangersFiles_LiteAndTorch() => await RunPureTest(async () =>
    {
        static TFLiteModel Lite(byte[] raw, params TFLiteTensor[] tensors) => new() { RawData = raw, Buffers = [new TFLiteBuffer { DataOffset = 0, DataLength = raw.Length }], Subgraphs = [new TFLiteSubGraph { Tensors = tensors }] };
        static TFLiteTensor Of(string name, TFLiteTensorType type, params int[] shape) => new() { Name = name, Type = type, Shape = shape, BufferIndex = 0 };
        float[] want = [1.5f, -2, 3, 4]; var four = new byte[16]; Buffer.BlockCopy(want, 0, four, 0, 16);
        var (_, read) = TFLiteLoader.ConvertToModelGraph(Lite(four, Of("w", TFLiteTensorType.Float32, 2, 2), Of("tied", TFLiteTensorType.Float32, 4), Of("fewer", TFLiteTensorType.Float32, 3)));
        Sf(read["w"].AsSpan().SequenceEqual(want) && read["tied"].AsSpan().SequenceEqual(want) && read["fewer"].Length == 3, "the constants of an ordinary file");
        foreach (var t in new[] { Of("t", TFLiteTensorType.Float32, 5), Of("t", TFLiteTensorType.Float32, 1000, 1000), Of("t", TFLiteTensorType.Float32, 65536, 65537), Of("t", TFLiteTensorType.Float16, 9), Of("t", TFLiteTensorType.UInt8, 17) })
            await SfRefused($"TFLite {t.Type} ({string.Join(", ", t.Shape)}) on 16 bytes", () => TFLiteLoader.ConvertToModelGraph(Lite(four, t)));
        await SfRefused("40 tensors of the same megabyte", () => TFLiteLoader.ConvertToModelGraph(Lite(new byte[1 << 20], Enumerable.Range(0, 40).Select(i => Of($"t{i}", TFLiteTensorType.UInt8, 1 << 20)).ToArray())), 120 << 20);
        await SfRefused("a list of tables read a thousand times", () => { var fb = new FlatBufferReader(new byte[1 << 16]); for (int i = 0; i < 1_000_000; i++) fb.VectorTableElement(0, i % 1000); return null; });

        byte[] Doubling(byte[] step) { var p = new List<byte> { 0x80, 2, 0x8C, 1, (byte)'a' }; for (int i = 0; i < 16; i++) p.AddRange(step); p.Add(0x2E); return p.ToArray(); }
        await SfRefused("a name put together from itself 16 times", () => PickleReader.ReadTensors(Doubling([0x71, 0, 0x68, 0, 0x93])));
        await SfRefused("a storage named after itself 16 times", () => PickleReader.ReadTensors(Doubling([0x71, 0, 0x28, 0x68, 0, 0x68, 0, 0x68, 0, 0x68, 0, 0x74, 0x51])));
        foreach (byte op in new byte[] { 0x74, 0x75, 0x5B }) await SfRefused($"operation {op:X} without a mark", () => PickleReader.ReadTensors([0x80, 2, 0x29, op, 0x2E]));
        foreach (byte op in new byte[] { 0x75, 0x5B }) await SfRefused($"operation {op:X} leaves its mark", () => PickleReader.ReadTensors([0x80, 2, 0x29, 0x28, 0x29, op, 0x74, 0x2E]));
        static byte[] Shaped(int sides) => [0x80, 2, 0x7D, 0x8C, 1, (byte)'w', 0x28, 0x8C, 1, (byte)'a', 0x4B, 0, 0x28, .. Enumerable.Range(0, sides).SelectMany(_ => new byte[] { 0x4B, 1 }), 0x74, 0x74, 0x73, 0x2E];
        Sf(PickleReader.ReadTensors(Shaped(3)) is [{ Name: "w", Shape.Length: 3 }], "a tensor of 3 dimensions"); await SfRefused("a tensor of 65 dimensions", () => PickleReader.ReadTensors(Shaped(65)));

        var storage = new byte[64]; Sf(InferenceSession.CountInStorage(storage, 4, [2, 6], 4) == 12 && InferenceSession.CountInStorage(storage, 0, [], 4) == 1 && InferenceSession.CountInStorage(storage, 0, [1L << 40, 0], 4) == 0, "tensors that fit their storage");
        foreach (var (offset, shape) in new (long, long[])[] { (5, [2, 6]), (0, [2_000_000_000]), (0, [1L << 62, 4]), (0, [1L << 32, 1L << 32]), (-1, [4]), (long.MaxValue, [4]) }) await SfRefused($"({string.Join(", ", shape)}) from {offset} on in 16 values", () => InferenceSession.CountInStorage(storage, offset, shape, 4));
    });

    /// <summary>SafeTensors: tensors that lie over one another. ONNX: a constant whose bytes wrap around to those it has, and a hundred tensors of the same outside bytes.</summary>
    [TestMethod]
    public async Task StrangersFiles_SameBytes() => await RunPureTest(async () =>
    {
        static string U8(string name, int from, int to) => $"'{name}':{{'dtype':'U8','shape':[{to - from}],'data_offsets':[{from},{to}]}}";
        async Task Both(string what, bool fine, params string[] entries)
        {
            var file = SfSafeTensors("{" + string.Join(",", entries) + "}", new byte[64]); int header = (int)BitConverter.ToInt64(file);
            foreach (var (how, read) in new (string, Func<object?>)[] { ("", () => SafeTensorsParser.Parse(file)), (", header only", () => SafeTensorsFileReader.ParseHeader("test", file[8..(8 + header)], 8 + header, 64)) })
                if (fine) read(); else await SfRefused(what + how, read);
        }
        await Both("one after another, in any order, with an empty one and a gap", true, U8("c", 40, 64), U8("a", 0, 16), U8("none", 16, 16), U8("first", 0, 0), U8("b", 16, 32));
        await Both("the same bytes twice", false, U8("a", 0, 64), U8("b", 0, 64)); await Both("one byte in common", false, U8("b", 31, 64), U8("a", 0, 32)); await Both("one inside another", false, U8("a", 0, 64), U8("none", 20, 20), U8("b", 20, 24));

        await SfRefused("2^29 + 1 whole numbers in 8 bytes", () => { try { return new OnnxTensorProto { Name = "w", Dims = [(1L << 29) + 1], DataType = 7, RawData = new byte[8] }.ToFloatArray(); } catch (NotSupportedException e) { throw new InvalidDataException(e.Message); } });
        static OnnxModelProto Outside(int tensors) => new() { Graph = new OnnxGraphProto { Initializers = Enumerable.Range(0, tensors).Select(i => new OnnxTensorProto { Name = $"t{i}", Dims = [25_000], DataType = 1, DataLocation = 1, ExternalData = new() { ["offset"] = "0", ["length"] = "100000" } }).ToList() } };
        var outside = new byte[100_000]; outside[99_999] = 7; var two = Outside(2); OnnxLoader.ResolveExternalData(two, outside); Sf(two.Graph.Initializers.All(t => t.RawData?.AsSpan().SequenceEqual(outside) == true), "two tensors of the same outside bytes");
        await SfRefused("100 tensors of the same outside bytes", () => { OnnxLoader.ResolveExternalData(Outside(100), outside); return null; }, 4 << 20);
    });

    /// <summary>What other programs write and 5.8.84 read: a GLB with bytes behind its end, a comment behind an OBJ face, a WAV chunk of odd length without the byte after it. And triangles taken out of meshes of every kind of index.</summary>
    [TestMethod]
    public async Task StrangersFiles_OrdinaryOnes() => await RunPureTest(async () =>
    {
        float[] at = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1]; var positions = new byte[72]; Buffer.BlockCopy(at, 0, positions, 0, 72);
        byte[] Mesh(int type, byte[] indices) => SfGlb("{'asset':{'version':'2.0'},'buffers':[{'byteLength':" + (72 + indices.Length) + "}],'meshes':[{'primitives':[{'attributes':{'POSITION':0}" + (type == 0 ? "" : ",'indices':1") + "}]}],'accessors':[{'bufferView':0,'componentType':5126,'count':6,'type':'VEC3'}"
            + (type == 0 ? "" : $",{{'bufferView':1,'componentType':{type},'count':6,'type':'SCALAR'}}") + "],'bufferViews':[{'buffer':0,'byteLength':72}" + (type == 0 ? "" : $",{{'buffer':0,'byteOffset':72,'byteLength':{indices.Length}}}") + "]}", [.. positions, .. indices]);
        foreach (var (type, indices) in new (int, byte[])[] { (0, []), (5121, [0, 1, 2, 3, 4, 5, 0, 0]), (5123, [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]), (5125, [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0]) })
        {
            var glb = Mesh(type, indices); byte[] longer = [.. glb, .. Enumerable.Repeat((byte)0xEE, 21)];
            Sf(GLTFLoader.LoadGLB(longer).Indices.AsSpan().SequenceEqual([0, 1, 2, 3, 4, 5]), $"indices of type {type}, with bytes behind the end"); Sf(RiggedGlb.Parse(longer).Bin.Length >= 72, "the same, parsed");
            foreach (var (cut, left) in new (bool[], int[])[] { ([true, false], [3, 4, 5]), ([false, true], [0, 1, 2]), ([false, false], [0, 1, 2, 3, 4, 5]) })
            {
                var m = RiggedGlb.ReadMesh(RiggedGlb.WithoutTriangles(glb, cut)); Sf(m.Indices.AsSpan().SequenceEqual(left) && m.Positions.AsSpan().SequenceEqual(at), $"indices of type {type} without triangles {string.Join(" ", cut)}: {string.Join(" ", m.Indices)}");
            }
        }
        Sf(OBJExporter.Load(Encoding.ASCII.GetBytes("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 # the only one\nf 3/1 2/2 1/3#and its back\n")).Indices.AsSpan().SequenceEqual([0, 1, 2, 2, 1, 0]), "OBJ faces with a comment");

        static byte[] Wav(byte[] before, byte[] data) { using var s = new MemoryStream(); using var w = new BinaryWriter(s); w.Write("RIFF"u8); w.Write(0); w.Write("WAVEfmt "u8); w.Write(16); w.Write((short)1); w.Write((short)1); w.Write(16000); w.Write(32000); w.Write((short)2); w.Write((short)16); w.Write(before); w.Write("data"u8); w.Write(data.Length); w.Write(data); return s.ToArray(); }
        byte[] odd = [.. "LIST"u8, 3, 0, 0, 0, 1, 2, 3], sound = [0, 64, 0, 192];
        foreach (var (how, before) in new[] { ("without the byte after it", odd), ("with the byte after it", [.. odd, 0]) }) Sf(WavDecoder.DecodeWavFile(Wav(before, sound)) is [0.5f, -0.5f], $"a WAV chunk of 3 bytes {how}");
        Sf(WavDecoder.DecodeWavFile(Wav([], [])) == null, "a WAV file without sound");

        byte[] Npy(int spaces) { var h = Encoding.ASCII.GetBytes("{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }" + new string(' ', spaces)); return [0x93, .. "NUMPY"u8, 2, 0, .. BitConverter.GetBytes(h.Length), .. h, .. BitConverter.GetBytes(1f), .. BitConverter.GetBytes(2f)]; }
        Sf(MotionClip.ReadNpy(Npy(60)).Data is [1f, 2f], "an ordinary array"); await SfRefused("an array with a header of 20,000 letters", () => MotionClip.ReadNpy(Npy(20_000)));
    });

    /// <summary>
    /// What a model writes and what stands in its chat template: a Gemma 4 tool call with a list that is never closed was read for ever, one with lists inside lists ended the process (each level cost a call), and a template of many blanks
    /// kept a regular expression busy for hours. Ordinary calls and system prompts come out as before.
    /// </summary>
    [TestMethod]
    public async Task StrangersFiles_CallsAndTemplates() => await RunPureTest(async () =>
    {
        static string Call(string arguments) => "<|tool_call>call:f" + arguments + "<tool_call|>";
        foreach (var (what, arguments, want) in new[] { ("an ordinary call", "{a:[1,2],b:{c:3,d:<|\"|>x y<|\"|>},e:true}", "{\"a\":[1,2],\"b\":{\"c\":3,\"d\":\"x y\"},\"e\":true}"), ("lists inside lists", "{a:[[1],[2,[3]]]}", "{\"a\":[[1],[2,[3]]]}"),
            ("a list that is never closed", "{a:[1}", "{\"a\":[1]}"), ("one inside another", "{a:{b:[1,[2}}", "{\"a\":{\"b\":[1,[2]]}}"), ("a list with nothing in it", "{a:[}", "{\"a\":[]}") })
        {
            var calls = await SfRead(what, () => ChatTemplates.ParseToolCalls(Call(arguments))); Sf(calls is [{ Name: "f" }] && calls[0].ArgumentsJson == want, $"{what}: {string.Join(" ", calls)}");
        }
        foreach (string level in new[] { "[", "{a:" }) await SfRead($"200,000 times {level}", () => ChatTemplates.ParseToolCalls(Call("{a:" + string.Concat(Enumerable.Repeat(level, 200_000)))), 16 << 20);

        string? Prompt(string template, ChatTemplates.ChatFormat format) { var m = new GGUFModel(); m.Metadata["tokenizer.chat_template"] = template; return ChatTemplates.TryGetDefaultSystemPrompt(m, format, out string text) ? text : null; }
        const string ChatML = "{% if x %}{{ '<|im_start|>systems <|im_end|><|im_start|>system\n  You are Q.\nBe kind. <|im_end|>\n' }}";
        Sf(Prompt(ChatML, ChatTemplates.ChatFormat.ChatML) == "You are Q.\nBe kind.", $"ChatML: '{Prompt(ChatML, ChatTemplates.ChatFormat.ChatML)}'");
        Sf(Prompt("<|start_header_id|>system<|end_header_id|>\n\nHello<|eot_id|>", ChatTemplates.ChatFormat.Llama3) == "Hello", "Llama 3");
        foreach (string none in new[] { "", "<|im_start|>system", "<|im_start|>system\n", "<|im_start|>system\n<|im_end|>", "<|im_start|>system\n' + message['content'] + '<|im_end|>", "<|im_start|>systemX<|im_end|>" }) Sf(Prompt(none, ChatTemplates.ChatFormat.ChatML) == null, $"a prompt out of '{none}'");
        string blanks = "<|im_start|>system" + new string(' ', 4_000_000);        // made here: what is counted is what reading it takes. So many that their square is minutes
        Sf(await SfRead("4,000,000 blanks", () => Prompt(blanks, ChatTemplates.ChatFormat.ChatML)) == null, "a prompt out of blanks");
    });

    /// <summary>Weights for a shape the file has no values for: refused before the device gives memory for the shape, whether they are held or streamed, and never filled up with the bytes that follow in the file.</summary>
    [TestMethod]
    public async Task StrangersFiles_WeightsThatAreNotThere() => await RunTest(async accelerator =>
    {
        using var pool = new BufferPool(accelerator); const int Many = 300_000; int[] shape = [Many]; var file = new byte[Many * 4];
        async Task Refused(string what, Func<Task> load) { try { await load(); } catch (InvalidDataException) { return; } throw new Exception($"{what}: loaded"); }
        foreach (var (what, t) in new[] { ("4 bytes held", new OnnxTensorProto { RawData = new byte[4] }), ("4 bytes of a larger file", new OnnxTensorProto { RawDataSource = file, RawDataLength = 4 }), ("one float", new OnnxTensorProto { FloatData = [1f] }) })
        {
            t.Name = "w"; t.DataType = 1; t.Dims = [Many]; await Refused($"{what} for {Many:N0} values", () => { pool.AllocatePermanentChunked(t, shape); return Task.CompletedTask; });
        }
        foreach (int length in new[] { 4, Many }) foreach (var (what, load) in new (string, Func<Stream, Task>)[] { ("F32", s => pool.AllocatePermanentFromStreamAsync(s, 0, length, 1, shape)), ("F16", s => pool.AllocatePermanentFromStreamAsync(s, 0, length, 10, shape)),
            ("F16 kept", s => pool.AllocateHalfWeightFromStreamAsync(s, 0, length, 10, shape)), ("BF16 kept", s => pool.AllocateLowPWeightFromStreamAsync<global::ILGPU.BFloat16>(s, 0, length, 16, shape)) })
            await Refused($"{what}, {length:N0} bytes streamed for {Many:N0} values", () => load(new MemoryStream(file)));
        var same = SfGguf([], Enumerable.Range(0, 100).Select(i => ($"t{i}", new long[] { 16384 }, GGMLType.F32, 0ul)).ToArray(), new byte[65536]);
        await Refused("a GGUF file of 100 tensors with the same bytes", () => { InferenceSession.CreateFromGGUF(accelerator, same).Dispose(); return Task.CompletedTask; });
    });
}
