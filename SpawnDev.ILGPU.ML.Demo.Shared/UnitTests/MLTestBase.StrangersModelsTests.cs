using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using SpawnDev.ILGPU.ML.AceStep;
using SpawnDev.ILGPU.ML.Animation;
using SpawnDev.ILGPU.ML.Assets;
using SpawnDev.ILGPU.ML.Formats;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.PyTorch;
using SpawnDev.ILGPU.ML.SafeTensors;
using SpawnDev.ILGPU.ML.TensorFlow;
using SpawnDev.ILGPU.ML.TFLite;
using SpawnDev.ILGPU.ML.UniRig;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>The reader gives up with an error about the file: no endless loop, no end of the process, no memory for what the file only claims to hold.</summary>
    private static async Task SfRefused(string what, Func<object?> read, long mostBytes = 1 << 20)
    {
        string? how = await SfRead(what, () =>
        {
            try { read(); return null; }
            catch (Exception e) when (e is InvalidDataException or InvalidOperationException or EndOfStreamException or IndexOutOfRangeException) { return e.Message; }
        }, mostBytes);
        Sf(how != null, $"{what}: read");
    }

    /// <summary>A GLB file: the JSON text and the bytes of its values, padded to 4 as the format wants it.</summary>
    private static byte[] SfGlb(string json, byte[] bin)
    {
        var text = Encoding.UTF8.GetBytes(json.Replace('\'', '"').PadRight((json.Length + 3) / 4 * 4)); using var s = new MemoryStream(); using var w = new BinaryWriter(s);
        w.Write(0x46546C67u); w.Write(2u); w.Write(28 + text.Length + bin.Length); w.Write(text.Length); w.Write(0x4E4F534Au); w.Write(text); w.Write(bin.Length); w.Write(0x004E4942u); w.Write(bin); return s.ToArray();
    }

    /// <summary>
    /// 3D models from strangers: a chunk whose length leads backwards, one of 2 GB, more vertices than there are bytes, triangles of vertices that do not exist. And ordinary files of other programs:
    /// values side by side (byteStride), offsets left out because they are 0, small indices, no indices at all.
    /// </summary>
    [TestMethod]
    public async Task StrangersFiles_Glb() => await RunPureTest(async () =>
    {
        float[] at = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]; var apart = new byte[8 + 4 * 16]; for (int v = 0; v < 4; v++) Buffer.BlockCopy(at, v * 12, apart, 8 + v * 16, 12);
        static string Json(string position, string positionView, string? index, string indexView = "{'buffer':0}") =>
            "{'meshes':[{'primitives':[{'attributes':{'POSITION':0}" + (index == null ? "" : ",'indices':1") + "}]}],'accessors':[" + position + (index == null ? "" : "," + index) + "],'bufferViews':[" + positionView + "," + indexView + "]}";
        const string Four = "{'bufferView':0,'byteOffset':8,'componentType':5126,'count':4}", Wide = "{'buffer':0,'byteStride':16,'byteLength':72}";
        void Same(MeshData m, string what, params int[] indices)
        {
            Sf(m.VertexCount == 4 && m.Vertices.AsSpan().SequenceEqual(at), $"{what}: the positions are {string.Join(" ", m.Vertices)}");
            Sf(m.Indices.AsSpan().SequenceEqual(indices) && m.TriangleCount == indices.Length / 3, $"{what}: the triangles are {string.Join(" ", m.Indices)}");
        }
        foreach (var (type, bytes) in new (int, byte[])[] { (5121, [0, 1, 2, 0, 2, 3]), (5123, [0, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]), (5125, [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]) })
            Same(GLTFLoader.LoadGLB(SfGlb(Json(Four, Wide, $"{{'bufferView':1,'componentType':{type},'count':6}}", "{'buffer':0,'byteOffset':72}"), [.. apart, .. bytes])), $"indices of type {type}", 0, 1, 2, 0, 2, 3);
        Same(GLTFLoader.LoadGLB(SfGlb(Json(Four, Wide, null), apart)), "no indices", 0, 1, 2, 3);

        var whole = SfGlb(Json(Four, Wide, null), apart);
        byte[] Chunk(uint length, uint type) { var d = whole.AsSpan().ToArray(); BinaryPrimitives.WriteUInt32LittleEndian(d.AsSpan(12), length); BinaryPrimitives.WriteUInt32LittleEndian(d.AsSpan(16), type); return d; }
        await SfRefused("a chunk that leads back to itself", () => GLTFLoader.LoadGLB(Chunk(0xFFFFFFF8, 1)));
        foreach (uint type in new uint[] { 0x4E4F534A, 0x004E4942 }) await SfRefused($"a chunk of 2 GB, {type:X}", () => GLTFLoader.LoadGLB(Chunk(0x7FFFFFC0, type)));
        foreach (string count in new[] { "5", "100000000", "715827883", "2147483647", "-1" }) await SfRefused($"{count} vertices", () => GLTFLoader.LoadGLB(SfGlb(Json(Four.Replace("'count':4", $"'count':{count}"), Wide, null), apart)));
        foreach (string offset in new[] { "13", "2147483647", "-8" }) await SfRefused($"positions from {offset} on", () => GLTFLoader.LoadGLB(SfGlb(Json(Four.Replace("'byteOffset':8", $"'byteOffset':{offset}"), Wide, null), apart)));
        await SfRefused("a triangle of vertex 4", () => GLTFLoader.LoadGLB(SfGlb(Json(Four, Wide, "{'bufferView':1,'componentType':5121,'count':3}", "{'buffer':0,'byteOffset':72}"), [.. apart, 0, 1, 4, 0])));
        await SfRefused("indices past the end", () => GLTFLoader.LoadGLB(SfGlb(Json(Four, Wide, "{'bufferView':1,'componentType':5125,'count':300000000}", "{'buffer':0,'byteOffset':72}"), [.. apart, 0, 1, 2, 0])));
        foreach (string json in new[] { "{", "{}", "{'meshes':[]}", "{'meshes':3}", Json("{'bufferView':7,'componentType':5126,'count':1}", Wide, null) }) await SfRefused($"the text {json}", () => GLTFLoader.LoadGLB(SfGlb(json, apart)));
    });

    /// <summary>GGUF files from strangers: arrays inside arrays (each level cost a call, and a full stack ends the process), counts of more than the file holds. And general.alignment, which was never applied.</summary>
    [TestMethod]
    public async Task StrangersFiles_Gguf() => await RunPureTest(async () =>
    {
        static byte[] File(ulong tensors, ulong values, Action<BinaryWriter> rest) { using var s = new MemoryStream(); using var w = new BinaryWriter(s); w.Write(0x46554747u); w.Write(3u); w.Write(tensors); w.Write(values); rest(w); return s.ToArray(); }
        static void Text(BinaryWriter w, string t) { w.Write((ulong)t.Length); w.Write(Encoding.ASCII.GetBytes(t)); }
        static byte[] Nested(int depth) => File(0, 1, w => { Text(w, "a"); w.Write((uint)GGUFValueType.Array); for (int i = 1; i < depth; i++) { w.Write((uint)GGUFValueType.Array); w.Write(1ul); } w.Write((uint)GGUFValueType.UInt8); w.Write(1ul); w.Write((byte)7); });
        async Task Refused(string what, byte[] file, long most = 1 << 20)
        {
            await SfRefused(what, () => GGUFParser.Parse(file), most);
            await SfRefused(what + ", as a stream", () => GGUFParser.ParseHeader(new MemoryStream(file)), most + (17 << 20));       // the stream's first read is 4 MB, doubled once when the header does not end in it
        }

        object? value = GGUFParser.Parse(Nested(3)).Metadata["a"]; for (int i = 0; i < 3; i++) value = ((object[])value!)[0];
        Sf(value is (byte)7, $"3 arrays inside each other hold {value}");
        await Refused("200,000 arrays inside each other", Nested(200_000));
        await Refused("a list of 2^31 texts", File(0, 1, w => { Text(w, "a"); w.Write((uint)GGUFValueType.Array); w.Write((uint)GGUFValueType.String); w.Write(1ul << 31); }));
        await Refused("a list of 2^28 numbers", File(0, 1, w => { Text(w, "a"); w.Write((uint)GGUFValueType.Array); w.Write((uint)GGUFValueType.UInt8); w.Write(1ul << 28); }));
        await Refused("2^28 tensors", File(1ul << 28, 0, _ => { }));
        await Refused("a tensor of 2^28 dimensions", File(1, 0, w => { Text(w, "t"); w.Write(1u << 28); w.Write(0ul); w.Write(0ul); }));

        // the data starts at the next multiple of what the file says; a header is chosen whose next multiples of 32 and 64 differ
        static byte[] Aligned(uint to, int pad) => File(0, 2, w => { Text(w, "general.alignment"); w.Write((uint)GGUFValueType.UInt32); w.Write(to); Text(w, "pad"); w.Write((uint)GGUFValueType.String); Text(w, new string('x', pad)); });
        int more = 0; while ((Aligned(64, more).Length + 31) / 32 % 2 == 0) more++;
        var file = Aligned(64, more); int want = (file.Length + 63) / 64 * 64;
        foreach (var (how, model) in new[] { ("whole", GGUFParser.Parse(file)), ("as a stream", GGUFParser.ParseHeader(new MemoryStream(file))) })
            Sf(model.Alignment == 64 && model.DataStartOffset == want, $"general.alignment 64, {how}: the data starts at {model.DataStartOffset} with {model.Alignment}, it does at {want}");
        foreach (uint to in new uint[] { 0, 12 }) await Refused($"general.alignment {to}", Aligned(to, more));
    });

    /// <summary>ONNX, PyTorch and TensorFlow Lite files from strangers: lengths that lead backwards, graphs inside graphs, an archive that unpacks to far more than itself, tables that all point at the same bytes.</summary>
    [TestMethod]
    public async Task StrangersFiles_Models() => await RunPureTest(async () =>
    {
        static byte[] Varint(ulong v) { var o = new List<byte>(); while (v >= 0x80) { o.Add((byte)(v | 0x80)); v >>= 7; } o.Add((byte)v); return o.ToArray(); }
        static byte[] Field(int field, byte[] data) => [.. Varint((ulong)(field << 3 | 2)), .. Varint((ulong)data.Length), .. data];

        // graph { node { attribute { g: graph { ... } } } }: written from the inside, so the lengths are known
        static byte[] Graphs(int depth)
        {
            var parts = new List<byte[]> { Field(2, "in"u8.ToArray()) }; int length = parts[0].Length;       // the innermost graph has a name
            for (int i = 0; i < depth * 3; i++)
            {
                if (i % 3 == 2) { var op = Field(4, "If"u8.ToArray()); parts.Add(op); length += op.Length; }      // a node says what it does
                byte[] head = [.. Varint((ulong)((i % 3 == 0 ? 6 : i % 3 == 1 ? 5 : 1) << 3 | 2)), .. Varint((ulong)length)]; parts.Add(head); length += head.Length;
            }
            parts.Add([.. Varint(7 << 3 | 2), .. Varint((ulong)length)]); parts.Reverse(); return parts.SelectMany(p => p).ToArray();
        }
        var graph = OnnxParser.Parse(Graphs(20)).Graph; for (int i = 0; i < 20; i++) graph = graph!.Nodes[0].Attributes[0].G;
        Sf(graph?.Name == "in", $"20 graphs inside each other end in '{graph?.Name}'");
        await SfRefused("60,000 graphs inside each other", () => OnnxParser.Parse(Graphs(60_000)), 64 << 20);
        await SfRefused("60,000 graphs inside each other, as a stream", () => { var t = OnnxParser.ParseFromStreamAsync(new MemoryStream(Graphs(60_000))); Sf(t.IsCompleted, "still reading"); return t.GetAwaiter().GetResult(); }, 96 << 20);

        // (int)length = minus the field's own size: the reader stood at the same field for ever
        byte[] Back(int field) { byte[] tag = Varint((ulong)(field << 3 | 2)); return [.. tag, .. Varint(unchecked((uint)-(tag.Length + 5)))]; }
        await SfRefused("an unknown field that leads back to itself", () => OnnxParser.Parse(Back(99)));
        await SfRefused("weights that lead back to themselves", () => OnnxParser.Parse(Field(7, Field(5, Back(9))), zeroCopyThreshold: 0));
        await SfRefused("a field of 2 GB in a stream", () => { var t = OnnxParser.ParseFromStreamAsync(new MemoryStream([.. Varint(8 << 3 | 2), .. Varint(2_000_000_000), 1, 2, 3])); Sf(t.IsCompleted, "still reading"); return t.GetAwaiter().GetResult(); }, 4 << 20);
        var large = new byte[3 << 20]; for (int i = 0; i < large.Length; i++) large[i] = (byte)(i * 7 >> 3);
        var got = await new StreamProtoReader(new MemoryStream(large), default).ReadBytesAsync(large.Length - 5); Sf(got.AsSpan().SequenceEqual(large.AsSpan(0, large.Length - 5)), "a long field came out of the stream changed");

        await SfRefused("a pickle number of -5 bytes", () => PickleReader.ReadTensors([0x80, 2, 0x8B, 0xFB, 0xFF, 0xFF, 0xFF, 0x2E]));
        static byte[] Zip(int megabytes) { using var s = new MemoryStream(); using (var z = new ZipArchive(s, ZipArchiveMode.Create, leaveOpen: true)) { using var e = z.CreateEntry("archive/data/0").Open(); var zeros = new byte[1 << 20]; for (int i = 0; i < megabytes; i++) e.Write(zeros); } return s.ToArray(); }
        Sf(PyTorchLoader.Parse(Zip(3)).DataFiles["0"].Length == 3 << 20, "3 MB of zeros in a checkpoint");
        var packed = Zip(80); await SfRefused($"a checkpoint of {packed.Length:N0} bytes with 80 MB in it", () => PyTorchLoader.Parse(packed), 400L << 20);

        var flat = new byte[8 + (1 << 20)]; BinaryPrimitives.WriteInt32LittleEndian(flat.AsSpan(4), 1 << 20); var tables = new FlatBufferReader(flat);
        Sf(tables.VectorLength(4) == 1 << 20 && tables.VectorLength(0) == 0, "an ordinary vector");
        await SfRefused("1,000 tables with the same vector", () => { for (int i = 0; i < 1000; i++) tables.VectorLength(4); return null; });
        BinaryPrimitives.WriteInt32LittleEndian(flat.AsSpan(4), 1 << 20 | 1); await SfRefused("a vector past the end", () => new FlatBufferReader(flat).VectorBytes(4));
        BinaryPrimitives.WriteInt32LittleEndian(flat.AsSpan(4), -1); await SfRefused("a vector of -1 bytes", () => new FlatBufferReader(flat).VectorLength(4));
        byte[] name = Encoding.UTF8.GetBytes(new string('n', 1 << 20)); name.CopyTo(flat, 8); BinaryPrimitives.WriteInt32LittleEndian(flat.AsSpan(4), 1 << 20); tables = new FlatBufferReader(flat);
        await SfRefused("1,000 tables with the same name", () => { for (int i = 0; i < 1000; i++) tables.ReadString(4); return null; }, 100 << 20);
    });

    /// <summary>
    /// SafeTensors: a shape without the values for it, values outside the file. And the values of every small float kind, from one file and from two joined ones: joined files read at the wrong place
    /// (F32) or not at all (F16, BF16), the F8 kinds were taken for F16, and the smallest F16 numbers became 0.
    /// </summary>
    [TestMethod]
    public async Task StrangersFiles_SafeTensors() => await RunPureTest(async () =>
    {
        static byte[] File(string header, byte[] data) { var h = Encoding.UTF8.GetBytes(header.Replace('\'', '"')); return [.. BitConverter.GetBytes((long)h.Length), .. h, .. data]; }
        static string Entry(string name, string dtype, string shape, long from, long to) => $"'{name}':{{'dtype':'{dtype}','shape':[{shape}],'data_offsets':[{from},{to}]}}";
        async Task Refused(string what, string dtype, string shape, long from, long to)
        {
            var file = File("{" + Entry("w", dtype, shape, from, to) + "}", new byte[64]); int header = (int)BitConverter.ToInt64(file);
            await SfRefused(what, () => SafeTensorsParser.Parse(file)); await SfRefused(what + ", header only", () => SafeTensorsFileReader.ParseHeader("test", file[8..(8 + header)], 8 + header, 64));
        }
        await Refused("a gigabyte of shape and 64 bytes", "F32", "268435456", 0, 64); await Refused("a shape whose product wraps around to 16", "F32", "65536,65536,65536,65552", 0, 64); await Refused("two negative sides", "F32", "-4,-4", 0, 64);
        await Refused("values past the end", "F32", "17", 0, 68); await Refused("an end before the start", "U8", "4", 8, 4); await Refused("a start before the data", "U8", "4", -4, 0);
        Sf(SafeTensorsParser.Parse(File("{" + Entry("one", "F32", "", 0, 4) + "," + Entry("none", "F32", "0,5", 4, 4) + "," + Entry("new", "F4", "3", 4, 6) + "}", new byte[6])).Tensors.Length == 3, "a scalar, an empty tensor and a dtype of the future");

        var values = new Dictionary<string, (string DType, byte[] Data, float[] Want)>
        {
            ["f32"] = ("F32", [.. BitConverter.GetBytes(1.5f), .. BitConverter.GetBytes(-2e-40f)], [1.5f, -2e-40f]),
            ["f16"] = ("F16", [0x00, 0x3E, 0x01, 0x00, 0xFF, 0x83, 0x00, 0xFC], [1.5f, MathF.ScaleB(1, -24), -MathF.ScaleB(1023, -24), float.NegativeInfinity]),
            ["bf16"] = ("BF16", [0xC0, 0x3F, 0x80, 0xC0], [1.5f, -4f]),
            ["e4m3"] = ("F8_E4M3", [0x38, 0x3C, 0x01, 0x7E, 0xFE, 0x08, 0x7F], [1f, 1.5f, 1f / 512, 448f, -448f, 1f / 64, float.NaN]),
            ["e5m2"] = ("F8_E5M2", [0x3C, 0x3E, 0x01, 0x7B, 0xFC], [1f, 1.5f, MathF.ScaleB(1, -16), 57344f, float.NegativeInfinity]),
        };
        byte[] Pack(IEnumerable<string> names)
        {
            var entries = new List<string>(); var data = new List<byte>();
            foreach (var n in names) { var v = values[n]; entries.Add(Entry(n, v.DType, $"{v.Want.Length}", data.Count, data.Count + v.Data.Length)); data.AddRange(v.Data); }
            return File("{" + string.Join(",", entries) + "}", data.ToArray());
        }
        void Check(SafeTensorsFile file, string how)
        {
            foreach (var (name, v) in values)
            {
                var got = file.GetTensorFloat32(file.Tensors.Single(t => t.Name == name))!;
                Sf(got.Length == v.Want.Length && got.Zip(v.Want).All(p => BitConverter.SingleToInt32Bits(p.First) == BitConverter.SingleToInt32Bits(p.Second) || float.IsNaN(p.First) && float.IsNaN(p.Second)), $"{how}, {name}: {string.Join(" ", got)}, it is {string.Join(" ", v.Want)}");
            }
        }
        Check(SafeTensorsParser.Parse(Pack(values.Keys)), "one file");
        Check(SafeTensorsParser.ParseShards([Pack(["f16", "e4m3"]), Pack(["bf16", "f32", "e5m2"])]), "two files");
    });

    private static byte[] SfZip(params (string Name, byte[] Data)[] files)
    {
        using var s = new MemoryStream(); using (var z = new ZipArchive(s, ZipArchiveMode.Create, leaveOpen: true)) foreach (var (name, data) in files) { using var e = z.CreateEntry(name).Open(); e.Write(data); }
        return s.ToArray();
    }

    /// <summary>Recordings and motion clips from strangers: a WAV chunk that leads back to itself (the reader never returned), lengths no file has, arrays larger than their file. And WAV files whose length was never filled in, or with a chunk of odd length.</summary>
    [TestMethod]
    public async Task StrangersFiles_SoundAndMotion() => await RunPureTest(async () =>
    {
        static byte[] Chunk(string id, byte[] data, uint? size = null) => [.. Encoding.ASCII.GetBytes(id), .. BitConverter.GetBytes(size ?? (uint)data.Length), .. data];
        static byte[] Wav(params byte[][] chunks) => [.. "RIFF"u8, 0, 0, 0, 0, .. "WAVE"u8, .. chunks.SelectMany(c => c)];
        static byte[] Kind(byte channels) => Chunk("fmt ", [1, 0, channels, 0, 0x80, 0x3E, 0, 0, 0, 0x7D, 0, 0, 2, 0, 16, 0]);
        byte[] sound = [0, 0, 0, 0x40, 0, 0x80, 0, 0xC0]; float[] heard = [0, .5f, -1, -.5f];
        async Task Heard(string what, byte[] wav, float[]? want)
        {
            var got = await SfRead(what, () => WavDecoder.DecodeWavFile(wav));
            Sf(want == null ? got == null : got != null && got.AsSpan().SequenceEqual(want), $"{what}: {(got == null ? "nothing" : string.Join(" ", got))}");
        }
        await Heard("an ordinary recording", Wav(Kind(1), Chunk("data", sound)), heard);
        await Heard("two channels", Wav(Kind(2), Chunk("data", sound)), [.25f, -.75f]);
        await Heard("a chunk that leads back to itself", Wav(Kind(1), Chunk("JUNK", [], 0xFFFFFFF8), Chunk("data", sound)), null);
        await Heard("a chunk of odd length", Wav(Kind(1), Chunk("LIST", [1, 2, 3]), [0], Chunk("data", sound)), heard);
        foreach (uint size in new uint[] { 0xFFFFFFFF, 0x7FFFFFFF, 9 }) await Heard($"samples of {size} bytes", Wav(Kind(1), Chunk("data", sound, size)), heard);
        await Heard("a description that is cut off", Wav(Chunk("JUNK", new byte[20]), Chunk("fmt ", [1, 0], 16)), null);

        static byte[] Npy(string type, string shape, byte[] data, uint? header = null, byte version = 1)
        {
            var text = Encoding.ASCII.GetBytes($"{{'descr': '{type}', 'fortran_order': False, 'shape': ({shape}), }}\n"); uint length = header ?? (uint)text.Length;
            return [0x93, .. "NUMPY"u8, version, 0, .. version == 1 ? BitConverter.GetBytes((ushort)length) : BitConverter.GetBytes(length), .. text, .. data];
        }
        byte[] two = [.. BitConverter.GetBytes(1.5f), .. BitConverter.GetBytes(-2f)];
        foreach (byte version in new byte[] { 1, 2 }) { var (data, shape) = MotionClip.ReadNpy(Npy("<f4", "2,", two, null, version)); Sf(data is [1.5f, -2f] && shape is [2], $"an array of version {version}: {string.Join(" ", data)}"); }
        foreach (string shape in new[] { "3,", "500000000,", "65536, 65536, 65536, 65536", "2147483647, 2147483647", "-1,", "99999999999,", "x" }) await SfRefused($"an array of ({shape}) in 8 bytes", () => MotionClip.ReadNpy(Npy("<f4", shape, two)));
        await SfRefused("one number and no bytes", () => MotionClip.ReadNpy(Npy("<f8", "", []))); await SfRefused("numbers of an unknown kind", () => MotionClip.ReadNpy(Npy("|O", "2,", two)));
        foreach (uint length in new uint[] { 5000, 60000 }) await SfRefused($"a header of {length} bytes, past the end", () => MotionClip.ReadNpy(Npy("<f4", "2,", two, length))); foreach (uint length in new uint[] { 0xFFFFFFF0, 0x7FFFFFFF }) await SfRefused($"a header of {length} bytes", () => MotionClip.ReadNpy(Npy("<f4", "2,", two, length, 2)));

        const int J = SomaSkeleton.Count; var quats = new byte[J * 8]; for (int j = 0; j < J; j++) quats[j * 8 + 1] = 0x3C;       // (1, 0, 0, 0) in half precision
        var clip = MotionClip.FromNpz(SfZip(("quats.npy", Npy("<f2", $"1, {J}, 4", quats)), ("joints0.npy", Npy("<f4", $"{J}, 3", new byte[J * 12])), ("hips.npy", Npy("<f4", "1, 3", new byte[12])), ("fps.npy", Npy("<f4", "", BitConverter.GetBytes(30f)))));
        Sf(clip.Frames == 1 && clip.Fps == 30, $"a clip of {clip.Frames} frames at {clip.Fps}");
        var latent = AceStepSilenceLatent.ReadPt(new MemoryStream(SfZip(("archive/data/0", new byte[64 * 4 * 2])))); Sf(latent.Frames == 2 && latent.Values.Length == 128, $"a latent of {latent.Frames} frames");
        if (!OperatingSystem.IsBrowser())       // (StrangersFiles_Models does this once in the browser)
        {
            var zeros = new byte[80 << 20]; var packed = SfZip(("archive/data/0", zeros), ("quats.npy", zeros));
            await SfRefused($"a latent of {packed.Length:N0} bytes with 80 MB in it", () => AceStepSilenceLatent.ReadPt(new MemoryStream(packed)), 400L << 20); await SfRefused("such a clip", () => MotionClip.FromNpz(packed), 400L << 20);
        }
    });

    /// <summary>Meshes, rigs and scenes from strangers: faces of vertices that do not exist, a file of a few bytes that claims 2 GB, bones that hang on each other in a ring. And OBJ faces of more than four corners or counted from the end.</summary>
    [TestMethod]
    public async Task StrangersFiles_Scenes() => await RunPureTest(async () =>
    {
        const string Five = "v 0 0 0\nv 1 0 0\nv 1 1 0\r\nv 0 1 0\nv -1 .5 0\n";
        static MeshData Obj(string text) => OBJExporter.Load(Encoding.UTF8.GetBytes(text));
        void Faces(string what, string text, params int[] want) { var m = Obj(text); Sf(m.VertexCount == 5 && m.TriangleCount == want.Length / 3 && m.Indices.AsSpan().SequenceEqual(want), $"{what}: {string.Join(" ", m.Indices)}"); }
        Faces("a face of five corners", Five + "f 1 2 3 4 5", 0, 1, 2, 0, 2, 3, 0, 3, 4); Faces("a face of four, with normals", Five + "f 1/1/1 2//2 3/3 4", 0, 1, 2, 0, 2, 3);
        Faces("faces counted from the end", Five + "f -5 -4 -3\nf -3 -2 -1", 0, 1, 2, 2, 3, 4); Faces("a face before its vertices", "f 1 2 5\n" + Five, 0, 1, 4);
        foreach (string face in new[] { "1 2 6", "0 1 2", "-6 1 2", "1 2 2147483647", "1 2 99999999999", "1 2 x" }) await SfRefused($"a face of {face}", () => Obj(Five + "f " + face));

        const string Rig = "{'nodes':[{'translation':[1,0,0],'children':[1]},{'translation':[0,2,0],'children':[2]},{'translation':[0,0,3]}],'skins':[{'joints':[0,1,2]}]}";
        var bones = RiggedGlb.ReadSkeleton(SfGlb(Rig, [])); Sf(bones.Parents.AsSpan().SequenceEqual([-1, 0, 1]) && bones.Joints.AsSpan().SequenceEqual([1, 0, 0, 1, 2, 0, 1, 2, 3]), $"three bones: {string.Join(" ", bones.Parents)}, {string.Join(" ", bones.Joints)}");
        await SfRefused("bones in a ring", () => RiggedGlb.ReadSkeleton(SfGlb(Rig.Replace("'translation':[0,0,3]", "'children':[0]"), []))); await SfRefused("a bone that hangs on itself", () => RiggedGlb.ReadSkeleton(SfGlb("{'nodes':[{'children':[0]}],'skins':[{'joints':[0]}]}", [])));
        await SfRefused("a bone before the one it hangs on", () => RiggedGlb.ReadSkeleton(SfGlb(Rig.Replace("[0,1,2]", "[2,1,0]"), [])));

        const string Mesh = "{'meshes':[{'primitives':[{'attributes':{'POSITION':0},'indices':1}]}],'accessors':[{'bufferView':0,'componentType':5126,'count':3},{'bufferView':1,'componentType':5123,'count':3}],'bufferViews':[{'buffer':0},{'buffer':0,'byteOffset':36}]}";
        float[] at = [0, 0, 0, 1, 0, 0, 0, 1, 0]; var bin = new byte[44]; Buffer.BlockCopy(at, 0, bin, 0, 36); bin[38] = 1; bin[40] = 2; var glb = SfGlb(Mesh, bin);
        var mesh = RiggedGlb.ReadMesh(glb); Sf(mesh.Positions.AsSpan().SequenceEqual(at) && mesh.Indices is [0, 1, 2], $"a triangle: {string.Join(" ", mesh.Positions)}, {string.Join(" ", mesh.Indices)}");
        await SfRefused("a rig of 500,000,000 vertices", () => RiggedGlb.ReadMesh(SfGlb(Mesh.Replace("'componentType':5126,'count':3", "'componentType':5126,'count':500000000"), bin)));
        var (json, values) = GltfSceneComposer.ReadGlb(glb); Sf(json["accessors"]!.AsArray().Count == 2 && values.AsSpan().SequenceEqual(bin), $"a scene of {values.Length} bytes");
        Sf(GltfSceneComposer.ReadGlb(SfGlb("{}", [])[..^8]).Bin.Length == 0, "a scene without values");
        int binAt = glb.Length - bin.Length - 8;
        foreach (var (what, place) in new[] { ("the text", 12), ("the values", binAt) }) foreach (uint length in new uint[] { 0x7FFFFFC0, 0xFFFFFFF0 })
        {
            var d = glb.AsSpan().ToArray(); BinaryPrimitives.WriteUInt32LittleEndian(d.AsSpan(place), length);
            await SfRefused($"{what} of a scene, {length} bytes", () => GltfSceneComposer.ReadGlb(d));
        }
        foreach (string text in new[] { "{", "[]", "null" }) await SfRefused($"a scene of the text {text}", () => GltfSceneComposer.ReadGlb(SfGlb(text, [])));
    });

    /// <summary>Weights from strangers: a shape without values, sides whose product wraps around to a small number, one value for a constant of 2 GB, values at a place no file has, a header of which nothing but the length arrives.</summary>
    [TestMethod]
    public async Task StrangersFiles_Weights() => await RunPureTest(async () =>
    {
        static byte[] Varint(ulong v) { var o = new List<byte>(); while (v >= 0x80) { o.Add((byte)(v | 0x80)); v >>= 7; } o.Add((byte)v); return o.ToArray(); }
        static byte[] Field(int field, params byte[][] data) { byte[] all = [.. data.SelectMany(d => d)]; return [.. Varint((ulong)(field << 3 | 2)), .. Varint((ulong)all.Length), .. all]; }
        static byte[] Number(int field, long value) => [.. Varint((ulong)(field << 3)), .. Varint((ulong)value)];

        // graph { node { name, op: Const, attr { value { tensor { dtype, shape { dim { size } }, float_val } } } } }
        static byte[] Constant(string name, float value, params long[] shape) => Field(1, Field(1, Encoding.ASCII.GetBytes(name)), Field(2, "Const"u8.ToArray()),
            Field(5, Field(1, "value"u8.ToArray()), Field(2, Field(8, Number(1, 1), Field(2, shape.Select(d => Field(2, Number(1, d))).ToArray()), Field(5, BitConverter.GetBytes(value))))));
        static Dictionary<string, float[]> Constants(params byte[][] nodes) => TFGraphDefGraphBuilder.BuildGraph(TFGraphDefParser.Parse([.. nodes.SelectMany(n => n)])).Constants;
        var six = Constants(Constant("c", 1.5f, 2, 3))["c"]; Sf(six.Length == 6 && six.All(v => v == 1.5f), $"a constant of (2, 3): {string.Join(" ", six)}");
        await SfRefused("one value for 2^27", () => Constants(Constant("c", 1, 1 << 27))); await SfRefused("a constant whose shape wraps around to 0", () => Constants(Constant("c", 1, 65536, 65536, 65536, 65536)));
        if (!OperatingSystem.IsBrowser()) await SfRefused("three constants of 2^25", () => Constants(Constant("a", 1, 1 << 25), Constant("b", 1, 1 << 25), Constant("c", 1, 1 << 25)), 300L << 20);

        // model { graph { initializer { dims, data_type, name, ... } } }
        static byte[] Onnx(long[] dims, params byte[][] rest) => Field(7, Field(5, Field(1, dims.Select(d => Varint((ulong)d)).ToArray()), Number(2, 1), Field(8, "w"u8.ToArray()), [.. rest.SelectMany(r => r)]));
        Sf(OnnxLoader.LoadModel(Onnx([3])).Weights["w"] is [0, 0, 0], "a small constant whose value was left out");
        Sf(OnnxLoader.LoadModel(Onnx([100], Enumerable.Range(0, 100).Select(_ => Field(6, "a"u8.ToArray())).ToArray())).Weights["w"].Length == 100, "100 texts");
        await SfRefused("a million values that are not there", () => OnnxLoader.LoadModel(Onnx([1_000_000])));
        foreach (long[] dims in new long[][] { [-1], [1L << 32, 1L << 32], [long.MaxValue, 3] }) await SfRefused($"the number of values of ({string.Join(", ", dims)})", () => new OnnxTensorProto { Dims = dims }.ElementCount);
        foreach (long[] dims in new long[][] { [65536, 65536], [65537, 65537], [1L << 32, 0] }) await SfRefused($"weights of ({string.Join(", ", dims)})", () => OnnxLoader.LoadModelStreamingRaw(Onnx(dims, Field(9, new byte[16]))));

        var apart = new byte[64]; for (int i = 0; i < 64; i++) apart[i] = (byte)i;
        OnnxTensorProto Apart(long offset, long length) { var t = new OnnxTensorProto { DataType = 1, Dims = [2], DataLocation = 1, ExternalData = new() { ["offset"] = $"{offset}", ["length"] = $"{length}" } }; t.ResolveExternalData(apart); return t; }
        var there = Apart(56, 8); Sf(there.DataLocation == 0 && there.RawData.AsSpan().SequenceEqual(apart.AsSpan(56)), "the last 8 bytes of a file with the weights");
        foreach (var (offset, length) in new[] { (57L, 8L), (long.MaxValue, 8L), (-1L, 8L), (long.MinValue, long.MaxValue), (8L, -8L) }) { var t = Apart(offset, length); Sf(t.DataLocation == 1 && t.RawData == null, $"weights at {offset}, {length} bytes"); }

        static InspectionResult InspectStream(Stream s) { var t = ModelInspectorHelper.InspectAsync(s); Sf(t.IsCompleted, "still reading"); return t.GetAwaiter().GetResult(); }
        static InspectionResult Inspect(byte[] start) => InspectStream(new MemoryStream(start));
        await SfRefused("a header of 90 MB of which 8 bytes are there", () => Inspect([.. BitConverter.GetBytes(90_000_000L), .. "{\"a\":{}}"u8]), 4 << 20);
        await SfRefused("a header of 900 MB", () => Inspect([.. BitConverter.GetBytes(900_000_000L), .. "{\"a\":{}}"u8]), 4 << 20);
        byte[] header = Encoding.ASCII.GetBytes("{" + string.Join(",", Enumerable.Range(0, 3000).Select(i => $"\"t{i:D4}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{i * 4},{i * 4 + 4}]}}")) + "}");
        byte[] top = [.. BitConverter.GetBytes((long)header.Length), .. header]; var whole = Inspect([.. top, .. new byte[12000]]);
        Sf(whole.InitializerCount == 3000 && whole.TotalWeightBytes == 12000, $"a header of {header.Length:N0} bytes, read in parts: {whole.InitializerCount} tensors, {whole.TotalWeightBytes} bytes");
        await SfRefused("a file whose values were cut off", () => Inspect([.. top, .. new byte[11999]]), 16 << 20);
        using var packed = new MemoryStream(); using (var z = new ZLibStream(packed, CompressionLevel.Fastest, leaveOpen: true)) z.Write(top); packed.Position = 0;
        Sf(InspectStream(new ZLibStream(packed, CompressionMode.Decompress)).InitializerCount == 3000, "the header alone, from a stream whose length nobody knows");
    });
}
