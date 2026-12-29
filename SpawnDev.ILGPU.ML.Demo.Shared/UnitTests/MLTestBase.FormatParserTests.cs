using System.IO.Compression;
using System.Text;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.SafeTensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Unit tests for ALL model format parsers — synthetic in-memory data, no external files.
/// Each test constructs minimal valid binary data and verifies the parser extracts correct metadata.
/// </summary>
public abstract partial class MLTestBase
{
    // ═══════════════════════════════════════════════════════════
    //  GGUF Parser
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task GGUFParser_MinimalValid_ParsesMetadata() => await RunTest(async accelerator =>
    {
        // Build minimal GGUF: version 2, 0 metadata, 1 tensor (4 floats)
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        bw.Write((byte)'G'); bw.Write((byte)'G'); bw.Write((byte)'U'); bw.Write((byte)'F'); // magic
        bw.Write((uint)2); // version
        bw.Write((ulong)1); // tensor count
        bw.Write((ulong)0); // metadata count
        // Tensor info: name "w", 1D, 4 elements, F32, offset 0
        bw.Write((ulong)1); bw.Write((byte)'w'); // name
        bw.Write((uint)1); // nDims
        bw.Write((ulong)4); // dim[0]
        bw.Write((uint)0); // GGMLType.F32
        bw.Write((ulong)0); // data offset
        // Pad to 32-byte alignment
        while (ms.Position % 32 != 0) bw.Write((byte)0);
        // Tensor data: 4 floats
        for (int i = 0; i < 4; i++) bw.Write(1.0f * (i + 1));
        bw.Flush();

        var data = ms.ToArray();
        var model = GGUFParser.Parse(data);
        if (model.Version != 2) throw new Exception($"Version: expected 2, got {model.Version}");
        if (model.Tensors.Length != 1) throw new Exception($"Tensors: expected 1, got {model.Tensors.Length}");
        if (model.Tensors[0].Name != "w") throw new Exception($"Name: expected 'w', got '{model.Tensors[0].Name}'");
        if (model.Tensors[0].Dimensions[0] != 4) throw new Exception($"Dim: expected 4, got {model.Tensors[0].Dimensions[0]}");
        Console.WriteLine("[GGUF] Minimal parse — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task GGUFParser_WithMetadata_ReadsStringsAndInts() => await RunTest(async accelerator =>
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        bw.Write((byte)'G'); bw.Write((byte)'G'); bw.Write((byte)'U'); bw.Write((byte)'F');
        bw.Write((uint)3); // version 3
        bw.Write((ulong)0); // 0 tensors
        bw.Write((ulong)2); // 2 metadata KV pairs
        // KV 1: "general.architecture" = "llama" (string)
        WriteGGUFString(bw, "general.architecture");
        bw.Write((uint)8); // GGUFValueType.String
        WriteGGUFString(bw, "llama");
        // KV 2: "llama.context_length" = 4096 (uint32)
        WriteGGUFString(bw, "llama.context_length");
        bw.Write((uint)4); // GGUFValueType.UInt32
        bw.Write((uint)4096);
        bw.Flush();

        var data = ms.ToArray();
        var model = GGUFParser.Parse(data);
        if (model.Architecture != "llama") throw new Exception($"Architecture: expected 'llama', got '{model.Architecture}'");
        long ctxLen = model.GetMetadataInt("llama.context_length");
        if (ctxLen != 4096) throw new Exception($"Context length: expected 4096, got {ctxLen}");
        Console.WriteLine("[GGUF] Metadata parse — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task GGUFParser_WithTokenizer_ReadsVocab() => await RunTest(async accelerator =>
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        bw.Write((byte)'G'); bw.Write((byte)'G'); bw.Write((byte)'U'); bw.Write((byte)'F');
        bw.Write((uint)3);
        bw.Write((ulong)0); // 0 tensors
        bw.Write((ulong)2); // 2 metadata: architecture + tokens
        // KV 1: architecture
        WriteGGUFString(bw, "general.architecture");
        bw.Write((uint)8); WriteGGUFString(bw, "llama");
        // KV 2: tokenizer.ggml.tokens = ["<unk>", "<s>", "</s>", "hello"]
        WriteGGUFString(bw, "tokenizer.ggml.tokens");
        bw.Write((uint)9); // GGUFValueType.Array
        bw.Write((uint)8); // element type = String
        bw.Write((ulong)4); // count
        WriteGGUFString(bw, "<unk>");
        WriteGGUFString(bw, "<s>");
        WriteGGUFString(bw, "</s>");
        WriteGGUFString(bw, "hello");
        bw.Flush();

        var data = ms.ToArray();
        var model = GGUFParser.Parse(data);
        var tokens = model.GetMetadataStringArray("tokenizer.ggml.tokens");
        if (tokens == null) throw new Exception("Tokens array is null");
        if (tokens.Length != 4) throw new Exception($"Tokens: expected 4, got {tokens.Length}");
        if (tokens[3] != "hello") throw new Exception($"Token[3]: expected 'hello', got '{tokens[3]}'");
        Console.WriteLine("[GGUF] Tokenizer vocab parse — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task GGUFParser_Detection_WorksCorrectly() => await RunTest(async accelerator =>
    {
        if (!GGUFParser.IsGGUF(new byte[] { 0x47, 0x47, 0x55, 0x46, 0x02, 0x00, 0x00, 0x00 }))
            throw new Exception("Failed to detect valid GGUF");
        if (GGUFParser.IsGGUF(new byte[] { 0x00, 0x00, 0x00, 0x00 }))
            throw new Exception("False positive on non-GGUF");
        if (GGUFParser.IsGGUF(new byte[] { 0x47, 0x47 })) // too short
            throw new Exception("False positive on truncated data");
        Console.WriteLine("[GGUF] Detection — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task ModelInspector_GGUF_SurfacesMetadataKVsAndTensorTemplates() => await RunTest(async accelerator =>
    {
        // Regression guard for the inspector enhancement: BuildGGUFResult must surface (a) the FULL
        // metadata KV map (incl. arrays, with the real element type) and (b) tensor-name templates with
        // blk.N collapsed — so the small-but-decisive tensors the LargestWeights top-20 cap hides
        // (norms/scales) and the frontier-arch metadata (per-layer head_count_kv, sliding-window pattern)
        // are visible. Without these, gemma4's QK-norm / interleave / soft-cap would be invisible.
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        bw.Write((byte)'G'); bw.Write((byte)'G'); bw.Write((byte)'U'); bw.Write((byte)'F');
        bw.Write((uint)3);    // version
        bw.Write((ulong)3);   // tensor count
        bw.Write((ulong)3);   // metadata KV count

        WriteGGUFString(bw, "general.architecture");
        bw.Write((uint)8); WriteGGUFString(bw, "testarch");

        // i32 array (mirrors gemma4's per-layer head_count_kv = [8,8,1])
        WriteGGUFString(bw, "testarch.attention.head_count_kv");
        bw.Write((uint)9); bw.Write((uint)5); bw.Write((ulong)3); // Array of Int32, count 3
        bw.Write(8); bw.Write(8); bw.Write(1);

        // bool array (mirrors gemma4's sliding_window_pattern = [true,true,false])
        WriteGGUFString(bw, "testarch.attention.sliding_window_pattern");
        bw.Write((uint)9); bw.Write((uint)7); bw.Write((ulong)3); // Array of Bool, count 3
        bw.Write((byte)1); bw.Write((byte)1); bw.Write((byte)0);

        void WriteTensorInfo(string name, ulong dim, uint ggmlType, ulong offset)
        {
            WriteGGUFString(bw, name);
            bw.Write((uint)1); bw.Write(dim); bw.Write(ggmlType); bw.Write(offset);
        }
        // Two per-layer norms (collapse to one template) + one model-level tensor. All F32.
        WriteTensorInfo("blk.0.attn_q_norm.weight", 4, 0, 0);
        WriteTensorInfo("blk.1.attn_q_norm.weight", 4, 0, 16);
        WriteTensorInfo("token_embd.weight", 8, 0, 32);

        while (ms.Position % 32 != 0) bw.Write((byte)0);
        for (int i = 0; i < 16; i++) bw.Write(0.0f); // 64-byte data section
        bw.Flush();

        var data = ms.ToArray();
        var result = await SpawnDev.ILGPU.ML.Onnx.ModelInspectorHelper.InspectAsync(new MemoryStream(data));

        // (a) Metadata KV map surfaced with correct element typing.
        if (result.Metadata.Length != 3) throw new Exception($"Metadata: expected 3, got {result.Metadata.Length}");
        var hck = result.Metadata.FirstOrDefault(m => m.Key == "testarch.attention.head_count_kv")
            ?? throw new Exception("head_count_kv metadata missing");
        if (!hck.Value.Contains("i32") || !hck.Value.Contains("8, 8, 1"))
            throw new Exception($"head_count_kv value wrong: '{hck.Value}'");
        var swp = result.Metadata.FirstOrDefault(m => m.Key == "testarch.attention.sliding_window_pattern")
            ?? throw new Exception("sliding_window_pattern metadata missing");
        if (!swp.Value.Contains("bool") || !swp.Value.Contains("True"))
            throw new Exception($"sliding_window_pattern value wrong: '{swp.Value}'");

        // (b) Tensor templates: blk.N collapsed, small norm visible despite the top-20 weight cap.
        if (result.TensorTemplates.Length != 2) throw new Exception($"Templates: expected 2, got {result.TensorTemplates.Length}");
        var norm = result.TensorTemplates.FirstOrDefault(t => t.Name == "blk.*.attn_q_norm.weight")
            ?? throw new Exception("collapsed norm template missing");
        if (norm.Count != 2) throw new Exception($"norm template count: expected 2, got {norm.Count}");
        if (norm.ExampleShape.Length != 1 || norm.ExampleShape[0] != 4)
            throw new Exception($"norm example shape wrong: {norm.ShapeStr}");
        var embed = result.TensorTemplates.FirstOrDefault(t => t.Name == "token_embd.weight")
            ?? throw new Exception("token_embd template missing");
        if (embed.Count != 1) throw new Exception($"token_embd count: expected 1, got {embed.Count}");

        Console.WriteLine("[GGUF] Inspector metadata KV map + tensor templates — PASS");
    });

    private static void WriteGGUFString(BinaryWriter bw, string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    // ═══════════════════════════════════════════════════════════
    //  SafeTensors Parser
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task SafeTensors_MinimalValid_ParsesTensor() => await RunTest(async accelerator =>
    {
        string json = """{"weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}""";
        byte[] jsonBytes = Encoding.UTF8.GetBytes(json);
        using var ms = new MemoryStream();
        ms.Write(BitConverter.GetBytes((long)jsonBytes.Length));
        ms.Write(jsonBytes);
        ms.Write(new byte[16]); // 4 × float32 zeros

        var data = ms.ToArray();
        var parsed = SafeTensorsParser.Parse(data);
        if (parsed.Tensors.Length != 1) throw new Exception($"Expected 1 tensor, got {parsed.Tensors.Length}");
        var t = parsed.Tensors[0];
        if (t.Name != "weight") throw new Exception($"Name: expected 'weight', got '{t.Name}'");
        if (t.Shape[0] != 4) throw new Exception($"Shape: expected [4], got [{t.Shape[0]}]");
        if (t.DType != "F32") throw new Exception($"DType: expected F32, got {t.DType}");
        Console.WriteLine("[SafeTensors] Minimal parse — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task SafeTensors_MultipleTensors_AllParsed() => await RunTest(async accelerator =>
    {
        string json = """{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[3],"data_offsets":[8,20]}}""";
        byte[] jsonBytes = Encoding.UTF8.GetBytes(json);
        using var ms = new MemoryStream();
        ms.Write(BitConverter.GetBytes((long)jsonBytes.Length));
        ms.Write(jsonBytes);
        ms.Write(new byte[20]); // 8 + 12 bytes data

        var parsed = SafeTensorsParser.Parse(ms.ToArray());
        if (parsed.Tensors.Length != 2) throw new Exception($"Expected 2 tensors, got {parsed.Tensors.Length}");
        var ta = parsed.Tensors.FirstOrDefault(t => t.Name == "a");
        var tb = parsed.Tensors.FirstOrDefault(t => t.Name == "b");
        if (ta == null || ta.Shape[0] != 2) throw new Exception("Tensor 'a' shape wrong");
        if (tb == null || tb.Shape[0] != 3) throw new Exception("Tensor 'b' shape wrong");
        Console.WriteLine("[SafeTensors] Multi-tensor — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task SafeTensors_Detection_WorksCorrectly() => await RunTest(async accelerator =>
    {
        // Valid: uint64 header size, then '{'
        var valid = new byte[16];
        BitConverter.GetBytes((long)2).CopyTo(valid, 0); // header size = 2
        valid[8] = (byte)'{'; valid[9] = (byte)'}';
        if (!SafeTensorsParser.IsSafeTensors(valid))
            throw new Exception("Failed to detect valid SafeTensors");
        if (SafeTensorsParser.IsSafeTensors(new byte[] { 0, 0, 0, 0, 0, 0, 0, 0, 0 }))
            throw new Exception("False positive on non-SafeTensors");
        Console.WriteLine("[SafeTensors] Detection — PASS");
        await Task.CompletedTask;
    });

    // ═══════════════════════════════════════════════════════════
    //  ONNX Parser
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task OnnxParser_MinimalValid_Parses() => await RunTest(async accelerator =>
    {
        // Minimal: ir_version=7, one opset version=17
        byte[] minimal = { 0x08, 0x07, 0x42, 0x02, 0x10, 0x11 };
        var model = Onnx.OnnxParser.Parse(minimal);
        if (model.IrVersion != 7) throw new Exception($"ir_version: expected 7, got {model.IrVersion}");
        if (model.OpsetImports.Count != 1) throw new Exception($"Opsets: expected 1, got {model.OpsetImports.Count}");
        if (model.OpsetImports[0].Version != 17) throw new Exception($"Opset version: expected 17, got {model.OpsetImports[0].Version}");
        Console.WriteLine("[ONNX] Minimal parse — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task OnnxParser_EmptyData_DoesNotThrow() => await RunTest(async accelerator =>
    {
        // Empty protobuf is valid — all fields default
        var model = Onnx.OnnxParser.Parse(Array.Empty<byte>());
        if (model.IrVersion != 0) throw new Exception($"Empty should have ir_version=0, got {model.IrVersion}");
        Console.WriteLine("[ONNX] Empty parse — PASS");
        await Task.CompletedTask;
    });

    // ═══════════════════════════════════════════════════════════
    //  CoreML Parser
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task CoreMLParser_MinimalValid_Parses() => await RunTest(async accelerator =>
    {
        // Minimal CoreML: specificationVersion = 4 (field 1, varint)
        byte[] minimal = { 0x08, 0x04 };
        var model = CoreML.CoreMLParser.Parse(minimal);
        if (model.SpecVersion != 4)
            throw new Exception($"specVersion: expected 4, got {model.SpecVersion}");
        Console.WriteLine("[CoreML] Minimal parse — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task CoreMLParser_Detection_WorksCorrectly() => await RunTest(async accelerator =>
    {
        if (!CoreML.CoreMLParser.IsCoreML(new byte[] { 0x08, 0x04 }))
            throw new Exception("Failed to detect valid CoreML");
        if (!CoreML.CoreMLParser.IsCoreML(new byte[] { 0x08, 0x01 }))
            throw new Exception("Failed to detect CoreML v1");
        if (CoreML.CoreMLParser.IsCoreML(new byte[] { 0x08, 0x00 }))
            throw new Exception("False positive: version 0 is not valid");
        if (CoreML.CoreMLParser.IsCoreML(new byte[] { 0x08, 0x20 }))
            throw new Exception("False positive: version 32 is too high");
        if (CoreML.CoreMLParser.IsCoreML(new byte[] { 0x00, 0x04 }))
            throw new Exception("False positive: wrong field tag");
        Console.WriteLine("[CoreML] Detection — PASS");
        await Task.CompletedTask;
    });

    // ═══════════════════════════════════════════════════════════
    //  TensorFlow GraphDef Parser
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task TFGraphDef_EmptyValid_Parses() => await RunTest(async accelerator =>
    {
        var graphDef = TensorFlow.TFGraphDefParser.Parse(Array.Empty<byte>());
        if (graphDef.Nodes.Count != 0)
            throw new Exception($"Empty graph should have 0 nodes, got {graphDef.Nodes.Count}");
        Console.WriteLine("[TFGraphDef] Empty parse — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task TFGraphDef_Detection_WorksCorrectly() => await RunTest(async accelerator =>
    {
        // Valid: starts with 0x0A (field 1, wire type 2 = node)
        // a node "a" with the operator NoOp; the same without an operator; bytes that are no node, as other protobuf files begin
        if (!TensorFlow.TFGraphDefParser.IsGraphDef("\n\u0009\n\u0001a\u0012\u0004NoOp"u8.ToArray())) throw new Exception("a graph is not recognised");
        foreach (var other in new[] { "\n\u0003\n\u0001a"u8.ToArray(), new byte[] { 0x0A, 0x05, 0x00, 0x00, 0x00 }, new byte[] { 0x47, 0x47 }, Array.Empty<byte>() })
            if (TensorFlow.TFGraphDefParser.IsGraphDef(other)) throw new Exception($"{Convert.ToHexString(other)} is taken for a graph");

        Console.WriteLine("[TFGraphDef] Detection — PASS");
        await Task.CompletedTask;
    });

    // ═══════════════════════════════════════════════════════════
    //  PyTorch Loader
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task PyTorchLoader_ValidZip_ParsesDataFiles() => await RunTest(async accelerator =>
    {
        using var ms = new MemoryStream();
        using (var zip = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            var entry = zip.CreateEntry("archive/data/0");
            using var s = entry.Open();
            var floats = new float[] { 1f, 2f, 3f, 4f };
            var bytes = new byte[16];
            Buffer.BlockCopy(floats, 0, bytes, 0, 16);
            s.Write(bytes);
        }
        var data = ms.ToArray();
        var checkpoint = PyTorch.PyTorchLoader.Parse(data);
        if (checkpoint.DataFiles.Count == 0) throw new Exception("No data files found in ZIP");
        Console.WriteLine($"[PyTorch] DataFiles: {checkpoint.DataFiles.Count} — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task PyTorchLoader_Detection_WorksCorrectly() => await RunTest(async accelerator =>
    {
        // ZIP magic: PK\x03\x04
        if (!PyTorch.PyTorchLoader.IsPyTorchCheckpoint(new byte[] { 0x50, 0x4B, 0x03, 0x04, 0x00, 0x00 }))
            throw new Exception("Failed to detect valid PyTorch ZIP");
        if (PyTorch.PyTorchLoader.IsPyTorchCheckpoint(new byte[] { 0x47, 0x47, 0x55, 0x46 }))
            throw new Exception("False positive: GGUF detected as PyTorch");
        Console.WriteLine("[PyTorch] Detection — PASS");
        await Task.CompletedTask;
    });

    // ═══════════════════════════════════════════════════════════
    //  SentencePiece Tokenizer
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task SentencePiece_AddSpacePrefix_FollowsTheModel() => await RunTest(async accelerator =>
    {
        // Gemma 2/3 GGUFs declare tokenizer.ggml.add_space_prefix = false. Chat templates encode each segment ("\n", "user\n...")
        // separately, so a dummy prefix the model does not use puts a stray "▁" token before every newline after a turn marker
        // (gemma-3-270m-it then ignored the second question of a conversation). Vocab: "▁" (3), "\n" (4), "user" (5), "▁user" (6), and the pieces
        // SentencePiece BPE merges through on the way (a real BPE vocab holds every intermediate): u s e r, us, er (us + er = user, ▁ + user = ▁user).
        var tokens = new[] { "<unk>", "<s>", "</s>", "\u2581", "\n", "user", "\u2581user", "u", "s", "e", "r", "us", "er" };
        var scores = new float[] { 0, 0, 0, -1, -1, -2, -3, -5, -5, -5, -5, -1, -1 };
        var types = new int[] { 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        var llama = new SentencePieceTokenizer(tokens, scores, types);              // default: the llama dummy prefix
        var gemma = new SentencePieceTokenizer(tokens, scores, types) { AddSpacePrefix = false };
        string Ids(int[] a) => string.Join(",", a);
        if (Ids(llama.Encode("\n")) != "3,4") throw new Exception($"with the dummy prefix \"\\n\" should be ▁ + \\n (3,4), got {Ids(llama.Encode("\n"))}");
        if (Ids(llama.Encode("user")) != "6") throw new Exception($"with the dummy prefix \"user\" should be ▁user (6), got {Ids(llama.Encode("user"))}");
        if (Ids(gemma.Encode("\n")) != "4") throw new Exception($"without the dummy prefix \"\\n\" should be \\n alone (4), got {Ids(gemma.Encode("\n"))}");
        if (Ids(gemma.Encode("user")) != "5") throw new Exception($"without the dummy prefix \"user\" should be user (5), got {Ids(gemma.Encode("user"))}");
        // a text that goes on: as it is, whatever the vocabulary does at a start
        foreach (var (name, tok) in new[] { ("llama", llama), ("gemma", gemma) })
            if (Ids(tok.EncodeContinuation("user")) != "5" || Ids(tok.EncodeContinuation(" user")) != "6" || Ids(tok.EncodeContinuation("\n")) != "4" || tok.EncodeContinuation("").Length != 0)
                throw new Exception($"{name}, going on: \"user\" should be user (5) and \" user\" ▁user (6), got {Ids(tok.EncodeContinuation("user"))} and {Ids(tok.EncodeContinuation(" user"))}");
        // "first" (Nanbeige 4.3): at the start of a text without a space of its own, and nowhere else. A chat prompt begins with a token, so none of its pieces has it
        var first = new SentencePieceTokenizer(tokens, scores, types) { SpacePrefixAtStartOnly = true };
        if (Ids(first.Encode("user")) != "6" || Ids(first.Encode(" user")) != "6") throw new Exception($"at the start \"user\" and \" user\" should both be ▁user (6), got {Ids(first.Encode("user"))} and {Ids(first.Encode(" user"))}");
        if (Ids(first.Encode("user", true)) != "5" || Ids(first.Encode(" user", true)) != "6") throw new Exception($"behind a token \"user\" should be user (5) and \" user\" ▁user (6), got {Ids(first.Encode("user", true))} and {Ids(first.Encode(" user", true))}");
        if (Ids(llama.Encode("user", true)) != "6" || Ids(llama.Encode(" user")) != "3,6") throw new Exception($"without \"first\" every piece has the prefix, got {Ids(llama.Encode("user", true))} and {Ids(llama.Encode(" user"))}");
        await Task.CompletedTask;
        return "add_space_prefix: llama ▁-prefixed, gemma not, \"first\" only at the start";
    });

    [TestMethod]
    public async Task SentencePiece_EncodeAndDecode_RoundTrip() => await RunTest(async accelerator =>
    {
        // Minimal SentencePiece BPE vocab: special tokens, two words and the pieces BPE merges through to reach them (higher score merges first):
        // he, ll, llo -> hello -> ▁hello; wo, rl, worl -> world -> ▁world
        var tokens = new[] { "<unk>", "<s>", "</s>", "\u2581", "\u2581hello", "\u2581world", "h", "e", "l", "o",
            "w", "r", "d", "he", "ll", "llo", "hello", "wo", "rl", "worl", "world" };
        var scores = new float[] { 0, 0, 0, -1, -1.4f, -1.9f, -3, -3, -3, -3, -3, -3, -3, -1, -1.1f, -1.2f, -1.3f, -1.5f, -1.6f, -1.7f, -1.8f };
        var types = new int[tokens.Length]; types[0] = 2; types[1] = 3; types[2] = 3; // the GGUF enum: 2 = unknown, 3 = control (0 = undefined, read as normal)

        var sp = new SentencePieceTokenizer(tokens, scores, types);

        if (sp.VocabSize != 21) throw new Exception($"VocabSize: expected 21, got {sp.VocabSize}");
        if (sp.BosId != 1) throw new Exception($"BosId: expected 1, got {sp.BosId}");
        if (sp.EosId != 2) throw new Exception($"EosId: expected 2, got {sp.EosId}");

        // Encode "hello world": SentencePiece BPE reaches ▁hello (4) and ▁world (5)
        var encoded = sp.Encode("hello world");
        if (string.Join(",", encoded) != "4,5") throw new Exception($"Encode(\"hello world\"): expected [4,5] (▁hello ▁world), got [{string.Join(",", encoded)}]");

        // Decode back
        var decoded = sp.Decode(encoded);
        if (!decoded.Contains("hello")) throw new Exception($"Decode missing 'hello': got '{decoded}'");
        if (!decoded.Contains("world")) throw new Exception($"Decode missing 'world': got '{decoded}'");

        Console.WriteLine($"[SentencePiece] Encode: [{string.Join(",", encoded)}], Decode: '{decoded}' — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task SentencePiece_ByteLevelBpe_UsesMergeRanks_NotGreedy() => await RunTest(async accelerator =>
    {
        // Byte-level BPE (gpt2 vocabs: qwen/llama3/smollm) MUST tokenize by rank-ordered merges, NOT greedy
        // longest-match. The two diverge on multi-token words (real bug: smollm2 "assistant" → "assis"+"tan"+"t"
        // under greedy malformed the prompt → garbage output; proper BPE → "ass"+"istant" → coherent).
        // Construct a case where greedy and BPE DISAGREE and assert we follow BPE.
        //   vocab: a=1 b=2 c=3 ab=4 bc=5   merges: ["b c"] (only b+c may merge, rank 0)
        //   input "abc":  greedy longest → ["ab","c"]=[4,3];  BPE (merge b+c first) → ["a","bc"]=[1,5]
        var tokens = new[] { "<unk>", "a", "b", "c", "ab", "bc" };
        var scores = new float[tokens.Length];
        var types = new[] { 2, 0, 0, 0, 0, 0 };
        var merges = new[] { "b c" };

        var bpe = new SentencePieceTokenizer(tokens, scores, types, byteLevelBpe: true, merges: merges);
        var got = bpe.Encode("abc");
        var want = new[] { 1, 5 }; // [a, bc] — the BPE-merge result
        if (got.Length != want.Length || got[0] != want[0] || got[1] != want[1])
            throw new Exception($"Byte-level BPE used greedy not merge-rank: Encode('abc')=[{string.Join(",", got)}], " +
                $"expected [{string.Join(",", want)}] ([a,bc]). Greedy would give [4,3] ([ab,c]).");

        // No merges → falls back to greedy longest-match (legacy/safe path): "abc" → ["ab","c"]=[4,3].
        var greedy = new SentencePieceTokenizer(tokens, scores, types, byteLevelBpe: true, merges: null);
        var g = greedy.Encode("abc");
        if (g.Length != 2 || g[0] != 4 || g[1] != 3)
            throw new Exception($"No-merge byte-level fallback should be greedy [4,3], got [{string.Join(",", g)}]");

        Console.WriteLine($"[BPE] merge-rank Encode('abc')=[{string.Join(",", got)}] (BPE), greedy-fallback=[{string.Join(",", g)}] — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task SentencePiece_ByteFallback_HandlesUnknownChars() => await RunTest(async accelerator =>
    {
        // Vocab with byte fallback tokens
        var tokens = new List<string> { "<unk>", "<s>", "</s>", "\u2581" };
        var scores = new List<float> { 0, 0, 0, -1 };
        var types = new List<int> { 2, 3, 3, 0 };
        // Add byte tokens <0x00> through <0xFF>
        for (int b = 0; b < 256; b++)
        {
            tokens.Add($"<0x{b:X2}>");
            scores.Add(-10);
            types.Add(6); // byte type
        }

        var sp = new SentencePieceTokenizer(tokens.ToArray(), scores.ToArray(), types.ToArray());
        // "A" should encode via byte fallback since no "A" token exists
        var encoded = sp.Encode("A");
        if (encoded.Length == 0) throw new Exception("Encode returned empty for 'A'");
        var decoded = sp.Decode(encoded);
        if (!decoded.Contains("A")) throw new Exception($"Byte fallback decode failed: got '{decoded}'");
        Console.WriteLine($"[SentencePiece] Byte fallback for 'A': ids=[{string.Join(",", encoded)}] — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task SentencePiece_StreamingDecoder_MatchesUtf8AndFixesByteFallback() => await RunTest(async accelerator =>
    {
        // Vocab: specials + the normal piece "▁caf" + byte-fallback tokens <0x00>..<0xFF>.
        var tokens = new List<string> { "<unk>", "<s>", "</s>", "▁", "▁caf" };
        var scores = new List<float> { 0, 0, 0, -1, -2 };
        var types = new List<int> { 2, 3, 3, 0, 0 };
        for (int b = 0; b < 256; b++) { tokens.Add($"<0x{b:X2}>"); scores.Add(-10); types.Add(6); }
        var sp = new SentencePieceTokenizer(tokens.ToArray(), scores.ToArray(), types.ToArray());

        int bos = sp.BosId;                         // control (id 1) → contributes no bytes
        int caf = 4;                                 // "▁caf"
        sp.TryGetId("<0xC3>", out int c3);           // "é" = UTF-8 0xC3 0xA9 via byte fallback
        sp.TryGetId("<0xA9>", out int a9);
        var ids = new[] { bos, caf, c3, a9 };        // → "café"

        // Stream token-by-token. The multi-byte glyph must be HELD until both bytes arrive.
        var dec = sp.CreateStreamingDecoder();
        var d0 = dec.Push(bos);                       // control → ""
        var d1 = dec.Push(caf);                       // " caf" → leading-space trimmed → "caf"
        var dC3 = dec.Push(c3);                       // incomplete 2-byte seq → "" (held)
        var dA9 = dec.Push(a9);                       // completes → "é"
        var dF = dec.Finish();                        // nothing buffered → ""
        string streamed = d0 + d1 + dC3 + dA9 + dF;

        // CPU reference: accumulate every token's raw bytes, decode ONCE as UTF-8, trim one leading space.
        var refBytes = new List<byte>();
        foreach (var id in ids) refBytes.AddRange(sp.TokenToBytes(id));
        string reference = System.Text.Encoding.UTF8.GetString(refBytes.ToArray());
        if (reference.StartsWith(' ')) reference = reference[1..];

        if (streamed != reference)
            throw new Exception($"Streaming != UTF-8 reference: streamed='{streamed}' reference='{reference}'");
        if (streamed != "café")
            throw new Exception($"Expected 'café', got '{streamed}'");
        if (dC3.Length != 0)
            throw new Exception($"Incomplete multi-byte seq must be held, but Push(<0xC3>) emitted '{dC3}'");
        if (dA9 != "é")
            throw new Exception($"Completing byte must emit 'é', got '{dA9}'");
        if (streamed.Contains('Ã') || streamed.Contains('©'))
            throw new Exception($"Mojibake leaked (Latin-1 byte reinterpretation): '{streamed}'");

        // Document the bug this fixes: the old per-byte Decode mangles the same glyph to "cafÃ©".
        string oldDecode = sp.Decode(ids);
        Console.WriteLine($"[SentencePiece] streaming='{streamed}' (correct) vs Decode='{oldDecode}' (per-byte) — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task ByteLevelBpe_StreamingDecoder_MapsGptUnicodeBackToBytes() => await RunTest(async accelerator =>
    {
        // Byte-level BPE (GGUF tokenizer.ggml.model == "gpt2": qwen2/3, llama3) encodes raw bytes as printable
        // unicode (space→Ġ U+0120, newline→Ċ U+010A, and 0xC3/0xA9 → Ã/© for a multi-byte glyph). Decode reverses it.
        var tokens = new[] { "<unk>", "<s>", "</s>", "ĠHello", "Ġworld", "Ċ", "Ã©" };
        var scores = new float[tokens.Length];
        var types = new[] { 2, 3, 3, 0, 0, 0, 0 };
        var sp = new SentencePieceTokenizer(tokens, scores, types, byteLevelBpe: true);
        if (!sp.ByteLevelBpe) throw new Exception("ByteLevelBpe flag not set");

        var dec = sp.CreateStreamingDecoder();
        string outp = dec.Push(3) + dec.Push(4) + dec.Push(5) + dec.Push(6) + dec.Finish(); // ĠHello Ġworld Ċ Ã©
        // Expected: " Hello world\n" + "é"  (no leading-space trim for byte-level BPE; é from 0xC3 0xA9 UTF-8)
        string expected = " Hello world\n" + "é";
        if (outp != expected)
            throw new Exception($"Byte-level BPE decode wrong: got '{outp.Replace("\n", "\\n")}' want '{expected.Replace("\n", "\\n")}'");
        if (outp.Contains('Ġ') || outp.Contains('Ċ') || outp.Contains('Ã'))
            throw new Exception($"GPT-2 byte-level artifacts leaked: '{outp}'");
        Console.WriteLine($"[ByteLevelBpe] '{outp.Replace("\n", "\\n")}' — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task SentencePiece_ToLoadedTokenizer_Works() => await RunTest(async accelerator =>
    {
        var tokens = new[] { "<unk>", "<s>", "</s>", "\u2581hello" };
        var scores = new float[] { 0, 0, 0, -1 };
        var types = new int[] { 2, 3, 3, 0 };
        var sp = new SentencePieceTokenizer(tokens, scores, types);
        var loaded = sp.ToLoadedTokenizer();

        if (loaded.Tokenizer is not SentencePieceTokenizer)
            throw new Exception($"Expected SentencePieceTokenizer, got {loaded.Tokenizer.GetType().Name}");
        if (loaded.BosTokenId != 1) throw new Exception($"BOS: expected 1, got {loaded.BosTokenId}");
        if (loaded.EosTokenId != 2) throw new Exception($"EOS: expected 2, got {loaded.EosTokenId}");

        var ids = loaded.Encode("hello");
        if (ids.Length == 0) throw new Exception("LoadedTokenizer.Encode returned empty");
        Console.WriteLine($"[SentencePiece] LoadedTokenizer integration — PASS");
        await Task.CompletedTask;
    });

    // ═══════════════════════════════════════════════════════════
    //  Format auto-detection (InferenceSession.DetectModelFormat)
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task FormatDetection_AllFormats_Correct() => await RunTest(async accelerator =>
    {
        // GGUF
        var gguf = new byte[] { 0x47, 0x47, 0x55, 0x46, 0x02, 0x00, 0x00, 0x00, 0x00 };
        if (InferenceSession.DetectModelFormat(gguf) != ModelFormat.GGUF)
            throw new Exception("GGUF detection failed");

        // SafeTensors
        var st = new byte[16];
        BitConverter.GetBytes((long)2).CopyTo(st, 0);
        st[8] = (byte)'{'; st[9] = (byte)'}';
        if (InferenceSession.DetectModelFormat(st) != ModelFormat.SafeTensors)
            throw new Exception("SafeTensors detection failed");

        // PyTorch ZIP
        var pt = new byte[] { 0x50, 0x4B, 0x03, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00 };
        if (InferenceSession.DetectModelFormat(pt) != ModelFormat.PyTorch)
            throw new Exception("PyTorch detection failed");

        // CoreML
        var cml = new byte[] { 0x08, 0x04, 0x12, 0x00 };
        if (InferenceSession.DetectModelFormat(cml) != ModelFormat.CoreML)
            throw new Exception("CoreML detection failed");

        Console.WriteLine("[FormatDetection] All formats detected correctly — PASS");
        await Task.CompletedTask;
    });
}
