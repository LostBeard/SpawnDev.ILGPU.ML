using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Vision towers of GGUF models, files of their own (mmproj-*.gguf, architecture "clip"), as graphs. Pipelines.GgufVisionEncoder makes their inputs and runs them. Which ones there are and in what order they come:
// Plans/gguf-vision-towers-2026-12-26.md. Qwen's is in GGUFGraphBuilder.Qwen3Vision.cs.
public static partial class GGUFGraphBuilder
{
    /// <summary>What the file calls the step from its vision tower to the language model (clip.projector_type), or null when it has no vision tower. A file can hold a tower for sound too.</summary>
    public static string? VisionProjector(GGUFModel model) => model.Architecture != "clip" ? null
        : model.GetMetadataString("clip.vision.projector_type") ?? (model.Metadata.TryGetValue("clip.has_vision_encoder", out var has) && has is false ? null : model.GetMetadataString("clip.projector_type"));

    /// <summary>Whether the file is a vision tower that <see cref="BuildGraph"/> builds.</summary>
    public static bool IsVisionTower(GGUFModel model) => VisionProjector(model) is "qwen3vl_merger" or "gemma4v";

    /// <summary>The token that a model's chat template writes for a picture.</summary>
    internal static string PictureToken(GGUFModel model) => model.Architecture == "gemma4" ? "<|image|>" : "<|image_pad|>";

    /// <summary>
    /// Whether the tokens of a picture see all of it, those that come behind them too, in the blocks with a window: Gemma 4's models except E2B and E4B (use_bidirectional_attention = "vision" in the originals' config.json, which the GGUF
    /// files do not say). Those two are the ones with embeddings for each block. Blocks without a window read pictures like words, in all of them.
    /// </summary>
    internal static bool PicturesSeeThemselves(GGUFModel model) => model.Architecture == "gemma4" && model.GetMetadataInt("gemma4.embedding_length_per_layer_input", 0) == 0;

    /// <summary>The patches per side that Gemma 4's tower makes one row of.</summary>
    internal static int Gemma4Merge(GGUFModel model) => (int)model.GetMetadataInt("clip.vision.projector.scale_factor", 3);

    // Gemma 4 (transformers modeling_gemma4.py, Gemma4VisionModel and Gemma4MultimodalEmbedder; llama.cpp tools/mtmd/models/gemma4v.cpp): patches times a matrix plus a learned row for the column and one for the row; blocks with four RMS norms,
    // the heads of queries, keys and values normed each, half of a head turned by the column and half by the row, scores as they come (scale 1), a gated GELU MLP; the mean of 3 x 3 patches times sqrt(width); then a norm without weights and the
    // projection. In E2B and E4B every matrix clamps what goes in and what comes out to limits of its own from the file.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildGemma4Vision(GGUFModel model)
    {
        int width = (int)model.GetMetadataInt("clip.vision.embedding_length"), heads = (int)model.GetMetadataInt("clip.vision.attention.head_count"), blocks = GGUFModel.LayersOf(model.GetMetadataInt("clip.vision.block_count"));
        int patch = (int)model.GetMetadataInt("clip.vision.patch_size"), merge = Gemma4Merge(model), inner = (int)model.GetMetadataInt("clip.vision.feed_forward_length");
        if (width is <= 0 or > 1 << 16 || heads <= 0 || patch is <= 0 or > 256 || merge is <= 0 or > 16 || width % heads != 0 || width / heads % 4 != 0)
            throw new InvalidDataException($"vision tower: {width} values wide with {heads} heads, patches of {patch} pixels, {merge} x {merge} of them a row");
        int headDim = width / heads, pixels = 3 * patch * patch; float eps = model.GetMetadataFloat("clip.vision.attention.layer_norm_epsilon", 1e-6f);

        var graph = new ModelGraph { Name = $"{model.Name} (vision)" };
        var weights = new Dictionary<string, float[]>(); var quantized = new Dictionary<string, GGUFQuantizedWeight>(); var transpose = new HashSet<string>(); var lowP = new Dictionary<string, GGUFLowPWeight>();
        string Host(string name, params long[] shape)
        {
            var t = NeedTensor(model, name, shape); if (!weights.ContainsKey(name)) ExtractWeight(model, t, weights); graph.Initializers[name] = t.Shape; return name;
        }
        string Constant(string name, float value) { weights[name] = new[] { value }; graph.Initializers[name] = new[] { 1 }; return name; }
        // a matrix with the limits of what it takes and gives, where the file has them
        void Linear(string prefix, string input, string output, int from, int to)
        {
            NeedTensor(model, $"{prefix}.weight", from, to);
            string Within(string x, string side, string y)
            {
                if (FindTensor(model, $"{prefix}.{side}_min") == null && FindTensor(model, $"{prefix}.{side}_max") == null) return x;
                AddNode(graph, "Clip", new[] { x, Host($"{prefix}.{side}_min", 1), Host($"{prefix}.{side}_max", 1) }, new[] { y }); return y;
            }
            bool limited = FindTensor(model, $"{prefix}.output_min") != null || FindTensor(model, $"{prefix}.output_max") != null; string raw = limited ? $"{output}_raw" : output;
            AddLinear(graph, model, weights, prefix, Within(input, "input", $"{output}_in"), raw, quantized, transpose, lowP);
            if (limited) Within(raw, "output", output);
        }
        void Norm(string? name, string input, string output, int dim) =>
            AddNode(graph, "RMSNormalization", name == null ? new[] { input } : new[] { input, Host($"{name}.weight", dim) }, new[] { output }, Attrs("epsilon", eps));
        void Reshape(string input, string output, params long[] shape) => AddNode(graph, "Reshape", new[] { input }, new[] { output }, Attrs("shape", shape));

        graph.Inputs.Add(new GraphValueInfo { Name = VisionPatches, Shape = new[] { 1, -1, pixels } });
        for (int i = 0; i < 2; i++) graph.Inputs.Add(new GraphValueInfo { Name = VisionPosition + i, Shape = new[] { 1, -1 } });
        graph.Inputs.Add(new GraphValueInfo { Name = VisionAngles, Shape = new[] { -1, headDim } });

        var kernel = NeedTensor(model, "v.patch_embd.weight", patch, patch, 3, width); ExtractWeight(model, kernel, weights); graph.Initializers[kernel.Name] = new[] { pixels, width }; transpose.Add(kernel.Name);
        AddNode(graph, "MatMul", new[] { VisionPatches, kernel.Name }, new[] { "patch_embed" });
        // both position tables as one, the columns' rows first: with 2 x 10,240 rows they stay the bytes of the file, of which a picture reads a few
        var table = FindTensor(model, "v.position_embd.weight") ?? throw new InvalidDataException("vision tower: v.position_embd.weight is missing.");
        if (table.Dimensions.Length != 3 || table.Dimensions[0] != width || table.Dimensions[2] != 2 || table.Dimensions[1] is < 1 or > 1 << 20) throw new InvalidDataException($"vision tower: v.position_embd.weight is [{string.Join(", ", table.Dimensions)}]");
        ExtractRows(model, table, weights, quantized); graph.Initializers[table.Name] = new[] { 2 * (int)table.Dimensions[1], width }; string x = "patch_embed";
        for (int i = 0; i < 2; i++)
        {
            AddNode(graph, "Gather", new[] { table.Name, VisionPosition + i }, new[] { $"pos_{i}" });
            AddNode(graph, "Add", new[] { x, $"pos_{i}" }, new[] { $"embed_{i}" }); x = $"embed_{i}";
        }

        for (int b = 0; b < blocks; b++)
        {
            string p = $"v.blk.{b}", n = $"vblk_{b}";
            Norm($"{p}.ln1", x, $"{n}_n1", width);
            foreach (char c in "qkv")
            {
                Linear($"{p}.attn_{c}", $"{n}_n1", $"{n}_{c}", width, width); Reshape($"{n}_{c}", $"{n}_{c}h", 1, -1, heads, headDim);
                Norm(c == 'v' ? null : $"{p}.attn_{c}_norm", $"{n}_{c}h", $"{n}_{c}n", headDim);
                if (c != 'v') AddNode(graph, "RoPE", new[] { $"{n}_{c}n", "", VisionAngles }, new[] { $"{n}_{c}r" }, new Dictionary<string, JsonElement>
                    { ["rotary_dim"] = MLJson.ToElement((long)headDim), ["rows_per_position"] = MLJson.ToElement((long)heads) });
            }
            AddNode(graph, "FusedAttention", new[] { $"{n}_qr", $"{n}_kr", $"{n}_vn" }, new[] { $"{n}_a" }, new Dictionary<string, JsonElement>
            {
                ["n_heads"] = MLJson.ToElement((long)heads), ["n_kv_heads"] = MLJson.ToElement((long)heads), ["head_dim"] = MLJson.ToElement((long)headDim), ["causal"] = MLJson.ToElement(0L), ["scale"] = MLJson.ToElement(1f),
                ["seq_major_q"] = MLJson.ToElement(1L), ["seq_major_kv"] = MLJson.ToElement(1L), ["seq_major_out"] = MLJson.ToElement(1L),
            });
            Reshape($"{n}_a", $"{n}_am", 1, -1, width);
            Linear($"{p}.attn_out", $"{n}_am", $"{n}_ao", width, width);
            Norm($"{p}.attn_post_norm", $"{n}_ao", $"{n}_an", width);
            AddNode(graph, "Add", new[] { x, $"{n}_an" }, new[] { $"{n}_x" });
            Norm($"{p}.ln2", $"{n}_x", $"{n}_n2", width);
            Linear($"{p}.ffn_gate", $"{n}_n2", $"{n}_g", width, inner); Linear($"{p}.ffn_up", $"{n}_n2", $"{n}_u", width, inner);
            AddNode(graph, "Gelu", new[] { $"{n}_g" }, new[] { $"{n}_ga" }, Attrs("approximate", "tanh"));
            AddNode(graph, "Mul", new[] { $"{n}_ga", $"{n}_u" }, new[] { $"{n}_gu" });
            Linear($"{p}.ffn_down", $"{n}_gu", $"{n}_d", inner, width);
            Norm($"{p}.ffn_post_norm", $"{n}_d", $"{n}_dn", width);
            AddNode(graph, "Add", new[] { $"{n}_x", $"{n}_dn" }, new[] { x = $"{n}_out" });
        }

        // the patches of a row stand together: their mean
        Reshape(x, "blocks", 1, -1, merge * merge, width);
        AddNode(graph, "ReduceMean", new[] { "blocks" }, new[] { "pooled" }, new Dictionary<string, JsonElement> { ["axes"] = MLJson.ToElement(new long[] { 2 }), ["keepdims"] = MLJson.ToElement(0L) });
        AddNode(graph, "Mul", new[] { "pooled", Constant("pool_scale", MathF.Sqrt(width)) }, new[] { "pooled_scaled" }); x = "pooled_scaled";
        if (FindTensor(model, "v.std_bias") != null || FindTensor(model, "v.std_scale") != null)
        {
            AddNode(graph, "Sub", new[] { x, Host("v.std_bias", width) }, new[] { "std_less" }); AddNode(graph, "Mul", new[] { "std_less", Host("v.std_scale", width) }, new[] { x = "standardized" });
        }
        Norm(null, x, "out_norm", width);
        var last = FindTensor(model, "mm.input_projection.weight") ?? throw new InvalidDataException("vision tower: mm.input_projection.weight is missing."); int wide = last.Shape[^1];
        Linear("mm.input_projection", "out_norm", VisionOutput, width, wide);
        graph.Outputs.Add(new GraphValueInfo { Name = VisionOutput, Shape = new[] { 1, -1, wide } });
        return (graph, weights, quantized, transpose, lowP);
    }

    /// <summary>A table of which a run looks up some rows, as the bytes of the file: with F32 values too, so that a large one never passes through host memory. Only for a table that nothing else reads.</summary>
    private static void ExtractRows(GGUFModel model, GGUFTensorInfo table, Dictionary<string, float[]> weights, Dictionary<string, GGUFQuantizedWeight> quantized)
    {
        if (!Kernels.FusedDequantGather.Accepts(table.Type)) throw new NotSupportedException($"GGUF tensor '{table.Name}': rows of type {table.Type} are not looked up here");
        long bytes = GGMLTypes.TypeSize(table.Type, model.GetTensorElementCount(table)); if (bytes > int.MaxValue) throw new NotSupportedException($"GGUF tensor '{table.Name}' has {bytes} bytes (> 2 GB)");
        quantized[table.Name] = model.SourceStream != null ? new GGUFQuantizedWeight(Array.Empty<byte>(), table.Type, model.GetTensorDataOffset(table), (int)bytes)
            : new GGUFQuantizedWeight(model.GetTensorRawBytes(table) ?? throw new InvalidDataException($"GGUF tensor '{table.Name}' ({table.Type}): raw data out of bounds."), table.Type);
        weights[table.Name] = Array.Empty<float>();      // presence marker; the loader makes a tensor without values of it
    }
}
