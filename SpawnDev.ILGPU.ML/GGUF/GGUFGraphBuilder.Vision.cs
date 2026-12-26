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
    public static bool IsVisionTower(GGUFModel model) => VisionProjector(model) is "qwen3vl_merger" or "gemma4v" or "gemma4uv" or "inkling2v" or "muse-glimmer" or "muse-glimmer-1.5";

    // Every tower but Qwen's.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildVision(GGUFModel model) => VisionProjector(model) switch
        {
            "gemma4v" => BuildGemma4Vision(model),
            "gemma4uv" => BuildGemma4Patches(model),
            "inkling2v" => BuildInkling2Vision(model),
            "muse-glimmer" or "muse-glimmer-1.5" => BuildMuseGlimmerVision(model),
            var other => throw new NotSupportedException($"vision tower: projector {other}"),
        };

    /// <summary>The token that a model's chat template writes for a picture.</summary>
    internal static string PictureToken(GGUFModel model) => model.Architecture == "gemma4" ? "<|image|>" : IsInkling(model.Architecture) ? "<|unused_200054|>" : model.Architecture == "muse-glimmer" ? "<|patch|>" : "<|image_pad|>";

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
        var t = new TowerParts(model, Gemma4Merge(model)) { RmsNorms = true, Gelu = "tanh", Scale = 1f, ValuesNormed = true }; t.Angles = t.Input(VisionAngles, -1, t.HeadDim); t.Apart = t.HeadDim / 4; int width = t.Width, wide = t.Side("mm.input_projection.weight", 1);
        t.Needs("attn_q_norm", "attn_k_norm", "attn_post_norm", "ffn_post_norm", "ffn_gate");
        string x = t.Run(Gemma4Places(t, model, t.Patches()));
        // the patches of a row stand together: their mean
        x = t.Node("ReduceMean", "pooled", new() { ["axes"] = MLJson.ToElement(new long[] { 2 }), ["keepdims"] = MLJson.ToElement(0L) }, t.Reshape(x, "blocks", 1, -1, t.Merge * t.Merge, width));
        x = t.Node("Mul", "pooled_scaled", null, x, t.Constant("pool_scale", new[] { 1 }, MathF.Sqrt(width)));
        if (t.Has("v.std_bias") || t.Has("v.std_scale")) x = t.Node("Mul", "standardized", null, t.Node("Sub", "std_less", null, x, t.Host("v.std_bias", width)), t.Host("v.std_scale", width));
        t.Linear("mm.input_projection", t.Norm(null, x, "out_norm", width), VisionOutput, width, wide); return t.Done(wide);
    }

    // A learned row for the column of each patch and one for its row, added. Both tables stand in the graph as one, the columns' rows first: with 2 x 10,240 rows they stay the bytes of the file, of which a picture reads a few.
    private static string Gemma4Places(TowerParts t, GGUFModel model, string x)
    {
        int places = t.Side("v.position_embd.weight", 1); NeedTensor(model, "v.position_embd.weight", t.Width, places, 2); string table = t.Table("v.position_embd.weight", 2 * places);
        for (int i = 0; i < 2; i++) x = t.Node("Add", $"embed_{i}", null, x, t.Node("Gather", $"pos_{i}", null, table, t.Input(VisionPosition + i, 1, -1)));
        return x;
    }

    // Gemma 4 12B has no tower (transformers modeling_gemma4_unified.py, Gemma4UnifiedVisionEmbedder; llama.cpp tools/mtmd/models/gemma4uv.cpp): the 48 x 48 pixels of a row are normed, go through one matrix and are normed again; the learned
    // rows for column and row are added; a third norm, then a norm without weights and the projection.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildGemma4Patches(GGUFModel model)
    {
        var t = new TowerParts(model, Gemma4Merge(model), blocks: false); int width = t.Width, wide = t.Side("mm.input_projection.weight", 1); string Norm(int number, string input, string output, int dim) => t.Norm($"v.patch_norm.{number}", input, output, dim, epsilon: 1e-5f);
        string x = Norm(2, t.Linear("v.patch_embd", Norm(1, VisionPatches, "pixels_normed", t.Pixels), "patch_embed", t.Pixels, width), "patch_normed", width);
        x = t.Norm(null, Norm(3, Gemma4Places(t, model, x), "placed", width), "out_norm", width, rms: true);
        t.Linear("mm.input_projection", x, VisionOutput, width, wide); return t.Done(wide);
    }

    // Inkling 2 (transformers modeling_inkling2.py, Inkling2VisionModel; llama.cpp tools/mtmd/models/inkling2v.cpp): patches times a matrix plus a learned square of places; a class row beside them, which stands at row 0, column 0 (the
    // patches begin at 1, 1) and is dropped behind the blocks; LayerNorms, an MLP with the exact GELU, a scale for each part's result; then each square of 2 x 2 patches through two matrices.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildInkling2Vision(GGUFModel model)
    {
        var t = new TowerParts(model, (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 2)); int width = t.Width, inner = t.Side("mm.1.weight", 1), wide = t.Side("mm.2.weight", 1);
        t.Needs("ls1", "ls2"); if (!t.Has("v.pre_ln.weight")) throw new InvalidDataException("vision tower: v.pre_ln.weight is missing."); t.Apart = 1;
        t.Angles = t.Node("Concat", "all_angles", Attrs("axis", 0L), t.Input(VisionAngles, -1, t.HeadDim), t.Constant("class_angles", new[] { 1, t.HeadDim }, Enumerable.Range(0, t.HeadDim).Select(i => i < t.HeadDim / 2 ? 1f : 0f).ToArray()));
        // behind the patches here, before them in the original: every row sees all rows
        string own = t.Reshape(t.Node("Add", "class_sum", null, t.Host("v.class_embd", width), t.Host("v.class_position_embd.weight", width)), "class_row", 1, 1, width);
        string x = t.Run(t.Node("Concat", "with_class", Attrs("axis", 1L), t.Places(t.Patches()), own));
        x = t.Node("Slice", "without_class", new() { ["starts"] = MLJson.ToElement(new long[] { 0 }), ["ends"] = MLJson.ToElement(new long[] { -1 }), ["axes"] = MLJson.ToElement(new long[] { 1 }) }, x);
        x = t.Node("Gelu", "merged_act", null, t.Linear("mm.1", t.Squares(x), "merged", t.Merge * t.Merge * width, inner)); t.Linear("mm.2", x, VisionOutput, inner, wide); return t.Done(wide);
    }

    /// <summary>[rows, columns of patches]: which patch, in the order the tower takes them, is the next one of the output rows.</summary>
    internal const string VisionOrder = "patch_order";
    /// <summary>Muse Glimmer: the patches per side of a window, which are the places per side that the tower learned.</summary>
    internal static int MuseGlimmerSide(GGUFModel model) => (int)Math.Round(Math.Sqrt(FindTensor(model, "v.position_embd.weight")?.Shape[1] ?? 0));

    // Muse Glimmer 1.0 and 1.5 (transformers modeling_muse_glimmer.py; llama.cpp tools/mtmd/models/muse-glimmer.cpp): every fourth block and the last one see the whole picture, the others windows. The file's query and key matrices are put in
    // another order than the original's, so that the values that turn together are neighbours. The language model norms a picture's rows as it norms its tokens' (GgufKindRules.EmbeddingNorm).
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildMuseGlimmerVision(GGUFModel model)
    {
        var t = new TowerParts(model, (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 2)) { Apart = 1 }; int width = t.Width, square = t.Merge * t.Merge, first = t.Side("mm.0.weight", 1), second = t.Side("mm.1.weight", 1), wide = t.Side("mm.2.weight", 1);
        t.Side("v.pre_ln.weight", 0); t.Side("v.post_ln.weight", 0);        // left out without a word where a file has none
        t.Angles = t.Input(VisionAngles, -1, t.HeadDim); string order = t.Input(VisionOrder, -1, -1); t.Windows = (MuseGlimmerSide(model), order, b => b % 4 == 3 || b == t.Blocks - 1);
        string x = t.Run(t.Places(t.Patches()));
        // the patches of an output row, as [width, patches]: first all first values
        x = t.Reshape(t.Node("Gather", "in_squares", Attrs("axis", 1L), x, order), "square_rows", 1, -1, square, width);
        x = t.Reshape(t.Node("Transpose", "square_values", Attrs("perm", new long[] { 0, 1, 3, 2 }), x), "squares", 1, -1, (long)square * width);
        x = t.Node("Gelu", "merged_act", null, t.Linear("mm.0", x, "merged", square * width, first)); x = t.Node("Gelu", "adapted_act", null, t.Linear("mm.1", x, "adapted", first, second));
        t.Linear("mm.2", x, VisionOutput, second, wide); return t.Done(wide);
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
