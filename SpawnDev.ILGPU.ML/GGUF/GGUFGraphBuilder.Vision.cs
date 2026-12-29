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
    public static bool IsVisionTower(GGUFModel model) => VisionProjector(model) is "qwen3vl_merger" or "gemma4v" or "gemma4uv" or "inkling2v" or "muse-glimmer" or "muse-glimmer-1.5" or "pixtral" or "qwen2.5vl_merger" or "gemma3";

    // Every tower but Qwen's.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildVision(GGUFModel model) => VisionProjector(model) switch
        {
            "gemma4v" => BuildGemma4Vision(model),
            "gemma4uv" => BuildGemma4Patches(model),
            "inkling2v" => BuildInkling2Vision(model),
            "muse-glimmer" or "muse-glimmer-1.5" => BuildMuseGlimmerVision(model),
            "pixtral" => BuildPixtralVision(model),
            "qwen2.5vl_merger" => BuildQwen25Vision(model),
            "gemma3" => BuildGemma3Vision(model),
            var other => throw new NotSupportedException($"vision tower: projector {other}"),
        };

    /// <summary>The token that a model's chat template writes for a picture.</summary>
    internal static string PictureToken(GGUFModel model) => model.Architecture == "gemma4" ? "<|image|>" : model.Architecture == "gemma3" ? "<start_of_image>" : IsInkling(model.Architecture) ? "<|unused_200054|>" : model.Architecture == "muse-glimmer" ? "<|patch|>" : IsMistral(model) ? "[IMG]" : "<|image_pad|>";
    /// <summary>Mistral's models, which are files of the kind "llama" up to Mistral Small 3: what tells them from Meta's is the token for pictures, among the first of their vocabulary. A file without a vocabulary (tests) may be one.</summary>
    private static bool IsMistral(GGUFModel model) => model.Architecture is "llama" or "mistral3" && (model.GetMetadataStringArray("tokenizer.ggml.tokens") is not { } words || Array.IndexOf(words, "[IMG]", 0, Math.Min(words.Length, 1024)) >= 0);
    /// <summary>The patches per side that Pixtral's tower makes one row of: 1 in Pixtral 12B, 2 since Mistral Small 3.1.</summary>
    internal static int PixtralMerge(GGUFModel model) => (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 1);

    /// <summary>
    /// Whether the tokens of a picture see all of it, those that come behind them too: in all blocks of Gemma 3, and in the blocks with a window of Gemma 4's models except E2B and E4B (use_bidirectional_attention = "vision" in the originals' config.json, which the GGUF
    /// files do not say). Those two are the ones with embeddings for each block. Gemma 4's blocks without a window read pictures like words, in all of them.
    /// </summary>
    internal static bool PicturesSeeThemselves(GGUFModel model) => model.Architecture == "gemma3" || model.Architecture == "gemma4" && model.GetMetadataInt("gemma4.embedding_length_per_layer_input", 0) == 0;

    /// <summary>Why this vision tower does not belong to this language model, or null when it does: the headers of both files say so, so an application that finds several in a folder can choose without loading any. Compares the kinds, the width
    /// of a row (of the tensors: the key clip.vision.projection_dim is something else in some files, Ministral 3's among them) and the inner rows.</summary>
    public static string? WhyTowerDoesNotFit(GGUFModel tower, GGUFModel model)
    {
        if (!IsVisionTower(tower)) return $"not a vision tower that runs here: architecture {tower.Architecture}, projector {VisionProjector(tower) ?? "none"}";
        if (!TakesPictures(model)) return $"{model.Architecture}: this model takes no pictures here";
        string projector = VisionProjector(tower)!, kind = model.Architecture.ToLowerInvariant();
        bool kin = projector switch
        {
            "qwen3vl_merger" => kind is "qwen4exp" or "qwen35" or "qwen35moe" or "qwen3vl" or "qwen3vlmoe", "qwen2.5vl_merger" => kind == "qwen2vl", "gemma4v" or "gemma4uv" => kind == "gemma4", "gemma3" => kind == "gemma3", "inkling2v" => IsInkling(kind),
            "pixtral" => IsMistral(model), _ => kind == "muse-glimmer",
        };
        if (!kin) return $"the vision tower is of the kind {projector}, the model of the kind {model.Architecture}: they do not belong together";
        int width = (projector == "gemma3" ? FindTensor(tower, "mm.input_projection.weight")?.Shape[0] : (FindTensor(tower, "mm.2.weight") ?? FindTensor(tower, "mm.input_projection.weight"))?.Shape[1]) ?? 0, inner = tower.Tensors.Count(t => t.Name.StartsWith("v.deepstack.", StringComparison.Ordinal) && t.Name.EndsWith(".norm.weight", StringComparison.Ordinal));
        if (width != model.EmbeddingLength) return $"the vision tower gives rows of {width}, the model's width is {model.EmbeddingLength}: they do not belong together";
        return inner == InnerPictureLevels(model) ? null : $"the vision tower gives rows for {inner} inner blocks, the model takes {InnerPictureLevels(model)}: they do not belong together";
    }

    /// <summary>How many of the language model's first blocks get rows of their own for a picture, added to what they give: from inner blocks of the tower (Qwen3-VL's deepstack).</summary>
    internal static int InnerPictureLevels(GGUFModel model) => model.Architecture is "qwen3vl" or "qwen3vlmoe" ? (int)model.GetMetadataInt($"{model.Architecture}.n_deepstack_layers", 0) : 0;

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
        t.NeedsAll("v.patch_embd.bias", "v.patch_norm.1.bias", "v.patch_norm.2.bias", "v.patch_norm.3.bias");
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
        t.Needs("ls1", "ls2"); t.NeedsAll("v.pre_ln.weight"); t.Apart = 1;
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
        t.NeedsAll("v.pre_ln.weight", "v.post_ln.weight");
        t.Angles = t.Input(VisionAngles, -1, t.HeadDim); string order = t.Input(VisionOrder, -1, -1); t.Windows = (MuseGlimmerSide(model), order, b => b % 4 == 3 || b == t.Blocks - 1);
        string x = t.Run(t.Places(t.Patches()));
        // the patches of an output row, as [width, patches]: first all first values
        x = t.SquaresByValue(t.Node("Gather", "in_squares", Attrs("axis", 1L), x, order));
        x = t.Node("Gelu", "merged_act", null, t.Linear("mm.0", x, "merged", square * width, first)); x = t.Node("Gelu", "adapted_act", null, t.Linear("mm.1", x, "adapted", first, second));
        t.Linear("mm.2", x, VisionOutput, second, wide); return t.Done(wide);
    }

    // Pixtral, the tower of Mistral's models (transformers modeling_pixtral.py and modeling_mistral3.py; llama.cpp tools/mtmd/models/pixtral.cpp): RMS norms, a gated SiLU MLP, no learned places; half of a head turns by the row and half by the
    // column, with every other one of the rotary frequencies each. Since Mistral Small 3.1 the patches are normed behind the blocks and each square of 2 x 2 goes through a matrix; then two matrices with a GELU between them. The file also has
    // the embedding of [IMG_BREAK], which stands behind each line of a picture: here it is a token of the prompt like any other (GgufVisionEncoder.BetweenLines).
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildPixtralVision(GGUFModel model)
    {
        var t = new TowerParts(model, PixtralMerge(model)) { RmsNorms = true, Silu = true, Apart = 1 }; int width = t.Width, inner = t.Side("mm.1.weight", 1), wide = t.Side("mm.2.weight", 1);
        t.Needs("ffn_gate"); t.NeedsAll("v.pre_ln.weight"); if (t.Merge > 1) t.NeedsAll("mm.input_norm.weight", "mm.patch_merger.weight");
        t.Angles = t.Input(VisionAngles, -1, t.HeadDim); string x = t.Run(t.Patches());
        if (t.Has("mm.input_norm.weight")) x = t.Norm("mm.input_norm", x, "in_norm", width);
        if (t.Has("mm.patch_merger.weight")) x = t.Linear("mm.patch_merger", t.SquaresByValue(x), "merged", t.Merge * t.Merge * width, width);
        t.Linear("mm.2", t.Node("Gelu", "adapted_act", null, t.Linear("mm.1", x, "adapted", width, inner)), VisionOutput, inner, wide); return t.Done(wide);
    }

    /// <summary>Qwen2.5-VL: the patches per side of a window, 112 pixels in the original.</summary>
    internal const int Qwen25Window = 8;

    // Qwen2.5-VL (transformers modeling_qwen2_5_vl.py, Qwen2_5_VisionTransformerPretrainedModel; llama.cpp tools/mtmd/models/qwen2vl.cpp): RMS norms, a gated SiLU MLP, no learned places; every eighth block sees the whole picture, the others windows.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildQwen25Vision(GGUFModel model)
    {
        var t = new TowerParts(model, (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 2)) { RmsNorms = true, Silu = true }; int square = t.Merge * t.Merge * t.Width, inner = t.Side("mm.0.weight", 1), wide = t.Side("mm.2.weight", 1), every = (int)model.GetMetadataInt("clip.vision.n_wa_pattern", 0);
        if (every <= 0 || Qwen25Window % t.Merge != 0) throw new NotSupportedException($"vision tower: every {every}th block sees the whole picture, squares of {t.Merge}"); t.Needs("ffn_gate"); t.NeedsAll("v.post_ln.weight");
        t.Angles = t.Input(VisionAngles, -1, t.HeadDim); string order = t.Input(VisionOrder, -1, -1); t.Windows = (Qwen25Window, order, b => (b + 1) % every == 0);
        string x = t.Squares(t.Node("Gather", "in_squares", Attrs("axis", 1L), t.Run(t.Patches()), order));
        t.Linear("mm.2", t.Node("Gelu", "merged_act", null, t.Linear("mm.0", x, "merged", square, inner)), VisionOutput, inner, wide); return t.Done(wide);
    }

    /// <summary>The patches per side of Gemma 3's pictures, which all have one size.</summary>
    internal static int Gemma3Side(GGUFModel model) => (int)(model.GetMetadataInt("clip.vision.image_size", 896) / Math.Max(1, model.GetMetadataInt("clip.vision.patch_size", 14)));

    // Gemma 3 (transformers modeling_siglip.py and modeling_gemma3.py, Gemma3MultiModalProjector; llama.cpp tools/mtmd/models/siglip.cpp): SigLIP's tower for pictures of one size, a learned row for each patch, LayerNorms, an MLP without a gate; the
    // mean of 4 x 4 patches, an RMS norm and a matrix, which the file has as the original does: a value of the row for each line, unlike all its others.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildGemma3Vision(GGUFModel model)
    {
        var t = new TowerParts(model, Gemma4Merge(model) is var merge && model.Metadata.ContainsKey("clip.vision.projector.scale_factor") ? merge : 4) { Gelu = "tanh" }; int width = t.Width, side = Gemma3Side(model), wide = t.Side("mm.input_projection.weight", 0);
        t.NeedsAll("v.post_ln.weight", "v.post_ln.bias"); NeedTensor(model, "v.position_embd.weight", width, side * side); NeedTensor(model, "mm.input_projection.weight", wide, width);
        string x = t.Run(t.Node("Add", "placed", null, t.Patches(), t.Node("Gather", "pos", null, t.Table("v.position_embd.weight", side * side), t.Input(VisionPosition + 0, 1, -1))));
        x = t.Node("ReduceMean", "pooled", new() { ["axes"] = MLJson.ToElement(new long[] { 2 }), ["keepdims"] = MLJson.ToElement(0L) }, t.Reshape(x, "blocks", 1, -1, t.Merge * t.Merge, width));
        t.Node("MatMul", VisionOutput, null, t.Norm("mm.soft_emb_norm", x, "out_norm", width, rms: true), t.HostAs("mm.input_projection.weight", width, wide)); return t.Done(wide);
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
