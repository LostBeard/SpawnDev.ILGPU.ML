using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// The vision tower of Qwen3-VL and Qwen4 as a graph (an mmproj GGUF with clip.projector_type = qwen3vl_merger). After llama.cpp's tools/mtmd/models/qwen3vl.cpp (MIT); the merger's GELU is the exact one, as in the
// original (transformers, modeling_qwen4_moe.py). Checked by tools/qwen4exp-ref/qwen4_vision_ref.py. Pipelines.Qwen3VisionEncoder makes the inputs and runs it.
public static partial class GGUFGraphBuilder
{
    /// <summary>The vision graph's inputs. patches: [1, n, 3 * patch * patch], the normalised pixels of each patch, channel by channel, in merge order (blocks of 2 x 2). position_0..3 and position_weight_0..3, [1, n] and
    /// [1, n, 1]: the four rows of the learned position table a patch lies between, and their weights. angles: [n, head_dim], the rotary table (cosines, then sines) of the patch's row and column.</summary>
    internal const string VisionPatches = "patches", VisionPosition = "position_", VisionPositionWeight = "position_weight_", VisionAngles = "angles", VisionOutput = "vision_out";

    /// <summary>Whether the file is the vision tower of Qwen4 or Qwen3.5.</summary>
    public static bool IsQwen3Vision(GGUFModel model) => VisionProjector(model) == "qwen3vl_merger";

    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildQwen3Vision(GGUFModel model)
    {
        int width = (int)model.GetMetadataInt("clip.vision.embedding_length"), heads = (int)model.GetMetadataInt("clip.vision.attention.head_count"), blocks = GGUFModel.LayersOf(model.GetMetadataInt("clip.vision.block_count"));
        int patch = (int)model.GetMetadataInt("clip.vision.patch_size"), merge = (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 2);
        if (width <= 0 || heads <= 0 || patch <= 0) throw new InvalidDataException($"vision tower: {width} values wide with {heads} heads, patches of {patch} pixels");
        int headDim = width / heads, pixels = 3 * patch * patch;
        float eps = model.GetMetadataFloat("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        if (merge != 2 || headDim * heads != width || headDim % 4 != 0) throw new NotSupportedException($"vision tower: merge size {merge}, width {width} with {heads} heads");

        var graph = new ModelGraph { Name = $"{model.Name} (vision)" };
        var weights = new Dictionary<string, float[]>(); var quantized = new Dictionary<string, GGUFQuantizedWeight>(); var transpose = new HashSet<string>(); var lowP = new Dictionary<string, GGUFLowPWeight>();
        GGUFTensorInfo Need(string name) => FindTensor(model, name) ?? throw new InvalidDataException($"vision tower: {name} is missing.");
        string Host(string name, int[]? shape = null) { var t = Need(name); ExtractWeight(model, t, weights); graph.Initializers[name] = shape ?? t.Shape; return name; }
        void Linear(string prefix, string input, string output) { Need($"{prefix}.weight"); Need($"{prefix}.bias"); AddLinear(graph, model, weights, prefix, input, output, quantized, transpose, lowP); }
        void Norm(string prefix, string input, string output) =>
            AddNode(graph, "LayerNormalization", new[] { input, Host($"{prefix}.weight"), Host($"{prefix}.bias") }, new[] { output }, Attrs("epsilon", eps));
        void Reshape(string input, string output, params long[] shape) => AddNode(graph, "Reshape", new[] { input }, new[] { output }, Attrs("shape", shape));

        graph.Inputs.Add(new GraphValueInfo { Name = VisionPatches, Shape = new[] { 1, -1, pixels } });
        for (int i = 0; i < 4; i++) { graph.Inputs.Add(new GraphValueInfo { Name = VisionPosition + i, Shape = new[] { 1, -1 } }); graph.Inputs.Add(new GraphValueInfo { Name = VisionPositionWeight + i, Shape = new[] { 1, -1, 1 } }); }
        graph.Inputs.Add(new GraphValueInfo { Name = VisionAngles, Shape = new[] { -1, headDim } });

        // A still picture is both time slots of the patch kernel, so the two halves are added.
        foreach (string k in new[] { "v.patch_embd.weight", "v.patch_embd.weight.1" }) { Host(k, new[] { pixels, width }); transpose.Add(k); }
        AddNode(graph, "Add", new[] { "v.patch_embd.weight", "v.patch_embd.weight.1" }, new[] { "patch_kernel" });
        AddNode(graph, "MatMul", new[] { VisionPatches, "patch_kernel" }, new[] { "patch_rows" });
        AddNode(graph, "Add", new[] { "patch_rows", Host("v.patch_embd.bias") }, new[] { "patch_embed" });

        var table = Need("v.position_embd.weight"); Host(table.Name, table.Shape.Reverse().ToArray()); string x = "patch_embed";
        for (int i = 0; i < 4; i++)
        {
            AddNode(graph, "Gather", new[] { table.Name, VisionPosition + i }, new[] { $"pos_{i}" });
            AddNode(graph, "Mul", new[] { $"pos_{i}", VisionPositionWeight + i }, new[] { $"pos_{i}_part" });
            AddNode(graph, "Add", new[] { x, $"pos_{i}_part" }, new[] { $"embed_{i}" }); x = $"embed_{i}";
        }

        var inner = new List<string>();
        for (int b = 0; b < blocks; b++)
        {
            string p = $"v.blk.{b}", n = $"vblk_{b}";
            Norm($"{p}.ln1", x, $"{n}_n1");
            Linear($"{p}.attn_qkv", $"{n}_n1", $"{n}_qkv");
            AddNode(graph, "Split", new[] { $"{n}_qkv" }, new[] { $"{n}_q", $"{n}_k", $"{n}_v" }, new Dictionary<string, JsonElement>
                { ["axis"] = MLJson.ToElement(2L), ["split"] = MLJson.ToElement(new long[] { width, width, width }) });
            foreach (char c in "qkv") Reshape($"{n}_{c}", $"{n}_{c}h", 1, -1, heads, headDim);
            foreach (char c in "qk")
                AddNode(graph, "RoPE", new[] { $"{n}_{c}h", "", VisionAngles }, new[] { $"{n}_{c}r" }, new Dictionary<string, JsonElement>
                    { ["rotary_dim"] = MLJson.ToElement((long)headDim), ["rows_per_position"] = MLJson.ToElement((long)heads) });
            AddNode(graph, "FusedAttention", new[] { $"{n}_qr", $"{n}_kr", $"{n}_vh" }, new[] { $"{n}_a" }, new Dictionary<string, JsonElement>
            {
                ["n_heads"] = MLJson.ToElement((long)heads), ["n_kv_heads"] = MLJson.ToElement((long)heads), ["head_dim"] = MLJson.ToElement((long)headDim), ["causal"] = MLJson.ToElement(0L),
                ["seq_major_q"] = MLJson.ToElement(1L), ["seq_major_kv"] = MLJson.ToElement(1L), ["seq_major_out"] = MLJson.ToElement(1L),
            });
            Reshape($"{n}_a", $"{n}_am", 1, -1, width);
            Linear($"{p}.attn_out", $"{n}_am", $"{n}_ao");
            AddNode(graph, "Add", new[] { x, $"{n}_ao" }, new[] { $"{n}_x" });
            Norm($"{p}.ln2", $"{n}_x", $"{n}_n2");
            // the matrix that takes the width in is the first one, whichever of the two names it has
            var (first, second) = Need($"{p}.ffn_up.weight").Shape[0] == width ? ("ffn_up", "ffn_down") : ("ffn_down", "ffn_up");
            Linear($"{p}.{first}", $"{n}_n2", $"{n}_u");
            AddNode(graph, "Gelu", new[] { $"{n}_u" }, new[] { $"{n}_g" }, Attrs("approximate", "tanh"));
            Linear($"{p}.{second}", $"{n}_g", $"{n}_d");
            AddNode(graph, "Add", new[] { $"{n}_x", $"{n}_d" }, new[] { x = $"{n}_out" });
            // Qwen3-VL: what some blocks give goes to the language model too, through a merger of its own (GGUFGraphBuilder.InnerPictureLevels)
            if (FindTensor(model, $"v.deepstack.{b}.norm.weight") == null) continue;
            Reshape(x, $"{n}_squares", 1, -1, 4L * width); Norm($"v.deepstack.{b}.norm", $"{n}_squares", $"{n}_inner_n"); Linear($"v.deepstack.{b}.fc1", $"{n}_inner_n", $"{n}_inner_1");
            AddNode(graph, "Gelu", new[] { $"{n}_inner_1" }, new[] { $"{n}_inner_g" }); Linear($"v.deepstack.{b}.fc2", $"{n}_inner_g", $"{n}_inner"); inner.Add($"{n}_inner");
        }

        Norm("v.post_ln", x, "post_norm");
        Reshape("post_norm", "merged", 1, -1, 4L * width);
        Linear("mm.0", "merged", "merge_0");
        AddNode(graph, "Gelu", new[] { "merge_0" }, new[] { "merge_act" });
        // one output: the picture's rows, then those of each inner block
        Linear("mm.2", "merge_act", inner.Count == 0 ? VisionOutput : "outer"); if (inner.Count > 0) AddNode(graph, "Concat", inner.Prepend("outer").ToArray(), new[] { VisionOutput }, Attrs("axis", 1L));
        graph.Outputs.Add(new GraphValueInfo { Name = VisionOutput, Shape = new[] { 1, -1, Need("mm.2.bias").Shape[0] } });
        return (graph, weights, quantized, transpose, lowP);
    }
}
