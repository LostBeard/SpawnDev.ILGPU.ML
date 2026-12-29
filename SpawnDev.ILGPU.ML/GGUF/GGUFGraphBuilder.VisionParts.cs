using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

public static partial class GGUFGraphBuilder
{
    /// <summary>
    /// What vision towers are made of, and the graph the parts go into. Most towers are the same transformer with small differences: which norm, a gate in the MLP or none, which GELU, how queries and keys are turned. What a file decides by
    /// having a tensor or not (a norm of the heads, a norm behind a part, a scale of a part's result, an offset, limits of a matrix, a norm before the first block and behind the last) is read off its tensors, as llama.cpp does
    /// (tools/mtmd/mtmd-graph.cpp, build_vit); the rest are the properties here.
    /// </summary>
    private sealed class TowerParts
    {
        private readonly GGUFModel _model;
        private readonly Dictionary<string, float[]> _weights = new();
        private readonly Dictionary<string, GGUFQuantizedWeight> _quantized = new();
        private readonly HashSet<string> _transpose = new();
        private readonly Dictionary<string, GGUFLowPWeight> _lowP = new();
        public readonly ModelGraph Graph;
        /// <summary>The numbers of the header. Merge: the patches per side of which one output row is made.</summary>
        public readonly int Width, Heads, HeadDim, Inner, Blocks, Patch, Merge, Pixels;

        /// <summary>RMS norms, else LayerNorms.</summary>
        public bool RmsNorms;
        /// <summary>Added under a norm's root.</summary>
        public float Epsilon;
        /// <summary>The GELU of the blocks: "none" the exact one, "tanh" its approximation.</summary>
        public string Gelu = "none";
        /// <summary>The blocks have SiLU in place of a GELU.</summary>
        public bool Silu;
        /// <summary>What the scores are multiplied by; null: 1 / sqrt(head).</summary>
        public float? Scale;
        /// <summary>The values are normed too, without weights.</summary>
        public bool ValuesNormed;
        /// <summary>The table that turns queries and keys, or null.</summary>
        public string? Angles;
        /// <summary>How far apart in a head the two values lie that are turned together: 1 for neighbours, a quarter of the head where each half is turned by itself; 0: half of the head.</summary>
        public int Apart;

        /// <summary>Most blocks see only windows of Side x Side patches (<see cref="Kernels.PictureWindows"/>); Grid is an input with the picture's shape in patches, All tells the blocks that see everything.</summary>
        public (int Side, string Grid, Func<int, bool> All)? Windows;

        /// <summary>Tensors that every block of this tower has. The other parts of a block are left out where the file has none, so a file that lost one of these would give wrong rows without a word.</summary>
        public void Needs(params string[] ofEachBlock)
        {
            for (int b = 0; b < Blocks; b++) foreach (string part in ofEachBlock) if (!Has($"v.blk.{b}.{part}.weight")) throw new InvalidDataException($"vision tower: v.blk.{b}.{part}.weight is missing.");
        }

        /// <summary>The same for tensors outside of the blocks.</summary>
        public void NeedsAll(params string[] names) { foreach (string name in names) if (!Has(name)) throw new InvalidDataException($"vision tower: {name} is missing."); }

        /// <summary><paramref name="blocks"/>: the tower has blocks, with heads; else a row of the graph's input is a whole square of merge x merge patches.</summary>
        public TowerParts(GGUFModel model, int merge, bool blocks = true)
        {
            _model = model; Merge = merge; int Whole(string key) => (int)model.GetMetadataInt("clip.vision." + key);
            Width = Whole("embedding_length"); Patch = Whole("patch_size"); Heads = blocks ? Whole("attention.head_count") : 0; Inner = blocks ? Whole("feed_forward_length") : 0; Blocks = blocks ? GGUFModel.LayersOf(model.GetMetadataInt("clip.vision.block_count")) : 0;
            if (Width is <= 0 or > 1 << 16 || Patch is <= 0 or > 256 || merge is <= 0 or > 16 || blocks && (Heads <= 0 || Width % Heads != 0 || Width / Heads % 4 != 0))
                throw new InvalidDataException($"vision tower: {Width} values wide{(blocks ? $" with {Heads} heads" : "")}, patches of {Patch} pixels, {merge} x {merge} of them a row");
            HeadDim = blocks ? Width / Heads : 0; Pixels = 3 * Patch * Patch * (blocks ? 1 : merge * merge); Epsilon = model.GetMetadataFloat("clip.vision.attention.layer_norm_epsilon", 1e-6f);
            Graph = new ModelGraph { Name = $"{model.Name} (vision)" }; Input(VisionPatches, 1, -1, Pixels);
        }

        public (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload, Dictionary<string, GGUFLowPWeight> LowPWeights) Done(int wide)
        {
            Graph.Outputs.Add(new GraphValueInfo { Name = VisionOutput, Shape = new[] { 1, -1, wide } }); return (Graph, _weights, _quantized, _transpose, _lowP);
        }

        public string Input(string name, params int[] shape) { Graph.Inputs.Add(new GraphValueInfo { Name = name, Shape = shape }); return name; }
        public bool Has(string name) => FindTensor(_model, name) != null;
        public string Node(string op, string output, Dictionary<string, JsonElement>? attributes, params string[] inputs) { AddNode(Graph, op, inputs, new[] { output }, attributes); return output; }
        public string Reshape(string input, string output, params long[] shape) => Node("Reshape", output, Attrs("shape", shape), input);
        /// <summary>A tensor whose values the graph reads as they are.</summary>
        public string Host(string name, params long[] shape)
        {
            var t = NeedTensor(_model, name, shape); if (!_weights.ContainsKey(name)) ExtractWeight(_model, t, _weights); Graph.Initializers[name] = t.Shape; return name;
        }
        /// <summary>The same in another shape: the values stay in their order.</summary>
        public string HostAs(string name, params int[] shape) { ExtractWeight(_model, FindTensor(_model, name) ?? throw new InvalidDataException($"vision tower: {name} is missing."), _weights); Graph.Initializers[name] = shape; return name; }
        public string Constant(string name, int[] shape, params float[] values) { _weights[name] = values; Graph.Initializers[name] = shape; return name; }
        /// <summary>The size of a tensor along a dimension, in the file's order.</summary>
        public int Side(string name, int dimension) => (FindTensor(_model, name) ?? throw new InvalidDataException($"vision tower: {name} is missing.")) is var t && dimension < t.Dimensions.Length && t.Dimensions[dimension] is > 0 and <= 1 << 24 and long side
            ? (int)side : throw new InvalidDataException($"vision tower: {name} is [{string.Join(", ", FindTensor(_model, name)!.Dimensions)}]");

        /// <summary>A matrix, with its offsets and with the limits of what it takes and gives where the file has them.</summary>
        public string Linear(string prefix, string input, string output, int from, int to)
        {
            NeedTensor(_model, $"{prefix}.weight", from, to); if (Has($"{prefix}.bias")) NeedTensor(_model, $"{prefix}.bias", to);
            string Within(string x, string side, string y) =>
                Has($"{prefix}.{side}_min") || Has($"{prefix}.{side}_max") ? Node("Clip", y, null, x, Host($"{prefix}.{side}_min", 1), Host($"{prefix}.{side}_max", 1)) : x;
            bool limited = Has($"{prefix}.output_min") || Has($"{prefix}.output_max"); string raw = limited ? $"{output}_raw" : output;
            AddLinear(Graph, _model, _weights, prefix, Within(input, "input", $"{output}_in"), raw, _quantized, _transpose, _lowP);
            return limited ? Within(raw, "output", output) : output;
        }

        /// <summary>A norm of the last axis; without a name it has no weights.</summary>
        public string Norm(string? name, string input, string output, int dim, bool? rms = null, float? epsilon = null)
        {
            var attributes = Attrs("epsilon", epsilon ?? Epsilon); if (rms ?? RmsNorms) return name == null ? Node("RMSNormalization", output, attributes, input) : Node("RMSNormalization", output, attributes, input, Host($"{name}.weight", dim));
            return Has($"{name}.bias") ? Node("LayerNormalization", output, attributes, input, Host($"{name}.weight", dim), Host($"{name}.bias", dim)) : Node("LayerNormalization", output, attributes, input, Host($"{name}.weight", dim));
        }

        /// <summary>The patches times their matrix, which the file has as the kernel of a convolution.</summary>
        public string Patches()
        {
            const string name = "v.patch_embd.weight"; var kernel = NeedTensor(_model, name, Patch, Patch, 3, Width); ExtractWeight(_model, kernel, _weights); Graph.Initializers[name] = new[] { Pixels, Width }; _transpose.Add(name);
            string x = Node("MatMul", "patch_rows", null, VisionPatches, name);
            const string second = name + ".1";      // the kernel's half for the second picture of a pair in a film: a single picture goes through both
            if (Has(second))
            {
                ExtractWeight(_model, NeedTensor(_model, second, Patch, Patch, 3, Width), _weights); Graph.Initializers[second] = new[] { Pixels, Width }; _transpose.Add(second);
                x = Node("Add", "patch_both", null, x, Node("MatMul", "patch_rows_1", null, VisionPatches, second));
            }
            return Has("v.patch_embd.bias") ? Node("Add", "patch_embed", null, x, Host("v.patch_embd.bias", Width)) : x;
        }

        /// <summary>A table of learned rows, of which a run looks some up. It stays the bytes of the file.</summary>
        public string Table(string name, int rows)
        {
            ExtractRows(_model, FindTensor(_model, name) ?? throw new InvalidDataException($"vision tower: {name} is missing."), _weights, _quantized); Graph.Initializers[name] = new[] { rows, Width }; return name;
        }

        /// <summary>A learned square of places, stretched over the picture: the four rows around each patch with their weights (<see cref="VisionPosition"/>, <see cref="VisionPositionWeight"/>), added.</summary>
        public string Places(string x)
        {
            int rows = Side("v.position_embd.weight", 1), side = (int)Math.Round(Math.Sqrt(rows)); NeedTensor(_model, "v.position_embd.weight", Width, rows); if (side * side != rows) throw new InvalidDataException($"vision tower: v.position_embd.weight has {rows} rows, no square");
            string table = Table("v.position_embd.weight", rows);
            for (int i = 0; i < 4; i++)
                x = Node("Add", $"embed_{i}", null, x, Node("Mul", $"pos_{i}_part", null, Node("Gather", $"pos_{i}", null, table, Input(VisionPosition + i, 1, -1)), Input(VisionPositionWeight + i, 1, -1, 1)));
            return x;
        }

        /// <summary>All blocks, with the norm before the first and the one behind the last where the file has them.</summary>
        public string Run(string x)
        {
            if (Has("v.pre_ln.weight")) x = Norm("v.pre_ln", x, "pre_norm", Width);
            for (int b = 0; b < Blocks; b++) x = Block(b, x);
            return Has("v.post_ln.weight") ? Norm("v.post_ln", x, "post_norm", Width) : x;
        }

        private string Block(int b, string x)
        {
            string p = $"v.blk.{b}", n = $"vblk_{b}"; string normed = Norm($"{p}.ln1", x, $"{n}_n1", Width);
            if (Has($"{p}.attn_qkv.weight"))
            {
                Linear($"{p}.attn_qkv", normed, $"{n}_qkv", Width, 3 * Width);
                AddNode(Graph, "Split", new[] { $"{n}_qkv" }, new[] { $"{n}_q", $"{n}_k", $"{n}_v" }, new() { ["axis"] = MLJson.ToElement(2L), ["split"] = MLJson.ToElement(new long[] { Width, Width, Width }) });
            }
            string Part(char c)
            {
                string row = Has($"{p}.attn_qkv.weight") ? $"{n}_{c}" : Linear($"{p}.attn_{c}", normed, $"{n}_{c}", Width, Width), norm = $"{p}.attn_{c}_norm"; bool has = c != 'v' && (Has($"{p}.attn_q_norm.weight") || Has($"{p}.attn_k_norm.weight")), all = has && Side($"{norm}.weight", 0) != HeadDim;
                if (all) row = Norm(norm, row, $"{n}_{c}n", Width);      // over all heads at once
                row = Reshape(row, $"{n}_{c}h", 1, -1, Heads, HeadDim);
                if (has && !all) row = Norm(norm, row, $"{n}_{c}n", HeadDim); else if (c == 'v' && ValuesNormed) row = Norm(null, row, $"{n}_{c}n", HeadDim, rms: true);
                return c == 'v' || Angles == null ? row : Node("RoPE", $"{n}_{c}r", new() { ["rotary_dim"] = MLJson.ToElement((long)HeadDim), ["rows_per_position"] = MLJson.ToElement((long)Heads), ["apart"] = MLJson.ToElement((long)(Apart > 0 ? Apart : HeadDim / 2)) }, row, "", Angles);
            }
            var attention = new Dictionary<string, JsonElement>
            {
                ["n_heads"] = MLJson.ToElement((long)Heads), ["n_kv_heads"] = MLJson.ToElement((long)Heads), ["head_dim"] = MLJson.ToElement((long)HeadDim), ["causal"] = MLJson.ToElement(0L),
                ["seq_major_q"] = MLJson.ToElement(1L), ["seq_major_kv"] = MLJson.ToElement(1L), ["seq_major_out"] = MLJson.ToElement(1L),
            };
            if (Scale is { } scale) attention["scale"] = MLJson.ToElement(scale);
            var given = new List<string> { Part('q'), Part('k'), Part('v') };
            if (Windows is { } w && !w.All(b)) { attention["windows_of"] = MLJson.ToElement((long)w.Side); given.AddRange(new[] { "", "", "", "", "", w.Grid }); }
            string seen = Linear($"{p}.attn_out", Reshape(Node("FusedAttention", $"{n}_a", attention, given.ToArray()), $"{n}_am", 1, -1, Width), $"{n}_ao", Width, Width);
            x = Node("Add", $"{n}_x", null, x, Behind(seen, $"{p}.ls1", $"{p}.attn_post_norm", $"{n}_a"));

            normed = Norm($"{p}.ln2", x, $"{n}_n2", Width); bool gate = Has($"{p}.ffn_gate.weight");
            // the matrix that takes the width in is the first one, whichever of the two names it has (llama.cpp's early files have them the other way round)
            bool turned = !gate && Side($"{p}.ffn_up.weight", 0) != Width; string first = turned ? "ffn_down" : "ffn_up", second = turned ? "ffn_up" : "ffn_down";
            string up = Linear($"{p}.{first}", normed, $"{n}_u", Width, Inner);
            string Bent(string y) => Silu ? Node("Swish", $"{n}_ga", null, y) : Node("Gelu", $"{n}_ga", Attrs("approximate", Gelu), y);
            up = gate ? Node("Mul", $"{n}_gu", null, Bent(Linear($"{p}.ffn_gate", normed, $"{n}_g", Width, Inner)), up) : Bent(up);
            return Node("Add", $"{n}_out", null, x, Behind(Linear($"{p}.{second}", up, $"{n}_d", Inner, Width), $"{p}.ls2", $"{p}.ffn_post_norm", $"{n}_f"));
        }

        // what a block does with the result of one of its two parts before it is added: a scale for each value, a norm
        private string Behind(string x, string scale, string norm, string name)
        {
            if (Has($"{scale}.weight")) x = Node("Mul", $"{name}_scaled", null, x, Host($"{scale}.weight", Width));
            return Has($"{norm}.weight") ? Norm(norm, x, $"{name}_normed", Width) : x;
        }

        /// <summary>The rows of a square of merge x merge patches behind each other as one row.</summary>
        public string Squares(string x) => Reshape(x, "squares", 1, -1, (long)Merge * Merge * Width);
        /// <summary>The same with the values in the other order: the first value of each patch, then the second ones.</summary>
        public string SquaresByValue(string x)
        {
            x = Node("Transpose", "square_values", Attrs("perm", new long[] { 0, 1, 3, 2 }), Reshape(x, "square_rows", 1, -1, (long)Merge * Merge, Width)); return Squares(x);
        }
    }
}
