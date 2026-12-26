using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Inkling 2 (inkling2) and its looping form (inkling2_loop, Inkling-2-Mini). Rules from llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp (MIT); MLTestBase.GgufKindsTests compares both with it.
public static partial class GGUFGraphBuilder
{
    internal static bool IsInkling(string kind) => kind.ToLowerInvariant() is "inkling2" or "inkling2_loop";

    /// <summary>The numbers of an Inkling 2 model, as its file has them. A number that cannot be right is refused: caches are made and kernels run by them.</summary>
    internal sealed record InklingNumbers(int Embed, int Blocks, int Taps, int Every, int Relatives, int Extent, int Window, float KeyClip, float RelativeClip, float Floor, float Growth, float Beta, float LinearBeta,
        int Padded, int Tokens, float Cap, float Epsilon, int LoopFrom, int LoopTo, int Passes, int GateRank)
    {
        /// <summary>The block whose weights the n-th cache slot belongs to: the blocks once, then the looped ones for every further pass.</summary>
        public int[] Slots => Enumerable.Range(0, Blocks).Concat(Enumerable.Range(1, Math.Max(0, Passes - 1)).SelectMany(_ => Enumerable.Range(LoopFrom, LoopTo - LoopFrom))).ToArray();

        public static InklingNumbers Of(GGUFModel model)
        {
            string a = model.Architecture + "."; bool loops = model.Architecture.Equals("inkling2_loop", StringComparison.OrdinalIgnoreCase);
            int Whole(string key, long least, long most) => model.Metadata.ContainsKey(a + key) && model.GetMetadataInt(a + key, -1) is var v && v >= least && v <= most ? (int)v
                : throw new InvalidDataException($"GGUF: {a}{key} is {(model.Metadata.TryGetValue(a + key, out var is_) ? is_ : "missing")}, and has to be {least} to {most}");
            float Number(string key, bool zero = false, float? without = null)
            {
                float v = model.GetMetadataFloat(a + key, without ?? float.NaN);
                return float.IsFinite(v) && (v > 0f || zero && v == 0f) ? v : throw new InvalidDataException($"GGUF: {a}{key} is {(float.IsNaN(v) ? "missing" : v)}, and has to be a positive number");
            }
            int blocks = TrunkLayerCount(model), every = Whole("attn_res.block_size", 1, 1 << 20), padded = Whole("vocab_size", 1, 1 << 28), start = 0, end = 0, passes = 1, rank = 0;
            if (model.Metadata.GetValueOrDefault(a + "attention.sliding_window_pattern") is not Array pattern || pattern.Length != blocks) throw new InvalidDataException($"GGUF: {a}attention.sliding_window_pattern does not have an entry for each of the {blocks} blocks");
            if (loops)
            {
                bool varying = model.Metadata.TryGetValue(a + "loop.varying", out var v) && v is true;
                start = Whole("loop.start", 1, blocks - 1); end = Whole("loop.end", start + 1, blocks); passes = Whole("loop.count", varying ? 1 : 2, 1024); rank = Whole("loop.gate_rank", 1, 1 << 20);
                if (start % every != 0 || end % every != 0 || blocks + (passes - 1L) * (end - start) > 1024) throw new InvalidDataException($"GGUF: blocks {start} to {end} of {blocks} cannot be gone through {passes} times (a new stream every {every})");
            }
            return new((int)model.EmbeddingLength, blocks, Whole("shortconv.l_cache", 2, 64), every, Whole("attention.relative_length", 1, 1 << 16), Whole("attention.relative_extent", 1, 1 << 28), Whole("attention.sliding_window", 1, 1 << 28),
                Number("attention.qk_clip"), Number("attention.relative_clip"), Whole("attention.log_scale_floor", 1, int.MaxValue), Number("attention.log_scale_alpha", zero: true), Number("activation.situ_beta"), Number("activation.situ_linear_beta"),
                padded, Whole("vocab_size_unpadded", 1, padded), Number("final_logit_softcapping", zero: true, without: 0f), Number("attention.layer_norm_rms_epsilon"), start, end, passes, rank);
        }

        /// <summary>The heads of a block: a number of the file, or a list with one for each.</summary>
        public static int HeadsOf(GGUFModel model, int block)
        {
            object? all = model.Metadata.GetValueOrDefault($"{model.Architecture}.attention.head_count"); long heads = all is Array list ? block < list.Length ? Convert.ToInt64(list.GetValue(block)) : 0 : all == null ? 0 : Convert.ToInt64(all);
            return heads is > 0 and <= 1 << 16 ? (int)heads : throw new InvalidDataException($"GGUF: block {block} has {heads} heads");
        }
    }

    private static LayerAttnConfig InklingAttention(GGUFModel model, int block)
    {
        int heads = InklingNumbers.HeadsOf(model, block); var cfg = GetLayerAttnConfig(model, block, heads, heads, (int)(model.EmbeddingLength / heads));
        return heads % cfg.NKVHeads == 0 ? cfg : throw new InvalidDataException($"GGUF: block {block} has {heads} heads for queries and {cfg.NKVHeads} for keys");
    }

    /// <summary>The K/V store's geometry: a slot for every block and for every further pass through a looped one.</summary>
    private static (int[] KvHeads, int[] HeadDims) InklingKvGeometry(GGUFModel model)
    {
        var slots = InklingNumbers.Of(model).Slots.Select(b => InklingAttention(model, b)).ToArray();
        return (slots.Select(s => s.NKVHeads).ToArray(), slots.Select(s => s.HeadDim).ToArray());
    }

    private static void BuildInkling(GGUFModel model, ModelGraph graph, Dictionary<string, float[]> weights, Dictionary<string, GGUFQuantizedWeight> quantizedBytes, HashSet<string> transposeOnUpload, Dictionary<string, GGUFLowPWeight> lowPBytes, bool lastPosition, bool pictures)
    {
        var n = InklingNumbers.Of(model); int E = n.Embed;
        JsonElement I(long v) => MLJson.ToElement(v); JsonElement F(float v) => MLJson.ToElement(v);
        // ---- weights: each is read once, however often its block runs, and has the shape the numbers ask for
        void Need(string name, params long[] shape)
        {
            var t = FindTensor(model, name) ?? throw new InvalidDataException($"GGUF: {name} is missing");
            long[] Whole(long[] s) { int k = s.Length; while (k > 1 && s[k - 1] == 1) k--; return s[..k]; }
            if (!Whole(t.Dimensions).SequenceEqual(Whole(shape))) throw new InvalidDataException($"GGUF: {name} is [{string.Join(", ", t.Dimensions)}], and the numbers of the file ask for [{string.Join(", ", shape)}]");
        }
        string Weight(string name, params long[] shape)
        {
            if (graph.Initializers.ContainsKey(name)) return name;
            Need(name, shape); var t = FindTensor(model, name)!; ExtractWeight(model, t, weights); graph.Initializers[name] = t.Shape; return name;
        }
        string Linear(string prefix, string input, string output, long k, long rows)
        {
            if (graph.Initializers.ContainsKey(prefix + ".weight")) AddNode(graph, "MatMul", new[] { input, prefix + ".weight" }, new[] { output });
            else { Need(prefix + ".weight", k, rows); AddLinear(graph, model, weights, prefix, input, output, quantizedBytes, transposeOnUpload, lowPBytes); }
            return output;
        }
        string Norm(string prefix, string input, string output)
        {
            AddNode(graph, "RMSNormalization", new[] { input, Weight(prefix + ".weight", E) }, new[] { output }, Attrs("epsilon", n.Epsilon)); return output;
        }
        string Plain(string op, string output, params string[] inputs) { AddNode(graph, op, inputs, new[] { output }); return output; }
        string Rows(string input, string output, int heads, int width) { AddNode(graph, "Reshape", new[] { input }, new[] { output }, Attrs("shape", new long[] { 1, -1, heads, width })); return output; }

        // ---- attention over the depth: the states of a list lie in one tensor, which grows by one of them
        var stacks = new Dictionary<string, string>();
        string Stack(List<string> states)
        {
            if (states.Count < 2) return states.Count == 0 ? "" : states[0];
            string key = string.Join('|', states); if (stacks.TryGetValue(key, out var known)) return known;
            string before = Stack(states.GetRange(0, states.Count - 1)), name = $"stack_{stacks.Count}";
            AddNode(graph, "Concat", new[] { before, states[^1] }, new[] { name }, Attrs("axis", 0L)); return stacks[key] = name;
        }
        string[] Mix(string states, string current, string query, int queries, string name)
        {
            var outputs = queries == 1 ? new[] { name } : Enumerable.Range(0, queries).Select(q => $"{name}_{q}").ToArray();
            AddNode(graph, "DepthMix", new[] { states, current, Weight(query, E, queries) }, outputs); return outputs;
        }

        string Taps(string input, string weight, string own, int channels, int heads, int slot, int part, string output)
        {
            AddNode(graph, "CausalTaps", new[] { input, Weight(weight, n.Taps, channels), own }, new[] { output }, new()
            {
                ["taps"] = I(n.Taps), ["heads"] = I(own.Length > 0 ? heads : 0), ["scale"] = F(1f / MathF.Sqrt((own.Length > 0 ? 2 : 1) * n.Taps + 1)), ["layer"] = I(slot), ["slot"] = I(part),
            });
            return output;
        }
        string Clip(string input, string? weight, int heads, int width, float longest, bool grows, string output)
        {
            var attrs = Attrs("longest", longest); if (grows && n.Growth > 0f) { attrs["floor"] = F(n.Floor); attrs["alpha"] = F(n.Growth); }
            AddNode(graph, "RowClip", weight == null ? new[] { input } : new[] { input, Weight(weight, width, heads) }, new[] { output }, attrs); return output;
        }
        // what an earlier pass has to say to a looped block's input: (1 - forget) * input + gain * message, both from the two of them
        string Control(string input, string message, string of, string name)
        {
            var even = Attrs("epsilon", 1e-6f); AddNode(graph, "RMSNormalization", new[] { input }, new[] { name + "_a" }, even); AddNode(graph, "RMSNormalization", new[] { message }, new[] { name + "_b" }, even);
            AddNode(graph, "Concat", new[] { name + "_a", name + "_b" }, new[] { name + "_ab" }, Attrs("axis", -1L));
            string gate = Linear(of + "_ctrl_down", name + "_ab", name + "_gate", 2 * E, n.GateRank), gain = Plain("Tanh", name + "_gain", Linear(of + "_ctrl_gain", gate, name + "_gain0", n.GateRank, E)), forget = Plain("Tanh", name + "_forget", Linear(of + "_ctrl_forget", gate, name + "_forget0", n.GateRank, E));
            return Plain("Add", name, Plain("Sub", name + "_left", input, Plain("Mul", name + "_gone", forget, input)), Plain("Mul", name + "_told", gain, message));
        }

        var experts = new Dictionary<int, GraphNode>(); int visits = 0;
        string Block(int slot, int block, string input, List<string> streams, string[]? messages)
        {
            string b = $"blk.{block}.", s = $"slot_{slot}_"; var cfg = InklingAttention(model, block); int H = InklingNumbers.HeadsOf(model, block), D = cfg.HeadDim, kv = cfg.NKVHeads, keys = kv * D; bool windowed = cfg.Window > 0;
            var ins = new[] { input, input, input };
            if (block > 0) { var mixed = Mix(Stack(streams), input, b + "attn_res_query.weight", windowed ? 1 : 3, s + "in"); for (int j = 0; j < 3; j++) ins[j] = mixed[windowed ? 0 : j]; }
            if (messages != null) for (int j = 0; j < 3; j++) ins[j] = Control(ins[j], messages[j], $"{b}loop_{"qkv"[j]}", $"{s}{"qkv"[j]}_told");
            if (windowed && messages == null) ins[0] = ins[1] = ins[2] = Norm(b + "attn_norm", ins[0], s + "normed");
            else for (int j = 0; j < 3; j++) ins[j] = Norm(windowed ? b + "attn_norm" : $"{b}attn_{"qkv"[j]}_inp_norm", ins[j], $"{s}{"qkv"[j]}_normed");

            string Own(int j) => windowed ? "" : Linear($"{b}attn_{"qkv"[j]}_conv_proj", ins[j], $"{s}{"qkv"[j]}_taps", E, n.Taps * kv);
            string q = Clip(Rows(Linear(b + "attn_q", ins[0], s + "q0", E, H * D), s + "q1", H, D), b + "attn_q_clip.weight", H, D, n.KeyClip, !windowed, s + "q");
            string k = Clip(Rows(Taps(Linear(b + "attn_k", ins[1], s + "k0", E, keys), b + "attn_k_conv.weight", Own(1), keys, kv, slot, 0, s + "k1"), s + "k2", kv, D), null, kv, D, n.KeyClip, false, s + "k");
            string v = Rows(Taps(Linear(b + "attn_v", ins[2], s + "v0", E, keys), b + "attn_v_conv.weight", Own(2), keys, kv, slot, 1, s + "v1"), s + "v2", kv, D);
            AddNode(graph, "RMSNormalization", new[] { v }, new[] { s + "v" }, Attrs("epsilon", n.Epsilon));
            string r = Clip(Rows(Linear(b + "attn_rel", ins[0], s + "r0", E, n.Relatives * H), s + "r1", H, n.Relatives), b + "attn_rel_clip.weight", H, n.Relatives, n.RelativeClip, !windowed, s + "r"), sinks = Linear(b + "attn_sink_proj", ins[0], s + "sinks", E, H);
            int extent = windowed ? n.Window : n.Extent;
            AddNode(graph, "FusedAttention", new[] { q, k, s + "v", "", "", r, Weight(b + "attn_rel_bias.weight", n.Relatives, extent), sinks }, new[] { s + "attended" }, new()
            {
                ["n_heads"] = I(H), ["n_kv_heads"] = I(kv), ["head_dim"] = I(D), ["causal"] = I(1), ["window"] = I(cfg.Window), ["kv_offset"] = I(0), ["layer"] = I(slot), ["seq_major_out"] = I(1), ["seq_major_q"] = I(1), ["seq_major_kv"] = I(1), ["relative_extent"] = I(extent),
            });
            AddNode(graph, "Reshape", new[] { s + "attended" }, new[] { s + "attended_rows" }, Attrs("shape", new long[] { 1, -1, H * D }));
            string gated = Plain("Mul", s + "attn_gated", s + "attended_rows", Plain("Sigmoid", s + "attn_gate", Linear(b + "attn_gate", ins[0], s + "attn_gate0", E, H * D)));
            string cur = Taps(Linear(b + "attn_output", gated, s + "attn_out0", H * D, E), b + "attn_post_conv.weight", "", E, 0, slot, 2, s + "attn_out");

            // every few blocks a new stream begins, and the one before it joins those that are mixed
            if (block % n.Every == 0) streams.Add(input); else cur = Plain("Add", s + "attn_sum", input, cur);
            string before = cur, fed = Mix(Stack(streams), cur, b + "ffn_res_query.weight", 1, s + "ffn_in")[0];
            if (messages != null) fed = Control(fed, messages[3], b + "loop_ffn", s + "ffn_told");
            fed = Norm(b + "ffn_norm", fed, s + "ffn_normed");
            if (experts.TryGetValue(block, out var once)) AddNode(graph, "MoE", once.Inputs.Skip(1).Prepend(fed).ToArray(), new[] { s + "moe" }, new(once.Attributes!));
            else
            {
                long count = model.GetMetadataInt($"{model.Architecture}.expert_count"), rows = FindTensor(model, b + "ffn_gate_up_exps.weight") is { Dimensions.Length: 3 } both ? both.Dimensions[1] : 0;
                Need(b + "ffn_gate_inp.weight", E, count); Need(b + "ffn_gate_up_exps.weight", E, rows, count); Need(b + "ffn_down_exps.weight", rows / 2, E, count);
                AddMoEFFN(graph, model, weights, $"blk.{block}", fed, s + "moe", quantizedBytes, transposeOnUpload); var node = experts[block] = graph.Nodes[^1];
                node.Attributes!["act"] = MLJson.ToElement("situ"); node.Attributes["alpha"] = F(n.Beta); node.Attributes["limit"] = F(n.LinearBeta);
            }
            graph.Nodes[^1].Attributes!["visit"] = I(visits++);
            return Plain("Add", s + "out", before, Taps(s + "moe", b + "ffn_post_conv.weight", "", E, 0, slot, 3, s + "ffn_out"));
        }

        // ---- the model
        graph.Outputs.Add(new GraphValueInfo { Name = "logits", Shape = new[] { 1, -1, n.Tokens } });
        graph.Inputs.Add(new GraphValueInfo { Name = "input_ids", Shape = new[] { 1, -1 } });
        Need("token_embd.weight", E, n.Padded); var table = FindTensor(model, "token_embd.weight")!;
        ExtractWeight(model, table, weights, quantizedBytes, gatherTable: true); graph.Initializers[table.Name] = table.Shape.Reverse().ToArray();
        string cur = Norm("token_embd_norm", Plain("Gather", "embed_out", table.Name, "input_ids"), "embed_normed"); var streams = new List<string>();
        if (pictures) cur = Plain("PictureRows", "embed_pictures", cur);        // behind the norm: a tower's rows are not normed

        for (int i = 0; i < n.LoopFrom; i++) cur = Block(i, i, cur, streams, null);
        if (n.LoopTo > 0)
        {
            // every pass begins with what the blocks before the loop gave; from the second on each block hears of the pass before: of the streams it began behind the first one, and of its result
            string prelude = cur; var first = streams.ToList();
            for (int pass = 0; pass < n.Passes; pass++)
            {
                string bank = "", result = "";
                if (pass > 0) { bank = Stack(streams.GetRange(first.Count + 1, streams.Count - first.Count - 1)); result = cur; cur = prelude; streams = first.ToList(); }
                for (int block = n.LoopFrom; block < n.LoopTo; block++)
                {
                    int slot = pass == 0 ? block : n.Blocks + (pass - 1) * (n.LoopTo - n.LoopFrom) + block - n.LoopFrom;
                    cur = Block(slot, block, cur, streams, pass == 0 ? null : Mix(bank, result, $"blk.{block}.loop_msg_query.weight", 4, $"slot_{slot}_message"));
                }
            }
        }
        for (int i = n.LoopTo; i < n.Blocks; i++) cur = Block(i, i, cur, streams, null);

        // ---- the logits, of the last position only when that is all the caller wants
        string depth = Stack(streams);
        if (lastPosition)
        {
            Dictionary<string, JsonElement> Last() => new() { ["starts"] = MLJson.ToElement(new long[] { -1 }), ["ends"] = MLJson.ToElement(new long[] { int.MaxValue }), ["axes"] = MLJson.ToElement(new long[] { 1 }), ["steps"] = MLJson.ToElement(new long[] { 1 }) };
            AddNode(graph, "Slice", new[] { depth }, new[] { "last_token_streams" }, Last()); AddNode(graph, "Slice", new[] { cur }, new[] { "last_token_hidden" }, Last()); depth = "last_token_streams"; cur = "last_token_hidden";
        }
        string final = Norm("output_norm", Mix(depth, cur, "output_res_query.weight", 1, "final_mix")[0], "final_norm_out"), logits = Linear("output", final, n.Cap > 0f || n.Padded > n.Tokens ? "logits_padded" : "logits", E, n.Padded);
        if (n.Padded > n.Tokens)            // rows behind the vocabulary, which only make its number a round one
        {
            string cut = n.Cap > 0f ? "logits_uncapped" : "logits";
            AddNode(graph, "Slice", new[] { logits }, new[] { cut }, new() { ["starts"] = MLJson.ToElement(new long[] { 0 }), ["ends"] = MLJson.ToElement(new long[] { n.Tokens }), ["axes"] = MLJson.ToElement(new long[] { 2 }), ["steps"] = MLJson.ToElement(new long[] { 1 }) }); logits = cut;
        }
        if (n.Cap > 0f)
        {
            weights["logit_softcap"] = new[] { n.Cap }; graph.Initializers["logit_softcap"] = new[] { 1 };
            Plain("Mul", "logits", Plain("Tanh", "logits_tanh", Plain("Div", "logits_div_cap", logits, "logit_softcap")), "logit_softcap");
        }
    }
}
