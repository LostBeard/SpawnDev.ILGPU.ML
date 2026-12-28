using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Dory 2.0 (dory2, NVIDIA): blocks of one part each, of which those in the middle run several times with the same weights. Rules from llama.cpp's src/models/dory2.cpp (MIT, pull request 32766); MLTestBase.GgufKindsTests compares with it.
// Plans/dory2-looped-2026-12-27.md.
public static partial class GGUFGraphBuilder
{
    internal static bool IsDory(string kind) => kind.Equals("dory2", StringComparison.OrdinalIgnoreCase);

    /// <summary>The numbers of a Dory 2.0 model, as its file has them. A number that cannot be right is refused: caches are made and kernels run by them.</summary>
    /// <param name="Pattern">A letter for each block: M = delta net, * = attention, - = MLP.</param>
    /// <param name="Entry">The blocks before those that are gone through several times.</param>
    /// <param name="Looped">The blocks that are.</param>
    /// <param name="Passes">How often: the file's number, or the one that was asked for (<see cref="GGUFModel.Passes"/>).</param>
    /// <param name="MostPasses">The number of passes the model was trained with.</param>
    /// <param name="LastPassOnly">The passes through an attention share one K/V store, which keeps those of the last pass.</param>
    internal sealed record DoryNumbers(int Embed, string Pattern, int Entry, int Looped, int Passes, int MostPasses, int Condition, int Rank, bool Mixes, bool LastPassOnly, int Heads, int KvHeads, int HeadDim, int Feed,
        int KeyHeads, int KeyDim, int ValueHeads, int ValueDim, int Steps, int Taps, float Epsilon)
    {
        /// <summary>The block of the n-th cache slot, in the order they run.</summary>
        public int[] Slots => Enumerable.Range(0, Entry).Concat(Enumerable.Range(0, Passes).SelectMany(_ => Enumerable.Range(Entry, Looped))).Concat(Enumerable.Range(Entry + Looped, Pattern.Length - Entry - Looped)).ToArray();

        /// <summary>The slot whose K/V store slot <paramref name="slot"/> uses.</summary>
        public int StoreOf(int slot) => LastPassOnly && slot >= Entry && slot < Entry + Passes * Looped ? Entry + (slot - Entry) % Looped : slot;

        public static DoryNumbers Of(GGUFModel model)
        {
            string a = model.Architecture + ".";
            Exception Wrong(string key, string rule) => new InvalidDataException($"GGUF: {a}{key} is {(model.Metadata.TryGetValue(a + key, out var is_) ? is_ : "missing")}, and has to be {rule}");
            int Whole(string key, long least, long most) => model.Metadata.ContainsKey(a + key) && model.GetMetadataInt(a + key, -1) is var v && v >= least && v <= most ? (int)v : throw Wrong(key, $"{least} to {most}");
            string pattern = model.GetMetadataString(a + "layer_pattern") ?? ""; int blocks = TrunkLayerCount(model), embed = (int)model.EmbeddingLength;
            int entry = Whole("input_layer_count", 0, blocks), looped = Whole("recurrent_layer_count", 1, blocks), exit = Whole("output_layer_count", 0, blocks);
            if (pattern.Length != blocks || pattern.Any(c => c is not ('M' or '*' or '-')) || (long)entry + looped + exit != blocks)
                throw new InvalidDataException($"GGUF: {a}layer_pattern is '{pattern}', for {entry} + {looped} + {exit} of {blocks} blocks");
            int trained = Whole("loop_conditioning.max_loops", 1, 1024), passes = Whole("num_loops", 1, 1024);
            if (model.Passes is { } asked) passes = asked >= 1 && asked <= Math.Max(trained, passes) ? asked : throw new ArgumentOutOfRangeException(nameof(GGUFModel.Passes), asked, $"{model.Name} goes through its middle blocks 1 to {Math.Max(trained, passes)} times");
            if (entry + (long)passes * looped + exit > 1024) throw Wrong("num_loops", $"small enough for 1024 blocks in all, with {looped} blocks a pass");
            string mode = model.GetMetadataString(a + "recurrent_kv_cache_mode") ?? ""; if (mode is not ("per_loop" or "last_loop")) throw Wrong("recurrent_kv_cache_mode", "per_loop or last_loop");
            bool mixes = model.Metadata.TryGetValue(a + "loop_input_mixing", out var m) && m is bool mix ? mix : throw Wrong("loop_input_mixing", "true or false");
            int heads = Whole("attention.head_count", 1, 1 << 16), kv = Whole("attention.head_count_kv", 1, heads), dim = Whole("attention.key_length", 1, 1 << 16), condition = Whole("loop_conditioning.hidden_size", 2, embed);
            int valueHeads = Whole("ssm.time_step_rank", 1, 1 << 16), keyHeads = Whole("ssm.group_count", 1, valueHeads), inner = Whole("ssm.inner_size", valueHeads, 1 << 20), keyDim = Whole("ssm.state_size", 1, 1 << 16);
            if (heads % kv != 0 || Whole("attention.value_length", 1, 1 << 16) != dim || condition % 2 != 0 || valueHeads % keyHeads != 0 || inner % valueHeads != 0 || (long)inner * keyDim > 1 << 28)
                throw new InvalidDataException($"GGUF: {heads} heads of {dim} with {kv} for keys, conditions of {condition}, and a delta net of {inner} values in {valueHeads} heads with {keyHeads} key heads of {keyDim} do not fit together");
            float epsilon = model.GetMetadataFloat(a + "attention.layer_norm_rms_epsilon", float.NaN); if (!(epsilon > 0f && float.IsFinite(epsilon))) throw Wrong("attention.layer_norm_rms_epsilon", "a positive number");
            return new(embed, pattern, entry, looped, passes, trained, condition, Whole("loop_adapter_rank", 0, embed), mixes, mode == "last_loop", heads, kv, dim, Whole("feed_forward_length", 1, 1 << 24),
                keyHeads, keyDim, valueHeads, inner / valueHeads, Whole("ssm.householder_count", 1, 16), Whole("ssm.conv_kernel", 2, 64), epsilon);
        }
    }

    /// <summary>The K/V store's geometry: an entry for every slot, 0 heads where a slot keeps nothing.</summary>
    private static (int[] KvHeads, int[] HeadDims) DoryKvGeometry(GGUFModel model)
    {
        var n = DoryNumbers.Of(model); var slots = n.Slots;
        return (slots.Select((block, slot) => n.Pattern[block] == '*' && n.StoreOf(slot) == slot ? n.KvHeads : 0).ToArray(), slots.Select(_ => n.HeadDim).ToArray());
    }

    private static void BuildDory(GGUFModel model, ModelGraph graph, Dictionary<string, float[]> weights, Dictionary<string, GGUFQuantizedWeight> quantizedBytes, HashSet<string> transposeOnUpload, Dictionary<string, GGUFLowPWeight> lowPBytes, bool lastPosition)
    {
        var n = DoryNumbers.Of(model); int E = n.Embed, C = n.Condition, inner = n.ValueHeads * n.ValueDim, keys = n.KeyHeads * n.KeyDim; int[] vector = { 1, E };
        // What depends on the pass alone is computed once, behind the load, and is a constant of the model's graph: 4 products for each of 38 blocks a pass otherwise, for every token.
        var once = graph.Once = new ModelGraph { Name = graph.Name + ", its passes" };
        JsonElement I(long v) => MLJson.ToElement(v);

        // ---- weights: each is read once, however often its block runs, and has the shape the numbers ask for
        void Need(string name, params long[] shape) => NeedTensor(model, name, shape);
        string Weight(ModelGraph g, string name, params long[] shape)
        {
            if (!g.Initializers.ContainsKey(name)) { Need(name, shape); var t = FindTensor(model, name)!; if (!weights.ContainsKey(name)) ExtractWeight(model, t, weights); g.Initializers[name] = t.Shape; }
            return name;
        }
        string Linear(ModelGraph g, string prefix, string input, string output, long k, long rows, bool bias = false)
        {
            string weight = prefix + ".weight", product = bias ? output + "_product" : output;
            if (!g.Initializers.ContainsKey(weight))
            {
                Need(weight, k, rows); var t = FindTensor(model, weight)!;
                ExtractWeight(model, t, weights, quantizedBytes, transposeOnUpload, isLinearB: true, lowPBytes: lowPBytes); g.Initializers[weight] = t.Shape;
            }
            AddNode(g, "MatMul", new[] { input, weight }, new[] { product });
            if (bias) AddNode(g, "Add", new[] { product, Weight(g, prefix + ".bias", rows) }, new[] { output });
            return output;
        }
        string Plain(ModelGraph g, string op, string output, params string[] inputs) { AddNode(g, op, inputs, new[] { output }); return output; }
        string Norm(string weight, string input, string output) { AddNode(graph, "RMSNormalization", new[] { input, Weight(graph, weight, E) }, new[] { output }, Attrs("epsilon", n.Epsilon)); return output; }
        string Rows(string input, string output, int heads, int width) { AddNode(graph, "Reshape", new[] { input }, new[] { output }, Attrs("shape", new long[] { 1, -1, heads, width })); return output; }
        void Made(string name, int[] shape) { once.Outputs.Add(new GraphValueInfo { Name = name, Shape = shape }); graph.Initializers[name] = shape; }

        // ---- the passes: how far through them this one is, and how many there are, as waves of C / 2 frequencies; all passes together, a row each
        var times = new float[n.Passes * 2 * C];
        for (int pass = 0; pass < n.Passes; pass++)
            for (int i = 0; i < C / 2; i++)
            {
                float turn = 100f * MathF.Exp(i * (-MathF.Log(100f) / (C / 2))), far = turn * ((pass + 1f) / n.Passes), many = turn * ((float)Math.Min(n.Passes, n.MostPasses) / n.MostPasses); int at = pass * 2 * C + i;
                times[at] = MathF.Cos(far); times[at + C / 2] = MathF.Sin(far); times[at + C] = MathF.Cos(many); times[at + C + C / 2] = MathF.Sin(many);
            }
        weights["loop_times"] = times; once.Initializers["loop_times"] = new[] { n.Passes, 2 * C }; weights["loop_one"] = new[] { 1f }; once.Initializers["loop_one"] = new[] { 1 };
        string up = Linear(once, "loop_cond_up", "loop_times", "loop_up", 2 * C, C, bias: true), all = Linear(once, "loop_cond_down", Plain(once, "Mul", "loop_silu", up, Plain(once, "Sigmoid", "loop_sigmoid", up)), "loop_all", C, C, bias: true);
        void Split(string from, string[] to, params long[] sizes) => AddNode(once, "Split", new[] { from }, to, new() { ["axis"] = I(0), ["split"] = MLJson.ToElement(sizes) });
        string last = all; if (n.Passes > 1) { last = "loop_last"; Split(all, new[] { "loop_before", last }, n.Passes - 1, 1); }

        // a vector for each pass, or for the last one alone: prefix(condition), and 1 more where it is a factor
        string[] Factors(string prefix, int width, bool plusOne, bool lastOnly = false)
        {
            int passes = lastOnly ? 1 : n.Passes; string rows = Linear(once, prefix, lastOnly ? last : all, prefix + "_rows", C, width, bias: true); if (plusOne) rows = Plain(once, "Add", prefix + "_from_one", rows, "loop_one");
            var names = Enumerable.Range(0, passes).Select(pass => $"{prefix}_pass_{(lastOnly ? n.Passes - 1 : pass)}").ToArray();
            if (passes == 1) Plain(once, "Identity", names[0], rows); else Split(rows, names, Enumerable.Repeat(1L, passes).ToArray());
            foreach (string name in names) Made(name, new[] { 1, width });
            return names;
        }
        var conditions = new Dictionary<int, (string[] Scale, string[] Shift, string[] Gate, string[]? Adapter)>();
        for (int block = n.Entry; block < n.Pattern.Length; block++)
        {
            string b = $"blk.{block}.loop_"; bool exit = block >= n.Entry + n.Looped;
            conditions[block] = (Factors(b + "gamma", E, true, exit), Factors(b + "beta", E, false, exit), Factors(b + "gate", E, true, exit), n.Rank > 0 ? Factors(b + "adapter_gate", n.Rank, false, exit) : null);
        }

        // ---- a block: one part, with a norm in front of it
        string Block(int slot, int block, int pass, string input)
        {
            string b = $"blk.{block}.", s = $"slot_{slot}_", cur = Norm(b + "attn_norm.weight", input, s + "normed"), gate = "";
            if (conditions.TryGetValue(block, out var c))
            {
                int at = c.Scale.Length == 1 ? 0 : pass; gate = c.Gate[at];
                cur = Plain(graph, "Add", s + "told", Plain(graph, "Mul", s + "scaled", cur, c.Scale[at]), c.Shift[at]);
                if (c.Adapter != null)
                {
                    string narrow = Plain(graph, "Mul", s + "adapter_gated", Linear(graph, b + "loop_adapter_down", cur, s + "adapter_low", E, n.Rank), c.Adapter[at]);
                    cur = Plain(graph, "Add", s + "adapted", cur, Linear(graph, b + "loop_adapter_up", narrow, s + "adapter", n.Rank, E));
                }
            }
            switch (n.Pattern[block])
            {
                case '-':
                    string positive = Plain(graph, "Relu", s + "relu", Linear(graph, b + "ffn_up", cur, s + "up", E, n.Feed));
                    cur = Linear(graph, b + "ffn_down", Plain(graph, "Mul", s + "squared", positive, positive), s + "part", n.Feed, E);
                    break;
                case '*':
                    // no rotary positions: the delta nets before it know the order
                    string q = Rows(Linear(graph, b + "attn_q", cur, s + "q0", E, n.Heads * n.HeadDim), s + "q", n.Heads, n.HeadDim);
                    string k = Rows(Linear(graph, b + "attn_k", cur, s + "k0", E, n.KvHeads * n.HeadDim), s + "k", n.KvHeads, n.HeadDim), v = Rows(Linear(graph, b + "attn_v", cur, s + "v0", E, n.KvHeads * n.HeadDim), s + "v", n.KvHeads, n.HeadDim);
                    AddNode(graph, "FusedAttention", new[] { q, k, v }, new[] { s + "attended" }, new()
                    {
                        ["n_heads"] = I(n.Heads), ["n_kv_heads"] = I(n.KvHeads), ["head_dim"] = I(n.HeadDim), ["causal"] = I(1), ["window"] = I(0), ["kv_offset"] = I(0), ["layer"] = I(n.StoreOf(slot)), ["seq_major_out"] = I(1), ["seq_major_q"] = I(1), ["seq_major_kv"] = I(1),
                    });
                    AddNode(graph, "Reshape", new[] { s + "attended" }, new[] { s + "attended_rows" }, Attrs("shape", new long[] { 1, -1, n.Heads * n.HeadDim }));
                    cur = Linear(graph, b + "attn_output", s + "attended_rows", s + "part", n.Heads * n.HeadDim, E);
                    break;
                default:
                    AddNode(graph, "Concat", new[] { Linear(graph, b + "attn_q", cur, s + "q", E, keys), Linear(graph, b + "attn_k", cur, s + "k", E, n.Steps * keys), Linear(graph, b + "attn_v", cur, s + "v", E, n.Steps * inner) }, new[] { s + "qkv" }, Attrs("axis", -1L));
                    AddNode(graph, "GatedDeltaNet", new[] { s + "qkv", Linear(graph, b + "attn_gate", cur, s + "z", E, inner), Linear(graph, b + "ssm_alpha", cur, s + "fades", E, n.ValueHeads), Linear(graph, b + "ssm_beta", cur, s + "learns", E, n.Steps * n.ValueHeads),
                        Convolution(block), Weight(graph, b + "ssm_a", n.ValueHeads), Weight(graph, b + "ssm_dt.bias", n.ValueHeads), Weight(graph, b + "ssm_norm.weight", inner) }, new[] { s + "net" }, new()
                    {
                        ["num_k_heads"] = I(n.KeyHeads), ["head_k_dim"] = I(n.KeyDim), ["num_v_heads"] = I(n.ValueHeads), ["head_v_dim"] = I(n.ValueDim), ["side_by_side"] = I(n.ValueHeads / n.KeyHeads), ["steps"] = I(n.Steps),
                        ["norm_groups"] = I(n.KeyHeads), ["epsilon"] = MLJson.ToElement(n.Epsilon), ["key_epsilon"] = MLJson.ToElement(1e-6f), ["layer"] = I(slot),
                    });
                    cur = Linear(graph, b + "ssm_out", s + "net", s + "part", inner, E);
                    break;
            }
            if (gate.Length > 0) cur = Plain(graph, "Mul", s + "gated", cur, gate);
            return Plain(graph, "Add", s + "out", input, cur);
        }

        // the file's convolution has the rows of v first, then k, then q; the scan takes q, k, v
        string Convolution(int block)
        {
            string name = $"blk.{block}.ssm_conv1d.weight", ours = $"blk.{block}.ssm_conv1d_qkv"; if (graph.Initializers.ContainsKey(ours)) return ours;
            int channels = n.Steps * inner + (n.Steps + 1) * keys; Weight(once, name, n.Taps, channels); once.Initializers[name] = new[] { channels, n.Taps };        // as it lies in memory
            string[] parts = { ours + "_v", ours + "_k", ours + "_q" }; Split(name, parts, n.Steps * inner, n.Steps * keys, keys);
            AddNode(once, "Concat", new[] { parts[2], parts[1], parts[0] }, new[] { ours }, Attrs("axis", 0L)); Made(ours, new[] { channels, n.Taps });
            return ours;
        }

        // ---- the model
        graph.Outputs.Add(new GraphValueInfo { Name = "logits", Shape = new[] { 1, -1, (int)model.VocabSize } }); graph.Inputs.Add(new GraphValueInfo { Name = "input_ids", Shape = new[] { 1, -1 } });
        Need("token_embd.weight", E, model.VocabSize); var table = FindTensor(model, "token_embd.weight")!; ExtractWeight(model, table, weights, quantizedBytes, gatherTable: true); graph.Initializers[table.Name] = table.Shape.Reverse().ToArray();
        if (FindTensor(model, "output.weight") == null) throw new NotSupportedException($"{model.Architecture}: a file without output.weight (the embeddings in its place) is not built");
        string h = Plain(graph, "Gather", "embed_out", table.Name, "input_ids"); int next = 0;
        for (int block = 0; block < n.Entry; block++) h = Block(next++, block, 0, h);

        string first = h, state = h;
        Plain(once, "Softplus", "state_step", Weight(once, "state_alpha.weight", E)); Made("state_step", new[] { E });
        var leave = Factors("loop_exit_gate", E, false); string[] entryScale = Factors("loop_entry_gamma", E, true), entryShift = Factors("loop_entry_beta", E, false), mixed = n.Mixes ? Factors("loop_input_mix", E, false) : Array.Empty<string>();
        if (n.Passes == 1) Weight(graph, "loop_entry_norm.weight", E);      // only from the second pass on: named here so that it does not count as a part that is not built
        for (int pass = 0; pass < n.Passes; pass++)
        {
            string p = $"pass_{pass}_", entered = Plain(graph, "Add", p + "input", state, first), cur = entered;
            if (pass > 0)
            {
                cur = Plain(graph, "Add", p + "told", Plain(graph, "Mul", p + "scaled", Norm("loop_entry_norm.weight", cur, p + "normed"), entryScale[pass]), entryShift[pass]);
                if (n.Mixes) cur = Plain(graph, "Add", p + "mixed", cur, Plain(graph, "Mul", p + "first", first, mixed[pass]));
            }
            for (int i = 0; i < n.Looped; i++) cur = Block(next++, n.Entry + i, pass, cur);
            // state += (cur - state) * step * gate; the gate of the first pass is one more
            string step = Plain(graph, "Mul", p + "step", Plain(graph, "Sigmoid", p + "update", Linear(graph, "state_update", entered, p + "update0", E, E, bias: true)), "state_step");
            string change = Plain(graph, "Mul", p + "change", step, Plain(graph, "Sub", p + "difference", cur, state)), gate = leave[pass];
            if (pass == 0) { gate = "loop_exit_first"; Plain(once, "Add", gate, leave[0], "loop_one"); Made(gate, vector); }
            state = Plain(graph, "Add", p + "state", state, Plain(graph, "Mul", p + "kept", change, gate));
        }
        h = state;
        for (int block = n.Entry + n.Looped; block < n.Pattern.Length; block++) h = Block(next++, block, n.Passes - 1, h);

        // ---- the logits, of the last position only when that is all the caller wants
        if (lastPosition)
        {
            AddNode(graph, "Slice", new[] { h }, new[] { "last_token_hidden" }, new() { ["starts"] = MLJson.ToElement(new long[] { -1 }), ["ends"] = MLJson.ToElement(new long[] { int.MaxValue }), ["axes"] = MLJson.ToElement(new long[] { 1 }), ["steps"] = MLJson.ToElement(new long[] { 1 }) });
            h = "last_token_hidden";
        }
        Linear(graph, "output", Norm("output_norm.weight", h, "final_norm_out"), "logits", E, model.VocabSize);
    }
}
