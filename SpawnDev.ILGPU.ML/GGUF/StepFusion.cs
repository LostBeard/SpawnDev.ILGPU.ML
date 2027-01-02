using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Joins the small steps of a block that <see cref="GGUFGraphBuilder"/> writes one by one, before the graph is compiled: a one-row launch costs more than its few thousand values. Only steps whose
/// value between them nobody else reads (and which is no output of the graph) are joined:
/// <list type="bullet">
/// <item>Gelu, then Mul with the other half: GeGLU.</item>
/// <item>RMSNormalization, then Add to the residual, then (Gemma 4) Mul with the block's one factor, then the next RMSNormalization: RMSNormAdd.</item>
/// <item>Add, then RMSNormalization: AddRMSNorm.</item>
/// <item>The RoPE of a block's queries and of its keys: RoPEPair.</item>
/// <item>The products of one input with several matrices (q, k and v; gate and up; the four of a delta net layer): MatMulGroup with one_row, one launch for a token.</item>
/// <item>A gate and an up product and their activation (GeGLU, SwiGLU): GatedMatMul, where a prompt computes the three in one launch.</item>
/// <item>Gemma 4's product down to its per-layer width, the block's part of the per-layer row and their GeGLU: DenseGate; for a matrix that is not joined so, the GeGLU reads its part of the table itself.</item>
/// <item>A head's query and gate projected side by side (Qwen3.5, Qwen4): the query's norm reads the first halves itself (NormFirstHalf), the gate's sigmoid and its product the second ones (GateSecondHalf); no Split.</item>
/// <item>The norms of a block's queries and keys and their turn: NormTurnPair, one launch for a token.</item>
/// </list>
/// Env GGUF_STEP_FUSION=0 or <see cref="Enabled"/> is the A/B.
/// </summary>
public static class StepFusion
{
    /// <summary>On by default; read when a session is made.</summary>
    public static bool Enabled = Environment.GetEnvironmentVariable("GGUF_STEP_FUSION") != "0";
    /// <summary>Whether a head's query and gate stay side by side; env GGUF_HALVES=0 is the A/B.</summary>
    internal static bool Halves = Environment.GetEnvironmentVariable("GGUF_HALVES") != "0";

    /// <summary>Joins what can be joined; returns how many steps are gone. <paramref name="weights"/>: the values of the small constants. <paramref name="oneLaunch"/>: the type of a matrix that may be
    /// multiplied in one launch with others of its type and input; null: this one may not. <paramref name="gated"/>: the same for a gate and an up matrix with their activation.
    /// <paramref name="mixed"/>: the type of a matrix that may be multiplied in one launch with others of other types.
    /// <paramref name="dense"/>: whether a matrix may be joined with the gelu and the part of a table behind it. <paramref name="parts"/>: a GeGLU reads its part of a table itself (attribute start), without the Slice.
    /// <paramref name="normTurns"/>: the norms of queries and keys join their turn.</summary>
    public static int Apply(ModelGraph graph, IReadOnlyDictionary<string, float[]> weights, bool normAdd = true, Func<string, GGMLType?>? oneLaunch = null, Func<string, GGMLType?>? gated = null, Func<string, bool>? dense = null, Func<string, GGMLType?>? mixed = null, bool parts = false, bool normTurns = false)
    {
        var nodes = graph.Nodes; int before = nodes.Count;
        var readers = new Dictionary<string, List<GraphNode>>();
        foreach (var n in nodes) foreach (string i in n.Inputs) { if (!readers.TryGetValue(i, out var l)) readers[i] = l = new(); l.Add(n); }
        var outputs = graph.Outputs.Select(o => o.Name).ToHashSet();
        var gone = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance); var instead = new Dictionary<GraphNode, GraphNode>(ReferenceEqualityComparer.Instance);

        GraphNode? Only(string name) => !outputs.Contains(name) && readers.TryGetValue(name, out var l) && l.Count == 1 && !gone.Contains(l[0]) && !instead.ContainsKey(l[0]) ? l[0] : null;
        bool Made(string name) => !graph.Initializers.ContainsKey(name);
        static float Number(GraphNode n, string name, float otherwise) => n.Attributes != null && n.Attributes.TryGetValue(name, out var v) ? v.GetSingle() : otherwise;
        static bool OverTheRow(GraphNode n) => n.OpType == "RMSNormalization" && (n.Attributes == null || !n.Attributes.TryGetValue("axis", out var a) || a.GetInt32() == -1);
        static bool Whole(GraphNode n) => OverTheRow(n) && n.Inputs.Count == 2 && (n.Attributes == null || !n.Attributes.TryGetValue("groups", out var g) || g.GetInt32() == 1);
        // a plain turn: no table of angles, no factors for long contexts, no change of the turned part's length alone
        static bool Turns(GraphNode n) => n.Attributes != null && (n.Inputs.Count == 1 || n.Inputs.Count == 2 && n.Inputs[1] != "") && !n.Attributes.ContainsKey("magnitude") && !n.Attributes.ContainsKey("long_after") && !n.Attributes.ContainsKey("apart");
        static bool SameTurn(GraphNode a, GraphNode b) => a.Inputs.Skip(1).SequenceEqual(b.Inputs.Skip(1)) && new[] { "rope_base", "rotary_dim", "interleaved", "kv_offset", "stretch", "stretch_every" }.All(name => Text(a, name) == Text(b, name));
        static string? Text(GraphNode n, string name) => n.Attributes!.TryGetValue(name, out var v) ? v.GetRawText() : null;
        GraphNode? NextNorm(string name, Func<GraphNode, bool> fits) => readers.TryGetValue(name, out var l) ? l.FirstOrDefault(n => fits(n) && n.Inputs[0] == name && !gone.Contains(n) && !instead.ContainsKey(n)) : null;

        foreach (var n in nodes)
        {
            if (gone.Contains(n) || instead.ContainsKey(n)) continue;
            if (n.OpType == "Gelu" && Only(n.Outputs[0]) is { OpType: "Mul" } times)
            {
                string other = times.Inputs[0] == n.Outputs[0] ? times.Inputs[1] : times.Inputs[0]; if (!Made(other) || other == n.Inputs[0]) continue;
                instead[times] = new GraphNode { OpType = "GeGLU", Inputs = { n.Inputs[0], other }, Outputs = { times.Outputs[0] }, Attributes = n.Attributes }; gone.Add(n);
            }
            else if (normAdd && Whole(n) && Only(n.Outputs[0]) is { OpType: "Add" } add)
            {
                string r = add.Inputs[0] == n.Outputs[0] ? add.Inputs[1] : add.Inputs[0]; if (!Made(r) || r == n.Inputs[0]) continue;
                string sum = add.Outputs[0]; var attributes = new Dictionary<string, JsonElement> { ["epsilon"] = MLJson.ToElement(Number(n, "epsilon", 1e-6f)) };
                if (Only(sum) is { OpType: "Mul" } scaled && scaled.Inputs[0] == sum && weights.TryGetValue(scaled.Inputs[1], out var factor) && factor.Length == 1 && !Made(scaled.Inputs[1]))
                {
                    attributes["scale"] = MLJson.ToElement(factor[0]); sum = scaled.Outputs[0]; gone.Add(scaled);
                }
                var joined = new GraphNode { OpType = "RMSNormAdd", Inputs = { n.Inputs[0], n.Inputs[1], r }, Outputs = { sum }, Attributes = attributes };
                if (NextNorm(sum, Whole) is { } next && next.Inputs[1] != n.Inputs[1])
                {
                    attributes["epsilon2"] = MLJson.ToElement(Number(next, "epsilon", 1e-6f)); joined.Inputs.Add(next.Inputs[1]); joined.Outputs.Add(next.Outputs[0]); gone.Add(next);
                }
                instead[add] = joined; gone.Add(n);
            }
        }
        foreach (var n in nodes)
            if (n.OpType == "Add" && !gone.Contains(n) && !instead.ContainsKey(n) && n.Inputs[0] != n.Inputs[1] && Made(n.Inputs[0]) && Made(n.Inputs[1]) && NextNorm(n.Outputs[0], k => OverTheRow(k) && k.Inputs.Count == 2) is { } norm)
            {
                instead[n] = new GraphNode { OpType = "AddRMSNorm", Inputs = { n.Inputs[0], n.Inputs[1], norm.Inputs[1] }, Outputs = { n.Outputs[0], norm.Outputs[0] }, Attributes = norm.Attributes }; gone.Add(norm);
            }
        var place = new Dictionary<GraphNode, int>(ReferenceEqualityComparer.Instance); for (int i = 0; i < nodes.Count; i++) place[nodes[i]] = i;
        foreach (var attention in nodes)
        {
            // the attention reads both; the pair stands where the second of them stood, so nobody may read the first one before that
            if (attention.OpType != "FusedAttention" || attention.Inputs.Count < 2 || nodes.Find(n => n.Outputs.Contains(attention.Inputs[0])) is not { OpType: "RoPE" } q || nodes.Find(n => n.Outputs.Contains(attention.Inputs[1])) is not { OpType: "RoPE" } k || ReferenceEquals(q, k)) continue;
            if (gone.Contains(q) || gone.Contains(k) || instead.ContainsKey(q) || instead.ContainsKey(k) || !Turns(q) || !Turns(k) || !SameTurn(q, k)) continue;
            var (first, second) = place[q] < place[k] ? (q, k) : (k, q); if (outputs.Contains(first.Outputs[0]) || readers[first.Outputs[0]].Any(r => place[r] < place[second])) continue;
            var attributes = new Dictionary<string, JsonElement>(q.Attributes!); if (k.Attributes!.TryGetValue("rows_per_position", out var heads)) attributes["rows_per_position_k"] = heads;
            var pair = new GraphNode { OpType = "RoPEPair", Inputs = { q.Inputs[0], k.Inputs[0] }, Outputs = { q.Outputs[0], k.Outputs[0] }, Attributes = attributes }; if (q.Inputs.Count == 2) pair.Inputs.Add(q.Inputs[1]);
            instead[second] = pair; gone.Add(first);
        }
        // matrices of different types that read one input (the four of a delta net layer); those of one type are left to the next step
        if (mixed != null)
            foreach (var some in nodes.Where(n => n.OpType == "MatMul" && n.Inputs.Count == 2 && n.Outputs.Count == 1 && !gone.Contains(n) && !instead.ContainsKey(n) && Made(n.Inputs[0]) && graph.Initializers.TryGetValue(n.Inputs[1], out var size) && size.Length == 2 && mixed(n.Inputs[1]) is { } type && (type != GGMLType.Q8_0 || size[1] % 4 == 0))
                         .GroupBy(n => (n.Inputs[0], graph.Initializers[n.Inputs[1]][0])).Select(g => g.ToArray()).Where(g => g.Length is >= 2 and <= 4 && g.Select(n => mixed(n.Inputs[1])).Distinct().Count() > 1).ToList())
                Join(some);
        void Join(GraphNode[] some)
        {
            // where the first of them stood: they need nothing but the input
            var joined = new GraphNode { OpType = "MatMulGroup", Inputs = { some[0].Inputs[0] }, Attributes = new Dictionary<string, JsonElement> { ["one_row"] = MLJson.ToElement(1) } };
            foreach (var n in some) { joined.Inputs.Add(n.Inputs[1]); joined.Outputs.Add(n.Outputs[0]); }
            instead[some[0]] = joined; foreach (var n in some.Skip(1)) gone.Add(n);
        }
        if (oneLaunch != null)
            foreach (var same in nodes.Where(n => n.OpType == "MatMul" && n.Inputs.Count == 2 && n.Outputs.Count == 1 && !gone.Contains(n) && !instead.ContainsKey(n) && Made(n.Inputs[0]) && graph.Initializers.TryGetValue(n.Inputs[1], out var size) && size.Length == 2 && oneLaunch(n.Inputs[1]) != null)
                         .GroupBy(n => (n.Inputs[0], graph.Initializers[n.Inputs[1]][0], oneLaunch(n.Inputs[1]))).ToList())
                foreach (var some in same.Chunk(3))
                    if (some.Length > 1) Join(some);
        if (gone.Count > 0) graph.Nodes = nodes.Where(n => !gone.Contains(n)).Select(n => instead.GetValueOrDefault(n, n)).ToList();
        if (gated != null) JoinGates(graph, outputs, gated);
        if (dense != null) JoinTables(graph, outputs, dense);
        if (parts) JoinParts(graph, outputs);
        if (Halves) JoinHalves(graph, outputs);
        if (normTurns) JoinNormTurns(graph, outputs);
        return before - graph.Nodes.Count;
    }

    // where the turn stood: what the norms read is older than both
    private static void JoinNormTurns(ModelGraph graph, HashSet<string> outputs)
    {
        var maker = new Dictionary<string, GraphNode>(); var reads = new Dictionary<string, int>(); var gone = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance); var instead = new Dictionary<GraphNode, GraphNode>(ReferenceEqualityComparer.Instance);
        foreach (var n in graph.Nodes) { foreach (string o in n.Outputs) maker[o] = n; foreach (string i in n.Inputs) reads[i] = reads.GetValueOrDefault(i) + 1; }
        static int Whole(GraphNode n, string name, int otherwise) => n.Attributes != null && n.Attributes.TryGetValue(name, out var v) ? v.GetInt32() : otherwise;
        static float Epsilon(GraphNode n) => n.Attributes != null && n.Attributes.TryGetValue("epsilon", out var v) ? v.GetSingle() : 1e-6f;
        GraphNode? Norm(string name, bool half) => !outputs.Contains(name) && reads.GetValueOrDefault(name) == 1 && maker.TryGetValue(name, out var n) && n.Inputs.Count == 2 && n.Outputs.Count == 1 && graph.Initializers.TryGetValue(n.Inputs[1], out var w) && w.Length == 1
            && (n.OpType == "RMSNormalization" && Whole(n, "axis", -1) == -1 && Whole(n, "groups", 1) == 1 || half && n.OpType == "NormFirstHalf") ? n : null;
        foreach (var turn in graph.Nodes)
        {
            if (turn.OpType != "RoPEPair" || turn.Inputs[0] == turn.Inputs[1] || Norm(turn.Inputs[0], true) is not { } q || Norm(turn.Inputs[1], false) is not { } k) continue;
            var attributes = new Dictionary<string, JsonElement>(turn.Attributes!) { ["epsilon"] = MLJson.ToElement(Epsilon(q)), ["epsilon_k"] = MLJson.ToElement(Epsilon(k)), ["q_pairs"] = MLJson.ToElement(q.OpType == "NormFirstHalf" ? 1 : 0) };
            var joined = new GraphNode { OpType = "NormTurnPair", Inputs = { q.Inputs[0], q.Inputs[1], k.Inputs[0], k.Inputs[1] }, Outputs = { turn.Outputs[0], turn.Outputs[1] }, Attributes = attributes }; if (turn.Inputs.Count > 2) joined.Inputs.Add(turn.Inputs[2]);
            instead[turn] = joined; gone.Add(q); gone.Add(k);
        }
        if (gone.Count > 0) graph.Nodes = graph.Nodes.Where(n => !gone.Contains(n)).Select(n => instead.GetValueOrDefault(n, n)).ToList();
    }

    // [.., heads, query | gate]: both halves are read where they lie, or the Split stays
    private static void JoinHalves(ModelGraph graph, HashSet<string> outputs)
    {
        var readers = new Dictionary<string, List<GraphNode>>(); var gone = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance); var instead = new Dictionary<GraphNode, GraphNode>(ReferenceEqualityComparer.Instance);
        foreach (var n in graph.Nodes) foreach (string i in n.Inputs) { if (!readers.TryGetValue(i, out var l)) readers[i] = l = new(); l.Add(n); }
        GraphNode? Only(string name, string op) => !outputs.Contains(name) && readers.TryGetValue(name, out var l) && l.Count == 1 && l[0].OpType == op ? l[0] : null;
        static long[]? List(GraphNode n, string name) => n.Attributes != null && n.Attributes.TryGetValue(name, out var v) && v.ValueKind == JsonValueKind.Array ? v.EnumerateArray().Select(e => e.GetInt64()).ToArray() : null;
        static int Whole(GraphNode n, string name, int otherwise) => n.Attributes != null && n.Attributes.TryGetValue(name, out var v) ? v.GetInt32() : otherwise;
        foreach (var split in graph.Nodes)
        {
            if (split.OpType != "Split" || split.Outputs.Count != 2 || split.Inputs.Count != 1 || Whole(split, "axis", 0) != 3 || List(split, "split") is not { Length: 2 } sizes || sizes[0] != sizes[1] || sizes[0] < 1) continue;
            if (graph.Nodes.Find(n => n.Outputs.Contains(split.Inputs[0])) is not { OpType: "Reshape" } shaped || List(shaped, "shape") is not { Length: 4 } four || four[2] < 1 || four[3] != 2 * sizes[0]) continue;
            long width = four[2] * sizes[0]; bool Flat(GraphNode n) => n.Inputs.Count == 1 && List(n, "shape") is { Length: 3 } s && s[0] == 1 && s[1] == -1 && s[2] == width;
            if (Only(split.Outputs[0], "Reshape") is not { } flat || !Flat(flat) || Only(flat.Outputs[0], "Reshape") is not { } heads || heads.Inputs.Count != 1 || List(heads, "shape") is not { Length: 4 } back || back[0] != 1 || back[1] != -1 || back[2] != four[2] || back[3] != sizes[0]) continue;
            if (Only(heads.Outputs[0], "RMSNormalization") is not { Inputs.Count: 2 } norm || norm.Inputs[0] != heads.Outputs[0] || Whole(norm, "axis", -1) != -1 || Whole(norm, "groups", 1) != 1 || !graph.Initializers.TryGetValue(norm.Inputs[1], out var weights) || weights.Aggregate(1L, (a, b) => a * b) != sizes[0]) continue;
            if (Only(split.Outputs[1], "Reshape") is not { } gate || !Flat(gate) || Only(gate.Outputs[0], "Sigmoid") is not { } sigmoid || Only(sigmoid.Outputs[0], "Mul") is not { } times) continue;
            string other = times.Inputs[0] == sigmoid.Outputs[0] ? times.Inputs[1] : times.Inputs[0]; if (other == sigmoid.Outputs[0] || graph.Nodes.Find(n => n.Outputs.Contains(other)) is not { OpType: "Reshape" } merged || !Flat(merged)) continue;
            instead[norm] = new GraphNode { OpType = "NormFirstHalf", Inputs = { split.Inputs[0], norm.Inputs[1] }, Outputs = { norm.Outputs[0] }, Attributes = norm.Attributes };
            instead[times] = new GraphNode { OpType = "GateSecondHalf", Inputs = { other, split.Inputs[0] }, Outputs = { times.Outputs[0] } };
            foreach (var n in new[] { split, flat, heads, gate, sigmoid }) gone.Add(n);
        }
        if (gone.Count > 0) graph.Nodes = graph.Nodes.Where(n => !gone.Contains(n)).Select(n => instead.GetValueOrDefault(n, n)).ToList();
    }

    // where the GeGLU stood: the row and the table are older than the product and the slice
    private static void JoinTables(ModelGraph graph, HashSet<string> outputs, Func<string, bool> dense)
    {
        var maker = new Dictionary<string, GraphNode>(); var reads = new Dictionary<string, int>(); var gone = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance); var instead = new Dictionary<GraphNode, GraphNode>(ReferenceEqualityComparer.Instance);
        foreach (var n in graph.Nodes) { foreach (string o in n.Outputs) maker[o] = n; foreach (string i in n.Inputs) reads[i] = reads.GetValueOrDefault(i) + 1; }
        GraphNode? Maker(string name, string op) => !outputs.Contains(name) && reads.GetValueOrDefault(name) == 1 && maker.TryGetValue(name, out var n) && n.OpType == op ? n : null;
        static long? One(GraphNode n, string name) => n.Attributes != null && n.Attributes.TryGetValue(name, out var v) && v.ValueKind == JsonValueKind.Array && v.GetArrayLength() == 1 ? v[0].GetInt64() : null;
        foreach (var act in graph.Nodes)
        {
            if (act.OpType != "GeGLU" || act.Inputs.Count != 2 || Maker(act.Inputs[0], "MatMul") is not { Inputs.Count: 2 } product || Maker(act.Inputs[1], "Slice") is not { Inputs.Count: 1 } part) continue;
            if (graph.Initializers.ContainsKey(product.Inputs[0]) || !graph.Initializers.TryGetValue(product.Inputs[1], out var size) || size.Length != 2 || !dense(product.Inputs[1])) continue;
            if (One(part, "axes") != 2 || One(part, "steps") != 1 || One(part, "starts") is not { } start || start < 0 || One(part, "ends") != start + size[1]) continue;
            var attributes = new Dictionary<string, JsonElement> { ["start"] = MLJson.ToElement(start), ["approximate"] = MLJson.ToElement(act.Attributes != null && act.Attributes.TryGetValue("approximate", out var how) ? how.GetString() ?? "none" : "none") };
            instead[act] = new GraphNode { OpType = "DenseGate", Inputs = { product.Inputs[0], product.Inputs[1], part.Inputs[0] }, Outputs = { act.Outputs[0] }, Attributes = attributes }; gone.Add(product); gone.Add(part);
        }
        if (gone.Count > 0) graph.Nodes = graph.Nodes.Where(n => !gone.Contains(n)).Select(n => instead.GetValueOrDefault(n, n)).ToList();
    }

    // gelu(a) * table[.., start ..]: the table is older than its part
    private static void JoinParts(ModelGraph graph, HashSet<string> outputs)
    {
        var maker = new Dictionary<string, GraphNode>(); var reads = new Dictionary<string, int>(); var gone = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance);
        foreach (var n in graph.Nodes) { foreach (string o in n.Outputs) maker[o] = n; foreach (string i in n.Inputs) reads[i] = reads.GetValueOrDefault(i) + 1; }
        static long? One(GraphNode n, string name) => n.Attributes != null && n.Attributes.TryGetValue(name, out var v) && v.ValueKind == JsonValueKind.Array && v.GetArrayLength() == 1 ? v[0].GetInt64() : null;
        foreach (var act in graph.Nodes)
        {
            if (act.OpType != "GeGLU" || act.Inputs.Count != 2 || outputs.Contains(act.Inputs[1]) || reads.GetValueOrDefault(act.Inputs[1]) != 1 || !maker.TryGetValue(act.Inputs[1], out var part) || part.OpType != "Slice" || part.Inputs.Count != 1 || act.Attributes?.ContainsKey("start") == true) continue;
            if (One(part, "axes") != 2 || One(part, "steps") != 1 || One(part, "starts") is not { } start || start < 0 || One(part, "ends") is not { } end || end <= start || end > int.MaxValue) continue;
            var attributes = act.Attributes == null ? new Dictionary<string, JsonElement>() : new Dictionary<string, JsonElement>(act.Attributes); attributes["start"] = MLJson.ToElement(start); attributes["width"] = MLJson.ToElement(end - start);
            act.Attributes = attributes; act.Inputs[1] = part.Inputs[0]; gone.Add(part);
        }
        if (gone.Count > 0) graph.Nodes = graph.Nodes.Where(n => !gone.Contains(n)).ToList();
    }

    // where the activation stood: the products need nothing but the input, which is older than both
    private static void JoinGates(ModelGraph graph, HashSet<string> outputs, Func<string, GGMLType?> gated)
    {
        var maker = new Dictionary<string, GraphNode>(); var reads = new Dictionary<string, int>(); var gone = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance); var instead = new Dictionary<GraphNode, GraphNode>(ReferenceEqualityComparer.Instance);
        foreach (var n in graph.Nodes) { foreach (string o in n.Outputs) maker[o] = n; foreach (string i in n.Inputs) reads[i] = reads.GetValueOrDefault(i) + 1; }
        // the matrix a value is the product of, and the row it was multiplied with
        (string X, string W, GraphNode Node)? Product(string name)
        {
            if (outputs.Contains(name) || reads.GetValueOrDefault(name) != 1 || !maker.TryGetValue(name, out var n)) return null;
            if (n.OpType == "MatMul" && n.Inputs.Count == 2) return (n.Inputs[0], n.Inputs[1], n);
            return n.OpType == "MatMulGroup" && n.Outputs.Count == 2 && n.Attributes != null && n.Attributes.ContainsKey("one_row") ? (n.Inputs[0], n.Inputs[1 + n.Outputs.IndexOf(name)], n) : null;
        }
        foreach (var act in graph.Nodes)
        {
            string? kind = act.OpType switch
            {
                "SwiGLU" when act.Attributes == null || !act.Attributes.TryGetValue("alpha", out var alpha) || alpha.GetSingle() == 1f => "silu",
                "GeGLU" when act.Inputs.Count == 2 => act.Attributes != null && act.Attributes.TryGetValue("approximate", out var how) && how.GetString() == "tanh" ? "gelu_tanh" : "gelu", _ => null
            };
            if (kind == null || act.Inputs.Count != 2 || act.Inputs[0] == act.Inputs[1] || Product(act.Inputs[0]) is not { } g || Product(act.Inputs[1]) is not { } u || g.X != u.X || g.W == u.W) continue;
            if (g.Node.OpType != u.Node.OpType || gated(g.W) is not { } type || gated(u.W) != type || !graph.Initializers.TryGetValue(g.W, out var a) || !graph.Initializers.TryGetValue(u.W, out var b) || !a.SequenceEqual(b)) continue;
            instead[act] = new GraphNode { OpType = "GatedMatMul", Inputs = { g.X, g.W, u.W }, Outputs = { act.Outputs[0] }, Attributes = new Dictionary<string, JsonElement> { ["activation"] = MLJson.ToElement(kind) } }; gone.Add(g.Node); gone.Add(u.Node);
        }
        if (gone.Count > 0) graph.Nodes = graph.Nodes.Where(n => !gone.Contains(n)).Select(n => instead.GetValueOrDefault(n, n)).ToList();
    }
}
