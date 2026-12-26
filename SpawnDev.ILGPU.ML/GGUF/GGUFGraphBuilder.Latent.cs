using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Latent attention (DeepSeek 2 and 3, GLM-4.7-Flash, GigaChat 3, and every fourth block of Ling 3 and Kimi Linear): a token leaves one row for all heads, its keys and values pressed into few numbers and a small part of the key that turns with the position. Each head spreads its query over
// the pressed key with a matrix of its own, and what it reads over its values with another one. In Kimi Linear nothing turns, and Ling 3 has a gate for each head. llama.cpp: src/models/deepseek2.cpp, bailingmoe3.cpp, kimi-linear.cpp.
public static partial class GGUFGraphBuilder
{
    /// <summary>True for a model whose keys hold its values, so that a K/V store needs one row for a token instead of two (<see cref="Kernels.GGUFDecodeKVCache.ForModel"/>).</summary>
    public static bool ValuesAreKeys(GGUFModel model) => Enumerable.Range(0, TrunkLayerCount(model)).Any(layer => HasLatentKeys(model, layer));

    private static bool HasLatentKeys(GGUFModel model, int layer) => FindTensor(model, $"blk.{layer}.attn_kv_a_mqa.weight") != null;

    // the sizes of a block: a head's query and value, the pressed part of the key, and the part that turns
    private static (int Query, int Value, int Pressed, int Turned) LatentSizes(GGUFModel model, int layer)
    {
        string a = model.Architecture; int Number(string key) => (int)Math.Clamp(model.GetMetadataInt($"{a}.{key}", 0), 0, 1 << 20);
        int query = Number("attention.key_length_mla"), value = Number("attention.value_length_mla"), pressed = Number("attention.kv_lora_rank"), turned = Number("rope.dimension_count");
        if (FindTensor(model, $"blk.{layer}.attn_kv_b.weight") != null) throw new NotSupportedException($"{a}: a file from before May 2025, with attn_kv_b in one piece; newer files of the model have attn_k_b and attn_v_b");
        if (pressed <= 0 || turned <= 0 || turned % 2 != 0 || query <= turned || value <= 0) throw new InvalidDataException($"GGUF: {a} with {query} values in a query, {value} in a value, {pressed} in the pressed row and {turned} that turn");
        return (query, value, pressed, turned);
    }

    // the file of a model that sees: its text turns the two halves of a key against each other instead of neighbours
    private static bool HasRopeSections(GGUFModel model) => model.GetMetadataIntArray($"{model.Architecture}.rope.dimension_sections") is { Length: > 1 } parts && parts[0] > 0 && parts[1] > 0;

    // what the K/V store and the attention kernel see: one head for keys and values, as wide as the pressed row and the turned part
    private static LayerAttnConfig LatentConfig(GGUFModel model, int layer)
    {
        var (_, _, pressed, turned) = LatentSizes(model, layer); string a = model.Architecture;
        return new LayerAttnConfig(true, 0, model.GetMetadataFloat($"{a}.rope.freq_base", 10000f), turned, 1, pressed + turned);
    }

    // The scores' factor. YaRN's lengthening is in it, and not in what is turned, unless the file has no yarn_log_multiplier (its converter writes a tenth of the configuration's mscale_all_dim).
    private static float LatentScale(GGUFModel model, int query, float magnitude)
    {
        string a = model.Architecture; if (a != "deepseek2") return 1f / MathF.Sqrt(query);
        float factor = model.GetMetadataString($"{a}.rope.scaling.type") == "yarn" ? model.GetMetadataFloat($"{a}.rope.scaling.factor", 1f) : 1f;
        float longer = magnitude * (1f + (factor > 1f ? model.GetMetadataFloat($"{a}.rope.scaling.yarn_log_multiplier", 0f) * MathF.Log(factor) : 0f)); return longer * longer / MathF.Sqrt(query);
    }

    private static string AddLatentAttention(GGUFModel model, ModelGraph graph, Dictionary<string, float[]> weights, int layer, string input, int heads, int width,
        Dictionary<string, GGUFQuantizedWeight> quantized, HashSet<string> transpose, Dictionary<string, GGUFLowPWeight> lowP)
    {
        string p = $"blk.{layer}"; var (query, value, pressed, turned) = LatentSizes(model, layer); var cfg = LatentConfig(model, layer); int straight = query - turned, key = pressed + turned;
        GGUFTensorInfo Need(string name, params long[] shape) => NeedTensor(model, $"{p}.{name}.weight", shape);
        void Linear(string name, string from, string to, long k, long n) { Need(name, k, n); AddLinear(graph, model, weights, $"{p}.{name}", from, to, quantized, transpose, lowP); }
        void OfHeads(string name, string from, string to, int k, int n)
        {
            var t = Need(name, k, n, heads); ExtractWeight(model, t, weights, quantized, transpose); graph.Initializers[t.Name] = t.Shape;
            AddNode(graph, "HeadLinear", new[] { from, t.Name }, new[] { to }, new Dictionary<string, JsonElement> { ["heads"] = MLJson.ToElement((long)heads), ["out"] = MLJson.ToElement((long)n) });
        }
        void Shape(string from, string to, params long[] shape) => AddNode(graph, "Reshape", new[] { from }, new[] { to }, Attrs("shape", shape));
        void Split(string from, string first, string second, int a, int b) => AddNode(graph, "Split", new[] { from }, new[] { first, second }, new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(3L), ["split"] = MLJson.ToElement(new long[] { a, b }) });

        bool turns = !GgufKindRules.Of(model).NeverTurns, pairs = UsesNormRope(model.Architecture.ToLowerInvariant()) && !(model.Architecture == "bailingmoe3" && HasRopeSections(model));
        var (factors, magnitude) = turns ? RopeScaling(model, cfg) : (null, 1f); string? table = null;
        if (factors != null) { table = $"rope_scaling_{cfg.RopeBase:R}_{turned}"; weights[table] = factors; graph.Initializers[table] = new[] { factors.Length }; }
        string Turn(string from, string to, int rows)
        {
            if (!turns) return from;
            var attrs = new Dictionary<string, JsonElement>
            {
                ["rope_base"] = MLJson.ToElement(cfg.RopeBase), ["rotary_dim"] = MLJson.ToElement((long)turned), ["rows_per_position"] = MLJson.ToElement((long)rows), ["kv_offset"] = MLJson.ToElement(0L),
                ["interleaved"] = MLJson.ToElement(pairs ? 1L : 0L),
            };
            if (magnitude != 1f) attrs["magnitude"] = MLJson.ToElement(magnitude);
            AddNode(graph, "RoPE", table != null ? new[] { from, table } : new[] { from }, new[] { to }, attrs); return to;
        }

        // 1. The queries, for each head: the straight part spread over the pressed key, the other one turned
        string q = $"{p}_q";
        if (FindTensor(model, $"{p}.attn_q_a.weight") is { } narrow)
        {
            int rank = (int)Math.Min(narrow.Dimensions[^1], 1 << 20); Linear("attn_q_a", input, $"{q}_low", width, rank); AddNorm(graph, model, weights, $"{p}.attn_q_a_norm", $"{q}_low", $"{q}_low_norm", rank, useRMSNorm: true);
            Linear("attn_q_b", $"{q}_low_norm", q, rank, (long)heads * query);
        }
        else Linear("attn_q", input, q, width, (long)heads * query);
        Shape(q, $"{q}_4d", 1, -1, heads, query); Split($"{q}_4d", $"{q}_straight", $"{q}_turning", straight, turned);
        OfHeads("attn_k_b", $"{q}_straight", $"{q}_spread", straight, pressed);
        AddNode(graph, "Concat", new[] { $"{q}_spread", Turn($"{q}_turning", $"{q}_turned", heads) }, new[] { $"{q}_all" }, Attrs("axis", 3L));

        // 2. One key for all heads, which holds the value
        string k = $"{p}_k"; Linear("attn_kv_a_mqa", input, k, width, key); Shape(k, $"{k}_4d", 1, -1, 1, key); Split($"{k}_4d", $"{k}_pressed", $"{k}_turning", pressed, turned);
        AddNorm(graph, model, weights, $"{p}.attn_kv_a_norm", $"{k}_pressed", $"{k}_pressed_norm", pressed, useRMSNorm: true);
        AddNode(graph, "Concat", new[] { $"{k}_pressed_norm", Turn($"{k}_turning", $"{k}_turned", 1) }, new[] { $"{k}_all" }, Attrs("axis", 3L));

        // 3. Attention over them. What it reads has the keys' turned part behind it, which no head wants
        AddNode(graph, "FusedAttention", new[] { $"{q}_all", $"{k}_all", $"{k}_all" }, new[] { $"{p}_read" }, new Dictionary<string, JsonElement>
        {
            ["n_heads"] = MLJson.ToElement((long)heads), ["n_kv_heads"] = MLJson.ToElement(1L), ["head_dim"] = MLJson.ToElement((long)key), ["causal"] = MLJson.ToElement(1L), ["window"] = MLJson.ToElement(0L), ["kv_offset"] = MLJson.ToElement(0L),
            ["layer"] = MLJson.ToElement((long)layer), ["scale"] = MLJson.ToElement(LatentScale(model, query, magnitude)), ["seq_major_out"] = MLJson.ToElement(1L), ["seq_major_q"] = MLJson.ToElement(1L), ["seq_major_kv"] = MLJson.ToElement(1L),
            ["wanted"] = MLJson.ToElement(pressed % 8 == 0 ? (long)pressed : 0L),
        });
        AddNode(graph, "Slice", new[] { $"{p}_read" }, new[] { $"{p}_read_pressed" }, new Dictionary<string, JsonElement>
            { ["starts"] = MLJson.ToElement(new long[] { 0 }), ["ends"] = MLJson.ToElement(new long[] { pressed }), ["axes"] = MLJson.ToElement(new long[] { 3 }), ["steps"] = MLJson.ToElement(new long[] { 1 }) });
        string values = $"{p}_values"; OfHeads("attn_v_b", $"{p}_read_pressed", values, pressed, value);
        if (FindTensor(model, $"{p}.attn_gate.weight") != null)
        {
            Linear("attn_gate", input, $"{p}_gate", width, heads); AddNode(graph, "Sigmoid", new[] { $"{p}_gate" }, new[] { $"{p}_gate_open" }); Shape($"{p}_gate_open", $"{p}_gate_4d", 1, -1, heads, 1);
            AddNode(graph, "Mul", new[] { values, $"{p}_gate_4d" }, new[] { $"{values}_gated" }); values += "_gated";
        }
        Shape(values, $"{p}_attn_merged", 1, -1, (long)heads * value);
        Linear("attn_output", $"{p}_attn_merged", $"{p}_attn_out", (long)heads * value, width); return $"{p}_attn_out";
    }
}
