using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Qwen3-Next's gated delta net (qwen3next). The same recurrence as Qwen3.5's, whose converter puts the value heads into another order: here those that share a key head stand side by side, head v takes key head v / (values / keys), and the two
// gates of a token lie together for each key head. The first files have the inputs of a block in one matrix, sorted by key head too. llama.cpp: src/models/qwen3next.cpp.
public static partial class GGUFGraphBuilder
{
    private static bool HasDeltaByKeyHead(GGUFModel model, int layer) => FindTensor(model, $"blk.{layer}.ssm_ba.weight") != null;

    // Kimi Delta Attention (kimi-linear, bailingmoe3 = Ling 3): as many key heads as value heads, and each channel of a key fades at its own pace. llama.cpp: src/models/kimi-linear.cpp, bailingmoe3.cpp.
    private static bool HasDeltaByChannel(GGUFModel model, int layer) => FindTensor(model, $"blk.{layer}.ssm_f_a.weight") != null;

    private static int DeltaChannels(GGUFModel model) => model.GetMetadataInt($"{model.Architecture}.kda.head_dim", 0) is var d && d is > 0 and <= 1 << 16 ? (int)d : throw new InvalidDataException($"GGUF: {model.Architecture}.kda.head_dim is {d}");

    // How a state fades: 1 = by softplus, as in the others; below 0 = by a sigmoid times this number, so that no token wipes it out
    private static float DeltaForgets(GGUFModel model)
    {
        string a = model.Architecture; if (a != "bailingmoe3") return 1f;
        float least = model.GetMetadataFloat($"{a}.kda.gate_lower_bound", 0f); bool safe = !(model.Metadata.TryGetValue($"{a}.kda.safe_gate", out var gate) && gate is false);
        return safe && least < 0f && float.IsFinite(least) ? least : throw new NotSupportedException($"{a}: a delta net without its safe gate ({a}.kda.safe_gate = {safe}, {a}.kda.gate_lower_bound = {least})");
    }

    private static string AddDeltaByChannel(GGUFModel model, ModelGraph graph, Dictionary<string, float[]> weights, int layer, string input, int heads, int width,
        Dictionary<string, GGUFQuantizedWeight> quantized, HashSet<string> transpose, Dictionary<string, GGUFLowPWeight> lowP)
    {
        string p = $"blk.{layer}"; int channels = DeltaChannels(model); long inner = (long)heads * channels, taps = model.GetMetadataInt($"{model.Architecture}.ssm.conv_kernel", 0);
        if (taps is < 1 or > 64) throw new InvalidDataException($"GGUF: {model.Architecture}.ssm.conv_kernel is {taps}");
        string Raw(string name, params long[] shape) { var t = NeedTensor(model, $"{p}.{name}", shape); ExtractWeight(model, t, weights); graph.Initializers[t.Name] = t.Shape; return t.Name; }
        string Linear(string name, string from, string to, long k, long n) { NeedTensor(model, $"{p}.{name}.weight", k, n); AddLinear(graph, model, weights, $"{p}.{name}", from, to, quantized, transpose, lowP); return to; }
        // one matrix, or two with a narrow row between them
        string Through(string name, string to)
        {
            if (FindTensor(model, $"{p}.{name}_b.weight") is not { } wide) return Linear($"{name}_a", input, to, width, inner);
            long rank = Math.Min(wide.Dimensions[0], 1 << 20); Linear($"{name}_a", input, $"{to}_low", width, rank); return Linear($"{name}_b", $"{to}_low", to, rank, inner);
        }

        string qkv = $"{p}_kda_qkv";
        if (FindTensor(model, $"{p}.attn_qkv.weight") != null) Linear("attn_qkv", input, qkv, width, 3 * inner);
        else AddNode(graph, "Concat", new[] { "q", "k", "v" }.Select(s => Linear($"attn_{s}", input, $"{qkv}_{s}", width, inner)).ToArray(), new[] { qkv }, Attrs("axis", 2L));
        string fades = Through("ssm_f", $"{p}_kda_fades"), gate = Through("ssm_g", $"{p}_kda_gate"), writes = Linear("ssm_beta", input, $"{p}_kda_writes", width, heads);
        AddNode(graph, "GatedDeltaNet", new[] { qkv, gate, fades, writes, Raw("ssm_conv1d_q.weight", taps, 1, inner), Raw("ssm_a", 1, heads), Raw("ssm_dt.bias", inner), Raw("ssm_norm.weight", channels),
            Raw("ssm_conv1d_k.weight", taps, 1, inner), Raw("ssm_conv1d_v.weight", taps, 1, inner) }, new[] { $"{p}_kda" }, new Dictionary<string, JsonElement>
        {
            ["num_k_heads"] = MLJson.ToElement((long)heads), ["head_k_dim"] = MLJson.ToElement((long)channels), ["num_v_heads"] = MLJson.ToElement((long)heads), ["head_v_dim"] = MLJson.ToElement((long)channels),
            ["layer"] = MLJson.ToElement((long)layer), ["gate_sigmoid"] = MLJson.ToElement(1L), ["forget"] = MLJson.ToElement(DeltaForgets(model)), ["epsilon"] = MLJson.ToElement(RmsEpsilon(model)),
        });
        return Linear("attn_output", $"{p}_kda", $"{p}_attn_out", inner, width);
    }

    // a tensor that has to be there with these sizes, in the file's order; sizes of one at the end do not count
    private static GGUFTensorInfo NeedTensor(GGUFModel model, string name, params long[] shape)
    {
        var t = FindTensor(model, name) ?? throw new InvalidDataException($"{model.Architecture}: {name} is missing.");
        for (int i = 0; i < Math.Max(shape.Length, t.Dimensions.Length); i++)
            if ((i < t.Dimensions.Length ? t.Dimensions[i] : 1) != (i < shape.Length ? shape[i] : 1)) throw new InvalidDataException($"GGUF: '{t.Name}' is [{string.Join(", ", t.Dimensions)}], not [{string.Join(", ", shape)}]");
        return t;
    }

    // rows of parts for each key head -> one row for each part, with all heads in it
    private static void SplitKeyHeads(ModelGraph graph, string rows, int keyHeads, params (string Name, long Width)[] parts)
    {
        AddNode(graph, "Reshape", new[] { rows }, new[] { $"{rows}_heads" }, Attrs("shape", new long[] { 1, -1, keyHeads, parts.Sum(p => p.Width) }));
        AddNode(graph, "Split", new[] { $"{rows}_heads" }, parts.Select(p => $"{p.Name}_heads").ToArray(), new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(3L), ["split"] = MLJson.ToElement(parts.Select(p => p.Width).ToArray()) });
        foreach (var (name, width) in parts) AddNode(graph, "Reshape", new[] { $"{name}_heads" }, new[] { name }, Attrs("shape", new long[] { 1, -1, keyHeads * width }));
    }

    private static long OfAKeyHead(GGUFModel model, int keyHeads, int valueHeads)
        => keyHeads > 0 && valueHeads >= keyHeads && valueHeads % keyHeads == 0 ? valueHeads / keyHeads : throw new InvalidDataException($"GGUF: {model.Architecture} with {valueHeads} value heads for {keyHeads} key heads");

    // the first files: a key head's query, its key, its values and their output gates
    private static void AddDeltaInputOfKeyHeads(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights, string block, string input, string qkv, string gate, int keyHeads, int valueHeads, int headDim,
        Dictionary<string, GGUFQuantizedWeight> quantized, HashSet<string> transpose, Dictionary<string, GGUFLowPWeight> lowP)
    {
        long values = OfAKeyHead(model, keyHeads, valueHeads) * headDim; AddLinear(graph, model, weights, $"{block}.ssm_in", input, $"{block}_gdn_in", quantized, transpose, lowP);
        SplitKeyHeads(graph, $"{block}_gdn_in", keyHeads, ($"{qkv}_q", headDim), ($"{qkv}_k", headDim), ($"{qkv}_v", values), (gate, values));
        AddNode(graph, "Concat", new[] { $"{qkv}_q", $"{qkv}_k", $"{qkv}_v" }, new[] { qkv }, Attrs("axis", 2L));
    }

    // beta (how much of a value is written) and alpha (how fast the state fades), for the value heads of each key head
    private static void AddDeltaGatesOfKeyHeads(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights, string block, string input, string alpha, string beta, int keyHeads, int valueHeads,
        Dictionary<string, GGUFQuantizedWeight> quantized, HashSet<string> transpose, Dictionary<string, GGUFLowPWeight> lowP)
    {
        long each = OfAKeyHead(model, keyHeads, valueHeads); AddLinear(graph, model, weights, $"{block}.ssm_ba", input, $"{block}_gdn_ba", quantized, transpose, lowP);
        SplitKeyHeads(graph, $"{block}_gdn_ba", keyHeads, (beta, each), (alpha, each));
    }
}
