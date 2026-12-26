using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Mamba 2 in place of the attention (Granite 4 H, Nemotron-H, Mamba 2 itself) or beside it (Falcon-H1). Rules from llama.cpp's src/models/mamba-base.cpp, granite-hybrid.cpp, falcon-h1.cpp and mamba2.cpp (MIT); MLTestBase.GgufKindsTests compares each with it.
public static partial class GGUFGraphBuilder
{
    /// <summary>True for a block with the tensors of a Mamba 2 mixer. Mamba 1 has an ssm_x beside them.</summary>
    private static bool HasMamba2(GGUFModel model, int layer) => FindTensor(model, $"blk.{layer}.ssm_in.weight") != null && FindTensor(model, $"blk.{layer}.ssm_x.weight") == null && !HasDeltaByKeyHead(model, layer);

    /// <summary>Nemotron 3 and the Nemotron-H before it: a block is one part, a Mamba 2 mixer, an attention, or an MLP or experts, with one norm in front.</summary>
    private static bool HasOneParts(GGUFModel model) => model.Architecture.StartsWith("nemotron_h", StringComparison.OrdinalIgnoreCase);

    /// <summary>What the RMS norms add to the mean of the squares. Older files of Nemotron-H have it under the other name, and llama.cpp takes it from there.</summary>
    private static float RmsEpsilon(GGUFModel model) =>
        model.GetMetadataFloat($"{model.Architecture}.attention.layer_norm_rms_epsilon", HasOneParts(model) ? model.GetMetadataFloat($"{model.Architecture}.attention.layer_norm_epsilon", 1e-6f) : 1e-6f);

    /// <summary>The heads of the attention. A model without any has 0 in its file, and none of its blocks asks for them: 1 there, so that sizes divided by them stay sizes.</summary>
    private static int QueryHeads(GGUFModel model)
    {
        int heads = (int)model.AttentionHeadCount;
        return heads == 0 && Enumerable.Range(0, TrunkLayerCount(model)).All(l => MixerOf(model, l) == LayerMixer.Mamba2) ? 1 : heads;
    }

    /// <summary>The sizes of a block's mixer, from the numbers of the file, which its tensors have to fit.</summary>
    internal static Kernels.Mamba2Sizes Mamba2Of(GGUFModel model, int layer)
    {
        string a = model.Architecture + ".ssm.", b = $"blk.{layer}.";
        int Whole(string key, long most) => model.GetMetadataInt(a + key, -1) is var v && v >= 1 && v <= most ? (int)v : throw new InvalidDataException($"GGUF: {a}{key} is {(model.Metadata.TryGetValue(a + key, out var is_) ? is_ : "missing")}, and has to be 1 to {most}");
        var s = new Kernels.Mamba2Sizes(Whole("inner_size", 1 << 18), Whole("time_step_rank", 1 << 16), Whole("group_count", 1 << 12), Whole("state_size", 1 << 14), Whole("conv_kernel", 64));
        if (s.Inner % s.Heads != 0 || s.Heads % s.Groups != 0 || s.Inner % s.Groups != 0 || (long)s.Inner * s.States > 1 << 28 || (long)s.Groups * s.States > 1 << 24)
            throw new InvalidDataException($"GGUF: {s.Inner} channels in {s.Heads} heads and {s.Groups} groups with {s.States} states each are no Mamba 2 block");
        void Fits(string name, params long[] shape)
        {
            var t = FindTensor(model, b + name) ?? throw new InvalidDataException($"GGUF: {b}{name} is missing");
            if (!t.Dimensions.Where(d => d != 1).SequenceEqual(shape.Where(d => d != 1))) throw new InvalidDataException($"GGUF: {b}{name} is [{string.Join(", ", t.Dimensions)}], and the numbers of the file ask for [{string.Join(", ", shape)}]");
        }
        Fits("ssm_in.weight", model.EmbeddingLength, s.Row); Fits("ssm_out.weight", s.Inner, model.EmbeddingLength); Fits("ssm_conv1d.weight", s.Taps, s.Channels);
        foreach (string perHead in new[] { "ssm_dt.bias", "ssm_a", "ssm_d" }) Fits(perHead, s.Heads);
        if (FindTensor(model, b + "ssm_conv1d.bias") != null) Fits("ssm_conv1d.bias", s.Channels);
        if (FindTensor(model, b + "ssm_norm.weight") is { } norm && model.GetTensorElementCount(norm) != s.Inner) throw new InvalidDataException($"GGUF: '{norm.Name}' has {model.GetTensorElementCount(norm)} values for {s.Inner}");
        return s;
    }

    /// <summary>The mixer of a block: one projection for all it needs, the short convolution with the state behind it ("Mamba2"), a norm over each group where the file has one, and the projection back.</summary>
    private static string AddMamba2(GGUFModel model, ModelGraph graph, Dictionary<string, float[]> weights, int layer, string input, Dictionary<string, GGUFQuantizedWeight> quantizedBytes, HashSet<string> transposeOnUpload, Dictionary<string, GGUFLowPWeight> lowPBytes)
    {
        string b = $"blk.{layer}.", o = $"blk.{layer}_ssm"; var s = Mamba2Of(model, layer);
        string Raw(string name)
        {
            var t = FindTensor(model, b + name)!; if (!graph.Initializers.ContainsKey(t.Name)) { ExtractWeight(model, t, weights); graph.Initializers[t.Name] = t.Shape; } return t.Name;
        }
        string bias = $"ssm_no_bias_{s.Channels}";
        if (FindTensor(model, b + "ssm_conv1d.bias") != null) bias = Raw("ssm_conv1d.bias");
        else if (!graph.Initializers.ContainsKey(bias)) { weights[bias] = new float[s.Channels]; graph.Initializers[bias] = new[] { s.Channels }; }

        AddLinear(graph, model, weights, b + "ssm_in", input, o + "_rows", quantizedBytes, transposeOnUpload, lowPBytes);
        AddNode(graph, "Mamba2", new[] { o + "_rows", Raw("ssm_conv1d.weight"), bias, Raw("ssm_dt.bias"), Raw("ssm_a"), Raw("ssm_d") }, new[] { o + "_y" }, new Dictionary<string, JsonElement>
        {
            ["inner"] = MLJson.ToElement((long)s.Inner), ["heads"] = MLJson.ToElement((long)s.Heads), ["groups"] = MLJson.ToElement((long)s.Groups), ["states"] = MLJson.ToElement((long)s.States), ["layer"] = MLJson.ToElement((long)layer),
        });
        string y = o + "_y";
        if (FindTensor(model, b + "ssm_norm.weight") != null)
        {
            AddNode(graph, "HCNorm", new[] { y, Raw("ssm_norm.weight") }, new[] { o + "_normed" }, new Dictionary<string, JsonElement> { ["hc"] = MLJson.ToElement((long)s.Groups), ["epsilon"] = MLJson.ToElement(RmsEpsilon(model)) });
            y = o + "_normed";
        }
        AddLinear(graph, model, weights, b + "ssm_out", y, o + "_out", quantizedBytes, transposeOnUpload, lowPBytes);
        return o + "_out";
    }
}
