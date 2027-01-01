using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Gemma 4's draft models (gemma4-assistant, Google): a few small blocks in a file of their own that guess the token after next for a big Gemma 4. They keep no keys and values: every block reads those of a block of the big model.
// Rules from llama.cpp's src/models/gemma4-assistant.cpp (MIT). Plans/new-techniques-2026-12-29.md.
public static partial class GGUFGraphBuilder
{
    /// <summary>Whether a file is a draft model for a Gemma 4: of no use alone (<see cref="GGUFModel.DraftsFor"/>).</summary>
    internal static bool IsAssistant(string kind) => kind.Equals("gemma4-assistant", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Why this file is not the draft model of this language model, or null when it is: the headers of both say so, so an application that finds several in a folder can choose without loading any, as with
    /// <see cref="WhyTowerDoesNotFit"/>. Compares the kinds, the tokens, and the width of the hidden rows the draft model starts from. Models of one kind and width (a model and a finetune of it) cannot be told apart by these:
    /// the drafts of the wrong one are only right less often, since every draft is checked.
    /// </summary>
    public static string? WhyDraftModelDoesNotFit(GGUFModel small, GGUFModel model)
    {
        if (!IsAssistant(small.Architecture)) return $"{small.Name} ({small.Architecture}) is no draft model that is built here (gemma4-assistant is)";
        if (!model.Architecture.Equals("gemma4", StringComparison.OrdinalIgnoreCase)) return $"{small.Name} drafts for a Gemma 4, not for {model.Architecture}";
        if (small.VocabSize != model.VocabSize) return $"{small.Name} has {small.VocabSize:N0} tokens, {model.Name} {model.VocabSize:N0}: it is the draft model of another one";
        if (FindTensor(small, "nextn.pre_projection.weight") is not { Dimensions.Length: 2 } pre) return $"{small.Name} has no matrix nextn.pre_projection: it is no whole draft model";
        return pre.Dimensions[0] == 2L * model.EmbeddingLength ? null : $"{small.Name} drafts for a model of {pre.Dimensions[0] / 2:N0} values, {model.Name} has {model.EmbeddingLength:N0}: it is the draft model of another one";
    }

    /// <summary>The draft graph's inputs, each [1, 1, width of the big model]: the token's row of the big model's embedding table with its factor, and the hidden state the token was chosen from (behind the final norm), or the draft's own
    /// (<see cref="AssistantHidden"/>) from the draft before.</summary>
    internal const string AssistantToken = "draft_token", AssistantState = "draft_state";
    /// <summary>The output beside the logits that goes into the next draft.</summary>
    internal const string AssistantHidden = "draft_hidden";
    /// <summary>The big model's output the first draft starts from.</summary>
    internal const string FinalHidden = "final_norm_out";

    /// <summary>The block of the big model whose keys and values a draft block of this kind reads: the store its last block of the same kind, windowed or not, attends over.</summary>
    internal static int AssistantSource(GGUFModel target, bool global)
    {
        int heads = QueryHeads(target), kv = (int)target.AttentionHeadCountKV, width = (int)target.EmbeddingLength; if (kv == 0) kv = heads;
        for (int layer = TrunkLayerCount(target) - 1; layer >= 0; layer--)
            if (GetLayerAttnConfig(target, layer, heads, kv, width / heads).IsGlobal == global) return KvSourceLayer(target, layer);
        throw new InvalidDataException($"{target.Name} has no {(global ? "block without a window" : "windowed block")}, which its draft model reads.");
    }

    private static void BuildAssistant(GGUFModel model, ModelGraph graph, Dictionary<string, float[]> weights, Dictionary<string, GGUFQuantizedWeight> quantizedBytes, HashSet<string> transposeOnUpload, Dictionary<string, GGUFLowPWeight> lowPBytes)
    {
        var target = model.DraftsFor ?? throw new NotSupportedException($"{model.Name} is a draft model: it only works beside the Gemma 4 it was made for (GgufGenerator.CreateAsync, draftModel).");
        if (WhyDraftModelDoesNotFit(model, target) is { } why) throw new NotSupportedException(why);
        int width = (int)model.EmbeddingLength, wide = (int)target.EmbeddingLength, blocks = GGUFModel.LayersOf(model.BlockCount), heads = QueryHeads(model); float epsilon = RmsEpsilon(model);
        if (heads <= 0 || width <= 0 || blocks <= 0) throw new InvalidDataException($"GGUF: a draft model of {blocks} blocks with {heads} heads and {width} values");
        long feed = model.GetMetadataInt($"{model.Architecture}.feed_forward_length", 0);

        string Linear(string prefix, string input, string output, long from, long to)
        {
            NeedTensor(model, prefix + ".weight", from, to); AddLinear(graph, model, weights, prefix, input, output, quantizedBytes, transposeOnUpload, lowPBytes); return output;
        }
        string Norm(string prefix, string input, string output, int size) { NeedTensor(model, prefix + ".weight", size); AddNorm(graph, model, weights, prefix, input, output, size, useRMSNorm: true, epsilon: epsilon, groups: 1); return output; }
        string Node(string op, string output, Dictionary<string, JsonElement>? attributes, params string[] inputs) { AddNode(graph, op, inputs, new[] { output }, attributes); return output; }

        graph.Inputs.Add(new GraphValueInfo { Name = AssistantToken, Shape = new[] { 1, 1, wide } }); graph.Inputs.Add(new GraphValueInfo { Name = AssistantState, Shape = new[] { 1, 1, wide } });
        string x = Linear("nextn.pre_projection", Node("Concat", "draft_both", Attrs("axis", -1L), AssistantToken, AssistantState), "draft_in", 2L * wide, width);
        for (int block = 0; block < blocks; block++)
        {
            string b = $"blk.{block}", n = $"draft_{block}"; var own = GetLayerAttnConfig(model, block, heads, 1, width / heads); int source = AssistantSource(target, own.IsGlobal);
            var (storeHeads, storeDims) = GetKvCacheGeometry(target); int hd = own.HeadDim, kv = storeHeads[source];
            if (storeDims[source] != hd || kv <= 0 || heads % kv != 0) throw new InvalidDataException($"{model.Name}: block {block} has {heads} heads of {hd} values, the keys of block {source} of {target.Name} {kv} of {storeDims[source]}.");

            string? factors = null;
            if (own.IsGlobal && FindTensor(model, "rope_freqs.weight") is { } turns)
            {
                NeedTensor(model, turns.Name, own.RotaryDim / 2); if (!weights.ContainsKey(turns.Name)) { ExtractWeight(model, turns, weights); graph.Initializers[turns.Name] = turns.Shape; }
                factors = turns.Name;
            }
            string q = Linear($"{b}.attn_q", Norm($"{b}.attn_norm", x, $"{n}_normed", width), $"{n}_q", width, (long)heads * hd);
            NeedTensor(model, $"{b}.attn_q_norm.weight", hd);
            q = EmitAttnHead(graph, model, weights, n, "q", q, heads, hd, own, $"{b}.attn_q_norm", factors, doRope: true, weightlessNorm: false, skipTranspose: true);
            // keys and values are the big model's: "kv_foreign" has the executor put its store in their place, up to the token before this one
            string seen = Node("FusedAttention", $"{n}_seen", new()
            {
                ["n_heads"] = MLJson.ToElement((long)heads), ["n_kv_heads"] = MLJson.ToElement((long)kv), ["head_dim"] = MLJson.ToElement((long)hd), ["causal"] = MLJson.ToElement(1L), ["window"] = MLJson.ToElement((long)own.Window),
                ["kv_offset"] = MLJson.ToElement(0L), ["layer"] = MLJson.ToElement((long)source), ["kv_shared"] = MLJson.ToElement(1L), ["kv_foreign"] = MLJson.ToElement(1L), ["scale"] = MLJson.ToElement(1f),
                ["seq_major_out"] = MLJson.ToElement(1L), ["seq_major_q"] = MLJson.ToElement(1L), ["seq_major_kv"] = MLJson.ToElement(1L),
            }, q, q, q);
            string told = Linear($"{b}.attn_output", Node("Reshape", $"{n}_merged", Attrs("shape", new long[] { 1, -1, (long)heads * hd }), seen), $"{n}_told", (long)heads * hd, width);
            string middle = Node("Add", $"{n}_middle", null, Norm($"{b}.post_attention_norm", told, $"{n}_told_normed", width), x), fed = Norm($"{b}.ffn_norm", middle, $"{n}_fed", width);
            string gate = Node("Gelu", $"{n}_gelu", Attrs("approximate", "tanh"), Linear($"{b}.ffn_gate", fed, $"{n}_gate", width, feed)), up = Linear($"{b}.ffn_up", fed, $"{n}_up", width, feed);
            string down = Linear($"{b}.ffn_down", Node("Mul", $"{n}_gated", null, gate, up), $"{n}_down", feed, width);
            x = Node("Add", $"{n}_out", null, Norm($"{b}.post_ffw_norm", down, $"{n}_down_normed", width), middle);
            if (FindTensor(model, $"{b}.layer_output_scale.weight") is { } scale)
            {
                NeedTensor(model, scale.Name, 1); ExtractWeight(model, scale, weights); graph.Initializers[scale.Name] = scale.Shape; x = Node("Mul", $"{n}_scaled", null, x, scale.Name);
            }
        }
        string last = Norm("output_norm", x, "draft_final", width);
        Linear("nextn.post_projection", last, AssistantHidden, width, wide);
        // the head is the table of the draft's own token rows, whose rows nothing gathers here
        Linear("token_embd", last, "logits", width, model.VocabSize);
        graph.Outputs.Add(new GraphValueInfo { Name = "logits", Shape = new[] { 1, 1, (int)model.VocabSize } }); graph.Outputs.Add(new GraphValueInfo { Name = AssistantHidden, Shape = new[] { 1, 1, wide } });
    }
}
