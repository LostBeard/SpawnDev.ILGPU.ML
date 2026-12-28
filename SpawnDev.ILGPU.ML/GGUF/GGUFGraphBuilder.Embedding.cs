using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>How the rows of a text's tokens become one vector (GGUF: <c>pooling_type</c>, whose numbers these are).</summary>
public enum GgufPooling
{
    /// <summary>They do not: the model gives a vector for each token.</summary>
    None = 0,
    /// <summary>The mean of all rows.</summary>
    Mean = 1,
    /// <summary>The row of the first token, which BERT's texts begin with for this.</summary>
    First = 2,
    /// <summary>The row of the last token.</summary>
    Last = 3,
    /// <summary>One row, and behind it a head that judges how well a document answers a query: a reranker.</summary>
    Rank = 4,
}

// Models that make a vector of a text, or a score of a pair of texts. Nothing of them is written token by token, so there is no store and the whole text runs at once.
// The kinds of BERT have a graph of their own here (norms behind the residual, learned positions); the others are the text models that Build makes, which end in a pooling instead of the logits.
// After llama.cpp's src/models/bert.cpp, nomic-bert.cpp, gemma-embedding.cpp, gemma-embedding2.cpp, eurobert.cpp and build_pooling (MIT). BERT's GELU is the exact one, which its models were trained with; llama.cpp takes the tanh form.
public static partial class GGUFGraphBuilder
{
    /// <summary>The graph's output: [1, width] for a vector (length 1 unless it is asked for as it is), [1, labels] for a reranker's scores.</summary>
    internal const string Pooled = "pooled";
    /// <summary>Inputs beside input_ids, both [1, n]: the places in the text, for a table of learned positions, and which of two texts a token belongs to. A graph without a use for one does not have it.</summary>
    internal const string PositionIds = "position_ids", TokenTypeIds = "token_type_ids";

    private static bool IsBert(string kind) => kind is "bert" or "nomic-bert" or "nomic-bert-moe" or "jina-bert-v2";

    /// <summary>The kinds that make vectors and nothing else.</summary>
    internal static bool OnlyEmbeds(string kind) => IsBert(kind) || kind is "gemma-embedding" or "gemma-embedding2" or "eurobert";

    /// <summary>Whether every token sees the ones behind it as well.</summary>
    internal static bool SeesBothWays(GGUFModel model) => OnlyEmbeds(model.Architecture.ToLowerInvariant()) || model.Metadata.TryGetValue($"{model.Architecture}.attention.causal", out var causal) && causal is false;

    /// <summary>How the file says that a text's rows become a vector; null when it says nothing, as the files of models that write text do. A reranker shows itself by its head where the key is missing.</summary>
    public static GgufPooling? PoolingOf(GGUFModel model)
    {
        if (model.Metadata.ContainsKey($"{model.Architecture}.pooling_type"))
            return model.GetMetadataInt($"{model.Architecture}.pooling_type") is >= 0 and <= 4 and var how ? (GgufPooling)how : throw new NotSupportedException($"{model.Architecture}.pooling_type = {model.GetMetadataInt($"{model.Architecture}.pooling_type")}: a way of making a vector that is not known here");
        return FindTensor(model, "cls.weight") != null || FindTensor(model, "cls.output.weight") != null ? GgufPooling.Rank : null;
    }

    /// <summary>The number of values in what the model gives for a text: the vector's, or one for each label of a reranker.</summary>
    internal static int PooledWidth(GGUFModel model, GgufPooling how)
    {
        string? last = how == GgufPooling.Rank ? FindTensor(model, "cls.output.weight") != null ? "cls.output.weight" : "cls.weight" : FindTensor(model, "dense_3.weight") != null ? "dense_3.weight" : FindTensor(model, "dense_2.weight") != null ? "dense_2.weight"
            : model.Architecture == "gemma-embedding2" ? "output.weight" : null;
        return last != null && FindTensor(model, last) is { Dimensions.Length: >= 1 } t ? t.Dimensions.Length > 1 ? (int)t.Dimensions[1] : 1 : (int)model.EmbeddingLength;
    }

    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildEmbedding(GGUFModel model, GgufPooling how, bool normalize)
        => IsBert(model.Architecture.ToLowerInvariant()) ? BuildBert(model, how, normalize) : Build(model, false, how == GgufPooling.Last || how == GgufPooling.Rank && RanksByLast(model), residualOutput: false, mtp: false, pooled: (how, normalize));

    // Qwen3's rerankers end their prompt where the answer would begin, and the row there is judged
    private static bool RanksByLast(GGUFModel model) => model.Architecture is "qwen3" or "qwen3vl";

    /// <summary>What stands behind a model's rows [1, n, width]: one row of them, the matrices that some models have behind it, and a length of 1, or a reranker's head.</summary>
    /// <param name="oneRow">The rows are only the last one already.</param>
    private static void AddPooling(ModelGraph graph, GGUFModel model, string rows, int width, GgufPooling how, bool normalize, bool oneRow,
        Dictionary<string, float[]> weights, Dictionary<string, GGUFQuantizedWeight> quantized, HashSet<string> transpose, Dictionary<string, GGUFLowPWeight> lowP)
    {
        string a = model.Architecture, x = "pooled_row"; bool Has(string name) => FindTensor(model, name) != null;
        void Row(long from, long to) => AddNode(graph, "Slice", new[] { rows }, new[] { x }, new Dictionary<string, JsonElement>
            { ["starts"] = MLJson.ToElement(new[] { from }), ["ends"] = MLJson.ToElement(new[] { to }), ["axes"] = MLJson.ToElement(new long[] { 1 }), ["steps"] = MLJson.ToElement(new long[] { 1 }) });
        void Linear(string prefix, string output, int from)
        {
            if (FindTensor(model, $"{prefix}.weight") is not { } matrix) throw new InvalidDataException($"{a}: {prefix}.weight is missing.");
            if (matrix.Dimensions[0] != from) throw new InvalidDataException($"GGUF: '{matrix.Name}' takes {matrix.Dimensions[0]} values, and {from} come in");
            AddLinear(graph, model, weights, prefix, x, output, quantized, transpose, lowP); x = output;
        }

        var row = how != GgufPooling.Rank ? how : model.GetMetadataInt($"{a}.classifier.pooling_type", 0) == (int)GgufPooling.Mean ? GgufPooling.Mean : RanksByLast(model) ? GgufPooling.Last : GgufPooling.First;
        switch (row)
        {
            case GgufPooling.Mean: AddNode(graph, "ReduceMean", new[] { rows }, new[] { x }, new Dictionary<string, JsonElement> { ["axes"] = MLJson.ToElement(new long[] { 1 }), ["keepdims"] = MLJson.ToElement(1L) }); break;
            case GgufPooling.First: Row(0, 1); break;
            case GgufPooling.Last: if (oneRow) x = rows; else Row(-1, int.MaxValue); break;
            default: throw new NotSupportedException($"{a}: the file asks for a vector for each token, not for one of the text");
        }

        int values = width;
        if (how == GgufPooling.Rank)
        {
            if (!Has("cls.weight") && !Has("cls.output.weight")) throw new NotSupportedException($"{a}: the file asks for a score, and has no head that gives one (cls.weight, cls.output.weight)");
            if (Has("cls.weight"))
            {
                Linear("cls", "cls_dense", width); values = FindTensor(model, "cls.weight")!.Dimensions is { Length: > 1 } d ? (int)d[1] : 1;
                string act = model.GetMetadataString($"{a}.classifier.activation") ?? "tanh";
                AddNode(graph, act switch { "tanh" => "Tanh", "gelu" => "Gelu", "silu" => "Swish", _ => throw new NotSupportedException($"{a}.classifier.activation = {act}, which is not built") }, new[] { x }, new[] { "cls_act" }); x = "cls_act";
                if (Has("cls.norm.weight")) { AddLayerNorm(graph, model, weights, "cls.norm", x, "cls_normed", values, NormEpsilon(model)); x = "cls_normed"; }
            }
            if (Has("cls.output.weight")) { Linear("cls.output", "cls_scores", values); values = FindTensor(model, "cls.output.weight")!.Dimensions is { Length: > 1 } d ? (int)d[1] : 1; }
            if (RanksByLast(model)) { AddNode(graph, "Softmax", new[] { x }, new[] { "cls_shares" }, Attrs("axis", -1L)); x = "cls_shares"; }        // "yes" and "no"
        }
        else
        {
            // Sentence Transformers' dense modules, and EmbeddingGemma 2's one matrix, which llama.cpp applies to every row; none of them has a bend, so the mean may come first
            foreach (string dense in new[] { "dense_2", "dense_3" })
                if (Has($"{dense}.weight")) { Linear(dense, $"{dense}_out", values); values = (int)FindTensor(model, $"{dense}.weight")!.Dimensions[1]; }
            if (a == "gemma-embedding2") { Linear("output", "projected", values); values = (int)FindTensor(model, "output.weight")!.Dimensions[1]; }
            if (normalize) { AddNode(graph, "LpNormalization", new[] { x }, new[] { "pooled_unit" }, new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(-1L), ["p"] = MLJson.ToElement(2L) }); x = "pooled_unit"; }
        }
        AddNode(graph, "Reshape", new[] { x }, new[] { Pooled }, Attrs("shape", new long[] { 1, values }));
        graph.Outputs.Add(new GraphValueInfo { Name = Pooled, Shape = new[] { 1, values } });
    }

    private static float NormEpsilon(GGUFModel model) => model.GetMetadataFloat($"{model.Architecture}.attention.layer_norm_epsilon", 1e-12f);

    private static void AddLayerNorm(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights, string prefix, string input, string output, int dim, float epsilon)
    {
        string? Take(string name)
        {
            if (FindTensor(model, name) is not { } t) return null;
            if (model.GetTensorElementCount(t) != dim) throw new InvalidDataException($"GGUF: '{name}' has {model.GetTensorElementCount(t)} values for {dim}");
            ExtractWeight(model, t, weights); graph.Initializers[t.Name] = t.Shape; return t.Name;
        }
        string scale = Take($"{prefix}.weight") ?? throw new InvalidDataException($"{model.Architecture}: {prefix}.weight is missing.");
        AddNode(graph, "LayerNormalization", Take($"{prefix}.bias") is { } bias ? new[] { input, scale, bias } : new[] { input, scale }, new[] { output }, Attrs("epsilon", epsilon));
    }

    // BERT and what was made of it: the embedding is a sum of three tables, normed once; a block norms what it adds up, not what it reads; there is no norm at the end.
    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildBert(GGUFModel model, GgufPooling how, bool normalize)
    {
        string a = model.Architecture; bool jina = a.ToLowerInvariant() == "jina-bert-v2", places = a.ToLowerInvariant() == "bert", turns = !jina && !places; int width = (int)model.EmbeddingLength, heads = (int)model.AttentionHeadCount, blocks = TrunkLayerCount(model); float eps = NormEpsilon(model);
        if (width <= 0 || heads <= 0 || width % heads != 0) throw new InvalidDataException($"GGUF: {a} with {width} values and {heads} heads");
        int headDim = width / heads;

        var graph = new ModelGraph { Name = $"{model.Name} ({a})" };
        var weights = new Dictionary<string, float[]>(); var quantized = new Dictionary<string, GGUFQuantizedWeight>(); var transpose = new HashSet<string>(); var lowP = new Dictionary<string, GGUFLowPWeight>();
        GGUFTensorInfo Need(string name, params long[] shape)
        {
            var t = FindTensor(model, name) ?? throw new InvalidDataException($"{a}: {name} is missing.");
            for (int i = 0; i < shape.Length; i++) if (shape[i] >= 0 && (i < t.Dimensions.Length ? t.Dimensions[i] : 1) != shape[i]) throw new InvalidDataException($"GGUF: '{name}' is [{string.Join(", ", t.Dimensions)}], not [{string.Join(", ", shape)}]");
            return t;
        }
        void Linear(string prefix, string input, string output, long from, long to) { Need($"{prefix}.weight", from, to); AddLinear(graph, model, weights, prefix, input, output, quantized, transpose, lowP); }
        void Input(string name) => graph.Inputs.Add(new GraphValueInfo { Name = name, Shape = new[] { 1, -1 } });
        string Table(string name) { var t = Need(name, width); ExtractWeight(model, t, weights, quantized, gatherTable: true); graph.Initializers[t.Name] = t.Shape.Reverse().ToArray(); return t.Name; }

        // 1. The embedding: the token, which of the two texts it stands in, and its place
        Input("input_ids"); AddNode(graph, "Gather", new[] { Table("token_embd.weight"), "input_ids" }, new[] { "embed_tokens" }); string x = "embed_tokens";
        if (FindTensor(model, "token_types.weight") is { } types)
        {
            string part = types.Name;
            if (types.Dimensions.Length > 1 && types.Dimensions[1] > 1) { Input(TokenTypeIds); AddNode(graph, "Gather", new[] { Table(types.Name), TokenTypeIds }, new[] { part = "embed_types" }); }
            else { Need(types.Name, width); ExtractWeight(model, types, weights); graph.Initializers[types.Name] = new[] { width }; }        // RoBERTa's one row
            AddNode(graph, "Add", new[] { x, part }, new[] { "embed_typed" }); x = "embed_typed";
        }
        if (places)
        {
            Input(PositionIds); AddNode(graph, "Gather", new[] { Table("position_embd.weight"), PositionIds }, new[] { "embed_places" });
            AddNode(graph, "Add", new[] { x, "embed_places" }, new[] { "embed_placed" }); x = "embed_placed";
        }
        AddLayerNorm(graph, model, weights, "token_embd_norm", x, "embed_normed", width, eps); x = "embed_normed";

        // 2. The blocks
        for (int b = 0; b < blocks; b++)
        {
            string p = $"blk.{b}", n = $"blk_{b}";
            if (FindTensor(model, $"{p}.attn_qkv.weight") != null)
            {
                Linear($"{p}.attn_qkv", x, $"{n}_qkv", width, 3L * width);
                AddNode(graph, "Split", new[] { $"{n}_qkv" }, new[] { $"{n}_q", $"{n}_k", $"{n}_v" }, new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(-1L), ["split"] = MLJson.ToElement(new long[] { width, width, width }) });
            }
            else foreach (char c in "qkv") Linear($"{p}.attn_{c}", x, $"{n}_{c}", width, width);
            foreach (char c in "qkv")
            {
                string of = $"{n}_{c}";
                if (c != 'v' && FindTensor(model, $"{p}.attn_{c}_norm.weight") != null) { AddLayerNorm(graph, model, weights, $"{p}.attn_{c}_norm", of, of + "n", width, eps); of += "n"; }       // over all heads of a row
                AddNode(graph, "Reshape", new[] { of }, new[] { $"{n}_{c}h" }, Attrs("shape", new long[] { 1, -1, heads, headDim }));
                if (c != 'v' && turns) AddNode(graph, "RoPE", new[] { $"{n}_{c}h" }, new[] { $"{n}_{c}r" }, new Dictionary<string, JsonElement>
                {
                    ["rope_base"] = MLJson.ToElement(model.GetMetadataFloat($"{a}.rope.freq_base", 10000f)), ["rotary_dim"] = MLJson.ToElement((long)headDim), ["rows_per_position"] = MLJson.ToElement((long)heads), ["kv_offset"] = MLJson.ToElement(0L), ["interleaved"] = MLJson.ToElement(0L),
                });
            }
            string turned = turns ? "r" : "h";
            var attention = new Dictionary<string, JsonElement>
            {
                ["n_heads"] = MLJson.ToElement((long)heads), ["n_kv_heads"] = MLJson.ToElement((long)heads), ["head_dim"] = MLJson.ToElement((long)headDim), ["causal"] = MLJson.ToElement(0L),
                ["seq_major_q"] = MLJson.ToElement(1L), ["seq_major_kv"] = MLJson.ToElement(1L), ["seq_major_out"] = MLJson.ToElement(1L),
            };
            if (jina) attention["max_alibi_bias"] = MLJson.ToElement(8f);        // the places are in the scores alone: each head loses by the distance
            AddNode(graph, "FusedAttention", new[] { $"{n}_q{turned}", $"{n}_k{turned}", $"{n}_vh" }, new[] { $"{n}_a" }, attention);
            AddNode(graph, "Reshape", new[] { $"{n}_a" }, new[] { $"{n}_am" }, Attrs("shape", new long[] { 1, -1, width }));
            Linear($"{p}.attn_output", $"{n}_am", $"{n}_ao", width, width);
            AddNode(graph, "Add", new[] { x, $"{n}_ao" }, new[] { $"{n}_x" });
            string h = $"{n}_xn"; AddLayerNorm(graph, model, weights, $"{p}.attn_output_norm", $"{n}_x", h, width, eps);
            if (FindTensor(model, $"{p}.attn_norm_2.weight") != null)        // jina-embeddings-v2-base-code: what the block reads is added a second time
            {
                AddNode(graph, "Add", new[] { h, x }, new[] { $"{n}_x2" }); AddLayerNorm(graph, model, weights, $"{p}.attn_norm_2", $"{n}_x2", h = $"{n}_x2n", width, eps);
            }

            if (FindTensor(model, $"{p}.ffn_up_exps.weight") != null) AddMoEFFN(graph, model, weights, p, h, $"{n}_d", quantized, transpose);        // every second block of nomic-embed-text-v2-moe
            else
            {
                long inner = Need($"{p}.ffn_up.weight", width).Dimensions is { Length: > 1 } d ? d[1] : 1; string up = $"{n}_u", gate = $"{n}_g"; bool gated = FindTensor(model, $"{p}.ffn_gate.weight") != null || a.ToLowerInvariant() == "nomic-bert";
                bool together = jina && !gated && Need($"{p}.ffn_down.weight", -1, width).Dimensions[0] * 2 == inner;
                Linear($"{p}.ffn_up", h, together ? $"{n}_gu" : up, width, inner);
                if (together) { inner /= 2; AddNode(graph, "Split", new[] { $"{n}_gu" }, new[] { gate, up }, new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(-1L), ["split"] = MLJson.ToElement(new long[] { inner, inner }) }); }
                else if (gated) Linear($"{p}.ffn_gate", h, gate, width, inner);
                if (gated || together)        // nomic-bert: silu(gate) * up, jina-bert-v2: gelu(gate) * up
                {
                    AddNode(graph, jina ? "Gelu" : "Swish", new[] { gate }, new[] { $"{n}_gs" }); AddNode(graph, "Mul", new[] { $"{n}_gs", up }, new[] { $"{n}_f" });
                }
                else AddNode(graph, "Gelu", new[] { up }, new[] { $"{n}_f" });
                Linear($"{p}.ffn_down", $"{n}_f", $"{n}_d", inner, width);
            }
            AddNode(graph, "Add", new[] { h, $"{n}_d" }, new[] { $"{n}_y" });
            AddLayerNorm(graph, model, weights, $"{p}.layer_output_norm", $"{n}_y", $"block_{b}_out", width, eps); x = $"block_{b}_out";
        }

        // 3. One vector of the rows
        AddPooling(graph, model, x, width, how, normalize, oneRow: false, weights, quantized, transpose, lowP); WarnOfUnused(model, graph);
        return (graph, weights, quantized, transpose, lowP);
    }
}
