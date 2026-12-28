using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.GGUF;

// Gemma 3n: four residual streams beside each other, [1, tokens, streams, width]. A block foretells all of them from what they hold, works on the first alone, and puts what it found out into each, by a few numbers it computes from the
// token itself; the token's own row of the block (Gemma 4's per-layer embedding) goes into the others. A way of low rank runs beside the attention, and the MLP of the first blocks lets only the largest twentieth of its gate through.
// llama.cpp: src/models/gemma3n.cpp.
public static partial class GGUFGraphBuilder
{
    private sealed class ResidualStreams(GGUFModel model, ModelGraph graph, Dictionary<string, float[]> weights, int width, Dictionary<string, GGUFQuantizedWeight> quantized, HashSet<string> transpose, Dictionary<string, GGUFLowPWeight> lowP)
    {
        private readonly int _count = CountOf(model);
        private string _foretold = "", _active = "";

        private static int CountOf(GGUFModel model)
        {
            string a = model.Architecture; long count = model.GetMetadataInt($"{a}.altup.num_inputs", 4), active = model.GetMetadataInt($"{a}.altup.active_idx", 0);
            if (count is < 2 or > 64) throw new InvalidDataException($"GGUF: {a}.altup.num_inputs is {count}");
            return active == 0 ? (int)count : throw new NotSupportedException($"{a}: blocks that work on stream {active} and not on the first ({a}.altup.active_idx)");
        }

        private string Node(string type, string to, Dictionary<string, JsonElement>? attributes, params string[] from) { AddNode(graph, type, from, new[] { to }, attributes); return to; }
        private string Node(string type, string to, params string[] from) => Node(type, to, null, from);
        private string Shape(string from, string to, params long[] shape) => Node("Reshape", to, Attrs("shape", shape), from);
        private string Raw(string name, params long[] shape) { var t = NeedTensor(model, name, shape); ExtractWeight(model, t, weights); graph.Initializers[t.Name] = t.Shape; return t.Name; }
        private string Number(string name, float value) { weights[name] = new[] { value }; graph.Initializers[name] = new[] { 1 }; return name; }
        private string Linear(string name, string from, string to, long k, long n) { NeedTensor(model, name + ".weight", k, n); AddLinear(graph, model, weights, name, from, to, quantized, transpose, lowP); return to; }
        private string Normed(string name, string from, string to) { NeedTensor(model, name + ".weight", width); AddNorm(graph, model, weights, name, from, to, width, useRMSNorm: true); return to; }
        private string Part(string from, string to, int first, int end, long axis = 2) => Node("Slice", to, new Dictionary<string, JsonElement> { ["starts"] = MLJson.ToElement(new long[] { first }), ["ends"] = MLJson.ToElement(new long[] { end }), ["axes"] = MLJson.ToElement(new[] { axis }), ["steps"] = MLJson.ToElement(new long[] { 1 }) }, from);
        private string First(string streams, string to) => Shape(Part(streams, to + "_4d", 0, 1), to, 1, -1, width);
        private static Dictionary<string, JsonElement> OverTheRow() => new() { ["axes"] = MLJson.ToElement(new long[] { -1 }), ["keepdims"] = MLJson.ToElement(1L) };

        // each of the streams behind the first through a matrix of its own, then as long as the first one
        private string Others(string from, string matrices, string first, string to)
        {
            var t = NeedTensor(model, matrices, width, width, _count - 1); ExtractWeight(model, t, weights, quantized, transpose); graph.Initializers[t.Name] = t.Shape;
            Node("HeadLinear", to + "_raw", new Dictionary<string, JsonElement> { ["heads"] = MLJson.ToElement((long)_count - 1), ["out"] = MLJson.ToElement((long)width) }, from, t.Name);
            string length = Shape(Node("ReduceL2", to + "_length", OverTheRow(), first), to + "_length_4d", 1, -1, 1, 1);
            return Node("Mul", to, Node("LpNormalization", to + "_unit", new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(-1L), ["p"] = MLJson.ToElement(2L) }, to + "_raw"), length);
        }

        /// <summary>The streams a text begins with: its embedding, and the same through the other streams' matrices.</summary>
        public string Begin(string embedding)
        {
            NeedAny("per_layer_token_embd.weight");
            string one = Shape(embedding, "streams_first", 1, -1, 1, width), same = one; if (_count > 2) same = Node("Concat", "streams_same", Attrs("axis", 2L), Enumerable.Repeat(one, _count - 1).ToArray());
            return Node("Concat", "streams_begin", Attrs("axis", 2L), one, Others(same, "altup_proj.weight", embedding, "streams_others"));
        }

        // a few numbers from a token's row, between -1 and 1
        private string Router(string block, string row, string to) =>
            Node("Tanh", to, Node("Mul", to + "_scaled", Linear($"{block}.altup_router", Normed($"{block}.altup_router_norm", row, to + "_norm"), to + "_raw", width, _count), Number("streams_router_scale", 1f / width)));

        /// <summary>What a block expects of all streams, from what they hold. Returns the first one, which the block works on.</summary>
        public string Foretell(int layer, string streams)
        {
            string b = $"blk.{layer}", s = $"{b}_streams", numbers = Linear($"{b}.altup_predict_coef", Router(b, First(streams, s + "_first"), s + "_router"), s + "_mix", _count, _count * _count);
            _foretold = Node("Add", s + "_foretold", Node("MatMul", s + "_mixed", Shape(numbers, s + "_mix_4d", 1, -1, _count, _count), streams), streams);
            return _active = First(_foretold, s + "_active");
        }

        /// <summary>Behind the attention: its result with the way of low rank beside it.</summary>
        public void Beside(int layer, string normed, string attended, string to)
        {
            string b = $"blk.{layer}", l = $"{b}_laurel"; long rank = Math.Min(NeedAny($"{b}.laurel_l.weight").Dimensions[^1], 1 << 20);
            string low = Normed($"{b}.laurel_post_norm", Linear($"{b}.laurel_r", Linear($"{b}.laurel_l", normed, l + "_low", width, rank), l + "_wide", rank, width), l + "_norm");
            Node("Mul", to, Node("Add", l + "_both", Node("Add", l + "_attended", _active, attended), Node("Add", l, low, normed)), Number("streams_half", 1f / MathF.Sqrt(2f)));
        }

        private GGUFTensorInfo NeedAny(string name) => FindTensor(model, name) ?? throw new InvalidDataException($"{model.Architecture}: {name} is missing.");

        /// <summary>The MLP's gate, of which only what lies above its mean by so many standard deviations goes through. The first ten blocks have it where the file does not say it.</summary>
        public string Sparse(int layer, string gate)
        {
            float factor = layer < 10 ? 1.6448533535003662f : float.NegativeInfinity; string key = $"{model.Architecture}.activation_sparsity_scale";
            if (model.Metadata.GetValueOrDefault(key) is Array each) factor = layer < each.Length ? Convert.ToSingle(each.GetValue(layer)) : throw new InvalidDataException($"GGUF: {key} has no number for block {layer}");
            if (float.IsNegativeInfinity(factor)) return gate; if (!float.IsFinite(factor)) throw new InvalidDataException($"GGUF: {key} is {factor} for block {layer}");
            string s = gate + "_sparse"; long n = NeedAny($"blk.{layer}.ffn_gate.weight").Dimensions[^1]; if (n < 2) throw new InvalidDataException($"GGUF: a gate of {n} values");
            string apart = Node("Sub", s + "_apart", gate, Node("ReduceMean", s + "_mean", OverTheRow(), gate));
            string deviation = Node("Sqrt", s + "_deviation", Node("Mul", s + "_variance", Node("ReduceSumSquare", s + "_squares", OverTheRow(), apart), Number($"streams_over_{n - 1}", 1f / (n - 1))));
            return Node("Relu", s, Node("Sub", s + "_above", apart, Node("Mul", s + "_least", deviation, Number($"streams_sparse_{factor:R}", factor))));
        }

        /// <summary>What the block found out goes into every stream. Returns the first one, scaled, which the token's own row of this block is multiplied with.</summary>
        public string Correct(int layer, string found)
        {
            string b = $"blk.{layer}", s = $"{b}_streams", one = Number("streams_one", 1f);
            string share = Shape(Node("Add", s + "_share", Linear($"{b}.altup_correct_coef", Router(b, found, s + "_found"), s + "_share_raw", _count, _count), one), s + "_share_4d", 1, -1, _count, 1);
            string news = Shape(Node("Sub", s + "_news", found, _active), s + "_news_4d", 1, -1, 1, width);
            _foretold = Node("Add", s + "_corrected", Node("Mul", s + "_news_shared", news, share), _foretold);
            return Node("Mul", s + "_corrected_scaled", First(_foretold, s + "_corrected_first"), Raw($"{b}.altup_correct_scale.weight", width));
        }

        /// <summary>The streams behind a block: the first as it is, <paramref name="more"/> added to the others.</summary>
        public string End(int layer, string more, string to)
        {
            string s = $"blk.{layer}_streams"; string others = Node("Add", s + "_others", Part(_foretold, s + "_others_before", 1, _count), Shape(more, s + "_more_4d", 1, -1, 1, width));
            return Node("Concat", to, Attrs("axis", 2L), Part(_foretold, s + "_first_before", 0, 1), others);
        }

        /// <summary>One row a token again (<paramref name="last"/>: for the last token only): the mean of the first stream and the others, each behind a matrix of its own.</summary>
        public string Join(string streams, bool last)
        {
            if (last) streams = Part(streams, "streams_last_token", -1, int.MaxValue, 1);
            string others = Others(Part(streams, "streams_last_others", 1, _count), "altup_unembd_proj.weight", First(streams, "streams_last_first"), "streams_last");
            return Node("ReduceMean", "streams_joined", new Dictionary<string, JsonElement> { ["axes"] = MLJson.ToElement(new long[] { 2 }), ["keepdims"] = MLJson.ToElement(0L) }, Node("Concat", "streams_last_all", Attrs("axis", 2L), "streams_last_first_4d", others));
        }
    }
}
