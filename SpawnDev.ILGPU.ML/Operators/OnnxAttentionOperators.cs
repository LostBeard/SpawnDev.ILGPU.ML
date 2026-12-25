using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>What the attention operators share.</summary>
internal static class AttentionParts
{
    internal static bool Given(OnnxOpContext ctx, int input) => input < ctx.Inputs.Length && ctx.Inputs[input] != null;

    /// <summary>[batch, sequence, heads * width] as [batch, heads, sequence, width]; a tensor of four dimensions is that already.</summary>
    internal static Tensor Heads(OperatorRegistry reg, OnnxOpContext ctx, Tensor t, int heads)
    {
        if (t.Shape.Length == 4) return t;
        var split = Split(t.Shape, heads);
        var turned = ctx.Pool.Rent(new[] { split[0], split[2], split[1], split[3] });
        if (t.ElementCount > 0) reg.Transpose.Transpose(t.Data, turned.Data, split, new[] { 0, 2, 1, 3 });
        return turned;
    }

    private static int[] Split(int[] shape, int heads) => new[] { shape[0], shape[1], heads, shape[2] / heads };

    /// <summary>a [rows, inner] times b' [columns, inner] of every batch.</summary>
    internal static void TimesTransposed(OperatorRegistry reg, OnnxOpContext ctx, Tensor a, Tensor b, Tensor output, int batch, int rows, int inner, int columns)
    {
        var turned = ctx.Pool.Rent(new[] { batch, inner, columns });
        reg.Transpose.Transpose(b.Data, turned.Data, new[] { batch, columns, inner }, new[] { 0, 2, 1 });
        reg.MatMul.BatchedMatMul(a.Data, turned.Data, output.Data, batch, rows, inner, columns);
    }

    internal static void Copy(Tensor from, Tensor to)
    {
        int n = from.ElementCount;
        if (n > 0) to.Data.SubView(0, n).CopyFrom(from.Data.SubView(0, n));
    }

    /// <summary>One buffer for all that comes with the tokens, and where each part starts in it: apart they would be more bindings than WebGPU promises.</summary>
    internal static Tensor SideBySide(OnnxOpContext ctx, out int[] starts, params Tensor?[] parts)
    {
        starts = new int[parts.Length]; int total = 0;
        for (int i = 0; i < parts.Length; i++) { starts[i] = total; total = checked(total + (parts[i]?.ElementCount ?? 0)); }
        var all = ctx.Pool.Rent(new[] { total });
        for (int i = 0; i < parts.Length; i++) if (parts[i] is { ElementCount: > 0 } part) all.Data.SubView(starts[i], part.ElementCount).CopyFrom(part.Data.SubView(0, part.ElementCount));
        return all;
    }

    /// <summary>Buffers that hold nothing anybody reads, for the parameters of a kernel that has no such input. Several, because WebGPU does not bind one buffer to two parameters.</summary>
    internal static ArrayView1D<float, Stride1D.Dense> Nothing(OperatorRegistry reg) => reg.ParamsView(new[] { 0f });
    internal static ArrayView1D<float, Stride1D.Dense> NothingElse(OperatorRegistry reg) => reg.ParamsView(new[] { 0f, 0f });
    internal static ArrayView1D<float, Stride1D.Dense> NothingAtAll(OperatorRegistry reg) => reg.ParamsView(new[] { 0f, 0f, 0f });
}

/// <summary>
/// ONNX Attention (opset 23 and later): scaled dot product attention of [batch, heads, sequence, width] or [batch, sequence, heads * width], with fewer key heads than query heads if need be, a mask that
/// hides or is added, causal and sliding windows, and a cache that is handed in and out or, with the number of its valid keys, kept by the caller. A query that may see no key gives 0.
/// </summary>
/// <remarks>Without a mask it runs in <see cref="FusedAttentionKernel"/>, which never lays out the scores; with one the scores of all queries and keys take their memory.</remarks>
public class OnnxAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "Attention";

    private readonly record struct Sizes(int Batch, int Heads, int KeyHeads, int Queries, int Past, int New, int Width, int ValueWidth, bool Packed)
    {
        public int Keys => Past + New;
        public int[] Result => Packed ? new[] { Batch, Queries, Heads * ValueWidth } : new[] { Batch, Heads, Queries, ValueWidth };
    }

    private static Sizes Of(int[] q, int[] k, int[] v, int[]? past, int heads, int keyHeads)
    {
        string All() => $"Q [{string.Join(",", q)}], K [{string.Join(",", k)}], V [{string.Join(",", v)}]";
        if (q.Length != k.Length || q.Length != v.Length || q.Length is not (3 or 4)) throw new InvalidOperationException($"Attention: {All()} must have three dimensions each, or four");
        bool packed = q.Length == 3;
        if (packed && (heads < 1 || keyHeads < 1)) throw new InvalidOperationException($"Attention: {All()} need q_num_heads and kv_num_heads");
        if (!packed) { heads = q[1]; keyHeads = k[1]; }
        int width = packed ? q[2] / heads : q[3], valueWidth = packed ? v[2] / keyHeads : v[3];
        if (heads % Math.Max(keyHeads, 1) != 0 || width != (packed ? k[2] / keyHeads : k[3]) || k[^2] != v[^2])
            throw new InvalidOperationException($"Attention: {All()} with {heads} query heads and {keyHeads} key heads do not fit together");
        return new Sizes(q[0], heads, keyHeads, q[^2], past is { Length: 4 } ? past[2] : 0, k[^2], width, valueWidth, packed);
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int Number(string name) => attrs.TryGetValue(name, out var value) ? Convert.ToInt32(value) : 0;
        var s = Of(inputs[0], inputs[1], inputs[2], inputs.Length > 4 ? inputs[4] : null, Number("q_num_heads"), Number("kv_num_heads"));
        return IOptionalOutputs.Named(attrs, s.Result, new[] { s.Batch, s.KeyHeads, s.Keys, s.Width }, new[] { s.Batch, s.KeyHeads, s.Keys, s.ValueWidth }, new[] { s.Batch, s.Heads, s.Queries, s.Keys });
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        bool past = AttentionParts.Given(ctx, 4), counted = AttentionParts.Given(ctx, 6);
        if (past != AttentionParts.Given(ctx, 5)) throw new InvalidOperationException("Attention: past_key and past_value belong together");
        if (past && counted) throw new InvalidOperationException("Attention: nonpad_kv_seqlen is for a cache that the caller keeps, not for past_key and past_value");
        var s = Of(ctx.Inputs[0].Shape, ctx.Inputs[1].Shape, ctx.Inputs[2].Shape, past ? ctx.Inputs[4].Shape : null, ctx.GetInt("q_num_heads"), ctx.GetInt("kv_num_heads"));
        OutputShape.Set(ctx, 0, s.Result);
        bool wantsScores = ctx.Wants(3), causal = ctx.GetInt("is_causal") != 0; int before = ctx.GetInt("left_window_size", -1), behind = ctx.GetInt("right_window_size", -1);
        float cap = ctx.GetFloat("softcap"), scale = ctx.GetFloat("scale", 1f / MathF.Sqrt(s.Width));
        var mask = AttentionParts.Given(ctx, 3) ? ctx.Inputs[3] : null;

        // The kernel without scores: no mask, and what a query sees is what lies before it, or everything
        bool window = before >= 0;
        bool fused = mask == null && !counted && !wantsScores && cap == 0f && s.ValueWidth == s.Width && scale > 0f && s.Queries > 0 && s.Keys > 0
            && (causal || behind < 0 && !window) && (!window || s.Past + s.Queries <= s.Keys);
        bool asGiven = fused && s.Packed && s.Batch == 1, keysAsGiven = asGiven && !past && !ctx.Wants(1) && !ctx.Wants(2);
        var q = asGiven ? ctx.Inputs[0] : AttentionParts.Heads(reg, ctx, ctx.Inputs[0], s.Heads);
        var k = keysAsGiven ? ctx.Inputs[1] : Cache(ctx, 1, 4, s, s.Width);
        var v = keysAsGiven ? ctx.Inputs[2] : Cache(ctx, 2, 5, s, s.ValueWidth);
        int groups = s.Batch * s.KeyHeads, rows = s.Heads / Math.Max(s.KeyHeads, 1) * s.Queries;      // query heads that share a key head lie side by side: one matrix product serves them all

        if (fused)
        {
            var into = s.Packed && !asGiven ? ctx.Pool.Rent(new[] { s.Batch, s.Heads, s.Queries, s.ValueWidth }) : ctx.Outputs[0];
            reg.FusedAttention.Forward(q.Data, k.Data, v.Data, into.Data, s.Batch * s.Heads, groups, s.Queries, s.Keys, s.Width, causal, window ? before + 1 : int.MaxValue, s.Past, scale,
                seqMajorOut: asGiven, seqMajorQ: asGiven, seqMajorKV: keysAsGiven);
            if (into != ctx.Outputs[0]) Join(ctx, into, s);
            return;
        }

        int count = checked(s.Batch * s.Heads * s.Queries * s.Keys);
        var scores = ctx.Pool.Rent(new[] { s.Batch, s.Heads, s.Queries, s.Keys });
        if (wantsScores) OutputShape.Set(ctx, 3, scores.Shape);
        if (count == 0) { reg.ElementWise.Fill(ctx.Outputs[0].Data, ctx.Outputs[0].ElementCount, 0f); return; }
        AttentionParts.TimesTransposed(reg, ctx, q, k, scores, groups, rows, s.Width, s.Keys);
        reg.ElementWise.ScaleInPlace(scores.Data, count, scale);
        int shown = wantsScores ? ctx.GetInt("qk_matmul_output_mode") : -1;
        if (shown == 0) AttentionParts.Copy(scores, ctx.Outputs[3]);
        if (cap > 0f) reg.MaskedAttention.Cap(scores.Data, count, cap);
        var seen = new MaskedAttentionKernels.Visible
        {
            Heads = s.Heads, Queries = s.Queries, Keys = s.Keys, First = s.Past, Counted = counted ? 1 : 0, Causal = causal ? 1 : 0, Before = before, Behind = behind,
        };
        if (mask != null) AddMask(ref seen, mask.Shape, ctx.TypeOf(3) == OnnxDataType.BOOL, s);
        var maskData = mask?.Data ?? AttentionParts.Nothing(reg); var counts = counted ? ctx.Inputs[6].Data : AttentionParts.NothingElse(reg);
        if (shown is 1 or 2) AttentionParts.Copy(scores, ctx.Outputs[3]);
        if (shown == 2) reg.MaskedAttention.Biased(ctx.Outputs[3].Data, maskData, counts, s.Batch, seen);
        reg.MaskedAttention.Probabilities(scores.Data, maskData, counts, ctx.Pool.Rent(new[] { s.Batch * s.Heads * s.Queries, 2 }).Data, AttentionParts.NothingAtAll(reg), s.Batch, seen);
        if (shown == 3) AttentionParts.Copy(scores, ctx.Outputs[3]);
        var result = s.Packed ? ctx.Pool.Rent(new[] { s.Batch, s.Heads, s.Queries, s.ValueWidth }) : ctx.Outputs[0];
        reg.MatMul.BatchedMatMul(scores.Data, v.Data, result.Data, groups, rows, s.Keys, s.ValueWidth);
        if (s.Packed) Join(ctx, result, s);
    }

    private void Join(OnnxOpContext ctx, Tensor heads, Sizes s) => reg.Transpose.Transpose(heads.Data, ctx.Outputs[0].Data, new[] { s.Batch, s.Heads, s.Queries, s.ValueWidth }, new[] { 0, 2, 1, 3 });

    /// <summary>The keys or values with those of the past before them; the present one when the node names it.</summary>
    private Tensor Cache(OnnxOpContext ctx, int input, int pastInput, Sizes s, int width)
    {
        var fresh = AttentionParts.Heads(reg, ctx, ctx.Inputs[input], s.KeyHeads);
        var shape = new[] { s.Batch, s.KeyHeads, s.Keys, width };
        if (ctx.Wants(input)) OutputShape.Set(ctx, input, shape);
        if (s.Past == 0)
        {
            if (ctx.Wants(input)) AttentionParts.Copy(fresh, ctx.Outputs[input]);
            return fresh;
        }
        var all = ctx.Wants(input) ? ctx.Outputs[input] : ctx.Pool.Rent(shape);
        if (s.New == 0) AttentionParts.Copy(ctx.Inputs[pastInput], all);
        else reg.Concat.Concat2(all.Data, ctx.Inputs[pastInput].Data, fresh.Data, s.Batch * s.KeyHeads, width, s.Past, s.New);
        return all;
    }

    private static void AddMask(ref MaskedAttentionKernels.Visible seen, int[] mask, bool hides, Sizes s)
    {
        int rank = mask.Length; if (rank > 4 || rank == 0) throw new InvalidOperationException($"Attention: a mask [{string.Join(",", mask)}]");
        int Size(int fromBack) => rank >= fromBack ? mask[^fromBack] : 1;
        int keys = Size(1), queries = Size(2), heads = Size(3), batch = Size(4);
        if (queries != 1 && queries != s.Queries || heads != 1 && heads != s.Heads || batch != 1 && batch != s.Batch || keys > s.Keys)
            throw new InvalidOperationException($"Attention: the mask [{string.Join(",", mask)}] does not fit [{s.Batch},{s.Heads},{s.Queries},{s.Keys}]");
        seen.Mask = hides ? 1 : 2; seen.MaskKeys = keys;
        seen.MaskQuery = queries == 1 ? 0 : keys; seen.MaskHead = heads == 1 ? 0 : queries * keys; seen.MaskBatch = batch == 1 ? 0 : heads * queries * keys;
    }
}

/// <summary>ONNX FlexAttention (preview): attention whose scores and probabilities each go through a small graph of the model's own.</summary>
public class FlexAttentionOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "FlexAttention";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { inputs[0][0], inputs[0][1], inputs[0][2], inputs[2][3] } };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => RunAsync(ctx, false).GetAwaiter().GetResult();      // nothing is awaited then: every read is a blocking one

    /// <inheritdoc/>
    public Task ExecuteAsync(OnnxOpContext ctx) => RunAsync(ctx, true);

    private async Task RunAsync(OnnxOpContext ctx, bool canWait)
    {
        Tensor q = ctx.Inputs[0], k = ctx.Inputs[1], v = ctx.Inputs[2];
        if (q.Shape.Length != 4 || k.Shape.Length != 4 || v.Shape.Length != 4 || q.Shape[3] != k.Shape[3] || k.Shape[1] != v.Shape[1] || k.Shape[2] != v.Shape[2] || q.Shape[1] % k.Shape[1] != 0)
            throw new InvalidOperationException($"FlexAttention: Q [{string.Join(",", q.Shape)}], K [{string.Join(",", k.Shape)}] and V [{string.Join(",", v.Shape)}] do not fit together");
        int batch = q.Shape[0], heads = q.Shape[1], queries = q.Shape[2], width = q.Shape[3], keyHeads = k.Shape[1], keys = k.Shape[2], groups = batch * keyHeads, rows = heads / keyHeads * queries;
        OutputShape.Set(ctx, 0, new[] { batch, heads, queries, v.Shape[3] });
        int count = checked(batch * heads * queries * keys);
        if (count == 0) { reg.ElementWise.Fill(ctx.Outputs[0].Data, ctx.Outputs[0].ElementCount, 0f); return; }
        var scores = ctx.Pool.Rent(new[] { batch, heads, queries, keys });
        AttentionParts.TimesTransposed(reg, ctx, q, k, scores, groups, rows, width, keys);
        reg.ElementWise.ScaleInPlace(scores.Data, count, ctx.GetFloat("scale", 1f / MathF.Sqrt(width)));
        await ChangeAsync(ctx, "score_mod", scores, canWait);
        var all = new MaskedAttentionKernels.Visible { Heads = heads, Queries = queries, Keys = keys, Before = -1, Behind = -1 };
        reg.MaskedAttention.Probabilities(scores.Data, AttentionParts.Nothing(reg), AttentionParts.NothingElse(reg), ctx.Pool.Rent(new[] { batch * heads * queries, 2 }).Data, AttentionParts.NothingAtAll(reg), batch, all);
        await ChangeAsync(ctx, "prob_mod", scores, canWait);
        reg.MatMul.BatchedMatMul(scores.Data, v.Data, ctx.Outputs[0].Data, groups, rows, keys, v.Shape[3]);
    }

    private async Task ChangeAsync(OnnxOpContext ctx, string name, Tensor values, bool canWait)
    {
        if (!ctx.Attributes.TryGetValue(name, out var attribute) || attribute is not OnnxGraphProto graph) return;
        if (graph.Inputs.Count != 1 || graph.Outputs.Count != 1) throw new InvalidOperationException($"FlexAttention: {name} must have one input and one output");
        var run = new BodyRun(reg, ctx, graph, canWait);
        var changed = (await run.StepAsync(new[] { values }, new float[]?[] { null }))[0];
        if (!changed.Shape.AsSpan().SequenceEqual(values.Shape)) throw new InvalidOperationException($"FlexAttention: {name} made [{string.Join(",", changed.Shape)}] of [{string.Join(",", values.Shape)}]");
        if (!ReferenceEquals(changed, values)) AttentionParts.Copy(changed, values);
        run.GiveBack();
    }
}

/// <summary>ONNX RotaryEmbedding (opset 23): the first rotary_embedding_dim values of every head turned, in pairs, by the angles of their position in the given cosine and sine tables.</summary>
public class RotaryEmbeddingOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "RotaryEmbedding";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
        => Run(reg, ctx, AttentionParts.Given(ctx, 3) ? ctx.Inputs[3] : null, ctx.Inputs[1], ctx.Inputs[2]);

    internal static void Run(OperatorRegistry reg, OnnxOpContext ctx, Tensor? numbers, Tensor cos, Tensor sin)
    {
        var x = ctx.Inputs[0]; bool packed = x.Shape.Length == 3; int heads = packed ? ctx.GetInt("num_heads") : x.Shape[1];
        if (heads < 1 || x.Shape.Length is not (3 or 4)) throw new InvalidOperationException($"RotaryEmbedding: [{string.Join(",", x.Shape)}] with {heads} heads");
        int batch = x.Shape[0], positions = packed ? x.Shape[1] : x.Shape[2], head = packed ? x.Shape[2] / heads : x.Shape[3], turned = ctx.GetInt("rotary_embedding_dim");
        if (turned == 0) turned = head;
        OutputShape.Set(ctx, 0, x.Shape);
        if (turned % 2 != 0 || turned > head || cos.Shape[^1] != turned / 2 || sin.Shape[^1] != turned / 2)
            throw new InvalidOperationException($"RotaryEmbedding: tables of {cos.Shape[^1]} and {sin.Shape[^1]} angles do not fit {turned} of the {head} values of a head");
        reg.Sequence.Rotate(x.Data, cos.Data, sin.Data, numbers?.Data ?? AttentionParts.Nothing(reg), ctx.Outputs[0].Data, x.ElementCount, new SequenceKernels.Turn
        {
            Head = head, Turned = turned, Positions = positions, PositionStride = packed ? heads * head : head, BatchStride = positions * heads * head, Neighbours = ctx.GetInt("interleaved"), Numbered = numbers == null ? 0 : numbers.ElementCount == 1 && batch * positions > 1 ? 2 : 1,
            NumberedBatches = numbers == null ? 0 : Math.Max(1, numbers.ElementCount / Math.Max(positions, 1)), TableBatches = Math.Max(1, cos.ElementCount / Math.Max(positions * (turned / 2), 1)),
        });
    }
}

/// <summary>
/// ONNX LinearAttention (opset 29): attention as a recurrence over a state [batch, value heads, key width, value width]. The rules "linear", "gated" (the state fades), "delta" (a value replaces what
/// its key held) and "gated_delta" cover RetNet, DeltaNet, Gated DeltaNet and their relatives.
/// </summary>
public class LinearAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "LinearAttention";

    private static SequenceKernels.Recurrence Of(int[] q, int[] k, int[] v, int queryHeads, int keyHeads, int valueHeads)
    {
        int values = valueHeads > 0 ? valueHeads : keyHeads;
        if (q.Length != 3 || k.Length != 3 || v.Length != 3 || queryHeads < 1 || keyHeads < 1 || valueHeads < 0 || (valueHeads > 0 ? queryHeads != keyHeads || valueHeads % keyHeads != 0 : queryHeads % keyHeads != 0)
            || q[2] % queryHeads != 0 || v[2] % values != 0 || q[2] / queryHeads != k[2] / keyHeads || q[1] != k[1] || q[1] != v[1])
            throw new InvalidOperationException($"LinearAttention: query [{string.Join(",", q)}], key [{string.Join(",", k)}] and value [{string.Join(",", v)}] with {queryHeads}, {keyHeads} and {values} heads do not fit together");
        return new SequenceKernels.Recurrence
        {
            Tokens = q[1], QueryHeads = queryHeads, KeyHeads = keyHeads, ValueHeads = values, OutHeads = valueHeads > 0 ? valueHeads : queryHeads, KeyWidth = q[2] / queryHeads, ValueWidth = v[2] / values, KeyStep = v[2] / values, ValueStep = 1,
        };
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int Number(string name) => attrs.TryGetValue(name, out var value) ? Convert.ToInt32(value) : 0;
        var s = Of(inputs[0], inputs[1], inputs[2], Number("q_num_heads"), Number("kv_num_heads"), Number("v_num_heads")); int batch = inputs[0][0];
        return IOptionalOutputs.Named(attrs, new[] { batch, s.Tokens, s.OutHeads * s.ValueWidth }, new[] { batch, s.ValueHeads, s.KeyWidth, s.ValueWidth }, new[] { batch, s.Tokens, s.ValueHeads, s.KeyWidth, s.ValueWidth });
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor q = ctx.Inputs[0], k = ctx.Inputs[1], v = ctx.Inputs[2];
        var s = Of(q.Shape, k.Shape, v.Shape, ctx.GetInt("q_num_heads"), ctx.GetInt("kv_num_heads"), ctx.GetInt("v_num_heads")); int batch = q.Shape[0], tokens = batch * s.Tokens;
        string rule = ctx.GetString("update_rule", "gated_delta"); bool fades = rule is "gated" or "gated_delta", replaces = rule is "delta" or "gated_delta";
        if (!fades && !replaces && rule != "linear") throw new NotSupportedException($"LinearAttention: update_rule '{rule}'");
        if (fades != AttentionParts.Given(ctx, 4) || replaces != AttentionParts.Given(ctx, 5)) throw new InvalidOperationException($"LinearAttention: decay and beta do not fit the rule '{rule}'");
        var shape = new[] { batch, s.ValueHeads, s.KeyWidth, s.ValueWidth };
        OutputShape.Set(ctx, 0, new[] { batch, s.Tokens, s.OutHeads * s.ValueWidth });
        if (ctx.Wants(1)) OutputShape.Set(ctx, 1, shape);
        var state = ctx.Wants(1) ? ctx.Outputs[1] : ctx.Pool.Rent(shape);
        if (AttentionParts.Given(ctx, 3)) AttentionParts.Copy(ctx.Inputs[3], state); else reg.ElementWise.Fill(state.Data, state.ElementCount, 0f);
        if (ctx.Wants(2)) OutputShape.Set(ctx, 2, new[] { batch, s.Tokens, s.ValueHeads, s.KeyWidth, s.ValueWidth });
        if (tokens == 0) return;

        s.Scale = ctx.GetFloat("scale"); if (s.Scale == 0f) s.Scale = 1f / MathF.Sqrt(s.KeyWidth);
        s.Trail = ctx.Wants(2) ? 1 : 0;
        s.DecayWidth = fades ? ctx.Inputs[4].ElementCount / (tokens * s.ValueHeads) : 0; s.RateWidth = replaces ? ctx.Inputs[5].ElementCount / tokens : 0;
        if (fades && s.DecayWidth != 1 && s.DecayWidth != s.KeyWidth || replaces && s.RateWidth != 1 && s.RateWidth != s.ValueHeads) throw new InvalidOperationException("LinearAttention: decay or beta has another number of heads");
        var sequence = AttentionParts.SideBySide(ctx, out var starts, q, k, v, fades ? ctx.Inputs[4] : null, replaces ? ctx.Inputs[5] : null);
        (s.Keys, s.Values, s.Decays, s.Rates) = (starts[1], starts[2], starts[3], starts[4]);
        reg.Sequence.LinearAttention(sequence.Data, state.Data, ctx.Outputs[0].Data, ctx.Wants(2) ? ctx.Outputs[2].Data : AttentionParts.Nothing(reg), ctx.Pool.Rent(new[] { batch * s.ValueHeads * s.ValueWidth }).Data, batch, s);
    }
}

/// <summary>ONNX CausalConvWithState (opset 29): a causal depthwise convolution over [batch, channels, length] that hands its last samples on to the next call.</summary>
public class CausalConvWithStateOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "CausalConvWithState";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0], new[] { inputs[0][0], inputs[0][1], (inputs[1][^1] - 1) * (attrs.TryGetValue("dilation", out var d) ? Convert.ToInt32(d) : 1) } };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], w = ctx.Inputs[1]; int length = w.Shape[^1], dilation = ctx.GetInt("dilation", 1); string activation = ctx.GetString("activation", "none");
        if (x.Shape.Length != 3 || w.Shape.Length != 3 || w.Shape[0] != x.Shape[1] || w.Shape[1] != 1 || length < 1 || dilation < 1 || activation is not ("none" or "silu" or "swish"))
            throw new InvalidOperationException($"CausalConvWithState: input [{string.Join(",", x.Shape)}], weight [{string.Join(",", w.Shape)}], dilation {dilation}, activation '{activation}'");
        var s = new SequenceKernels.Causal
        {
            Channels = x.Shape[1], Samples = x.Shape[2], History = (length - 1) * dilation, Length = length, Dilation = dilation,
            Bias = AttentionParts.Given(ctx, 2) ? 1 : 0, Past = AttentionParts.Given(ctx, 3) && ctx.Inputs[3].ElementCount > 0 ? 1 : 0, Silu = activation == "none" ? 0 : 1,
        };
        OutputShape.Set(ctx, 0, x.Shape);
        var past = s.Past != 0 ? ctx.Inputs[3].Data : AttentionParts.Nothing(reg); var input = x.ElementCount > 0 ? x.Data : reg.ParamsView(new[] { 0f, 0f, 0f });
        reg.Sequence.CausalConv(input, w.Data, s.Bias != 0 ? ctx.Inputs[2].Data : AttentionParts.NothingElse(reg), past, ctx.Outputs[0].Data, x.Shape[0], s);
        if (!ctx.Wants(1)) return;
        OutputShape.Set(ctx, 1, new[] { x.Shape[0], s.Channels, s.History });
        reg.Sequence.CausalHistory(input, past, ctx.Outputs[1].Data, x.Shape[0], s);
    }
}

/// <summary>ONNX TensorScatter (opset 24): a cache with new places written along an axis, for each batch entry from its own place on, straight or going round.</summary>
public class TensorScatterOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "TensorScatter";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor past = ctx.Inputs[0], update = ctx.Inputs[1]; int rank = past.Shape.Length, axis = ctx.GetInt("axis", -2), inner = 1; string mode = ctx.GetString("mode", "linear");
        if (axis < 0) axis += rank;
        bool fits = axis > 0 && axis < rank && update.Shape.Length == rank && mode is "linear" or "circular";
        for (int d = 0; fits && d < rank; d++) fits = d == axis ? update.Shape[d] <= past.Shape[d] : update.Shape[d] == past.Shape[d];
        if (!fits) throw new InvalidOperationException($"TensorScatter: update [{string.Join(",", update.Shape)}] into [{string.Join(",", past.Shape)}] along axis {axis}, mode '{mode}'");
        for (int d = axis + 1; d < rank; d++) inner *= past.Shape[d];
        OutputShape.Set(ctx, 0, past.Shape);
        int count = past.ElementCount, batch = past.Shape[0];
        if (update.ElementCount == 0) { AttentionParts.Copy(past, ctx.Outputs[0]); return; }
        var places = AttentionParts.Given(ctx, 2) ? ctx.Inputs[2].Data : reg.ParamsView(new float[batch]);
        reg.Sequence.WriteCache(past.Data, update.Data, places, ctx.Outputs[0].Data, count, new SequenceKernels.Cache { Entry = count / batch, Length = past.Shape[axis], Past = past.Shape[axis], New = update.Shape[axis], Inner = inner, Round = mode == "circular" ? 1 : 0 });
    }
}

/// <summary>ONNX GroupedMatMul (opset 29): each row of [M, K] times the matrices, of a stack [G, K, N], that it names: the experts of a mixture.</summary>
public class GroupedMatMulOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "GroupedMatMul";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { new[] { inputs[2][0], inputs[2][1], inputs[1][attrs.TryGetValue("transB", out var t) && Convert.ToInt32(t) != 0 ? 1 : 2] } };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], w = ctx.Inputs[1], choice = ctx.Inputs[2]; bool turned = ctx.GetInt("transB") != 0;
        if (x.Shape.Length != 2 || w.Shape.Length != 3 || choice.Shape.Length != 2 || choice.Shape[0] != x.Shape[0] || w.Shape[turned ? 2 : 1] != x.Shape[1])
            throw new InvalidOperationException($"GroupedMatMul: input [{string.Join(",", x.Shape)}], weights [{string.Join(",", w.Shape)}], group_indices [{string.Join(",", choice.Shape)}] do not fit together");
        var s = new SequenceKernels.Grouped { Chosen = choice.Shape[1], Inner = x.Shape[1], Columns = w.Shape[turned ? 1 : 2], Transposed = turned ? 1 : 0, Bias = AttentionParts.Given(ctx, 3) ? 1 : 0 };
        OutputShape.Set(ctx, 0, new[] { x.Shape[0], s.Chosen, s.Columns });
        if (ctx.Outputs[0].ElementCount == 0) return;
        bool empty = s.Inner == 0;      // a sum of nothing, and nothing to bind
        reg.Sequence.GroupedProduct(empty ? AttentionParts.Nothing(reg) : x.Data, empty ? AttentionParts.NothingElse(reg) : w.Data, choice.Data, s.Bias != 0 ? ctx.Inputs[3].Data : reg.ParamsView(new[] { 0f, 0f, 0f }), ctx.Outputs[0].Data, x.Shape[0], s);
    }
}
