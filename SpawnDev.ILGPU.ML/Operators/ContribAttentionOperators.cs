using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>Attention as ONNX Runtime's operators have it: heads side by side in the last dimension, padding and causal masks as a value that is added to the scores, scores handed out as they are.</summary>
internal static class ContribAttention
{
    /// <summary>What is attended to. Queries [batch, heads, queries, width], keys and values [batch, key heads, keys, ...]; <paramref name="First"/> is the key at the first query's own position.</summary>
    internal readonly record struct Job(int Batch, int Heads, int KeyHeads, int Queries, int Keys, int Width, int ValueWidth, int First, bool Causal)
    {
        internal int Scores => checked(Batch * Heads * Queries * Keys);
        internal int[] ScoresShape => new[] { Batch, Heads, Queries, Keys };
        internal int[] Result => new[] { Batch, Queries, Heads * ValueWidth };
    }

    /// <summary>The columns from..from + count of a tensor whose last dimension has <paramref name="wide"/>.</summary>
    internal static Tensor Columns(OperatorRegistry reg, OnnxOpContext ctx, Tensor x, int[] shape, int wide, int from, int count)
    {
        var part = ctx.Pool.Rent(shape); int rows = x.ElementCount / Math.Max(wide, 1);
        if (part.ElementCount > 0) reg.Gather.GatherGenericFloat(x.Data, reg.ParamsView(Enumerable.Range(from, count).Select(i => (float)i).ToArray()), part.Data, count, 1, rows, wide);
        return part;
    }

    /// <summary>x + a value a column.</summary>
    internal static Tensor PlusBias(OperatorRegistry reg, OnnxOpContext ctx, Tensor x, ArrayView1D<float, Stride1D.Dense> bias)
    {
        var sum = ctx.Pool.Rent(x.Shape);
        AttentionParts.Copy(x, sum);
        if (x.ElementCount > 0) reg.ElementWise.AddBias(sum.Data, bias, x.ElementCount, x.Shape[^1]);
        return sum;
    }

    /// <summary>past [.., before, ..] and fresh [.., now, ..] behind one another, in the node's output if it names it.</summary>
    internal static Tensor Behind(OperatorRegistry reg, OnnxOpContext ctx, Tensor? past, Tensor fresh, int output)
    {
        int before = past?.Shape[2] ?? 0; var shape = (int[])fresh.Shape.Clone(); shape[2] += before; bool named = output > 0 && ctx.Wants(output);
        if (before == 0 && !named) return fresh;
        if (named) OutputShape.Set(ctx, output, shape);
        var all = named ? ctx.Outputs[output] : ctx.Pool.Rent(shape);
        if (before == 0) AttentionParts.Copy(fresh, all);
        else reg.Concat.Concat2(all.Data, past!.Data, fresh.Data, shape[0] * shape[1], shape[3], before, fresh.Shape[2]);
        return all;
    }

    /// <summary>
    /// The scores as MultiHeadAttention and DecoderMaskedMultiHeadAttention hand them out, into <paramref name="output"/>: with the values to add, with <paramref name="filter"/> where a mask hides
    /// a key, and with the smallest number there is for a key behind its query.
    /// </summary>
    internal static void Show(OperatorRegistry reg, OnnxOpContext ctx, int output, Tensor q, Tensor k, Job j, float scale, Tensor? mask, float filter, Tensor? added)
    {
        OutputShape.Set(ctx, output, j.ScoresShape); var scores = Scores(reg, ctx, q, k, j, scale); if (scores.ElementCount == 0) return;
        void Plus(Tensor more, int[] shape)
        {
            var sum = ctx.Pool.Rent(j.ScoresShape); reg.ElementWise.BroadcastBinaryOpND(scores.Data, more.Data, sum.Data, j.ScoresShape, shape, j.ScoresShape, BroadcastOp.Add); scores = sum;
        }
        if (added != null) Plus(added, added.Shape);
        if (mask != null)
        {
            var hidden = ctx.Pool.Rent(mask.Shape); reg.Contrib.Affine(mask.Data, hidden.Data, mask.ElementCount, -filter, filter);
            Plus(hidden, new[] { j.Batch, 1, mask.Shape.Length == 3 ? j.Queries : 1, j.Keys });
        }
        AttentionParts.Copy(scores, ctx.Outputs[output]);
        if (j.Causal && j.Queries > 1) reg.MaskedAttention.Biased(ctx.Outputs[output].Data, AttentionParts.Nothing(reg), AttentionParts.NothingElse(reg), j.Batch,
            new MaskedAttentionKernels.Visible { Heads = j.Heads, Queries = j.Queries, Keys = j.Keys, First = j.First, Causal = 1, Before = -1, Behind = -1 }, float.MinValue);
    }

    /// <summary>The attention itself, into output 0. A mask (0 = hidden) and values to add may both be given; <paramref name="scoresTo"/> gets the scores as <paramref name="scoresKind"/> says.</summary>
    internal static void Attend(OperatorRegistry reg, OnnxOpContext ctx, Tensor q, Tensor k, Tensor v, Job j, float scale, Tensor? mask = null, float filter = 0f, Tensor? added = null)
    {
        OutputShape.Set(ctx, 0, j.Result);
        bool turn = j.Heads > 1 && j.Queries > 1; var into = turn ? ctx.Pool.Rent(new[] { j.Batch, j.Heads, j.Queries, j.ValueWidth }) : ctx.Outputs[0];
        if (mask == null && added == null && j.ValueWidth == j.Width && scale > 0f && j.Queries > 0 && j.Keys > 0)
            reg.FusedAttention.Forward(q.Data, k.Data, v.Data, into.Data, j.Batch * j.Heads, j.Batch * j.KeyHeads, j.Queries, j.Keys, j.Width, j.Causal, int.MaxValue, j.First, scale);
        else
        {
            var seen = new MaskedAttentionKernels.Visible { Heads = j.Heads, Queries = j.Queries, Keys = j.Keys, First = j.First, Causal = j.Causal ? 1 : 0, Before = -1, Behind = -1, Filter = filter };
            var scores = Scores(reg, ctx, q, k, j, scale);
            if (added != null && mask != null) { var all = new MaskedAttentionKernels.Visible { Heads = j.Heads, Queries = j.Queries, Keys = j.Keys, Before = -1, Behind = -1 }; Fit(ref all, added.Shape, j, 2); reg.MaskedAttention.Biased(scores.Data, added.Data, AttentionParts.NothingElse(reg), j.Batch, all); }
            if (mask != null) Fit(ref seen, mask.Shape, j, 1); else if (added != null) Fit(ref seen, added.Shape, j, 2);
            Weigh(reg, ctx, scores, v, j, seen, (mask ?? added)?.Data, null, null, into);
        }
        if (turn) reg.Transpose.Transpose(into.Data, ctx.Outputs[0].Data, into.Shape, new[] { 0, 2, 1, 3 });
    }

    internal static Tensor Scores(OperatorRegistry reg, OnnxOpContext ctx, Tensor q, Tensor k, Job j, float scale)
    {
        var scores = ctx.Pool.Rent(j.ScoresShape);
        if (j.Scores == 0) return scores;
        AttentionParts.TimesTransposed(reg, ctx, q, k, scores, j.Batch * j.KeyHeads, j.Heads / j.KeyHeads * j.Queries, j.Width, j.Keys);
        reg.ElementWise.ScaleInPlace(scores.Data, j.Scores, scale);
        return scores;
    }

    /// <summary>Softmax over the scores, in place, and the values weighed by it.</summary>
    internal static void Weigh(OperatorRegistry reg, OnnxOpContext ctx, Tensor scores, Tensor v, Job j, MaskedAttentionKernels.Visible seen, ArrayView1D<float, Stride1D.Dense>? mask, ArrayView1D<float, Stride1D.Dense>? counts,
        ArrayView1D<float, Stride1D.Dense>? sinks, Tensor into)
    {
        if (j.Scores == 0) { reg.ElementWise.Fill(into.Data, into.ElementCount, 0f); return; }
        reg.MaskedAttention.Probabilities(scores.Data, mask ?? AttentionParts.Nothing(reg), counts ?? AttentionParts.NothingElse(reg), ctx.Pool.Rent(new[] { j.Batch * j.Heads * j.Queries, 2 }).Data, sinks ?? AttentionParts.NothingAtAll(reg), j.Batch, seen);
        reg.MatMul.BatchedMatMul(scores.Data, v.Data, into.Data, j.Batch * j.KeyHeads, j.Heads / j.KeyHeads * j.Queries, j.Keys, j.ValueWidth);
    }

    /// <summary>The strides of a mask that is [batch, keys], [batch, queries, keys] or [batch, heads, queries, keys] with 1 where one entry serves all.</summary>
    internal static void Fit(ref MaskedAttentionKernels.Visible seen, int[] mask, Job j, int kind)
    {
        int keys = mask[^1], queries = mask.Length > 2 ? mask[^2] : 1, heads = mask.Length > 3 ? mask[1] : 1, batch = mask[0];
        if (mask.Length is < 2 or > 4 || keys != j.Keys || queries != 1 && queries != j.Queries || heads != 1 && heads != j.Heads || batch != 1 && batch != j.Batch)
            throw new InvalidOperationException($"a mask [{string.Join(",", mask)}] does not fit scores [{string.Join(",", j.ScoresShape)}]");
        seen.Mask = kind; seen.MaskKeys = keys; seen.MaskQuery = queries == 1 ? 0 : keys; seen.MaskHead = heads == 1 ? 0 : queries * keys; seen.MaskBatch = batch == 1 ? 0 : heads * queries * keys;
    }

    /// <summary>ONNX Runtime's masks: [batch] = where the keys of an entry end, [2 * batch] = the ends and then the starts, else 0 = hidden for [batch, keys] or [batch, queries, keys].</summary>
    internal static Tensor Mask(OperatorRegistry reg, OnnxOpContext ctx, Tensor mask, int batch, int keys)
    {
        if (mask.Shape.Length is 2 or 3) return mask;
        if (mask.Shape.Length != 1 || mask.Shape[0] != batch && mask.Shape[0] != 2 * batch) throw new NotSupportedException($"{ctx.OpType}: a mask [{string.Join(",", mask.Shape)}] for {batch} batch entries");
        var full = ctx.Pool.Rent(new[] { batch, keys });
        if (full.ElementCount > 0) reg.MaskedAttention.Between(mask.Data, full.Data, batch, keys, mask.Shape[0] == 2 * batch);
        return full;
    }

    /// <summary>[batch, tokens, heads * width] turned by the positions: those given (of a first prompt only the first counts), else those behind what an entry has. <paramref name="last"/>: the number of the last key of each entry; <paramref name="tables"/>: the input with the cosines.</summary>
    internal static Tensor Turned(OperatorRegistry reg, OnnxOpContext ctx, Tensor x, int heads, int width, bool prompt, bool together, int first, int tables, Tensor? numbers, ArrayView1D<float, Stride1D.Dense> last)
    {
        if (!AttentionParts.Given(ctx, tables) || !AttentionParts.Given(ctx, tables + 1)) throw new InvalidOperationException($"{ctx.OpType}: do_rotary without cos_cache and sin_cache");
        Tensor cos = ctx.Inputs[tables], sin = ctx.Inputs[tables + 1]; if (cos.Shape[^1] != width / 2 || sin.Shape[^1] != width / 2) throw new InvalidOperationException($"{ctx.OpType}: tables of {cos.Shape[^1]} angles for heads of {width}");
        int tokens = x.Shape[1]; var result = ctx.Pool.Rent(x.Shape);
        reg.Sequence.Rotate(x.Data, cos.Data, sin.Data, numbers?.Data ?? (together ? AttentionParts.Nothing(reg) : last), result.Data, x.ElementCount, new SequenceKernels.Turn
        {
            Head = width, Turned = width, Positions = tokens, PositionStride = heads * width, BatchStride = tokens * heads * width, Neighbours = ctx.GetInt("rotary_interleaved"), FirstRow = first, TableBatches = 1,
            Numbered = numbers != null ? prompt && tokens > 1 || numbers.ElementCount == 1 ? 2 : 1 : together ? 0 : 3, NumberedBatches = numbers == null ? 1 : Math.Max(1, numbers.ElementCount / tokens),
        });
        return result;
    }

    /// <summary>The cache [batch, heads, room, width] with the new rows in their places.</summary>
    internal static Tensor Stored(OperatorRegistry reg, OnnxOpContext ctx, Tensor fresh, int pastInput, int output, Job j, int before, int room, bool together, int first, ArrayView1D<float, Stride1D.Dense> last)
    {
        fresh = AttentionParts.Heads(reg, ctx, fresh, j.KeyHeads); bool named = ctx.Wants(output); var shape = new[] { j.Batch, j.KeyHeads, room, j.Width };
        if (named) OutputShape.Set(ctx, output, shape);
        if (before == 0 && room == j.Queries) { if (named) AttentionParts.Copy(fresh, ctx.Outputs[output]); return fresh; }
        var all = named ? ctx.Outputs[output] : ctx.Pool.Rent(shape);
        if (together && first == before && first + j.Queries == room) reg.Concat.Concat2(all.Data, ctx.Inputs[pastInput].Data, fresh.Data, j.Batch * j.KeyHeads, j.Width, before, j.Queries);
        else
            reg.Sequence.WriteCache(before > 0 ? ctx.Inputs[pastInput].Data : AttentionParts.Nothing(reg), fresh.Data, together ? AttentionParts.NothingElse(reg) : last, all.Data, all.ElementCount, new SequenceKernels.Cache
            {
                Entry = j.KeyHeads * room * j.Width, Length = room, Past = before, New = j.Queries, Inner = j.Width, Same = together ? 1 : 0, Shift = together ? first : 1 - j.Queries,
            });
        return all;
    }

    /// <summary>The first rows of a cache that is longer than the text.</summary>
    internal static Tensor Shorter(OperatorRegistry reg, OnnxOpContext ctx, Tensor cache, Job j)
    {
        int room = cache.Shape[2]; var part = ctx.Pool.Rent(new[] { j.Batch, j.KeyHeads, j.Keys, cache.Shape[3] });
        reg.Gather.GatherGenericFloat(cache.Data, reg.ParamsView(Enumerable.Range(0, (j.Keys + 63) / 64 * 64).Select(i => (float)i).ToArray()), part.Data, j.Keys, cache.Shape[3], j.Batch * j.KeyHeads, room);
        return part;
    }

    internal static NotSupportedException Not(OnnxOpContext ctx, string what) => new($"com.microsoft {ctx.OpType}: {what} is not implemented");
}

/// <summary>ONNX Runtime's Attention (com.microsoft): one matrix makes queries, keys and values; BERT and GPT-2 after its optimizer.</summary>
public class ContribAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "com.microsoft.Attention";

    private static (int Q, int K, int V) Widths(Dictionary<string, object> attrs, int all)
    {
        var sizes = AttributeLists.Ints(attrs, "qkv_hidden_sizes");
        if (sizes is { Length: 3 }) return sizes[0] == sizes[1] && sizes.Sum() == all ? (sizes[0], sizes[1], sizes[2]) : throw new InvalidOperationException($"Attention: qkv_hidden_sizes {string.Join(",", sizes)} for weights of {all} columns");
        return all % 3 == 0 ? (all / 3, all / 3, all / 3) : throw new InvalidOperationException($"Attention: weights of {all} columns are not three equal parts");
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var (q, _, v) = Widths(attrs, attrs.ContainsKey(Graph.ContribLowering.Projected) ? inputs[0][2] : inputs[1][1]); int heads = Convert.ToInt32(attrs["num_heads"]), past = inputs.Length > 4 && inputs[4].Length == 5 ? inputs[4][3] : 0; var x = inputs[0];
        return IOptionalOutputs.Named(attrs, new[] { x[0], x[1], v }, new[] { 2, x[0], heads, past + x[1], q / heads });
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int batch = x.Shape[0], tokens = x.Shape[1], wide = ctx.Attributes.ContainsKey(Graph.ContribLowering.Projected) ? x.Shape[2] : ctx.Inputs[1].Shape[1], heads = ctx.GetInt("num_heads");
        var (qw, kw, vw) = Widths(ctx.Attributes, wide);
        if (heads < 1 || qw % heads != 0 || vw % heads != 0) throw new InvalidOperationException($"Attention: {heads} heads for {qw} and {vw} values");
        if (ctx.GetInt("past_present_share_buffer") != 0) throw ContribAttention.Not(ctx, "past_present_share_buffer");
        if (ctx.GetInt("do_rotary") != 0) throw ContribAttention.Not(ctx, "do_rotary");
        // QAttention brings queries, keys and values already multiplied (ContribLowering)
        var all = ctx.Attributes.ContainsKey(Graph.ContribLowering.Projected) ? x : ctx.Pool.Rent(new[] { batch, tokens, wide });
        if (all != x) reg.MatMul.BatchedMatMul(x.Data, ctx.Inputs[1].Data, all.Data, 1, batch * tokens, x.Shape[2], wide);
        if (all != x && AttentionParts.Given(ctx, 2)) reg.ElementWise.AddBias(all.Data, ctx.Inputs[2].Data, all.ElementCount, wide);
        Tensor Part(int from, int width) => AttentionParts.Heads(reg, ctx, ContribAttention.Columns(reg, ctx, all, new[] { batch, tokens, width }, wide, from, width), heads);
        Tensor q = Part(0, qw), k = Part(qw, kw), v = Part(qw + kw, vw); int past = 0;
        if (AttentionParts.Given(ctx, 4) || ctx.Wants(1))
        {
            // the state is keys and then values in one tensor
            var old = AttentionParts.Given(ctx, 4) ? ctx.Inputs[4] : null; past = old?.Shape[3] ?? 0; int half = batch * heads * (past + tokens) * (qw / heads);
            if (vw != kw) throw new InvalidOperationException("Attention: a state needs keys and values of one width");
            var shape = new[] { 2, batch, heads, past + tokens, qw / heads }; if (ctx.Wants(1)) OutputShape.Set(ctx, 1, shape);
            var present = ctx.Wants(1) ? ctx.Outputs[1] : ctx.Pool.Rent(shape);
            Tensor Side(int which, Tensor fresh)
            {
                var side = new Tensor(present.Data.SubView(which * half, half), new[] { batch, heads, past + tokens, qw / heads }); int oldHalf = batch * heads * past * (qw / heads);
                if (past == 0) { AttentionParts.Copy(fresh, side); return fresh; }
                // both halves of one buffer: what is read later is a buffer of its own
                var joined = ctx.Pool.Rent(side.Shape);
                reg.Concat.Concat2(joined.Data, old!.Data.SubView(which * oldHalf, oldHalf), fresh.Data, batch * heads, qw / heads, past, tokens);
                AttentionParts.Copy(joined, side); return joined;
            }
            k = Side(0, k); v = Side(1, v);
        }
        var job = new ContribAttention.Job(batch, heads, heads, tokens, past + tokens, qw / heads, vw / heads, past, ctx.GetInt("unidirectional") != 0);
        ContribAttention.Attend(reg, ctx, q, k, v, job, ScaleOf(ctx, job.Width), AttentionParts.Given(ctx, 3) ? ContribAttention.Mask(reg, ctx, ctx.Inputs[3], batch, job.Keys) : null, ctx.GetFloat("mask_filter_value", -10000f),
            AttentionParts.Given(ctx, 5) ? ctx.Inputs[5] : null);
    }

    internal static float ScaleOf(OnnxOpContext ctx, int width) => ctx.GetFloat("scale") is var given && given != 0f ? given : 1f / MathF.Sqrt(width);
}

/// <summary>ONNX Runtime's MultiHeadAttention (com.microsoft): queries, keys and values already projected, also keys and values of another text (Whisper, T5, Stable Diffusion after its optimizer).</summary>
public class MultiHeadAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "MultiHeadAttention";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int[] Shape(int i) => i < inputs.Length ? inputs[i] : Array.Empty<int>();
        int heads = Convert.ToInt32(attrs["num_heads"]); int[] q = Shape(0), k = Shape(1), v = Shape(2), past = Shape(6);
        if (q.Length != 3 || k.Length is not (3 or 4) || v.Length is not (3 or 4)) return new[] { q };
        int keys = (k.Length == 4 ? k[2] : k[1]) + (past.Length == 4 ? past[2] : 0), wide = v.Length == 4 ? v[1] * v[3] : v[2];
        return IOptionalOutputs.Named(attrs, new[] { q[0], q[1], wide }, new[] { q[0], heads, keys, q[2] / heads }, new[] { q[0], heads, keys, wide / heads }, new[] { q[0], heads, q[1], keys });
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor q = ctx.Inputs[0]; int heads = ctx.GetInt("num_heads");
        if (AttentionParts.Given(ctx, 8) || AttentionParts.Given(ctx, 9)) throw ContribAttention.Not(ctx, "a shared state (past_sequence_length, cache_indirection)");
        Tensor? k = AttentionParts.Given(ctx, 1) ? ctx.Inputs[1] : null, v = AttentionParts.Given(ctx, 2) ? ctx.Inputs[2] : null;
        // packed: [batch, tokens, heads, 3 or 2, width], the parts side by side in every head
        Tensor Packed(Tensor all, int part)
        {
            int parts = all.Shape[3], width = all.Shape[4]; var lone = ContribAttention.Columns(reg, ctx, all, new[] { all.Shape[0], all.Shape[1], heads, width }, parts * width, part * width, width);
            return AttentionParts.Heads(reg, ctx, new Tensor(lone.Data, new[] { all.Shape[0], all.Shape[1], heads * width }), heads);
        }
        if (q.Shape.Length == 5) { (k, v, q) = (Packed(q, 1), Packed(q, 2), Packed(q, 0)); }
        else
        {
            if (k is { Shape.Length: 5 }) (k, v) = (Packed(k, 0), Packed(k, 1));
            if (k == null || v == null) throw new InvalidOperationException("MultiHeadAttention: no keys or no values");
            if (heads < 1 || q.Shape[2] % heads != 0) throw new InvalidOperationException($"MultiHeadAttention: {heads} heads for queries of {q.Shape[2]} values");
            if (AttentionParts.Given(ctx, 3))
            {
                var bias = ctx.Inputs[3].Data; int wide = q.Shape[2];
                if (k.Shape.Length != 3 || v.Shape.Length != 3) throw new InvalidOperationException("MultiHeadAttention: a bias belongs to keys and values that are not split into heads yet");
                // three parts of one buffer: a copy each, so that no launch depends on where a part begins
                ArrayView1D<float, Stride1D.Dense> Part(int from, int count) => ContribAttention.Columns(reg, ctx, ctx.Inputs[3], new[] { count }, ctx.Inputs[3].ElementCount, from, count).Data;
                q = ContribAttention.PlusBias(reg, ctx, q, Part(0, wide)); k = ContribAttention.PlusBias(reg, ctx, k, Part(wide, wide)); v = ContribAttention.PlusBias(reg, ctx, v, Part(2 * wide, v.Shape[2]));
            }
            q = AttentionParts.Heads(reg, ctx, q, heads); k = AttentionParts.Heads(reg, ctx, k, heads); v = AttentionParts.Heads(reg, ctx, v, heads);
        }
        bool past = AttentionParts.Given(ctx, 6); if (past != AttentionParts.Given(ctx, 7)) throw new InvalidOperationException("MultiHeadAttention: past_key and past_value belong together");
        int before = past ? ctx.Inputs[6].Shape[2] : 0;
        k = ContribAttention.Behind(reg, ctx, past ? ctx.Inputs[6] : null, k, 1); v = ContribAttention.Behind(reg, ctx, past ? ctx.Inputs[7] : null, v, 2);
        var job = new ContribAttention.Job(q.Shape[0], heads, heads, q.Shape[2], k.Shape[2], q.Shape[3], v.Shape[3], before, ctx.GetInt("unidirectional") != 0); float scale = ContribAttentionOperator.ScaleOf(ctx, job.Width);
        Tensor? mask = AttentionParts.Given(ctx, 4) ? ContribAttention.Mask(reg, ctx, ctx.Inputs[4], job.Batch, job.Keys) : null, added = AttentionParts.Given(ctx, 5) ? ctx.Inputs[5] : null; float filter = ctx.GetFloat("mask_filter_value", -10000f);
        if (ctx.Wants(3)) ContribAttention.Show(reg, ctx, 3, q, k, job, scale, mask, filter, added);
        ContribAttention.Attend(reg, ctx, q, k, v, job, scale, mask, filter, added);
    }
}

/// <summary>
/// ONNX Runtime's GroupQueryAttention (com.microsoft): the attention of the language models that onnxruntime-genai and Transformers.js run, with rotary positions and the cache of keys and values. Every
/// batch entry may have a length of its own. Rows of the cache behind an entry's last key keep what they held; the results of queries behind it mean nothing, as in ONNX Runtime.
/// </summary>
public class GroupQueryAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "GroupQueryAttention";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int[] Shape(int i) => i < inputs.Length ? inputs[i] : Array.Empty<int>();
        int heads = Convert.ToInt32(attrs["num_heads"]), keyHeads = Convert.ToInt32(attrs["kv_num_heads"]), before = Shape(3).Length == 4 ? Shape(3)[2] : 0; var q = Shape(0);
        int width = Shape(1).Length == 0 ? q[2] / (heads + 2 * keyHeads) : q[2] / heads, total = attrs.TryGetValue("_resolved_total", out var known) ? Convert.ToInt32(known) : before + q[1];
        var state = new[] { q[0], keyHeads, Math.Max(before, total), width };
        return IOptionalOutputs.Named(attrs, new[] { q[0], q[1], heads * width }, state, state, new[] { q[0], heads, q[1], total });
    }

    private static readonly (int, string)[] Wanted = { (5, "seqlens_k"), (6, "total_sequence_length") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted));

    private void Run(OnnxOpContext ctx, float[]?[] known)
    {
        foreach (var name in new[] { "sliding_window_cache", "kv_cache_bit_width" }) if (ctx.GetInt(name) != 0) throw ContribAttention.Not(ctx, name);
        if (AttentionParts.Given(ctx, 12) || AttentionParts.Given(ctx, 13)) throw ContribAttention.Not(ctx, "a quantized cache");
        if (AttentionParts.Given(ctx, 16)) throw ContribAttention.Not(ctx, "query_seqlens");
        if (known[0] is not { Length: > 0 } last || known[1] is not { Length: > 0 } most) throw new InvalidOperationException("GroupQueryAttention needs seqlens_k and total_sequence_length");
        int heads = ctx.GetInt("num_heads"), keyHeads = ctx.GetInt("kv_num_heads"), batch = ctx.Inputs[0].Shape[0], tokens = ctx.Inputs[0].Shape[1], total = (int)most[0];
        if (heads < 1 || keyHeads < 1 || heads % keyHeads != 0 || last.Length != batch || total < tokens || last.Any(n => n + 1 > total)) throw new InvalidOperationException($"GroupQueryAttention: {heads} and {keyHeads} heads, lengths {string.Join(",", last)}, {total} in all, {tokens} new");
        Tensor q = ctx.Inputs[0], k, v;
        if (AttentionParts.Given(ctx, 1)) (k, v) = (ctx.Inputs[1], ctx.Inputs[2]);
        else
        {
            int wide = q.Shape[2], w = wide / (heads + 2 * keyHeads);
            Tensor Part(int from, int columns) => ContribAttention.Columns(reg, ctx, ctx.Inputs[0], new[] { batch, tokens, columns }, wide, from, columns);
            (k, v, q) = (Part(heads * w, keyHeads * w), Part((heads + keyHeads) * w, keyHeads * w), Part(0, heads * w));
        }
        int width = q.Shape[2] / heads; if (k.Shape[2] != keyHeads * width || v.Shape[2] != keyHeads * width || k.Shape[1] != tokens) throw new InvalidOperationException($"GroupQueryAttention: queries [{string.Join(",", q.Shape)}] and keys [{string.Join(",", k.Shape)}] do not fit together");

        // Where an entry's new keys go: behind those it has, which for a first prompt are none
        bool prompt = total == tokens, together = prompt || last.All(n => n == last[0]); int first = prompt ? 0 : (int)last[0] + 1 - tokens;
        if (!prompt && last.Any(n => n + 1 < tokens)) throw new InvalidOperationException($"GroupQueryAttention: {tokens} new tokens in an entry of {last.Min() + 1}");
        if (AttentionParts.Given(ctx, 14)) { q = Even(ctx, q, 14, width, "q_norm_epsilon"); k = Even(ctx, k, 15, width, "k_norm_epsilon"); }
        if (ctx.GetInt("do_rotary") != 0) { var numbers = AttentionParts.Given(ctx, 9) ? ctx.Inputs[9] : null; q = ContribAttention.Turned(reg, ctx, q, heads, width, prompt, together, first, 7, numbers, ctx.Inputs[5].Data); k = ContribAttention.Turned(reg, ctx, k, keyHeads, width, prompt, together, first, 7, numbers, ctx.Inputs[5].Data); }

        var job = new ContribAttention.Job(batch, heads, keyHeads, tokens, total, width, width, first, ctx.GetInt("causal", 1) != 0); int window = job.Causal ? ctx.GetInt("local_window_size", -1) : -1;
        int before = AttentionParts.Given(ctx, 3) ? ctx.Inputs[3].Shape[2] : 0, room = Math.Max(before, total);
        k = ContribAttention.Stored(reg, ctx, k, 3, 1, job, before, room, together, first, ctx.Inputs[5].Data); v = ContribAttention.Stored(reg, ctx, v, 4, 2, job, before, room, together, first, ctx.Inputs[5].Data);
        float scale = ContribAttentionOperator.ScaleOf(ctx, width), cap = ctx.GetFloat("softcap"); bool smooth = ctx.GetInt("smooth_softmax") != 0, sink = AttentionParts.Given(ctx, 11); var added = AttentionParts.Given(ctx, 10) ? ctx.Inputs[10] : null;
        OutputShape.Set(ctx, 0, job.Result);
        bool turn = heads > 1 && tokens > 1; q = AttentionParts.Heads(reg, ctx, q, heads); var into = turn ? ctx.Pool.Rent(new[] { batch, heads, tokens, width }) : ctx.Outputs[0]; int shown = ctx.Wants(3) ? ctx.GetInt("qk_output") : 0;
        if (added == null && !smooth && !sink && cap == 0f && shown == 0 && together && scale > 0f && (job.Causal || room == total && last.All(n => n + 1 == total)))
            // the cache may be longer than the text: a causal query does not look behind itself
            reg.FusedAttention.Forward(q.Data, k.Data, v.Data, into.Data, batch * heads, batch * keyHeads, tokens, room, width, job.Causal, window > 0 ? window : int.MaxValue, first, scale);
        else
        {
            if (room > total) { k = ContribAttention.Shorter(reg, ctx, k, job); v = ContribAttention.Shorter(reg, ctx, v, job); }
            var scores = ContribAttention.Scores(reg, ctx, q, k, job, scale);
            if (cap > 0f) reg.MaskedAttention.Cap(scores.Data, job.Scores, cap);
            if (shown != 0) OutputShape.Set(ctx, 3, job.ScoresShape);
            var seen = new MaskedAttentionKernels.Visible
            {
                Heads = heads, Queries = tokens, Keys = total, First = first, Counted = prompt ? 2 : 1, CountMore = 1, Causal = job.Causal ? 1 : 0, Before = window > 0 ? window - 1 : -1, Behind = -1, Sink = sink ? 2 : smooth ? 1 : 0,
            };
            if (added != null) ContribAttention.Fit(ref seen, added.Shape, job, 2);
            if (shown == 1)
            {
                if (added != null) { var all = seen; all.Counted = all.Causal = 0; all.Before = -1; reg.MaskedAttention.Biased(scores.Data, added.Data, AttentionParts.NothingElse(reg), batch, all); seen.Mask = 0; added = null; }
                AttentionParts.Copy(scores, ctx.Outputs[3]);
                if (together) reg.MaskedAttention.ZeroHidden(ctx.Outputs[3].Data, job.Scores, tokens, total, first, seen.Before, job.Causal);
            }
            ContribAttention.Weigh(reg, ctx, scores, v, job, seen, added?.Data, ctx.Inputs[5].Data, sink ? ctx.Inputs[11].Data : null, into);
            if (shown == 2) AttentionParts.Copy(scores, ctx.Outputs[3]);
        }
        if (turn) reg.Transpose.Transpose(into.Data, ctx.Outputs[0].Data, into.Shape, new[] { 0, 2, 1, 3 });
    }

    /// <summary>Each head's values over their root mean square, times the learned weights.</summary>
    private Tensor Even(OnnxOpContext ctx, Tensor x, int weights, int width, string epsilon)
    {
        var result = ctx.Pool.Rent(x.Shape);
        if (!AttentionParts.Given(ctx, weights)) throw new InvalidOperationException("GroupQueryAttention: q_norm_weight and k_norm_weight belong together");
        if (x.ElementCount > 0) reg.Normalization.RMSNorm(x.Data, result.Data, ctx.Inputs[weights].Data, x.ElementCount / width, width, ctx.GetFloat(epsilon, ctx.GetFloat("qk_norm_epsilon", 1e-6f)));
        return result;
    }
}

/// <summary>ONNX Runtime's RotaryEmbedding (com.microsoft): as ONNX's, with the position numbers before the tables and, if there is only one, as the number of the first position.</summary>
public class ContribRotaryEmbeddingOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "com.microsoft.RotaryEmbedding";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; Tensor numbers = ctx.Inputs[1], cos = ctx.Inputs[2], sin = ctx.Inputs[3]; bool packed = x.Shape.Length == 3;
        int turned = ctx.GetInt("rotary_embedding_dim"), heads = packed ? ctx.GetInt("num_heads") : x.Shape[1], head = packed ? heads > 0 ? x.Shape[2] / heads : cos.Shape[^1] * 2 : x.Shape[3];
        if (packed && heads == 0) heads = x.Shape[2] / head;
        if (turned == 0) turned = head;
        if (turned > head || cos.Shape[^1] != turned / 2 || sin.Shape[^1] != turned / 2 || heads * head != (packed ? x.Shape[2] : heads * head)) throw new InvalidOperationException($"RotaryEmbedding: tables of {cos.Shape[^1]} angles do not fit {turned} of the {head} values of a head");
        int tokens = packed ? x.Shape[1] : x.Shape[2]; OutputShape.Set(ctx, 0, x.Shape);
        reg.Sequence.Rotate(x.Data, cos.Data, sin.Data, numbers.Data, ctx.Outputs[0].Data, x.ElementCount, new SequenceKernels.Turn
        {
            Head = head, Turned = turned, Positions = tokens, PositionStride = packed ? heads * head : head, BatchStride = tokens * heads * head, Neighbours = ctx.GetInt("interleaved"), TableBatches = 1,
            Numbered = numbers.ElementCount == 1 ? 2 : 1, NumberedBatches = Math.Max(1, numbers.ElementCount / Math.Max(tokens, 1)),
        });
    }
}
