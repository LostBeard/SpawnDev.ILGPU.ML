using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX Runtime's MultiHeadLatentAttention (DeepSeek V2 and V3): all heads look at one row a token, whose channels are the key and, a part of them, the value. The cache is that of GroupQueryAttention with one head.
/// </summary>
public class MultiHeadLatentAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "MultiHeadLatentAttention";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int[] q = inputs[0], k = inputs[1]; int before = inputs.Length > 2 && inputs[2].Length == 4 ? inputs[2][2] : 0;
        return IOptionalOutputs.Named(attrs, new[] { q[0], q[1], Convert.ToInt32(attrs["num_heads"]) * Convert.ToInt32(attrs["v_head_size"]) }, new[] { k[0], 1, before + q[1], k[2] });
    }

    private static readonly (int, string)[] Wanted = { (3, "seqlens_k"), (4, "total_sequence_length") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted).ConfigureAwait(false));

    private void Run(OnnxOpContext ctx, float[]?[] known)
    {
        Tensor q = ctx.Inputs[0], k = ctx.Inputs[1]; int heads = ctx.GetInt("num_heads"), batch = q.Shape[0], tokens = q.Shape[1], width = k.Shape[2], wide = ctx.GetInt("v_head_size"), at = ctx.GetInt("v_offset"); float scale = ctx.GetFloat("scale");
        if (known[0] is not { Length: > 0 } last || known[1] is not { Length: > 0 } most) throw new InvalidOperationException("MultiHeadLatentAttention needs seqlens_k and total_sequence_length");
        int total = (int)most[0]; bool prompt = total == tokens;
        if (heads < 1 || q.Shape[2] != heads * width || k.Shape[1] != tokens || wide < 1 || at < 0 || at + wide > width || scale <= 0f || last.Length != batch || total < tokens || last.Any(n => n + 1 > total || !prompt && n + 1 < tokens || n < 0))
            throw new InvalidOperationException($"MultiHeadLatentAttention: queries [{string.Join(",", q.Shape)}] of {heads} heads, rows [{string.Join(",", k.Shape)}], values {at}..{at + wide}, lengths {string.Join(",", last)} of {total}");
        bool together = prompt || last.All(n => n == last[0]); int first = prompt ? 0 : (int)last[0] + 1 - tokens, before = AttentionParts.Given(ctx, 2) ? ctx.Inputs[2].Shape[2] : 0, room = Math.Max(before, total);
        var job = new ContribAttention.Job(batch, heads, 1, tokens, total, width, wide, first, true); k = ContribAttention.Stored(reg, ctx, k, 2, 1, job, before, room, together, first, ctx.Inputs[3].Data);
        if (room > total) k = ContribAttention.Shorter(reg, ctx, k, job);
        var v = ContribAttention.Columns(reg, ctx, k, new[] { batch, 1, total, wide }, width, at, wide); q = AttentionParts.Heads(reg, ctx, q, heads); OutputShape.Set(ctx, 0, job.Result);
        bool turn = heads > 1 && tokens > 1; var into = turn ? ctx.Pool.Rent(new[] { batch, heads, tokens, wide }) : ctx.Outputs[0];
        ContribAttention.Weigh(reg, ctx, ContribAttention.Scores(reg, ctx, q, k, job, scale), v, job, new MaskedAttentionKernels.Visible { Heads = heads, Queries = tokens, Keys = total, First = first, Counted = prompt ? 2 : 1, CountMore = 1, Causal = 1, Before = -1, Behind = -1 },
            null, ctx.Inputs[3].Data, null, into);
        if (turn) reg.Transpose.Transpose(into.Data, ctx.Outputs[0].Data, into.Shape, new[] { 0, 2, 1, 3 });
    }
}

/// <summary>ONNX Runtime's DecoderMaskedMultiHeadAttention: one new token a run, in a cache with room for all of them, also for the beams of a beam search, whose tokens each come from the beam that a table names.</summary>
public class DecoderMaskedMultiHeadAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "DecoderMaskedMultiHeadAttention";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int[] Shape(int i) => i < inputs.Length ? inputs[i] : Array.Empty<int>(); int heads = Convert.ToInt32(attrs["num_heads"]); int[] q = Shape(0), k = Shape(1), v = Shape(2), past = Shape(5); bool shared = attrs.TryGetValue("past_present_share_buffer", out var s) && Convert.ToInt32(s) != 0;
        int wide = v.Length == 4 ? v[1] * v[3] : v.Length == 3 ? v[2] : q[2] / 3, rows = past.Length == 4 ? shared ? past[2] : past[2] + 1 : 1, seen = k.Length == 4 ? k[2] : rows, head = (k.Length == 0 ? q[2] / 3 : q[2]) / heads;
        return IOptionalOutputs.Named(attrs, new[] { q[0], q[1], wide }, new[] { q[0], heads, rows, head }, new[] { q[0], heads, rows, wide / heads }, new[] { q[0], heads, 1, seen });
    }

    private static readonly (int, string)[] Wanted = { (7, "past_sequence_length") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted)[0]);

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, (await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted).ConfigureAwait(false))[0]);

    private void Run(OnnxOpContext ctx, float[]? known)
    {
        Tensor q = ctx.Inputs[0]; int heads = ctx.GetInt("num_heads"), batch = q.Shape[0]; Tensor? k = AttentionParts.Given(ctx, 1) ? ctx.Inputs[1] : null, v = AttentionParts.Given(ctx, 2) ? ctx.Inputs[2] : null; float filter = ctx.GetFloat("mask_filter_value", -10000f);
        if (q.Shape.Length != 3 || q.Shape[1] != 1) throw new InvalidOperationException($"DecoderMaskedMultiHeadAttention: queries [{string.Join(",", q.Shape)}], one token a run is what it takes");
        if (k == null || v == null) { var all = q; int part = all.Shape[2] / 3; Tensor Part(int from) => ContribAttention.Columns(reg, ctx, all, new[] { batch, 1, part }, 3 * part, from, part); (k, v, q) = (Part(part), Part(2 * part), Part(0)); }
        int width = q.Shape[2]; bool state = AttentionParts.Given(ctx, 5), shared = ctx.GetInt("past_present_share_buffer") != 0;
        if (heads < 1 || width % heads != 0) throw new InvalidOperationException($"DecoderMaskedMultiHeadAttention: {heads} heads for {width} values");
        if (AttentionParts.Given(ctx, 10))
        {
            var bias = ctx.Inputs[10]; ArrayView1D<float, Stride1D.Dense> Part(int from, int count) => ContribAttention.Columns(reg, ctx, bias, new[] { count }, bias.ElementCount, from, count).Data;
            q = ContribAttention.PlusBias(reg, ctx, q, Part(0, width)); if (k.Shape.Length == 3) { k = ContribAttention.PlusBias(reg, ctx, k, Part(width, width)); v = ContribAttention.PlusBias(reg, ctx, v, Part(2 * width, v.Shape[2])); }
        }
        q = AttentionParts.Heads(reg, ctx, q, heads); Tensor? mask = AttentionParts.Given(ctx, 3) ? ctx.Inputs[3] : null, added = AttentionParts.Given(ctx, 4) ? ctx.Inputs[4] : null; int before = 0; bool beams = AttentionParts.Given(ctx, 9);
        if (k.Shape.Length == 3)
        {
            k = AttentionParts.Heads(reg, ctx, k, heads); v = AttentionParts.Heads(reg, ctx, v, heads);
            if (state && shared)
            {
                int room = ctx.Inputs[5].Shape[2]; before = known is { Length: > 0 } ? (int)known[0] : throw new InvalidOperationException("DecoderMaskedMultiHeadAttention: past_sequence_length is needed where past and present share their room");
                if (before < 0 || before >= room) throw new InvalidOperationException($"DecoderMaskedMultiHeadAttention: {before} tokens and a new one in a cache for {room}");
                Tensor Cache(Tensor fresh, int past, int present)
                {
                    int w = fresh.Shape[3]; var shape = new[] { batch, heads, room, w }; bool named = ctx.Wants(present); if (named) OutputShape.Set(ctx, present, shape); var all = named ? ctx.Outputs[present] : ctx.Pool.Rent(shape);
                    reg.Sequence.WriteCache(ctx.Inputs[past].Data, fresh.Data, AttentionParts.NothingElse(reg), all.Data, all.ElementCount, new SequenceKernels.Cache { Entry = heads * room * w, Length = room, Past = room, New = 1, Inner = w, Same = 1, Shift = before });
                    var rows = new ContribAttention.Job(batch, heads, heads, 1, before + 1, w, w, before, false); if (!beams) return room == before + 1 ? all : ContribAttention.Shorter(reg, ctx, all, rows);
                    var table = ctx.Inputs[9]; var own = ctx.Pool.Rent(new[] { batch, heads, before + 1, w });
                    reg.MaskedAttention.Trace(all.Data, table.Data, own.Data, own.ElementCount, new MaskedAttentionKernels.Beams { Heads = heads, Room = room, Width = w, Keys = before + 1, Count = table.Shape[1], Stride = table.Shape[2] }); return own;
                }
                k = Cache(k, 5, 1); v = Cache(v, 6, 2);
            }
            else { if (state) before = ctx.Inputs[5].Shape[2]; k = ContribAttention.Behind(reg, ctx, state ? ctx.Inputs[5] : null, k, 1); v = ContribAttention.Behind(reg, ctx, state ? ctx.Inputs[6] : null, v, 2); }
        }
        var job = new ContribAttention.Job(batch, heads, heads, 1, k.Shape[2], q.Shape[3], v.Shape[3], before, false); float scale = ContribAttentionOperator.ScaleOf(ctx, job.Width);
        mask = mask == null ? null : ContribAttention.Mask(reg, ctx, mask, batch, job.Keys);
        if (ctx.Wants(3) && ctx.GetInt("output_qk") != 0) ContribAttention.Show(reg, ctx, 3, q, k, job, scale, mask, filter, added);
        ContribAttention.Attend(reg, ctx, q, k, v, job, scale, mask, filter, added);
    }
}

/// <summary>ONNX Runtime's SparseAttention (Phi 3 small): GroupQueryAttention in which a head sees only the blocks of tokens that its layout names, given as compressed rows.</summary>
public class SparseAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "SparseAttention";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int heads = Convert.ToInt32(attrs["num_heads"]), keyHeads = Convert.ToInt32(attrs["kv_num_heads"]); var q = inputs[0]; int width = inputs[1].Length == 0 ? q[2] / (heads + 2 * keyHeads) : q[2] / heads;
        return IOptionalOutputs.Named(attrs, new[] { q[0], q[1], heads * width }, inputs[3], inputs[4]);
    }

    private static readonly (int, string)[] Wanted = { (5, "block_row_indices"), (6, "block_col_indices"), (7, "total_sequence_length"), (8, "key_total_sequence_lengths") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted).ConfigureAwait(false));

    private void Run(OnnxOpContext ctx, float[]?[] known)
    {
        int heads = ctx.GetInt("num_heads"), keyHeads = ctx.GetInt("kv_num_heads"), block = ctx.GetInt("sparse_block_size"), batch = ctx.Inputs[0].Shape[0], tokens = ctx.Inputs[0].Shape[1]; Tensor q = ctx.Inputs[0], k, v;
        if (known.Any(x => x is not { Length: > 0 })) throw new InvalidOperationException("SparseAttention needs its blocks and lengths"); float[] rows = known[0]!, columns = known[1]!, lengths = known[3]!; int total = (int)known[2]![0]; bool prompt = total == tokens;
        if (heads < 1 || keyHeads < 1 || heads % keyHeads != 0 || block < 1 || lengths.Length != batch || lengths.Any(n => n > total || n < (prompt ? 1 : tokens))) throw new InvalidOperationException($"SparseAttention: {heads} and {keyHeads} heads, blocks of {block}, lengths {string.Join(",", lengths)} of {total}, {tokens} new tokens");
        if (AttentionParts.Given(ctx, 1)) (k, v) = (ctx.Inputs[1], ctx.Inputs[2]);
        else
        {
            int wide = q.Shape[2], w = wide / (heads + 2 * keyHeads); var all = q; Tensor Part(int from, int count) => ContribAttention.Columns(reg, ctx, all, new[] { batch, tokens, count }, wide, from, count);
            (k, v, q) = (Part(heads * w, keyHeads * w), Part((heads + keyHeads) * w, keyHeads * w), Part(0, heads * w));
        }
        int width = q.Shape[2] / heads, room = ctx.Inputs[3].Shape[2]; bool together = prompt || lengths.All(n => n == lengths[0]); int first = prompt ? 0 : (int)lengths[0] - tokens;
        if (room < total) throw new InvalidOperationException($"SparseAttention: {total} tokens in a cache for {room}");
        // the kernels want the number of the last key, as GroupQueryAttention has it
        var last = ctx.Pool.Rent(new[] { batch }); reg.Contrib.Affine(ctx.Inputs[8].Data, last.Data, batch, 1f, -1f);
        if (ctx.GetInt("do_rotary") != 0) { q = ContribAttention.Turned(reg, ctx, q, heads, width, prompt, together, first, 9, null, last.Data); k = ContribAttention.Turned(reg, ctx, k, keyHeads, width, prompt, together, first, 9, null, last.Data); }
        var job = new ContribAttention.Job(batch, heads, keyHeads, tokens, total, width, width, first, true);
        k = ContribAttention.Stored(reg, ctx, k, 3, 1, job, room, room, together, first, last.Data); v = ContribAttention.Stored(reg, ctx, v, 4, 2, job, room, room, together, first, last.Data);
        if (room > total) { k = ContribAttention.Shorter(reg, ctx, k, job); v = ContribAttention.Shorter(reg, ctx, v, job); }

        int layouts = ctx.Inputs[5].Shape[0], side = ctx.Inputs[5].Shape[1] - 1, stride = ctx.Inputs[6].Shape[1]; if (layouts < 1 || side < 1 || heads % layouts != 0 || (total + block - 1) / block > side) throw new InvalidOperationException($"SparseAttention: {layouts} layouts of {side} blocks for {heads} heads and {total} tokens");
        var table = new float[layouts * side * side];
        for (int l = 0; l < layouts; l++)
            for (int r = 0; r < side; r++)
            {
                int from = (int)rows[l * (side + 1) + r], to = (int)rows[l * (side + 1) + r + 1]; if (from < 0 || to < from || to > stride) throw new InvalidOperationException($"SparseAttention: block_row_indices {from} to {to} in layout {l}");
                for (int c = from; c < to; c++) { int column = (int)columns[l * stride + c]; if (column < 0 || column >= side) throw new InvalidOperationException($"SparseAttention: block column {column} of {side}"); table[(l * side + r) * side + column] = 1f; }
            }
        int entries = together ? 1 : batch; var mask = ctx.Pool.Rent(new[] { entries, heads, tokens, total });
        if (mask.ElementCount > 0) reg.MaskedAttention.ByBlocks(reg.ParamsView(table), last.Data, mask.Data, mask.ElementCount, new MaskedAttentionKernels.Blocks { Layouts = layouts, Side = side, Block = block, Heads = heads, Queries = tokens, Keys = total, First = first, Counted = together ? 0 : 1 });
        q = AttentionParts.Heads(reg, ctx, q, heads); OutputShape.Set(ctx, 0, job.Result); bool turn = heads > 1 && tokens > 1; var into = turn ? ctx.Pool.Rent(new[] { batch, heads, tokens, width }) : ctx.Outputs[0];
        var seen = new MaskedAttentionKernels.Visible { Heads = heads, Queries = tokens, Keys = total, First = first, Counted = prompt ? 2 : 1, CountMore = 1, Causal = 1, Before = -1, Behind = -1 }; ContribAttention.Fit(ref seen, mask.Shape, job, 1);
        ContribAttention.Weigh(reg, ctx, ContribAttention.Scores(reg, ctx, q, k, job, ContribAttentionOperator.ScaleOf(ctx, width)), v, job, seen, mask.Data, last.Data, null, into);
        if (turn) reg.Transpose.Transpose(into.Data, ctx.Outputs[0].Data, into.Shape, new[] { 0, 2, 1, 3 });
    }
}

/// <summary>ONNX Runtime's FastWalshHadamard: the transform of blocks of the last dimension, over the root of their size, with factors a column before and behind it.</summary>
public class FastWalshHadamardOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "FastWalshHadamard";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        OutputShape.Set(ctx, 0, ctx.Inputs[0].Shape); Tensor? Given(int i) => AttentionParts.Given(ctx, i) ? ctx.Inputs[i] : null;
        Transform(reg, ctx, ctx.Inputs[0], ctx.GetInt("block_size"), Given(1), Given(2), ctx.Outputs[0]);
    }

    internal static void Transform(OperatorRegistry reg, OnnxOpContext ctx, Tensor x, int size, Tensor? before, Tensor? behind, Tensor y)
    {
        int wide = x.Shape[^1], count = x.ElementCount;
        if (size is < 1 or > 4096 || (size & (size - 1)) != 0 || wide % size != 0) throw new InvalidOperationException($"{ctx.OpType}: a Hadamard transform of blocks of {size} in rows of {wide}");
        foreach (var factors in new[] { before, behind }) if (factors != null && factors.ElementCount != wide) throw new InvalidOperationException($"{ctx.OpType}: {factors.ElementCount} factors for rows of {wide}");
        if (count == 0) return;
        if (before != null) { var scaled = ctx.Pool.Rent(x.Shape); AttentionParts.Copy(x, scaled); reg.Contrib.ScaleRows(scaled.Data, before.Data, count, wide); x = scaled; }
        if (size == 1) AttentionParts.Copy(x, y); else reg.Hadamard.ForwardBatch(x.Data, y.Data, count / size, size);
        if (behind != null) reg.Contrib.ScaleRows(y.Data, behind.Data, count, wide);
    }
}
