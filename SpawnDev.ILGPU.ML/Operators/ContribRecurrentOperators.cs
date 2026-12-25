using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// ONNX Runtime's recurrent operators (com.microsoft): linear attention, gated delta networks and causal filters with a state, for one text or for many of different length side by side.

/// <summary>com.microsoft LinearAttention: as ONNX's, with fewer key heads than value heads if the widths say so, and the states after the last tokens if a window of them is asked for.</summary>
public class ContribLinearAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "com.microsoft.LinearAttention";

    private static SequenceKernels.Recurrence Of(int[] q, int[] k, int[] v, int queryHeads, int heads)
    {
        int width = queryHeads > 0 && q.Length == 3 ? q[2] / queryHeads : 0, keyHeads = width > 0 && k.Length == 3 ? k[2] / width : 0;
        if (width < 1 || keyHeads < 1 || heads < 1 || v.Length != 3 || q[2] != queryHeads * width || k[2] != keyHeads * width || v[2] % heads != 0 || heads % keyHeads != 0 || Math.Max(heads, queryHeads) % Math.Min(heads, queryHeads) != 0 || q[1] != k[1] || q[1] != v[1])
            throw new InvalidOperationException($"LinearAttention: query [{string.Join(",", q)}], key [{string.Join(",", k)}] and value [{string.Join(",", v)}] with {queryHeads} and {heads} heads do not fit together");
        return new SequenceKernels.Recurrence { Tokens = q[1], QueryHeads = queryHeads, KeyHeads = keyHeads, ValueHeads = heads, OutHeads = Math.Max(queryHeads, heads), KeyWidth = width, ValueWidth = v[2] / heads, KeyStep = v[2] / heads, ValueStep = 1 };
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int Number(string name) => attrs.TryGetValue(name, out var value) ? Convert.ToInt32(value) : 0;
        var s = Of(inputs[0], inputs[1], inputs[2], Number("q_num_heads"), Number("kv_num_heads")); int batch = inputs[0][0], slots = Number("state_window"); var state = new[] { batch, s.ValueHeads, s.KeyWidth, s.ValueWidth };
        return IOptionalOutputs.Named(attrs, new[] { batch, s.Tokens, s.OutHeads * s.ValueWidth }, slots > 0 ? state.Prepend(slots).ToArray() : state);
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor q = ctx.Inputs[0], k = ctx.Inputs[1], v = ctx.Inputs[2]; var s = Of(q.Shape, k.Shape, v.Shape, ctx.GetInt("q_num_heads"), ctx.GetInt("kv_num_heads")); int batch = q.Shape[0], tokens = batch * s.Tokens, slots = ctx.GetInt("state_window");
        var (fades, replaces) = Rule(ctx); var shape = new[] { batch, s.ValueHeads, s.KeyWidth, s.ValueWidth }; int size = TensorHelpers.ElementCount(shape);
        if (fades && !AttentionParts.Given(ctx, 4) || replaces && !AttentionParts.Given(ctx, 5)) throw new InvalidOperationException("LinearAttention: the rule needs a decay or beta that is not there");
        OutputShape.Set(ctx, 0, new[] { batch, s.Tokens, s.OutHeads * s.ValueWidth });
        if (ctx.Wants(1)) OutputShape.Set(ctx, 1, slots > 0 ? shape.Prepend(slots).ToArray() : shape);
        var state = ctx.Wants(1) && slots == 0 ? ctx.Outputs[1] : ctx.Pool.Rent(shape);
        if (AttentionParts.Given(ctx, 3))
        {
            var past = ctx.Inputs[3]; if (past.ElementCount != size * Math.Max(slots, 1)) throw new InvalidOperationException($"LinearAttention: past_state [{string.Join(",", past.Shape)}]");
            if (size > 0) state.Data.SubView(0, size).CopyFrom(past.Data.SubView(past.ElementCount - size, size));
        }
        else reg.ElementWise.Fill(state.Data, size, 0f);
        s.Scale = ctx.GetFloat("scale"); if (s.Scale == 0f) s.Scale = 1f / MathF.Sqrt(s.KeyWidth);
        bool window = ctx.Wants(1) && slots > 0; s.Trail = window ? 1 : 0; var trail = window ? ctx.Pool.Rent(new[] { Math.Max(1, tokens * (size / Math.Max(batch, 1))) }).Data : AttentionParts.Nothing(reg);
        if (tokens > 0)
        {
            s.DecayWidth = fades ? ctx.Inputs[4].ElementCount / (tokens * s.ValueHeads) : 0; s.RateWidth = replaces ? ctx.Inputs[5].ElementCount / tokens : 0;
            if (fades && s.DecayWidth != 1 && s.DecayWidth != s.KeyWidth || replaces && s.RateWidth != 1 && s.RateWidth != s.ValueHeads) throw new InvalidOperationException("LinearAttention: decay or beta has another number of heads");
            var sequence = AttentionParts.SideBySide(ctx, out var starts, q, k, v, fades ? ctx.Inputs[4] : null, replaces ? ctx.Inputs[5] : null); (s.Keys, s.Values, s.Decays, s.Rates) = (starts[1], starts[2], starts[3], starts[4]);
            reg.Sequence.LinearAttention(sequence.Data, state.Data, ctx.Outputs[0].Data, trail, ctx.Pool.Rent(new[] { batch * s.ValueHeads * s.ValueWidth }).Data, batch, s);
        }
        if (window) reg.Streams.Window(trail, state.Data, ctx.Outputs[1].Data, slots, batch, s);
    }

    internal static (bool Fades, bool Replaces) Rule(OnnxOpContext ctx) => ctx.GetString("update_rule", "gated_delta") switch { "linear" => (false, false), "gated" => (true, false), "delta" => (false, true), "gated_delta" => (true, true), var rule => throw ContribAttention.Not(ctx, $"the update_rule {rule}") };
}

/// <summary>
/// com.microsoft GatedDeltaNet: a gated delta network over the tokens of many texts, one behind the other, each with a state [value heads, value width, key width] of its own. It can record what its first
/// tokens did to the state, take over recorded tokens of the call before, and follow a tree of guessed tokens.
/// </summary>
public class ContribGatedDeltaNetOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "com.microsoft.GatedDeltaNet";

    // query (or all three side by side), key, value, ranges, decay, beta, state before, a, bias, how many to record, whether to record, recorded before, how many of them, parents
    private static (SequenceKernels.Recurrence Parts, int Batch, int Tokens, int[] Leading, int DecayWidth, bool Together) Of(Func<int, int[]?> shape)
    {
        int[] q = shape(0)!; int[]? k = shape(1), v = shape(2), ranges = shape(3), decay = shape(4), before = shape(6); bool together = k == null && v == null; var leading = q[..Math.Max(0, q.Length - (together ? 1 : 2))]; int tokens = TensorHelpers.ElementCount(leading);
        InvalidOperationException Wrong(string what) => new($"GatedDeltaNet: {what}: query [{string.Join(",", q)}], key [{string.Join(",", k ?? Array.Empty<int>())}], value [{string.Join(",", v ?? Array.Empty<int>())}], initial_state [{string.Join(",", before ?? Array.Empty<int>())}]");
        if (leading.Length is not (1 or 2) || !together && (k?.Length != q.Length || v?.Length != q.Length) || together && before?.Length != 4) throw Wrong("the shapes do not fit together");
        int heads = together ? before![1] : v![^2], valueWidth = together ? before![2] : v![^1], keyWidth = together ? before![3] : q[^1], keyHeads = together ? (q[^1] - heads * valueWidth) / Math.Max(1, 2 * keyWidth) : q[^2];
        if (keyHeads < 1 || heads < 1 || heads % keyHeads != 0 || (together ? q[^1] != 2 * keyHeads * keyWidth + heads * valueWidth : k![^2] != keyHeads || k[^1] != keyWidth || TensorHelpers.ElementCount(k) != tokens * keyHeads * keyWidth || TensorHelpers.ElementCount(v!) != tokens * heads * valueWidth)) throw Wrong("the heads do not fit together");
        int batch = ranges != null ? ranges[0] - 1 : leading.Length == 2 ? leading[0] : before != null ? before[0] : throw Wrong("nothing says how many texts there are");
        if (batch < 1 || ranges == null && tokens % batch != 0 || before != null && !before.SequenceEqual(new[] { batch, heads, valueWidth, keyWidth })) throw Wrong($"{batch} texts");
        return (new SequenceKernels.Recurrence { Tokens = ranges != null ? tokens : tokens / batch, QueryHeads = keyHeads, KeyHeads = keyHeads, ValueHeads = heads, OutHeads = heads, KeyWidth = keyWidth, ValueWidth = valueWidth, KeyStep = 1, ValueStep = keyWidth },
            batch, tokens, leading, decay != null && decay.Length == leading.Length + 2 ? keyWidth : 1, together);
    }

    private static int Row(SequenceKernels.Recurrence s, int decayWidth, int capacity) => checked(capacity * (s.ValueHeads * decayWidth + s.KeyHeads * s.KeyWidth + s.ValueHeads * s.ValueWidth));

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var (s, batch, _, leading, decays, _) = Of(i => i < inputs.Length && inputs[i].Length > 0 ? inputs[i] : null); int capacity = attrs.TryGetValue("state_update_capacity", out var c) ? Convert.ToInt32(c) : 0;
        return IOptionalOutputs.Named(attrs, leading.Concat(new[] { s.OutHeads, s.ValueWidth }).ToArray(), new[] { batch, s.ValueHeads, s.ValueWidth, s.KeyWidth }, new[] { batch, Row(s, decays, capacity) });
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, (10, "state_update_active"))[0]);
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, (await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, (10, "state_update_active")).ConfigureAwait(false))[0]);

    private void Run(OnnxOpContext ctx, float[]? active)
    {
        Tensor? Given(int i) => AttentionParts.Given(ctx, i) ? ctx.Inputs[i] : null;
        var (s, batch, tokens, leading, decays, together) = Of(i => Given(i)?.Shape); var (fades, replaces) = ContribLinearAttentionOperator.Rule(ctx); int capacity = ctx.GetInt("state_update_capacity"), perToken = s.KeyHeads * s.KeyWidth, values = s.ValueHeads * s.ValueWidth;
        if (fades != (Given(4) != null) || replaces != (Given(5) != null) || (capacity > 0) != (Given(9) != null) || (Given(11) != null) != (Given(12) != null) || Given(11) != null && (capacity < 1 || Given(6) == null)) throw new InvalidOperationException("GatedDeltaNet: decay, beta, capture_count or the pending updates do not fit the attributes");
        string gate = ctx.GetString("gate_activation", "none"); bool soft = gate is "softplus" or "qwen", bounded = gate is "sigmoid" or "kda"; if (!soft && !bounded && gate != "none") throw ContribAttention.Not(ctx, $"the gate_activation {gate}");
        string rate = ctx.GetString("beta_activation", "none"); if (rate is not ("none" or "sigmoid")) throw ContribAttention.Not(ctx, $"the beta_activation {rate}");
        var shape = new[] { batch, s.ValueHeads, s.ValueWidth, s.KeyWidth }; int all = TensorHelpers.ElementCount(shape), size = all / batch, row = Row(s, decays, capacity);
        OutputShape.Set(ctx, 0, leading.Concat(new[] { s.OutHeads, s.ValueWidth }).ToArray()); if (ctx.Wants(1)) OutputShape.Set(ctx, 1, shape); if (ctx.Wants(2)) OutputShape.Set(ctx, 2, new[] { batch, row });

        // Everything that comes with the tokens in one buffer: queries, keys, values, decays, rates, and the numbers that say which tokens belong together
        int at = 0; int Place(int count) { int here = at; at = checked(at + count); return here; }
        int queries = Place(tokens * perToken); s.Keys = Place(tokens * perToken); s.Values = Place(tokens * values); s.DecayWidth = fades ? decays : 0; s.RateWidth = replaces ? s.ValueHeads : 0;
        s.Decays = Place(tokens * s.ValueHeads * s.DecayWidth); s.Rates = Place(tokens * s.RateWidth); var record = new StreamKernels.Record { Capacity = capacity, Row = row, DecayWidth = decays };
        int ranges = Place(Given(3) != null ? batch + 1 : 0), parents = Place(Given(13) != null ? tokens : 0); record.Counts = Place(Given(9) != null ? batch : 0); record.Pending = Place(Given(12) != null ? batch : 0); s.Ranges = Given(3) != null ? ranges : 0; s.Parents = Given(13) != null ? parents : 0;
        var plan = ctx.Pool.Rent(new[] { Math.Max(1, at) }); void Put(Tensor from, int to, int count) { if (from.ElementCount != count) throw new InvalidOperationException($"GatedDeltaNet: an input [{string.Join(",", from.Shape)}] should have {count} values"); if (count > 0) plan.Data.SubView(to, count).CopyFrom(from.Data.SubView(0, count)); }
        void Slice(int into, int start, int wide) => reg.Streams.Pick(ctx.Inputs[0].Data, plan.Data, tokens * wide, new StreamKernels.Part { Into = into, IntoRow = wide, Row = ctx.Inputs[0].Shape[^1], Start = start, Wide = wide });
        if (together) { Slice(queries, 0, perToken); Slice(s.Keys, perToken, perToken); Slice(s.Values, 2 * perToken, values); }
        else { Put(ctx.Inputs[0], queries, tokens * perToken); Put(ctx.Inputs[1], s.Keys, tokens * perToken); Put(ctx.Inputs[2], s.Values, tokens * values); }
        if (ctx.GetInt("qk_l2_norm") != 0) reg.Streams.Unit(plan.Data, ctx.Pool.Rent(new[] { Math.Max(1, 2 * tokens * s.KeyHeads) }).Data, queries, 2 * tokens * s.KeyHeads, s.KeyWidth, bounded ? 1e-6f : 1e-12f);       // the keys stand behind the queries
        if (fades && gate == "none") Put(ctx.Inputs[4], s.Decays, tokens * s.ValueHeads * decays);
        else if (fades)
        {
            Tensor a = Given(7) ?? throw new InvalidOperationException("GatedDeltaNet: the gate needs a_log"), bias = Given(8) ?? throw new InvalidOperationException("GatedDeltaNet: the gate needs dt_bias"); int width = bias.ElementCount / s.ValueHeads;
            if (a.ElementCount != s.ValueHeads || bias.ElementCount != s.ValueHeads * width || width != 1 && width != decays || ctx.Inputs[4].ElementCount != tokens * s.ValueHeads * decays) throw new InvalidOperationException($"GatedDeltaNet: a_log [{string.Join(",", a.Shape)}] and dt_bias [{string.Join(",", bias.Shape)}] for {s.ValueHeads} heads");
            reg.Streams.Gates(ctx.Inputs[4].Data, a.Data, bias.Data, plan.Data, tokens * s.ValueHeads * decays, new StreamKernels.Gate { Into = s.Decays, Heads = s.ValueHeads, Width = decays, BiasWidth = width, Bounded = bounded ? 1 : 0, Low = ctx.GetFloat("gate_lower_bound", -5f) });
        }
        if (replaces && rate == "none") Put(ctx.Inputs[5], s.Rates, tokens * s.ValueHeads); else if (replaces && tokens > 0) reg.Activations.Sigmoid(ctx.Inputs[5].Data, plan.Data.SubView(s.Rates, tokens * s.ValueHeads), tokens * s.ValueHeads);
        if (Given(3) != null) Put(ctx.Inputs[3], ranges, batch + 1); if (Given(13) != null) Put(ctx.Inputs[13], parents, tokens); if (Given(9) != null) Put(ctx.Inputs[9], record.Counts, batch); if (Given(12) != null) Put(ctx.Inputs[12], record.Pending, batch);

        var state = ctx.Wants(1) ? ctx.Outputs[1] : ctx.Pool.Rent(shape); if (Given(6) is { } before) AttentionParts.Copy(before, state); else reg.ElementWise.Fill(state.Data, all, 0f);
        if (Given(11) is { } pending) { if (pending.ElementCount != batch * row) throw new InvalidOperationException($"GatedDeltaNet: pending_state_update [{string.Join(",", pending.Shape)}]"); reg.Streams.Fold(plan.Data, pending.Data, state.Data, all, s, record); }
        bool recorded = ctx.Wants(2) && capacity > 0 && active is not [0f, ..], deferred = recorded && Given(11) != null && ctx.Wants(1); Tensor? kept = null; if (deferred) { kept = ctx.Pool.Rent(shape); AttentionParts.Copy(state, kept); }

        s.Trail = (s.Parents != 0 ? 1 : 0) | (recorded ? 2 : 0); s.Before = tokens * size; s.Added = s.Parents != 0 ? s.Before + all : 0; int room = s.Added + (recorded ? tokens * values : 0); var trail = room > 0 ? ctx.Pool.Rent(new[] { room }).Data : AttentionParts.Nothing(reg);
        if (s.Parents != 0) trail.SubView(s.Before, all).CopyFrom(state.Data.SubView(0, all));
        s.Scale = ctx.GetFloat("scale"); if (s.Scale == 0f) s.Scale = 1f / MathF.Sqrt(s.KeyWidth);
        reg.Sequence.LinearAttention(plan.Data, state.Data, ctx.Outputs[0].Data, trail, ctx.Pool.Rent(new[] { batch * values }).Data, batch, s);
        if (recorded) reg.Streams.Recorded(plan.Data, trail, ctx.Outputs[2].Data, batch * row, s, record); else if (ctx.Wants(2) && row > 0) reg.ElementWise.Fill(ctx.Outputs[2].Data, batch * row, 0f);
        if (deferred) reg.Streams.Choose(plan.Data, kept!.Data, state.Data, all, s, record);
    }
}

/// <summary>What the two causal filters below have in common: tokens [tokens, channels] behind a history for each text.</summary>
internal static class CausalStreams
{
    internal static bool Silu(OnnxOpContext ctx) => ctx.GetString("activation", "none") switch { "none" => false, "silu" or "swish" => true, var kind => throw ContribAttention.Not(ctx, $"the activation {kind}") };

    /// <summary>The numbers of the plan, each part at its place; the first element is never used, so that 0 can mean "not there".</summary>
    internal static Tensor Plan(OperatorRegistry reg, OnnxOpContext ctx, ref StreamKernels.Stream s, int tokens, Tensor? ranges, Tensor? parents, Tensor? counts, Tensor? pending, params Tensor?[] more)
    {
        int at = 1; int Place(Tensor? part, int count) { if (part == null) return 0; if (part.ElementCount != count) throw new InvalidOperationException($"{ctx.OpType}: an input [{string.Join(",", part.Shape)}] should have {count} values"); int here = at; at += count; return here; }
        s.Ranges = Place(ranges, s.Batch + 1); s.Parents = Place(parents, tokens); s.Counts = Place(counts, s.Batch); s.Pending = Place(pending, s.Batch); int extra = at; foreach (var part in more) at += part?.ElementCount ?? 0; if (ranges != null) { s.Owners = at; at += tokens; }
        var plan = ctx.Pool.Rent(new[] { at }); void Put(Tensor? part, int to) { if (part is { ElementCount: > 0 }) plan.Data.SubView(to, part.ElementCount).CopyFrom(part.Data.SubView(0, part.ElementCount)); }
        Put(ranges, s.Ranges); Put(parents, s.Parents); Put(counts, s.Counts); Put(pending, s.Pending); foreach (var part in more) { Put(part, extra); extra += part?.ElementCount ?? 0; }
        if (ranges != null) reg.Streams.Owners(plan.Data, s.Ranges, s.Owners, tokens, s.Batch); return plan;
    }
}

/// <summary>com.microsoft CausalConvWithState: as ONNX's, also with the channels last, with a window of states, and for a slice of the channels.</summary>
public class ContribCausalConvWithStateOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "com.microsoft.CausalConvWithState";

    private static (int[] Output, int[] State, int[] Update, bool Last, bool StateLast, int Channels, int Length, int Slots, int Capacity) Of(int[] x, int[] w, Func<string, int, int> number)
    {
        bool last = number("channels_last", 0) != 0; int slots = number("state_window", 0), capacity = number("state_update_capacity", 0), taken = number("input_channels", 0), dilation = number("dilation", 1), order = number("state_channels_last", -1), given = number("state_length", 0);
        if (number("ndim", 1) != 1) throw new NotSupportedException("com.microsoft CausalConvWithState: only one axis (ndim 1), as in ONNX Runtime");
        if (x.Length < 3 || !last && x.Length != 3 || w.Length != 3 || w[1] != 1 || w[2] < 1 || dilation < 1 || (taken > 0 || order >= 0 || given > 0 || capacity > 0) && (!last || x.Length != 3 || slots > 0)) throw new InvalidOperationException($"CausalConvWithState: input [{string.Join(",", x)}] and weight [{string.Join(",", w)}] do not fit the attributes");
        int channels = taken > 0 ? taken : last ? TensorHelpers.ElementCount(x[2..]) : x[1], reach = (w[2] - 1) * dilation, length = given > 0 ? given : reach; bool stateLast = order < 0 ? last : order != 0;
        if (w[0] != channels || length < reach || number("input_channel_offset", 0) + channels > (last ? TensorHelpers.ElementCount(x[2..]) : x[1])) throw new InvalidOperationException($"CausalConvWithState: weight [{string.Join(",", w)}] for {channels} channels of [{string.Join(",", x)}], a history of {length} for a reach of {reach}");
        var state = !stateLast ? new[] { x[0], channels, length } : taken > 0 ? new[] { x[0], length, channels } : new[] { x[0], length }.Concat(x[2..]).ToArray();
        return (taken > 0 ? new[] { x[0], x[1], channels } : x, slots > 0 ? state.Prepend(slots).ToArray() : state, new[] { x[0], capacity, channels }, last, stateLast, channels, length, slots, capacity);
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var s = Of(inputs[0], inputs[1], (name, otherwise) => attrs.TryGetValue(name, out var v) ? Convert.ToInt32(v) : otherwise); return IOptionalOutputs.Named(attrs, s.Output, s.State, s.Update);
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], w = ctx.Inputs[1]; var p = Of(x.Shape, w.Shape, ctx.GetInt); int batch = x.Shape[0], length = p.Last ? x.Shape[1] : x.Shape[2], tokens = batch * length, entry = batch * p.Channels * p.Length; bool parents = AttentionParts.Given(ctx, 4) && length <= 32;
        OutputShape.Set(ctx, 0, p.Output); if (ctx.Wants(1)) OutputShape.Set(ctx, 1, p.State); if (ctx.Wants(2)) OutputShape.Set(ctx, 2, p.Update); var input = x;
        if (!p.Last) { input = ctx.Pool.Rent(new[] { batch, length, p.Channels }); if (tokens > 0) reg.Transpose.Transpose(x.Data, input.Data, x.Shape, new[] { 0, 2, 1 }); }
        var s = new StreamKernels.Stream
        {
            Channels = p.Channels, Wide = p.Last ? TensorHelpers.ElementCount(x.Shape[2..]) : p.Channels, Offset = ctx.GetInt("input_channel_offset"), Taps = w.Shape[2], Dilation = ctx.GetInt("dilation", 1), Tokens = length, Batch = batch, History = p.Length, StateChannels = p.Channels, ChannelsLast = p.StateLast ? 1 : 0,
            Past = AttentionParts.Given(ctx, 3) && entry > 0 ? 1 : 0, Bias = AttentionParts.Given(ctx, 2) ? 1 : 0, Silu = CausalStreams.Silu(ctx) ? 1 : 0, Capacity = p.Capacity, Slots = p.Slots, Scale = 1f,
        };
        if (s.Past != 0 && ctx.Inputs[3].ElementCount != entry * Math.Max(1, p.Slots)) throw new InvalidOperationException($"CausalConvWithState: past_state [{string.Join(",", ctx.Inputs[3].Shape)}]");
        var plan = CausalStreams.Plan(reg, ctx, ref s, tokens, null, parents ? ctx.Inputs[4] : null, null, null); var past = AttentionParts.Nothing(reg);
        if (s.Past != 0) { past = ctx.Inputs[3].Data; if (p.Slots > 1) { var newest = ctx.Pool.Rent(new[] { entry }); newest.Data.SubView(0, entry).CopyFrom(past.SubView(entry * (p.Slots - 1), entry)); past = newest.Data; } }
        var made = p.Last ? ctx.Outputs[0] : ctx.Pool.Rent(input.Shape); if (tokens > 0) reg.Streams.Filter(input.Data, w.Data, s.Bias != 0 ? ctx.Inputs[2].Data : AttentionParts.NothingElse(reg), past, plan.Data, made.Data, tokens, s);
        if (!p.Last && tokens > 0) reg.Transpose.Transpose(made.Data, ctx.Outputs[0].Data, made.Shape, new[] { 0, 2, 1 });
        var rows = tokens > 0 ? input.Data : AttentionParts.NothingElse(reg);
        s.Parents = 0;      // the state keeps the order of the rows: the caller hands in those of the path it accepts once more
        if (ctx.Wants(1)) reg.Streams.Next(rows, past, plan.Data, ctx.Outputs[1].Data, entry * Math.Max(1, p.Slots), s);
        if (ctx.Wants(2)) reg.Streams.Seen(rows, plan.Data, ctx.Outputs[2].Data, batch * p.Capacity * p.Channels, s);
    }
}

/// <summary>
/// com.microsoft VarlenCausalConvWithState: a causal filter over the tokens of many texts, one behind the other. It can record its first tokens, take over recorded ones of the call before, follow a tree of
/// guessed tokens, share its state with other filters, and, with two taps, have an addition to its weights for every token.
/// </summary>
public class VarlenCausalConvWithStateOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "VarlenCausalConvWithState";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int Number(string name, int otherwise = 0) => attrs.TryGetValue(name, out var v) ? Convert.ToInt32(v) : otherwise; int batch = inputs[2][0] - 1, channels = Number("total_state_channels") is > 0 and var all ? all : inputs[0][1];
        return IOptionalOutputs.Named(attrs, inputs[0], new[] { batch, channels, (inputs[1][2] - 1) * Number("dilation", 1) }, new[] { batch, Number("state_update_capacity"), channels });
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor? Given(int i) => AttentionParts.Given(ctx, i) ? ctx.Inputs[i] : null; Tensor x = ctx.Inputs[0], w = ctx.Inputs[1], ranges = ctx.Inputs[2], before = ctx.Inputs[4];
        int tokens = x.Shape[0], channels = x.Shape[1], batch = ranges.ElementCount - 1, taps = w.Shape[^1], dilation = ctx.GetInt("dilation", 1), pad = (taps - 1) * dilation, all = ctx.GetInt("total_state_channels") is > 0 and var n ? n : channels, offset = ctx.GetInt("state_slice_offset"), capacity = ctx.GetInt("state_update_capacity");
        InvalidOperationException Wrong(string what) => new($"VarlenCausalConvWithState: {what}: input [{string.Join(",", x.Shape)}], weight [{string.Join(",", w.Shape)}], initial_state [{string.Join(",", before.Shape)}], {batch} texts");
        if (x.Shape.Length != 2 || w.Shape.Length != 3 || w.Shape[0] != channels || w.Shape[1] != 1 || taps < 1 || dilation < 1 || batch < 1 || offset < 0 || offset + channels > all) throw Wrong("the shapes do not fit together");
        int held = pad == 0 ? all : before.ElementCount / (batch * pad); if (before.ElementCount != batch * held * pad || held != all && held != channels) throw Wrong("a state of another size");
        if ((capacity > 0) != (Given(5) != null) || (Given(11) != null) != (Given(12) != null) || Given(11) != null && capacity < 1 || (Given(6) != null) != (Given(7) != null)) throw Wrong("capture_count, the pending updates or the additions do not fit the attributes");
        OutputShape.Set(ctx, 0, x.Shape); var state = new[] { batch, all, pad }; if (ctx.Wants(1)) OutputShape.Set(ctx, 1, state); if (ctx.Wants(2)) OutputShape.Set(ctx, 2, new[] { batch, capacity, all });
        var s = new StreamKernels.Stream
        {
            Channels = channels, Wide = channels, Taps = taps, Dilation = dilation, Tokens = tokens, Batch = batch, History = pad, StateChannels = held, StateOffset = held == all ? offset : 0, Past = before.ElementCount > 0 ? 1 : 0, Bias = Given(3) != null ? 1 : 0, Silu = CausalStreams.Silu(ctx) ? 1 : 0,
            Skip = ctx.GetInt("skip_connection") != 0 ? 1 : 0, Capacity = capacity, Deferred = Given(11) != null && ctx.Wants(2) ? 1 : 0, Scale = ctx.GetFloat("output_scale", 1f),
        };
        bool added = Given(6) != null; if (added && (taps != 2 || dilation != 1 || s.Silu != 0 || s.Bias != 0 || Given(11) != null || Given(13) != null)) throw Wrong("additions to the weights go with two taps, no bias, no activation, no pending updates and no tree");
        if (added && ctx.TypeOf(0) is not (0 or 1)) throw ContribAttention.Not(ctx, "kernel_delta in a half precision type, whose rounding after each step is part of the result,");
        var plan = CausalStreams.Plan(reg, ctx, ref s, tokens, ranges, Given(13), Given(5), Given(12), added ? w : null, Given(7)); var past = s.Past != 0 ? before.Data : AttentionParts.Nothing(reg);
        if (Given(11) is { } pending && s.Past != 0) { if (pending.ElementCount != batch * capacity * held) throw Wrong("pending_state_update of another size"); var shifted = ctx.Pool.Rent(new[] { before.ElementCount }); reg.Streams.Shift(past, pending.Data, plan.Data, shifted.Data, before.ElementCount, s); past = shifted.Data; }
        if (added)
        {
            int size = ctx.GetInt("group_size", 1), current = ctx.GetInt("delta_offset"), groups = size > 0 && channels % size == 0 ? channels / size : throw Wrong($"groups of {size}"), given = Given(6)!.ElementCount / Math.Max(1, tokens * groups), extra = s.Owners - w.ElementCount - tokens;
            if (Given(6)!.ElementCount != tokens * groups * given || current < 0 || current + 2 > given || Given(7)!.ElementCount != tokens) throw Wrong($"additions [{string.Join(",", Given(6)!.Shape)}]");
            reg.Streams.Filter(x.Data, Given(6)!.Data, past, plan.Data, ctx.Outputs[0].Data, tokens, s, new StreamKernels.TwoTaps { Groups = groups, Size = size, Given = given, Current = current, GroupMajor = ctx.GetString("delta_layout", "tap_major") == "group_major" ? 1 : 0, Weights = extra, Mask = extra + w.ElementCount });
        }
        else reg.Streams.Filter(x.Data, w.Data, Given(3)?.Data ?? AttentionParts.NothingElse(reg), past, plan.Data, ctx.Outputs[0].Data, tokens, s);
        if (Given(8) is { } residual && residual.ElementCount > 0) { var sum = ctx.Pool.Rent(x.Shape); reg.ElementWise.Add(ctx.Outputs[0].Data, residual.Data, sum.Data, x.ElementCount); AttentionParts.Copy(sum, ctx.Outputs[0]); }

        // The next state has the channels of all filters that share it: those before ours come from the filters before this one
        if (ctx.Wants(1) && batch * all * pad > 0)
        {
            var next = s; next.StateChannels = all; next.StateOffset = offset; var old = past;
            if (held != all && s.Past != 0) { var wide = ctx.Pool.Rent(state); reg.ElementWise.Fill(wide.Data, batch * all * pad, 0f); reg.Streams.Pick(past, wide.Data, batch * channels * pad, new StreamKernels.Part { Into = offset * pad, IntoRow = all * pad, Row = channels * pad, Wide = channels * pad }); old = wide.Data; }
            reg.Streams.Next(tokens > 0 ? x.Data : AttentionParts.NothingElse(reg), old, plan.Data, ctx.Outputs[1].Data, batch * all * pad, next);
            if (Given(9) is { } others && offset > 0) reg.Streams.Pick(others.Data, ctx.Outputs[1].Data, batch * offset * pad, new StreamKernels.Part { IntoRow = all * pad, Row = all * pad, Wide = offset * pad });
        }
        if (ctx.Wants(2) && batch * capacity * all > 0)
        {
            var seen = s; seen.StateChannels = all; seen.StateOffset = offset; reg.Streams.Seen(tokens > 0 ? x.Data : AttentionParts.NothingElse(reg), plan.Data, ctx.Outputs[2].Data, batch * capacity * all, seen);
            if (Given(10) is { } others && offset > 0) reg.Streams.Pick(others.Data, ctx.Outputs[2].Data, batch * capacity * offset, new StreamKernels.Part { IntoRow = all, Row = all, Wide = offset });
        }
    }
}
