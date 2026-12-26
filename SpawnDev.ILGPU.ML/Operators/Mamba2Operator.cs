using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// "Mamba2": the mixer of Mamba 2 between its two projections (<see cref="Mamba2Kernels"/>). Inputs: the projection [1, seq, 2 * inner + 2 * groups * states + heads] (gate, x, B, C, step), the convolution's weights [channels, taps] and
/// bias [channels], and for each head the step's bias, a (negative: how fast the state is forgotten) and the weight of the way past the state. Output: [1, seq, inner], already gated. Attributes: inner, heads, groups, states, layer.
/// In a decode-mode run the state and the convolution's last rows stay in the session's <see cref="RecurrentStateCache"/> under "layer", and the executor passes the cursor as "past_len"; without it every call starts from an empty state.
/// </summary>
public sealed class Mamba2Operator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Mamba2";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var shape = (int[])inputs[0].Clone(); shape[^1] = Convert.ToInt32(attrs["inner"]); return new[] { shape };
    }

    public void Execute(OnnxOpContext ctx)
    {
        var rows = ctx.Inputs[0]; int seq = rows.Shape.Length >= 2 ? rows.Shape[^2] : 1;
        var s = new Mamba2Sizes(ctx.GetInt("inner"), ctx.GetInt("heads"), ctx.GetInt("groups"), ctx.GetInt("states"), 1);
        if (s.Inner <= 0 || s.Heads <= 0 || s.Groups <= 0 || s.States <= 0 || s.Inner % s.Heads != 0 || s.Heads % s.Groups != 0 || rows.Shape[^1] != s.Row || ctx.Inputs[1].ElementCount % s.Channels != 0
            || ctx.Inputs[2].ElementCount != s.Channels || Enumerable.Range(3, 3).Any(i => ctx.Inputs[i].ElementCount != s.Heads))
            throw new InvalidOperationException($"Mamba2: {s.Inner} channels, {s.Heads} heads, {s.Groups} groups and {s.States} states do not fit inputs of [{string.Join("], [", ctx.Inputs.Select(i => string.Join(", ", i.Shape)))}]");
        s = s with { Taps = (int)(ctx.Inputs[1].ElementCount / s.Channels) };

        var kernels = reg.Mamba2; var cache = reg.RecurrentState; int layer = ctx.GetInt("layer", -1), pastLen = ctx.GetInt("past_len", 0), size = s.Inner * s.States, before = s.Before * s.Row;
        bool stateful = cache != null && layer >= 0;
        var mixed = ctx.Pool.Rent(new[] { 1, seq, s.Channels }, "mamba_mixed");
        var ownState = stateful ? null : ctx.Pool.Rent(new[] { s.Inner, s.States }, "mamba_state"); var ownRows = stateful ? null : ctx.Pool.Rent(new[] { Math.Max(1, s.Before), s.Row }, "mamba_before");
        try
        {
            var state = (stateful ? cache!.ScanState(layer, size) : ownState!.Data).SubView(0, size);
            var history = stateful ? cache!.History(layer, RecurrentStateCache.SlotGdnConv, s.Before, s.Row) : ownRows!.Data;
            if (!stateful || pastLen == 0)
            {
                if (before > 0) reg.GatedDeltaNetOps.Zero(history.SubView(0, before), before);
                reg.GatedDeltaNetOps.Zero(state, size);
            }
            kernels.Convolve(rows.Data, history, ctx.Inputs[1].Data, ctx.Inputs[2].Data, mixed.Data, seq, s);
            if (stateful)
                cache!.Keep(layer, RecurrentStateCache.SlotScan, state, seq, (n, kept) =>
                {
                    var unread = ctx.Pool.Rent(new[] { 1, n, s.Inner }, "mamba_again");       // only the state counts: what comes out for these tokens has been used
                    kernels.Scan(kept[0], kept[1], ctx.Inputs[3].Data, ctx.Inputs[4].Data, ctx.Inputs[5].Data, unread.Data, state, n, s);
                    ctx.Pool.Return(unread);
                }, (rows.Data, s.Row), (mixed.Data, s.Channels));
            kernels.Scan(rows.Data, mixed.Data, ctx.Inputs[3].Data, ctx.Inputs[4].Data, ctx.Inputs[5].Data, ctx.Outputs[0].Data, state, seq, s);
            if (stateful) cache!.Push(layer, RecurrentStateCache.SlotGdnConv, rows.Data, seq, pastLen);       // behind the convolution that read it
        }
        finally
        {
            ctx.Pool.Return(mixed); if (ownState != null) ctx.Pool.Return(ownState); if (ownRows != null) ctx.Pool.Return(ownRows);
        }
    }
}
