using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// CausalTaps (Inkling 2): a short causal convolution of every channel with its input added, <see cref="InklingKernels.CausalTaps"/>. In: x [.., rows, channels], weight [taps, channels] (GGUF's order: a channel's taps lie together, the
/// newest row's last), optional own [.., rows, heads * taps]: taps the token brings itself. Attributes: taps, heads (0 without own), scale, layer and slot (whose rows it keeps between decode steps); past_len in a decode-mode run.
/// </summary>
public sealed class CausalTapsOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "CausalTaps";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var weight = ctx.Inputs[1]; var own = ctx.Inputs.Length > 2 ? ctx.Inputs[2] : null;
        int channels = x.Shape[^1], tokens = x.ElementCount / channels, taps = ctx.GetInt("taps"), heads = ctx.GetInt("heads", 0), layer = ctx.GetInt("layer", -1), slot = ctx.GetInt("slot", 0), past = ctx.GetInt("past_len", 0);
        if (weight.ElementCount != (long)channels * taps || own != null && own.ElementCount != (long)tokens * heads * taps) throw new InvalidOperationException($"CausalTaps: {weight.ElementCount} weights and {own?.ElementCount ?? 0} taps of the tokens for {tokens} rows of {channels} channels, {taps} taps, {heads} heads");
        var cache = layer >= 0 ? reg.RecurrentState : null; int kept = RecurrentStateCache.SlotTaps + slot;
        var ring = cache?.History(layer, kept, InklingKernels.RingRows(taps), channels);
        reg.Inkling.CausalTaps(x.Data, weight.Data, own?.Data, ring, ctx.Outputs[0].Data, tokens, channels, taps, heads, past, ctx.GetFloat("scale", 1f));
        cache?.KeepRows(reg.Inkling, layer, kept, x.Data, tokens, taps, past);
    }
}

/// <summary>
/// DepthMix (Inkling 2): each output is a mean of the states a token had at several depths, weighted by attention with one learned query, <see cref="InklingKernels.DepthMix"/>. In: states [count, rows, width] (or none),
/// current [1, rows, width], query [width, outputs] (GGUF's order). Out: for each query [1, rows, width].
/// </summary>
public sealed class DepthMixOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "DepthMix";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) =>
        Enumerable.Range(0, Math.Max(1, inputs[2].Aggregate(1, (n, d) => n * d) / Math.Max(1, inputs[1][^1]))).Select(_ => (int[])inputs[1].Clone()).ToArray();
    public void Execute(OnnxOpContext ctx)
    {
        var states = ctx.Inputs[0]; var current = ctx.Inputs[1]; var query = ctx.Inputs[2];
        int width = current.Shape[^1], tokens = current.ElementCount / width, count = states == null ? 0 : states.ElementCount / current.ElementCount, queries = ctx.Outputs.Length;
        if (states != null && states.ElementCount != (long)count * current.ElementCount || query.ElementCount != (long)width * queries) throw new InvalidOperationException($"DepthMix: {states?.ElementCount ?? 0} values of states and {query.ElementCount} of queries for {tokens} rows of {width}, {queries} outputs");
        var scratch = ctx.Pool.Rent(new[] { InklingKernels.MixScratch(count, tokens, queries) }, "_depth_scores"); var parts = ctx.Pool.Rent(new[] { InklingKernels.MixPartValues(count, tokens, queries) }, "_depth_parts");
        try { reg.Inkling.DepthMix(states?.Data, current.Data, query.Data, ctx.Outputs.Select(o => o.Data).ToArray(), scratch.Data, parts.Data, count, tokens, width, ctx.GetFloat("epsilon", 1e-6f)); }
        finally { ctx.Pool.Return(scratch); ctx.Pool.Return(parts); }
    }
}

/// <summary>
/// RowClip (Inkling 2): rows [.., heads, width] times optional weights [width, heads] (GGUF's order), then held to a length of at most "longest", <see cref="InklingKernels.Clip"/>. With "alpha" &gt; 0 the rows of a token at position p grow by
/// 1 + alpha * ln(max(1, (p + 1) / floor)); past_len in a decode-mode run.
/// </summary>
public sealed class RowClipOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RowClip";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var scale = ctx.Inputs.Length > 1 ? ctx.Inputs[1] : null; int width = x.Shape[^1], heads = x.Shape[^2];
        if (scale != null && scale.ElementCount != (long)width * heads) throw new InvalidOperationException($"RowClip: {scale.ElementCount} weights for {heads} rows of {width}");
        reg.Inkling.Clip(x.Data, scale?.Data, ctx.Outputs[0].Data, x.ElementCount / width, width, heads, ctx.GetFloat("longest", 1f), ctx.GetInt("past_len", 0), ctx.GetFloat("floor", 1f), ctx.GetFloat("alpha", 0f));
    }
}
