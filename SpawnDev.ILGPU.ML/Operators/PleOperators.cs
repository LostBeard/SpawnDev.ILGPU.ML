using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// Graph ops for Qwen4's PLE block (GGUF arch qwen4exp). Maths: Kernels/PleKernels.cs, GGUF/PleEmbedSource.cs.

/// <summary>
/// PLEEmbed: input_ids [1, seq] -> the n-gram hash embeddings [1, seq, dim]. The hash and the row reads run on
/// the host (<see cref="GGUF.PleEmbedSource"/>, set on the registry by the session): the ids are read back (seq
/// small values), 16 rows a token are fetched and the result is uploaded. attrs: dim; past_len (set by the
/// executor in decode mode: the absolute position of the first id).
/// </summary>
public sealed class PLEEmbedOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "PLEEmbed";

    /// <summary>The token ids are read back and the host uploads the rows they hash to: a recorded plan would keep the recorded token's rows. Unless the host has said the token (<see cref="PleStep"/>).</summary>
    public bool DispatchDependsOnData => reg.PleStep == null;

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var s = new int[inputs[0].Length + 1];
        Array.Copy(inputs[0], s, inputs[0].Length);
        s[^1] = HC.Int(attrs, "dim");
        return new[] { s };
    }

    private GGUF.PleEmbedSource Source(OnnxOpContext ctx) => reg.PleSource
        ?? throw new InvalidOperationException("PLEEmbed: no PleEmbedSource on the registry (the session sets it for a model with a PLE table).");

    public void Execute(OnnxOpContext ctx)
    {
        int seq = ctx.Inputs[0].ElementCount;
        if (seq == 1 && reg.PleStep is { } step) { step.Take(ctx, Source(ctx).Embed(new[] { step.Token }, ctx.GetInt("past_len", 0))); return; }
        float[] ids;
        using (var rb = reg.Accelerator.Allocate1D<float>(seq))
        {
            rb.View.CopyFrom(ctx.Inputs[0].Data.SubView(0, seq));
            ids = rb.GetAsArray1D();
        }
        Upload(ctx, Source(ctx).Embed(ToInts(ids), ctx.GetInt("past_len", 0)));
    }

    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        int seq = ctx.Inputs[0].ElementCount;
        if (seq == 1 && reg.PleStep is { } step) { step.Take(ctx, await Source(ctx).EmbedAsync(new[] { step.Token }, ctx.GetInt("past_len", 0)).ConfigureAwait(false)); return; }
        float[] ids;
        using (var rb = reg.Accelerator.Allocate1D<float>(seq))
        {
            rb.View.CopyFrom(ctx.Inputs[0].Data.SubView(0, seq));
            ids = await rb.CopyToHostAsync<float>(0, seq).ConfigureAwait(false);
        }
        Upload(ctx, await Source(ctx).EmbedAsync(ToInts(ids), ctx.GetInt("past_len", 0)).ConfigureAwait(false));
    }

    private static int[] ToInts(float[] ids)
    {
        var r = new int[ids.Length];
        for (int i = 0; i < r.Length; i++) r[i] = (int)ids[i];
        return r;
    }

    private static void Upload(OnnxOpContext ctx, float[] embd)
    {
        if (embd.Length != ctx.Outputs[0].ElementCount)
            throw new InvalidOperationException($"PLEEmbed: {embd.Length} values for an output of {ctx.Outputs[0].ElementCount}.");
        ctx.Outputs[0].Data.SubView(0, embd.Length).CopyFromCPU(embd);
    }
}

/// <summary>
/// The n-gram rows of a step whose token the host knows beforehand: they depend on the tokens alone. The operator then reads nothing back; it copies them from a buffer of their own, so that a recorded step
/// (<see cref="WebGPUDecodeCapture"/>) does the same work for every token once the host has put the next rows there (<see cref="FillAsync"/>). Not into the step's own tensor: that is shared with what runs before it.
/// </summary>
internal sealed class PleStep(Accelerator accelerator, int token) : IDisposable
{
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _rows = new();
    /// <summary>The step's token.</summary>
    public int Token { get; } = token;
    /// <summary>Steps that took their rows from here (tests).</summary>
    public int Taken { get; private set; }

    public void Take(OnnxOpContext ctx, float[] rows)
    {
        if (rows.Length != ctx.Outputs[0].ElementCount) throw new InvalidOperationException($"PLEEmbed: {rows.Length} values for an output of {ctx.Outputs[0].ElementCount}.");
        if (!_rows.TryGetValue(ctx.OutputNames[0], out var b)) _rows[ctx.OutputNames[0]] = b = accelerator.Allocate1D<float>(rows.Length);
        b.View.CopyFromCPU(rows); ctx.Outputs[0].Data.SubView(0, rows.Length).CopyFrom(b.View); Taken++;
    }

    /// <summary>The rows of <paramref name="next"/> at <paramref name="position"/>, for the recorded step about to be replayed.</summary>
    public async Task FillAsync(GGUF.PleEmbedSource source, int next, int position, Action<ArrayView1D<float, Stride1D.Dense>, float[]> write)
    {
        var rows = await source.EmbedAsync(new[] { next }, position).ConfigureAwait(false);
        foreach (var b in _rows.Values) write(b.View, rows);
    }

    public void Dispose() { foreach (var b in _rows.Values) b.Dispose(); _rows.Clear(); }
}

/// <summary>PLEGate: inputs key [.., hc*n], query [.., hc*n] (both HCNorm outputs), value [.., n] -> gated [.., hc*n]. attrs: hc.</summary>
public sealed class PLEGateOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "PLEGate";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        int hc = ctx.GetInt("hc"), width = ctx.Inputs[0].Shape[^1], n = width / hc;
        reg.Ple.Gate(ctx.Inputs[0].Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data,
            ctx.Inputs[0].ElementCount / width, n, hc);
    }
}

/// <summary>PLEConv: inputs x [1, seq, C] (the normed gated value), w [C, K], res [1, seq, C], gated [1, seq, C] ->
/// res + gated + silu(dilated causal depthwise conv of x). attrs: dilation, layer; past_len in a decode-mode run.</summary>
public sealed class PLEConvOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "PLEConv";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        int C = x.Shape[^1], seq = x.ElementCount / C, K = ctx.Inputs[1].ElementCount / C, dil = ctx.GetInt("dilation", 1);
        // Decode mode: the (K-1)*dil rows before this call live in the RecurrentStateCache (see GatedDeltaNetOperator).
        var cache = reg.RecurrentState;
        int layer = ctx.GetInt("layer", -1), pastLen = ctx.GetInt("past_len", 0), rows = (K - 1) * dil;
        bool stateful = cache != null && layer >= 0;
        var rent = stateful ? null : ctx.Pool.Rent(new[] { Math.Max(1, rows), C }, "ple_hist0");
        var hist = stateful ? cache!.History(layer, Kernels.RecurrentStateCache.SlotPleConv, rows, C) : rent!.Data;
        try
        {
            if ((!stateful || pastLen == 0) && rows > 0) reg.GatedDeltaNetOps.Zero(hist.SubView(0, (long)rows * C), rows * C);
            reg.Ple.ConvAdd(x.Data, ctx.Inputs[1].Data, hist, ctx.Inputs[2].Data, ctx.Inputs[3].Data, ctx.Outputs[0].Data, seq, C, K, dil);
            if (stateful) cache!.Push(layer, Kernels.RecurrentStateCache.SlotPleConv, x.Data, seq, pastLen);
        }
        finally { if (rent != null) ctx.Pool.Return(rent); }
    }
}
