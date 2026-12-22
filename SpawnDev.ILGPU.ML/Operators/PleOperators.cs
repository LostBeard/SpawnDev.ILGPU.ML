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

    /// <summary>The token ids are read back and the host uploads the rows they hash to: a recorded plan would keep the recorded token's rows.</summary>
    public bool DispatchDependsOnData => true;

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
