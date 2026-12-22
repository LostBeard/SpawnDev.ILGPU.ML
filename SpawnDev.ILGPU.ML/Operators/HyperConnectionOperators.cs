using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// Graph ops for Qwen4's hyper-connections (GGUF arch qwen4exp). See Kernels/HyperConnectionKernels.cs for the
// maths. Tensors are [1, seq, width]; "rows" below is every leading dim multiplied out.

/// <summary>HCExpand: x [.., n] -> res [.., hc*n], hc copies of each row. attrs: hc.</summary>
public sealed class HCExpandOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "HCExpand";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var s = (int[])inputs[0].Clone(); s[^1] *= HC.Int(attrs, "hc"); return new[] { s };
    }
    public void Execute(OnnxOpContext ctx)
    {
        int hc = ctx.GetInt("hc"), n = ctx.Inputs[0].Shape[^1];
        reg.HyperConnection.Expand(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount / n, n, hc);
    }
}

/// <summary>HCNorm: grouped RMSNorm. inputs: res [.., hc*n], gamma [hc*n]. attrs: hc, epsilon. output: same shape.</summary>
public sealed class HCNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "HCNorm";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        int hc = ctx.GetInt("hc"), width = ctx.Inputs[0].Shape[^1], n = width / hc;
        if (n * hc != width || ctx.Inputs[1].ElementCount != width)
            throw new InvalidOperationException($"HCNorm: width {width} / gamma {ctx.Inputs[1].ElementCount} do not fit hc={hc}.");
        reg.HyperConnection.NormScale(ctx.Inputs[0].Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data,
            ctx.Inputs[0].ElementCount / width, n, hc, ctx.GetFloat("epsilon", 1e-6f));
    }
}

/// <summary>HCGate: li [.., lr + inject] (the down projection) -> lo [.., lr] = silu(li/hc) and, when the attr
/// inject &gt; 0, a second output w [.., inject] = 2*sigmoid(li/hc). attrs: hc, inject (0 for the head mixer).</summary>
public sealed class HCGateOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "HCGate";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int inject = HC.Int(attrs, "inject");
        var lo = (int[])inputs[0].Clone(); lo[^1] -= inject;
        if (inject == 0) return new[] { lo };
        var w = (int[])inputs[0].Clone(); w[^1] = inject;
        return new[] { lo, w };
    }
    public void Execute(OnnxOpContext ctx)
    {
        int hc = ctx.GetInt("hc"), inject = ctx.GetInt("inject"), width = ctx.Inputs[0].Shape[^1];
        int rows = ctx.Inputs[0].ElementCount / width;
        if (inject == 0) reg.HyperConnection.ScaledSilu(ctx.Inputs[0].Data, ctx.Outputs[0].Data, rows * width, 1f / hc);
        else reg.HyperConnection.GateSplit(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Outputs[1].Data, rows, width - inject, inject, 1f / hc);
    }
}

/// <summary>HCMix: inputs xn [.., hc*n], gate [.., hc*n] -> mixed [.., n] = mean over streams of xn*sigmoid(gate). attrs: hc.</summary>
public sealed class HCMixOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "HCMix";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var s = (int[])inputs[0].Clone(); s[^1] /= HC.Int(attrs, "hc"); return new[] { s };
    }
    public void Execute(OnnxOpContext ctx)
    {
        int hc = ctx.GetInt("hc"), width = ctx.Inputs[0].Shape[^1], n = width / hc;
        reg.HyperConnection.MixReduce(ctx.Inputs[0].Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data,
            ctx.Inputs[0].ElementCount / width, n, hc);
    }
}

/// <summary>HCCombine: inputs res [.., hc*n], block_out [.., n], w [.., hc] -> res + block_out * w per stream. attrs: hc.</summary>
public sealed class HCCombineOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "HCCombine";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        int hc = ctx.GetInt("hc"), width = ctx.Inputs[0].Shape[^1], n = width / hc;
        reg.HyperConnection.Combine(ctx.Inputs[0].Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data,
            ctx.Inputs[0].ElementCount / width, n, hc);
    }
}

internal static class HC
{
    /// <summary>An int attribute at shape-inference time (attributes arrive as long, int or JSON numbers).</summary>
    public static int Int(Dictionary<string, object> attrs, string key) => attrs.TryGetValue(key, out var v)
        ? v switch
        {
            int i => i,
            long l => (int)l,
            System.Text.Json.JsonElement j => j.GetInt32(),
            _ => Convert.ToInt32(v),
        }
        : throw new InvalidOperationException($"missing attribute '{key}'");
}
