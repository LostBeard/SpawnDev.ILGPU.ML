using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Operators;

// Qwen3.5 and Qwen4 project a head's query and its gate side by side: [1, seq, heads, query | gate]. GGUF.StepFusion makes these two nodes of the seven that took the halves apart.

/// <summary>The weighted RMS norm of the first half of every row of <c>pairs</c>: inputs (pairs [.., 2 * n], weights [n]), output [.., n]. The same bits as a Split and an RMSNormalization; one launch where the wide norms run (CUDA, WebGPU), a copy and the norm elsewhere.</summary>
public sealed class NormFirstHalfOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "NormFirstHalf";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) { var half = (int[])inputs[0].Clone(); half[^1] /= 2; return new[] { half }; }
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var pairs = ctx.Inputs[0]; int n = pairs.Shape[^1] / 2; if (n < 1 || pairs.Shape[^1] != 2 * n || ctx.Inputs[1].ElementCount != n) throw new InvalidOperationException($"NormFirstHalf: rows of {pairs.Shape[^1]} and {ctx.Inputs[1].ElementCount} weights");
        int rows = pairs.ElementCount / (2 * n); if (rows > 0) Norm(reg, ctx, pairs.Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data, rows, n, ctx.GetFloat("epsilon", 1e-6f));
    }

    internal static void Norm(OperatorRegistry reg, OnnxOpContext ctx, ArrayView1D<float, Stride1D.Dense> pairs, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> to, int rows, int n, float epsilon)
    {
        if (reg.Normalization.TryNormFirstHalf(pairs, to, weight, rows, n, epsilon)) return;
        var half = ctx.Pool.Rent(new[] { rows, n }, "first_half");
        try { reg.Concat.BlockCopy(pairs, half.Data, rows, n, 2 * n, 0, n, 0); reg.Normalization.RMSNorm(half.Data, to, weight, rows, n, epsilon, 1, null); } finally { ctx.Pool.Return(half); }
    }
}

/// <summary><c>x * sigmoid(second half)</c>: inputs (x, pairs [.., 2 * n]) with a value of x for every gate, in the same order; output like x. The same bits as a Split, a Sigmoid and a Mul, in one launch and without the copy.</summary>
public sealed class GateSecondHalfOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "GateSecondHalf";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var pairs = ctx.Inputs[1]; int n = pairs.Shape[^1] / 2; if (n < 1 || pairs.Shape[^1] != 2 * n || pairs.ElementCount != 2L * x.ElementCount) throw new InvalidOperationException($"GateSecondHalf: {x.ElementCount} values and {pairs.ElementCount} in rows of {pairs.Shape[^1]}");
        if (x.ElementCount > 0) reg.Activations.GateSecondHalf(x.Data, pairs.Data, ctx.Outputs[0].Data, x.ElementCount, n);
    }
}
