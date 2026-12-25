using ILGPU;
using ILGPU.Runtime;
namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>ONNX's window functions, computed on the host: the phase of element n is 2 pi n / N, or 2 pi n / (N - 1) with periodic = 0 (a symmetric window).</summary>
public abstract class WindowOperator(OperatorRegistry reg, string opType) : IOnnxOperator
{
    /// <summary>The attribute the compiler puts the length in when it knows it: the shape of the output is that value.</summary>
    internal const string Size = "_resolved_size";

    /// <inheritdoc/>
    public string OpType => opType;
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { attrs.TryGetValue(Size, out var n) ? Convert.ToInt32(n) : 1 } };
    /// <summary>The window at a phase.</summary>
    protected abstract double At(double phase, OnnxOpContext ctx);

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.Require(reg, ctx, 0, OpType, "size"));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 0, OpType, "size").ConfigureAwait(false));

    private void Run(OnnxOpContext ctx, float[] size)
    {
        int n = (int)size[0], turn = ctx.GetInt("periodic", 1) != 0 ? n : n - 1;
        OutputShape.Set(ctx, 0, new[] { n });
        if (n == 0) return;
        var window = new float[n];
        for (int i = 0; i < n; i++) window[i] = (float)At(i * 2 * Math.PI / turn, ctx);
        ctx.Outputs[0].Data.SubView(0, n).CopyFromCPU(window);
    }
}

/// <summary>ONNX HannWindow.</summary>
public class HannWindowOperator(OperatorRegistry reg) : WindowOperator(reg, "HannWindow")
{
    /// <inheritdoc/>
    protected override double At(double phase, OnnxOpContext ctx) => 0.5 - 0.5 * Math.Cos(phase);
}

/// <summary>ONNX HammingWindow: alpha - beta cos(phase). The coefficients are attributes since opset 29 (0.54 and 0.46); before, they were 25/46 and 21/46 (<see cref="Onnx.OnnxOpsets"/>).</summary>
public class HammingWindowOperator(OperatorRegistry reg) : WindowOperator(reg, "HammingWindow")
{
    /// <inheritdoc/>
    protected override double At(double phase, OnnxOpContext ctx) => ctx.GetFloat("alpha", 0.54f) - ctx.GetFloat("beta", 0.46f) * Math.Cos(phase);
}

/// <summary>ONNX BlackmanWindow.</summary>
public class BlackmanWindowOperator(OperatorRegistry reg) : WindowOperator(reg, "BlackmanWindow")
{
    /// <inheritdoc/>
    protected override double At(double phase, OnnxOpContext ctx) => 0.42 - 0.5 * Math.Cos(phase) + 0.08 * Math.Cos(2 * phase);
}
