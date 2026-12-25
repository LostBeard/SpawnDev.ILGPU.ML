using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>ONNX's Sum, Mean, Min and Max: any number of inputs, each broadcast to the shape of all.</summary>
public abstract class VariadicOperator(OperatorRegistry reg, string opType, BroadcastOp pair) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => opType;
    /// <summary>The kernels.</summary>
    protected readonly OperatorRegistry Registry = reg;

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs.Aggregate(TensorHelpers.BroadcastShape) };

    /// <summary>Two inputs of as many elements as the output.</summary>
    protected abstract void Same(Tensor a, Tensor b, global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense> output, int count);
    /// <summary>The same on two numbers, for inputs the host knows.</summary>
    protected abstract float Host(float a, float b);

    /// <inheritdoc/>
    public virtual void Execute(OnnxOpContext ctx)
    {
        var inputs = ctx.Inputs;
        var full = inputs[0].Shape;
        for (int i = 1; i < inputs.Length; i++) full = TensorHelpers.BroadcastShape(full, inputs[i].Shape);
        BroadcastHelper.FitOutput(ctx, full);
        int count = ctx.Outputs[0].ElementCount;
        if (count == 0) return;
        if (inputs.Length == 1)
        {
            ctx.Outputs[0].Data.SubView(0, count).CopyFrom(inputs[0].Data.SubView(0, count));
            return;
        }
        if (inputs.Length == 2 && (inputs[0].ElementCount != count || inputs[1].ElementCount != count))
        {
            BroadcastHelper.BroadcastBinaryOp(ctx, Registry, Host, pair);
            return;
        }

        // A step reads the result of the one before, so results go back and forth between the output and one more buffer, and the last one ends in the output.
        var other = inputs.Length > 2 ? ctx.Pool.Rent(ctx.Outputs[0].Shape, "_variadic") : null;
        var left = inputs[0];
        for (int i = 1; i < inputs.Length; i++)
        {
            var into = (inputs.Length - 1 - i) % 2 == 0 ? ctx.Outputs[0] : other!;
            var right = BroadcastHelper.DeAliasSecondOperand(ctx, left, inputs[i], out var copy);
            var shape = TensorHelpers.BroadcastShape(left.Shape, right.Shape);
            int n = TensorHelpers.ElementCount(shape);
            if (left.ElementCount == n && right.ElementCount == n) Same(left, right, into.Data, n);
            else Registry.ElementWise.BroadcastBinaryOpND(left.Data, right.Data, into.Data, left.Shape, right.Shape, shape, pair);
            if (copy != null) ctx.Pool.Return(copy);
            left = new Tensor(into.Data, shape, into.Name);
        }
        if (other != null) ctx.Pool.Return(other);
    }
}

/// <summary>ONNX Sum.</summary>
public class SumOperator(OperatorRegistry reg) : VariadicOperator(reg, "Sum", BroadcastOp.Add)
{
    /// <inheritdoc/>
    protected override void Same(Tensor a, Tensor b, global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense> output, int count) => Registry.ElementWise.Add(a.Data, b.Data, output, count);
    /// <inheritdoc/>
    protected override float Host(float a, float b) => a + b;
}

/// <summary>ONNX Mean: the sum of the inputs by their number.</summary>
public class MeanOperator(OperatorRegistry reg) : VariadicOperator(reg, "Mean", BroadcastOp.Add)
{
    /// <inheritdoc/>
    protected override void Same(Tensor a, Tensor b, global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense> output, int count) => Registry.ElementWise.Add(a.Data, b.Data, output, count);
    /// <inheritdoc/>
    protected override float Host(float a, float b) => a + b;
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
    {
        base.Execute(ctx);
        if (ctx.Inputs.Length > 1 && ctx.Outputs[0].ElementCount > 0) Registry.ElementWise.ScaleInPlace(ctx.Outputs[0].Data, ctx.Outputs[0].ElementCount, 1f / ctx.Inputs.Length);
    }
}

/// <summary>ONNX Min.</summary>
public class MinOperator(OperatorRegistry reg) : VariadicOperator(reg, "Min", BroadcastOp.Min)
{
    /// <inheritdoc/>
    protected override void Same(Tensor a, Tensor b, global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense> output, int count) => Registry.ElementWise.Min(a.Data, b.Data, output, count);
    /// <inheritdoc/>
    protected override float Host(float a, float b) => MathF.Min(a, b);
}

/// <summary>ONNX Max.</summary>
public class MaxOnnxOperator(OperatorRegistry reg) : VariadicOperator(reg, "Max", BroadcastOp.Max)
{
    /// <inheritdoc/>
    protected override void Same(Tensor a, Tensor b, global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense> output, int count) => Registry.ElementWise.Max(a.Data, b.Data, output, count);
    /// <inheritdoc/>
    protected override float Host(float a, float b) => MathF.Max(a, b);
}
