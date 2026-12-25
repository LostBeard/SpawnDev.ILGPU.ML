using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

using View = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// ONNX's reductions, over any axes. The axes are an attribute or, since opset 18 (ReduceSum: 13), the second input; without any all of them are meant, or with noop_with_empty_axes none. Neighbouring
/// axes are one for the kernels, which reduce the middle one of three dimensions; axes that lie apart are reduced one group after the other, from the back.
/// </summary>
public abstract class ReduceOperator(OperatorRegistry reg, string opType) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => opType;
    /// <summary>The operators' kernels.</summary>
    protected OperatorRegistry Reg => reg;

    /// <summary>Applied to every element before the reduction; null: nothing is.</summary>
    protected virtual Action<View, View, int>? Before => null;
    /// <summary>Applied to the results, in place; null: nothing is.</summary>
    protected virtual Action<View, int>? After => null;
    /// <summary>Reduces the middle one of three dimensions.</summary>
    protected abstract void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner);
    /// <summary>The result of reducing no element at all, for values of an ONNX type (0: not known).</summary>
    protected virtual float OfNothing(int type) => 0f;

    /// <summary>The smallest (sign -1) or largest value of a type: what is left when there is nothing to compare.</summary>
    protected static float Extreme(int type, int sign) => type == 9 ? (sign > 0 ? 1f : 0f) : !Graph.GraphExecutor.IsIntegerType(type) ? sign * float.PositiveInfinity
        : sign > 0 ? MathF.Pow(2, IntegerTypes.Bits(type) - (IntegerTypes.IsUnsigned(type) ? 0 : 1)) - (IntegerTypes.Bits(type) <= 16 ? 1 : 0) : IntegerTypes.IsUnsigned(type) ? 0f : -MathF.Pow(2, IntegerTypes.Bits(type) - 1);

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int rank = inputs[0].Length;
        var axes = attrs.TryGetValue("axes", out var given) ? ((long[])given).Select(a => (int)(a < 0 ? a + rank : a)).ToArray()
            // axes that only the run knows: how many there are is known, and mostly they are the last ones. The executor finds the shape again when it runs
            : inputs.Length > 1 && TensorHelpers.ElementCount(inputs[1]) is > 0 and var n && n <= rank ? Enumerable.Range(rank - n, n).ToArray()
            : attrs.TryGetValue("noop_with_empty_axes", out var noop) && Convert.ToInt32(noop) != 0 ? Array.Empty<int>() : Enumerable.Range(0, rank).ToArray();
        return new[] { Shape(inputs[0], axes, !attrs.TryGetValue("keepdims", out var keep) || Convert.ToInt32(keep) != 0) };
    }

    private static int[] Shape(int[] input, int[] axes, bool keep)
    {
        var shape = new List<int>();
        for (int i = 0; i < input.Length; i++)
            if (Array.IndexOf(axes, i) < 0) shape.Add(input[i]);
            else if (keep) shape.Add(1);
        return shape.ToArray();
    }

    private static bool HasAxesInput(OnnxOpContext ctx) => ctx.Inputs.Length > 1 && ctx.Inputs[1] != null && ctx.InputNames.Length > 1 && !string.IsNullOrEmpty(ctx.InputNames[1]) && ctx.Inputs[1].ElementCount > 0;

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, HasAxesInput(ctx) ? OperatorInputReader.Require(reg, ctx, 1, OpType, "axes") : null);
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, HasAxesInput(ctx) ? await OperatorInputReader.RequireAsync(reg, ctx, 1, OpType, "axes").ConfigureAwait(false) : null);

    private void Run(OnnxOpContext ctx, float[]? given)
    {
        var x = ctx.Inputs[0]; var shape = x.Shape; int rank = shape.Length;
        var axes = (given != null ? given.Select(a => (int)MathF.Round(a)) : ctx.GetLongs("axes").Select(a => (int)a)).Select(a => a < 0 ? a + rank : a).Distinct().OrderBy(a => a).ToArray();
        if (axes.Length > 0 && (axes[0] < 0 || axes[^1] >= rank)) throw new InvalidOperationException($"{OpType}: axes [{string.Join(",", axes)}] of the shape [{string.Join(",", shape)}]");
        if (axes.Length == 0 && ctx.GetInt("noop_with_empty_axes", 0) == 0) axes = Enumerable.Range(0, rank).ToArray();
        var result = Shape(shape, axes, ctx.GetInt("keepdims", 1) != 0);
        if (result.Length > 0 || ctx.Outputs[0].ElementCount != 1) OutputShape.Set(ctx, 0, result);
        int count = x.ElementCount, outputs = ctx.Outputs[0].ElementCount;
        if (outputs == 0) return;
        var output = ctx.Outputs[0].Data.SubView(0, outputs);
        if (count == 0) { reg.ElementWise.Fill(output, outputs, OfNothing(ctx.TypeOf(0))); return; }

        // neighbours of one kind are one dimension, and those of length 1 none
        var sizes = new List<int>(); var reduced = new List<bool>();
        for (int i = 0; i < rank; i++)
        {
            if (shape[i] == 1) continue;
            bool r = Array.IndexOf(axes, i) >= 0;
            if (reduced.Count > 0 && reduced[^1] == r) sizes[^1] *= shape[i];
            else { sizes.Add(shape[i]); reduced.Add(r); }
        }
        int groups = reduced.Count(r => r);
        var from = x.Data.SubView(0, count); Tensor? held = null;
        if (Before is { } before)
        {
            if (groups == 0) before(from, output, count);
            else { held = ctx.Pool.Rent(new[] { count }, "_reduce"); before(from, held.Data, count); from = held.Data.SubView(0, count); }
        }
        else if (groups == 0) output.CopyFrom(from);
        int inner = 1;
        for (int g = sizes.Count - 1, left = groups; g >= 0; g--)
        {
            if (!reduced[g]) { inner *= sizes[g]; continue; }
            int outer = 1; for (int i = 0; i < g; i++) outer *= sizes[i];
            var next = --left == 0 ? null : ctx.Pool.Rent(new[] { outer * inner }, "_reduce");
            Reduce(ctx, from, next == null ? output : next.Data.SubView(0, outer * inner), outer, sizes[g], inner);
            if (held != null) ctx.Pool.Return(held);
            held = next; if (next != null) from = next.Data.SubView(0, outer * inner);
        }
        After?.Invoke(output, outputs);
    }
}

/// <summary>ONNX ReduceSum.</summary>
public class ReduceSumOperator(OperatorRegistry reg) : ReduceOperator(reg, "ReduceSum")
{
    /// <inheritdoc/>
    protected override void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner) => Reg.Reductions.ReduceSum(from, to, outer, length, inner);
}

/// <summary>ONNX ReduceMean; of integers cut off toward zero.</summary>
public class ReduceMeanOperator(OperatorRegistry reg) : ReduceOperator(reg, "ReduceMean")
{
    /// <inheritdoc/>
    protected override void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner)
    {
        if (!Graph.GraphExecutor.IsIntegerType(ctx.TypeOf(0))) { Reg.Reductions.ReduceMean(from, to, outer, length, inner); return; }
        // the sum of all groups first; the last group knows how many there were
        Reg.Reductions.ReduceSum(from, to, outer, length, inner);
        if (to.Length == ctx.Outputs[0].ElementCount) Reg.Reductions.IntegerQuotient(to, ctx.Inputs[0].ElementCount / (int)to.Length, (int)to.Length);
    }
    /// <inheritdoc/>
    protected override float OfNothing(int type) => float.NaN;
}

/// <summary>ONNX ReduceMax.</summary>
public class ReduceMaxOperator(OperatorRegistry reg) : ReduceOperator(reg, "ReduceMax")
{
    /// <inheritdoc/>
    protected override void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner) => Reg.Reductions.ReduceMax(from, to, outer, length, inner);
    /// <inheritdoc/>
    protected override float OfNothing(int type) => Extreme(type, -1);
}

/// <summary>ONNX ReduceMin.</summary>
public class ReduceMinOperator(OperatorRegistry reg) : ReduceOperator(reg, "ReduceMin")
{
    /// <inheritdoc/>
    protected override void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner) => Reg.Reductions.ReduceMin(from, to, outer, length, inner);
    /// <inheritdoc/>
    protected override float OfNothing(int type) => Extreme(type, 1);
}

/// <summary>ONNX ReduceProd.</summary>
public class ReduceProdOperator(OperatorRegistry reg) : ReduceOperator(reg, "ReduceProd")
{
    /// <inheritdoc/>
    protected override void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner) => Reg.Reductions.ReduceProd(from, to, outer, length, inner);
    /// <inheritdoc/>
    protected override float OfNothing(int type) => 1f;
}

/// <summary>ONNX ReduceL1: the sum of the magnitudes.</summary>
public class ReduceL1Operator(OperatorRegistry reg) : ReduceSumOfOperator(reg, "ReduceL1")
{
    /// <inheritdoc/>
    protected override Action<View, View, int>? Before => Reg.ElementWise.Abs;
}

/// <summary>ONNX ReduceL2: the root of the sum of the squares.</summary>
public class ReduceL2Operator(OperatorRegistry reg) : ReduceSumOfOperator(reg, "ReduceL2")
{
    /// <inheritdoc/>
    protected override Action<View, View, int>? Before => Reg.ElementWise.Square;
    /// <inheritdoc/>
    protected override Action<View, int>? After => Reg.ElementWise.SqrtInPlace;
}

/// <summary>ONNX ReduceSumSquare: the sum of the squares.</summary>
public class ReduceSumSquareOperator(OperatorRegistry reg) : ReduceSumOfOperator(reg, "ReduceSumSquare")
{
    /// <inheritdoc/>
    protected override Action<View, View, int>? Before => Reg.ElementWise.Square;
}

/// <summary>ONNX ReduceLogSum: the logarithm of the sum.</summary>
public class ReduceLogSumOperator(OperatorRegistry reg) : ReduceSumOfOperator(reg, "ReduceLogSum")
{
    /// <inheritdoc/>
    protected override Action<View, int>? After => Reg.ElementWise.LogInPlace;
    /// <inheritdoc/>
    protected override float OfNothing(int type) => float.NegativeInfinity;
}

/// <summary>A sum of what is made of the elements first.</summary>
public abstract class ReduceSumOfOperator(OperatorRegistry reg, string opType) : ReduceOperator(reg, opType)
{
    /// <inheritdoc/>
    protected override void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner) => Reg.Reductions.ReduceSum(from, to, outer, length, inner);
}

/// <summary>ONNX ReduceLogSumExp: log(sum(exp(x))), computed from the largest value on, so that nothing overflows (exp ends at 88.7).</summary>
public class ReduceLogSumExpOperator(OperatorRegistry reg) : ReduceOperator(reg, "ReduceLogSumExp")
{
    /// <inheritdoc/>
    protected override void Reduce(OnnxOpContext ctx, View from, View to, int outer, int length, int inner)
    {
        int count = outer * length * inner, results = outer * inner;
        var most = ctx.Pool.Rent(new[] { results }, "_reduce_most"); var terms = ctx.Pool.Rent(new[] { count }, "_reduce_terms");
        Reg.Reductions.ReduceMax(from, most.Data.SubView(0, results), outer, length, inner);
        Reg.Reductions.ExpBelow(from, most.Data.SubView(0, results), terms.Data.SubView(0, count), length, inner, count);
        Reg.Reductions.ReduceSum(terms.Data.SubView(0, count), to, outer, length, inner);
        Reg.Reductions.LogPlus(to, most.Data.SubView(0, results), results);
        ctx.Pool.Return(most); ctx.Pool.Return(terms);
    }
    /// <inheritdoc/>
    protected override float OfNothing(int type) => float.NegativeInfinity;
}

/// <summary>ONNX's running totals along an axis: CumSum, CumProd and LogCumSumExp.</summary>
public abstract class CumulativeOperator(OperatorRegistry reg, string opType, int operation) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => opType;
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <summary>The axis is the second input (LogCumSumExp has an attribute).</summary>
    protected virtual bool AxisIsInput => true;

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, AxisIsInput ? (int)OperatorInputReader.Require(reg, ctx, 1, OpType, "axis")[0] : ctx.GetInt("axis", 0));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, AxisIsInput ? (int)(await OperatorInputReader.RequireAsync(reg, ctx, 1, OpType, "axis").ConfigureAwait(false))[0] : ctx.GetInt("axis", 0));

    private void Run(OnnxOpContext ctx, int axis)
    {
        OutputShape.Set(ctx, 0, ctx.Inputs[0].Shape);
        if (ctx.Inputs[0].ElementCount == 0) return;
        var view = AxisView.Of(ctx.Inputs[0].Shape, axis, OpType);
        reg.Reductions.Cumulative(ctx.Inputs[0].Data, ctx.Outputs[0].Data, view.Outer, view.Length, view.Inner, operation, ctx.GetInt("exclusive", 0) != 0, ctx.GetInt("reverse", 0) != 0);
    }
}

/// <summary>ONNX CumSum.</summary>
public class CumSumOperator(OperatorRegistry reg) : CumulativeOperator(reg, "CumSum", Kernels.ReductionKernels.Sum);
/// <summary>ONNX CumProd.</summary>
public class CumProdOperator(OperatorRegistry reg) : CumulativeOperator(reg, "CumProd", Kernels.ReductionKernels.Product);
/// <summary>ONNX LogCumSumExp.</summary>
public class LogCumSumExpOperator(OperatorRegistry reg) : CumulativeOperator(reg, "LogCumSumExp", Kernels.ReductionKernels.LogSumExp)
{
    /// <inheritdoc/>
    protected override bool AxisIsInput => false;
}
