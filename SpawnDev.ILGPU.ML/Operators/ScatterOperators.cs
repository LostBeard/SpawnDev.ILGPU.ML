using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>What ONNX's scatter operators share: the output begins as a copy of the data, and the attribute reduction says what an update does.</summary>
public abstract class ScatteringOperator(string opType) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => opType;
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <summary>Puts the updates into the output.</summary>
    protected abstract void Scatter(OnnxOpContext ctx, Tensor output, ScatterReduction reduction, bool integers);

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var data = ctx.Inputs[0];
        OutputShape.Set(ctx, 0, data.Shape);
        if (data.ElementCount == 0) return;
        ctx.Outputs[0].Data.SubView(0, data.ElementCount).CopyFrom(data.Data.SubView(0, data.ElementCount));
        var name = ctx.GetString("reduction", "none");
        var reduction = name.ToLowerInvariant() switch
        {
            "none" or "" => ScatterReduction.None, "add" => ScatterReduction.Add, "mul" => ScatterReduction.Mul, "min" => ScatterReduction.Min, "max" => ScatterReduction.Max, "mean" => ScatterReduction.Mean,
            _ => throw new NotSupportedException($"{OpType}: reduction '{name}'"),
        };
        Scatter(ctx, ctx.Outputs[0], reduction, Graph.GraphExecutor.IsIntegerType(ctx.TypeOf(0)));
    }
}

/// <summary>ONNX ScatterElements: every update goes where its place in the index tensor says, with the index in place of the coordinate along the axis.</summary>
public class ScatterElementsOperator : ScatteringOperator
{
    private readonly OperatorRegistry _reg;
    /// <summary>The operator under its own name.</summary>
    public ScatterElementsOperator(OperatorRegistry reg) : this(reg, "ScatterElements") { }
    /// <summary>The operator under another name.</summary>
    protected ScatterElementsOperator(OperatorRegistry reg, string opType) : base(opType) => _reg = reg;

    /// <inheritdoc/>
    protected override void Scatter(OnnxOpContext ctx, Tensor output, ScatterReduction reduction, bool integers)
        => _reg.Scatter.ScatterElements(ctx.Inputs[1].Data, ctx.Inputs[2].Data, output.Data, ctx.Inputs[1].Shape, output.Shape, AxisView.Of(output.Shape, ctx.GetInt("axis", 0), OpType).Axis,
            output.ElementCount, reduction, integers);
}

/// <summary>ONNX Scatter, the name ScatterElements had up to opset 10.</summary>
public class ScatterOperator(OperatorRegistry reg) : ScatterElementsOperator(reg, "Scatter");

/// <summary>ONNX ScatterND: the last dimension of the indices is a tuple that names an element or a slice of the data.</summary>
public class ScatterNDOperator(OperatorRegistry reg) : ScatteringOperator("ScatterND")
{
    /// <inheritdoc/>
    protected override void Scatter(OnnxOpContext ctx, Tensor output, ScatterReduction reduction, bool integers)
    {
        int[] shape = output.Shape, index = ctx.Inputs[1].Shape;
        int depth = index.Length > 0 ? index[^1] : 0;
        if (depth <= 0 || depth > shape.Length) throw new NotSupportedException($"ScatterND: index tuples of {depth} for data of rank {shape.Length}");
        int updates = 1, slice = 1;
        for (int i = 0; i < index.Length - 1; i++) updates *= index[i];
        for (int i = depth; i < shape.Length; i++) slice *= shape[i];
        reg.Scatter.ScatterND(ctx.Inputs[1].Data, ctx.Inputs[2].Data, output.Data, shape, depth, updates, slice, output.ElementCount, reduction, integers);
    }
}
