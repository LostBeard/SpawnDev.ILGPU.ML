using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>A shape seen from one of its axes: how many elements the dimensions before it make, how long it is, how many elements the dimensions after it make.</summary>
internal readonly record struct AxisView(int Axis, int Outer, int Length, int Inner)
{
    internal static AxisView Of(int[] shape, int axis, string what)
    {
        int at = axis < 0 ? axis + shape.Length : axis;
        if (shape.Length == 0 && at is 0 or -1) return new AxisView(0, 1, 1, 1);
        if (at < 0 || at >= shape.Length) throw new InvalidOperationException($"{what}: axis {axis} is not one of the shape [{string.Join(",", shape)}]");
        int outer = 1, inner = 1;
        for (int i = 0; i < at; i++) outer *= shape[i];
        for (int i = at + 1; i < shape.Length; i++) inner *= shape[i];
        return new AxisView(at, outer, shape[at], inner);
    }
}

/// <summary>ONNX's ArgMax and ArgMin: the index of the largest or smallest value along an axis, of equal ones the first or, with select_last_index, the last.</summary>
public abstract class ArgExtremeOperator(OperatorRegistry reg, string opType, bool smallest) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => opType;
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var shape = inputs[0].ToList();
        int axis = attrs.TryGetValue("axis", out var a) ? Convert.ToInt32(a) : 0;
        if (axis < 0) axis += shape.Count;
        if (attrs.TryGetValue("keepdims", out var keep) && Convert.ToInt32(keep) == 0) shape.RemoveAt(axis);
        else shape[axis] = 1;
        return new[] { shape.ToArray() };
    }
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var view = AxisView.Of(ctx.Inputs[0].Shape, ctx.GetInt("axis", 0), OpType);
        reg.ElementWise.ArgExtreme(ctx.Inputs[0].Data, ctx.Outputs[0].Data, view.Outer, view.Length, view.Inner, smallest, ctx.GetInt("select_last_index", 0) != 0);
    }
}

/// <summary>ONNX ArgMax.</summary>
public class ArgMaxOperator(OperatorRegistry reg) : ArgExtremeOperator(reg, "ArgMax", false);
/// <summary>ONNX ArgMin.</summary>
public class ArgMinOperator(OperatorRegistry reg) : ArgExtremeOperator(reg, "ArgMin", true);

/// <summary>ONNX Hardmax: 1 at the largest value along the axis (of equal ones the first), else 0. Before opset 13 the axis cuts the shape in two: see <see cref="Onnx.OnnxOpsets"/>.</summary>
public class HardmaxOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Hardmax";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var view = AxisView.Of(ctx.Inputs[0].Shape, ctx.GetInt("axis", -1), OpType);
        if (ctx.GetInt(Onnx.OnnxOpsets.FromAxisOn, 0) != 0) view = view with { Length = view.Length * view.Inner, Inner = 1 };
        reg.ElementWise.Hardmax(ctx.Inputs[0].Data, ctx.Outputs[0].Data, view.Outer, view.Length, view.Inner);
    }
}

/// <summary>ONNX OneHot: a new axis as long as <c>depth</c>, with the on value where the index points and the off value everywhere else.</summary>
public class OneHotOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <summary>The attribute the compiler puts the depth in when it knows it: the shape of the output depends on that value.</summary>
    internal const string Depth = "_resolved_depth";

    /// <inheritdoc/>
    public string OpType => "OneHot";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { Shape(inputs[0], attrs.TryGetValue("axis", out var a) ? Convert.ToInt32(a) : -1, attrs.TryGetValue(Depth, out var d) ? Convert.ToInt32(d) : 1) };

    private static int[] Shape(int[] indices, int axis, int depth)
    {
        var shape = indices.ToList();
        shape.Insert(axis < 0 ? axis + indices.Length + 1 : axis, depth);
        return shape.ToArray();
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.Require(reg, ctx, 1, OpType, "depth"));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 1, OpType, "depth").ConfigureAwait(false));

    private void Run(OnnxOpContext ctx, float[] depth)
    {
        var shape = Shape(ctx.Inputs[0].Shape, ctx.GetInt("axis", -1), (int)depth[0]);
        OutputShape.Set(ctx, 0, shape);
        var view = AxisView.Of(shape, ctx.GetInt("axis", -1), OpType);
        reg.ElementWise.OneHot(ctx.Inputs[0].Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data, view.Outer, view.Length, view.Inner);
    }
}

/// <summary>ONNX Compress: the slices along an axis (without one: the elements of the flattened input) for which the condition is true. The condition may be shorter than the axis.</summary>
public class CompressOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Compress";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)      // how many there are is data: no more than all
        => new[] { attrs.ContainsKey("axis") ? inputs[0] : new[] { TensorHelpers.ElementCount(inputs[0]) } };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.Require(reg, ctx, 1, OpType, "condition"));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 1, OpType, "condition").ConfigureAwait(false));

    private void Run(OnnxOpContext ctx, float[] condition)
    {
        bool flat = !ctx.Attributes.ContainsKey("axis");
        var shape = flat ? new[] { ctx.Inputs[0].ElementCount } : (int[])ctx.Inputs[0].Shape.Clone();
        var view = AxisView.Of(shape, flat ? 0 : ctx.GetInt("axis", 0), OpType);
        var chosen = new List<float>();
        for (int i = 0; i < condition.Length && i < view.Length; i++) if (condition[i] != 0f) chosen.Add(i);
        shape[view.Axis] = chosen.Count;
        OutputShape.Set(ctx, 0, shape);
        if (TensorHelpers.ElementCount(shape) == 0) return;
        var indices = ctx.Pool.Rent(new[] { chosen.Count }, "_compress_indices");
        indices.Data.SubView(0, chosen.Count).CopyFromCPU(chosen.ToArray());
        reg.Gather.GatherGenericFloat(ctx.Inputs[0].Data, indices.Data, ctx.Outputs[0].Data, chosen.Count, view.Inner, view.Outer, view.Length);
        ctx.Pool.Return(indices);
    }
}

/// <summary>ONNX Unique: the different values (with an axis: the different slices along it), sorted or in the order they come, with where each first stands, which one every element is, and how
/// often each comes.</summary>
public class UniqueOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Unique";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)      // how many there are is data: no more than all
    {
        var view = View(inputs[0], attrs.TryGetValue("axis", out var a) ? Convert.ToInt32(a) : null, out var shape);
        return new[] { shape, new[] { view.Length }, new[] { view.Length }, new[] { view.Length } };
    }

    private static AxisView View(int[] input, int? axis, out int[] shape)
    {
        shape = axis == null ? new[] { TensorHelpers.ElementCount(input) } : (int[])input.Clone();
        return AxisView.Of(shape, axis ?? 0, "Unique");
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, ctx.Inputs[0].ElementCount == 0 ? Array.Empty<float>() : OperatorInputReader.Require(reg, ctx, 0, OpType, "X"));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx)
        => Run(ctx, ctx.Inputs[0].ElementCount == 0 ? Array.Empty<float>() : await OperatorInputReader.RequireAsync(reg, ctx, 0, OpType, "X").ConfigureAwait(false));

    private static void Run(OnnxOpContext ctx, float[] x)
    {
        var view = View(ctx.Inputs[0].Shape, ctx.Attributes.ContainsKey("axis") ? ctx.GetInt("axis", 0) : null, out var shape);
        int Compare(int a, int b)
        {
            for (int o = 0; o < view.Outer; o++)
                for (int i = 0; i < view.Inner; i++)
                {
                    int c = Order(x[(o * view.Length + a) * view.Inner + i], x[(o * view.Length + b) * view.Inner + i]);
                    if (c != 0) return c;
                }
            return 0;
        }
        static int Order(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.IsNaN(a).CompareTo(float.IsNaN(b)) : a.CompareTo(b);      // NaN stands behind every number

        var order = Enumerable.Range(0, view.Length).ToArray();
        Array.Sort(order, (a, b) => Compare(a, b) is var c && c != 0 ? c : a - b);
        var groups = new List<(int First, List<int> Members)>();
        foreach (int i in order)
        {
            if (groups.Count == 0 || Compare(groups[^1].First, i) != 0) groups.Add((i, new List<int>()));
            groups[^1].Members.Add(i);
        }
        if (ctx.GetInt("sorted", 1) == 0) groups.Sort((a, b) => a.First - b.First);

        int count = groups.Count;
        shape[view.Axis] = count;
        var y = new float[view.Outer * count * view.Inner];
        var first = new float[count]; var number = new float[count]; var which = new float[view.Length];
        for (int g = 0; g < count; g++)
        {
            first[g] = groups[g].First; number[g] = groups[g].Members.Count;
            foreach (int i in groups[g].Members) which[i] = g;
            for (int o = 0; o < view.Outer; o++) Array.Copy(x, (o * view.Length + groups[g].First) * view.Inner, y, (o * count + g) * view.Inner, view.Inner);
        }
        Give(0, shape, y); Give(1, new[] { count }, first); Give(2, new[] { view.Length }, which); Give(3, new[] { count }, number);

        void Give(int output, int[] to, float[] values)
        {
            if (output >= ctx.Outputs.Length || ctx.Outputs[output] == null) return;
            OutputShape.Set(ctx, output, to);
            if (values.Length > 0) ctx.Outputs[output].Data.SubView(0, values.Length).CopyFromCPU(values);
        }
    }
}

/// <summary>ONNX SpaceToDepth: blocks of blocksize x blocksize elements go into the channels. Mode DCR (the default) puts the places in a block in front of the channels, CRD behind them.</summary>
public class SpaceToDepthOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "SpaceToDepth";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int b = attrs.TryGetValue("blocksize", out var v) ? Convert.ToInt32(v) : 2;
        var s = inputs[0];
        return new[] { new[] { s[0], s[1] * b * b, s[2] / b, s[3] / b } };
    }
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        int b = ctx.GetInt("blocksize", 2);
        var s = ctx.Inputs[0].Shape;
        reg.Transpose.Transpose(ctx.Inputs[0].Data, ctx.Outputs[0].Data, new[] { s[0], s[1], s[2] / b, b, s[3] / b, b },
            ctx.GetString("mode", "DCR") == "CRD" ? new[] { 0, 1, 3, 5, 2, 4 } : new[] { 0, 3, 5, 1, 2, 4 });
    }
}

/// <summary>Gives an output the shape an operator finds while it runs.</summary>
internal static class OutputShape
{
    /// <summary>The shape is set where it is; a buffer too small for it is replaced (the executor reads the outputs from the context afterwards).</summary>
    internal static void Set(OnnxOpContext ctx, int output, int[] shape)
    {
        if (ctx.Outputs[output].Shape.AsSpan().SequenceEqual(shape)) return;
        if (ctx.Outputs[output].Data.Length >= TensorHelpers.ElementCount(shape)) ctx.Outputs[output].Shape = shape;
        else
        {
            // the larger buffer takes the name of the output, so that it goes back to the pool when its last reader has run (see SubgraphOutputCopy.CopyOrAdopt)
            string? name = output < ctx.OutputNames.Length ? ctx.OutputNames[output] : null;
            bool own = !string.IsNullOrEmpty(name) && ctx.Outputs[output].Name == name && ctx.Pool.ReturnIfOwned(ctx.Outputs[output]);
            ctx.Outputs[output] = ctx.Pool.Rent(shape, own ? name : "_shape_found");
        }
    }
}
