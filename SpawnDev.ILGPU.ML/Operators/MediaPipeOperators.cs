using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// The operators MediaPipe adds to TensorFlow Lite, channels last as in its files. The converter (TFLite/TFLiteOperators.Parts.cs) writes their options as attributes; what can be said with other operators has none here.

/// <summary>MaxPoolingWithArgmax2D and MaxUnpooling2D: pooling that keeps where in its window each value stood, and the way back.</summary>
public class PoolWithPlacesOperator(OperatorRegistry reg, bool back) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => back ? "MaxUnpooling2D" : "MaxPoolingWithArgmax2D";

    private MediaPipeKernels.Window Of(int[] x, Dictionary<string, object> attrs)
    {
        int[] Two(string name) => AttributeLists.Ints(attrs, name) is { Length: 2 } v && v[0] > 0 && v[1] > 0 ? v : throw new InvalidOperationException($"{OpType}: no {name}");
        int[] size = Two("kernel_shape"), step = Two("strides"); if (x.Length != 4) throw new InvalidOperationException($"{OpType} of [{string.Join(",", x)}]"); bool same = attrs.TryGetValue("same", out var v) && Convert.ToInt32(v) != 0;
        int Out(int d) => back ? checked(x[1 + d] * size[d]) : same ? (x[1 + d] + step[d] - 1) / step[d] : Math.Max(0, (x[1 + d] - size[d] + step[d]) / step[d]);
        int height = Out(0), width = Out(1); int Pad(int d, int result) => Math.Max(0, ((back ? x[1 + d] : result) - 1) * step[d] + size[d] - (back ? result : x[1 + d])) / 2;      // TensorFlow's, from the larger picture to the smaller one
        return new() { Height = x[1], Width = x[2], Channels = x[3], OutHeight = height, OutWidth = width, KernelHeight = size[0], KernelWidth = size[1], StepY = step[0], StepX = step[1], PadY = Pad(0, height), PadX = Pad(1, width) };
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var s = Of(inputs[0], attrs); int[] shape = { inputs[0][0], s.OutHeight, s.OutWidth, s.Channels }; return back ? new[] { shape } : new[] { shape, (int[])shape.Clone() };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0]; var s = Of(x.Shape, ctx.Attributes); int[] shape = { x.Shape[0], s.OutHeight, s.OutWidth, s.Channels }; int count = TensorHelpers.ElementCount(shape); OutputShape.Set(ctx, 0, shape);
        if (back)
        {
            if (!ctx.Inputs[1].Shape.SequenceEqual(x.Shape)) throw new InvalidOperationException($"MaxUnpooling2D: places of [{string.Join(",", ctx.Inputs[1].Shape)}] for [{string.Join(",", x.Shape)}]");
            reg.MediaPipe.Unpool(x.Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data, count, s); return;
        }
        if (ctx.Wants(1)) OutputShape.Set(ctx, 1, shape);
        var places = ctx.Wants(1) ? ctx.Outputs[1] : ctx.Pool.Rent(shape); reg.MediaPipe.PoolWithPlaces(x.Data, ctx.Outputs[0].Data, places.Data, count, s);
    }
}

/// <summary>TransformTensorBilinear: a turned and scaled piece of a feature map, by a matrix the model computes.</summary>
public class TransformTensorBilinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "TransformTensorBilinear";

    private static int[] Shape(int[] x, Dictionary<string, object> attrs) => x.Length == 4 && x[0] == 1 && AttributeLists.Ints(attrs, "size") is { Length: 2 } size && size[0] > 0 && size[1] > 0 ? new[] { 1, size[0], size[1], x[3] }
        : throw new InvalidOperationException($"TransformTensorBilinear of [{string.Join(",", x)}]");

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { Shape(inputs[0], attrs) };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0]; var y = Shape(x.Shape, ctx.Attributes); if (ctx.Inputs[1].ElementCount < 8) throw new InvalidOperationException($"TransformTensorBilinear: a matrix of [{string.Join(",", ctx.Inputs[1].Shape)}]"); OutputShape.Set(ctx, 0, y);
        reg.MediaPipe.Transformed(x.Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(y), new() { Height = x.Shape[1], Width = x.Shape[2], Channels = x.Shape[3], OutHeight = y[1], OutWidth = y[2], Middles = ctx.GetInt("middles") });
    }
}

/// <summary>Resampler: every pixel of the result names the place in the picture it comes from.</summary>
public class ResamplerOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Resampler";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], places = ctx.Inputs[1]; if (x.Shape.Length != 4 || !places.Shape.SequenceEqual(new[] { x.Shape[0], x.Shape[1], x.Shape[2], 2 })) throw new InvalidOperationException($"Resampler: places [{string.Join(",", places.Shape)}] for [{string.Join(",", x.Shape)}]");
        OutputShape.Set(ctx, 0, x.Shape); reg.MediaPipe.Resampled(x.Data, places.Data, ctx.Outputs[0].Data, x.ElementCount, new() { Height = x.Shape[1], Width = x.Shape[2], Channels = x.Shape[3], OutHeight = x.Shape[1], OutWidth = x.Shape[2] });
    }
}

/// <summary>Landmarks2TransformMatrix: from points of a face to the matrix that cuts out the box around some of them, such as an eye or the lips.</summary>
public class LandmarksToMatrixOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Landmarks2TransformMatrix";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { 1, 4, 4 } };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var which = ctx.GetInts("points"); int points = ctx.Inputs[0].ElementCount / 3; var s = new MediaPipeKernels.Points
        {
            Left = ctx.GetInt("left"), Right = ctx.GetInt("right"), Count = which.Length, Version = ctx.GetInt("version", 2), OutHeight = ctx.GetInt("out_height"), OutWidth = ctx.GetInt("out_width"), InHeight = ctx.GetInt("in_height"),
            InWidth = ctx.GetInt("in_width"), Range = ctx.GetInt("range"), TargetCos = MathF.Cos(ctx.GetFloat("target")), TargetSin = MathF.Sin(ctx.GetFloat("target")), ScaleX = ctx.GetFloat("scale_x", 1f), ScaleY = ctx.GetFloat("scale_y", 1f),
        };
        if (which.Length == 0 || which.Append(s.Left).Append(s.Right).Any(p => p < 0 || p >= points) || s.OutHeight < 1 || s.OutWidth < 1 || s.Version == 1 && s.Range < 1) throw new InvalidOperationException($"Landmarks2TransformMatrix: options that do not fit {points} points");
        OutputShape.Set(ctx, 0, new[] { 1, 4, 4 }); reg.MediaPipe.BoxMatrix(ctx.Inputs[0].Data, reg.IntParamsView(which), ctx.Outputs[0].Data, s);
    }
}
