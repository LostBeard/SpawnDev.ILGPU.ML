using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>ONNX GridSample: pictures (4-D) and volumes (5-D) read at the places a grid gives; nearest, linear and cubic, with zeros, the border or the mirrored input outside.</summary>
public class GridSampleOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "GridSample";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { inputs[0][0], inputs[0][1] }.Concat(inputs[1].Skip(1).SkipLast(1)).ToArray() };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var grid = ctx.Inputs[1]; int spatial = x.Shape.Length - 2;
        string mode = ctx.GetString("mode", "linear"), padding = ctx.GetString("padding_mode", "zeros");
        if (spatial is not (2 or 3) || grid.Shape.Length != spatial + 2 || grid.Shape[^1] != spatial)
            throw new NotSupportedException($"GridSample: input [{string.Join(",", x.Shape)}] with grid [{string.Join(",", grid.Shape)}]; there are two or three spatial dimensions");
        int places = 1; for (int i = 1; i <= spatial; i++) places *= grid.Shape[i];
        OutputShape.Set(ctx, 0, InferOutputShapes(new[] { x.Shape, grid.Shape }, ctx.Attributes)[0]);
        int count = ctx.Outputs[0].ElementCount;
        if (count == 0) return;
        reg.Sampling.Grid(x.Data, grid.Data, ctx.Outputs[0].Data, count, x.Shape[1], places, x.Shape[2..], ctx.GetInt("align_corners", 0) != 0,
            padding switch { "zeros" => 0, "border" => 1, "reflection" => 2, _ => throw new NotSupportedException($"GridSample: padding_mode '{padding}'") },
            mode switch { "nearest" => 0, "linear" or "bilinear" => 1, "cubic" or "bicubic" => 2, _ => throw new NotSupportedException($"GridSample: mode '{mode}'") });
    }
}

/// <summary>ONNX AffineGrid: the grid for GridSample that turns, moves and scales pictures or volumes.</summary>
public class AffineGridOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "AffineGrid";
    /// <summary>The size is a value: the compiler hands it over if it knows it. If not, only the grid's rank is known before the operator runs.</summary>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { attrs.TryGetValue("_resolved_size", out var known) && known is long[] { Length: 4 or 5 } size ? Shape(inputs[0][0], Array.ConvertAll(size[2..], v => (int)v))
            : Shape(inputs[0][0], inputs[0].Length == 3 && inputs[0][1] == 3 ? new[] { 1, 1, 1 } : new[] { 1, 1 }) };

    private static int[] Shape(int images, int[] spatial) => spatial.Prepend(images).Append(spatial.Length).ToArray();

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.Require(reg, ctx, 1, OpType, "size"));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 1, OpType, "size").ConfigureAwait(false));

    private void Run(OnnxOpContext ctx, float[] size)
    {
        if (size.Length is not (4 or 5)) throw new NotSupportedException($"AffineGrid: size [{string.Join(",", size)}]; there are two or three spatial dimensions");
        var spatial = Array.ConvertAll(size[2..], v => (int)v);
        OutputShape.Set(ctx, 0, Shape(ctx.Inputs[0].Shape[0], spatial));
        int count = ctx.Outputs[0].ElementCount;
        if (count > 0) reg.Sampling.Affine(ctx.Inputs[0].Data, ctx.Outputs[0].Data, count, spatial, ctx.GetInt("align_corners", 0) != 0);
    }
}

/// <summary>ONNX RoiAlign: regions of pictures brought to one size.</summary>
public class RoiAlignOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "RoiAlign";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { new[] { inputs[1][0], inputs[0][1], attrs.TryGetValue("output_height", out var h) ? Convert.ToInt32(h) : 1, attrs.TryGetValue("output_width", out var w) ? Convert.ToInt32(w) : 1 } };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0].Shape; var to = InferOutputShapes(new[] { x, ctx.Inputs[1].Shape }, ctx.Attributes)[0];
        OutputShape.Set(ctx, 0, to);
        int count = ctx.Outputs[0].ElementCount;
        if (count == 0) return;
        string mode = ctx.GetString("mode", "avg"), coordinates = ctx.GetString("coordinate_transformation_mode", "half_pixel");
        var picture = ctx.Inputs.Length > 2 && ctx.Inputs[2]?.ElementCount > 0 ? ctx.Inputs[2].Data : reg.ParamsView(new float[to[0]]);
        reg.Sampling.Regions(ctx.Inputs[0].Data, ctx.Inputs[1].Data, picture, ctx.Outputs[0].Data, count, x[1], x[2], x[3], to[2], to[3], ctx.GetFloat("spatial_scale", 1f), ctx.GetInt("sampling_ratio", 0),
            coordinates switch { "half_pixel" => true, "output_half_pixel" => false, _ => throw new NotSupportedException($"RoiAlign: coordinate_transformation_mode '{coordinates}'") },
            mode switch { "avg" => false, "max" => true, _ => throw new NotSupportedException($"RoiAlign: mode '{mode}'") });
    }
}
