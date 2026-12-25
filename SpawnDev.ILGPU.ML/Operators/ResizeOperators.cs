using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// What a Resize or Upsample node asks for: the output's shape and, per axis, the scale (output length / input length before rounding) and the region to take (tf_crop_and_resize).
/// <see cref="Exact"/>: every scale is just the quotient of the two lengths.
/// </summary>
internal sealed record ResizePlan(int[] Shape, float[] Scales, float[] Starts, float[] Ends, bool Exact)
{
    /// <summary>Is the node in the form of opset 10 and before: the scales are input 1 or an attribute, coordinates are not shifted by half an element?</summary>
    internal static bool IsOld(string opType, int inputs) => opType == "Upsample" || inputs == 2;

    /// <summary>
    /// The plan, or null while neither sizes nor scales are known. <paramref name="valuesOf"/> gives an input's values, or null. As onnxruntime: a length from a scale is rounded down, one that
    /// keeps the aspect ratio to the nearest; a size of 0 keeps the input's.
    /// </summary>
    internal static ResizePlan? Of(string opType, int[] input, IReadOnlyDictionary<string, object> attributes, int inputs, Func<int, float[]?> valuesOf)
    {
        int rank = input.Length; bool old = IsOld(opType, inputs);
        static float[]? Known(float[]? values) => values is { Length: > 0 } ? values : null;
        var sizes = old ? null : Known(valuesOf(3));
        var given = sizes != null ? null : old ? Known(AttributeLists.Floats(attributes, "scales")) ?? Known(valuesOf(1)) : Known(valuesOf(2));
        if (sizes == null && given == null) return null;

        var axes = attributes.TryGetValue("axes", out var a) && a is long[] { Length: > 0 } list ? Array.ConvertAll(list, x => (int)(x < 0 ? x + rank : x)) : Enumerable.Range(0, rank).ToArray();
        if (axes.Any(x => x < 0 || x >= rank) || axes.Distinct().Count() != axes.Length) throw new InvalidOperationException($"{opType}: axes [{string.Join(",", axes)}] of an input [{string.Join(",", input)}]");
        if ((sizes ?? given)!.Length != axes.Length) return null;

        var shape = (int[])input.Clone(); var scales = Enumerable.Repeat(1f, rank).ToArray(); var starts = new float[rank]; var ends = Enumerable.Repeat(1f, rank).ToArray(); bool exact = true;
        for (int i = 0; i < axes.Length; i++)
        {
            int axis = axes[i], length = input[axis];
            if (sizes != null)
            {
                if ((int)sizes[i] > 0) shape[axis] = (int)sizes[i];
                scales[axis] = length > 0 ? (float)shape[axis] / length : 1f;
            }
            else
            {
                scales[axis] = given![i]; shape[axis] = (int)MathF.Floor(length * given[i]);
                exact &= shape[axis] == length * (double)given[i];
            }
        }
        string policy = attributes.TryGetValue("keep_aspect_ratio_policy", out var p) ? p.ToString()! : "stretch";
        if (sizes != null && policy != "stretch")
        {
            var wanted = axes.Where(x => input[x] > 0).Select(x => scales[x]).ToArray();
            float one = wanted.Length == 0 ? 1f : policy == "not_larger" ? wanted.Min() : policy == "not_smaller" ? wanted.Max() : throw new NotSupportedException($"{opType}: keep_aspect_ratio_policy '{policy}'");
            foreach (int x in axes) { scales[x] = one; shape[x] = (int)MathF.Round(one * input[x], MidpointRounding.AwayFromZero); }
            exact = false;
        }
        if (Known(old ? null : valuesOf(1)) is { } region)
        {
            if (region.Length != 2 * axes.Length)
            {
                if (attributes.TryGetValue("coordinate_transformation_mode", out var mode) && mode.ToString() == "tf_crop_and_resize") throw new InvalidOperationException($"{opType}: {region.Length} values of roi for {axes.Length} axes");
            }
            else for (int i = 0; i < axes.Length; i++) { starts[axes[i]] = region[i]; ends[axes[i]] = region[axes.Length + i]; }
        }
        return new ResizePlan(shape, scales, starts, ends, exact);
    }

    /// <summary>The plan of a node of which only the output's shape is known.</summary>
    internal static ResizePlan FromShapes(int[] input, int[] output)
        => new(output, input.Select((length, i) => length > 0 ? (float)output[i] / length : 1f).ToArray(), new float[input.Length], Enumerable.Repeat(1f, input.Length).ToArray(), true);
}

/// <summary>How a Resize reads its input, from the node's attributes.</summary>
internal readonly record struct ResizeMode(string Mode, string Coordinates, string Rounding, float CubicA, bool ExcludeOutside, bool Antialias)
{
    /// <summary>
    /// What the elements of output axis <paramref name="axis"/> are made of. The places are found in float32 as onnxruntime does (which of two equally near neighbours is taken depends on it), the
    /// weights in double precision.
    /// </summary>
    internal ResampleTaps Taps(ResizePlan plan, int axis, int length)
    {
        int result = plan.Shape[axis]; float scale = plan.Scales[axis];
        int reach = Mode == "nearest" ? 0 : Mode == "cubic" ? 2 : 1;
        double shrink = Antialias && scale < 1f ? scale : 1.0;        // antialias: the filter is as wide as an output element
        int half = (int)Math.Ceiling(reach / shrink), taps = Mode == "nearest" ? 1 : 2 * half;
        var first = new int[result]; var weights = new float[result * taps]; var exact = new double[taps];
        for (int o = 0; o < result; o++)
        {
            float x = Place(o, length, result, scale, plan.Starts[axis], plan.Ends[axis]);
            if (Coordinates == "tf_crop_and_resize" && (x < 0f || x > length - 1)) { first[o] = ResampleTaps.Outside; continue; }
            if (Mode == "nearest") { first[o] = Nearest(x, scale); weights[o] = 1f; continue; }
            int floor = (int)MathF.Floor(x), from = floor - half + 1; double sum = 0;
            for (int t = 0; t < taps; t++)
            {
                double w = Weight(((double)(from + t) - x) * shrink);
                if (ExcludeOutside && (from + t < 0 || from + t >= length)) w = 0;
                exact[t] = w; sum += w;
            }
            if (sum == 0 || shrink == 1.0 && !ExcludeOutside) sum = 1;
            first[o] = from;
            for (int t = 0; t < taps; t++) weights[o * taps + t] = (float)(exact[t] / sum);
        }
        return new ResampleTaps(length, result, first, weights);
    }

    private double Weight(double distance)
    {
        double t = Math.Abs(distance), a = CubicA;
        if (Mode != "cubic") return Math.Max(0, 1 - t);
        return t <= 1 ? ((a + 2) * t - (a + 3)) * t * t + 1 : t < 2 ? (((t - 5) * t + 8) * t - 4) * a : 0;
    }

    private int Nearest(float x, float scale) => (int)(Rounding switch
    {
        "round_prefer_floor" => MathF.Ceiling(x - 0.5f),
        "round_prefer_ceil" => MathF.Floor(x + 0.5f),
        "floor" => MathF.Floor(x),
        "ceil" => MathF.Ceiling(x),
        "simple" => scale < 1f ? MathF.Ceiling(x) : MathF.Floor(x),        // opset 10 and before, as onnxruntime
        _ => throw new NotSupportedException($"Resize: nearest_mode '{Rounding}'"),
    });

    private float Place(int o, int length, int result, float scale, float start, float end)
    {
        switch (Coordinates)
        {
            case "half_pixel": return (o + 0.5f) / scale - 0.5f;
            case "pytorch_half_pixel": return result > 1 ? (o + 0.5f) / scale - 0.5f : 0f;
            case "align_corners": return result > 1 ? (float)o * (length - 1) / (result - 1) : 0f;
            case "asymmetric": return o / scale;
            case "half_pixel_symmetric": return length / 2f * (1f - result / (scale * length)) + (o + 0.5f) / scale - 0.5f;
            case "tf_crop_and_resize": return result > 1 ? start * (length - 1) + o * (end - start) * (length - 1) / (result - 1) : 0.5f * (start + end) * (length - 1);
            default: throw new NotSupportedException($"Resize: coordinate_transformation_mode '{Coordinates}'");
        }
    }
}

/// <summary>ONNX Resize (all modes, for any axes; with antialias, a region, a policy for the aspect ratio) and its older form Upsample.</summary>
public class ResizeOperator(OperatorRegistry reg, string opType = "Resize") : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => opType;

    /// <summary>The compiler finds the shape from the scales or sizes, if it knows them (<see cref="ResizePlan.Of"/>); else the run does.</summary>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };

    private static bool Has(OnnxOpContext ctx, int input) => ctx.Inputs.Length > input && ctx.Inputs[input]?.ElementCount > 0 && (ctx.InputNames.Length <= input || ctx.InputNames[input] != "");

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var values = new float[]?[4];
        for (int i = 1; i < 4; i++) if (Has(ctx, i)) values[i] = OperatorInputReader.Require(reg, ctx, i, OpType, "values");
        Run(ctx, values);
    }

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        var values = new float[]?[4];
        for (int i = 1; i < 4; i++) if (Has(ctx, i)) values[i] = await OperatorInputReader.RequireAsync(reg, ctx, i, OpType, "values").ConfigureAwait(false);
        Run(ctx, values);
    }

    private void Run(OnnxOpContext ctx, float[]?[] values)
    {
        var x = ctx.Inputs[0]; int rank = x.Shape.Length;
        var plan = ResizePlan.Of(OpType, x.Shape, ctx.Attributes, ctx.Inputs.Length, i => values[i]);
        if (plan != null) OutputShape.Set(ctx, 0, plan.Shape); else plan = ResizePlan.FromShapes(x.Shape, ctx.Outputs[0].Shape);
        var y = ctx.Outputs[0];
        if (y.ElementCount == 0) return;

        bool old = ResizePlan.IsOld(OpType, ctx.Inputs.Length);
        var mode = new ResizeMode(ctx.GetString("mode", "nearest"), ctx.GetString("coordinate_transformation_mode", old ? "asymmetric" : "half_pixel"), ctx.GetString("nearest_mode", old ? "simple" : "round_prefer_floor"),
            ctx.GetFloat("cubic_coeff_a", -0.75f), ctx.GetInt("exclude_outside", 0) != 0, ctx.GetInt("antialias", 0) != 0);
        if (mode.Mode is not ("nearest" or "linear" or "cubic" or "bilinear")) throw new NotSupportedException($"{OpType}: mode '{mode.Mode}'");
        if (mode.Mode == "bilinear") mode = mode with { Mode = "linear" };        // Upsample before opset 9
        bool crop = mode.Coordinates == "tf_crop_and_resize";
        var changed = Enumerable.Range(0, rank).Where(i => x.Shape[i] != y.Shape[i] || plan.Scales[i] != 1f || crop && (plan.Starts[i] != 0f || plan.Ends[i] != 1f)).ToArray();
        bool whole = mode.Mode != "nearest" && !ElementTypes.IsFloat(ctx.TypeOf(0));
        if (changed.Length == 0) { y.Data.SubView(0, y.ElementCount).CopyFrom(x.Data.SubView(0, y.ElementCount)); return; }
        if (!InOnePass(x, y, plan, mode, changed))
        {
            // one axis after the other, first those that become shorter
            float outside = ctx.GetFloat("extrapolation_value", 0f);
            var shape = (int[])x.Shape.Clone(); var from = x.Data;
            var order = changed.OrderBy(i => (float)y.Shape[i] / x.Shape[i]).ToArray();
            for (int n = 0; n < order.Length; n++)
            {
                int axis = order[n], before = 1, after = 1;
                for (int i = 0; i < axis; i++) before *= shape[i];
                for (int i = axis + 1; i < rank; i++) after *= shape[i];
                var taps = mode.Taps(plan, axis, shape[axis]); shape[axis] = y.Shape[axis];
                var to = n == order.Length - 1 ? y : ctx.Pool.Rent((int[])shape.Clone(), "_resize_pass");
                reg.Resample.Along(from, to.Data, before, after, taps, outside);
                from = to.Data;
            }
        }
        // between whole numbers: the nearest one the type has
        if (whole)
        {
            var (low, high) = ElementTypes.Limits(ctx.TypeOf(0));
            reg.ElementWise.UnaryInPlace(y.Data, y.ElementCount, ElementWiseKernels.Functions.RoundWithin, low, high);
        }
    }

    /// <summary>The usual cases, the last two axes with a mode of every framework, have kernels that do both axes at once.</summary>
    private bool InOnePass(Tensor x, Tensor y, ResizePlan plan, ResizeMode mode, int[] changed)
    {
        int rank = x.Shape.Length;
        if (mode.Antialias || changed.Any(i => i < rank - 2)) return false;
        int inH = rank >= 2 ? x.Shape[rank - 2] : 1, inW = x.Shape[rank - 1], outH = rank >= 2 ? y.Shape[rank - 2] : 1, outW = y.Shape[rank - 1], channels = x.ElementCount / (inH * inW);
        if (mode.Mode == "nearest")
        {
            if (changed.Any(i => mode.Taps(plan, i, x.Shape[i]).First is var first && Enumerable.Range(0, first.Length).Any(o => Math.Clamp(first[o], 0, x.Shape[i] - 1) != (int)((long)o * x.Shape[i] / y.Shape[i])))) return false;
            reg.ElementWise.NearestUpsample(x.Data, y.Data, x.Shape, y.Shape);
            return true;
        }
        int code = mode.Coordinates switch { "half_pixel" => 0, "align_corners" => 1, "asymmetric" => 2, "pytorch_half_pixel" => 3, _ => -1 };
        if (code < 0) return false;
        if (plan.Exact && mode.Mode == "cubic") reg.ElementWise.BicubicResize(x.Data, y.Data, channels, inH, inW, outH, outW, code, mode.CubicA, mode.ExcludeOutside);
        else if (plan.Exact && code == 1) reg.ElementWise.BilinearUpsampleAlignCorners(x.Data, y.Data, channels, inH, inW, outH, outW);
        else if (plan.Exact && code == 0) reg.ElementWise.BilinearUpsample(x.Data, y.Data, channels, inH, inW, outH, outW);
        else reg.ElementWise.ResizeScaled(x.Data, y.Data, new ElementWiseKernels.ResizeDims
        {
            C = channels, InH = inH, InW = inW, OutH = outH, OutW = outW, CtMode = code, A = mode.CubicA, ExcludeOutside = mode.ExcludeOutside ? 1 : 0,
            ScaleH = rank >= 2 ? plan.Scales[rank - 2] : 1f, ScaleW = plan.Scales[rank - 1],
        }, cubic: mode.Mode == "cubic");
        return true;
    }
}
