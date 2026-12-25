using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>ONNX ConvTranspose over one to three spatial dimensions.</summary>
public class ConvTransposeOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "ConvTranspose";

    private sealed record Plan(int Groups, int Channels, int[] In, int[] Out, int[] Kernel, int[] Strides, int[] Dilations, int[] Before);

    /// <summary>
    /// As ONNX defines it, with onnxruntime's rounding: a given output_shape (or, with auto_pad SAME, input x stride) decides the padding, an odd one longer at the end only for SAME_UPPER; an output
    /// longer than the input reaches is filled up at the end.
    /// </summary>
    private static Plan Of(int[] x, int[] w, IReadOnlyDictionary<string, object> attrs)
    {
        int rank = x.Length - 2;
        if (rank is < 1 or > 3 || w.Length != x.Length)
            throw new NotSupportedException($"ConvTranspose: input [{string.Join(",", x)}] with weight [{string.Join(",", w)}]; an input has one to three spatial dimensions (one with fewer can come from a Resize or Expand whose shape was not found)");
        int[] Of(string name, int otherwise, int n) => attrs.TryGetValue(name, out var v) && v is long[] given && given.Length >= n ? Array.ConvertAll(given, g => (int)g) : Enumerable.Repeat(otherwise, n).ToArray();
        int groups = attrs.TryGetValue("group", out var g) ? Convert.ToInt32(g) : 1; string auto = attrs.TryGetValue("auto_pad", out var a) ? a.ToString()! : "NOTSET";
        int[] kernel = w[2..], size = x[2..], strides = Of("strides", 1, rank), dilations = Of("dilations", 1, rank), pads = Of("pads", 0, 2 * rank), more = Of("output_padding", 0, rank), before = new int[rank], result = new int[rank];
        var wanted = attrs.TryGetValue("output_shape", out var o) && o is long[] { Length: > 0 } shape ? shape : null;
        bool same = auto is "SAME_UPPER" or "SAME_LOWER";
        for (int i = 0; i < rank; i++)
        {
            int all = (size[i] - 1) * strides[i] + (kernel[i] - 1) * dilations[i] + 1 + more[i];
            if (wanted == null && !same)
            {
                before[i] = auto == "VALID" ? 0 : pads[i]; result[i] = auto == "VALID" ? all : all - pads[i] - pads[rank + i];
                continue;
            }
            result[i] = wanted != null ? (int)wanted[wanted.Length - rank + i] : size[i] * strides[i];
            int cut = Math.Max(0, all - result[i]);
            before[i] = auto == "SAME_UPPER" ? cut / 2 : cut - cut / 2;
        }
        // the weight is [input channels, output channels / groups, kernel]
        return new Plan(groups, w[1] * groups, size, result, kernel, strides, dilations, before);
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var plan = Of(inputs[0], inputs[1], attrs);
        return new[] { plan.Out.Prepend(plan.Channels).Prepend(inputs[0][0]).ToArray() };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var w = ctx.Inputs[1]; int batch = x.Shape[0], channels = x.Shape[1];
        var plan = Of(x.Shape, w.Shape, ctx.Attributes);
        OutputShape.Set(ctx, 0, plan.Out.Prepend(plan.Channels).Prepend(batch).ToArray());
        if (ctx.Outputs[0].ElementCount == 0) return;
        // always a bias: a rented buffer is not zero, and a branch in the kernel changes the order of the sum on WebGL (ANGLE)
        var bias = ctx.Inputs.Length > 2 && ctx.Inputs[2]?.ElementCount > 0 ? ctx.Inputs[2].Data : reg.ParamsView(new float[plan.Channels]);
        int[] size = plan.In, result = plan.Out, kernel = plan.Kernel, strides = plan.Strides, dilations = plan.Dilations, before = plan.Before;
        int Natural(int i) => (size[i] - 1) * strides[i] + (kernel[i] - 1) * dilations[i] + 1 - before[i];
        if (size.Length == 1 && before[0] >= 0)
            reg.ConvTranspose1D.Forward(x.Data, w.Data, bias, ctx.Outputs[0].Data, batch, channels, size[0], plan.Channels, kernel[0], strides[0], before[0], 0, dilations[0], plan.Groups, result[0] - Natural(0));
        else if (size.Length == 2 && plan.Groups == 1 && strides[0] == strides[1] && before[0] == before[1] && before[0] >= 0 && dilations[0] == 1 && dilations[1] == 1)
            reg.ConvTranspose.Forward(x.Data, w.Data, bias, ctx.Outputs[0].Data, channels, size[0], size[1], plan.Channels, kernel[0], kernel[1], strides[0], before[0], batch,
                result[0] - Natural(0) + before[0], result[1] - Natural(1) + before[1]);
        else
            reg.ConvTransposeND.Forward(x.Data, w.Data, bias, ctx.Outputs[0].Data, batch, channels, plan.Channels, plan.Groups, size, result, kernel, strides, dilations, before);
    }
}
