using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX BatchNormalization: (x - mean) / sqrt(variance + epsilon) * scale + bias, one of each a channel. With training_mode the mean and the variance are those of the batch, and outputs 1 and 2 are the
/// given ones moved towards them by 1 - momentum.
/// </summary>
public class BatchNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "BatchNormalization";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => attrs.TryGetValue("training_mode", out var training) && Convert.ToInt32(training) != 0 ? new[] { inputs[0], inputs[3], inputs[4] } : new[] { inputs[0] };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var shape = x.Shape;
        var (images, channels, _, _) = shape.Length >= 4 ? LayoutHelper.GetDims(shape, ctx.Format) : (shape[0], shape.Length > 1 ? shape[1] : 1, 1, 1);
        if (x.ElementCount == 0) return;
        int places = x.ElementCount / (images * channels); float epsilon = ctx.GetFloat("epsilon", 1e-5f);        // ONNX's default; TensorFlow and Keras write 1e-3
        if (ctx.GetInt("training_mode", 0) == 0)
        {
            reg.Normalization.BatchNorm(x.Data, ctx.Outputs[0].Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, ctx.Inputs[3].Data, ctx.Inputs[4].Data, images, channels, places, epsilon);
            return;
        }
        if (ctx.Format != DataFormat.NCHW && shape.Length >= 4) throw new NotSupportedException("BatchNormalization with training_mode is for channels first");
        int each = images * places;
        Tensor rows = ctx.Pool.Rent(new[] { channels, each }, "_batchnorm_rows"), squares = ctx.Pool.Rent(new[] { channels, each }, "_batchnorm_squares"),
            mean = ctx.Pool.Rent(new[] { channels }, "_batchnorm_mean"), variance = ctx.Pool.Rent(new[] { channels }, "_batchnorm_variance");
        reg.Transpose.Transpose(x.Data, rows.Data, new[] { images, channels, places }, new[] { 1, 0, 2 });
        reg.Reductions.MeanAndVariance(rows.Data, mean.Data, variance.Data, squares.Data, channels, each);
        reg.Normalization.BatchNorm(x.Data, ctx.Outputs[0].Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, mean.Data, variance.Data, images, channels, places, epsilon);
        float momentum = ctx.GetFloat("momentum", 0.9f);
        for (int i = 1; i <= 2 && i < ctx.Outputs.Length; i++)
        {
            if (!ctx.Wants(i)) continue;
            reg.ElementWise.Scale(ctx.Inputs[2 + i].Data, ctx.Outputs[i].Data, channels, momentum);
            reg.ElementWise.AddScaledInPlace(ctx.Outputs[i].Data, (i == 1 ? mean : variance).Data, channels, 1f - momentum);
        }
        foreach (var t in new[] { rows, squares, mean, variance }) ctx.Pool.Return(t);
    }
}
