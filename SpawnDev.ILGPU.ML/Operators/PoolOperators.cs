using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>ONNX's MaxPool, AveragePool and LpPool over one to three spatial dimensions. Channels stand first, or last in nodes with <c>_data_format = "NHWC"</c>.</summary>
public abstract class PoolOperator : IOnnxOperator
{
    private readonly OperatorRegistry _reg;
    private readonly PoolingKind _kind;
    internal PoolOperator(OperatorRegistry reg, string opType, PoolingKind kind) => (_reg, OpType, _kind) = (reg, opType, kind);

    /// <inheritdoc/>
    public string OpType { get; }
    /// <inheritdoc/>
    public bool LeavesOutUnnamedOutputs => true;

    private static int[] Ints(Dictionary<string, object> attrs, string name) => attrs.TryGetValue(name, out var v) && v is long[] longs ? longs.Select(x => (int)x).ToArray() : Array.Empty<int>();

    private PoolingWindow Window(int[] x, Dictionary<string, object> attrs, out bool channelsLast)
    {
        channelsLast = x.Length == 4 && attrs.TryGetValue("_data_format", out var format) && format?.ToString() == "NHWC";
        if (x.Length < 3) throw new NotSupportedException($"{OpType}: an input of rank {x.Length}");
        var kernel = Ints(attrs, "kernel_shape");
        if (kernel.Length == 0) throw new InvalidOperationException($"{OpType}: the attribute kernel_shape is missing");
        return PoolingWindow.Of(OpType, channelsLast ? x[1..3] : x[2..], kernel, Ints(attrs, "strides"), Ints(attrs, "dilations"), Ints(attrs, "pads"),
            attrs.TryGetValue("auto_pad", out var pad) ? pad?.ToString() ?? "NOTSET" : "NOTSET", attrs.TryGetValue("ceil_mode", out var ceil) && Convert.ToInt32(ceil) != 0);
    }

    private static int[] Shape(int[] x, PoolingWindow window, bool channelsLast)
        => channelsLast ? new[] { x[0], window.Out[0], window.Out[1], x[3] } : new[] { x[0], x[1] }.Concat(window.Out).ToArray();

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var shape = Shape(inputs[0], Window(inputs[0], attrs, out bool channelsLast), channelsLast);
        return _kind == PoolingKind.Max ? new[] { shape, shape } : new[] { shape };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        var window = Window(x.Shape, ctx.Attributes, out bool channelsLast);
        var shape = Shape(x.Shape, window, channelsLast); int count = TensorHelpers.ElementCount(shape), channels = channelsLast ? x.Shape[3] : 0;
        OutputShape.Set(ctx, 0, shape);
        if (count == 0) return;
        _reg.Pooling.Pool(x.Data, ctx.Outputs[0].Data, window, _kind, count, channels, ctx.GetInt("count_include_pad", 0) != 0, ctx.GetInt("p", 2));
        if (_kind != PoolingKind.Max || !ctx.Wants(1)) return;
        OutputShape.Set(ctx, 1, shape);
        _reg.Pooling.PlaceOfMax(x.Data, ctx.Outputs[1].Data, window, count, channels, ctx.GetInt("storage_order", 0) != 0);
    }
}

/// <summary>ONNX MaxPool, with the places of the largest elements as its second output.</summary>
public class MaxPoolOperator(OperatorRegistry reg) : PoolOperator(reg, "MaxPool", PoolingKind.Max);
/// <summary>ONNX AveragePool; the padding counts only with count_include_pad.</summary>
public class AveragePoolOperator(OperatorRegistry reg) : PoolOperator(reg, "AveragePool", PoolingKind.Average);
/// <summary>ONNX LpPool: the p-norm of each window.</summary>
public class LpPoolOperator(OperatorRegistry reg) : PoolOperator(reg, "LpPool", PoolingKind.Lp);

/// <summary>ONNX GlobalLpPool: the p-norm of each channel.</summary>
public class GlobalLpPoolOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "GlobalLpPool";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0].Select((d, i) => i < 2 ? d : 1).ToArray() };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int count = x.ElementCount, results = ctx.Outputs[0].ElementCount, p = ctx.GetInt("p", 2);
        if (count == 0) return;
        var terms = ctx.Pool.Rent(new[] { count }, "_lp_terms");
        if (p == 2) reg.ElementWise.Square(x.Data, terms.Data, count);
        else reg.ElementWise.Unary(x.Data, terms.Data, count, ElementWiseKernels.Functions.PowerOfMagnitude, p);
        reg.Reductions.ReduceSum(terms.Data, ctx.Outputs[0].Data, results, count / results, 1);
        if (p == 2) reg.ElementWise.SqrtInPlace(ctx.Outputs[0].Data, results);
        else reg.ElementWise.UnaryInPlace(ctx.Outputs[0].Data, results, ElementWiseKernels.Functions.PowerOfMagnitude, 1f / p);
        ctx.Pool.Return(terms);
    }
}

/// <summary>ONNX MeanVarianceNormalization: (x - mean) / (deviation + epsilon), over any axes. Without the attribute they are all but the channels.</summary>
public class MeanVarianceNormalizationOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "MeanVarianceNormalization";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int rank = x.Shape.Length, count = x.ElementCount;
        if (count == 0) return;
        var axes = ctx.GetLongs("axes").Select(a => (int)(a < 0 ? a + rank : a)).ToArray();
        if (axes.Length == 0) axes = Enumerable.Range(0, rank).Where(i => i != 1).ToArray();
        // the kernels take one mean per row: the axes go to the end, and back afterwards
        var order = Enumerable.Range(0, rank).Where(i => !axes.Contains(i)).Concat(axes.Distinct().OrderBy(i => i)).ToArray();
        int length = 1; foreach (int a in axes.Distinct()) length *= x.Shape[a];
        bool moved = !order.SequenceEqual(Enumerable.Range(0, rank));
        int rows = count / length; float epsilon = ctx.GetFloat("epsilon", 1e-9f);
        var from = moved ? ctx.Pool.Rent(new[] { count }, "_mvn_in") : x; var to = moved ? ctx.Pool.Rent(new[] { count }, "_mvn_out") : ctx.Outputs[0];
        if (moved) reg.Transpose.Transpose(x.Data, from.Data, x.Shape, order);
        var mean = ctx.Pool.Rent(new[] { rows }, "_mvn_mean"); var variance = ctx.Pool.Rent(new[] { rows }, "_mvn_variance"); var squares = ctx.Pool.Rent(new[] { count }, "_mvn_squares");
        reg.Reductions.MeanAndVariance(from.Data, mean.Data, variance.Data, squares.Data, rows, length);
        reg.Reductions.Standardize(from.Data, mean.Data, variance.Data, to.Data, length, epsilon, count);
        ctx.Pool.Return(mean); ctx.Pool.Return(variance); ctx.Pool.Return(squares);
        if (!moved) return;
        var back = new int[rank]; for (int i = 0; i < rank; i++) back[order[i]] = i;
        reg.Transpose.Transpose(to.Data, ctx.Outputs[0].Data, order.Select(i => x.Shape[i]).ToArray(), back);
        ctx.Pool.Return(from); ctx.Pool.Return(to);
    }
}

/// <summary>ONNX LayerNormalization: from the axis on everything is one row. Bias, the mean and one over the deviation are optional.</summary>
public class LayerNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "LayerNormalization";
    /// <inheritdoc/>
    public bool LeavesOutUnnamedOutputs => true;
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int axis = attrs.TryGetValue("axis", out var a) ? Convert.ToInt32(a) : -1; if (axis < 0) axis += inputs[0].Length;
        var row = inputs[0].Select((d, i) => i < axis ? d : 1).ToArray();
        return new[] { inputs[0], row, row };
    }
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var shape = x.Shape; int count = x.ElementCount;
        if (count == 0) return;
        float epsilon = ctx.GetFloat("epsilon", 1e-5f);
        int axis = AxisView.Of(shape, ctx.GetInt("axis", -1), OpType).Axis, rows = 1;
        for (int i = 0; i < axis; i++) rows *= shape[i];
        int length = count / rows;
        var scale = ctx.Inputs[1]; var bias = ctx.Inputs.Length > 2 && ctx.Inputs[2]?.ElementCount > 0 ? ctx.Inputs[2] : null;
        if (scale.ElementCount == length && (bias == null || bias.ElementCount == length))
            reg.LayerNorm.Forward(x.Data, ctx.Outputs[0].Data, scale.Data, bias?.Data ?? reg.GetOrCreateZeroBias(length), rows, length, epsilon);
        else
        {
            // scale and bias of another shape are spread over the normalized rows
            var ones = ctx.Pool.Rent(new[] { length }, "_ln_ones"); var row = ctx.Pool.Rent(shape, "_ln_rows"); var scaled = bias == null ? null : ctx.Pool.Rent(shape, "_ln_scaled");
            reg.ElementWise.Fill(ones.Data, length, 1f);
            reg.LayerNorm.Forward(x.Data, row.Data, ones.Data, reg.GetOrCreateZeroBias(length), rows, length, epsilon);
            OnnxOpContext With(Tensor a, Tensor b, Tensor to) => new() { Inputs = new[] { a, b }, Outputs = new[] { to }, Attributes = new(), Pool = ctx.Pool, InputNames = new[] { "a", "b" } };
            reg.Resolve("Mul").Execute(With(row, scale, scaled ?? ctx.Outputs[0]));
            if (bias != null) reg.Resolve("Add").Execute(With(scaled!, bias, ctx.Outputs[0]));
            ctx.Pool.Return(ones); ctx.Pool.Return(row); if (scaled != null) ctx.Pool.Return(scaled);
        }
        bool wantsMean = ctx.Wants(1), wantsDeviation = ctx.Wants(2);
        if (!wantsMean && !wantsDeviation) return;
        var mean = ctx.Pool.Rent(new[] { rows }, "_ln_mean"); var variance = ctx.Pool.Rent(new[] { rows }, "_ln_variance"); var squares = ctx.Pool.Rent(new[] { count }, "_ln_squares");
        reg.Reductions.MeanAndVariance(x.Data, mean.Data, variance.Data, squares.Data, rows, length);
        if (wantsMean) ctx.Outputs[1].Data.SubView(0, rows).CopyFrom(mean.Data.SubView(0, rows));
        if (wantsDeviation) reg.Reductions.InverseDeviation(variance.Data, ctx.Outputs[2].Data, epsilon, rows);
        ctx.Pool.Return(mean); ctx.Pool.Return(variance); ctx.Pool.Return(squares);
    }
}

/// <summary>ONNX GatherND: the last dimension of the indices is a tuple that names an element or a slice of the data, after batch_dims dimensions both have.</summary>
public class GatherNDOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    /// <inheritdoc/>
    public string OpType => "GatherND";

    private static int[] Shape(int[] data, int[] indices, int batch)
        => indices[..^1].Concat(data.Skip(batch + indices[^1])).ToArray();

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var shape = Shape(inputs[0], inputs[1], attrs.TryGetValue("batch_dims", out var b) ? Convert.ToInt32(b) : 0);
        return new[] { shape.Length == 0 ? new[] { 1 } : shape };
    }

    // params: [tuple length, slice size, elements of the data, tuples a batch entry, elements a batch entry, for each place of the tuple: dimension, stride]
    private Kernels.ContentParamBuffers<int>? _params;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _gather;

    private static void GatherImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> data, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int depth = p[0], slice = p[1], tuple = i / slice, at = tuple / p[3] * p[4] + (i - tuple * slice), inside = 1;
        for (int d = 0; d < depth; d++)
        {
            int index = (int)indices[tuple * depth + d], length = p[5 + 2 * d];
            if (index < 0) index += length;
            if (index < 0 || index >= length) inside = 0;
            at += index * p[6 + 2 * d];
        }
        output[i] = inside == 1 ? data[at] : 0f;
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var data = ctx.Inputs[0]; var indices = ctx.Inputs[1];
        int batch = ctx.GetInt("batch_dims", 0), depth = indices.Shape[^1];
        if (depth < 1 || batch + depth > data.Shape.Length) throw new InvalidOperationException($"GatherND: index tuples of {depth} after {batch} batch dimensions for data of rank {data.Shape.Length}");
        var shape = Shape(data.Shape, indices.Shape, batch);
        if (shape.Length > 0 || ctx.Outputs[0].ElementCount != 1) OutputShape.Set(ctx, 0, shape);
        int count = ctx.Outputs[0].ElementCount;
        if (count == 0) return;
        int batches = 1; for (int d = 0; d < batch; d++) batches *= data.Shape[d];
        var words = new int[5 + 2 * depth]; int stride = 1;
        for (int d = data.Shape.Length - 1; d >= batch; d--)
        {
            if (d < batch + depth) { words[5 + 2 * (d - batch)] = data.Shape[d]; words[6 + 2 * (d - batch)] = stride; }
            if (d == batch + depth) words[1] = stride * data.Shape[d];
            stride *= data.Shape[d];
        }
        words[0] = depth; if (words[1] == 0) words[1] = 1; words[2] = data.ElementCount; words[3] = indices.ElementCount / depth / batches; words[4] = stride;
        // Written once for each content: a launch still queued on Wasm's workers or in a WebGPU encoder keeps reading exactly its own (2026-11-04, MoveNet on Wasm read a freed buffer)
        var p = Graph.GraphExecutor.UseCaptureParamSlots ? Kernels.CaptureParamArena.Shared(reg.Accelerator).RentStableSlot(words) : (_params ??= new(reg.Accelerator)).Get(words);
        (_gather ??= reg.Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GatherImpl))
            (count, data.Data, indices.Data, ctx.Outputs[0].Data, p);
    }

    /// <summary>Frees the parameters (the registry disposes operators that implement this).</summary>
    public void Dispose() { _params?.Dispose(); _params = null; }
}
