using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>The kernels of QuantizeLinear and DequantizeLinear: one scale (and zero point) for the tensor, one per index of an axis, or one per block of values along it (ONNX opset 21).</summary>
public sealed class QuantizeLinearKernels(Accelerator accelerator)
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Layout, float, float>? _quantize, _quantizeToFloat;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Layout>? _dequantize;

    /// <summary>Which scale a value takes. Inner: values from one index of the axis to the next. AxisLength: 1 = one scale. Block: values along the axis that share a scale, 0 = none do. Zeros: the zero points there are.
    /// Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public readonly struct Layout(int inner, int axisLength, int block, int blocks, int zeros)
    {
        public readonly int Inner = inner, AxisLength = axisLength, Block = block, Blocks = blocks, Zeros = zeros;
    }

    /// <summary>output = min(max(round(x / scale) + zero, min), max), halves to the even number.</summary>
    public void Quantize(OnnxOpContext ctx, float min, float max)
    {
        var x = ctx.Inputs[0]; var (layout, scale, zero, rented) = Of(ctx, x);
        _quantize ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Layout, float, float>(QuantizeImpl);
        _quantize(x.ElementCount, x.Data, scale, zero, ctx.Outputs[0].Data, layout, min, max);
        if (rented != null) ctx.Pool.Return(rented);
    }

    /// <summary>output = x / scale + zero in the float type of 8 or 4 bits <paramref name="type"/>; <paramref name="beyond"/> is what a value above its largest becomes.</summary>
    internal void QuantizeToFloat(OnnxOpContext ctx, int type, float beyond)
    {
        var x = ctx.Inputs[0]; var (layout, scale, zero, rented) = Of(ctx, x);
        _quantizeToFloat ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Layout, float, float>(QuantizeToFloatImpl);
        _quantizeToFloat(x.ElementCount, x.Data, scale, zero, ctx.Outputs[0].Data, layout, type, beyond);
        if (rented != null) ctx.Pool.Return(rented);
    }

    /// <summary>output = (x - zero) * scale.</summary>
    public void Dequantize(OnnxOpContext ctx, Tensor x)
    {
        var (layout, scale, zero, rented) = Of(ctx, x);
        _dequantize ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Layout>(DequantizeImpl);
        _dequantize(x.ElementCount, x.Data, scale, zero, ctx.Outputs[0].Data, layout);
        if (rented != null) ctx.Pool.Return(rented);
    }

    /// <summary>The layout, the scales and the zero points; without any a rented value stands in for them (a kernel binds a buffer for every view), which the caller returns.</summary>
    private static (Layout, ArrayView1D<float, Stride1D.Dense> Scale, ArrayView1D<float, Stride1D.Dense> Zero, Tensor? Rented) Of(OnnxOpContext ctx, Tensor x)
    {
        var scale = ctx.Inputs[1]; var zero = ctx.Inputs.Length > 2 && ctx.Inputs[2] != null && ctx.Inputs[2].ElementCount > 0 ? ctx.Inputs[2] : null;
        int scales = scale.ElementCount, rank = x.Shape.Length, zeros = zero?.ElementCount ?? 0;
        if (zeros > 1 && zeros != scales) throw new InvalidOperationException($"{scales} scales, but {zeros} zero points");
        if (scales == 1) return With(new Layout(1, 1, 0, 1, zeros));
        int axis = ctx.GetInt("axis", 1), block = ctx.GetInt("block_size", 0); if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) axis = rank == 1 ? 0 : throw new InvalidOperationException($"axis {ctx.GetInt("axis", 1)} of a tensor with {rank} dimensions");
        int inner = 1; for (int d = axis + 1; d < rank; d++) inner *= x.Shape[d];
        int length = x.Shape[axis], blocks = block > 0 ? (length + block - 1) / block : 1;
        if (scales != (block > 0 ? x.ElementCount / length * blocks : length)) throw new InvalidOperationException($"{scales} scales for axis {axis} of [{string.Join(", ", x.Shape)}]{(block > 0 ? $" in blocks of {block}" : "")}");
        return With(new Layout(inner, length, block, blocks, zeros));

        (Layout, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Tensor?) With(Layout layout)
        {
            var rented = zero == null ? ctx.Pool.Rent(new[] { 1 }, "_quantize_no_zero") : null;
            return (layout, scale.Data, (zero ?? rented!).Data, rented);
        }
    }

    private static int ScaleOf(int i, Layout l)
    {
        if (l.AxisLength == 1 && l.Block == 0) return 0;
        int along = i / l.Inner, at = along % l.AxisLength;
        return l.Block == 0 ? at : (along / l.AxisLength * l.Blocks + at / l.Block) * l.Inner + i % l.Inner;
    }

    private static void QuantizeImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> scale, ArrayView1D<float, Stride1D.Dense> zero, ArrayView1D<float, Stride1D.Dense> output, Layout l, float min, float max)
    {
        int s = ScaleOf(i, l);
        float v = x[i] / scale[s], down = MathF.Floor(v), part = v - down, r = down;
        // to the nearest, a half to the even one
        if (part > 0.5f || part == 0.5f && MathF.Floor(down * 0.5f) * 2f != down) r = down + 1f;
        if (l.Zeros > 0) r += zero[l.Zeros > 1 ? s : 0];
        output[i] = MathF.Min(MathF.Max(r, min), max);
    }

    private static void QuantizeToFloatImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> scale, ArrayView1D<float, Stride1D.Dense> zero, ArrayView1D<float, Stride1D.Dense> output, Layout l, float type, float beyond)
    {
        int s = ScaleOf(i, l);
        float v = x[i] / scale[s];
        if (l.Zeros > 0) v += zero[l.Zeros > 1 ? s : 0];
        output[i] = ElementWiseKernels.ToSmallFloatOf(v, type, beyond);
    }

    private static void DequantizeImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> scale, ArrayView1D<float, Stride1D.Dense> zero, ArrayView1D<float, Stride1D.Dense> output, Layout l)
    {
        int s = ScaleOf(i, l); float v = x[i];
        if (l.Zeros > 0) v -= zero[l.Zeros > 1 ? s : 0];
        output[i] = v * scale[s];
    }
}

/// <summary>ONNX DequantizeLinear: (x - zero point) * scale.</summary>
public class DequantizeLinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "DequantizeLinear";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; Tensor? wide = null;
        // a weight kept as int8 or uint8 has no float32 buffer: widened here, for this node only
        if (x.DType is TensorDataType.Int8 or TensorDataType.UInt8)
        {
            wide = ctx.Pool.Rent(x.Shape, "_dequantize_wide");
            if (x.DType == TensorDataType.Int8) reg.IntConvert.Int8ToFloat(x.AsView<sbyte>(), wide.Data, x.ElementCount); else reg.IntConvert.UInt8ToFloat(x.AsView<byte>(), wide.Data, x.ElementCount);
            x = wide;
        }
        if (x.ElementCount > 0) reg.QuantizeLinear.Dequantize(ctx, x);
        if (wide != null) ctx.Pool.Return(wide);
    }
}

/// <summary>ONNX QuantizeLinear: round(x / scale) + zero point, in the range of the output type (<see cref="QuantizedLowering"/> notes it on the node; without it uint8, ONNX's default).</summary>
public class QuantizeLinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "QuantizeLinear";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        if (ctx.Inputs[0].ElementCount == 0) return;
        if (ctx.GetInt(QuantizedLowering.TypeAttribute, 0) is > 0 and var type) reg.QuantizeLinear.QuantizeToFloat(ctx, type, ElementTypes.Beyond(type, ctx.GetInt("saturate", 1) != 0));
        else reg.QuantizeLinear.Quantize(ctx, ctx.GetInt(QuantizedLowering.MinAttribute, 0), ctx.GetInt(QuantizedLowering.MaxAttribute, 255));
    }
}

/// <summary>An operator that <see cref="QuantizedLowering"/> replaces before a graph is compiled: known by name, never run.</summary>
public class LoweredOperator(string opType) : IOnnxOperator
{
    public string OpType => opType;
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => throw new InvalidOperationException($"{opType} is replaced by other operators before shapes are inferred");
    public void Execute(OnnxOpContext ctx) => throw new InvalidOperationException($"{opType} is replaced by other operators before a graph runs");
}
