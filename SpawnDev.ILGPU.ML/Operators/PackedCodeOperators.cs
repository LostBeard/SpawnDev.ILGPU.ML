using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>What ONNX Pack and Unpack say about the codes: bits of a code, or a radix and how many digits of it make a group.</summary>
internal static class PackedCodes
{
    internal static (int Radix, int Digits, int Bits) Of(Dictionary<string, object> attrs, string op)
    {
        int? Number(string name) => attrs.TryGetValue(name, out var value) ? Convert.ToInt32(value) : null;
        int? bits = Number("bits"), radix = Number("radix"), digits = Number("group_size");
        if (bits is { } b && radix == null && digits == null && b is >= 1 and <= 8) return (1 << b, 1, b);
        if (bits == null && radix is >= 2 and <= 256 && digits is >= 1)
        {
            var most = System.Numerics.BigInteger.Pow(radix.Value, digits.Value);
            if (most <= long.MaxValue) return (radix.Value, digits.Value, (int)(most - 1).GetBitLength());
        }
        throw new InvalidOperationException($"{op}: bits {bits}, radix {radix}, group_size {digits}");
    }

    internal static int Axis(Dictionary<string, object> attrs, int rank, string op)
    {
        int axis = attrs.TryGetValue("axis", out var value) ? Convert.ToInt32(value) : -1;
        if (axis < 0) axis += rank;
        return axis >= 0 && axis < rank ? axis : throw new InvalidOperationException($"{op}: axis {axis} of {rank} dimensions");
    }

    internal static int Words(int count, int digits, int bits, int wordBits) => checked((int)((((long)count + digits - 1) / digits * bits + wordBits - 1) / wordBits));

    internal static int Inner(int[] shape, int axis)
    {
        int inner = 1;
        for (int d = axis + 1; d < shape.Length; d++) inner *= shape[d];
        return inner;
    }

    /// <summary>Every value of a graph is kept as a 32 bit float, which holds whole numbers up to 2^24: words of 32 bits would lose their low bits without a sign.</summary>
    internal static void Refuse32(string op) => throw new NotSupportedException($"{op}: UINT32 words do not fit the 24 bits of the floats that hold a graph's values; UINT8 words do");
}

/// <summary>ONNX Pack (opset 29): codes of 1 to 8 bits, or groups of digits, packed into bytes along an axis.</summary>
public class PackOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Pack";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var (_, digits, bits) = PackedCodes.Of(attrs, OpType);
        var shape = (int[])inputs[0].Clone(); int axis = PackedCodes.Axis(attrs, shape.Length, OpType);
        shape[axis] = PackedCodes.Words(shape[axis], digits, bits, attrs.TryGetValue("output_type", out var type) && Convert.ToInt32(type) == OnnxDataType.UINT32 ? 32 : 8);
        return new[] { shape };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        if (ctx.GetInt("output_type", OnnxDataType.UINT8) != OnnxDataType.UINT8) PackedCodes.Refuse32(OpType);
        var x = ctx.Inputs[0]; var (radix, digits, bits) = PackedCodes.Of(ctx.Attributes, OpType); int axis = PackedCodes.Axis(ctx.Attributes, x.Shape.Length, OpType), count = x.Shape[axis];
        var shape = InferOutputShapes(new[] { x.Shape }, ctx.Attributes)[0];
        OutputShape.Set(ctx, 0, shape);
        reg.PackedCode.Pack(x.Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new PackedCodeKernels.Codes { Count = count, Words = shape[axis], Inner = PackedCodes.Inner(shape, axis), Radix = radix, Digits = digits, Bits = bits, WordBits = 8 });
    }
}

/// <summary>ONNX Unpack (opset 29): the codes that <see cref="PackOperator"/> packed.</summary>
public class UnpackOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Unpack";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // the count is an input's value: known here when it is a constant, else a full last word is the guess until the node runs
        var shape = (int[])inputs[0].Clone(); int axis = PackedCodes.Axis(attrs, shape.Length, OpType); var (_, digits, bits) = PackedCodes.Of(attrs, OpType);
        shape[axis] = attrs.TryGetValue("_resolved_count", out var count) ? Convert.ToInt32(count) : shape[axis] * 8 / bits * digits;
        return new[] { shape };
    }

    private static readonly (int, string)[] Wanted = { (1, "count") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted));

    private void Run(OnnxOpContext ctx, float[]?[] values)
    {
        if (ctx.TypeOf(0) == OnnxDataType.UINT32) PackedCodes.Refuse32(OpType);
        var x = ctx.Inputs[0]; var (radix, digits, bits) = PackedCodes.Of(ctx.Attributes, OpType); int axis = PackedCodes.Axis(ctx.Attributes, x.Shape.Length, OpType);
        int count = (int)(values[0] ?? throw new InvalidOperationException("Unpack needs a count"))[0];
        if (count < 0 || x.Shape[axis] != PackedCodes.Words(count, digits, bits, 8)) throw new InvalidOperationException($"Unpack: {count} codes of {bits} bits are not {x.Shape[axis]} bytes");
        var shape = (int[])x.Shape.Clone(); shape[axis] = count;
        OutputShape.Set(ctx, 0, shape);
        reg.PackedCode.Unpack(x.Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new PackedCodeKernels.Codes { Count = count, Words = x.Shape[axis], Inner = PackedCodes.Inner(shape, axis), Radix = radix, Digits = digits, Bits = bits, WordBits = 8 });
    }
}

/// <summary>ONNX DequantizePacked (opset 29): the bytes of a tensor in one of GGUF's block formats, as numbers. The blocks are decoded on the host; those of a weight once.</summary>
public class DequantizePackedOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _weights = new(StringComparer.Ordinal);

    /// <inheritdoc/>
    public string OpType => "DequantizePacked";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { attrs.TryGetValue("shape", out var shape) ? Array.ConvertAll((long[])shape, d => checked((int)d)) : throw new InvalidOperationException("DequantizePacked has no shape") };

    private static readonly (int, string)[] Wanted = { (0, "x") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) { if (!Known(ctx)) Decode(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted)[0]); }

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) { if (!Known(ctx)) Decode(ctx, (await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted))[0]); }

    private bool Known(OnnxOpContext ctx)
    {
        OutputShape.Set(ctx, 0, InferOutputShapes(Array.Empty<int[]>(), ctx.Attributes)[0]);
        if (ctx.OutputNames.Length == 0 || !_weights.TryGetValue(ctx.OutputNames[0], out var values)) return false;
        ctx.Outputs[0].Data.SubView(0, values.Length).CopyFrom(values.View);
        return true;
    }

    private void Decode(OnnxOpContext ctx, float[]? x)
    {
        string format = ctx.GetString("format"); int count = ctx.Outputs[0].ElementCount;
        GGMLType type = 0;
        bool known = format.StartsWith("gguf:", StringComparison.Ordinal) && Enum.TryParse(format[5..].ToUpperInvariant(), out type) && GGUFModel.Decodes(type);
        if (!known) throw new NotSupportedException($"DequantizePacked: format '{format}'");
        long bytes = GGMLTypes.TypeSize(type, count);
        if ((x?.Length ?? 0) != bytes) throw new InvalidOperationException($"DequantizePacked: {count} values of '{format}' take {bytes} bytes, given are {x?.Length ?? 0}");
        if (count == 0) return;
        var values = GGUFModel.DecodeBlocks(type, Array.ConvertAll(x!, b => (byte)b), count);
        if (ctx.OutputNames.Length > 0 && ctx.InputNames.Length > 0 && ctx.IsInitializer?.Invoke(ctx.InputNames[0]) == true)
        {
            var kept = _weights[ctx.OutputNames[0]] = reg.Accelerator.Allocate1D(values);
            ctx.Outputs[0].Data.SubView(0, count).CopyFrom(kept.View);
        }
        else ctx.Outputs[0].Data.SubView(0, count).CopyFromCPU(values);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var buffer in _weights.Values) buffer.Dispose();
        _weights.Clear();
    }
}
