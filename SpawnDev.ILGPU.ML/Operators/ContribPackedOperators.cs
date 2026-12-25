using System.Buffers.Binary;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>The formats of ONNX Runtime's packed weights: GGUF's blocks under ggml's numbers, and two that no GGUF file has.</summary>
internal static class PackedFormats
{
    private const int NvFp4 = 40, Q2 = 42;

    /// <summary>The GGUF type with this number that some kernel multiplies by or gathers from as it is; null for others.</summary>
    internal static GGMLType? Kernel(int format) => format is not (NvFp4 or Q2) && Enum.IsDefined((GGMLType)format) && FusedDequantMatMul.Accepts((GGMLType)format) && FusedDequantGather.Accepts((GGMLType)format) ? (GGMLType)format : null;

    /// <summary>Bytes of a row of <paramref name="wide"/> values.</summary>
    internal static int RowBytes(string op, int format, int wide)
    {
        long bytes = format is NvFp4 or Q2 ? wide % 64 == 0 ? wide / 64 * (format == Q2 ? 18 : 36) : 0 : Enum.IsDefined((GGMLType)format) && GGUFModel.Decodes((GGMLType)format) ? GGMLTypes.TypeSize((GGMLType)format, wide) : 0;
        if (bytes == 0 && format is >= 111 and <= 123) throw new NotSupportedException($"{op}: packed_type {format} (EXL3's trellis codes) is not implemented");
        return wide > 0 && bytes > 0 ? checked((int)bytes) : throw new NotSupportedException($"{op}: packed_type {format} with rows of {wide} values");
    }

    /// <summary>The values of whole blocks.</summary>
    internal static float[] Decode(int format, byte[] b, int count)
    {
        if (format is not (NvFp4 or Q2)) return GGUFModel.DecodeBlocks((GGMLType)format, b, count);
        var values = new float[count];
        for (int i = 0; i < count; i++)
        {
            int block = i / 64, at = i % 64;
            if (format == Q2) { int from = block * 18; values[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(b.AsSpan(from)) * ((b[from + 2 + at / 4] >> at % 4 * 2 & 3) - 1); continue; }
            // a scale of 8 bits (E4M3 without a sign) for 16 values of 4 (E2M1), of which the first 8 lie in the low halves
            int start = block * 36, group = at / 16, place = at % 16, scale = b[start + group], code = b[start + 4 + group * 8 + place % 8] >> (place / 8 * 4) & 15, e = scale >> 3, m = scale & 7;
            float s = scale is 0 or 0x7f ? 0f : e == 0 ? MathF.ScaleB(m, -9) : MathF.ScaleB(1f + m / 8f, e - 7), v = (code & 7) switch { 0 => 0f, 1 => .5f, 2 => 1f, 3 => 1.5f, 4 => 2f, 5 => 3f, 6 => 4f, _ => 6f };
            values[i] = (code & 8) != 0 ? -v * s : v * s;
        }
        return values;
    }
}

/// <summary>Weights in a format without a kernel, decoded on the host: those of a constant once.</summary>
internal sealed class DecodedWeights(OperatorRegistry reg) : IDisposable
{
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _kept = new(StringComparer.Ordinal);

    internal ArrayView1D<float, Stride1D.Dense>? Kept(OnnxOpContext ctx, int input) => input < ctx.InputNames.Length && _kept.TryGetValue(ctx.InputNames[input], out var buffer) ? buffer.View : null;

    internal ArrayView1D<float, Stride1D.Dense> Keep(OnnxOpContext ctx, int input, float[] values)
    {
        if (input < ctx.InputNames.Length && ctx.IsInitializer?.Invoke(ctx.InputNames[input]) == true) return (_kept[ctx.InputNames[input]] = reg.Accelerator.Allocate1D(values)).View;
        var view = ctx.Pool.Rent(new[] { values.Length }).Data.SubView(0, values.Length); view.CopyFromCPU(values); return view;
    }

    /// <summary>values [rows, wide] as [wide, rows], which a product takes.</summary>
    internal static float[] Turned(float[] values, int rows, int wide)
    {
        var turned = new float[values.Length];
        for (int r = 0; r < rows; r++) for (int c = 0; c < wide; c++) turned[c * rows + r] = values[r * wide + c];
        return turned;
    }

    public void Dispose() { foreach (var buffer in _kept.Values) buffer.Dispose(); _kept.Clear(); }
}

/// <summary>What the operators with packed weights share: the weights are read on the host only in a format without a kernel, or if they are computed.</summary>
public abstract class PackedOperator(OperatorRegistry reg, string op, int input) : IOnnxOperator, IDisposable
{
    private readonly DecodedWeights _weights = new(reg);

    /// <inheritdoc/>
    public string OpType => op;
    /// <inheritdoc/>
    public abstract int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs);

    /// <summary>The values of the weights in the order this operator wants them.</summary>
    private protected abstract float[] Decode(OnnxOpContext ctx, byte[] weights);
    private protected abstract void Run(OnnxOpContext ctx, ArrayView1D<float, Stride1D.Dense>? weights);

    private (int, string)[] Wanted => new[] { (input, "packed weights") };
    private bool Ready(OnnxOpContext ctx) => reg.PackedWeights?.Rows(ctx.InputNames[input]) != null || _weights.Kept(ctx, input) != null;

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Start(ctx, Ready(ctx) ? null : OperatorInputReader.ReadGiven(reg, ctx, op, Wanted)[0]);
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Start(ctx, Ready(ctx) ? null : (await OperatorInputReader.ReadGivenAsync(reg, ctx, op, Wanted).ConfigureAwait(false))[0]);

    private void Start(OnnxOpContext ctx, float[]? bytes) => Run(ctx, bytes == null ? _weights.Kept(ctx, input) : _weights.Keep(ctx, input, Decode(ctx, Array.ConvertAll(bytes, b => (byte)b))));

    /// <inheritdoc/>
    public void Dispose() => _weights.Dispose();

    private protected static byte[] Whole(string op, byte[] weights, long bytes) => weights.Length == bytes ? weights : throw new InvalidOperationException($"{op}: {weights.Length} bytes of packed weights, {bytes} are needed");
}

/// <summary>ONNX Runtime's GatherPacked: rows of a word table in one of GGUF's formats; a number that is no row takes the first.</summary>
public class GatherPackedOperator(OperatorRegistry reg) : PackedOperator(reg, "GatherPacked", 0)
{
    /// <inheritdoc/>
    public override int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[1].Append(Convert.ToInt32(attrs["K"])).ToArray() };

    private protected override float[] Decode(OnnxOpContext ctx, byte[] weights)
    {
        int wide = ctx.GetInt("K"), rows = ctx.Inputs[0].Shape[0], format = ctx.GetInt("packed_type");
        return PackedFormats.Decode(format, Whole(OpType, weights, (long)rows * PackedFormats.RowBytes(OpType, format, wide)), rows * wide);
    }

    private protected override void Run(OnnxOpContext ctx, ArrayView1D<float, Stride1D.Dense>? weights)
    {
        int wide = ctx.GetInt("K"), rows = ctx.Inputs[0].Shape[0], count = ctx.Inputs[1].ElementCount; OutputShape.Set(ctx, 0, ctx.Inputs[1].Shape.Append(wide).ToArray()); if (count == 0) return;
        var choice = ctx.Pool.Rent(new[] { count }); reg.Contrib.RowOrFirst(ctx.Inputs[1].Data, choice.Data, count, rows);
        if (weights is { } values) reg.Gather.GatherGenericFloat(values, choice.Data, ctx.Outputs[0].Data, count, wide, 1, rows);
        else { var packed = reg.PackedWeights!.Rows(ctx.InputNames[0])!; reg.FusedDequantGather.GatherAxis0(packed.Bytes, choice.Data, ctx.Outputs[0].Data, count, wide, rows, packed.Format); }
    }
}

/// <summary>ONNX Runtime's MatMulPacked: a linear layer whose weights are in one of GGUF's formats, with a Hadamard transform before and an activation behind it if the model wants them.</summary>
public class MatMulPackedOperator(OperatorRegistry reg) : PackedOperator(reg, "MatMulPacked", 1)
{
    /// <inheritdoc/>
    public override int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0][..^1].Append(Convert.ToInt32(attrs["N"])).ToArray() };

    private protected override float[] Decode(OnnxOpContext ctx, byte[] weights)
    {
        int wide = ctx.GetInt("K"), rows = ctx.GetInt("N"), format = ctx.GetInt("packed_type");
        return DecodedWeights.Turned(PackedFormats.Decode(format, Whole(OpType, weights, (long)rows * PackedFormats.RowBytes(OpType, format, wide)), rows * wide), rows, wide);
    }

    private protected override void Run(OnnxOpContext ctx, ArrayView1D<float, Stride1D.Dense>? weights)
    {
        Tensor a = ctx.Inputs[0]; int wide = ctx.GetInt("K"), columns = ctx.GetInt("N"), rows = a.ElementCount / Math.Max(1, wide), count = checked(rows * columns), block = ctx.GetInt("input_hadamard_block_size"); string act = ctx.GetString("activation_type", "none");
        if (a.Shape[^1] != wide || AttentionParts.Given(ctx, 3) || AttentionParts.Given(ctx, 4)) throw new InvalidOperationException($"MatMulPacked: A [{string.Join(",", a.Shape)}] for weights of {wide} values a row, or parts of EXL3's format");
        OutputShape.Set(ctx, 0, a.Shape[..^1].Append(columns).ToArray()); if (count == 0) return; var y = ctx.Outputs[0].Data;
        if (block > 0) { var turned = ctx.Pool.Rent(a.Shape); FastWalshHadamardOperator.Transform(reg, ctx, a, block, AttentionParts.Given(ctx, 5) ? ctx.Inputs[5] : null, null, turned); a = turned; }
        if (weights is { } values) reg.MatMul.MatMul(a.Data, values, y, rows, wide, columns);
        else { var packed = reg.PackedWeights!.Rows(ctx.InputNames[1])!; reg.FusedDequant.Forward(a.Data, packed.Bytes, y, rows, wide, columns, packed.Format); }
        if (AttentionParts.Given(ctx, 2)) { var scaled = ctx.Pool.Rent(ctx.Outputs[0].Shape); AttentionParts.Copy(ctx.Outputs[0], scaled); reg.ElementWise.BroadcastBinaryOpND(scaled.Data, ctx.Inputs[2].Data, y, new[] { count }, new[] { 1 }, new[] { count }, BroadcastOp.Mul); }
        switch (act)
        {
            case "none" or "": break;
            case "relu2" or "relu_squared": reg.Contrib.SquaredRelu(y, count); break;
            case "silu" or "swish": reg.Activations.SiLUInPlace(y, count); break;
            case "softcap": float cap = ctx.GetFloat("softcap"); if (cap <= 0f) throw new InvalidOperationException("MatMulPacked: softcap needs its limit"); reg.MaskedAttention.Cap(y, count, cap); break;
            default: throw new NotSupportedException($"MatMulPacked: activation_type '{act}'");
        }
    }
}

/// <summary>ONNX Runtime's MatMulFpQ4: a product with a matrix of 4 bit values in one blob of blocks, each a column's next 32 (or 64) values.</summary>
public class MatMulFpQ4Operator(OperatorRegistry reg) : PackedOperator(reg, "MatMulFpQ4", 1)
{
    // the kind says how long a block is and whether it has a zero point
    private static (int Block, int Bytes, bool Zero) Of(Dictionary<string, object> attrs) => (attrs.TryGetValue("blk_quant_type", out var kind) ? Convert.ToInt32(kind) : 1) switch { 0 => (32, 20, false), 2 => (64, 36, false), _ => (32, 21, true) };

    private static int Columns(int bytes, int inner, Dictionary<string, object> attrs)
    {
        var (block, size, _) = Of(attrs); int column = (inner + block - 1) / block * size;
        return column > 0 && bytes % column == 0 ? bytes / column : throw new InvalidOperationException($"MatMulFpQ4: {bytes} bytes for columns of {inner} values");
    }

    /// <inheritdoc/>
    public override int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0][..^1].Append(Columns(TensorHelpers.ElementCount(inputs[1]), inputs[0][^1], attrs)).ToArray() };

    private protected override float[] Decode(OnnxOpContext ctx, byte[] b)
    {
        var (block, size, zero) = Of(ctx.Attributes); int inner = ctx.Inputs[0].Shape[^1], columns = Columns(b.Length, inner, ctx.Attributes), blocks = (inner + block - 1) / block; var values = new float[inner * columns];
        for (int c = 0; c < columns; c++)
            for (int r = 0; r < inner; r++)
            {
                int from = (c * blocks + r / block) * size, at = r % block, data = from + (zero ? 5 : 4), code = b[data + at / 32 * 16 + at % 16] >> (at % 32 / 16 * 4) & 15;
                values[r * columns + c] = (code - (zero ? b[from + 4] : 8)) * BinaryPrimitives.ReadSingleLittleEndian(b.AsSpan(from));
            }
        return values;
    }

    private protected override void Run(OnnxOpContext ctx, ArrayView1D<float, Stride1D.Dense>? weights)
    {
        Tensor a = ctx.Inputs[0]; int inner = a.Shape[^1], columns = Columns(ctx.Inputs[1].ElementCount, inner, ctx.Attributes), rows = a.ElementCount / Math.Max(1, inner);
        OutputShape.Set(ctx, 0, a.Shape[..^1].Append(columns).ToArray()); if (rows * columns > 0) reg.MatMul.MatMul(a.Data, weights!.Value, ctx.Outputs[0].Data, rows, inner, columns);
    }
}
