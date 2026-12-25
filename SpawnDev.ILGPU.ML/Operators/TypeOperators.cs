using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.Operators;

using Function = DelegateSpecialization<Func<float, float, float, float>>;

/// <summary>What a value becomes in another ONNX element type. Values of every type are stored as floats; a conversion leaves only values the type has.</summary>
internal static class ElementTypes
{
    internal const int Float8E4M3FN = 17, Float8E4M3FNUZ = 18, Float8E5M2 = 19, Float8E5M2FNUZ = 20, UInt4 = 21, Int4 = 22, Float4E2M1 = 23, Float8E8M0 = 24, UInt2 = 25, Int2 = 26;

    /// <summary>The largest value of a float type of 8 or 4 bits.</summary>
    internal static float LargestOf(int type) => type switch { Float8E4M3FN => 448f, Float8E4M3FNUZ => 240f, Float8E5M2 or Float8E5M2FNUZ => 57344f, Float4E2M1 => 6f, _ => throw new NotSupportedException($"ONNX data type {type} is not a float type of 8 or 4 bits") };

    /// <summary>What a value above the largest of a float type of 8 or 4 bits becomes.</summary>
    internal static float Beyond(int type, bool saturate) => saturate || type == Float4E2M1 ? LargestOf(type) : type == Float8E5M2 ? float.PositiveInfinity : float.NaN;

    /// <summary>
    /// The function that converts to <paramref name="to"/> with its two numbers, null when a float holds the value as it is: for the float types of 16, 32 and 64 bits, where more digits than the type
    /// has are kept, and for strings. A whole number that does not fit keeps its lowest bits. ONNX leaves open what a float out of range gives: the same for 8 and 16 bits, 0 for 4 and 2 (as ONNX's
    /// own implementation). <paramref name="saturate"/>: what is too large for a small float type is its largest value, else infinity or, in types without one, not a number.
    /// </summary>
    internal static (Function Function, float P, float Q)? Conversion(int to, bool fromFloat, bool saturate = true, string roundMode = "up")
    {
        switch (to)
        {
            case OnnxDataType.BOOL: return (ElementWiseKernels.Functions.IsNotZero, 0f, 0f);
            case OnnxDataType.INT32 or OnnxDataType.INT64 or OnnxDataType.UINT32 or OnnxDataType.UINT64: return (ElementWiseKernels.Functions.ToInteger, 0f, 0f);
            case OnnxDataType.INT8: return (ElementWiseKernels.Functions.ToInteger, 8f, 1f);
            case OnnxDataType.UINT8: return (ElementWiseKernels.Functions.ToInteger, 8f, 0f);
            case OnnxDataType.INT16: return (ElementWiseKernels.Functions.ToInteger, 16f, 1f);
            case OnnxDataType.UINT16: return (ElementWiseKernels.Functions.ToInteger, 16f, 0f);
            case Int4: return (ElementWiseKernels.Functions.ToInteger, 4f, fromFloat ? 3f : 1f);
            case UInt4: return (ElementWiseKernels.Functions.ToInteger, 4f, fromFloat ? 2f : 0f);
            case Int2: return (ElementWiseKernels.Functions.ToInteger, 2f, fromFloat ? 3f : 1f);
            case UInt2: return (ElementWiseKernels.Functions.ToInteger, 2f, fromFloat ? 2f : 0f);
            case Float8E4M3FN or Float8E4M3FNUZ or Float8E5M2 or Float8E5M2FNUZ or Float4E2M1:
                return (ElementWiseKernels.Functions.ToSmallFloat, to, Beyond(to, saturate));
            case Float8E8M0:
                return (ElementWiseKernels.Functions.ToPowerOfTwo, roundMode switch { "down" => 0f, "up" => 1f, "nearest" => 2f, _ => throw new NotSupportedException($"round_mode '{roundMode}'") }, saturate ? 1f : float.NaN);
            default: return null;
        }
    }

    /// <summary>The smallest and the largest value of a whole-number type (as far as a float holds them; the widest range for one that is not known).</summary>
    internal static (float Low, float High) Limits(int type) => type switch
    {
        OnnxDataType.INT8 => (-128f, 127f), OnnxDataType.UINT8 => (0f, 255f), OnnxDataType.INT16 => (-32768f, 32767f), OnnxDataType.UINT16 => (0f, 65535f),
        OnnxDataType.INT32 => (-2147483648f, 2147483648f), OnnxDataType.UINT32 or OnnxDataType.UINT64 => (0f, float.MaxValue), OnnxDataType.BOOL => (0f, 1f),
        Int4 => (-8f, 7f), UInt4 => (0f, 15f), Int2 => (-2f, 1f), UInt2 => (0f, 3f), _ => (float.MinValue, float.MaxValue),
    };

    /// <summary>One value, on the host.</summary>
    internal static float Convert(float value, int to, bool fromFloat = true) => Conversion(to, fromFloat) is var (f, p, q) ? f.Value(value, p, q) : value;

    /// <summary>Is this the type of numbers with a fraction, or not known?</summary>
    internal static bool IsFloat(int type) => type == 0 || !Graph.GraphExecutor.IsIntegerType(type) && type != OnnxDataType.BOOL && type is not (UInt4 or Int4 or UInt2 or Int2);

    /// <summary>output 0 = input 0 in the type <paramref name="to"/>.</summary>
    internal static void Cast(OperatorRegistry reg, OnnxOpContext ctx, int to)
    {
        int count = ctx.Inputs[0].ElementCount;
        if (count == 0) return;
        var conversion = Conversion(to, IsFloat(ctx.TypeOf(0)), ctx.GetInt("saturate", 1) != 0, ctx.GetString("round_mode", "up"));
        var output = ctx.Outputs[0].Data.SubView(0, count);

        // Few values that are known (shapes, scalars) are written: the buffer of a folded node can be empty. Only when there are as many as the tensor has: the shape interpreter can know the right
        // values of a tensor whose size was predicted wrongly
        if (count <= 64 && ctx.TryGetInputValues(0) is { } known && known.Length == count)
        {
            var values = conversion is var (f, p, q) ? Array.ConvertAll(known, v => f.Value(v, p, q)) : (float[])known.Clone();
            // while a CUDA graph is recorded, through a slot that a replay reads as well
            if (Graph.GraphExecutor.UseCaptureParamSlots) Kernels.CaptureParamArena.CaptureConstWrite(reg.Accelerator, output, values);
            else output.CopyFromCPU(values);
        }
        else if (conversion is var (function, a, b)) reg.ElementWise.Unary(ctx.Inputs[0].Data, ctx.Outputs[0].Data, count, function, a, b);
        else output.CopyFrom(ctx.Inputs[0].Data.SubView(0, count));
    }
}

/// <summary>ONNX Cast. To a whole number it truncates.</summary>
public class CastOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Cast";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => ElementTypes.Cast(reg, ctx, ctx.GetInt("to", OnnxDataType.FLOAT));
}

/// <summary>ONNX CastLike: a Cast to the type of the second input. If the graph does not tell that type, the values stay as they are.</summary>
public class CastLikeOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "CastLike";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => ElementTypes.Cast(reg, ctx, ctx.TypeOf(1));
}

/// <summary>
/// ONNX BitCast: the same bits read as another type of the same size. For types of 8, 16 and 32 bits. Whole numbers are stored as floats, so a 32-bit one is exact only while it needs no more than 24
/// binary digits; types of 64 bits have no bits here to read.
/// </summary>
public class BitCastOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "BitCast";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        int from = ctx.TypeOf(0), to = ctx.GetInt("to", 0), count = ctx.Inputs[0].ElementCount;
        if (count == 0) return;
        static int Size(int type) => type switch { OnnxDataType.BOOL or OnnxDataType.INT8 or OnnxDataType.UINT8 => 8, OnnxDataType.INT16 or OnnxDataType.UINT16 => 16, OnnxDataType.FLOAT or OnnxDataType.INT32 or OnnxDataType.UINT32 => 32, _ => 0 };
        if (Size(from) == 0 || Size(from) != Size(to)) throw new NotSupportedException($"BitCast from ONNX data type {from} to {to}: whole numbers of 8 and 16 bits, and those of 32 bits and float32, can be read as each other");
        var x = ctx.Inputs[0].Data; var y = ctx.Outputs[0].Data;
        if (from == to) y.SubView(0, count).CopyFrom(x.SubView(0, count));
        else if (from == OnnxDataType.FLOAT) reg.ElementWise.Unary(x, y, count, ElementWiseKernels.Functions.BitsOf, to == OnnxDataType.UINT32 ? 1f : 0f);
        else if (to == OnnxDataType.FLOAT) reg.ElementWise.Unary(x, y, count, ElementWiseKernels.Functions.FromBits);
        else if (Size(to) < 32) reg.ElementWise.Unary(x, y, count, ElementWiseKernels.Functions.ToInteger, Size(to), IntegerTypes.IsUnsigned(to) ? 0f : 1f);
        else reg.ElementWise.Unary(x, y, count, ElementWiseKernels.Functions.OtherSign, to == OnnxDataType.UINT32 ? 1f : 0f);
    }
}

/// <summary>
/// ONNX Dropout. At inference the output is the input. In training mode (the third input) an element is dropped with the probability of the second one, and the others are scaled up. Which ones: from
/// <c>seed</c>, else as every random operator (<see cref="OperatorRegistry.RandomSeed"/>); ONNX does not say which numbers a seed gives.
/// </summary>
public class DropoutOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Dropout";
    /// <inheritdoc/>
    public bool LeavesOutUnnamedOutputs => true;
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0], inputs[0] };

    private static bool Has(OnnxOpContext ctx, int input) => ctx.Inputs.Length > input && ctx.Inputs[input]?.ElementCount > 0;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float, uint>? _keep;

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        bool training = Has(ctx, 2) && OperatorInputReader.Require(reg, ctx, 2, OpType, "training_mode")[0] != 0f;
        Run(ctx, training ? Has(ctx, 1) ? OperatorInputReader.Require(reg, ctx, 1, OpType, "ratio")[0] : ctx.GetFloat("ratio", 0.5f) : 0f);
    }

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        bool training = Has(ctx, 2) && (await OperatorInputReader.RequireAsync(reg, ctx, 2, OpType, "training_mode").ConfigureAwait(false))[0] != 0f;
        Run(ctx, training ? Has(ctx, 1) ? (await OperatorInputReader.RequireAsync(reg, ctx, 1, OpType, "ratio").ConfigureAwait(false))[0] : ctx.GetFloat("ratio", 0.5f) : 0f);
    }

    private void Run(OnnxOpContext ctx, float ratio)
    {
        var x = ctx.Inputs[0]; int count = x.ElementCount;
        if (count == 0) return;
        if (ratio <= 0f)
        {
            ctx.Outputs[0].Data.SubView(0, count).CopyFrom(x.Data.SubView(0, count));
            if (ctx.Wants(1)) reg.ElementWise.Fill(ctx.Outputs[1].Data, count, 1f);
            return;
        }
        var mask = ctx.Wants(1) ? ctx.Outputs[1] : ctx.Pool.Rent(x.Shape, "_dropout_mask");
        (_keep ??= reg.Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float, uint>(KeepImpl))(count, mask.Data, ratio, (uint)reg.SeedFor(ctx));
        reg.ElementWise.Binary(x.Data, mask.Data, ctx.Outputs[0].Data, count, ElementWiseKernels.Functions.ProductTimes, ratio < 1f ? 1f / (1f - ratio) : 0f);
        if (!ctx.Wants(1)) ctx.Pool.Return(mask);
    }

    /// <summary>1 where an element stays: a hash of its index and the seed (PCG's output permutation) as a number from 0 to 1 is at least the ratio.</summary>
    private static void KeepImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> mask, float ratio, uint seed)
    {
        uint state = ((uint)(int)i ^ (seed * 2654435769u)) * 747796405u + 2891336453u;
        uint word = ((state >> (int)((state >> 28) + 4u)) ^ state) * 277803737u;
        word = (word >> 22) ^ word;
        mask[i] = (int)(word >> 8) * (1f / 16777216f) >= ratio ? 1f : 0f;
    }
}
