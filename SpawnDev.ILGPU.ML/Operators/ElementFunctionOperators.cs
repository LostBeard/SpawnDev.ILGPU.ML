using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>An operator that computes every element from the same element of its input with a function of up to two numbers (see <see cref="ElementWiseKernels.Functions"/>).</summary>
public abstract class ElementFunctionOperator(OperatorRegistry reg, string opType) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => opType;
    /// <summary>The kernels.</summary>
    protected readonly OperatorRegistry Registry = reg;
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public abstract void Execute(OnnxOpContext ctx);
}

/// <summary>ONNX Elu: x, or alpha * (exp(x) - 1) below zero.</summary>
public class EluOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "Elu")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.Elu(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ctx.GetFloat("alpha", 1f));
}

/// <summary>ONNX Celu: x, or alpha * (exp(x / alpha) - 1) below zero.</summary>
public class CeluOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "Celu")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.Celu(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ctx.GetFloat("alpha", 1f));
}

/// <summary>ONNX Selu: gamma * x, or gamma * alpha * (exp(x) - 1) below zero.</summary>
public class SeluOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "Selu")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx) => Registry.ElementWise.Selu(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount,
        ctx.GetFloat("alpha", ElementWiseKernels.SeluAlpha), ctx.GetFloat("gamma", ElementWiseKernels.SeluGamma));
}

/// <summary>ONNX Swish: x * sigmoid(alpha * x).</summary>
public class SwishOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "Swish")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.Unary(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ElementWiseKernels.Functions.Swish, ctx.GetFloat("alpha", 1f));
}

/// <summary>ONNX Log1p: log(1 + x), exact for small x.</summary>
public class Log1pOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "Log1p")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.Unary(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ElementWiseKernels.Functions.Log1p);
}

/// <summary>ONNX Expm1: exp(x) - 1, exact for small x.</summary>
public class Expm1Operator(OperatorRegistry reg) : ElementFunctionOperator(reg, "Expm1")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.Unary(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ElementWiseKernels.Functions.Expm1);
}

/// <summary>ONNX IsInf: which infinities count is said by detect_negative and detect_positive.</summary>
public class IsInfOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "IsInf")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.IsInf(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ctx.GetInt("detect_negative", 1) != 0, ctx.GetInt("detect_positive", 1) != 0);
}

/// <summary>ONNX-ML Binarizer: 1 above the threshold, else 0.</summary>
public class BinarizerOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "Binarizer")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.Unary(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ElementWiseKernels.Functions.Above, ctx.GetFloat("threshold", 0f));
}

/// <summary>ONNX BitwiseNot. Turning every bit of a whole number around is a subtraction: from the largest value of an unsigned type, from -1 in a signed one.</summary>
public class BitwiseNotOperator(OperatorRegistry reg) : ElementFunctionOperator(reg, "BitwiseNot")
{
    /// <inheritdoc/>
    public override void Execute(OnnxOpContext ctx)
        => Registry.ElementWise.Unary(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ElementWiseKernels.Functions.SubtractFrom,
            IntegerTypes.IsUnsigned(ctx.TypeOf(0)) ? ElementWiseKernels.PowerOfTwo(IntegerTypes.Bits(ctx.TypeOf(0))) - 1f : -1f);
}

/// <summary>ONNX BitShift, keeping what the integer type has room for.</summary>
public class BitShiftOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "BitShift";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { Tensors.TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        if (ctx.GetString("direction", "LEFT") != "LEFT")
        {
            BroadcastHelper.BroadcastBinaryOp(ctx, reg, ElementWiseKernels.BroadcastBitShiftRightOp, BroadcastOp.BitShiftRight);
            return;
        }
        BroadcastHelper.BroadcastBinaryOp(ctx, reg, ElementWiseKernels.BroadcastBitShiftLeftOp, BroadcastOp.BitShiftLeft);
        int type = ctx.TypeOf(0) != 0 ? ctx.TypeOf(0) : OnnxDataType.INT32;
        reg.ElementWise.UnaryInPlace(ctx.Outputs[0].Data, ctx.Outputs[0].ElementCount, ElementWiseKernels.Functions.WrapInteger, IntegerTypes.Bits(type), IntegerTypes.IsUnsigned(type) ? 0f : 1f);
    }
}

/// <summary>
/// ONNX Mod. fmod = 1: truncated remainder with the sign of the dividend (C fmod). fmod = 0 (the default): floored remainder with the sign of the DIVISOR (Python %), of whole numbers computed
/// in integers. Both used to be truncated, so -4096 came out where ONNX says 61440: RaCo-ALIKED's pad amount, (-H*W) mod 65536, was wrong and every keypoint with it (2026-10-01).
/// </summary>
public class ModOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Mod";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { Tensors.TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        if (ctx.GetInt("fmod", 0) != 0) BroadcastHelper.BroadcastBinaryOp(ctx, reg, ElementWiseKernels.BroadcastModOp, BroadcastOp.Mod);
        else if (ctx.TypeOf(0) != 0 && !Graph.GraphExecutor.IsIntegerType(ctx.TypeOf(0))) BroadcastHelper.BroadcastBinaryOp(ctx, reg, ElementWiseKernels.BroadcastFloatFloorModOp, BroadcastOp.FloatFloorMod);
        else BroadcastHelper.BroadcastBinaryOp(ctx, reg, ElementWiseKernels.BroadcastFloorModOp, BroadcastOp.FloorMod);
    }
}

/// <summary>SwiGLU: gate * sigmoid(alpha * gate) * up in one kernel. With alpha 1 it is what GraphOptimizer makes of a SiLU MLP's Sigmoid, Mul and Mul (three launches became one).</summary>
public class SwiGLUOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "SwiGLU";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        float alpha = ctx.GetFloat("alpha", 1f);
        var up = BroadcastHelper.DeAliasSecondOperand(ctx, ctx.Inputs[0], ctx.Inputs[1], out var copy);
        int count = ctx.Outputs[0].ElementCount;
        if (alpha == 1f && count == ctx.Outputs[0].Shape[^1] && reg.FusedDequant.TryGateRounded(ctx.Inputs[0].Data, up.Data, ctx.Outputs[0].Data, count, Kernels.GateKind.Silu, reg.FusedDequant.RoundsToo(ctx.OutputNames.Length > 0 ? ctx.OutputNames[0] : null, ctx.Outputs[0].Data, count))) { }
        else if (alpha == 1f) reg.Activations.SwiGLU(ctx.Inputs[0].Data, up.Data, ctx.Outputs[0].Data, ctx.Outputs[0].ElementCount);
        else reg.ElementWise.Binary(ctx.Inputs[0].Data, up.Data, ctx.Outputs[0].Data, ctx.Outputs[0].ElementCount, ElementWiseKernels.Functions.GatedSwish, alpha);
        if (copy != null) ctx.Pool.Return(copy);
    }
}

/// <summary>What the integer types of ONNX hold.</summary>
internal static class IntegerTypes
{
    /// <summary>The width of an integer type; 32 for a type that is none.</summary>
    internal static int Bits(int type) => type switch
    {
        OnnxDataType.UINT8 or OnnxDataType.INT8 => 8,
        OnnxDataType.UINT16 or OnnxDataType.INT16 => 16,
        OnnxDataType.UINT64 or OnnxDataType.INT64 => 64,
        21 or 22 => 4,      // UINT4, INT4
        25 or 26 => 2,      // UINT2, INT2
        _ => 32,
    };

    internal static bool IsUnsigned(int type) => type is OnnxDataType.UINT8 or OnnxDataType.UINT16 or OnnxDataType.UINT32 or OnnxDataType.UINT64 or 21 or 25;
}
