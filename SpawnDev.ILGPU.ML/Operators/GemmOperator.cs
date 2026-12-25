using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX Gemm: alpha * A' * B' + beta * C. A' is A (transA: with its last two dimensions swapped) and may have any number of leading dimensions, or be a vector; B' is the matrix B or (transB) its
/// transpose; C is broadcast to the output.
/// </summary>
public class GemmOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Gemm";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        bool On(string name) => attrs.TryGetValue(name, out var v) && Convert.ToInt32(v) != 0;
        return new[] { Shape(inputs[0], inputs[1], On("transA"), On("transB")) };
    }

    private static int[] Shape(int[] a, int[] b, bool transA, bool transB)
    {
        var shape = (int[])a.Clone();
        if (transA && a.Length > 1) shape[^2] = a[^1];
        shape[^1] = transB ? b[0] : b[^1];
        return shape;
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        float alpha = ctx.GetFloat("alpha", 1f), beta = ctx.GetFloat("beta", 1f); var a = ctx.Inputs[0]; var b = ctx.Inputs[1]; int rank = a.Shape.Length;
        bool transA = ctx.GetInt("transA", 0) != 0 && rank > 1, transB = ctx.GetInt("transB", 0) != 0;
        var shape = Shape(a.Shape, b.Shape, transA, transB);
        OutputShape.Set(ctx, 0, shape);
        int count = TensorHelpers.ElementCount(shape), N = shape[^1], K = transA ? a.Shape[^2] : a.Shape[^1]; var y = ctx.Outputs[0].Data;
        if (count == 0) return;
        int M = count / N;
        if (K != (transB ? b.Shape[^1] : b.Shape[0])) throw new InvalidOperationException($"Gemm: A [{string.Join(",", a.Shape)}]{(transA ? " transposed" : "")} times B [{string.Join(",", b.Shape)}]{(transB ? " transposed" : "")}");

        if (K == 0) reg.ElementWise.Fill(y, count, 0f);      // a sum of nothing
        else
        {
            Tensor? turnedA = null, turnedB = null; var aData = a.Data;
            if (transA)
            {
                turnedA = ctx.Pool.Rent(new[] { M, K }, "_gemm_aT"); aData = turnedA.Data;
                reg.Transpose.Transpose(a.Data, aData, new[] { a.ElementCount / (K * a.Shape[^1]), K, a.Shape[^1] }, new[] { 0, 2, 1 });
            }
            // A weight kept in Half, bfloat16 or fp8 stays as it is: the kernels convert each value as they read it, and one of them reads the transposed form
            if (LowPWeightDispatch.IsLowP(b))
            {
                if (transB) LowPWeightDispatch.MatMulTransB(reg.MatMul, aData, b, y, M, K, N); else LowPWeightDispatch.MatMul(reg.MatMul, aData, b, y, M, K, N);
            }
            else
            {
                var bData = b.Data;
                if (transB)
                {
                    turnedB = ctx.Pool.Rent(new[] { K, N }, "_gemm_bT"); bData = turnedB.Data;
                    reg.Transpose.Transpose(b.Data, bData, new[] { N, K }, new[] { 1, 0 });
                }
                reg.MatMul.MatMul(aData, bData, y, M, K, N);
            }
            if (turnedA != null) ctx.Pool.Return(turnedA);
            if (turnedB != null) ctx.Pool.Return(turnedB);
            if (alpha != 1f) reg.ElementWise.ScaleInPlace(y, count, alpha);
        }
        if (ctx.Inputs.Length > 2 && ctx.Inputs[2] is { ElementCount: > 0 } c && beta != 0f) AddC(ctx, c, beta, shape, count);
    }

    private void AddC(OnnxOpContext ctx, Tensor c, float beta, int[] shape, int count)
    {
        var y = ctx.Outputs[0].Data; int values = c.ElementCount, N = shape[^1], lead = c.Shape.Length - shape.Length;
        for (int d = 0; d < c.Shape.Length; d++)
            if (d < lead ? c.Shape[d] != 1 : c.Shape[d] != 1 && c.Shape[d] != shape[d - lead]) throw new InvalidOperationException($"Gemm: C [{string.Join(",", c.Shape)}] cannot be broadcast to [{string.Join(",", shape)}]");
        if (values == count) { reg.ElementWise.AddScaledInPlace(y, c.Data, count, beta); return; }
        if (values == 1 || values == N && c.Shape[^1] == N)
        {
            // one value for all, or one a column: the usual bias
            var scaled = beta == 1f ? null : ctx.Pool.Rent(new[] { values }, "_gemm_c");
            if (scaled != null) reg.ElementWise.Scale(c.Data, scaled.Data, values, beta);
            reg.ElementWise.AddBias(y, (scaled ?? c).Data, count, values);
            if (scaled != null) ctx.Pool.Return(scaled);
            return;
        }
        var wide = ctx.Pool.Rent(shape, "_gemm_c");
        reg.ElementWise.BroadcastBinaryOpND(c.Data, reg.ParamsView(new[] { beta }), wide.Data, lead > 0 ? c.Shape[lead..] : c.Shape, new[] { 1 }, shape, BroadcastOp.Mul);
        reg.ElementWise.AddInPlace(y, wide.Data, count);
        ctx.Pool.Return(wide);
    }
}
