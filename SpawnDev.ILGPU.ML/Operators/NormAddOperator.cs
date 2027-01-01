using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// The end of a block with a norm behind each part, made by <see cref="GGUF.StepFusion"/>: inputs (x, w, r, [w2]), outputs (sum = (r + rmsnorm(x) * w) * scale, [normed = rmsnorm(sum) * w2]).
/// Attributes: epsilon, epsilon2, scale. One launch (<see cref="Kernels.NormalizationKernels.NormAdd"/>); the single steps where there is no kernel for it.
/// </summary>
public class NormAddOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RMSNormAdd";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        if (!inputs[0].SequenceEqual(inputs[2])) throw new InvalidOperationException($"RMSNormAdd: [{string.Join(",", inputs[0])}] and [{string.Join(",", inputs[2])}] are to be added");
        return inputs.Length > 3 ? new[] { inputs[0], inputs[0] } : new[] { inputs[0] };
    }
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], w = ctx.Inputs[1], r = ctx.Inputs[2]; int C = x.Shape[^1], count = x.ElementCount, rows = count / C; bool two = ctx.Inputs.Length > 3;
        if (count != r.ElementCount || w.ElementCount != C) throw new InvalidOperationException($"RMSNormAdd: {count} and {r.ElementCount} values, {w.ElementCount} factors for rows of {C}");
        float epsilon = ctx.GetFloat("epsilon", 1e-6f), epsilon2 = ctx.GetFloat("epsilon2", 1e-6f), scale = ctx.GetFloat("scale", 1f); var sum = ctx.Outputs[0].Data;
        if (reg.Normalization.NormAdd(x.Data, w.Data, r.Data, sum, two ? ctx.Inputs[3].Data : null, two ? ctx.Outputs[1].Data : null, rows, C, epsilon, epsilon2, scale,
            two && ctx.OutputNames.Length > 1 ? reg.FusedDequant.RoundsToo(ctx.OutputNames[1], ctx.Outputs[1].Data, count) : null)) return;

        var normed = ctx.Pool.Rent(x.Shape, "_norm_add"); reg.Normalization.RMSNorm(x.Data, normed.Data, w.Data, rows, C, epsilon);
        if (scale == 1f) reg.ElementWise.Add(r.Data, normed.Data, sum, count);
        else
        {
            var plain = ctx.Pool.Rent(x.Shape, "_norm_add_sum"); reg.ElementWise.Add(r.Data, normed.Data, plain.Data, count); reg.ElementWise.Scale(plain.Data, sum, count, scale); ctx.Pool.Return(plain);
        }
        ctx.Pool.Return(normed);
        if (two) reg.Normalization.RMSNorm(sum, ctx.Outputs[1].Data, ctx.Inputs[3].Data, rows, C, epsilon2);
    }
}
