using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>The sum in ONNX Runtime's SkipGroupNorm: x + skip + bias, where skip may be one value a channel of each picture ([batch, channels]) and bias is one a channel.</summary>
public class SkipAddOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "SkipAdd";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], skip = ctx.Inputs[1]; bool last = ctx.GetInt("channels_last", 1) != 0, biased = AttentionParts.Given(ctx, 2); int rank = x.Shape.Length; OutputShape.Set(ctx, 0, x.Shape); if (x.ElementCount == 0) return;
        int[] Channels(int batch, int channels) { var shape = new int[rank]; System.Array.Fill(shape, 1); shape[0] = batch; shape[last ? rank - 1 : 1] = channels; return shape; }
        var sum = biased ? ctx.Pool.Rent(x.Shape) : ctx.Outputs[0]; var other = BroadcastHelper.DeAliasSecondOperand(ctx, x, skip, out var copy);
        reg.ElementWise.BroadcastBinaryOpND(x.Data, other.Data, sum.Data, x.Shape, skip.Shape.Length == 2 && rank > 2 ? Channels(skip.Shape[0], skip.Shape[1]) : skip.Shape, x.Shape, BroadcastOp.Add);
        if (biased) reg.ElementWise.BroadcastBinaryOpND(sum.Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data, x.Shape, Channels(1, ctx.Inputs[2].ElementCount), x.Shape, BroadcastOp.Add);
        if (copy != null) ctx.Pool.Return(copy);
    }
}

/// <summary>ONNX Runtime's ComplexMul (A * B) and ComplexMulConj (A times the conjugate of B): the last dimension holds the real and the imaginary part, the others broadcast.</summary>
public class ComplexProductOperator(OperatorRegistry reg, bool conjugate) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => conjugate ? "ComplexMulConj" : "ComplexMul";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor a = ctx.Inputs[0], b = ctx.Inputs[1]; if (a.Shape.Length < 1 || b.Shape.Length < 1 || a.Shape[^1] != 2 || b.Shape[^1] != 2) throw new InvalidOperationException($"{OpType}: [{string.Join(",", a.Shape)}] and [{string.Join(",", b.Shape)}]: the last dimension holds two parts");
        var shape = TensorHelpers.BroadcastShape(a.Shape, b.Shape); OutputShape.Set(ctx, 0, shape); int rank = shape.Length - 1; var table = new int[1 + 3 * rank]; table[0] = rank;
        for (int d = rank - 1, sa = 1, sb = 1; d >= 0; d--)
        {
            int Of(int[] s) => d - (shape.Length - s.Length) is >= 0 and var at ? s[at] : 1; int da = Of(a.Shape), db = Of(b.Shape);
            table[1 + 3 * d] = shape[d]; table[2 + 3 * d] = da == 1 ? 0 : sa; table[3 + 3 * d] = db == 1 ? 0 : sb; sa *= da; sb *= db;
        }
        var other = BroadcastHelper.DeAliasSecondOperand(ctx, a, b, out var copy); reg.Contrib.ComplexProduct(a.Data, other.Data, ctx.Outputs[0].Data, reg.IntParamsView(table), TensorHelpers.ElementCount(shape), conjugate); if (copy != null) ctx.Pool.Return(copy);
    }
}

/// <summary>ONNX Runtime's RelativePositionBias (T5): for every query and key the value of the bucket their distance falls into, [1, heads, queries, keys]. The table holds the buckets of one head after the other.</summary>
public class RelativePositionBiasOperator(OperatorRegistry reg) : IOnnxOperator
{
    private static readonly (int, string)[] Wanted = { (1, "query_length"), (2, "key_length") };

    /// <inheritdoc/>
    public string OpType => "RelativePositionBias";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { attrs.TryGetValue("_resolved_size", out var size) && size is long[] { Length: 2 } s ? new[] { 1, inputs[0][1], (int)s[0], (int)s[1] } : new[] { 1, inputs[0][1], 1, 1 } };      // else it is set when it runs
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted).ConfigureAwait(false));

    /// <summary>The bucket of every distance up to the first that falls into the last one: found here once, since a logarithm at the edge of a bucket is not the same on every device.</summary>
    internal static int[] Buckets(int buckets, int farthest)
    {
        int exact = buckets / 2; if (exact < 1 || farthest <= exact) throw new InvalidOperationException($"RelativePositionBias: {buckets} buckets for distances up to {farthest}");
        var of = new List<int>();
        for (int distance = 0; of.Count == 0 || of[^1] < buckets - 1; distance++)
            of.Add(distance < exact ? distance : Math.Min(exact + (int)(MathF.Log(distance * 1f / exact) / MathF.Log((float)farthest / exact) * (buckets - exact)), buckets - 1));
        return of.ToArray();
    }

    private void Run(OnnxOpContext ctx, float[]?[] sizes)
    {
        int[] table = ctx.Inputs[0].Shape; if (table.Length != 2 || sizes[0] is not { Length: 1 } || sizes[1] is not { Length: 1 }) throw new InvalidOperationException($"RelativePositionBias: a table [{string.Join(",", table)}] and one length each for queries and keys");
        int queries = (int)sizes[0]![0], keys = (int)sizes[1]![0], buckets = table[0]; bool both = ctx.GetInt("is_bidirectional") != 0; var shape = new[] { 1, table[1], queries, keys }; OutputShape.Set(ctx, 0, shape);
        var of = Buckets(both ? buckets / 2 : buckets, ctx.GetInt("max_distance"));
        reg.Contrib.PositionBias(ctx.Inputs[0].Data, reg.IntParamsView(of), ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new ContribKernels.Positions { Queries = queries, Keys = keys, Buckets = buckets, Behind = both ? buckets / 2 : 0, Last = of.Length - 1 });
    }
}

/// <summary>ONNX Runtime's SwiGLU: min(gate, limit) * sigmoid(alpha * that) * (up within the limit + beta), with both halves in one tensor if there is no second.</summary>
public class ContribSwiGLUOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "com.microsoft.SwiGLU";

    private static int[] Half(int[] both) => both[^1] % 2 == 0 ? both[..^1].Append(both[^1] / 2).ToArray() : throw new InvalidOperationException($"SwiGLU: no halves in [{string.Join(",", both)}]");

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs.Length > 1 && inputs[1].Length > 0 ? inputs[0] : Half(inputs[0]) };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor gate = ctx.Inputs[0]; bool two = AttentionParts.Given(ctx, 1); var shape = two ? gate.Shape : Half(gate.Shape); OutputShape.Set(ctx, 0, shape); int count = TensorHelpers.ElementCount(shape);
        if (two && ctx.Inputs[1].ElementCount != count) throw new InvalidOperationException($"SwiGLU: [{string.Join(",", gate.Shape)}] and [{string.Join(",", ctx.Inputs[1].Shape)}]");
        var how = new ContribKernels.Gated { Alpha = ctx.GetFloat("activation_alpha", 1f), Beta = ctx.GetFloat("activation_beta"), Limit = ctx.GetFloat("limit"), Half = shape[^1] };
        if (!two) { reg.Contrib.SwiGLU(gate.Data, ctx.Outputs[0].Data, count, how); return; }
        var up = BroadcastHelper.DeAliasSecondOperand(ctx, gate, ctx.Inputs[1], out var copy); reg.Contrib.SwiGLU(gate.Data, up.Data, ctx.Outputs[0].Data, count, how); if (copy != null) ctx.Pool.Return(copy);
    }
}

/// <summary>ONNX Runtime's GemmaRotaryEmbedding: q * cos(angles) + (q turned by a quarter) * sin(angles), and the same for k. The angles are those of a position, for all heads.</summary>
public class GemmaRotaryOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "GemmaRotaryEmbedding";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[1], inputs[3] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var angles = ctx.Inputs[0]; if (angles.Shape.Length != 3) throw new InvalidOperationException($"GemmaRotaryEmbedding: angles [{string.Join(",", angles.Shape)}]");
        for (int o = 0; o < 2; o++)
        {
            if (!ctx.Wants(o)) continue; Tensor x = ctx.Inputs[1 + 2 * o], turned = ctx.Inputs[2 + 2 * o]; int each = angles.Shape[1] * angles.Shape[2];
            if (x.Shape.Length != 4 || x.ElementCount != turned.ElementCount || x.ElementCount != angles.ElementCount * x.Shape[1]) throw new InvalidOperationException($"GemmaRotaryEmbedding: [{string.Join(",", x.Shape)}] for angles [{string.Join(",", angles.Shape)}]");
            OutputShape.Set(ctx, o, x.Shape); reg.Contrib.TurnBy(x.Data, turned.Data, angles.Data, ctx.Outputs[o].Data, x.ElementCount, x.Shape[1], each);
        }
    }
}
