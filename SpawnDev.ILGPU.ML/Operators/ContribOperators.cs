using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>ONNX Runtime's QuickGelu: x * sigmoid(alpha * x), CLIP's activation.</summary>
public class QuickGeluOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "QuickGelu";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) { int count = ctx.Inputs[0].ElementCount; if (count > 0) reg.BlockWeights.QuickGelu(ctx.Inputs[0].Data, ctx.Outputs[0].Data, count, ctx.GetFloat("alpha", 1.702f)); }
}

/// <summary>ONNX Runtime's FusedMatMul and TransposeMatMul: alpha times a matrix product whose factors may be given transposed, or with the rows in front of the batch.</summary>
public class FusedMatMulOperator(OperatorRegistry reg, string opType = "FusedMatMul") : IOnnxOperator
{
    private readonly MatMulOperator _product = new(reg);

    /// <inheritdoc/>
    public string OpType => opType;

    /// <summary>The order of the dimensions that makes a factor an ordinary one, null if it is.</summary>
    private static int[]? Order(int rank, bool turned, bool batchTurned)
    {
        if (rank < 2 || !turned && !(batchTurned && rank > 2)) return null;
        var order = Enumerable.Range(0, rank).ToArray();
        if (batchTurned && rank > 2) { for (int i = 0; i < rank - 2; i++) order[i] = i + 1; order[rank - 2] = 0; }
        if (turned) (order[rank - 2], order[rank - 1]) = (order[rank - 1], order[rank - 2]);
        return order;
    }

    private static (int[]? A, int[]? B) Orders(int[] a, int[] b, Func<string, bool> set) => (Order(a.Length, set("transA"), set("transBatchA")), Order(b.Length, set("transB"), set("transBatchB")));

    private static int[] Turned(int[] shape, int[]? order) => order == null ? shape : Array.ConvertAll(order, i => shape[i]);

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var (a, b) = Orders(inputs[0], inputs[1], name => attrs.TryGetValue(name, out var v) && Convert.ToInt32(v) != 0);
        return new[] { MatMulOperator.OutputShape(Turned(inputs[0], a), Turned(inputs[1], b)) };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor a = ctx.Inputs[0], b = ctx.Inputs[1]; var (orderA, orderB) = Orders(a.Shape, b.Shape, name => ctx.GetInt(name) != 0);
        Tensor Ordinary(Tensor x, int[]? order)
        {
            if (order == null || x.ElementCount == 0) return order == null ? x : new Tensor(x.Data, Turned(x.Shape, order));
            var turned = ctx.Pool.Rent(Turned(x.Shape, order)); reg.Transpose.Transpose(x.Data, turned.Data, x.Shape, order); return turned;
        }
        a = Ordinary(a, orderA); b = Ordinary(b, orderB);
        OutputShape.Set(ctx, 0, MatMulOperator.OutputShape(a.Shape, b.Shape)); int count = ctx.Outputs[0].ElementCount;
        if (count == 0) return;
        if (a.ElementCount == 0 || b.ElementCount == 0) { reg.ElementWise.Fill(ctx.Outputs[0].Data, count, 0f); return; }
        _product.ExecuteDense(a, b, ctx.Outputs[0]);
        float alpha = ctx.GetFloat("alpha", 1f); if (alpha != 1f) reg.ElementWise.ScaleInPlace(ctx.Outputs[0].Data, count, alpha);
    }
}

/// <summary>ONNX Runtime's EmbedLayerNormalization: BERT's words, positions and sentences looked up, added and normalized; and how many words of each row the mask leaves.</summary>
public class EmbedLayerNormalizationOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "EmbedLayerNormalization";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var all = new[] { inputs[0][0], inputs[0][1], inputs[2][1] };
        return IOptionalOutputs.Named(attrs, all, new[] { inputs[0][0] }, all);
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var ids = ctx.Inputs[0]; int batch = ids.Shape[0], words = ids.Shape[1], width = ctx.Inputs[2].Shape[1], rows = batch * words; var shape = new[] { batch, words, width };
        OutputShape.Set(ctx, 0, shape); if (ctx.Wants(2)) OutputShape.Set(ctx, 2, shape);
        if (rows == 0) return;
        Tensor Looked(int table, ArrayView1D<float, Stride1D.Dense> which, int count)
        {
            var found = ctx.Pool.Rent(new[] { count / words, words, width });
            reg.Gather.GatherGenericFloat(ctx.Inputs[table].Data, which, found.Data, count, width, 1, ctx.Inputs[table].Shape[0]); return found;
        }
        Tensor Plus(Tensor a, Tensor b, Tensor? into = null)
        {
            var sum = into ?? ctx.Pool.Rent(shape); reg.ElementWise.BroadcastBinaryOpND(a.Data, b.Data, sum.Data, a.Shape, b.Shape, shape, BroadcastOp.Add); return sum;
        }
        bool sentences = AttentionParts.Given(ctx, 1) && AttentionParts.Given(ctx, 4), numbered = AttentionParts.Given(ctx, 8);
        var places = numbered ? Looked(3, ctx.Inputs[8].Data, ctx.Inputs[8].ElementCount) : Looked(3, reg.ParamsView(Enumerable.Range(0, words).Select(i => (float)i).ToArray()), words);
        var sum = Plus(Looked(2, ids.Data, rows), places);
        if (sentences) sum = Plus(sum, Looked(4, ctx.Inputs[1].Data, rows));
        if (ctx.Wants(2)) AttentionParts.Copy(sum, ctx.Outputs[2]);
        reg.LayerNorm.Forward(sum.Data, ctx.Outputs[0].Data, ctx.Inputs[5].Data, ctx.Inputs[6].Data, rows, width, ctx.GetFloat("epsilon", 1e-12f));
        if (!ctx.Wants(1)) return;
        OutputShape.Set(ctx, 1, new[] { batch });
        if (AttentionParts.Given(ctx, 7)) reg.Reductions.ReduceSum(ctx.Inputs[7].Data, ctx.Outputs[1].Data, batch, words, 1);
        else reg.ElementWise.Fill(ctx.Outputs[1].Data, batch, 0f);
    }
}

/// <summary>What MatMulNBits and GatherBlockQuantized share.</summary>
internal static class BlockWeights
{
    /// <summary>The zero points: absent, packed bytes like the codes, or one float a block.</summary>
    internal static void SetZeros(ref BlockWeightKernels.Blocks s, OnnxOpContext ctx, int input, int absent, out ArrayView1D<float, Stride1D.Dense>? zeros)
    {
        s.Middle = absent; zeros = null;
        if (!AttentionParts.Given(ctx, input)) return;
        var given = ctx.Inputs[input]; int packed = (s.Count * s.Bits + 7) / 8; zeros = given.Data;
        bool loose = ctx.TypeOf(input) is not (0 or OnnxDataType.UINT8) || given.ElementCount != s.Rows * packed;
        if (given.ElementCount != s.Rows * (loose ? s.Count : packed)) throw new InvalidOperationException($"{ctx.OpType}: {given.ElementCount} zero points for {s.Rows} rows of {s.Count} blocks");
        s.Zeros = loose ? 2 : 1; s.ZeroStride = loose ? s.Count : packed;
    }
}

/// <summary>
/// ONNX Runtime's MatMulNBits: a linear layer whose weights have 2, 4 or 8 bits, in blocks with a scale and a zero point each. This is the general form, which decodes the weights for every run; a session
/// keeps the weights of the usual forms packed and runs them as it runs those of a GGUF file.
/// </summary>
public class MatMulNBitsOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "MatMulNBits";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0][..^1].Append(attrs.TryGetValue("N", out var n) ? Convert.ToInt32(n) : inputs[1][0]).ToArray() };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor a = ctx.Inputs[0], codes = ctx.Inputs[1]; int inner = ctx.GetInt("K", a.Shape[^1]), columns = ctx.GetInt("N", codes.Shape[0]), bits = ctx.GetInt("bits", 4), block = ctx.GetInt("block_size"), blocks = block > 0 ? (inner + block - 1) / block : 0;
        int rows = a.ElementCount / Math.Max(1, inner);
        if (reg.PackedWeights?.Of(ctx.InputNames[1]) is { } packed)
        {
            OutputShape.Set(ctx, 0, a.Shape[..^1].Append(packed.Rows).ToArray()); if (rows == 0) return;
            if (a.Shape[^1] != packed.Wide) throw new InvalidOperationException($"MatMulNBits: A [{string.Join(",", a.Shape)}] for weights of {packed.Wide} columns");
            reg.FusedDequant.Forward(a.Data, packed, ctx.Outputs[0].Data, rows);
            if (AttentionParts.Given(ctx, 5)) reg.ElementWise.AddBias(ctx.Outputs[0].Data, ctx.Inputs[5].Data, rows * columns, columns);
            return;
        }
        if (bits is not (2 or 4 or 8) || block < 16 || a.Shape[^1] != inner || codes.ElementCount != columns * blocks * (block * bits / 8) || ctx.Inputs[2].ElementCount != columns * blocks)
            throw new InvalidOperationException($"MatMulNBits: {bits} bits in blocks of {block}, K {inner}, N {columns}, A [{string.Join(",", a.Shape)}], B [{string.Join(",", codes.Shape)}], scales [{string.Join(",", ctx.Inputs[2].Shape)}]");
        if (ctx.GetInt("weight_prepacked") != 0) throw ContribAttention.Not(ctx, "weight_prepacked");
        OutputShape.Set(ctx, 0, a.Shape[..^1].Append(columns).ToArray()); if (rows == 0) return;
        var s = new BlockWeightKernels.Blocks { Rows = columns, Wide = inner, Bits = bits, Block = block, Count = blocks, RowStride = blocks * (block * bits / 8) };
        BlockWeights.SetZeros(ref s, ctx, 3, 1 << (bits - 1), out var zeros);
        var weights = ctx.Pool.Rent(new[] { inner, columns });
        reg.BlockWeights.Turned(codes.Data, ctx.Inputs[2].Data, zeros ?? AttentionParts.Nothing(reg), weights.Data, s);
        reg.MatMul.MatMul(a.Data, weights.Data, ctx.Outputs[0].Data, rows, inner, columns);
        if (AttentionParts.Given(ctx, 5)) reg.ElementWise.AddBias(ctx.Outputs[0].Data, ctx.Inputs[5].Data, rows * columns, columns);
    }
}

/// <summary>ONNX Runtime's GatherBlockQuantized: rows of a table whose values have 2, 4 or 8 bits, in blocks with a scale each: the word table of a language model. A row that is not there is zeros.</summary>
public class GatherBlockQuantizedOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "GatherBlockQuantized";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // the type of the table is not in its shape: 8 bits a byte is what the scales tell, a block a scale
        int bits = attrs.TryGetValue("bits", out var b) ? Convert.ToInt32(b) : 4, block = attrs.TryGetValue("block_size", out var size) ? Convert.ToInt32(size) : 128;
        int[] data = Rows(inputs[0], attrs.ContainsKey(Graph.ContribLowering.RowsFirst)), scales = Rows(inputs[2], attrs.ContainsKey(Graph.ContribLowering.RowsFirst));
        return new[] { inputs[1].Append(Wide(data, scales, bits, block)).ToArray() };
    }

    /// <summary>[rows, everything else] for a table in another shape than its own.</summary>
    private static int[] Rows(int[] shape, bool rowsFirst) => shape.Length == 2 || !rowsFirst ? shape : new[] { shape[0], shape.Skip(1).Aggregate(1, (a, b) => a * b) };

    /// <summary>Values of a row: packed bytes hold several, elements of a 4 bit type one.</summary>
    private static int Wide(int[] data, int[] scales, int bits, int block) => (data[^1] + block - 1) / block == scales[^1] && (data[^1] * (8 / bits) + block - 1) / block != scales[^1] ? data[^1] : data[^1] * (8 / bits);

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        if (reg.PackedWeights?.Of(ctx.InputNames[0]) is { } packed)
        {
            OutputShape.Set(ctx, 0, ctx.Inputs[1].Shape.Append(packed.Wide).ToArray()); reg.FusedDequant.Rows(ctx.Inputs[1].Data, packed, ctx.Outputs[0].Data, ctx.Inputs[1].ElementCount); return;
        }
        bool rowsFirst = ctx.Attributes.ContainsKey(Graph.ContribLowering.RowsFirst); Tensor data = ctx.Inputs[0], choice = ctx.Inputs[1], scales = ctx.Inputs[2]; data = new Tensor(data.Data, Rows(data.Shape, rowsFirst)); scales = new Tensor(scales.Data, Rows(scales.Shape, rowsFirst)); int bits = ctx.GetInt("bits", 4), block = ctx.GetInt("block_size", 128), rank = data.Shape.Length, type = ctx.TypeOf(0);
        int gather = ctx.GetInt("gather_axis"), quantize = ctx.GetInt("quantize_axis", 1); if (gather < 0) gather += rank; if (quantize < 0) quantize += rank;
        if (rank != 2 || gather != 0 || quantize != 1) throw ContribAttention.Not(ctx, $"gather_axis {gather} with quantize_axis {quantize} of {rank} dimensions");
        if (type is >= 17 and <= 20 or 23) throw ContribAttention.Not(ctx, "a table of 8 or 4 bit floats");
        bool loose = type is 21 or 22 || type == 0 && Wide(data.Shape, scales.Shape, bits, block) == data.Shape[1] && bits < 8; int wide = loose ? data.Shape[1] : data.Shape[1] * (8 / bits), blocks = (wide + block - 1) / block;
        if (scales.ElementCount != data.Shape[0] * blocks) throw new InvalidOperationException($"GatherBlockQuantized: scales [{string.Join(",", scales.Shape)}] for a table [{string.Join(",", data.Shape)}] in blocks of {block}");
        OutputShape.Set(ctx, 0, choice.Shape.Append(wide).ToArray());
        var s = new BlockWeightKernels.Blocks { Rows = data.Shape[0], Wide = wide, Bits = bits, Block = block, Count = blocks, RowStride = data.Shape[1], Loose = loose ? 1 : 0 };
        BlockWeights.SetZeros(ref s, ctx, 3, loose ? 0 : 1 << (bits - 1), out var zeros);
        reg.BlockWeights.Rows(data.Data, choice.Data, scales.Data, zeros ?? AttentionParts.Nothing(reg), ctx.Outputs[0].Data, choice.ElementCount, s);
    }
}
