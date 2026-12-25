using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>An einsum equation for tensors of known shapes: a label for every dimension of the inputs and the output, and the labels' sizes. The dimensions "..." stands for get labels that are no letters.</summary>
internal sealed record EinsumEquation(char[][] Inputs, char[] Output, IReadOnlyDictionary<char, int> Sizes)
{
    internal static EinsumEquation Of(string equation, IReadOnlyList<int[]> shapes)
    {
        string text = string.Concat(equation.Where(c => !char.IsWhiteSpace(c))); int arrow = text.IndexOf("->", StringComparison.Ordinal);
        var terms = (arrow < 0 ? text : text[..arrow]).Split(',');
        if (terms.Length != shapes.Count) throw new InvalidOperationException($"Einsum equation '{equation}' has {terms.Length} input terms, but there are {shapes.Count} inputs");

        // The dimensions of "...", counted from the last one, so that those of several inputs line up as in any broadcast
        static char[] Labels(string term, int hidden)
        {
            int dots = term.IndexOf("...", StringComparison.Ordinal);
            return dots < 0 ? term.ToCharArray() : term[..dots].Concat(Enumerable.Range(0, hidden).Select(k => (char)(hidden - k))).Concat(term[(dots + 3)..]).ToArray();
        }
        var inputs = new char[terms.Length][]; var sizes = new Dictionary<char, int>(); int most = 0;
        for (int i = 0; i < terms.Length; i++)
        {
            var shape = shapes[i]; bool dots = terms[i].Contains("...");
            if (terms[i].Length == 0 && shape.Length == 1 && shape[0] == 1) shape = Array.Empty<int>();       // a scalar is stored as [1]
            int hidden = dots ? shape.Length - (terms[i].Length - 3) : 0; most = Math.Max(most, hidden);
            inputs[i] = hidden < 0 ? Array.Empty<char>() : Labels(terms[i], hidden);
            if (hidden < 0 || inputs[i].Length != shape.Length) throw new InvalidOperationException($"Einsum equation '{equation}': input {i} is [{string.Join(",", shape)}]");
            for (int d = 0; d < shape.Length; d++)
            {
                char label = inputs[i][d];
                if (sizes.TryGetValue(label, out int size) && size != 1 && size != shape[d] && shape[d] != 1) throw new InvalidOperationException($"Einsum equation '{equation}': a label has sizes {size} and {shape[d]}");
                if (size is 0 or 1) sizes[label] = shape[d];
            }
        }
        // Without "->": the dimensions of "...", then the letters that occur once, in alphabetical order
        var output = arrow >= 0 ? Labels(text[(arrow + 2)..], most)
            : Labels("...", most).Concat(inputs.SelectMany(l => l).Where(char.IsLetter).GroupBy(c => c).Where(g => g.Count() == 1).Select(g => g.Key).Order()).ToArray();
        if (output.Any(l => !sizes.ContainsKey(l)) || output.Distinct().Count() != output.Length) throw new InvalidOperationException($"Einsum equation '{equation}': its output is not one of its inputs' dimensions each");
        return new EinsumEquation(inputs, output, sizes);
    }

    /// <summary>The output's shape.</summary>
    internal int[] Shape => Of(Output);

    /// <summary>The sizes of labels.</summary>
    internal int[] Of(char[] labels) => Array.ConvertAll(labels, l => Sizes[l]);
}

/// <summary>
/// ONNX Einsum: products of any number of tensors summed over the labels the output does not have. Element-wise products and batched matrix products take their own kernels, all else
/// <see cref="EinsumKernel"/>; three and more inputs are contracted two at a time. Everything runs on the accelerator.
/// </summary>
public class EinsumOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    private EinsumKernel? _kernel;

    /// <inheritdoc/>
    public string OpType => "Einsum";

    /// <summary>Frees the label tables.</summary>
    public void Dispose()
    {
        _kernel?.Dispose();
        _kernel = null;
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { EinsumEquation.Of(attrs["equation"].ToString()!, inputs).Shape };

    /// <summary>A factor: its values, its labels and the sizes of its own dimensions (1 where it is broadcast).</summary>
    private readonly record struct Factor(ArrayView1D<float, Stride1D.Dense> Data, char[] Labels, int[] Shape)
    {
        internal int Count => TensorHelpers.ElementCount(Shape);
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        // A weight kept in Half, bfloat16 or fp8 has no float32 values, and there is no kernel here that reads it as it is
        for (int i = 0; i < ctx.Inputs.Length; i++)
            if (LowPWeightDispatch.IsLowP(ctx.Inputs[i]))
                throw new NotSupportedException($"Einsum: native low-precision input {i} (DType {ctx.Inputs[i].DType}) has no float data; consume it as MatMul/Gemm or add a low-p einsum kernel.");
        var equation = EinsumEquation.Of(ctx.GetString("equation"), ctx.Inputs.Select(t => t.Shape).ToArray());
        OutputShape.Set(ctx, 0, equation.Shape);
        var output = new Factor(ctx.Outputs[0].Data, equation.Output, equation.Shape);
        if (output.Count == 0) return;
        if (equation.Sizes.Values.Contains(0)) { reg.ElementWise.Fill(output.Data, output.Count, 0f); return; }      // a sum of nothing

        Factor Input(int i) => new(ctx.Inputs[i].Data, equation.Inputs[i], equation.Inputs[i].Length == 0 ? Array.Empty<int>() : ctx.Inputs[i].Shape);
        var left = Input(0); Tensor? between = null;
        for (int i = 1; i < ctx.Inputs.Length - 1; i++)
        {
            // the labels of the two that something still needs
            var later = equation.Inputs.Skip(i + 1).SelectMany(l => l).Concat(equation.Output).ToHashSet(); var right = Input(i);
            var labels = left.Labels.Concat(right.Labels).Distinct().Where(later.Contains).ToArray();
            int[] shape = Array.ConvertAll(labels, l => SizeIn(left, l) == 1 ? SizeIn(right, l) : SizeIn(left, l));
            var product = ctx.Pool.Rent(shape.Length == 0 ? new[] { 1 } : shape, "_einsum_between");
            Contract(left, right, new Factor(product.Data, labels, shape), equation.Sizes);
            if (between != null) ctx.Pool.Return(between);
            between = product; left = new Factor(product.Data, labels, shape);
        }
        Contract(left, ctx.Inputs.Length > 1 ? Input(ctx.Inputs.Length - 1) : null, output, equation.Sizes);
        if (between != null) ctx.Pool.Return(between);
    }

    // The size a factor has for a label: 1 when it does not have it or is broadcast along it
    private static int SizeIn(Factor factor, char label)
    {
        int size = 1;
        for (int d = 0; d < factor.Labels.Length; d++) if (factor.Labels[d] == label) size = Math.Max(size, factor.Shape[d]);
        return size;
    }

    private void Contract(Factor a, Factor? second, Factor output, IReadOnlyDictionary<char, int> sizes)
    {
        if (second is { } b)
        {
            // An element-wise product: the output has the labels of a, and b's are the last of them (bnhd,hd->bnhd, a rotary embedding)
            if (output.Labels.SequenceEqual(a.Labels) && b.Labels.Length <= a.Labels.Length && b.Labels.SequenceEqual(a.Labels[(a.Labels.Length - b.Labels.Length)..]))
            {
                reg.ElementWise.BroadcastBinaryOpND(a.Data, b.Data, output.Data, a.Shape, b.Shape, output.Shape, BroadcastOp.Mul);
                return;
            }
            if (TryMatrixProduct(a, b, output, sizes)) return;
        }
        var labels = second is { } other ? new[] { a.Labels, other.Labels } : new[] { a.Labels };
        var shapes = second is { } its ? new[] { a.Shape, its.Shape } : new[] { a.Shape };
        (_kernel ??= new EinsumKernel(reg.Accelerator)).Run(a.Data, second?.Data, output.Data.SubView(0, output.Count), output.Count, EinsumKernel.BuildTable(labels, shapes, output.Labels, sizes));
    }

    /// <summary>
    /// A batch of matrix products in one dispatch (bnij,bnjd->bnid; ij,jk->ik): one label is summed over, and the LAYOUT is that of row-major matrices: a = batch..., rows..., k; b = batch..., k, columns...;
    /// output = batch..., rows..., columns..., each group in the same order. The element counts alone accepted RaCo-ALIKED's "bkn,kd->bnd", with k in the middle of a, and multiplied the wrong elements.
    /// </summary>
    private bool TryMatrixProduct(Factor a, Factor b, Factor output, IReadOnlyDictionary<char, int> sizes)
    {
        var shared = a.Labels.Intersect(b.Labels).ToArray(); var summed = shared.Except(output.Labels).ToArray();
        if (summed.Length != 1) return false;
        var batch = a.Labels.Where(l => shared.Contains(l) && l != summed[0]).ToArray();
        var rows = a.Labels.Where(l => !shared.Contains(l)).ToArray(); var columns = b.Labels.Where(l => !shared.Contains(l)).ToArray();
        if (!a.Labels.SequenceEqual(batch.Concat(rows).Append(summed[0])) || !b.Labels.SequenceEqual(batch.Append(summed[0]).Concat(columns)) || !output.Labels.SequenceEqual(batch.Concat(rows).Concat(columns))) return false;
        int Product(char[] labels) => labels.Aggregate(1, (n, l) => n * sizes[l]);
        int count = Product(batch), m = Product(rows), k = sizes[summed[0]], n = Product(columns);
        if (a.Count != count * m * k || b.Count != count * k * n) return false;      // one is broadcast
        reg.MatMul.BatchedMatMul(a.Data, b.Data, output.Data, count, m, k, n);
        return true;
    }
}
