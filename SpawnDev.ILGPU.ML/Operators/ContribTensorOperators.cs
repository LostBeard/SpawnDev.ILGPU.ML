using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// ONNX Runtime's own operators (com.microsoft) on whole tensors: distances, crops, slices, norms and gates, and those that work on the host because every step needs the one before it.

/// <summary>Affine: alpha * x + beta. Also what <see cref="Graph.ContribLowering"/> uses for a factor that is an attribute.</summary>
public class AffineOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Affine";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        OutputShape.Set(ctx, 0, ctx.Inputs[0].Shape); reg.Contrib.Affine(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount, ctx.GetFloat("alpha", 1f), ctx.GetFloat("beta"));
    }
}

/// <summary>CDist: the distance of every row of A to every row of B.</summary>
public class CDistOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "CDist";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { inputs[0][0], inputs[1][0] } };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor a = ctx.Inputs[0], b = ctx.Inputs[1]; string metric = ctx.GetString("metric", "sqeuclidean");
        if (a.Shape.Length != 2 || b.Shape.Length != 2 || a.Shape[1] != b.Shape[1]) throw new InvalidOperationException($"CDist: rows of [{string.Join(",", a.Shape)}] and [{string.Join(",", b.Shape)}]");
        if (metric is not ("euclidean" or "sqeuclidean")) throw ContribAttention.Not(ctx, $"the metric {metric}");           // the two that ONNX Runtime has
        OutputShape.Set(ctx, 0, new[] { a.Shape[0], b.Shape[0] });
        reg.Contrib.Distances(a.Data, b.Data, ctx.Outputs[0].Data, a.Shape[0], b.Shape[0], a.Shape[1], metric == "sqeuclidean");
    }
}

/// <summary>CropAndResize: boxes out of a batch of pictures, all brought to one size, as TensorFlow's operator of that name (channels first).</summary>
public class CropAndResizeOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "CropAndResize";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { attrs.TryGetValue("_resolved_size", out var size) && size is long[] { Length: 2 } s ? new[] { inputs[2][0], inputs[0][1], (int)s[0], (int)s[1] } : new[] { inputs[2][0], inputs[0][1], inputs[0][2], inputs[0][3] } };     // else it is set when the node runs
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.Require(reg, ctx, 3, OpType, "crop_size"));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 3, OpType, "crop_size").ConfigureAwait(false));

    private void Run(OnnxOpContext ctx, float[] size)
    {
        Tensor x = ctx.Inputs[0], boxes = ctx.Inputs[1], which = ctx.Inputs[2]; string mode = ctx.GetString("mode", "bilinear");
        if (size.Length != 2 || !(size[0] >= 1) || !(size[1] >= 1) || x.Shape.Length != 4 || boxes.ElementCount != which.ElementCount * 4) throw new InvalidOperationException($"CropAndResize: {which.ElementCount} boxes [{string.Join(",", boxes.Shape)}] of [{string.Join(",", x.Shape)}] at {string.Join(" x ", size)}");
        if (mode is not ("bilinear" or "nearest")) throw ContribAttention.Not(ctx, $"the mode {mode}");
        var shape = new[] { which.ElementCount, x.Shape[1], (int)size[0], (int)size[1] }; OutputShape.Set(ctx, 0, shape);
        reg.Contrib.Crops(x.Data, boxes.Data, which.Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new ContribKernels.Crop
        { Channels = shape[1], Height = x.Shape[2], Width = x.Shape[3], OutHeight = shape[2], OutWidth = shape[3], Nearest = mode == "nearest" ? 1 : 0, Outside = ctx.GetFloat("extrapolation_value") });
    }
}

/// <summary>MaxpoolWithMask: pooling that leaves out what the mask hides.</summary>
public class MaxpoolWithMaskOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "MaxpoolWithMask";
    private readonly MaxPoolOperator _shape = new(reg);
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { _shape.InferOutputShapes(new[] { inputs[0] }, attrs)[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], mask = ctx.Inputs[1]; int rank = x.Shape.Length - 2; var shape = InferOutputShapes(new[] { x.Shape }, ctx.Attributes)[0];
        if (rank is < 1 or > 3 || mask.Shape.Length != rank + 2 || !mask.Shape.Skip(2).SequenceEqual(x.Shape.Skip(2))) throw new InvalidOperationException($"MaxpoolWithMask: a mask [{string.Join(",", mask.Shape)}] for [{string.Join(",", x.Shape)}]");
        if (ctx.GetString("auto_pad", "NOTSET") is not ("NOTSET" or "VALID" or "")) throw ContribAttention.Not(ctx, "auto_pad");
        int[] kernel = ctx.GetInts("kernel_shape"), steps = ctx.GetInts("strides", Enumerable.Repeat(1, rank).ToArray()), pads = ctx.GetInts("pads", new int[2 * rank]);
        int At(int[] from, int axis, int otherwise) => axis - (3 - rank) is >= 0 and var i ? from[i] : otherwise;
        int[] sizes = x.Shape[2..], results = shape[2..]; OutputShape.Set(ctx, 0, shape);
        reg.Contrib.MaskedPool(x.Data, mask.Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new ContribKernels.Pool
        {
            A = At(sizes, 0, 1), B = At(sizes, 1, 1), C = At(sizes, 2, 1), OutA = At(results, 0, 1), OutB = At(results, 1, 1), OutC = At(results, 2, 1), KernelA = At(kernel, 0, 1), KernelB = At(kernel, 1, 1), KernelC = At(kernel, 2, 1),
            StepA = At(steps, 0, 1), StepB = At(steps, 1, 1), StepC = At(steps, 2, 1), PadA = At(pads, 0, 0), PadB = At(pads, 1, 0), PadC = At(pads, 2, 0), Masks = mask.Shape[0] * mask.Shape[1], OneAxis = rank == 1 ? 1 : 0,
        });
    }
}

/// <summary>UnfoldTensor: all slices of one axis, as torch's Tensor.unfold gives them.</summary>
public class UnfoldTensorOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "UnfoldTensor";

    private static int[] Shape(int[] x, int dim, int size, int step) =>
        size < 1 || step < 1 || dim < 0 || dim >= x.Length || x[dim] < size ? throw new InvalidOperationException($"UnfoldTensor: slices of {size}, {step} apart, along axis {dim} of [{string.Join(",", x)}]")
        : x.Select((d, i) => i == dim ? (d - size) / step + 1 : d).Append(size).ToArray();

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int Of(string name, int otherwise) => attrs.TryGetValue(name, out var v) ? Convert.ToInt32(v) : otherwise; int dim = Of("dim", -1);
        return new[] { Shape(inputs[0], dim < 0 ? dim + inputs[0].Length : dim, Of("size", 0), Of("step", 1)) };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int dim = ctx.GetInt("dim", -1), size = ctx.GetInt("size"), step = ctx.GetInt("step", 1); if (dim < 0) dim += x.Shape.Length;
        var shape = Shape(x.Shape, dim, size, step); OutputShape.Set(ctx, 0, shape);
        reg.Contrib.Unfold(x.Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new ContribKernels.Slices { Inner = TensorHelpers.ElementCount(x.Shape[(dim + 1)..]), Length = x.Shape[dim], Count = shape[dim], Size = size, Step = step });
    }
}

/// <summary>NGramRepeatBlock: takes from a language model's choice every token that would repeat a run of tokens of the text.</summary>
public class NGramRepeatBlockOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "NGramRepeatBlock";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[1] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor said = ctx.Inputs[0], scores = ctx.Inputs[1]; int length = ctx.GetInt("ngram_size");
        if (length < 1 || said.Shape.Length != 2 || scores.Shape.Length != 2 || said.Shape[0] != scores.Shape[0]) throw new InvalidOperationException($"NGramRepeatBlock: runs of {length} in [{string.Join(",", said.Shape)}] for scores [{string.Join(",", scores.Shape)}]");
        OutputShape.Set(ctx, 0, scores.Shape); AttentionParts.Copy(scores, ctx.Outputs[0]); reg.Contrib.ForbidRepeats(said.Data, ctx.Outputs[0].Data, said.Shape[0], said.Shape[1], scores.Shape[1], length);
    }
}

/// <summary>WordConvEmbedding: a vector for each word from its letters.</summary>
public class WordConvEmbeddingOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "WordConvEmbedding";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0][..^1].Append(inputs[1][0]).ToArray() };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor words = ctx.Inputs[0], filters = ctx.Inputs[1], bias = ctx.Inputs[2], letters = ctx.Inputs[3]; var f = filters.Shape;
        if (f.Length != 4 || f[1] != 1 || letters.Shape.Length != 2 || letters.Shape[1] != f[3] || bias.ElementCount != f[0] || words.Shape.Length < 2 || f[2] > words.Shape[^1]) throw new InvalidOperationException($"WordConvEmbedding: filters [{string.Join(",", f)}] and letters [{string.Join(",", letters.Shape)}] for words [{string.Join(",", words.Shape)}]");
        var shape = words.Shape[..^1].Append(f[0]).ToArray(); OutputShape.Set(ctx, 0, shape);
        reg.Contrib.WordVectors(words.Data, filters.Data, bias.Data, letters.Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new ContribKernels.Words { Letters = words.Shape[^1], Wide = f[3], Known = letters.Shape[0], Filters = f[0], Window = f[2] });
    }
}

/// <summary>MRotaryEmbedding: rotary positions with three numbers a token, time, height and width (the Qwen models that see).</summary>
public class MRotaryEmbeddingOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "MRotaryEmbedding";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], numbers = ctx.Inputs[1], cos = ctx.Inputs[2], sin = ctx.Inputs[3]; bool packed = x.Shape.Length == 3; var parts = ctx.GetInts("mrope_section");
        int turned = ctx.GetInt("rotary_embedding_dim"), heads = packed ? ctx.GetInt("num_heads") : x.Shape[1], head = packed ? heads > 0 ? x.Shape[2] / heads : cos.Shape[^1] * 2 : x.Shape[3];
        if (packed && heads == 0) heads = x.Shape[2] / head; if (turned == 0) turned = head; int tokens = packed ? x.Shape[1] : x.Shape[2], batch = x.Shape[0];
        if (parts.Length != 3 || parts.Any(p => p < 0) || parts.Sum() != turned / 2 || turned > head || cos.Shape[^1] != turned / 2 || sin.Shape[^1] != turned / 2 || numbers.ElementCount != 3 * batch * tokens || packed && heads * head != x.Shape[2])
            throw new InvalidOperationException($"MRotaryEmbedding: sections {string.Join(",", parts)}, tables of {cos.Shape[^1]} angles and positions [{string.Join(",", numbers.Shape)}] for [{string.Join(",", x.Shape)}] with {turned} of {head} values turned");
        OutputShape.Set(ctx, 0, x.Shape);
        reg.Contrib.Turn(x.Data, numbers.Data, cos.Data, sin.Data, ctx.Outputs[0].Data, x.ElementCount, new ContribKernels.Axes
        {
            Head = head, Turned = turned, PositionStride = packed ? heads * head : head, BatchStride = tokens * heads * head, Positions = tokens, Batch = batch, Time = parts[0], High = parts[1], Wide = parts[2],
            Woven = ctx.GetInt("mrope_layout"), Neighbours = ctx.GetInt("interleaved"), Scale = ctx.GetFloat("scale", 1f),
        });
    }
}

/// <summary>Root mean square norms over groups of a row, and the gates built on them.</summary>
internal static class GroupNorms
{
    /// <summary>x over its last <paramref name="wide"/> values divided by their root mean square, times a scale for all groups, for each of them, or none.</summary>
    internal static void Norm(OperatorRegistry reg, Tensor x, Tensor? scale, Tensor output, int wide, float epsilon, string op)
    {
        int count = x.ElementCount; if (count == 0) return; if (wide < 1 || count % wide != 0) throw new InvalidOperationException($"{op}: [{string.Join(",", x.Shape)}] in groups of {wide}");
        if (scale != null && scale.ElementCount == wide) { reg.Normalization.RMSNorm(x.Data, output.Data, scale.Data, count / wide, wide, epsilon); return; }
        reg.Normalization.RMSNorm(x.Data, output.Data, count / wide, wide, epsilon);
        if (scale == null) return;
        int all = scale.ElementCount; if (all % wide != 0 || count % all != 0) throw new InvalidOperationException($"{op}: a scale [{string.Join(",", scale.Shape)}] for [{string.Join(",", x.Shape)}] in groups of {wide}");
        reg.Contrib.ScaleRows(output.Data, scale.Data, count, all);
    }
}

/// <summary>GatedRMSNorm: a norm over each head, times sigmoid or SiLU of a gate (gated DeltaNet, Mamba 2).</summary>
public class GatedRMSNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "GatedRMSNorm";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], scale = ctx.Inputs[1], gate = ctx.Inputs[2]; int count = x.ElementCount; string kind = ctx.GetString("activation", "silu");
        if (gate.ElementCount != count) throw new InvalidOperationException($"GatedRMSNorm: a gate [{string.Join(",", gate.Shape)}] for [{string.Join(",", x.Shape)}]");
        OutputShape.Set(ctx, 0, x.Shape); var normed = ctx.Pool.Rent(x.Shape); GroupNorms.Norm(reg, x, scale, normed, scale.ElementCount, ctx.GetFloat("epsilon", 1e-6f), OpType);
        var open = ctx.Pool.Rent(x.Shape); if (count == 0) return;
        switch (kind)
        {
            case "silu" or "swish": reg.Activations.SiLU(gate.Data, open.Data, count); break;
            case "sigmoid": reg.Activations.Sigmoid(gate.Data, open.Data, count); break;
            default: throw ContribAttention.Not(ctx, $"the activation {kind}");
        }
        reg.ElementWise.Mul(normed.Data, open.Data, ctx.Outputs[0].Data, count);
    }
}

/// <summary>BranchwiseRMSNorm: a norm over each branch of its own.</summary>
public class BranchwiseRMSNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "BranchwiseRMSNorm";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int branches = ctx.GetInt("num_branches"); OutputShape.Set(ctx, 0, x.Shape);
        GroupNorms.Norm(reg, x, AttentionParts.Given(ctx, 1) ? ctx.Inputs[1] : null, ctx.Outputs[0], branches > 0 ? x.Shape[^1] / branches : x.Shape[^1], ctx.GetFloat("epsilon", 1e-6f), OpType);
    }
}

/// <summary>EngramGate: how much of a looked up value each stream takes, from how far its query agrees with the key.</summary>
public class EngramGateOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "EngramGate";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => IOptionalOutputs.Named(attrs, inputs[0], inputs[0]);
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor key = ctx.Inputs[0], query = ctx.Inputs[1], value = ctx.Inputs[2]; int wide = key.Shape[^1], streams = key.Shape[^2], rows = key.ElementCount / Math.Max(1, wide * streams); float epsilon = ctx.GetFloat("epsilon", 1e-5f);
        if (query.ElementCount != key.ElementCount || value.ElementCount != rows * wide) throw new InvalidOperationException($"EngramGate: keys [{string.Join(",", key.Shape)}], queries [{string.Join(",", query.Shape)}], values [{string.Join(",", value.Shape)}]");
        Tensor k = ctx.Pool.Rent(key.Shape), q = ctx.Pool.Rent(key.Shape), gate = ctx.Pool.Rent(new[] { rows, streams, 1 }); OutputShape.Set(ctx, 0, key.Shape);
        GroupNorms.Norm(reg, key, ctx.Inputs[3], k, wide, epsilon, OpType); GroupNorms.Norm(reg, query, ctx.Inputs[4], q, wide, epsilon, OpType);
        reg.Contrib.Agreement(k.Data, q.Data, gate.Data, rows * streams, wide);
        if (key.ElementCount > 0) reg.ElementWise.BroadcastBinaryOpND(gate.Data, value.Data, ctx.Outputs[0].Data, gate.Shape, new[] { rows, 1, wide }, new[] { rows, streams, wide }, BroadcastOp.Mul);
        if (!ctx.Wants(1)) return;
        OutputShape.Set(ctx, 1, key.Shape); GroupNorms.Norm(reg, ctx.Outputs[0], AttentionParts.Given(ctx, 5) ? ctx.Inputs[5] : throw new InvalidOperationException("EngramGate: the normed value needs conv_norm_scale"), ctx.Outputs[1], wide, epsilon, OpType);
    }
}

/// <summary>HyperConnectionPreMix: several streams become one, each with a gate.</summary>
public class HyperConnectionPreMixOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "HyperConnectionPreMix";

    /// <summary>Rows, streams and features of a tensor that has the streams as an axis or side by side.</summary>
    internal static (int Rows, int Count, int Wide) Parts(int[] x, int branches)
    {
        if (branches > 0 ? x.Length < 1 || x[^1] % branches != 0 : x.Length < 2) throw new InvalidOperationException($"streams [{string.Join(",", x)}] with num_branches {branches}");
        int count = branches > 0 ? branches : x[^2], wide = branches > 0 ? x[^1] / branches : x[^1]; return (TensorHelpers.ElementCount(x) / Math.Max(1, count * wide), count, wide);
    }

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int branches = attrs.TryGetValue("num_branches", out var n) ? Convert.ToInt32(n) : 0; var x = inputs[0]; var (_, _, wide) = Parts(x, branches);
        return new[] { x[..(branches > 0 ? ^1 : ^2)].Append(wide).ToArray() };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], gates = ctx.Inputs[1]; int branches = ctx.GetInt("num_branches"); var (rows, count, wide) = Parts(x.Shape, branches);
        if (gates.ElementCount != rows * count && gates.ElementCount != x.ElementCount) throw new InvalidOperationException($"HyperConnectionPreMix: gates [{string.Join(",", gates.Shape)}] for [{string.Join(",", x.Shape)}]");
        OutputShape.Set(ctx, 0, x.Shape[..(branches > 0 ? ^1 : ^2)].Append(wide).ToArray());
        reg.Contrib.Reduce(x.Data, gates.Data, ctx.Outputs[0].Data, rows * wide, new ContribKernels.Streams { Count = count, Wide = wide, PerFeature = gates.ElementCount == rows * count ? 0 : 1, Scale = ctx.GetFloat("reduction_scale", 1f) });
    }
}

/// <summary>HyperConnectionPostMix: the result of a block goes into several streams, which may be mixed.</summary>
public class HyperConnectionPostMixOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "HyperConnectionPostMix";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], block = ctx.Inputs[1], gates = ctx.Inputs[2]; var mix = AttentionParts.Given(ctx, 3) ? ctx.Inputs[3] : null; var (rows, count, wide) = HyperConnectionPreMixOperator.Parts(x.Shape, ctx.GetInt("num_branches"));
        if (block.ElementCount != rows * wide || gates.ElementCount != rows * count && gates.ElementCount != x.ElementCount || mix != null && mix.ElementCount != rows * count * count)
            throw new InvalidOperationException($"HyperConnectionPostMix: a block [{string.Join(",", block.Shape)}] and gates [{string.Join(",", gates.Shape)}] for [{string.Join(",", x.Shape)}]");
        OutputShape.Set(ctx, 0, x.Shape);
        reg.Contrib.Inject(x.Data, block.Data, gates.Data, mix?.Data ?? AttentionParts.Nothing(reg), ctx.Outputs[0].Data, x.ElementCount, new ContribKernels.Streams { Count = count, Wide = wide, PerFeature = gates.ElementCount == rows * count ? 0 : 1, Mixed = mix != null ? 1 : 0 });
    }
}

/// <summary>MoEGroupRouter: the experts of a token from the best groups of experts (DeepSeek V3).</summary>
public class MoEGroupRouterOperator(OperatorRegistry reg) : IOnnxOperator, IOptionalOutputs
{
    /// <inheritdoc/>
    public string OpType => "MoEGroupRouter";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int experts = inputs.Length > 2 && inputs[2].Length == 2 ? inputs[2][0] : inputs[0][^1]; var all = new[] { TensorHelpers.ElementCount(inputs[0]) / Math.Max(1, inputs[0][^1]), experts };
        return IOptionalOutputs.Named(attrs, all, all, all);
    }
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor logits = ctx.Inputs[0], bias = ctx.Inputs[1]; int rows = logits.ElementCount / Math.Max(1, logits.Shape[^1]);
        if (AttentionParts.Given(ctx, 2))
        {
            // the scores are made here: activations times one row of weights an expert
            var w = ctx.Inputs[2]; if (w.Shape.Length != 2 || w.Shape[1] != logits.Shape[^1]) throw new InvalidOperationException($"MoEGroupRouter: weights [{string.Join(",", w.Shape)}] for [{string.Join(",", logits.Shape)}]");
            Tensor turned = ctx.Pool.Rent(new[] { w.Shape[1], w.Shape[0] }), made = ctx.Pool.Rent(new[] { rows, w.Shape[0] });
            reg.Transpose.Transpose(w.Data, turned.Data, w.Shape, new[] { 1, 0 }); if (rows > 0) reg.MatMul.MatMul(logits.Data, turned.Data, made.Data, rows, w.Shape[1], w.Shape[0]); logits = made;
        }
        int experts = logits.Shape[^1], groups = ctx.GetInt("n_group", 1), size = experts / Math.Max(1, groups), taken = ctx.GetInt("topk_group", 1), top = ctx.GetInt("top_k"); var shape = new[] { rows, experts };
        if (groups < 1 || experts % groups != 0 || taken < 1 || taken > groups || top < 1 || top > experts || bias.ElementCount != experts) throw new InvalidOperationException($"MoEGroupRouter: {top} of {experts} experts from {taken} of {groups} groups, {bias.ElementCount} biases");
        if (ctx.Wants(2)) { OutputShape.Set(ctx, 2, shape); if (rows > 0) reg.Activations.Sigmoid(logits.Data, ctx.Outputs[2].Data, rows * experts); }
        if (ctx.Wants(1))
        {
            OutputShape.Set(ctx, 1, shape); var plain = ctx.Wants(2) ? ctx.Outputs[2] : ctx.Pool.Rent(shape); if (!ctx.Wants(2) && rows > 0) reg.Activations.Sigmoid(logits.Data, plain.Data, rows * experts);
            if (rows > 0) reg.ElementWise.BroadcastBinaryOpND(plain.Data, bias.Data, ctx.Outputs[1].Data, shape, new[] { 1, experts }, shape, BroadcastOp.Add);
        }
        if (!ctx.Wants(0)) return;
        var route = new ContribKernels.Route { Experts = experts, Groups = groups, Counted = Math.Min(ctx.GetInt("group_topk", 1), size), TakenGroups = taken, Taken = top, NotTaken = ctx.GetFloat("router_sentinel", -10000f) };
        OutputShape.Set(ctx, 0, shape); var scores = ctx.Pool.Rent(new[] { rows, groups }); reg.Contrib.GroupScores(logits.Data, bias.Data, scores.Data, rows, route); reg.Contrib.Routed(logits.Data, bias.Data, scores.Data, ctx.Outputs[0].Data, rows, route);
    }
}

/// <summary>MatMulBnb4: a product with weights of 4 bits as bitsandbytes stores them (NF4 and FP4).</summary>
public class MatMulBnb4Operator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "MatMulBnb4";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0][..^1].Append(Convert.ToInt32(attrs[attrs.TryGetValue("transB", out var turned) && Convert.ToInt32(turned) == 0 ? "K" : "N"])).ToArray() };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var a = ctx.Inputs[0]; int columns = ctx.GetInt("K"), rows = ctx.GetInt("N"), block = ctx.GetInt("block_size"); bool straight = ctx.GetInt("transB", 1) == 0; int inner = straight ? rows : columns, outer = straight ? columns : rows;
        if (columns < 1 || rows < 1 || block < 16 || a.Shape[^1] != inner || ctx.Inputs[1].ElementCount < (checked(rows * columns) + 1) / 2 || ctx.Inputs[2].ElementCount < (rows * columns + block - 1) / block)
            throw new InvalidOperationException($"MatMulBnb4: [{string.Join(",", a.Shape)}] with weights [{rows},{columns}] in blocks of {block}: {ctx.Inputs[1].ElementCount} bytes, {ctx.Inputs[2].ElementCount} largest values");
        var shape = a.Shape[..^1].Append(outer).ToArray(); OutputShape.Set(ctx, 0, shape);
        reg.Contrib.NibbleProduct(a.Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape), new ContribKernels.Nibbles { Rows = rows, Columns = columns, Block = block, Normal = ctx.GetInt("quant_type"), Straight = straight ? 1 : 0 });
    }
}

/// <summary>ConvTransposeWithDynamicPads whose padding is only known when it runs; a constant one becomes an attribute (<see cref="Graph.ContribLowering"/>).</summary>
public class ConvTransposeWithDynamicPadsOperator(OperatorRegistry reg) : IOnnxOperator
{
    private readonly ConvTransposeOperator _plain = new(reg);
    /// <inheritdoc/>
    public string OpType => "ConvTransposeWithDynamicPads";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => _plain.InferOutputShapes(new[] { inputs[0], inputs[1] }, attrs);     // without padding: never smaller than the result
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, (2, "Pads"))[0]);
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, (await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, (2, "Pads")).ConfigureAwait(false))[0]);

    private void Run(OnnxOpContext ctx, float[]? pads)
    {
        var attributes = new Dictionary<string, object>(ctx.Attributes); if (pads != null) attributes["pads"] = Array.ConvertAll(pads, p => (long)p);
        var inputs = AttentionParts.Given(ctx, 3) ? new[] { ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[3] } : new[] { ctx.Inputs[0], ctx.Inputs[1] };
        OutputShape.Set(ctx, 0, _plain.InferOutputShapes(inputs.Select(i => i.Shape).ToArray(), attributes)[0]);
        _plain.Execute(new OnnxOpContext { Inputs = inputs, Outputs = ctx.Outputs, Attributes = attributes, Pool = ctx.Pool, InputNames = new[] { ctx.InputNames[0], ctx.InputNames[1] }.Concat(inputs.Length > 2 ? new[] { ctx.InputNames[3] } : Array.Empty<string>()).ToArray(), OpType = "ConvTranspose" });
    }
}

/// <summary>Inverse of square matrices, on the host in double precision: they are small (poses, 3 x 3 and 4 x 4).</summary>
public class InverseOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Inverse";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) { if (ctx.Inputs[0].ElementCount > 0) Run(ctx, OperatorInputReader.Require(reg, ctx, 0, OpType, "X")); }
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) { if (ctx.Inputs[0].ElementCount > 0) Run(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 0, OpType, "X").ConfigureAwait(false)); }

    private static void Run(OnnxOpContext ctx, float[] x)
    {
        var shape = ctx.Inputs[0].Shape; int n = shape[^1]; if (shape.Length < 2 || shape[^2] != n) throw new InvalidOperationException($"Inverse: [{string.Join(",", shape)}] are not square matrices");
        var result = new float[x.Length]; var m = new double[n, 2 * n];
        for (int start = 0; start < x.Length; start += n * n)
        {
            for (int r = 0; r < n; r++) for (int c = 0; c < n; c++) { m[r, c] = x[start + r * n + c]; m[r, n + c] = r == c ? 1 : 0; }
            for (int p = 0; p < n; p++)
            {
                int best = p; for (int r = p + 1; r < n; r++) if (Math.Abs(m[r, p]) > Math.Abs(m[best, p])) best = r;
                if (!(Math.Abs(m[best, p]) > 0)) throw new InvalidOperationException($"Inverse: matrix {start / (n * n)} has none");
                if (best != p) for (int c = 0; c < 2 * n; c++) (m[p, c], m[best, c]) = (m[best, c], m[p, c]);
                double pivot = m[p, p]; for (int c = 0; c < 2 * n; c++) m[p, c] /= pivot;
                for (int r = 0; r < n; r++) if (r != p && m[r, p] != 0) { double f = m[r, p]; for (int c = 0; c < 2 * n; c++) m[r, c] -= f * m[p, c]; }
            }
            for (int r = 0; r < n; r++) for (int c = 0; c < n; c++) result[start + r * n + c] = (float)m[r, n + c];
        }
        OutputShape.Set(ctx, 0, shape); ctx.Outputs[0].Data.SubView(0, result.Length).CopyFromCPU(result);
    }
}

/// <summary>DynamicTimeWarping: the cheapest way through a matrix of costs (Whisper's times of words). On the host: every step needs the one before it.</summary>
public class DynamicTimeWarpingOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "DynamicTimeWarping";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { 2, inputs[0][^1] + inputs[0][^2] - 1 } };      // no way is longer
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.Require(reg, ctx, 0, OpType, "input"));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 0, OpType, "input").ConfigureAwait(false));

    private static void Run(OnnxOpContext ctx, float[] x)
    {
        var shape = ctx.Inputs[0].Shape; int rows = shape[^2], columns = shape[^1], wide = columns + 1; if (shape.Length > 3 || shape.Length == 3 && shape[0] != 1 || x.Length == 0) throw new InvalidOperationException($"DynamicTimeWarping: one matrix of costs, not [{string.Join(",", shape)}]");
        var cost = new float[(rows + 1) * wide]; Array.Fill(cost, float.PositiveInfinity); cost[0] = 0; var from = new byte[cost.Length];
        for (int c = 1; c <= columns; c++)
            for (int r = 1; r <= rows; r++)
            {
                float both = cost[(r - 1) * wide + c - 1], up = cost[(r - 1) * wide + c], left = cost[r * wide + c - 1]; byte way = (byte)(both < up && both < left ? 0 : up < both && up < left ? 1 : 2);
                cost[r * wide + c] = (way == 0 ? both : way == 1 ? up : left) + x[(r - 1) * columns + c - 1]; from[r * wide + c] = way;
            }
        var path = new List<(int Row, int Column)>();
        for (int r = rows, c = columns; r > 0 && c > 0;) { path.Add((r - 1, c - 1)); int way = from[r * wide + c]; if (way != 2) r--; if (way != 1) c--; }
        path.Reverse(); OutputShape.Set(ctx, 0, new[] { 2, path.Count }); ctx.Outputs[0].Data.SubView(0, 2 * path.Count).CopyFromCPU(path.Select(p => (float)p.Row).Concat(path.Select(p => (float)p.Column)).ToArray());
    }
}

/// <summary>BifurcationDetector: how many of the tokens guessed from the source text were right, and where in it the text goes on. On the host: token numbers, a few hundred at most.</summary>
public class BifurcationDetectorOperator(OperatorRegistry reg) : IOnnxOperator
{
    private static readonly (int, string)[] Wanted = { (0, "src_tokens"), (1, "cur_tokens"), (2, "prev_suffix_match_idx"), (3, "pred_tokens") };
    /// <inheritdoc/>
    public string OpType => "BifurcationDetector";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { inputs[1][0] + (inputs.Length > 3 && inputs[3].Length == 1 ? inputs[3][0] : 0) }, inputs[2] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));
    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted).ConfigureAwait(false));

    private static void Run(OnnxOpContext ctx, float[]?[] values)
    {
        float[] source = values[0] ?? Array.Empty<float>(), tokens = values[1] ?? Array.Empty<float>(); int least = ctx.GetInt("min_ngram_size"), most = ctx.GetInt("max_ngram_size");
        if (values[3] is { } guessed)
        {
            int from = (int)(values[2]?[0] ?? 0), right = 0; if (from < 0 || from > source.Length || guessed.Length != source.Length + 1 - from) throw new InvalidOperationException($"BifurcationDetector: {guessed.Length} guesses from place {from} of {source.Length} tokens");
            while (right < source.Length - from && guessed[right] == source[from + right]) right++;
            tokens = tokens.Concat(guessed.Take(right + 1)).ToArray();
        }
        int place = -1;
        for (int n = least; n <= most && n <= tokens.Length; n++)
        {
            int at = source.AsSpan().IndexOf(tokens.AsSpan(tokens.Length - n)); if (at < 0) break;
            place = at + n; if (place >= source.Length) break;
            if (source.AsSpan(at + 1).IndexOf(tokens.AsSpan(tokens.Length - n)) >= 0) place = -1;          // twice in the source: a longer run may be there once
        }
        OutputShape.Set(ctx, 0, new[] { tokens.Length }); if (tokens.Length > 0) ctx.Outputs[0].Data.SubView(0, tokens.Length).CopyFromCPU(tokens);
        if (ctx.Outputs.Length > 1 && ctx.Outputs[1] != null) { OutputShape.Set(ctx, 1, ctx.Inputs[2].Shape); ctx.Outputs[1].Data.SubView(0, 1).CopyFromCPU(new float[] { place }); }
    }
}
