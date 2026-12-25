using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Tensors;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>What the attributes and the shapes of a QMoE node say about its weights.</summary>
internal static class ExpertForms
{
    /// <summary>The inputs with the codes, scales, zero points and scale an expert of each of the three products, -1 for one there is not.</summary>
    internal static readonly int[][] Slots = { new[] { 2, 3, 11, 15 }, new[] { 5, 6, 12, 16 }, new[] { 8, 9, 13, -1 } };

    private const int FLOAT8E4M3FN = 17;

    /// <summary>The layout without the places of its parts (0 where there is one), the sizes, and how many elements each part has to have.</summary>
    internal readonly record struct Form(PackedExpertKernels.Bank Bank, int Experts, int Rows, int Wide, long Codes, long Scales, long Zeros);

    /// <summary>Reads the form of product <paramref name="number"/> (0 to 2). A part that is not given has no shape.</summary>
    internal static Form Of(Func<string, object?> attribute, int number, long[] codes, long[]? scales, int scaleType, long[]? zeros, bool perExpert)
    {
        long Number(string name, long otherwise) => attribute(name) is { } v ? Convert.ToInt64(v) : otherwise;
        string quant = attribute("quant_type")?.ToString() ?? "int"; long given = Number("block_size", 0), prepacked = Number("weights_prepacked", -1), bits = Number($"fc{number + 1}_expert_weight_bits", Number("expert_weight_bits", 4));
        Exception Not(string why) => new InvalidOperationException($"QMoE: weights of product {number + 1} [{string.Join(",", codes)}], scales [{string.Join(",", scales ?? System.Array.Empty<long>())}], {bits} bits, '{quant}', block_size {given}: {why}");
        if (codes.Length != 3 || codes.Any(d => d <= 0)) throw Not("three sizes are needed");
        long experts = codes[0], rows = codes[1], wide, count = 1; var b = new PackedExpertKernels.Bank { GlobalAt = perExpert ? 0 : -1, ScaleStep = 1, ScaleKind = 5 };
        long needCodes, needScales = 0, needZeros = 0;
        if (scales != null) b.ScaleKind = scaleType switch { OnnxDataType.FLOAT or 0 => 0, OnnxDataType.FLOAT16 => 1, OnnxDataType.BFLOAT16 => 2, FLOAT8E4M3FN => 3, OnnxDataType.UINT8 => quant == "nvfp4" ? 3 : 4, _ => throw Not($"scales of type {scaleType}") };
        if (quant == "int")
        {
            if (bits is not (2 or 3 or 4 or 8) || scales == null || b.ScaleKind > 2 || perExpert) throw Not("not a form of whole numbers");
            if (prepacked == 1) throw new NotSupportedException("QMoE: weights_prepacked = 1 (a layout of ONNX Runtime's own kernels) is not supported; export the model with weights_prepacked = 0");
            wide = codes[2] * 8 / bits; long block = given > 0 ? given : wide; count = (wide + block - 1) / block; b.Block = (int)block; b.Bits = (int)bits; b.RowBytes = (int)codes[2]; b.Middle = 1 << (int)(bits - 1); b.ScaleRows = (int)rows;
            needCodes = experts * rows * codes[2]; needScales = experts * rows * count;
            if (zeros != null) { b.Zeros = given > 0 ? 1 : 2; b.ZeroBytes = (int)(((given > 0 ? count : rows) * bits + 7) / 8); needZeros = experts * (given > 0 ? rows : 1) * b.ZeroBytes; }
        }
        else if (quant == "fp8")
        {
            wide = codes[2]; b.Kind = 2; b.Bits = 8; b.RowBytes = (int)wide; b.Block = (int)(given > 0 ? given : wide); needCodes = experts * rows * wide; b.ScaleRows = 1;
            if (given > 0 ? scales == null || perExpert : scales != null || !perExpert) throw Not("FP8 has scales a block (block_size) or one an expert");
            if (given > 0) { count = (wide + given - 1) / given; b.ScaleStep = (int)given; b.ScaleRows = (int)((rows + given - 1) / given); needScales = experts * b.ScaleRows * count; }
        }
        else if (quant is "fp4" or "nvfp4" or "wfp4afp8")
        {
            // [experts, K, N / 2]: the results of one value side by side; the shape of the scales tells the sizes
            long block = quant == "nvfp4" ? 16 : 32; if (scales is not { Length: 3 } || given > 0 && given != block) throw Not($"scales [experts, rows, values / {block}] are needed");
            rows = scales[1]; count = scales[2]; wide = count * block; b.Kind = 1; b.Bits = 4; b.Block = (int)block; b.ScaleRows = (int)rows; needScales = experts * rows * count; needCodes = experts * rows * wide / 2;
            b.Turned = prepacked == 1 ? 0 : 1; b.RowBytes = (int)((b.Turned != 0 ? rows : wide) / 2); if (rows % 2 != 0) throw Not("an odd number of rows");
        }
        else throw new NotSupportedException($"QMoE: quant_type '{quant}' is not supported");
        if (zeros != null && needZeros == 0) throw Not("zero points");
        b.Count = (int)count; long Elements(long[] dims) => dims.Aggregate(1L, (a, d) => a * d);
        if (Elements(codes) != needCodes || scales != null && Elements(scales) != needScales || zeros != null && Elements(zeros) != needZeros) throw Not($"{needCodes} bytes of codes, {needScales} scales and {needZeros} bytes of zero points are needed");
        if (wide > int.MaxValue / 8 || experts * rows * Math.Max(1, wide) / 8 * Math.Max(1, b.Bits) > int.MaxValue) throw Not("larger than 2 GB");
        return new Form(b, (int)experts, (int)rows, (int)wide, needCodes, needScales, needZeros);
    }
}

/// <summary>What ONNX Runtime's MoE and QMoE have in common.</summary>
public abstract class ContribExpertsOperator(OperatorRegistry reg)
{
    private const int RowsAtOnce = 256;     // of the activations: bounds the memory of what lies between the products

    /// <summary>One of the products: its weights as floats or packed, results and values of a row, its bias.</summary>
    protected sealed record Projection(Tensor? Weights, PackedExpertKernels.Table? Packed, int Experts, int Rows, int Wide, Tensor? Bias);

    private protected static Projection? Whole(OnnxOpContext ctx, int weights, int bias)
    {
        if (!AttentionParts.Given(ctx, weights)) return null; var w = ctx.Inputs[weights];
        return w.Shape.Length == 3 ? new Projection(w, null, w.Shape[0], w.Shape[1], w.Shape[2], AttentionParts.Given(ctx, bias) ? ctx.Inputs[bias] : null) : throw new InvalidOperationException($"{ctx.OpType}: weights [{string.Join(",", w.Shape)}] of an expert layer");
    }

    private protected void Run(OnnxOpContext ctx, Projection first, Projection second, Projection? beside, PackedExpertKernels.Choice choice, Tensor? bias, Tensor? given)
    {
        Tensor x = ctx.Inputs[0], router = ctx.Inputs[1]; int hidden = x.Shape[^1], rows = x.ElementCount / Math.Max(1, hidden), inner = second.Wide, experts = first.Experts, taken = choice.Taken = ctx.GetInt("k", 1); choice.Experts = experts;
        int fusion = ctx.GetInt("swiglu_fusion"), gated = beside != null ? 3 : first.Rows == inner ? 0 : fusion == 2 ? 2 : 1; string kind = ctx.GetString("activation_type", "relu"); bool swiglu = kind == "swiglu";
        var act = new PackedExpertKernels.Act
        {
            Kind = kind switch { "identity" => 0, "relu" => 1, "gelu" or "geglu" => 2, "silu" => 3, "relu2" => 4, "swiglu" => 5, _ => throw new NotSupportedException($"{ctx.OpType}: activation_type '{kind}' is not supported") },
            Gated = gated, Inner = inner, LimitAfter = ctx.GetInt("swiglu_limit_after_activation"), Alpha = ctx.GetFloat("activation_alpha", 1f), Beta = ctx.GetFloat("activation_beta", 0f), Limit = ctx.GetFloat("swiglu_limit", float.MaxValue),
        };
        if (float.IsPositiveInfinity(act.Limit)) act.Limit = float.MaxValue;
        if (ctx.GetInt("use_sparse_mixer") != 0) throw ContribAttention.Not(ctx, "use_sparse_mixer");
        bool Fits(Projection p, int results, int values) => p.Experts == experts && p.Rows == results && p.Wide == values && (p.Bias == null || p.Bias.ElementCount == experts * results);
        if (router.ElementCount != rows * experts || taken < 1 || taken > experts || !Fits(first, gated is 1 or 2 ? 2 * inner : inner, hidden) || !Fits(second, hidden, inner) || beside != null && !Fits(beside, inner, hidden) || (swiglu || kind == "geglu") && gated == 0 || given != null && given.ElementCount != rows * experts || bias != null && bias.ElementCount != experts)
            throw new InvalidOperationException($"{ctx.OpType}: input [{string.Join(",", x.Shape)}], router [{string.Join(",", router.Shape)}], {taken} of {experts} experts [{first.Rows},{first.Wide}] '{kind}' [{second.Rows},{second.Wide}]");
        OutputShape.Set(ctx, 0, x.Shape); if (rows == 0) return;
        choice.Biased = bias != null ? 1 : 0; choice.Given = given != null ? 1 : 0; choice.Normalized = ctx.GetInt("normalize_routing_weights") != 0 ? 1 : 0;
        var kernels = reg.PackedExperts; int most = Math.Min(rows, RowsAtOnce) * taken; V nothing = AttentionParts.Nothing(reg);
        Tensor names = ctx.Pool.Rent(new[] { most }), weights = ctx.Pool.Rent(new[] { most }), made = ctx.Pool.Rent(new[] { most, first.Rows }), active = ctx.Pool.Rent(new[] { most, inner }), results = ctx.Pool.Rent(new[] { most, hidden });
        var gate = beside == null ? null : ctx.Pool.Rent(new[] { most, inner });
        void Multiply(V input, Projection p, Tensor output, int each, int picks)
        {
            var s = new PackedExpertKernels.Product { Taken = each, Inner = p.Wide, Columns = p.Rows, Bias = p.Bias != null ? 1 : 0 }; V added = p.Bias?.Data ?? nothing;
            if (p.Packed != null) kernels.Multiply(input, p.Packed, names.Data, added, output.Data, picks, s); else kernels.Multiply(input, p.Weights!.Data, names.Data, added, output.Data, picks, s);
        }
        for (int from = 0; from < rows; from += RowsAtOnce)
        {
            int now = Math.Min(RowsAtOnce, rows - from), picks = now * taken; V part = x.Data.SubView(from * hidden, now * hidden), scores = router.Data.SubView(from * experts, now * experts);
            kernels.Choose(scores, bias?.Data ?? nothing, names.Data, now, choice);
            kernels.Weigh(scores, given?.Data.SubView(from * experts, now * experts) ?? nothing, names.Data, weights.Data, now, choice);
            Multiply(part, first, made, taken, picks); if (gate != null) Multiply(part, beside!, gate, taken, picks);
            kernels.Activate(made.Data, gate?.Data ?? nothing, active.Data, picks, act);
            Multiply(active.Data, second, results, 1, picks);
            kernels.Combine(results.Data, weights.Data, ctx.Outputs[0].Data.SubView(from * hidden, now * hidden), now, taken, hidden);
        }
    }
}

/// <summary>ONNX Runtime's MoE: every row of activations goes through the feed forward layers of its k best experts. (The MoE of a GGUF file is <see cref="MoEOperator"/>.)</summary>
public class ContribMoEOperator(OperatorRegistry reg) : ContribExpertsOperator(reg), IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "com.microsoft.MoE";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, Whole(ctx, 2, 3)!, Whole(ctx, 4, 5)!, Whole(ctx, 6, 7), new PackedExpertKernels.Choice { Factor = 1f }, null, null);
}

/// <summary>
/// ONNX Runtime's QMoE: MoE with weights of 2, 3, 4 or 8 bits, FP4 or FP8. Weights of the model stay packed on the device (<see cref="Graph.PackedWeights"/>); computed ones are packed for every run.
/// </summary>
public class QMoEOperator(OperatorRegistry reg) : ContribExpertsOperator(reg), IOnnxOperator
{
    private readonly OperatorRegistry _reg = reg;
    /// <inheritdoc/>
    public string OpType => "QMoE";
    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        string routing = ctx.GetString("routing_type", "softmax"); bool sigmoid = routing == "sigmoid"; var own = AttentionParts.Given(ctx, 14) ? ctx.Inputs[14] : null; bool bias = sigmoid && own is { Shape.Length: 1 };
        if (!sigmoid && routing != "softmax") throw ContribAttention.Not(ctx, $"routing_type '{routing}'");
        Run(ctx, Packed(ctx, 0)!, Packed(ctx, 1)!, Packed(ctx, 2), new PackedExpertKernels.Choice { Sigmoid = sigmoid ? 1 : 0, Factor = ctx.GetFloat("routed_scaling_factor", 1f) }, bias ? own : null, bias ? null : own);
    }

    private Projection? Packed(OnnxOpContext ctx, int number)
    {
        var slots = ExpertForms.Slots[number]; if (!AttentionParts.Given(ctx, slots[0])) return null; var bias = AttentionParts.Given(ctx, slots[1] + 1) ? ctx.Inputs[slots[1] + 1] : null;
        if (_reg.PackedWeights?.Experts(ctx.InputNames[slots[0]]) is { } kept) return new Projection(null, kept, kept.Experts, kept.Rows, kept.Wide, bias);
        Tensor? Part(int i) => slots[i] >= 0 && AttentionParts.Given(ctx, slots[i]) ? ctx.Inputs[slots[i]] : null; long[]? Shape(Tensor? t) => t?.Shape.Select(d => (long)d).ToArray();
        Tensor codes = Part(0)!; Tensor? scales = Part(1), zeros = Part(2), each = Part(3); int type = scales == null ? 0 : ctx.TypeOf(slots[1]);
        var form = ExpertForms.Of(name => ctx.Attributes.GetValueOrDefault(name), number, Shape(codes)!, Shape(scales), type, Shape(zeros), each != null); var b = form.Bank;
        // values are floats here, whatever they were in the file: whole numbers become bytes again, the others stay what they are
        bool bytes = b.Kind != 2, scaleBytes = scales != null && type == OnnxDataType.UINT8; if (!bytes) { b.Kind = 3; b.RowBytes = 4 * form.Wide; } if (scales != null && !scaleBytes) b.ScaleKind = 0;
        int words = 0; int Place(long count, bool packed) { int at = words; words = checked(words + (int)(((packed ? (count + 3) / 4 : count) + 64) / 64 * 64)); return at; }      // on borders that every backend can bind
        int codesAt = Place(form.Codes, bytes), scalesAt = scales == null ? 0 : Place(form.Scales, scaleBytes), zerosAt = zeros == null ? 0 : Place(form.Zeros, true), eachAt = each == null ? 0 : Place(form.Experts, false);
        var all = ctx.Pool.Rent(new[] { words }); b.ScaleAt = 4 * scalesAt; b.ZeroAt = 4 * zerosAt; if (each != null) b.GlobalAt = 4 * eachAt;
        void Put(Tensor? part, int at, bool packed)
        {
            if (part == null) return; int count = part.ElementCount;
            if (packed) _reg.PackedExperts.Pack(part.Data.SubView(0, count), all.Data.SubView(at, (count + 3) / 4).Cast<float, int>(), count); else all.Data.SubView(at, count).CopyFrom(part.Data.SubView(0, count));
        }
        Put(codes, codesAt, bytes); Put(scales, scalesAt, scaleBytes); Put(zeros, zerosAt, true); Put(each, eachAt, false);
        return new Projection(null, new PackedExpertKernels.Table { Bytes = all.Data.Cast<float, byte>(), Layout = b, Experts = form.Experts, Rows = form.Rows, Wide = form.Wide }, form.Experts, form.Rows, form.Wide, bias);
    }
}
