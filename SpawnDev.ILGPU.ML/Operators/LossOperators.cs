using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX's losses for class indices. The scores are [N, C, D1, D2, ...], the targets [N, D1, D2, ...]; each class can have a weight, and a target equal to <c>ignore_index</c> has none. The mean is
/// the weighted one: divided by the weights of the targets, not by their number.
/// </summary>
public abstract class ClassLossOperator : IOnnxOperator
{
    private readonly OperatorRegistry _reg;
    private readonly bool _softmax;
    internal ClassLossOperator(OperatorRegistry reg, string opType, bool softmax) => (_reg, OpType, _softmax) = (reg, opType, softmax);

    /// <inheritdoc/>
    public string OpType { get; }
    /// <inheritdoc/>
    public bool LeavesOutUnnamedOutputs => true;

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // a loss for each target, or one: [1], the form a single value has here
        var loss = attrs.TryGetValue("reduction", out var r) && r?.ToString() == "none" ? inputs[0].Where((_, i) => i != 1).ToArray() : new[] { 1 };
        return _softmax ? new[] { loss, inputs[0] } : new[] { loss };
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _losses;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _weights;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _quotient;

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var scores = ctx.Inputs[0]; var shape = scores.Shape;
        if (shape.Length < 2) throw new InvalidOperationException($"{OpType}: scores of the shape [{string.Join(",", shape)}]; the classes are their second dimension");
        var weight = ctx.Inputs.Length > 2 && ctx.Inputs[2]?.ElementCount > 0 ? ctx.Inputs[2] : null;
        string reduction = ctx.GetString("reduction", "mean");
        if (reduction is not ("none" or "mean" or "sum")) throw new NotSupportedException($"{OpType}: reduction '{reduction}'");
        // without the attribute nothing is ignored
        int ignore = ctx.GetInt("ignore_index", int.MinValue), N = shape[0], C = shape[1], inner = 1;
        for (int i = 2; i < shape.Length; i++) inner *= shape[i];
        int targets = N * inner;
        if (targets == 0) return;
        if (_softmax && inner == 1 && weight == null)     // a language model's loss: the log-sum-exp of each row instead of all log-probabilities
        {
            var stats = ctx.Pool.Rent(new[] { 1 + N }, "_ce_loss_stats");
            _reg.Backward.SoftmaxCrossEntropyLoss(scores.Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data, ctx.Wants(1) ? ctx.Outputs[1].Data : null, stats.Data, N, C, ignore, reduction switch { "none" => 0, "mean" => 1, _ => 2 });
            ctx.Pool.Return(stats);
            return;
        }

        var logProbabilities = scores;
        if (_softmax)
        {
            logProbabilities = ctx.Wants(1) ? ctx.Outputs[1] : ctx.Pool.Rent(shape, "_loss_log_probabilities");
            _reg.Resolve("LogSoftmax").Execute(new OnnxOpContext { Inputs = new[] { scores }, Outputs = new[] { logProbabilities }, Attributes = new() { ["axis"] = 1L }, Pool = ctx.Pool, InputNames = new[] { "scores" } });
        }
        var one = weight == null ? ctx.Pool.Rent(new[] { 1 }, "_loss_no_weights") : null;       // a kernel binds a buffer for every view
        var weights = (weight ?? one!).Data; int classes = weight == null ? 0 : C;
        var losses = reduction == "none" ? ctx.Outputs[0] : ctx.Pool.Rent(new[] { targets }, "_losses");
        (_losses ??= _reg.Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(LossImpl))
            (targets, logProbabilities.Data, ctx.Inputs[1].Data, weights, losses.Data, C, inner, classes, ignore);
        if (reduction == "sum") _reg.Reductions.ReduceSum(losses.Data, ctx.Outputs[0].Data, 1, targets, 1);
        else if (reduction == "mean")
        {
            var shares = ctx.Pool.Rent(new[] { targets }, "_loss_shares"); var sum = ctx.Pool.Rent(new[] { 1 }, "_loss_sum"); var share = ctx.Pool.Rent(new[] { 1 }, "_loss_share");
            (_weights ??= _reg.Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(WeightImpl))
                (targets, ctx.Inputs[1].Data, weights, shares.Data, C, classes, ignore);
            _reg.Reductions.ReduceSum(losses.Data, sum.Data, 1, targets, 1);
            _reg.Reductions.ReduceSum(shares.Data, share.Data, 1, targets, 1);
            (_quotient ??= _reg.Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(QuotientImpl))(1, sum.Data, share.Data, ctx.Outputs[0].Data);
            ctx.Pool.Return(shares); ctx.Pool.Return(sum); ctx.Pool.Return(share);
        }
        if (reduction != "none") ctx.Pool.Return(losses);
        if (one != null) ctx.Pool.Return(one);
        if (_softmax && !ctx.Wants(1)) ctx.Pool.Return(logProbabilities);
    }

    /// <summary>What a target counts: its class's weight, 1 without weights, 0 when it is ignored or no class.</summary>
    private static float WeightOf(int target, ArrayView1D<float, Stride1D.Dense> weight, int C, int classes, int ignore)
        => target == ignore || target < 0 || target >= C ? 0f : classes > 0 ? weight[target] : 1f;

    private static void LossImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> logProbability, ArrayView1D<float, Stride1D.Dense> targets, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> losses,
        int C, int inner, int classes, int ignore)
    {
        int target = (int)targets[i], n = i / inner, d = i - n * inner; float w = WeightOf(target, weight, C, classes, ignore);
        losses[i] = w == 0f ? 0f : -w * logProbability[(n * C + target) * inner + d];
    }

    private static void WeightImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> targets, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> shares, int C, int classes, int ignore)
        => shares[i] = WeightOf((int)targets[i], weight, C, classes, ignore);

    private static void QuotientImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output) => output[i] = a[i] / b[i];
}

/// <summary>ONNX NegativeLogLikelihoodLoss: the scores are log-probabilities.</summary>
public class NegativeLogLikelihoodLossOperator(OperatorRegistry reg) : ClassLossOperator(reg, "NegativeLogLikelihoodLoss", false);
/// <summary>ONNX SoftmaxCrossEntropyLoss: the scores become log-probabilities first, which are its second output.</summary>
public class SoftmaxCrossEntropyLossOperator(OperatorRegistry reg) : ClassLossOperator(reg, "SoftmaxCrossEntropyLoss", true);
