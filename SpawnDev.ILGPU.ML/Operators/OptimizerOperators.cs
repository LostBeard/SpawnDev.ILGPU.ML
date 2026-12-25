using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX's training operators: inputs R (learning rate), T (steps done), then n tensors, their n gradients and one or two moments each; outputs the n new tensors and their new moments.
/// </summary>
public abstract class OptimizerOperator(OperatorRegistry reg, int moments) : IOnnxOperator
{
    /// <summary>The registry whose kernels run the step.</summary>
    protected OperatorRegistry Registry => reg;

    /// <inheritdoc/>
    public abstract string OpType { get; }

    private int Tensors(int inputs) => (inputs - 2) % (2 + moments) == 0 && inputs > 2 ? (inputs - 2) / (2 + moments) : throw new InvalidOperationException($"{OpType}: {inputs} inputs");

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int n = Tensors(inputs.Length);
        return Enumerable.Range(0, n * (1 + moments)).Select(i => inputs[2 + i % n]).ToArray();
    }

    private static readonly (int, string)[] Wanted = { (0, "R"), (1, "T") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted));

    private void Run(OnnxOpContext ctx, float[]?[] values)
    {
        float rate = (values[0] ?? throw new InvalidOperationException($"{OpType} needs a learning rate"))[0]; double steps = values[1]?[0] ?? 0; int n = Tensors(ctx.Inputs.Length);
        for (int i = 0; i < n; i++)
        {
            var x = ctx.Inputs[2 + i]; int count = x.ElementCount;
            // a moment that nobody reads is still needed for the step
            var next = new Tensor[moments];
            for (int m = 0; m < moments; m++) next[m] = ctx.Wants(n * (1 + m) + i) ? ctx.Outputs[n * (1 + m) + i] : ctx.Pool.Rent(x.Shape);
            if (count > 0) Step(ctx, rate, steps, x, ctx.Inputs[2 + n + i], Enumerable.Range(2, moments).Select(m => ctx.Inputs[2 + n * m + i]).ToArray(), ctx.Outputs[i], next, count);
        }
    }

    /// <summary>One tensor: its gradient and moments, its new value and new moments.</summary>
    protected abstract void Step(OnnxOpContext ctx, float rate, double steps, Tensor x, Tensor gradient, Tensor[] old, Tensor result, Tensor[] next, int count);
}

/// <summary>ONNX Momentum: stochastic gradient descent with momentum, plain or Nesterov's.</summary>
public class MomentumOperator(OperatorRegistry reg) : OptimizerOperator(reg, 1)
{
    /// <inheritdoc/>
    public override string OpType => "Momentum";

    /// <inheritdoc/>
    protected override void Step(OnnxOpContext ctx, float rate, double steps, Tensor x, Tensor gradient, Tensor[] old, Tensor result, Tensor[] next, int count)
    {
        float alpha = ctx.GetFloat("alpha"), decay = ctx.GetFloat("norm_coefficient"); string mode = ctx.GetString("mode", "standard");
        if (mode is not ("standard" or "nesterov")) throw new NotSupportedException($"Momentum: mode '{mode}'");
        Registry.Optimizer.Moment(old[0].Data, x.Data, gradient.Data, next[0].Data, count, new OptimizerKernels.Rule { Decay = decay, Keep = alpha, Gain = steps > 0 ? ctx.GetFloat("beta") : 1f });
        bool plain = mode == "standard";
        Registry.Optimizer.Slide(x.Data, next[0].Data, gradient.Data, result.Data, count, new OptimizerKernels.Rule { Decay = decay, Keep = plain ? 1f : alpha, Gain = plain ? 0f : 1f, Rate = rate });
    }
}

/// <summary>ONNX Adagrad.</summary>
public class AdagradOperator(OperatorRegistry reg) : OptimizerOperator(reg, 1)
{
    /// <inheritdoc/>
    public override string OpType => "Adagrad";

    /// <inheritdoc/>
    protected override void Step(OnnxOpContext ctx, float rate, double steps, Tensor x, Tensor gradient, Tensor[] old, Tensor result, Tensor[] next, int count)
    {
        float decay = ctx.GetFloat("norm_coefficient");
        Registry.Optimizer.Moment(old[0].Data, x.Data, gradient.Data, next[0].Data, count, new OptimizerKernels.Rule { Decay = decay, Keep = 1f, Gain = 1f, Square = 1 });
        Registry.Optimizer.Adapt(x.Data, gradient.Data, next[0].Data, result.Data, count, new OptimizerKernels.Rule
        {
            Decay = decay, Rate = (float)(rate / (1 + steps * ctx.GetFloat("decay_factor"))), Epsilon = ctx.GetFloat("epsilon", 1e-6f), Final = 1f,
        });
    }
}

/// <summary>ONNX Adam.</summary>
public class AdamOperator(OperatorRegistry reg) : OptimizerOperator(reg, 2)
{
    /// <inheritdoc/>
    public override string OpType => "Adam";

    /// <inheritdoc/>
    protected override void Step(OnnxOpContext ctx, float rate, double steps, Tensor x, Tensor gradient, Tensor[] old, Tensor result, Tensor[] next, int count)
    {
        float alpha = ctx.GetFloat("alpha", 0.9f), beta = ctx.GetFloat("beta", 0.999f), decay = ctx.GetFloat("norm_coefficient");
        Registry.Optimizer.Moment(old[0].Data, x.Data, gradient.Data, next[0].Data, count, new OptimizerKernels.Rule { Decay = decay, Keep = alpha, Gain = 1f - alpha });
        Registry.Optimizer.Moment(old[1].Data, x.Data, gradient.Data, next[1].Data, count, new OptimizerKernels.Rule { Decay = decay, Keep = beta, Gain = 1f - beta, Square = 1 });
        double corrected = steps > 0 ? rate * Math.Sqrt(1 - Math.Pow(beta, steps)) / (1 - Math.Pow(alpha, steps)) : rate;
        Registry.Optimizer.Adapt(x.Data, next[0].Data, next[1].Data, result.Data, count, new OptimizerKernels.Rule { Rate = (float)corrected, Epsilon = ctx.GetFloat("epsilon", 1e-6f), Final = 1f - ctx.GetFloat("norm_coefficient_post") });
    }
}
