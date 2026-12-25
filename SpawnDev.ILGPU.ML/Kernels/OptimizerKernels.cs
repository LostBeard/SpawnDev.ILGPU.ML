using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>The steps of gradient descent with momentum, Adagrad and Adam as ONNX's training operators define them, one value a thread.</summary>
public class OptimizerKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Rule>? _moment, _slide, _adapt;

    /// <summary>The numbers of a step. Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct Rule
    {
        /// <summary>The share of the value itself that is added to its gradient.</summary>
        public float Decay;
        /// <summary>A moment is Keep times the old one plus Gain times the gradient, or (Square) its square.</summary>
        public float Keep, Gain;
        /// <summary>1: the square of the gradient.</summary>
        public int Square;
        /// <summary>The learning rate; what is added to the root of the second moment; what the new value is multiplied by.</summary>
        public float Rate, Epsilon, Final;
    }

    /// <summary>next = the moment <paramref name="old"/> with the gradient of <paramref name="x"/> added.</summary>
    internal void Moment(ArrayView1D<float, Stride1D.Dense> old, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> gradient, ArrayView1D<float, Stride1D.Dense> next, int count, Rule rule)
        => (_moment ??= Load(MomentImpl))(count, old, x, gradient, next, rule);

    /// <summary>next = x - Rate * (Keep * moment + Gain * gradient).</summary>
    internal void Slide(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> moment, ArrayView1D<float, Stride1D.Dense> gradient, ArrayView1D<float, Stride1D.Dense> next, int count, Rule rule)
        => (_slide ??= Load(SlideImpl))(count, x, moment, gradient, next, rule);

    /// <summary>next = Final * (x - Rate * (direction + Decay * x) / (sqrt(second) + Epsilon)).</summary>
    internal void Adapt(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> direction, ArrayView1D<float, Stride1D.Dense> second, ArrayView1D<float, Stride1D.Dense> next, int count, Rule rule)
        => (_adapt ??= Load(AdaptImpl))(count, x, direction, second, next, rule);

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Rule> Load(
        Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Rule> kernel)
        => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Rule>(kernel);

    private static void MomentImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> old, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> gradient, ArrayView1D<float, Stride1D.Dense> next, Rule rule)
    {
        float g = rule.Decay * x[i] + gradient[i];
        next[i] = rule.Keep * old[i] + rule.Gain * (rule.Square != 0 ? g * g : g);
    }

    private static void SlideImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> moment, ArrayView1D<float, Stride1D.Dense> gradient, ArrayView1D<float, Stride1D.Dense> next, Rule rule)
        => next[i] = x[i] - rule.Rate * (rule.Keep * moment[i] + rule.Gain * (rule.Decay * x[i] + gradient[i]));

    private static void AdaptImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> direction, ArrayView1D<float, Stride1D.Dense> second, ArrayView1D<float, Stride1D.Dense> next, Rule rule)
        => next[i] = rule.Final * (x[i] - rule.Rate * ((direction[i] + rule.Decay * x[i]) / (MathF.Sqrt(second[i]) + rule.Epsilon)));

    /// <summary>Nothing to free: the kernels belong to the accelerator.</summary>
    public void Dispose() { }
}
