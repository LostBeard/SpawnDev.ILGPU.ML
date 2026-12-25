using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// What each element along one axis of an output is made of: <see cref="Weights"/> [output, taps] times the input elements from <see cref="First"/> on. A place before the first or behind the last
/// input element stands for that element. <see cref="Outside"/> as the first place: the element is a constant.
/// </summary>
internal sealed record ResampleTaps(int In, int Out, int[] First, float[] Weights)
{
    /// <summary>As <see cref="First"/>: this output element lies outside of the input.</summary>
    internal const int Outside = int.MinValue;
    /// <summary>Input elements per output element.</summary>
    internal int Taps => Out == 0 ? 0 : Weights.Length / Out;
}

/// <summary>Changes the length of one axis: every output element is a weighted sum of neighbours along it. One thread per output element.</summary>
public class ResampleKernel(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Shape>? _along;
    private ContentParamBuffers<int>? _first;
    private ContentParamBuffers<float>? _weights;

    /// <summary>The lengths of a pass. Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct Shape
    {
        /// <summary>Values behind the axis; its length before and after; input elements per output element.</summary>
        public int After, In, Out, Taps;
        /// <summary>The value outside of the input.</summary>
        public float Outside;
    }

    /// <summary>[before, taps.In, after] -&gt; [before, taps.Out, after]; <paramref name="outside"/> is the value of elements outside of the input.</summary>
    internal void Along(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int before, int after, ResampleTaps taps, float outside = 0f)
    {
        int count = checked(before * taps.Out * after);
        if (count == 0) return;
        bool recorded = Graph.GraphExecutor.UseCaptureParamSlots;
        var first = recorded ? CaptureParamArena.Shared(accelerator).RentStableSlot(taps.First) : (_first ??= new(accelerator)).Get(taps.First);
        var weights = recorded ? CaptureParamArena.Shared(accelerator).RentStableSlotFloat(taps.Weights) : (_weights ??= new(accelerator)).Get(taps.Weights);
        (_along ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Shape>(AlongImpl))
            (count, input, output, first, weights, new Shape { After = after, In = taps.In, Out = taps.Out, Taps = taps.Taps, Outside = outside });
    }

    private static void AlongImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> first, ArrayView1D<float, Stride1D.Dense> weights, Shape s)
    {
        int line = i / s.After, to = line % s.Out, start = line / s.Out * s.In, from = first[to];
        float sum = 0f;
        if (from == ResampleTaps.Outside) sum = s.Outside;
        else
            for (int t = 0; t < s.Taps; t++)
                sum += weights[to * s.Taps + t] * input[(start + IntrinsicMath.Clamp(from + t, 0, s.In - 1)) * s.After + i % s.After];
        output[i] = sum;
    }

    /// <summary>Frees the tables.</summary>
    public void Dispose() { _first?.Dispose(); _weights?.Dispose(); }
}
