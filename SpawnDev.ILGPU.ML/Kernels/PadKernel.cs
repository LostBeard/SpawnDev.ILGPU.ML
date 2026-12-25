using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Pads or crops a tensor on the device, one thread per output element.</summary>
public class PadKernel(Accelerator accelerator) : IDisposable
{
    // params: [rank, mode, offset of the cropped input], then for each dimension: its length (cropped), the padding before it, the input's stride, the output's stride
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, float>? _pad;
    private ContentParamBuffers<int>? _params;

    /// <summary>
    /// <paramref name="pads"/>: what is added before each dimension, then what is added after each; negative amounts are cut off first. <paramref name="mode"/>: 0 = the constant, 1 = the edge,
    /// 2 = reflected (the edge itself is not repeated), 3 = wrapped around, 4 = reflected with the edge repeated.
    /// </summary>
    public void Forward(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int[] inputShape, int[] pads, int mode = 0, float constantValue = 0f)
    {
        int rank = inputShape.Length, count = 1, stride = 1, offset = 0;
        if (pads.Length != 2 * rank) throw new ArgumentException($"{pads.Length} amounts for {rank} dimensions", nameof(pads));
        var p = new int[3 + 4 * rank];
        for (int d = rank - 1; d >= 0; d--)
        {
            int cutBefore = Math.Max(0, -pads[d]), length = Math.Max(0, inputShape[d] - cutBefore - Math.Max(0, -pads[rank + d]));
            p[3 + 4 * d] = length; p[4 + 4 * d] = Math.Max(0, pads[d]); p[5 + 4 * d] = stride; p[6 + 4 * d] = count;
            offset += cutBefore * stride; stride *= inputShape[d];
            int result = inputShape[d] + pads[d] + pads[rank + d];
            if (result < 0) throw new ArgumentException($"Pad: {-pads[d]} and {-pads[rank + d]} elements cut off a dimension of {inputShape[d]}", nameof(pads));
            if (length == 0 && result > 0 && mode != 0) throw new ArgumentException($"Pad: nothing is left of dimension {d} to pad with", nameof(pads));
            count *= result;
        }
        if (count == 0) return;
        p[0] = rank; p[1] = mode; p[2] = offset;
        var view = Graph.GraphExecutor.UseCaptureParamSlots ? CaptureParamArena.Shared(accelerator).RentStableSlot(p) : (_params ??= new(accelerator)).Get(p);
        (_pad ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, float>(PadImpl))(count, input, output, view, constantValue);
    }

    private static void PadImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p, float constantValue)
    {
        int rank = p[0], mode = p[1], from = p[2], rest = i, outside = 0;
        for (int d = 0; d < rank; d++)
        {
            int length = p[3 + 4 * d], stride = p[6 + 4 * d], at = rest / stride;
            rest -= at * stride; at -= p[4 + 4 * d];
            if (at < 0 || at >= length)
            {
                if (mode == 0) { outside = 1; at = 0; }
                else if (mode == 1) at = at < 0 ? 0 : length - 1;
                else
                {
                    // reflected: there and back again is one period
                    int period = mode == 3 ? length : mode == 4 ? 2 * length : IntrinsicMath.Max(1, 2 * (length - 1));
                    at %= period; if (at < 0) at += period;
                    if (at >= length) at = mode == 4 ? period - 1 - at : period - at;
                }
            }
            from += at * p[5 + 4 * d];
        }
        output[i] = outside != 0 ? constantValue : input[from];
    }

    /// <summary>Frees the parameters.</summary>
    public void Dispose() { _params?.Dispose(); _params = null; }
}
