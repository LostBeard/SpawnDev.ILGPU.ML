using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// A transposed convolution over one to three spatial dimensions, each with its own stride, dilation and padding, in groups. The common cases have faster kernels: <see cref="ConvTranspose1DKernel"/>
/// and <see cref="ConvTranspose2DKernel"/>. One thread per output element gathers the input elements that reach it.
/// </summary>
public class ConvTransposeNDKernel(Accelerator accelerator) : IDisposable
{
    // params: [0]=input channels per group [1]=output channels per group [2]=output channels, then six numbers for each of the three dimensions (missing ones in front, of length 1)
    private const int First = 3, PerAxis = 6;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _kernel;
    private ContentParamBuffers<int>? _params;

    /// <summary>
    /// output [batch, outChannels, outSize] from input [batch, inChannels, inSize] and weight [inChannels, outChannels / groups, kernel]; <paramref name="before"/> is the padding before each
    /// dimension, what stands behind follows from <paramref name="outSize"/>.
    /// </summary>
    internal void Forward(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int batch, int inChannels, int outChannels, int groups, int[] inSize, int[] outSize, int[] kernel, int[] strides, int[] dilations, int[] before)
    {
        int rank = inSize.Length, count = checked(batch * outChannels);
        if (rank is < 1 or > 3) throw new NotSupportedException($"ConvTranspose over {rank} spatial dimensions: there are one to three");
        var p = new int[First + 3 * PerAxis];
        p[0] = inChannels / groups; p[1] = outChannels / groups; p[2] = outChannels;
        for (int axis = 0; axis < 3; axis++)
        {
            int d = axis - (3 - rank), at = First + axis * PerAxis;
            (p[at], p[at + 1], p[at + 2], p[at + 3], p[at + 4], p[at + 5]) = d < 0 ? (1, 1, 1, 1, 1, 0) : (inSize[d], outSize[d], kernel[d], strides[d], dilations[d], before[d]);
            count = checked(count * p[at + 1]);
        }
        if (count == 0) return;
        var view = Graph.GraphExecutor.UseCaptureParamSlots ? CaptureParamArena.Shared(accelerator).RentStableSlot(p) : (_params ??= new(accelerator)).Get(p);
        (_kernel ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(Impl))
            (count, input, weight, bias, output, view);
    }

    // The pairs of an input element and a kernel element that meet at an output element: the first pair, their number, and the step to the next (the input goes back, the kernel forward)
    private struct Taps { public int Input, Kernel, Count, InputStep, KernelStep; }

    private static Taps Along(int o, int at, ArrayView1D<int, Stride1D.Dense> p)
    {
        int inSize = p[at], kernel = p[at + 2], stride = p[at + 3], dilation = p[at + 4], place = o + p[at + 5];
        int i = IntrinsicMath.Min(IntrinsicMath.Max(place, 0) / stride, inSize - 1), k = place - i * stride;
        // i * stride + k * dilation = place has a solution every (dilation / divisor) input elements
        for (int t = 1; t < dilation && k % dilation != 0; t++) { i--; k += stride; }
        int a = stride, b = dilation;
        while (b != 0) { int rest = a % b; a = b; b = rest; }
        Taps taps; taps.Input = i; taps.Kernel = k / dilation; taps.InputStep = dilation / a; taps.KernelStep = stride / a;
        taps.Count = i < 0 || k < 0 || k % dilation != 0 || taps.Kernel >= kernel ? 0 : IntrinsicMath.Min(i / taps.InputStep, (kernel - 1 - taps.Kernel) / taps.KernelStep) + 1;
        return taps;
    }

    private static void Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int outZ = p[First + 1], outY = p[First + PerAxis + 1], outX = p[First + 2 * PerAxis + 1];
        int inY = p[First + PerAxis], inX = p[First + 2 * PerAxis], inZ = p[First], kernelY = p[First + PerAxis + 2], kernelX = p[First + 2 * PerAxis + 2], kernelZ = p[First + 2];
        int x = i % outX, y = i / outX % outY, z = i / outX / outY % outZ, plane = i / outX / outY / outZ, channel = plane % p[2], group = channel / p[1];
        var tx = Along(x, First + 2 * PerAxis, p); var ty = Along(y, First + PerAxis, p); var tz = Along(z, First, p);
        int inChannels = p[0], ofPicture = plane / p[2] * (p[2] / p[1]) * inChannels;
        float sum = bias[channel];
        for (int c = 0; c < inChannels; c++)
        {
            int from = ofPicture + group * inChannels + c, by = (group * inChannels + c) * p[1] + channel % p[1];
            for (int a = 0; a < tz.Count; a++)
                for (int b = 0; b < ty.Count; b++)
                {
                    int rowIn = ((from * inZ + tz.Input - a * tz.InputStep) * inY + ty.Input - b * ty.InputStep) * inX + tx.Input;
                    int rowKernel = ((by * kernelZ + tz.Kernel + a * tz.KernelStep) * kernelY + ty.Kernel + b * ty.KernelStep) * kernelX + tx.Kernel;
                    for (int d = 0; d < tx.Count; d++) sum += input[rowIn - d * tx.InputStep] * weight[rowKernel + d * tx.KernelStep];
                }
        }
        output[i] = sum;
    }

    /// <summary>Frees the parameters.</summary>
    public void Dispose() => _params?.Dispose();
}
