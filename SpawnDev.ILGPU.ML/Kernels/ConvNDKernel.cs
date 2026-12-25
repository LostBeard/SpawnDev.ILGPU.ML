using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>A convolution over one to three spatial dimensions, each with its own stride, dilation and padding, in groups. One and two dimensions have faster kernels: this is the one for volumes and films.</summary>
public class ConvNDKernel(Accelerator accelerator) : IDisposable
{
    // params: [0]=input channels per group [1]=output channels per group [2]=output channels, then six numbers for each of the three dimensions (missing ones in front, of length 1)
    private const int First = 3, PerAxis = 6;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _kernel;
    private ContentParamBuffers<int>? _params;

    /// <summary>output [batch, outChannels, outSize] from input [batch, inChannels, inSize] and weight [outChannels, inChannels / groups, kernel]; <paramref name="before"/> is the padding before each dimension.</summary>
    internal void Forward(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int batch, int inChannels, int outChannels, int groups, int[] inSize, int[] outSize, int[] kernel, int[] strides, int[] dilations, int[] before)
    {
        int rank = inSize.Length, count = checked(batch * outChannels);
        if (rank is < 1 or > 3) throw new NotSupportedException($"Conv over {rank} spatial dimensions: there are one to three");
        var p = new int[First + 3 * PerAxis]; p[0] = inChannels / groups; p[1] = outChannels / groups; p[2] = outChannels;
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

    // The elements of the kernel that lie inside the input at one output place: the first, the end, and the input place of the kernel's first element
    private struct Taps { public int From, To, Start; }

    private static Taps Along(int o, int at, ArrayView1D<int, Stride1D.Dense> p)
    {
        int size = p[at], kernel = p[at + 2], dilation = p[at + 4], start = o * p[at + 3] - p[at + 5]; Taps taps; taps.Start = start; taps.From = 0; taps.To = 0;
        if (start < 0) taps.From = (dilation - 1 - start) / dilation;
        if (start < size) taps.To = IntrinsicMath.Min(kernel, (size - 1 - start) / dilation + 1);
        return taps;
    }

    private static void Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int outZ = p[First + 1], outY = p[First + PerAxis + 1], outX = p[First + 2 * PerAxis + 1], inZ = p[First], inY = p[First + PerAxis], inX = p[First + 2 * PerAxis];
        int kernelZ = p[First + 2], kernelY = p[First + PerAxis + 2], kernelX = p[First + 2 * PerAxis + 2], apartZ = p[First + 4], apartY = p[First + PerAxis + 4], apartX = p[First + 2 * PerAxis + 4];
        int row = i / outX, slice = row / outY, plane = slice / outZ, x = i - row * outX, y = row - slice * outY, z = slice - plane * outZ, picture = plane / p[2], channel = plane - picture * p[2], group = channel / p[1], channels = p[0];
        var tx = Along(x, First + 2 * PerAxis, p); var ty = Along(y, First + PerAxis, p); var tz = Along(z, First, p);
        int from = (picture * (p[2] / p[1]) + group) * channels; float sum = bias[channel];
        for (int c = 0; c < channels; c++)
            for (int a = tz.From; a < tz.To; a++)
                for (int b = ty.From; b < ty.To; b++)
                {
                    int rowIn = (((from + c) * inZ + tz.Start + a * apartZ) * inY + ty.Start + b * apartY) * inX + tx.Start, rowKernel = (((channel * channels + c) * kernelZ + a) * kernelY + b) * kernelX;
                    for (int d = tx.From; d < tx.To; d++) sum = float.MultiplyAddEstimate(input[rowIn + d * apartX], weight[rowKernel + d], sum);
                }
        output[i] = sum;
    }

    /// <summary>Frees the parameters.</summary>
    public void Dispose() => _params?.Dispose();
}
