using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Discrete Fourier transforms and the sum of overlapping blocks (Col2Im), one thread per output value.</summary>
public class SignalKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, DftShape>? _dft;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, StftShape>? _stft;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, BlockShape>? _blocks;
    private ContentParamBuffers<int>? _tables;

    /// <summary>A transform along one axis. Public, as the two below, because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct DftShape
    {
        /// <summary>Input values along the axis and those of them that are read; the transform's length; output values along the axis; values behind the axis; numbers per input and output value (1 real, 2 complex).</summary>
        public int Samples, Read, Length, Bins, Inner, Parts, OutParts;
        /// <summary>1: the input is the first half of a spectrum whose other half mirrors it.</summary>
        public int Half;
        /// <summary>The angle from one step to the next, with its sign, and the factor of the result.</summary>
        public float Step, Scale;
    }

    /// <summary>Transforms of overlapping frames.</summary>
    public struct StftShape
    {
        /// <summary>Samples of a signal; from frame to frame; samples of a frame; output values of a frame; frames; numbers per sample; values of the window, 0 = none.</summary>
        public int Samples, Hop, Length, Bins, Frames, Parts, Window;
    }

    /// <summary>Blocks laid into a picture.</summary>
    public struct BlockShape
    {
        /// <summary>Axes; channels; elements of a block; blocks; elements of the picture.</summary>
        public int Rank, Channels, Elements, Blocks, Places;
    }

    /// <summary>
    /// input [before, samples, inner, parts] -&gt; output [before, bins, inner, 1 or 2], transformed over <paramref name="length"/> samples: missing ones are 0, further ones are not read.
    /// <paramref name="half"/> (inverse only): the input is the first half of the spectrum of a real signal, which is the output.
    /// </summary>
    internal void Dft(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int before, int samples, int inner, int parts, int length, int bins, bool inverse, bool half)
    {
        int outParts = half ? 1 : 2, count = checked(before * bins * inner * outParts);
        if (count == 0) return;
        var shape = new DftShape
        {
            Samples = samples, Read = Math.Min(samples, half ? length / 2 + 1 : length), Length = length, Bins = bins, Inner = inner, Parts = parts, OutParts = outParts, Half = half ? 1 : 0,
            Step = (float)((inverse ? 2 : -2) * Math.PI / length), Scale = inverse ? (float)(1.0 / length) : 1f,
        };
        (_dft ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, DftShape>(DftImpl))(count, input, output, shape);
    }

    /// <summary>signal [batch, samples, parts] -&gt; output [batch, frames, bins, 2]; <paramref name="window"/> is any buffer when the shape says there is none.</summary>
    internal void Stft(ArrayView1D<float, Stride1D.Dense> signal, ArrayView1D<float, Stride1D.Dense> window, ArrayView1D<float, Stride1D.Dense> output, int batch, StftShape shape)
    {
        int count = checked(batch * shape.Frames * shape.Bins * 2);
        if (count == 0) return;
        (_stft ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, StftShape>(StftImpl))
            (count, signal, window, output, shape);
    }

    /// <summary>
    /// output [images, channels, picture] = the sum of what the blocks of input [images, channels * elements, blocks] hold for each place. <paramref name="table"/>, from the last axis to the first:
    /// the picture's length, the block's, stride, dilation, padding before, blocks.
    /// </summary>
    internal void SumOfBlocks(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, BlockShape shape, int[] table)
    {
        if (count == 0) return;
        var view = Graph.GraphExecutor.UseCaptureParamSlots ? CaptureParamArena.Shared(accelerator).RentStableSlot(table) : (_tables ??= new(accelerator)).Get(table);
        (_blocks ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, BlockShape>(BlocksImpl))
            (count, input, output, view, shape);
    }

    private static void DftImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, DftShape s)
    {
        int part = i % s.OutParts, rest = i / s.OutParts, inner = rest % s.Inner;
        rest /= s.Inner;
        int bin = rest % s.Bins, start = rest / s.Bins * s.Samples, turn = 0;
        float sum = 0f;
        for (int n = 0; n < s.Read; n++)
        {
            int at = ((start + n) * s.Inner + inner) * s.Parts;
            float re = input[at], im = 0f;
            if (s.Parts == 2) im = input[at + 1];
            if (s.Half != 0)
            {
                // every value but the first and, of an even length, the middle one stands for its mirror image as well; those two are real
                if (n == 0 || 2 * n == s.Length) im = 0f;
                else { re *= 2f; im *= 2f; }
            }
            // turn = bin * n modulo the length, counted up, so that the angle is as exact at the end of a long signal as at its start; between minus and plus half a turn
            float angle = (2 * turn > s.Length ? turn - s.Length : turn) * s.Step, c = MathF.Cos(angle), d = MathF.Sin(angle);
            sum += part == 0 ? re * c - im * d : re * d + im * c;
            turn += bin;
            if (turn >= s.Length) turn -= s.Length;
        }
        output[i] = sum * s.Scale;
    }

    private static void StftImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> signal, ArrayView1D<float, Stride1D.Dense> window, ArrayView1D<float, Stride1D.Dense> output, StftShape s)
    {
        int part = i % 2, rest = i / 2, k = rest % s.Bins;
        rest /= s.Bins;
        int first = rest % s.Frames * s.Hop, signalAt = rest / s.Frames * s.Samples;
        float real = 0f, imaginary = 0f;
        for (int n = 0; n < s.Length; n++)
        {
            int at = first + n;
            float x = 0f, y = 0f, w = 1f;
            if (at < s.Samples)
            {
                x = signal[(signalAt + at) * s.Parts];
                if (s.Parts == 2) y = signal[(signalAt + at) * s.Parts + 1];
            }
            if (s.Window > 0) w = n < s.Window ? window[n] : 0f;
            x *= w;

            // The twiddle for exp(-2*pi*i*k*n/L).
            //
            // DO NOT "improve" this by reducing k*n modulo L (as the DFT above does), or by special-casing the quarter turns to exact 0/+-1. Both look strictly better and neither is: MEASURED against
            // onnxruntime on Kokoro-82M, per frequency bin, the two forms are the same accuracy on every bin whose value is well determined (relRMS 1e-6..3e-4 either way, some better, some worse).
            //
            // What they DO change is the Nyquist bin. For a real signal its imaginary part is mathematically EXACTLY zero, so its phase is +-pi and WHICH sign comes out is decided entirely by the
            // transform's rounding residue - and every implementation has one. Reducing the angle makes our residue exactly zero, so atan2 returns a deterministic +pi, while onnxruntime's FFT
            // residue there is negative about 90% of the time and it returns -pi. Waveform correlation against onnxruntime: 0.9936 as written, 0.9829 with the reduction, 0.9862 with the reduction
            // plus exact quarter turns. The angle is genuinely ambiguous (+pi and -pi are the same angle); carrying a residue of the same kind the reference carries is the closer answer.
            float angle = -2f * MathF.PI * k * n / s.Length;
            float c = MathF.Cos(angle), d = MathF.Sin(angle);
            real += x * c;
            imaginary += x * d;
            if (s.Parts == 2)
            {
                y *= w;
                real -= y * d;
                imaginary += y * c;
            }
        }
        output[i] = part == 0 ? real : imaginary;
    }

    private static void BlocksImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> table, BlockShape s)
    {
        int place = i % s.Places, channel = i / s.Places;
        float sum = 0f;
        for (int e = 0; e < s.Elements; e++)
        {
            // which block, if any, has its element e at this place
            int rest = place, element = e, block = 0, step = 1, found = 1;
            for (int d = 0; d < s.Rank; d++)
            {
                int t = d * 6, stride = table[t + 2], x = rest % table[t] + table[t + 4] - element % table[t + 1] * table[t + 3], b = x / stride;
                if (x < 0 || b * stride != x || b >= table[t + 5]) found = 0;
                block += b * step;
                step *= table[t + 5];
                rest /= table[t];
                element /= table[t + 1];
            }
            if (found != 0) sum += input[(channel * s.Elements + e) * s.Blocks + block];
        }
        output[i] = sum;
    }

    /// <summary>Frees the tables.</summary>
    public void Dispose() => _tables?.Dispose();
}
