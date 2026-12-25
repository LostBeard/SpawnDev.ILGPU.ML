using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>What a pooling window makes of its elements.</summary>
internal enum PoolingKind
{
    /// <summary>The largest.</summary>
    Max,
    /// <summary>Their mean.</summary>
    Average,
    /// <summary>The p-norm: (sum of |x|^p)^(1/p).</summary>
    Lp,
}

/// <summary>
/// A pooling window over one to three spatial dimensions. The arrays have one value per spatial dimension; <see cref="Out"/> is found by <see cref="Of"/>.
/// </summary>
internal sealed record PoolingWindow(int[] In, int[] Out, int[] Kernel, int[] Strides, int[] Dilations, int[] Before, int[] After)
{
    /// <summary>
    /// The window and the size of the output, as ONNX defines them. <paramref name="pads"/>: all begins, then all ends. <paramref name="autoPad"/>: NOTSET, VALID, or SAME_UPPER and SAME_LOWER, where
    /// the output has ceil(in / stride) elements and an odd padding is one longer at the end or at the beginning. With <paramref name="ceilMode"/> a last window that is not full counts too, unless it
    /// begins in the padding behind the input.
    /// </summary>
    internal static PoolingWindow Of(string operation, int[] size, int[] kernel, int[] strides, int[] dilations, int[] pads, string autoPad, bool ceilMode)
    {
        int rank = size.Length;
        if (rank is < 1 or > 3 || kernel.Length != rank) throw new NotSupportedException($"{operation}: a window [{string.Join(",", kernel)}] over spatial dimensions [{string.Join(",", size)}] (1 to 3 of them, and a size for each)");
        int[] Or(int[] given, int otherwise) => given.Length == rank ? given : Enumerable.Repeat(otherwise, rank).ToArray();
        strides = Or(strides, 1); dilations = Or(dilations, 1);
        var before = new int[rank]; var after = new int[rank]; var result = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            int extent = (kernel[i] - 1) * dilations[i] + 1;
            if (autoPad is "SAME_UPPER" or "SAME_LOWER")
            {
                result[i] = (size[i] + strides[i] - 1) / strides[i];
                int all = Math.Max(0, (result[i] - 1) * strides[i] + extent - size[i]);
                before[i] = autoPad == "SAME_UPPER" ? all / 2 : all - all / 2; after[i] = all - before[i];
                continue;
            }
            if (autoPad != "VALID" && pads.Length == 2 * rank) { before[i] = pads[i]; after[i] = pads[rank + i]; }
            int room = size[i] + before[i] + after[i] - extent;
            result[i] = room < 0 && !(ceilMode && room + strides[i] > 0) ? 0 : (room + (ceilMode ? strides[i] - 1 : 0)) / strides[i] + 1;
            if (ceilMode && result[i] > 0 && (result[i] - 1) * strides[i] >= size[i] + before[i]) result[i]--;
        }
        return new PoolingWindow(size, result, kernel, strides, dilations, before, after);
    }
}

/// <summary>Pooling on the device, one thread per output element, for one to three spatial dimensions, with channels before or behind them.</summary>
public class PoolingKernels(Accelerator accelerator) : IDisposable
{
    // params: [0]=channels if they stand last, else 0  [1..]=in  [4..]=out  [7..]=window  [10..]=strides  [13..]=dilations  [16..]=padding before  [19..]=after  [22]=kind  [23]=an average counts the padding
    private const int In = 1, Out = 4, Window = 7, Stride = 10, Dilation = 13, Before = 16, After = 19, Kind = 22, CountPadding = 23, Words = 24;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, float>? _pool;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>? _place;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _globalAverage;
    private ContentParamBuffers<int>? _params;
    private WebGLChunkedReduce? _chunked;   // WebGL, large maps

    /// <summary>output = the pooled input, [images, spatial dimensions] or, with <paramref name="channelsLast"/> &gt; 0, [images, spatial dimensions, channels].</summary>
    internal void Pool(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, PoolingWindow window, PoolingKind kind, int count, int channelsLast = 0, bool countPadding = false, float power = 2f)
        => (_pool ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, float>(PoolImpl))
            (count, input, output, Params(window, kind, channelsLast, countPadding), power);

    /// <summary>output = where the largest element of each window stands, counted over all of the input (of equal ones the first). <paramref name="columnMajor"/>: the first spatial dimension runs fastest.</summary>
    internal void PlaceOfMax(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, PoolingWindow window, int count, int channelsLast, bool columnMajor)
        => (_place ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(PlaceImpl))
            (count, input, output, Params(window, PoolingKind.Max, channelsLast, false), columnMajor ? 1 : 0);

    private ArrayView1D<int, Stride1D.Dense> Params(PoolingWindow w, PoolingKind kind, int channelsLast, bool countPadding)
    {
        var p = new int[Words];
        p[0] = channelsLast; p[Kind] = (int)kind; p[CountPadding] = countPadding ? 1 : 0;
        for (int i = 0; i < 3; i++)      // missing dimensions are in front, of length 1
        {
            int d = i - (3 - w.In.Length);
            p[In + i] = d < 0 ? 1 : w.In[d]; p[Out + i] = d < 0 ? 1 : w.Out[d]; p[Window + i] = d < 0 ? 1 : w.Kernel[d]; p[Stride + i] = d < 0 ? 1 : w.Strides[d];
            p[Dilation + i] = d < 0 ? 1 : w.Dilations[d]; p[Before + i] = d < 0 ? 0 : w.Before[d]; p[After + i] = d < 0 ? 0 : w.After[d];
        }
        return Graph.GraphExecutor.UseCaptureParamSlots ? CaptureParamArena.Shared(accelerator).RentStableSlot(p) : (_params ??= new(accelerator)).Get(p);
    }

    /// <summary>The part of a window along one dimension that lies inside the input: the first element, how many, and how many there are with the padding.</summary>
    private struct Span
    {
        public int First, Count, Padded;
        public static Span Of(ArrayView1D<int, Stride1D.Dense> p, int d, int at)
        {
            int step = p[Dilation + d], start = at * p[Stride + d] - p[Before + d], kernel = p[Window + d], length = p[In + d];
            int skip = start < 0 ? (step - 1 - start) / step : 0;
            int end = start >= length ? 0 : IntrinsicMath.Min(kernel, (length - 1 - start) / step + 1);
            int last = length + p[After + d] - 1 - start;
            return new Span { First = start + skip * step, Count = IntrinsicMath.Max(0, end - skip), Padded = last < 0 ? 0 : IntrinsicMath.Min(kernel, last / step + 1) };
        }
    }

    /// <summary>Where an output element's image begins in the input, and which window it is.</summary>
    private struct Place
    {
        public int Start, Step, Z, Y, X;
        public static Place Of(ArrayView1D<int, Stride1D.Dense> p, int i)
        {
            int channels = p[0], channel = 0, step = 1;
            if (channels > 0) { channel = i % channels; i /= channels; step = channels; }
            int x = i % p[Out + 2]; i /= p[Out + 2];
            int y = i % p[Out + 1]; i /= p[Out + 1];
            int z = i % p[Out]; i /= p[Out];
            return new Place { Start = i * p[In] * p[In + 1] * p[In + 2] * step + channel, Step = step, Z = z, Y = y, X = x };
        }
    }

    private static void PoolImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p, float power)
    {
        var at = Place.Of(p, i);
        var zs = Span.Of(p, 0, at.Z); var ys = Span.Of(p, 1, at.Y); var xs = Span.Of(p, 2, at.X);
        int kind = p[Kind], stepZ = p[Dilation], stepY = p[Dilation + 1], stepX = p[Dilation + 2] * at.Step;
        int first = at.Start + ((zs.First * p[In + 1] + ys.First) * p[In + 2] + xs.First) * at.Step;
        // the largest begins as the first element: there is no number that says "nothing yet" on every backend
        float value = kind == (int)PoolingKind.Max && zs.Count > 0 && ys.Count > 0 && xs.Count > 0 ? input[first] : 0f;
        for (int kz = 0; kz < zs.Count; kz++)
            for (int ky = 0; ky < ys.Count; ky++)
            {
                int row = first + (kz * stepZ * p[In + 1] + ky * stepY) * p[In + 2] * at.Step;
                for (int kx = 0; kx < xs.Count; kx++)
                {
                    float x = input[row + kx * stepX];
                    if (kind == (int)PoolingKind.Max) value = MathF.Max(value, x);
                    else if (kind == (int)PoolingKind.Average) value += x;
                    else value += power == 2f ? x * x : MathF.Pow(MathF.Abs(x), power);
                }
            }
        if (kind == (int)PoolingKind.Average)
        {
            int n = p[CountPadding] != 0 ? zs.Padded * ys.Padded * xs.Padded : zs.Count * ys.Count * xs.Count;
            value = n > 0 ? value / n : 0f;
        }
        else if (kind == (int)PoolingKind.Lp) value = power == 2f ? MathF.Sqrt(value) : MathF.Pow(value, 1f / power);
        output[i] = value;
    }

    private static void PlaceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p, int columnMajor)
    {
        var at = Place.Of(p, i);
        var zs = Span.Of(p, 0, at.Z); var ys = Span.Of(p, 1, at.Y); var xs = Span.Of(p, 2, at.X);
        float most = 0f; int bz = zs.First, by = ys.First, bx = xs.First;
        for (int kz = 0; kz < zs.Count; kz++)
            for (int ky = 0; ky < ys.Count; ky++)
                for (int kx = 0; kx < xs.Count; kx++)
                {
                    int z = zs.First + kz * p[Dilation], y = ys.First + ky * p[Dilation + 1], x = xs.First + kx * p[Dilation + 2];
                    float v = input[at.Start + ((z * p[In + 1] + y) * p[In + 2] + x) * at.Step];
                    if (kz + ky + kx == 0 || v > most) { most = v; bz = z; by = y; bx = x; }
                }
        output[i] = at.Start + (columnMajor != 0 ? bz + (by + bx * p[In + 1]) * p[In] : (bz * p[In + 1] + by) * p[In + 2] + bx) * at.Step;
    }

    /// <summary>Max pooling of [N, C, H, W] with the same padding on both sides.</summary>
    public void MaxPool2D(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int N, int C, int inH, int inW, int kH, int kW, int strideH, int strideW, int padH, int padW)
        => Pool2D(input, output, PoolingKind.Max, N, C, inH, inW, kH, kW, strideH, strideW, padH, padW);

    /// <summary>Average pooling of [N, C, H, W] with the same padding on both sides, which does not count.</summary>
    public void AvgPool2D(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int N, int C, int inH, int inW, int kH, int kW, int strideH, int strideW, int padH, int padW)
        => Pool2D(input, output, PoolingKind.Average, N, C, inH, inW, kH, kW, strideH, strideW, padH, padW);

    private void Pool2D(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, PoolingKind kind, int N, int C, int inH, int inW, int kH, int kW, int strideH, int strideW, int padH, int padW)
    {
        var window = PoolingWindow.Of(kind.ToString(), new[] { inH, inW }, new[] { kH, kW }, new[] { strideH, strideW }, Array.Empty<int>(), new[] { padH, padW, padH, padW }, "NOTSET", false);
        if (window.Out[0] <= 0 || window.Out[1] <= 0) throw new InvalidOperationException($"{kind} pooling: a window of {kH} x {kW} does not fit into {inH} x {inW} with a padding of {padH} x {padW}");
        Pool(input, output, window, kind, N * C * window.Out[0] * window.Out[1]);
    }

    /// <summary>The mean of each channel: [N, C, spatial] to [N, C].</summary>
    public void GlobalAvgPool(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int N, int C, int spatial)
    {
        if ((_chunked ??= new WebGLChunkedReduce(accelerator)).TryReduce(input, output, N * C, spatial, 1, WebGLChunkedReduce.Sum, 1f / spatial)) return;
        (_globalAverage ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(GlobalAverageImpl))(N * C, input, output, spatial);
    }

    private static void GlobalAverageImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int spatial)
    {
        float sum = 0f; int start = i * spatial;
        for (int k = 0; k < spatial; k++) sum += input[start + k];
        output[i] = sum / spatial;
    }

    /// <summary>Frees the parameters and WebGL's partial sums.</summary>
    public void Dispose() { _chunked?.Dispose(); _chunked = null; _params?.Dispose(); _params = null; }
}
