using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Reads pictures and volumes at places between their elements (GridSample, AffineGrid, RoiAlign), one thread per output element.</summary>
public class SamplingKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, GridShape>? _grid;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _affine;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, RoiShape>? _roi;

    /// <summary>What <c>Grid</c> reads. Public, as the one below, because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct GridShape
    {
        /// <summary>Channels; places an image; coordinates a place; the input's depth, height and width; the modes.</summary>
        public int Channels, Places, Coordinates, D, H, W, AlignCorners, Padding, Mode;
    }

    /// <summary>What <c>Regions</c> reads.</summary>
    public struct RoiShape
    {
        /// <summary>Channels; the input's height and width; the output's; samples an axis (0 = as many as fit); 1 = the largest sample, not their mean.</summary>
        public int Channels, H, W, OutH, OutW, Samples, Largest;
        /// <summary>From the regions' coordinates to the input's, and what is taken off there.</summary>
        public float Scale, Offset;
    }

    /// <summary>
    /// output [images, channels, places] = input [images, channels, (depth,) height, width] read at grid [images, places, (x, y(, z))], where -1 and 1 are the two ends of an axis.
    /// <paramref name="mode"/>: 0 nearest, 1 linear, 2 cubic. <paramref name="padding"/>, outside of the input: 0 zeros, 1 the border, 2 the input mirrored.
    /// </summary>
    internal void Grid(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> grid, ArrayView1D<float, Stride1D.Dense> output, int count, int channels, int places, int[] size, bool alignCorners, int padding, int mode)
        => (_grid ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, GridShape>(GridImpl))
            (count, input, grid, output, new GridShape { Channels = channels, Places = places, Coordinates = size.Length, D = size.Length == 3 ? size[0] : 1, H = size[^2], W = size[^1], AlignCorners = alignCorners ? 1 : 0, Padding = padding, Mode = mode });

    // x mirrored into [low, high]; the two ends are the same place when the axis has one element
    private static float Mirrored(float x, float low, float high)
    {
        float span = high - low;
        if (span <= 0f) return 0f;
        x = MathF.Abs(x - low);
        float flips = MathF.Floor(x / span), rest = x - flips * span;
        return ((int)flips & 1) == 0 ? rest + low : high - rest;
    }

    // Where along an axis: the place in elements, brought inside where the padding asks for it
    private static float Place(float normalized, int length, GridShape s)
    {
        float x = s.AlignCorners != 0 ? (normalized + 1f) * 0.5f * (length - 1) : ((normalized + 1f) * length - 1f) * 0.5f;
        if (s.Mode == 0) x = ElementWiseKernels.RoundToEven(x);
        float low = s.AlignCorners != 0 ? 0f : -0.5f, high = s.AlignCorners != 0 ? length - 1 : length - 0.5f;
        if (x < low || x > high)
        {
            if (s.Padding == 1) x = IntrinsicMath.Clamp(x, 0f, length - 1);
            else if (s.Padding == 2) x = Mirrored(x, low, high);
        }
        return x;
    }

    // An element of the axis that a filter reaches; -1 = nothing is there
    private static int Element(int i, int length, GridShape s)
    {
        if (i >= 0 && i < length) return i;
        if (s.Padding == 0) return -1;
        if (s.Padding == 1) return i < 0 ? 0 : length - 1;
        return IntrinsicMath.Clamp((int)Mirrored(i, s.AlignCorners != 0 ? 0f : -0.5f, s.AlignCorners != 0 ? length - 1 : length - 0.5f), 0, length - 1);
    }

    // The weight of an element at a distance: a triangle, or Keys' cubic with a = -0.75
    private static float Weight(float distance, int mode)
    {
        float t = MathF.Abs(distance);
        if (mode != 2) return mode == 0 ? 1f : 1f - t;
        return t <= 1f ? (1.25f * t - 2.25f) * t * t + 1f : t < 2f ? (((t - 5f) * t + 8f) * t - 4f) * -0.75f : 0f;
    }

    private static void GridImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> grid, ArrayView1D<float, Stride1D.Dense> output, GridShape s)
    {
        int place = i % s.Places, plane = i / s.Places, at = (plane / s.Channels * s.Places + place) * s.Coordinates;
        float x = Place(grid[at], s.W, s), y = Place(grid[at + 1], s.H, s), z = 0f;
        if (s.Coordinates == 3) z = Place(grid[at + 2], s.D, s);
        int before = s.Mode == 2 ? 1 : 0, taps = s.Mode == 2 ? 4 : s.Mode + 1, deep = s.Coordinates == 3 ? taps : 1;
        float floorX = MathF.Floor(x), floorY = MathF.Floor(y), floorZ = MathF.Floor(z), sum = 0f;
        for (int c = 0; c < deep; c++)
        {
            int ez = 0; float wz = 1f;
            if (s.Coordinates == 3) { int tz = (int)floorZ - before + c; ez = Element(tz, s.D, s); wz = Weight(z - tz, s.Mode); }
            for (int b = 0; b < taps; b++)
            {
                int ty = (int)floorY - before + b, ey = Element(ty, s.H, s);
                float wy = wz * Weight(y - ty, s.Mode);
                for (int a = 0; a < taps; a++)
                {
                    int tx = (int)floorX - before + a, ex = Element(tx, s.W, s);
                    if (ez >= 0 && ey >= 0 && ex >= 0) sum += wy * Weight(x - tx, s.Mode) * input[((plane * s.D + ez) * s.H + ey) * s.W + ex];
                }
            }
        }
        output[i] = sum;
    }

    /// <summary>output [n, (depth,) height, width, coordinates] = the places in the input, from -1 to 1, that theta [n, coordinates, coordinates + 1] gives each element: x, y (, z).</summary>
    internal void Affine(ArrayView1D<float, Stride1D.Dense> theta, ArrayView1D<float, Stride1D.Dense> output, int count, int[] size, bool alignCorners)
        => (_affine ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(AffineImpl))
            (count, theta, output, size.Length, size.Length == 3 ? size[0] : 1, size[^2], size[^1], alignCorners ? 1 : 0);

    private static float Normalized(int i, int length, int alignCorners)
        => alignCorners != 0 ? (length > 1 ? 2f * i / (length - 1) - 1f : 0f) : (2f * i + 1f) / length - 1f;

    private static void AffineImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> theta, ArrayView1D<float, Stride1D.Dense> output, int coordinates, int d, int h, int w, int alignCorners)
    {
        int row = i % coordinates, at = i / coordinates, x = at % w, y = at / w % h, z = at / w / h % d, from = (at / w / h / d * coordinates + row) * (coordinates + 1);
        float sum = theta[from] * Normalized(x, w, alignCorners) + theta[from + 1] * Normalized(y, h, alignCorners);
        if (coordinates == 3) sum += theta[from + 2] * Normalized(z, d, alignCorners);
        output[i] = sum + theta[from + coordinates];
    }

    /// <summary>
    /// output [regions, channels, height, width]: each region (x1, y1, x2, y2) of a picture is cut into height x width bins, each the mean (or <paramref name="largest"/>) of samples x samples linear
    /// readings; 0 samples: one per element the bin covers. <paramref name="picture"/> tells which image a region is from. Without <paramref name="halfPixel"/> places are half an element off and a
    /// region is at least one element wide, as in the first version of the operator.
    /// </summary>
    internal void Regions(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> regions, ArrayView1D<float, Stride1D.Dense> picture, ArrayView1D<float, Stride1D.Dense> output,
        int count, int channels, int h, int w, int outH, int outW, float scale, int samples, bool halfPixel, bool largest)
        => (_roi ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, RoiShape>(RegionImpl))
            (count, input, regions, picture, output, new RoiShape { Channels = channels, H = h, W = w, OutH = outH, OutW = outW, Samples = samples, Largest = largest ? 1 : 0, Scale = scale, Offset = halfPixel ? 0.5f : 0f });

    private static void RegionImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> regions, ArrayView1D<float, Stride1D.Dense> picture, ArrayView1D<float, Stride1D.Dense> output, RoiShape s)
    {
        int toX = i % s.OutW, toY = i / s.OutW % s.OutH, plane = i / s.OutW / s.OutH, region = plane / s.Channels;
        float left = regions[region * 4] * s.Scale - s.Offset, top = regions[region * 4 + 1] * s.Scale - s.Offset;
        float wide = regions[region * 4 + 2] * s.Scale - s.Offset - left, high = regions[region * 4 + 3] * s.Scale - s.Offset - top;
        if (s.Offset == 0f) { wide = MathF.Max(wide, 1f); high = MathF.Max(high, 1f); }
        float binW = wide / s.OutW, binH = high / s.OutH;
        int nx = s.Samples > 0 ? s.Samples : (int)MathF.Ceiling(binW), ny = s.Samples > 0 ? s.Samples : (int)MathF.Ceiling(binH);
        int start = ((int)picture[region] * s.Channels + plane % s.Channels) * s.H;
        float sum = 0f, max = 0f;
        for (int b = 0; b < ny; b++)
        {
            float y = top + toY * binH + (b + 0.5f) * binH / ny;
            for (int a = 0; a < nx; a++)
            {
                float x = left + toX * binW + (a + 0.5f) * binW / nx, v = 0f, most = 0f;
                if (y >= -1f && y <= s.H && x >= -1f && x <= s.W)      // farther outside there is nothing
                {
                    float cy = IntrinsicMath.Clamp(y, 0f, s.H - 1), cx = IntrinsicMath.Clamp(x, 0f, s.W - 1);
                    int y0 = (int)cy, x0 = (int)cx, y1 = IntrinsicMath.Min(y0 + 1, s.H - 1), x1 = IntrinsicMath.Min(x0 + 1, s.W - 1);
                    float ty = cy - y0, tx = cx - x0;
                    float v00 = (1f - ty) * (1f - tx) * input[(start + y0) * s.W + x0], v01 = (1f - ty) * tx * input[(start + y0) * s.W + x1];
                    float v10 = ty * (1f - tx) * input[(start + y1) * s.W + x0], v11 = ty * tx * input[(start + y1) * s.W + x1];
                    v = v00 + v01 + v10 + v11; most = MathF.Max(MathF.Max(v00, v01), MathF.Max(v10, v11));
                }
                sum += v;
                max = a == 0 && b == 0 ? most : MathF.Max(max, most);
            }
        }
        output[i] = s.Largest != 0 ? max : sum / IntrinsicMath.Max(1, nx * ny);
    }

    /// <summary>Holds nothing on the device but its programs.</summary>
    public void Dispose() { }
}
