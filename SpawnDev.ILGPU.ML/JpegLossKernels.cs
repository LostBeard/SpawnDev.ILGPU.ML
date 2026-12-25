using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// What saving as JPEG takes from a picture, on the device: blocks of 8 x 8 cosines, their amounts rounded to the steps of the standard's example tables (ITU-T T.81, annex K) for a quality, colour at half the size.
/// No file is made. Video models that learned from compressed video take a flawless still for a still scene (LTX-Video): a little of this loss makes them move it.
/// </summary>
public sealed class JpegLossKernels
{
    private readonly Accelerator _acc;
    public JpegLossKernels(Accelerator accelerator) => _acc = accelerator;

    private static readonly byte[] Brightness = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];
    private static readonly byte[] Colour = [17, 18, 24, 47, 18, 21, 26, 66, 24, 26, 56, 99, 47, 66, 99, 99];         // its upper left corner; the rest is 99

    // [0, 64): the cosines, [frequency * 8 + place]; [64, 128): the steps of the brightness, [row * 8 + column]; [128, 192): those of the colour
    private static float[] Table(int quality)
    {
        var t = new float[192]; int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;
        for (int i = 0; i < 64; i++)
        {
            int u = i / 8, x = i % 8; t[i] = (float)((u == 0 ? Math.Sqrt(0.125) : 0.5) * Math.Cos((2 * x + 1) * u * Math.PI / 16));
            t[64 + i] = Math.Clamp((Brightness[i] * scale + 50) / 100, 1, 255); t[128 + i] = Math.Clamp(((u < 4 && x < 4 ? Colour[u * 4 + x] : 99) * scale + 50) / 100, 1, 255);
        }
        return t;
    }

    // brightness (0) or one of the two colours (1, 2) of the pixel at p, around 0; the channels lie `all` values apart, in [-1, 1]
    private static float Part(FV px, long p, long all, int part)
    {
        float r = (px[p] + 1f) * 127.5f, g = (px[p + all] + 1f) * 127.5f, b = (px[p + 2 * all] + 1f) * 127.5f;
        return part == 0 ? 0.299f * r + 0.587f * g + 0.114f * b - 128f : part == 1 ? -0.168736f * r - 0.331264f * g + 0.5f * b : 0.5f * r - 0.418688f * g - 0.081312f * b;
    }

    // the rounded amount of one cosine pattern in its block. A picture's amounts: the brightness [H, W], then both colours [H / 2, W / 2]
    private Action<Index1D, FV, FV, FV, int, int, int>? _measure;
    private static void MeasureImpl(Index1D i, FV px, FV amounts, FV table, int W, int H, int frames)
    {
        int plane = W * H, per = plane + plane / 2, f = i / per, r = i % per, part = r < plane ? 0 : 1 + (r - plane) / (plane / 4);
        int size = part == 0 ? 1 : 2, w = W / size, at = part == 0 ? r : (r - plane) % (plane / 4), x = at % w, y = at / w, u = x & 7, v = y & 7;
        long all = (long)frames * plane, first = (long)f * plane; float sum = 0f;
        for (int k = 0; k < 64 * size * size; k++)
        {
            int px8 = k & 7, py8 = k >> 3 & 7, sub = k >> 6;                                            // a colour's value is the mean of 2 x 2 pixels
            int xx = (x - u + px8) * size + (sub & 1), yy = (y - v + py8) * size + (sub >> 1);
            sum += table[u * 8 + px8] * table[v * 8 + py8] * Part(px, first + (long)yy * W + xx, all, part);
        }
        float step = table[(part == 0 ? 64 : 128) + v * 8 + u];
        amounts[i] = step * MathF.Floor(sum / (size * size) / step + 0.5f);
    }

    // the values again from the amounts of their block, as a byte has them
    private Action<Index1D, FV, FV, FV, int, int>? _values;
    private static void ValuesImpl(Index1D i, FV amounts, FV values, FV table, int W, int H)
    {
        int plane = W * H, r = i % (plane + plane / 2), w = r < plane ? W : W / 2, at = r < plane ? r : (r - plane) % (plane / 4);
        int u = at % w & 7, v = at / w & 7, block = i - v * w - u; float sum = 128.5f;
        for (int k = 0; k < 64; k++) sum += table[(k & 7) * 8 + u] * table[(k >> 3) * 8 + v] * amounts[block + (k >> 3) * w + (k & 7)];
        values[i] = MathF.Floor(sum < 0f ? 0f : sum > 255f ? 255f : sum);
    }

    // a colour of half the size at a pixel: nine parts of its own value, three of the nearer neighbour beside it, three of the one above or below, one across (what libjpeg does)
    private static float Smooth(FV values, long first, int w, int h, int x, int y)
    {
        int cx = x / 2, cy = y / 2, nx = cx + (x & 1) * 2 - 1, ny = cy + (y & 1) * 2 - 1;
        nx = nx < 0 ? 0 : nx > w - 1 ? w - 1 : nx; ny = ny < 0 ? 0 : ny > h - 1 ? h - 1 : ny;
        long row = first + (long)cy * w, near = first + (long)ny * w;
        return MathF.Floor((9f * values[row + cx] + 3f * values[near + cx] + 3f * values[row + nx] + values[near + nx] + 8f - (x & 1)) / 16f) - 128f;
    }

    private Action<Index1D, FV, FV, int, int, int>? _colours;
    private static void ColoursImpl(Index1D i, FV values, FV px, int W, int H, int frames)
    {
        int plane = W * H, all = frames * plane, c = i / all, r = i % all, f = r / plane, p = r % plane, x = p % W, y = p / W;
        long first = (long)f * (plane + plane / 2);
        float o = values[first + p];
        if (c < 2) o += (c == 0 ? 1.402f : -0.714136f) * Smooth(values, first + plane + plane / 4, W / 2, H / 2, x, y);
        if (c > 0) o += (c == 2 ? 1.772f : -0.344136f) * Smooth(values, first + plane, W / 2, H / 2, x, y);
        o = MathF.Floor(o + 0.5f);
        px[i] = (o < 0f ? 0f : o > 255f ? 255f : o) / 127.5f - 1f;
    }

    // a blur of 3 x 3 with a standard deviation of one pixel, mirrored at the edges
    private Action<Index1D, FV, FV, int, int>? _soften;
    private static void SoftenImpl(Index1D i, FV px, FV soft, int W, int H)
    {
        int p = i % (W * H), x = p % W, y = p / W, left = x == 0 ? 1 : -1, right = x == W - 1 ? -1 : 1, up = y == 0 ? W : -W, down = y == H - 1 ? -W : W;
        const float Side = 0.27406862f, Middle = 0.45186276f;
        soft[i] = Middle * (Side * px[i + left] + Middle * px[i] + Side * px[i + right]) + Side * (Side * (px[i + up + left] + px[i + down + left]) + Middle * (px[i + up] + px[i + down]) + Side * (px[i + up + right] + px[i + down + right]));
    }

    /// <summary>
    /// The pictures <paramref name="pixels"/> [3, frames, height, width] in [-1, 1] become what a JPEG of <paramref name="quality"/> (1 to 100, as programs count it) shows, with <paramref name="soften"/> after a light blur
    /// (3 x 3, a standard deviation of one pixel). Both sides are multiples of 16.
    /// </summary>
    public async Task ApplyAsync(FV pixels, int width, int height, int frames, int quality, bool soften = false)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(quality, 1); ArgumentOutOfRangeException.ThrowIfGreaterThan(quality, 100);
        if (width < 16 || height < 16 || width % 16 != 0 || height % 16 != 0 || frames < 1) throw new ArgumentException($"{frames} pictures of {width} x {height}: both sides must be multiples of 16");
        if (pixels.Length != 3L * frames * width * height) throw new ArgumentException($"{pixels.Length} values are not 3 x {frames} x {height} x {width}", nameof(pixels));
        _measure ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int>(MeasureImpl);
        _values ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int>(ValuesImpl);
        _colours ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(ColoursImpl);
        using var table = _acc.Allocate1D(Table(quality));
        int count = checked(frames * (width * height + width * height / 2));
        using var amounts = _acc.Allocate1D<float>(count); using var values = _acc.Allocate1D<float>(count); using var soft = soften ? _acc.Allocate1D<float>(pixels.Length) : null;
        if (soft != null) (_soften ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(SoftenImpl))(checked((int)pixels.Length), pixels, soft.View, width, height);
        _measure(count, soft != null ? soft.View : pixels, amounts.View, table.View, width, height, frames);
        _values(count, amounts.View, values.View, table.View, width, height);
        _colours(checked((int)pixels.Length), values.View, pixels, width, height, frames);
        await _acc.SynchronizeAsync();                          // the buffers go
    }
}
