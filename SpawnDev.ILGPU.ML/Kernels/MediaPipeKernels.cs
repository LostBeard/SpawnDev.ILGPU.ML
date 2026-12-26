using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Kernels of the operators MediaPipe adds to TensorFlow Lite (its models of faces, hands and hair carry them): pooling that also tells where in the window the largest value stood and
/// its reverse, and cutting a turned box out of a feature map. Channels last, as in those files. Every thread writes its own elements, so that they run on every backend.
/// </summary>
public class MediaPipeKernels(Accelerator accelerator)
{
    private Action<Index1D, V, V, V, Window>? _pool, _unpool;
    private Action<Index1D, V, V, V, Cut>? _cut, _resample;
    private Action<Index1D, V, ArrayView1D<int, Stride1D.Dense>, V, Points>? _matrix;

    /// <summary>A window that moves over pictures.</summary>
    public struct Window
    {
        /// <summary>The picture that is read.</summary>
        public int Height, Width, Channels;
        /// <summary>The picture that is written.</summary>
        public int OutHeight, OutWidth;
        /// <summary>The window's size, its steps, and how far it begins outside.</summary>
        public int KernelHeight, KernelWidth, StepY, StepX, PadY, PadX;
    }

    /// <summary>The largest value of every window, and its place in the window, counted row by row, plus 0.1 (as MediaPipe writes it, so that cutting the fraction off cannot round down).</summary>
    internal void PoolWithPlaces(V x, V values, V places, int count, Window s) { if (count > 0) (_pool ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Window>(PoolImpl))(count, x, values, places, s); }

    private static void PoolImpl(Index1D i, V x, V values, V places, Window s)
    {
        int c = i % s.Channels, at = i / s.Channels, ox = at % s.OutWidth, oy = at / s.OutWidth % s.OutHeight, picture = at / (s.OutWidth * s.OutHeight) * (s.Height * s.Width);
        int x0 = ox * s.StepX - s.PadX, y0 = oy * s.StepY - s.PadY, best = 0; float most = float.MinValue;
        for (int k = 0; k < s.KernelHeight * s.KernelWidth; k++)
        {
            int row = k / s.KernelWidth, py = y0 + row, px = x0 + k - row * s.KernelWidth;
            if (py >= 0 && py < s.Height && px >= 0 && px < s.Width)
            {
                float value = x[(picture + py * s.Width + px) * s.Channels + c];
                if (value > most) { most = value; best = k; }
            }
        }
        values[i] = most; places[i] = best + 0.1f;
    }

    /// <summary>Every value goes back to the place in its window that <paramref name="places"/> names, 0 elsewhere. Where windows overlap, the last one that names a place wins.</summary>
    internal void Unpool(V x, V places, V output, int count, Window s) { if (count > 0) (_unpool ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Window>(UnpoolImpl))(count, x, places, output, s); }

    // seen from the element that is written: the windows that cover it, from the last to the first
    private static void UnpoolImpl(Index1D i, V x, V places, V output, Window s)
    {
        int c = i % s.Channels, at = i / s.Channels, ox = at % s.OutWidth, oy = at / s.OutWidth % s.OutHeight, picture = at / (s.OutWidth * s.OutHeight) * (s.Height * s.Width);
        int rows = (s.KernelHeight - 1) / s.StepY + 1, columns = (s.KernelWidth - 1) / s.StepX + 1, found = 0; float value = 0f;
        for (int k = 0; k < rows * columns; k++)
        {
            int up = k / columns, iy = (oy + s.PadY) / s.StepY - up, ix = (ox + s.PadX) / s.StepX - (k - up * columns), my = oy + s.PadY - iy * s.StepY, mx = ox + s.PadX - ix * s.StepX;
            if (found == 0 && iy >= 0 && iy < s.Height && ix >= 0 && ix < s.Width && my < s.KernelHeight && mx < s.KernelWidth)
            {
                int from = (picture + iy * s.Width + ix) * s.Channels + c; float place = places[from];
                if (place >= 0f && place < s.KernelHeight * s.KernelWidth && (int)place == my * s.KernelWidth + mx) { value = x[from]; found = 1; }
            }
        }
        output[i] = value;
    }

    /// <summary>Two pictures of one kind, the second read out of the first.</summary>
    public struct Cut
    {
        /// <summary>The picture that is read.</summary>
        public int Height, Width, Channels;
        /// <summary>The picture that is written.</summary>
        public int OutHeight, OutWidth;
        /// <summary>1: the matrix speaks of the pixels' middles.</summary>
        public int Middles;
    }

    private static float Pixel(V x, Cut s, int picture, int py, int px, int c) => py >= 0 && py < s.Height && px >= 0 && px < s.Width ? x[(picture + py * s.Width + px) * s.Channels + c] : 0f;

    /// <summary>Pixel (x, y) of the output is the input at (m0 x + m1 y + m3, m4 x + m5 y + m7), between four pixels; 0 where that is outside.</summary>
    internal void Transformed(V x, V matrix, V output, int count, Cut s) { if (count > 0) (_cut ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Cut>(TransformedImpl))(count, x, matrix, output, s); }

    private static void TransformedImpl(Index1D i, V x, V matrix, V output, Cut s)
    {
        int c = i % s.Channels, at = i / s.Channels, oy = at / s.OutWidth, ox = at - oy * s.OutWidth;
        float dx = matrix[3], dy = matrix[7];
        if (s.Middles != 0) { dx += matrix[0] * 0.5f + matrix[1] * 0.5f - 0.5f; dy += matrix[4] * 0.5f + matrix[5] * 0.5f - 0.5f; }
        float px = matrix[0] * ox + matrix[1] * oy + dx, py = matrix[4] * ox + matrix[5] * oy + dy, value = 0f;
        if (px >= 0f && px <= s.Width - 1 && py >= 0f && py <= s.Height - 1)
        {
            int left = (int)px, top = (int)py; float right = px - left, low = py - top;
            float upper = (1f - right) * Pixel(x, s, 0, top, left, c) + right * Pixel(x, s, 0, top, left + 1, c), lower = (1f - right) * Pixel(x, s, 0, top + 1, left, c) + right * Pixel(x, s, 0, top + 1, left + 1, c);
            value = low * lower + (1f - low) * upper;
        }
        output[i] = value;
    }

    /// <summary>Every pixel of the output names the place (x, y) it wants in the input; what lies outside counts as 0.</summary>
    internal void Resampled(V x, V places, V output, int count, Cut s) { if (count > 0) (_resample ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Cut>(ResampledImpl))(count, x, places, output, s); }

    private static void ResampledImpl(Index1D i, V x, V places, V output, Cut s)
    {
        int c = i % s.Channels, at = i / s.Channels, picture = at / (s.OutHeight * s.OutWidth) * (s.Height * s.Width); float px = places[2 * at], py = places[2 * at + 1], value = 0f;
        if (px > -1f && py > -1f && px < s.Width && py < s.Height)
        {
            int left = (int)MathF.Floor(px), top = (int)MathF.Floor(py); float dx = left + 1 - px, dy = top + 1 - py;
            value = dx * dy * Pixel(x, s, picture, top, left, c) + (1f - dx) * (1f - dy) * Pixel(x, s, picture, top + 1, left + 1, c)
                + dx * (1f - dy) * Pixel(x, s, picture, top + 1, left, c) + (1f - dx) * dy * Pixel(x, s, picture, top, left + 1, c);
        }
        output[i] = value;
    }

    /// <summary>What <see cref="BoxMatrix"/> has to know.</summary>
    public struct Points
    {
        /// <summary>The two points whose line gives the turn, how many points the box goes around, and which version of the operator.</summary>
        public int Left, Right, Count, Version;
        /// <summary>The picture that will be cut out; the first version also states the one that is cut (a width of 0 otherwise) and the range the points' coordinates have.</summary>
        public int OutHeight, OutWidth, InHeight, InWidth, Range;
        /// <summary>Cosine and sine of the angle the line shall have afterwards, and how much larger than its points the box is.</summary>
        public float TargetCos, TargetSin, ScaleX, ScaleY;
    }

    /// <summary>The 4 x 4 matrix for <see cref="Transformed"/> that cuts out the turned box around some points of a face: (x, y, z) a point in <paramref name="points"/>, their numbers in <paramref name="which"/>.</summary>
    internal void BoxMatrix(V points, ArrayView1D<int, Stride1D.Dense> which, V output, Points s) => (_matrix ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, ArrayView1D<int, Stride1D.Dense>, V, Points>(BoxMatrixImpl))(16, points, which, output, s);

    private static void BoxMatrixImpl(Index1D i, V points, ArrayView1D<int, Stride1D.Dense> which, V output, Points s)
    {
        float dy = points[3 * s.Right + 1] - points[3 * s.Left + 1], dx = points[3 * s.Right] - points[3 * s.Left];
        // the turn from the line's own angle, without computing an angle: a device's atan, sine and cosine are only good to about four digits (Direct3D)
        float length = MathF.Sqrt(dx * dx + dy * dy), lineCos = length > 0f ? dx / length : 1f, lineSin = length > 0f ? dy / length : 0f, cos, sin;
        if (s.Version == 1) { cos = MathF.Abs(lineCos); sin = lineCos < 0f ? lineSin : -lineSin; }       // -atan(dy / dx): a line that points to the left counts as the one to the right
        else { cos = s.TargetCos * lineCos + s.TargetSin * lineSin; sin = s.TargetSin * lineCos - s.TargetCos * lineSin; }
        float minX = 0f, maxX = 0f, minY = 0f, maxY = 0f;
        for (int k = 0; k < s.Count; k++)
        {
            float px = points[3 * which[k]], py = points[3 * which[k] + 1], x = px * cos - py * sin, y = px * sin + py * cos;
            if (k == 0 || x < minX) minX = x;
            if (k == 0 || x > maxX) maxX = x;
            if (k == 0 || y < minY) minY = y;
            if (k == 0 || y > maxY) maxY = y;
        }
        // back by the same angle: the cosine stays, the sine changes its sign
        float middleX = (minX + maxX) / 2f, middleY = (minY + maxY) / 2f, centerX = middleX * cos + middleY * sin, centerY = middleY * cos - middleX * sin;
        float sizeX = (maxX - minX) * s.ScaleX, sizeY = (maxY - minY) * s.ScaleY, a, b, e, d, g, h;
        if (s.Version == 1)
        {
            // from pixels of the output to -1..1, the box in that range, back to pixels of the input
            float bx = sizeX / s.Range, by = sizeY / s.Range, halfW = (s.InWidth - 1f) / 2f, halfH = (s.InHeight - 1f) / 2f, stepX = 2f / (s.OutWidth - 1f), stepY = 2f / (s.OutHeight - 1f);
            float shiftX = centerX / s.Range * 2f - 1f, shiftY = centerY / s.Range * 2f - 1f;
            a = halfW * cos * bx * stepX; b = halfW * sin * by * stepY; e = halfW * (shiftX - cos * bx - sin * by) + halfW;
            d = -halfH * sin * bx * stepX; g = halfH * cos * by * stepY; h = halfH * (shiftY + sin * bx - cos * by) + halfH;
        }
        else
        {
            float scaleX = sizeX / s.OutWidth, scaleY = sizeY / s.OutHeight, shiftX = -0.5f * s.OutWidth, shiftY = -0.5f * s.OutHeight;
            a = cos * scaleX; b = sin * scaleY; e = a * shiftX + b * shiftY + centerX;
            d = -sin * scaleX; g = cos * scaleY; h = d * shiftX + g * shiftY + centerY;
        }
        int at = i; float value = at == 0 ? a : at == 1 ? b : at == 3 ? e : at == 4 ? d : at == 5 ? g : at == 7 ? h : at == 10 || at == 15 ? 1f : 0f;
        output[i] = value;
    }
}
