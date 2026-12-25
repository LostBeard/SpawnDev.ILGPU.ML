using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Flux2;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>A reference picture for editing: 8-bit RGBA, any size (the alpha channel is ignored); or, with <see cref="Image01"/>, the picture on the device.</summary>
public sealed record Flux2ReferenceImage(int Width, int Height, byte[] Rgba)
{
    /// <summary>
    /// Instead of <see cref="Rgba"/>: the picture on the pipeline's accelerator as ComfyUI's IMAGE [<see cref="Height"/>, <see cref="Width"/>, 3] channel-last in 0..1 (read, not modified; keep it
    /// alive through the call). Prepared on the device exactly as <see cref="Flux2ReferencePrep.Prepare"/> prepares bytes (Lanczos with 8-bit passes when above 1024 x 1024 pixels of area,
    /// centre crop to multiples of 16): nothing goes through the .NET heap.
    /// </summary>
    public FV? Image01 { get; init; }

    /// <summary>A reference picture already on the device (ComfyUI's IMAGE [height, width, 3] in 0..1).</summary>
    public static Flux2ReferenceImage FromDevice(FV image01, int width, int height) => new(width, height, Array.Empty<byte>()) { Image01 = image01 };

    /// <summary>
    /// Instead of the picture: its prepared planes [3, <see cref="Height"/>, <see cref="Width"/>] in [-1, 1], as <see cref="Flux2ReferencePrep.PrepareDeviceAsync"/> gives them (read, not modified; keep them
    /// alive through the call). At most about 12 MB a picture: with several large ones, prepare each when it arrives and free it, instead of holding all of them in full size until the pipeline comes to them.
    /// </summary>
    public FV? Planes { get; init; }

    /// <summary>A reference picture that <see cref="Flux2ReferencePrep.PrepareDeviceAsync"/> has prepared already, with the size it returned: the result is the same as for the picture itself.</summary>
    public static Flux2ReferenceImage FromPrepared(FV planes, int width, int height)
    {
        if (Flux2ReferencePrep.PreparedSize(width, height) != (width, height) || width <= 0 || height <= 0 || planes.Length != 3L * width * height)
            throw new ArgumentException($"{planes.Length} values are not the prepared planes [3, {height}, {width}] of a reference picture (Flux2ReferencePrep.PrepareDeviceAsync)");
        return new(width, height, Array.Empty<byte>()) { Planes = planes };
    }
}

/// <summary>
/// What the reference's <c>Flux2Pipeline</c> does to a reference image before the VAE encoder sees it (diffusers <c>Flux2ImageProcessor</c>): a picture above 1024 x 1024 pixels is shrunk to that area with
/// Lanczos (sides truncated to integers), then its sides are floored to multiples of 16 by a CENTRE CROP (no resize), and the pixels go to [-1, 1].
/// </summary>
public static class Flux2ReferencePrep
{
    public const int MaxArea = 1024 * 1024, Multiple = 16;

    /// <summary>The size (width, height) a picture of this size is prepared to: shrunk to 1024 x 1024 pixels of area if larger, then floored to multiples of 16.</summary>
    public static (int Width, int Height) PreparedSize(int w, int h)
    {
        if ((long)w * h > MaxArea) { double scale = Math.Sqrt((double)MaxArea / ((long)w * h)); (w, h) = ((int)(w * scale), (int)(h * scale)); }
        return (w / Multiple * Multiple, h / Multiple * Multiple);
    }

    /// <summary>The prepared image as planar CHW floats in [-1, 1], with its width and height (multiples of 16).</summary>
    public static (float[] Chw, int Width, int Height) Prepare(Flux2ReferenceImage image)
    {
        int w = image.Width, h = image.Height;
        if (w <= 0 || h <= 0 || image.Rgba.Length < w * h * 4) throw new ArgumentException("The reference image is empty or its pixel buffer is too short.");
        var px = image.Rgba;
        if ((long)w * h > MaxArea)
        {
            double scale = Math.Sqrt((double)MaxArea / ((long)w * h));
            int nw = (int)(w * scale), nh = (int)(h * scale);
            px = Lanczos(px, w, h, nw, nh); w = nw; h = nh;
        }
        int tw = w / Multiple * Multiple, th = h / Multiple * Multiple;
        if (tw < Multiple || th < Multiple) throw new ArgumentException("The reference image is smaller than 16 pixels.");
        int left = (w - tw) / 2, top = (h - th) / 2;
        var chw = new float[3 * tw * th];
        for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++)
            {
                int s = ((top + y) * w + left + x) * 4;
                for (int c = 0; c < 3; c++) chw[(c * th + y) * tw + x] = px[s + c] / 255f * 2f - 1f;
            }
        return (chw, tw, th);
    }

    /// <summary>
    /// <see cref="Prepare"/> on the device for a picture given as <see cref="Flux2ReferenceImage.Image01"/>: the prepared planes [3, height, width] in [-1, 1] in a buffer the caller owns.
    /// Above 1024 x 1024 pixels of area the picture is resized with the same Lanczos (coefficients from <see cref="Coefficients"/>, 8-bit rounding after each pass, the input taken as
    /// round(v * 255)): a picture that came from bytes (v = b / 255) prepares as the bytes do, up to a level where a GPU's fused multiply-add moves an exact half. An unresized picture
    /// goes straight to 2 v - 1 (b / 255 * 2 - 1 for one from bytes; no 8-bit rounding of a float picture).
    /// </summary>
    public static async Task<(MemoryBuffer1D<float, Stride1D.Dense> Chw, int Width, int Height)> PrepareDeviceAsync(Accelerator acc, Flux2ReferenceImage image)
    {
        if (image.Image01 is not { } img) throw new ArgumentException("the reference has no device picture (Image01)");
        int w = image.Width, h = image.Height;
        if (w <= 0 || h <= 0 || img.Length != 3L * w * h) throw new ArgumentException("Image01 must be [Height, Width, 3]");
        var k = new ReferenceKernels(acc);
        MemoryBuffer1D<float, Stride1D.Dense>? resized = null;
        FV src = img; bool bytes = false;
        try
        {
            if ((long)w * h > MaxArea)
            {
                double scale = Math.Sqrt((double)MaxArea / ((long)w * h));
                int nw = (int)(w * scale), nh = (int)(h * scale);
                var (hs, hwts) = Coefficients(w, nw); var (vs, vwts) = Coefficients(h, nh);
                using var tmp = acc.Allocate1D<float>(3L * h * nw);
                resized = acc.Allocate1D<float>(3L * nh * nw);
                using (var hc = Upload(acc, hs, hwts)) using (var vc = Upload(acc, vs, vwts))
                {
                    k.LanczosH(img, tmp.View, hc, w, nw, h);
                    k.LanczosV(tmp.View, resized.View, vc, nw, nh);
                    await acc.SynchronizeAsync();                                              // a real drain (Wasm too): the coefficient and pass buffers go at the end of this scope
                }
                src = resized.View; w = nw; h = nh; bytes = true;
            }
            int tw = w / Multiple * Multiple, th = h / Multiple * Multiple;
            if (tw < Multiple || th < Multiple) throw new ArgumentException("The reference image is smaller than 16 pixels.");
            var chw = acc.Allocate1D<float>(3L * tw * th);
            k.CropToChw(src, chw.View, w, (w - tw) / 2, (h - th) / 2, tw, th, bytes);
            await acc.SynchronizeAsync();                                                      // `resized` goes below
            return (chw, tw, th);
        }
        finally { resized?.Dispose(); }
    }

    // the Lanczos taps as three device arrays: each output's first input index, its tap count and its first weight (all weights back to back)
    private sealed class Taps(MemoryBuffer1D<int, Stride1D.Dense> start, MemoryBuffer1D<int, Stride1D.Dense> count, MemoryBuffer1D<int, Stride1D.Dense> offset, MemoryBuffer1D<float, Stride1D.Dense> weights) : IDisposable
    {
        public MemoryBuffer1D<int, Stride1D.Dense> Start { get; } = start;
        public MemoryBuffer1D<int, Stride1D.Dense> Count { get; } = count;
        public MemoryBuffer1D<int, Stride1D.Dense> Offset { get; } = offset;
        public MemoryBuffer1D<float, Stride1D.Dense> Weights { get; } = weights;
        public void Dispose() { Start.Dispose(); Count.Dispose(); Offset.Dispose(); Weights.Dispose(); }
    }

    private static Taps Upload(Accelerator acc, int[] start, float[][] weights)
    {
        var count = weights.Select(x => x.Length).ToArray();
        var offset = new int[weights.Length]; for (int i = 1; i < offset.Length; i++) offset[i] = offset[i - 1] + count[i - 1];
        return new Taps(acc.Allocate1D(start), acc.Allocate1D(count), acc.Allocate1D(offset), acc.Allocate1D(weights.SelectMany(x => x).ToArray()));
    }

    private sealed class ReferenceKernels(Accelerator acc)
    {
        private static float Round8(float acc) { float f = XFloor(acc + 0.5f); return f < 0f ? 0f : (f > 255f ? 255f : f); }
        private static float XFloor(float v) { float t = (int)v; return t > v ? t - 1f : t; }

        // horizontal pass: IMAGE [h, w, 3] in 0..1 (taken as 8-bit values) -> [h, nw, 3] of 8-bit values
        private static void LanczosHImpl(Index1D idx, FV src, FV dst, ArrayView1D<int, Stride1D.Dense> start, ArrayView1D<int, Stride1D.Dense> count, ArrayView1D<int, Stride1D.Dense> offset, FV weights, int w, int nw)
        {
            int c = idx % 3, x = (idx / 3) % nw, y = idx / (3 * nw);
            int s = start[x], n = count[x], o = offset[x];
            float a = 0f;
            for (int j = 0; j < n; j++) a += weights[o + j] * Round8(src[((long)y * w + s + j) * 3 + c] * 255f);
            dst[idx] = Round8(a);
        }
        // vertical pass: [h, nw, 3] -> [nh, nw, 3] of 8-bit values
        private static void LanczosVImpl(Index1D idx, FV src, FV dst, ArrayView1D<int, Stride1D.Dense> start, ArrayView1D<int, Stride1D.Dense> count, ArrayView1D<int, Stride1D.Dense> offset, FV weights, int nw, int unused)
        {
            int c = idx % 3, x = (idx / 3) % nw, y = idx / (3 * nw);
            int s = start[y], n = count[y], o = offset[y];
            float a = 0f;
            for (int j = 0; j < n; j++) a += weights[o + j] * src[((long)(s + j) * nw + x) * 3 + c];
            dst[idx] = Round8(a);
        }
        // the centre crop to planes [3, th, tw] in [-1, 1]: from 8-bit values (b / 255 * 2 - 1) or from 0..1 (2 v - 1)
        private static void CropImpl(Index1D idx, FV src, FV dst, int w, int left, int top, int tw, int th, int bytes)
        {
            int x = idx % tw, y = (idx / tw) % th, c = idx / (tw * th);
            float v = src[((long)(top + y) * w + left + x) * 3 + c];
            dst[idx] = bytes != 0 ? v / 255f * 2f - 1f : v * 2f - 1f;
        }

        private Action<Index1D, FV, FV, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, FV, int, int>? _h, _v;
        private Action<Index1D, FV, FV, int, int, int, int, int, int>? _crop;

        public void LanczosH(FV src, FV dst, Taps t, int w, int nw, int h)
        {
            _h ??= acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, FV, int, int>(LanczosHImpl);
            _h(3 * h * nw, src, dst, t.Start.View, t.Count.View, t.Offset.View, t.Weights.View, w, nw);
        }
        public void LanczosV(FV src, FV dst, Taps t, int nw, int nh)
        {
            _v ??= acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, FV, int, int>(LanczosVImpl);
            _v(3 * nh * nw, src, dst, t.Start.View, t.Count.View, t.Offset.View, t.Weights.View, nw, 0);
        }
        public void CropToChw(FV src, FV dst, int w, int left, int top, int tw, int th, bool bytes)
        {
            _crop ??= acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, int>(CropImpl);
            _crop(3 * tw * th, src, dst, w, left, top, tw, th, bytes ? 1 : 0);
        }
    }

    // ---- Lanczos (the Pillow algorithm: a separable filter whose support grows with the shrink factor) --------------------------------------------------------------

    private static double LanczosKernel(double x)
    {
        if (x <= -3.0 || x >= 3.0) return 0.0;
        if (x == 0.0) return 1.0;
        double px = Math.PI * x;
        return Math.Sin(px) / px * (Math.Sin(px / 3.0) / (px / 3.0));
    }

    private static (int[] Start, float[][] Weights) Coefficients(int inSize, int outSize)
    {
        double scale = (double)inSize / outSize, filterScale = Math.Max(scale, 1.0), support = 3.0 * filterScale;
        var start = new int[outSize]; var weights = new float[outSize][];
        for (int i = 0; i < outSize; i++)
        {
            double center = (i + 0.5) * scale;
            int min = Math.Max((int)(center - support + 0.5), 0), max = Math.Min((int)(center + support + 0.5), inSize) - min;
            var k = new double[max]; double sum = 0;
            for (int j = 0; j < max; j++) { k[j] = LanczosKernel((j + min - center + 0.5) / filterScale); sum += k[j]; }
            var wt = new float[max];
            for (int j = 0; j < max; j++) wt[j] = (float)(k[j] / sum);
            start[i] = min; weights[i] = wt;
        }
        return (start, weights);
    }

    /// <summary>Lanczos resize of RGBA bytes (the alpha channel is resized with the rest).</summary>
    public static byte[] Lanczos(byte[] rgba, int w, int h, int nw, int nh)
    {
        if (w == nw && h == nh) return rgba;
        var (hs, hw) = Coefficients(w, nw);
        var tmp = new byte[nw * h * 4];                                                // horizontal pass first, rounded to 8 bits like Pillow's
        for (int y = 0; y < h; y++)
            for (int x = 0; x < nw; x++)
                for (int c = 0; c < 4; c++)
                {
                    float acc = 0; var k = hw[x]; int s = hs[x];
                    for (int j = 0; j < k.Length; j++) acc += k[j] * rgba[((long)y * w + s + j) * 4 + c];
                    tmp[((long)y * nw + x) * 4 + c] = (byte)Math.Clamp((int)MathF.Floor(acc + 0.5f), 0, 255);
                }
        var (vs, vw) = Coefficients(h, nh);
        var o = new byte[nw * nh * 4];
        for (int y = 0; y < nh; y++)
            for (int x = 0; x < nw; x++)
                for (int c = 0; c < 4; c++)
                {
                    float acc = 0; var k = vw[y]; int s = vs[y];
                    for (int j = 0; j < k.Length; j++) acc += k[j] * tmp[((long)(s + j) * nw + x) * 4 + c];
                    o[((long)y * nw + x) * 4 + c] = (byte)Math.Clamp((int)MathF.Floor(acc + 0.5f), 0, 255);
                }
        return o;
    }
}
