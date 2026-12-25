using ILGPU;
using ILGPU.Runtime;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// ComfyUI's IMAGE layout on the device, both ways (rule 4: pictures stay on the GPU): [frames, H, W, 3] channel-last in 0..1 against the VAEs' channel-first
/// [3, frames, H, W] in [-1, 1]. To an IMAGE: clamp((x + 1) / 2, 0, 1) (ComfyUI's VAEDecode); from one: x * 2 - 1 (ComfyUI's VAE.process_input).
/// And against the packed pixels of canvases and PNG files, four bytes in one int, red lowest: a page's picture reaches a pipeline and comes back without passing through .NET.
/// </summary>
public sealed class ImageTensorKernels : IDisposable
{
    private readonly Accelerator _acc;
    private Action<Index1D, FV, FV, int, int, int>? _to;
    private Action<Index1D, FV, FV, int, int>? _from;
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, FV, FV>? _fromRgba;
    private Action<Index1D, FV, ArrayView1D<int, Stride1D.Dense>>? _toRgba;
    private MemoryBuffer1D<float, Stride1D.Dense>? _levels;

    public ImageTensorKernels(Accelerator accelerator) => _acc = accelerator;

    // one value of the IMAGE per thread: o[(first + f) * pixels + p, c] = clamp((video[c, f, p] + 1) / 2, 0, 1)
    internal static void ToImage01Impl(Index1D i, FV video, FV o, int frames, int pixels, int first)
    {
        int c = i % 3, p = (i / 3) % pixels, f = i / (3 * pixels);
        float q = (video[(long)c * frames * pixels + (long)f * pixels + p] + 1f) * 0.5f;
        o[((long)(first + f) * pixels + p) * 3 + c] = q < 0f ? 0f : (q > 1f ? 1f : q);
    }
    private static void FromImage01Impl(Index1D i, FV image, FV o, int frames, int pixels)
    {
        int c = i % 3, p = (i / 3) % pixels, f = i / (3 * pixels);
        o[(long)c * frames * pixels + (long)f * pixels + p] = image[i] * 2f - 1f;
    }

    /// <summary>
    /// Channel-first [3, <paramref name="frames"/>, pixels] in [-1, 1] into the IMAGE <paramref name="o"/> [.., pixels, 3] in 0..1 at frame <paramref name="first"/>
    /// (a chunk of a longer video lands at its offset).
    /// </summary>
    public void ToImage01(FV video, FV o, int frames, int pixels, int first = 0)
    {
        _to ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(ToImage01Impl);
        _to(3 * frames * pixels, video, o, frames, pixels, first);
    }

    /// <summary>The IMAGE <paramref name="image"/> [<paramref name="frames"/>, pixels, 3] in 0..1 into channel-first <paramref name="o"/> [3, frames, pixels] in [-1, 1].</summary>
    public void FromImage01(FV image, FV o, int frames, int pixels)
    {
        _from ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(FromImage01Impl);
        _from(3 * frames * pixels, image, o, frames, pixels);
    }

    // (c << 3), not 8 * c: Microsoft's older shader compiler folds the product with a remainder in it wrongly
    private static void FromRgbaImpl(Index1D i, ArrayView1D<int, Stride1D.Dense> rgba, FV levels, FV o) => o[i] = levels[(rgba[i / 3] >> ((i % 3) << 3)) & 0xFF];

    private static int Level(float v)
    {
        int level = (int)(v * 255f + 0.5f);
        return level < 0 ? 0 : (level > 255 ? 255 : level);
    }
    private static void ToRgbaImpl(Index1D i, FV image, ArrayView1D<int, Stride1D.Dense> o)
    {
        int at = 3 * i;
        o[i] = Level(image[at]) | (Level(image[at + 1]) << 8) | (Level(image[at + 2]) << 16) | (255 << 24);
    }

    /// <summary>
    /// Packed pixels (one int each, red in its lowest byte) into the IMAGE <paramref name="o"/> [pixels, 3] in 0..1; the fourth byte is ignored. Exactly byte / 255f on every backend: the values come from a table, because WGSL
    /// allows a division to be off by a little, and the picture would then not be the one that is drawn from the bytes. (Worf)
    /// </summary>
    public void FromRgba(ArrayView1D<int, Stride1D.Dense> rgba, FV o)
    {
        if (o.Length != 3 * rgba.Length) throw new ArgumentException($"{rgba.Length} pixels need an IMAGE of {3 * rgba.Length} values, not {o.Length}", nameof(o));
        if (_levels == null) { var table = new float[256]; for (int b = 0; b < 256; b++) table[b] = b / 255f; _levels = _acc.Allocate1D(table); }
        _fromRgba ??= _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, FV, FV>(FromRgbaImpl);
        _fromRgba((int)o.Length, rgba, _levels.View, o);
    }

    /// <summary>The IMAGE <paramref name="image"/> [pixels, 3] into packed pixels (one int each, red in its lowest byte), rounded and held in 0..255 as the pipelines do it that hand out bytes; the fourth byte is 255. (Worf)</summary>
    public void ToRgba(FV image, ArrayView1D<int, Stride1D.Dense> o)
    {
        if (image.Length != 3 * o.Length) throw new ArgumentException($"an IMAGE of {image.Length} values is not one of {o.Length} pixels", nameof(o));
        _toRgba ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, ArrayView1D<int, Stride1D.Dense>>(ToRgbaImpl);
        _toRgba((int)o.Length, image, o);
    }

    /// <summary>Frees the table of <see cref="FromRgba"/>, the only memory held here. Not before the device is done with what was queued.</summary>
    public void Dispose() { _levels?.Dispose(); _levels = null; }
}
