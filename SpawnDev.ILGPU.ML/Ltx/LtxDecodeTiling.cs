using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Ltx;

using FV = ArrayView1D<float, Stride1D.Dense>;
using Buf = MemoryBuffer1D<float, Stride1D.Dense>;

/// <summary>
/// How an LTX-family video decoder (<see cref="LtxVae"/>, <see cref="Ltx2.Ltx2VideoDecoder"/>) ran its last decode. <paramref name="Tiled"/> false: the whole clip in one pass. Otherwise the
/// decoder ran whole up to checkpoint <paramref name="Start"/> (-1: nothing but the latent's denormalisation; 0: conv_in and the mid block; 1 and 2: that many upsampling stages too) and the
/// rest in <paramref name="TilesT"/> x <paramref name="TilesY"/> x <paramref name="TilesX"/> tiles of that checkpoint's grid, each with a halo of <paramref name="HaloT0"/> / <paramref name="HaloT1"/>
/// frames before / after and <paramref name="HaloS"/> rows and columns around it. <paramref name="PeakBytes"/> and <paramref name="LargestBufferBytes"/> are the plan's own arithmetic;
/// <paramref name="BudgetBytes"/> and <paramref name="LimitBytes"/> what it was held to.
/// </summary>
public sealed record LtxDecodePlan(bool Tiled, int Start, int TilesT, int TilesY, int TilesX, int HaloT0, int HaloT1, int HaloS, long PeakBytes, long LargestBufferBytes, long BudgetBytes, long LimitBytes,
    int PrefixTilesT = 0, int PrefixTilesY = 0, int PrefixTilesX = 0, int PrefixHaloT0 = 0, int PrefixHaloT1 = 0, int PrefixHaloS = 0, int PrefixFrom = -1)
{
    /// <summary>
    /// Two-level: the prefix runs whole to checkpoint <see cref="PrefixFrom"/> (-1: the latent itself), then from there to checkpoint <see cref="Start"/> in <see cref="PrefixTilesT"/> x
    /// <see cref="PrefixTilesY"/> x <see cref="PrefixTilesX"/> tiles of <see cref="PrefixFrom"/>'s grid (halos <see cref="PrefixHaloT0"/> / <see cref="PrefixHaloT1"/> frames, <see cref="PrefixHaloS"/>
    /// cells: <see cref="LtxDecodeTiling.Halos(int, int, bool)"/> of that range) whose exact cores fill a checkpoint store of whole-frame parts, instead of one whole-clip pass to
    /// <see cref="Start"/> (12-10: at 1344x960 x 257 the whole-clip prefix to checkpoint 2 does not fit 6 GiB; from the latent the halos are ~20 cells, so the tiles start later).
    /// </summary>
    public bool PrefixTiled => PrefixTilesT > 0;

    /// <summary>One line for logs: the plan and its arithmetic.</summary>
    public override string ToString() => Tiled
        ? $"tiled from checkpoint {Start}: {TilesT} x {TilesY} x {TilesX} tiles, halo {HaloT0}/{HaloT1} frames {HaloS} px" +
          (PrefixTiled ? $" (prefix: whole to checkpoint {PrefixFrom}, then {PrefixTilesT} x {PrefixTilesY} x {PrefixTilesX} tiles, halo {PrefixHaloT0}/{PrefixHaloT1} frames {PrefixHaloS} cells)" : "") +
          $"; peak {PeakBytes / 1048576} MiB of {BudgetBytes / 1048576}, largest buffer {LargestBufferBytes / 1048576} MiB of {LimitBytes / 1048576}"
        : $"one pass; peak {PeakBytes / 1048576} MiB of {BudgetBytes / 1048576}, largest buffer {LargestBufferBytes / 1048576} MiB of {LimitBytes / 1048576}";
}

/// <summary>A decoder's layers from checkpoint <paramref name="from"/> to <paramref name="to"/> on a box T x H x W (updated to the end level); <paramref name="xOwned"/>, when given, is consumed.</summary>
internal delegate Task<(Buf X, int T, int H, int W)> LtxDecoderRange(FV x, Buf? xOwned, int from, int to, int T, int H, int W);

/// <summary>
/// The size planning and the exact tiled decode shared by the LTX-family video decoders. Both decoders are conv_in to 1024 channels, a mid block of five resnets, three stages of (a
/// residual 2x2x2 upsampler that drops its first doubled frame, five resnets) down to 128 channels, a per-voxel norm and conv_out to 3 x 4 x 4 unpatchified. Every layer is local (per-voxel
/// norms, 3x3x3 convolutions, constants), so a tile computed with a halo as deep as the layers after its cut reach gives its core exactly the one-pass values, whatever the spatial padding
/// (zeros or reflection: a tile's edge is the clip's edge wherever the clip's padding applies). The decoder runs whole up to the latest checkpoint that fits and tiles only the stages after it.
/// The output reaches the caller through a sink: channel-first chunks [3, count, 32 h, 32 w] of [-1, 1] in frame order (the whole clip when it is one pass), each valid until the sink's task
/// completes (the chunk buffer is reused; work the sink queued on it runs first, the accelerator runs in order).
/// </summary>
internal sealed class LtxDecodeTiling
{
    private const int ResnetsPerBlock = 5;
    private readonly Accelerator _acc;
    private readonly LtxKernels _lk;
    private readonly ActivationPool _temps;
    private readonly Action _clearTables;

    /// <summary>True while tiles run (a tile's activations are not the clip's: the decoders' taps stay quiet).</summary>
    public bool Tiling { get; private set; }

    public LtxDecodeTiling(Accelerator accelerator, LtxKernels kernels, ActivationPool temps, Action clearTables)
    {
        _acc = accelerator; _lk = kernels; _temps = temps; _clearTables = clearTables;
    }

    /// <summary>The largest buffer a decode may allocate: the override or the accelerator's limit, and int.MaxValue elements (the kernels index with int).</summary>
    public static long Limit(Accelerator acc, long? maxBufferBytes) => Math.Min(maxBufferBytes ?? acc.MaxBufferLengthInBytes, 4L * int.MaxValue) & ~3L;

    /// <summary>The peak a decode may hold: the override, else 90 % of the free memory the device reports, else (the backend cannot say) three buffers of the limit.</summary>
    public static long Budget(Accelerator acc, long? budgetBytes, long limit)
    {
        if (budgetBytes is long b) return b;
        if (acc.TryGetFreeMemory(out long free)) return free / 10 * 9;
        return limit > long.MaxValue / 3 ? long.MaxValue : 3 * limit;
    }

    /// <summary>Whole frames per device frame buffer of <paramref name="pixels"/> pixels a frame within <paramref name="limit"/> bytes.</summary>
    public static int FramesPerDeviceBuffer(long limit, int pixels)
    {
        long perFrame = 3L * pixels;
        long n = Math.Min(limit / 4, int.MaxValue) / perFrame;
        if (n < 1) throw new ArgumentException($"one {pixels}-pixel frame ({perFrame * 4} bytes) is larger than the device's largest buffer ({limit} bytes)");
        return (int)n;
    }

    public static int Channels(int checkpoint) => checkpoint switch { -1 => 128, 0 => 1024, 1 => 512, 2 => 256, _ => 128 };

    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // Front ends: the three result forms over a decode core (sinkBytes = the device memory the sink holds, so the plan counts it)

    /// <summary>
    /// The output size of a decode resized to <paramref name="resize"/> (null or the decoded size: none): the official multi-scale recipe's final resize (see <see cref="LtxKernels.FrameRgbaResized"/>).
    /// </summary>
    private static (bool On, int H, int W) Out(int h, int w, (int Width, int Height)? resize)
    {
        if (resize is not { } r || (r.Width == 32 * w && r.Height == 32 * h)) return (false, 32 * h, 32 * w);
        if (r.Width < 1 || r.Height < 1) throw new ArgumentException($"resize to {r.Width}x{r.Height}: both sides must be positive");
        return (true, r.Height, r.Width);
    }

    /// <summary>
    /// The video [3, F, 32 h, 32 w] as one host array (one pass: the read-back array itself; tiles: each chunk's planes read straight into place); with <paramref name="resize"/>, [3, F, H, W] at that size
    /// (the recipe's bilinear over the clamped 0..1 frames, back in [-1, 1]), a frame at a time through one device frame.
    /// </summary>
    public async Task<float[]> HostAsync(int Fz, int h, int w, Func<long, Func<FV, int, int, Task>, Task> core, (int Width, int Height)? resize = null)
    {
        var (rs, oH, oW) = Out(h, w, resize);
        int frames = 8 * (Fz - 1) + 1, pixels = oH * oW;
        long total = 3L * frames * pixels;
        if (total > Array.MaxLength) throw new ArgumentException($"a {oW}x{oH} x {frames} clip is {total} floats, more than one .NET array holds: decode to RGBA frames or to device frame parts");
        float[]? result = null;
        long plane = (long)frames * pixels;
        Buf? one = null;
        try
        {
            await core(rs ? 12L * pixels : 0, async (video, first, count) =>
            {
                await _acc.SynchronizeAsync();
                if (rs)
                {
                    result ??= new float[total];
                    one ??= _acc.Allocate1D<float>(3L * pixels);
                    for (int f = 0; f < count; f++)
                    {
                        _lk.FramePlanesResized(video, one.View, count, f, 32 * h, 32 * w, oH, oW);
                        for (int c = 0; c < 3; c++) await one.View.SubView((long)c * pixels, pixels).CopyToHostAsync(result, c * plane + (long)(first + f) * pixels);
                    }
                    return;
                }
                if (first == 0 && count == frames) { result = await video.CopyToHostAsync(); return; }
                result ??= new float[total];
                for (int c = 0; c < 3; c++)
                    await video.SubView((long)c * count * pixels, (long)count * pixels).CopyToHostAsync(result, c * plane + (long)first * pixels);
            });
        }
        finally { one?.Dispose(); }                                                                     // drained: its last frame was read back
        return result!;
    }

    /// <summary>RGBA bytes, one array per frame, converted on the device and read back a frame at a time (<see cref="Wan.WanVideo.GetFrameRgba"/>'s rounding).</summary>
    public async Task<byte[][]> RgbaAsync(int Fz, int h, int w, Func<long, Func<FV, int, int, Task>, Task> core, (int Width, int Height)? resize = null)
    {
        var (rs, oH, oW) = Out(h, w, resize);
        int frames = 8 * (Fz - 1) + 1, pixels = oH * oW;
        var o = new byte[frames][];
        MemoryBuffer1D<int, Stride1D.Dense>? packed = null;
        try
        {
            await core(4L * pixels, async (video, first, count) =>
            {
                packed ??= _acc.Allocate1D<int>(pixels);
                for (int f = 0; f < count; f++)
                {
                    if (rs) _lk.FrameRgbaResized(video, packed.View, count, 32 * h, 32 * w, f, oH, oW);
                    else _lk.FrameRgba(video, packed.View, count, pixels, f);
                    var ints = await packed.View.CopyToHostAsync();
                    o[first + f] = new byte[pixels * 4];
                    Buffer.BlockCopy(ints, 0, o[first + f], 0, o[first + f].Length);
                }
            });
        }
        finally { packed?.Dispose(); }                                                                  // drained: the last frame was read back
        return o;
    }

    /// <summary>
    /// The frames [F, 32 h, 32 w, 3] in 0..1 (ComfyUI's IMAGE) on the device in consecutive buffers of whole frames within <paramref name="limit"/> each (one when the clip fits one);
    /// <paramref name="single"/> throws up front when it would take more than one.
    /// </summary>
    public async Task<IReadOnlyList<Buf>> PartsAsync(int Fz, int h, int w, long limit, bool single, string partsApi, Func<long, Func<FV, int, int, Task>, Task> core, (int Width, int Height)? resize = null)
    {
        var (rs, oH, oW) = Out(h, w, resize);
        int frames = 8 * (Fz - 1) + 1, pixels = oH * oW;
        int perPart = FramesPerDeviceBuffer(limit, pixels);
        if (single && perPart < frames)
            throw new ArgumentException($"the {oW}x{oH} x {frames} frames ({12L * frames * pixels} bytes) are larger than one device buffer ({limit} bytes): use {partsApi}");
        var parts = new List<Buf>();
        try
        {
            await core(12L * frames * pixels, (video, first, count) =>
            {
                if (parts.Count == 0)
                {
                    _temps.Trim();                                                                      // no idle activation beside the frames the caller keeps
                    parts.AddRange(AllocateFrameParts(_acc, frames, pixels, perPart));
                }
                if (rs) WriteFramesResized(_lk, video, first, count, 32 * h, 32 * w, oH, oW, parts, perPart);
                else WriteFrames(_lk, video, first, count, pixels, parts, perPart, frames);
                return Task.CompletedTask;
            });
            await _acc.SynchronizeAsync();                                                              // the decoded video went back to the pool: drain before the caller uses the frames
        }
        catch
        {
            await _acc.SynchronizeAsync();
            foreach (var p in parts) p.Dispose();
            throw;
        }
        return parts;
    }

    /// <summary>
    /// The frames as packed RGBA8 on the device (one int a pixel, <see cref="LtxKernels.FrameRgba"/>'s rounding) in consecutive buffers of whole frames within <paramref name="limit"/>:
    /// the sink holds 4 bytes a pixel instead of the float frames' 12, so the decode plan gets the difference (12-10: TJ's 1344x960 x 257 planned 3,080 tiles around 3.8 GB of float
    /// frames; 108 around 1.3 GB of RGBA).
    /// </summary>
    public async Task<IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>> RgbaPartsAsync(int Fz, int h, int w, long limit, Func<long, Func<FV, int, int, Task>, Task> core, int? framesPerPart = null, RgbaRounding rounding = RgbaRounding.Round,
        (int Width, int Height)? resize = null)
    {
        var (rs, oH, oW) = Out(h, w, resize);
        int frames = 8 * (Fz - 1) + 1, pixels = oH * oW;
        long perPartL = Math.Min(limit / 4, int.MaxValue) / pixels;
        if (perPartL < 1) throw new ArgumentException($"one {pixels}-pixel RGBA frame ({4L * pixels} bytes) is larger than the device's largest buffer ({limit} bytes)");
        int perPart = framesPerPart is int fp ? Math.Clamp(fp, 1, (int)perPartL) : (int)perPartL;
        var parts = new List<MemoryBuffer1D<int, Stride1D.Dense>>();
        try
        {
            await core(4L * frames * pixels, (video, first, count) =>
            {
                if (parts.Count == 0)
                {
                    _temps.Trim();                                                                      // no idle activation beside the frames the caller keeps
                    for (int f0 = 0; f0 < frames; f0 += perPart) parts.Add(_acc.Allocate1D<int>((long)Math.Min(perPart, frames - f0) * pixels));
                }
                for (int f = 0; f < count; f++)
                {
                    int g = first + f, part = g / perPart, at = g - part * perPart;
                    var dst = parts[part].View.SubView((long)at * pixels, pixels);
                    if (rs) _lk.FrameRgbaResized(video, dst, count, 32 * h, 32 * w, f, oH, oW, rounding);
                    else _lk.FrameRgba(video, dst, count, pixels, f, rounding);
                }
                return Task.CompletedTask;
            });
            await _acc.SynchronizeAsync();                                                              // the decoded video went back to the pool: drain before the caller uses the frames
        }
        catch
        {
            await _acc.SynchronizeAsync();
            foreach (var p in parts) p.Dispose();
            throw;
        }
        return parts;
    }

    /// <summary>The clip's frame buffers: consecutive buffers of <paramref name="perPart"/> whole frames ([n, pixels, 3] each), the last one shorter.</summary>
    public static List<Buf> AllocateFrameParts(Accelerator acc, int frames, int pixels, int perPart)
    {
        var parts = new List<Buf>();
        for (int f0 = 0; f0 < frames; f0 += perPart) parts.Add(acc.Allocate1D<float>(3L * Math.Min(perPart, frames - f0) * pixels));
        return parts;
    }

    /// <summary>
    /// Frames [<paramref name="first"/>, first + <paramref name="count"/>) of the clip, given as a channel-first chunk [3, count, pixels] in [-1, 1], into the frame buffers as ComfyUI's IMAGE
    /// (clamp((x + 1) / 2, 0, 1)); a chunk may straddle two buffers.
    /// </summary>
    public static void WriteFrames(LtxKernels lk, FV chunk, int first, int count, int pixels, IReadOnlyList<Buf> parts, int perPart, int frames)
    {
        if (parts.Count == 1 && first == 0 && count == frames) { lk.FramesNhwc01(chunk, parts[0].View, frames, pixels, 0); return; }
        for (int f = first; f < first + count;)
        {
            int part = f / perPart, at = f - part * perPart, n = Math.Min(first + count - f, perPart - at);
            lk.ChunkFramesNhwc01(chunk, parts[part].View, count, f - first, n, pixels, at);
            f += n;
        }
    }

    /// <summary><see cref="WriteFrames"/> resized from <paramref name="sH"/> x <paramref name="sW"/> to the parts' <paramref name="oH"/> x <paramref name="oW"/> (the recipe's final bilinear resize).</summary>
    public static void WriteFramesResized(LtxKernels lk, FV chunk, int first, int count, int sH, int sW, int oH, int oW, IReadOnlyList<Buf> parts, int perPart)
    {
        for (int f = first; f < first + count;)
        {
            int part = f / perPart, at = f - part * perPart, n = Math.Min(first + count - f, perPart - at);
            lk.ChunkFramesNhwc01Resized(chunk, parts[part].View, count, f - first, n, sH, sW, oH, oW, at);
            f += n;
        }
    }

    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // The tiled decode

    /// <summary>
    /// Run <paramref name="plan"/> (tiled) from the denormalised latent voxels <paramref name="x0"/> [Fz, h, w, 128] (consumed): the prefix whole, then each tile's box through the rest and
    /// its exact core into the frame chunk handed to <paramref name="sink"/>. <paramref name="head"/> turns checkpoint 3 (consumed) into video [3, T, 4H, 4W].
    /// </summary>
    public async Task TiledAsync(LtxDecodePlan plan, Buf x0, int Fz, int h, int w, LtxDecoderRange run, Func<Buf, int, int, int, Buf> head, Func<FV, int, int, Task> sink)
    {
        int s = plan.Start, level = Math.Max(s, 0), m = 1 << (3 - level);
        int Ts = Fz, Hs = h, Ws = w;
        int Cs = Channels(s), Hp = 32 * h, Wp = 32 * w;
        // checkpoint s: one buffer (the prefix whole, or the latent itself), or consecutive parts of whole frames (the prefix in tiles)
        var store = new List<(Buf B, int F0, int N)>();
        if (s != -1 && plan.PrefixTiled)
        {
            await PrefixTiledAsync(plan, x0, Fz, h, w, run, store);
            Ts = store.Sum(p => p.N); Hs = h << s; Ws = w << s;
        }
        else
        {
            Buf xs = x0;
            if (s != -1) (xs, Ts, Hs, Ws) = await run(x0.View, x0, -1, s, Ts, Hs, Ws);                   // the prefix, whole
            store.Add((xs, 0, Ts));
        }
        await _acc.SynchronizeAsync();
        _clearTables();
        _temps.Trim();
        var tR = Ranges(Ts, plan.TilesT); var yR = Ranges(Hs, plan.TilesY); var xR = Ranges(Ws, plan.TilesX);
        int chunkFrames = tR.Max(r => OutFrames(r.A, r.B, m).Count);
        var chunk = _temps.GetFresh(3L * chunkFrames * Hp * Wp);
        (int, int, int) shape = default;
        Tiling = true;
        try
        {
            foreach (var (a, b) in tR)
            {
                var (f0, nf) = OutFrames(a, b, m);
                int ta = Math.Max(0, a - plan.HaloT0), tb = Math.Min(Ts, b + plan.HaloT1);
                foreach (var (y0, y1) in yR)
                {
                    int ya = Math.Max(0, y0 - plan.HaloS), yb = Math.Min(Hs, y1 + plan.HaloS);
                    foreach (var (x0c, x1c) in xR)
                    {
                        int xa = Math.Max(0, x0c - plan.HaloS), xb = Math.Min(Ws, x1c + plan.HaloS);
                        int T = tb - ta, H = yb - ya, W = xb - xa;
                        if (shape != (T, H, W)) { await _acc.SynchronizeAsync(); _clearTables(); shape = (T, H, W); }   // one shape's tables at a time
                        FV xin; Buf? own = null;
                        int inPart = store.FindIndex(p => p.F0 <= ta && tb <= p.F0 + p.N);
                        if (H == Hs && W == Ws && inPart >= 0)                                          // a whole-frame slab inside one part is contiguous: read in place
                            xin = store[inPart].B.View.SubView((long)(ta - store[inPart].F0) * Hs * Ws * Cs, (long)T * Hs * Ws * Cs);
                        else
                        {
                            own = _temps.Get((long)T * H * W * Cs);
                            foreach (var p in store)
                            {
                                int fs = Math.Max(ta, p.F0), fe = Math.Min(tb, p.F0 + p.N);
                                if (fs >= fe) continue;
                                _lk.BoxChannelLast(p.B.View, own.View.SubView((long)(fs - ta) * H * W * Cs, (long)(fe - fs) * H * W * Cs), Hs, Ws, fs - p.F0, ya, xa, fe - fs, H, W, Cs);
                            }
                            xin = own.View;
                        }
                        Buf x;
                        (x, T, H, W) = await run(xin, own, s, 3, T, H, W);
                        var video = head(x, T, H, W);                                                   // [3, T, 4H, 4W] of the box
                        // the core: output frames [f0, f0 + nf) are the box's local frames from f0 - m * ta (the box's first doubled frame is dropped like the clip's); pixels 4 m apart per cell
                        _lk.BoxPlanes(video.View, T, 4 * H, 4 * W, f0 - m * ta, 4 * m * (y0 - ya), 4 * m * (x0c - xa),
                            chunk.View, nf, Hp, Wp, 0, 4 * m * y0, 4 * m * x0c, nf, 4 * m * (y1 - y0), 4 * m * (x1c - x0c));
                        _temps.Drop(video); _temps.Flush();
                    }
                }
                await sink(chunk.View.SubView(0, 3L * nf * Hp * Wp), f0, nf);
            }
        }
        finally
        {
            Tiling = false;
            _temps.Drop(chunk); foreach (var p in store) _temps.Drop(p.B); _temps.Flush();
        }
    }

    /// <summary>Tests: whole frames per part of a tiled prefix's checkpoint store (at most what the buffer limit allows), so a small clip splits into several parts.</summary>
    internal int? StoreFramesPerPart { get; set; }

    /// <summary>
    /// The two-level decode's prefix: the decoder from the latent voxels <paramref name="x0"/> [Fz, h, w, 128] (consumed) whole to checkpoint p = <paramref name="plan"/>.PrefixFrom, then from p
    /// to s = Start in tiles of p's grid with the halos of that range; each tile's exact core goes into <paramref name="store"/>, consecutive parts of whole frames of checkpoint s (channel-last),
    /// each within the buffer limit. With m = 2^(stages from p to s): global frame f is the box's local frame f - m * ta (the box's first doubled frame is dropped, as the clip's); rows and columns scale by m.
    /// </summary>
    private async Task PrefixTiledAsync(LtxDecodePlan plan, Buf x0, int Fz, int h, int w, LtxDecoderRange run, List<(Buf B, int F0, int N)> store)
    {
        int s = plan.Start, pf = plan.PrefixFrom, mp = 1 << (s - Math.Max(pf, 0)), Cs = Channels(s), Cp = Channels(pf);
        int Ts = Fz; for (int k = 0; k < s; k++) Ts = 2 * Ts - 1;
        int Hs = h << s, Ws = w << s;
        Buf src = x0; int Tp = Fz, Hq = h, Wq = w;
        if (pf != -1)
        {
            (src, Tp, Hq, Wq) = await run(x0.View, x0, -1, pf, Fz, h, w);                                // whole to p (x0 is consumed)
            await _acc.SynchronizeAsync(); _clearTables(); _temps.Trim();
        }
        long limit = plan.LimitBytes > 0 ? plan.LimitBytes : Limit(_acc, null);
        long perPartL = Math.Max(1, Math.Min(limit / 4, int.MaxValue) / ((long)Hs * Ws * Cs));
        int perPart = (int)Math.Min(StoreFramesPerPart is int sp ? Math.Clamp(sp, 1, perPartL) : perPartL, Ts);
        try
        {
            for (int f0 = 0; f0 < Ts; f0 += perPart) store.Add((_temps.GetFresh((long)Math.Min(perPart, Ts - f0) * Hs * Ws * Cs), f0, Math.Min(perPart, Ts - f0)));
            var tR = Ranges(Tp, plan.PrefixTilesT); var yR = Ranges(Hq, plan.PrefixTilesY); var xR = Ranges(Wq, plan.PrefixTilesX);
            (int, int, int) shape = default;
            Tiling = true;
            foreach (var (a, b) in tR)
            {
                var (f0c, nfc) = OutFrames(a, b, mp);
                int ta = Math.Max(0, a - plan.PrefixHaloT0), tb = Math.Min(Tp, b + plan.PrefixHaloT1);
                foreach (var (y0, y1) in yR)
                {
                    int ya = Math.Max(0, y0 - plan.PrefixHaloS), yb = Math.Min(Hq, y1 + plan.PrefixHaloS);
                    foreach (var (x0c, x1c) in xR)
                    {
                        int xa = Math.Max(0, x0c - plan.PrefixHaloS), xb = Math.Min(Wq, x1c + plan.PrefixHaloS);
                        int T = tb - ta, H = yb - ya, W = xb - xa;
                        if (shape != (T, H, W)) { await _acc.SynchronizeAsync(); _clearTables(); shape = (T, H, W); }   // one shape's tables at a time
                        var own = _temps.Get((long)T * H * W * Cp);
                        _lk.BoxChannelLast(src.View, own.View, Hq, Wq, ta, ya, xa, T, H, W, Cp);
                        Buf x;
                        (x, T, H, W) = await run(own.View, own, pf, s, T, H, W);                         // own is consumed
                        foreach (var p in store)
                        {
                            int fs = Math.Max(f0c, p.F0), fe = Math.Min(f0c + nfc, p.F0 + p.N);
                            if (fs >= fe) continue;
                            _lk.PutBoxChannelLast(x.View, p.B.View, H, W, fs - mp * ta, mp * (y0 - ya), mp * (x0c - xa), fe - fs, mp * (y1 - y0), mp * (x1c - x0c),
                                Hs, Ws, fs - p.F0, mp * y0, mp * x0c, Cs);
                        }
                        _temps.Drop(x); _temps.Flush();
                    }
                }
            }
        }
        catch
        {
            await _acc.SynchronizeAsync();
            foreach (var p in store) _temps.Drop(p.B);
            store.Clear();
            throw;
        }
        finally
        {
            Tiling = false;
            _temps.Drop(src); _temps.Flush();
        }
    }

    /// <summary>The output frames the checkpoint frames [a, b) produce, m = 2^(upsamplers after it): frame t gives [m t - m + 1, m t] (the first doubled frame is dropped at each stage).</summary>
    private static (int First, int Count) OutFrames(int a, int b, int m)
    {
        int first = a == 0 ? 0 : m * a - m + 1, last = m * (b - 1);
        return (first, last - first + 1);
    }

    private static List<(int A, int B)> Ranges(int n, int tiles)
    {
        int core = (n + tiles - 1) / tiles;
        var r = new List<(int, int)>();
        for (int a = 0; a < n; a += core) r.Add((a, Math.Min(n, a + core)));
        return r;
    }

    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // The plan

    /// <summary>
    /// How far a wrong value at a tile's cut spreads by the end of the decoder, in output-level cells, for a run from checkpoint <paramref name="from"/>: each 3x3x3 convolution adds one
    /// cell, each upsampler doubles the reach (in time: the first doubled frame is dropped, so the reach from the start becomes 2c - 1, from the end 2c).
    /// </summary>
    internal static (int Start, int End, int Space) Reach(int from) => Reach(from, 3, true);

    /// <summary>
    /// <see cref="Reach(int)"/> for the decoder from checkpoint <paramref name="from"/> to checkpoint <paramref name="to"/> (in cells of <paramref name="to"/>'s level), then the head's conv_out
    /// when <paramref name="head"/>: the two-level tiled decode's prefix tiles (latent -> checkpoint s) run a part of the decoder and need only its reach.
    /// </summary>
    internal static (int Start, int End, int Space) Reach(int from, int to, bool head)
    {
        int cs = 0, ce = 0, c = 0;
        if (from == -1) { cs += 1 + 2 * ResnetsPerBlock; ce = cs; c = cs; }                            // conv_in + the mid block's convolutions
        for (int stage = Math.Max(from, 0); stage < to; stage++)
        {
            cs += 1; ce += 1; c += 1;                                                                   // the upsampler's convolution
            cs = 2 * cs - 1; ce *= 2; c *= 2;
            cs += 2 * ResnetsPerBlock; ce += 2 * ResnetsPerBlock; c += 2 * ResnetsPerBlock;
        }
        return head ? (cs + 1, ce + 1, c + 1) : (cs, ce, c);                                            // conv_out
    }

    /// <summary>The halos at checkpoint <paramref name="from"/>'s level that cover <see cref="Reach(int)"/>: (frames before, frames after, rows / columns).</summary>
    internal static (int T0, int T1, int S) Halos(int from) => Halos(from, 3, true);

    /// <summary>The halos at checkpoint <paramref name="from"/>'s level that cover <see cref="Reach(int, int, bool)"/> of the run to <paramref name="to"/> (the prefix tiles of a two-level decode).</summary>
    internal static (int T0, int T1, int S) Halos(int from, int to, bool head)
    {
        var (cs, ce, c) = Reach(from, to, head);
        int m = 1 << (Math.Max(to, 0) - Math.Max(from, 0));                                             // to's cells a from cell becomes (time: the first doubled frame is dropped)
        // the core's first output frame is local m * halo - m + 1 (OutFrames): it must be past the cs frames the cut spoils; its last is m * halo frames before the box's end
        return ((cs + m - 1 + m - 1) / m, (ce + m - 1) / m, (c + m - 1) / m);
    }

    /// <summary>Peak bytes and largest buffer of the decoder from checkpoint <paramref name="from"/> to <paramref name="to"/> (then the head and the sink's buffer when <paramref name="head"/>) on a
    /// box of T x H x W at <paramref name="from"/>'s level, with <paramref name="resident"/> bytes held throughout. Mirrors the decoders' allocations (the pool frees idle buffers on a new size).</summary>
    internal static (long Peak, long Largest) Footprint(int from, int to, bool head, long T, long H, long W, long resident, long sinkBytes)
    {
        long live = resident, tables = 0, peak = resident, largest = 0;
        void Alloc(long b) { live += b; largest = Math.Max(largest, b); peak = Math.Max(peak, live + tables); }
        void Free(long b) => live -= b;
        void Table(long vox) { long b = vox * 27 * 4; tables += b; largest = Math.Max(largest, b); peak = Math.Max(peak, live + tables); }
        void Resnets(long r, long c) { Alloc(r * c * 4); Alloc(r * c * 4); Free(2 * r * c * 4); }     // x plus two temporaries
        long R = T * H * W, ch = Channels(from);
        Alloc(R * ch * 4);                                                                              // the input
        if (from == -1)
        {
            Table(R); Alloc(R * 1024 * 4); Free(R * ch * 4); ch = 1024;
            Resnets(R, ch);
            from = 0;
        }
        else if (to > from) Table(R);
        for (int stage = from; stage < to; stage++)
        {
            long R2 = (2 * T - 1) * 4 * H * W;
            Alloc(R * 4 * ch * 4); Alloc(R2 * (ch / 2) * 4); Free(R * 4 * ch * 4); Free(R * ch * 4);   // conv, shuffle, then the conv and the input go
            T = 2 * T - 1; H *= 2; W *= 2; R = R2; ch /= 2;
            Table(R);
            Resnets(R, ch);
        }
        if (head)
        {
            Alloc(R * ch * 4); Free(R * ch * 4);                                                        // the norm, then the input goes
            Alloc(R * 48 * 4); Free(R * ch * 4);                                                        // conv_out, the norm goes
            Alloc(R * 48 * 4); Free(R * 48 * 4);                                                        // unpatchify, conv_out goes
            Alloc(sinkBytes);
        }
        return (peak, largest);
    }

    /// <summary>
    /// One pass when it fits; else the latest checkpoint whose prefix fits, with the cheapest tiling (least recomputed halo) whose worst tile fits. A box is never narrower than
    /// min(the grid, core + 2 halos of 7 or more), so reflection padding (2 cells at least) always has room.
    /// </summary>
    internal static LtxDecodePlan PlanFor(int Fz, int h, int w, long sinkBytes, long limit, long budget, string what = "the LTX VAE")
    {
        bool Fits((long Peak, long Largest) f) => f.Peak <= budget && f.Largest <= limit;
        var one = Footprint(-1, 3, true, Fz, h, w, 0, sinkBytes);
        if (Fits(one)) return new LtxDecodePlan(false, 3, 1, 1, 1, 0, 0, 0, one.Peak, one.Largest, budget, limit);
        int Hp = 32 * h, Wp = 32 * w;
        // per axis and tile count: the largest box and the sum of the boxes (the recomputed volume is the product of the sums)
        static (long Max, long Sum)[] Axis(long n, int before, int after)
        {
            var o = new (long, long)[n + 1];
            for (int k = 1; k <= n; k++)
            {
                long core = (n + k - 1) / k, mx = 0, sum = 0;
                for (long a = 0; a < n; a += core) { long box = Math.Min(n, a + core + after) - Math.Max(0, a - before); mx = Math.Max(mx, box); sum += box; }
                o[k] = (mx, sum);
            }
            return o;
        }
        // the cheapest tiling (least recomputed volume) of a T x H x W grid whose worst tile fits: for each Y x X split, the fewest frame tiles that fit (fewer = less halo)
        static (int T, int Y, int X)? Search((long Max, long Sum)[] at, (long Max, long Sum)[] ay, (long Max, long Sum)[] ax, long T, long H, long W, Func<int, int, int, bool> fits)
        {
            (int T, int Y, int X)? best = null; double bestCost = double.MaxValue;
            for (int nY = 1; nY <= H; nY++)
                for (int nX = 1; nX <= W; nX++)
                {
                    if (!fits((int)T, nY, nX)) continue;
                    int lo = 1, hi = (int)T;
                    while (lo < hi) { int mid = (lo + hi) / 2; if (fits(mid, nY, nX)) hi = mid; else lo = mid + 1; }
                    double cost = (double)at[lo].Sum * ay[nY].Sum * ax[nX].Sum;
                    if (cost < bestCost) { bestCost = cost; best = (lo, nY, nX); }
                }
            return best;
        }
        static long Frames(int Fz, int s) => s <= 0 ? Fz : (1L << s) * (Fz - 1) + 1;
        for (int s = 2; s >= -1; s--)
        {
            int level = Math.Max(s, 0), m = 1 << (3 - level);
            long Ts = Frames(Fz, s), Hs = (long)h << level, Ws = (long)w << level;
            long xsBytes = Ts * Hs * Ws * Channels(s) * 4;
            var (h0, h1, hs) = Halos(s);
            var at = Axis(Ts, h0, h1); var ay = Axis(Hs, hs, hs); var ax = Axis(Ws, hs, hs);
            // the stage tiles from s with `resident` held (checkpoint s and whatever else lives through them)
            bool StageFits(int nT, int nY, int nX)
            {
                long coreT = (Ts + nT - 1) / nT, chunk = 3L * m * coreT * Hp * Wp * 4;
                if (chunk > limit) return false;
                return Fits(Footprint(s, 3, true, at[nT].Max, ay[nY].Max, ax[nX].Max, xsBytes + chunk + sinkBytes, 0));
            }
            (long Peak, long Largest) StageFootprint((int T, int Y, int X) b)
            {
                long coreTb = (Ts + b.T - 1) / b.T, chunkB = 3L * m * coreTb * Hp * Wp * 4;
                return Footprint(s, 3, true, at[b.T].Max, ay[b.Y].Max, ax[b.X].Max, xsBytes + chunkB + sinkBytes, 0);
            }
            var prefix = Footprint(-1, s, false, Fz, h, w, 0, 0);
            if (Fits(prefix))
            {
                if (Search(at, ay, ax, Ts, Hs, Ws, StageFits) is not { } bt) continue;
                var f = StageFootprint(bt);
                return new LtxDecodePlan(true, s, bt.T, bt.Y, bt.X, h0, h1, hs, Math.Max(prefix.Peak, f.Peak), Math.Max(prefix.Largest, f.Largest), budget, limit);
            }
            // Two-level (12-10, Plans/ltx-decode-two-level-tiling-2026-12-10.md): the whole-clip prefix to s does not fit, so run it whole only to an earlier checkpoint p and from p to s
            // in tiles whose cores fill a store of checkpoint s in whole-frame parts (each frame within the limit); then the stage tiles from s, holding the store.
            if (s < 1 || Hs * Ws * Channels(s) * 4 > limit) continue;
            var stage = Search(at, ay, ax, Ts, Hs, Ws, StageFits);
            if (stage is not { } st) continue;
            for (int pf = s - 1; pf >= -1; pf--)
            {
                (long Peak, long Largest) whole = pf == -1 ? ((long)Fz * h * w * 128 * 4, (long)Fz * h * w * 128 * 4) : Footprint(-1, pf, false, Fz, h, w, 0, 0);   // to -1: just the latent
                if (!Fits(whole)) continue;
                int lp = Math.Max(pf, 0);
                long Tq = Frames(Fz, pf), Hq = (long)h << lp, Wq = (long)w << lp, xpBytes = Tq * Hq * Wq * Channels(pf) * 4;
                var (q0, q1, qs) = Halos(pf, s, false);
                var pt = Axis(Tq, q0, q1); var py = Axis(Hq, qs, qs); var px = Axis(Wq, qs, qs);
                int pfc = pf;
                bool PrefixFits(int nT, int nY, int nX) => Fits(Footprint(pfc, s, false, pt[nT].Max, py[nY].Max, px[nX].Max, xpBytes + xsBytes, 0));
                if (Search(pt, py, px, Tq, Hq, Wq, PrefixFits) is not { } pb) continue;
                var fp = Footprint(pf, s, false, pt[pb.T].Max, py[pb.Y].Max, px[pb.X].Max, xpBytes + xsBytes, 0);
                var fs = StageFootprint(st);
                return new LtxDecodePlan(true, s, st.T, st.Y, st.X, h0, h1, hs, Math.Max(whole.Peak, Math.Max(fp.Peak, fs.Peak)), Math.Max(whole.Largest, Math.Max(fp.Largest, fs.Largest)),
                    budget, limit, pb.T, pb.Y, pb.X, q0, q1, qs, pf);
            }
        }
        throw new InvalidOperationException($"{what} cannot decode a {32 * w}x{32 * h} x {8 * (Fz - 1) + 1} clip within {budget} bytes of device memory and {limit}-byte buffers: " +
            $"even its smallest tiles do not fit (one pass needs {one.Peak} bytes, buffers of {one.Largest})");
    }
}
