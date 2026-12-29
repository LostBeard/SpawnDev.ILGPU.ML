using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.ILGPU.ML.Wan;

namespace SpawnDev.ILGPU.ML.Ltx;

using FV = ArrayView1D<float, Stride1D.Dense>;
using Buf = MemoryBuffer1D<float, Stride1D.Dense>;

/// <summary>
/// The LTX-Video 0.9.8 VAE decoder (<c>AutoencoderKLLTXVideo</c> with timestep conditioning, 128 latent channels, 32x spatial and 8x temporal compression): the latent [128, Fz, h, w]
/// becomes video [3, 8 (Fz - 1) + 1, 32 h, 32 w] in [-1, 1]. Denormalise (z * std + mean), a 3x3x3 convolution to 1024 channels, a mid block of five resnets, then three stages of
/// (residual 2x2x2 upsampler that drops its first doubled frame, five resnets), a modulated pixel norm and a convolution to 3 x 4 x 4 channels that is unpatchified (the 4x4 spatial patch).
/// A resnet is <c>pixel norm, * (1 + scale) + shift, SiLU, conv, pixel norm, * (1 + scale) + shift, SiLU, conv, + input</c> where the four shift / scale vectors come from a table plus the
/// block's embedding of the (scaled) decode timestep. The convolutions are NOT causal: the temporal padding repeats the first / last frame, the spatial one is zeros.
/// Implemented like the Wan VAE: channel-last fp32 activations [voxels, C], fp16 weights, every convolution a gathered-row implicit GEMM (<see cref="SparseKernels.ConvTaps"/>) over
/// neighbour tables built on the device and shared by all convolutions of a shape. Weights: <c>tools/ltx-harness/reference/export_vae_f16.py</c>.
/// <para>
/// Size: the clip is decoded in one pass when that fits the device (every buffer within <see cref="Accelerator.MaxBufferLengthInBytes"/> and int.MaxValue elements, the peak within the free
/// memory). Otherwise it is decoded in tiles, chosen automatically (<see cref="LastPlan"/>), with the SAME result: every layer of this decoder is local (the pixel norm is per voxel, the
/// convolutions 3x3x3, the timestep embedding a constant), so a tile computed with a halo as deep as the layers after it can reach gives its core exactly the values of the one-pass decode;
/// the halo is thrown away, nothing is blended. The decoder runs whole up to the latest checkpoint that fits and tiles only the stages after it.
/// </para>
/// </summary>
public sealed class LtxVae : IDisposable
{
    private readonly Accelerator _acc;
    private readonly GpuWeights _w;
    private readonly SparseKernels _sk;
    private readonly LtxKernels _lk;
    private readonly DiTKernels _dk;
    private readonly ActivationPool _temps;
    private readonly Dictionary<(int T, int H, int W), MemoryBuffer1D<int, Stride1D.Dense>> _tables = new();

    public const int LatentChannels = 128, Patch = 4;
    private const float PixelNormEps = 1e-8f;
    private const int ResnetsPerBlock = 5;

    /// <summary>Test hook: (stage name, activation view, frames, height, width, channels); valid only during the call. Fires on a one-pass decode only (a tiled one has no whole activations).</summary>
    public Action<string, FV, int, int, int, int>? Tap { get; set; }

    /// <summary>The largest buffer a decode may allocate, in bytes. Null (the default): the accelerator's <see cref="Accelerator.MaxBufferLengthInBytes"/>.</summary>
    public long? MaxBufferBytes { get; set; }

    /// <summary>
    /// The device memory a decode may hold at its peak, in bytes. Null (the default): 90 % of what <see cref="Accelerator.TryGetFreeMemory"/> reports when the decode starts (the rest
    /// for the allocator's rounding and what the count cannot see); where the backend cannot say (WebGPU without a <see cref="Accelerator.DeviceMemoryBudgetBytes"/>), three buffers of the
    /// buffer limit, the peak a one-pass decode right at that limit already holds.
    /// </summary>
    public long? MemoryBudgetBytes { get; set; }

    /// <summary>How the last decode ran (one pass or tiles, and the arithmetic behind the choice).</summary>
    public LtxDecodePlan? LastPlan { get; private set; }

    /// <summary>
    /// Resize every decoded frame to this size (null, or the decoded 32 w x 32 h: none) on the device, as the official multi-scale recipe does after its second pass
    /// (LTXMultiScalePipeline: F.interpolate bilinear, align_corners false, on the clamped 0..1 frames). Applies to every result form; the decode itself is unchanged.
    /// </summary>
    public (int Width, int Height)? ResizeTo { get; set; }

    /// <summary>Test hook: decode with this plan instead of the automatic one (its start, tile counts and halos are used as given).</summary>
    internal LtxDecodePlan? PlanOverride { get; set; }

    public LtxVae(Accelerator accelerator, GpuWeights weights)
    {
        _acc = accelerator; _w = weights; _temps = new ActivationPool(accelerator); _sk = new SparseKernels(accelerator); _lk = new LtxKernels(accelerator); _dk = new DiTKernels(accelerator);
        _tiler = new LtxDecodeTiling(accelerator, _lk, _temps, ClearTables);
    }

    private readonly LtxDecodeTiling _tiler;

    // temporaries: see ActivationPool (large activations recycled by size, small ones freed after a fence)
    private Buf Tmp(long n) => _temps.Get(n);
    private void Drop(Buf b) => _temps.Drop(b);
    private void Flush() => _temps.Flush();

    private MemoryBuffer1D<int, Stride1D.Dense> Table(int T, int H, int W)
    {
        if (_tables.TryGetValue((T, H, W), out var t)) return t;
        t = _acc.Allocate1D<int>((long)T * H * W * 27);
        _lk.ReplicateTable(t.View, T, H, W);
        _tables[(T, H, W)] = t;
        return t;
    }

    // call only with nothing queued that reads a table (after SynchronizeAsync)
    private void ClearTables()
    {
        foreach (var t in _tables.Values) t.Dispose();
        _tables.Clear();
    }

    private Buf Conv(string name, FV x, int T, int H, int W, int cin, int cout)
    {
        var y = Tmp((long)T * H * W * cout);
        _sk.ConvTaps(x, Table(T, H, W).View, _w.F16(name + ".weight"), _w.F16(name + ".bias"), y.View, T * H * W, cin, cout, 27);
        return y;
    }

    /// <summary>The block's embedding of the scaled timestep: sinusoid (256, cos then sin), Linear, SiLU, Linear -> [dim] (PixArtAlphaCombinedTimestepSizeEmbeddings without size embeddings).</summary>
    private Buf TimeEmbed(string prefix, double scaledT, int dim)
    {
        var s = Tmp(256); s.View.CopyFromCPU(WanKernels.SinusoidalEmbedding(scaledT, 256));
        var h1 = Tmp(dim); _sk.LinearF16(s.View, _w.F16(prefix + "0.weight"), _w.F16(prefix + "0.bias"), h1.View, 1, 256, dim);
        var h2 = Tmp(dim); _dk.Silu(h1.View, h2.View, dim);
        var e = Tmp(dim); _sk.LinearF16(h2.View, _w.F16(prefix + "2.weight"), _w.F16(prefix + "2.bias"), e.View, 1, dim, dim);
        Drop(s); Drop(h1); Drop(h2);
        return e;
    }

    /// <summary>One resnet (consumes <paramref name="x"/>): temb is the block's [4C] embedding.</summary>
    private Buf Resnet(string p, Buf x, Buf temb, int T, int H, int W, int C)
    {
        int rows = T * H * W;
        var mod = Tmp(4L * C); _lk.Add(_w.F32(p + "scale_shift_table"), temb.View, mod.View, 4 * C);       // shift_1, scale_1, shift_2, scale_2
        var a = Tmp((long)rows * C); _lk.RmsNormModulate(x.View, a.View, mod.View, 0 * C, 1 * C, rows, C, PixelNormEps, silu: true);
        // each temporary is freed as soon as it is consumed: at most three full-size activations live at once (five before: the decode peak of a 704x480 x 97 clip was 6.5 GB)
        var c1 = Conv(p + "conv1", a.View, T, H, W, C, C); Drop(a); Flush();
        var b = Tmp((long)rows * C); _lk.RmsNormModulate(c1.View, b.View, mod.View, 2 * C, 3 * C, rows, C, PixelNormEps, silu: true); Drop(c1); Flush();
        var c2 = Conv(p + "conv2", b.View, T, H, W, C, C); Drop(b); Flush();
        _dk.GateResidual(c2.View, x.View, default, -1, rows * C, C);                                          // c2 += x
        Drop(x); Drop(mod);
        Flush();
        return c2;
    }

    private Buf Resnets(string block, Buf x, Buf temb, int T, int H, int W, int C, int count)
    {
        for (int j = 0; j < count; j++) x = Resnet($"{block}.res_blocks.{j}.", x, temb, T, H, W, C);
        return x;
    }

    /// <summary>The residual 2x2x2 upsampler: [T, H, W, cin] -> [2T - 1, 2H, 2W, cin / 2]. <paramref name="xOwned"/> (the buffer behind <paramref name="x"/>, if the decode owns it) is consumed.</summary>
    private Buf Upsample(string p, FV x, Buf? xOwned, ref int T, ref int H, ref int W, int cin)
    {
        int cout = cin / 2;
        var y = Conv(p + "conv", x, T, H, W, cin, cin * 4);                                                    // cin * 8 / upscale_factor 2 channels, 8 sub-positions of cout each
        var o = Tmp((long)(2 * T - 1) * 4 * H * W * cout);
        _lk.UpShuffle(y.View, x, o.View, T, H, W, cout, cin);
        Drop(y); if (xOwned != null) Drop(xOwned);
        T = 2 * T - 1; H *= 2; W *= 2;
        Flush();
        return o;
    }

    private void Tapped(string name, Buf x, int T, int H, int W, int C) { if (!_tiler.Tiling) Tap?.Invoke(name, x.View, T, H, W, C); }     // a tile's activations are not the clip's

    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // The decoder as checkpoints: -1 = the denormalised latent voxels [T, h, w, 128]; 0 = after conv_in and the mid block [T, h, w, 1024]; k = 1, 2, 3 = after upsampling stage k - 1 and its
    // resnets [8T-ish, 2^k h, 2^k w, 1024 / 2^k]. The head (modulated pixel norm, conv_out, unpatchify) follows checkpoint 3.

    private static int Channels(int checkpoint) => LtxDecodeTiling.Channels(checkpoint);

    /// <summary>The per-block embeddings of the decode timestep: they are constants of the decode (computed once, shared by every tile).</summary>
    private sealed class Embeddings(Buf mid, Buf[] stages, Buf headMod)
    {
        public Buf Mid { get; } = mid;
        public Buf[] Stages { get; } = stages;
        public Buf HeadMod { get; } = headMod;
    }

    private Embeddings Embed(double tScaled)
    {
        var mid = TimeEmbed("up_blocks.0.time_embedder.", tScaled, 4 * 1024);
        var stages = new Buf[3];
        for (int stage = 0; stage < 3; stage++) stages[stage] = TimeEmbed($"up_blocks.{2 * stage + 2}.time_embedder.", tScaled, 4 * Channels(stage + 1));
        var lastT = TimeEmbed("last_time_embedder.", tScaled, 2 * 128);
        var mod = Tmp(2L * 128); _lk.Add(_w.F32("last_scale_shift_table"), lastT.View, mod.View, 2 * 128);   // shift, scale
        Drop(lastT);
        return new Embeddings(mid, stages, mod);
    }

    private void Drop(Embeddings e) { Drop(e.Mid); foreach (var s in e.Stages) Drop(s); Drop(e.HeadMod); }

    /// <summary>
    /// The decoder from checkpoint <paramref name="from"/> to checkpoint <paramref name="to"/> on a box of T x H x W at <paramref name="from"/>'s level. <paramref name="xOwned"/> (the buffer
    /// behind <paramref name="x"/>, when the decode owns it) is consumed; a view into a buffer the caller keeps (a tile slice of a whole checkpoint) is only read.
    /// </summary>
    /// <summary>
    /// Browser: the GPU work (flops) a decode queues between two waits for the GPU (default 1e12, about a quarter of a second on an RTX 2060 in Chrome); 0 or less: no waits
    /// inside a range. 12-10 (Lore, Chrome on an RTX 2060, LTX 1024x768 x 257): a tile row (four tiles) and the whole-clip prefix were queued without a wait, and Chrome blocked
    /// GPUQueue.submit on the page thread for 5-6.5 s every ~45 s (past the hive's 6 s heartbeat). The same dispatches, the same results.
    /// </summary>
    public static double BrowserYieldFlops { get; set; } = 1e12;
    private double _queuedFlops;

    /// <summary>Count <paramref name="flops"/> of queued work; in the browser, wait for the GPU once <see cref="BrowserYieldFlops"/> have been queued since the last wait.</summary>
    private async ValueTask YieldAsync(double flops)
    {
        if (!OperatingSystem.IsBrowser() || BrowserYieldFlops <= 0) return;
        _queuedFlops += flops;
        if (_queuedFlops < BrowserYieldFlops) return;
        _queuedFlops = 0;
        await _acc.SynchronizeAsync();
    }

    private static double ConvFlops(int T, int H, int W, int cin, int cout) => 2.0 * T * H * W * cin * cout * 27;

    private async Task<(Buf X, int T, int H, int W)> RunRangeAsync(FV x, Buf? xOwned, int from, int to, int T, int H, int W, Embeddings emb)
    {
        Buf cur;
        if (from == -1)
        {
            cur = Conv("conv_in", x, T, H, W, LatentChannels, 1024); if (xOwned != null) Drop(xOwned); Flush();
            Tapped("conv_in", cur, T, H, W, 1024);
            await YieldAsync(ConvFlops(T, H, W, LatentChannels, 1024));
            for (int j = 0; j < ResnetsPerBlock; j++)                                                       // mid block: five resnets at 1024 channels
            {
                cur = Resnet($"up_blocks.0.res_blocks.{j}.", cur, emb.Mid, T, H, W, 1024);
                await YieldAsync(2 * ConvFlops(T, H, W, 1024, 1024));
            }
            Tapped("mid_block", cur, T, H, W, 1024);
            from = 0;
            if (to == 0) return (cur, T, H, W);
            x = cur.View; xOwned = cur;
        }
        // stages: (upsampler at up_blocks.{1,3,5}, five resnets at up_blocks.{2,4,6})
        cur = xOwned!;
        for (int stage = from; stage < to; stage++)
        {
            int c = Channels(stage);
            double upFlops = ConvFlops(T, H, W, c, 4 * c);
            cur = Upsample($"up_blocks.{2 * stage + 1}.", x, xOwned, ref T, ref H, ref W, c);
            await YieldAsync(upFlops);
            c /= 2;
            for (int j = 0; j < ResnetsPerBlock; j++)
            {
                cur = Resnet($"up_blocks.{2 * stage + 2}.res_blocks.{j}.", cur, emb.Stages[stage], T, H, W, c);
                await YieldAsync(2 * ConvFlops(T, H, W, c, c));
            }
            Tapped($"up_{stage}", cur, T, H, W, c);
            x = cur.View; xOwned = cur;
        }
        return (cur, T, H, W);
    }

    /// <summary>Output: pixel norm modulated by (last_scale_shift_table + embedding), SiLU, conv to 48 channels, unpatchify -> video [3, T, 4H, 4W] (consumes <paramref name="x"/>).</summary>
    private Buf Head(Buf x, int T, int H, int W, Embeddings emb)
    {
        int rows = T * H * W, c = 128;
        var n = Tmp((long)rows * c); _lk.RmsNormModulate(x.View, n.View, emb.HeadMod.View, 0, c, rows, c, PixelNormEps, silu: true);
        Drop(x); Flush();
        var head = Conv("conv_out", n.View, T, H, W, c, 3 * Patch * Patch); Drop(n); Flush();
        Tapped("conv_out", head, T, H, W, 3 * Patch * Patch);
        var video = Tmp(3L * T * Patch * H * Patch * W);
        _lk.UnpatchifyVideo(head.View, video.View, T, H, W);
        Drop(head);
        return video;
    }

    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // Public entry points (the result forms: LtxDecodeTiling's front ends over this decoder's core)

    /// <summary>
    /// Decode the latent <paramref name="z"/> ([128, Fz, h, w] channel-first, the model-space latent the DiT predicts, before denormalisation; add the decode noise yourself) with the
    /// decode timestep <paramref name="timestep"/> (the 0.9.8 recipe: 0.05). Returns the video [3, 8 (Fz - 1) + 1, 32 h, 32 w] channel-first, nominally in [-1, 1] (not clamped).
    /// A clip of more than <see cref="Array.MaxLength"/> floats does not fit a .NET array: use <see cref="DecodeRgbaFramesAsync"/> or <see cref="DecodeDeviceFramePartsAsync(float[], int, int, int, float, float, float[])"/>.
    /// </summary>
    public Task<float[]> DecodeAsync(float[] z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null)
        => _tiler.HostAsync(Fz, h, w, (sinkBytes, sink) => DecodeCoreAsync(z, null, Fz, h, w, timestep, noiseScale, noise, sinkBytes, sink), ResizeTo);

    /// <summary>
    /// <see cref="DecodeAsync"/> to RGBA bytes, one array per frame (converted on the device and read back a frame at a time: no float array of the whole clip on the host).
    /// The conversion is <see cref="Wan.WanVideo.GetFrameRgba"/>'s: round((v + 1) * 127.5) clamped.
    /// </summary>
    public Task<byte[][]> DecodeRgbaFramesAsync(float[] z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null)
        => _tiler.RgbaAsync(Fz, h, w, (sinkBytes, sink) => DecodeCoreAsync(z, null, Fz, h, w, timestep, noiseScale, noise, sinkBytes, sink), ResizeTo);

    /// <summary>
    /// <see cref="DecodeAsync"/> into a device buffer the caller owns: frames [8 (Fz - 1) + 1, H, W, 3] channel-last in 0..1 = clamp((x + 1) / 2, 0, 1) (ComfyUI's IMAGE),
    /// converted on the device (<see cref="LtxKernels.FramesNhwc01"/>); nothing is read back to the host. A clip larger than one buffer of the device
    /// (<see cref="Accelerator.MaxBufferLengthInBytes"/>) throws: <see cref="DecodeDeviceFramePartsAsync(float[], int, int, int, float, float, float[])"/> returns it in parts.
    /// </summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeDeviceFramesAsync(float[] z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null)
        => (await Parts(z, null, Fz, h, w, timestep, noiseScale, noise, single: true))[0];

    /// <summary><see cref="DecodeDeviceFramesAsync(float[], int, int, int, float, float, float[])"/> from a device latent [128, Fz, h, w] (read, not modified): nothing crosses to the host.</summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeDeviceFramesAsync(FV z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null)
        => (await Parts(null, z, Fz, h, w, timestep, noiseScale, noise, single: true))[0];

    /// <summary>
    /// <see cref="DecodeDeviceFramesAsync(float[], int, int, int, float, float, float[])"/> for a clip of any size: the frames [F, H, W, 3] in 0..1 in consecutive device buffers of whole frames,
    /// each within the device's buffer limit (one buffer when the clip fits one). The caller owns them.
    /// </summary>
    public Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> DecodeDeviceFramePartsAsync(float[] z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null)
        => Parts(z, null, Fz, h, w, timestep, noiseScale, noise, single: false);

    /// <summary><see cref="DecodeDeviceFramePartsAsync(float[], int, int, int, float, float, float[])"/> from a device latent [128, Fz, h, w] (read, not modified): nothing crosses to the host.</summary>
    public Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> DecodeDeviceFramePartsAsync(FV z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null)
        => Parts(null, z, Fz, h, w, timestep, noiseScale, noise, single: false);

    /// <summary>
    /// <see cref="DecodeAsync"/> into device buffers the caller owns, as packed RGBA8: one int a pixel (little-endian R, G, B, A; A = 255), <see cref="DecodeRgbaFramesAsync"/>'s rounding,
    /// in consecutive buffers of whole frames within the device's buffer limit. Nothing is read back. A third of <see cref="DecodeDeviceFramePartsAsync(float[], int, int, int, float, float, float[])"/>'s
    /// memory, which the decode plan gets back (fewer, larger tiles at large sizes).
    /// </summary>
    public Task<IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>> DecodeDeviceRgbaPartsAsync(float[] z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null,
        RgbaRounding rounding = RgbaRounding.Round)
        => _tiler.RgbaPartsAsync(Fz, h, w, LtxDecodeTiling.Limit(_acc, MaxBufferBytes), (sinkBytes, sink) => DecodeCoreAsync(z, null, Fz, h, w, timestep, noiseScale, noise, sinkBytes, sink), RgbaFramesPerPart, rounding, ResizeTo);

    /// <summary><see cref="DecodeDeviceRgbaPartsAsync(float[], int, int, int, float, float, float[])"/> from a device latent [128, Fz, h, w] (read, not modified): nothing crosses to the host.</summary>
    public Task<IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>> DecodeDeviceRgbaPartsAsync(FV z, int Fz, int h, int w, float timestep = 0.05f, float noiseScale = 0f, float[]? noise = null,
        RgbaRounding rounding = RgbaRounding.Round)
        => _tiler.RgbaPartsAsync(Fz, h, w, LtxDecodeTiling.Limit(_acc, MaxBufferBytes), (sinkBytes, sink) => DecodeCoreAsync(null, z, Fz, h, w, timestep, noiseScale, noise, sinkBytes, sink), RgbaFramesPerPart, rounding, ResizeTo);

    /// <summary>Tests: whole frames per RGBA part (at most what the buffer limit allows), so a small clip splits into several parts without limiting the decode's own buffers.</summary>
    internal int? RgbaFramesPerPart { get; set; }

    /// <summary>Tests: whole frames per part of a two-level decode's checkpoint store (<see cref="LtxDecodeTiling.StoreFramesPerPart"/>).</summary>
    internal int? StoreFramesPerPart { get => _tiler.StoreFramesPerPart; set => _tiler.StoreFramesPerPart = value; }

    /// <summary>Whole frames per device frame buffer for a clip of <paramref name="pixels"/> pixels a frame: as many as fit the buffer limit (and int.MaxValue elements).</summary>
    public int FramesPerDeviceBuffer(int pixels) => LtxDecodeTiling.FramesPerDeviceBuffer(LtxDecodeTiling.Limit(_acc, MaxBufferBytes), pixels);

    private Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> Parts(float[]? z, FV? zDev, int Fz, int h, int w, float timestep, float noiseScale, float[]? noise, bool single)
        => _tiler.PartsAsync(Fz, h, w, LtxDecodeTiling.Limit(_acc, MaxBufferBytes), single, nameof(DecodeDeviceFramePartsAsync),
            (sinkBytes, sink) => DecodeCoreAsync(z, zDev, Fz, h, w, timestep, noiseScale, noise, sinkBytes, sink), ResizeTo);

    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // The decode: one pass, or tiles (LtxDecodeTiling); `sink` receives the video in frame order as channel-first chunks [3, count, 32 h, 32 w]

    // a host latent (z) or a device latent (zDev, read only)
    private async Task DecodeCoreAsync(float[]? z, FV? zDev, int Fz, int h, int w, float timestep, float noiseScale, float[]? noise, long sinkBytes, Func<FV, int, int, Task> sink)
    {
        int vox = Fz * h * w;
        long need = (long)LatentChannels * vox;
        if ((zDev is { } zd0 ? zd0.Length : z!.Length) != need) throw new ArgumentException("the latent must be [128, Fz, h, w]");
        if (noiseScale != 0f && (noise == null || noise.Length != need)) throw new ArgumentException("a decode noise scale needs standard normal noise shaped like the latent");
        long limit = LtxDecodeTiling.Limit(_acc, MaxBufferBytes), budget = LtxDecodeTiling.Budget(_acc, MemoryBudgetBytes, limit);
        var plan = PlanOverride ?? LtxDecodeTiling.PlanFor(Fz, h, w, sinkBytes, limit, budget);
        LastPlan = plan;
        // one line a decode: the plan and every input it came from (12-10: a 1024x768 x 257 decode in SpawnGen ran a far finer plan than these inputs give offline)
        bool freeKnown = _acc.TryGetFreeMemory(out long freeNow);
        Console.WriteLine($"[LtxVae] decode {8 * (Fz - 1) + 1} frames {32 * w}x{32 * h} (latent {Fz}x{h}x{w}): {plan}; budget {budget >> 20} MiB (override {(MemoryBudgetBytes is long mb ? (mb >> 20) + " MiB" : "none")}, " +
            $"free {(freeKnown ? (freeNow >> 20) + " MiB" : "unknown")}, device budget {(_acc.DeviceMemoryBudgetBytes is long db ? (db >> 20) + " MiB" : "none")}, allocated {_acc.AllocatedDeviceBytes >> 20} MiB), " +
            $"limit {limit >> 20} MiB (override {(MaxBufferBytes is long xb ? (xb >> 20) + " MiB" : "none")}, device {_acc.MaxBufferLengthInBytes >> 20} MiB), sink {sinkBytes >> 20} MiB{(PlanOverride != null ? ", PlanOverride" : "")}");
        var scaleHost = await _w.F32("timestep_scale_multiplier").CopyToHostAsync();
        double tScaled = timestep * scaleHost[0];

        using var zIn = zDev == null ? _acc.Allocate1D(z!) : null;
        using var nIn = noiseScale != 0f ? _acc.Allocate1D(noise!) : null;
        var x0 = Tmp((long)vox * LatentChannels);
        _lk.LatentToVoxels(zDev ?? zIn!.View, x0.View, _w.F32("latents_mean"), _w.F32("latents_std"), nIn?.View, vox, LatentChannels, 1f, noiseScale);
        var emb = Embed(tScaled);
        try
        {
            if (!plan.Tiled)
            {
                var (x, T, H, W) = await RunRangeAsync(x0.View, x0, -1, 3, Fz, h, w, emb);
                var video = Head(x, T, H, W, emb);
                if (zIn != null || nIn != null) await _acc.SynchronizeAsync();                       // the uploads are disposed on return: nothing queued may still read them (Wasm)
                await sink(video.View, 0, T);
                Drop(video); Flush();
                return;
            }
            await _tiler.TiledAsync(plan, x0, Fz, h, w,
                (x, own, from, to, T, H, W) => RunRangeAsync(x, own, from, to, T, H, W, emb),
                (x, T, H, W) => Head(x, T, H, W, emb), sink);
        }
        finally
        {
            Drop(emb); Flush();
            await _acc.SynchronizeAsync();
            ClearTables();
        }
    }

    public void Dispose()
    {
        _temps.Dispose();
        ClearTables();
        _dk.Dispose();
        _sk.Dispose();
    }
}
