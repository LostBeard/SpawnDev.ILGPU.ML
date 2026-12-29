using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.Ltx2;

using FV = ArrayView1D<float, Stride1D.Dense>;
using BV = ArrayView1D<BFloat16, Stride1D.Dense>;
using Buf = MemoryBuffer1D<float, Stride1D.Dense>;

/// <summary>
/// The LTX-2 video VAE decoder (the checkpoint's <c>vae.decoder</c>: diffusers' LTX2 video decoder, Apache-2.0, with the checkpoint's own config: causal_decoder false, no timestep
/// conditioning, decoder blocks res_x 5 / compress_all x2 alternating): the latent [128, Fz, h, w] becomes video [3, 8 (Fz - 1) + 1, 32 h, 32 w] in [-1, 1]. Denormalise
/// (z * std-of-means + mean-of-means), a 3x3x3 convolution to 1024 channels, five resnets, then three stages of (residual 2x2x2 upsampler that drops its first doubled frame,
/// five resnets) down to 128 channels, pixel norm, SiLU, a convolution to 3 x 4 x 4 channels, unpatchified. A resnet is <c>pixel norm, SiLU, conv, pixel norm, SiLU, conv, + input</c>.
/// The convolutions pad by REFLECTION in space (LTX-Video 0.9.8's decoder padded with zeros) and by repeating the first / last frame in time.
/// <para>Channel-last fp32 activations; every convolution a gathered implicit GEMM on the checkpoint's exact bf16 weights (<see cref="SparseKernels.ConvTapsBf16Exact"/>).</para>
/// <para>Any size: one pass when the clip fits the device, otherwise exact tiles (<see cref="LastPlan"/>; the LTX-Video VAE's scheme, every layer here is local too: the reflection padding
/// applies at the clip's edges, which are a tile's edges wherever it applies).</para>
/// </summary>
public sealed class Ltx2VideoDecoder : IDisposable
{
    public const int LatentChannels = 128, Patch = 4, ResnetsPerBlock = 5;
    private const float PixelNormEps = 1e-8f;
    private const string P = "vae.decoder.";

    private readonly Accelerator _acc;
    private readonly StreamedModelWeights _sw;
    private readonly SparseKernels _sk;
    private readonly Ltx.LtxKernels _lk;
    private readonly Ltx2Kernels _l;
    private readonly DiTKernels _dk;
    private readonly ActivationPool _temps;
    private readonly Dictionary<string, MemoryBuffer1D<BFloat16, Stride1D.Dense>> _convs = new();
    private readonly Dictionary<(int T, int H, int W), MemoryBuffer1D<int, Stride1D.Dense>> _tables = new();
    private readonly Buf _mean, _std;

    /// <summary>Test hook: (stage name, activation view, frames, height, width, channels); valid only during the call.</summary>
    public Action<string, FV, int, int, int, int>? Tap { get; set; }

    private Ltx2VideoDecoder(Accelerator accelerator, StreamedModelWeights weights, Buf mean, Buf std)
    {
        _acc = accelerator; _sw = weights; _mean = mean; _std = std;
        _temps = new ActivationPool(accelerator); _sk = new SparseKernels(accelerator); _lk = new Ltx.LtxKernels(accelerator); _l = new Ltx2Kernels(accelerator); _dk = new DiTKernels(accelerator);
        _tiler = new Ltx.LtxDecodeTiling(accelerator, _lk, _temps, ClearTables);
    }

    private readonly Ltx.LtxDecodeTiling _tiler;

    /// <summary>Load the video decoder from an LTX-2 checkpoint (only <c>vae.decoder.*</c> and the latent statistics are read).</summary>
    public static async Task<Ltx2VideoDecoder> OpenAsync(Accelerator accelerator, IModelSource source, string repo, string file, CancellationToken ct = default)
    {
        static int BlockOf(string n) => n.StartsWith(P, StringComparison.Ordinal) || n.StartsWith("vae.per_channel_statistics.", StringComparison.Ordinal) ? -1 : StreamedModelWeights.HostOnly;
        var w = await StreamedModelWeights.OpenAsync(accelerator, source, repo, file, P + "conv_in.conv.weight", BlockOf, 0, 0, null, ct);
        try
        {
            var b = w.Base;
            static float[] F(ushort[] u) { var o = new float[u.Length]; for (int i = 0; i < u.Length; i++) o[i] = BitConverter.Int32BitsToSingle(u[i] << 16); return o; }
            async Task<float[]> Stat(string name) => F((await b.BF16("vae.per_channel_statistics." + name).Cast<BFloat16, ushort>().CopyToHostAsync()));
            var mean = accelerator.Allocate1D(await Stat("mean-of-means"));
            var std = accelerator.Allocate1D(await Stat("std-of-means"));
            var d = new Ltx2VideoDecoder(accelerator, w, mean, std);
            await d.PrepareAsync();
            return d;
        }
        catch { w.Dispose(); throw; }
    }

    // every 3x3x3 convolution weight into the gather layout (bf16, exact); the checkpoint's copies are freed
    private async Task PrepareAsync()
    {
        var b = _sw.Base;
        var names = b.Names.Where(n => n.StartsWith(P, StringComparison.Ordinal) && n.EndsWith(".conv.weight", StringComparison.Ordinal)).ToList();
        foreach (var n in names)
        {
            var s = b.Shape(n);
            if (s.Length != 5 || s[2] != 3 || s[3] != 3 || s[4] != 3) throw new InvalidDataException($"{n}: [{string.Join(", ", s)}], expected a 3x3x3 Conv3d weight");
            var g = _acc.Allocate1D<BFloat16>((long)s[0] * 27 * s[1]);
            _l.GatherLayoutBf16(b.BF16(n), g.View, s[0], s[1], 27);
            _convs[n[..^".weight".Length]] = g;
        }
        await _acc.SynchronizeAsync();
        foreach (var n in names) b.Remove(n)?.Dispose();
    }

    private Buf Tmp(long n) => _temps.Get(n);
    private void Drop(Buf x) => _temps.Drop(x);
    private void Flush() => _temps.Flush();

    /// <summary>The largest buffer a decode may allocate, in bytes. Null (the default): the accelerator's <see cref="Accelerator.MaxBufferLengthInBytes"/>.</summary>
    public long? MaxBufferBytes { get; set; }

    /// <summary>
    /// The device memory a decode may hold at its peak, in bytes. Null (the default): 90 % of what <see cref="Accelerator.TryGetFreeMemory"/> reports when the decode starts; where the backend
    /// cannot say, three buffers of the buffer limit (see <see cref="Ltx.LtxVae.MemoryBudgetBytes"/>).
    /// </summary>
    public long? MemoryBudgetBytes { get; set; }

    /// <summary>How the last decode ran: one pass, or exact tiles when the clip does not fit (<see cref="Ltx.LtxVae"/>'s scheme; the result is the same either way).</summary>
    public Ltx.LtxDecodePlan? LastPlan { get; private set; }

    /// <summary>Test hook: decode with this plan instead of the automatic one.</summary>
    internal Ltx.LtxDecodePlan? PlanOverride { get; set; }

    private MemoryBuffer1D<int, Stride1D.Dense> Table(int T, int H, int W)
    {
        if (_tables.TryGetValue((T, H, W), out var t)) return t;
        t = _acc.Allocate1D<int>((long)T * H * W * 27);
        _l.ReflectTable(t.View, T, H, W);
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
        int rows = T * H * W;
        if (!_sk.ConvTapsBf16ExactOk(rows, 27, cin, cout, rows)) throw new NotSupportedException($"{name}: {T} x {H} x {W} x {cin} is beyond one exact GEMM (the decode plan keeps every buffer under int.MaxValue elements: this is a planning bug)");
        var y = Tmp((long)rows * cout);
        _sk.ConvTapsBf16Exact(x, Table(T, H, W).View, _convs[P + name + ".conv"].View, _sw.Base.BF16(P + name + ".conv.bias"), y.View, rows, cin, cout, 27);
        return y;
    }

    // one resnet (consumes x)
    private Buf Resnet(string p, Buf x, int T, int H, int W, int C)
    {
        int rows = T * H * W;
        var a = Tmp((long)rows * C); _l.PixelNormSilu(x.View, a.View, rows, C, PixelNormEps);
        var c1 = Conv(p + "conv1", a.View, T, H, W, C, C); Drop(a); Flush();
        var b = Tmp((long)rows * C); _l.PixelNormSilu(c1.View, b.View, rows, C, PixelNormEps); Drop(c1); Flush();
        var c2 = Conv(p + "conv2", b.View, T, H, W, C, C); Drop(b); Flush();
        _dk.GateResidual(c2.View, x.View, default, -1, rows * C, C);                                          // c2 += x
        Drop(x); Flush();
        return c2;
    }

    // the residual 2x2x2 upsampler: [T, H, W, cin] -> [2T - 1, 2H, 2W, cin / 2]; xOwned (the buffer behind x, if the decode owns it) is consumed
    private Buf Upsample(string p, FV x, Buf? xOwned, ref int T, ref int H, ref int W, int cin)
    {
        int cout = cin / 2;
        var y = Conv(p + "conv", x, T, H, W, cin, cin * 4);
        var o = Tmp((long)(2 * T - 1) * 4 * H * W * cout);
        _lk.UpShuffle(y.View, x, o.View, T, H, W, cout, cin);
        Drop(y); if (xOwned != null) Drop(xOwned);
        T = 2 * T - 1; H *= 2; W *= 2;
        Flush();
        return o;
    }

    private void Tapped(string name, Buf x, int T, int H, int W, int C) { if (!_tiler.Tiling) Tap?.Invoke(name, x.View, T, H, W, C); }     // a tile's activations are not the clip's

    // the decoder from checkpoint `from` to `to` (Ltx.LtxDecodeTiling's checkpoints: -1 the latent voxels, 0 after the mid block, k after stage k - 1)
    private double _queuedFlops;

    /// <summary>Browser: wait for the GPU once <see cref="Ltx.LtxVae.BrowserYieldFlops"/> of work has been queued since the last wait (see there: Chrome blocks submit on the page thread).</summary>
    private async ValueTask YieldAsync(double flops)
    {
        if (!OperatingSystem.IsBrowser() || Ltx.LtxVae.BrowserYieldFlops <= 0) return;
        _queuedFlops += flops;
        if (_queuedFlops < Ltx.LtxVae.BrowserYieldFlops) return;
        _queuedFlops = 0;
        await _acc.SynchronizeAsync();
    }

    private static double ConvFlops(int T, int H, int W, int cin, int cout) => 2.0 * T * H * W * cin * cout * 27;

    private async Task<(Buf X, int T, int H, int W)> RunRangeAsync(FV x, Buf? xOwned, int from, int to, int T, int H, int W)
    {
        Buf cur;
        if (from == -1)
        {
            cur = Conv("conv_in", x, T, H, W, LatentChannels, 1024); if (xOwned != null) Drop(xOwned); Flush();
            Tapped("conv_in", cur, T, H, W, 1024);
            await YieldAsync(ConvFlops(T, H, W, LatentChannels, 1024));
            for (int j = 0; j < ResnetsPerBlock; j++)
            {
                cur = Resnet($"up_blocks.0.res_blocks.{j}.", cur, T, H, W, 1024);
                await YieldAsync(2 * ConvFlops(T, H, W, 1024, 1024));
            }
            Tapped("up_blocks.0", cur, T, H, W, 1024);
            from = 0;
            if (to == 0) return (cur, T, H, W);
            x = cur.View; xOwned = cur;
        }
        cur = xOwned!;
        for (int stage = from; stage < to; stage++)
        {
            int c = Ltx.LtxDecodeTiling.Channels(stage);
            double upFlops = ConvFlops(T, H, W, c, 4 * c);
            cur = Upsample($"up_blocks.{2 * stage + 1}.", x, xOwned, ref T, ref H, ref W, c);
            await YieldAsync(upFlops);
            c /= 2;
            for (int j = 0; j < ResnetsPerBlock; j++)
            {
                cur = Resnet($"up_blocks.{2 * stage + 2}.res_blocks.{j}.", cur, T, H, W, c);
                await YieldAsync(2 * ConvFlops(T, H, W, c, c));
            }
            Tapped($"up_blocks.{2 * stage + 2}", cur, T, H, W, c);
            x = cur.View; xOwned = cur;
        }
        return (cur, T, H, W);
    }

    // pixel norm, SiLU, conv_out, unpatchify -> video [3, T, 4H, 4W] (consumes x)
    private Buf Head(Buf x, int T, int H, int W)
    {
        int rows = T * H * W, c = 128;
        var n = Tmp((long)rows * c); _l.PixelNormSilu(x.View, n.View, rows, c, PixelNormEps); Drop(x); Flush();
        var head = Conv("conv_out", n.View, T, H, W, c, 3 * Patch * Patch); Drop(n); Flush();
        var video = Tmp(3L * T * Patch * H * Patch * W);
        _lk.UnpatchifyVideo(head.View, video.View, T, H, W);
        Drop(head);
        return video;
    }

    /// <summary>
    /// Decode <paramref name="z"/> ([128, Fz, h, w] channel-first, the model-space latent the transformer works in). Returns the video [3, 8 (Fz - 1) + 1, 32 h, 32 w] channel-first,
    /// nominally in [-1, 1] (not clamped). A clip of more than <see cref="Array.MaxLength"/> floats does not fit a .NET array: decode to RGBA frames or device frame parts.
    /// </summary>
    public Task<float[]> DecodeAsync(float[] z, int Fz, int h, int w)
        => _tiler.HostAsync(Fz, h, w, (sinkBytes, sink) => DecodeCoreAsync(z, null, Fz, h, w, sinkBytes, sink));

    /// <summary>
    /// <see cref="DecodeAsync"/> to RGBA bytes, one array per frame (converted on the device and read back a frame at a time: no float array of the whole clip on the host;
    /// a 768 x 512 x 121 clip is 566 MB of floats). The conversion is <see cref="Wan.WanVideo.GetFrameRgba"/>'s: round((v + 1) * 127.5) clamped.
    /// </summary>
    public Task<byte[][]> DecodeRgbaFramesAsync(float[] z, int Fz, int h, int w)
        => _tiler.RgbaAsync(Fz, h, w, (sinkBytes, sink) => DecodeCoreAsync(z, null, Fz, h, w, sinkBytes, sink));

    /// <summary>
    /// <see cref="DecodeAsync"/> into a device buffer the caller owns: frames [8 (Fz - 1) + 1, H, W, 3] channel-last in 0..1 = clamp((x + 1) / 2, 0, 1) (ComfyUI's IMAGE),
    /// converted on the device (<see cref="Ltx.LtxKernels.FramesNhwc01"/>); nothing is read back to the host. A clip larger than one device buffer throws:
    /// <see cref="DecodeDeviceFramePartsAsync(float[], int, int, int)"/> returns it in parts.
    /// </summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeDeviceFramesAsync(float[] z, int Fz, int h, int w) => (await Parts(z, null, Fz, h, w, single: true))[0];

    /// <summary><see cref="DecodeDeviceFramesAsync(float[], int, int, int)"/> from a device latent [128, Fz, h, w] (read, not modified): nothing crosses to the host.</summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeDeviceFramesAsync(FV z, int Fz, int h, int w) => (await Parts(null, z, Fz, h, w, single: true))[0];

    /// <summary>The device frames of a clip of any size, in consecutive buffers of whole frames within the device's buffer limit (one when the clip fits one); the caller owns them.</summary>
    public Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> DecodeDeviceFramePartsAsync(float[] z, int Fz, int h, int w) => Parts(z, null, Fz, h, w, single: false);

    /// <summary><see cref="DecodeDeviceFramePartsAsync(float[], int, int, int)"/> from a device latent [128, Fz, h, w] (read, not modified).</summary>
    public Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> DecodeDeviceFramePartsAsync(FV z, int Fz, int h, int w) => Parts(null, z, Fz, h, w, single: false);

    private Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> Parts(float[]? z, FV? zDev, int Fz, int h, int w, bool single)
        => _tiler.PartsAsync(Fz, h, w, Ltx.LtxDecodeTiling.Limit(_acc, MaxBufferBytes), single, nameof(DecodeDeviceFramePartsAsync),
            (sinkBytes, sink) => DecodeCoreAsync(z, zDev, Fz, h, w, sinkBytes, sink));

    // a host latent (z) or a device latent (zDev, read only): one pass or tiles (Ltx.LtxDecodeTiling); the video reaches `sink` as channel-first chunks [3, count, 32 h, 32 w]
    private async Task DecodeCoreAsync(float[]? z, FV? zDev, int Fz, int h, int w, long sinkBytes, Func<FV, int, int, Task> sink)
    {
        int vox = Fz * h * w;
        if ((zDev is { } zd0 ? zd0.Length : z!.Length) != (long)LatentChannels * vox) throw new ArgumentException("the latent must be [128, Fz, h, w]");
        long limit = Ltx.LtxDecodeTiling.Limit(_acc, MaxBufferBytes), budget = Ltx.LtxDecodeTiling.Budget(_acc, MemoryBudgetBytes, limit);
        var plan = PlanOverride ?? Ltx.LtxDecodeTiling.PlanFor(Fz, h, w, sinkBytes, limit, budget, "the LTX-2 video decoder");
        LastPlan = plan;
        using var zIn = zDev == null ? _acc.Allocate1D(z!) : null;
        var x0 = Tmp((long)vox * LatentChannels);
        _lk.LatentToVoxels(zDev ?? zIn!.View, x0.View, _mean.View, _std.View, null, vox, LatentChannels, 1f, 0f);
        try
        {
            if (!plan.Tiled)
            {
                var (x, T, H, W) = await RunRangeAsync(x0.View, x0, -1, 3, Fz, h, w);
                var video = Head(x, T, H, W);
                if (zIn != null) await _acc.SynchronizeAsync();                                         // zIn is disposed on return: nothing queued may still read it
                await sink(video.View, 0, T);
                Drop(video); Flush();
                return;
            }
            await _tiler.TiledAsync(plan, x0, Fz, h, w, RunRangeAsync, Head, sink);
        }
        finally
        {
            Flush();
            await _acc.SynchronizeAsync();
            ClearTables();
        }
    }

    public void Dispose()
    {
        _temps.Dispose();
        ClearTables();
        foreach (var g in _convs.Values) g.Dispose();
        _convs.Clear();
        _mean.Dispose(); _std.Dispose();
        _sw.Dispose();
        _dk.Dispose();
        _sk.Dispose();
    }
}
