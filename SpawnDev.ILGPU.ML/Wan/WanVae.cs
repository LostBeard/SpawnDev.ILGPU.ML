using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.Wan;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;
using Buf = MemoryBuffer1D<float, Stride1D.Dense>;

/// <summary>
/// The Wan 2.2 VAE (<c>Wan2_2_VAE</c>): <see cref="EncodeImageAsync"/> for the image conditioning and the decoder (<c>Wan2_2_VAE.decode</c>): the latent [48, Fz, h, w] becomes video [3, 4 Fz - 3, 16 h, 16 w] in [-1, 1].
/// The reference decodes ONE latent frame per chunk through causal 3-D convolutions that keep the last two input frames of every convolution as a cache (so a chunk sees
/// its history without recomputing it); the first chunk decodes to one video frame, every later one to four. This port keeps the same chunking and caches, with
/// channel-last fp32 activations [voxels, C], fp16 weights, and every convolution as a gathered-row implicit GEMM (<see cref="SparseKernels.ConvTaps"/>, tensor cores on CUDA):
/// the neighbour tables of the dense grids (a 3x3x3 causal kernel, a (3,1,1) temporal one, and nearest x2 + 3x3) are built on the device and shared by all convolutions of a shape.
/// Weights: the export of tools/wan-harness/reference/export_vae_f16.py.
/// </summary>
public sealed class WanVae : IDisposable
{
    private readonly Accelerator _acc;
    private readonly GpuWeights _w;
    private readonly SparseKernels _sk;
    private readonly WanKernels _wk;
    private readonly DiTKernels _dk;
    private readonly ActivationPool _pool;
    private readonly Dictionary<(int Kind, int T, int H, int W, int Cnt), MemoryBuffer1D<int, Stride1D.Dense>> _tables = new();
    private Dictionary<string, Cache> _caches = new();                 // swapped per spatial tile by TiledUpAndHeadAsync
    private Buf? _scores, _attnQ, _attnKT, _attnV;      // the attention's [N, N] scores and its GEMM path's packed q, k^T, v [N, C] (WanKernels.AttentionGemm)
    private bool _cacheEnabled = true;     // the encoder sees one frame: nothing to cache for a later chunk

    /// <summary>The last (up to) two input frames of a causal convolution, channel-last [frames * H * W, C]; <see cref="Rep"/> = the "Rep" marker of upsample3d's first call.</summary>
    /// <summary>The last two input frames of a causal convolution, stored as fp16 pairs (half the memory of fp32: at 720p the caches are the largest resident tensors).</summary>
    private sealed class Cache { public MemoryBuffer1D<uint, Stride1D.Dense>? Packed, Spare; public int Frames; public bool Rep; }

    /// <summary>Test hook: (stage name, activation view, frames, height, width, channels), called per chunk; valid only during the call.</summary>
    public Action<string, FV, int, int, int, int>? Tap { get; set; }

    /// <summary>
    /// The latent normalisation stored with the VAE weights (<c>latents_mean</c>, <c>latents_std</c>: 48 each). Encoding returns, and decoding takes, the NORMALISED latent
    /// (z - mean) / std, the space the DiT works in; a caller keeping raw VAE latents (ComfyUI's LATENT for Wan 2.2) converts with these: raw = z * std + mean.
    /// </summary>
    public async Task<(float[] Mean, float[] Std)> GetLatentNormalizationAsync() =>
        (await _w.F32("latents_mean").CopyToHostAsync(), await _w.F32("latents_std").CopyToHostAsync());

    public WanVae(Accelerator accelerator, GpuWeights weights)
    {
        _acc = accelerator; _w = weights; _pool = new ActivationPool(accelerator); _sk = new SparseKernels(accelerator); _wk = new WanKernels(accelerator); _dk = new DiTKernels(accelerator);
        _v21 = weights.Has("decoder.upsamples.0.residual.0.gamma");                     // Wan 2.1's flat block list (2.2 nests them: decoder.upsamples.i.upsamples.j)
    }

    private readonly bool _v21;
    /// <summary>
    /// True for the Wan 2.1 VAE (16 latent channels, 8x spatial, no 2 x 2 patching; the VAE of Wan 2.1 / Wan 2.2 14B and Qwen-Image), false for the Wan 2.2 VAE (48 channels, 16x).
    /// Told from the weights: the same methods run either.
    /// </summary>
    public bool IsWan21 => _v21;
    /// <summary>Latent channels: 16 (Wan 2.1) or 48 (Wan 2.2).</summary>
    public int LatentChannels => _v21 ? 16 : 48;
    /// <summary>Pixels per latent position along each side: 8 (Wan 2.1) or 16 (Wan 2.2).</summary>
    public int SpatialRatio => _v21 ? 8 : 16;

    // -----------------------------------------------------------------------------------------------------------------------------------
    // buffers: see ActivationPool (large activations recycled by size as soon as they are dropped, small ones freed together after a fence)
    // -----------------------------------------------------------------------------------------------------------------------------------
    private Buf Tmp(long n) => _pool.Get(n);
    private void Drop(Buf b) => _pool.Drop(b);
    private void Flush() => _pool.Flush();

    private MemoryBuffer1D<int, Stride1D.Dense> Table(int kind, int T, int H, int W, int cnt)
    {
        var key = (kind, T, H, W, kind >= 2 ? 0 : cnt);
        if (_tables.TryGetValue(key, out var t)) return t;
        long rows = kind == 2 ? 4L * T * H * W : kind == 3 ? (long)T * (H / 2) * (W / 2) : (long)T * H * W;
        t = _acc.Allocate1D<int>(rows * 27);
        switch (kind)
        {
            case 0: _wk.CausalTable(t.View, T, H, W, cnt); break;          // 3x3x3 causal, output [T, H, W]
            case 1: _wk.TimeTable(t.View, T, H, W, cnt); break;            // (3,1,1) causal, output [T, H, W]
            case 2: _wk.UpTable(t.View, T, H, W); break;                   // nearest x2 + 3x3, input [T, H, W], output [T, 2H, 2W]
            case 3: _wk.DownTable(t.View, T, H, W); break;                 // zero pad right / bottom, 3x3 stride 2, input [T, H, W], output [T, H/2, W/2]
        }
        _tables[key] = t;
        return t;
    }

    private Buf Concat(Cache? c, int cnt, Buf x, int T, int hw, int cin)
    {
        if (cnt == 0 || c?.Packed == null) return x;
        var cat = Tmp((long)(cnt + T) * hw * cin);
        _wk.UnpackHalf2(c.Packed.View.SubView(0, (long)cnt * hw * cin / 2), cat.View.SubView(0, (long)cnt * hw * cin), cnt * hw * cin / 2);
        cat.View.SubView((long)cnt * hw * cin, (long)T * hw * cin).CopyFrom(x.View.SubView(0, (long)T * hw * cin));
        return cat;
    }

    private void StoreCache(string name, Buf xcat, int frames, int hw, int cin)
    {
        // the last min(2, frames) frames of the concatenated input
        int keep = Math.Min(2, frames);
        if (!_caches.TryGetValue(name, out var c)) _caches[name] = c = new Cache();
        c.Packed ??= _acc.Allocate1D<uint>(2L * hw * cin / 2);
        _wk.PackHalf2(xcat.View.SubView((long)(frames - keep) * hw * cin, (long)keep * hw * cin), c.Packed.View.SubView(0, (long)keep * hw * cin / 2), keep * hw * cin / 2);
        c.Frames = keep; c.Rep = false;
    }

    /// <summary>
    /// One convolution / pointwise layer, timed when <see cref="Trace"/> is on: device-synced before and after (true per-layer time on the desktop backends; on WebGPU
    /// a synchronous Synchronize only flushes, so the browser numbers are dispatch times), printed as "[Wan] vae conv NAME rows x cin->cout xTAPS: ms, GFLOPS".
    /// </summary>
    private void TraceConv(string name, long rows, int cin, int cout, int taps, Action run)
    {
        if (!Trace) { run(); return; }
        _acc.Synchronize();
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        run();
        _acc.Synchronize();
        double ms = (System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        Console.WriteLine($"[Wan] vae conv {name} {rows} x {cin}->{cout} x{taps}: {ms:F1} ms, {2.0 * rows * cin * cout * taps / (ms * 1e6):F0} GFLOPS");
    }

    /// <summary>CausalConv3d 3x3x3 with the feature cache: x [T*H*W, cin] -> [T*H*W, cout].</summary>
    private Buf ConvCausal(string name, Buf x, int T, int H, int W, int cin, int cout)
    {
        int hw = H * W;
        _caches.TryGetValue(name, out var c);
        int cnt = c?.Packed == null ? 0 : c.Frames;
        if ((long)(cnt + T) * hw * cin * 4 > Ltx.LtxDecodeTiling.Limit(_acc, MaxBufferBytes)) return ConvCausalRows(name, c, cnt, x, T, H, W, cin, cout);
        var xcat = Concat(c, cnt, x, T, hw, cin);
        if (_cacheEnabled) StoreCache(name, xcat, cnt + T, hw, cin);
        var y = Tmp((long)T * hw * cout);
        TraceConv(name, (long)T * hw, cin, cout, 27, () => _sk.ConvTaps(xcat.View, Table(0, T, H, W, cnt).View, _w.F16(name + ".weight"), _w.F16(name + ".bias"), y.View, T * hw, cin, cout, 27));
        if (!ReferenceEquals(xcat, x)) Drop(xcat);
        return y;
    }

    /// <summary>
    /// <see cref="ConvCausal"/> when the cached frames + the chunk's frames pass a buffer (12-07 size audit: stage 3 at 1920 x 1088 concatenated 3 frames of
    /// 544 x 960 x 512 = 3.2 GB): row pieces of every frame, each gathering its rows plus a one-row halo of all those frames (cache frames unpacked from their
    /// halves, as the concat does), so every output is the same sum. The new cache is written after the last piece read the old one, from the same halves.
    /// </summary>
    private Buf ConvCausalRows(string name, Cache? c, int cnt, Buf x, int T, int H, int W, int cin, int cout)
    {
        int hw = H * W, F = cnt + T;
        long limit = Ltx.LtxDecodeTiling.Limit(_acc, MaxBufferBytes) / 4;
        int P = (int)Math.Max(1, Math.Min(H, limit / ((long)F * W * cin) - 2));
        var y = Tmp((long)T * hw * cout);
        var sub = Tmp((long)F * Math.Min(H, P + 2) * W * cin);
        var tb = _acc.Allocate1D<int>((long)P * W * 27);
        for (int y0 = 0; y0 < H; y0 += P)
        {
            int y1 = Math.Min(H, y0 + P), i0 = Math.Max(0, y0 - 1), i1 = Math.Min(H, y1 + 1), inRows = i1 - i0;
            long piece = (long)inRows * W * cin;
            for (int f = 0; f < F; f++)
            {
                long src = ((long)(f < cnt ? f : f - cnt) * hw + (long)i0 * W) * cin;
                var to = sub.View.SubView(f * piece, piece);
                if (f < cnt) _wk.UnpackHalf2(c!.Packed!.View.SubView(src / 2, piece / 2), to, (int)(piece / 2));
                else to.CopyFrom(x.View.SubView(src, piece));
            }
            var subView = sub.View.SubView(0, F * piece);
            for (int t = 0; t < T; t++)
            {
                var tbv = tb.View.SubView(0, (long)(y1 - y0) * W * 27);
                _wk.CausalBandTable(tbv, t, H, W, cnt, y0, y1 - y0, i0, inRows);
                int rows = (y1 - y0) * W;
                _sk.ConvTaps(subView, tbv, _w.F16(name + ".weight"), _w.F16(name + ".bias"), y.View.SubView(((long)t * hw + (long)y0 * W) * cout, (long)rows * cout), rows, cin, cout, 27);
                _acc.Submit();
            }
        }
        if (_cacheEnabled)
        {
            // the last min(2, F) frames of [cache | chunk], as StoreCache keeps them: packed cache frames copied as they are, chunk frames packed
            int keep = Math.Min(2, F);
            if (c == null) _caches[name] = c = new Cache();
            long frameU = (long)hw * cin / 2;
            var np = c.Spare ??= _acc.Allocate1D<uint>(2 * frameU);
            for (int j = 0; j < keep; j++)
            {
                int f = F - keep + j;
                if (f < cnt) np.View.SubView(j * frameU, frameU).CopyFrom(c.Packed!.View.SubView(f * frameU, frameU));
                else _wk.PackHalf2(x.View.SubView((long)(f - cnt) * hw * cin, 2 * frameU), np.View.SubView(j * frameU, frameU), (int)frameU);
            }
            c.Spare = c.Packed; c.Packed = np; c.Frames = keep; c.Rep = false;
        }
        Drop(sub);
        _acc.Fence(); tb.Dispose();
        return y;
    }

    private Buf Pointwise(string name, Buf x, int M, int cin, int cout)
    {
        var y = Tmp((long)M * cout);
        TraceConv(name, M, cin, cout, 1, () => _sk.LinearF16(x.View, _w.F16(name + ".weight"), _w.F16(name + ".bias"), y.View, M, cin, cout));
        return y;
    }

    /// <summary>RMS_norm over the channels of every voxel (a copy: the input stays), then SiLU into a new buffer.</summary>
    private Buf NormSilu(Buf x, string gamma, int rows, int C)
    {
        var y = Tmp((long)rows * C);
        y.View.CopyFrom(x.View.SubView(0, (long)rows * C));
        _wk.ChannelRmsNorm(y.View, _w.F32(gamma), rows, C);
        var s = Tmp((long)rows * C);
        _dk.Silu(y.View, s.View, rows * C);
        Drop(y);
        return s;
    }

    private Buf ResBlock(string p, Buf x, int T, int H, int W, int cin, int cout)
    {
        int rows = T * H * W;
        var h = cin != cout ? Pointwise(p + "shortcut", x, rows, cin, cout) : x;
        var a = NormSilu(x, p + "residual.0.gamma", rows, cin);
        var c1 = ConvCausal(p + "residual.2", a, T, H, W, cin, cout); Drop(a);
        var b = NormSilu(c1, p + "residual.3.gamma", rows, cout); Drop(c1);
        var c2 = ConvCausal(p + "residual.6", b, T, H, W, cout, cout); Drop(b);
        _dk.GateResidual(c2.View, h.View, default, -1, rows * cout, cout);          // c2 += h (the residual)
        if (!ReferenceEquals(h, x)) Drop(h);
        Flush();
        return c2;
    }

    private void GrowAttn(ref Buf? b, long n) { if (b == null || b.Length < n) { b?.Dispose(); b = _acc.Allocate1D<float>(n); } }

    private Buf Attention(string p, Buf x, int T, int H, int W, int C)
    {
        int hw = H * W, rows = T * hw;
        var y = Tmp((long)rows * C);
        y.View.CopyFrom(x.View.SubView(0, (long)rows * C));
        _wk.ChannelRmsNorm(y.View, _w.F32(p + "norm.gamma"), rows, C);
        var qkv = Pointwise(p + "to_qkv", y, rows, C, 3 * C); Drop(y);
        // the scores [rows, hw] of as many query rows as one buffer holds (all of them up to the device's buffer limit and int.MaxValue elements: unchanged below it)
        int rowsPerChunk = (int)Math.Max(1, Math.Min(hw, Math.Min(_acc.MaxBufferLengthInBytes / 4, int.MaxValue) / hw));
        long scoreFloats = (long)rowsPerChunk * hw;
        _scores ??= _acc.Allocate1D<float>(scoreFloats);
        if (_scores.Length < scoreFloats) { _scores.Dispose(); _scores = _acc.Allocate1D<float>(scoreFloats); }
        if (WanKernels.AttentionGemm)
        {
            long nd = (long)hw * C;
            GrowAttn(ref _attnQ, nd); GrowAttn(ref _attnKT, nd); GrowAttn(ref _attnV, nd);
        }
        var o = Tmp((long)rows * C);
        for (int f = 0; f < T; f++)
            _wk.SpatialAttention(qkv.View.SubView((long)f * hw * 3 * C, (long)hw * 3 * C), _scores.View, o.View.SubView((long)f * hw * C, (long)hw * C), hw, C,
                _attnQ?.View ?? default, _attnKT?.View ?? default, _attnV?.View ?? default, rowsPerChunk);
        Drop(qkv);
        var proj = Pointwise(p + "proj", o, rows, C, C); Drop(o);
        _dk.GateResidual(proj.View, x.View, default, -1, rows * C, C);              // proj += x (identity)
        Flush();
        return proj;
    }

    /// <summary>Resample "upsample2d" / "upsample3d": the optional causal temporal doubling, then nearest x2 and a 3x3 convolution to <paramref name="cout"/> channels (-1: C; Wan 2.1 halves them). Returns the new frame count.</summary>
    private Buf Upsample(string p, Buf x, ref int T, int H, int W, int C, bool temporal, int cout = -1)
    {
        int co = cout < 0 ? C : cout;
        int hw = H * W;
        var cur = x; int T2 = T;
        if (temporal)
        {
            string name = p + "time_conv";
            _caches.TryGetValue(name, out var c);
            if (c == null) _caches[name] = new Cache { Rep = true };                    // the first chunk: no temporal convolution, no doubling
            else
            {
                int cnt = c.Rep ? 0 : c.Frames;
                // the new cache: the last two frames of the input; one frame is completed with the previous cache's last frame, or with zeros after "Rep"
                var cat = Concat(c, cnt, x, T, hw, C);
                var conv = Tmp((long)T * hw * 2 * C);
                int Tl = T;                                                                  // a lambda cannot capture the ref parameter
                TraceConv(name, (long)Tl * hw, C, 2 * C, 3, () => _sk.ConvTaps(cat.View, Table(1, Tl, H, W, cnt).View, _w.F16(name + ".weight"), _w.F16(name + ".bias"), conv.View, Tl * hw, C, 2 * C, 3));
                if (T >= 2) StoreCache(name, x, T, hw, C);
                else
                {
                    var pair = _pool.GetFresh(2L * hw * C);                                     // cleared below by a fill: never a recycled buffer
                    if (c.Rep || c.Frames == 0) pair.View.SubView(0, (long)hw * C).MemSetToZero();
                    else _wk.UnpackHalf2(c.Packed!.View.SubView((long)(c.Frames - 1) * hw * C / 2, (long)hw * C / 2), pair.View.SubView(0, (long)hw * C), hw * C / 2);
                    pair.View.SubView((long)hw * C, (long)hw * C).CopyFrom(x.View.SubView(0, (long)hw * C));
                    StoreCache(name, pair, 2, hw, C);
                    Drop(pair);
                }
                if (!ReferenceEquals(cat, x)) Drop(cat);
                cur = Tmp(2L * T * hw * C);
                _wk.TimeDouble(conv.View, cur.View, T, hw, C);
                Drop(conv);
                T2 = 2 * T;
            }
        }
        var y = Tmp((long)T2 * 4 * hw * co);
        TraceConv(p + "resample.1", (long)T2 * 4 * hw, C, co, 9, () => _sk.ConvTaps(cur.View, Table(2, T2, H, W, 0).View, _w.F16(p + "resample.1.weight"), _w.F16(p + "resample.1.bias"), y.View, T2 * 4 * hw, C, co, 9));
        if (!ReferenceEquals(cur, x)) Drop(cur);
        T = T2;
        return y;
    }

    private Buf UpBlock(int i, Buf x, ref int T, ref int H, ref int W, int cin, int cout, bool temporal, bool up, bool first)
    {
        string p = $"decoder.upsamples.{i}.";
        int T0 = T, H0 = H, W0 = W;
        var cur = x;
        int c = cin;
        for (int j = 0; j < 3; j++)
        {
            var next = ResBlock($"{p}upsamples.{j}.", cur, T, H, W, c, cout);
            if (!ReferenceEquals(cur, x)) Drop(cur);
            cur = next; c = cout;
        }
        if (up)
        {
            var next = Upsample($"{p}upsamples.3.", cur, ref T, H, W, cout, temporal);
            Drop(cur); cur = next; H *= 2; W *= 2;
            int ft = temporal ? 2 : 1;
            var sc = Tmp((long)(T0 * ft - (first ? ft - 1 : 0)) * H * W * cout);
            _wk.DupUp(x.View, sc.View, T0, H0, W0, cin, cout, ft, 2, first ? ft - 1 : 0);
            _dk.GateResidual(cur.View, sc.View, default, -1, (int)cur.Length, cout);
            Drop(sc);
        }
        Flush();
        return cur;
    }

    // -----------------------------------------------------------------------------------------------------------------------------------
    // encoder (image conditioning): one frame, the first chunk of the reference's chunked encode
    // -----------------------------------------------------------------------------------------------------------------------------------

    /// <summary>Resample "downsample2d" / "downsample3d" for a single frame: pad right and bottom, 3x3 convolution of stride 2 (the temporal convolution of downsample3d is skipped on the first chunk).</summary>
    private Buf Downsample(string p, Buf x, int T, int H, int W, int C)
    {
        var y = Tmp((long)T * (H / 2) * (W / 2) * C);
        TraceConv(p + "resample.1", (long)T * (H / 2) * (W / 2), C, C, 9, () => _sk.ConvTaps(x.View, Table(3, T, H, W, 0).View, _w.F16(p + "resample.1.weight"), _w.F16(p + "resample.1.bias"), y.View, T * (H / 2) * (W / 2), C, C, 9));
        return y;
    }

    private Buf DownBlock(int i, Buf x, ref int T, ref int H, ref int W, int cin, int cout, bool temporal, bool down)
    {
        string p = $"encoder.downsamples.{i}.";
        int T0 = T, H0 = H, W0 = W;
        var cur = x; int c = cin;
        for (int j = 0; j < 2; j++)
        {
            var next = ResBlock($"{p}downsamples.{j}.", cur, T, H, W, c, cout);
            if (!ReferenceEquals(cur, x)) Drop(cur);
            cur = next; c = cout;
        }
        if (down) { var next = Downsample($"{p}downsamples.2.", cur, T, H, W, cout); Drop(cur); cur = next; H /= 2; W /= 2; }
        int ft = temporal ? 2 : 1, fs = down ? 2 : 1;
        var sc = Tmp((long)((T0 + (ft - T0 % ft) % ft) / ft) * (H0 / fs) * (W0 / fs) * cout);
        _wk.AvgDown(x.View, sc.View, T0, H0, W0, cin, cout, ft, fs);
        if (temporal) T = (T0 + (ft - T0 % ft) % ft) / ft;
        _dk.GateResidual(cur.View, sc.View, default, -1, (int)cur.Length, cout);
        Drop(sc);
        Flush();
        return cur;
    }

    /// <summary>
    /// Encode ONE picture (<c>Wan2_2_VAE.encode</c> of a single frame, the image-to-video conditioning): <paramref name="image"/> is [3, 1, H, W] channel-first in [-1, 1] (H and W multiples of 16);
    /// returns the normalised latent mean [48, 1, H/16, W/16], channel-first, ready to replace the first latent frame.
    /// </summary>
    public async Task<float[]> EncodeImageAsync(float[] image, int H, int W)
    {
        if (image.Length != 3L * H * W) throw new ArgumentException($"the picture must be [3, 1, {H}, {W}]");
        using var img = _acc.Allocate1D(image);
        var (moments, hw, stride, Z) = _v21 ? await EncodeMoments21Async(img.View, H, W) : await EncodeMoments22Async(img.View, H, W);
        var host = await moments.View.CopyToHostAsync();
        Drop(moments); Flush();
        var mean = await _w.F32("latents_mean").CopyToHostAsync(); var std = await _w.F32("latents_std").CopyToHostAsync();
        var z = new float[(long)Z * hw];                                                 // (mu - mean) / std, channel-first [Z, 1, h, w]
        for (int c = 0; c < Z; c++) for (int p = 0; p < hw; p++) z[(long)c * hw + p] = (host[(long)p * stride + c] - mean[c]) / std[c];
        return z;
    }

    /// <summary>
    /// <see cref="EncodeImageAsync(float[], int, int)"/> on the device (rule 4): <paramref name="image"/> [3, 1, H, W] channel-first in [-1, 1] (read, not modified); returns the
    /// normalised latent [Z, 1, H/f, W/f] (Wan 2.2: 48 channels, f 16; Wan 2.1: 16, f 8) in a buffer the caller owns. The normalisation runs on the device in float32
    /// (the host path's arithmetic; a device division may round differently on OpenCL).
    /// </summary>
    public async Task<Buf> EncodeImageDeviceAsync(FV image, int H, int W)
    {
        if (image.Length != 3L * H * W) throw new ArgumentException($"the picture must be [3, 1, {H}, {W}]");
        var (moments, hw, stride, Z) = _v21 ? await EncodeMoments21Async(image, H, W) : await EncodeMoments22Async(image, H, W);
        var z = _acc.Allocate1D<float>((long)Z * hw);
        _wk.MomentsToLatent(moments.View, _w.F32("latents_mean"), _w.F32("latents_std"), z.View, Z, stride, hw);
        await _acc.SynchronizeAsync();                                                   // the moments go back to the pool below
        Drop(moments); Flush();
        return z;
    }

    /// <summary><see cref="EncodeImageDeviceAsync"/> from ComfyUI's IMAGE: <paramref name="image"/> [H, W, 3] channel-last in 0..1 on the device (x * 2 - 1, as ComfyUI's VAEEncode).</summary>
    public async Task<Buf> EncodeImage01Async(FV image, int H, int W)
    {
        if (image.Length != 3L * H * W) throw new ArgumentException($"the IMAGE must be [{H}, {W}, 3]");
        using var cf = _acc.Allocate1D<float>(3L * H * W);
        (_ik ??= new ImageTensorKernels(_acc)).FromImage01(image, cf.View, 1, H * W);
        return await EncodeImageDeviceAsync(cf.View, H, W);                              // drains before returning: cf may go
    }
    private ImageTensorKernels? _ik;

    // Wan 2.2: the encoder network on a device picture -> its moments [hw, 96] channel-last (a pooled buffer: the caller Drops it)
    private async Task<(Buf Moments, int Hw, int Stride, int Z)> EncodeMoments22Async(FV img, int H, int W)
    {
        if (H % 16 != 0 || W % 16 != 0) throw new ArgumentException("the picture size must be a multiple of 16");
        _caches.Clear(); _cacheEnabled = false;
        try
        {
            int h2 = H / 2, w2 = W / 2;
            var x0 = Tmp((long)h2 * w2 * 12);
            _wk.PatchifyImage(img, x0.View, 1, H, W);
            int T = 1, Hc = h2, Wc = w2;
            var cur = ConvCausal("encoder.conv1", x0, T, Hc, Wc, 12, 160); Drop(x0);
            Tap?.Invoke("enc_conv1", cur.View, T, Hc, Wc, 160);
            var stages = new[] { (160, 160, false, true), (160, 320, true, true), (320, 640, true, true), (640, 640, false, false) };
            for (int s = 0; s < 4; s++)
            {
                var next = DownBlock(s, cur, ref T, ref Hc, ref Wc, stages[s].Item1, stages[s].Item2, stages[s].Item3, stages[s].Item4);
                Drop(cur); cur = next;
                Tap?.Invoke($"enc_down{s}", cur.View, T, Hc, Wc, stages[s].Item2);
                Flush(); await _acc.SynchronizeAsync();                    // a flush is not a wait: bound the queue to one block (browser WebGPU loses the device when seconds of work are queued)
            }
            var m0 = ResBlock("encoder.middle.0.", cur, T, Hc, Wc, 640, 640); Drop(cur);
            var m1 = Attention("encoder.middle.1.", m0, T, Hc, Wc, 640); Drop(m0);
            var m2 = ResBlock("encoder.middle.2.", m1, T, Hc, Wc, 640, 640); Drop(m1);
            Tap?.Invoke("enc_middle", m2.View, T, Hc, Wc, 640);
            var hn = NormSilu(m2, "encoder.head.0.gamma", T * Hc * Wc, 640); Drop(m2);
            var hc = ConvCausal("encoder.head.2", hn, T, Hc, Wc, 640, 96); Drop(hn);
            Tap?.Invoke("enc_head", hc.View, T, Hc, Wc, 96);
            var moments = Pointwise("conv1", hc, T * Hc * Wc, 96, 96); Drop(hc);        // WanVAE_.conv1: 1x1, then the first 48 channels are mu
            return (moments, Hc * Wc, 96, 48);
        }
        finally { _cacheEnabled = true; }
    }

    /// <summary>
    /// Decode <paramref name="z"/> ([48, Fz, h, w], channel-first, the normalised latent the sampler produced) to video [3, 4 Fz - 3, 16 h, 16 w], clamped to [-1, 1].
    /// </summary>
    public async Task<float[]> DecodeAsync(float[] z, int Fz, int h, int w)
    {
        if (_v21) return await Decode21Async(z, Fz, h, w);                      // Wan 2.1: [16, Fz, h, w] -> [3, 4 Fz - 3, 8 h, 8 w]
        int H8 = h * 16, W8 = w * 16, totalFrames = 4 * Fz - 3;
        // the picture is assembled on the host chunk by chunk (a 720p, 121-frame video is 1.3 GB: it never exists on the device, which also keeps every device buffer small)
        var result = new float[3L * totalFrames * H8 * W8];
        long plane = (long)totalFrames * H8 * W8;
        int writtenFrames = 0;
        async Task EmitAsync(Buf headChunk, int frames, int Hs, int Ws)
        {
            using var chunk = _acc.Allocate1D<float>(3L * frames * Hs * 2 * Ws * 2);
            _wk.UnpatchifyVideo(headChunk.View, chunk.View, frames, Hs, Ws);          // [3, frames, 2 Hs, 2 Ws]
            var host = await chunk.View.CopyToHostAsync();
            long framePixels = (long)Hs * 2 * Ws * 2;
            for (int c = 0; c < 3; c++) Array.Copy(host, c * frames * framePixels, result, c * plane + (long)writtenFrames * framePixels, frames * framePixels);
            writtenFrames += frames;
        }
        await DecodeCoreAsync(z, Fz, h, w, Counted(EmitAsync, 4 * Fz - 3));
        if (writtenFrames != totalFrames) throw new InvalidOperationException($"decoded {writtenFrames} frames, expected {totalFrames}");
        return result;
    }

    /// <summary>
    /// <see cref="DecodeAsync"/> to RGBA bytes, one array per frame: every chunk is unpatchified and converted on the device and read back a frame at a time, so no float array of
    /// the whole clip exists on the host. The conversion is <see cref="WanVideo.GetFrameRgba"/>'s.
    /// </summary>
    public async Task<byte[][]> DecodeRgbaFramesAsync(float[] z, int Fz, int h, int w)
    {
        int totalFrames = 4 * Fz - 3;
        var o = new List<byte[]>(totalFrames);
        var lk = new Ltx.LtxKernels(_acc);
        if (_v21)
        {
            async Task Emit21Async(Buf head, int frames, int Hs, int Ws)
            {
                int pixels = Hs * Ws;
                using var chunk = _acc.Allocate1D<float>(3L * frames * pixels);
                _wk.ToChannelFirstClamp3(head.View, chunk.View, frames * pixels);
                using var packed = _acc.Allocate1D<int>(pixels);
                for (int f = 0; f < frames; f++)
                {
                    lk.FrameRgba(chunk.View, packed.View, frames, pixels, f);
                    var ints = await packed.View.CopyToHostAsync();
                    var frame = new byte[pixels * 4];
                    Buffer.BlockCopy(ints, 0, frame, 0, frame.Length);
                    o.Add(frame);
                }
            }
            await DecodeCore21Async(z, Fz, h, w, Counted(Emit21Async, 4 * Fz - 3));
            if (o.Count != totalFrames) throw new InvalidOperationException($"decoded {o.Count} frames, expected {totalFrames}");
            return o.ToArray();
        }
        async Task EmitAsync(Buf headChunk, int frames, int Hs, int Ws)
        {
            int pixels = Hs * 2 * Ws * 2;
            using var chunk = _acc.Allocate1D<float>(3L * frames * pixels);
            _wk.UnpatchifyVideo(headChunk.View, chunk.View, frames, Hs, Ws);          // [3, frames, 2 Hs, 2 Ws]
            using var packed = _acc.Allocate1D<int>(pixels);
            for (int f = 0; f < frames; f++)
            {
                lk.FrameRgba(chunk.View, packed.View, frames, pixels, f);
                var ints = await packed.View.CopyToHostAsync();
                var frame = new byte[pixels * 4];
                Buffer.BlockCopy(ints, 0, frame, 0, frame.Length);
                o.Add(frame);
            }
        }
        await DecodeCoreAsync(z, Fz, h, w, Counted(EmitAsync, 4 * Fz - 3));
        if (o.Count != totalFrames) throw new InvalidOperationException($"decoded {o.Count} frames, expected {totalFrames}");
        return o.ToArray();
    }

    /// <summary>
    /// <see cref="DecodeAsync"/> into a device buffer the caller owns: frames [4 Fz - 3, H, W, 3] channel-last in 0..1 = clamp((x + 1) / 2, 0, 1) (ComfyUI's IMAGE). Every decoded
    /// chunk is unpatchified and converted on the device straight into it (<see cref="Ltx.LtxKernels.FramesNhwc01"/>); nothing is read back to the host.
    /// </summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeDeviceFramesAsync(float[] z, int Fz, int h, int w) => (await DecodeDeviceFramesCoreAsync(z, null, Fz, h, w, true))[0];

    /// <summary><see cref="DecodeDeviceFramesAsync(float[], int, int, int)"/> from a device latent [Z, Fz, h, w]: nothing crosses to the host at all.</summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeDeviceFramesAsync(FV z, int Fz, int h, int w) => (await DecodeDeviceFramesCoreAsync(null, z, Fz, h, w, true))[0];

    /// <summary>
    /// The device frames of a clip of any size: consecutive buffers of whole frames, each within the device's largest buffer (<see cref="Accelerator.MaxBufferLengthInBytes"/>; one when the clip fits
    /// one: 1920x1088 frames passed one 2 GiB WebGPU buffer from 89 frames). The caller owns them (<see cref="WanVideo.DeviceFrameParts"/>).
    /// </summary>
    public Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> DecodeDeviceFramePartsAsync(FV z, int Fz, int h, int w) => DecodeDeviceFramesCoreAsync(null, z, Fz, h, w, false);

    /// <summary><see cref="DecodeDeviceFramePartsAsync(FV, int, int, int)"/> from a host latent.</summary>
    public Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> DecodeDeviceFramePartsAsync(float[] z, int Fz, int h, int w) => DecodeDeviceFramesCoreAsync(z, null, Fz, h, w, false);

    // the frame buffers for a clip (one when `single`: throws when it needs more)
    /// <summary>The largest frame buffer <see cref="DecodeDeviceFramePartsAsync(FV, int, int, int)"/> may allocate, in bytes. Null (the default): the accelerator's <see cref="Accelerator.MaxBufferLengthInBytes"/>.</summary>
    public long? MaxBufferBytes { get; set; }

    private (List<MemoryBuffer1D<float, Stride1D.Dense>> Parts, int PerPart) FrameParts(int totalFrames, int pixels, bool single)
    {
        long limit = Ltx.LtxDecodeTiling.Limit(_acc, MaxBufferBytes);
        int perPart = Ltx.LtxDecodeTiling.FramesPerDeviceBuffer(limit, pixels);
        if (single && perPart < totalFrames)
            throw new ArgumentException($"the {totalFrames} frames of {pixels} pixels ({12L * totalFrames * pixels} bytes) are larger than one device buffer ({limit} bytes): use DecodeDeviceFramePartsAsync");
        return (Ltx.LtxDecodeTiling.AllocateFrameParts(_acc, totalFrames, pixels, perPart), perPart);
    }

    private async Task<IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>> DecodeDeviceFramesCoreAsync(float[]? z, FV? zDev, int Fz, int h, int w, bool single)
    {
        int totalFrames = 4 * Fz - 3, scale = _v21 ? 8 : 16;
        var (parts, perPart) = FrameParts(totalFrames, h * scale * w * scale, single);
        var lk = new Ltx.LtxKernels(_acc);
        int written = 0;
        try
        {
            // the chunk buffer is still read by the queued conversion when the emit returns: drain before it is released (WebGPU / Wasm: no dispose under pending work)
            async Task Emit21Async(Buf head, int frames, int Hs, int Ws)
            {
                int pixels = Hs * Ws;
                using var chunk = _acc.Allocate1D<float>(3L * frames * pixels);
                _wk.ToChannelFirstClamp3(head.View, chunk.View, frames * pixels);
                Ltx.LtxDecodeTiling.WriteFrames(lk, chunk.View, written, frames, pixels, parts, perPart, totalFrames);
                written += frames;
                await _acc.SynchronizeAsync();
            }
            async Task EmitAsync(Buf headChunk, int frames, int Hs, int Ws)
            {
                int pixels = Hs * 2 * Ws * 2;
                using var chunk = _acc.Allocate1D<float>(3L * frames * pixels);
                _wk.UnpatchifyVideo(headChunk.View, chunk.View, frames, Hs, Ws);          // [3, frames, 2 Hs, 2 Ws]
                Ltx.LtxDecodeTiling.WriteFrames(lk, chunk.View, written, frames, pixels, parts, perPart, totalFrames);
                written += frames;
                await _acc.SynchronizeAsync();
            }
            if (_v21) await DecodeCore21Async(z, Fz, h, w, Counted(Emit21Async, totalFrames), zDev);
            else await DecodeCoreAsync(z, Fz, h, w, Counted(EmitAsync, totalFrames), zDev);
            if (written != totalFrames) throw new InvalidOperationException($"decoded {written} frames, expected {totalFrames}");
            return parts;
        }
        catch { await _acc.SettleAsync(); foreach (var p in parts) p.Dispose(); throw; }
    }

    /// <summary>
    /// <see cref="DecodeAsync"/> in spatial tiles, as diffusers' <c>AutoencoderKLWan.enable_tiling()</c> decodes (the low-memory path: device memory follows the tile, not the frame).
    /// Latent tiles of <paramref name="tileSample"/> / 16 with a stride of <paramref name="strideSample"/> / 16 (defaults 256 / 192 px: 16 / 12 latent positions), each decoded through the
    /// whole causal decoder with fresh caches; the 12-channel outputs before the pixel unshuffle are blended over the overlap (tileSample - strideSample) / 2 = 32 positions with
    /// diffusers' in-place row-then-column blends, cropped, assembled, unpatchified and clamped. Not the same numbers as the untiled decode (the reference's tiled decode is 1.8e-2 from
    /// its untiled one): the reference's own tiled mode.
    /// </summary>
    public async Task<float[]> DecodeTiledAsync(float[] z, int Fz, int h, int w, int tileSample = 256, int strideSample = 192)
    {
        if (_v21) throw new NotSupportedException("tiled decoding is implemented for the Wan 2.2 VAE; decode Wan 2.1 latents with DecodeAsync");
        const int Z = 48, Ch = 12, P = 2, Ratio = 16;
        if (tileSample % Ratio != 0 || strideSample % Ratio != 0 || strideSample > tileSample) throw new ArgumentException("tile and stride must be multiples of 16, stride <= tile");
        int tl = tileSample / Ratio, ts = strideSample / Ratio;
        int sh = h * Ratio / P, sw = w * Ratio / P, sStride = strideSample / P, blend = tileSample / P - sStride, totalFrames = 4 * Fz - 3;
        var r = new float[(long)totalFrames * sh * sw * Ch];                          // the assembled 12-channel output, channel-last [F, sh, sw, 12]
        List<(float[] Data, int Hp, int Wp)>? prev = null;
        int tilesAcross = (w + ts - 1) / ts, tiles = (h + ts - 1) / ts * tilesAcross;
        for (int i = 0; i < h; i += ts)
        {
            var row = new List<(float[] Data, int Hp, int Wp)>();
            for (int j = 0; j < w; j += ts)
            {
                int th = Math.Min(tl, h - i), tw = Math.Min(tl, w - j);
                var sub = new float[(long)Z * Fz * th * tw];
                for (int c = 0; c < Z; c++)
                    for (int f = 0; f < Fz; f++)
                        for (int y = 0; y < th; y++)
                            Array.Copy(z, (((long)c * Fz + f) * h + i + y) * w + j, sub, (((long)c * Fz + f) * th + y) * tw, tw);
                int Hp = th * Ratio / P, Wp = tw * Ratio / P;
                var tile = new float[(long)totalFrames * Hp * Wp * Ch];
                int written = 0;
                async Task EmitAsync(Buf headChunk, int frames, int Hs, int Ws)
                {
                    var host = await headChunk.View.SubView(0, (long)frames * Hs * Ws * Ch).CopyToHostAsync();
                    Array.Copy(host, 0, tile, (long)written * Hs * Ws * Ch, host.Length);
                    written += frames;
                }
                await DecodeCoreAsync(sub, Fz, th, tw, Counted(EmitAsync, totalFrames, i / ts * tilesAcross + j / ts, tiles));
                if (written != totalFrames) throw new InvalidOperationException($"a tile decoded {written} frames, expected {totalFrames}");
                row.Add((tile, Hp, Wp));
            }
            for (int j = 0; j < row.Count; j++)
            {
                var (b, bh, bw) = row[j];
                if (prev != null) BlendV(prev[j].Data, prev[j].Hp, b, bh, bw, blend, totalFrames, Ch);
                if (j > 0) BlendH(row[j - 1].Data, row[j - 1].Wp, b, bh, bw, blend, totalFrames, Ch);
                int y0 = (i / ts) * sStride, x0 = (j) * sStride;
                for (int f = 0; f < totalFrames; f++)
                    for (int y = 0; y < Math.Min(sStride, bh) && y0 + y < sh; y++)
                    {
                        int n = Math.Min(Math.Min(sStride, bw), sw - x0);
                        if (n > 0) Array.Copy(b, (((long)f * bh + y) * bw) * Ch, r, (((long)f * sh + y0 + y) * sw + x0) * Ch, (long)n * Ch);
                    }
            }
            prev = row;
        }
        // unpatchify + clamp on the device, a few frames at a time
        int H8 = sh * P, W8 = sw * P;
        var result = new float[3L * totalFrames * H8 * W8];
        long plane = (long)totalFrames * H8 * W8, framePixels = (long)H8 * W8;
        int step = Math.Max(1, (int)Math.Min(totalFrames, (64L << 20) / ((long)sh * sw * Ch)));
        for (int f0 = 0; f0 < totalFrames; f0 += step)
        {
            int n = Math.Min(step, totalFrames - f0);
            using var head = _acc.Allocate1D(r.AsSpan((int)((long)f0 * sh * sw * Ch), (int)((long)n * sh * sw * Ch)).ToArray());
            using var chunk = _acc.Allocate1D<float>(3L * n * framePixels);
            _wk.UnpatchifyVideo(head.View, chunk.View, n, sh, sw);
            var host = await chunk.View.CopyToHostAsync();
            for (int c = 0; c < 3; c++) Array.Copy(host, c * n * framePixels, result, c * plane + (long)f0 * framePixels, n * framePixels);
        }
        return result;
    }

    /// <summary>
    /// <see cref="DecodeTiledAsync"/> into a device buffer the caller owns: frames [4 Fz - 3, H, W, 3] in 0..1 (ComfyUI's IMAGE), the whole tiled decode on the device. Each tile's
    /// 12-channel output stays on the device, the row / column blends run as kernels (<see cref="WanKernels.BlendV"/> / <see cref="WanKernels.BlendH"/>, the host path's float
    /// weights, in its order), and each tile's crop is unpatchified, clamped and converted straight into the output (<see cref="WanKernels.TileToFrames01"/>): no 12-channel
    /// assembly of the whole clip, and nothing read back. Equal to the host path up to the blends' floating-point contraction (an FMA may round once where the host rounds twice).
    /// </summary>
    public Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeTiledDeviceFramesAsync(float[] z, int Fz, int h, int w, int tileSample = 256, int strideSample = 192)
        => DecodeTiledDeviceFramesCoreAsync(z, null, Fz, h, w, tileSample, strideSample);

    /// <summary><see cref="DecodeTiledDeviceFramesAsync(float[], int, int, int, int, int)"/> from a device latent [48, Fz, h, w]: the tiles are cut on the device too.</summary>
    public Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeTiledDeviceFramesAsync(FV z, int Fz, int h, int w, int tileSample = 256, int strideSample = 192)
        => DecodeTiledDeviceFramesCoreAsync(null, z, Fz, h, w, tileSample, strideSample);

    private async Task<MemoryBuffer1D<float, Stride1D.Dense>> DecodeTiledDeviceFramesCoreAsync(float[]? z, FV? zDev, int Fz, int h, int w, int tileSample, int strideSample)
    {
        if (_v21) throw new NotSupportedException("tiled decoding is implemented for the Wan 2.2 VAE; decode Wan 2.1 latents with DecodeDeviceFramesAsync");
        const int Z = 48, Ch = 12, P = 2, Ratio = 16;
        if (tileSample % Ratio != 0 || strideSample % Ratio != 0 || strideSample > tileSample) throw new ArgumentException("tile and stride must be multiples of 16, stride <= tile");
        int tl = tileSample / Ratio, ts = strideSample / Ratio;
        int sh = h * Ratio / P, sw = w * Ratio / P, sStride = strideSample / P, blend = tileSample / P - sStride, totalFrames = 4 * Fz - 3;
        var o = _acc.Allocate1D<float>((long)totalFrames * 2 * sh * 2 * sw * 3);
        // the blend weights as the host path computes them (double, rounded to float), one table per extent
        var weightTables = new Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>>();
        FV Weights(int ext)
        {
            if (!weightTables.TryGetValue(ext, out var t))
            {
                var host = new float[2 * Math.Max(1, ext)];
                for (int k = 0; k < ext; k++) { host[k] = (float)(1.0 - (double)k / ext); host[ext + k] = (float)((double)k / ext); }
                weightTables[ext] = t = _acc.Allocate1D(host);
            }
            return t.View;
        }
        List<(MemoryBuffer1D<float, Stride1D.Dense> Data, int Hp, int Wp)>? prev = null, row = null;
        try
        {
            int tilesAcross = (w + ts - 1) / ts, tiles = (h + ts - 1) / ts * tilesAcross;
            for (int i = 0; i < h; i += ts)
            {
                row = new List<(MemoryBuffer1D<float, Stride1D.Dense> Data, int Hp, int Wp)>();
                for (int j = 0; j < w; j += ts)
                {
                    int th = Math.Min(tl, h - i), tw = Math.Min(tl, w - j);
                    float[]? sub = null; Buf? subDev = null;
                    if (zDev is { } zd) { subDev = _acc.Allocate1D<float>((long)Z * Fz * th * tw); _wk.ExtractLatentTile(zd, subDev.View, Z, Fz, h, w, i, j, th, tw); }
                    else
                    {
                        sub = new float[(long)Z * Fz * th * tw];
                        for (int c = 0; c < Z; c++)
                            for (int f = 0; f < Fz; f++)
                                for (int y = 0; y < th; y++)
                                    Array.Copy(z!, (((long)c * Fz + f) * h + i + y) * w + j, sub, (((long)c * Fz + f) * th + y) * tw, tw);
                    }
                    int Hp = th * Ratio / P, Wp = tw * Ratio / P;
                    var tile = _acc.Allocate1D<float>((long)totalFrames * Hp * Wp * Ch);
                    row.Add((tile, Hp, Wp));
                    int written = 0;
                    async Task EmitAsync(Buf headChunk, int frames, int Hs, int Ws)
                    {
                        long n = (long)frames * Hs * Ws * Ch;
                        tile.View.SubView((long)written * Hs * Ws * Ch, n).CopyFrom(headChunk.View.SubView(0, n));
                        written += frames;
                        await Task.CompletedTask;
                    }
                    await DecodeCoreAsync(sub, Fz, th, tw, Counted(EmitAsync, totalFrames, i / ts * tilesAcross + j / ts, tiles), subDev?.View);
                    if (subDev != null) { await _acc.SynchronizeAsync(); subDev.Dispose(); }       // read by the decoder's first kernel: drain before release
                    if (written != totalFrames) throw new InvalidOperationException($"a tile decoded {written} frames, expected {totalFrames}");
                }
                for (int j = 0; j < row.Count; j++)
                {
                    var (b, bh, bw) = row[j];
                    if (prev != null) { var (a, ah, _) = prev[j]; int ext = Math.Min(Math.Min(ah, bh), blend); _wk.BlendV(a.View, b.View, Weights(ext), ah, bh, bw * Ch, ext, totalFrames); }
                    if (j > 0) { var (a, _, aw) = row[j - 1]; int ext = Math.Min(Math.Min(aw, bw), blend); _wk.BlendH(a.View, b.View, Weights(ext), aw, bw, bh, ext, Ch, totalFrames); }
                    int y0 = (i / ts) * sStride, x0 = j * sStride;
                    int ch = Math.Min(Math.Min(sStride, bh), sh - y0), cw = Math.Min(Math.Min(sStride, bw), sw - x0);
                    _wk.TileToFrames01(b.View, o.View, totalFrames, bh, bw, ch, cw, y0, x0, sh, sw);
                    _acc.Flush();
                }
                // the previous row is read by this row's blends: drain, then release it
                await _acc.SynchronizeAsync();
                if (prev != null) foreach (var t in prev) t.Data.Dispose();
                prev = row; row = null;
            }
            await _acc.SynchronizeAsync();
            return o;
        }
        catch { o.Dispose(); throw; }
        finally
        {
            if (prev != null) foreach (var t in prev) t.Data.Dispose();
            if (row != null) foreach (var t in row) t.Data.Dispose();
            foreach (var t in weightTables.Values) t.Dispose();
        }
    }

    // diffusers' blend_v / blend_h on channel-last [F, H, W, C] tiles, in place on b (the weights in float32, as torch multiplies a float tensor by a Python float)
    private static void BlendV(float[] a, int ah, float[] b, int bh, int bw, int extent, int frames, int C)
    {
        int ext = Math.Min(Math.Min(ah, bh), extent);
        for (int f = 0; f < frames; f++)
            for (int y = 0; y < ext; y++)
            {
                float wa = (float)(1.0 - (double)y / ext), wb = (float)((double)y / ext);
                long ra = (((long)f * ah + ah - ext + y) * bw) * C, rb = (((long)f * bh + y) * bw) * C;
                for (int k = 0; k < bw * C; k++) b[rb + k] = a[ra + k] * wa + b[rb + k] * wb;
            }
    }
    private static void BlendH(float[] a, int aw, float[] b, int bh, int bw, int extent, int frames, int C)
    {
        int ext = Math.Min(Math.Min(aw, bw), extent);
        for (int f = 0; f < frames; f++)
            for (int y = 0; y < bh; y++)
                for (int x = 0; x < ext; x++)
                {
                    float wa = (float)(1.0 - (double)x / ext), wb = (float)((double)x / ext);
                    long pa = (((long)f * bh + y) * aw + aw - ext + x) * C, pb = (((long)f * bh + y) * bw + x) * C;
                    for (int c = 0; c < C; c++) b[pb + c] = a[pa + c] * wa + b[pb + c] * wb;
                }
    }

    /// <summary>The chunked causal decode of <paramref name="z"/>; every finished chunk's 12-channel head output [frames * Hs * Ws, 12] goes to <paramref name="emit"/> in order.</summary>
    /// <summary>The four up stages and the head of one latent frame's chunk, from the middle block's output <paramref name="m2"/> [T, H, W, 1024] (dropped here), emitting [T', 8H, 8W, 12] pieces.</summary>
    private async Task UpAndHeadAsync(Buf m2, int T, int H, int W, int i, bool first, Func<Buf, int, int, int, Task> emit, System.Diagnostics.Stopwatch sw, bool taps)
    {
        var stages = new[] { (1024, 1024, true, true), (1024, 1024, true, true), (1024, 512, false, true), (512, 256, false, false) };
        var cur = m2;                                                                 // dropped here
        // The last two stages work at 8x and 16x the latent resolution and dominate the memory. They are per-frame operations on top of the causal caches (a convolution sees the same two
        // previous frames whether a chunk is 4 frames or 1), so a chunk whose stage-2 input is big is decoded a few frames at a time: the same numbers, a fraction of the activations.
        int sliceFrames = T;
        for (int s = 0; s < 4; s++)
        {
            if (s == 2)
            {
                long perFrameBytes = (long)H * W * 4 * 4 * 512 * 4;             // the stage-2 upsample output of ONE frame: 4x the pixels, 512 channels, fp32
                sliceFrames = Math.Max(1, (int)Math.Min(T, MaxSliceBytes / Math.Max(1, perFrameBytes)));
                if (sliceFrames < T) break;
            }
            var next = UpBlock(s, cur, ref T, ref H, ref W, stages[s].Item1, stages[s].Item2, stages[s].Item3, stages[s].Item4, first);
            Drop(cur); cur = next;
            if (taps) Tap?.Invoke($"dec_up{s}", cur.View, T, H, W, stages[s].Item2);
            Flush(); await _acc.SynchronizeAsync();
            if (Trace) { Console.WriteLine($"[Wan] vae frame {i} up{s} {sw.ElapsedMilliseconds} ms ({T}x{H}x{W}, {stages[s].Item2} ch)"); sw.Restart(); }
        }
        if (sliceFrames < T)
        {
            int Tin = T, Hin = H, Win = W, frameRows = H * W;
            for (int t0 = 0; t0 < Tin; t0 += sliceFrames)
            {
                int n = Math.Min(sliceFrames, Tin - t0);
                var piece = Tmp((long)n * frameRows * stages[1].Item2);
                piece.View.CopyFrom(cur.View.SubView((long)t0 * frameRows * stages[1].Item2, (long)n * frameRows * stages[1].Item2));
                int Ts = n, Hs = Hin, Ws = Win;
                var sc = piece;
                for (int s = 2; s < 4; s++)
                {
                    var next = UpBlock(s, sc, ref Ts, ref Hs, ref Ws, stages[s].Item1, stages[s].Item2, stages[s].Item3, stages[s].Item4, first);
                    Drop(sc); sc = next;
                    Flush(); await _acc.SynchronizeAsync();
                }
                var hns = NormSilu(sc, "decoder.head.0.gamma", Ts * Hs * Ws, 256); Drop(sc);
                var hcs = ConvCausal("decoder.head.2", hns, Ts, Hs, Ws, 256, 12); Drop(hns);
                await _acc.SynchronizeAsync();
                await emit(hcs, Ts, Hs, Ws);
                Drop(hcs);
                Flush(); await _acc.SynchronizeAsync();
                if (Trace) { Console.WriteLine($"[Wan] vae frame {i} slice {t0}+{n} of {Tin} {sw.ElapsedMilliseconds} ms ({Ts}x{Hs}x{Ws})"); sw.Restart(); }
            }
            Drop(cur);
            Flush(); await _acc.SynchronizeAsync();
            return;
        }
        var hn = NormSilu(cur, "decoder.head.0.gamma", T * H * W, 256); Drop(cur);
        var hc = ConvCausal("decoder.head.2", hn, T, H, W, 256, 12); Drop(hn);
        if (taps) Tap?.Invoke("dec_head", hc.View, T, H, W, 12);
        await _acc.SynchronizeAsync();
        await emit(hc, T, H, W);
        Drop(hc);
        Flush(); await _acc.SynchronizeAsync();
    }

    // ---------------------------------------------------------------------------------------------------------------------------------
    // exact spatial tiles of the up stages + head (12-07 size audit). The middle block (its attention is global over a frame) runs on the whole frame at
    // latent resolution; every later layer is local (3x3 convs, nearest upsampling, per-voxel RMS norms, per-pixel temporal convs over the causal caches),
    // so a tile with a halo of TileHalo latent cells gives its core the same values as the whole frame. The halo is the up path's reach: from the head
    // backwards, 1 + 6 convs at 8x, +1 (upsample conv) -> 4 at 4x, +6 +1 -> 6 at 2x, +6 +1 -> 7 at 1x, +6 = 13 latent cells. Each tile keeps its own
    // causal caches across the latent frames.
    // ---------------------------------------------------------------------------------------------------------------------------------

    /// <summary>The latent cells of context around a tile's core (the up path's receptive field).</summary>
    public const int TileHalo = 13;

    /// <summary>Replaces <see cref="TileHalo"/> for a test's negative control (a halo too small must change the picture). Internal.</summary>
    internal int? TileHaloOverride { get; set; }
    private int Halo => TileHaloOverride ?? TileHalo;

    /// <summary>The bytes a frame chunk's up path holds per latent cell at its peak (stage 1's output: 4 frames x 16 pixels x 1024 channels, fp32).</summary>
    private const long BytesPerLatentCell = 4L * 16 * 1024 * 4;

    /// <summary>Forces the tile grid (rows, columns of tiles) of every decode; null: tiles only when a frame's up path would pass the buffer limit. Internal: tests.</summary>
    internal (int Rows, int Cols)? TileGridOverride { get; set; }

    /// <summary>The tile grid the last decode used (1 x 1: the whole frame).</summary>
    public (int Rows, int Cols) LastTileGrid { get; private set; } = (1, 1);

    internal (int Rows, int Cols)? DecodeTilePlan(int h, int w)
    {
        if (TileGridOverride is { } o) { LastTileGrid = o; return o.Rows * o.Cols > 1 ? o : null; }
        long limit = Ltx.LtxDecodeTiling.Limit(_acc, MaxBufferBytes);
        if ((long)h * w * BytesPerLatentCell <= limit) { LastTileGrid = (1, 1); return null; }
        // the fewest tiles whose (core + 2 halos) area fits: grow the grid along the longer side of the tile
        long cells = limit / BytesPerLatentCell;
        int rows = 1, cols = 1;
        while (true)
        {
            int th = Math.Min(h, (h + rows - 1) / rows + 2 * Halo), tw = Math.Min(w, (w + cols - 1) / cols + 2 * Halo);
            if ((long)th * tw <= cells) break;
            if (th >= tw && rows < h) rows++; else if (cols < w) cols++; else if (rows < h) rows++;
            else { LastTileGrid = (1, 1); return null; }      // one cell + its halo (27 x 27 = 191 MB) passes the limit: only an artificial MaxBufferBytes gets here
        }
        LastTileGrid = (rows, cols);
        return (rows, cols);
    }

    private List<Dictionary<string, Cache>>? _tileCaches;

    private async Task TiledUpAndHeadAsync(Buf m2, int h, int w, int i, (int Rows, int Cols) grid, Func<Buf, int, int, int, Task> emit, System.Diagnostics.Stopwatch sw)
    {
        var whole = _caches;
        if (i == 0 || _tileCaches == null || _tileCaches.Count != grid.Rows * grid.Cols)
            _tileCaches = Enumerable.Range(0, grid.Rows * grid.Cols).Select(_ => new Dictionary<string, Cache>()).ToList();
        int Tout = i == 0 ? 1 : 4, Ho = 8 * h, Wo = 8 * w;
        var frames = Tmp((long)Tout * Ho * Wo * 12);
        try
        {
            for (int ty = 0; ty < grid.Rows; ty++)
                for (int tx = 0; tx < grid.Cols; tx++)
                {
                    int cy0 = ty * h / grid.Rows, cy1 = (ty + 1) * h / grid.Rows, cx0 = tx * w / grid.Cols, cx1 = (tx + 1) * w / grid.Cols;     // the core
                    int y0 = Math.Max(0, cy0 - Halo), y1 = Math.Min(h, cy1 + Halo), x0 = Math.Max(0, cx0 - Halo), x1 = Math.Min(w, cx1 + Halo);
                    int th = y1 - y0, tw = x1 - x0;
                    var tile = Tmp((long)th * tw * 1024);
                    _wk.CopyBox(m2.View, h, w, tile.View, th, tw, y0, x0, 0, 0, th, tw, 1024, 1);
                    _caches = _tileCaches[ty * grid.Cols + tx];
                    int written = 0;
                    await UpAndHeadAsync(tile, 1, th, tw, i, i == 0, (piece, Tp, Hp, Wp) =>
                    {
                        // the core's pixels of these frames into the whole frames (8x the latent cells)
                        _wk.CopyBox(piece.View, Hp, Wp, frames.View.SubView((long)written * Ho * Wo * 12, (long)Tp * Ho * Wo * 12), Ho, Wo,
                            8 * (cy0 - y0), 8 * (cx0 - x0), 8 * cy0, 8 * cx0, 8 * (cy1 - cy0), 8 * (cx1 - cx0), 12, Tp);
                        written += Tp;
                        return Task.CompletedTask;
                    }, sw, taps: false);
                    if (written != Tout) throw new InvalidOperationException($"tile ({ty}, {tx}) of frame {i} gave {written} frames, expected {Tout}");
                }
        }
        finally { _caches = whole; }
        Drop(m2);
        await _acc.SynchronizeAsync();
        await emit(frames, Tout, Ho, Wo);
        Drop(frames);
        Flush(); await _acc.SynchronizeAsync();
    }

    private void DisposeTileCaches()
    {
        if (_tileCaches == null) return;
        foreach (var d in _tileCaches) foreach (var c in d.Values) { c.Packed?.Dispose(); c.Spare?.Dispose(); }
        _tileCaches = null;
    }

    /// <summary>Called while a clip is decoded, after each piece of frames, with (pieces of work done, of how many): the clip's frames, times the tiles of a tiled decode.</summary>
    public Action<int, int>? FramesDone { get; set; }

    // emit, then report: `tile` of `tiles` is what a tiled decode is at
    private Func<Buf, int, int, int, Task> Counted(Func<Buf, int, int, int, Task> emit, int totalFrames, int tile = 0, int tiles = 1)
    {
        int done = tile * totalFrames;
        return async (head, frames, H, W) => { await emit(head, frames, H, W); done += frames; FramesDone?.Invoke(done, tiles * totalFrames); };
    }

    private async Task DecodeCoreAsync(float[]? z, int Fz, int h, int w, Func<Buf, int, int, int, Task> emit, FV? zDev = null)
    {
        const int Z = 48;
        int hw = h * w;
        // z * std + mean (the reference: z / (1 / std) + mean), channel-first -> channel-last: on the host for a host latent, on the device for a device latent
        _caches.Clear();
        Buf zIn;
        if (zDev is { } zd)
        {
            zIn = _acc.Allocate1D<float>((long)Fz * hw * Z);
            _wk.LatentToChannelLast(zd, _w.F32("latents_mean"), _w.F32("latents_std"), zIn.View, Z, Fz, hw);
        }
        else
        {
            var mean = await _w.F32("latents_mean").CopyToHostAsync(); var std = await _w.F32("latents_std").CopyToHostAsync();
            var zc = new float[(long)Fz * hw * Z];
            for (int c = 0; c < Z; c++)
                for (int f = 0; f < Fz; f++)
                    for (int p = 0; p < hw; p++)
                        zc[((long)f * hw + p) * Z + c] = z![((long)c * Fz + f) * hw + p] * std[c] + mean[c];
            zIn = _acc.Allocate1D(zc);
        }
        var zBuf = Pointwise("conv2", zIn, Fz * hw, Z, Z);
        Tap?.Invoke("dec_conv2", zBuf.View, Fz, h, w, Z);
        var EmitAsync = emit;
        for (int i = 0; i < Fz; i++)
        {
            int T = 1, H = h, W = w;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var xi = Tmp((long)hw * Z);
            xi.View.CopyFrom(zBuf.View.SubView((long)i * hw * Z, (long)hw * Z));
            var y = ConvCausal("decoder.conv1", xi, T, H, W, Z, 1024); Drop(xi);
            Tap?.Invoke("dec_conv1", y.View, T, H, W, 1024);
            var m0 = ResBlock("decoder.middle.0.", y, T, H, W, 1024, 1024); Drop(y);
            var m1 = Attention("decoder.middle.1.", m0, T, H, W, 1024); Drop(m0);
            var m2 = ResBlock("decoder.middle.2.", m1, T, H, W, 1024, 1024); Drop(m1);
            Tap?.Invoke("dec_middle", m2.View, T, H, W, 1024);
            if (Trace) { await _acc.SynchronizeAsync(); Console.WriteLine($"[Wan] vae frame {i} middle {sw.ElapsedMilliseconds} ms"); sw.Restart(); }
            if (DecodeTilePlan(h, w) is { } plan) await TiledUpAndHeadAsync(m2, h, w, i, plan, EmitAsync, sw);
            else await UpAndHeadAsync(m2, T, H, W, i, i == 0, EmitAsync, sw, taps: true);
        }
        zIn.Dispose(); Drop(zBuf); Flush();
        foreach (var c in _caches.Values) { c.Packed?.Dispose(); c.Spare?.Dispose(); }
        DisposeTileCaches();
        _caches.Clear();
    }

    // -----------------------------------------------------------------------------------------------------------------------------------
    // Wan 2.1: encoder / decoder as flat lists of residual blocks and resamples (the reference's Encoder3d / Decoder3d), channel counts read from the weights
    // -----------------------------------------------------------------------------------------------------------------------------------

    private int ConvOut(string name) => _w.Shape(name + ".weight")[0];                                  // [co, taps, ci] after WanComfyFormat.AdaptVaeAsync
    private int GammaChannels(string name) => _w.Shape(name)[0];

    /// <summary>One flat stage list (<c>encoder.downsamples</c> or <c>decoder.upsamples</c>): residual blocks and resamples in order.</summary>
    private async Task<Buf> Stages21Async(string list, Buf x, int T, int H, int W, int C, bool down, Action<int, Buf, int, int, int, int>? tap)
    {
        var cur = x;
        for (int i = 0; ; i++)
        {
            string p = $"{list}.{i}.";
            Buf next;
            if (_w.Has(p + "residual.0.gamma"))
            {
                int cin = GammaChannels(p + "residual.0.gamma"), cout = ConvOut(p + "residual.2");
                if (cin != C) throw new InvalidDataException($"{p}: {cin} input channels, the previous stage gives {C}");
                next = ResBlock(p, cur, T, H, W, cin, cout); C = cout;
            }
            else if (_w.Has(p + "resample.1.weight"))
            {
                if (down) { next = Downsample(p, cur, T, H, W, C); H /= 2; W /= 2; }                   // downsample3d's temporal convolution is skipped for one frame (the first chunk)
                else
                {
                    int cout = ConvOut(p + "resample.1");
                    next = Upsample(p, cur, ref T, H, W, C, _w.Has(p + "time_conv.weight"), cout); H *= 2; W *= 2; C = cout;
                }
            }
            else break;
            if (!ReferenceEquals(cur, x)) Drop(cur);
            cur = next;
            tap?.Invoke(i, cur, T, H, W, C);
            Flush(); await _acc.SynchronizeAsync();                              // a flush is not a wait: bound the queue (browser WebGPU loses the device when seconds of work are queued)
        }
        return cur;
    }

    // Wan 2.1: [3, 1, H, W] in [-1, 1] (multiples of 8) -> the moments [hw, 2 Z] channel-last, mu = the first Z = 16 (a pooled buffer: the caller Drops it)
    private async Task<(Buf Moments, int Hw, int Stride, int Z)> EncodeMoments21Async(FV img, int H, int W)
    {
        if (H % 8 != 0 || W % 8 != 0) throw new ArgumentException("the picture size must be a multiple of 8");
        _caches.Clear(); _cacheEnabled = false;
        try
        {
            var x0 = Tmp((long)H * W * 3);
            _wk.ToChannelLast3(img, x0.View, H * W);
            int T = 1, c1 = ConvOut("encoder.conv1");
            var cur = ConvCausal("encoder.conv1", x0, T, H, W, 3, c1); Drop(x0);
            Tap?.Invoke("enc_conv1", cur.View, T, H, W, c1);
            int Hc = H, Wc = W, C = c1;
            var down = await Stages21Async("encoder.downsamples", cur, T, H, W, c1, true, (i, b, t, h, w, c) => { Hc = h; Wc = w; C = c; Tap?.Invoke($"enc_down{i}", b.View, t, h, w, c); });
            if (!ReferenceEquals(down, cur)) Drop(cur);
            var m0 = ResBlock("encoder.middle.0.", down, T, Hc, Wc, C, C); Drop(down);
            var m1 = Attention("encoder.middle.1.", m0, T, Hc, Wc, C); Drop(m0);
            var m2 = ResBlock("encoder.middle.2.", m1, T, Hc, Wc, C, C); Drop(m1);
            Tap?.Invoke("enc_middle", m2.View, T, Hc, Wc, C);
            var hn = NormSilu(m2, "encoder.head.0.gamma", T * Hc * Wc, C); Drop(m2);
            int z2 = ConvOut("encoder.head.2");
            var hc = ConvCausal("encoder.head.2", hn, T, Hc, Wc, C, z2); Drop(hn);
            var moments = Pointwise("conv1", hc, T * Hc * Wc, z2, z2); Drop(hc);                     // quant_conv; the first half of the channels is mu
            return (moments, Hc * Wc, z2, z2 / 2);
        }
        finally { _cacheEnabled = true; }
    }

    /// <summary>Wan 2.1's chunked causal decode: per latent frame, the head's [frames * H * W, 3] output goes to <paramref name="emit"/> in order (1 frame, then 4 per chunk).</summary>
    private async Task DecodeCore21Async(float[]? z, int Fz, int h, int w, Func<Buf, int, int, int, Task> emit, FV? zDev = null)
    {
        int Z = LatentChannels, hw = h * w;
        _caches.Clear();
        Buf zInBuf;
        if (zDev is { } zd)
        {
            zInBuf = _acc.Allocate1D<float>((long)Fz * hw * Z);
            _wk.LatentToChannelLast(zd, _w.F32("latents_mean"), _w.F32("latents_std"), zInBuf.View, Z, Fz, hw);
        }
        else
        {
            var mean = await _w.F32("latents_mean").CopyToHostAsync(); var std = await _w.F32("latents_std").CopyToHostAsync();
            var zc = new float[(long)Fz * hw * Z];
            for (int c = 0; c < Z; c++)
                for (int f = 0; f < Fz; f++)
                    for (int p = 0; p < hw; p++)
                        zc[((long)f * hw + p) * Z + c] = z![((long)c * Fz + f) * hw + p] * std[c] + mean[c];
            zInBuf = _acc.Allocate1D(zc);
        }
        using var zIn = zInBuf;
        var zBuf = Pointwise("conv2", zIn, Fz * hw, Z, Z);                                         // post_quant_conv
        int Cm = ConvOut("decoder.conv1");
        for (int i = 0; i < Fz; i++)
        {
            int T = 1;
            var xi = Tmp((long)hw * Z);
            xi.View.CopyFrom(zBuf.View.SubView((long)i * hw * Z, (long)hw * Z));
            var y = ConvCausal("decoder.conv1", xi, T, h, w, Z, Cm); Drop(xi);
            var m0 = ResBlock("decoder.middle.0.", y, T, h, w, Cm, Cm); Drop(y);
            var m1 = Attention("decoder.middle.1.", m0, T, h, w, Cm); Drop(m0);
            var m2 = ResBlock("decoder.middle.2.", m1, T, h, w, Cm, Cm); Drop(m1);
            Tap?.Invoke("dec_middle", m2.View, T, h, w, Cm);
            int Tc = T, Hc = h, Wc = w, C = Cm;
            var up = await Stages21Async("decoder.upsamples", m2, T, h, w, Cm, false, (s, b, t, hh, ww, c) => { Tc = t; Hc = hh; Wc = ww; C = c; Tap?.Invoke($"dec_up{s}", b.View, t, hh, ww, c); });
            if (!ReferenceEquals(up, m2)) Drop(m2);
            var hn = NormSilu(up, "decoder.head.0.gamma", Tc * Hc * Wc, C); Drop(up);
            var hc = ConvCausal("decoder.head.2", hn, Tc, Hc, Wc, C, 3); Drop(hn);
            Tap?.Invoke("dec_head", hc.View, Tc, Hc, Wc, 3);
            await _acc.SynchronizeAsync();
            await emit(hc, Tc, Hc, Wc);
            Drop(hc);
            Flush(); await _acc.SynchronizeAsync();
        }
        Drop(zBuf); Flush();
        foreach (var c in _caches.Values) { c.Packed?.Dispose(); c.Spare?.Dispose(); }
        _caches.Clear();
    }

    /// <summary>Wan 2.1 <see cref="DecodeAsync"/>: [16, Fz, h, w] -> video [3, 4 Fz - 3, 8 h, 8 w] in [-1, 1].</summary>
    private async Task<float[]> Decode21Async(float[] z, int Fz, int h, int w)
    {
        int H8 = h * 8, W8 = w * 8, totalFrames = 4 * Fz - 3;
        var result = new float[3L * totalFrames * H8 * W8];
        long plane = (long)totalFrames * H8 * W8;
        int written = 0;
        async Task EmitAsync(Buf head, int frames, int Hs, int Ws)
        {
            int pixels = frames * Hs * Ws;
            using var chunk = _acc.Allocate1D<float>(3L * pixels);
            _wk.ToChannelFirstClamp3(head.View, chunk.View, pixels);                                 // [3, frames, Hs, Ws]
            var host = await chunk.View.CopyToHostAsync();
            for (int c = 0; c < 3; c++) Array.Copy(host, (long)c * pixels, result, c * plane + (long)written * Hs * Ws, pixels);
            written += frames;
        }
        await DecodeCore21Async(z, Fz, h, w, Counted(EmitAsync, 4 * Fz - 3));
        if (written != totalFrames) throw new InvalidOperationException($"decoded {written} frames, expected {totalFrames}");
        return result;
    }

    /// <summary>Log the time of every decoder stage (each is awaited to completion, so the times are the device time): <c>[Wan] vae ...</c> lines on the console.</summary>
    public bool Trace { get; set; }

    /// <summary>
    /// The most memory the decoder's last two stages may use for one chunk's upsample output; a bigger chunk is decoded a few frames at a time (identical result). Default 700 MB:
    /// 640x352 is decoded whole, 832x480 and up in slices. Set it small in a test to force slicing.
    /// </summary>
    public long MaxSliceBytes { get; set; } = 700L << 20;

    public void Dispose()
    {
        _pool.Dispose();
        foreach (var t in _tables.Values) t.Dispose();
        _tables.Clear();
        foreach (var c in _caches.Values) { c.Packed?.Dispose(); c.Spare?.Dispose(); }
        _caches.Clear();
        _scores?.Dispose(); _attnQ?.Dispose(); _attnKT?.Dispose(); _attnV?.Dispose();
        _dk.Dispose();
        _sk.Dispose();
    }
}
