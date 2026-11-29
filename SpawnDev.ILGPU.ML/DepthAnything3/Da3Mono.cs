using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.StableDiffusion;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.DepthAnything3;

using FV = ArrayView1D<float, Stride1D.Dense>;
using HV = ArrayView1D<global::ILGPU.Half, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;
using Buf = MemoryBuffer1D<float, Stride1D.Dense>;

/// <summary>
/// Depth Anything 3 mono (DA3MONO-LARGE) natively, from ComfyUI's single-file safetensors (Comfy-Org/Depth-Anything-3,
/// geometry_estimation/depth_anything_3_mono_large.safetensors: HF-Dinov2 names under <c>model.backbone.*</c>, the DPT head under <c>model.head.*</c>, fp32).
/// A DINOv2 ViT-L/14 backbone (24 blocks, 16 heads x 64, LayerScale, exact GELU) feeds blocks 4 / 11 / 17 / 23 (final LayerNorm applied, cls token dropped)
/// to a DPT head (projections, resize layers, four RefineNet fusions, bilinear align_corners) with a depth output (exp) and a sky output (ReLU), at the
/// model's input size. Conventions from the Apache-2.0 reference (ByteDance-Seed/Depth-Anything-3), Plans/da3-native-mono-2026-11-29.md; ComfyUI is a
/// black box (its run gates this). Activations fp32 and channel-last; weights as fp16 high + low halves (fp32's precision) on the exact (fp32) GEMMs.
/// </summary>
public sealed class Da3Mono : IDisposable
{
    /// <summary>The ViT width, heads, head width, patch size, the trained position grid (518 px).</summary>
    public const int Dim = 1024, Heads = 16, HeadDim = 64, Patch = 14, PosGrid = 37, Layers = 24, Features = 256;
    private static readonly int[] OutLayers = { 4, 11, 17, 23 };
    private static readonly int[] OutChannels = { 256, 512, 1024, 1024 };

    private readonly Accelerator _acc;
    private readonly SdWeights _w;
    private readonly SdKernels _k;
    private readonly SparseKernels _sk;
    private readonly DiTKernels _dk;
    private readonly Dictionary<(int, int, int, int, int, int, int, int), MemoryBuffer1D<int, Stride1D.Dense>> _tables = new();
    private readonly Dictionary<int, Buf> _slots = new();
    private readonly List<IDisposable> _retired = new();
    private MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>? _zeroBias;

    /// <summary>Test hook: (stage, activation [rows, C] channel-last, rows, C); valid only during the call. Stages: tokens, block_N, feat_I, l1_rn..l4_rn, fused, depth, sky.</summary>
    public Action<string, FV, int, int>? Tap { get; set; }

    private Da3Mono(Accelerator accelerator, SdWeights weights)
    {
        _acc = accelerator; _w = weights; _k = new SdKernels(accelerator); _sk = new SparseKernels(accelerator);
        _dk = new DiTKernels(accelerator) { PreciseActivations = true };
    }

    /// <summary>Load from the safetensors stream (read once, front to back; the weights go to the device without the managed heap).</summary>
    public static async Task<Da3Mono> LoadAsync(Accelerator accelerator, Stream safetensors, Action<string, double>? onProgress = null, CancellationToken cancellationToken = default)
    {
        var store = new SdWeights { KeepLowHalves = true };
        try
        {
            await SdComponentFile.LoadAsync(accelerator, safetensors, "depth_anything_3_mono", _ => Route, store, onProgress, cancellationToken);
            if (!store.Has("backbone.embeddings.position_embeddings") || !store.Has("head.scratch.output_conv1.weight"))
                throw new InvalidDataException("not a Depth Anything 3 mono checkpoint (model.backbone.* / model.head.*)");
            // one GEMM for q | k | v: the fp16 high halves AND the low halves (the precision), the biases likewise
            for (int l = 0; l < Layers; l++)
            {
                string a = $"backbone.encoder.layer.{l}.attention.attention.";
                foreach (var s in new[] { "weight", "bias" })
                {
                    await store.FuseAsync(accelerator, a + "qkv." + s, a + "query." + s, a + "key." + s, a + "value." + s);
                    await store.FuseAsync(accelerator, a + "qkv." + s + ".lo", a + "query." + s + ".lo", a + "key." + s + ".lo", a + "value." + s + ".lo");
                }
            }
            return new Da3Mono(accelerator, store);
        }
        catch { store.Dispose(); throw; }
    }

    private static (string Local, SdLayout Layout)? Route(string n)
    {
        if (!n.StartsWith("model.", StringComparison.Ordinal)) return null;
        string s = n["model.".Length..];
        // the two non-overlapping ConvTranspose2d (k = stride 4, 2): per-pixel linears [cout * k * k, cin]
        if (s is "head.resize_layers.0.weight" or "head.resize_layers.1.weight") return (s, SdLayout.Transpose);
        return (s, SdLayout.ConvGather);                                      // k x k convolutions to the gather layout; 1x1 / linear / vectors unchanged
    }

    private FV Slot(int slot, long n)
    {
        if (!_slots.TryGetValue(slot, out var b) || b.Length < n)
        {
            if (b != null) _retired.Add(b);
            b = _acc.Allocate1D<float>(Math.Max(n, 64));
            _slots[slot] = b;
        }
        return b.View.SubView(0, n);
    }
    // slot ids (each a separate buffer; ranges of 4 for the per-level ones: features 50..53, projections 10..13, resized 20..23, layerN_rn 30..33)
    private const int SX = 0, SXn = 1, SQkv = 2, SAtt = 3, SH = 4, SF = 5, SScores = 6, SFeat = 50, SProj = 10, SRs = 20, SRn = 30, SA = 40, SB = 41, SC = 42, SD = 43, SBig = 44, SBig2 = 45, SOut = 46, SSky = 47, SRcu = 48, SIn = 60, SDepthOut = 61, SSkyOut = 62;

    private IV Table(int inH, int inW, int outH, int outW, int k, int stride, int pad, int up)
    {
        var key = (inH, inW, outH, outW, k, stride, pad, up);
        if (_tables.TryGetValue(key, out var t)) return t.View;
        t = _acc.Allocate1D<int>((long)outH * outW * 27);
        _k.BuildTable(t.View, inH, inW, outH, outW, k, stride, pad, up);
        _tables[key] = t;
        return t.View;
    }

    private HV ZeroBias(int n)
    {
        if (_zeroBias == null || _zeroBias.Length < n) { if (_zeroBias != null) _retired.Add(_zeroBias); _zeroBias = _acc.Allocate1D<global::ILGPU.Half>(Math.Max(n, 1024)); _zeroBias.MemSetToZero(); }
        return _zeroBias.View.SubView(0, n);
    }

    // a linear / 1x1 convolution on rows: y [rows, cout] = x [rows, cin] W^T + b, fp32 activations, W = hi + lo
    private void Lin(string name, FV x, FV y, int rows, int cin, int cout)
        => _k.Conv(x, Table(rows, 1, rows, 1, 1, 1, 0, 1), _w[name + ".weight"], _w.Opt(name + ".bias") ?? ZeroBias(cout), y, rows, cin, cout, 1, exact: true,
            _w.Lo(name + ".weight"), _w.Lo(name + ".bias"));

    // a 3x3 convolution, padding 1 (stride 1 or 2), on channel-last [H * W, cin]
    private void Conv3(string name, FV x, FV y, int H, int W, int cin, int cout, int stride = 1)
    {
        int oh = (H + 2 - 3) / stride + 1, ow = (W + 2 - 3) / stride + 1;
        _k.Conv(x, Table(H, W, oh, ow, 3, stride, 1, 1), _w[name + ".weight"], _w.Opt(name + ".bias") ?? ZeroBias(cout), y, oh * ow, cin, cout, 9, exact: true,
            _w.Lo(name + ".weight"), _w.Lo(name + ".bias"));
    }

    /// <summary>
    /// Run the model on <paramref name="input"/>: the preprocessed picture [3, H, W] (channel-first, ImageNet-normalised; H and W multiples of 14). Returns
    /// views of depth and sky [H * W] (this instance's buffers: valid until the next call).
    /// </summary>
    public async Task<(FV Depth, FV Sky)> RunAsync(FV input, int H, int W)
    {
        if (H % Patch != 0 || W % Patch != 0) throw new ArgumentException($"the input's height and width must be multiples of {Patch}");
        int gh = H / Patch, gw = W / Patch, P = gh * gw, N = P + 1;
        // tokens: patch embedding, cls, position embeddings (bicubic from 37 x 37, DINOv2's +0.1 offset)
        var x = Slot(SX, (long)N * Dim);
        _patch ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, HV, HV, FV, FV, int, int, int>(PatchEmbedImpl);
        _patch(P * Dim, input, _w["backbone.embeddings.patch_embeddings.projection.weight"], _w.Lo("backbone.embeddings.patch_embeddings.projection.weight")!.Value,
            _w.F32("backbone.embeddings.patch_embeddings.projection.bias")!.Value, x, H, W, gw);
        _tokens ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, HV, HV, HV, HV, int, float, float>(TokensImpl);
        // torch's scale for a given scale_factor: 1 / scale_factor (computed in double, used as float), scale_factor = (grid + 0.1) / 37
        float sy = (float)(1.0 / ((gh + 0.1) / PosGrid)), sx = (float)(1.0 / ((gw + 0.1) / PosGrid));
        _tokens(N * Dim, x, _w["backbone.embeddings.position_embeddings"], _w.Lo("backbone.embeddings.position_embeddings")!.Value,
            _w["backbone.embeddings.cls_token"], _w.Lo("backbone.embeddings.cls_token")!.Value, gw, sy, sx);
        Tap?.Invoke("tokens", x, N, Dim);

        var xn = Slot(SXn, (long)N * Dim);
        var qkv = Slot(SQkv, (long)N * 3 * Dim);
        var att = Slot(SAtt, (long)N * Dim);
        var h = Slot(SH, (long)N * Dim);
        var f = Slot(SF, (long)N * 4 * Dim);
        FV scores = _dk.UsesFlashAttention(HeadDim) ? default : Slot(SScores, (long)Heads * N * N);
        _lsAdd ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int>(LayerScaleAddImpl);
        var feats = new FV[4];
        int fi = 0;
        for (int l = 0; l < Layers; l++)
        {
            string b = $"backbone.encoder.layer.{l}.";
            _sk.LayerNormF32(x, xn, _w.F32(b + "norm1.weight")!.Value, _w.F32(b + "norm1.bias")!.Value, N, Dim, 1e-6f);
            Lin(b + "attention.attention.qkv", xn, qkv, N, Dim, 3 * Dim);
            _dk.Attention(qkv, 3 * Dim, 0, qkv, 3 * Dim, Dim, 2 * Dim, scores, att, N, N, Heads, HeadDim);
            Lin(b + "attention.output.dense", att, h, N, Dim, Dim);
            _lsAdd(N * Dim, x, h, _w.F32(b + "layer_scale1.lambda1")!.Value, Dim);
            _sk.LayerNormF32(x, xn, _w.F32(b + "norm2.weight")!.Value, _w.F32(b + "norm2.bias")!.Value, N, Dim, 1e-6f);
            Lin(b + "mlp.fc1", xn, f, N, Dim, 4 * Dim);
            _k.GeluInPlace(f, (long)N * 4 * Dim);
            Lin(b + "mlp.fc2", f, h, N, 4 * Dim, Dim);
            _lsAdd(N * Dim, x, h, _w.F32(b + "layer_scale2.lambda1")!.Value, Dim);
            Tap?.Invoke($"block_{l}", x, N, Dim);
            if (fi < 4 && l == OutLayers[fi])
            {
                // the final norm on the patch tokens (the cls token dropped): [P, 1024] on the gh x gw grid
                var fv = Slot(SFeat + fi, (long)P * Dim);
                _sk.LayerNormF32(x.SubView(Dim, (long)P * Dim), fv, _w.F32("backbone.layernorm.weight")!.Value, _w.F32("backbone.layernorm.bias")!.Value, P, Dim, 1e-6f);
                Tap?.Invoke($"feat_{fi}", fv, P, Dim);
                feats[fi++] = fv;
            }
        }

        // DPT: projections and resize layers (4x, 2x, 1x, 1/2x), then the 3x3 layerN_rn to 256 channels
        _shuffle ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int>(ShuffleImpl);
        var rn = new FV[4]; var rh = new int[4]; var rw = new int[4];
        for (int i = 0; i < 4; i++)
        {
            int oc = OutChannels[i];
            var p = Slot(SProj + i, (long)P * oc);
            Lin($"head.projects.{i}", feats[i], p, P, Dim, oc);
            FV r; int hh, ww;
            if (i <= 1)
            {
                int k = i == 0 ? 4 : 2;
                var lin = Slot(SBig, (long)P * oc * k * k);
                _k.Conv(p, Table(P, 1, P, 1, 1, 1, 0, 1), _w[$"head.resize_layers.{i}.weight"], ZeroBias(oc * k * k), lin, P, oc, oc * k * k, 1, exact: true, _w.Lo($"head.resize_layers.{i}.weight"), null);
                hh = gh * k; ww = gw * k;
                r = Slot(SRs + i, (long)hh * ww * oc);
                _shuffle(hh * ww * oc, lin, _w.F32($"head.resize_layers.{i}.bias")!.Value, r, gw, k, oc);
            }
            else if (i == 2) { r = p; hh = gh; ww = gw; }
            else
            {
                hh = (gh + 2 - 3) / 2 + 1; ww = (gw + 2 - 3) / 2 + 1;
                r = Slot(SRs + i, (long)hh * ww * oc);
                Conv3($"head.resize_layers.{i}", p, r, gh, gw, oc, oc, 2);
            }
            rn[i] = Slot(SRn + i, (long)hh * ww * Features);
            Conv3($"head.scratch.layer{i + 1}_rn", r, rn[i], hh, ww, oc, Features);
            rh[i] = hh; rw[i] = ww;
            Tap?.Invoke($"l{i + 1}_rn", rn[i], hh * ww, Features);
        }

        // fusion: refinenet4 (l4 -> l3's size) .. refinenet1 (x2)
        var o4 = Fuse("head.scratch.refinenet4", rn[3], null, rh[3], rw[3], rh[2], rw[2], SC);
        var o3 = Fuse("head.scratch.refinenet3", o4, rn[2], rh[2], rw[2], rh[1], rw[1], SD);
        var o2 = Fuse("head.scratch.refinenet2", o3, rn[1], rh[1], rw[1], rh[0], rw[0], SC);
        int fh = rh[0] * 2, fwd = rw[0] * 2;
        var o1 = Fuse("head.scratch.refinenet1", o2, rn[0], rh[0], rw[0], fh, fwd, SD);
        Tap?.Invoke("fused", o1, fh * fwd, Features);

        // output_conv1 at the fused size, bilinear (align_corners) to the input size, then the depth (exp) and sky (ReLU) heads
        var c1 = Slot(SA, (long)fh * fwd * 128);
        Conv3("head.scratch.output_conv1", o1, c1, fh, fwd, Features, 128);
        var up = Slot(SBig2, (long)H * W * 128);
        Bilinear(c1, up, fh, fwd, H, W, 128);
        var t32 = Slot(SB, (long)H * W * 32);
        var depth = Slot(SOut, (long)H * W);
        Conv3("head.scratch.output_conv2.0", up, t32, H, W, 128, 32);
        _k.ReluInPlace(t32, (long)H * W * 32);
        Lin("head.scratch.output_conv2.2", t32, depth, H * W, 32, 1);
        _exp ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV>(ExpImpl);
        _exp(H * W, depth);
        var sky = Slot(SSky, (long)H * W);
        Conv3("head.scratch.sky_output_conv2.0", up, t32, H, W, 128, 32);
        _k.ReluInPlace(t32, (long)H * W * 32);
        Lin("head.scratch.sky_output_conv2.2", t32, sky, H * W, 32, 1);
        _k.ReluInPlace(sky, (long)H * W);
        Tap?.Invoke("depth", depth, H * W, 1);
        Tap?.Invoke("sky", sky, H * W, 1);
        await _acc.SynchronizeAsync();
        return (depth, sky);
    }

    /// <summary>
    /// The size the model runs at for an H x W picture (upper_bound_resize): the longest side to <paramref name="processRes"/> (round half to even, as Python's
    /// round), then each side to the nearest multiple of 14 (ties up).
    /// </summary>
    public static (int H, int W) ProcessSize(int H, int W, int processRes = 504)
    {
        double scale = (double)processRes / Math.Max(H, W);
        int h = Math.Max(1, (int)Math.Round(H * scale)), w = Math.Max(1, (int)Math.Round(W * scale));
        static int Div14(int x) { int down = x / Patch * Patch, up = down + Patch; if (down == 0) return Patch; return Math.Abs(up - x) <= Math.Abs(x - down) ? up : down; }
        return (Div14(h), Div14(w));
    }

    /// <summary>
    /// Depth and sky for a picture, as ComfyUI's DA3Inference (mono, upper_bound_resize) returns them: <paramref name="image"/> is ComfyUI's IMAGE on the device,
    /// [H, W, 3] in [0, 1]. It goes to 8 bits (<paramref name="roundToNearest"/>: round; else truncate - identical for any 8-bit source), Pillow's LANCZOS resize to
    /// <see cref="ProcessSize"/> (bit-exact: MEASURED 0 of 254,016 values differ from ComfyUI's model input on run 17), ImageNet normalisation, the model, the mono
    /// sky step (where more than 10 pixels are sky (sky &gt;= 0.3) and more than 10 not, sky depth = the 0.99 quantile of the rest: the reference samples 100,000
    /// pixels at random, this takes them all), then bilinear (align_corners False) back to H x W (MEASURED: ComfyUI's rule, 7.8e-7 against 1.1e-4 with align_corners).
    /// Returns views [H * W] of this instance's buffers (valid until the next call).
    /// </summary>
    public async Task<(FV Depth, FV Sky)> EstimateAsync(FV image, int H, int W, int processRes = 504, bool roundToNearest = false)
    {
        var (ph, pw) = ProcessSize(H, W, processRes);
        var input = Slot(SIn, 3L * ph * pw);
        Preprocess(image, H, W, input, ph, pw, roundToNearest);
        var (d, s) = await RunAsync(input, ph, pw);
        // the mono sky step (at the model's size, before the resize, as the reference)
        var sky504 = await s.CopyToHostAsync();
        int skyN = 0; foreach (var v in sky504) if (v >= 0.3f) skyN++;
        if (skyN > 10 && sky504.Length - skyN > 10)
        {
            var dh = await d.CopyToHostAsync();
            var rest = new List<float>(dh.Length - skyN);
            for (int i = 0; i < dh.Length; i++) if (sky504[i] < 0.3f) rest.Add(dh[i]);
            rest.Sort();
            double pos = 0.99 * (rest.Count - 1); int lo = (int)pos; float frac = (float)(pos - lo);
            float q = lo + 1 < rest.Count ? rest[lo] + (rest[lo + 1] - rest[lo]) * frac : rest[lo];   // torch.quantile's linear rule
            _skyFill ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, float>(SkyFillImpl);
            _skyFill(ph * pw, d, s, q);
        }
        var depth = Slot(SDepthOut, (long)H * W);
        var sky = Slot(SSkyOut, (long)H * W);
        _resize ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, float, float>(BilinearImpl);
        float sh = (float)ph / H, sw = (float)pw / W;
        _resize(H * W, d, depth, ph, pw, W, sh, sw);
        _resize(H * W, s, sky, ph, pw, W, sh, sw);
        await _acc.SynchronizeAsync();
        return (depth, sky);
    }

    // Pillow's 8-bit LANCZOS (ImagingResample: coefficients in double, normalised, to 22-bit fixed point; horizontal pass to an 8-bit image, then vertical)
    private const int PrecisionBits = 32 - 8 - 2;
    private static double Sinc(double x) { if (x == 0.0) return 1.0; x *= Math.PI; return Math.Sin(x) / x; }
    private static double Lanczos(double x) => -3.0 <= x && x < 3.0 ? Sinc(x) * Sinc(x / 3) : 0.0;
    /// <summary>Pillow's precompute_coeffs + normalize_coeffs_8bpc for an in -> out resize: (bounds [out * 2]: xmin, count), (kk [out * ksize]), ksize.</summary>
    internal static (int[] Bounds, int[] Kk, int KSize) PillowLanczos(int inSize, int outSize)
    {
        double scale = (double)inSize / outSize, filterscale = Math.Max(scale, 1.0), support = 3.0 * filterscale;
        int ksize = (int)Math.Ceiling(support) * 2 + 1;
        var bounds = new int[outSize * 2]; var kk = new int[outSize * ksize]; var pre = new double[ksize];
        for (int xx = 0; xx < outSize; xx++)
        {
            double center = (xx + 0.5) * scale, ww = 0.0, ss = 1.0 / filterscale;
            int xmin = (int)(center - support + 0.5); if (xmin < 0) xmin = 0;
            int xmax = (int)(center + support + 0.5); if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            for (int x = 0; x < xmax; x++) { double w = Lanczos((x + xmin - center + 0.5) * ss); pre[x] = w; ww += w; }
            for (int x = 0; x < xmax; x++) if (ww != 0.0) pre[x] /= ww;
            for (int x = 0; x < ksize; x++)
            {
                double k = x < xmax ? pre[x] : 0.0;
                kk[xx * ksize + x] = k < 0 ? (int)(-0.5 + k * (1 << PrecisionBits)) : (int)(0.5 + k * (1 << PrecisionBits));
            }
            bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
        }
        return (bounds, kk, ksize);
    }

    private readonly Dictionary<(int, int), (MemoryBuffer1D<int, Stride1D.Dense> B, MemoryBuffer1D<int, Stride1D.Dense> K, int KSize)> _lanczos = new();
    private (IV B, IV K, int KSize) LanczosOn(int inSize, int outSize)
    {
        if (!_lanczos.TryGetValue((inSize, outSize), out var e))
        {
            var (b, k, ks) = PillowLanczos(inSize, outSize);
            e = (_acc.Allocate1D(b), _acc.Allocate1D(k), ks);
            _lanczos[(inSize, outSize)] = e;
        }
        return (e.B.View, e.K.View, e.KSize);
    }

    /// <summary>Tests: the model input <see cref="EstimateAsync"/> builds from <paramref name="image"/> ([3, ph, pw], this instance's buffer).</summary>
    internal FV PreprocessForTest(FV image, int H, int W, int ph, int pw, bool round = false)
    {
        var input = Slot(SIn, 3L * ph * pw);
        Preprocess(image, H, W, input, ph, pw, round);
        return input;
    }

    private void Preprocess(FV image, int H, int W, FV input, int ph, int pw, bool round)
    {
        var u8 = SlotI(0, (long)H * W * 3);
        _toU8 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, IV, int>(ToU8Impl);
        _toU8(H * W * 3, image, u8, round ? 1 : 0);
        var (bx, kx, ksx) = LanczosOn(W, pw);
        var (by, ky, ksy) = LanczosOn(H, ph);
        var mid = SlotI(1, (long)H * pw * 3);
        _hpass ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, IV, IV, IV, int, int, int>(HorizontalImpl);
        _hpass(H * pw * 3, u8, mid, bx, kx, ksx, W, pw);
        _vpass ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, FV, IV, IV, int, int, int>(VerticalNormalizeImpl);
        _vpass(ph * pw * 3, mid, input, by, ky, ksy, pw, ph);
    }

    private readonly Dictionary<int, MemoryBuffer1D<int, Stride1D.Dense>> _islots = new();
    private IV SlotI(int slot, long n)
    {
        if (!_islots.TryGetValue(slot, out var b) || b.Length < n)
        {
            if (b != null) _retired.Add(b);
            b = _acc.Allocate1D<int>(Math.Max(n, 64));
            _islots[slot] = b;
        }
        return b.View.SubView(0, n);
    }

    private Action<Index1D, FV, IV, int>? _toU8;
    private static void ToU8Impl(Index1D i, FV img, IV u8, int round)
    {
        float v = img[i] * 255f;
        if (round != 0) v = MathF.Round(v);
        u8[i] = Math.Clamp((int)v, 0, 255);          // truncation toward zero after the clamp: numpy's astype(uint8) of a clipped value
    }
    private Action<Index1D, IV, IV, IV, IV, int, int, int>? _hpass;
    // mid [H, outW, 3] = clip8(sum k * u8) along x (Pillow ResampleHorizontal_8bpc)
    private static void HorizontalImpl(Index1D i, IV u8, IV mid, IV bounds, IV kk, int ksize, int inW, int outW)
    {
        int c = i % 3, p = i / 3, xx = p % outW, yy = p / outW;
        int xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1];
        int ss = 1 << (PrecisionBits - 1);
        long rowB = (long)yy * inW;
        for (int x = 0; x < xmax; x++) ss += u8[(rowB + xmin + x) * 3 + c] * kk[xx * ksize + x];
        mid[i] = Math.Clamp(ss >> PrecisionBits, 0, 255);
    }
    private Action<Index1D, IV, FV, IV, IV, int, int, int>? _vpass;
    // the vertical pass, then ToTensor (/ 255) and ImageNet normalisation, channel-first [3, outH, outW]
    private static void VerticalNormalizeImpl(Index1D i, IV mid, FV o, IV bounds, IV kk, int ksize, int W, int outH)
    {
        int c = i % 3, p = i / 3, xx = p % W, yy = p / W;
        int ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1];
        int ss = 1 << (PrecisionBits - 1);
        for (int y = 0; y < ymax; y++) ss += mid[((long)(ymin + y) * W + xx) * 3 + c] * kk[yy * ksize + y];
        int u = Math.Clamp(ss >> PrecisionBits, 0, 255);
        float mean = c == 0 ? 0.485f : c == 1 ? 0.456f : 0.406f, std = c == 0 ? 0.229f : c == 1 ? 0.224f : 0.225f;
        o[(long)c * outH * W + (long)yy * W + xx] = (u / 255f - mean) / std;
    }
    private Action<Index1D, FV, FV, float>? _skyFill;
    private static void SkyFillImpl(Index1D i, FV depth, FV sky, float q) { if (sky[i] >= 0.3f) depth[i] = q; }
    private Action<Index1D, FV, FV, int, int, int, float, float>? _resize;
    // torch upsample_bilinear2d, align_corners False, one channel: src = scale (dst + 0.5) - 0.5 clamped at 0
    private static void BilinearImpl(Index1D i, FV src, FV dst, int inH, int inW, int outW, float sh, float sw)
    {
        int oy = i / outW, ox = i - oy * outW;
        float h1r = MathF.Max(sh * (oy + 0.5f) - 0.5f, 0f), w1r = MathF.Max(sw * (ox + 0.5f) - 0.5f, 0f);
        int h1 = (int)h1r, w1 = (int)w1r;
        int h1p = h1 < inH - 1 ? 1 : 0, w1p = w1 < inW - 1 ? 1 : 0;
        float h1l = h1r - h1, h0l = 1f - h1l, w1l = w1r - w1, w0l = 1f - w1l;
        long r0 = (long)h1 * inW, r1 = (long)(h1 + h1p) * inW;
        dst[i] = h0l * (w0l * src[r0 + w1] + w1l * src[r0 + w1 + w1p]) + h1l * (w0l * src[r1 + w1] + w1l * src[r1 + w1 + w1p]);
    }

    // ---- renders (ComfyUI's DA3Render, a black box fitted on run 17); out [H, W, 3] in [0, 1] (ComfyUI IMAGE) ----

    /// <summary>
    /// min_max: 1 - (d - min) / (max - min), grey (MEASURED against run 17: rms 5e-8). The min / max are read back (two floats' worth of work on the host).
    /// </summary>
    public async Task RenderMinMaxAsync(FV depth, FV output, int count)
    {
        var h = await depth.CopyToHostAsync();
        float mn = float.MaxValue, mx = float.MinValue;
        foreach (var v in h) { if (v < mn) mn = v; if (v > mx) mx = v; }
        Normalize(depth, output, count, mn, mx, 0);
    }

    /// <summary>
    /// v2_style: 1 - clip((d - q01) / (q99 - q01), 0, 1), grey; <paramref name="turbo"/>: that value through the Turbo colour map (Google's polynomial, clipped to
    /// [0, 1]). ComfyUI's bounds come from a random sample (run 17's are within 1.6e-4 of the exact 1 % / 99 % quantiles and its two renders of one depth
    /// disagree by up to 1.2e-3): this takes the exact quantiles (torch.quantile's linear rule), so it matches ComfyUI to its own sampling noise
    /// (MEASURED run 17: grey rms 6.7e-5, Turbo rms 4.6e-4).
    /// </summary>
    public async Task RenderV2Async(FV depth, FV output, int count, bool turbo = false)
    {
        var h = await depth.CopyToHostAsync();
        Array.Sort(h);
        float Q(double q) { double pos = q * (h.Length - 1); int lo = (int)pos; float f = (float)(pos - lo); return lo + 1 < h.Length ? h[lo] + (h[lo + 1] - h[lo]) * f : h[lo]; }
        Normalize(depth, output, count, Q(0.01), Q(0.99), turbo ? 2 : 1);
    }

    private Action<Index1D, FV, FV, float, float, int>? _norm;
    private void Normalize(FV depth, FV output, int count, float lo, float hi, int mode)
    {
        _norm ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, float, float, int>(NormalizeImpl);
        _norm(count, depth, output, lo, hi, mode);
    }
    // mode 0: 1 - (d - lo) / (hi - lo); 1: the same clipped to [0, 1]; 2: Turbo of mode 1. Three channels.
    private static void NormalizeImpl(Index1D idx, FV d, FV o, float lo, float hi, int mode)
    {
        int i = idx;
        float t = (d[i] - lo) / (hi - lo);
        if (mode != 0) t = MathF.Min(MathF.Max(t, 0f), 1f);
        float v = 1f - t;
        if (mode == 2)
        {
            float x2 = v * v, x3 = x2 * v, x4 = x3 * v, x5 = x4 * v;
            float r = 0.13572138f + 4.61539260f * v - 42.66032258f * x2 + 132.13108234f * x3 - 152.94239396f * x4 + 59.28637943f * x5;
            float g = 0.09140261f + 2.19418839f * v + 4.84296658f * x2 - 14.18503333f * x3 + 4.27729857f * x4 + 2.82956604f * x5;
            float b = 0.10667330f + 12.64194608f * v - 60.58204836f * x2 + 110.36276771f * x3 - 89.90310912f * x4 + 27.34824973f * x5;
            o[(long)i * 3] = MathF.Min(MathF.Max(r, 0f), 1f); o[(long)i * 3 + 1] = MathF.Min(MathF.Max(g, 0f), 1f); o[(long)i * 3 + 2] = MathF.Min(MathF.Max(b, 0f), 1f);
            return;
        }
        o[(long)i * 3] = v; o[(long)i * 3 + 1] = v; o[(long)i * 3 + 2] = v;
    }

    // FeatureFusionBlock: out = x0 (+ RCU1(x1)); RCU2; bilinear align_corners to (oh, ow); 1x1 out_conv. Returns the slot's view [oh * ow, 256].
    private FV Fuse(string p, FV x0, FV? x1, int h, int w, int oh, int ow, int slot)
    {
        long n = (long)h * w * Features;
        var a = Slot(SBig, n);
        a.CopyFrom(x0);
        if (x1.HasValue)
        {
            var r = Slot(SBig2, n);
            Rcu(p + ".resConfUnit1", x1.Value, r, h, w);
            _k.AddInPlace(a, r, n);
        }
        var b = Slot(SBig2, n);
        Rcu(p + ".resConfUnit2", a, b, h, w);
        var u = Slot(SA, (long)oh * ow * Features);
        Bilinear(b, u, h, w, oh, ow, Features);
        var o = Slot(slot, (long)oh * ow * Features);
        Lin(p + ".out_conv", u, o, oh * ow, Features, Features);
        return o;
    }

    // ResidualConvUnit: y = conv2(relu(conv1(relu(x)))) + x (no batch norm)
    private void Rcu(string p, FV x, FV y, int h, int w)
    {
        long n = (long)h * w * Features;
        var t = Slot(SB, n);
        t.CopyFrom(x);
        _k.ReluInPlace(t, n);
        var t2 = Slot(SRcu, n);
        Conv3(p + ".conv1", t, t2, h, w, Features, Features);
        _k.ReluInPlace(t2, n);
        Conv3(p + ".conv2", t2, y, h, w, Features, Features);
        _k.AddInPlace(y, x, n);
    }

    private void Bilinear(FV src, FV dst, int inH, int inW, int outH, int outW, int C)
    {
        _bilinear ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, float, float>(BilinearAlignCornersImpl);
        // torch: align_corners -> (in - 1) / (out - 1), in float
        float sh = outH > 1 ? (float)(inH - 1) / (outH - 1) : 0f, sw = outW > 1 ? (float)(inW - 1) / (outW - 1) : 0f;
        _bilinear((int)((long)outH * outW * C), src, dst, inH, inW, outW, C, sh, sw);
    }

    // ---- kernels ----

    private Action<Index1D, FV, HV, HV, FV, FV, int, int, int>? _patch;
    // x[(p + 1) * Dim + co] = bias[co] + sum over the 14 x 14 x 3 patch of img * (hi + lo); the weight in the gather layout [co][196][3]
    private static void PatchEmbedImpl(Index1D i, FV img, HV wHi, HV wLo, FV bias, FV x, int H, int W, int gw)
    {
        int co = i % Dim, p = i / Dim, py = p / gw, px = p - py * gw;
        long plane = (long)H * W;
        float acc = bias[co];
        for (int t = 0; t < Patch * Patch; t++)
        {
            int ky = t / Patch, kx = t - ky * Patch;
            long src = (long)(py * Patch + ky) * W + px * Patch + kx;
            long wi = ((long)co * (Patch * Patch) + t) * 3;
            for (int ci = 0; ci < 3; ci++)
            {
                float wv = (float)wHi[wi + ci] + (float)wLo[wi + ci];
                acc = float.MultiplyAddEstimate(img[ci * plane + src], wv, acc);
            }
        }
        x[(long)(p + 1) * Dim + co] = acc;
    }

    private Action<Index1D, FV, HV, HV, HV, HV, int, float, float>? _tokens;
    private static float Pos(HV hi, HV lo, long i) => (float)hi[i] + (float)lo[i];
    // torch's cubic convolution, A = -0.75
    private static float Cc1(float x) => ((1.25f * x - 2.25f) * x) * x + 1f;                 // ((A + 2) x - (A + 3)) x x + 1
    private static float Cc2(float x) => ((-0.75f * x + 3.75f) * x - 6f) * x + 3f;         // ((A x - 5A) x + 8A) x - 4A
    // row 0: cls + pos[0]; row r: x[r] (the patch embedding) + bicubic of the 37 x 37 position grid at the patch (torch upsample_bicubic2d, align_corners
    // False, the given scale: src = scale (dst + 0.5) - 0.5, indices clamped, along x then y)
    private static void TokensImpl(Index1D i, FV x, HV posHi, HV posLo, HV clsHi, HV clsLo, int gw, float sy, float sx)
    {
        int c = i % Dim, r = i / Dim;
        if (r == 0) { x[i] = Pos(clsHi, clsLo, c) + Pos(posHi, posLo, c); return; }
        int p = r - 1, oy = p / gw, ox = p - oy * gw;
        float ry = sy * (oy + 0.5f) - 0.5f, rx = sx * (ox + 0.5f) - 0.5f;
        int iy = (int)MathF.Floor(ry), ix = (int)MathF.Floor(rx);
        float ty = ry - iy, tx = rx - ix;
        float wx0 = Cc2(tx + 1f), wx1 = Cc1(tx), wx2 = Cc1(1f - tx), wx3 = Cc2(2f - tx);
        float wy0 = Cc2(ty + 1f), wy1 = Cc1(ty), wy2 = Cc1(1f - ty), wy3 = Cc2(2f - ty);
        float v0 = 0f, v1 = 0f, v2 = 0f, v3 = 0f;
        for (int a = 0; a < 4; a++)
        {
            int yy = Math.Clamp(iy - 1 + a, 0, PosGrid - 1);
            long row = 1 + (long)yy * PosGrid;
            int x0 = Math.Clamp(ix - 1, 0, PosGrid - 1), x1 = Math.Clamp(ix, 0, PosGrid - 1), x2 = Math.Clamp(ix + 1, 0, PosGrid - 1), x3 = Math.Clamp(ix + 2, 0, PosGrid - 1);
            float v = Pos(posHi, posLo, (row + x0) * Dim + c) * wx0 + Pos(posHi, posLo, (row + x1) * Dim + c) * wx1
                    + Pos(posHi, posLo, (row + x2) * Dim + c) * wx2 + Pos(posHi, posLo, (row + x3) * Dim + c) * wx3;
            if (a == 0) v0 = v; else if (a == 1) v1 = v; else if (a == 2) v2 = v; else v3 = v;
        }
        x[i] += v0 * wy0 + v1 * wy1 + v2 * wy2 + v3 * wy3;
    }

    private Action<Index1D, FV, FV, FV, int>? _lsAdd;
    private static void LayerScaleAddImpl(Index1D i, FV x, FV h, FV lam, int C) => x[i] += lam[i % C] * h[i];

    private Action<Index1D, FV, FV, FV, int, int, int>? _shuffle;
    // a non-overlapping ConvTranspose2d (kernel = stride = k): dst [(gh k) * (gw k), cout] from the per-pixel linear src [gh * gw, cout * k * k] + bias
    private static void ShuffleImpl(Index1D i, FV src, FV bias, FV dst, int gw, int k, int cout)
    {
        int co = i % cout, pix = i / cout, ow = gw * k, oy = pix / ow, ox = pix - oy * ow;
        int y = oy / k, ky = oy - y * k, xx = ox / k, kx = ox - xx * k;
        dst[i] = src[((long)y * gw + xx) * cout * k * k + (long)co * k * k + ky * k + kx] + bias[co];
    }

    private Action<Index1D, FV, FV, int, int, int, int, float, float>? _bilinear;
    // torch upsample_bilinear2d, align_corners True: src = scale * dst, h1p = h1 < in - 1, lambdas from the fraction; channel-last
    private static void BilinearAlignCornersImpl(Index1D i, FV src, FV dst, int inH, int inW, int outW, int C, float sh, float sw)
    {
        int c = i % C, pix = i / C, oy = pix / outW, ox = pix - oy * outW;
        float h1r = sh * oy, w1r = sw * ox;
        int h1 = (int)h1r, w1 = (int)w1r;
        int h1p = h1 < inH - 1 ? 1 : 0, w1p = w1 < inW - 1 ? 1 : 0;
        float h1l = h1r - h1, h0l = 1f - h1l, w1l = w1r - w1, w0l = 1f - w1l;
        long r0 = (long)h1 * inW, r1 = (long)(h1 + h1p) * inW;
        dst[i] = h0l * (w0l * src[(r0 + w1) * C + c] + w1l * src[(r0 + w1 + w1p) * C + c])
               + h1l * (w0l * src[(r1 + w1) * C + c] + w1l * src[(r1 + w1 + w1p) * C + c]);
    }

    private Action<Index1D, FV>? _exp;
    private static void ExpImpl(Index1D i, FV x) => x[i] = MathF.Exp(x[i]);

    public void Dispose()
    {
        foreach (var b in _slots.Values) b.Dispose();
        foreach (var b in _islots.Values) b.Dispose();
        foreach (var e in _lanczos.Values) { e.B.Dispose(); e.K.Dispose(); }
        foreach (var t in _tables.Values) t.Dispose();
        foreach (var r in _retired) r.Dispose();
        _zeroBias?.Dispose();
        _w.Dispose();
    }
}
