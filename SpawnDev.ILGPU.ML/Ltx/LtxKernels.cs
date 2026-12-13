using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Ltx;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

/// <summary>
/// The kernels of the LTX-Video DiT that <see cref="Trellis2.DiTKernels"/> and <see cref="Wan.WanKernels"/> do not have: the RMS norm with NO affine weight fused with the
/// adaLN modulation <c>x * rsqrt(mean(x^2) + eps) * (1 + scale) + shift</c> (LTX modulates an RMS norm, Wan a LayerNorm), plus the host-side RoPE phase table.
/// The rotation itself reuses <see cref="Wan.WanKernels.RopeApply"/>: LTX rotates adjacent pairs of the WHOLE 2048-wide q / k vector with a per-token phase per pair (not per
/// head), which is the Wan kernel with one head of width 2048.
/// </summary>
/// <summary>How decoded [-1, 1] video becomes RGBA bytes.</summary>
public enum RgbaRounding
{
    /// <summary>round((v + 1) * 127.5) clamped to 0..255 (<see cref="Wan.WanVideo.GetFrameRgba"/>; the default).</summary>
    Round,
    /// <summary>
    /// (int)(255 * clamp((v + 1) / 2, 0, 1)) in float32: ComfyUI's VAE decode to IMAGE (clamp((x + 1) / 2, 0, 1)) followed by its savers' np.clip(255. * image, 0, 255).astype(np.uint8),
    /// byte for byte. Matches truncating the float device frames (<see cref="LtxRequest.DeviceFrames"/>) by 255.
    /// </summary>
    Truncate01,
}

public sealed class LtxKernels
{
    private readonly Accelerator _acc;
    public LtxKernels(Accelerator accelerator) => _acc = accelerator;

    private const int NormGroup = 256;

    // o[n, c] = x[n, c] * rsqrt(mean_c(x[n]^2) + eps) * (1 + mod[scaleOff + c]) + mod[shiftOff + c]       (RMSNorm without weight, then the adaLN modulation)
    private Action<KernelConfig, FV, FV, FV, int, int, int, float, int>? _modGroup;
    private static void RmsNormModulateGroupImpl(FV x, FV o, FV mod, int shiftOff, int scaleOff, int C, float eps, int silu)
    {
        int row = Grid.IdxX, t = Group.IdxX;
        long b = (long)row * C;
        var sh = SharedMemory.Allocate<float>(NormGroup);
        float s = 0f;
        for (int c = t; c < C; c += NormGroup) { float v = x[b + c]; s = float.MultiplyAddEstimate(v, v, s); }
        sh[t] = s;
        Group.Barrier();
        for (int st = NormGroup / 2; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; Group.Barrier(); }
        float inv = 1f / MathF.Sqrt(sh[0] / C + eps);
        for (int c = t; c < C; c += NormGroup)
        {
            float v = x[b + c] * inv * (1f + mod[scaleOff + c]) + mod[shiftOff + c];
            o[b + c] = silu != 0 ? v / (1f + MathF.Exp(-v)) : v;
        }
    }
    private Action<Index1D, FV, FV, FV, int, int, int, float, int>? _mod;
    private static void RmsNormModulateImpl(Index1D row, FV x, FV o, FV mod, int shiftOff, int scaleOff, int C, float eps, int silu)
    {
        long b = (long)(int)row * C;
        float s = 0f;
        for (int c = 0; c < C; c++) { float v = x[b + c]; s = float.MultiplyAddEstimate(v, v, s); }
        float inv = 1f / MathF.Sqrt(s / C + eps);
        for (int c = 0; c < C; c++)
        {
            float v = x[b + c] * inv * (1f + mod[scaleOff + c]) + mod[shiftOff + c];
            o[b + c] = silu != 0 ? v / (1f + MathF.Exp(-v)) : v;
        }
    }
    /// <summary>
    /// RMS-normalise each of <paramref name="rows"/> rows of width <paramref name="C"/> (no weight), then <c>* (1 + mod[scaleOff..]) + mod[shiftOff..]</c>, then optionally SiLU (the LTX VAE's
    /// resnet: pixel norm, timestep modulation, swish). <paramref name="x"/> and <paramref name="o"/> are different buffers.
    /// </summary>
    public void RmsNormModulate(FV x, FV o, FV mod, int shiftOff, int scaleOff, int rows, int C, float eps, bool silu = false)
    {
        if (_acc.MaxGroupSize.X >= NormGroup)
        {
            _modGroup ??= _acc.LoadStreamKernel<FV, FV, FV, int, int, int, float, int>(RmsNormModulateGroupImpl);
            _modGroup(new KernelConfig(rows, NormGroup), x, o, mod, shiftOff, scaleOff, C, eps, silu ? 1 : 0);
            return;
        }
        _mod ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, float, int>(RmsNormModulateImpl);
        _mod(rows, x, o, mod, shiftOff, scaleOff, C, eps, silu ? 1 : 0);
    }

    // ---------------------------------------------------------------------------------------------------
    // VAE decoder kernels. Activations are channel-last fp32 [voxels, C], voxel = (t * H + h) * W + w.
    // ---------------------------------------------------------------------------------------------------

    // o[i] = a[i] + b[i]   (the per-resnet scale_shift_table plus the timestep embedding)
    private Action<Index1D, FV, FV, FV>? _add;
    private static void AddImpl(Index1D i, FV a, FV b, FV o) => o[i] = a[i] + b[i];
    public void Add(FV a, FV b, FV o, int count)
    {
        _add ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV>(AddImpl);
        _add(count, a, b, o);
    }

    // channel-first latent [C, vox] -> channel-last [vox, C], denormalised, then mixed with noise like the pipeline's decode_noise_scale:
    // AdaIN statistics for the latent upsamplers on the device: per channel c the mean and the UNBIASED standard deviation of
    // v = x[c * strideC + i * strideV] (* affStd[c] + affMean[c] when affine), i < count. One group per channel, two passes (the mean, then the squared deviations: no
    // cancellation), float accumulation. affMean / affStd are always real buffers (WebGPU binds every view read-write: no shared dummy for both).
    private Action<KernelConfig, FV, FV, FV, FV, int, int, int, int>? _channelStats;
    private static void ChannelStatsImpl(FV x, FV stats, FV affMean, FV affStd, int count, int strideC, int strideV, int affine)
    {
        int c = Grid.IdxX, t = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(NormGroup);
        float am = affine != 0 ? affMean[c] : 0f, asd = affine != 0 ? affStd[c] : 1f;
        long b = (long)c * strideC;
        float s = 0f;
        for (int i = t; i < count; i += NormGroup) s += x[b + (long)i * strideV] * asd + am;
        sh[t] = s;
        Group.Barrier();
        for (int st = NormGroup / 2; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; Group.Barrier(); }
        float mean = sh[0] / count;
        Group.Barrier();                                                                    // every thread has read sh[0] before it is reused
        float q = 0f;
        for (int i = t; i < count; i += NormGroup) { float d = x[b + (long)i * strideV] * asd + am - mean; q = float.MultiplyAddEstimate(d, d, q); }
        sh[t] = q;
        Group.Barrier();
        for (int st = NormGroup / 2; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; Group.Barrier(); }
        if (t == 0) { stats[2 * c] = mean; float var = count > 1 ? sh[0] / (count - 1) : 0f; stats[2 * c + 1] = MathF.Sqrt(var > 0f ? var : 0f); }
    }
    /// <summary>
    /// Per channel (<paramref name="C"/> of them) the mean and the unbiased standard deviation into <paramref name="stats"/> [C, 2] of v = x[c * strideC + i * strideV], i &lt;
    /// <paramref name="count"/>, optionally through v * affStd[c] + affMean[c] (<paramref name="affine"/>). The latent upsamplers' AdaIN (torch.std_mean).
    /// </summary>
    public void ChannelStats(FV x, FV stats, FV affMean, FV affStd, int C, int count, int strideC, int strideV, bool affine)
    {
        if (!Kernels.GroupReduce.Supported(_acc, NormGroup))
        {
            _channelStatsFlat ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int, int, int, int>(ChannelStatsFlatImpl);
            _channelStatsFlat(2 * C, x, stats, affMean, affStd, count, strideC, strideV, affine ? 1 : 0);
            return;
        }
        _channelStats ??= _acc.LoadStreamKernel<FV, FV, FV, FV, int, int, int, int>(ChannelStatsImpl);
        _channelStats(new KernelConfig(C, NormGroup), x, stats, affMean, affStd, count, strideC, strideV, affine ? 1 : 0);
    }
    // ChannelStats without group reductions (WebGL: Kernels.GroupReduce): one thread per stats value, at its own index - stats[2c] the mean, stats[2c + 1] the std
    // (that thread computes the mean too: the same two passes, no cancellation)
    private Action<Index1D, FV, FV, FV, FV, int, int, int, int>? _channelStatsFlat;
    private static void ChannelStatsFlatImpl(Index1D i, FV x, FV stats, FV affMean, FV affStd, int count, int strideC, int strideV, int affine)
    {
        int c = i / 2;
        float am = affine != 0 ? affMean[c] : 0f, asd = affine != 0 ? affStd[c] : 1f;
        long b = (long)c * strideC;
        float s = 0f;
        for (int k = 0; k < count; k++) s += x[b + (long)k * strideV] * asd + am;
        float mean = s / count;
        if ((i & 1) == 0) { stats[i] = mean; return; }
        float q = 0f;
        for (int k = 0; k < count; k++) { float d = x[b + (long)k * strideV] * asd + am - mean; q = float.MultiplyAddEstimate(d, d, q); }
        float var = count > 1 ? q / (count - 1) : 0f;
        stats[i] = MathF.Sqrt(var > 0f ? var : 0f);
    }
    // o[c, v] = (lerp(a, adain(a), factor) - mean[c]) / std[c],  a = up[v, c] (channel-last),  adain(a) = (a - uMean) / uSd * rSd + rMean
    private Action<Index1D, FV, FV, FV, FV, FV, FV, int, int, float>? _adainApply;
    private static void AdainApplyImpl(Index1D i, FV up, FV rs, FV us, FV mean, FV std, FV o, int C, int vox2, float factor)
    {
        int v = i % vox2, c = i / vox2;
        float a = up[(long)v * C + c];
        float blended = factor == 0f ? a : a + factor * ((a - us[2 * c]) / us[2 * c + 1] * rs[2 * c + 1] + rs[2 * c] - a);
        o[i] = (blended - mean[c]) / std[c];
    }
    /// <summary>
    /// The latent upsamplers' last step on the device: the network's output <paramref name="up"/> [vox2, C] channel-last (denormalised) blended toward the input's statistics
    /// (<paramref name="rs"/>, <paramref name="us"/>: <see cref="ChannelStats"/> of the denormalised input and of <paramref name="up"/>) by <paramref name="factor"/>, then back to model
    /// space, channel-first [C, vox2].
    /// </summary>
    public void AdainApply(FV up, FV rs, FV us, FV mean, FV std, FV o, int C, int vox2, float factor)
    {
        _adainApply ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, FV, FV, int, int, float>(AdainApplyImpl);
        _adainApply(C * vox2, up, rs, us, mean, std, o, C, vox2, factor);
    }

    // the conditioned denoise's result: tokens [extra + N, 128] token-major -> the latent [128, N] channel-major (the extra condition tokens dropped)
    private Action<Index1D, FV, FV, int, int>? _tokensToChannels;
    private static void TokensToChannelsImpl(Index1D i, FV tokens, FV o, int N, int extra) { int n = i % N, c = i / N; o[i] = tokens[((long)extra + n) * 128 + c]; }
    /// <summary>Packed tokens [<paramref name="extra"/> + N, 128] -> a latent [128, N] channel-major, dropping the first <paramref name="extra"/> tokens.</summary>
    public void TokensToChannels(FV tokens, FV o, int N, int extra)
    {
        _tokensToChannels ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(TokensToChannelsImpl);
        _tokensToChannels(128 * N, tokens, o, N, extra);
    }

    // o[v, c] = (1 - s) * (z[c, v] * std[c] / scaling + mean[c]) + s * noise[c, v]
    private Action<Index1D, FV, FV, FV, FV, FV, int, int, float, float>? _latentToVoxels;
    private static void LatentToVoxelsImpl(Index1D i, FV z, FV o, FV mean, FV std, FV noise, int vox, int C, float scale, float noiseScale)
    {
        int c = i % C, v = i / C;
        long src = (long)c * vox + v;
        o[i] = (1f - noiseScale) * (z[src] * std[c] / scale + mean[c]) + noiseScale * noise[src];
    }
    private Action<Index1D, FV, FV, FV, FV, int, int, float>? _latentToVoxelsPlain;
    private static void LatentToVoxelsPlainImpl(Index1D i, FV z, FV o, FV mean, FV std, int vox, int C, float scale)
    {
        int c = i % C, v = i / C;
        o[i] = z[(long)c * vox + v] * std[c] / scale + mean[c];
    }
    /// <param name="noise">
    /// standard normal noise shaped like <paramref name="z"/> when <paramref name="noiseScale"/> is not 0; null otherwise (a separate kernel without it: WebGPU binds every view
    /// read-write, so the latent cannot stand in for the noise - it failed with "storage buffer aliasing" in the browser).
    /// </param>
    public void LatentToVoxels(FV z, FV o, FV mean, FV std, FV? noise, int vox, int C, float scalingFactor, float noiseScale)
    {
        if (noiseScale == 0f || noise == null)
        {
            if (noiseScale != 0f) throw new ArgumentException("a decode noise scale needs the noise", nameof(noise));
            _latentToVoxelsPlain ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int, int, float>(LatentToVoxelsPlainImpl);
            _latentToVoxelsPlain(vox * C, z, o, mean, std, vox, C, scalingFactor);
            return;
        }
        _latentToVoxels ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, FV, int, int, float, float>(LatentToVoxelsImpl);
        _latentToVoxels(vox * C, z, o, mean, std, noise.Value, vox, C, scalingFactor, noiseScale);
    }

    // x[i] += dt * v[i]   (the flow-matching Euler step, on the device)
    private Action<Index1D, FV, FV, float>? _axpy;
    private static void AxpyImpl(Index1D i, FV x, FV v, float dt) => x[i] = float.MultiplyAddEstimate(dt, v[i], x[i]);
    public void Axpy(FV x, FV v, float dt, int count)
    {
        _axpy ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, float>(AxpyImpl);
        _axpy(count, x, v, dt);
    }

    // o[i] = a[i] + c * b[i]   (the image-conditioning noise: a hard-conditioned token is its clean latent plus noise scaled by (t / 1000)^2)
    private Action<Index1D, FV, FV, FV, float>? _addScaled;
    // ComfyUI's IMAGE [F, h, w, 3] in 0..1 -> pixels [3, keep, outH, outW] in [-1, 1]: scaled to cover the output (the larger ratio), centre-cropped, bilinear: Wan22Pipeline.PrepareImage's
    // arithmetic (there on bytes in double, (v / 127.5 - 1); here on 0..1 floats, 2 v - 1)
    private Action<Index1D, FV, FV, int, int, int, int, int, float, float, float>? _imageCover;
    private static void ImageCoverImpl(Index1D i, FV img, FV o, int w, int h, int outW, int outH, int keep, float scale, float ox, float oy)
    {
        int x = i % outW, r = i / outW, y = r % outH, f = r / outH;
        float fx = (x + ox + 0.5f) / scale - 0.5f, fy = (y + oy + 0.5f) / scale - 0.5f;
        fx = fx < 0f ? 0f : (fx > w - 1 ? w - 1 : fx); fy = fy < 0f ? 0f : (fy > h - 1 ? h - 1 : fy);
        int x0 = (int)fx, y0 = (int)fy, x1 = x0 + 1 < w ? x0 + 1 : w - 1, y1 = y0 + 1 < h ? y0 + 1 : h - 1;
        float ax = fx - x0, ay = fy - y0;
        long fb = (long)f * h * w;
        for (int c = 0; c < 3; c++)
        {
            float v = img[(fb + (long)y0 * w + x0) * 3 + c] * (1 - ax) * (1 - ay) + img[(fb + (long)y0 * w + x1) * 3 + c] * ax * (1 - ay)
                    + img[(fb + (long)y1 * w + x0) * 3 + c] * (1 - ax) * ay + img[(fb + (long)y1 * w + x1) * 3 + c] * ax * ay;
            o[(((long)c * keep + f) * outH + y) * outW + x] = 2f * v - 1f;
        }
    }
    /// <summary>
    /// The first <paramref name="keep"/> pictures of ComfyUI's IMAGE <paramref name="img"/> [F, <paramref name="h"/>, <paramref name="w"/>, 3] in 0..1, scaled to cover <paramref name="outW"/> x
    /// <paramref name="outH"/>, centre-cropped and bilinear, into <paramref name="o"/> [3, keep, outH, outW] in [-1, 1] (Wan22Pipeline.PrepareImage on the device).
    /// </summary>
    public void ImageCover(FV img, FV o, int w, int h, int outW, int outH, int keep)
    {
        double scale = Math.Max((double)outW / w, (double)outH / h);
        double ox = (w * scale - outW) / 2, oy = (h * scale - outH) / 2;
        _imageCover ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, float, float, float>(ImageCoverImpl);
        _imageCover(keep * outH * outW, img, o, w, h, outW, outH, keep, (float)scale, (float)ox, (float)oy);
    }

    // The conditioned sampler's token sequence, assembled on the device (tokens [Nt, 128] token-major; latents [128, n] channel-first)
    private Action<Index1D, FV, FV, int, int>? _channelsToTokens;
    private static void ChannelsToTokensImpl(Index1D i, FV ch, FV tokens, int N, int at) { int n = i / 128, c = i % 128; tokens[((long)at + n) * 128 + c] = ch[(long)c * N + n]; }
    /// <summary>[128, N] channel-first -> tokens [at, at + N) of a [Nt, 128] sequence (the host Pack).</summary>
    public void ChannelsToTokens(FV ch, FV tokens, int N, int at)
    {
        _channelsToTokens ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(ChannelsToTokensImpl);
        _channelsToTokens(N * 128, ch, tokens, N, at);
    }
    private Action<Index1D, FV, FV, float, int, int, int>? _lerpTokens;
    private static void LerpTokensImpl(Index1D i, FV tokens, FV cl, float s, int tokenOff, int clN, int clOff)
    {
        int t = i / 128, c = i % 128;
        long d = ((long)tokenOff + t) * 128 + c;
        float m = tokens[d];
        tokens[d] = m + s * (cl[(long)c * clN + clOff + t] - m);
    }
    /// <summary>torch.lerp(tokens, condition, s) over <paramref name="count"/> tokens from <paramref name="tokenOff"/>, the condition latent [128, clN] read from token <paramref name="clOff"/>.</summary>
    public void LerpTokens(FV tokens, FV cl, float s, int tokenOff, int clN, int clOff, int count)
    {
        _lerpTokens ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, float, int, int, int>(LerpTokensImpl);
        _lerpTokens(count * 128, tokens, cl, s, tokenOff, clN, clOff);
    }
    private Action<Index1D, FV, FV, FV, float, int, int, int>? _extraTokens;
    private static void ExtraTokensImpl(Index1D i, FV tokens, FV n2, FV cl, float s, int at, int n2N, int clN)
    {
        int t = i / 128, c = i % 128;
        float nv = n2[(long)c * n2N + t];
        tokens[((long)at + t) * 128 + c] = nv + s * (cl[(long)c * clN + t] - nv);
    }
    /// <summary>A condition's extra tokens: lerp(noise, condition, s) for its first <paramref name="count"/> tokens (noise [128, n2N], condition [128, clN]) into tokens [at, at + count).</summary>
    public void ExtraTokens(FV tokens, FV n2, FV cl, float s, int at, int n2N, int clN, int count)
    {
        _extraTokens ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, float, int, int, int>(ExtraTokensImpl);
        _extraTokens(count * 128, tokens, n2, cl, s, at, n2N, clN);
    }

    // x = a * x + b * l (prepare_latents: sigma * noise + (1 - sigma) * latents, with the latents on the device)
    private Action<Index1D, FV, FV, float, float>? _blend;
    private static void BlendImpl(Index1D i, FV x, FV l, float a, float b) => x[i] = a * x[i] + b * l[i];
    /// <summary>x = <paramref name="a"/> x + <paramref name="b"/> l over <paramref name="count"/> elements, in place in <paramref name="x"/>.</summary>
    public void Blend(FV x, FV l, float a, float b, int count)
    {
        _blend ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, float, float>(BlendImpl);
        _blend(count, x, l, a, b);
    }

    private static void AddScaledImpl(Index1D i, FV a, FV b, FV o, float c) => o[i] = a[i] + c * b[i];
    public void AddScaled(FV a, FV b, float c, FV o, int count)
    {
        _addScaled ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, float>(AddScaledImpl);
        _addScaled(count, a, b, o, c);
    }

    // The 3x3x3 table of the LTX decoder's (non-causal) convolutions: zero padding in space, REPLICATE padding in time (the first / last frame is repeated), row stride 27.
    private Action<Index1D, IV, int, int, int>? _replicateTable;
    private static void ReplicateTableImpl(Index1D m, IV nbr, int T, int H, int W)
    {
        int hw = H * W, t = m / hw, p = m % hw, h = p / W, w = p % W;
        for (int kk = 0; kk < 27; kk++)
        {
            int tt = t + kk / 9 - 1, hh = h + (kk / 3) % 3 - 1, ww = w + kk % 3 - 1;
            tt = tt < 0 ? 0 : (tt >= T ? T - 1 : tt);
            nbr[m * 27 + kk] = hh >= 0 && hh < H && ww >= 0 && ww < W ? (tt * H + hh) * W + ww : -1;
        }
    }
    public void ReplicateTable(IV nbr, int T, int H, int W)
    {
        _replicateTable ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int, int, int>(ReplicateTableImpl);
        _replicateTable(T * H * W, nbr, T, H, W);
    }

    // LTXVideoUpsampler3d with the residual shortcut. conv [T*H*W, 8 * C] (channel = ((c * 2 + s0) * 2 + s1) * 2 + s2) and x [T*H*W, Cin] become the doubled grid
    // [(2T - 1) * 2H * 2W, C] (the first doubled frame is dropped): o = conv shuffled + x shuffled the same way (Cin / 8 channels) and tiled Cout / (Cin / 8) times along the channel axis.
    private Action<Index1D, FV, FV, FV, int, int, int, int, int>? _upShuffle;
    private static void UpShuffleImpl(Index1D i, FV conv, FV x, FV o, int H, int W, int C, int Cin, int T)
    {
        int c = i % C, rest = i / C, Wo = 2 * W, Ho = 2 * H;
        int w2 = rest % Wo; rest /= Wo;
        int h2 = rest % Ho; int f = rest / Ho + 1;                    // the doubled frame index in the full 2T grid (frame 0 is dropped)
        int t = f / 2, s0 = f % 2, h = h2 / 2, s1 = h2 % 2, w = w2 / 2, s2 = w2 % 2;
        int s = s0 * 4 + s1 * 2 + s2;
        long vox = ((long)t * H + h) * W + w;
        o[i] = conv[vox * (8 * C) + c * 8 + s] + x[vox * Cin + (c % (Cin / 8)) * 8 + s];
    }
    public void UpShuffle(FV conv, FV x, FV o, int T, int H, int W, int C, int Cin)
    {
        _upShuffle ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int>(UpShuffleImpl);
        _upShuffle((2 * T - 1) * 4 * H * W * C, conv, x, o, H, W, C, Cin, T);
    }

    // head output [F * H * W, 3 * 16] (channel c * 16 + pA * 4 + pB) -> video [3, F, 4H, 4W] channel-first: pixel (y = 4h + pB, x = 4w + pA)
    private Action<Index1D, FV, FV, int, int, int>? _unpatchifyVideo;
    private static void UnpatchifyVideoImpl(Index1D i, FV head, FV video, int F, int H, int W)
    {
        int Wo = 4 * W, Ho = 4 * H;
        int x = i % Wo, y = (i / Wo) % Ho, f = (i / (Wo * Ho)) % F, c = i / (Wo * Ho * F);
        int pA = x % 4, w = x / 4, pB = y % 4, h = y / 4;
        video[i] = head[((long)(f * H + h) * W + w) * 48 + c * 16 + pA * 4 + pB];
    }
    public void UnpatchifyVideo(FV head, FV video, int F, int H, int W)
    {
        _unpatchifyVideo ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(UnpatchifyVideoImpl);
        _unpatchifyVideo(3 * F * 16 * H * W, head, video, F, H, W);
    }

    // ---------------------------------------------------------------------------------------------------
    // VAE encoder kernels (same channel-last layout)
    // ---------------------------------------------------------------------------------------------------

    // video [3, F, 4H, 4W] channel-first -> [F * H * W, 48]: channel c * 16 + pA * 4 + pB holds pixel (y = 4h + pB, x = 4w + pA) (the inverse of UnpatchifyVideo: the encoder's patch order)
    private Action<Index1D, FV, FV, int, int, int>? _patchifyVideo;
    private static void PatchifyVideoImpl(Index1D i, FV video, FV o, int F, int H, int W)
    {
        int ch = i % 48, v = i / 48;
        int w = v % W, h = (v / W) % H, f = v / (W * H);
        int c = ch / 16, pA = (ch / 4) % 4, pB = ch % 4;
        o[i] = video[(((long)c * F + f) * 4 * H + 4 * h + pB) * 4 * W + 4 * w + pA];
    }
    public void PatchifyVideo(FV video, FV o, int F, int H, int W)
    {
        _patchifyVideo ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(PatchifyVideoImpl);
        _patchifyVideo(F * H * W * 48, video, o, F, H, W);
    }

    // The 3x3x3 table of the encoder's CAUSAL convolutions over a grid of T frames: zero padding in space, in time two copies of the first frame before it (taps t - 2, t - 1, t).
    // With shift > 0 the convolution runs over the source with its first frame repeated shift more times in front (the temporal downsampler's prepend): output frame f, tap kt reads
    // prepended frame max(f + kt - 2, 0), which is source frame max(f + kt - 2 - shift, 0). Source grid T x H x W; the table covers (T + shift) x H x W outputs.
    private Action<Index1D, IV, int, int, int>? _causalTable;
    private static void CausalTableImpl(Index1D m, IV nbr, int H, int W, int shift)
    {
        int hw = H * W, t = m / hw, p = m % hw, h = p / W, w = p % W;
        for (int kk = 0; kk < 27; kk++)
        {
            int tt = t + kk / 9 - 2 - shift, hh = h + (kk / 3) % 3 - 1, ww = w + kk % 3 - 1;
            tt = tt < 0 ? 0 : tt;
            nbr[m * 27 + kk] = hh >= 0 && hh < H && ww >= 0 && ww < W ? (tt * H + hh) * W + ww : -1;
        }
    }
    public void CausalTable(IV nbr, int T, int H, int W, int shift)
    {
        _causalTable ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int, int, int>(CausalTableImpl);
        _causalTable((T + shift) * H * W, nbr, H, W, shift);
    }

    // LTXVideoDownsampler3d (stride s0 x s1 x s2, s0 - 1 copies of the first frame prepended): conv [(T + s0 - 1) * H * W, C / S] over the prepended grid and the source x [T * H * W, Cin]
    // become [(T + s0 - 1) / s0 * (H / s1) * (W / s2), C]. Space to depth puts sub-position (a, b, d) of channel c at ((c * s0 + a) * s1 + b) * s2 + d; the residual is x moved to depth the same
    // way (Cin * S channels) and averaged over groups of g = Cin * S / C consecutive channels.
    private Action<Index1D, FV, FV, FV, int, int, int, int, int, int, int, int>? _downShuffle;
    private static void DownShuffleImpl(Index1D i, FV conv, FV x, FV o, int H, int W, int C, int Cin, int s0, int s1, int s2, int g)
    {
        int S = s0 * s1 * s2, Ho = H / s1, Wo = W / s2;
        int j = i % C, v = i / C;
        int wo = v % Wo, ho = (v / Wo) % Ho, to = v / (Wo * Ho);
        int d = j % s2, b = (j / s2) % s1, a = (j / (s2 * s1)) % s0, c = j / S;
        long src = ((long)(to * s0 + a) * H + ho * s1 + b) * W + wo * s2 + d;
        float r = 0f;
        for (int k = j * g; k < j * g + g; k++)
        {
            int dk = k % s2, bk = (k / s2) % s1, ak = (k / (s2 * s1)) % s0, ck = k / S;
            int f = to * s0 + ak - (s0 - 1);
            f = f < 0 ? 0 : f;
            r += x[(((long)f * H + ho * s1 + bk) * W + wo * s2 + dk) * Cin + ck];
        }
        o[i] = conv[src * (C / S) + c] + r / g;
    }
    public void DownShuffle(FV conv, FV x, FV o, int T, int H, int W, int C, int Cin, int s0, int s1, int s2)
    {
        int S = s0 * s1 * s2, g = Cin * S / C;
        _downShuffle ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int, int, int, int>(DownShuffleImpl);
        _downShuffle((T + s0 - 1) / s0 * (H / s1) * (W / s2) * C, conv, x, o, H, W, C, Cin, s0, s1, s2, g);
    }

    // the encoder head [vox, 129] (128 means, one log-variance) -> the normalised latent [128, vox] channel-first: (mean - latents_mean) / latents_std
    private Action<Index1D, FV, FV, FV, FV, int>? _posteriorMean;
    private static void PosteriorMeanImpl(Index1D i, FV head, FV o, FV mean, FV std, int vox)
    {
        int c = i / vox, v = i % vox;
        o[i] = (head[(long)v * 129 + c] - mean[c]) / std[c];
    }
    // the same with a sample of the posterior: (mean + exp(logvar / 2) * noise - latents_mean) / latents_std, the log-variance clamped to [-30, 20] (DiagonalGaussianDistribution)
    private Action<Index1D, FV, FV, FV, FV, FV, int>? _posteriorSample;
    private static void PosteriorSampleImpl(Index1D i, FV head, FV o, FV mean, FV std, FV noise, int vox)
    {
        int c = i / vox, v = i % vox;
        float lv = head[(long)v * 129 + 128];
        lv = lv < -30f ? -30f : (lv > 20f ? 20f : lv);
        o[i] = (head[(long)v * 129 + c] + MathF.Exp(0.5f * lv) * noise[i] - mean[c]) / std[c];
    }
    /// <param name="noise">standard normal noise [128, vox] to sample the posterior; null for its mean (a separate kernel: WebGPU binds every view read-write, nothing may stand in for it).</param>
    public void Posterior(FV head, FV o, FV mean, FV std, FV? noise, int vox)
    {
        if (noise == null)
        {
            _posteriorMean ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int>(PosteriorMeanImpl);
            _posteriorMean(128 * vox, head, o, mean, std, vox);
            return;
        }
        _posteriorSample ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, FV, int>(PosteriorSampleImpl);
        _posteriorSample(128 * vox, head, o, mean, std, noise.Value, vox);
    }

    // video [3, F, H, W] channel-first in [-1, 1] -> one frame as packed RGBA (R in the low byte, alpha 255): round((v + 1) * 127.5) clamped to 0..255, as WanVideo.GetFrameRgba
    private Action<Index1D, FV, IV, int, int, int, int>? _frameRgba;
    private static void FrameRgbaImpl(Index1D p, FV video, IV o, int frames, int pixels, int frame, int truncate01)
    {
        long plane = (long)frames * pixels, at = (long)frame * pixels + p;
        int r = ToByte(video[at], truncate01), g = ToByte(video[plane + at], truncate01), b = ToByte(video[2 * plane + at], truncate01);
        o[p] = r | (g << 8) | (b << 16) | unchecked((int)0xFF000000);
    }
    private static int ToByte(float v, int truncate01)
    {
        if (truncate01 != 0)
        {
            // ComfyUI: the IMAGE value clamp((v + 1) / 2, 0, 1) (ImageTensorKernels.ToImage01Impl's expression, float32), then a saver's uint8(255 * x): truncation
            float q = (v + 1f) * 0.5f;
            q = q < 0f ? 0f : (q > 1f ? 1f : q);
            return (int)(255f * q);
        }
        int n = (int)MathF.Round((v + 1f) * 127.5f);
        return n < 0 ? 0 : (n > 255 ? 255 : n);
    }
    /// <summary>
    /// Frame <paramref name="frame"/> of the channel-first video as packed RGBA (one int per pixel, little-endian R, G, B, A): <see cref="RgbaRounding.Round"/> = round((v + 1) * 127.5)
    /// clamped (<see cref="Wan.WanVideo.GetFrameRgba"/>), <see cref="RgbaRounding.Truncate01"/> = (int)(255 * clamp((v + 1) / 2, 0, 1)) in float32 (ComfyUI's IMAGE then its savers).
    /// </summary>
    public void FrameRgba(FV video, IV o, int frames, int pixels, int frame, RgbaRounding rounding = RgbaRounding.Round)
    {
        _frameRgba ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, IV, int, int, int, int>(FrameRgbaImpl);
        _frameRgba(pixels, video, o, frames, pixels, frame, rounding == RgbaRounding.Truncate01 ? 1 : 0);
    }

    // video [3, F, H, W] channel-first in [-1, 1] -> frames [F, H, W, 3] channel-last in 0..1 at frame offset `first`: clamp((v + 1) / 2, 0, 1),
    // ComfyUI's VAEDecode (its IMAGE type). Written straight into the caller's whole-clip buffer, one decoded chunk at a time.
    private Action<Index1D, FV, FV, int, int, int>? _framesNhwc01;
    // the body is ImageTensorKernels.ToImage01Impl (shared with every VAE's IMAGE path)
    /// <summary>
    /// A chunk of channel-first video <paramref name="video"/> [3, <paramref name="frames"/>, H, W] in [-1, 1] into <paramref name="o"/>, frames [F, H, W, 3] in 0..1
    /// (clamp((v + 1) / 2, 0, 1): ComfyUI's IMAGE), at frame <paramref name="first"/>. Nothing leaves the device.
    /// </summary>
    public void FramesNhwc01(FV video, FV o, int frames, int pixels, int first)
    {
        _framesNhwc01 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(ImageTensorKernels.ToImage01Impl);
        _framesNhwc01(3 * frames * pixels, video, o, frames, pixels, first);
    }

    // FramesNhwc01 from frames [srcFirst, srcFirst + count) of a chunk [3, srcFrames, pixels] (a chunk can straddle two of the caller's frame buffers)
    private Action<Index1D, FV, FV, int, int, int, int>? _chunkFramesNhwc01;
    private static void ChunkFramesNhwc01Impl(Index1D i, FV video, FV o, int srcFrames, int srcFirst, int pixels, int dstFirst)
    {
        int c = i % 3, p = (i / 3) % pixels, f = i / (3 * pixels);
        float q = (video[((long)c * srcFrames + srcFirst + f) * pixels + p] + 1f) * 0.5f;
        o[((long)(dstFirst + f) * pixels + p) * 3 + c] = q < 0f ? 0f : (q > 1f ? 1f : q);
    }
    /// <summary><see cref="FramesNhwc01"/> of <paramref name="count"/> frames from frame <paramref name="srcFirst"/> of a chunk [3, <paramref name="srcFrames"/>, pixels], into <paramref name="o"/> at frame <paramref name="dstFirst"/>.</summary>
    public void ChunkFramesNhwc01(FV video, FV o, int srcFrames, int srcFirst, int count, int pixels, int dstFirst)
    {
        _chunkFramesNhwc01 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int>(ChunkFramesNhwc01Impl);
        _chunkFramesNhwc01(3 * count * pixels, video, o, srcFrames, srcFirst, pixels, dstFirst);
    }

    // a box [nT, nY, nX, C] out of a channel-last activation [T, sH, sW, C] at (t0, y0, x0): one tile's input (with its halo) for the tiled decode
    private Action<Index1D, FV, FV, int, int, int, int, int, int, int, int>? _boxChannelLast;
    private static void BoxChannelLastImpl(Index1D i, FV src, FV dst, int sH, int sW, int t0, int y0, int x0, int nY, int nX, int C)
    {
        int c = i % C, r = i / C, x = r % nX; r /= nX;
        int y = r % nY, t = r / nY;
        dst[i] = src[(((long)(t0 + t) * sH + y0 + y) * sW + x0 + x) * C + c];
    }
    /// <summary>Copy the box [<paramref name="nT"/>, <paramref name="nY"/>, <paramref name="nX"/>, C] at (<paramref name="t0"/>, <paramref name="y0"/>, <paramref name="x0"/>) of the channel-last <paramref name="src"/> [T, sH, sW, C] into <paramref name="dst"/>.</summary>
    public void BoxChannelLast(FV src, FV dst, int sH, int sW, int t0, int y0, int x0, int nT, int nY, int nX, int C)
    {
        _boxChannelLast ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, int, int, int>(BoxChannelLastImpl);
        _boxChannelLast(nT * nY * nX * C, src, dst, sH, sW, t0, y0, x0, nY, nX, C);
    }

    // the core [nT, nY, nX, C] of a box [*, bY, bX, C] (at (ct, cy, cx) inside it) into a channel-last store [*, dH, dW, C] at (t0, y0, x0): a prefix tile's exact
    // core into the checkpoint store of the two-level tiled decode (Plans/ltx-decode-two-level-tiling-2026-12-10.md). Packed pairs: (hi << 16) | lo (dims < 65536).
    private Action<Index1D, FV, FV, int, int, int, int, int, int, int, int, int, int>? _putBoxChannelLast;
    private static void PutBoxChannelLastImpl(Index1D i, FV box, FV dst, int dH, int dW, int t0, int yx0, int bY, int bX, int ct, int cyx, int nYX, int C)
    {
        int nY = nYX >> 16, nX = nYX & 0xFFFF, y0 = yx0 >> 16, x0 = yx0 & 0xFFFF, cy = cyx >> 16, cx = cyx & 0xFFFF;
        int c = i % C, r = i / C, x = r % nX; r /= nX;
        int y = r % nY, t = r / nY;
        dst[(((long)(t0 + t) * dH + y0 + y) * dW + x0 + x) * C + c] = box[(((long)(ct + t) * bY + cy + y) * bX + cx + x) * C + c];
    }
    /// <summary>
    /// Copy the core [<paramref name="nT"/>, <paramref name="nY"/>, <paramref name="nX"/>, C] at (<paramref name="ct"/>, <paramref name="cy"/>, <paramref name="cx"/>) of the channel-last box
    /// [*, <paramref name="bY"/>, <paramref name="bX"/>, C] into the channel-last <paramref name="dst"/> [*, <paramref name="dH"/>, <paramref name="dW"/>, C] at (<paramref name="t0"/>, <paramref name="y0"/>, <paramref name="x0"/>).
    /// </summary>
    public void PutBoxChannelLast(FV box, FV dst, int bY, int bX, int ct, int cy, int cx, int nT, int nY, int nX, int dH, int dW, int t0, int y0, int x0, int C)
    {
        if (bY >= 65536 || bX >= 65536 || dH >= 65536 || dW >= 65536) throw new ArgumentException("PutBoxChannelLast packs rows and columns in 16 bits");
        _putBoxChannelLast ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, int, int, int, int, int>(PutBoxChannelLastImpl);
        _putBoxChannelLast(nT * nY * nX * C, box, dst, dH, dW, t0, (y0 << 16) | x0, bY, bX, ct, (cy << 16) | cx, (nY << 16) | nX, C);
    }

    // a box [3, nF, nY, nX] of channel-first planes copied between two videos: src at element sBase of each plane (planes sPlane apart, frames sFrame apart, rows sW apart), dst likewise
    private Action<Index1D, FV, FV, int, int, int, int, int, int, int, int, int, int, int>? _boxPlanes;
    private static void BoxPlanesImpl(Index1D i, FV src, FV dst, int sPlane, int sBase, int sFrame, int sW, int dPlane, int dBase, int dFrame, int dW, int nF, int nY, int nX)
    {
        int x = i % nX, r = i / nX, y = r % nY; r /= nY;
        int f = r % nF, c = r / nF;
        dst[(long)c * dPlane + dBase + (long)f * dFrame + (long)y * dW + x] = src[(long)c * sPlane + sBase + (long)f * sFrame + (long)y * sW + x];
    }
    /// <summary>
    /// Copy a [3, <paramref name="nF"/>, <paramref name="nY"/>, <paramref name="nX"/>] box from the channel-first video <paramref name="src"/> [3, sF, sH, sW] at (<paramref name="sf"/>, <paramref name="sy"/>, <paramref name="sx"/>)
    /// into the channel-first video <paramref name="dst"/> [3, dF, dH, dW] at (<paramref name="df"/>, <paramref name="dy"/>, <paramref name="dx"/>): a decoded tile's exact core into the clip.
    /// </summary>
    public void BoxPlanes(FV src, int sF, int sH, int sW, int sf, int sy, int sx, FV dst, int dF, int dH, int dW, int df, int dy, int dx, int nF, int nY, int nX)
    {
        _boxPlanes ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, int, int, int, int, int, int>(BoxPlanesImpl);
        _boxPlanes(3 * nF * nY * nX, src, dst, sF * sH * sW, (sf * sH + sy) * sW + sx, sH * sW, sW, dF * dH * dW, (df * dH + dy) * dW + dx, dH * dW, dW, nF, nY, nX);
    }

    // ---- the final resize of the multi-scale recipe (12-13): the official LTXMultiScalePipeline runs F.interpolate(videos, size=(height, width), mode="bilinear",
    // align_corners=False) (no antialias) on diffusers' postprocessed frames clamp(x * 0.5 + 0.5, 0, 1), then inference.py saves uint8(255 * x). These kernels resample the
    // clamped 0..1 values of a decoded chunk [3, frames, sH, sW] in [-1, 1] straight into the frame forms (torch's CPU arithmetic order, float32).
    private static float Clamp01(float v) { float q = (v + 1f) * 0.5f; return q < 0f ? 0f : (q > 1f ? 1f : q); }
    // the bilinear value at output (y, x) of one channel-frame plane starting at `b` (scale = (float)in / out, torch's area_pixel_compute_source_index)
    private static float Resample01(FV v, long b, int sH, int sW, int y, int x, float scY, float scX)
    {
        float ry = scY * (y + 0.5f) - 0.5f; if (ry < 0f) ry = 0f;
        int y0 = (int)ry, yp = y0 < sH - 1 ? 1 : 0; float ly1 = ry - y0, ly0 = 1f - ly1;
        float rx = scX * (x + 0.5f) - 0.5f; if (rx < 0f) rx = 0f;
        int x0 = (int)rx, xp = x0 < sW - 1 ? 1 : 0; float lx1 = rx - x0, lx0 = 1f - lx1;
        long r0 = b + (long)y0 * sW + x0, r1 = r0 + (long)yp * sW;
        return ly0 * (lx0 * Clamp01(v[r0]) + lx1 * Clamp01(v[r0 + xp])) + ly1 * (lx0 * Clamp01(v[r1]) + lx1 * Clamp01(v[r1 + xp]));
    }
    private static int Byte01(float q, int truncate01)
    {
        if (truncate01 != 0) return (int)(255f * q);
        int n = (int)MathF.Round(q * 255f);
        return n < 0 ? 0 : (n > 255 ? 255 : n);
    }

    private Action<Index1D, FV, IV, int, int, int, int, int, float, float, int>? _frameRgbaResized;
    private static void FrameRgbaResizedImpl(Index1D p, FV video, IV o, int frames, int sH, int sW, int frame, int oW, float scY, float scX, int truncate01)
    {
        int y = p / oW, x = p - y * oW;
        long plane = (long)frames * sH * sW, b = (long)frame * sH * sW;
        int r = Byte01(Resample01(video, b, sH, sW, y, x, scY, scX), truncate01);
        int g = Byte01(Resample01(video, plane + b, sH, sW, y, x, scY, scX), truncate01);
        int bl = Byte01(Resample01(video, 2 * plane + b, sH, sW, y, x, scY, scX), truncate01);
        o[p] = r | (g << 8) | (bl << 16) | unchecked((int)0xFF000000);
    }
    /// <summary>
    /// <see cref="FrameRgba"/> resized to <paramref name="oW"/> x <paramref name="oH"/>: bilinear (align_corners false, no antialias) over clamp((v + 1) / 2, 0, 1), then <paramref name="rounding"/>
    /// on that value (<see cref="RgbaRounding.Truncate01"/> = (int)(255 x) as the official LTX script's uint8 save). The video is [3, <paramref name="frames"/>, sH, sW].
    /// </summary>
    public void FrameRgbaResized(FV video, IV o, int frames, int sH, int sW, int frame, int oH, int oW, RgbaRounding rounding = RgbaRounding.Round)
    {
        _frameRgbaResized ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, IV, int, int, int, int, int, float, float, int>(FrameRgbaResizedImpl);
        _frameRgbaResized(oH * oW, video, o, frames, sH, sW, frame, oW, (float)sH / oH, (float)sW / oW, rounding == RgbaRounding.Truncate01 ? 1 : 0);
    }

    private Action<Index1D, FV, FV, int, int, int, int, int, int, int, float, float>? _chunkFramesNhwc01Resized;
    private static void ChunkFramesNhwc01ResizedImpl(Index1D i, FV video, FV o, int srcFrames, int srcFirst, int sH, int sW, int oPixels, int oW, int dstFirst, float scY, float scX)
    {
        int c = i % 3, p = (i / 3) % oPixels, f = i / (3 * oPixels), y = p / oW, x = p - y * oW;
        long b = ((long)c * srcFrames + srcFirst + f) * sH * sW;
        o[((long)(dstFirst + f) * oPixels + p) * 3 + c] = Resample01(video, b, sH, sW, y, x, scY, scX);
    }
    /// <summary><see cref="ChunkFramesNhwc01"/> resized to <paramref name="oW"/> x <paramref name="oH"/> (bilinear over the clamped 0..1 values: the official recipe's final resize).</summary>
    public void ChunkFramesNhwc01Resized(FV video, FV o, int srcFrames, int srcFirst, int count, int sH, int sW, int oH, int oW, int dstFirst)
    {
        _chunkFramesNhwc01Resized ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, int, int, float, float>(ChunkFramesNhwc01ResizedImpl);
        _chunkFramesNhwc01Resized(3 * count * oH * oW, video, o, srcFrames, srcFirst, sH, sW, oH * oW, oW, dstFirst, (float)sH / oH, (float)sW / oW);
    }

    private Action<Index1D, FV, FV, int, int, int, int, int, int, float, float>? _framePlanesResized;
    private static void FramePlanesResizedImpl(Index1D i, FV video, FV o, int srcFrames, int frame, int sH, int sW, int oPixels, int oW, float scY, float scX)
    {
        int c = i / oPixels, p = i - c * oPixels, y = p / oW, x = p - y * oW;
        o[i] = 2f * Resample01(video, ((long)c * srcFrames + frame) * sH * sW, sH, sW, y, x, scY, scX) - 1f;
    }
    /// <summary>One frame of a chunk [3, <paramref name="srcFrames"/>, sH, sW] in [-1, 1], resized (the official bilinear over the clamped 0..1 values), as planes [3, oH, oW] back in [-1, 1].</summary>
    public void FramePlanesResized(FV video, FV o, int srcFrames, int frame, int sH, int sW, int oH, int oW)
    {
        _framePlanesResized ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int, int, float, float>(FramePlanesResizedImpl);
        _framePlanesResized(3 * oH * oW, video, o, srcFrames, frame, sH, sW, oH * oW, oW, (float)sH / oH, (float)sW / oW);
    }

    /// <summary>The host twin of <see cref="Resample01"/> for a plane [sH, sW] in [-1, 1] (tests).</summary>
    public static float Resample01Host(float[] v, long b, int sH, int sW, int y, int x, float scY, float scX)
    {
        float ry = scY * (y + 0.5f) - 0.5f; if (ry < 0f) ry = 0f;
        int y0 = (int)ry, yp = y0 < sH - 1 ? 1 : 0; float ly1 = ry - y0, ly0 = 1f - ly1;
        float rx = scX * (x + 0.5f) - 0.5f; if (rx < 0f) rx = 0f;
        int x0 = (int)rx, xp = x0 < sW - 1 ? 1 : 0; float lx1 = rx - x0, lx0 = 1f - lx1;
        long r0 = b + (long)y0 * sW + x0, r1 = r0 + (long)yp * sW;
        return ly0 * (lx0 * Clamp01(v[r0]) + lx1 * Clamp01(v[r0 + xp])) + ly1 * (lx0 * Clamp01(v[r1]) + lx1 * Clamp01(v[r1 + xp]));
    }

    /// <summary>The host twin of <see cref="FramesNhwc01"/>'s formula (tests compare the device frames with the host path through it).</summary>
    public static float ToImage01(float v) { float q = (v + 1f) * 0.5f; return q < 0f ? 0f : (q > 1f ? 1f : q); }

    // ---------------------------------------------------------------------------------------------------
    // latent upsampler kernels (same channel-last layout)
    // ---------------------------------------------------------------------------------------------------

    // The 3x3x3 table of an ordinary Conv3d (padding 1, zeros in time and space): row stride 27.
    private Action<Index1D, IV, int, int, int>? _zeroTable3;
    private static void ZeroTable3Impl(Index1D m, IV nbr, int T, int H, int W)
    {
        int hw = H * W, t = m / hw, p = m % hw, h = p / W, w = p % W;
        for (int kk = 0; kk < 27; kk++)
        {
            int tt = t + kk / 9 - 1, hh = h + (kk / 3) % 3 - 1, ww = w + kk % 3 - 1;
            nbr[m * 27 + kk] = tt >= 0 && tt < T && hh >= 0 && hh < H && ww >= 0 && ww < W ? (tt * H + hh) * W + ww : -1;
        }
    }
    public void ZeroTable3(IV nbr, int T, int H, int W)
    {
        _zeroTable3 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int, int, int>(ZeroTable3Impl);
        _zeroTable3(T * H * W, nbr, T, H, W);
    }

    // The 3x3 table of a per-frame Conv2d (padding 1, zeros): the first 9 entries of rows of stride 27 (SparseKernels.ConvTaps keeps the stride of 27 for any tap count).
    private Action<Index1D, IV, int, int>? _zeroTable2;
    private static void ZeroTable2Impl(Index1D m, IV nbr, int H, int W)
    {
        int hw = H * W, t = m / hw, p = m % hw, h = p / W, w = p % W;
        for (int kk = 0; kk < 9; kk++)
        {
            int hh = h + kk / 3 - 1, ww = w + kk % 3 - 1;
            nbr[m * 27 + kk] = hh >= 0 && hh < H && ww >= 0 && ww < W ? (t * H + hh) * W + ww : -1;
        }
    }
    public void ZeroTable2(IV nbr, int T, int H, int W)
    {
        _zeroTable2 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int, int>(ZeroTable2Impl);
        _zeroTable2(T * H * W, nbr, H, W);
    }

    // PixelShuffleND(2): conv [T * H * W, 4 C] (channel c * 4 + a * 2 + b) -> [T * 2H * 2W, C] with sub-position (a, b) at (2h + a, 2w + b)
    private Action<Index1D, FV, FV, int, int, int>? _pixelShuffle2;
    private static void PixelShuffle2Impl(Index1D i, FV conv, FV o, int H, int W, int C)
    {
        int c = i % C, v = i / C, Wo = 2 * W, Ho = 2 * H;
        int x = v % Wo, y = (v / Wo) % Ho, t = v / (Wo * Ho);
        long src = ((long)t * H + y / 2) * W + x / 2;
        o[i] = conv[src * 4 * C + c * 4 + (y % 2) * 2 + x % 2];
    }
    public void PixelShuffle2(FV conv, FV o, int T, int H, int W, int C)
    {
        _pixelShuffle2 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int>(PixelShuffle2Impl);
        _pixelShuffle2(T * 4 * H * W * C, conv, o, H, W, C);
    }

    // o[i] = silu(a[i] + b[i])   (the upsampler resblock's end: activation(norm2(conv2) + residual))
    private Action<Index1D, FV, FV, FV>? _addSilu;
    private static void AddSiluImpl(Index1D i, FV a, FV b, FV o) { float v = a[i] + b[i]; o[i] = v / (1f + MathF.Exp(-v)); }
    public void AddSilu(FV a, FV b, FV o, int count)
    {
        _addSilu ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV>(AddSiluImpl);
        _addSilu(count, a, b, o);
    }

    // ---------------------------------------------------------------------------------------------------
    // host helpers
    // ---------------------------------------------------------------------------------------------------

    /// <summary>
    /// The RoPE phase table of <c>LTXVideoRotaryPosEmbed</c> for a latent grid of <paramref name="frames"/> x <paramref name="h"/> x <paramref name="w"/> tokens (patch 1x1x1, tokens in
    /// (frame, row, column) order): [N, dim / 2, 2] (cos, sin), the layout <see cref="Wan.WanKernels.RopeApply"/> reads with one head of width <paramref name="dim"/>.
    /// The reference computes everything in float32, so this does too (a double table differs by up to ~1e-3 rad at the high frequencies, which the reference does not have).
    /// <c>dim / 6</c> frequencies per axis, entry (j, axis) at index 3 * j + axis, each repeated for the two members of a pair; the <c>dim % 6</c> leading entries are padding (cos 1, sin 0).
    /// Positions: axis value = index * scale / base, then <c>angle = freq_j * (value * 2 - 1)</c>. <paramref name="scaleT"/>, <paramref name="scaleH"/>, <paramref name="scaleW"/> is the
    /// pipeline's <c>rope_interpolation_scale</c> (temporal VAE ratio / frame rate, spatial ratio, spatial ratio); base sizes 20 frames, 2048, 2048; theta 10000.
    /// </summary>
    public static float[] RopePhases(int frames, int h, int w, int dim, float scaleT, float scaleH, float scaleW, float baseFrames = 20f, float baseH = 2048f, float baseW = 2048f, float theta = 10000f)
    {
        var gf = new float[frames]; var gh = new float[h]; var gw = new float[w];
        for (int i = 0; i < frames; i++) gf[i] = i * scaleT * 1f / baseFrames;
        for (int i = 0; i < h; i++) gh[i] = i * scaleH * 1f / baseH;
        for (int i = 0; i < w; i++) gw[i] = i * scaleW * 1f / baseW;
        int N = frames * h * w;
        var g = new float[N * 3];
        int n = 0;
        for (int f = 0; f < frames; f++)
            for (int i = 0; i < h; i++)
                for (int j = 0; j < w; j++, n++) { g[3 * n] = gf[f]; g[3 * n + 1] = gh[i]; g[3 * n + 2] = gw[j]; }
        return RopePhasesOfGrid(g, dim, theta);
    }

    /// <summary>
    /// The same table for tokens at explicit positions (the <c>video_coords</c> path of LTXVideoRotaryPosEmbed, used by LTXConditionPipeline): <paramref name="coords"/> is [N, 3] (time in seconds,
    /// i.e. the pixel frame index / frame rate; pixel row; pixel column), divided by the base sizes (20 frames, 2048, 2048) in float32 like the reference.
    /// </summary>
    public static float[] RopePhasesForCoords(float[] coords, int dim, float baseFrames = 20f, float baseH = 2048f, float baseW = 2048f, float theta = 10000f)
    {
        if (coords.Length % 3 != 0) throw new ArgumentException("coords must be [N, 3]", nameof(coords));
        var g = new float[coords.Length];
        for (int n = 0; n < coords.Length / 3; n++) { g[3 * n] = coords[3 * n] / baseFrames; g[3 * n + 1] = coords[3 * n + 1] / baseH; g[3 * n + 2] = coords[3 * n + 2] / baseW; }
        return RopePhasesOfGrid(g, dim, theta);
    }

    /// <summary>The phase table from the per-token normalised positions <paramref name="g"/> [N, 3] (time, row, column, each already divided by its base size).</summary>
    private static float[] RopePhasesOfGrid(float[] g, int dim, float theta)
    {
        int nf = dim / 6, pad = dim % 6, pairs = dim / 2;
        if (pad % 2 != 0) throw new ArgumentException("the RoPE width must leave an even padding (dim % 6 even)", nameof(dim));
        var lin = new float[nf];
        float step = nf > 1 ? 1f / (nf - 1) : 0f;                       // torch.linspace(0, 1, nf) in float32: the upper half is computed from the end
        for (int i = 0; i < nf; i++) lin[i] = i < nf / 2 ? i * step : 1f - (nf - 1 - i) * step;
        var freq = new float[nf];
        for (int i = 0; i < nf; i++) freq[i] = MathF.Pow(theta, lin[i]) * MathF.PI / 2f;
        int N = g.Length / 3;
        var t = new float[(long)N * pairs * 2];
        for (int n = 0; n < N; n++)
        {
            long o = (long)n * pairs * 2;
            for (int p = 0; p < pad / 2; p++) { t[o + 2 * p] = 1f; t[o + 2 * p + 1] = 0f; }
            for (int k = 0; k < 3 * nf; k++)
            {
                int jf = k / 3, axis = k % 3;
                float a = freq[jf] * (g[3 * n + axis] * 2f - 1f);
                int pair = pad / 2 + k;
                t[o + 2 * pair] = MathF.Cos(a);
                t[o + 2 * pair + 1] = MathF.Sin(a);
            }
        }
        return t;
    }
}
