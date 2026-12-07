using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Flux2;

using FV = ArrayView1D<float, Stride1D.Dense>;
using UV = ArrayView1D<uint, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

/// <summary>
/// The kernels FLUX.2 klein needs beside <see cref="Trellis2.DiTKernels"/> (linear, layer norm, flash attention, residual) and <see cref="SkinTokens.SkinTokensKernels"/> (RMS norm, rotary
/// embedding, SwiGLU): attention for the padded text encoder, column copies, and the DiT's interleaved rotary embedding, half-split SwiGLU, sinusoidal timestep embedding and
/// modulation helpers. fp32, one thread per output element (or per row where a reduction is needed).
/// </summary>
public sealed class Flux2Kernels
{
    private readonly Accelerator _acc;
    public Flux2Kernels(Accelerator accelerator) => _acc = accelerator;

    // ───────────────────────────────────────────── causal GQA attention over a padded sequence ──────────

    private Action<Index1D, FV, FV, FV, int, int, int, int, int, float>? _scores;
    private static void ScoresImpl(Index1D i, FV qkv, FV kc, FV scores, int T, int real, int H, int D, int rep, float scale)
    {
        int j = i % T, rest = i / T, t = rest % T, h = rest / T;
        int qCols = H * D, kvCols = qCols / rep, rowStride = qCols + 2 * kvCols;
        float s = -1e30f;                                                     // masked: a later key, or a padding key
        if (j <= t && j < real)
        {
            float acc = 0f;
            long qo = (long)t * rowStride + h * D, ko = (long)j * kvCols + (h / rep) * D;
            for (int d = 0; d < D; d++) acc = float.MultiplyAddEstimate(qkv[qo + d], kc[ko + d], acc);
            s = acc * scale;
        }
        scores[i] = s;
    }
    private Action<Index1D, FV, int>? _softmax;
    private static void SoftmaxImpl(Index1D row, FV scores, int nk)
    {
        long o = (long)(int)row * nk;
        float max = scores[o];
        for (int j = 1; j < nk; j++) max = MathF.Max(max, scores[o + j]);
        float sum = 0f;
        for (int j = 0; j < nk; j++) { float e = MathF.Exp(scores[o + j] - max); scores[o + j] = e; sum += e; }
        float inv = 1f / sum;
        for (int j = 0; j < nk; j++) scores[o + j] *= inv;
    }
    private Action<Index1D, FV, FV, FV, int, int, int, int>? _pv;
    private static void PvImpl(Index1D i, FV scores, FV vc, FV o, int T, int H, int D, int rep)
    {
        int C = H * D, t = i / C, c = i % C, h = c / D, d = c % D, kvCols = C / rep;
        long so = ((long)h * T + t) * T;
        float acc = 0f;
        for (int j = 0; j < T; j++) acc = float.MultiplyAddEstimate(scores[so + j], vc[(long)j * kvCols + (h / rep) * D + d], acc);
        o[i] = acc;
    }

    /// <summary>
    /// Causal attention of a T-token sequence whose last T - <paramref name="real"/> tokens are padding: query t attends to keys j with j &lt;= t and j &lt; real (HF: causal mask combined with
    /// the padding mask), so padding rows still see the real prompt. q is columns 0..H*D of the fused [T, H*D + 2*kv] projection, k and v are the caches [T, kv] (kv = H*D/rep).
    /// <paramref name="scores"/> holds H*T*T floats; o is [T, H*D].
    /// </summary>
    public void PaddedCausalGqa(FV qkv, FV kc, FV vc, FV scores, FV o, int T, int real, int H, int D, int rep)
    {
        _scores ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int, float>(ScoresImpl);
        _softmax ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, int>(SoftmaxImpl);
        _pv ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int>(PvImpl);
        _scores((int)((long)H * T * T), qkv, kc, scores, T, real, H, D, rep, 1f / MathF.Sqrt(D));
        _softmax(H * T, scores, T);
        _pv(T * H * D, scores, vc, o, T, H, D, rep);
    }

    // ───────────────────────────────────────────── scale ──────────────────────────
    private Action<Index1D, FV, FV, float>? _scaleInto;
    private static void ScaleIntoImpl(Index1D i, FV x, FV o, float s) => o[i] = x[i] * s;
    /// <summary>o[i] = x[i] * s over n values (a scaled matrix's input: Flux2Weights.ActivationScale).</summary>
    public void ScaleInto(FV x, FV o, float s, int n)
    {
        _scaleInto ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, float>(ScaleIntoImpl);
        _scaleInto(n, x, o, s);
    }

    // ───────────────────────────────────────────── column copy ──────────────────────────

    private Action<Index1D, FV, FV, int, int, int, int>? _copyCols;
    private static void CopyColsImpl(Index1D i, FV src, FV dst, int width, int srcStride, int dstStride, int dstOff)
    {
        int r = i / width, c = i % width;
        dst[(long)r * dstStride + dstOff + c] = src[(long)r * srcStride + c];
    }
    /// <summary>dst[r, dstOff + c] = src[r, c] for the first <paramref name="width"/> columns of every row.</summary>
    public void CopyCols(FV src, FV dst, int rows, int width, int srcStride, int dstStride, int dstOff)
    {
        _copyCols ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int>(CopyColsImpl);
        _copyCols(rows * width, src, dst, width, srcStride, dstStride, dstOff);
    }

    // ───────────────────────────────────────────── the DiT's rotary embedding and SwiGLU ──────────────────

    private Action<Index1D, FV, FV, IV, int, int, int, int>? _ropeHalf;
    private static void RopeHalfImpl(Index1D i, FV buf, FV invFreq, IV positions, int stride, int off, int H, int D)
    {
        int half = D / 2;
        int k = i % half, rest = i / half, h = rest % H, n = rest / H;
        float ang = positions[n] * invFreq[k];
        float c = MathF.Cos(ang), s = MathF.Sin(ang);
        long b = (long)n * stride + off + h * D;
        float x0 = buf[b + k], x1 = buf[b + half + k];                     // rotate_half: element k pairs with element k + D/2
        buf[b + k] = x0 * c - x1 * s;
        buf[b + half + k] = x1 * c + x0 * s;
    }
    /// <summary>
    /// In place rotary embedding (HF rotate_half convention) of the H head vectors of width D at columns off.. of rows [n, stride] with an explicit position per row
    /// (<paramref name="positions"/>[row]; FLUX 3's text encoder puts its padding rows at position 1, not at their index).
    /// </summary>
    public void RopeHalfPositions(FV buf, FV invFreq, IV positions, int rows, int stride, int off, int H, int D)
    {
        _ropeHalf ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, IV, int, int, int, int>(RopeHalfImpl);
        _ropeHalf(rows * H * (D / 2), buf, invFreq, positions, stride, off, H, D);
    }

    private Action<Index1D, FV, FV, FV, int, int, int, int>? _ropeInterleaved;
    private static void RopeInterleavedImpl(Index1D i, FV buf, FV cos, FV sin, int stride, int off, int H, int D)
    {
        int half = D / 2;
        int p = i % half, rest = i / half, h = rest % H, n = rest / H;
        long b = (long)n * stride + off + h * D;
        long t = (long)n * D + 2 * p;
        float x0 = buf[b + 2 * p], x1 = buf[b + 2 * p + 1];                  // (real, imaginary) are neighbours: diffusers apply_rotary_emb with use_real_unbind_dim = -1
        buf[b + 2 * p] = x0 * cos[t] - x1 * sin[t];
        buf[b + 2 * p + 1] = x1 * cos[t + 1] + x0 * sin[t + 1];
    }
    /// <summary>In place interleaved-pair rotary embedding of the H head vectors of width D at columns off.. of rows [n, stride]; cos and sin are [rows, D] (each frequency repeated for its pair).</summary>
    public void RopeInterleaved(FV buf, FV cos, FV sin, int rows, int stride, int off, int H, int D)
    {
        _ropeInterleaved ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int>(RopeInterleavedImpl);
        _ropeInterleaved(rows * H * (D / 2), buf, cos, sin, stride, off, H, D);
    }

    private Action<Index1D, FV, FV, int, int, int, int, int>? _swigluCols;
    private static void SwigluColsImpl(Index1D i, FV src, FV dst, int srcStride, int srcOff, int dstStride, int dstOff, int I)
    {
        int r = i / I, c = i % I;
        float g = src[(long)r * srcStride + srcOff + c], u = src[(long)r * srcStride + srcOff + I + c];
        dst[(long)r * dstStride + dstOff + c] = g / (1f + MathF.Exp(-g)) * u;
    }
    /// <summary>dst[r, dstOff + c] = silu(src[r, srcOff + c]) * src[r, srcOff + I + c]: Flux2SwiGLU on a slice of a wider row, written into a slice of another.</summary>
    public void SwigluCols(FV src, int srcStride, int srcOff, FV dst, int dstStride, int dstOff, int rows, int I)
    {
        _swigluCols ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int>(SwigluColsImpl);
        _swigluCols(rows * I, src, dst, srcStride, srcOff, dstStride, dstOff, I);
    }

    // ───────────────────────────────────────────── 4-bit weight blocks ────────────────────────────────

    private static float HalfToFloat(uint h)
    {
        uint sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
        float r = exp == 0u ? man * (1f / 16777216f)                                      // subnormal: man * 2^-24
                : exp == 31u ? 65504f                                                    // inf / nan never occur in a scale
                : Interop.IntAsFloat(((exp + 112u) << 23) | (man << 13));
        return sign == 1u ? -r : r;
    }
    private static uint Bf16Bits(float f)
    {
        uint bits = Interop.FloatAsInt(f);
        return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
    }
    private static float DequantOne(UV q, long row, int col, int K)
    {
        long b5 = (row * (K / 32) + col / 32) * 5;
        uint h = q[b5];
        float d = HalfToFloat(h & 0xFFFFu), m = HalfToFloat(h >> 16);
        int e = col % 32;
        return d * ((q[b5 + 1 + e / 8] >> (4 * (e % 8))) & 15u) + m;
    }

    private static float DequantOne8(UV q, long row, int col, int K)
    {
        long b9 = (row * (K / 32) + col / 32) * 9;
        uint h = q[b9];
        float d = HalfToFloat(h & 0xFFFFu), m = HalfToFloat(h >> 16);
        int e = col % 32;
        return d * ((q[b9 + 1 + e / 4] >> (8 * (e % 4))) & 255u) + m;
    }

    private Action<Index1D, UV, UV, int>? _dequant8;
    private static void Dequant8Impl(Index1D i, UV q, UV dst, int K)
    {
        long e0 = 2L * i;
        long row = e0 / K; int col = (int)(e0 % K);
        dst[i] = Bf16Bits(DequantOne8(q, row, col, K)) | (Bf16Bits(DequantOne8(q, row, col + 1, K)) << 16);
    }
    /// <summary>Dequantise a [N, K] matrix of 8-bit blocks (quantize_flux2.py ... 8: 9 words per block of 32) into bf16 pairs packed in <paramref name="dst"/> (N*K/2 words).</summary>
    public void DequantQ8(UV q, UV dst, int N, int K)
    {
        _dequant8 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, UV, UV, int>(Dequant8Impl);
        _dequant8((int)((long)N * K / 2), q, dst, K);
    }

    private Action<Index1D, UV, ArrayView1D<int, Stride1D.Dense>, FV, int>? _dequantRows8;
    private static void DequantRows8Impl(Index1D i, UV q, ArrayView1D<int, Stride1D.Dense> ids, FV o, int K)
    {
        int t = i / K, c = i % K;
        o[i] = DequantOne8(q, ids[t], c, K);
    }
    /// <summary>The embedding gather for an 8-bit [N, K] matrix.</summary>
    public void DequantRows8(UV q, ArrayView1D<int, Stride1D.Dense> ids, FV o, int count, int K)
    {
        _dequantRows8 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, UV, ArrayView1D<int, Stride1D.Dense>, FV, int>(DequantRows8Impl);
        _dequantRows8(count * K, q, ids, o, K);
    }

    private Action<Index1D, UV, UV, int>? _dequant;
    private static void DequantImpl(Index1D i, UV q, UV dst, int K)
    {
        long e0 = 2L * i;
        long row = e0 / K; int col = (int)(e0 % K);
        dst[i] = Bf16Bits(DequantOne(q, row, col, K)) | (Bf16Bits(DequantOne(q, row, col + 1, K)) << 16);
    }
    /// <summary>Dequantise a [N, K] matrix of 4-bit blocks (see tools/unirig-harness/reference/quantize_flux2.py) into bf16 pairs packed in <paramref name="dst"/> (N*K/2 words).</summary>
    public void DequantQ4(UV q, UV dst, int N, int K)
    {
        _dequant ??= _acc.LoadAutoGroupedStreamKernel<Index1D, UV, UV, int>(DequantImpl);
        _dequant((int)((long)N * K / 2), q, dst, K);
    }

    private Action<Index1D, UV, ArrayView1D<int, Stride1D.Dense>, FV, int>? _dequantRows;
    private static void DequantRowsImpl(Index1D i, UV q, ArrayView1D<int, Stride1D.Dense> ids, FV o, int K)
    {
        int t = i / K, c = i % K;
        o[i] = DequantOne(q, ids[t], c, K);
    }
    /// <summary>o[t, :] = dequantised row ids[t] of a [N, K] 4-bit matrix (the embedding gather), fp32.</summary>
    public void DequantRows(UV q, ArrayView1D<int, Stride1D.Dense> ids, FV o, int count, int K)
    {
        _dequantRows ??= _acc.LoadAutoGroupedStreamKernel<Index1D, UV, ArrayView1D<int, Stride1D.Dense>, FV, int>(DequantRowsImpl);
        _dequantRows(count * K, q, ids, o, K);
    }

    // ───────────────────────────────────────────── the denoising loop and the VAE glue, on the device ──────────────

    private Action<Index1D, FV, FV, float>? _euler;
    private static void EulerImpl(Index1D k, FV lat, FV pred, float dt) { lat[k] = float.MultiplyAddEstimate(dt, pred[k], lat[k]); }
    /// <summary>lat += dt * pred for the first <paramref name="count"/> elements: one Euler step of the flow, in place.</summary>
    public void Euler(FV lat, FV pred, float dt, int count)
    {
        _euler ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, float>(EulerImpl);
        _euler(count, lat, pred, dt);
    }

    private Action<Index1D, FV, FV, FV, FV, int, int, int>? _toVaeInput;
    private static void ToVaeInputImpl(Index1D idx, FV packed, FV mean, FV std, FV o, int outH, int outW, int cols)
    {
        int xx = idx % outW, rest = idx / outW, yy = rest % outH, c = rest / outH;
        int y = yy / 2, py = yy % 2, x = xx / 2, px = xx % 2, ch = c * 4 + py * 2 + px, cell = y * cols + x;
        o[idx] = packed[cell * 128 + ch] * std[ch] + mean[ch];
    }
    /// <summary>Packed latents [rows * columns, 128] to the VAE's input [32, 2 * rows, 2 * columns]: undo the batch-norm, then unpatchify.</summary>
    public void ToVaeInput(FV packed, FV mean, FV std, FV o, int rows, int columns)
    {
        _toVaeInput ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int, int, int>(ToVaeInputImpl);
        _toVaeInput(32 * rows * 2 * columns * 2, packed, mean, std, o, rows * 2, columns * 2, columns);
    }

    // ---- ComfyUI's FLUX.2 LATENT layout, MEASURED against ComfyUI's own VAE Encode (and the diffusers reference's ref_z): [128, rows, columns] channel-major, the VAE's
    // ---- latent mean patchified 2 x 2 (channel c * 4 + py * 2 + px) AND batch-normalised with the VAE file's statistics. It is the transformer's tokens, transposed.

    private Action<Index1D, FV, FV, FV, FV, int, int, int>? _vaeLatent;     // one kernel both ways (dir)
    private static void VaeLatentImpl(Index1D idx, FV raw, FV mean, FV std, FV latent, int rows, int cols, int dir)
    {
        // idx over the [128, rows, cols] grid; dir 0: raw [32, 2 rows, 2 cols] -> LATENT (patchify, normalise), 1: LATENT -> raw (un-normalise, unpatchify)
        int x = idx % cols, rest = idx / cols, y = rest % rows, ch = rest / rows;
        int c = ch / 4, py = (ch / 2) % 2, px = ch % 2;
        int r = (c * (2 * rows) + 2 * y + py) * (2 * cols) + 2 * x + px;
        if (dir == 0) latent[idx] = (raw[r] - mean[ch]) / std[ch]; else raw[r] = latent[idx] * std[ch] + mean[ch];
    }
    /// <summary>
    /// The VAE encoder's latent mean [32, lh, lw] (lh, lw even) to ComfyUI's FLUX.2 LATENT [128, lh / 2, lw / 2]: patchify 2 x 2 and batch-normalise (<see cref="Flux2VaeNorm"/> mean / std
    /// on the device). What ComfyUI's VAE Encode returns.
    /// </summary>
    public void VaeToLatent(FV raw, FV mean, FV std, FV latent, int lh, int lw)
    {
        _vaeLatent ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int, int, int>(VaeLatentImpl);
        _vaeLatent(128 * (lh / 2) * (lw / 2), raw, mean, std, latent, lh / 2, lw / 2, 0);
    }
    /// <summary>ComfyUI's FLUX.2 LATENT [128, rows, columns] to the VAE decoder's input [32, 2 * rows, 2 * columns] (the inverse of <see cref="VaeToLatent"/>): what ComfyUI's VAE Decode feeds the decoder.</summary>
    public void LatentToVae(FV latent, FV mean, FV std, FV raw, int rows, int columns)
    {
        _vaeLatent ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int, int, int>(VaeLatentImpl);
        _vaeLatent(128 * rows * columns, raw, mean, std, latent, rows, columns, 1);
    }

    private Action<Index1D, FV, FV, int, int>? _latentTokens;                 // one kernel both ways (dir)
    private static void LatentTokensImpl(Index1D idx, FV latent, FV tokens, int cells, int dir)
    {
        // idx over the tokens [cells, 128]; a transpose: both hold the same batch-normalised values
        int cell = idx / 128, ch = idx % 128, l = ch * cells + cell;
        if (dir == 0) tokens[idx] = latent[l]; else latent[l] = tokens[idx];
    }
    /// <summary>ComfyUI's FLUX.2 LATENT [128, rows, columns] to the transformer's tokens [rows * columns, 128] (a transpose).</summary>
    public void LatentToTokens(FV latent, FV tokens, int rows, int columns)
    {
        _latentTokens ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(LatentTokensImpl);
        _latentTokens(rows * columns * 128, latent, tokens, rows * columns, 0);
    }
    /// <summary>Transformer tokens [rows * columns, 128] to ComfyUI's FLUX.2 LATENT [128, rows, columns] (a transpose; the inverse of <see cref="LatentToTokens"/>).</summary>
    public void TokensToLatent(FV tokens, FV latent, int rows, int columns)
    {
        _latentTokens ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int>(LatentTokensImpl);
        _latentTokens(rows * columns * 128, latent, tokens, rows * columns, 1);
    }

    private Action<Index1D, FV, FV, FV, FV, int, int, int>? _refTokens;
    private static void RefTokensImpl(Index1D idx, FV lat, FV mean, FV std, FV tokens, int lh, int lw, int cols)
    {
        int cell = idx / 128, ch = idx % 128, y = cell / cols, x = cell % cols, c = ch / 4, py = (ch / 2) % 2, px = ch % 2;
        float v = lat[(c * lh + 2 * y + py) * lw + 2 * x + px];
        tokens[idx] = (v - mean[ch]) / std[ch];
    }
    /// <summary>A VAE-encoded reference [32, lh, lw] to transformer tokens [rows * columns, 128]: patchify 2 x 2 and batch-normalise.</summary>
    public void RefTokens(FV lat, FV mean, FV std, FV tokens, int lh, int lw)
    {
        int rows = lh / 2, cols = lw / 2;
        _refTokens ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, int, int, int>(RefTokensImpl);
        _refTokens(rows * cols * 128, lat, mean, std, tokens, lh, lw, cols);
    }

    private Action<Index1D, FV, FV, int, int, int, int, int>? _tileGather;
    private static void TileGatherImpl(Index1D idx, FV src, FV tile, int latH, int latW, int y0, int x0, int T)
    {
        int x = idx % T, rest = idx / T, y = rest % T, c = rest / T;
        int sy = Math.Min(y0 + y, latH - 1), sx = Math.Min(x0 + x, latW - 1);       // a picture smaller than the graph is padded by repeating its last row / column
        tile[idx] = src[((long)c * latH + sy) * latW + sx];
    }
    /// <summary>The [32, T, T] tile of a [32, latH, latW] latent whose corner is (y0, x0).</summary>
    public void TileGather(FV src, FV tile, int latH, int latW, int y0, int x0, int T)
    {
        _tileGather ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int, int>(TileGatherImpl);
        _tileGather(32 * T * T, src, tile, latH, latW, y0, x0, T);
    }

    private static float Feather(int i, int n, int ramp, int first, int last)
    {
        float w = 1f;
        if (first == 0 && i < ramp) w = MathF.Min(w, (i + 1f) / (ramp + 1f));
        if (last == 0 && n - 1 - i < ramp) w = MathF.Min(w, (n - i) / (ramp + 1f));
        return w;
    }

    private Action<Index1D, FV, FV, FV, int, int, int, int, int, int, int>? _tileBlend;
    private static void TileBlendImpl(Index1D idx, FV tile, FV sum, FV wsum, int tilePx, int width, int height, int px0, int py0, int ramp, int flags)
    {
        int x = idx % tilePx, y = idx / tilePx;
        if (py0 + y >= height || px0 + x >= width) return;
        float w = Feather(y, tilePx, ramp, flags & 1, (flags >> 1) & 1) * Feather(x, tilePx, ramp, (flags >> 2) & 1, (flags >> 3) & 1);
        long o = (long)(py0 + y) * width + px0 + x, plane = (long)height * width, tp = (long)tilePx * tilePx;
        long t0 = (long)y * tilePx + x;
        wsum[o] += w;
        sum[o] = float.MultiplyAddEstimate(w, tile[t0], sum[o]);
        sum[plane + o] = float.MultiplyAddEstimate(w, tile[tp + t0], sum[plane + o]);
        sum[2 * plane + o] = float.MultiplyAddEstimate(w, tile[2 * tp + t0], sum[2 * plane + o]);
    }
    /// <summary>
    /// Adds a decoded tile [3, tilePx, tilePx] at (py0, px0) into the weighted sums of the picture: each pixel's weight is a linear ramp over <paramref name="ramp"/> pixels at every side that has a neighbour
    /// (<paramref name="flags"/>: bit 0 first row of tiles, 1 last row, 2 first column, 3 last column). Tiles are added one dispatch at a time, so no two threads touch a pixel at once.
    /// </summary>
    public void TileBlend(FV tile, FV sum, FV wsum, int tilePx, int width, int height, int px0, int py0, int ramp, int flags)
    {
        _tileBlend ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int, int, int>(TileBlendImpl);
        _tileBlend(tilePx * tilePx, tile, sum, wsum, tilePx, width, height, px0, py0, ramp, flags);
    }

    private Action<Index1D, FV, FV, IV, FV, int, int>? _tileFinalize;
    private static void TileFinalizeImpl(Index1D i, FV sum, FV wsum, IV rgba, FV image, int pixels, int writeImage)
    {
        float inv = 1f / wsum[i];
        float v0 = sum[i] * inv, v1 = sum[pixels + i] * inv, v2 = sum[2 * pixels + i] * inv;
        int b0 = Math.Max(0, Math.Min(255, (int)((v0 + 1f) * 0.5f * 255f + 0.5f)));
        int b1 = Math.Max(0, Math.Min(255, (int)((v1 + 1f) * 0.5f * 255f + 0.5f)));
        int b2 = Math.Max(0, Math.Min(255, (int)((v2 + 1f) * 0.5f * 255f + 0.5f)));
        rgba[i] = b0 | (b1 << 8) | (b2 << 16) | (255 << 24);
        if (writeImage != 0) { image[i] = v0; image[pixels + i] = v1; image[2 * pixels + i] = v2; }
    }
    private Action<Index1D, FV, FV, FV, int>? _tileFinalizeImage01;
    private static void TileFinalizeImage01Impl(Index1D i, FV sum, FV wsum, FV o, int pixels)
    {
        float inv = 1f / wsum[i];
        for (int c = 0; c < 3; c++)
        {
            float q = (sum[(long)c * pixels + (int)i] * inv + 1f) * 0.5f;
            o[(long)(int)i * 3 + c] = q < 0f ? 0f : (q > 1f ? 1f : q);
        }
    }
    /// <summary>The blended picture: sum / weight straight to ComfyUI's IMAGE [H, W, 3] in 0..1 (clamp((x + 1) / 2, 0, 1), the formula of ImageTensorKernels.ToImage01).</summary>
    public void TileFinalizeImage01(FV sum, FV wsum, FV o, int pixels)
    {
        _tileFinalizeImage01 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int>(TileFinalizeImage01Impl);
        _tileFinalizeImage01(pixels, sum, wsum, o, pixels);
    }

    /// <summary>The blended picture: sum / weight to packed RGBA (alpha 255); the raw [-1, 1] planes go to <paramref name="image"/> when <paramref name="writeImage"/> is non-zero.</summary>
    public void TileFinalize(FV sum, FV wsum, IV rgba, FV image, int pixels, int writeImage)
    {
        _tileFinalize ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, IV, FV, int, int>(TileFinalizeImpl);
        _tileFinalize(pixels, sum, wsum, rgba, image, pixels, writeImage);
    }
}
