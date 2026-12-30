using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

// Winograd F(2x2, 3x3) for the stride-1, dilation-1 3x3 convolutions (12-11). Each 2x2 output tile is A^T [ sum_c (G g G^T) * (B^T d B) ] A over the 4x4 input tile d:
// 16 multiplies per input channel instead of 36, so the conv becomes 16 independent GEMMs, M[comp] [O, T] = U[comp] [O, C] x V[comp] [C, T] (T = batch x 2x2 tiles),
// run on the 128 x 128 large matmul (RegBlockedLargeBatchedImpl), plus three light transforms.
// ACCURACY (Plans/sd15-onnx-unet-speed-2026-12-07.md, "Winograd"): fp32 Winograd F(2x2, 3x3) has 0.30-0.55x the direct conv's max error against an fp64 reference
// (each output's sequential sum runs over C terms, not 9C; the transform coefficients are 1, 1/2 and signs). Not the direct kernels' bits: another algorithm.
// MEMORY: U is transformed every call into a scratch (SD 1.5's 3x3 weights are 2.16 GB fp32; a stored U would add 16/9 of that).
public partial class Conv2DKernel
{
    /// <summary>
    /// Stride-1, dilation-1 3x3 convolutions on the large-tile route run as Winograd F(2x2, 3x3) (more accurate than the direct kernels in fp32, ~2.25x fewer
    /// multiplies). Browser on; desktop off (CUDA's SD convs take the tensor cores). Settable (A/B).
    /// </summary>
    public static bool UseWinograd3x3 = OperatingSystem.IsBrowser();
    /// <summary>
    /// The largest Winograd tile-chunk buffer (the transformed input and the products), in bytes (64 MB): the tiles run in chunks under it. An SD VAE decoder's
    /// 128-channel 768^2 conv would need 1.2 GB in one piece; 64 MB is still >= 8K tiles a chunk there (the GEMM's N), and it keeps a session's Winograd memory small
    /// (12-12, Lore, RTX 2060 12 GB: the UNet phase held +850 MB with 256 MB chunks, beside a VAE pool that already filled the card). Settable (tests).
    /// </summary>
    public static long WinogradScratchMaxBytes = 64L << 20;
    /// <summary>
    /// The same on an iPhone or a small iPad, where a page gets 1,152 MB of device memory at the least (<see cref="WebKitDevices"/>) and is ended beyond that: two of these buffers are held beside the model. MEASURED 2026-12-30 (Chrome, RTX 2060):
    /// the first run of Depth Anything V2 takes 249 MB instead of 388, of RMBG-1.4 545 instead of 641, and neither is slower.
    /// </summary>
    internal const long WinogradScratchSmallDeviceBytes = 16L << 20;
    private bool? _smallDevice;
    private long WinogradCapBytes => (_smallDevice ??= WebKitDevices.Here(_accelerator.MaxBufferLengthInBytes) is WebKitDevice.Phone or WebKitDevice.SmallTablet) ? Math.Min(WinogradScratchMaxBytes, WinogradScratchSmallDeviceBytes) : WinogradScratchMaxBytes;
    /// <summary>The largest transformed-weight buffer (16 x outC x inC floats), in bytes (256 MB: SD 1.5's largest is 2560 -> 1280, 210 MB); a conv over it runs on
    /// the direct kernel. Settable (tests).</summary>
    public static long WinogradWeightScratchMaxBytes = 256L << 20;
    /// <summary>3x3 convolutions that ran as Winograd (tests).</summary>
    public long WinogradCalls { get; private set; }

    private MemoryBuffer1D<float, Stride1D.Dense>? _wgU, _wgV, _wgM;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _wgWeightTransform;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int>? _wgInputTransform;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int>? _wgOutputTransform;
    /// <summary>Winograd tile chunks dispatched (tests: a capped scratch must split the tiles).</summary>
    public long WinogradChunks { get; private set; }
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _wgGemm;

    // grows a scratch only when no capture is recording (a capture's plan cannot allocate); a replaced buffer may still be read by queued work: freed on Dispose
    // grows geometrically (at least double, at most the cap): a run of ever-larger convs (an SD VAE decoder, 96^2 -> 768^2) retires a few buffers, not one a conv
    // (Lore, 12-11: one-piece scratch for each larger VAE conv, every old one held until Dispose: the decode ran 10.2 s vs 4.6 s direct)
    private bool WinogradScratch(ref MemoryBuffer1D<float, Stride1D.Dense>? buf, long need, long capElems)
    {
        if (buf != null && buf.Length >= need) return true;
        if (Graph.GraphExecutor.SuppressDrains) return false;
        if (need * sizeof(float) > _accelerator.MaxBufferLengthInBytes) return false;
        long size = Math.Max(need, Math.Min(capElems, 2 * (buf?.Length ?? 0)));
        if (buf != null) _retiredSplitScratch.Add(buf);
        buf = _accelerator.Allocate1D<float>(Math.Max(size, 1 << 16));
        return true;
    }

    /// <summary>Bytes of scratch buffers that were replaced by larger ones and are only kept because queued work might still read them.</summary>
    internal long RetiredScratchBytes { get { long n = 0; foreach (var b in _retiredSplitScratch) n += b.LengthInBytes; return n; } }

    /// <summary>Frees the replaced scratch buffers only; the ones in use stay. Same contract as <see cref="ReleaseScratch"/>: every launch so far has finished, and no captured graph may replay one.</summary>
    internal long FreeRetiredScratch()
    {
        long freed = 0;
        foreach (var b in _retiredSplitScratch) { freed += b.LengthInBytes; try { b.Dispose(); } catch { } }
        _retiredSplitScratch.Clear();
        return freed;
    }

    /// <summary>
    /// Frees the Winograd and split-K scratch and every retired scratch buffer; the next conv that needs one allocates again. Call only when every launch issued so
    /// far has finished (InferenceSession.ReleaseWorkingMemory's contract). Returns the bytes freed.
    /// </summary>
    public long ReleaseScratch()
    {
        long freed = 0;
        void Free(ref MemoryBuffer1D<float, Stride1D.Dense>? b) { if (b != null) { freed += b.LengthInBytes; b.Dispose(); b = null; } }
        Free(ref _wgU); Free(ref _wgV); Free(ref _wgM); Free(ref _splitScratch); Free(ref _wasmPacked);
        foreach (var b in _retiredSplitScratch) { freed += b.LengthInBytes; try { b.Dispose(); } catch { } }
        _retiredSplitScratch.Clear();
        return freed;
    }

    /// <summary>Runs a stride-1, dilation-1 3x3 convolution as Winograd F(2x2, 3x3); false (nothing dispatched) when a scratch cannot be had.</summary>
    private bool TryWinograd3x3(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output, int batch, int inC, int inH, int inW, int outC, int padTop, int padLeft, int outH, int outW, int activation)
    {
        int tilesH = (outH + 1) >> 1, tilesW = (outW + 1) >> 1;
        long T = (long)batch * tilesH * tilesW;
        long capElems = Math.Min(WinogradCapBytes, _accelerator.MaxBufferLengthInBytes) / sizeof(float);
        long capU = Math.Min(WinogradWeightScratchMaxBytes, _accelerator.MaxBufferLengthInBytes) / sizeof(float);
        long needU = 16L * outC * inC;
        if (needU > capU || needU > int.MaxValue) return false;
        // tiles a chunk: V [16][C][Tc] and M [16][O][Tc] under the cap; a multiple of the GEMM's 128-wide tile unless one chunk takes them all
        long perTile = 16L * Math.Max(inC, outC);
        long tc = Math.Min(T, capElems / perTile);
        if (tc < T) tc -= tc % LgTile;
        if (tc < 1) return false;
        if (!WinogradScratch(ref _wgU, needU, capU) || !WinogradScratch(ref _wgV, 16L * inC * tc, capElems) || !WinogradScratch(ref _wgM, 16L * outC * tc, capElems)) return false;
        var U = _wgU!.View.SubView(0, needU);

        _wgWeightTransform ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(WinogradWeightTransformImpl);
        _wgInputTransform ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int>(WinogradInputTransformImpl);
        _wgOutputTransform ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int>(WinogradOutputTransformImpl);
        _wgGemm ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(
            global::SpawnDev.ILGPU.ML.Kernels.RegisterBlockedMatMul.RegBlockedLargeBatchedImpl, LargeSpec);

        _wgWeightTransform(outC * inC, weight, U, outC, inC);
        int tilesM = (outC + LgTile - 1) / LgTile;
        for (long t0 = 0; t0 < T; t0 += tc)
        {
            int tn = (int)Math.Min(tc, T - t0);
            var V = _wgV!.View.SubView(0, 16L * inC * tn);
            var M = _wgM!.View.SubView(0, 16L * outC * tn);
            _wgInputTransform(inC * tn, input, V, inC, inH, inW, tilesH, tilesW, tn, (int)t0, (padTop << 16) | padLeft);
            int tilesN = (tn + LgTile - 1) / LgTile;
            _wgGemm(new KernelConfig(new Index2D(tilesM * tilesN, 16), new Index2D(RbBlock * RbBlock, 1)), U, V, M, outC, inC, tn, tilesN);
            _wgOutputTransform(outC * tn, M, bias, output, outC, tn, (int)t0, tilesH, tilesW, (outH << 16) | outW, activation);
            WinogradChunks++;
        }
        WinogradCalls++;
        return true;
    }

    // U[comp][o][c] = (G g G^T)[comp], G = [[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]]; i = o * C + c (g = weight[i * 9 ..])
    private static void WinogradWeightTransformImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> g, ArrayView1D<float, Stride1D.Dense> U, int O, int C)
    {
        int b = i * 9;
        float g00 = g[b], g01 = g[b + 1], g02 = g[b + 2], g10 = g[b + 3], g11 = g[b + 4], g12 = g[b + 5], g20 = g[b + 6], g21 = g[b + 7], g22 = g[b + 8];
        // rows of G g (4 x 3)
        float r00 = g00, r01 = g01, r02 = g02;
        float r10 = 0.5f * (g00 + g10 + g20), r11 = 0.5f * (g01 + g11 + g21), r12 = 0.5f * (g02 + g12 + g22);
        float r20 = 0.5f * (g00 - g10 + g20), r21 = 0.5f * (g01 - g11 + g21), r22 = 0.5f * (g02 - g12 + g22);
        float r30 = g20, r31 = g21, r32 = g22;
        long plane = (long)O * C;
        long o = i;
        // (G g) G^T: each row (a, b, c) -> (a, (a + b + c) / 2, (a - b + c) / 2, c)
        U[o] = r00; U[plane + o] = 0.5f * (r00 + r01 + r02); U[2 * plane + o] = 0.5f * (r00 - r01 + r02); U[3 * plane + o] = r02;
        U[4 * plane + o] = r10; U[5 * plane + o] = 0.5f * (r10 + r11 + r12); U[6 * plane + o] = 0.5f * (r10 - r11 + r12); U[7 * plane + o] = r12;
        U[8 * plane + o] = r20; U[9 * plane + o] = 0.5f * (r20 + r21 + r22); U[10 * plane + o] = 0.5f * (r20 - r21 + r22); U[11 * plane + o] = r22;
        U[12 * plane + o] = r30; U[13 * plane + o] = 0.5f * (r30 + r31 + r32); U[14 * plane + o] = 0.5f * (r30 - r31 + r32); U[15 * plane + o] = r32;
    }

    // V[comp][c][t] = (B^T d B)[comp] over the 4 x 4 input tile at (2 ty - padTop, 2 tx - padLeft) (zero outside the image = the conv's zero padding);
    // B^T = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]; i = c * T + tl over this chunk's T tiles, tile t = tBase + tl = (b * tilesH + ty) * tilesW + tx
    private static void WinogradInputTransformImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> V,
        int C, int inH, int inW, int tilesH, int tilesW, int T, int tBase, int padTL)
    {
        int c = i / T, t = tBase + (i - c * T);
        int tilesHW = tilesH * tilesW;
        int b = t / tilesHW, r = t - b * tilesHW, ty = r / tilesW, tx = r - ty * tilesW;
        int iy0 = 2 * ty - (padTL >> 16), ix0 = 2 * tx - (padTL & 0xFFFF);
        long xb = ((long)b * C + c) * inH * inW;
        float d00 = 0f, d01 = 0f, d02 = 0f, d03 = 0f, d10 = 0f, d11 = 0f, d12 = 0f, d13 = 0f, d20 = 0f, d21 = 0f, d22 = 0f, d23 = 0f, d30 = 0f, d31 = 0f, d32 = 0f, d33 = 0f;
        bool c0 = ix0 >= 0 && ix0 < inW, c1 = ix0 + 1 >= 0 && ix0 + 1 < inW, c2 = ix0 + 2 >= 0 && ix0 + 2 < inW, c3 = ix0 + 3 >= 0 && ix0 + 3 < inW;
        int y = iy0;
        if (y >= 0 && y < inH) { long rb = xb + (long)y * inW + ix0; if (c0) d00 = x[rb]; if (c1) d01 = x[rb + 1]; if (c2) d02 = x[rb + 2]; if (c3) d03 = x[rb + 3]; }
        y = iy0 + 1;
        if (y >= 0 && y < inH) { long rb = xb + (long)y * inW + ix0; if (c0) d10 = x[rb]; if (c1) d11 = x[rb + 1]; if (c2) d12 = x[rb + 2]; if (c3) d13 = x[rb + 3]; }
        y = iy0 + 2;
        if (y >= 0 && y < inH) { long rb = xb + (long)y * inW + ix0; if (c0) d20 = x[rb]; if (c1) d21 = x[rb + 1]; if (c2) d22 = x[rb + 2]; if (c3) d23 = x[rb + 3]; }
        y = iy0 + 3;
        if (y >= 0 && y < inH) { long rb = xb + (long)y * inW + ix0; if (c0) d30 = x[rb]; if (c1) d31 = x[rb + 1]; if (c2) d32 = x[rb + 2]; if (c3) d33 = x[rb + 3]; }
        // rows of B^T d: (d0 - d2, d1 + d2, d2 - d1, d1 - d3)
        float s00 = d00 - d20, s01 = d01 - d21, s02 = d02 - d22, s03 = d03 - d23;
        float s10 = d10 + d20, s11 = d11 + d21, s12 = d12 + d22, s13 = d13 + d23;
        float s20 = d20 - d10, s21 = d21 - d11, s22 = d22 - d12, s23 = d23 - d13;
        float s30 = d10 - d30, s31 = d11 - d31, s32 = d12 - d32, s33 = d13 - d33;
        long plane = (long)C * T;
        long o = i;
        // (B^T d) B: each row (a, b, c, d) -> (a - c, b + c, c - b, b - d)
        V[o] = s00 - s02; V[plane + o] = s01 + s02; V[2 * plane + o] = s02 - s01; V[3 * plane + o] = s01 - s03;
        V[4 * plane + o] = s10 - s12; V[5 * plane + o] = s11 + s12; V[6 * plane + o] = s12 - s11; V[7 * plane + o] = s11 - s13;
        V[8 * plane + o] = s20 - s22; V[9 * plane + o] = s21 + s22; V[10 * plane + o] = s22 - s21; V[11 * plane + o] = s21 - s23;
        V[12 * plane + o] = s30 - s32; V[13 * plane + o] = s31 + s32; V[14 * plane + o] = s32 - s31; V[15 * plane + o] = s31 - s33;
    }

    // y = act(A^T m A + bias) for the 2 x 2 output tile; A^T = [[1, 1, 1, 0], [0, 1, -1, -1]]; i = o * T + tl over this chunk's T tiles, tile t = tBase + tl
    private static void WinogradOutputTransformImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> M, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> yv,
        int O, int T, int tBase, int tilesH, int tilesW, int outHW, int act)
    {
        int oc = i / T, t = tBase + (i - oc * T);
        long plane = (long)O * T;
        long o = i;
        float m00 = M[o], m01 = M[plane + o], m02 = M[2 * plane + o], m03 = M[3 * plane + o];
        float m10 = M[4 * plane + o], m11 = M[5 * plane + o], m12 = M[6 * plane + o], m13 = M[7 * plane + o];
        float m20 = M[8 * plane + o], m21 = M[9 * plane + o], m22 = M[10 * plane + o], m23 = M[11 * plane + o];
        float m30 = M[12 * plane + o], m31 = M[13 * plane + o], m32 = M[14 * plane + o], m33 = M[15 * plane + o];
        // rows of A^T m: (m0 + m1 + m2, m1 - m2 - m3)
        float a0 = m00 + m10 + m20, a1 = m01 + m11 + m21, a2 = m02 + m12 + m22, a3 = m03 + m13 + m23;
        float b0 = m10 - m20 - m30, b1 = m11 - m21 - m31, b2 = m12 - m22 - m32, b3 = m13 - m23 - m33;
        int outH = outHW >> 16, outW = outHW & 0xFFFF;
        int tilesHW = tilesH * tilesW;
        int bIdx = t / tilesHW, r = t - bIdx * tilesHW, ty = r / tilesW, tx = r - ty * tilesW;
        int oy = 2 * ty, ox = 2 * tx;
        float bb = bias[oc];
        long yb = (((long)bIdx * O + oc) * outH + oy) * outW + ox;
        bool x1 = ox + 1 < outW;
        // (A^T m) A: each row (a, b, c, d) -> (a + b + c, b - c - d)
        yv[yb] = ConvAct(a0 + a1 + a2 + bb, act);
        if (x1) yv[yb + 1] = ConvAct(a1 - a2 - a3 + bb, act);
        if (oy + 1 < outH)
        {
            yv[yb + outW] = ConvAct(b0 + b1 + b2 + bb, act);
            if (x1) yv[yb + outW + 1] = ConvAct(b1 - b2 - b3 + bb, act);
        }
    }
}
