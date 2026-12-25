using ILGPU;
using ILGPU.Runtime;
using System.Numerics;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// 2D Convolution kernel for neural network inference.
/// Supports arbitrary kernel sizes (1×1, 3×3, 14×14), stride, padding, and dilation.
/// Group=1 (standard) and group=inC (depthwise via dedicated entry points).
///
/// Layout: NCHW (input [N,C,H,W], weight [outC,inC,kH,kW]) and NHWC (input [N,H,W,C],
/// weight [outC,kH,kW,inC] — TFLite-native).
///
/// Parameters are captured as scalars per the SpawnDev.ILGPU.ML CLAUDE.md guidance
/// (Lambda Kernels). No shared params buffer = no params-buffer race under async
/// dispatch on Wasm.
/// </summary>
public partial class Conv2DKernel : IDisposable
{
    private readonly Accelerator _accelerator;

    // params: inC, inH, inW, outC, kHW(packed), stride, padTL(packed), outH, outW, dilHW(packed) - see Pack16
    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>?
        _conv2dKernel;

    // Native low-precision weights: identical to _conv2dKernel but the WEIGHT (2nd view) is a low-p type T
    // (ILGPU.Half / BFloat16 / Float8E*). One compiled kernel per concrete T, cached; lazily loaded on first
    // use of that type. object-typed because each delegate is T-specific.
    private readonly Dictionary<Type, object> _conv2dLowPWeightKernels = new();

    // params: C, inH, inW, kHW(packed), stride, padTL(packed), outH, outW, dilHW(packed) - see Pack16
    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int>?
        _depthwiseKernel;

    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>?
        _conv2dNHWCKernel;

    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int>?
        _depthwiseNHWCKernel;

    public Conv2DKernel(Accelerator accelerator) => _accelerator = accelerator;

    private static long _convCallCount;

    /// <summary>
    /// Two non-negative values in one kernel int (hi in bits 16-30, lo in bits 0-15). The kernels take their scalars
    /// this way to stay within ILGPU's typed-loader argument limit. Only SMALL quantities are packed - kernel size,
    /// begin pads, dilations; the output dims each get a full int. They used to share one (outH &lt;&lt; 16 | outW): at
    /// outH = 32768 the sign bit flipped, the kernel decoded a negative height and indexed out of bounds (RaCo-ALIKED's
    /// 1x1 descriptor conv over [2,128,32768,1], 2026-10-01: an ILGPU CPU "X index out of bounds" abort, silent
    /// garbage on the GPU backends). A value that does not fit throws here instead of wrapping.
    /// </summary>
    private static int Pack16(int hi, int lo, string what)
    {
        if ((uint)hi > 0x7FFF || (uint)lo > 0xFFFF)
            throw new NotSupportedException($"Conv2D {what} ({hi}, {lo}) is outside the packed kernel-parameter range (0..32767, 0..65535)");
        return (hi << 16) | lo;
    }

    // ── Implicit-GEMM tiled conv (NCHW) ──
    // The naive one-thread-per-output kernel has ZERO data reuse: every MAC does two global loads, and a
    // 3x3 conv re-reads each input pixel 9x from DRAM - measured 420-960 GFLOPS on the 4070 vs the
    // register-blocked GEMM's 4.3-5.7 TFLOPS at DAv3 shapes. Convolution IS a GEMM:
    //   C[outC, outH*outW] = W[outC, inC*kH*kW] x im2col(input)[inC*kH*kW, outH*outW]
    // and the weight is ALREADY row-major [outC, K] - so this kernel reuses RegisterBlockedMatMul's exact
    // 64x64-tile / 4x4-register structure, with the B-tile stage doing the im2col ADDRESSING on the fly
    // (no materialized im2col buffer, no extra memory). Shared-memory staging supplies the data reuse the
    // naive kernel forfeits: 64 outC rows share each input patch, 64 output pixels share each weight row.
    // Gated to backends with a 256-thread group + shared memory (WebGL/CPU keep the naive kernel).
    private const int RbBlock = 16;              // 16x16 = 256 threads (WebGPU max workgroup)
    private const int RbReg = 4;                 // 4x4 outputs per thread
    private const int RbTile = RbBlock * RbReg;  // 64x64 output tile
    /// <summary>True when an NCHW convolution of group 1 runs on the tiled products: a 256-thread group with shared memory (not WebGL, not the CPU's groups of 16 an axis), input channels x taps
    /// and output channels of at least one block.</summary>
    internal static bool TilesApply(Accelerator accelerator, int gemmK, int outC)
        => accelerator.MaxNumThreadsPerGroup >= RbBlock * RbBlock && accelerator.AcceleratorType != global::ILGPU.Runtime.AcceleratorType.WebGL && gemmK >= RbBlock && outC >= RbReg;

    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>?
        _implicitGemmKernel;
    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>?
        _implicitGemm1x1Kernel;

    /// <summary>True when a convolution is a plain GEMM over its input: 1x1 kernel, stride 1, no padding, the output the input's size (Conv2D1x1GemmImpl).</summary>
    /// <summary>
    /// The 1x1 convolution kernel (Conv2D1x1GemmImpl) for 1x1, stride-1, unpadded convolutions; off = they take the general implicit-GEMM kernel (the same results). Default: on
    /// the desktop, off in the browser. MEASURED (RTX 4070, MobileNetV2, 2026-11-26): it saves 18-19 % of the model's WebGPU GPU time (1.58 -> 1.28 ms at full clocks, alternated
    /// timed replays) and makes 1x1 convolutions 20-35 % faster on CUDA and OpenCL, but in the browser it is one more large kernel to compile (interpreted .NET, then Chrome):
    /// the first run 994 -> 1263 / 1300 ms, paid back only after some hundreds of runs. A page that runs a model many times (video) can turn it on.
    /// </summary>
    public static bool Use1x1Kernel = !OperatingSystem.IsBrowser();

    private static bool Conv2D1x1Applies(int kH, int kW, int stride, int strideW, int padTop, int padLeft, int padBottom, int padRight, int inH, int inW, int outH, int outW)
        => kH == 1 && kW == 1 && stride == 1 && strideW == 1 && padTop == 0 && padLeft == 0 && padBottom == 0 && padRight == 0 && inH == outH && inW == outW;

    /// <summary>Activation codes of the conv epilogue (<see cref="ForwardPadded"/>, <see cref="ForwardDepthwisePadded"/>): 0 none, 1 ReLU, 2 ReLU6 (Clip 0..6).</summary>
    public const int ActNone = 0, ActRelu = 1, ActRelu6 = 2;

    // the same expressions as the standalone kernels (ElementWiseKernels.ReLUImpl, ClipImpl), so a fused activation gives the same bits (-0 and NaN included).
    // NOT inlined (as KernelMath.Activate): the implicit-GEMM epilogue calls it 16 times per thread, and inlined, its branches made that shader 58 -> 84 KB and Chrome's
    // compile of it 87 -> 218 ms (MobileNetV2's cold first run, 2026-11-26).
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static float ConvAct(float v, int act)
    {
        if (act == ActRelu) return v > 0f ? v : 0f;
        if (act == ActRelu6) { if (v < 0f) v = 0f; if (v > 6f) v = 6f; }
        return v;
    }

    // the activation code in the top byte of an int the kernel already takes (ILGPU's kernel loaders allow no more parameters than these kernels have)
    private static int ConvActPack(int value, int act)
    {
        if ((uint)act > ActRelu6) throw new ArgumentOutOfRangeException(nameof(act));
        if ((uint)value > 0xFFFFFF) throw new NotSupportedException($"conv size {value} does not fit beside the activation code (2^24)");
        return value | (act << 24);
    }

    private static void ActivationInPlaceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> data, int act) => data[i] = ConvAct(data[i], act);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, int>? _activationInPlace;

    /// <summary>The conv epilogue's activation on its own, in place: for the convolution paths without it (channel-last, grouped, half and low-precision weights).</summary>
    public void ApplyActivationInPlace(ArrayView1D<float, Stride1D.Dense> data, int act)
    {
        if (act == ActNone || data.Length == 0) return;
        (_activationInPlace ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int>(ActivationInPlaceImpl))((int)data.Length, data, act);
    }

    private static void Conv2DImplicitGemmImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kHW,
        int strideDilHW, int padTL, int outH, int outW, int numTilesN)
    {
        int act = numTilesN >> 24; numTilesN &= 0xFFFFFF;   // the activation rides in the top byte (ConvActPack)
        // strideDilHW = (strideH << 24) | (strideW << 16) | (dilationH << 8) | dilationW - LoadStreamKernel's typed
        // loaders cap at 14 params, so the small scalars share ints (validated on the host - see Pack16).
        int strideH = strideDilHW >> 24, strideW = (strideDilHW >> 16) & 0xFF;
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = (strideDilHW >> 8) & 0xFF, dilationW = strideDilHW & 0xFF;

        int K = inC * kH * kW;
        int N = outH * outW;

        // Batch from Grid.IdxY (DAv3 multi-view); batch=1 dispatches Y=1 so both bases are 0.
        int batch = Grid.IdxY;
        int inBatchBase = batch * inC * inH * inW;
        int outBatchBase = batch * outC * N;

        var aTile = SharedMemory.Allocate<float>(RbTile * RbBlock); // weights: 64 outC x 16 k
        var bTile = SharedMemory.Allocate<float>(RbBlock * RbTile); // patches: 16 k x 64 n

        int tileIdx = Grid.IdxX;
        int tileRow = tileIdx / numTilesN;  // outC tile
        int tileCol = tileIdx % numTilesN;  // output-pixel tile
        int localIdx = Group.IdxX;
        int threadRow = localIdx / RbBlock;
        int threadCol = localIdx % RbBlock;

        float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
        float c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        // 12-08 (Lore, Chrome on an RTX 2060: this kernel was 45% of an SD 1.5 768 UNet call, ~1.4 of the card's ~6.5 fp32 TFLOP/s): the same tiles, k order and
        // FMAs (the same bits), but (1) each thread's 4 output pixels are decoded ONCE (they do not change along k; the loop did 3 integer divisions per element
        // per k tile) and the tap (ic, ky, kx) once per k tile instead of once per element, and (2) the next k tile's 8 values are fetched into registers
        // while this one computes, so the global latency hides behind the FMAs.
        int nBase = tileCol * RbTile + threadCol * RbReg;
        int oy0 = nBase / outW, ox0 = nBase - oy0 * outW;
        int oy1 = (nBase + 1) / outW, ox1 = (nBase + 1) - oy1 * outW;
        int oy2 = (nBase + 2) / outW, ox2 = (nBase + 2) - oy2 * outW;
        int oy3 = (nBase + 3) / outW, ox3 = (nBase + 3) - oy3 * outW;
        int iyB0 = oy0 * strideH - padTop, ixB0 = ox0 * strideW - padLeft;
        int iyB1 = oy1 * strideH - padTop, ixB1 = ox1 * strideW - padLeft;
        int iyB2 = oy2 * strideH - padTop, ixB2 = ox2 * strideW - padLeft;
        int iyB3 = oy3 * strideH - padTop, ixB3 = ox3 * strideW - padLeft;
        bool nOk0 = nBase < N, nOk1 = nBase + 1 < N, nOk2 = nBase + 2 < N, nOk3 = nBase + 3 < N;
        int kHWn = kH * kW;
        int ocBase = tileRow * RbTile + threadRow * RbReg;

        // registers for the next tile: A (4 weights) and B (4 patch values)
        float pa0 = 0f, pa1 = 0f, pa2 = 0f, pa3 = 0f, pb0 = 0f, pb1 = 0f, pb2 = 0f, pb3 = 0f;
        int numKTiles = (K + RbBlock - 1) / RbBlock;
        for (int t = -1; t < numKTiles; t++)
        {
            if (t >= 0)
            {
                aTile[(threadRow * RbReg + 0) * RbBlock + threadCol] = pa0;
                aTile[(threadRow * RbReg + 1) * RbBlock + threadCol] = pa1;
                aTile[(threadRow * RbReg + 2) * RbBlock + threadCol] = pa2;
                aTile[(threadRow * RbReg + 3) * RbBlock + threadCol] = pa3;
                bTile[threadRow * RbTile + threadCol * RbReg + 0] = pb0;
                bTile[threadRow * RbTile + threadCol * RbReg + 1] = pb1;
                bTile[threadRow * RbTile + threadCol * RbReg + 2] = pb2;
                bTile[threadRow * RbTile + threadCol * RbReg + 3] = pb3;
                Group.Barrier();
            }
            int tn = t + 1;
            if (tn < numKTiles)
            {
                // A: plain weight loads (row-major [outC, K], coalesced along k)
                int kka = tn * RbBlock + threadCol;
                bool kaOk = kka < K;
                pa0 = (ocBase + 0 < outC && kaOk) ? weight[(ocBase + 0) * K + kka] : 0f;
                pa1 = (ocBase + 1 < outC && kaOk) ? weight[(ocBase + 1) * K + kka] : 0f;
                pa2 = (ocBase + 2 < outC && kaOk) ? weight[(ocBase + 2) * K + kka] : 0f;
                pa3 = (ocBase + 3 < outC && kaOk) ? weight[(ocBase + 3) * K + kka] : 0f;
                // B: implicit im2col, the tap decoded once for this thread's k
                int kk = tn * RbBlock + threadRow;
                bool kOk = kk < K;
                int ic = kk / kHWn;
                int rem = kk - ic * kHWn;
                int ky = rem / kW;
                int kx = rem - ky * kW;
                int dy = ky * dilationH, dx = kx * dilationW;
                int chBase = inBatchBase + ic * inH * inW;
                int iy = iyB0 + dy, ix = ixB0 + dx;
                pb0 = (kOk && nOk0 && iy >= 0 && iy < inH && ix >= 0 && ix < inW) ? input[chBase + iy * inW + ix] : 0f;
                iy = iyB1 + dy; ix = ixB1 + dx;
                pb1 = (kOk && nOk1 && iy >= 0 && iy < inH && ix >= 0 && ix < inW) ? input[chBase + iy * inW + ix] : 0f;
                iy = iyB2 + dy; ix = ixB2 + dx;
                pb2 = (kOk && nOk2 && iy >= 0 && iy < inH && ix >= 0 && ix < inW) ? input[chBase + iy * inW + ix] : 0f;
                iy = iyB3 + dy; ix = ixB3 + dx;
                pb3 = (kOk && nOk3 && iy >= 0 && iy < inH && ix >= 0 && ix < inW) ? input[chBase + iy * inW + ix] : 0f;
            }
            if (t < 0) continue;

            for (int k = 0; k < RbBlock; k++)
            {
                float a0 = aTile[(threadRow * RbReg + 0) * RbBlock + k];
                float a1 = aTile[(threadRow * RbReg + 1) * RbBlock + k];
                float a2 = aTile[(threadRow * RbReg + 2) * RbBlock + k];
                float a3 = aTile[(threadRow * RbReg + 3) * RbBlock + k];
                float b0 = bTile[k * RbTile + threadCol * RbReg + 0];
                float b1 = bTile[k * RbTile + threadCol * RbReg + 1];
                float b2 = bTile[k * RbTile + threadCol * RbReg + 2];
                float b3 = bTile[k * RbTile + threadCol * RbReg + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }

            Group.Barrier();
        }

        // Epilogue: C[oc, n] = acc + bias[oc] (bias always read, matching the naive kernel's contract).
        int baseOc = tileRow * RbTile + threadRow * RbReg;
        int baseN = tileCol * RbTile + threadCol * RbReg;
        if (baseOc + 0 < outC)
        {
            float bb = bias[baseOc + 0];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 0] = ConvAct(c00 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 1] = ConvAct(c01 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 2] = ConvAct(c02 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 3] = ConvAct(c03 + bb, act);
        }
        if (baseOc + 1 < outC)
        {
            float bb = bias[baseOc + 1];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 0] = ConvAct(c10 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 1] = ConvAct(c11 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 2] = ConvAct(c12 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 3] = ConvAct(c13 + bb, act);
        }
        if (baseOc + 2 < outC)
        {
            float bb = bias[baseOc + 2];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 0] = ConvAct(c20 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 1] = ConvAct(c21 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 2] = ConvAct(c22 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 3] = ConvAct(c23 + bb, act);
        }
        if (baseOc + 3 < outC)
        {
            float bb = bias[baseOc + 3];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 0] = ConvAct(c30 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 1] = ConvAct(c31 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 2] = ConvAct(c32 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 3] = ConvAct(c33 + bb, act);
        }
    }

    /// <summary>
    /// Conv2D NCHW: one thread per output element. inC, inH, inW, outC, kH, kW,
    /// stride, padding, dilationH, dilationW are captured as scalar parameters.
    /// </summary>

    // Conv2DImplicitGemmImpl with 32x32 output tiles: the same 256 threads and 16-wide k blocks, 2x2 outputs per thread instead of 4x4, so a small convolution launches
    // four times as many workgroups. Every output accumulates the same k terms in the same order with the same fused multiply-adds, so the results are the 64x64 kernel's
    // bit for bit. For the convolutions whose 64x64 grid is too small to fill the GPU (SmallTileMaxGroups). MEASURED first (ILGPU 5.4.53 per-dispatch timed replay,
    // WebGPU, RTX 4070, MobileNetV2): the late layers that launch 3-16 workgroups took 0.07-0.14 ms each, ~0.9 of the model's 1.64 ms of GPU time.
    private const int SmReg = 2;                  // 2x2 outputs per thread
    private const int SmTile = RbBlock * SmReg;   // 32x32 output tile

    private static void Conv2DImplicitGemmSmallImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kHW,
        int strideDilHW, int padTL, int outH, int outW, int numTilesN)
    {
        int act = numTilesN >> 24; numTilesN &= 0xFFFFFF;
        int strideH = strideDilHW >> 24, strideW = (strideDilHW >> 16) & 0xFF;
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = (strideDilHW >> 8) & 0xFF, dilationW = strideDilHW & 0xFF;

        int K = inC * kH * kW;
        int N = outH * outW;
        int batch = Grid.IdxY;
        int inBatchBase = batch * inC * inH * inW;
        int outBatchBase = batch * outC * N;

        var aTile = SharedMemory.Allocate<float>(SmTile * RbBlock); // weights: 32 outC x 16 k
        var bTile = SharedMemory.Allocate<float>(RbBlock * SmTile); // patches: 16 k x 32 n

        int tileIdx = Grid.IdxX;
        int tileRow = tileIdx / numTilesN;
        int tileCol = tileIdx % numTilesN;
        int localIdx = Group.IdxX;
        int threadRow = localIdx / RbBlock;
        int threadCol = localIdx % RbBlock;

        float c00 = 0, c01 = 0;
        float c10 = 0, c11 = 0;

        int numKTiles = (K + RbBlock - 1) / RbBlock;
        for (int t = 0; t < numKTiles; t++)
        {
            for (int r = 0; r < SmReg; r++)
            {
                int oc = tileRow * SmTile + threadRow * SmReg + r;
                int kk = t * RbBlock + threadCol;
                int sIdx = (threadRow * SmReg + r) * RbBlock + threadCol;
                aTile[sIdx] = (oc < outC && kk < K) ? weight[oc * K + kk] : 0f;
            }
            for (int r = 0; r < SmReg; r++)
            {
                int kk = t * RbBlock + threadRow;
                int n = tileCol * SmTile + threadCol * SmReg + r;
                int sIdx = threadRow * SmTile + threadCol * SmReg + r;
                int ic = kk / (kH * kW);
                int rem = kk - ic * (kH * kW);
                int ky = rem / kW;
                int kx = rem - ky * kW;
                int oy = n / outW;
                int ox = n - oy * outW;
                int iy = oy * strideH + ky * dilationH - padTop;
                int ix = ox * strideW + kx * dilationW - padLeft;
                bTile[sIdx] = (kk < K && n < N && iy >= 0 && iy < inH && ix >= 0 && ix < inW)
                    ? input[inBatchBase + (ic * inH + iy) * inW + ix] : 0f;
            }

            Group.Barrier();

            for (int k = 0; k < RbBlock; k++)
            {
                float a0 = aTile[(threadRow * SmReg + 0) * RbBlock + k];
                float a1 = aTile[(threadRow * SmReg + 1) * RbBlock + k];
                float b0 = bTile[k * SmTile + threadCol * SmReg + 0];
                float b1 = bTile[k * SmTile + threadCol * SmReg + 1];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11);
            }

            Group.Barrier();
        }

        int baseOc = tileRow * SmTile + threadRow * SmReg;
        int baseN = tileCol * SmTile + threadCol * SmReg;
        if (baseOc + 0 < outC)
        {
            float bb = bias[baseOc + 0];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 0] = ConvAct(c00 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 1] = ConvAct(c01 + bb, act);
        }
        if (baseOc + 1 < outC)
        {
            float bb = bias[baseOc + 1];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 0] = ConvAct(c10 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 1] = ConvAct(c11 + bb, act);
        }
    }

    /// <summary>
    /// The 64x64-tile grid (workgroups, batch included) at or below which a convolution takes the 32x32-tile kernel (the same results bit for bit, four times the
    /// workgroups); 0 = never. Default: 32 on the desktop, 0 in the browser. MEASURED (RTX 4070, 2026-11-26): MobileNetV2's WebGPU GPU time 1.58 -> 1.24 ms (alternated timed
    /// replays, twice), but in the browser it is one more 42 KB shader to compile, the first run 774 -> 846 ms, paid back after ~210 runs; a page that runs a model many
    /// times (video) can turn it on. Desktop (ConvSmallTile_DesktopAB, CUDA / OpenCL): 512->512 3x3 at 7x7 1.80x / 1.78x; see <see cref="SmallTileMaxGroups1x1"/>.
    /// </summary>
    public static int SmallTileMaxGroups = OperatingSystem.IsBrowser() ? 0 : 32;

    /// <summary>
    /// The 128x128-tile grid (workgroups, batch included) at or above which a convolution the 1x1 kernel does not take runs on the 128x128 / 8x8 kernel
    /// (Conv2DImplicitGemmLargeImpl, tools/gen_conv2d_large.py: the same results bit for bit, half the shared-memory loads per FMA); int.MaxValue = never, 0 = always.
    /// 12-08: for the browser's big convolutions (Lore, Chrome on an RTX 2060: the 64x64 kernel was 45% of an SD 1.5 768 UNet call at ~1.4 TFLOP/s).
    /// MEASURED (Lore, Chrome on an RTX 2060, SD 1.5 768 UNet call): at 64, conv 483 ms (51 convs large, 47 low-res ones on the 64x64 kernel); at 16 (every conv
    /// large) 445 ms, whole 768 b2 run 156 -> 147 s; at 0 449 ms. So 16 in the browser; 64 on the desktop, where the small shapes are not measured yet.
    /// Settable (A/B runs and tests).
    /// </summary>
    public static int LargeTileMinGroups = OperatingSystem.IsBrowser() ? 16 : 64;

    /// <summary>
    /// 3x3 / stride 1 / dilation 1 convolutions on Conv2D3x3PatchImpl (tools/gen_conv3x3_patch.py): the input staged once per 8-channel chunk instead of
    /// gathered 9 times (run 37: at the same GEMM the implicit-GEMM conv was 1.6-2.2x slower than the linear in WebGPU). Settable (A/B runs and tests).
    /// MEASURED (run 38, RTX 4070, the same GEMM): WebGPU 320->320 at 96^2 19.6 -> 3.5 ms (the linear's 3.4), 1280 at 24^2 6.8 -> 5.5, 640 at 48^2 even;
    /// OpenCL 20-25% faster (the linear's rate); CUDA 1-3% slower, so the CUDA accelerator keeps the implicit-GEMM kernels (its fp32 convs are mostly on the
    /// tensor cores anyway). Bit-identical (ConvSmallTile_MatchesTheLargeTileKernel_BitForBit).
    /// OFF by default (12-08): on the target, Chrome on an RTX 2060 (Lore, local.22), the 3x3 convs of an SD 1.5 768 UNet call went 394 -> 413 ms against the
    /// 128x128 implicit-GEMM kernel (call 1036 -> 1050 ms): the 4070's WebGPU gain did not carry over. Kept as an opt-in while the per-shape A/B is open.
    /// </summary>
    public static bool Use3x3PatchKernel = false;
    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int>? _patch3x3Kernel;
    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>? _implicitGemmLargeKernel;
    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>? _implicitGemmLarge3x3Kernel;

    /// <summary>
    /// 3x3 convolutions on the large kernel take its 3x3-specialised form (Conv2DImplicitGemmLarge3x3Impl: kH = kW = 3 compile-time constants, so the im2col
    /// decode divides by constants instead of runtime values; the same bits). 12-09: the 2060's Chrome conv ran at ~2.15 TFLOP/s against the large linear's ~3.7
    /// on the same tile. Settable (A/B runs).
    /// </summary>
    public static bool UseLarge3x3Kernel = true;

    // Loaded with the group size it always dispatches with (12-11, Data / Lore's Chrome trace): an explicitly grouped kernel loaded without a KernelSpecialization
    // compiles @workgroup_size(64) and every 256-thread dispatch patches the WGSL into text nobody prebuilt, so its first dispatch built a pipeline inside the
    // queue (SD 1.5's first UNet call: nine GPU-process stalls, ~5.5 s) and the stored / precompiled shaders were never used. Specialized, the WGSL is
    // generated at 256 and the dispatch's patch is a no-op.
    // Every 256-thread conv kernel loads with it, not only the large ones, so none of them pays the dispatch-time patch. (12-11: a 6e-7 relative difference between
    // the 128x128 and 64x64 kernels on WebGPU, first blamed on the specialization, was the browser's split-K summing in another order: run 85, ILGPU 5.4.69.)
    private static readonly KernelSpecialization LargeSpec = new(RbBlock * RbBlock, null);
    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>? _implicitGemmLarge3x3TapMajorKernel;

    /// <summary>
    /// EXPERIMENT (12-09, default off): 3x3 convolutions with inC % 16 == 0 on the large kernel run its tap-major form (Conv2DImplicitGemmLarge3x3TapMajorImpl: a
    /// 16-k tile shares one kernel tap, so the gather's bounds check and spatial offset are once a tile). A different sum order: not the same bits as the other
    /// conv kernels (fp32 accuracy unchanged), so it stays off until a 2060 measurement says it is worth making the 64x64 kernel follow it.
    /// </summary>
    public static bool UseLarge3x3TapMajor = false;

    /// <summary>
    /// The limit for a convolution the 1x1 kernel would take (<see cref="Use1x1Kernel"/>), which skips the general kernel's im2col decode: the 32x32 kernel beats it only on the
    /// smallest grids. MEASURED (RTX 4070, CUDA / OpenCL, ConvSmallTile_DesktopAB): 960->160 at 7x7 (3 groups) 1.12x / 0.98x, 576->96 at 14x14 (8) 1.20x / 1.08x, 384->64 at
    /// 14x14 (4) 1.20x / 1.09x; but 160->960 at 7x7 (15) 0.91x / 0.90x, 320->1280 (20) 0.88x / 0.80x, 96->576 at 14x14 (36) 0.80x / 0.78x.
    /// </summary>
    public static int SmallTileMaxGroups1x1 = 8;
    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>? _implicitGemmSmallKernel;

    // Conv2DImplicitGemmImpl for a 1x1, stride-1, unpadded convolution (Conv2D1x1Applies): the same signature, tiles, accumulation order and stores, with the B tile read
    // as input[k, n] instead of decoding each element through the im2col (two integer divisions and the padding checks per element). Its own kernel, not a branch in the
    // general one: the branch made OpenCL's 3x3 convolutions 7-10 % slower. MEASURED (RTX 4070, Conv_DirectVsTiled_Crossover): MobileNetV2's 1x1 shapes 20-35 % faster on
    // CUDA and OpenCL.
    private static void Conv2D1x1GemmImpl(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kHW,
        int strideDilHW, int padTL, int outH, int outW, int numTilesN)
    {
        int act = numTilesN >> 24; numTilesN &= 0xFFFFFF;   // the activation rides in the top byte (ConvActPack)
        // strideDilHW = (strideH << 24) | (strideW << 16) | (dilationH << 8) | dilationW - LoadStreamKernel's typed
        // loaders cap at 14 params, so the small scalars share ints (validated on the host - see Pack16).
        int strideH = strideDilHW >> 24, strideW = (strideDilHW >> 16) & 0xFF;
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = (strideDilHW >> 8) & 0xFF, dilationW = strideDilHW & 0xFF;

        int K = inC * kH * kW;
        int N = outH * outW;

        // Batch from Grid.IdxY (DAv3 multi-view); batch=1 dispatches Y=1 so both bases are 0.
        int batch = Grid.IdxY;
        int inBatchBase = batch * inC * inH * inW;
        int outBatchBase = batch * outC * N;

        var aTile = SharedMemory.Allocate<float>(RbTile * RbBlock); // weights: 64 outC x 16 k
        var bTile = SharedMemory.Allocate<float>(RbBlock * RbTile); // patches: 16 k x 64 n

        int tileIdx = Grid.IdxX;
        int tileRow = tileIdx / numTilesN;  // outC tile
        int tileCol = tileIdx % numTilesN;  // output-pixel tile
        int localIdx = Group.IdxX;
        int threadRow = localIdx / RbBlock;
        int threadCol = localIdx % RbBlock;

        float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
        float c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        int numKTiles = (K + RbBlock - 1) / RbBlock;
        for (int t = 0; t < numKTiles; t++)
        {
            // A tile: plain weight loads (row-major [outC, K] - coalesced along k).
            for (int r = 0; r < RbReg; r++)
            {
                int oc = tileRow * RbTile + threadRow * RbReg + r;
                int kk = t * RbBlock + threadCol;
                int sIdx = (threadRow * RbReg + r) * RbBlock + threadCol;
                aTile[sIdx] = (oc < outC && kk < K) ? weight[oc * K + kk] : 0f;
            }
            // B tile: a 1x1, stride-1, unpadded convolution reads input[k, n] directly (k = input channel, n = output pixel = input pixel)
            for (int r = 0; r < RbReg; r++)
            {
                int kk = t * RbBlock + threadRow;
                int n = tileCol * RbTile + threadCol * RbReg + r;
                bTile[threadRow * RbTile + threadCol * RbReg + r] = (kk < K && n < N) ? input[inBatchBase + kk * N + n] : 0f;
            }

            Group.Barrier();

            for (int k = 0; k < RbBlock; k++)
            {
                float a0 = aTile[(threadRow * RbReg + 0) * RbBlock + k];
                float a1 = aTile[(threadRow * RbReg + 1) * RbBlock + k];
                float a2 = aTile[(threadRow * RbReg + 2) * RbBlock + k];
                float a3 = aTile[(threadRow * RbReg + 3) * RbBlock + k];
                float b0 = bTile[k * RbTile + threadCol * RbReg + 0];
                float b1 = bTile[k * RbTile + threadCol * RbReg + 1];
                float b2 = bTile[k * RbTile + threadCol * RbReg + 2];
                float b3 = bTile[k * RbTile + threadCol * RbReg + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }

            Group.Barrier();
        }

        // Epilogue: C[oc, n] = acc + bias[oc] (bias always read, matching the naive kernel's contract).
        int baseOc = tileRow * RbTile + threadRow * RbReg;
        int baseN = tileCol * RbTile + threadCol * RbReg;
        if (baseOc + 0 < outC)
        {
            float bb = bias[baseOc + 0];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 0] = ConvAct(c00 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 1] = ConvAct(c01 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 2] = ConvAct(c02 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 0) * N + baseN + 3] = ConvAct(c03 + bb, act);
        }
        if (baseOc + 1 < outC)
        {
            float bb = bias[baseOc + 1];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 0] = ConvAct(c10 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 1] = ConvAct(c11 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 2] = ConvAct(c12 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 1) * N + baseN + 3] = ConvAct(c13 + bb, act);
        }
        if (baseOc + 2 < outC)
        {
            float bb = bias[baseOc + 2];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 0] = ConvAct(c20 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 1] = ConvAct(c21 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 2] = ConvAct(c22 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 2) * N + baseN + 3] = ConvAct(c23 + bb, act);
        }
        if (baseOc + 3 < outC)
        {
            float bb = bias[baseOc + 3];
            if (baseN + 0 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 0] = ConvAct(c30 + bb, act);
            if (baseN + 1 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 1] = ConvAct(c31 + bb, act);
            if (baseN + 2 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 2] = ConvAct(c32 + bb, act);
            if (baseN + 3 < N) output[outBatchBase + (baseOc + 3) * N + baseN + 3] = ConvAct(c33 + bb, act);
        }
    }

    /// <summary>
    /// Conv2D NCHW: one thread per output element. inC, inH, inW, outC, kH, kW,
    /// stride, padding, dilationH, dilationW are captured as scalar parameters.
    /// </summary>

    private static void Conv2DImpl(
        Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kHW,
        int strideHW, int padTL, int outH, int outW, int dilHW)
    {
        int act = outW >> 24; outW &= 0xFFFFFF;   // the activation rides in the top byte (ConvActPack)
        // Kernel size, BEGIN pads and dilations are passed PACKED (Pack16) to stay within ILGPU's 15-arg kernel
        // limit; outH/outW are passed whole. Recomputing dims here from a single symmetric pad silently truncated
        // stride-2 SAME convs (192->95 instead of 96), shearing every downstream feature map.
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = dilHW >> 16, dilationW = dilHW & 0xFFFF;
        int strideH = strideHW >> 16, strideW = strideHW & 0xFFFF;
        // BATCH-aware decode: idx spans (batch * outC * outH * outW). Decode the batch index and offset the input
        // read by its stride. Single-view models launch batch=1 so b==0 and inBatchBase==0 — byte-identical to
        // the old kernel; only batch>1 (DAv3 multi-view: pixel_values=[1,N,3,H,W] → Conv over N views) changes.
        // Without this the kernel only ever wrote batch 0 and left every later view as uninitialized garbage.
        int perBatchOut = outC * outH * outW;
        int b = idx / perBatchOut;
        int r = idx - b * perBatchOut;
        int ox = r % outW;
        int rem = r / outW;
        int oy = rem % outH;
        int oc = rem / outH;
        int inBatchBase = b * inC * inH * inW;

        // f32 accumulation (the ML-standard for conv): the rounding error over the inC*kH*kW MACs is ~1e-5
        // relative — imperceptible in an 8-bit image and within the MAC-scaled conv-test tolerance. f64
        // accumulation here was over-cautious "ultimate quality" and is far slower on every GPU backend
        // (consumer cards run f64 at ~1/64 of f32; WebGPU/WebGL EMULATE f64 via Dekker — the conv-heavy UNet/VAE
        // paid that on every MAC). Always read bias — no branch (ANGLE optimizer workaround).
        float sum = bias[oc];

        for (int ic = 0; ic < inC; ic++)
        {
            int icBase = inBatchBase + ic * inH * inW;
            int wcBase = oc * inC * kH * kW + ic * kH * kW;
            for (int ky = 0; ky < kH; ky++)
            {
                int iy = oy * strideH + ky * dilationH - padTop;
                if (iy < 0 || iy >= inH) continue;

                for (int kx = 0; kx < kW; kx++)
                {
                    int ix = ox * strideW + kx * dilationW - padLeft;
                    if (ix < 0 || ix >= inW) continue;

                    sum = float.MultiplyAddEstimate(input[icBase + iy * inW + ix], weight[wcBase + ky * kW + kx], sum);
                }
            }
        }

        output[idx] = ConvAct(sum, act);
    }

    /// <summary>
    /// Conv2D NCHW with NATIVE low-precision WEIGHTS (<typeparamref name="T"/> = ILGPU.Half / BFloat16 /
    /// Float8E*) — identical math to Conv2DImpl, but each filter weight is read NATIVELY and converted to
    /// float in-register (PrecisionConvert) for the f32 accumulation. The weight stays native in
    /// GPU memory (no f32 temp buffer); input/bias/output stay fp32, no accuracy loss. The UNet is mostly
    /// Conv, so this is the bulk of the low-p memory win for SD-Turbo.
    /// </summary>
    private static void Conv2DLowPWeightImpl<T>(
        Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<T, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kHW,
        int strideHW, int padTL, int outH, int outW, int dilHW)
        where T : unmanaged, INumber<T>
    {
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = dilHW >> 16, dilationW = dilHW & 0xFFFF;
        int strideH = strideHW >> 16, strideW = strideHW & 0xFFFF;
        // BATCH-aware, exactly as Conv2DImpl: this kernel used to compute image 0 only.
        int perBatchOut = outC * outH * outW;
        int b = idx / perBatchOut;
        int r = idx - b * perBatchOut;
        int ox = r % outW;
        int rem = r / outW;
        int oy = rem % outH;
        int oc = rem / outH;
        int inBatchBase = b * inC * inH * inW;

        float sum = bias[oc];

        for (int ic = 0; ic < inC; ic++)
        {
            int icBase = inBatchBase + ic * inH * inW;
            int wcBase = oc * inC * kH * kW + ic * kH * kW;
            for (int ky = 0; ky < kH; ky++)
            {
                int iy = oy * strideH + ky * dilationH - padTop;
                if (iy < 0 || iy >= inH) continue;

                for (int kx = 0; kx < kW; kx++)
                {
                    int ix = ox * strideW + kx * dilationW - padLeft;
                    if (ix < 0 || ix >= inW) continue;

                    sum = float.MultiplyAddEstimate(input[icBase + iy * inW + ix], PrecisionConvert.ConvertToSingle(weight[wcBase + ky * kW + kx]), sum);
                }
            }
        }

        output[idx] = sum;
    }

    /// <summary>
    /// Run Conv2D NCHW. Input: [inC, inH, inW]. Output: [outC, outH, outW].
    /// Weight: [outC, inC, kH, kW]. Bias: [outC] or empty.
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW,
        int outC, int kH, int kW,
        int stride = 1, int padding = 0,
        int dilationH = 1, int dilationW = 1)
        => ForwardPadded(input, weight, bias, output, inC, inH, inW, outC, kH, kW,
            stride, padding, padding, padding, padding, dilationH, dilationW);

    /// <summary>
    /// Conv2D NCHW with explicit asymmetric ONNX pads [padTop, padLeft, padBottom, padRight].
    /// Output dims are computed from the FULL (begin+end) pads — never from a single symmetric
    /// value — so stride-2 SAME convs (ONNX pads like [0,0,1,1]) produce the correct grid
    /// instead of a 1-short, sheared one.
    /// </summary>
    public void ForwardPadded(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW,
        int outC, int kH, int kW,
        int stride, int padTop, int padLeft, int padBottom, int padRight,
        int dilationH = 1, int dilationW = 1, int batch = 1, int strideW = 0, int activation = ActNone)
    {
        if (strideW <= 0) strideW = stride;   // `stride` is the H stride; W defaults to it (square)

        int effKH = dilationH * (kH - 1) + 1;
        int effKW = dilationW * (kW - 1) + 1;
        int outH = (inH + padTop + padBottom - effKH) / stride + 1;
        int outW = (inW + padLeft + padRight - effKW) / strideW + 1;
        if (outH <= 0 || outW <= 0)
            throw new InvalidOperationException(
                $"Conv2D output dimensions are invalid: outH={outH}, outW={outW} " +
                $"(inH={inH}, inW={inW}, kH={kH}, kW={kW}, stride={stride}, pads=[{padTop},{padLeft},{padBottom},{padRight}], dilation={dilationH}x{dilationW}). " +
                $"This usually means SAME padding was not applied correctly.");
        if (batch < 1) batch = 1;
        // Total threads span ALL batches: the kernel decodes the batch index from idx and strides the input.
        // (DAv3 multi-view Conv sees batch = num_images; single-view models pass batch=1 = the old behavior.)
        int totalOutputElements = batch * outC * outH * outW;
        _convCallCount++;
        if (output.Length < totalOutputElements)
            throw new InvalidOperationException(
                $"Conv2D NCHW output buffer too small: output.Length={output.Length} but kernel will write {totalOutputElements} elements " +
                $"(batch={batch} outH={outH} outW={outW} outC={outC}, inC={inC} inH={inH} inW={inW} kH={kH} kW={kW} stride={stride} pads=[{padTop},{padLeft},{padBottom},{padRight}] dilation={dilationH}x{dilationW}). " +
                $"Upstream shape inference allocated wrong size.");

        if (TryWasm(input, weight, bias, output, batch, inC, inH, inW, outC, kH, kW, stride, strideW, padTop, padLeft, outH, outW, dilationH, dilationW, activation)) return;

        // Implicit-GEMM tiled route: backends with a 256-thread group + shared memory (not WebGL, not CPU's
        // 16/axis groups), and enough work that a 64x64-tiled launch beats the naive kernel's zero-setup
        // (tiny convs keep the naive path - a 1-tile launch has no reuse to win). K/N thresholds are the
        // tile geometry, not tuning magic.
        int gemmK = inC * kH * kW;
        int gemmN = outH * outW;
        // no spatial minimum (it was gemmN >= 64 until 2026-11-25): a small output with many input channels (MobileNetV2's 7x7 layers, K up to 960) is where the
        // naive kernel is worst, one thread looping over every input with no reuse. MEASURED (RTX 4070, Conv_DirectVsTiled_Crossover, one backend at a time):
        // 960->320 at 7x7 0.44 -> 0.14 ms CUDA, 0.37 -> 0.14 OpenCL; 320->1280 0.24 -> 0.06 both; nothing slower; MobileNetV2's WebGPU GPU time 5.69 -> 4.69 ms.
        if (TilesApply(_accelerator, gemmK, outC))
        {
            if ((uint)dilationH > 0xFF || (uint)dilationW > 0xFF || (uint)stride > 0x7F || (uint)strideW > 0xFF)
                throw new NotSupportedException($"Conv2D stride {stride}x{strideW} / dilation {dilationH}x{dilationW} exceeds the implicit-GEMM packed range (stride H 0..127, W 0..255, dilation 0..255)");
            int bigGroups = ((outC + RbTile - 1) / RbTile) * ((gemmN + RbTile - 1) / RbTile) * batch;
            bool takes1x1 = Use1x1Kernel && Conv2D1x1Applies(kH, kW, stride, strideW, padTop, padLeft, padBottom, padRight, inH, inW, outH, outW);
            if (bigGroups <= (takes1x1 ? Math.Min(SmallTileMaxGroups, SmallTileMaxGroups1x1) : SmallTileMaxGroups))
            {
                var small = _implicitGemmSmallKernel ??= _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int, int, int, int, int, int, int, int>(Conv2DImplicitGemmSmallImpl, LargeSpec);
                int smM = (outC + SmTile - 1) / SmTile, smN = (gemmN + SmTile - 1) / SmTile;
                small(new KernelConfig(new Index2D(smM * smN, batch), new Index2D(RbBlock * RbBlock, 1)), input, weight, bias, output,
                    inC, inH, inW, outC, Pack16(kH, kW, "kernel size"),
                    (stride << 24) | (strideW << 16) | (dilationH << 8) | dilationW,
                    Pack16(padTop, padLeft, "begin pads"), outH, outW, ConvActPack(smN, activation));
                return;
            }
            if (Use3x3PatchKernel && _accelerator.AcceleratorType != global::ILGPU.Runtime.AcceleratorType.Cuda && kH == 3 && kW == 3 && stride == 1 && strideW == 1 && dilationH == 1 && dilationW == 1)
            {
                int tilesW = (outW + PatchTileW - 1) / PatchTileW, tilesH = (outH + PatchTileH - 1) / PatchTileH;
                int cTiles = (outC + PatchTileC - 1) / PatchTileC;
                var patchK = _patch3x3Kernel ??= _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int, int, int, int, int, int, int>(Conv2D3x3PatchImpl, LargeSpec);
                patchK(new KernelConfig(new Index2D(cTiles * tilesW * tilesH, batch), new Index2D(RbBlock * RbBlock, 1)), input, weight, bias, output,
                    inC, inH, inW, outC, Pack16(padTop, padLeft, "begin pads"), outH, outW, tilesW * tilesH, ConvActPack(tilesW, activation));
                return;
            }
            int lgM = (outC + LgTile - 1) / LgTile, lgN = (gemmN + LgTile - 1) / LgTile;
            if (!takes1x1 && (long)lgM * lgN * batch >= LargeTileMinGroups)
            {
                // Winograd F(2x2, 3x3) (12-11, Conv2DKernel.Winograd.cs): 16 GEMMs on the large matmul, more accurate than the direct kernels in fp32
                if (UseWinograd3x3 && kH == 3 && kW == 3 && stride == 1 && strideW == 1 && dilationH == 1 && dilationW == 1
                    && TryWinograd3x3(input, weight, bias, output, batch, inC, inH, inW, outC, padTop, padLeft, outH, outW, activation))
                    return;
                bool k3 = UseLarge3x3Kernel && kH == 3 && kW == 3;
                var large = k3 && UseLarge3x3TapMajor && inC % 16 == 0
                    ? (_implicitGemmLarge3x3TapMajorKernel ??= _accelerator.LoadStreamKernel<
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                        int, int, int, int, int, int, int, int, int, int>(Conv2DImplicitGemmLarge3x3TapMajorImpl, LargeSpec))
                    : k3
                    ? (_implicitGemmLarge3x3Kernel ??= _accelerator.LoadStreamKernel<
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                        int, int, int, int, int, int, int, int, int, int>(Conv2DImplicitGemmLarge3x3Impl, LargeSpec))
                    : (_implicitGemmLargeKernel ??= _accelerator.LoadStreamKernel<
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                        int, int, int, int, int, int, int, int, int, int>(Conv2DImplicitGemmLargeImpl, LargeSpec));
                // split-K where the grid cannot fill the GPU (not the tap-major experiment, not inside a capture: the scratch may need to grow)
                int numKTilesL = (inC * kH * kW + 15) / 16;
                long groupsL = (long)lgM * lgN * batch;
                if (LargeSplitKBelowGroups > 0 && groupsL < LargeSplitKBelowGroups && !(k3 && UseLarge3x3TapMajor && inC % 16 == 0))
                {
                    int S = (int)Math.Min((LargeSplitKTargetGroups + groupsL - 1) / groupsL, numKTilesL / 8);
                    if (S >= 2)
                    {
                        int kps = (numKTilesL + S - 1) / S;
                        S = (numKTilesL + kps - 1) / kps;
                        long total = (long)batch * outC * gemmN, need = S * total;
                        bool haveScratch = _splitScratch != null && _splitScratch.Length >= need;
                        if (kps < 4096 && lgN < 4096 && need <= int.MaxValue && (haveScratch || !Graph.GraphExecutor.SuppressDrains))
                        {
                            if (!haveScratch)
                            {
                                if (_splitScratch != null) _retiredSplitScratch.Add(_splitScratch);   // queued work may still read it: freed on Dispose
                                _splitScratch = _accelerator.Allocate1D<float>(Math.Max(need, 1 << 16));
                            }
                            var splitK = k3
                                ? (_implicitGemmLarge3x3SplitKKernel ??= _accelerator.LoadStreamKernel<
                                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                                    int, int, int, int, int, int, int, int, int, int>(Conv2DImplicitGemmLarge3x3SplitKImpl, LargeSpec))
                                : (_implicitGemmLargeSplitKKernel ??= _accelerator.LoadStreamKernel<
                                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                                    int, int, int, int, int, int, int, int, int, int>(Conv2DImplicitGemmLargeSplitKImpl, LargeSpec));
                            var partial = _splitScratch!.View.SubView(0, need);
                            splitK(new KernelConfig(new Index2D(lgM * lgN * S, batch), new Index2D(RbBlock * RbBlock, 1)), input, weight, bias, partial,
                                inC, inH, inW, outC, Pack16(kH, kW, "kernel size"),
                                (stride << 24) | (strideW << 16) | (dilationH << 8) | dilationW,
                                Pack16(padTop, padLeft, "begin pads"), outH, outW, ConvActPack(lgN | (kps << 12), 0));
                            _splitKReduce ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                                ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(ConvSplitKReduceImpl);
                            _splitKReduce((int)total, partial, bias, output, (int)total, outC * gemmN, gemmN, S, activation);
                            LargeSplitKCalls++;
                            return;
                        }
                    }
                }
                large(new KernelConfig(new Index2D(lgM * lgN, batch), new Index2D(RbBlock * RbBlock, 1)), input, weight, bias, output,
                    inC, inH, inW, outC, Pack16(kH, kW, "kernel size"),
                    (stride << 24) | (strideW << 16) | (dilationH << 8) | dilationW,
                    Pack16(padTop, padLeft, "begin pads"), outH, outW, ConvActPack(lgN, activation));
                return;
            }
            var gemm = Use1x1Kernel && Conv2D1x1Applies(kH, kW, stride, strideW, padTop, padLeft, padBottom, padRight, inH, inW, outH, outW)
                ? (_implicitGemm1x1Kernel ??= _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int, int, int, int, int, int, int, int>(Conv2D1x1GemmImpl, LargeSpec))
                : (_implicitGemmKernel ??= _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int, int, int, int, int, int, int, int>(Conv2DImplicitGemmImpl, LargeSpec));
            int numTilesM = (outC + RbTile - 1) / RbTile;
            int numTilesN = (gemmN + RbTile - 1) / RbTile;
            var cfg = new KernelConfig(
                new Index2D(numTilesM * numTilesN, batch),
                new Index2D(RbBlock * RbBlock, 1));
            gemm(cfg, input, weight, bias, output,
                inC, inH, inW, outC, Pack16(kH, kW, "kernel size"),
                (stride << 24) | (strideW << 16) | (dilationH << 8) | dilationW,
                Pack16(padTop, padLeft, "begin pads"), outH, outW, ConvActPack(numTilesN, activation));
            return;
        }

        try
        {
            if (TryWebGLChunked(input, weight, bias, output, totalOutputElements, inC, inH, inW, outC, kH, kW, stride, strideW, padTop, padLeft, outH, outW,
                dilationH, dilationW, activation)) return;
            Conv2dKernel(totalOutputElements, input, weight, bias, output,
                inC, inH, inW, outC, Pack16(kH, kW, "kernel size"), Pack16(stride, strideW, "stride"), Pack16(padTop, padLeft, "begin pads"),
                outH, ConvActPack(outW, activation), Pack16(dilationH, dilationW, "dilation"));
        }
        catch (global::ILGPU.Runtime.OpenCL.CLException clEx)
        {
            throw new InvalidOperationException(
                $"[Conv2DKernel.ForwardPadded call #{_convCallCount} {_accelerator.AcceleratorType}] "
                + $"OpenCL {clEx.Error} (CLError) at "
                + $"input=[{inC},{inH},{inW}] outC={outC} k={kH}x{kW} stride={stride} pads=[{padTop},{padLeft},{padBottom},{padRight}] "
                + $"totalOutput={totalOutputElements}", clEx);
        }
    }

    /// <summary>fp16-weight Conv2D NCHW (asymmetric ONNX pads). T=Half wrapper over
    /// <see cref="ForwardPaddedLowPWeight{T}"/> (callers unchanged).</summary>
    public void ForwardPaddedHalfWeight(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<global::ILGPU.Half, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW,
        int outC, int kH, int kW,
        int stride, int padTop, int padLeft, int padBottom, int padRight,
        int dilationH = 1, int dilationW = 1)
        => ForwardPaddedLowPWeight(input, weight, bias, output, inC, inH, inW, outC, kH, kW,
            stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW);

    /// <summary>Conv2D NCHW (asymmetric ONNX pads) with NATIVE low-precision weights (<typeparamref name="T"/>
    /// = ILGPU.Half / BFloat16 / Float8E*). Identical to <see cref="ForwardPadded"/> but the weight stays
    /// native in GPU memory (no f32 temp); each weight is converted to float in-register via PrecisionConvert,
    /// fp32/fp64 accumulate.</summary>
    public void ForwardPaddedLowPWeight<T>(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<T, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW,
        int outC, int kH, int kW,
        int stride, int padTop, int padLeft, int padBottom, int padRight,
        int dilationH = 1, int dilationW = 1, int batch = 1, int strideW = 0)
        where T : unmanaged, INumber<T>
    {
        var kernel = GetConv2DLowPWeightKernel<T>();
        if (strideW <= 0) strideW = stride;
        int effKH = dilationH * (kH - 1) + 1;
        int effKW = dilationW * (kW - 1) + 1;
        int outH = (inH + padTop + padBottom - effKH) / stride + 1;
        int outW = (inW + padLeft + padRight - effKW) / strideW + 1;
        if (outH <= 0 || outW <= 0)
            throw new InvalidOperationException(
                $"Conv2D(low-p) output dims invalid: outH={outH}, outW={outW} (inH={inH}, inW={inW}, kH={kH}, kW={kW}, " +
                $"stride={stride}, pads=[{padTop},{padLeft},{padBottom},{padRight}], dilation={dilationH}x{dilationW}).");
        if (batch < 1) batch = 1;
        int totalOutputElements = batch * outC * outH * outW;
        _convCallCount++;
        if (output.Length < totalOutputElements)
            throw new InvalidOperationException(
                $"Conv2D(low-p) NCHW output buffer too small: output.Length={output.Length} < {totalOutputElements} elements.");
        if (TryWebGLChunked(input, weight, bias, output, totalOutputElements, inC, inH, inW, outC, kH, kW, stride, strideW, padTop, padLeft, outH, outW,
            dilationH, dilationW, ActNone)) return;
        kernel(totalOutputElements, input, weight, bias, output,
            inC, inH, inW, outC, Pack16(kH, kW, "kernel size"), Pack16(stride, strideW, "stride"), Pack16(padTop, padLeft, "begin pads"),
            outH, outW, Pack16(dilationH, dilationW, "dilation"));
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int> GetConv2DLowPWeightKernel<T>()
        where T : unmanaged, INumber<T>
    {
        if (!_conv2dLowPWeightKernels.TryGetValue(typeof(T), out var k))
            _conv2dLowPWeightKernels[typeof(T)] = k = _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                int, int, int, int, int, int, int, int, int, int>(Conv2DLowPWeightImpl<T>);
        return (Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int, int, int, int, int, int, int, int>)k;
    }

    /// <summary>fp16-weight Conv2D NCHW (symmetric padding). See <see cref="Forward"/>.</summary>
    public void ForwardHalfWeight(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<global::ILGPU.Half, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW,
        int outC, int kH, int kW,
        int stride = 1, int padding = 0,
        int dilationH = 1, int dilationW = 1)
        => ForwardPaddedHalfWeight(input, weight, bias, output, inC, inH, inW, outC, kH, kW,
            stride, padding, padding, padding, padding, dilationH, dilationW);

    /// <summary>
    /// Depthwise Conv2D NCHW: each input channel convolved independently.
    /// Weight: [C, 1, kH, kW]. Bias: [C].
    /// </summary>
    private static void DepthwiseConv2DImpl(
        Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int kHW,
        int strideHW, int padTL, int outH, int outW, int dilHW)
    {
        int act = outW >> 24; outW &= 0xFFFFFF;   // the activation rides in the top byte (ConvActPack)
        // Kernel size + begin pads + dilations packed (Pack16). BATCH-aware: idx spans batch*C*outH*outW (this
        // kernel used to compute image 0 only).
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = dilHW >> 16, dilationW = dilHW & 0xFFFF;
        int strideH = strideHW >> 16, strideW = strideHW & 0xFFFF;
        int ox = idx % outW;
        int rem = idx / outW;
        int oy = rem % outH;
        int bc = rem / outH;          // b * C + c
        int c = bc % C;

        float sum = bias[c];

        int inBase = bc * inH * inW;
        int wBase = c * kH * kW;
        for (int ky = 0; ky < kH; ky++)
        {
            int iy = oy * strideH + ky * dilationH - padTop;
            if (iy < 0 || iy >= inH) continue;

            for (int kx = 0; kx < kW; kx++)
            {
                int ix = ox * strideW + kx * dilationW - padLeft;
                if (ix < 0 || ix >= inW) continue;

                sum = float.MultiplyAddEstimate(input[inBase + iy * inW + ix], weight[wBase + ky * kW + kx], sum);
            }
        }

        output[idx] = ConvAct(sum, act);
    }

    public void ForwardDepthwise(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW,
        int kH, int kW,
        int stride = 1, int padding = 0,
        int dilationH = 1, int dilationW = 1)
        => ForwardDepthwisePadded(input, weight, bias, output, C, inH, inW, kH, kW,
            stride, padding, padding, padding, padding, dilationH, dilationW);

    /// <summary>Depthwise Conv2D NCHW with explicit asymmetric ONNX pads [top,left,bottom,right].</summary>
    public void ForwardDepthwisePadded(
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int kH, int kW,
        int stride, int padTop, int padLeft, int padBottom, int padRight,
        int dilationH = 1, int dilationW = 1, int batch = 1, int strideW = 0, int activation = ActNone)
    {
        if (batch < 1) batch = 1;
        if (strideW <= 0) strideW = stride;   // `stride` is the H stride; W defaults to it (square)
        int effKH = dilationH * (kH - 1) + 1;
        int effKW = dilationW * (kW - 1) + 1;
        int outH = (inH + padTop + padBottom - effKH) / stride + 1;
        int outW = (inW + padLeft + padRight - effKW) / strideW + 1;
        if (outH <= 0 || outW <= 0)
            throw new InvalidOperationException(
                $"DepthwiseConv2D output dimensions are invalid: outH={outH}, outW={outW} " +
                $"(C={C}, inH={inH}, inW={inW}, kH={kH}, kW={kW}, stride={stride}, pads=[{padTop},{padLeft},{padBottom},{padRight}], dilation={dilationH}x{dilationW}). " +
                $"This usually means SAME padding was not applied correctly.");
        long needed = (long)batch * C * outH * outW;
        if (output.Length < needed)
            throw new InvalidOperationException(
                $"DepthwiseConv2D NCHW output buffer too small: output.Length={output.Length} but kernel will write {needed} elements " +
                $"(C={C} outH={outH} outW={outW}, inH={inH} inW={inW} kH={kH} kW={kW} stride={stride} pads=[{padTop},{padLeft},{padBottom},{padRight}] dilation={dilationH}x{dilationW}). " +
                $"Upstream shape inference allocated wrong size.");

        DepthwiseKernel((int)needed, input, weight, bias, output,
            C, inH, inW, Pack16(kH, kW, "kernel size"), Pack16(stride, strideW, "stride"), Pack16(padTop, padLeft, "begin pads"),
            outH, ConvActPack(outW, activation), Pack16(dilationH, dilationW, "dilation"));
    }

    // ═══ NHWC Variants (TFLite native layout) ═══

    /// <summary>
    /// Conv2D NHWC: input [N,H,W,inC], weight [outC,kH,kW,inC], output [N,outH,outW,outC].
    /// </summary>
    private static void Conv2DNHWCImpl(
        Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kHW,
        int strideHW, int padTL, int outH, int outW, int dilHW)
    {
        // NHWC output: [b, oy, ox, oc] indexing. Kernel size + begin pads + dilations packed (Pack16). BATCH-aware
        // (this kernel used to compute image 0 only).
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = dilHW >> 16, dilationW = dilHW & 0xFFFF;
        int strideH = strideHW >> 16, strideW = strideHW & 0xFFFF;
        int oc = idx % outC;
        int rem = idx / outC;
        int ox = rem % outW;
        int rem3 = rem / outW;
        int oy = rem3 % outH;
        int b = rem3 / outH;
        int inBatchBase = b * inH * inW * inC;

        float sum = bias[oc];

        for (int ic = 0; ic < inC; ic++)
            for (int ky = 0; ky < kH; ky++)
            {
                int iy = oy * strideH + ky * dilationH - padTop;
                if (iy < 0 || iy >= inH) continue;
                for (int kx = 0; kx < kW; kx++)
                {
                    int ix = ox * strideW + kx * dilationW - padLeft;
                    if (ix < 0 || ix >= inW) continue;
                    sum = float.MultiplyAddEstimate(input[inBatchBase + (iy * inW + ix) * inC + ic], weight[((oc * kH + ky) * kW + kx) * inC + ic], sum);
                }
            }

        output[idx] = sum;
    }

    public void ForwardNHWC(
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kH, int kW, int stride = 1, int padding = 0,
        int dilationH = 1, int dilationW = 1)
        => ForwardNHWCPadded(input, weight, bias, output, inC, inH, inW, outC, kH, kW,
            stride, padding, padding, padding, padding, dilationH, dilationW);

    /// <summary>Conv2D NHWC with explicit asymmetric ONNX pads [top,left,bottom,right].</summary>
    public void ForwardNHWCPadded(
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW, int outC, int kH, int kW,
        int stride, int padTop, int padLeft, int padBottom, int padRight,
        int dilationH = 1, int dilationW = 1, int batch = 1, int strideW = 0)
    {
        if (batch < 1) batch = 1;
        if (strideW <= 0) strideW = stride;   // `stride` is the H stride; W defaults to it (square)
        int effKH = dilationH * (kH - 1) + 1;
        int effKW = dilationW * (kW - 1) + 1;
        int outH = (inH + padTop + padBottom - effKH) / stride + 1;
        int outW = (inW + padLeft + padRight - effKW) / strideW + 1;
        if (outH <= 0 || outW <= 0)
            throw new InvalidOperationException(
                $"Conv2D NHWC output dimensions are invalid: outH={outH}, outW={outW} " +
                $"(inC={inC}, inH={inH}, inW={inW}, outC={outC}, kH={kH}, kW={kW}, stride={stride}, pads=[{padTop},{padLeft},{padBottom},{padRight}], dilation={dilationH}x{dilationW}). " +
                $"This usually means SAME padding was not applied correctly.");
        long needed = (long)batch * outH * outW * outC;
        if (output.Length < needed)
            throw new InvalidOperationException(
                $"Conv2D NHWC output buffer too small: output.Length={output.Length} but kernel will write {needed} elements " +
                $"(outH={outH} outW={outW} outC={outC}, inC={inC} inH={inH} inW={inW} kH={kH} kW={kW} stride={stride} pads=[{padTop},{padLeft},{padBottom},{padRight}] dilation={dilationH}x{dilationW}). " +
                $"Upstream shape inference allocated wrong size.");
        if (TryWebGLChunked(input, weight, bias, output, (int)needed, inC, inH, inW, outC, kH, kW, stride, strideW, padTop, padLeft, outH, outW,
            dilationH, dilationW, ActNone, nhwc: true)) return;
        Conv2dNHWCKernel((int)needed, input, weight, bias, output,
            inC, inH, inW, outC, Pack16(kH, kW, "kernel size"), Pack16(stride, strideW, "stride"), Pack16(padTop, padLeft, "begin pads"),
            outH, outW, Pack16(dilationH, dilationW, "dilation"));
    }

    /// <summary>
    /// Depthwise Conv2D NHWC: input [N,H,W,C], weight [1,kH,kW,C], output [N,outH,outW,C].
    /// </summary>
    private static void DepthwiseConv2DNHWCImpl(
        Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int kHW,
        int strideHW, int padTL, int outH, int outW, int dilHW)
    {
        // Kernel size + begin pads + dilations packed (Pack16). BATCH-aware: [b, oy, ox, c] (this kernel used to
        // compute image 0 only).
        int kH = kHW >> 16, kW = kHW & 0xFFFF;
        int padTop = padTL >> 16, padLeft = padTL & 0xFFFF;
        int dilationH = dilHW >> 16, dilationW = dilHW & 0xFFFF;
        int strideH = strideHW >> 16, strideW = strideHW & 0xFFFF;
        int c = idx % C;
        int rem = idx / C;
        int ox = rem % outW;
        int rem3 = rem / outW;
        int oy = rem3 % outH;
        int b = rem3 / outH;
        int inBatchBase = b * inH * inW * C;

        float sum = bias[c];

        int kernelSize = kH * kW;
        for (int k = 0; k < kernelSize; k++)
        {
            int ky = k / kW;
            int kx = k % kW;
            int iy = oy * strideH + ky * dilationH - padTop;
            if (iy < 0 || iy >= inH) continue;
            int ix = ox * strideW + kx * dilationW - padLeft;
            if (ix < 0 || ix >= inW) continue;

            int inIdx = inBatchBase + (iy * inW + ix) * C + c;
            int wIdx = (ky * kW + kx) * C + c;
            sum = float.MultiplyAddEstimate(input[inIdx], weight[wIdx], sum);
        }

        output[idx] = sum;
    }

    public void ForwardDepthwiseNHWC(
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int kH, int kW, int stride = 1, int padding = 0,
        int dilationH = 1, int dilationW = 1)
        => ForwardDepthwiseNHWCPadded(input, weight, bias, output, C, inH, inW, kH, kW,
            stride, padding, padding, padding, padding, dilationH, dilationW);

    /// <summary>Depthwise Conv2D NHWC with explicit asymmetric ONNX pads [top,left,bottom,right].</summary>
    public void ForwardDepthwiseNHWCPadded(
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int kH, int kW,
        int stride, int padTop, int padLeft, int padBottom, int padRight,
        int dilationH = 1, int dilationW = 1, int batch = 1, int strideW = 0)
    {
        if (batch < 1) batch = 1;
        if (strideW <= 0) strideW = stride;   // `stride` is the H stride; W defaults to it (square)
        int effKH = dilationH * (kH - 1) + 1;
        int effKW = dilationW * (kW - 1) + 1;
        int outH = (inH + padTop + padBottom - effKH) / stride + 1;
        int outW = (inW + padLeft + padRight - effKW) / strideW + 1;
        if (outH <= 0 || outW <= 0)
            throw new InvalidOperationException(
                $"DepthwiseConv2D NHWC output dimensions are invalid: outH={outH}, outW={outW} " +
                $"(C={C}, inH={inH}, inW={inW}, kH={kH}, kW={kW}, stride={stride}, pads=[{padTop},{padLeft},{padBottom},{padRight}], dilation={dilationH}x{dilationW}). " +
                $"This usually means SAME padding was not applied correctly.");
        long needed = (long)batch * outH * outW * C;
        if (output.Length < needed)
            throw new InvalidOperationException(
                $"DepthwiseConv2D NHWC output buffer too small: output.Length={output.Length} but kernel will write {needed} elements " +
                $"(outH={outH} outW={outW} C={C}, inH={inH} inW={inW} kH={kH} kW={kW} stride={stride} pads=[{padTop},{padLeft},{padBottom},{padRight}] dilation={dilationH}x{dilationW}). " +
                $"Upstream shape inference allocated wrong size.");
        DepthwiseNHWCKernel((int)needed, input, weight, bias, output,
            C, inH, inW, Pack16(kH, kW, "kernel size"), Pack16(stride, strideW, "stride"), Pack16(padTop, padLeft, "begin pads"),
            outH, outW, Pack16(dilationH, dilationW, "dilation"));
    }

    // Each kernel loads on its first use. They were all loaded on the first call of any one: MobileNetV2's first run compiled about 30 kernels it never runs
    // (every element-wise kernel for one ReLU, every normalization for one BatchNorm; ColdStart_MobileNetV2_ShaderCompile_SerialVsParallel, 2026-11-25).
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int, int> Conv2dKernel => _conv2dKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int, int>(Conv2DImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int> DepthwiseKernel => _depthwiseKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int>(DepthwiseConv2DImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int, int> Conv2dNHWCKernel => _conv2dNHWCKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int, int>(Conv2DNHWCImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int> DepthwiseNHWCKernel => _depthwiseNHWCKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, int, int, int>(DepthwiseConv2DNHWCImpl);

    public void Dispose()
    {
        DisposeWebGLChunked();
        _splitScratch?.Dispose(); _splitScratch = null;
        _wasmPacked?.Dispose(); _wasmPacked = null;
        _wgU?.Dispose(); _wgU = null; _wgV?.Dispose(); _wgV = null; _wgM?.Dispose(); _wgM = null;
        foreach (var b in _retiredSplitScratch) { try { b.Dispose(); } catch { } }
        _retiredSplitScratch.Clear();
    }

    /// <summary>
    /// The large conv kernel splits K when its grid has fewer than this many groups (0 = never): the browser's 12^2 SD convs ran 20 groups, ~1 TFLOP/s on an RTX 2060
    /// (12-11, Lore's eager timestamps; 30 SMs). Browser 32, desktop off (CUDA's SD convs take the tensor cores). Settable (A/B). Another sum order: not the unsplit bits.
    /// </summary>
    public static int LargeSplitKBelowGroups = OperatingSystem.IsBrowser() ? 32 : 0;
    /// <summary>The groups a split-K large conv aims for (the split count is ceil(this / groups), at most a split per 8 K tiles).</summary>
    public static int LargeSplitKTargetGroups = 96;
    /// <summary>Large convs that ran split-K (tests).</summary>
    public long LargeSplitKCalls { get; private set; }
    private MemoryBuffer1D<float, Stride1D.Dense>? _splitScratch;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredSplitScratch = new();
    private Action<KernelConfig,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int, int, int, int, int, int>? _implicitGemmLargeSplitKKernel, _implicitGemmLarge3x3SplitKKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _splitKReduce;

    // y[i] = act(sum over s of P[s * total + i] + bias[oc]) in split order (deterministic): i over [batch][outC][N], the partials [S][batch][outC][N]
    private static void ConvSplitKReduceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> P, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> y,
        int total, int outCN, int N, int S, int act)
    {
        float acc = P[i];
        for (int s = 1; s < S; s++) acc += P[(long)s * total + i];
        int oc = (i % outCN) / N;
        y[i] = ConvAct(acc + bias[oc], act);
    }
}
