using System.Numerics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;
using HV = ArrayView1D<global::ILGPU.Half, Stride1D.Dense>;

/// <summary>
/// The ONNX 2D Conv (NCHW, group 1, fp16 weights) as an implicit GEMM on the library's tiled GEMM (tensor cores on CUDA): the activation is moved to channel-last fp32, a neighbour table of the
/// convolution's taps (padding, stride and dilation resolved in it) lets the GEMM gather its A rows, the weight is permuted to [outC][tap][inC] (a scratch copy per call: a few MB against
/// seconds of work), and the result is written back to NCHW in the caller's precision. The direct per-output-element kernels this replaces ran at about 2.5 % of an RTX 4070's FP32 peak and about 4 % of an RX 590's.
/// Scratch buffers are owned here, sized with headroom and only grown (a buffer replaced while a dispatch is pending in a browser command batch would be a use-after-free, and a graph capture records
/// the buffers it ran on: the retired ones live until <see cref="Dispose"/>; growth is geometric so they never exceed the live ones). They are NOT rented from the graph's pool: a captured
/// dispatch plan must keep pointing at buffers the pool's reclaim cannot free (replay of a plan with a reclaimed scratch fails with "A valid external Instance reference no longer exists").
/// </summary>
public sealed class Conv2DGemm : IDisposable
{
    private readonly Accelerator _acc;
    private readonly SparseKernels _sk;
    private readonly PrecisionConvertKernels _cv;
    private readonly List<IDisposable> _retired = new();
    private MemoryBuffer1D<float, Stride1D.Dense>? _xNhwc, _oNhwc;
    private MemoryBuffer1D<int, Stride1D.Dense>? _table;
    private MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>? _wPerm, _biasHalf;
    private readonly Dictionary<Type, object> _toNhwc = new(), _fromNhwc = new();

    /// <summary>Off switch for comparing against the direct kernels (env <c>CONV_GEMM=0</c>).</summary>
    public static bool Enabled = Environment.GetEnvironmentVariable("CONV_GEMM") != "0";

    /// <summary>Above 0 while a graph capture is recording: the direct kernels run then (see SessionGraphCapture).</summary>
    public static int SuspendCount;

    public Conv2DGemm(Accelerator accelerator)
    {
        _acc = accelerator; _sk = new SparseKernels(accelerator); _cv = new PrecisionConvertKernels(accelerator);
    }

    private MemoryBuffer1D<T, Stride1D.Dense> Grow<T>(ref MemoryBuffer1D<T, Stride1D.Dense>? buf, long count) where T : unmanaged
    {
        if (buf != null && buf.Length >= count) return buf;
        long size = buf == null ? count : Math.Max(count, buf.Length + buf.Length / 2);          // 1.5x: the retired buffers stay below the live one
        if (buf != null) _retired.Add(buf);
        buf = _acc.Allocate1D<T>(size);
        return buf;
    }

    // NCHW (any element type) -> NHWC fp32: one thread per output element (channel fastest: coalesced writes)
    private static void ToNhwcImpl<T>(Index1D idx, ArrayView1D<T, Stride1D.Dense> src, FV dst, int C, int HW) where T : unmanaged, INumber<T>
    {
        int c = idx % C, rest = idx / C, p = rest % HW, b = rest / HW;
        dst[idx] = PrecisionConvert.ConvertToSingle(src[(b * C + c) * HW + p]);
    }
    // NHWC fp32 -> NCHW (any element type): one thread per output element (pixel fastest: coalesced writes)
    private static void FromNhwcImpl<T>(Index1D idx, FV src, ArrayView1D<T, Stride1D.Dense> dst, int C, int HW) where T : unmanaged, INumber<T>
    {
        int p = idx % HW, rest = idx / HW, c = rest % C, b = rest / C;
        dst[idx] = PrecisionConvert.ConvertFromSingle<T>(src[(b * HW + p) * C + c]);
    }

    // nbr[m * 27 + t] = row of the input pixel tap t of output pixel m reads (b * H * W + iy * W + ix), or -1 outside the picture (the row stride of 27 is what SparseKernels.ConvTaps takes)
    private Action<Index1D, IV, int, int, int, int, int, int, int, int, int, int, int>? _tableKernel2;
    private static void Table2Impl(Index1D idx, IV nbr, int inH, int inW, int outH, int outW, int kH, int kW, int strideH, int strideW, int padTop, int padLeft, int dil)
    {
        int taps = kH * kW;
        int t = idx % taps, m = idx / taps;
        int ox = m % outW, rest = m / outW, oy = rest % outH, b = rest / outH;
        int ky = t / kW, kx = t % kW;
        int dilH = dil >> 8, dilW = dil & 0xFF;
        int iy = oy * strideH - padTop + ky * dilH, ix = ox * strideW - padLeft + kx * dilW;
        nbr[m * 27 + t] = (iy >= 0 && iy < inH && ix >= 0 && ix < inW) ? (b * inH + iy) * inW + ix : -1;
    }

    /// <summary>True when this convolution takes a GEMM path in <see cref="SparseKernels.ConvTaps"/> (not its naive loop): 1 to 27 taps, the GEMM's K constraint, sizes inside 32-bit indices.</summary>
    public bool Supports(int batch, int inC, int inH, int inW, int outC, int kH, int kW, int outH, int outW)
    {
        if (!Enabled || SuspendCount > 0) return false;
        int taps = kH * kW;
        if (taps < 1 || taps > 27 || inC < 8 || outC < 8 || (outC & 1) != 0) return false;
        long M = (long)batch * outH * outW, rows = (long)batch * inH * inW;
        if (M * 27 >= int.MaxValue || rows * inC >= int.MaxValue || M * outC >= int.MaxValue || (long)outC * taps * inC >= int.MaxValue) return false;
        return _sk.ConvTapsIsGemm((int)M, taps, inC, outC, rows);
    }

    /// <summary>True when <see cref="RunF32"/> can take this convolution: the same shapes as <see cref="Supports"/> on the portable tiled GEMM (fp32 weights keep their precision, so no tensor cores).</summary>
    public bool SupportsExact(int batch, int inC, int inH, int inW, int outC, int kH, int kW, int outH, int outW)
    {
        if (!Enabled || SuspendCount > 0) return false;
        int taps = kH * kW;
        if (taps < 1 || taps > 27 || inC < 8 || outC < 8 || (outC & 1) != 0) return false;
        long M = (long)batch * outH * outW, rows = (long)batch * inH * inW;
        if (M * 27 >= int.MaxValue || rows * inC >= int.MaxValue || M * outC >= int.MaxValue || (long)outC * taps * inC >= int.MaxValue) return false;
        return _sk.ConvTapsExactOk((int)M, taps, inC, outC, rows);
    }

    /// <summary>
    /// True when <see cref="RunF32TensorCores{T}"/> takes this fp32-weight convolution: CUDA sm_75+ (<see cref="CudaCaps.TuringTensorCores"/>: m16n8k8 kernels on Turing), inC a multiple of the
    /// tensor-core K tile (32: a tile never straddles a tap), and the shapes of <see cref="Supports"/>. Off with <see cref="F32TensorCores"/> = false.
    /// </summary>
    public bool SupportsF32TensorCores(int batch, int inC, int inH, int inW, int outC, int kH, int kW, int outH, int outW)
    {
        if (!Enabled || !F32TensorCores || SuspendCount > 0 || !DiTKernels.EnableTensorCores || !CudaCaps.TuringTensorCores(_acc)) return false;
        int taps = kH * kW;
        if (taps < 1 || taps > 27 || inC % MmaGemm.BK != 0 || outC < 8 || (outC & 1) != 0) return false;
        long M = (long)batch * outH * outW, rows = (long)batch * inH * inW;
        return M * 27 < int.MaxValue && rows * inC < int.MaxValue && M * outC < int.MaxValue && (long)outC * taps * inC < int.MaxValue;
    }

    /// <summary>Off switch for the fp32-weight tensor-core convolution (env <c>CONV_F32_TC=0</c>): A/B runs and tests.</summary>
    public static bool F32TensorCores = Environment.GetEnvironmentVariable("CONV_F32_TC") != "0";

    private MemoryBuffer1D<uint, Stride1D.Dense>? _tcScl;
    private MemoryBuffer1D<float, Stride1D.Dense>? _tcDummy;
    private Action<Index1D, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int, int>? _tcMaxAbs;
    private Action<Index1D, FV, HV, HV, ArrayView1D<uint, Stride1D.Dense>, int, int>? _tcSplit;
    private Action<KernelConfig, ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>? _tcConv;

    // x rounded to fp16 (nearest even) as a float; PTX, so no compiler can fold the round trip away
    private static float R16(float x)
    {
        CudaAsm.Emit("{ .reg .f16 r16t; cvt.rn.f16.f32 r16t, %1; cvt.f32.f16 %0, r16t; }", out float r, x);
        return r;
    }
    // fp32 weight [co][ci][taps] -> fp16 hi / lo [co][taps][ci] of w * Pow2Scale(scl[1]) (max |w| in [2^14, 2^15): both halves in fp16's normal range for
    // every weight within 2^-24 of the largest): hi = fp16(x), lo = fp16(x - hi), x - hi exact in fp32
    private static void SplitScaledImpl(Index1D idx, FV src, HV hi, HV lo, ArrayView1D<uint, Stride1D.Dense> scl, int cin, int taps)
    {
        int ci = idx % cin, t = idx / cin % taps, co = idx / (cin * taps);
        float v = src[((long)co * cin + ci) * taps + t] * MmaAttention.Pow2Scale(scl[1]);
        float h = R16(v);
        hi[idx] = (global::ILGPU.Half)h;
        lo[idx] = (global::ILGPU.Half)(v - h);
    }

    /// <summary>
    /// <see cref="RunF32"/> on the tensor cores (MmaGemm.KernelF16x3Gather, 12-08): the activation as fp16 hi + lo at a power-of-two scale, the fp32 weight as fp16
    /// hi + lo at its own, three MMAs a step and fp32 accumulation: fp32 accuracy (MmaAttention.KernelExact's arithmetic). The SD 1.5 ONNX export's fp32-weight
    /// convolutions ran on the portable direct kernel: its VAE 3.1x slower than the fp16-weight export's tensor-core convs (RTX 4070), its UNet's convs 33% of a call.
    /// Needs <see cref="SupportsF32TensorCores"/>.
    /// </summary>
    /// <summary>Tests / benchmarks: when set, <see cref="RunF32TensorCores{T}"/> synchronizes after each phase and adds its milliseconds here (to NHWC,
    /// table, scales, weight split, GEMM, from NHWC). Null (the default) costs one check a call.</summary>
    internal static Dictionary<string, double>? PhaseMs;
    private long _phaseT;
    private void Phase(string name)
    {
        if (PhaseMs == null) return;
        _acc.Synchronize();
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (name.Length > 0) PhaseMs[name] = PhaseMs.GetValueOrDefault(name) + (now - _phaseT) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _phaseT = now;
    }

    public void RunF32TensorCores<T>(ArrayView1D<T, Stride1D.Dense> x, FV w, FV bias, ArrayView1D<T, Stride1D.Dense> y,
        int batch, int inC, int inH, int inW, int outC, int kH, int kW, int strideH, int strideW, int padTop, int padLeft, int dilH, int dilW, int outH, int outW)
        where T : unmanaged, INumber<T>
    {
        Phase("");
        int taps = kH * kW, inHW = inH * inW, outHW = outH * outW;
        int M = batch * outHW, K = taps * inC;
        long nX = (long)batch * inHW * inC, nO = (long)M * outC, nW = (long)outC * taps * inC;
        var xn = Grow(ref _xNhwc, nX).View.SubView(0, nX); var on = Grow(ref _oNhwc, nO).View.SubView(0, nO);
        var table = Grow(ref _table, (long)M * 27).View.SubView(0, (long)M * 27);
        var hi = Grow(ref _wPerm, nW).View.SubView(0, nW); var lo = Grow(ref _wLo, nW).View.SubView(0, nW);
        _tcScl ??= _acc.Allocate1D<uint>(4);
        _tcDummy ??= _acc.Allocate1D<float>(4);

        ToNhwc<T>(x, xn, inC, inHW, batch * inHW * inC);
        Phase("toNhwc");
        _tableKernel2 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int, int, int, int, int, int, int, int, int, int, int>(Table2Impl);
        _tableKernel2(M * taps, table, inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft, (dilH << 8) | dilW);
        Phase("table");
        _tcMaxAbs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int, int>(MmaAttention.MaxAbs);
        _tcScl.MemSetToZero();
        _tcMaxAbs(MmaAttention.MaxAbsThreads, xn, _tcDummy.View, _tcScl.View, 0, batch * inHW, inC, 0, inC, 0);
        _tcMaxAbs(MmaAttention.MaxAbsThreads, w, _tcDummy.View, _tcScl.View, 1, outC, K, 0, K, 0);
        Phase("scales");
        _tcSplit ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, HV, HV, ArrayView1D<uint, Stride1D.Dense>, int, int>(SplitScaledImpl);
        _tcSplit((int)nW, w, hi, lo, _tcScl.View, inC, taps);
        Phase("split");
        X3Gemm(xn.Cast<float, Trellis2.F4>(), hi.Cast<global::ILGPU.Half, U4>(), lo.Cast<global::ILGPU.Half, U4>(), bias, on, table, M, K, outC, inC);
        Phase("gemm");
        FromNhwc<T>(on, y, outC, outHW, M * outC);
        Phase("fromNhwc");
    }

    /// <summary>True when <see cref="LinearF32TensorCores"/> takes a dense y[M,N] = x[M,K] W + bias: CUDA sm_75+, K a multiple of 32, N even.</summary>
    public bool SupportsLinearF32TensorCores(int M, int K, int N)
        => Enabled && F32TensorCores && SuspendCount == 0 && DiTKernels.EnableTensorCores && CudaCaps.TuringTensorCores(_acc)
           && K % MmaGemm.BK == 0 && N >= 8 && (N & 1) == 0 && (long)M * 27 < int.MaxValue && (long)M * K < int.MaxValue && (long)M * N < int.MaxValue && (long)K * N < int.MaxValue;

    private MemoryBuffer1D<int, Stride1D.Dense>? _rowTable;
    private MemoryBuffer1D<float, Stride1D.Dense>? _partials;
    private Action<KernelConfig, ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>? _tcConvSplit;
    private Action<Index1D, FV, FV, FV, int, int, int>? _reduceSplits;
    /// <summary>Tests: force the K split of the tensor-core GEMM (0 = choose from the SM count, 1 = never split).</summary>
    internal static int ForceKSplits;
    /// <summary>Tests: run the Turing (m16n8k8) kernels on an sm_80+ card too, so their arithmetic is gated where no RTX 20 card is.</summary>
    internal static bool ForceSm75;
    private Action<KernelConfig, ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>? _tcConvSm75;
    private Action<KernelConfig, ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>? _tcConvSplitSm75;
    /// <summary>Tests: whether an sm_80-only GEMM kernel was loaded (a Turing run must load none: its driver JIT rejects their PTX; Lore 12-08, local.13).</summary>
    internal bool LoadedSm80Kernels => _tcConv != null || _tcConvSplit != null || _tcLinear16 != null || _tcLinear32 != null;
    private static void ReduceSplitsImpl(Index1D idx, FV part, FV bias, FV y, int MN, int N, int splits)
    {
        float v = bias[idx % N];
        for (int s = 0; s < splits; s++) v += part[(long)s * MN + idx];      // split order: deterministic
        y[idx] = v;
    }

    // the K split for a tensor-core GEMM of `tiles` output tiles: enough groups for two per SM where the tiles alone are fewer, each split at least
    // 8 K tiles (below that the partials' traffic outweighs the gain); kChunk a multiple of BK
    private (int Splits, int KChunk) KSplit(int tiles, int K)
    {
        int kTiles = (K + MmaGemm.BK - 1) / MmaGemm.BK;
        int want = ForceKSplits > 0 ? ForceKSplits : (tiles >= 2 * _acc.NumMultiprocessors ? 1 : (2 * _acc.NumMultiprocessors + tiles - 1) / tiles);
        int splits = Math.Max(1, Math.Min(want, ForceKSplits > 0 ? kTiles : kTiles / 8));
        int chunk = (kTiles + splits - 1) / splits * MmaGemm.BK;
        return ((K + chunk - 1) / chunk, chunk);
    }

    // C = A W (+ bias) on KernelF16x3Gather, split along K when the tiles are too few (partials in _partials, reduced in split order with the bias)
    private void X3Gemm(ArrayView1D<Trellis2.F4, Stride1D.Dense> a, ArrayView1D<U4, Stride1D.Dense> wh, ArrayView1D<U4, Stride1D.Dense> wl, FV bias, FV c, IV table, int M, int K, int N, int cin)
    {
        int tiles = ((M + MmaGemm.BM - 1) / MmaGemm.BM) * ((N + MmaGemm.BN - 1) / MmaGemm.BN);
        var (splits, kChunk) = KSplit(tiles, K);
        bool sm75 = ForceSm75 || !CudaCaps.TensorCores(_acc);
        if (splits <= 1)
        {
            var k = sm75
                ? (_tcConvSm75 ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF16x3GatherSm75))
                : (_tcConv ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF16x3Gather));
            k(new KernelConfig(tiles, MmaGemm.Threads), a, wh, wl, bias, c, table, _tcScl!.View, M, K, N, cin, 1);
            return;
        }
        long mn = (long)M * N;
        var part = Grow(ref _partials, splits * mn).View;
        var ks = sm75
            ? (_tcConvSplitSm75 ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF16x3GatherSplitKSm75))
            : (_tcConvSplit ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, IV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF16x3GatherSplitK));
        ks(new KernelConfig(tiles * splits, MmaGemm.Threads), a, wh, wl, part, table, _tcScl!.View, M, K, N, cin, kChunk);
        _reduceSplits ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int>(ReduceSplitsImpl);
        _reduceSplits((int)mn, part, bias, c, (int)mn, N, splits);
    }
    private int _rowTableRows;
    private Action<Index1D, IV>? _rowTableKernel;
    private Action<Index1D, FV, HV, HV, ArrayView1D<uint, Stride1D.Dense>, int, int, int>? _tcSplitLinear;
    private static void RowTableImpl(Index1D m, IV nbr) => nbr[(long)m.X * 27] = m.X;
    // w -> fp16 hi / lo [N][K] of w * Pow2Scale(scl[1]); kn != 0: w is [K][N] (ONNX MatMul's), else already [N][K]
    private static void SplitLinearImpl(Index1D idx, FV src, HV hi, HV lo, ArrayView1D<uint, Stride1D.Dense> scl, int K, int N, int kn)
    {
        int k = idx % K, n = idx / K;
        float v = src[kn != 0 ? (long)k * N + n : (long)idx.X] * MmaAttention.Pow2Scale(scl[1]);
        float h = R16(v);
        hi[idx] = (global::ILGPU.Half)h;
        lo[idx] = (global::ILGPU.Half)(v - h);
    }

    /// <summary>
    /// y[M,N] = x[M,K] W + bias on the tensor cores at fp32 accuracy (12-08: the SD 1.5 ONNX UNet's FusedLinear nodes, 23% of a call on the portable kernel
    /// once its attention and convolutions moved): <see cref="RunF32TensorCores{T}"/>'s kernel (MmaGemm.KernelF16x3Gather) as a one-tap gather in which row m
    /// reads row m. <paramref name="weightKN"/>: W is [K, N] (ONNX MatMul / FusedLinear), else [N, K]. No activation: the caller applies it. Needs
    /// <see cref="SupportsLinearF32TensorCores"/>.
    /// </summary>
    public void LinearF32TensorCores(FV x, FV w, bool weightKN, FV bias, FV y, int M, int K, int N)
    {
        if (weightKN && TryLinearF32AsItLies(x, w, bias, y, M, K, N)) return;
        long nW = (long)K * N;
        var hi = Grow(ref _wPerm, nW).View.SubView(0, nW); var lo = Grow(ref _wLo, nW).View.SubView(0, nW);
        _tcScl ??= _acc.Allocate1D<uint>(4);
        _tcDummy ??= _acc.Allocate1D<float>(4);
        if (_rowTable == null || _rowTableRows < M)
        {
            Grow(ref _rowTable, (long)M * 27);
            _rowTableKernel ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV>(RowTableImpl);
            _rowTableKernel(M, _rowTable!.View);
            _rowTableRows = M;
        }
        _tcMaxAbs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int, int>(MmaAttention.MaxAbs);
        _tcScl.MemSetToZero();
        _tcMaxAbs(MmaAttention.MaxAbsThreads, x, _tcDummy.View, _tcScl.View, 0, M, K, 0, K, 0);
        _tcMaxAbs(MmaAttention.MaxAbsThreads, w, _tcDummy.View, _tcScl.View, 1, K, N, 0, N, 0);
        _tcSplitLinear ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, HV, HV, ArrayView1D<uint, Stride1D.Dense>, int, int, int>(SplitLinearImpl);
        _tcSplitLinear((int)nW, w, hi, lo, _tcScl.View, K, N, weightKN ? 1 : 0);
        X3Gemm(x.Cast<float, Trellis2.F4>(), hi.Cast<global::ILGPU.Half, U4>(), lo.Cast<global::ILGPU.Half, U4>(), bias, y, _rowTable!.View, M, K, N, K);
    }

    /// <summary>A/B: false = an fp32 weight is always written out as fp16 hi and lo first (env ML_LINEAR_F32_AS_IT_LIES=0).</summary>
    internal static bool F32AsItLies = Environment.GetEnvironmentVariable("ML_LINEAR_F32_AS_IT_LIES") != "0";
    /// <summary>Products of fp32 weights read as they lie (tests).</summary>
    internal long LinearF32AsItLiesCalls { get; private set; }
    private Action<KernelConfig, ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<Trellis2.F4, Stride1D.Dense>, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>? _tcLinear32, _tcLinear32Sm75;
    private Action<Index1D, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int>? _tcMaxAbsTwo;

    // max|x| [M, K] into scl[0], max|w| [K, N] into scl[1]: one launch
    private static void MaxAbsTwoImpl(Index1D i, FV x, FV w, ArrayView1D<uint, Stride1D.Dense> scl, int M, int K, int N)
    {
        bool second = i >= MmaAttention.MaxAbsThreads; if (second) MmaAttention.MaxAbs(i - MmaAttention.MaxAbsThreads, w, w, scl, 1, K, N, 0, N, 0); else MmaAttention.MaxAbs(i, x, x, scl, 0, M, K, 0, K, 0);
    }

    // the fp32 weight split into fp16 hi and lo while it is staged (MmaGemm.KernelF32x3Linear): the same three products a step, without the launches before that wrote both halves out in another order
    private bool TryLinearF32AsItLies(FV x, FV w, FV bias, FV y, int M, int K, int N)
    {
        IContiguousArrayView xv = x.BaseView, wv = w.BaseView;
        if (!F32AsItLies || M < LinearF16MinRows || (K & 3) != 0 || (N & 7) != 0 || ((xv.IndexInBytes | wv.IndexInBytes) & 15) != 0) return false;
        _tcScl ??= _acc.Allocate1D<uint>(4); _tcScl.MemSetToZero();
        (_tcMaxAbsTwo ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int>(MaxAbsTwoImpl))(2 * MmaAttention.MaxAbsThreads, x, w, _tcScl.View, M, K, N);
        var kernel = ForceSm75 || !CudaCaps.TensorCores(_acc)
            ? (_tcLinear32Sm75 ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<Trellis2.F4, Stride1D.Dense>, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF32x3LinearSm75))
            : (_tcLinear32 ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<Trellis2.F4, Stride1D.Dense>, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF32x3Linear));
        var a = x.SubView(0, (long)M * K).Cast<float, Trellis2.F4>(); var wkn = w.SubView(0, (long)K * N).Cast<float, Trellis2.F4>(); int tiles = (M + MmaGemm.BM - 1) / MmaGemm.BM * ((N + MmaGemm.BN - 1) / MmaGemm.BN); long mn = (long)M * N; var (splits, kChunk) = KSplit(tiles, K);
        if (splits <= 1) kernel(new KernelConfig(tiles, MmaGemm.Threads), a, wkn, bias, y, _tcScl.View, M, K, N, K, 1);
        else
        {
            var part = Grow(ref _partials, splits * mn).View; kernel(new KernelConfig(tiles * splits, MmaGemm.Threads), a, wkn, bias, part, _tcScl.View, M, K, N, kChunk, 0);
            (_reduceSplits ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int>(ReduceSplitsImpl))((int)mn, part, bias, y, (int)mn, N, splits);
        }
        LinearF32AsItLiesCalls++; return true;
    }

    private Action<KernelConfig, ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>? _tcLinear16, _tcLinear16Sm75;
    /// <summary>The fewest rows <see cref="TryLinearF16TensorCores"/> takes: a tile of the tensor-core kernel is 128 rows whether they are there or not. MEASURED 12-23 on an RTX 4070, six shapes of K and N (768 to 4,304):
    /// from 16 rows on every one is at least 1.55 times faster than the fp32 kernel, at 8 rows one is slower (1,152 -> 4,304, 0.80).</summary>
    internal static int LinearF16MinRows { get; set; } = 16;
    /// <summary>Products <see cref="TryLinearF16TensorCores"/> has taken here (tests).</summary>
    internal long LinearF16Calls { get; private set; }

    /// <summary>True when <see cref="TryLinearF16TensorCores"/> takes the product: CUDA sm_75+, K a multiple of 4, N of 8, at least <see cref="LinearF16MinRows"/> rows, views aligned to 16 bytes.</summary>
    public bool SupportsLinearF16TensorCores(FV x, HV w, int M, int K, int N)
    {
        if (!(Enabled && F32TensorCores && SuspendCount == 0 && DiTKernels.EnableTensorCores && CudaCaps.TuringTensorCores(_acc))) return false;
        if (M < LinearF16MinRows || K < MmaGemm.BK || (K & 3) != 0 || N < 8 || (N & 7) != 0 || (long)M * K > int.MaxValue || (long)M * N > int.MaxValue || (long)K * N > int.MaxValue) return false;
        IContiguousArrayView xv = x.BaseView, wv = w.BaseView;
        return (xv.Index & 3) == 0 && (wv.Index & 7) == 0;      // 16-byte loads
    }

    /// <summary>
    /// y[M,N] = x[M,K] W[K,N] + bias on the tensor cores at fp32 accuracy for an fp16 weight, read as MatMul has it (MmaGemm.KernelF16x2Linear: the weight is exact in fp16, so two MMAs a step, and
    /// nothing is prepared but max|x|). False where that does not run (<see cref="SupportsLinearF16TensorCores"/>); the caller keeps its own kernel. 12-22: the F16 vision tower of Qwen4, about 70 GFLOP of these products a block, ran them in fp32.
    /// </summary>
    public bool TryLinearF16TensorCores(FV x, HV w, FV bias, FV y, int M, int K, int N)
    {
        if (!SupportsLinearF16TensorCores(x, w, M, K, N)) return false;
        _tcScl ??= _acc.Allocate1D<uint>(4);
        _tcDummy ??= _acc.Allocate1D<float>(4);
        _tcMaxAbs ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int, int>(MmaAttention.MaxAbs);
        _tcScl.MemSetToZero();
        _tcMaxAbs(MmaAttention.MaxAbsThreads, x, _tcDummy.View, _tcScl.View, 0, M, K, 0, K, 0);
        var kernel = ForceSm75 || !CudaCaps.TensorCores(_acc)
            ? (_tcLinear16Sm75 ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF16x2LinearSm75))
            : (_tcLinear16 ??= _acc.LoadStreamKernel<ArrayView1D<Trellis2.F4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int>(MmaGemm.KernelF16x2Linear));
        var a = x.SubView(0, (long)M * K).Cast<float, Trellis2.F4>(); var wkn = w.SubView(0, (long)K * N).Cast<global::ILGPU.Half, U4>();
        int tiles = (M + MmaGemm.BM - 1) / MmaGemm.BM * ((N + MmaGemm.BN - 1) / MmaGemm.BN); long mn = (long)M * N;
        var (splits, kChunk) = KSplit(tiles, K);
        if (splits <= 1) kernel(new KernelConfig(tiles, MmaGemm.Threads), a, wkn, bias, y, _tcScl.View, M, K, N, K, 1);
        else
        {
            var part = Grow(ref _partials, splits * mn).View;
            kernel(new KernelConfig(tiles * splits, MmaGemm.Threads), a, wkn, bias, part, _tcScl.View, M, K, N, kChunk, 0);
            _reduceSplits ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int>(ReduceSplitsImpl);
            _reduceSplits((int)mn, part, bias, y, (int)mn, N, splits);
        }
        LinearF16Calls++;
        return true;
    }

    // fp32 weight [co][ci][taps] -> two fp16 weights [co][taps][ci]: hi = half(w), lo = half((w - hi) * 2048); hi + lo / 2048 carries 22 bits of the mantissa
    private Action<Index1D, FV, HV, HV, int, int>? _splitKernel;
    private static void SplitImpl(Index1D idx, FV src, HV hi, HV lo, int cin, int taps)
    {
        int ci = idx % cin, t = idx / cin % taps, co = idx / (cin * taps);
        float v = src[((long)co * cin + ci) * taps + t];
        // hi = v rounded to 11 significant bits with integer arithmetic (a float -> half -> float round trip can be folded away by a compiler, and then lo is 0: seen on OpenCL),
        // lo = (v - hi) scaled by 2^11 so it stays out of the fp16 subnormal range; a weight below the fp16 normal range goes entirely into lo
        float hiF = 0f;
        if (MathF.Abs(v) >= 6.2e-5f)
        {
            uint bits = Interop.FloatAsInt(v);
            hiF = Interop.IntAsFloat((bits + 0x0FFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u);
        }
        hi[idx] = PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>(hiF);
        lo[idx] = PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>((v - hiF) * 2048f);
    }
    private MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>? _wLo;
    private MemoryBuffer1D<float, Stride1D.Dense>? _oLo;

    /// <summary>
    /// <see cref="Run{T}"/> for an fp32 weight [outC, inC, kH, kW]: the weight is split into a high and a low fp16 half and the convolution is two GEMMs on the portable tiled kernel
    /// (fp32 activations, fp32 accumulation; the low half is scaled by 2^11 and combined with the high one in the layout change): float precision (about 1e-6 relative), twice the GEMM work, about 6x faster than the direct kernel.
    /// </summary>
    public void RunF32<T>(ArrayView1D<T, Stride1D.Dense> x, FV w, FV bias, ArrayView1D<T, Stride1D.Dense> y,
        int batch, int inC, int inH, int inW, int outC, int kH, int kW, int strideH, int strideW, int padTop, int padLeft, int dilH, int dilW, int outH, int outW)
        where T : unmanaged, INumber<T>
    {
        int taps = kH * kW, inHW = inH * inW, outHW = outH * outW;
        int M = batch * outHW;
        long nX = (long)batch * inHW * inC, nO = (long)M * outC, nW = (long)outC * taps * inC;
        var xn = Grow(ref _xNhwc, nX).View.SubView(0, nX); var on = Grow(ref _oNhwc, nO).View.SubView(0, nO);
        var table = Grow(ref _table, (long)M * 27).View.SubView(0, (long)M * 27);
        var hi = Grow(ref _wPerm, nW).View.SubView(0, nW); var lo = Grow(ref _wLo, nW).View.SubView(0, nW); var onLo = Grow(ref _oLo, nO).View.SubView(0, nO);

        ToNhwc<T>(x, xn, inC, inHW, batch * inHW * inC);
        _tableKernel2 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int, int, int, int, int, int, int, int, int, int, int>(Table2Impl);
        _tableKernel2(M * taps, table, inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft, (dilH << 8) | dilW);
        _splitKernel ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, HV, HV, int, int>(SplitImpl);
        _splitKernel((int)nW, w, hi, lo, inC, taps);
        _sk.ConvTapsExact(xn, table, hi, on, M, inC, outC, taps, false);
        _sk.ConvTapsExact(xn, table, lo, onLo, M, inC, outC, taps, false);
        FromNhwcBias2<T>(on, onLo, y, bias, outC, outHW, M * outC);          // y = hi product + lo product / 2048 + the fp32 bias, in the layout change: full precision
    }

    /// <summary>
    /// y = conv(x, w) + bias, NCHW in <typeparamref name="T"/> (fp32 or fp16) both ways; <paramref name="w"/> is the ONNX weight [outC, inC, kH, kW] in fp16, <paramref name="bias"/> fp32 [outC].
    /// </summary>
    public void Run<T>(ArrayView1D<T, Stride1D.Dense> x, HV w, FV bias, ArrayView1D<T, Stride1D.Dense> y,
        int batch, int inC, int inH, int inW, int outC, int kH, int kW, int strideH, int strideW, int padTop, int padLeft, int dilH, int dilW, int outH, int outW)
        where T : unmanaged, INumber<T>
    {
        int taps = kH * kW, inHW = inH * inW, outHW = outH * outW;
        int M = batch * outHW;
        long nX = (long)batch * inHW * inC, nO = (long)M * outC, nW = (long)outC * taps * inC;
        var xn = Grow(ref _xNhwc, nX).View.SubView(0, nX); var on = Grow(ref _oNhwc, nO).View.SubView(0, nO);
        var table = Grow(ref _table, (long)M * 27).View.SubView(0, (long)M * 27);
        var wp = Grow(ref _wPerm, nW).View.SubView(0, nW); var bh = Grow(ref _biasHalf, outC).View.SubView(0, outC);

        ToNhwc<T>(x, xn, inC, inHW, batch * inHW * inC);
        _tableKernel2 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, IV, int, int, int, int, int, int, int, int, int, int, int>(Table2Impl);
        _tableKernel2(M * taps, table, inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft, (dilH << 8) | dilW);
        _sk.PermuteConvWeight(w, wp, inC, outC, taps);
        _cv.FloatToHalf(bias, bh, outC);
        _sk.ConvTaps(xn, table, wp, bh, on, M, inC, outC, taps);
        FromNhwc<T>(on, y, outC, outHW, M * outC);
    }

    private static void FromNhwcBiasImpl<T>(Index1D idx, FV src, ArrayView1D<T, Stride1D.Dense> dst, FV bias, int C, int HW) where T : unmanaged, INumber<T>
    {
        int p = idx % HW, rest = idx / HW, c = rest % C, b = rest / C;
        dst[idx] = PrecisionConvert.ConvertFromSingle<T>(src[(b * HW + p) * C + c] + bias[c]);
    }
    private static void FromNhwcBias2Impl<T>(Index1D idx, FV hi, FV lo, ArrayView1D<T, Stride1D.Dense> dst, FV bias, int C, int HW) where T : unmanaged, INumber<T>
    {
        int p = idx % HW, rest = idx / HW, c = rest % C, b = rest / C;
        int s = (b * HW + p) * C + c;
        dst[idx] = PrecisionConvert.ConvertFromSingle<T>(hi[s] + lo[s] * (1f / 2048f) + bias[c]);
    }
    private readonly Dictionary<Type, object> _fromNhwcBias2 = new();
    private void FromNhwcBias2<T>(FV hi, FV lo, ArrayView1D<T, Stride1D.Dense> dst, FV bias, int C, int HW, int count) where T : unmanaged, INumber<T>
    {
        if (!_fromNhwcBias2.TryGetValue(typeof(T), out var k))
            _fromNhwcBias2[typeof(T)] = k = _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, ArrayView1D<T, Stride1D.Dense>, FV, int, int>(FromNhwcBias2Impl<T>);
        ((Action<Index1D, FV, FV, ArrayView1D<T, Stride1D.Dense>, FV, int, int>)k)(count, hi, lo, dst, bias, C, HW);
    }
    private readonly Dictionary<Type, object> _fromNhwcBias = new();
    private void FromNhwcBias<T>(FV src, ArrayView1D<T, Stride1D.Dense> dst, FV bias, int C, int HW, int count) where T : unmanaged, INumber<T>
    {
        if (!_fromNhwcBias.TryGetValue(typeof(T), out var k))
            _fromNhwcBias[typeof(T)] = k = _acc.LoadAutoGroupedStreamKernel<Index1D, FV, ArrayView1D<T, Stride1D.Dense>, FV, int, int>(FromNhwcBiasImpl<T>);
        ((Action<Index1D, FV, ArrayView1D<T, Stride1D.Dense>, FV, int, int>)k)(count, src, dst, bias, C, HW);
    }

    private void ToNhwc<T>(ArrayView1D<T, Stride1D.Dense> src, FV dst, int C, int HW, int count) where T : unmanaged, INumber<T>
    {
        if (!_toNhwc.TryGetValue(typeof(T), out var k))
            _toNhwc[typeof(T)] = k = _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, Stride1D.Dense>, FV, int, int>(ToNhwcImpl<T>);
        ((Action<Index1D, ArrayView1D<T, Stride1D.Dense>, FV, int, int>)k)(count, src, dst, C, HW);
    }

    private void FromNhwc<T>(FV src, ArrayView1D<T, Stride1D.Dense> dst, int C, int HW, int count) where T : unmanaged, INumber<T>
    {
        if (!_fromNhwc.TryGetValue(typeof(T), out var k))
            _fromNhwc[typeof(T)] = k = _acc.LoadAutoGroupedStreamKernel<Index1D, FV, ArrayView1D<T, Stride1D.Dense>, int, int>(FromNhwcImpl<T>);
        ((Action<Index1D, FV, ArrayView1D<T, Stride1D.Dense>, int, int>)k)(count, src, dst, C, HW);
    }

    /// <summary>Frees the buffers kept between calls (channels-last copies, split weights, partial sums, the row table); the next call that needs one allocates again. Only when every launch issued so far has finished.
    /// Returns the bytes freed.</summary>
    public long ReleaseScratch()
    {
        long freed = 0;
        void Free<T>(ref MemoryBuffer1D<T, Stride1D.Dense>? b) where T : unmanaged { if (b == null) return; freed += b.LengthInBytes; b.Dispose(); b = null; }
        Free(ref _xNhwc); Free(ref _oNhwc); Free(ref _oLo); Free(ref _wPerm); Free(ref _wLo); Free(ref _partials); Free(ref _table); Free(ref _rowTable); _rowTableRows = 0;
        foreach (var r in _retired) { if (r is MemoryBuffer b) freed += b.LengthInBytes; r.Dispose(); }
        _retired.Clear();
        return freed;
    }

    public void Dispose()
    {
        foreach (var r in _retired) r.Dispose();
        _retired.Clear();
        _xNhwc?.Dispose(); _oNhwc?.Dispose(); _table?.Dispose(); _wPerm?.Dispose(); _biasHalf?.Dispose(); _wLo?.Dispose(); _oLo?.Dispose(); _tcScl?.Dispose(); _tcDummy?.Dispose(); _rowTable?.Dispose(); _partials?.Dispose();
        _tcScl = null; _tcDummy = null; _rowTable = null; _partials = null; _rowTableRows = 0;
        _xNhwc = _oNhwc = null; _table = null; _wPerm = _biasHalf = _wLo = null; _oLo = null;
        _sk.Dispose();
    }
}
