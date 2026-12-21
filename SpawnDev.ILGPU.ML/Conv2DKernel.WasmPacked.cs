using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// Wasm's convolution for a horizontal stride of 1 (Conv2DKernel.Wasm.cs has the others). First a copy of the input with its padding, the rows of all channels of one
/// image row next to each other (as planes they lie a power of two apart and compete for the same cache sets). Then one thread per 8 neighbouring outputs of 4 output
/// channels: every input value is fetched once for the four, no output is at an edge, and all taps are ONE loop, which is what ILGPU (5.4.82) needs to keep the 32 sums
/// in vector registers. The image is done in strips, so the copy stays small.
/// </summary>
public partial class Conv2DKernel
{
    private const int PackedCols = 8, PackedChannels = 4;

    /// <summary>A/B and tests: every horizontal stride of 1 takes this route (true) or none does (false); null: <see cref="PackedApplies"/> decides.</summary>
    internal static bool? WasmConvPacked { get; set; }
    /// <summary>
    /// Enough output channels to share the copy among, and enough work to pay for it. MEASURED 2026-12-17 (12 threads, 3x3), without the copy -> with it: 64 -> 64 channels at
    /// 128x128 (604M products) 33 -> 20 ms, 256 -> 256 at 32x32 57 -> 37, 128 -> 64 at 512x512 1183 -> 415; but 16 -> 32 at 128x128 5x5 (210M) 10 -> 11 at best, 64 -> 64 at 32x32 (38M)
    /// 4 -> 7, and 128 -> 4 at 512x512 88 -> 133.
    /// </summary>
    internal static bool PackedApplies(int inC, int kH, int kW, int outC, int outH, int outW) => outC >= 8 && (long)inC * kH * kW * outC * outH * outW >= 300_000_000;
    /// <summary>The copy's size limit, in floats; a strip has at least one output row (tests: a small one forces strips). Few large strips: the Wasm
    /// backend copies a bound buffer, all of it, into its linear memory unless the previous launch left it at the same place, so a strip can cost a copy of the whole input (2026-12-17, 128 -> 64 channels at 512x512:
    /// strips of 4M floats 731 ms, 16M 492, 64M 362).</summary>
    internal static long WasmConvPackFloats { get; set; } = 16L << 20;
    private MemoryBuffer1D<float, Stride1D.Dense>? _wasmPacked;

    private struct PackedConvShape
    {
        public int InC, InH, InW, OutC, KH, KW, StrideH, PadTop, PadLeft, OutH, OutW, DilationH, DilationW, Act, RowLength, InBase, OutBase, FirstRow, Rows;
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>? _wasmPack;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>? _wasmPackedConv;
    private Action<Index1D, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>? _wasmPackHalf;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, PackedConvShape>? _wasmPackedConvHalf;
    private Action<Index1D, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _wasmWidenHalf;
    private MemoryBuffer1D<float, Stride1D.Dense>? _wasmHalfWeights;

    /// <summary>Tests: how many convolutions took <see cref="TryWasmPackedHalf"/> or <see cref="TryWasmPackedHalfWeight"/>.</summary>
    internal static int WasmPackedHalfCount;

    /// <summary>
    /// fp16 activations, fp16 weights (the precision-aware path SD-Turbo's VAE and UNet run): the packed kernel, reading the input through its padded copy
    /// (widened there) and the weights from a once-per-call fp32 copy of this convolution's weights only (a resident fp32 copy of a 2.5 GB fp16 model does not fit
    /// Wasm's 4 GB), summing in fp32 and storing fp16 with the bias added before the rounding. MEASURED 2026-12-21 (run 249, before): SD-Turbo 256x256 on Wasm,
    /// these convolutions took the implicit GEMM with emulated 256-thread groups, ~1.4 GFLOP/s, 293 of the picture's 303 s.
    /// </summary>
    internal bool TryWasmPackedHalf(ArrayView1D<global::ILGPU.Half, Stride1D.Dense> input, ArrayView1D<global::ILGPU.Half, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<global::ILGPU.Half, Stride1D.Dense> output, int inC, int inH, int inW, int outC, int kH, int kW, int stride, int strideW, int padTop, int padLeft,
        int outH, int outW, int dilationH, int dilationW)
    {
        if (!Kernels.WasmGemm.Applies(_accelerator) || strideW != 1 || !(WasmConvPacked ?? PackedApplies(inC, kH, kW, outC, outH, outW))) return false;
        if (WidenHalfWeights(weight, (long)outC * inC * kH * kW) is not { } wide) return false;
        var c = new WasmConvShape
        {
            InC = inC, InH = inH, InW = inW, OutC = outC, KH = kH, KW = kW, StrideH = stride, StrideW = strideW, PadTop = padTop, PadLeft = padLeft, OutH = outH, OutW = outW,
            DilationH = dilationH, DilationW = dilationW, Act = ActNone,
        };
        _wasmPackHalf ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>(WasmPackImpl<global::ILGPU.Half>);
        _wasmPackedConvHalf ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, PackedConvShape>(WasmPackedConvImpl<global::ILGPU.Half>);
        if (!RunPacked(input, wide, bias, output, 1, c, _wasmPackHalf, _wasmPackedConvHalf)) return false;
        Interlocked.Increment(ref WasmPackedHalfCount);
        return true;
    }

    /// <summary>
    /// fp32 activations, fp16 weights (the path SD-Turbo's VAE and UNet actually take: Operators ConvOperator, w.IsHalf -> Conv2DGemm.Run&lt;float&gt; elsewhere): this
    /// convolution's weights widened once into the scratch, then the fp32 packed kernel unchanged. Run 250: the fp16-activation route alone left the picture at 304 s.
    /// </summary>
    internal bool TryWasmPackedHalfWeight(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<global::ILGPU.Half, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output, int batch, int inC, int inH, int inW, int outC, int kH, int kW, int stride, int strideW, int padTop, int padLeft,
        int outH, int outW, int dilationH, int dilationW)
    {
        if (!Kernels.WasmGemm.Applies(_accelerator) || strideW != 1 || !(WasmConvPacked ?? PackedApplies(inC, kH, kW, outC, outH, outW))) return false;
        if (WidenHalfWeights(weight, (long)outC * inC * kH * kW) is not { } wide) return false;
        var c = new WasmConvShape
        {
            InC = inC, InH = inH, InW = inW, OutC = outC, KH = kH, KW = kW, StrideH = stride, StrideW = strideW, PadTop = padTop, PadLeft = padLeft, OutH = outH, OutW = outW,
            DilationH = dilationH, DilationW = dilationW, Act = ActNone,
        };
        if (!TryWasmPacked(input, wide, bias, output, batch, c)) return false;
        Interlocked.Increment(ref WasmPackedHalfCount);
        return true;
    }

    /// <summary>The fp16 weights of one convolution widened into the fp32 scratch (grown when a larger one comes); null when it cannot be had now.</summary>
    private ArrayView1D<float, Stride1D.Dense>? WidenHalfWeights(ArrayView1D<global::ILGPU.Half, Stride1D.Dense> weight, long weights)
    {
        if (weight.Length < weights || weights > int.MaxValue / 4) return null;
        if (_wasmHalfWeights == null || _wasmHalfWeights.Length < weights)
        {
            if (Graph.GraphExecutor.SuppressDrains) return null;
            if (_wasmHalfWeights != null) _retiredSplitScratch.Add(_wasmHalfWeights);   // queued work may still read it
            _wasmHalfWeights = _accelerator.Allocate1D<float>(weights);
        }
        var wide = _wasmHalfWeights.View.SubView(0, weights);
        _wasmWidenHalf ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(WasmWidenHalfImpl);
        _wasmWidenHalf((int)weights, weight, wide);
        return wide;
    }

    private static void WasmWidenHalfImpl(Index1D i, ArrayView1D<global::ILGPU.Half, Stride1D.Dense> src, ArrayView1D<float, Stride1D.Dense> dst) => dst[i] = (float)src[i];

    private bool TryWasmPacked(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output, int batch, WasmConvShape c)
    {
        if (c.StrideW != 1 || !(WasmConvPacked ?? PackedApplies(c.InC, c.KH, c.KW, c.OutC, c.OutH, c.OutW))) return false;
        _wasmPack ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>(WasmPackImpl<float>);
        _wasmPackedConv ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>(WasmPackedConvImpl<float>);
        return RunPacked(input, weight, bias, output, batch, c, _wasmPack, _wasmPackedConv);
    }

    /// <summary>The copy in strips, then the convolution of each strip (any input and output element type; the copy and the sums are fp32).</summary>
    private bool RunPacked<TIn, TOut>(ArrayView1D<TIn, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<TOut, Stride1D.Dense> output,
        int batch, WasmConvShape c, Action<Index1D, ArrayView1D<TIn, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape> pack,
        Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<TOut, Stride1D.Dense>, PackedConvShape> conv)
        where TIn : unmanaged, System.Numerics.INumber<TIn> where TOut : unmanaged, System.Numerics.INumber<TOut>
    {
        int blocks = (c.OutW + PackedCols - 1) / PackedCols, span = (c.KH - 1) * c.DilationH + 1;
        int rowLength = (blocks * PackedCols + (c.KW - 1) * c.DilationW + 15) / 16 * 16;   // whole cache lines
        if (rowLength % 128 == 0) rowLength += 16;                                          // not a power of two apart
        long rowFloats = (long)c.InC * rowLength;
        int strip = (int)Math.Clamp((WasmConvPackFloats / rowFloats - span) / c.StrideH + 1, 1, c.OutH);
        long need = ((strip - 1L) * c.StrideH + span) * rowFloats;
        if (need > int.MaxValue / 4) return false;
        if (_wasmPacked == null || _wasmPacked.Length < need)
        {
            if (Graph.GraphExecutor.SuppressDrains) return false;
            if (_wasmPacked != null) _retiredSplitScratch.Add(_wasmPacked);   // queued work may still read it
            _wasmPacked = _accelerator.Allocate1D<float>(need);
        }
        var packed = _wasmPacked.View.SubView(0, need);
        for (int n = 0; n < batch; n++)
            for (int y = 0; y < c.OutH; y += strip)
            {
                int rows = Math.Min(strip, c.OutH - y);
                var p = new PackedConvShape
                {
                    InC = c.InC, InH = c.InH, InW = c.InW, OutC = c.OutC, KH = c.KH, KW = c.KW, StrideH = c.StrideH, PadTop = c.PadTop, PadLeft = c.PadLeft, OutH = c.OutH, OutW = c.OutW,
                    DilationH = c.DilationH, DilationW = c.DilationW, Act = c.Act, RowLength = rowLength, InBase = n * c.InC * c.InH * c.InW, OutBase = n * c.OutC * c.OutH * c.OutW,
                    FirstRow = y, Rows = rows,
                };
                pack(((rows - 1) * c.StrideH + span) * c.InC, input, packed, p);
                conv(rows * blocks * ((c.OutC + PackedChannels - 1) / PackedChannels), packed, weight, bias, output, p);
            }
        return true;
    }

    /// <summary>One thread per row of one channel: zeros, the part inside the image, zeros.</summary>
    private static void WasmPackImpl<TIn>(Index1D i, ArrayView1D<TIn, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> packed, PackedConvShape p)
        where TIn : unmanaged, System.Numerics.INumber<TIn>
    {
        int ii = i, r = ii / p.InC, ic = ii - r * p.InC, y = p.FirstRow * p.StrideH - p.PadTop + r, o = ii * p.RowLength;
        int from = p.RowLength, to = p.RowLength;
        if (y >= 0 && y < p.InH)
        {
            from = IntrinsicMath.Clamp(p.PadLeft, 0, p.RowLength);
            to = IntrinsicMath.Clamp(p.PadLeft + p.InW, from, p.RowLength);
        }
        for (int x = 0; x < from; x++) packed[o + x] = 0f;
        int a = p.InBase + (ic * p.InH + y) * p.InW - p.PadLeft;
        for (int x = from; x < to; x++) packed[o + x] = PrecisionConvert.ConvertToSingle(input[a + x]);
        for (int x = to; x < p.RowLength; x++) packed[o + x] = 0f;
    }

    private static void WasmPackedConvImpl<TOut>(Index1D i, ArrayView1D<float, Stride1D.Dense> packed, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<TOut, Stride1D.Dense> output, PackedConvShape p)
        where TOut : unmanaged, System.Numerics.INumber<TOut>
    {
        // the four channels' weights stay while the thread numbers walk over the strip
        int blocks = (p.OutW + PackedCols - 1) / PackedCols, ii = i, perChannels = p.Rows * blocks;
        int oc = ii / perChannels, rest = ii - oc * perChannels, row = rest / blocks, ox = (rest - row * blocks) * PackedCols;
        oc *= PackedChannels;
        int taps = p.InC * p.KH * p.KW, last = p.OutC - 1;   // a missing channel repeats the last one, and is not stored
        int w0 = oc * taps, w1 = IntrinsicMath.Min(oc + 1, last) * taps, w2 = IntrinsicMath.Min(oc + 2, last) * taps, w3 = IntrinsicMath.Min(oc + 3, last) * taps;
        int rowStep = p.DilationH * p.InC * p.RowLength - p.KW * p.DilationW, planeStep = p.RowLength - p.KH * p.DilationH * p.InC * p.RowLength;
        int a = row * p.StrideH * p.InC * p.RowLength + ox, kx = 0, ky = 0;
        float a0 = 0f; float a1 = 0f; float a2 = 0f; float a3 = 0f; float a4 = 0f; float a5 = 0f; float a6 = 0f; float a7 = 0f;
        float b0 = 0f; float b1 = 0f; float b2 = 0f; float b3 = 0f; float b4 = 0f; float b5 = 0f; float b6 = 0f; float b7 = 0f;
        float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
        float d0 = 0f; float d1 = 0f; float d2 = 0f; float d3 = 0f; float d4 = 0f; float d5 = 0f; float d6 = 0f; float d7 = 0f;
        for (int t = 0; t < taps; t++)
        {
            float u0 = weight[w0 + t], u1 = weight[w1 + t], u2 = weight[w2 + t], u3 = weight[w3 + t];
            // each sum loads for itself: ILGPU joins four neighbouring loads only where no other sum shares them
            a0 = float.MultiplyAddEstimate(packed[a], u0, a0);
            a1 = float.MultiplyAddEstimate(packed[a + 1], u0, a1);
            a2 = float.MultiplyAddEstimate(packed[a + 2], u0, a2);
            a3 = float.MultiplyAddEstimate(packed[a + 3], u0, a3);
            a4 = float.MultiplyAddEstimate(packed[a + 4], u0, a4);
            a5 = float.MultiplyAddEstimate(packed[a + 5], u0, a5);
            a6 = float.MultiplyAddEstimate(packed[a + 6], u0, a6);
            a7 = float.MultiplyAddEstimate(packed[a + 7], u0, a7);
            b0 = float.MultiplyAddEstimate(packed[a], u1, b0);
            b1 = float.MultiplyAddEstimate(packed[a + 1], u1, b1);
            b2 = float.MultiplyAddEstimate(packed[a + 2], u1, b2);
            b3 = float.MultiplyAddEstimate(packed[a + 3], u1, b3);
            b4 = float.MultiplyAddEstimate(packed[a + 4], u1, b4);
            b5 = float.MultiplyAddEstimate(packed[a + 5], u1, b5);
            b6 = float.MultiplyAddEstimate(packed[a + 6], u1, b6);
            b7 = float.MultiplyAddEstimate(packed[a + 7], u1, b7);
            c0 = float.MultiplyAddEstimate(packed[a], u2, c0);
            c1 = float.MultiplyAddEstimate(packed[a + 1], u2, c1);
            c2 = float.MultiplyAddEstimate(packed[a + 2], u2, c2);
            c3 = float.MultiplyAddEstimate(packed[a + 3], u2, c3);
            c4 = float.MultiplyAddEstimate(packed[a + 4], u2, c4);
            c5 = float.MultiplyAddEstimate(packed[a + 5], u2, c5);
            c6 = float.MultiplyAddEstimate(packed[a + 6], u2, c6);
            c7 = float.MultiplyAddEstimate(packed[a + 7], u2, c7);
            d0 = float.MultiplyAddEstimate(packed[a], u3, d0);
            d1 = float.MultiplyAddEstimate(packed[a + 1], u3, d1);
            d2 = float.MultiplyAddEstimate(packed[a + 2], u3, d2);
            d3 = float.MultiplyAddEstimate(packed[a + 3], u3, d3);
            d4 = float.MultiplyAddEstimate(packed[a + 4], u3, d4);
            d5 = float.MultiplyAddEstimate(packed[a + 5], u3, d5);
            d6 = float.MultiplyAddEstimate(packed[a + 6], u3, d6);
            d7 = float.MultiplyAddEstimate(packed[a + 7], u3, d7);
            a += p.DilationW;
            if (++kx == p.KW)
            {
                kx = 0; a += rowStep;
                if (++ky == p.KH) { ky = 0; a += planeStep; }
            }
        }
        int plane = p.OutH * p.OutW, o = p.OutBase + oc * plane + (p.FirstRow + row) * p.OutW + ox, cols = IntrinsicMath.Min(PackedCols, p.OutW - ox), channels = IntrinsicMath.Min(PackedChannels, p.OutC - oc);
        StoreRow(output, o, cols, bias[oc], p.Act, a0, a1, a2, a3, a4, a5, a6, a7);
        if (channels > 1) StoreRow(output, o + plane, cols, bias[oc + 1], p.Act, b0, b1, b2, b3, b4, b5, b6, b7);
        if (channels > 2) StoreRow(output, o + 2 * plane, cols, bias[oc + 2], p.Act, c0, c1, c2, c3, c4, c5, c6, c7);
        if (channels > 3) StoreRow(output, o + 3 * plane, cols, bias[oc + 3], p.Act, d0, d1, d2, d3, d4, d5, d6, d7);
    }

    // the bias and activation on the fp32 sum, then one rounding to the output type (fp32 output: the same bits as the former store, re-read, add)
    private static void StoreRow<TOut>(ArrayView1D<TOut, Stride1D.Dense> output, int o, int cols, float b, int act, float c0, float c1, float c2, float c3, float c4, float c5, float c6, float c7)
        where TOut : unmanaged, System.Numerics.INumber<TOut>
    {
        output[o] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c0 + b, act));
        if (cols > 1) output[o + 1] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c1 + b, act));
        if (cols > 2) output[o + 2] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c2 + b, act));
        if (cols > 3) output[o + 3] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c3 + b, act));
        if (cols > 4) output[o + 4] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c4 + b, act));
        if (cols > 5) output[o + 5] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c5 + b, act));
        if (cols > 6) output[o + 6] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c6 + b, act));
        if (cols > 7) output[o + 7] = PrecisionConvert.ConvertFromSingle<TOut>(ConvAct(c7 + b, act));
    }
}
