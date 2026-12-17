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

    private bool TryWasmPacked(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output, int batch, WasmConvShape c)
    {
        if (c.StrideW != 1 || !(WasmConvPacked ?? PackedApplies(c.InC, c.KH, c.KW, c.OutC, c.OutH, c.OutW))) return false;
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
        _wasmPack ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>(WasmPackImpl);
        _wasmPackedConv ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PackedConvShape>(WasmPackedConvImpl);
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
                _wasmPack(((rows - 1) * c.StrideH + span) * c.InC, input, packed, p);
                _wasmPackedConv(rows * blocks * ((c.OutC + PackedChannels - 1) / PackedChannels), packed, weight, bias, output, p);
            }
        return true;
    }

    /// <summary>One thread per row of one channel: zeros, the part inside the image, zeros.</summary>
    private static void WasmPackImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> packed, PackedConvShape p)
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
        for (int x = from; x < to; x++) packed[o + x] = input[a + x];
        for (int x = to; x < p.RowLength; x++) packed[o + x] = 0f;
    }

    private static void WasmPackedConvImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> packed, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output, PackedConvShape p)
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
        StoreRow(output, o, cols, a0, a1, a2, a3, a4, a5, a6, a7);
        if (channels > 1) StoreRow(output, o + plane, cols, b0, b1, b2, b3, b4, b5, b6, b7);
        if (channels > 2) StoreRow(output, o + 2 * plane, cols, c0, c1, c2, c3, c4, c5, c6, c7);
        if (channels > 3) StoreRow(output, o + 3 * plane, cols, d0, d1, d2, d3, d4, d5, d6, d7);
        for (int q = 0; q < channels; q++)
        {
            float b = bias[oc + q];
            for (int j = 0; j < cols; j++) output[o + q * plane + j] = ConvAct(output[o + q * plane + j] + b, p.Act);
        }
    }

    private static void StoreRow(ArrayView1D<float, Stride1D.Dense> output, int o, int cols, float c0, float c1, float c2, float c3, float c4, float c5, float c6, float c7)
    {
        output[o] = c0;
        if (cols > 1) output[o + 1] = c1;
        if (cols > 2) output[o + 2] = c2;
        if (cols > 3) output[o + 3] = c3;
        if (cols > 4) output[o + 4] = c4;
        if (cols > 5) output[o + 5] = c5;
        if (cols > 6) output[o + 6] = c6;
        if (cols > 7) output[o + 7] = c7;
    }
}
