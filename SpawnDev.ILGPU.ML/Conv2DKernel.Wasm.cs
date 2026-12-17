using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// The NCHW convolution for Wasm, where a "thread" is a call on a CPU worker (as Kernels.WasmGemm): one thread per 16 neighbouring outputs of a row, each weight
/// read once for all 16. No groups: the tiled kernels Wasm ran before share tiles among 256-thread groups, which it has to emulate.
/// </summary>
public partial class Conv2DKernel
{
    private const int WasmCols = 8;

    /// <summary>
    /// Which convolutions take it: large images, few weights an output. MEASURED 2026-12-17 (12 threads, Chrome, 3x3 unless noted), tiled kernel -> this one: 32 -> 32 channels
    /// at 256x256 323 -> 75 ms, 16 -> 32 at 128x128 5x5 197 -> 70, 64 -> 64 at 128x128 149 -> 131; but 256 -> 256 at 32x32 96 -> 347 and 256 -> 512 at 32x32 1x1 36 -> 76:
    /// there the tiled kernels' packed tiles (and Winograd) win over walking hundreds of small channel planes.
    /// </summary>
    internal static bool WasmConvApplies(int inC, int kH, int kW, int outH, int outW) => (long)outH * outW >= 128 * 128 && (long)inC * kH * kW <= 64 * 9;

    /// <summary>Tests: every NCHW convolution on Wasm takes it.</summary>
    internal static bool ForceWasmConv { get; set; }

    private struct WasmConvShape
    {
        public int InC, InH, InW, OutC, KH, KW, StrideH, StrideW, PadTop, PadLeft, OutH, OutW, DilationH, DilationW, Act;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, WasmConvShape>? _wasmConv;

    private bool TryWasm(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output,
        int batch, int inC, int inH, int inW, int outC, int kH, int kW, int strideH, int strideW, int padTop, int padLeft, int outH, int outW, int dilationH, int dilationW, int activation)
    {
        if (!Kernels.WasmGemm.Applies(_accelerator) || !(ForceWasmConv || WasmConvApplies(inC, kH, kW, outH, outW))) return false;
        _wasmConv ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, WasmConvShape>(WasmConvImpl);
        _wasmConv(batch * outC * outH * ((outW + WasmCols - 1) / WasmCols), input, weight, bias, output, new WasmConvShape
        {
            InC = inC, InH = inH, InW = inW, OutC = outC, KH = kH, KW = kW, StrideH = strideH, StrideW = strideW, PadTop = padTop, PadLeft = padLeft, OutH = outH, OutW = outW,
            DilationH = dilationH, DilationW = dilationW, Act = activation,
        });
        return true;
    }

    private static void WasmConvImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output, WasmConvShape p)
    {
        int blocks = (p.OutW + WasmCols - 1) / WasmCols, ii = i;
        int row = ii / blocks, ox0 = (ii - row * blocks) * WasmCols;
        int plane = row / p.OutH, oy = row - plane * p.OutH;
        int n = plane / p.OutC, oc = plane - n * p.OutC;

        // the kernel rows that fall inside the input: the same for the whole row of outputs
        int top = oy * p.StrideH - p.PadTop;
        int ky0 = top >= 0 ? 0 : (p.DilationH - 1 - top) / p.DilationH, ky1 = top >= p.InH ? 0 : IntrinsicMath.Min(p.KH, (p.InH - 1 - top) / p.DilationH + 1);
        int in0 = (n * p.InC * p.InH + top) * p.InW, w0 = oc * p.InC * p.KH * p.KW, o = row * p.OutW + ox0;
        float bb = bias[oc];

        int left = ox0 * p.StrideW - p.PadLeft;
        if (ox0 + WasmCols <= p.OutW && left >= 0 && left + (WasmCols - 1) * p.StrideW + (p.KW - 1) * p.DilationW < p.InW)   // no edge within these 16
        {
            if (p.StrideW == 1)   // its own loop: neighbouring loads, which ILGPU joins into vector instructions
            {
                float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
                for (int ic = 0; ic < p.InC; ic++)
                    for (int ky = ky0; ky < ky1; ky++)
                    {
                        int a = in0 + (ic * p.InH + ky * p.DilationH) * p.InW + left, w = w0 + (ic * p.KH + ky) * p.KW;
                        for (int kx = 0; kx < p.KW; kx++)
                        {
                            float t = weight[w + kx];
                            c0 = float.MultiplyAddEstimate(input[a], t, c0);
                            c1 = float.MultiplyAddEstimate(input[a + 1], t, c1);
                            c2 = float.MultiplyAddEstimate(input[a + 2], t, c2);
                            c3 = float.MultiplyAddEstimate(input[a + 3], t, c3);
                            c4 = float.MultiplyAddEstimate(input[a + 4], t, c4);
                            c5 = float.MultiplyAddEstimate(input[a + 5], t, c5);
                            c6 = float.MultiplyAddEstimate(input[a + 6], t, c6);
                            c7 = float.MultiplyAddEstimate(input[a + 7], t, c7);
                            a += p.DilationW;
                        }
                    }
                output[o + 0] = ConvAct(c0 + bb, p.Act);
                output[o + 1] = ConvAct(c1 + bb, p.Act);
                output[o + 2] = ConvAct(c2 + bb, p.Act);
                output[o + 3] = ConvAct(c3 + bb, p.Act);
                output[o + 4] = ConvAct(c4 + bb, p.Act);
                output[o + 5] = ConvAct(c5 + bb, p.Act);
                output[o + 6] = ConvAct(c6 + bb, p.Act);
                output[o + 7] = ConvAct(c7 + bb, p.Act);
            }
            else
            {
                float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
                int s1 = 1 * p.StrideW, s2 = 2 * p.StrideW, s3 = 3 * p.StrideW, s4 = 4 * p.StrideW, s5 = 5 * p.StrideW, s6 = 6 * p.StrideW, s7 = 7 * p.StrideW;
                for (int ic = 0; ic < p.InC; ic++)
                    for (int ky = ky0; ky < ky1; ky++)
                    {
                        int a = in0 + (ic * p.InH + ky * p.DilationH) * p.InW + left, w = w0 + (ic * p.KH + ky) * p.KW;
                        for (int kx = 0; kx < p.KW; kx++)
                        {
                            float t = weight[w + kx];
                            c0 = float.MultiplyAddEstimate(input[a], t, c0);
                            c1 = float.MultiplyAddEstimate(input[a + s1], t, c1);
                            c2 = float.MultiplyAddEstimate(input[a + s2], t, c2);
                            c3 = float.MultiplyAddEstimate(input[a + s3], t, c3);
                            c4 = float.MultiplyAddEstimate(input[a + s4], t, c4);
                            c5 = float.MultiplyAddEstimate(input[a + s5], t, c5);
                            c6 = float.MultiplyAddEstimate(input[a + s6], t, c6);
                            c7 = float.MultiplyAddEstimate(input[a + s7], t, c7);
                            a += p.DilationW;
                        }
                    }
                output[o + 0] = ConvAct(c0 + bb, p.Act);
                output[o + 1] = ConvAct(c1 + bb, p.Act);
                output[o + 2] = ConvAct(c2 + bb, p.Act);
                output[o + 3] = ConvAct(c3 + bb, p.Act);
                output[o + 4] = ConvAct(c4 + bb, p.Act);
                output[o + 5] = ConvAct(c5 + bb, p.Act);
                output[o + 6] = ConvAct(c6 + bb, p.Act);
                output[o + 7] = ConvAct(c7 + bb, p.Act);
            }
            return;
        }
        for (int j = 0; j < WasmCols && ox0 + j < p.OutW; j++)
        {
            int x = left + j * p.StrideW;
            int kx0 = x >= 0 ? 0 : (p.DilationW - 1 - x) / p.DilationW, kx1 = x >= p.InW ? 0 : IntrinsicMath.Min(p.KW, (p.InW - 1 - x) / p.DilationW + 1);
            float c = 0f;
            for (int ic = 0; ic < p.InC; ic++)
                for (int ky = ky0; ky < ky1; ky++)
                {
                    int a = in0 + (ic * p.InH + ky * p.DilationH) * p.InW + x, w = w0 + (ic * p.KH + ky) * p.KW;
                    for (int kx = kx0; kx < kx1; kx++) c = float.MultiplyAddEstimate(input[a + kx * p.DilationW], weight[w + kx], c);
                }
            output[o + j] = ConvAct(c + bb, p.Act);
        }
    }
}
