using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// Transposed 2D Convolution (deconvolution / fractionally-strided convolution).
/// Used for DPT head resize_layers that upsample spatial resolution.
///
/// Weight layout (PyTorch ConvTranspose2d): [inC, outC, kH, kW]
/// Output size: outH = (inH - 1) * stride - 2 * padding + kH + output_padding. output_padding only extends the
/// far edge (the extra rows / columns gather whatever input lands there); stride-2 upsamplers use it to land on an
/// exact 2x (big-LaMa's three decoders: 64 -> 128 -> 256 -> 512; without it 64 -> 127 -> 253 -> 505).
///
/// Implemented in "gather" direction — one thread per output element, no atomics.
/// Parameters packed into ArrayView to avoid WebGPU scalar packing issues.
/// </summary>
public class ConvTranspose2DKernel : IDisposable
{
    private readonly Accelerator _accelerator;

    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,  // input
        ArrayView1D<float, Stride1D.Dense>,  // weight
        ArrayView1D<float, Stride1D.Dense>,  // bias
        ArrayView1D<float, Stride1D.Dense>,  // output
        ArrayView1D<int, Stride1D.Dense>>?   // params [8]
        _kernel;

    private MemoryBuffer1D<int, Stride1D.Dense>? _paramsBuf;

    public ConvTranspose2DKernel(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>
    /// params: [inC, inH, inW, outC, kH, kW, stride, padding, outputPaddingH, outputPaddingW]
    /// </summary>
    private static void ConvTranspose2DImpl(
        Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int inC = p[0]; int inH = p[1]; int inW = p[2];
        int outC = p[3]; int kH = p[4]; int kW = p[5];
        int stride = p[6]; int padding = p[7];

        int outH = (inH - 1) * stride - 2 * padding + kH + p[8];
        int outW = (inW - 1) * stride - 2 * padding + kW + p[9];

        // BATCH-aware decode: idx spans (batch * outC * outH * outW). batch=1 → b==0, inBatchBase==0 =
        // byte-identical to the old kernel; only batch>1 (DAv3 multi-view, N views through the DPT resize_layers
        // ConvTranspose) changes. Without this it computed only view 0 and left every later view stale.
        int perBatchOut = outC * outH * outW;
        int b = idx / perBatchOut;
        int r = idx - b * perBatchOut;
        int ox = r % outW;
        int rem = r / outW;
        int oy = rem % outH;
        int oc = rem / outH;
        int inBatchBase = b * inC * inH * inW;

        float sum = bias[oc]; // f32 accumulation (ML-standard; see Conv2DKernel). Always read — no branch (ANGLE workaround)

        // The taps that meet an input: every stride-th one from (o + padding) % stride, walking the input backwards. Computed, not searched: a 4x4 kernel with stride 4 has
        // one such tap an output, and testing all 16 (two divisions each) was most of the time (Depth Anything on Wasm, 2026-12-17: 205 ms for 48 x 148 x 148 outputs).
        int iy0 = (oy + padding) / stride, ky0 = oy + padding - iy0 * stride;
        int ix0 = (ox + padding) / stride, kx0 = ox + padding - ix0 * stride;
        int fromY = IntrinsicMath.Max(0, iy0 - inH + 1), toY = IntrinsicMath.Min((kH - ky0 + stride - 1) / stride, iy0 + 1);
        int fromX = IntrinsicMath.Max(0, ix0 - inW + 1), toX = IntrinsicMath.Min((kW - kx0 + stride - 1) / stride, ix0 + 1);
        for (int ic = 0; ic < inC; ic++)
        {
            for (int ty = fromY; ty < toY; ty++)
            {
                int a = inBatchBase + (ic * inH + iy0 - ty) * inW + ix0, w = ((ic * outC + oc) * kH + ky0 + ty * stride) * kW + kx0;
                for (int tx = fromX; tx < toX; tx++)
                    sum += input[a - tx] * weight[w + tx * stride];
            }
        }

        output[idx] = sum;
    }

    public void Forward(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inH, int inW,
        int outC, int kH, int kW,
        int stride = 1, int padding = 0, int batch = 1, int outputPaddingH = 0, int outputPaddingW = 0)
    {
        EnsureLoaded();
        int outH = (inH - 1) * stride - 2 * padding + kH + outputPaddingH;
        int outW = (inW - 1) * stride - 2 * padding + kW + outputPaddingW;
        if (batch < 1) batch = 1;

        var packed = new int[] { inC, inH, inW, outC, kH, kW, stride, padding, outputPaddingH, outputPaddingW };
        ArrayView1D<int, Stride1D.Dense> paramsView;
        if (Graph.GraphExecutor.UseCaptureParamSlots)
        {
            // CUDA-graph capture: stable per-forward slot (the cached _paramsBuf's per-call CopyFromCPU is a
            // synchronous H2D, illegal mid-capture, and would alias across distinct ConvTranspose configs).
            paramsView = Kernels.CaptureParamArena.Shared(_accelerator).RentStableSlot(packed);
        }
        else
        {
            _paramsBuf ??= _accelerator.Allocate1D<int>(10);
            _paramsBuf.CopyFromCPU(packed);
            paramsView = _paramsBuf.View;
        }

        // Extent spans ALL batches; the kernel decodes the batch index (DAv3 multi-view = N views).
        _kernel!(batch * outC * outH * outW, input, weight, bias, output, paramsView);
    }

    public static int OutputSize(int inputSize, int kernelSize, int stride, int padding, int outputPadding = 0)
        => (inputSize - 1) * stride - 2 * padding + kernelSize + outputPadding;

    private void EnsureLoaded()
    {
        _kernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<int, Stride1D.Dense>>(ConvTranspose2DImpl);
    }

    public void Dispose() => _paramsBuf?.Dispose();
}
