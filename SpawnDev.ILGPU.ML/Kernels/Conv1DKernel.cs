using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// 1D convolution kernel for audio and sequence models (Whisper, Wav2Vec2, etc.).
/// Supports stride, padding, dilation, and grouped convolution.
/// Layout: [N, C, L] (batch, channels, length).
/// </summary>
public class Conv1DKernel : IDisposable
{
    private Conv2DKernel? _conv2D;
    private readonly Accelerator _accelerator;

    private Action<Index1D,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>>?   // params packed as ints
        _conv1dKernel;

    // Per-call params buffer + deferred disposal (GatherKernel/SliceKernel pattern). Reusing ONE
    // buffer with CopyFromCPU-per-call is a batching hazard on async backends: a pending dispatch in
    // an un-submitted WebGPU encoder / on the Wasm worker pool still references it, so the next
    // call's overwrite hands the pending dispatch the WRONG params (the DAv3 Slice_4 corruption class).

    /// <summary>One buffer per distinct param set - eighteen Conv nodes share this one kernel instance.</summary>
    private readonly ParamBufferCache<int> _paramsCache = new();

    public Conv1DKernel(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Off switch for comparing against the direct kernel (env <c>CONV1D_TILES=0</c>).</summary>
    public static bool UseTiles = Environment.GetEnvironmentVariable("CONV1D_TILES") != "0";

    /// <summary>How many of this kernel's calls <see cref="Conv2DKernel"/> ran: the result is the same either way, only the time is not.</summary>
    internal int ByConv2D { get; private set; }

    /// <summary>True when <see cref="Conv2DKernel"/> runs this convolution, as an image one row high, on its tiled products: enough channels for them, and numbers inside the ranges it packs.</summary>
    internal static bool TilesTake(Accelerator accelerator, int inC, int outC, int kL, int stride, int padding, int dilation)
        => Conv2DKernel.TilesApply(accelerator, inC * kL, outC) && stride <= 0xFF && dilation <= 0xFF && kL <= short.MaxValue && padding >= 0 && padding <= short.MaxValue;

    /// <summary>
    /// Forward pass: 1D convolution.
    /// Input: [batch, inC, inL], Weight: [outC, inC/groups, kL], Bias: [outC] (optional), Output: [batch, outC, outL]
    /// outL = (inL + 2*padding - dilation*(kL-1) - 1) / stride + 1, or <paramref name="outputLength"/>: give it when the end is padded differently from the begin
    /// (<paramref name="padding"/>), as causal models do.
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int inC, int inL, int outC, int kL,
        int stride = 1, int padding = 0, int dilation = 1, int groups = 1, int batch = 1, int outputLength = 0)
    {
        int outL = outputLength > 0 ? outputLength : (inL + 2 * padding - dilation * (kL - 1) - 1) / stride + 1;
        int inCPerGroup = inC / groups;
        int outCPerGroup = outC / groups;
        int totalOutput = batch * outC * outL;

        // Wasm: a 1-D convolution is a 2-D one an image row high, and Conv2DKernel has kernels made for CPU workers (Kokoro's decoder, 2026-12-17: 63% of a sentence on
        // Wasm in this kernel, 128 -> 128 channels over 7,801 samples at 120 ms). The right pad is whatever gives the requested length (ONNX pads can be uneven).
        // Everywhere else but WebGL, enough channels take Conv2DKernel's tiled products for the same reason: the kernel below reads both factors of every product from memory.
        if (groups == 1 && (WasmGemm.Applies(_accelerator) || UseTiles && TilesTake(_accelerator, inC, outC, kL, stride, padding, dilation)))
        {
            ByConv2D++;
            int padRight = (outL - 1) * stride + dilation * (kL - 1) + 1 - inL - padding;
            (_conv2D ??= new Conv2DKernel(_accelerator)).ForwardPadded(input, weight, bias, output, inC, 1, inL, outC, 1, kL, 1, 0, padding, 0, padRight, 1, dilation, batch, stride);
            return;
        }

        EnsureLoaded();

        // Pack params into int array to avoid exceeding scalar parameter limits.
        var paramsData = new int[] { inC, inL, outC, outL, kL, stride, padding, dilation, groups, inCPerGroup, outCPerGroup };

        // Reuse the buffer when these values are UNCHANGED, which for a fixed-shape graph means uploading
        // once for the life of the session - every param here is a pure function of the shapes.
        //
        // 🔴 This was "a FRESH buffer per call", and that made CUDA GRAPH CAPTURE IMPOSSIBLE for any graph
        // containing a Conv1D: `Allocate1D` is a cuMemAlloc, which is illegal inside a capture window and
        // faults with an ACCESS VIOLATION (0xC0000005) that no try/catch can see - the process just dies.
        // MEASURED via GraphExecutor.CaptureTraceFile on Silero VAD: the capture pass died at node 13,
        // `Conv /feature_extractor/Conv_output_0`, the graph's first Conv. CudaGraphCapture's own comments
        // predict exactly this failure.
        //
        // ⚠️ Why fresh-per-call existed, and why reuse is still safe: rewriting a params buffer that a
        // PENDING dispatch still reads would corrupt it (the WebGPU command-batching hazard). Reuse here
        // performs NO WRITE at all - the values are already the ones resident - so there is nothing to
        // corrupt. When the values genuinely change we allocate fresh exactly as before and retire the old
        // buffer for deferred disposal, because a queued dispatch may still be reading it.
        var paramsView = _paramsCache.Get(_accelerator, paramsData);

        _conv1dKernel!(totalOutput, input, weight, bias, output, paramsView);
    }

    /// <summary>
    /// One thread per output element (n, oc, ox): the input channels, and for each the taps that fall inside the input. The taps' range is the same for every channel,
    /// so it is found once. Until 2026-12-17 both loops were flattened into one (a workaround for an old shader compiler bug) and every product paid a division, a
    /// remainder and a range check: Kokoro's convolutions were 29 of its 40 s on Wasm. The same products in the same order: bit-identical.
    /// </summary>
    private static void Conv1DImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int inC = p[0]; int inL = p[1]; int outC = p[2]; int outL = p[3];
        int kL = p[4]; int stride = p[5]; int padding = p[6]; int dilation = p[7];
        int inCPerGroup = p[9]; int outCPerGroup = p[10];

        int ii = idx, row = ii / outL, ox = ii - row * outL;
        int n = row / outC, oc = row - n * outC;
        int group = oc / outCPerGroup;

        int start = ox * stride - padding;                                                     // tap kx reads position start + kx * dilation
        int first = start >= 0 ? 0 : (dilation - 1 - start) / dilation;
        int end = start >= inL ? 0 : IntrinsicMath.Min(kL, (inL - 1 - start) / dilation + 1);

        int a0 = (n * inC + group * inCPerGroup) * inL + start + first * dilation;
        int w0 = oc * inCPerGroup * kL + first;
        float sum = 0f;
        for (int ic = 0; ic < inCPerGroup; ic++)
        {
            int a = a0 + ic * inL, w = w0 + ic * kL;
            for (int kx = first; kx < end; kx++)
            {
                sum = float.MultiplyAddEstimate(input[a], weight[w], sum);
                a += dilation;
                w++;
            }
        }

        if (bias.Length > 0)
            sum += bias[oc];

        output[idx] = sum;
    }

    private void EnsureLoaded()
    {
        _conv1dKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<int, Stride1D.Dense>>(Conv1DImpl);
    }

    public void Dispose()
    {
        _conv2D?.Dispose(); _conv2D = null;
        _paramsCache.Dispose();
    }
}
