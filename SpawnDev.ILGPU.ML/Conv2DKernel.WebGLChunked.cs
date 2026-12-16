using System.Numerics;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

// WebGL, wide convolutions: no thread walks every input channel.
// Conv2DImpl / Conv2DLowPWeightImpl give an output pixel one thread that sums inC x kH x kW products. WebGL has no shared memory to split that with, and Apple's
// driver silently aborts such draws once they are long (12-16: SD-Turbo's 1280-channel 3x3 fp16 layers, found by ILGPU's WebGL canary; every later draw in
// the page then returned zeros). So: partial sums over groups of input channels, at most WebGLConvChunk products a thread, then one thread an output over its
// partials, which adds the bias and the activation.
public partial class Conv2DKernel
{
    /// <summary>The most products (inC x kH x kW) one WebGL thread sums alone; wider convolutions run in channel groups.</summary>
    internal const int WebGLSerialConvMax = 2048;
    private const int WebGLConvChunk = 1024;
    private const int WebGLConvPartialsMax = 1 << 20;   // partial sums (threads) a draw. 128k cost RMBG-1.4 thousands of draws: 5 s -> 19 s (12-16)

    private readonly Dictionary<Type, object> _glConvPartial = new();
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _glConvCombine;
    private readonly Dictionary<string, MemoryBuffer1D<int, Stride1D.Dense>> _glConvParams = new();
    private MemoryBuffer1D<float, Stride1D.Dense>? _glConvPartials;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredGlConvPartials = new();

    /// <summary>Whether the last convolution here ran in channel groups (tests).</summary>
    internal bool RanWebGLChunked { get; private set; }

    private bool TryWebGLChunked<T>(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<T, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output, int outputs, int inC, int inH, int inW, int outC, int kH, int kW, int strideH, int strideW, int padTop, int padLeft,
        int outH, int outW, int dilationH, int dilationW, int activation, bool nhwc = false)
        where T : unmanaged, INumber<T>
    {
        RanWebGLChunked = false;
        if (_accelerator.AcceleratorType != AcceleratorType.WebGL || (long)inC * kH * kW <= WebGLSerialConvMax) return false;
        int group = Math.Max(1, WebGLConvChunk / (kH * kW)), parts = (inC + group - 1) / group;
        if (parts < 2) return false;   // a huge kernel over few channels: nothing to split by channel
        var data = new[] { inC, inH, inW, outC, kH, kW, strideH, strideW, padTop, padLeft, outH, outW, dilationH, dilationW, group, parts,
            nhwc ? 1 : 0,
            // strides of (channel, row, column) in the input and the weights: [N, C, H, W] / [O, I, kH, kW] or [N, H, W, C] / [O, kH, kW, I]
            nhwc ? 1 : inH * inW, nhwc ? inW * inC : inW, nhwc ? inC : 1, nhwc ? 1 : kH * kW, nhwc ? kW * inC : kW, nhwc ? inC : 1 };
        var key = string.Join(',', data);
        if (!_glConvParams.TryGetValue(key, out var p)) _glConvParams[key] = p = _accelerator.Allocate1D(data);
        int batch = (int)Math.Clamp((long)WebGLConvPartialsMax / parts, 1, outputs);
        if (_glConvPartials == null || _glConvPartials.Length < (long)batch * parts)
        {
            if (_glConvPartials != null) _retiredGlConvPartials.Add(_glConvPartials);   // queued work may still read it: freed with the kernels
            _glConvPartials = _accelerator.Allocate1D<float>((long)batch * parts);
        }
        if (!_glConvPartial.TryGetValue(typeof(T), out var k))
            _glConvPartial[typeof(T)] = k = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(ConvChannelGroupImpl<T>);
        var partial = (Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>)k;
        _glConvCombine ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(ConvCombineGroupsImpl);
        for (int o0 = 0; o0 < outputs; o0 += batch)
        {
            int n = Math.Min(batch, outputs - o0);
            var sums = _glConvPartials.View.SubView(0, (long)n * parts);
            partial(n * parts, input, weight, sums, p.View, o0);
            _glConvCombine(n, sums, bias, output.SubView(o0, n), o0, parts, outC, nhwc ? 0 : outH * outW, activation);
        }
        RanWebGLChunked = true;
        return true;
    }

    private static void ConvChannelGroupImpl<T>(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<T, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p, int o0)
        where T : unmanaged, INumber<T>
    {
        int inC = p[0], inH = p[1], inW = p[2], outC = p[3], kH = p[4], kW = p[5], outH = p[10], outW = p[11], group = p[14], parts = p[15];
        int o = o0 + idx / parts, ic0 = (idx % parts) * group, ic1 = IntrinsicMath.Min(ic0 + group, inC);
        int perImage = outC * outH * outW, b = o / perImage, r = o - b * perImage;
        int ox, oy, oc;
        if (p[16] == 1) { oc = r % outC; int pixel = r / outC; ox = pixel % outW; oy = pixel / outW; }
        else { ox = r % outW; int rem = r / outW; oy = rem % outH; oc = rem / outH; }
        int inC1 = p[17], inY1 = p[18], inX1 = p[19], wC1 = p[20], wY1 = p[21], wX1 = p[22];
        int y0 = oy * p[6] - p[8], x0 = ox * p[7] - p[9], inBase = b * inC * inH * inW, wBase = oc * inC * kH * kW;
        float sum = 0f;
        for (int ic = ic0; ic < ic1; ic++)
            for (int ky = 0; ky < kH; ky++)
            {
                int iy = y0 + ky * p[12];
                if (iy < 0 || iy >= inH) continue;
                for (int kx = 0; kx < kW; kx++)
                {
                    int ix = x0 + kx * p[13];
                    if (ix < 0 || ix >= inW) continue;
                    sum = float.MultiplyAddEstimate(input[inBase + ic * inC1 + iy * inY1 + ix * inX1],
                        PrecisionConvert.ConvertToSingle(weight[wBase + ic * wC1 + ky * wY1 + kx * wX1]), sum);
                }
            }
        partials[idx] = sum;
    }

    private static void ConvCombineGroupsImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output, int o0, int parts, int outC, int plane, int act)
    {
        float sum = bias[plane == 0 ? (o0 + i) % outC : (o0 + i) / plane % outC];   // plane 0: channels last
        for (int g = 0; g < parts; g++) sum += partials[i * parts + g];
        output[i] = ConvAct(sum, act);
    }

    private void DisposeWebGLChunked()
    {
        _glConvPartials?.Dispose(); _glConvPartials = null;
        foreach (var b in _retiredGlConvPartials) { try { b.Dispose(); } catch { } }
        _retiredGlConvPartials.Clear();
        foreach (var b in _glConvParams.Values) { try { b.Dispose(); } catch { } }
        _glConvParams.Clear();
    }
}
