using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX DFT: the discrete Fourier transform along any axis of a real [..., 1] or complex [..., 2] tensor, forward and inverse. onesided: only the first half of the spectrum of a real signal, or, inverse,
/// the real signal of such a half. The axis is an attribute up to opset 19 (OnnxOpsets writes its default into the node) and input 2 since.
/// </summary>
public class DFTOperatorImpl(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "DFT";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int? Number(string name) => attrs.TryGetValue(name, out var v) ? Convert.ToInt32(v) : null;
        return new[] { Of(inputs[0], Number("_resolved_axis") ?? Number("axis") ?? -2, Number("_resolved_dft_length"), Number("inverse") is > 0, Number("onesided") is > 0).Shape };
    }

    private static (int Axis, int Length, int[] Shape) Of(int[] input, int axis, int? given, bool inverse, bool half)
    {
        int rank = input.Length;
        if (rank < 2 || input[^1] is not (1 or 2)) throw new InvalidOperationException($"DFT: the last dimension of [{string.Join(",", input)}] must be 1 (real) or 2 (complex)");
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank - 1) throw new InvalidOperationException($"DFT: axis {axis} of [{string.Join(",", input)}]");
        int length = given ?? (inverse && half ? 2 * (input[axis] - 1) : input[axis]);
        if (length < 1) throw new InvalidOperationException($"DFT: a transform of length {length}");
        var shape = (int[])input.Clone(); shape[^1] = inverse && half ? 1 : 2; shape[axis] = half && !inverse ? length / 2 + 1 : length;
        return (axis, length, shape);
    }

    private static readonly (int, string)[] Wanted = { (1, "dft_length"), (2, "axis") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted));

    private void Run(OnnxOpContext ctx, float[]?[] values)
    {
        var x = ctx.Inputs[0]; bool inverse = ctx.GetInt("inverse", 0) != 0, half = ctx.GetInt("onesided", 0) != 0;
        var (axis, length, shape) = Of(x.Shape, (int?)values[1]?[0] ?? ctx.GetInt("axis", -2), (int?)values[0]?[0], inverse, half);
        OutputShape.Set(ctx, 0, shape);
        int before = 1, inner = 1;
        for (int d = 0; d < axis; d++) before *= shape[d];
        for (int d = axis + 1; d < shape.Length - 1; d++) inner *= shape[d];
        reg.Signal.Dft(x.Data, ctx.Outputs[0].Data, before, x.Shape[axis], inner, x.Shape[^1], length, shape[axis], inverse, inverse && half);
    }
}

/// <summary>ONNX STFT: Fourier transforms of the overlapping frames of a signal [batch, samples, 1 (real) or 2 (complex)], times a window if there is one, to [batch, frames, bins, 2].</summary>
public class STFTOperatorImpl(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "STFT";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // The frame step and the frame length are values of inputs, which inference cannot see: GraphCompiler folds constant ones in. A guessed step (it was 128) gives a wrong number of frames, which
        // sizes the output and every shape behind it (Kokoro: 5 frames for 121, seen 539 nodes later); of a step that is not constant the shape is set when the node runs.
        int step = attrs.TryGetValue("_resolved_frame_step", out var s) ? Convert.ToInt32(s) : 0, window = inputs.Length > 2 && inputs[2].Length > 0 ? inputs[2][0] : 0;
        int length = attrs.TryGetValue("_resolved_frame_length", out var l) ? Convert.ToInt32(l) : window > 0 ? window : step;
        if (step < 1 || length < 1) return new[] { new[] { inputs[0][0], 1, 1, 2 } };
        return new[] { new[] { inputs[0][0], Frames(inputs[0][1], length, step), attrs.TryGetValue("onesided", out var o) && Convert.ToInt32(o) == 0 ? length : length / 2 + 1, 2 } };
    }

    private static int Frames(int samples, int length, int step) => samples < length ? 0 : (samples - length) / step + 1;

    private static readonly (int, string)[] Wanted = { (1, "frame_step"), (3, "frame_length") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted));

    private void Run(OnnxOpContext ctx, float[]?[] values)
    {
        var x = ctx.Inputs[0];
        // The window stays on the device: its length is its shape, so there is no need to know its values (those of a tensor of more than 64 are not kept on the host).
        var window = ctx.Inputs.Length > 2 && ctx.Inputs[2] is { ElementCount: > 0 } given ? given : null;
        int step = (int?)values[0]?[0] ?? throw new InvalidOperationException("STFT needs a frame_step"), length = (int?)values[1]?[0] ?? window?.ElementCount ?? step;
        if (step < 1 || length < 1) throw new InvalidOperationException($"STFT: frame_step {step}, frame_length {length}");
        int batch = x.Shape[0], samples = x.Shape[1], frames = Frames(samples, length, step), bins = ctx.GetInt("onesided", 1) != 0 ? length / 2 + 1 : length;
        OutputShape.Set(ctx, 0, new[] { batch, frames, bins, 2 });
        var none = window == null ? ctx.Pool.Rent(new[] { 1 }, "_stft_no_window") : null;
        reg.Signal.Stft(x.Data, (window ?? none!).Data, ctx.Outputs[0].Data, batch, new SignalKernels.StftShape
        {
            Samples = samples, Hop = step, Length = length, Bins = bins, Frames = frames, Parts = x.Shape.Length > 2 ? x.Shape[2] : 1, Window = window?.ElementCount ?? 0,
        });
        if (none != null) ctx.Pool.Return(none);
    }
}

/// <summary>
/// ONNX MelWeightMatrix: the triangular filters [dft_length / 2 + 1, mel bins] that turn a spectrum into one on the mel scale. As ONNX defines them, with corners on whole bins of the spectrum and a step
/// of the mel scale that divides by the number of corners (many libraries use one less).
/// </summary>
public class MelWeightMatrixOperatorImpl(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "MelWeightMatrix";

    private static readonly (int, string)[] Wanted = { (0, "num_mel_bins"), (1, "dft_length"), (2, "sample_rate"), (3, "lower_edge_hertz"), (4, "upper_edge_hertz") };

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { attrs.TryGetValue("_resolved_size", out var size) && size is long[] { Length: 2 } known ? new[] { (int)known[1] / 2 + 1, (int)known[0] } : new[] { 1, 1 } };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted));

    private void Run(OnnxOpContext ctx, float[]?[] values)
    {
        double Value(int i) => values[i] is { Length: > 0 } v ? v[0] : throw new InvalidOperationException($"MelWeightMatrix needs {Wanted[i].Item2}");
        int mels = (int)Value(0), length = (int)Value(1), bins = length / 2 + 1; double rate = Value(2);
        var weights = Weights(mels, length, rate, Value(3), Value(4));
        OutputShape.Set(ctx, 0, new[] { bins, mels });
        if (weights.Length == 0) return;
        var output = ctx.Outputs[0].Data.SubView(0, weights.Length);
        if (Graph.GraphExecutor.UseCaptureParamSlots) CaptureParamArena.CaptureConstWrite(reg.Accelerator, output, weights); else output.CopyFromCPU(weights);
    }

    internal static float[] Weights(int mels, int length, double rate, double lowest, double highest)
    {
        int bins = length / 2 + 1; var weights = new float[bins * mels];
        double low = 2595 * Math.Log10(1 + lowest / 700), step = (2595 * Math.Log10(1 + highest / 700) - low) / (mels + 2);
        int Corner(int i) => (int)Math.Floor((length + 1) * (700 * (Math.Pow(10, (low + i * step) / 2595) - 1)) / rate);
        for (int m = 0; m < mels; m++)
        {
            int left = Corner(m), centre = Corner(m + 1), right = Corner(m + 2);
            void Set(int bin, double value) { if (bin >= 0 && bin < bins) weights[bin * mels + m] = (float)value; }
            if (left == centre) Set(centre, 1);
            else for (int k = left; k <= centre; k++) Set(k, (double)(k - left) / (centre - left));
            for (int k = centre; k < right; k++) Set(k, (double)(right - k) / (right - centre));
        }
        return weights;
    }
}

/// <summary>ONNX Col2Im: blocks [images, channels * block elements, blocks] laid back to where they were cut from a picture (or a signal, or a volume), overlapping ones added.</summary>
public class Col2ImOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Col2Im";

    private static readonly (int, string)[] Wanted = { (1, "image_shape"), (2, "block_shape") };

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { attrs.TryGetValue("_resolved_image_shape", out var image) && attrs.TryGetValue("_resolved_block_shape", out var block)
            ? Shape(inputs[0], Array.ConvertAll((long[])image, v => (int)v), Array.ConvertAll((long[])block, v => (int)v)) : inputs[0] };     // else it is set when the node runs

    private static int[] Shape(int[] input, int[] image, int[] block)
    {
        int elements = TensorHelpers.ElementCount(block);
        if (input.Length != 3 || image.Length == 0 || image.Length != block.Length || elements < 1 || input[1] % elements != 0)
            throw new InvalidOperationException($"Col2Im: input [{string.Join(",", input)}] for an image [{string.Join(",", image)}] of blocks [{string.Join(",", block)}]");
        return new[] { input[0], input[1] / elements }.Concat(image).ToArray();
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted));

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted));

    private void Run(OnnxOpContext ctx, float[]?[] values)
    {
        int[] Sizes(int i) => Array.ConvertAll(values[i] ?? throw new InvalidOperationException($"Col2Im needs {Wanted[i].Item2}"), v => (int)v);
        int[] image = Sizes(0), block = Sizes(1), input = ctx.Inputs[0].Shape, shape = Shape(input, image, block); int rank = image.Length;
        var strides = ctx.GetInts("strides", Enumerable.Repeat(1, rank).ToArray()); var dilations = ctx.GetInts("dilations", Enumerable.Repeat(1, rank).ToArray()); var pads = ctx.GetInts("pads", new int[2 * rank]);
        if (strides.Length != rank || dilations.Length != rank || pads.Length != 2 * rank || strides.Any(s => s < 1) || dilations.Any(d => d < 1)) throw new InvalidOperationException($"Col2Im: strides [{string.Join(",", strides)}], dilations [{string.Join(",", dilations)}], pads [{string.Join(",", pads)}] for {rank} axes");
        var table = new int[6 * rank]; int blocks = 1;
        for (int d = 0; d < rank; d++)
        {
            int along = (image[d] + pads[d] + pads[d + rank] - dilations[d] * (block[d] - 1) - 1) / strides[d] + 1, t = (rank - 1 - d) * 6;
            (table[t], table[t + 1], table[t + 2], table[t + 3], table[t + 4], table[t + 5]) = (image[d], block[d], strides[d], dilations[d], pads[d], along); blocks *= along;
        }
        if (blocks != input[2]) throw new InvalidOperationException($"Col2Im: {input[2]} blocks, but an image [{string.Join(",", image)}] has {blocks} of [{string.Join(",", block)}] (strides [{string.Join(",", strides)}], dilations [{string.Join(",", dilations)}], pads [{string.Join(",", pads)}])");
        OutputShape.Set(ctx, 0, shape);
        reg.Signal.SumOfBlocks(ctx.Inputs[0].Data, ctx.Outputs[0].Data, TensorHelpers.ElementCount(shape),
            new SignalKernels.BlockShape { Rank = rank, Channels = shape[1], Elements = TensorHelpers.ElementCount(block), Blocks = blocks, Places = TensorHelpers.ElementCount(image) }, table);
    }
}
