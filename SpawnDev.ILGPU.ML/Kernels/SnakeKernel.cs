using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The Snake activation, per channel: <c>y = x + sin²(alpha[c]·x) / beta[c]</c> (Ziyin et al. 2020; the vocoders of BigVGAN, DAC and
/// Qwen3-TTS's speech decoder use it between their convolutions).
/// <para>The data is channel-major, <c>[batch, channels, length]</c>, the layout <see cref="Conv1DKernel"/> reads and writes. The kernel takes
/// <c>alpha</c> and <c>1 / beta</c> as they are applied. Models that store them on a log scale (BigVGAN's SnakeBeta, Qwen3-TTS) keep
/// <c>log alpha</c> and <c>log beta</c>, so the caller converts once at load: <c>alpha = e^a</c>, <c>inverseBeta = 1 / (e^b + 1e-9)</c>.</para>
/// </summary>
public class SnakeKernel
{
    private readonly Accelerator _accelerator;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _snakeKernel;

    public SnakeKernel(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>
    /// Snake over <paramref name="input"/>, <c>[batch, channels, length]</c>, into <paramref name="output"/> of the same size. The two may be the
    /// same view. <paramref name="alpha"/> and <paramref name="inverseBeta"/> hold one value per channel.
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> alpha,
        ArrayView1D<float, Stride1D.Dense> inverseBeta,
        int channels, int length)
    {
        if (channels <= 0 || length <= 0) throw new ArgumentOutOfRangeException(nameof(channels), $"channels ({channels}) and length ({length}) must be positive");
        if (input.Length % ((long)channels * length) != 0)
            throw new ArgumentException($"the input ({input.Length}) is not a whole number of [{channels}, {length}] items", nameof(input));
        if (output.Length < input.Length) throw new ArgumentException($"the output ({output.Length}) is shorter than the input ({input.Length})", nameof(output));
        if (alpha.Length < channels || inverseBeta.Length < channels)
            throw new ArgumentException($"alpha ({alpha.Length}) and inverseBeta ({inverseBeta.Length}) need one value per channel ({channels})");
        _snakeKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(SnakeImpl);
        _snakeKernel((int)input.Length, input, output, alpha, inverseBeta, channels, length);
    }

    /// <summary>One thread per element; each reads and writes only its own index, so in place is safe.</summary>
    private static void SnakeImpl(Index1D i,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView1D<float, Stride1D.Dense> y,
        ArrayView1D<float, Stride1D.Dense> alpha,
        ArrayView1D<float, Stride1D.Dense> inverseBeta,
        int channels, int length)
    {
        int c = (i / length) % channels;
        float v = x[i];
        float s = MathF.Sin(alpha[c] * v);
        y[i] = v + inverseBeta[c] * s * s;
    }
}
