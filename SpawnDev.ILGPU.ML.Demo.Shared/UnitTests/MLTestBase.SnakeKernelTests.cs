using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="SnakeKernel"/> on [2, 5, 37] (a batch of two, so the channel index wraps), into a second buffer and in place, against
    /// <c>x + sin²(alpha[c]·x) / beta[c]</c> computed on the CPU in double precision. Every channel has its own alpha and beta, so a kernel that
    /// read the wrong channel would fail.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task SnakeKernel_BatchedChannels_MatchCpu() => await RunTest(async accelerator =>
    {
        const int batch = 2, channels = 5, length = 37, n = batch * channels * length;
        var rng = new Random(1229);
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 6 - 3);
        var alpha = new float[channels];
        var inverseBeta = new float[channels];
        for (int c = 0; c < channels; c++) { alpha[c] = 0.3f + 0.7f * c; inverseBeta[c] = 1f / (0.5f + 0.4f * c); }
        var want = new float[n];
        for (int i = 0; i < n; i++)
        {
            int c = (i / length) % channels;
            double s = Math.Sin(alpha[c] * (double)x[i]);
            want[i] = (float)(x[i] + inverseBeta[c] * s * s);
        }

        var snake = new SnakeKernel(accelerator);
        using var xBuf = accelerator.Allocate1D(x);
        using var yBuf = accelerator.Allocate1D<float>(n);
        using var alphaBuf = accelerator.Allocate1D(alpha);
        using var inverseBetaBuf = accelerator.Allocate1D(inverseBeta);

        snake.Forward(xBuf.View, yBuf.View, alphaBuf.View, inverseBetaBuf.View, channels, length);
        float separate = await AssertCloseGpu(accelerator, yBuf.View, want, 1e-4f, "[into a second buffer] ");
        snake.Forward(xBuf.View, xBuf.View, alphaBuf.View, inverseBetaBuf.View, channels, length);
        float inPlace = await AssertCloseGpu(accelerator, xBuf.View, want, 1e-4f, "[in place] ");

        Console.WriteLine($"[SnakeKernel] [{batch}, {channels}, {length}]: max error {separate:G3} into a second buffer, {inPlace:G3} in place");
        return $"max error {Math.Max(separate, inPlace):G3}";
    });
}
