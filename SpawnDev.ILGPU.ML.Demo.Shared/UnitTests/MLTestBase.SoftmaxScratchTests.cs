using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // [rows, cols] softmax along `axis`
    private static ModelGraph SoftmaxGraph(int rows, int cols, int axis) => new()
    {
        Name = "softmax",
        Inputs = new() { new() { Name = "x", Shape = new[] { rows, cols } } },
        Outputs = new() { new() { Name = "y", Shape = new[] { rows, cols } } },
        Initializers = new(),
        Nodes = new() { N("Softmax", new[] { "x" }, new[] { "y" }, new Dictionary<string, JsonElement> { ["axis"] = JsonSerializer.SerializeToElement(axis) }) },
    };

    private static float[] SoftmaxReference(float[] x, int rows, int cols)
    {
        var y = new float[x.Length];
        for (int r = 0; r < rows; r++)
        {
            double max = double.NegativeInfinity, sum = 0; for (int c = 0; c < cols; c++) max = Math.Max(max, x[r * cols + c]);
            for (int c = 0; c < cols; c++) sum += Math.Exp(x[r * cols + c] - max);
            for (int c = 0; c < cols; c++) y[r * cols + c] = (float)(Math.Exp(x[r * cols + c] - max) / sum);
        }
        return y;
    }

    private static void SoftmaxClose(string what, float[] got, float[] want)
    {
        for (int i = 0; i < want.Length; i++) if (!(Math.Abs(got[i] - want[i]) <= 2e-6f)) throw new Exception($"{what}: value {i} is {got[i]:G7}, expected {want[i]:G7}");
    }

    /// <summary>
    /// A graph with a softmax is recorded at a small shape, then the same session runs a larger one, for which <see cref="SoftmaxKernel"/> needs larger buffers for its row maxima and sums. The recorded plan still binds the old ones,
    /// and its replays, with other values, have to be right. Until 2026-12-23 they were freed under it.
    /// </summary>
    [TestMethod]
    public async Task Softmax_RecordedPlan_OutlivesALargerRun() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.WebGPU)) throw new UnsupportedTestException("graphs are recorded on CUDA and WebGPU");
        const int Rows = 6, Cols = 40, Larger = 5000;
        using var session = InferenceSession.Create(accelerator, SoftmaxGraph(Rows, Cols, -1), new Dictionary<string, Tensor>());
        using var small = accelerator.Allocate1D<float>(Rows * Cols); using var large = accelerator.Allocate1D(RandomFloats(Larger * Cols, seed: 9));
        Dictionary<string, Tensor> Small(float[] x) { small.CopyFromCPU(x); return new() { ["x"] = new Tensor(small.View, new[] { Rows, Cols }) }; }
        async Task<float[]> Values(Dictionary<string, Tensor> o, int count) => await o["y"].Data.SubView(0, count).CopyToHostAsync();
        var first = RandomFloats(Rows * Cols, seed: 7); var second = RandomFloats(Rows * Cols, seed: 8);

        using var capture = new SessionGraphCapture(session, accelerator);
        for (int i = 0; i < 3; i++) SoftmaxClose($"call {i}", await Values(await capture.RunAsync(Small(first)), Rows * Cols), SoftmaxReference(first, Rows, Cols));
        if (!capture.IsCaptured) throw new Exception($"nothing was recorded, this test would prove nothing: {capture.CaptureStatus}");
        var big = await session.RunAsync(new() { ["x"] = new Tensor(large.View, new[] { Larger, Cols }) });
        SoftmaxClose("the larger run", await Values(big, Larger * Cols), SoftmaxReference(RandomFloats(Larger * Cols, seed: 9), Larger, Cols)); session.ReturnOutputs(big);
        for (int i = 0; i < 2; i++)
        {
            var x = i == 0 ? second : first; SoftmaxClose($"replay {i} after it", await Values(await capture.RunAsync(Small(x)), Rows * Cols), SoftmaxReference(x, Rows, Cols));
            if (!capture.LastRunReplayed) throw new Exception($"replay {i} was no replay: {capture.CaptureStatus}");
        }
    });

    /// <summary>More values than 65,535 groups of 64 threads, WebGPU's limit for one dimension of a launch: ILGPU folds the launch, the kernel no longer cuts it.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Softmax_MoreValuesThanOneRowOfGroups() => await RunTest(async accelerator =>
    {
        const int Rows = 2100, Cols = 2048; var x = RandomFloats(Rows * Cols, seed: 11); if (x.Length <= 65535 * 64) throw new Exception("not large enough");
        using var data = accelerator.Allocate1D(x); using var kernel = new SoftmaxKernel(accelerator);
        kernel.Forward(data.View, Rows, Cols); await accelerator.SynchronizeAsync();
        SoftmaxClose("softmax", await data.CopyToHostAsync(), SoftmaxReference(x, Rows, Cols));
    });
}
