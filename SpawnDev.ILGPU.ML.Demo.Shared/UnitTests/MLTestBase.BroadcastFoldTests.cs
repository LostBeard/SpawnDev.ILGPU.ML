using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// Two faults big-LaMa (Carve/LaMa-ONNX lama_fp32.onnx) showed on 2026-10-08, both silent until a crash 9,000 nodes later.
public abstract partial class MLTestBase
{
    /// <summary>Two constants of different shapes fold axis by axis: LaMa makes its Fourier matrices as [64, 1] * [33], and the flat fold gave [64, 1], one frequency in place of 33.</summary>
    [TestMethod]
    public async Task BroadcastFold_ColumnTimesRow_IsTheOuterProduct() => await RunTest(async accelerator =>
    {
        var f = GraphCompiler.BroadcastFold(new[] { new[] { 4, 1 }, new[] { 3 } }, 4, 3) ?? throw new Exception("[4, 1] and [3] were not folded");
        if (!f.Shape.SequenceEqual(new[] { 4, 3 })) throw new Exception($"[4, 1] and [3] gave [{string.Join(", ", f.Shape)}]");
        for (int i = 0; i < 12; i++) if (f.IdxA[i] != i / 3 || f.IdxB[i] != i % 3) throw new Exception($"value {i} is made of {f.IdxA[i]} and {f.IdxB[i]}");
        var s = GraphCompiler.BroadcastFold(new[] { Array.Empty<int>(), new[] { 5 } }, 1, 5) ?? throw new Exception("a scalar and [5] were not folded");
        if (!s.Shape.SequenceEqual(new[] { 5 }) || s.IdxA.Any(i => i != 0)) throw new Exception("a scalar and [5] did not give [5]");
        // the number of values belies the shape; shapes that do not go together: no claim
        if (GraphCompiler.BroadcastFold(new[] { new[] { 2, 2 }, new[] { 3 } }, 5, 3) != null || GraphCompiler.BroadcastFold(new[] { new[] { 2, 3 }, new[] { 4 } }, 6, 4) != null) throw new Exception("folded what cannot be folded");
        await Task.CompletedTask;
    });

    /// <summary>ConvTranspose with output_padding doubles a picture exactly (LaMa's decoders went 64, 127, 253, 505); against the definition: every input value adds the kernel at stride * position - pad.</summary>
    [TestMethod]
    public async Task ConvTranspose2D_OutputPadding_DoublesExactly() => await RunTest(async accelerator =>
    {
        const int inC = 2, outC = 3, H = 4, W = 5, k = 3; var rnd = new Random(9); float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray();
        float[] x = R(inC * H * W), w = R(inC * outC * k * k), bias = R(outC); int oH = 2 * H, oW = 2 * W;
        var attributes = new Dictionary<string, object> { ["strides"] = new long[] { 2, 2 }, ["pads"] = new long[] { 1, 1, 1, 1 }, ["output_padding"] = new long[] { 1, 1 }, ["kernel_shape"] = new long[] { k, k } };
        using var registry = new OperatorRegistry(accelerator); var op = registry.Resolve("ConvTranspose")!;
        var shape = op.InferOutputShapes(new[] { new[] { 1, inC, H, W }, new[] { inC, outC, k, k }, new[] { outC } }, attributes)[0];
        if (!shape.SequenceEqual(new[] { 1, outC, oH, oW })) throw new Exception($"shape [{string.Join(", ", shape)}]");
        var want = new float[outC * oH * oW]; for (int i = 0; i < want.Length; i++) want[i] = bias[i / (oH * oW)];
        for (int ic = 0; ic < inC; ic++) for (int iy = 0; iy < H; iy++) for (int ix = 0; ix < W; ix++) for (int oc = 0; oc < outC; oc++) for (int ky = 0; ky < k; ky++) for (int kx = 0; kx < k; kx++)
        {
            int y = iy * 2 - 1 + ky, z = ix * 2 - 1 + kx;
            if (y >= 0 && z >= 0 && y < oH && z < oW) want[(oc * oH + y) * oW + z] += x[(ic * H + iy) * W + ix] * w[((ic * outC + oc) * k + ky) * k + kx];
        }
        await CheckOperator(accelerator, registry, op, new[] { (x, new[] { 1, inC, H, W }), (w, new[] { inC, outC, k, k }), (bias, new[] { outC }) }, attributes, want, shape, 1e-5f);
    });

    /// <summary>Gemm with transA, alpha and beta: Y = alpha * A' * B + beta * C, C in every shape that broadcasts to [M, N], and none. Until 2026-12-23 beta was ignored, alpha scaled C too, and every C was read as one value a
    /// column.</summary>
    [TestMethod]
    public async Task Gemm_TransA_MatchesTheDefinition() => await RunTest(async accelerator =>
    {
        const int M = 5, K = 7, N = 6; var rnd = new Random(1); float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)rnd.NextDouble() * 2 - 1).ToArray(); float[] a = R(K * M), b = R(K * N);
        using var registry = new OperatorRegistry(accelerator); var wrong = new List<string>();
        foreach (var (alpha, beta) in new[] { (.5f, 2f), (1f, 1f), (3f, 1f), (1f, -.25f), (.5f, 0f) }) foreach (var shape in new[] { new[] { N }, new[] { 1, N }, new[] { M, 1 }, new[] { M, N }, new[] { 1 }, System.Array.Empty<int>(), null })
        {
            var c = R(shape?.Aggregate(1, (x, y) => x * y) ?? 0); var want = new float[M * N]; int columns = shape is { Length: > 0 } ? shape[^1] : 1, rows = c.Length / columns;
            for (int m = 0; m < M; m++) for (int n = 0; n < N; n++)
            {
                double sum = 0; for (int i = 0; i < K; i++) sum += (double)a[i * M + m] * b[i * N + n];
                want[m * N + n] = (float)(alpha * sum + (shape == null ? 0 : beta * c[(rows == 1 ? 0 : m) * columns + (columns == 1 ? 0 : n)]));
            }
            var inputs = new List<(float[], int[])> { (a, new[] { K, M }), (b, new[] { K, N }) }; if (shape != null) inputs.Add((c, shape));
            try { await CheckOperator(accelerator, registry, registry.Resolve("Gemm")!, inputs.ToArray(), new() { ["transA"] = 1L, ["transB"] = 0L, ["alpha"] = alpha, ["beta"] = beta }, want, new[] { M, N }, 1e-5f); }
            catch (Exception e) when (e is not UnsupportedTestException) { wrong.Add($"alpha {alpha}, beta {beta}, C {(shape == null ? "none" : $"[{string.Join(",", shape)}]")}: {e.Message}"); }
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    private static async Task CheckOperator(Accelerator accelerator, OperatorRegistry registry, IOnnxOperator op, (float[] Data, int[] Shape)[] inputs, Dictionary<string, object> attributes, float[] want, int[] shape, float tolerance)
    {
        using var pool = new BufferPool(accelerator); var y = pool.AllocatePermanent(new float[want.Length], shape);
        op.Execute(new OnnxOpContext { Inputs = inputs.Select(i => pool.AllocatePermanent(i.Data, i.Shape)).ToArray(), Outputs = new[] { y }, Attributes = attributes, Pool = pool, Registry = registry, InputNames = inputs.Select((_, i) => $"in{i}").ToArray() });
        using var host = accelerator.Allocate1D<float>(want.Length); await host.View.CopyFromAsync(y.Data.SubView(0, want.Length)); await accelerator.SynchronizeAsync(); var got = await host.CopyToHostAsync<float>(0, want.Length);
        for (int i = 0; i < want.Length; i++) if (!(MathF.Abs(got[i] - want[i]) <= tolerance)) throw new Exception($"{op.OpType}: value {i} of [{string.Join(", ", shape)}] is {got[i]:R}, not {want[i]:R}");
    }
}
