using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The fused residual Add + RMSNorm (<c>NormalizationKernels.AddRMSNormFused</c>, every decode layer's norm) against a CPU f64 reference:
    /// residualOut = a + b exactly (the same float add), normedOut = x / sqrt(mean(x^2) + eps) * w within float rounding, for 1 and 3 rows of
    /// 2,048 (the qwen3:1.7b decode row), 1,536 and 4,096 values. Runs the tree kernel and, on CUDA, the warp-shuffle kernel
    /// (AddRMSNormFusedShuffleImpl), checking the route each time. Added 2026-11-09 with the shuffle kernel (no direct test existed).
    /// </summary>
    [TestMethod]
    public async Task<string> AddRmsNormFused_MatchesCpu() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("AddRMSNormFused is not used on WebGL (two kernels instead)");
        using var norm = new SpawnDev.ILGPU.ML.Kernels.NormalizationKernels(accelerator);
        var notes = new List<string>();
        bool saved = SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.AddRmsShuffle, savedWide = SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.WideNorms; bool? savedTree = SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.WideTreeNorms;
        try
        {
            foreach (var (rows, C) in new[] { (1, 2048), (3, 2048), (1, 1536), (2, 4096) })
            {
                var rng = new Random(17 + rows * 31 + C);
                var a = new float[rows * C]; var b = new float[rows * C]; var w = new float[C];
                for (int i = 0; i < a.Length; i++) { a[i] = (float)(rng.NextDouble() * 4 - 2); b[i] = (float)(rng.NextDouble() * 4 - 2); }
                for (int i = 0; i < C; i++) w[i] = (float)(rng.NextDouble() + 0.5);
                const float eps = 1e-6f;
                var wantRes = new float[rows * C]; var wantNorm = new double[rows * C];
                for (int r = 0; r < rows; r++)
                {
                    double ss = 0;
                    for (int i = 0; i < C; i++) { float x = a[r * C + i] + b[r * C + i]; wantRes[r * C + i] = x; ss += (double)x * x; }
                    double inv = 1.0 / Math.Sqrt(ss / C + eps);
                    for (int i = 0; i < C; i++) wantNorm[r * C + i] = wantRes[r * C + i] * inv * w[i];
                }
                using var aBuf = accelerator.Allocate1D(a); using var bBuf = accelerator.Allocate1D(b); using var wBuf = accelerator.Allocate1D(w);
                using var resBuf = accelerator.Allocate1D<float>(rows * C); using var normBuf = accelerator.Allocate1D<float>(rows * C);
                foreach (var (shuffle, wide, tree) in new[] { (false, false, false), (true, false, false), (true, true, false), (false, false, true) })
                {
                    if (tree && !((accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda) && C % 128 == 0 && C / 4 <= accelerator.MaxGroupSize.X)) continue;
                    (SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.AddRmsShuffle, SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.WideNorms, SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.WideTreeNorms) = (shuffle, wide, tree);
                    string want = accelerator.AcceleratorType == AcceleratorType.Wasm ? "row" : tree ? "wide-tree" : shuffle && accelerator.AcceleratorType == AcceleratorType.Cuda ? wide ? "wide" : "shuffle" : "tree";
                    resBuf.MemSetToZero(); normBuf.MemSetToZero();   // a stale result from the other kernel must not pass
                    if (!norm.AddRMSNormFused(aBuf.View, bBuf.View, resBuf.View, normBuf.View, wBuf.View, rows, C, eps, 1))
                        throw new UnsupportedTestException("AddRMSNormFused not available on this backend");
                    string route = norm.LastAddRmsKernel;
                    await accelerator.SynchronizeAsync();
                    var gotRes = await resBuf.CopyToHostAsync<float>(0, rows * C);
                    var gotNorm = await normBuf.CopyToHostAsync<float>(0, rows * C);
                    if (route != want) throw new Exception($"rows={rows} C={C}: AddRMSNormFused ran on '{route}', not '{want}'");
                    double worst = 0;
                    for (int i = 0; i < gotRes.Length; i++)
                    {
                        if (BitConverter.SingleToInt32Bits(gotRes[i]) != BitConverter.SingleToInt32Bits(wantRes[i]))
                            throw new Exception($"{route} rows={rows} C={C}: residual[{i}] = {gotRes[i]:R}, expected {wantRes[i]:R} (a + b must be exact)");
                        double e = Math.Abs(gotNorm[i] - wantNorm[i]) / Math.Max(1e-3, Math.Abs(wantNorm[i]));
                        worst = Math.Max(worst, e);
                    }
                    if (!(worst < 2e-6)) throw new Exception($"{route} rows={rows} C={C}: normalized output off by {worst:E2} relative (limit 2e-6)");
                    notes.Add($"{route} {rows}x{C} worst {worst:E1}");
                }
            }
        }
        finally { (SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.AddRmsShuffle, SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.WideNorms, SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.WideTreeNorms) = (saved, savedWide, savedTree); }
        return string.Join("; ", notes);
    });

    /// <summary>Rows that take their weights in turn from several rows of weights (a norm in groups with one weight as wide as the row, K2-Horizon): both forms of the norm against double precision, on every backend.</summary>
    [TestMethod]
    public async Task<string> RmsNorm_InGroups_TakesItsOwnWeights() => await RunTest(async accelerator =>
    {
        using var norm = new SpawnDev.ILGPU.ML.Kernels.NormalizationKernels(accelerator); const float eps = 1e-6f; double most = 0; var routes = new SortedSet<string>();
        foreach (var (rows, C, sets) in new[] { (6, 640, 2), (3, 96, 3), (5, 128, 1) })
        {
            var rng = new Random(rows * 31 + C); float[] Values(int n) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 4 - 2); return v; }
            float[] a = Values(rows * C), b = Values(rows * C), w = Values(sets * C);
            using var aBuf = accelerator.Allocate1D(a); using var bBuf = accelerator.Allocate1D(b); using var wBuf = accelerator.Allocate1D(w); using var sum = accelerator.Allocate1D<float>(rows * C); using var normed = accelerator.Allocate1D<float>(rows * C);
            async Task Same(string what, Func<int, double> x)
            {
                await accelerator.SynchronizeAsync(); var got = await normed.CopyToHostAsync<float>(0, rows * C);
                for (int r = 0; r < rows; r++)
                {
                    double all = 0; for (int i = 0; i < C; i++) all += x(r * C + i) * x(r * C + i); double inv = 1 / Math.Sqrt(all / C + eps);
                    for (int i = 0; i < C; i++) { double want = x(r * C + i) * inv * w[r % sets * C + i], off = Math.Abs(got[r * C + i] - want); most = Math.Max(most, off); if (!(off <= 5e-6)) throw new Exception($"{what}, {rows} x {C}, {sets} rows of weights: [{r},{i}] is {got[r * C + i]:G6}, not {want:G6}"); }
                }
            }
            norm.RMSNorm(aBuf.View, normed.View, wBuf.View, rows, C, eps, sets); await Same("the norm", i => a[i]); normed.MemSetToZero();
            bool saved = SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.AddRmsShuffle;
            try
            {
                foreach (bool shuffle in new[] { false, true })
                {
                    SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.AddRmsShuffle = shuffle; if (!norm.AddRMSNormFused(aBuf.View, bBuf.View, sum.View, normed.View, wBuf.View, rows, C, eps, sets)) break;
                    routes.Add(norm.LastAddRmsKernel); await Same($"sum and norm ({norm.LastAddRmsKernel})", i => a[i] + b[i]); normed.MemSetToZero();
                }
            }
            finally { SpawnDev.ILGPU.ML.Kernels.NormalizationKernels.AddRmsShuffle = saved; }
        }
        return $"largest deviation {most:E1}; sum and norm by {(routes.Count == 0 ? "two kernels" : string.Join(", ", routes))}";
    });
}
