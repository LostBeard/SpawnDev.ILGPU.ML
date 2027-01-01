using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Several rows times Q4_K and Q6_K on the integer tensor instructions of RTX 20 cards (<see cref="FusedDequantMatMul.WholeRows"/>) against float64: every height of a warp's tile (8, 16, 24, 32 rows), full and not, more than one tile, numbers of outputs
    /// that do not fill the last warp, widths with fewer blocks than warps share, large values beside small ones and a part of zeros. Alone and as both products of a gate. An output's error as a part of |row| |matrix row|; what lies behind the outputs stays.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> WholeRows_MatchFloat64() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA with tensor cores");
        using var mm = new FusedDequantMatMul(accelerator); bool? saved = FusedDequantMatMul.WholeRows; double worst = 0, worstGated = 0; int products = 0;
        try
        {
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q6_K })
                foreach (var (K, N) in new[] { (512, 37), (1536, 16), (2560, 131), (5120, 50) })
                {
                    var rng = new Random(K + N + (int)type); int rowBytes = RowBytes(type, K); var raw = new[] { new byte[N * rowBytes], new byte[N * rowBytes] }; var rows = new[] { new float[N][], new float[N][] };
                    for (int w = 0; w < 2; w++) for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, raw[w], n * rowBytes, rowBytes); rows[w][n] = ReferenceDequant(type, one, K); }
                    using var wg = AllocatePadded(accelerator, raw[0]); using var wu = AllocatePadded(accelerator, raw[1]);
                    foreach (int M in new[] { 9, 16, 21, 32, 33, 64, 75 })
                    {
                        var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 100f : i % 5 == 0 ? 1e-3f : 1f) * (1 + i / K);
                        using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(M * N + 8); var wanted = new double[2][]; var size = new double[2][];
                        for (int w = 0; w < 2; w++)
                        {
                            wanted[w] = new double[M * N]; size[w] = new double[M * N];
                            Parallel.For(0, M, m => { for (int n = 0; n < N; n++) { double s = 0, a = 0, b = 0; var row = rows[w][n]; for (int k = 0; k < K; k++) { double p = x[m * K + k], q = row[k]; s += p * q; a += p * p; b += q * q; } wanted[w][m * N + n] = s; size[w][m * N + n] = Math.Max(Math.Sqrt(a * b), 1e-9); } });
                        }
                        foreach (var gate in new[] { GateKind.None, GateKind.Silu, GateKind.GeluTanh, GateKind.Gelu })
                        {
                            FusedDequantMatMul.WholeRows = true; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray()); string what = $"{type} {M} x {K} -> {N}, {gate}";
                            if (gate == GateKind.None) mm.Forward(xb.View, wg.View, ob.View.SubView(0, M * N), M, K, N, type); else if (!mm.ForwardGated(xb.View, wg.View, wu.View, type, ob.View.SubView(0, M * N), M, K, N, gate)) throw new Exception($"{what}: not taken");
                            if (mm.LastGemmKernel != $"mma-whole-{type}{(gate == GateKind.None ? "" : "-gated")}") throw new Exception($"{what}: ran {mm.LastGemmKernel}"); await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, M * N + 8); products++;
                            for (int i = 0; i < M * N; i++)
                            {
                                double g = wanted[0][i], u = wanted[1][i], off;
                                if (gate == GateKind.None) { off = Math.Abs(got[i] - g) / size[0][i]; worst = Math.Max(worst, off); }
                                else
                                {
                                    // the gate's slope is at most 1.13: what both products may be off by, through it
                                    double f = gate == GateKind.Silu ? g / (1 + Math.Exp(-g)) : gate == GateKind.GeluTanh ? .5 * g * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (g + .044715 * g * g * g))) : g * NormalCdf(g);
                                    off = Math.Abs(got[i] - f * u) / Math.Max(1.13 * size[0][i] * Math.Abs(u) + Math.Abs(f) * size[1][i], 1e-9); worstGated = Math.Max(worstGated, off);
                                }
                                if (!(off < 1e-4)) throw new Exception($"{what}: [{i / N}, {i % N}] = {got[i]:G9}, off by {off:E1}, products {g:G9}, {u:G9}");
                            }
                            for (int i = M * N; i < M * N + 8; i++) if (got[i] != -7f) throw new Exception($"{what}: wrote behind its outputs");
                        }
                    }
                }
        }
        finally { FusedDequantMatMul.WholeRows = saved; }
        return $"{products} products off by {worst:E1} of |row| |matrix row| at most, gated {worstGated:E1}";
        static double NormalCdf(double x) { double s = 0, a = Math.Max(-9, Math.Min(9, x)); const int Steps = 400; double h = a / Steps; for (int i = 0; i <= Steps; i++) s += Math.Exp(-(i * h) * (i * h) / 2) * (i == 0 || i == Steps ? 1 : i % 2 == 1 ? 4 : 2); return .5 + s * h / 3 / Math.Sqrt(2 * Math.PI); }
    });
}
