using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using UV = ILGPU.Runtime.ArrayView1D<uint, ILGPU.Stride1D.Dense>;
using IV = ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Every tiled GEMM (bf16 / f16 weights, dense / gathered rows, and the f16 one in two halves) against the host, bit for bit: matrices smaller than a tile, at its edges and one past them, where a thread's 8 rows and columns lie partly
    /// outside; with and without a bias (the halves: with its low half, too); no residual, one from another buffer, one in place; every activation. What lies behind the result stays as it was.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task TiledGemm_EveryKind_EdgesResidualsActivations() => await RunTest(async accelerator =>
    {
        if (!DiTKernels.TiledOn(accelerator, TiledGemm.BK)) throw new UnsupportedTestException("this device does not run the tiled GEMMs");
        const int Guard = 64; const float Mark = -12345f; var rng = new Random(11); int cases = 0;
        float Small() => rng.Next(-8, 9) / 8f;      // products and sums of these are exact in fp32: the order of the additions does not matter
        foreach (var (name, mode) in new[] { ("bf16", TiledGemm.ModeBf16), ("f16", TiledGemm.ModeF16), ("bf16 gathered", TiledGemm.ModeBf16 | TiledGemm.ModeGather), ("f16 gathered", TiledGemm.ModeF16 | TiledGemm.ModeGather), ("f16 halves gathered", -1) })
        {
            bool split = mode < 0, f16 = split || (mode & TiledGemm.ModeF16) != 0, gather = split || (mode & TiledGemm.ModeGather) != 0;
            var one = split ? null : accelerator.LoadStreamKernel<FV, UV, UV, FV, FV, IV, int, int, int, int, int, int, int>(TiledGemm.For(accelerator, mode));
            var two = split ? accelerator.LoadStreamKernel<FV, UV, UV, UV, UV, FV, IV, int, int, int, int, int>(TiledGemm.ForGatherF16Split(accelerator)) : null;
            uint Bits(float v) => f16 ? Interop.FloatAsInt((global::ILGPU.Half)v) : (uint)(Interop.FloatAsInt(v) >> 16);
            uint[] Pack(float[] v) { var u = new uint[(v.Length + 1) / 2]; for (int i = 0; i < v.Length; i++) u[i >> 1] |= Bits(v[i]) << (16 * (i & 1)); return u; }
            foreach (var (M, K, N) in new[] { (1, 8, 1), (3, 16, 5), (64, 8, 65), (68, 24, 63), (127, 8, 4), (128, 16, 128), (129, 8, 130), (197, 24, 261) })
            {
                const int Cin = 8; int taps = gather ? K / Cin : 0, rowsIn = gather ? M + 3 : M;
                var x = new float[rowsIn * (gather ? Cin : K)]; for (int i = 0; i < x.Length; i++) x[i] = Small();
                var w = new float[N * K]; for (int i = 0; i < w.Length; i++) w[i] = Small();
                var lo = new float[N * K]; if (split) for (int i = 0; i < lo.Length; i++) lo[i] = rng.Next(-3, 4) / 64f;
                var b = new float[N]; for (int i = 0; i < N; i++) b[i] = Small();
                var blo = new float[N]; for (int i = 0; i < N; i++) blo[i] = rng.Next(-3, 4) / 64f;
                var nbr = new int[M * 27]; for (int i = 0; i < nbr.Length; i++) nbr[i] = rng.Next(5) == 0 ? -1 : rng.Next(rowsIn);
                var res = new float[M * N]; for (int i = 0; i < res.Length; i++) res[i] = Small();
                var sum = new float[M * N];
                for (int m = 0; m < M; m++) for (int n = 0; n < N; n++)
                {
                    float s = 0; for (int k = 0; k < K; k++) { float a = !gather ? x[m * K + k] : nbr[m * 27 + k / Cin] is >= 0 and var r ? x[r * Cin + k % Cin] : 0f; s += a * (w[n * K + k] + lo[n * K + k]); }
                    sum[m * N + n] = s;
                }
                using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(Pack(w)); using var lb = accelerator.Allocate1D(Pack(lo)); using var bb = accelerator.Allocate1D(Pack(b)); using var lbb = accelerator.Allocate1D(Pack(blo));
                using var nb = accelerator.Allocate1D(nbr); using var rb = accelerator.Allocate1D(res); using var none = accelerator.Allocate1D(new float[1]); using var ob = accelerator.Allocate1D<float>(M * N + Guard);
                var empty = new float[M * N + Guard]; System.Array.Fill(empty, Mark); var before = (float[])empty.Clone(); res.CopyTo(before, 0);     // the output holds the residual only where it is taken from there
                var cfg = new KernelConfig((M + TiledGemm.BM - 1) / TiledGemm.BM * ((N + TiledGemm.BN - 1) / TiledGemm.BN), TiledGemm.Threads);
                foreach (int hasBias in split ? new[] { 3, 1, 0 } : new[] { 1, 0 }) foreach (int hasRes in split ? new[] { 0, 2 } : new[] { 0, 1, 2 }) for (int act = 0; act < 4; act++)
                {
                    if (act > 0 && hasBias == 0) continue;
                    ob.CopyFromCPU(hasRes == 2 ? before : empty);
                    if (split) two!(cfg, xb.View, wb.View, lb.View, bb.View, lbb.View, ob.View, nb.View, M, K, N, Cin, TiledGemm.SplitFlags(hasBias, hasRes, act));
                    else one!(cfg, xb.View, wb.View, bb.View, ob.View, hasRes == 1 ? rb.View : none.View, nb.View, M, K, N, gather ? Cin : 0, hasBias, act, hasRes);
                    var got = await ob.CopyToHostAsync<float>(); cases++;
                    for (int i = 0; i < got.Length; i++)
                    {
                        float want = i >= M * N ? Mark : KernelMath.Activate(sum[i] + (hasBias != 0 ? b[i % N] : 0f) + (hasBias == 3 ? blo[i % N] : 0f), act) + (hasRes == 0 ? 0f : res[i]);
                        // the activations' exp is the device's own: near, not equal
                        if (act == 0 || i >= M * N ? got[i] != want : !(MathF.Abs(got[i] - want) <= 2e-4f * (1f + MathF.Abs(want))))
                            throw new Exception($"{name} {M}x{K}x{N}, bias {hasBias}, residual {hasRes}, activation {act}: {(i >= M * N ? $"{i - M * N} behind the result" : $"[{i / N},{i % N}]")} is {got[i]:R}, not {want:R}");
                    }
                }
            }
        }
        Console.WriteLine($"[TiledGemm] {accelerator.AcceleratorType}: {cases} cases right, {TiledGemm.For(accelerator, TiledGemm.ModeBf16).Method.Name}");
    });
}
