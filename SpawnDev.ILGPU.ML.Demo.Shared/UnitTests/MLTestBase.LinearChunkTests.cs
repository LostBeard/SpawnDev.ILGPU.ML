using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="DiTKernels.Linear"/> in row chunks (12-07 audit: past int.MaxValue elements its fallback's int M * N extent wrapped silently; FLUX.2's single-block projection is 27,648 wide)
    /// against one call, with the chunk limit lowered so the chunked path runs at a size a device holds: 300 rows in chunks of 70 (the last 20, still on the same kernel family: GEMV is below
    /// 4 rows, the tensor cores from 16), bias and GELU on. Bit for bit: each row is the same sum in either case. Red check: a chunk loop that skips its last partial chunk leaves rows at zero.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task DiT_Linear_RowChunks_MatchOneCall() => await RunTest(async accelerator =>
    {
        const int M = 300, K = 256, N = 192;
        var rng = new Random(9);
        var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var wf = new BFloat16[N * K]; for (int i = 0; i < wf.Length; i++) wf[i] = (BFloat16)(float)((rng.NextDouble() * 2 - 1) * 0.1);
        var bf = new BFloat16[N]; for (int i = 0; i < N; i++) bf[i] = (BFloat16)(float)(rng.NextDouble() - 0.5);
        var dk = new DiTKernels(accelerator);
        using var xd = accelerator.Allocate1D(x); using var wd = accelerator.Allocate1D(wf); using var bd = accelerator.Allocate1D(bf);
        using var whole = accelerator.Allocate1D<float>(M * N); using var chunked = accelerator.Allocate1D<float>(M * N);
        long saved = DiTKernels.LinearChunkElements;
        try
        {
            dk.Linear(xd.View, wd.View, bd.View, whole.View, M, K, N, DiTKernels.Act.GeluTanh);
            DiTKernels.LinearChunkElements = 70L * K;                                       // rows = 70K / max(K, N) = 70
            dk.Linear(xd.View, wd.View, bd.View, chunked.View, M, K, N, DiTKernels.Act.GeluTanh);
        }
        finally { DiTKernels.LinearChunkElements = saved; }
        await accelerator.SynchronizeAsync();
        var a = await whole.View.CopyToHostAsync(); var b = await chunked.View.CopyToHostAsync();
        int differ = 0; double mag = 0;
        for (int i = 0; i < a.Length; i++) { if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) differ++; mag = Math.Max(mag, Math.Abs(a[i])); }
        string line = $"{M} x {K} -> {N} in chunks of 70 rows: {differ} of {a.Length} values differ (max |x| {mag:F3})";
        Console.WriteLine("[DiT] linear row chunks " + accelerator.AcceleratorType + ": " + line);
        if (differ != 0 || mag < 0.01) throw new Exception("chunked Linear differs from one call: " + line);
        return line;
    });
}
