using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="SparseKernels.ConvTaps"/> with neighbour tables of 9 and 27 taps (rows <see cref="SparseKernels.NbrStride"/> apart, LtxKernels.ZeroTable2 / ZeroTable3), in browser row chunks
    /// forced small (<see cref="DiTKernels.MaxLinearFlopsPerSubmit"/>: 7 chunks, none a multiple of the tile) against one call, bit for bit, and every row against a float64 host
    /// reference. 12-13: the chunks sliced the table at the tap count instead of the row stride, so a 9-tap convolution past one chunk read the wrong rows (TJ's LTX upscale grid).
    /// The desktop never chunks (the reference still holds there).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> ConvTaps_BrowserChunks_9And27Taps_MatchOneCall() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL) throw new UnsupportedTestException("the gather convolution needs shared memory or a row of stores per thread: not WebGL");
        var sk = new SparseKernels(accelerator); var lk = new LtxKernels(accelerator);
        const int T = 4, H = 10, W = 12, cin = 16, cout = 32, M = T * H * W;
        var rng = new Random(1213);
        var notes = new List<string>();
        foreach (int taps in new[] { 9, 27 })
        {
            using var nbr = accelerator.Allocate1D<int>((long)M * SparseKernels.NbrStride);
            if (taps == 27) lk.ZeroTable3(nbr.View, T, H, W); else lk.ZeroTable2(nbr.View, T, H, W);
            var xh = new float[(long)M * cin]; for (int i = 0; i < xh.Length; i++) xh[i] = (float)(rng.NextDouble() * 2 - 1);
            var wh = new Half[cout * taps * cin]; for (int i = 0; i < wh.Length; i++) wh[i] = (Half)(float)((rng.NextDouble() * 2 - 1) * 0.2);
            var bh = new Half[cout]; for (int i = 0; i < bh.Length; i++) bh[i] = (Half)(float)(rng.NextDouble() - 0.5);
            using var x = accelerator.Allocate1D(xh); using var wb = accelerator.Allocate1D(wh); using var bb = accelerator.Allocate1D(bh);
            using var o1 = accelerator.Allocate1D<float>((long)M * cout); using var o2 = accelerator.Allocate1D<float>((long)M * cout);
            long was = DiTKernels.MaxLinearFlopsPerSubmit;
            try
            {
                DiTKernels.MaxLinearFlopsPerSubmit = long.MaxValue / 4;
                sk.ConvTaps(x.View, nbr.View, wb.View, bb.View, o1.View, M, cin, cout, taps);                 // one call
                DiTKernels.MaxLinearFlopsPerSubmit = 77L * 2 * taps * cin * cout;                              // browser: chunks of 77 rows
                sk.ConvTaps(x.View, nbr.View, wb.View, bb.View, o2.View, M, cin, cout, taps);
            }
            finally { DiTKernels.MaxLinearFlopsPerSubmit = was; }
            var a1 = await o1.View.CopyToHostAsync(); var a2 = await o2.View.CopyToHostAsync(); var tb = await nbr.View.CopyToHostAsync();
            for (int i = 0; i < a1.Length; i++)
                if (BitConverter.SingleToInt32Bits(a1[i]) != BitConverter.SingleToInt32Bits(a2[i]))
                    throw new Exception($"{taps} taps: chunked differs from one call first at row {i / cout} (chunk {i / cout / 77}) col {i % cout}: {a2[i]} vs {a1[i]} on {accelerator.AcceleratorType}");
            // CUDA's gather GEMM rounds the activations to fp16 (MmaGemm.KernelF16Gather); elsewhere fp32
            double tol = accelerator.AcceleratorType == AcceleratorType.Cuda && DiTKernels.EnableTensorCores ? 5e-3 : 1e-5, worst = 0;
            for (int m = 0; m < M; m++)
                for (int n = 0; n < cout; n++)
                {
                    double acc = (float)bh[n];
                    for (int k = 0; k < taps; k++)
                    {
                        int src = tb[m * SparseKernels.NbrStride + k];
                        if (src < 0) continue;
                        for (int c = 0; c < cin; c++) acc += (double)xh[(long)src * cin + c] * (float)wh[(n * taps + k) * cin + c];
                    }
                    double err = Math.Abs(a1[(long)m * cout + n] - acc) / (1 + Math.Abs(acc));
                    if (!(err <= worst)) worst = double.IsNaN(err) ? double.PositiveInfinity : err;
                }
            if (worst > tol) throw new Exception($"{taps} taps: max rel err {worst:E2} vs float64 on {accelerator.AcceleratorType}");
            notes.Add($"{taps} taps: chunked == one call, {worst:E1} vs float64");
        }
        return $"ConvTaps {M} rows {cin}->{cout} ({(OperatingSystem.IsBrowser() ? "browser: 7 chunks of 77 rows" : "desktop: no chunks")}): " + string.Join("; ", notes);
    });
}
