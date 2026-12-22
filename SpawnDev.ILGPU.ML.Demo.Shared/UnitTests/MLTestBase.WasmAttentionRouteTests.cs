using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Wasm's three ways through plain attention: as matrix multiplies (its default), the per-query kernel, and the GPU route (256-thread groups with barriers, emulated
    /// on CPU workers; 2026-12-16: /depth had one such attention past the 120 s dispatch watchdog on a 4-thread machine). Same result, and the default is the fastest.
    /// Depth Anything's shape (6 heads of 64) with fewer tokens, its full 1,370 tokens, and shapes below WasmMinPairsPerHead, which stay on the per-query kernel.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task<string> FusedAttention_Wasm_DefaultRouteMatchesAndIsTheFastest() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's attention route");
        var rnd = new Random(3); var notes = new List<string>();
        using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator);
        var op = reg.Resolve("FusedAttention")!;
        foreach (var (H, S, D, gpuToo) in new[] { (6, 400, 64, true), (6, 1370, 64, false), (6, 128, 64, false), (6, 192, 64, false), (6, 256, 64, false), (6, 320, 64, false), (3, 130, 40, false) })
        {
            float[] R() => Enumerable.Range(0, H * S * D).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
            using var q = accelerator.Allocate1D(R()); using var k = accelerator.Allocate1D(R()); using var v = accelerator.Allocate1D(R());
            using var o = accelerator.Allocate1D<float>(H * S * D);
            async Task<(float[] Out, double Ms, long Gemm)> Run(bool grouped, bool gemm, int passes = 4)
            {
                FusedAttentionOperator.GroupedOnWasm = grouped; Kernels.GemmAttention.Enabled = gemm;
                long before = Kernels.GemmAttention.Calls; double best = double.MaxValue;
                for (int pass = 0; pass < passes; pass++)   // the first pass compiles
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    await op.ExecuteAsync(new OnnxOpContext
                    {
                        Inputs = new[] { new Tensor(q.View, new[] { 1, H, S, D }), new Tensor(k.View, new[] { 1, H, S, D }), new Tensor(v.View, new[] { 1, H, S, D }) },
                        Outputs = new[] { new Tensor(o.View, new[] { 1, H, S, D }) },
                        Attributes = new Dictionary<string, object> { ["causal"] = 0L },
                        Pool = pool, InputNames = new[] { "q", "k", "v" }, ConstantValues = new Dictionary<string, float[]>(),
                    });
                    await accelerator.SynchronizeAsync();
                    if (pass > 0) best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                }
                return (await o.CopyToHostAsync<float>(0, H * S * D), best, Kernels.GemmAttention.Calls - before);
            }
            try
            {
                var own = await Run(false, true); var perQuery = await Run(false, false);
                var gpu = gpuToo ? await Run(true, false, passes: 2) : default;   // ~12.6 s a pass on 12 threads against 0.03 s: one timed pass decides that (four took a 4-core PC past the time limit)
                string note = $"{H} heads x {S} tokens x {D}: default {own.Ms:F1} ms, per-query {perQuery.Ms:F1}" + (gpuToo ? $", GPU route {gpu.Ms:F0}" : "");
                notes.Add(note);
                long wantGemm = (long)S * S >= Kernels.GemmAttention.WasmMinPairsPerHead ? 4 : 0;   // below the limit the per-query kernel is the default
                if (own.Gemm != wantGemm || perQuery.Gemm != 0) throw new Exception($"{note}: the multiply route ran {own.Gemm} / {perQuery.Gemm} times, expected {wantGemm} / 0");
                foreach (var other in gpuToo ? new[] { perQuery, gpu } : new[] { perQuery })
                {
                    float worst = 0; for (int i = 0; i < own.Out.Length; i++) worst = Math.Max(worst, Math.Abs(own.Out[i] - other.Out[i]));
                    if (own.Out.All(f => f == 0) || !(worst <= 1e-4f)) throw new Exception($"{note}: the routes differ by {worst:E2}");
                    // below the limit the default IS the per-query kernel: two timings of the same code, which differed by up to 1.6x (2026-12-21, 12-22)
                    if (wantGemm > 0 && own.Ms > 1.2 * other.Ms) throw new Exception($"{note}: the default is not the fastest");
                }
            }
            finally { FusedAttentionOperator.GroupedOnWasm = false; Kernels.GemmAttention.Enabled = true; }
        }
        return string.Join("; ", notes);
    });
}
