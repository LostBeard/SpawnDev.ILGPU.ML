using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Wasm runs plain attention on the per-query kernel, not on the GPU routes (256-thread groups with barriers, emulated on CPU workers): same result, and
    /// faster. 2026-12-16: /depth on Wasm had one attention past the 120 s dispatch watchdog. Depth Anything's shape (6 heads of 64) with fewer tokens.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task FusedAttention_Wasm_PerQueryMatchesAndBeatsTheGpuRoute() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's attention route");
        const int H = 6, D = 64, S = 400;
        var rnd = new Random(3);
        float[] R() => Enumerable.Range(0, H * S * D).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        using var q = accelerator.Allocate1D(R()); using var k = accelerator.Allocate1D(R()); using var v = accelerator.Allocate1D(R());
        using var o = accelerator.Allocate1D<float>(H * S * D);
        using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator);
        var op = reg.Resolve("FusedAttention")!;
        async Task<(float[] Out, double Ms)> Run(bool grouped)
        {
            bool was = FusedAttentionOperator.GroupedOnWasm;
            FusedAttentionOperator.GroupedOnWasm = grouped;
            try
            {
                double ms = 0;
                for (int pass = 0; pass < 2; pass++)   // the first pass compiles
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
                    ms = sw.Elapsed.TotalMilliseconds;
                }
                return (await o.CopyToHostAsync<float>(0, H * S * D), ms);
            }
            finally { FusedAttentionOperator.GroupedOnWasm = was; }
        }
        var gpu = await Run(true); var own = await Run(false);
        float worst = 0; for (int i = 0; i < own.Out.Length; i++) worst = Math.Max(worst, Math.Abs(own.Out[i] - gpu.Out[i]));
        Console.WriteLine($"[WasmAttention] {H} heads x {S} tokens x {D}: per-query {own.Ms:F0} ms, GPU route {gpu.Ms:F0} ms, max |d| {worst:E1}");
        if (own.Out.All(f => f == 0) || !(worst <= 1e-4f)) throw new Exception($"the per-query route differs from the GPU route by {worst:E2}");
        if (own.Ms > gpu.Ms) throw new Exception($"per-query {own.Ms:F0} ms is slower than the GPU route {gpu.Ms:F0} ms on Wasm: the routing is wrong");
    });
}
