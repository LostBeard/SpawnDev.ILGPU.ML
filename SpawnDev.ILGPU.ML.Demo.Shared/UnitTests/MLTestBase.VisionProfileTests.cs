using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>Measurements, not gates (browser lanes; written for Wasm, 2026-12-17: /depth and /remove-bg take 80-90 s on 4 CPU threads): the nodes of one run, each with
    /// a sync after it, by operator and the 25 slowest with their shapes.</summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task<string> Profile_DepthAnything_SlowestNodes() => await RunTest(accelerator => ProfileNodes(accelerator, ModelHub.KnownModels.DepthAnythingV2Small, "pixel_values", 518));

    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task<string> Profile_Rmbg_SlowestNodes() => await RunTest(accelerator => ProfileNodes(accelerator, ModelHub.KnownModels.RMBG14, null, 1024));

    private async Task<string> ProfileNodes(Accelerator accelerator, string repo, string? input, int size)
    {
        var js = SpawnDev.SpawnJS.SpawnJSRuntime.Instance;
        if (js == null || !js.IsBrowser) throw new UnsupportedTestException("a browser measurement");
        using var hub = new ModelHub(js);
        await using var stream = await hub.OpenStreamAsync(repo, ModelHub.KnownFiles.OnnxModel) ?? throw new UnsupportedTestException("OPFS unavailable in this context");
        var shape = new[] { 1, 3, size, size };
        using var session = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, stream, inputShapes: input == null ? null : new Dictionary<string, int[]> { [input] = shape });
        input ??= session.InputNames[0];
        var rnd = new Random(3);
        using var x = accelerator.Allocate1D(Enumerable.Range(0, 3 * size * size).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray());
        async Task Run() { await session.RunAsync(new Dictionary<string, Tensor> { [input] = new Tensor(x.View, shape) }); await accelerator.SynchronizeAsync(); }
        await Run();   // compiles
        var plain = System.Diagnostics.Stopwatch.StartNew(); await Run(); plain.Stop();
        // the same runs with ILGPU's older worker count (one per 65,536 items, whatever an item costs), and with its older buffer layout (by argument order)
        string workers = "";
        if (accelerator.AcceleratorType == AcceleratorType.Wasm)
        {
            var t = new List<string>();
            try
            {
                foreach (var (name, byCost, inPlace) in new[] { ("both", true, true), ("without workers by cost", false, true), ("without buffers in place", true, false), ("both", true, true) })
                {
                    global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = byCost; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersInPlace = inPlace;
                    await Run();   // the first run measures the kernels
                    long piped = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.PipelinedDispatchCount; global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Dispatches = 0;
                    var sw = System.Diagnostics.Stopwatch.StartNew(); await Run(); t.Add($"{name} {sw.ElapsedMilliseconds} ({(global::SpawnDev.ILGPU.Wasm.WasmAccelerator.PipelinedDispatchCount - piped)} pipelined)");
                }
                bool timing = global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled;
                try { global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = true; global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Reset(); await Run(); t.Add($"{(global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Dispatches)} timed dispatches"); }
                finally { global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = timing; }
            }
            finally { global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = true; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersInPlace = true; }
            workers = $" ({string.Join(", ", t)})";
        }
        bool was = GraphExecutor.PerOpSync;
        try
        {
            GraphExecutor.PerOpSync = true; GraphExecutor.CapturedNodeTimingsMs = new();
            await Run();
            var ms = GraphExecutor.CapturedNodeTimingsMs; GraphExecutor.CapturedNodeTimingsMs = null;
            GraphExecutor.CapturedNodeInfo = new(); GraphExecutor.CapturedOutputs = new();   // the shapes, in a run of their own
            await Run();
            var info = GraphExecutor.CapturedNodeInfo;
            static string Op(string key) => key.Split('_') is { Length: > 1 } p ? p[1] : key;
            static string Shapes(string s) => string.Join(" -> ", System.Text.RegularExpressions.Regex.Matches(s, @"shapes=(.*?)(?= \||$)").Select(m => m.Groups[1].Value));
            string ops = string.Join("  ", ms.GroupBy(k => Op(k.Key)).OrderByDescending(g => g.Sum(k => k.Value)).Take(14).Select(g => $"{g.Key}={g.Sum(k => k.Value):F0}ms/{g.Count()}"));
            string nodes = string.Join("\n", ms.OrderByDescending(k => k.Value).Take(25).Select(k => $"  {k.Value,8:F0} ms  {k.Key} {Shapes(info.GetValueOrDefault(k.Key) ?? "")}"));
            return $"{accelerator.AcceleratorType}: {plain.ElapsedMilliseconds} ms a run{workers}; {ms.Count} nodes, {ms.Values.Sum():F0} ms with a sync each\nBY OP: {ops}\n{nodes}";
        }
        finally { GraphExecutor.PerOpSync = was; GraphExecutor.CapturedNodeTimingsMs = null; GraphExecutor.CapturedNodeInfo = null; GraphExecutor.CapturedOutputs = null; }
    }

    /// <summary>A measurement: the convolutions of RMBG and Depth Anything by route, with ILGPU choosing the worker count by items and by cost.</summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task<string> Profile_WasmConv_Routes() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's convolution");
        var rnd = new Random(31); float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        using var conv = new Conv2DKernel(accelerator);
        var lines = new List<string>(); bool saved = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost;
        try
        {
            foreach (var (ic, size, oc, k) in new[] { (128, 512, 64, 3), (64, 512, 64, 3), (256, 256, 64, 3), (512, 128, 128, 3), (64, 128, 64, 3), (32, 256, 32, 3), (16, 128, 32, 5), (1024, 64, 256, 3),
                (256, 64, 512, 3), (256, 32, 256, 3), (512, 32, 512, 3), (256, 32, 512, 1), (64, 32, 64, 3), (512, 16, 512, 3), (64, 16, 64, 3), (16, 16, 16, 3), (32, 32, 32, 3), (32, 64, 32, 3), (128, 512, 1, 3), (128, 512, 4, 3), (128, 512, 8, 3), (32, 128, 4, 3), (32, 128, 8, 3), (64, 64, 8, 3), (32, 518, 32, 3), (384, 37, 384, 3) })
            {
                using var x = accelerator.Allocate1D(R(ic * size * size)); using var w = accelerator.Allocate1D(R(oc * ic * k * k)); using var b = accelerator.Allocate1D(R(oc));
                using var o = accelerator.Allocate1D<float>(oc * size * size);
                async Task<double> Time(bool own, bool packed, bool byCost)
                {
                    Kernels.WasmGemm.Enabled = own; Conv2DKernel.ForceWasmConv = own; Conv2DKernel.WasmConvPacked = packed; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = byCost;
                    double best = double.MaxValue; int passes = size <= 64 ? 12 : 4;
                    for (int pass = 0; pass < passes; pass++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        conv.Forward(x.View, w.View, b.View, o.View, ic, size, size, oc, k, k, 1, k / 2); await accelerator.SynchronizeAsync();
                        if (pass > 0) best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                    }
                    return best;
                }
                lines.Add($"{ic}->{oc} {size}x{size} k{k}: grouped {await Time(false, false, true):F1}, planes {await Time(true, false, false):F1} / {await Time(true, false, true):F1}, packed {await Time(true, true, false):F1} / {await Time(true, true, true):F1} ms");
            }
        }
        finally { Kernels.WasmGemm.Enabled = true; Conv2DKernel.ForceWasmConv = false; Conv2DKernel.WasmConvPacked = null; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = saved; }
        return "(workers by items / by cost)\n" + string.Join("\n", lines);
    });

    /// <summary>A measurement: what the packed convolution's copy and its extra dispatches cost (few output channels = almost only the copy), by strip size.</summary>
    [TestMethod(Timeout = 300000, Category = "HeavyModel")]
    public async Task<string> Profile_WasmConv_PackCost() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's convolution");
        using var conv = new Conv2DKernel(accelerator); var lines = new List<string>();
        async Task<string> Time(int ic, int size, int oc, int k, bool packed, long strip, int passes)
        {
            using var x = accelerator.Allocate1D<float>(ic * size * size); using var w = accelerator.Allocate1D<float>(oc * ic * k * k); using var b = accelerator.Allocate1D<float>(oc); using var o = accelerator.Allocate1D<float>(oc * size * size);
            x.View.MemSetToZero(); w.View.MemSetToZero(); b.View.MemSetToZero(); await accelerator.SynchronizeAsync();
            Conv2DKernel.WasmConvPacked = packed; Conv2DKernel.WasmConvPackFloats = strip;
            var ms = new List<double>();
            for (int pass = 0; pass < passes; pass++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew(); conv.Forward(x.View, w.View, b.View, o.View, ic, size, size, oc, k, k, 1, k / 2); double sent = sw.Elapsed.TotalMilliseconds;
                await accelerator.SynchronizeAsync(); ms.Add(sw.Elapsed.TotalMilliseconds);
            }
            ms.RemoveRange(0, passes / 3); ms.Sort();
            return $"{ms[0]:F1} (median {ms[ms.Count / 2]:F1})";
        }
        Conv2DKernel.ForceWasmConv = true;
        try
        {
            foreach (long strip in new[] { 1L << 20, 1L << 22, 1L << 24, 1L << 26 })
                lines.Add($"128 channels 512x512 k3, strips of {strip >> 10} K floats: to 4 {await Time(128, 512, 4, 3, true, strip, 5)}, to 64 {await Time(128, 512, 64, 3, true, strip, 4)} ms");
            foreach (bool pipeline in new[] { true, false })
                foreach (var (ic, size, oc) in new[] { (16, 16, 16), (64, 32, 64) })
                {
                    global::SpawnDev.ILGPU.Wasm.WasmAccelerator.EnablePipelinedDispatch = pipeline;
                    long Count() => global::SpawnDev.ILGPU.Wasm.WasmAccelerator.PipelinedDispatchCount;
                    long c0 = Count(); string planes = await Time(ic, size, oc, 3, false, 1L << 22, 40); long c1 = Count(); string packed = await Time(ic, size, oc, 3, true, 1L << 22, 40); long c2 = Count();
                    lines.Add($"pipeline {pipeline}, {ic}->{oc} {size}x{size} k3, 40 passes: one launch {planes} ({c1 - c0} pipelined), two launches {packed} ({c2 - c1} pipelined) ms");
                }
        }
        finally { Conv2DKernel.ForceWasmConv = false; Conv2DKernel.WasmConvPacked = null; Conv2DKernel.WasmConvPackFloats = 16L << 20; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.EnablePipelinedDispatch = true; }
        return string.Join("\n", lines);
    });

    /// <summary>A measurement: a quantized matrix multiply on Wasm (its kernels use thread groups, which Wasm emulates) against the fp32 one of the same size. Qwen 0.5B's
    /// feed-forward shape, one row (a decode step) and 64 (a prompt).</summary>
    [TestMethod(Timeout = 300000, Category = "HeavyModel")]
    public async Task<string> Profile_WasmQuantizedMatMul() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's quantized multiply");
        const int K = 1024, N = 4864; var rnd = new Random(43); var lines = new List<string>();
        using var fused = new Kernels.FusedDequantMatMul(accelerator); var gemm = new Kernels.WasmGemm(accelerator);
        using var a = accelerator.Allocate1D(Enumerable.Range(0, 64 * K).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray()); using var o = accelerator.Allocate1D<float>(64 * N);
        async Task<double> Best(Action run)
        {
            double best = double.MaxValue;
            for (int pass = 0; pass < 5; pass++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew(); run(); await accelerator.SynchronizeAsync();
                if (pass > 0) best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
            }
            return best;
        }
        using (var w = accelerator.Allocate1D(Enumerable.Range(0, K * N).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray()))
            foreach (int M in new[] { 1, 64 })
                lines.Add($"fp32 {M}x{K}x{N}: {await Best(() => gemm.Multiply(a.View, w.View, o.View, 1, M, K, N)):F1} ms");
        foreach (var (type, blockElems, blockBytes) in new[] { (GGUF.GGMLType.Q4_K, 256, 144), (GGUF.GGMLType.Q6_K, 256, 210), (GGUF.GGMLType.Q8_0, 32, 34) })
        {
            var bytes = new byte[((long)K * N / blockElems * blockBytes + 3) / 4 * 4]; rnd.NextBytes(bytes);
            using var w = accelerator.Allocate1D(bytes);
            foreach (int M in new[] { 1, 64 })
                lines.Add($"{type} {M}x{K}x{N}: {await Best(() => fused.Forward(a.View, w.View, o.View, M, K, N, type)):F1} ms");
        }
        return string.Join("\n", lines);
    });
}
