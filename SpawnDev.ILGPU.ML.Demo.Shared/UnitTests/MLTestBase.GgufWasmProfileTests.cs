using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A measurement, not a gate (browser lanes; written for Wasm, 2026-12-17: /ai-chat answered at 0.8 tokens a second on a 4-thread machine without a GPU): the
    /// demo's model (qwen2.5 0.5B Q8_0) and engine, decode speed, then one decode step with a sync after each node, by operator and the 20 slowest nodes.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel,WasmHeavy")]
    public async Task<string> Profile_GgufDecode_SlowestNodes() => await RunTestWithResult(async accelerator =>
    {
        var js = SpawnDev.SpawnJS.SpawnJSRuntime.Instance;
        if (js == null || !js.IsBrowser) throw new UnsupportedTestException("a browser measurement");
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");
        var client = new ModelsHostStreamLoader(http);
        try
        {
            using var cts = new System.Threading.CancellationTokenSource(TimeSpan.FromMinutes(12));
            var model = await client.OpenAsync("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf", deselect: false, cts.Token);
            await using (model.Stream)
            using (var pipe = await SpawnDev.ILGPU.ML.Pipelines.GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, model.Stream, maxSeqLen: 512, ct: cts.Token))
            {
                var greedy = new GenerationConfig { MaxNewTokens = 12, Strategy = "greedy" };
                await pipe.GenerateAsync(new[] { ("user", "Hi") }, config: new GenerationConfig { MaxNewTokens = 4, Strategy = "greedy" }, ct: cts.Token);   // compiles
                var stamps = new List<double>(); var sw = System.Diagnostics.Stopwatch.StartNew();
                await pipe.GenerateAsync(new[] { ("user", "Write one sentence about the ocean.") }, config: greedy,
                    onToken: (_, _) => { stamps.Add(sw.Elapsed.TotalMilliseconds); return Task.CompletedTask; }, ct: cts.Token);
                double decode = stamps.Count > 1 ? (stamps[^1] - stamps[0]) / (stamps.Count - 1) : double.NaN;
                // where a launch's time goes (Wasm): preparation, copies in and out, waiting for the workers
                string launches = "";
                if (accelerator.AcceleratorType == AcceleratorType.Wasm)
                {
                    bool timing = global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled, resident = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersResident;
                    try
                    {
                        foreach (bool on in new[] { false, true, false, true })   // ILGPU 5.4.87: buffers keep a place in the linear memory across launches
                        {
                            global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersResident = on;
                            await pipe.GenerateAsync(new[] { ("user", "Hi") }, config: new GenerationConfig { MaxNewTokens = 6, Strategy = "greedy" }, ct: cts.Token);   // settles: at least 5 tokens, ILGPU homes a weight at its 4th read
                            global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = true; global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Reset();
                            long piped = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.PipelinedDispatchCount;
                            var st = new List<double>(); var t = System.Diagnostics.Stopwatch.StartNew();
                            await pipe.GenerateAsync(new[] { ("user", "Write one sentence about the ocean.") }, config: new GenerationConfig { MaxNewTokens = 8, Strategy = "greedy" },
                                onToken: (_, _) => { st.Add(t.Elapsed.TotalMilliseconds); return Task.CompletedTask; }, ct: cts.Token);
                            global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = false;
                            double perToken = st.Count > 1 ? (st[^1] - st[0]) / (st.Count - 1) : double.NaN;
                            launches += $"\nRESIDENT {(on ? "on" : "off")} [{Residency(accelerator)}]: decode {perToken:F0} ms a token, {(global::SpawnDev.ILGPU.Wasm.WasmAccelerator.PipelinedDispatchCount - piped)} pipelined; "
                                + global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Summary();
                        }
                    }
                    finally { global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = timing; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersResident = resident; }
                }
                bool was = GraphExecutor.PerOpSync;
                try
                {
                    GraphExecutor.PerOpSync = true; GraphExecutor.CapturedNodeTimingsMs = new();
                    await pipe.GenerateAsync(new[] { ("user", "Write one sentence about the ocean.") }, config: new GenerationConfig { MaxNewTokens = 3, Strategy = "greedy" }, ct: cts.Token);
                    var ms = GraphExecutor.CapturedNodeTimingsMs;   // a node's key repeats every step: the last step's times
                    static string Op(string key) => key.Split('_') is { Length: > 1 } p ? p[1] : key;
                    string ops = string.Join("  ", ms.GroupBy(k => Op(k.Key)).OrderByDescending(g => g.Sum(k => k.Value)).Take(14).Select(g => $"{g.Key}={g.Sum(k => k.Value):F1}ms/{g.Count()}"));
                    string nodes = string.Join("\n", ms.OrderByDescending(k => k.Value).Take(20).Select(k => $"  {k.Value,8:F2} ms  {k.Key}"));
                    return $"{accelerator.AcceleratorType}: prefill {(stamps.Count > 0 ? stamps[0] : double.NaN):F0} ms, decode {decode:F1} ms a token ({stamps.Count} tokens); "
                        + $"one decode step with a sync each: {ms.Count} nodes, {ms.Values.Sum():F1} ms{launches}\nBY OP: {ops}\n{nodes}";
                }
                finally { GraphExecutor.PerOpSync = was; GraphExecutor.CapturedNodeTimingsMs = null; }
            }
        }
        catch (UnsupportedTestException) { throw; }
        catch (Exception ex) when (ex.Message.Contains("No connection") || ex.Message.Contains("network") || ex is TimeoutException)
        {
            throw new UnsupportedTestException($"Hub/network unavailable: {ex.Message}");
        }
        finally { await client.DisposeAsync(); }
    });

    /// <summary>A measurement: the chat model's decode on Wasm with 2 workers (what ILGPU gives a 4-thread machine, as the live demo's Windows 11 test machine has),
    /// the quantized multiply's work split both ways, and ILGPU's cost-based worker count on and off.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel,WasmHeavy")]
    public async Task<string> Profile_GgufDecode_TwoWorkers() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Wasm) throw new UnsupportedTestException("Wasm's worker count");
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");
        var client = new ModelsHostStreamLoader(http);
        using var two = await global::SpawnDev.ILGPU.Wasm.WasmAccelerator.Create(accelerator.Context, new global::SpawnDev.ILGPU.Wasm.Backend.WasmBackendOptions { WorkerCount = 2 });
        int savedRows = Kernels.FusedDequantMatMul.WasmWeightsPerThread; bool savedCost = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost;
        try
        {
            using var cts = new System.Threading.CancellationTokenSource(TimeSpan.FromMinutes(12));
            var model = await client.OpenAsync("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf", deselect: false, cts.Token);
            await using (model.Stream)
            using (var pipe = await SpawnDev.ILGPU.ML.Pipelines.GgufTextGenerationPipeline.CreateFromStreamAsync(two, model.Stream, maxSeqLen: 512, ct: cts.Token))
            {
                await pipe.GenerateAsync(new[] { ("user", "Hi") }, config: new GenerationConfig { MaxNewTokens = 4, Strategy = "greedy" }, ct: cts.Token);   // compiles
                var lines = new List<string> { $"{two.WorkerCount} workers" };
                foreach (var (rows, byCost) in new[] { (32768, true), (0, true), (32768, false), (0, false), (32768, true) })
                {
                    Kernels.FusedDequantMatMul.WasmWeightsPerThread = rows; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = byCost;
                    var stamps = new List<double>(); var sw = System.Diagnostics.Stopwatch.StartNew();
                    await pipe.GenerateAsync(new[] { ("user", "Write one sentence about the ocean.") }, config: new GenerationConfig { MaxNewTokens = 10, Strategy = "greedy" },
                        onToken: (_, _) => { stamps.Add(sw.Elapsed.TotalMilliseconds); return Task.CompletedTask; }, ct: cts.Token);
                    double decode = stamps.Count > 1 ? (stamps[^1] - stamps[0]) / (stamps.Count - 1) : double.NaN;
                    lines.Add($"{(rows > 0 ? "32K weights a thread" : "N/128 rows a thread")}, workers by {(byCost ? "cost" : "items")}: {decode:F0} ms a token");
                }
                return string.Join("; ", lines);
            }
        }
        catch (UnsupportedTestException) { throw; }
        catch (Exception ex) when (ex.Message.Contains("No connection") || ex.Message.Contains("network") || ex is TimeoutException)
        {
            throw new UnsupportedTestException($"Hub/network unavailable: {ex.Message}");
        }
        finally
        {
            Kernels.FusedDequantMatMul.WasmWeightsPerThread = savedRows; global::SpawnDev.ILGPU.Wasm.WasmAccelerator.SizeWorkersByCost = savedCost;
            await client.DisposeAsync();
        }
    });
}
