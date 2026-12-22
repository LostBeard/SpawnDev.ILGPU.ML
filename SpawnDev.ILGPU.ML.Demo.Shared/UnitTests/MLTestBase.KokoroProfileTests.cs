using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A measurement, not a gate: which nodes one Kokoro sentence spends its time in, each with its own work (a sync after every node), by operator and the 25
    /// slowest with their shapes. Written for Wasm (2026-12-17: /tts takes 70 s there); runs on every backend but the CPU debug ones.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task<string> Profile_Kokoro_SlowestNodes() => await RunTest(async accelerator =>
    {
        RequireShippableTtsBackend(accelerator);
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var voice = KokoroVoicePack.FromBytes("af_heart", await http.GetByteArrayAsync($"{KokoroModelsBase}/voices/af_heart.bin"));
        KokoroPipeline pipeline;
        var js = SpawnDev.SpawnJS.SpawnJSRuntime.Instance;
        if (js != null && js.IsBrowser)
        {
            using var hub = new Hub.ModelHub(js);
            await using var stream = await hub.OpenStreamAsync(KokoroVoicePack.VoiceRepoId, "onnx/model.onnx") ?? throw new UnsupportedTestException("OPFS unavailable in this context");
            pipeline = await KokoroPipeline.CreateFromStreamAsync(accelerator, stream);
        }
        else pipeline = KokoroPipeline.Create(accelerator, await http.GetByteArrayAsync($"{KokoroModelsBase}/onnx/model.onnx"));
        using (pipeline)
        {
            await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice);   // compiles
            Console.WriteLine($"[KokoroResidency] memory after the compile sentence: {ResidencyMemory(accelerator)}");
            var plain = System.Diagnostics.Stopwatch.StartNew();
            var audio = await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice);
            plain.Stop();
            // Wasm: the same sentence with ILGPU's resident buffers off and on, twice over, so a drift of the machine does not read as a difference. Each time 5
            // sentences unmeasured, then 3 measured: ILGPU homes a buffer at its 4th read-only dispatch in a row (HomeFromUse), and a weight is read once a
            // sentence, so a run before the 5th sentence pays for the moves without the benefit (Data, 2026-12-20). The homes count must be flat over the 3.
            string resident = "";
            if (accelerator.AcceleratorType == AcceleratorType.Wasm)
            {
                bool saved = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersResident; var t = new List<string>();
                try
                {
                    foreach (bool on in new[] { false, true, false, true })
                    {
                        global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersResident = on;
                        for (int s = 0; s < 5; s++)   // settles; the memory line shows when the pages grow (Data, 12-21: held ranges creeping to the 1 GB cap)
                        {
                            await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice);
                            Console.WriteLine($"[KokoroResidency] {(on ? "on" : "off")} settle {s + 1}/5 memory: {ResidencyMemory(accelerator)}");
                        }
                        var wasm = (global::SpawnDev.ILGPU.Wasm.WasmAccelerator)accelerator;
                        for (int m = 1; m <= 3; m++)
                        {
                            string before = Residency(wasm);
                            var sw = System.Diagnostics.Stopwatch.StartNew(); await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice); sw.Stop();
                            t.Add($"{(on ? "on" : "off")} {sw.ElapsedMilliseconds}");
                            Console.WriteLine($"[KokoroResidency] {(on ? "on" : "off")} measured {m}/3 {sw.ElapsedMilliseconds} ms | before: {before} | after: {Residency(wasm)}");
                        }
                        // where a launch's time goes, as the qwen profile prints it: one more sentence with the dispatch profile on (after the timed three, so
                        // the profiling cannot touch their times)
                        bool profiled = global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled;
                        try
                        {
                            global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = true; global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Reset();
                            long piped = global::SpawnDev.ILGPU.Wasm.WasmAccelerator.PipelinedDispatchCount; string pbefore = Residency(wasm);
                            var swp = System.Diagnostics.Stopwatch.StartNew(); await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice); swp.Stop();
                            global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = false;
                            Console.WriteLine($"[KokoroResidency] {(on ? "on" : "off")} profiled {swp.ElapsedMilliseconds} ms, {(global::SpawnDev.ILGPU.Wasm.WasmAccelerator.PipelinedDispatchCount - piped)} pipelined [before: {pbefore}] [after: {Residency(wasm)}]: "
                                + global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Summary());
                        }
                        finally { global::SpawnDev.ILGPU.Wasm.WasmDispatchProfile.Enabled = profiled; }
                    }
                }
                finally { global::SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersResident = saved; }
                resident = $" (resident buffers {string.Join(", ", t)} ms)";
            }
            bool was = GraphExecutor.PerOpSync;
            try
            {
                GraphExecutor.PerOpSync = true; GraphExecutor.CapturedNodeTimingsMs = new();
                await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice);
                var ms = GraphExecutor.CapturedNodeTimingsMs; GraphExecutor.CapturedNodeTimingsMs = null;
                GraphExecutor.CapturedNodeInfo = new(); GraphExecutor.CapturedOutputs = new();   // the shapes, in a run of their own (the info comes with the outputs)
                await pipeline.SpeakTokensAsync(KokoroShorterTokens, voice);
                var info = GraphExecutor.CapturedNodeInfo;
                static string Op(string key) => key.Split('_') is { Length: > 1 } p ? p[1] : key;
                string ops = string.Join("  ", ms.GroupBy(k => Op(k.Key)).OrderByDescending(g => g.Sum(k => k.Value)).Take(14).Select(g => $"{g.Key}={g.Sum(k => k.Value):F0}ms/{g.Count()}"));
                static string Shapes(string s) => string.Join(" -> ", System.Text.RegularExpressions.Regex.Matches(s, @"shapes=(.*?)(?= \||$)").Select(m => m.Groups[1].Value));
                string nodes = string.Join("\n", ms.OrderByDescending(k => k.Value).Take(25).Select(k => $"  {k.Value,8:F0} ms  {k.Key} {Shapes(info.GetValueOrDefault(k.Key) ?? "")}"));
                return $"{accelerator.AcceleratorType}: {audio.Seconds:F2} s of speech in {plain.ElapsedMilliseconds} ms{resident}; {ms.Count} nodes, {ms.Values.Sum():F0} ms with a sync each\nBY OP: {ops}\n{nodes}";
            }
            finally { GraphExecutor.PerOpSync = was; GraphExecutor.CapturedNodeTimingsMs = null; GraphExecutor.CapturedNodeInfo = null; GraphExecutor.CapturedOutputs = null; }
        }
    });
    // ILGPU 5.4.89's residency counters, where the package has them
    // the browser publish trims a property nothing names: keep WasmAccelerator's public ones for this reflection read
    [System.Diagnostics.CodeAnalysis.DynamicDependency(System.Diagnostics.CodeAnalysis.DynamicallyAccessedMemberTypes.PublicProperties, typeof(global::SpawnDev.ILGPU.Wasm.WasmAccelerator))]
    private static string Residency(object accelerator) => accelerator.GetType().GetProperty("ResidencyDiagnostic")?.GetValue(accelerator) as string ?? "(no counters in this ILGPU)";

    /// <summary>Only the memory part of <see cref="Residency"/>: "pages N (M MB), grows G" (empty if this ILGPU prints none).</summary>
    private static string ResidencyMemory(object accelerator)
    {
        var m = System.Text.RegularExpressions.Regex.Match(Residency(accelerator), @"pages \d+ \(\d+ MB\), grows \d+");
        return m.Success ? m.Value : "(no memory counters)";
    }
}
