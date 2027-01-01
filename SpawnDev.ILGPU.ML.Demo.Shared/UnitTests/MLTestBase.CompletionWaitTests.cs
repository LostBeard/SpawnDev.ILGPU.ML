using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="InferenceSession.SkipCompletionWait"/>: a run that SUBMITS instead of awaiting completion must still be
    /// correct for a caller that only does more GPU work. Run A is submitted, its input buffer is overwritten with
    /// garbage straight away (before A has necessarily executed), run B follows on the same session, and only then are
    /// both outputs read. WebGPU's single queue must keep A's dispatches ahead of the overwrite and B's work - a skip
    /// that broke the order shows as a corrupted A. Elsewhere the flag is ignored (the run still waits).
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Session_SkipCompletionWait_QueueOrderedAndCorrect()
    {
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");
        var json = await http.GetStringAsync("references/fusion/erf_gelu.json");
        var modelBytes = await http.GetByteArrayAsync("references/fusion/erf_gelu.onnx");
        using var doc = JsonDocument.Parse(json);
        var x = doc.RootElement.GetProperty("inputs").GetProperty("X").GetProperty("data").EnumerateArray().Select(FixtureFloat).ToArray();
        var expected = doc.RootElement.GetProperty("outputs").GetProperty("Y").GetProperty("data").EnumerateArray().Select(FixtureFloat).ToArray();

        await RunTest(async accelerator =>
        {
            using var ms = new MemoryStream(modelBytes);
            using var session = await InferenceSession.CreateFromStreamAsync(accelerator, ms,
                inputShapes: new Dictionary<string, int[]> { ["X"] = new[] { 8, 16 } });
            session.SkipCompletionWait = true;
            using var xa = accelerator.Allocate1D(x);
            using var xb = accelerator.Allocate1D(x);
            var outA = await session.RunAsync(new Dictionary<string, Tensor> { ["X"] = new Tensor(xa.View, new[] { 8, 16 }) });
            bool skipped = session.LastRunCompletionWaitSkipped;
            bool expectSkip = accelerator.AcceleratorType == AcceleratorType.WebGPU;
            if (skipped != expectSkip)
                throw new Exception($"completion wait skipped={skipped} on {BackendName}, expected {expectSkip} (WebGPU only)");
            // Garbage into A's input, right after the run returned. On a browser buffer through CopyFromJS = an IMMEDIATE
            // queue.writeBuffer (a small CopyFromCPU would be recorded in the pending batch instead). It must land after
            // A's dispatches - SpawnDev.ILGPU submits pending work before any host write (FlushBeforeHostWrite), which is
            // what makes skipping the completion wait safe for a caller that keeps writing inputs.
            var garbage = Enumerable.Repeat(1e6f, x.Length).ToArray();
            if (xa.Buffer is SpawnDev.ILGPU.IBrowserMemoryBuffer browserBuffer)
            {
                using var js = new SpawnDev.SpawnJS.JSObjects.Float32Array(garbage);
                browserBuffer.CopyFromJS(js);
            }
            else xa.CopyFromCPU(garbage);
            var outB = await session.RunAsync(new Dictionary<string, Tensor> { ["X"] = new Tensor(xb.View, new[] { 8, 16 }) });
            foreach (var (name, outs) in new[] { ("A", outA), ("B", outB) })
            {
                using var host = accelerator.Allocate1D<float>(expected.Length);
                await host.View.CopyFromAsync(outs["Y"].Data.SubView(0, expected.Length));
                await accelerator.SynchronizeAsync();
                var got = await host.CopyToHostAsync<float>(0, expected.Length);
                double worst = 0, scale = expected.Max(v => Math.Abs((double)v));
                for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(got[i] - expected[i]) / scale);
                if (worst > 1e-5)
                    throw new Exception($"run {name}: max |d| / max|y| {worst:E2} vs onnxruntime on {BackendName} (completion wait skipped: {skipped})");
            }
            session.ReturnOutputs(outA);
            session.ReturnOutputs(outB);
        });
    }

    /// <summary>
    /// CUDA: a prompt and the steps behind it are queued without one wait for the card, the small kernel parameters included, and have the bits they have with a wait at every drain point and at the end of each run. The drain points are eight nodes apart here, and the buffers go round many times.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Session_OnCuda_QueuesAheadWithTheSameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("how CUDA runs are queued");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf");
        var tokens = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma4e-tiny.expected.json")).RootElement.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray(); var saved = (Graph.GraphExecutor.CudaDrainsWait, Graph.GraphExecutor.SyncIntervalNodes); float[]? first = null; int most = 0, runs = 0;
        try
        {
            Graph.GraphExecutor.SyncIntervalNodes = 8;
            foreach (bool waits in new[] { true, false, false, true })
            {
                Graph.GraphExecutor.CudaDrainsWait = waits; using var session = InferenceSession.CreateFromGGUF(accelerator, bytes); session.SkipCompletionWaitOnCuda = true; using var kv = Qwen4KvCache(accelerator, bytes, 64); session.EnableGGUFDecode(kv); var rows = new List<float>();
                try
                {
                    for (int again = 0; again < 3; again++)
                    {
                        session.ResetGGUFDecode();
                        for (int at = 0; at < tokens.Length; at = Math.Max(at + 1, 9))
                        {
                            var part = tokens[at..(at == 0 ? 9 : at + 1)]; using var ids = accelerator.Allocate1D(part); var l = (await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, part.Length }, "input_ids") }))["logits"]; int waited = Graph.GraphExecutor.LastRunDeviceWaits; most = Math.Max(most, waited); runs++;
                            if (waits ? waited < 3 : waited != 0) throw new Exception($"{part.Length} tokens at {at}, waits {waits}: waited {waited} times");
                            using var kept = accelerator.Allocate1D<float>(l.ElementCount); kept.View.CopyFrom(l.Data.SubView(0, l.ElementCount)); rows.AddRange(await kept.CopyToHostAsync<float>(0, l.ElementCount));
                        }
                    }
                }
                finally { session.DisableGGUFDecode(); }
                var got = rows.ToArray(); if (got.Any(v => !float.IsFinite(v)) || got.Distinct().Count() < 100) throw new Exception("no logits to compare"); first ??= got; if (got.Length != first.Length) throw new Exception($"{got.Length} logits, {first.Length} before");
                for (int i = 0; i < got.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(first[i])) throw new Exception($"waits {waits}: logit {i} of {got.Length} is {got[i]:G9}, with waits {first[i]:G9}");
            }
        }
        finally { (Graph.GraphExecutor.CudaDrainsWait, Graph.GraphExecutor.SyncIntervalNodes) = saved; }
        return $"{runs} runs, {first!.Length} logits with the same bits; waits a run: up to {most} before, 0 now";
    });

    /// <summary>WebGPU: a prompt and the steps behind it wait once less for the device than with <see cref="InferenceSession.SkipCompletionWait"/> off, and have the same bits.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Session_DecodeSteps_SkipTheWaitAtTheEnd() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("how WebGPU runs end");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf");
        var tokens = JsonDocument.Parse(await http.GetStringAsync("test-models/gemma4e-tiny.expected.json")).RootElement.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        float[]? first = null; int[]? firstWaits = null;
        foreach (bool skips in new[] { false, true, true })
        {
            using var session = InferenceSession.CreateFromGGUF(accelerator, bytes); session.SkipCompletionWait = skips; using var kv = Qwen4KvCache(accelerator, bytes, 64); session.EnableGGUFDecode(kv); var rows = new List<float>(); var waits = new List<int>();
            try
            {
                for (int again = 0; again < 2; again++)
                {
                    session.ResetGGUFDecode();
                    for (int at = 0; at < tokens.Length; at = Math.Max(at + 1, 9))
                    {
                        var part = tokens[at..(at == 0 ? 9 : at + 1)]; using var ids = accelerator.Allocate1D(part); var l = (await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, part.Length }, "input_ids") }))["logits"]; waits.Add(Graph.GraphExecutor.LastRunDeviceWaits);
                        using var kept = accelerator.Allocate1D<float>(l.ElementCount); kept.View.CopyFrom(l.Data.SubView(0, l.ElementCount)); rows.AddRange(await kept.CopyToHostAsync<float>(0, l.ElementCount));
                    }
                }
            }
            finally { session.DisableGGUFDecode(); }
            if (first == null) { first = rows.ToArray(); firstWaits = waits.ToArray(); if (first.Any(v => !float.IsFinite(v)) || first.Distinct().Count() < 100) throw new Exception("no logits to compare"); continue; }
            if (waits.Count != firstWaits!.Length || rows.Count != first.Length) throw new Exception($"{waits.Count} runs with {rows.Count} logits, {firstWaits.Length} with {first.Length} before");
            for (int r = 0; r < waits.Count; r++) if (waits[r] != firstWaits[r] - 1) throw new Exception($"run {r}: waited {waits[r]} times, {firstWaits[r]} with the wait at the end");
            for (int i = 0; i < rows.Count; i++) if (BitConverter.SingleToInt32Bits(rows[i]) != BitConverter.SingleToInt32Bits(first[i])) throw new Exception($"logit {i} is {rows[i]:G9}, with the wait {first[i]:G9}");
        }
        return $"{firstWaits!.Length} runs, {first!.Length} logits with the same bits; waits a run: {firstWaits.Max()} before, {firstWaits.Max() - 1} now";
    });
}
