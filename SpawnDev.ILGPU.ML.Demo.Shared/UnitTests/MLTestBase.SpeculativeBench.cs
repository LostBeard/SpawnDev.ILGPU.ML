using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;
using System.Diagnostics;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Speculative decoding's speed (a benchmark, not a gate; Plans/speculative-decoding-2026-11-29.md test 3): a target and a draft of one family from this
    /// machine's Ollama cache (env SPEC_BENCH_TARGET / SPEC_BENCH_DRAFT, default qwen3:8b / qwen3:1.7b), greedy, 128 new tokens after a warm run. Plain decode
    /// (<see cref="GgufBatchDecoder.GenerateAsync"/>) against <see cref="SpeculativeGenerator"/> at k = 2, 4, 6: tokens/s, acceptance, and whether the tokens
    /// are the same (the check runs the prefill kernels, plain decode the decode kernels: a near tie may flip, which is reported, not failed). Desktop lanes.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Bench_SpeculativeDecoding_Rate() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser() || accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL))
            throw new UnsupportedTestException("reads the local Ollama cache (CUDA / OpenCL lanes)");
        string root = Environment.GetEnvironmentVariable("OLLAMA_MODELS") is { Length: > 0 } env ? env
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".ollama", "models");
        string? Blob(string spec)
        {
            var parts = spec.Split(':');
            var manifest = Path.Combine(root, "manifests", "registry.ollama.ai", "library", parts[0], parts[1]);
            if (!File.Exists(manifest)) return null;
            using var doc = JsonDocument.Parse(File.ReadAllText(manifest));
            foreach (var layer in doc.RootElement.GetProperty("layers").EnumerateArray())
                if (layer.GetProperty("mediaType").GetString()!.EndsWith(".model"))
                    return Path.Combine(root, "blobs", layer.GetProperty("digest").GetString()!.Replace(':', '-'));
            return null;
        }
        string targetSpec = Environment.GetEnvironmentVariable("SPEC_BENCH_TARGET") is { Length: > 0 } t ? t : "qwen3:8b";
        string draftSpec = Environment.GetEnvironmentVariable("SPEC_BENCH_DRAFT") is { Length: > 0 } d ? d : "qwen3:1.7b";
        var tPath = Blob(targetSpec); var dPath = Blob(draftSpec);
        if (tPath == null || !File.Exists(tPath) || dPath == null || !File.Exists(dPath)) throw new UnsupportedTestException($"{targetSpec} / {draftSpec} not in the Ollama cache");

        const int MaxNew = 128, MaxSeq = 1024;
        GgufBatchDecoder Open(string path) => GgufBatchDecoder.CreateAsync(accelerator, new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true), MaxSeq, 8).GetAwaiter().GetResult();
        using var target = await Task.Run(() => Open(tPath));
        using var draft = await Task.Run(() => Open(dPath));
        var tok = SentencePieceTokenizer.FromGGUF(target.Model)!;
        var q = new List<(string, string)> { ("user", "Explain how a lighthouse lens focuses light, step by step, in plain words.") };
        var (prompt, stopIds) = ChatTemplates.BuildChatPrompt(target.Model, tok, q, thinking: false);
        var stops = new HashSet<int>(stopIds) { tok.EosId };

        // plain greedy decode: rate from the first token to the last (the prefill is the same work on both paths)
        await target.GenerateAsync(prompt, 1, 8, 0f, 1f, 1, stops);
        int n = 0; double firstMs = 0; var sw = Stopwatch.StartNew();
        var plain = (await target.GenerateAsync(prompt, 1, MaxNew, 0f, 1f, 1, stops, onToken: (_, _) => { if (n++ == 0) firstMs = sw.Elapsed.TotalMilliseconds; }))[0];
        double plainRate = (n - 1) * 1000.0 / (sw.Elapsed.TotalMilliseconds - firstMs);

        // the parts' own costs: the draft's plain decode, one host-drawn step of each (StepAsync + SampleAsync: a round trip, as the generator's draft runs),
        // and the target's check at 1 and k + 1 rows
        await draft.GenerateAsync(prompt, 1, 8, 0f, 1f, 1, stops);
        int dn = 0; double dFirst = 0; var swd = Stopwatch.StartNew();
        await draft.GenerateAsync(prompt, 1, MaxNew, 0f, 1f, 1, stops, onToken: (_, _) => { if (dn++ == 0) dFirst = swd.Elapsed.TotalMilliseconds; });
        double draftRate = (dn - 1) * 1000.0 / (swd.Elapsed.TotalMilliseconds - dFirst);
        async Task<double> StepMs(GgufBatchDecoder dec)
        {
            await dec.PrefillAsync(prompt);
            int x = prompt[^1];
            for (int i = 0; i < 4; i++) { await dec.StepAsync(new[] { x }); x = await dec.SampleAsync(0, 1f, Random.Shared); }
            var s = Stopwatch.StartNew();
            for (int i = 0; i < 32; i++) { await dec.StepAsync(new[] { x }); x = await dec.SampleAsync(0, 1f, Random.Shared); }
            return s.Elapsed.TotalMilliseconds / 32;
        }
        async Task<double> VerifyMs(int rows)
        {
            await target.PrefillAsync(prompt);
            var ids = Enumerable.Repeat(prompt[^1], rows).ToArray();
            int p = target.Position;
            for (int i = 0; i < 3; i++) { await target.VerifyAsync(ids); target.Rewind(p); }
            var s = Stopwatch.StartNew();
            for (int i = 0; i < 16; i++) { await target.VerifyAsync(ids); target.Rewind(p); }
            return s.Elapsed.TotalMilliseconds / 16;
        }
        double tStep = await StepMs(target), dStep = await StepMs(draft), v1 = await VerifyMs(1), v3 = await VerifyMs(3), v5 = await VerifyMs(5), v7 = await VerifyMs(7);
        // the check's logits against decode steps over the same 3 tokens (row r of the check = the step after token r), tensor-core few-row GEMVs on and off
        async Task<string> CheckVsSteps(bool tc)
        {
            bool saved = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.MmvTensorCores;
            SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.MmvTensorCores = tc;
            try
            {
                var toks = new[] { plain[0], plain[1], plain[2] };
                await target.PrefillAsync(prompt);
                var chk = await target.VerifyAsync(toks);
                var cl = await target.ReadLogitsAsync();
                await target.PrefillAsync(prompt);
                double worst = 0; var steps = new int[3];
                for (int r = 0; r < 3; r++)
                {
                    await target.StepAsync(new[] { toks[r] });
                    steps[r] = await target.SampleAsync(0, 1f, Random.Shared);
                    var sl = await target.ReadLogitsAsync();
                    double num = 0, den = 0;
                    for (int v = 0; v < target.Vocab; v++) { double d = cl[r * target.Vocab + v] - sl[v]; num += d * d; den += (double)sl[v] * sl[v]; }
                    worst = Math.Max(worst, Math.Sqrt(num / Math.Max(den, 1e-30)));
                }
                return $"tc {(tc ? "on" : "off")}: check [{string.Join(",", chk)}] steps [{string.Join(",", steps)}] logits rel-rms {worst:E2}";
            }
            finally { SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.MmvTensorCores = saved; }
        }
        Console.WriteLine($"[SpecBench] check vs steps: {await CheckVsSteps(false)} | {await CheckVsSteps(true)}");
        // bisect: the tensor-core few-row GEMV on one matrix width at a time, and the model's Q4_K matrix widths for reference
        var q4kWidths = target.Model.Tensors.Where(t => t.Name.StartsWith("blk.0.") && t.Type == SpawnDev.ILGPU.ML.GGUF.GGMLType.Q4_K)
            .Select(t => $"{t.Name[6..]} {t.Dimensions[0]}x{t.Dimensions[1]}");
        Console.WriteLine($"[SpecBench] blk.0 Q4_K: {string.Join(", ", q4kWidths)}");
        foreach (int width in new[] { 6144, 5120, 4096, 1024, 24576, 12288 })
        {
            SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.MmvOnlyN = width;
            Console.WriteLine($"[SpecBench] only N={width}: {await CheckVsSteps(true)}");
        }
        SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.MmvOnlyN = 0;
        // where a check's time goes, 1 row against 4 (synchronised per kernel: the shares matter)
        async Task<string> Profile(int rows)
        {
            await target.PrefillAsync(prompt);
            var ids = Enumerable.Repeat(prompt[^1], rows).ToArray();
            int p = target.Position;
            await target.VerifyAsync(ids); target.Rewind(p);
            target.ProfileKernels = true; target.KernelTimes.Clear();
            for (int i = 0; i < 8; i++) { await target.VerifyAsync(ids); target.Rewind(p); }
            target.ProfileKernels = false;
            double sum = target.KernelTimes.Values.Sum();
            return $"{rows} rows {sum / 8:F1} ms: " + string.Join(", ", target.KernelTimes.OrderByDescending(kv => kv.Value).Take(8).Select(kv => $"{kv.Key} {kv.Value / 8:F2}"));
        }
        Console.WriteLine($"[SpecBench] profile: {await Profile(1)} | {await Profile(4)}");
        var rows = new List<string> { $"plain {plainRate:F1} tok/s ({plain.Length} tokens); draft plain {draftRate:F1} tok/s",
            $"host-drawn step: target {tStep:F1} ms, draft {dStep:F1} ms; target check of 1 / 3 / 5 / 7 rows: {v1:F1} / {v3:F1} / {v5:F1} / {v7:F1} ms" };
        foreach (int k in new[] { 2, 4, 6 })
        {
            var spec = new SpeculativeGenerator(target, draft, k);
            await spec.GenerateAsync(prompt, 8, stops);                           // warm: the check's and the draft's shapes
            int m = 0; double first = 0; var sw2 = Stopwatch.StartNew();
            var got = await spec.GenerateAsync(prompt, MaxNew, stops, _ => { if (m++ == 0) first = sw2.Elapsed.TotalMilliseconds; });
            double rate = (m - 1) * 1000.0 / (sw2.Elapsed.TotalMilliseconds - first);
            int same = 0; while (same < Math.Min(got.Length, plain.Length) && got[same] == plain[same]) same++;
            rows.Add($"k={k}: {rate:F1} tok/s ({rate / plainRate:F2}x), accepted {spec.LastStats.Accepted}/{spec.LastStats.Proposed} ({spec.AcceptanceRate:P0}), "
                + $"{spec.LastStats.Rounds} target forwards for {got.Length} tokens (draft {spec.LastTimings.DraftMs / spec.LastStats.Rounds:F1} + check {spec.LastTimings.VerifyMs / spec.LastStats.Rounds:F1} ms a round), " + (same == got.Length && got.Length == plain.Length ? "tokens = plain" : $"first {same} tokens = plain"));
        }
        var line = $"{accelerator.AcceleratorType} {targetSpec} with draft {draftSpec}: " + string.Join(" | ", rows);
        Console.WriteLine("[SpecBench] " + line);
        return line;
    });
}
