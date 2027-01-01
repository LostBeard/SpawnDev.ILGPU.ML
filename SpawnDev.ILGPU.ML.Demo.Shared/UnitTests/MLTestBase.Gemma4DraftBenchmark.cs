using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Gemma 4 E2B (QAT Q4_0, 3.3 GB) and Google's draft model for it in a browser: a text and a program of 200 tokens each without the draft model, with it but unused, and with its drafts. The last two must be the same tokens: a check of several
    /// tokens has the bits of single steps (FusedDequantMatMul.TokensAlike). Inputs of 16 bits, then of 8. Lines start with [Drafts E2B].
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")] public Task Gemma4E2B_Drafts_SameTokens_Benchmark() => DraftsBenchmarkAsync("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf", "E2B");
    /// <summary>The same with E4B Q4_K_M (5 GB).</summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")] public Task Gemma4E4B_Drafts_SameTokens_Benchmark() => DraftsBenchmarkAsync("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", "E4B");

    private Task DraftsBenchmarkAsync(string repo, string file, string size) => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("drafts in a browser: WebGPU");
        var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-bench-e2b" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var hub = new HubModelSource(cache, GetHttpClient()); var (packed, rounding, budget, prefix) = (FusedDequantMatMul.PackedRows, FusedDequantMatMul.Rounding, accelerator.DeviceMemoryBudgetBytes, GgufGenerator.EnablePrefixCache); var wrong = new List<string>();
        try
        {
            FusedDequantMatMul.PackedRows = true; accelerator.DeviceMemoryBudgetBytes ??= 9L << 30; /* as a page sets it: the per-layer table goes to the device then */ GgufGenerator.EnablePrefixCache = false;
            foreach (var (drafts, eight) in new[] { (false, false), (true, false), (true, true) })
            {
                FusedDequantMatMul.Rounding = eight ? ProductRounding.LikeLlamaCpp : ProductRounding.Exact; var clock = System.Diagnostics.Stopwatch.StartNew();
                var model = await hub.OpenGgufAsync(repo, file); await using var small = await hub.OpenGgufAsync($"unsloth/gemma-4-{size}-it-GGUF", $"MTP/mtp-gemma-4-{size}-it-Q8_0.gguf");
                using var g = await GgufGenerator.CreateAsync(accelerator, model, 2048, ownsStream: true, drafts: drafts, draftModel: drafts ? small : null); await g.RestOfTheLoad; Console.WriteLine($"[Drafts {size}] {(drafts ? "with the draft model" : "alone")}: loaded in {clock.Elapsed.TotalSeconds:F1} s");
                foreach (var (what, ask) in new[] { ("text", "Tell me about the history of the city of Vienna."), ("program", "Write a Python class for a binary search tree with insert, search, delete and in-order traversal. Only the code.") })
                {
                    var (ids, stops) = ChatTemplates.BuildChatPrompt(g.Gguf, g.Tokenizer, new[] { ("user", ask) }, thinking: false); int[]? single = null;
                    foreach (var (use, probes) in drafts ? new[] { (false, true), (true, false), (true, true) } : new[] { (false, true) })
                    {
                        InferenceSession.MtpRounds.ProbesAhead = probes;
                        g.UseDrafts = use; string line = ""; int[] got = Array.Empty<int>(); InferenceSession.MtpRounds? rounds = null; g.ConfigureRounds = r => rounds = r;
                        for (int answer = 0; answer < 3; answer++)       // the first one records
                        {
                            var r = await g.GenerateAsync(ids, new GenerationConfig { MaxNewTokens = 200, IgnoreEos = true }, stopTokenIds: stops); got = r.GeneratedTokenIds; line += $"{(answer > 0 ? ", " : "")}{r.Stats!.DecodeTokensPerSecond:F1}";
                        }
                        Console.WriteLine($"[Drafts {size}] {what}, {(!drafts ? "alone" : use ? $"drafts{(probes ? "" : " without probes")}, {(eight ? 8 : 16)} bits" : $"no drafts, {(eight ? 8 : 16)} bits")}: {line} tokens a second" + $", {g.StepsRunAhead} steps ahead" + (use && g.LastDrafts is { } d && rounds != null ? $"; {d.Steps} rounds, {d.Right} of {d.Drafted} drafts right, {rounds.Paused} rounds without, {rounds.Unchecked} unchecked, {rounds.ProbesRight} drafts of {rounds.Probes} probes right, {rounds.Together} with the check queued behind the drafts; drafts {rounds.FirstDraftMs:F0} ms, checks {rounds.CheckMs:F0}, {g.Session.RecordedRounds} recordings" : ""));
                        if (!use) { single = got; Console.WriteLine($"[Drafts {size}] {g.Tokenizer.Decode(got)[..160].ReplaceLineEndings(" ")}"); }
                        else if (!got.SequenceEqual(single!)) { int at = got.Zip(single!).TakeWhile(p => p.First == p.Second).Count(); wrong.Add($"{what}, {(eight ? 8 : 16)} bits: token {at} of {got.Length} is another one with drafts"); Console.WriteLine($"[Drafts {size}] {wrong[^1]}"); }
                    }
                }
                if (drafts)
                {
                    var (chain, check) = await g.Session.TimeRoundAsync();
                    foreach (var (part, json) in new[] { ("drafts", chain), ("check", check) }) if (json != null && json.Contains("\"supported\":true"))
                    {
                        using var doc = System.Text.Json.JsonDocument.Parse(json); var top = doc.RootElement; string Kernels() => string.Join("; ", top.GetProperty("kernels").EnumerateArray().Take(14).Select(k => $"{k.GetProperty("label").GetString()} {k.GetProperty("count").GetInt32()}x {k.GetProperty("ms").GetDouble():F2}"));
                        Console.WriteLine($"[Drafts {size}] device time of the {part}, {(eight ? 8 : 16)} bits: {top.GetProperty("totalMs").GetDouble():F2} ms in {top.GetProperty("passes").GetInt32()} launches, {top.GetProperty("spanMs").GetDouble():F2} from first to last; {Kernels()}");
                        if (part == "drafts") Console.WriteLine($"[Drafts {size}] by launch: " + string.Join("; ", top.GetProperty("dispatches").EnumerateArray().Where(k => k.GetProperty("ms").ValueKind == System.Text.Json.JsonValueKind.Number).GroupBy(k => $"{k.GetProperty("label").GetString()} {k.GetProperty("wg")[0]}").Select(k => (k.Key, Count: k.Count(), Ms: k.Sum(x => x.GetProperty("ms").GetDouble()))).OrderByDescending(k => k.Ms).Take(12).Select(k => $"{k.Key} groups {k.Count}x {k.Ms:F2}")));
                    }
                    else Console.WriteLine($"[Drafts {size}] no device times of the {part}: {json?[..Math.Min(json.Length, 200)]}");
                }
            }
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.Rounding = rounding; accelerator.DeviceMemoryBudgetBytes = budget; GgufGenerator.EnablePrefixCache = prefix; InferenceSession.MtpRounds.ProbesAhead = true; }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>One token of Gemma 4 E4B without a draft model in a browser: the device time of its recorded step, by kernel and number of groups, against the time a token takes in an answer. Lines start with [Step E4B].</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E4B_Step_ByKernel_Benchmark() => StepByKernelAsync("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", "E4B");
    /// <summary>The same with E2B Q4_0.</summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")] public Task Gemma4E2B_Step_ByKernel_Benchmark() => StepByKernelAsync("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf", "E2B");

    private Task StepByKernelAsync(string repo, string file, string size) => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("device times by launch: WebGPU");
        var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-bench-e2b" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        bool prefix = GgufGenerator.EnablePrefixCache; using var hub = new HubModelSource(cache, GetHttpClient()); var (rounding, budget) = (FusedDequantMatMul.Rounding, accelerator.DeviceMemoryBudgetBytes);
        try
        {
          accelerator.DeviceMemoryBudgetBytes ??= 9L << 30; string chip = (accelerator.Device as global::SpawnDev.ILGPU.WebGPU.WebGPUILGPUDevice)?.NativeDevice.Architecture ?? "?";
          foreach (string with in new[] { "16 bits", "8 bits" })      // a token's products as the device takes them by itself: ProductRounding.Exact and LikeLlamaCpp
          {
            bool on = with != "16 bits"; FusedDequantMatMul.Rounding = on ? ProductRounding.LikeLlamaCpp : ProductRounding.Exact;
            using var g = await GgufGenerator.CreateAsync(accelerator, await hub.OpenGgufAsync(repo, file), 2048, ownsStream: true, drafts: false); await g.RestOfTheLoad;
            var (ids, stops) = ChatTemplates.BuildChatPrompt(g.Gguf, g.Tokenizer, new[] { ("user", "Tell me about the history of the city of Vienna.") }, thinking: false); double best = 0, reads = 0;
            for (int answer = 0; answer < 3; answer++) best = Math.Max(best, (await g.GenerateAsync(ids, new GenerationConfig { MaxNewTokens = 200, IgnoreEos = true }, stopTokenIds: stops)).Stats!.DecodeTokensPerSecond);
            var (large, _) = ChatTemplates.BuildChatPrompt(g.Gguf, g.Tokenizer, new[] { ("user", string.Join(" ", Enumerable.Range(1, 260).Select(k => $"Item {k} costs {k * 7 % 90} dollars.")) + " Which item costs most?") }, thinking: false);
            large = large.Take(1024).ToArray(); GgufGenerator.EnablePrefixCache = false; for (int k = 0; k < 4; k++) reads = Math.Max(reads, (await g.GenerateAsync(large, new GenerationConfig { MaxNewTokens = 2, IgnoreEos = true }, stopTokenIds: stops)).Stats!.PrefillTokensPerSecond);
            GgufGenerator.EnablePrefixCache = prefix; Console.WriteLine($"[Step {size}] {chip}, {with}: writes {best:F1} tokens a second, reads {large.Length} at {reads:F0}");
            string? json = g.RecordedStep is WebGPUDecodeCapture step ? await step.TimedAsync() : null; if (json == null || !json.Contains("\"supported\":true")) { Console.WriteLine($"[Step {size}] no device times: {json?[..Math.Min(json.Length, 200)]}"); continue; }
            using var doc = System.Text.Json.JsonDocument.Parse(json); var top = doc.RootElement;
            Console.WriteLine($"[Step {size}] {with}: {best:F1} tokens a second = {1000 / best:F2} ms a token; device {top.GetProperty("totalMs").GetDouble():F2} ms in {top.GetProperty("passes").GetInt32()} launches, {top.GetProperty("spanMs").GetDouble():F2} from first to last");
            foreach (var k in top.GetProperty("dispatches").EnumerateArray().Where(k => k.GetProperty("ms").ValueKind == System.Text.Json.JsonValueKind.Number).GroupBy(k => $"{k.GetProperty("label").GetString()} {string.Join("x", k.GetProperty("wg").EnumerateArray())}").Select(k => (k.Key, Count: k.Count(), Ms: k.Sum(x => x.GetProperty("ms").GetDouble()))).OrderByDescending(k => k.Ms).Take(40))
                Console.WriteLine($"[Step {size}]   {k.Ms,6:F3} ms {k.Count,4}x {k.Ms * 1000 / k.Count,6:F1} us  {k.Key}");
          }
        }
        finally { FusedDequantMatMul.Rounding = rounding; GgufGenerator.EnablePrefixCache = prefix; accelerator.DeviceMemoryBudgetBytes = budget; }
    });

    /// <summary>
    /// The check step of a model that drafts, bit for bit against single steps, with the real weights: Gemma 4 E2B QAT Q4_0 and E4B Q4_K_M, whose matrices also have the types F16, BF16, F32 and Q6_K. Behind a prompt, 1, 2, 3 and 5 tokens run one at a
    /// time and together, with inputs of 16 and of 8 bits; every logit has to be the same number. Lines start with [CheckBits].
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")] public Task Gemma4E2B_CheckStep_HasTheBitsOfSingleSteps() => CheckBitsAsync("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf", "E2B");
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")] public Task Gemma4E4B_CheckStep_HasTheBitsOfSingleSteps() => CheckBitsAsync("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", "E4B");

    private Task CheckBitsAsync(string repo, string file, string size) => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("drafts in a browser: WebGPU");
        var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-bench-e2b" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var hub = new HubModelSource(cache, GetHttpClient()); var (packed, rounding, budget, prefix) = (FusedDequantMatMul.PackedRows, FusedDequantMatMul.Rounding, accelerator.DeviceMemoryBudgetBytes, GgufGenerator.EnablePrefixCache); var wrong = new List<string>();
        try
        {
            FusedDequantMatMul.PackedRows = true; accelerator.DeviceMemoryBudgetBytes ??= 9L << 30; /* as a page sets it: the per-layer table goes to the device then */ GgufGenerator.EnablePrefixCache = false;
            var model = await hub.OpenGgufAsync(repo, file); await using var small = await hub.OpenGgufAsync($"unsloth/gemma-4-{size}-it-GGUF", $"MTP/mtp-gemma-4-{size}-it-Q8_0.gguf");
            using var g = await GgufGenerator.CreateAsync(accelerator, model, 1024, ownsStream: true, drafts: true, draftModel: small); await g.RestOfTheLoad;
            var (ids, stops) = ChatTemplates.BuildChatPrompt(g.Gguf, g.Tokenizer, new[] { ("user", "Write a Python class for a binary search tree with insert, search, delete and in-order traversal. Only the code.") }, thinking: false);
            foreach (bool eight in new[] { false, true })
            {
                FusedDequantMatMul.Rounding = eight ? ProductRounding.LikeLlamaCpp : ProductRounding.Exact; g.UseDrafts = false; var said = (await g.GenerateAsync(ids, new GenerationConfig { MaxNewTokens = 12, IgnoreEos = true }, stopTokenIds: stops)).GeneratedTokenIds; var s = g.Session; int at = ids.Length;
                async Task<float[]> RowsAsync(int[] tokens, bool check)
                {
                    using var up = accelerator.Allocate1D(tokens.Select(t => (float)t).ToArray()); var t = new Tensors.Tensor(up.View, new[] { 1, tokens.Length }, "input_ids");
                    var o = check ? await s.RunCheckStepAsync(t) : await s.RunDecodeStepAsync(new() { ["input_ids"] = t }); var l = o["logits"]; await accelerator.SynchronizeAsync(); int vocab = l.Shape[^1], rows = check ? tokens.Length : 1;
                    return await l.Data.SubView(l.ElementCount - (long)rows * vocab, (long)rows * vocab).CopyToHostAsync();
                }
                foreach (int n in new[] { 1, 2, 3, 5 })
                {
                    s.SetGGUFDecodePastLen(at); var one = new List<float[]>(); for (int k = 0; k < n; k++) one.Add(await RowsAsync(new[] { said[k] }, false));
                    s.SetGGUFDecodePastLen(at); var all = await RowsAsync(said[..n], true); int vocab = one[0].Length; var line = new List<string>();
                    for (int k = 0; k < n; k++)
                    {
                        int differ = 0; float most = 0; for (int v = 0; v < vocab; v++) if (BitConverter.SingleToInt32Bits(one[k][v]) != BitConverter.SingleToInt32Bits(all[(long)k * vocab + v])) { differ++; most = MathF.Max(most, MathF.Abs(one[k][v] - all[(long)k * vocab + v])); }
                        line.Add(differ == 0 ? "same" : $"{differ} differ, by {most:E1}"); if (differ > 0) wrong.Add($"{n} tokens, row {k}, {(eight ? 8 : 16)} bits: {line[^1]}");
                    }
                    Console.WriteLine($"[CheckBits] {size}, {(eight ? 8 : 16)} bits, {n} tokens: {string.Join("; ", line)}");
                }
            }
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.Rounding = rounding; accelerator.DeviceMemoryBudgetBytes = budget; GgufGenerator.EnablePrefixCache = prefix; }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });
}
