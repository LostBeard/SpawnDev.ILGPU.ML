using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Demo.Shared;

/// <summary>
/// A model's decode steps against llama.cpp's greedy answers (tools/qwen4exp-ref/greedy_llama.py), where it runs: llama.cpp's tokens are fed, and the token the model likes best after each is compared with llama.cpp's next one. In the
/// browser each step is replayed from a recorded one, as in a chat (<see cref="WebGPUDecodeCapture"/>). The desktop tool is DemoConsole GGUFFORCED.
/// </summary>
public static class ForcedTokensCheck
{
    /// <summary>One line for each answer in <paramref name="json"/> and one for all to <paramref name="log"/>. The session's cache is overwritten.</summary>
    public static async Task RunAsync(InferenceSession session, string json, Action<string> log)
    {
        var acc = session.Accelerator; using var cases = JsonDocument.Parse(json); WebGPUDecodeCapture? plan = null; int all = 0, same = 0, clear = 0, clearSame = 0, plans = 0; double worst = 0; long stops = 0, steps = 0;
        void Drop() { if (plan == null) return; stops += plan.Stopped.Stops; steps += plan.Stopped.Steps; plan.Dispose(); plan = null; }
        async Task<float[]> Row(IReadOnlyDictionary<string, Tensor> o) { var l = o.TryGetValue("logits", out var x) ? x : o.Values.First(); int vocab = l.Shape[^1]; return await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); }
        async Task<float[]> Run(int[] ids) { using var b = acc.Allocate1D(ids.Select(i => (float)i).ToArray()); var r = await Row(await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(b.View, new[] { 1, ids.Length }, "input_ids") })); await acc.SynchronizeAsync(); return r; }
        try
        {
            foreach (var c in cases.RootElement.EnumerateArray())
            {
                int[] Ints(string of) => c.GetProperty(of).EnumerateArray().Select(v => v.GetInt32()).ToArray(); var prompt = Ints("prompt"); var tokens = Ints("tokens"); var logprob = c.GetProperty("logprob").EnumerateArray().Select(v => v.GetDouble()).ToArray();
                var lead = c.GetProperty("top5").EnumerateArray().Select(t => t[0][1].GetDouble() - t[1][1].GetDouble()).ToArray(); session.ResetGGUFDecode(); int right = 0; double far = 0; var other = new List<string>(); var ms = new List<double>(); var row = await Run(prompt);
                for (int i = 0; i < tokens.Length; i++)
                {
                    int best = 0; double sum = 0; for (int v = 1; v < row.Length; v++) if (row[v] > row[best]) best = v; for (int v = 0; v < row.Length; v++) sum += Math.Exp(row[v] - row[best]);
                    double p = row[tokens[i]] - row[best] - Math.Log(sum); far = Math.Max(far, Math.Abs(p - logprob[i])); all++; if (best == tokens[i]) { right++; same++; } else other.Add($"{i} (lead {lead[i]:F2})");
                    if (lead[i] >= 0.5) { clear++; if (best == tokens[i]) clearSame++; }
                    if (i + 1 == tokens.Length) break;
                    var clock = System.Diagnostics.Stopwatch.StartNew(); int at = session.DecodePastLen;
                    if (plan != null && !plan.Fits(session)) { await acc.SynchronizeAsync(); Drop(); }
                    if (plan != null) { row = await plan.PatchAndReadLogitsAsync(tokens[i], at); ms.Add(clock.Elapsed.TotalMilliseconds); }
                    else if (!OperatingSystem.IsBrowser() || !WebGPUDecodeCapture.CanStart(session)) row = await Run(new[] { tokens[i] });
                    else if (await WebGPUDecodeCapture.TryCaptureAsync(session, tokens[i]) is { } made) { plan = made; plans++; row = await Row(plan.StepOutputs); }
                    else row = await Run(new[] { tokens[i] });
                }
                worst = Math.Max(worst, far); ms.Sort();
                log($"{c.GetProperty("name").GetString()}: {right} of {tokens.Length} top tokens equal, largest log-probability difference {far:F3}, {(ms.Count > 0 ? $"{ms.Count} replayed steps, median {ms[ms.Count / 2]:F1} ms with the logits read" : "no replayed steps")}{(other.Count > 0 ? "; others at " + string.Join(", ", other) : "")}");
            }
            await acc.SynchronizeAsync(); Drop();
            log($"TOTAL: {same} of {all} equal; with a lead of 0.5 or more {clearSame} of {clear}; largest log-probability difference {worst:F3}; {steps} steps replayed from {plans} recordings, {stops} stops for experts");
        }
        finally { plan?.Dispose(); session.ResetGGUFDecode(); }
    }
}
