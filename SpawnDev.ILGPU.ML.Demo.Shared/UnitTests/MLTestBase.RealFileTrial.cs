using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// NOT TO COMMIT: a real file against llama.cpp
public abstract partial class MLTestBase
{
    [TestMethod(Timeout = 2400000)]
    public Task RealFileTrial_MatchesLlamaCpp() => RunTest(async accelerator =>
    {
        void Say(string line) { line = "REAL " + line; Console.WriteLine(line); File.AppendAllText(Environment.GetEnvironmentVariable("REAL_OUT") ?? "real-out.txt", line + "\n"); }
        string path = Environment.GetEnvironmentVariable("REAL_GGUF") ?? throw new UnsupportedTestException("REAL_GGUF"); var texts = JsonDocument.Parse(await File.ReadAllTextAsync(Environment.GetEnvironmentVariable("REAL_REF")!)).RootElement.EnumerateArray().ToArray();
        GGUFModel header; using (var f = File.OpenRead(path)) header = GGUFParser.ParseHeader(f); var support = GgufSupport.Of(header); Say($"{Path.GetFileName(path)} [{support.Kind}] on {accelerator.Name}: {support.Text} chat {support.Chat} {string.Join("; ", support.Missing)}"); var tok = SentencePieceTokenizer.FromGGUF(header)!; int vocab = (int)header.VocabSize;
        var clock = System.Diagnostics.Stopwatch.StartNew(); using var file = File.OpenRead(path); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, file, lastPositionLogits: true); var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(header); Say($"loaded in {clock.Elapsed.TotalSeconds:F0} s");
        using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: 1024, precision: KVCachePrecision.F32); session.EnableGGUFDecode(kv); int same = 0, all = 0; double sum = 0, worst = 0; int values = 0;
        try
        {
            foreach (var t in texts)
            {
                var ids = Ints(t.GetProperty("tokens")); string text = t.GetProperty("text").GetString()!, kind = t.GetProperty("kind").GetString()!; int[] own;
                if (kind == "chat") try { own = ChatTemplates.BuildChatPrompt(header, tok, new[] { ("user", "Write a haiku about the sea.") }).PromptIds; } catch (Exception e) { own = Array.Empty<int>(); Say($"no chat prompt: {e.GetType().Name}: {e.Message}"); }
                else { own = tok.Encode(text); if (ids.Length > 0 && ids[0] == tok.BosId) own = own.Prepend(ids[0]).ToArray(); }
                if (!ids.SequenceEqual(own)) { int at = ids.Zip(own).TakeWhile(p => p.First == p.Second).Count(); Say($"{kind}: tokens differ from {at} on ({own.Length} / {ids.Length}): {string.Join(' ', own.Skip(at).Take(12))} / {string.Join(' ', ids.Skip(at).Take(12))}; ours: {JsonSerializer.Serialize(string.Concat(own.Skip(Math.Max(0, at - 3)).Take(30).Select(i => tok.Decode(new[] { i }))))}"); }
                session.ResetGGUFDecode(); int next = -1, here = 0; double off = 0, most = 0; int n = 0; clock.Restart(); var steps = t.GetProperty("steps").EnumerateArray().ToArray(); var close = new List<string>(); var each = new List<string>();
                foreach (var step in steps)
                {
                    int[] input = next < 0 ? ids : new[] { next }; using var buffer = accelerator.Allocate1D(input.Select(i => (float)i).ToArray());
                    var o = await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(buffer.View, new[] { 1, input.Length }, "input_ids") }); var l = o["logits"]; var logits = await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); session.ReturnOutputs(o);
                    double max = logits.Max(), norm = Math.Log(logits.Sum(x => Math.Exp(x - max))) + max; int best = Array.IndexOf(logits, logits.Max()); next = step.GetProperty("token").GetInt32(); all++; var top = step.GetProperty("top").EnumerateArray().ToArray();
                    if (best == top[0][0].GetInt32()) { same++; here++; } else close.Add($"{top[0][1].GetDouble() - top[1][1].GetDouble():F3}");
                    double stepOff = 0; foreach (var p in top) { double ours = logits[p[0].GetInt32()] - norm, theirs = p[1].GetDouble(), d = Math.Abs(ours - theirs); off += d; stepOff += d; n++; most = Math.Max(most, d); } each.Add($"{stepOff / top.Length:F3}");
                }
                if (off / n > 0.02) Say($"{kind}: off by, step by step: {string.Join(" ", each)}"); sum += off; values += n; worst = Math.Max(worst, most); Say($"{kind}, {ids.Length} tokens: {here} of {steps.Length} likeliest tokens the same{(close.Count > 0 ? $" (llama.cpp's lead at the others: {string.Join(" ", close)})" : "")}, log-probabilities off by {off / n:F4} on average, {most:F3} at most, {clock.Elapsed.TotalSeconds:F0} s");
            }
        }
        finally { session.DisableGGUFDecode(); }
        Say($"ALL {Path.GetFileName(path)}: {same} of {all} the same, {values} log-probabilities off by {sum / values:F4} on average, {worst:F3} at most");
        int least = Environment.GetEnvironmentVariable("REAL_TEXTS") is { Length: > 0 } some ? 20 * some.Split(',').Length : 72; if (all < least || values < 100 * least || same < all * 9 / 10 || sum / values > 0.2) throw new Exception($"not as llama.cpp: {same} of {all}, {values} values, {sum / values:F4} on average, {worst:F3} at most");
    });
}
