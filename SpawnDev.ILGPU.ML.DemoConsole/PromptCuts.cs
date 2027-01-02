using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

/// <summary>
/// What it changes where a prompt is cut: the same tokens read in parts of other sizes, and the scores of the next token compared over the whole vocabulary. Kernels choose their way by the number of rows, and an expert gets another number of rows in a part
/// of another size, so the last bits differ; a fault would be larger than what two sizes that were always used differ by. GGUFCUTS &lt;model.gguf&gt; [tokens=4060] [context=65536]: the first cut is read twice, which has to give the same bits.
/// </summary>
static class PromptCuts
{
    public static async Task<int> Run(string[] args)
    {
        int Of(string name, int otherwise) => int.Parse(args.FirstOrDefault(a => a.StartsWith(name + "="))?[(name.Length + 1)..] ?? otherwise.ToString()); int n = Of("tokens", 4060), context = Of("context", 65536);
        using var ctx = MLContext.Create().ToContext(); using var acc = ctx.CreateCudaAccelerator(0);
        using var session = await InferenceSession.CreateFromGGUFFileAsync(acc, args[1], lastPositionLogits: true, contextTokens: context, kvPrecision: KVCachePrecision.F16); var gguf = session.GgufModel!; using var kv = GGUFDecodeKVCache.ForModel(acc, gguf, context, KVCachePrecision.F16);
        session.EnableGGUFDecode(kv); var tok = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gguf)!; int chunk = session.PromptChunk;
        string[] words = ["harbour", "lantern", "orchard", "ledger", "quarry", "meadow", "copper", "window", "bridge", "kettle", "garden", "market"]; var failed = 0;
        foreach (int seed in new[] { 7, 8, 9 })
        {
            var r = new Random(seed); var text = new System.Text.StringBuilder(); int[] ids = []; for (int day = 1; ids.Length < n; day++) { text.Append($"Day {day}: the keeper wrote about the {words[r.Next(12)]} and the {words[r.Next(12)]}, and counted {r.Next(100, 1000)} boats.\n"); if (day % 50 == 0) ids = tok.Encode(text.ToString()); }
            ids = ids[..n];
            async Task<float[]> Read(int part, int[] cuts)
            {
                session.ResetGGUFDecode(); session.PromptChunk = part; int at = 0; float[] row = [];
                foreach (int to in cuts.Append(n))
                {
                    using var input = acc.Allocate1D(ids[at..to].Select(i => (float)i).ToArray()); var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, to - at }, "input_ids") });
                    var l = o["logits"]; int vocab = l.Shape[^1]; using var last = acc.Allocate1D<float>(vocab); last.View.CopyFrom(l.Data.SubView(l.ElementCount - vocab, vocab)); await acc.SynchronizeAsync(); row = last.GetAsArray1D(); at = to; if (!session.OutputsLiveUntilNextRun) session.ReturnOutputs(o);
                }
                return row;
            }
            float[] first = await Read(chunk, []); int[] order = [.. Enumerable.Range(0, first.Length).OrderByDescending(i => first[i]).Take(3)];
            Console.WriteLine($"text {seed}, {n:N0} tokens, parts of {chunk}: best {string.Join(", ", order.Select(i => $"{tok.Decode([i])!.Trim()} {first[i]:F3}"))}; the lead is {first[order[0]] - first[order[1]]:F3}");
            foreach (var (name, part, cuts) in new (string, int, int[])[] { ("the same again", chunk, []), ("parts of 512", 512, []), ("parts of 2048", 2048, []), ("parts of 4096", 4096, []), ("a cut 256 before the end (the kept place)", chunk, [n - 256]), ("a cut 255 before the end", chunk, [n - 255]), ("a cut at 499", chunk, [499]), ("a cut 4 before the end", chunk, [n - 4]) })
            {
                var got = await Read(part, cuts); double most = 0, sum = 0; for (int i = 0; i < got.Length; i++) { double d = Math.Abs(got[i] - first[i]); most = Math.Max(most, d); sum += d * d; } int best = Array.IndexOf(got, got.Max());
                // how far the chances are apart: the sum over the vocabulary of p (log p - log q)
                static double[] Log(float[] x) { double max = x.Max(), z = Math.Log(x.Sum(v => Math.Exp(v - max))) + max; return [.. x.Select(v => v - z)]; } var (p, q) = (Log(first), Log(got)); double kl = 0; for (int i = 0; i < p.Length; i++) kl += Math.Exp(p[i]) * (p[i] - q[i]);
                Console.WriteLine($"   {name,-42} largest difference {most:F4}, mean square {Math.Sqrt(sum / got.Length):F4}, KL {kl:E1}, best {(best == order[0] ? "the same" : "ANOTHER: " + tok.Decode([best]))}"); if (name == "the same again" && most != 0) failed++;
            }
        }
        session.DisableGGUFDecode(); return failed > 0 ? 1 : 0;
    }
}
