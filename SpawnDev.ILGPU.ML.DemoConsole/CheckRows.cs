using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

/// <summary>
/// What a step of several tokens costs next to a step of one: whether drafts can make a model faster at all, before anybody builds them. Every token gets its own row of logits and the best token of each is chosen on the device, as a
/// check of drafts does it. GGUFROWS &lt;model.gguf&gt; [CUDA|OPENCL] [at=&lt;tokens before&gt;] [rounds=&lt;n&gt;]. "exact": the kernels that give each of several rows the bits it has alone (<see cref="FusedDequantMatMul.RowsAlike"/>).
/// "steps of one" is also how many tokens a round has to give before it pays, the drafts themselves not counted.
/// </summary>
static class CheckRows
{
    public static async Task<int> Run(string[] args)
    {
        int Of(string name, int otherwise) => int.Parse(args.FirstOrDefault(a => a.StartsWith(name + "="))?[(name.Length + 1)..] ?? otherwise.ToString()); int at = Of("at", 256), rounds = Of("rounds", 40);
        using var ctx = MLContext.Create().ToContext(); using var acc = ctx.Devices.First(d => d.AcceleratorType == (args.Contains("OPENCL") ? AcceleratorType.OpenCL : AcceleratorType.Cuda)).CreateAccelerator(ctx);
        using var session = await InferenceSession.CreateFromGGUFFileAsync(acc, args[1], lastPositionLogits: false, contextTokens: at + 64); var gguf = session.GgufModel!; using var kv = GGUFDecodeKVCache.ForModel(acc, gguf, at + 64, KVCachePrecision.F16);
        session.OutputsLiveUntilNextRun = true; session.EnableGGUFDecode(kv); var rng = new Random(7); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rng.Next(1000, 20000)).ToArray(); using var top = new TopChance(acc);
        // the step and the choice on the device, until its numbers are here
        async Task<int[]> Step(int[] ids)
        {
            using var input = acc.Allocate1D(ids.Select(i => (float)i).ToArray()); var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") });
            var l = o["logits"]; int vocab = l.Shape[^1]; if (l.ElementCount != (long)ids.Length * vocab) throw new Exception($"{l.ElementCount / vocab} rows of logits for {ids.Length} tokens");
            var best = (await top.TopAsync(l.Data.SubView(0, l.ElementCount), ids.Length, vocab))!; await acc.SynchronizeAsync(); return best.Select(b => b.Item1).ToArray();
        }
        for (int read = 0; read < at; read += 64) await Step(Ids(Math.Min(64, at - read)));
        Console.WriteLine($"# {Path.GetFileName(args[1])} on {acc.Name} ({acc.AcceleratorType}), behind {at} tokens, median of {rounds} steps, steps launched one operator at a time (not recorded)");
        if (args.Contains("ops")) { await Operators(); return 0; }
        // where the time of a step goes: every operator waited for by itself, summed by what it is, with the block's number taken out of its name; the waiting itself is in every number, the same for each number of tokens
        async Task Operators()
        {
            var counts = new[] { 1, 2, 5 }; var all = new Dictionary<string, double[]>(); var number = new Dictionary<string, int>(); var ids = Ids(8);
            for (int c = 0; c < counts.Length; c++)
            {
                for (int i = 0; i < 13; i++)
                {
                    session.SetGGUFDecodePastLen(at); if (i < 3) { await Step(ids[..counts[c]]); continue; }
                    SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = true; var times = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = new Dictionary<string, double>();
                    try { await Step(ids[..counts[c]]); } finally { SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = false; SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = null; }
                    foreach (var group in times.GroupBy(t => System.Text.RegularExpressions.Regex.Replace(t.Key[(t.Key.IndexOf('_') + 1)..], "[0-9]+", "#")))
                    { if (!all.TryGetValue(group.Key, out var row)) all[group.Key] = row = new double[counts.Length]; row[c] += group.Sum(t => t.Value) / 10; number[group.Key] = group.Count(); }
                }
            }
            Console.WriteLine($"# each operator waited for by itself: ms a step for {string.Join(", ", counts)} tokens, and how many there are; sum {string.Join(" / ", counts.Select((_, c) => all.Values.Sum(v => v[c]).ToString("F2")))}");
            foreach (var (name, row) in all.OrderByDescending(a => a.Value[^1] - a.Value[0]).Take(24)) Console.WriteLine($"{string.Join(" / ", row.Select(v => v.ToString("F2"))),-24} {number[name],4} x {name}");
        }
        foreach (bool exact in new[] { false, true })
        {
            session.RegisteredOperators.FusedDequant.RowsAlike = exact; double one = 0; var ids = Ids(8); int[]? alone = null; int differ = 0;
            foreach (int rows in new[] { 1, 2, 3, 4, 5, 6, 8 })
            {
                var ms = new List<double>(); int[] best = Array.Empty<int>();
                for (int i = 0; i < rounds + 5; i++)
                {
                    session.SetGGUFDecodePastLen(at); long t = System.Diagnostics.Stopwatch.GetTimestamp(); best = await Step(ids[..rows]); if (i >= 5) ms.Add(System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds);      // the first ones compile
                }
                ms.Sort(); double middle = ms[ms.Count / 2]; if (rows == 1) one = middle;
                if (rows == 8)      // the same tokens one after another: do the rows choose the same?
                {
                    session.SetGGUFDecodePastLen(at); alone = new int[8]; for (int i = 0; i < 8; i++) alone[i] = (await Step(new[] { ids[i] }))[0];
                    differ = alone.Zip(best).Count(p => p.First != p.Second);
                }
                Console.WriteLine($"{(exact ? "exact" : "as usual"),-8} {rows} tokens: {middle,6:F2} ms, {middle / one:F2} steps of one{(rows == 8 ? $"; {differ} of 8 rows choose another token than alone" : "")}");
            }
        }
        return 0;
    }
}
