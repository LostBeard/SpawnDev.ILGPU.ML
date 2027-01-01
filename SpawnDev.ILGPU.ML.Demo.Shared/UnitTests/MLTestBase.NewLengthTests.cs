using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    static void SumOfTable(Index1D i, ArrayView1D<int, Stride1D.Dense> table, ArrayView1D<int, Stride1D.Dense> sums, int at, int n) { int s = 0; for (int k = 0; k < n; k++) s = s * 31 + table[k]; sums[at] = s; }

    /// <summary>Small tables for kernels, each used by a launch queued right behind it: every launch reads its own table, also where many tables share one buffer, and the same content comes back as the same place.</summary>
    [TestMethod]
    public async Task ContentParamBuffers_ManyTables_EachLaunchReadsItsOwn() => await RunTest(async accelerator =>
    {
        const int Tables = 2500; var rng = new Random(5); using var held = new ContentParamBuffers<int>(accelerator); using var sums = accelerator.Allocate1D<int>(Tables);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>(SumOfTable); var want = new int[Tables]; var first = new List<int[]>();
        for (int t = 0; t < Tables; t++)
        {
            var table = Enumerable.Range(0, 1 + t % 23).Select(k => k == 0 ? t : rng.Next()).ToArray(); if (t < 40) first.Add((int[])table.Clone());
            foreach (int v in table) want[t] = unchecked(want[t] * 31 + v);
            kernel(1, held.Get(table), sums.View, t, table.Length); Array.Fill(table, -1);      // the caller may use its array again
        }
        int count = held.Count; if (count != Tables) throw new Exception($"{count} contents held");
        foreach (var table in first) held.Get(table); if (held.Count != Tables) throw new Exception("a content that was there was placed again");
        if (accelerator.AcceleratorType == AcceleratorType.Cuda && held.Bytes > 400_000) throw new Exception($"{held.Bytes} bytes for tables of 120,000");
        await accelerator.SynchronizeAsync(); var got = await sums.CopyToHostAsync<int>();
        for (int t = 0; t < Tables; t++) if (got[t] != want[t]) throw new Exception($"table {t}: {got[t]}, expected {want[t]}");
        return $"{Tables} tables, {held.Bytes} bytes";
    });

    /// <summary>The order of a graph's nodes: one that is valid stays as it is, any other becomes one in which every value is made before it is read.</summary>
    [TestMethod]
    public Task GraphCompiler_Order_KeptWhenValid_SortedWhenNot()
    {
        var rng = new Random(11); int kept = 0, sorted = 0;
        for (int t = 0; t < 300; t++)
        {
            int n = rng.Next(2, 40); var nodes = new List<Graph.GraphNode>();
            for (int i = 0; i < n; i++) nodes.Add(new Graph.GraphNode { OpType = "Add", Inputs = Enumerable.Range(0, 2).Select(_ => i == 0 || rng.Next(4) == 0 ? "x" : "v" + rng.Next(i)).ToList(), Outputs = new List<string> { "v" + i } });
            var same = Graph.GraphCompiler.TopologicalSort(nodes); if (!same.SequenceEqual(nodes)) throw new Exception($"graph {t}: a valid order was changed"); if (ReferenceEquals(same, nodes)) throw new Exception("the caller's own list came back"); kept++;
            var mixed = nodes.OrderBy(_ => rng.Next()).ToList(); var result = Graph.GraphCompiler.TopologicalSort(mixed); var made = new HashSet<string> { "x" };
            if (result.Count != n || result.Distinct().Count() != n) throw new Exception($"graph {t}: {result.Count} nodes of {n}");
            foreach (var node in result) { foreach (var input in node.Inputs) if (!made.Contains(input)) throw new Exception($"graph {t}: {node.Outputs[0]} reads {input} before it is made"); made.Add(node.Outputs[0]); }
            if (!mixed.SequenceEqual(result)) sorted++;
        }
        if (sorted < 250) throw new Exception($"only {sorted} lists had to be sorted"); return Task.CompletedTask;
    }

    /// <summary>CUDA: questions of slowly growing length do not each record the step again, and the scores are those of a decoder that has read nothing before.</summary>
    [TestMethod]
    public async Task GgufBatchDecoder_GrowingPrompts_KeepTheRecordedStep() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("room for the next length is CUDA's");
        var model = Con_BatchModel(); using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(model), maxSeq: 256, maxBatch: 1); int before = 0, compared = 0;
        for (int n = 65; n <= 125; n += 6)
        {
            var ids = Enumerable.Range(0, n).Select(i => (i * 7 + n) % 32).ToArray(); var all = new List<float[]>();
            foreach (var d in new[] { dec, await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(model), maxSeq: 256, maxBatch: 1) })
            {
                await d.PrefillAsync(ids); var scores = new List<float>(); for (int s = 0; s < 4; s++) { await d.StepAsync(new[] { (s * 5 + n) % 32 }); scores.AddRange(await d.ReadLogitsAsync()); }
                all.Add(scores.ToArray()); if (d != dec) d.Dispose();
            }
            for (int i = 0; i < all[0].Length; i++) { if (BitConverter.SingleToInt32Bits(all[0][i]) != BitConverter.SingleToInt32Bits(all[1][i])) throw new Exception($"{n} tokens, score {i}: {all[0][i]:R}, alone {all[1][i]:R}"); compared++; }
            if (dec.LastCudaCaptureRefusal is { } refusal) throw new Exception(refusal);
            if (n == 65) before = dec.CaptureStats.Captures; else if (dec.CaptureStats.Captures != before) throw new Exception($"recorded again at {n} tokens ({before} before, {dec.CaptureStats.Captures} now)");
        }
        if (before == 0) throw new Exception("no step was recorded");
        return $"{before} recorded for 11 lengths, {compared} scores with the same bits";
    });
}
