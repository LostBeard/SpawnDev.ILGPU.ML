using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// ScatterND with few and with many updates, single values and slices, with places addressed twice (the last one wins), counted from the end, and outside the tensor (left out), against the same updates applied one after the other here:
    /// from the kernel twice in a row (the second, smaller call finds what the first left behind), and from the operator with indices known when the model is compiled.
    /// The last case is ZipVoice's table of positions for 12.8 s of sound: 57,576 updates, 13.3 billion comparisons until 2026-12-24, which reset the driver of a GeForce 940MX (Worf). WebGL and Wasm leave that one out: their lanes are slow enough.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Scatter_ND_ManyUpdates_LastOneWins() => await RunTest(async accelerator =>
    {
        using var registry = new OperatorRegistry(accelerator); var random = new Random(11); var report = new List<string>();
        foreach (var (shape, depth, count) in new (int[], int, int)[] { ([240, 48], 2, 5760), ([60, 48], 2, 1440), ([60, 7, 5], 1, 90), ([9, 7, 5], 2, ScatterKernel.MostSearched), ([9, 7, 5], 2, ScatterKernel.MostSearched + 1), ([5, 3, 4, 2], 3, 200), ([2399, 48], 2, 57576) })
        {
            bool large = count > 50_000; if (large && accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) continue;
            int slices = shape.Take(depth).Aggregate(1, (a, b) => a * b), slice = shape.Skip(depth).Aggregate(1, (a, b) => a * b); var data = Enumerable.Range(0, slices * slice).Select(i => -1f - i).ToArray();
            var indices = new float[count * depth]; var updates = Enumerable.Range(0, count * slice).Select(i => 1f + i).ToArray(); var want = (float[])data.Clone(); int twice = 0; var hit = new bool[slices];
            for (int u = 0; u < count; u++)
            {
                int at = 0; bool there = true;
                for (int d = 0; d < depth; d++)
                {
                    int c = random.Next(shape[d]); if (u % 7 == 3) c -= shape[d]; if (u % 31 == 5 && d == 0) c = u % 2 == 0 ? shape[d] : -shape[d] - 1;
                    if (u == count - 1) c = (int)indices[d];        // the last one goes where the first went
                    indices[u * depth + d] = c; if (c < 0) c += shape[d]; if (c < 0 || c >= shape[d]) there = false; else at = at * shape[d] + c;
                }
                if (!there) continue; if (hit[at]) twice++; hit[at] = true; Array.Copy(updates, u * slice, want, at * slice, slice);
            }
            string what = $"[{string.Join(",", shape)}], {count} updates of {slice}"; if (twice == 0 || hit.All(h => h) && large) throw new Exception($"{what}: the case tests nothing ({twice} twice)");
            using var data1 = accelerator.Allocate1D(data); using var idx = accelerator.Allocate1D(indices); using var upd = accelerator.Allocate1D(updates); using var o = accelerator.Allocate1D(data); using var o2 = accelerator.Allocate1D<float>(data.Length);
            await accelerator.SynchronizeAsync(); var clock = System.Diagnostics.Stopwatch.StartNew();
            registry.Scatter.ScatterND(idx.View, upd.View, o.View, shape, depth, count, slice, data.Length); await accelerator.SynchronizeAsync(); double ms = clock.Elapsed.TotalMilliseconds; report.Add($"{what}: {ms:F1} ms");
            // the operator, with the indices as constants
            var op = new ScatterNDOperator(registry); var context = MakeOpCtx(accelerator, [new Tensor(data1.View, shape), new Tensor(idx.View, [count, depth]), new Tensor(upd.View, [count, .. shape.Skip(depth)])], [new Tensor(o2.View, shape)], constants: new() { ["input_1"] = indices });
            op.Execute(context); await accelerator.SynchronizeAsync();
            foreach (var (how, view) in new[] { ("the kernel", o.View), ("the operator", o2.View) })
            {
                var got = await view.CopyToHostAsync(); for (int i = 0; i < want.Length; i++) if (got[i] != want[i]) throw new Exception($"{what}, {how}: value {i} is {got[i]}, not {want[i]} (the tensor had {data[i]})");
            }
        }
        // two numbers an update (its place and its order) and one a slice; WebGL sorts the updates instead of marking the last one of each slice
        const int few = 5760, many = 57576; bool all57 = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
        long kept = 4L * (accelerator.AcceleratorType == AcceleratorType.WebGL ? 2 * few + accelerator.ComputeRadixSortPairsTempStorageSize<int, int, AscendingInt32>(few) : all57 ? 2 * many + 2399 * 48 : 2 * few + 240 * 48), freed = registry.Scatter.ReleaseScratch(), again = registry.Scatter.ReleaseScratch();
        if (freed != kept || again != 0) throw new Exception($"the kernel gave back {freed:N0} bytes, then {again:N0}: {kept:N0} and 0 expected");
        string all = string.Join("; ", report); Console.WriteLine($"[Scatter] {accelerator.AcceleratorType}: {all}"); return all;
    });
}
