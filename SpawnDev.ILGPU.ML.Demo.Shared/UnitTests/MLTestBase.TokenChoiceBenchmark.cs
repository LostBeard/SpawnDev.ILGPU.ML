using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>The next token's choice on the device, as every step of a chat makes it: one thread per pair against groups (<see cref="GpuArgMax.GroupsOnWebGPU"/>), by turns, device time of each launch. Both must choose the same.</summary>
    [TestMethod(Timeout = 300000, Category = "HeavyModel")]
    public Task TokenChoice_Groups_Benchmark() => RunTest(async accelerator =>
    {
        if (accelerator is not WebGPUAccelerator device || !device.NativeAccelerator.HasTimestampQuery) throw new UnsupportedTestException("device times by launch: WebGPU with timestamps");
        var (groups, timed) = (GpuArgMax.GroupsOnWebGPU, WebGPUBackend.EnableDispatchTimestamps);
        try
        {
            foreach (int n in new[] { 49_152, 151_936, 262_144 })
            {
                var values = new float[n]; var random = new Random(n); for (int i = 0; i < n; i++) values[i] = (float)(random.NextDouble() * 30 - 20);
                int best = n * 5 / 7; values[best] = 40; values[best + 1000] = 40;      // the lower of two that are the same
                using var logits = accelerator.Allocate1D(values); using var token = accelerator.Allocate1D<float>(64); using var argmax = new GpuArgMax(accelerator);
                var times = new Dictionary<(bool, string), List<double>>();
                for (int round = 0; round < 12; round++)
                    foreach (bool on in new[] { false, true })
                    {
                        GpuArgMax.GroupsOnWebGPU = on; await device.DrainDispatchTimestampsAsync(); WebGPUBackend.EnableDispatchTimestamps = true;
                        argmax.DispatchPartials(logits.View, n); int chosen = await argmax.FinishAsync(n, token.View); var report = await device.DrainDispatchTimestampsAsync(); WebGPUBackend.EnableDispatchTimestamps = false;
                        if (chosen != best) throw new Exception($"{n} values, groups {on}: chose {chosen} instead of {best}");
                        if (round < 3) continue;
                        foreach (var d in report.Dispatches) { var key = (on, $"{d.Kernel} {d.WorkgroupsX} x {d.GroupSize}"); if (!times.TryGetValue(key, out var list)) times[key] = list = new(); list.Add(d.GpuNs / 1e3); }
                    }
                foreach (var (key, list) in times.OrderBy(t => t.Key.Item1)) { list.Sort(); Console.WriteLine($"[Choice] {n} values, {(key.Item1 ? "groups" : "threads")}: {key.Item2} {list[list.Count / 2]:F1} us (least {list[0]:F1}, {list.Count} times)"); }
            }
        }
        finally { (GpuArgMax.GroupsOnWebGPU, WebGPUBackend.EnableDispatchTimestamps) = (groups, timed); }
    });
}
