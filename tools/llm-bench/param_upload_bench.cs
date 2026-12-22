#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// What a small parameter upload before every launch costs on the desktop backends. ArrayView.CopyFromCPU waits for the whole stream afterwards
// (AcceleratorStream.EnsureHostCopyConsumed: the host array may be reused when it returns), so a graph whose operators upload a few ints each cannot queue
// ahead. Compared, for kernels of several lengths: no upload, CopyFromCPU, and an unsynchronized copy from a pinned ring that waits once a turn.
//
//   dotnet run param_upload_bench.cs -c Release -- [cuda|opencl] [launches=2000]
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using SpawnDev.ILGPU.ML;

bool cl = args.Length > 0 && args[0] == "opencl";
int launches = args.Length > 1 ? int.Parse(args[1]) : 2000;
using var context = MLContext.Create().ToContext();
using var acc = cl ? context.GetCLDevices()[0].CreateAccelerator(context) : context.GetCudaDevices()[0].CreateAccelerator(context);
Console.WriteLine($"{acc.Name} ({acc.AcceleratorType}), {launches} launches a point, 16 ints of parameters each");
const int Ring = 64, Ints = 16;
var slots = Enumerable.Range(0, Ring).Select(_ => acc.Allocate1D<int>(Ints)).ToArray();
var hosts = Enumerable.Range(0, Ring).Select(_ => GC.AllocateArray<int>(Ints, pinned: true)).ToArray();
using var data = acc.Allocate1D<float>(1 << 20);
data.MemSetToZero();
var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(Kernels.Work);

(double Queue, double Total) Time(int items, int mode)
{
    var values = new int[Ints];
    void Launch(int i)
    {
        int s = i % Ring;
        values[0] = items >= 1 << 18 ? 64 : 4; values[1] = i;
        if (mode == 1) slots[s].View.CopyFromCPU(values);
        else if (mode == 2)
        {
            if (s == 0 && i > 0) acc.Synchronize();          // the ring's host arrays are free again
            values.CopyTo(hosts[s], 0);
            slots[s].View.BaseView.CopyFromCPUUnsafeAsync(ref hosts[s][0], Ints);
        }
        kernel(items, data.View, slots[s].View);
    }
    foreach (var (h, d) in hosts.Zip(slots)) { h[0] = values[0] = items >= 1 << 18 ? 64 : 4; d.View.CopyFromCPU(h); }
    for (int i = 0; i < 100; i++) Launch(i);
    acc.Synchronize();
    var sw = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < launches; i++) Launch(i);
    double queued = sw.Elapsed.TotalMilliseconds;
    acc.Synchronize();
    return (queued * 1000 / launches, sw.Elapsed.TotalMilliseconds * 1000 / launches);
}

foreach (int items in new[] { 1 << 10, 1 << 16, 1 << 18, 1 << 20 })
{
    var best = new (double Queue, double Total)[3];
    for (int m = 0; m < 3; m++) best[m] = (double.MaxValue, double.MaxValue);
    for (int round = 0; round < 3; round++)                 // alternating, the best of three
        for (int m = 0; m < 3; m++) { var t = Time(items, m); if (t.Total < best[m].Total) best[m] = t; }
    Console.WriteLine($"{items,8} items: no upload {best[0].Total,7:F1} us a launch (host {best[0].Queue,6:F1}) | CopyFromCPU {best[1].Total,7:F1} (host {best[1].Queue,6:F1}) | pinned ring {best[2].Total,7:F1} (host {best[2].Queue,6:F1})"
        + $" | the wait costs {best[1].Total - best[2].Total:F1} us a launch");
}
foreach (var s in slots) s.Dispose();

static class Kernels
{
    public static void Work(Index1D i, ArrayView1D<float, Stride1D.Dense> d, ArrayView1D<int, Stride1D.Dense> p)
    {
        float v = d[i] + p[1];
        for (int k = 0; k < p[0]; k++) v = v * 0.999f + 1f;
        d[i] = v;
    }
}
