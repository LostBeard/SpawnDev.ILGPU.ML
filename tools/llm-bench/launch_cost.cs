#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// What queuing one small kernel costs the host on CUDA: dotnet run tools/llm-bench/launch_cost.cs -c Release
// ILGPU's launch (one struct of arguments), by number of views; the card's work is as small as it gets, 200 launches between two waits, so the queue never fills.
using System.Diagnostics; using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda;
using var context = Context.Create(b => b.Cuda().EnableAlgorithms()); using var acc = (CudaAccelerator)context.GetCudaDevice(0).CreateAccelerator(context); var stream = (CudaStream)acc.DefaultStream; using var a = acc.Allocate1D<float>(4096); a.MemSetToZero();
var one = acc.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>>(One); var six = acc.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(Six); var auto = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>(Auto);
var small = new KernelConfig(1, 64); var v = a.View;
void Time(string name, Action launch, int n = 200)
{
    for (int i = 0; i < 2000; i++) { launch(); if (i % 200 == 0) stream.Synchronize(); } stream.Synchronize(); var us = new List<double>(); var whole = new List<double>();
    for (int r = 0; r < 60; r++) { long t = Stopwatch.GetTimestamp(); for (int i = 0; i < n; i++) launch(); us.Add(Stopwatch.GetElapsedTime(t).TotalMicroseconds / n); stream.Synchronize(); whole.Add(Stopwatch.GetElapsedTime(t).TotalMicroseconds / n); }
    us.Sort(); whole.Sort(); Console.WriteLine($"{name,-46} queued in {us[30]:F2} us (best {us[0]:F2}), done after {whole[30]:F2}");
}
Time("1 view", () => one(small, v)); Time("6 views, 4 numbers", () => six(small, v, v, v, v, v, v, 1, 2, 3, 4)); Time("auto-grouped, 1 view", () => auto(64, v)); Time("1 view, in a binding held around all", () => one(small, v)); using (acc.BindScoped()) Time("6 views, the accelerator bound around", () => six(small, v, v, v, v, v, v, 1, 2, 3, 4));
Time("1 view, 64 groups", () => one(new KernelConfig(64, 64), v)); var turn = 0; Time("three kernels by turns", () => { switch (turn++ % 3) { case 0: one(small, v); break; case 1: six(small, v, v, v, v, v, v, 1, 2, 3, 4); break; default: auto(64, v); break; } });
Time("1 view, 20 between two waits", () => one(small, v), 20);
// behind a kernel of some milliseconds: the card is busy, so this is what the host alone needs
var slow = acc.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, int>(Slow);
foreach (int n in new[] { 50, 200, 500 }) foreach (var (name, launch) in new (string, Action)[] { ("1 view", () => one(small, v)), ("6 views, 4 numbers", () => six(small, v, v, v, v, v, v, 1, 2, 3, 4)) })
{
    var us = new List<double>(); double all = 0; for (int r = 0; r < 40; r++) { long s = Stopwatch.GetTimestamp(); slow(new KernelConfig(256, 64), v, 3_000_000); long t = Stopwatch.GetTimestamp(); for (int i = 0; i < n; i++) launch(); us.Add(Stopwatch.GetElapsedTime(t).TotalMicroseconds / n); stream.Synchronize(); all = Stopwatch.GetElapsedTime(s).TotalMilliseconds; }
    us.Sort(); Console.WriteLine($"{n,4} behind a long kernel, {name,-20} {us[20]:F2} us (best {us[0]:F2}); all done after {all:F1} ms");
}
static void One(ArrayView1D<float, Stride1D.Dense> a) { a[Grid.GlobalIndex.X & 4095] = 1f; }
static void Six(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> c, ArrayView1D<float, Stride1D.Dense> d, ArrayView1D<float, Stride1D.Dense> e, ArrayView1D<float, Stride1D.Dense> f, int g, int h, int i, int j) { int x = Grid.GlobalIndex.X & 255; a[x] = b[x + g] + c[x + h] + d[x + i] + e[x + j] + f[x]; }
static void Slow(ArrayView1D<float, Stride1D.Dense> a, int n) { float x = a[Grid.GlobalIndex.X & 4095]; for (int i = 0; i < n; i++) x = x * .999f + 1f; a[Grid.GlobalIndex.X & 4095] = x; }
static void Auto(Index1D i, ArrayView1D<float, Stride1D.Dense> a) { a[i] = 1f; }
