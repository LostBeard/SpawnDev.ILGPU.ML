#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// Can a buffer grow and shrink where it is? CUDA's virtual memory management: addresses are reserved once, pieces of memory are mapped to them and taken away again. What NVIDIA's documentation leaves open, asked of the card: whether a kernel,
// a copy and a fill may run over the border of two pieces, whether more can be mapped (or the end be taken away) while kernels read the beginning, whether a recorded graph still holds afterwards, what each step takes, and whether
// kernels are as fast on it.
//
//   dotnet run tools/llm-bench/growing_memory_probe.cs -c Release [-- full | past]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels; using System.Diagnostics; using System.Runtime.InteropServices;
using var context = MLContext.Create().ToContext(); using var acc = (CudaAccelerator)context.GetCudaDevices()[0].CreateAccelerator(context); var stream = (CudaStream)acc.DefaultStream; Console.WriteLine($"# {acc.Name}"); using var bound = acc.BindScoped();
void Ok(int error, string what) { if (error != 0) throw new Exception($"{what}: CUDA error {error}"); }
double Ms(Action a) { long t = Stopwatch.GetTimestamp(); a(); return Stopwatch.GetElapsedTime(t).TotalMilliseconds; }
long Free() => acc.TryGetFreeMemory(out long f) ? f >> 20 : -1;
Ok(Vmm.cuDeviceGetAttribute(out int can, 102, 0), "attribute"); Console.WriteLine($"virtual memory management: {(can != 0 ? "yes" : "NO")}"); if (can == 0) return;
var prop = new AllocationProp { Type = 1, LocationType = 1, LocationId = 0 }; Ok(Vmm.cuMemGetAllocationGranularity(out nuint least, prop, 0), "granularity"); Ok(Vmm.cuMemGetAllocationGranularity(out nuint best, prop, 1), "granularity"); Console.WriteLine($"granularity {least >> 10} KB, recommended {best >> 10} KB");
const long MB = 1L << 20; long reserve = 24L << 30; ulong start = 0; Console.WriteLine($"{reserve >> 30} GB of addresses reserved in {Ms(() => Ok(Vmm.cuMemAddressReserve(out start, (nuint)reserve, 0, 0, 0), "reserve")):F2} ms, free {Free()} MB");
var handles = new List<(ulong At, long Bytes, ulong Handle)>();
(double Create, double Map) Grow(long bytes)
{
    ulong handle = 0, at = handles.Count == 0 ? start : handles[^1].At + (ulong)handles[^1].Bytes; double create = Ms(() => Ok(Vmm.cuMemCreate(out handle, (nuint)bytes, prop, 0), "create"));
    double map = Ms(() => { Ok(Vmm.cuMemMap(at, (nuint)bytes, 0, handle, 0), "map"); Ok(Vmm.cuMemSetAccess(at, (nuint)bytes, new AccessDesc { LocationType = 1, LocationId = 0, Flags = 3 }, 1), "access"); }); handles.Add((at, bytes, handle)); return (create, map);
}
(double Unmap, double Release) Shrink() { var (at, bytes, handle) = handles[^1]; handles.RemoveAt(handles.Count - 1); return (Ms(() => Ok(Vmm.cuMemUnmap(at, (nuint)bytes), "unmap")), Ms(() => Ok(Vmm.cuMemRelease(handle), "release"))); }
if (args.Contains("full"))       // until the card has no more: an error, or memory of the computer without a word?
{
    int error = 0; long sum = 0, step = 128 * MB; var slowest = (Ms: 0.0, At: 0L);
    while (sum + step <= reserve)
    {
        ulong handle = 0, at = start + (ulong)sum; double ms = Ms(() => error = Vmm.cuMemCreate(out handle, (nuint)step, prop, 0)); if (error != 0) { Console.WriteLine($"{sum >> 20} MB, then CUDA error {error} after {ms:F1} ms; free {Free()} MB"); break; }
        ms += Ms(() => { Ok(Vmm.cuMemMap(at, (nuint)step, 0, handle, 0), "map"); error = Vmm.cuMemSetAccess(at, (nuint)step, new AccessDesc { LocationType = 1, LocationId = 0, Flags = 3 }, 1); }); if (error != 0) { Console.WriteLine($"{sum >> 20} MB, then CUDA error {error} from cuMemSetAccess; free {Free()} MB"); Ok(Vmm.cuMemUnmap(at, (nuint)step), "unmap"); Ok(Vmm.cuMemRelease(handle), "release"); break; }
        handles.Add((at, step, handle)); sum += step; if (ms > slowest.Ms) slowest = (ms, sum); if (sum >> 20 >= 9000) Console.WriteLine($"{sum >> 20} MB, {ms:F1} ms, free {Free()} MB");
    }
    using (var held = new Foreign(acc, sum / 4, (nint)start)) { var v = new ArrayView<int>(held, 0, sum / 4); for (int i = 0; i < 4; i++) Console.WriteLine($"all of it filled in {Ms(() => { ((ArrayView1D<int, Stride1D.Dense>)v).MemSetToZero(); acc.Synchronize(); }):F1} ms"); }
    Console.WriteLine($"slowest step {slowest.Ms:F1} ms at {slowest.At >> 20} MB"); while (handles.Count > 0) Shrink(); Console.WriteLine($"given back, free {Free()} MB"); return;
}
if (args.Contains("past"))       // a kernel one element behind the end
{
    Grow(2 * MB); using var held = new Foreign(acc, reserve / 4, (nint)start); var v = (ArrayView1D<int, Stride1D.Dense>)new ArrayView<int>(held, 0, reserve / 4); var touch = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, int>(Kernels.Add); int n = (int)(2 * MB / 4);
    touch(n, v.SubView(0L, (long)n), 1); acc.Synchronize(); Console.WriteLine("up to the end: fine");
    try { touch(n, v.SubView(1L, (long)n), 1); acc.Synchronize(); Console.WriteLine("one element behind it: NO ERROR"); } catch (Exception e) { Console.WriteLine($"one element behind it: {e.Message}"); }
    try { using var after = acc.Allocate1D<int>(4); after.MemSetToZero(); acc.Synchronize(); Console.WriteLine("the accelerator still works"); } catch (Exception e) { Console.WriteLine($"and everything afterwards: {e.Message}"); }
    Environment.Exit(0);
}
foreach (long mb in new long[] { 64, 64, 2, 512, 512 }) { long before = Free(); var (c, m) = Grow(mb * MB); Console.WriteLine($"{mb,4} MB more: made in {c:F2} ms, mapped in {m:F2} ms; free {before} -> {Free()} MB"); }
using var whole = new Foreign(acc, reserve / 4, (nint)start); var all = new ArrayView<int>(whole, 0, reserve / 4); ArrayView1D<int, Stride1D.Dense> At(long mb, long count, long shift = 0) => all.SubView(mb * MB / 4 + shift, count);
// over the border of the first two pieces
var host = Enumerable.Range(0, 2_000_000).Select(i => i * 7 + 3).ToArray(); var border = At(64, host.Length, -1_000_000); border.CopyFromCPU(host); var got = new int[host.Length]; border.CopyToCPU(got); Console.WriteLine($"a copy over the border: {(got.AsSpan().SequenceEqual(host) ? "right" : "WRONG")}");
var add = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, int>(Kernels.Add); add(host.Length, border, 5); border.CopyToCPU(got); Console.WriteLine($"a kernel over the border: {(got.Zip(host).All(p => p.First == p.Second + 5) ? "right" : "WRONG")}");
border.MemSetToZero(); acc.Synchronize(); border.CopyToCPU(got); Console.WriteLine($"a fill over the border: {(got.All(v => v == 0) ? "right" : "WRONG")}");
// while kernels read the beginning: more is mapped, and taken away at the end
var slow = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, int>(Kernels.Slow); var begin = At(0, 4_000_000); begin.MemSetToZero(); acc.Synchronize(); double alone = Ms(() => { slow(4_000_000, begin, 20000); acc.Synchronize(); }); begin.CopyToCPU(got = new int[4_000_000]); var right = got; begin.MemSetToZero(); acc.Synchronize();
double launch = 0, grow = 0, shrink = 0, rest = 0; launch = Ms(() => slow(4_000_000, begin, 20000)); stream.Flush(); grow = Ms(() => Grow(256 * MB)); shrink = Ms(() => Shrink()); rest = Ms(acc.Synchronize); begin.CopyToCPU(got = new int[4_000_000]);
Console.WriteLine($"a kernel of {alone:F0} ms on the beginning; meanwhile 256 MB more in {grow:F2} ms and gone again in {shrink:F2} ms, then {rest:F0} ms until the kernel was done: {(got.AsSpan().SequenceEqual(right) ? "right" : "WRONG")}");
// a recorded graph that reads the beginning, launched after the buffer grew
var main = (CudaStream)acc.CreateStream(); begin.MemSetToZero(); acc.Synchronize();
using (acc.WithDefaultStream(main)) { main.BeginCapture(CudaStreamCaptureMode.ThreadLocal); add(4_000_000, begin, 1); using var graph = main.EndCapture(); using var exec = graph.Instantiate(); exec.Launch(main); main.Synchronize(); Grow(128 * MB); exec.Launch(main); main.Synchronize(); Shrink(); exec.Launch(main); main.Synchronize(); begin.CopyToCPU(got); Console.WriteLine($"a recorded graph before, after growing and after shrinking: {(got.All(v => v == 3) ? "right" : $"WRONG ({got[0]})")}"); }
// as fast? One row times 2048 -> 12288 in Q8_0, weights in an ordinary buffer and in the mapped ones, over their borders
using (var mm = new FusedDequantMatMul(acc))
{
    const int K = 2048, N = 12288, Count = 24; var raw = new byte[(long)N * K / 32 * 34]; var rng = new Random(1); rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += 34) { raw[b] = 0; raw[b + 1] = 0x10; }
    using var own = acc.Allocate1D<byte>((long)Count * raw.Length); var mapped = all.Cast<byte>().SubView(0, own.Length); for (int i = 0; i < Count; i++) { own.View.SubView((long)i * raw.Length, raw.Length).CopyFromCPU(raw); mapped.SubView((long)i * raw.Length, raw.Length).CopyFromCPU(raw); }
    using var x = acc.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = acc.Allocate1D<float>(N); float[][] bits = new float[2][]; double[] us = [1e9, 1e9];
    for (int round = 0; round < 6; round++) for (int w = 0; w < 2; w++) { ArrayView1D<byte, Stride1D.Dense> from = w == 0 ? own.View : mapped; void All() { for (int r = 0; r < 4; r++) for (int i = 0; i < Count; i++) mm.ForwardRows(x.View, from.SubView((long)i * raw.Length, raw.Length), o.View, 1, K, N, GGMLType.Q8_0); } if (round == 0) All(); acc.Synchronize(); us[w] = Math.Min(us[w], Ms(() => { All(); acc.Synchronize(); }) * 1000 / (4 * Count)); bits[w] = o.GetAsArray1D(); }
    Console.WriteLine($"{K} -> {N}: {us[0]:F1} us from an ordinary buffer, {us[1]:F1} us from mapped pieces, {(bits[0].AsSpan().SequenceEqual(bits[1]) ? "the same bits" : "OTHER BITS")}");
}
acc.Synchronize(); while (handles.Count > 0) { long mb = handles[^1].Bytes / MB, before = Free(); var (u, r) = Shrink(); Console.WriteLine($"{mb,4} MB taken away: {u:F2} ms, given back in {r:F2} ms; free {before} -> {Free()} MB"); }
Ok(Vmm.cuMemAddressFree(start, (nuint)reserve), "free the addresses");
double plain = Ms(() => { using var b = acc.Allocate1D<byte>(512 * MB); }); Console.WriteLine($"for comparison, an ordinary buffer of 512 MB made and disposed of: {plain:F2} ms");

static class Kernels
{
    public static void Add(Index1D i, ArrayView1D<int, Stride1D.Dense> d, int by) => d[i] += by;
    public static void Slow(Index1D i, ArrayView1D<int, Stride1D.Dense> d, int steps) { int v = d[i] + i; for (int k = 0; k < steps; k++) v = v * 1664525 + 1013904223; d[i] = v; }
}
[StructLayout(LayoutKind.Sequential)] struct AllocationProp { public int Type, HandleTypes, LocationType, LocationId; public nint Win32; public byte Compression, Rdma; public ushort Usage; public uint Reserved; }
[StructLayout(LayoutKind.Sequential)] struct AccessDesc { public int LocationType, LocationId, Flags; }
static unsafe class Vmm
{
    const string Lib = "nvcuda.dll";
    [DllImport(Lib)] public static extern int cuDeviceGetAttribute(out int value, int attribute, int device);
    [DllImport(Lib)] public static extern int cuMemGetAllocationGranularity(out nuint granularity, in AllocationProp prop, int option);
    [DllImport(Lib)] public static extern int cuMemAddressReserve(out ulong ptr, nuint size, nuint alignment, ulong addr, ulong flags);
    [DllImport(Lib)] public static extern int cuMemAddressFree(ulong ptr, nuint size);
    [DllImport(Lib)] public static extern int cuMemCreate(out ulong handle, nuint size, in AllocationProp prop, ulong flags);
    [DllImport(Lib)] public static extern int cuMemRelease(ulong handle);
    [DllImport(Lib)] public static extern int cuMemMap(ulong ptr, nuint size, nuint offset, ulong handle, ulong flags);
    [DllImport(Lib)] public static extern int cuMemUnmap(ulong ptr, nuint size);
    [DllImport(Lib)] public static extern int cuMemSetAccess(ulong ptr, nuint size, in AccessDesc desc, nuint count);
}
// an address range that somebody else looks after
sealed class Foreign : MemoryBuffer
{
    public Foreign(Accelerator a, long length, nint at) : base(a, length, 4) => NativePtr = at;
    protected override void MemSet(AcceleratorStream stream, byte value, in ArrayView<byte> target) => CudaMemoryBuffer.CudaMemSet((CudaStream)stream, value, target);
    protected override void CopyFrom(AcceleratorStream stream, in ArrayView<byte> source, in ArrayView<byte> target) => CudaMemoryBuffer.CudaCopy((CudaStream)stream, source, target);
    protected override void CopyTo(AcceleratorStream stream, in ArrayView<byte> source, in ArrayView<byte> target) => CudaMemoryBuffer.CudaCopy((CudaStream)stream, source, target);
    protected override void DisposeAcceleratorObject(bool disposing) { }
}
