#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// Qwen4 expert residency (Plans/qwen4exp-expert-residency-2026-12-21.md): how much host memory can this machine page-lock for CUDA?
//   dotnet run tools/qwen4exp-ref/probe_pagelock_limit.cs [maxGB=22] [keepFreeGB=4]
// The design keeps every routed expert (20.5 GB, one ~0.5 GB block at a time) in page-locked host memory. Windows and the driver may refuse long
// before RAM runs out; then the store needs pageable blocks behind a small page-locked staging ring instead. Allocates 512 MB blocks and TOUCHES
// them until one is refused, maxGB is reached, or less than keepFreeGB of RAM is left (it must not push the machine into the page file), then
// times expert-sized uploads from the first and the last block. Needs a CUDA device; close whatever else needs the RAM.
using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;

double maxGB = args.Length > 0 ? double.Parse(args[0]) : 22, keepFreeGB = args.Length > 1 ? double.Parse(args[1]) : 4;
const long Block = 512L << 20;
const int Expert = 2_200_000;

using var context = Context.Create(b => b.Cuda());
using var acc = context.GetCudaDevice(0).CreateAccelerator(context);
// available physical memory, from the OS: GC.GetGCMemoryInfo's load is only refreshed by a collection
double FreeGB() { GC.Collect(0); var i = GC.GetGCMemoryInfo(GCKind.Any); return (i.TotalAvailableMemoryBytes - i.MemoryLoadBytes) / (double)(1L << 30); }
Console.WriteLine($"device: {acc.Name}; RAM the process may use: {GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (double)(1L << 30):F1} GB, free now {FreeGB():F1} GB");

using var dev = acc.Allocate1D<byte>(Expert * 32L);
using var stream = acc.CreateStream();
double UploadUs(byte[] src)
{
    double best = double.MaxValue;
    for (int r = 0; r < 5; r++)
    {
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < 32; i++) dev.View.SubView((long)i * Expert, Expert).CopyFromCPU(stream, ref src[(long)i * Expert], Expert);
        stream.Synchronize();
        best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / 32);
    }
    return best;
}

var held = new List<PageLockedArray1D<byte>>();
string stop = $"reached maxGB = {maxGB}";
while ((held.Count + 1) * 0.5 <= maxGB)
{
    double free = FreeGB();
    if (free < keepFreeGB + 0.5) { stop = $"only {free:F1} GB of RAM left (keepFreeGB = {keepFreeGB})"; break; }
    var sw = Stopwatch.StartNew();
    try
    {
        var pl = acc.AllocatePageLocked1D<byte>(Block, uninitialized: true);
        held.Add(pl);
        pl.GetArray().AsSpan().Fill((byte)held.Count);
    }
    catch (Exception ex) { stop = $"block {held.Count + 1} refused: {ex.GetType().Name}: {ex.Message}"; break; }
    if (held.Count % 4 == 0) Console.WriteLine($"  {held.Count * 0.5:F1} GB page-locked (last block {sw.Elapsed.TotalMilliseconds:F0} ms), {FreeGB():F1} GB of RAM free");
}
Console.WriteLine($"page-locked {held.Count * 0.5:F1} GB; stopped: {stop}");
if (held.Count > 0)
    Console.WriteLine($"2.2 MB upload: first block {UploadUs(held[0].GetArray()):F0} us, last block {UploadUs(held[^1].GetArray()):F0} us");
foreach (var h in held) h.Dispose();
Console.WriteLine("done");
