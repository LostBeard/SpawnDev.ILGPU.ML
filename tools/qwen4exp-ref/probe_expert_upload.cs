#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// Qwen4 expert residency, step 2 (Plans/qwen4exp-expert-residency-2026-12-21.md): how fast do expert-sized uploads reach a CUDA card?
//   dotnet run tools/qwen4exp-ref/probe_expert_upload.cs [poolMB=512]
// Prints GB/s for 2.1 MB uploads (one expert) from pageable and page-locked host memory, the latency of a batch of 8 (one MoE
// block's miss set at worst), one large copy for reference, and whether uploads slow down while a memory-bound kernel runs on
// another stream (the per-token overlap the design needs). Takes about a minute; needs a CUDA device; nothing else on the card.
using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;

long poolMB = args.Length > 0 ? long.Parse(args[0]) : 512;
const int Expert = 2_200_000;                                     // bytes: one Qwen4 expert (gate + up + down, Q5_K blocks)
long pool = poolMB << 20;
int chunks = (int)(pool / Expert);

using var context = Context.Create(b => b.Cuda());
using var acc = context.GetCudaDevice(0).CreateAccelerator(context);
Console.WriteLine($"device: {acc.Name}, {acc.MemorySize >> 20} MB; pool {poolMB} MB = {chunks} expert-sized chunks of {Expert / 1e6:F1} MB");

using var dev = acc.Allocate1D<byte>(pool);
var pageable = new byte[pool];
new Random(1).NextBytes(pageable);
using var locked = acc.AllocatePageLocked1D<byte>(pool, uninitialized: true);
var pinned = locked.GetArray();
pageable.AsSpan().CopyTo(pinned);
using var copyStream = acc.CreateStream();
using var kernelStream = acc.CreateStream();

double Run(Action body, int reps = 3)
{
    double best = double.MaxValue;
    for (int r = 0; r < reps; r++)
    {
        var sw = Stopwatch.StartNew(); body(); best = Math.Min(best, sw.Elapsed.TotalSeconds);
    }
    return best;
}

void Chunks(byte[] src, AcceleratorStream s)
{
    for (int i = 0; i < chunks; i++)
        dev.View.SubView((long)i * Expert, Expert).CopyFromCPU(s, ref src[(long)i * Expert], Expert);
    s.Synchronize();
}

// 1-2: expert-sized uploads, pageable vs page-locked
Chunks(pinned, copyStream);                                        // warm-up (context, first-touch)
double tPage = Run(() => Chunks(pageable, copyStream));
double tPin = Run(() => Chunks(pinned, copyStream));
Console.WriteLine($"2.1 MB uploads, pageable   : {pool / tPage / 1e9:F2} GB/s ({tPage / chunks * 1e6:F0} us each)");
Console.WriteLine($"2.1 MB uploads, page-locked: {pool / tPin / 1e9:F2} GB/s ({tPin / chunks * 1e6:F0} us each)");

// 3: a batch of 8 (one block's worst-case misses), then wait: the per-block latency a decode step would see
int batches = chunks / 8;
var lat = new List<double>();
for (int b = 0; b < batches; b++)
{
    var sw = Stopwatch.StartNew();
    for (int j = 0; j < 8; j++)
    {
        long off = (long)(b * 8 + j) * Expert;
        dev.View.SubView(off, Expert).CopyFromCPU(copyStream, ref pinned[off], Expert);
    }
    copyStream.Synchronize();
    lat.Add(sw.Elapsed.TotalSeconds * 1e6);
}
lat.Sort();
Console.WriteLine($"batch of 8 page-locked uploads then sync: median {lat[lat.Count / 2]:F0} us, p90 {lat[(int)(lat.Count * 0.9)]:F0} us ({batches} batches)");

// 4: one large page-locked copy (the ceiling)
double tBig = Run(() => { dev.View.CopyFromCPU(copyStream, ref pinned[0], pool); copyStream.Synchronize(); });
Console.WriteLine($"one {poolMB} MB page-locked copy : {pool / tBig / 1e9:F2} GB/s");

// 5: overlap: a memory-bound kernel (read a, write b: like a GEMV streaming its weights) on its own stream while the uploads run
long n = Math.Min(64L << 20, (acc.MemorySize - pool) / 3 / sizeof(float));   // floats per buffer, leave room
using var a = acc.Allocate1D<float>(n);
using var bOut = acc.Allocate1D<float>(n);
a.MemSetToZero(); acc.Synchronize();
var stream2x = acc.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>>(Stream2x);
int kernelReps = 20;
void LaunchKernels() { for (int r = 0; r < kernelReps; r++) stream2x(kernelStream, (int)n, a.View, bOut.View); }   // async on CUDA
void Kernels() { LaunchKernels(); kernelStream.Synchronize(); }
Kernels();
double tK = Run(Kernels);
double tC = Run(() => Chunks(pinned, copyStream));
double tBoth = Run(() =>
{
    LaunchKernels();                                               // queued on kernelStream, returns at once
    Chunks(pinned, copyStream);                                    // page-locked uploads on copyStream meanwhile
    kernelStream.Synchronize();
});
double kGBs = 2.0 * n * sizeof(float) * kernelReps / tK / 1e9;
Console.WriteLine($"kernel alone: {tK * 1e3:F0} ms ({kGBs:F0} GB/s device traffic); uploads alone: {tC * 1e3:F0} ms; both at once: {tBoth * 1e3:F0} ms " +
                  $"(serial would be {(tK + tC) * 1e3:F0} ms; overlap hides {Math.Max(0, (tK + tC - tBoth)) / Math.Min(tK, tC):P0} of the shorter)");
Console.WriteLine("done");

static void Stream2x(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = x[i] * 1.0001f + 1f;
