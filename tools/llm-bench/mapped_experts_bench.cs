#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// How fast a card gets missing experts (Qwen4: 61 of about 2 MB a token) out of page-locked host memory: uploaded by the host as today, or read by a kernel from the same memory, which needs no answer from the host first.
// Both ways by turns, 1, 4, 16 and 61 experts launched without waiting, one wait at the end. Written and run by Data (2026-12-29); the numbers are in Plans/fast-enough-2026-12-29.md.
//
//   dotnet run tools/llm-bench/mapped_experts_bench.cs -c Release [megabytes an expert]
using System.Diagnostics; using System.Runtime.InteropServices; using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML;
using var context = MLContext.Create().ToContext(); using var acc = context.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(context);
double mb = args.Length > 0 ? double.Parse(args[0], System.Globalization.CultureInfo.InvariantCulture) : 2.0; long one = (long)(mb * (1 << 20)) & ~4095L, all = 1536L << 20; int longs = (int)(one / 8), places = (int)(all / one); var rng = new Random(1);
using var host = acc.AllocatePageLocked1D<long>(all / 8); var words = host.Span; for (int i = 0; i < words.Length; i++) words[i] = i * 0x1E3779B97F4A7C15L;
const int token = 61; using var pool = acc.Allocate1D<long>((long)longs * token);
var read = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<long>>(Kernels.Read);
Console.WriteLine($"# {acc.Name}, {one / 1048576.0:F2} MB an expert, {places} places, host pointer used as it is: {((CudaDevice)acc.Device).SupportsUsingHostPointerForRegisteredMemory}");
foreach (int count in new[] { 1, 4, 16, token })
{
    var ms = new Dictionary<bool, List<double>> { [false] = [], [true] = [] };
    for (int r = 0; r < 2 * (count == 1 ? 300 : count == token ? 30 : 100); r++)
    {
        bool card = r % 2 == 1; var from = new long[count]; for (int e = 0; e < count; e++) from[e] = (long)rng.Next(places) * longs;
        acc.Synchronize(); long t = Stopwatch.GetTimestamp();
        for (int e = 0; e < count; e++)
        {
            var to = pool.View.SubView((long)e * longs, longs); var source = host.ArrayView.SubView(from[e], longs);
            if (card) read(longs, to.BaseView, source); else to.BaseView.CopyFrom(acc.DefaultStream, source);
        }
        acc.Synchronize(); if (r >= 10) ms[card].Add(Stopwatch.GetElapsedTime(t).TotalMilliseconds);
        if (r < 6) for (int e = 0; e < count; e++) { var got = pool.View.SubView((long)e * longs, longs).GetAsArray1D(); if (!got.AsSpan().SequenceEqual(host.Span.Slice((int)from[e], longs))) throw new Exception($"expert {e} of {count} is wrong ({(card ? "kernel" : "upload")})"); }
    }
    foreach (bool card in new[] { false, true }) { var m = ms[card]; m.Sort(); double mid = m[m.Count / 2]; Console.WriteLine($"{count,3}, {(card ? "read by a kernel" : "uploaded"),-16}: {mid,7:F3} ms (10 to 90 %: {m[m.Count / 10]:F3} to {m[m.Count * 9 / 10]:F3}), {count * one / mid / 1e6,5:F1} GB/s"); }
}
static class Kernels { public static void Read(Index1D i, ArrayView<long> to, ArrayView<long> from) => to[i] = from[i]; }
