#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// What a block of a mixture of experts costs beside its kernels when the host chooses the experts: a kernel, 256 scores to the host, a plan of 56 ints back, the next kernel. Ways to read and to send, each against the
// same kernels and the same upload without a question to the card. CUDA.
//
//   dotnet run tools/llm-bench/round_trip_bench.cs -c Release -- [blocks=2000]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU; using SpawnDev.ILGPU.ML; using System.Diagnostics;
int blocks = args.Length > 0 ? int.Parse(args[0]) : 2000; const int Scores = 256, Plan = 56, Ring = 64;
bool marks = args.Contains("marks"); using var context = (marks ? MLContext.Create().Profiling() : MLContext.Create()).ToContext(); using var acc = (CudaAccelerator)context.GetCudaDevices()[0].CreateAccelerator(context); var stream = (CudaStream)acc.DefaultStream; Console.WriteLine($"# {acc.Name}, {blocks} blocks");
using var data = acc.Allocate1D<float>(1 << 20); data.MemSetToZero(); using var read = acc.Allocate1D<float>(Scores); using var plans = acc.Allocate1D<int>(Ring * Plan);
using var inLock = acc.AllocatePageLocked1D<float>(Scores); using var outLock = acc.AllocatePageLocked1D<int>(Ring * Plan); float[] host = inLock.GetArray(); int[] planLock = outLock.GetArray(), planPinned = GC.AllocateArray<int>(Ring * Plan, pinned: true); var array = new float[Scores];
var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(Kernels.Work);
var api = CudaAPI.CurrentAPI; IntPtr done; using (acc.BindScoped()) CudaException.ThrowIfFailed(api.CreateEvent(out done, CudaEventFlags.CU_EVENT_DISABLE_TIMING));
string[] reads = ["nothing is read", "a copy on the card, CopyToHostAsync (now)", "CopyToCPU", "page-locked, wait for the event", "page-locked, query the event", "page-locked, flush, look at the memory"];
async Task<double> Time(int items, int way, bool locked)
{
    async Task Block(int i)
    {
        int at = i % Ring * Plan; kernel(items, data.View, plans.View.SubView(at, Plan)); var scores = data.View.SubView(0, Scores);
        switch (way)
        {
            case 1: read.View.CopyFrom(scores); array = await read.View.CopyToHostAsync().ConfigureAwait(false); break;
            case 2: scores.CopyToCPU(array); break;
            case 3: case 4: case 5:
                using (acc.BindScoped())
                {
                    if (way == 5) Volatile.Write(ref host[Scores - 1], float.NaN);
                    scores.BaseView.CopyToCPUUnsafeAsync(stream, ref host[0], Scores);
                    if (way == 5) { stream.Flush(); while (float.IsNaN(Volatile.Read(ref host[Scores - 1]))) Thread.SpinWait(4); }
                    else { CudaException.ThrowIfFailed(api.RecordEvent(done, stream.StreamPtr)); if (way == 3) CudaException.ThrowIfFailed(api.SynchronizeEvent(done)); else while (api.QueryEvent(done) == CudaError.CUDA_ERROR_NOT_READY) Thread.SpinWait(4); }
                }
                break;
        }
        int next = (i + 1) % Ring * Plan; var from = locked ? planLock : planPinned; if (way == 0 && next == 0) acc.Synchronize();
        from[next] = 64; from[next + 1] = i; plans.View.SubView(next, Plan).BaseView.CopyFromCPUUnsafeAsync(stream, ref from[next], Plan);
    }
    for (int i = 0; i < Ring; i++) { planLock[i * Plan] = planPinned[i * Plan] = 64; } plans.View.CopyFromCPU(planPinned); for (int i = 0; i < 128; i++) await Block(i); acc.Synchronize();
    var sw = Stopwatch.StartNew(); for (int i = 0; i < blocks; i++) await Block(i); acc.Synchronize(); return sw.Elapsed.TotalMicroseconds / blocks;
}
if (args.Contains("alone")) foreach (int items in new[] { 1 << 16, 1 << 19 })
{
    var best = new double[2, reads.Length]; for (int p = 0; p < 2; p++) for (int w = 0; w < reads.Length; w++) best[p, w] = 1e9;
    for (int round = 0; round < 5; round++) for (int p = 0; p < 2; p++) for (int w = 0; w < reads.Length; w++) best[p, w] = Math.Min(best[p, w], await Time(items, w, p == 1));
    Console.WriteLine($"{items} items:"); for (int w = 0; w < reads.Length; w++) Console.WriteLine($"  {reads[w],-44} {best[0, w],7:F1} us a block, {best[0, w] - best[0, 0],6:F1} more; the plan from page-locked memory {best[1, w],7:F1}, {best[1, w] - best[1, 0],6:F1} more");
}
// The same with what follows in a model: many short launches behind the first kernel, before the host asks again. Windows' driver collects launches; a flush has it pass them on.
double pace = 0; int firstKernel = args.FirstOrDefault(a => a.StartsWith("first=")) is { } f ? int.Parse(f[6..]) : 20; bool marking = false; var times = new double[2]; async Task<double> Model(int small, int way, int[] flushAfter)
{
    var list = new List<ProfilingMarker>(); void Here() { if (marking) list.Add(stream.AddProfilingMarker()); }
    async Task Block(int i)
    {
        int at = i % Ring * Plan; Here(); plans.View.SubView(at, Plan).BaseView.CopyFromCPUUnsafeAsync(stream, ref planPinned[at], Plan); Here();
        kernel(1 << firstKernel, data.View, plans.View.SubView(at, Plan)); if (flushAfter.Contains(0)) stream.Flush();
        for (int k = 1; k <= small; k++) { if (pace > 0) { long until = Stopwatch.GetTimestamp() + (long)(pace * 1e-6 * Stopwatch.Frequency); while (Stopwatch.GetTimestamp() < until) ; } kernel(1 << 12, data.View, plans.View.SubView(at, Plan)); Here(); if (flushAfter.Contains(k)) stream.Flush(); }
        var scores = data.View.SubView(0, Scores);
        if (way == 0) { if (i % Ring == Ring - 1) acc.Synchronize(); }
        else if (way == 1) { read.View.CopyFrom(scores); array = await read.View.CopyToHostAsync().ConfigureAwait(false); }
        else using (acc.BindScoped()) { scores.BaseView.CopyToCPUUnsafeAsync(stream, ref host[0], Scores); CudaException.ThrowIfFailed(api.RecordEvent(done, stream.StreamPtr)); CudaException.ThrowIfFailed(api.SynchronizeEvent(done)); }
    }
    for (int i = 0; i < 128; i++) await Block(i); acc.Synchronize(); foreach (var m in list) m.Dispose(); list.Clear(); var sw = Stopwatch.StartNew(); for (int i = 0; i < blocks; i++) await Block(i); acc.Synchronize(); double us = sw.Elapsed.TotalMicroseconds / blocks;
    if (marking) { double plan = 0; int per = small + 2; for (int i = 0; i < blocks; i++) plan += (list[i * per + 1] - list[i * per]).TotalMicroseconds; times[0] = plan / blocks; foreach (var m in list) m.Dispose(); }
    return us;
}
// What the process holds beside it: page-locked host memory and memory of the card, as a model whose experts are in both.
int Held(string name) => args.FirstOrDefault(a => a.StartsWith(name + "=")) is { } a ? int.Parse(a[(name.Length + 1)..]) : 0;
var held = new List<IDisposable>();
async Task Show(string what)
{
    foreach (int small in new[] { 8, 25 })
    {
        var ways = new (string Name, int Way)[] { ("nothing is read", 0), ("as now", 1), ("page-locked", 2) };
        var best = Enumerable.Repeat(1e9, ways.Length).ToArray(); for (int round = 0; round < 4; round++) for (int w = 0; w < ways.Length; w++) best[w] = Math.Min(best[w], await Model(small, ways[w].Way, []));
        Console.WriteLine($"{what,-44} a kernel and {small,2} short ones: {string.Join(" | ", ways.Select((w, n) => $"{w.Name} {best[n],6:F1} us{(n > 0 ? $" ({best[n] - best[0]:F1} more)" : "")}"))}");
    }
}
// the host needs its time for every launch: an operator of a graph takes 10 to 15 us
if (args.Contains("pace"))
{
    foreach (double us in new[] { 0.0, 5, 12 })
    {
        pace = us; var ways = new (string Name, int Way, int[] Flush)[] { ("as now", 1, []), ("a flush behind the first kernel", 1, [0]), ("behind the first and the 4th", 1, [0, 4]), ("behind the first and every 8th", 1, [0, 8, 16, 24]), ("page-locked, behind the first", 2, [0]) };
        var best = Enumerable.Repeat(1e9, ways.Length).ToArray(); for (int round = 0; round < 5; round++) for (int w = 0; w < ways.Length; w++) best[w] = Math.Min(best[w], await Model(25, ways[w].Way, ways[w].Flush));
        Console.WriteLine($"{us,4} us of the host before each of 25 short launches, the first kernel 1 << {firstKernel}: {string.Join(" | ", ways.Select((w, n) => $"{w.Name} {best[n]:F1}"))} us a block");
        if (marks) foreach (var flush in new int[][] { [], [0] }) { marking = true; double t = await Model(25, 1, flush); Console.WriteLine($"     with markers{(flush.Length > 0 ? " and the flush" : "")} {t:F1} us a block, {times[0]:F1} between the answer and the plan"); marking = false; }
    }
    return;
}
await Show("nothing held");
if (marks) { marking = true; foreach (int small in new[] { 8, 25 }) foreach (int way in new[] { 1, 2 }) { double us = 1e9, plan = 0; for (int r = 0; r < 4; r++) { double t = await Model(small, way, []); if (t < us) { us = t; plan = times[0]; } } Console.WriteLine($"with markers, a kernel and {small,2} short ones, {(way == 1 ? "as now" : "page-locked")}: {us:F1} us a block, and by the markers {plan:F1} us of it between the answer and the plan"); } marking = false; }
int device = Held("device"), locked = Held("locked");
// the same memory in many pieces, as a model's weights are
int pieces = Held("pieces"), mb = Held("mb"); for (int have = 0, next = Math.Max(1, pieces / 4); have < pieces; next *= 2) { for (; have < Math.Min(next, pieces); have++) { var b = acc.Allocate1D<byte>((long)Math.Max(1, mb) << 20); b.MemSetToZero(); held.Add(b); } acc.Synchronize(); await Show($"{have} pieces of {Math.Max(1, mb)} MB"); if (marks) { marking = true; double us = await Model(25, 1, []); Console.WriteLine($"   with markers {us:F1} us a block, {times[0]:F1} between the answer and the plan"); marking = false; } }
if (device > 0) { for (int gb = 0; gb < device; gb++) { var b = acc.Allocate1D<byte>(1L << 30); b.MemSetToZero(); held.Add(b); } acc.Synchronize(); await Show($"{device} GB of the card"); }
if (locked > 0) { for (int half = 0; half < 2 * locked; half++) { var b = acc.AllocatePageLocked1D<byte>(1L << 29, uninitialized: true); b.Span.Fill(1); held.Add(b); if (half + 1 == locked || half + 1 == 2 * locked) await Show($"{device} GB of the card, {(half + 1) / 2.0} GB page-locked"); } }
foreach (var h in held) h.Dispose();
using (acc.BindScoped()) CudaException.ThrowIfFailed(api.DestroyEvent(done));
static class Kernels
{
    public static void Work(Index1D i, ArrayView1D<float, Stride1D.Dense> d, ArrayView1D<int, Stride1D.Dense> p) { float v = d[i] + p[1]; for (int k = 0; k < p[0]; k++) v = v * 0.999f + 1f; d[i] = v; }
}
