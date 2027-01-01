#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// The small kernels of one decode step by themselves, one row each: what a launch costs at least ("nothing": one group that writes one value), the RMS norms, a gated activation and a small product. Recorded as a chat's steps are, 400 behind one another, each waiting for the one before.
//
//   dotnet run tools/llm-bench/small_kernels_bench.cs -c Release [CUDA|OPENCL]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); string on = args.FirstOrDefault()?.ToUpperInvariant() ?? "CUDA";
using var acc = context.Devices.First(d => d.AcceleratorType.ToString().Equals(on, StringComparison.OrdinalIgnoreCase)).CreateAccelerator(context); Console.WriteLine($"# {acc.Name} ({acc.AcceleratorType})");
using var norm = new NormalizationKernels(acc); var elements = new ElementWiseKernels(acc); var act = new ActivationKernels(acc); using var mm = new FusedDequantMatMul(acc); var rng = new Random(1);
var nothing = acc.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>>(Kernels.Nothing);
var stream = (CudaStream)acc.CreateStream();
// 400 launches in a row, recorded as one graph and replayed five times a round: the card's time for each, with no host in between
void Time(string name, Action run)
{
    const int calls = 400; for (int i = 0; i < 20; i++) run(); acc.Synchronize(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) run(); acc.Synchronize(); double launched = t.Elapsed.TotalMilliseconds, best = 1e9;
    using (acc.WithDefaultStream(stream))
    {
        for (int i = 0; i < 20; i++) run(); stream.Synchronize(); stream.BeginCapture(CudaStreamCaptureMode.ThreadLocal); for (int i = 0; i < calls; i++) run(); using var graph = stream.EndCapture(); using var exec = graph.Instantiate(); exec.Upload(stream); exec.Launch(stream); stream.Synchronize();
        for (int r = 0; r < 6; r++) { t.Restart(); for (int i = 0; i < 5; i++) exec.Launch(stream); stream.Synchronize(); best = Math.Min(best, t.Elapsed.TotalMilliseconds / 5); }
    }
    Console.WriteLine($"{name,-34} recorded {best * 1000 / calls,6:F2} us, launched one by one {launched * 1000 / calls,6:F2}");
}
foreach (int C in new[] { 1536, 2560, 4096 })
{
    MemoryBuffer1D<float, Stride1D.Dense> B(int n) => acc.Allocate1D(Enumerable.Range(0, n).Select(_ => rng.NextSingle() - .5f).ToArray());
    using var x = B(C); using var w = B(C); using var r = B(C); using var sum = B(C); using var w2 = B(C); using var normed = B(C); using var g = B(4 * C); using var u = B(4 * C); using var o = B(4 * C);
    var raw = new byte[1024L * C / 256 * 144]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += 144) { raw[b + 1] = 0x10; raw[b + 3] = 0x10; } using var q = acc.Allocate1D(raw);
    if (C == 1536) Time("nothing", () => nothing(new KernelConfig(1, 32), o.View));
    Time($"norm {C}", () => norm.RMSNorm(x.View, normed.View, w.View, 1, C)); Time($"norm, add {C}", () => norm.NormAdd(x.View, w.View, r.View, sum.View, null, null, 1, C, 1e-6f, 1e-6f, 1f));
    Time($"norm, add, norm {C}", () => norm.NormAdd(x.View, w.View, r.View, sum.View, w2.View, normed.View, 1, C, 1e-6f, 1e-6f, 1f));
    Time($"SwiGLU {4 * C}", () => act.SwiGLU(g.View, u.View, o.View, 4 * C)); Time($"add {C}", () => elements.Add(x.View, r.View, sum.View, C));
    Time($"Q4_K {C} -> 1024", () => mm.ForwardRows(x.View, q.View, o.View, 1, C, 1024, GGMLType.Q4_K));
    foreach (int n in new[] { 256, 1024, 2048, 4096, 4 * C, 8 * C }) { var big = new byte[(long)n * C / 256 * 144]; rng.NextBytes(big); for (int b = 0; b < big.Length; b += 144) { big[b + 1] = 0x10; big[b + 3] = 0x10; } var many = Enumerable.Range(0, (int)Math.Clamp((160L << 20) / big.Length, 1, 40)).Select(_ => acc.Allocate1D(big)).ToArray(); int at = 0; if ((long)n * C > 1 << 28) continue;
        Time($"Q4_K {C} -> {n}, {many.Length} copies", () => mm.ForwardRows(x.View, many[at++ % many.Length].View, o.View, 1, C, n, GGMLType.Q4_K)); foreach (var m in many) m.Dispose(); }
}
static class Kernels { public static void Nothing(ArrayView1D<float, Stride1D.Dense> o) { if (Group.IdxX == 0) o[0] = 1f; } }
