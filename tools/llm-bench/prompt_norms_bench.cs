#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// The norms of a prompt: us a launch by rows, the kernel for a few rows (NormalizationKernels.Wide.cs) against the others, and how far apart their outputs are.
//
//   dotnet run tools/llm-bench/prompt_norms_bench.cs -c Release
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); Console.WriteLine($"# {acc.Name}"); using var norm = new NormalizationKernels(acc); var rng = new Random(1);
double Time(Action run) { for (int i = 0; i < 10; i++) run(); acc.Synchronize(); double best = double.MaxValue; for (int r = 0; r < 6; r++) { var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 100; i++) run(); acc.Synchronize(); best = Math.Min(best, t.Elapsed.TotalMilliseconds * 10); } return best; }
foreach (int C in new[] { 256, 512, 1536, 2560, 4096 })
    foreach (int rows in new[] { 8, 16, 64, 256, 1024 })
    {
        MemoryBuffer1D<float, Stride1D.Dense> B(int n) => acc.Allocate1D(Enumerable.Range(0, n).Select(_ => rng.NextSingle() - .5f).ToArray());
        using var x = B(rows * C); using var w = B(C); using var r = B(rows * C); using var sum = B(rows * C); using var w2 = B(C); using var normed = B(rows * C); string line = $"{rows,5} x {C,4}"; float[]? first = null;
        foreach (int most in new[] { 0, int.MaxValue })
        {
            NormalizationKernels.WideNormMostRows = most;
            line += $"  | {(most == 0 ? "before" : "wide  ")} norm {Time(() => norm.RMSNorm(x.View, normed.View, w.View, rows, C)),6:F1}, add then norm {Time(() => norm.AddRMSNormFused(x.View, r.View, sum.View, normed.View, w.View, rows, C, 1e-6f, 1)),6:F1}"
                + $", norm then add {Time(() => norm.NormAdd(x.View, w.View, r.View, sum.View, null, null, rows, C, 1e-6f, 1e-6f, 1f)),6:F1}, with a second norm {Time(() => norm.NormAdd(x.View, w.View, r.View, sum.View, w2.View, normed.View, rows, C, 1e-6f, 1e-6f, 1f)),6:F1} ({norm.LastNormAddKernel})";
            var got = normed.GetAsArray1D(); if (first == null) first = got; else line += $"  | furthest apart {got.Zip(first).Max(z => Math.Abs(z.First - z.Second) / Math.Max(1e-3f, Math.Abs(z.Second))):E1}";
        }
        Console.WriteLine(line);
    }
