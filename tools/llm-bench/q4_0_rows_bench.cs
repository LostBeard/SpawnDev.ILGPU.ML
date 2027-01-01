#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// The Q4_0 products of a token of Gemma 4 E2B (35 blocks), one row: the kernel before (a group of 64 threads an output, GGUF_SHAPED_ROWS=0) beside the one laid out by the matrix's shape; and 2 to 8 rows (a prompt's end, drafts):
// what they run on by default beside the shaped kernel once a row. The largest difference of the two results is printed as a part of the largest output.
//
//   dotnet run tools/llm-bench/q4_0_rows_bench.cs -c Release [CUDA|OPENCL]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext();
string on = args.FirstOrDefault()?.ToUpperInvariant() ?? "CUDA";
using var acc = context.Devices.First(d => d.AcceleratorType.ToString().Equals(on, StringComparison.OrdinalIgnoreCase)).CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc); Console.WriteLine($"# {acc.Name} ({acc.AcceleratorType})");
var rng = new Random(1); double[] total = new double[2 * 9]; double bytes = 0; int[] counts = [1, 2, 4, 8];
double Time(Action run) { for (int i = 0; i < 10; i++) run(); acc.Synchronize(); double best = 1e9; for (int r = 0; r < 3; r++) { var sw = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 100; i++) run(); acc.Synchronize(); best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 10); } return best; }
foreach (var (K, N, count) in new[] { (1536, 12288, 40), (12288, 1536, 20), (1536, 6144, 30), (6144, 1536, 15), (2048, 1536, 28), (1536, 2048, 28), (1536, 256, 59), (4096, 1536, 7), (1536, 4096, 7), (256, 1536, 35), (1536, 512, 6) })
{
    var raw = new byte[(long)N * K / 32 * 18]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += 18) { raw[b] = (byte)rng.Next(256); raw[b + 1] = 0x10; }
    using var w = acc.Allocate1D(raw); using var x = acc.Allocate1D(Enumerable.Range(0, 8 * K).Select(_ => (float)(rng.NextDouble() - .5)).ToArray()); using var o = acc.Allocate1D<float>(8 * N); using var o1 = acc.Allocate1D<float>(8 * N);
    string line = $"{K,5} -> {N,5} x{count,3}:"; bytes += (double)raw.Length * count;
    foreach (int M in counts)
    {
        FusedDequantMatMul.ShapedRows = false; double a = Time(() => mm.Forward(x.View, w.View, o.View, M, K, N, GGMLType.Q4_0));
        FusedDequantMatMul.ShapedRows = true; double c = Time(() => mm.Forward(x.View, w.View, o1.View, M, K, N, GGMLType.Q4_0));
        var p = o.GetAsArray1D(); var q = o1.GetAsArray1D(); double most = 0, off = 0; for (int i = 0; i < M * N; i++) { most = Math.Max(most, Math.Abs(p[i])); off = Math.Max(off, Math.Abs(p[i] - q[i])); }
        line += $"  M{M} {a,6:F1} -> {c,6:F1}{(M == 1 ? $" ({raw.Length / c / 1000,4:F0} GB/s, {mm.LastRowsKernel}, off by {off / most:E1})" : off / most > 1e-5 ? $" (OFF BY {off / most:E1})" : "")}"; total[M] += a * count; total[9 + M] += c * count;
    }
    Console.WriteLine(line + " us");
}
foreach (int M in counts) Console.WriteLine($"all Q4_0 products of a step with {M} rows ({bytes / 1e6:F0} MB of weights): before {total[M] / 1000,5:F2} ms, shaped {total[9 + M] / 1000,5:F2}");
