#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// What a step of several tokens costs in Q8_0 products: the shapes of Qwen4-35B-A3B's 40 blocks with 1 to 8 rows of input, three ways: the word-wise rows kernel (GGUF_SHAPED_ROWS=0), the shaped one-row kernel
// once a row, and the shaped rows kernel (GGUF_SHAPED_ROWS=1); and whether the last two agree bit for bit. CUDA. At one row the first column is the vector kernel.
//
//   dotnet run tools/llm-bench/q8_rows_bench.cs -c Release
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc);
var rng = new Random(1); int reps = 200; double[] total = new double[3 * 9];
double Time(Action run) { for (int i = 0; i < 10; i++) run(); acc.Synchronize(); double best = 1e9; for (int r = 0; r < 3; r++) { var sw = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < reps; i++) run(); acc.Synchronize(); best = Math.Min(best, sw.Elapsed.TotalMicroseconds / reps); } return best; }
foreach (var (K, N, count) in new[] { (2048, 12288, 30), (4096, 2048, 40), (2048, 8192, 10), (2048, 512, 100), (512, 2048, 40), (8192, 260, 80), (256, 8192, 80), (2048, 64, 30) })
{
    var raw = new byte[(long)N * K / 32 * 34]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += 34) { raw[b] = (byte)rng.Next(256); raw[b + 1] = 0x10; }
    using var w = acc.Allocate1D(raw); using var x = acc.Allocate1D(Enumerable.Range(0, 8 * K).Select(_ => (float)(rng.NextDouble() - .5)).ToArray()); using var o = acc.Allocate1D<float>(8 * N); using var o1 = acc.Allocate1D<float>(8 * N);
    string line = $"{K,5} -> {N,5} x{count,3}:";
    foreach (int M in new[] { 1, 2, 4, 5, 8 })
    {
        FusedDequantMatMul.ShapedRows = false; double a = Time(() => mm.ForwardRows(x.View, w.View, o.View, M, K, N, GGMLType.Q8_0));
        FusedDequantMatMul.ShapedRows = true; double c = Time(() => mm.ForwardRows(x.View, w.View, o.View, M, K, N, GGMLType.Q8_0)); string name = mm.LastRowsKernel;
        double b = Time(() => { for (int m = 0; m < M; m++) mm.ForwardRows(x.View.SubView(m * K, K), w.View, o1.View.SubView(m * N, N), 1, K, N, GGMLType.Q8_0); });
        var p = o.GetAsArray1D(); var q = o1.GetAsArray1D(); int bad = 0; for (int i = 0; i < M * N; i++) if (BitConverter.SingleToInt32Bits(p[i]) != BitConverter.SingleToInt32Bits(q[i])) bad++;
        line += $"  M{M} {a,5:F0}/{b,5:F0}/{c,5:F0}{(bad > 0 ? $" ({bad} BITS DIFFER)" : "")}"; total[M] += a * count; total[9 + M] += b * count; total[18 + M] += c * count;
    }
    Console.WriteLine(line + " us");
}
foreach (int M in new[] { 1, 2, 4, 5, 8 }) Console.WriteLine($"all Q8_0 products of the 40 blocks, {M} rows: word-wise {total[M] / 1000,5:F1} ms, one row {M} times {total[9 + M] / 1000,5:F1}, shaped rows {total[18 + M] / 1000,5:F1}");
