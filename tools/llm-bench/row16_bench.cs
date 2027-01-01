#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// One row (a token) times a Q4_K matrix on CUDA: the fp32 kernel, the one with 16-bit inputs (FusedDequantMatMul.Row16, 8 outputs a warp), both also without idle lanes (EvenRows), and the one with 8-bit inputs (GGUF_INT8_ACT, its rounding launch included).
// The weights lie in many copies that together exceed the card's cache, as a model's do. "off": the largest difference to the fp32 kernel as a part of the largest output.
//
//   dotnet run tools/llm-bench/row16_bench.cs -c Release
using ILGPU; using ILGPU.Runtime; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); using var acc = context.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc); Console.WriteLine($"# {acc.Name}");
var rng = new Random(1); FusedDequantMatMul.ShapedRows = false; const int calls = 60;
foreach (var (K, N) in new[] { (1536, 2048), (1536, 6144), (6144, 1536), (3072, 9216), (2560, 2560), (2560, 10240), (10240, 2560), (4096, 4096), (4096, 14336), (14336, 4096) })
{
    var raw = new byte[(long)N * K / 256 * 144]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += 144) { raw[b + 1] = 0x10; raw[b + 3] = 0x10; }
    int copies = (int)Math.Clamp((160L << 20) / raw.Length, 1, 40); var ws = Enumerable.Range(0, copies).Select(_ => acc.Allocate1D(raw)).ToArray(); using var x = acc.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = acc.Allocate1D<float>(N);
    string line = $"{K,5} -> {N,5}:"; float[]? plain = null;
    foreach (var (name, outputs, int8, even) in new[] { ("fp32", 0, false, false), ("fp32 even", 0, false, true), ("16 bits", 8, false, false), ("16 bits even", 8, false, true), ("8 bits", 0, true, false) })
    {
        FusedDequantMatMul.Row16 = outputs; FusedDequantMatMul.Int8ActGemv = int8; FusedDequantMatMul.EvenRows = even; double best = double.MaxValue;
        for (int r = 0; r < 5; r++)
        {
            acc.Synchronize(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) mm.ForwardRows(x.View, ws[i % copies].View, o.View, 1, K, N, GGMLType.Q4_K);
            acc.Synchronize(); if (r > 0) best = Math.Min(best, t.Elapsed.TotalMilliseconds * 1000 / calls);
        }
        var got = o.GetAsArray1D(); plain ??= got; double most = plain.Max(v => Math.Abs((double)v)), off = plain.Zip(got, (a, b) => Math.Abs((double)a - b)).Max() / most;
        line += $"  {name} {best,6:F1} us {raw.Length / best / 1000,4:F0} GB/s{(outputs > 0 || int8 ? $" off {off:E0}" : "")} ({mm.LastRowsKernel})";
    }
    Console.WriteLine(line); foreach (var w in ws) w.Dispose();
}
