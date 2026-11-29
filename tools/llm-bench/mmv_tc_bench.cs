#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// Few-row Q4_K GEMVs on qwen3:8b's shapes (CUDA): the one-row float kernel (M = 1) against the tensor-core few-row kernel (MmvKQuant, M = 2 / 4 / 8)
// and the float rows kernel (GGUF_MMV_TC off, M = 4), as time and effective weight bandwidth (weight bytes / time). Random blocks, valid fp16 scales.
//
//   dotnet run mmv_tc_bench.cs -c Release -- [reps=100] [only=<shape substring>]
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;

int reps = args.Length > 0 ? int.Parse(args[0]) : 100;
string? only = args.Length > 1 && args[1] != "-" ? args[1] : null;
var type = args.Length > 2 && args[2] == "q6k" ? GGMLType.Q6_K : GGMLType.Q4_K;
using var context = MLContext.Create().ToContext();
using var acc = context.GetCudaDevices()[0].CreateAccelerator(context);
using var mm = new FusedDequantMatMul(acc);
Console.WriteLine($"{acc.Name}, {reps} reps per point");
var rng = new Random(1);
var shapes = type == GGMLType.Q6_K
    ? new (string, int, int)[] { ("down 12288x4096", 12288, 4096), ("v 4096x1024", 4096, 1024), ("head 4096x151936", 4096, 151936) }
    : new (string, int, int)[] { ("gate+up 4096x24576", 4096, 24576), ("q 4096x4096", 4096, 4096), ("kv 4096x1024", 4096, 1024), ("down 12288x4096", 12288, 4096) };
Console.WriteLine($"--- {type}");
foreach (var (name, K, N) in shapes)
{
    if (only != null && !name.Contains(only)) continue;
    long bytes = GGMLTypes.TypeSize(type, (long)K * N);
    var raw = new byte[(bytes + 3) / 4 * 4];
    rng.NextBytes(raw);
    if (type == GGMLType.Q6_K) for (long b = 0; b + 210 <= bytes; b += 210) { raw[b + 208] = 0x00; raw[b + 209] = 0x20; }
    else for (long b = 0; b + 144 <= bytes; b += 144) { raw[b] = 0x00; raw[b + 1] = 0x20; raw[b + 2] = 0x00; raw[b + 3] = 0x20; }
    using var w = acc.Allocate1D(raw);
    using var x = acc.Allocate1D(Enumerable.Range(0, 8 * K).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray());
    using var o = acc.Allocate1D<float>(8L * N);
    double Time(Action run)
    {
        run(); acc.Synchronize();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int r = 0; r < reps; r++) run();
        acc.Synchronize();
        return sw.Elapsed.TotalMilliseconds * 1000 / reps;
    }
    string Pt(string label, double us) => $"  {label} {us,6:F0} us {bytes / (us * 1e3),4:F0} GB/s";
    var line = $"{name,-20} {bytes / 1048576.0,6:F1} MiB:";
    line += Pt("M=1 float", Time(() => mm.ForwardRows(x.View.SubView(0, K), w.View, o.View, 1, K, N, type)));
    FusedDequantMatMul.MmvTensorCores = true;
    foreach (int M in new[] { 2, 4, 8 })
        line += Pt($"| M={M} tc", Time(() => mm.ForwardRows(x.View.SubView(0, (long)M * K), w.View, o.View, M, K, N, type))) + $" ({mm.LastRowsKernel})";
    // the K split at M = 4: warps a group 1, 2, 4, 8
    var split = "  | M=4 by warps:";
    foreach (int nw in new[] { 1, 2, 4, 8 })
    {
        FusedDequantMatMul.MmvForceWarps = nw;
        double us = Time(() => mm.ForwardRows(x.View.SubView(0, 4L * K), w.View, o.View, 4, K, N, type));
        split += $" {nw}w {us:F0}";
    }
    FusedDequantMatMul.MmvForceWarps = 0;
    line += split;
    FusedDequantMatMul.MmvTensorCores = false;
    line += Pt("| M=4 float-rows", Time(() => mm.ForwardRows(x.View.SubView(0, 4L * K), w.View, o.View, 4, K, N, type))) + $" ({mm.LastRowsKernel})";
    FusedDequantMatMul.MmvTensorCores = true;
    Console.WriteLine(line);
}
