#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AssemblyName=SpawnDev.ILGPU.ML.DemoConsole
// One row (a token) times a matrix, on kernels that reserve the shared memory their group needs against the same kernels with the most any shape needs (FusedDequantMatMul.FittingCells), by turns, with the bits compared. Every launch takes
// another matrix, as a model does. CUDA.
//
//   dotnet run tools/llm-bench/shared_memory_bench.cs -c Release -- [Q4_K,Q5_K,...] [K:N,K:N,...]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels; using System.Diagnostics;
using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc); Console.WriteLine($"# {acc.Name}"); var rng = new Random(1);
var types = (args.ElementAtOrDefault(0) ?? "Q4_K,Q5_K,Q6_K,Q8_0,Q4_0").Split(',').Select(Enum.Parse<GGMLType>).ToArray();
var shapes = (args.ElementAtOrDefault(1) ?? "2048:12288,1024:6144,2048:2048,2560:10240,10240:2560,4096:14336,14336:4096,1536:8960,8960:1536,2560:2560,4096:4096").Split(',').Select(s => (K: int.Parse(s.Split(':')[0]), N: int.Parse(s.Split(':')[1]))).ToArray();
foreach (var type in types)
    foreach (var (K, N) in shapes)
    {
        int bv = type is GGMLType.Q8_0 or GGMLType.Q4_0 ? 32 : 256, bb = (int)GGMLTypes.TypeSize(type, bv); var raw = new byte[(long)N * K / bv * bb]; rng.NextBytes(raw); foreach (int at in type == GGMLType.Q6_K ? new[] { 208 } : bv == 32 ? [0] : [0, 2]) for (long b = at; b < raw.Length; b += bb) { raw[b] = 0; raw[b + 1] = 0x10; }
        int count = (int)Math.Clamp((100L << 20) / raw.Length, 4, 40); var w = Enumerable.Range(0, count).Select(_ => acc.Allocate1D(raw)).ToArray(); using var x = acc.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = acc.Allocate1D<float>(N);
        double[] best = [1e9, 1e9]; float[][] got = new float[2][]; int launches = Math.Max(count, 80); void All() { for (int i = 0; i < launches; i++) mm.ForwardRows(x.View, w[i % count].View, o.View, 1, K, N, type); }
        for (int round = 0; round < 6; round++) for (int f = 0; f < 2; f++) { FusedDequantMatMul.FittingCells = f == 1; if (round == 0) { All(); acc.Synchronize(); } var sw = Stopwatch.StartNew(); All(); acc.Synchronize(); best[f] = Math.Min(best[f], sw.Elapsed.TotalMicroseconds / launches); if (round == 0) got[f] = o.GetAsArray1D(); }
        Console.WriteLine($"{type,-5} {K,5} -> {N,5} {raw.Length / 1e6,6:F2} MB  {best[0],6:F1} -> {best[1],6:F1} us  {100 * (best[1] / best[0] - 1),5:F1} %  {raw.Length / best[1] / 1000,4:F0} GB/s  {(got[0].AsSpan().SequenceEqual(got[1]) ? "the same bits" : "OTHER BITS")}   {mm.LastRowsKernel}"); foreach (var b in w) b.Dispose();
    }
