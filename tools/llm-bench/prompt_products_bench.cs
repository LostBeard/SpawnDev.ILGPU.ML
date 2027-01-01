#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// A prompt's products (M rows of tokens) by type and shape on CUDA: the plain kernels, the tensor cores reading the packed weights (Q4_K, Q6_K, Q4_0), and the tensor cores after all weights were written out
// as 16-bit numbers. Tells from how many rows on each is the fastest (FusedDequantMatMul.MmaScratchMinRows). The largest difference from the plain kernels is printed as a part of the largest output.
//
//   dotnet run tools/llm-bench/prompt_products_bench.cs -c Release [Q4_0,Q8_0,Q4_K,Q5_K,Q5_0,Q4_1] [rows,rows,...] [K:N,K:N,...]     (SmolLM2 360M: Q8_0 32,128,512 960:2560,2560:960,960:960)
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext();
using var acc = context.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc); Console.WriteLine(acc.Name);
var types = (args.ElementAtOrDefault(0) ?? "Q4_0,Q8_0").Split(',').Select(Enum.Parse<GGMLType>).ToArray(); var rows = (args.ElementAtOrDefault(1) ?? "16,32,64,128,256,512").Split(',').Select(int.Parse).ToArray();
var rng = new Random(1); 
double Time(Action run)
{
    run(); acc.Synchronize(); var once = System.Diagnostics.Stopwatch.StartNew(); run(); acc.Synchronize(); int calls = Math.Clamp((int)(20 / Math.Max(once.Elapsed.TotalMilliseconds, .05)), 2, 60); double best = 1e9;
    for (int r = 0; r < 3; r++) { var sw = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) run(); acc.Synchronize(); best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / calls); }
    return best;
}
foreach (var type in types)
    foreach (var (K, N) in args.ElementAtOrDefault(2)?.Split(',').Select(s => (int.Parse(s.Split(':')[0]), int.Parse(s.Split(':')[1]))).ToArray() ?? new[] { (1536, 256), (1536, 2048), (2048, 1536), (1536, 6144), (6144, 1536), (2560, 10240), (10240, 2560) })
    {
        bool small = type is GGMLType.Q4_0 or GGMLType.Q8_0 or GGMLType.Q5_0 or GGMLType.Q4_1; int bv = small ? 32 : 256, bb = (int)GGMLTypes.TypeSize(type, bv); int[] scales = small && type != GGMLType.Q4_1 ? [0] : type == GGMLType.Q6_K ? [208] : [0, 2];
        var raw = new byte[(long)N * K / bv * bb]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += bb) foreach (int at in scales) raw[b + at + 1] = 0x10;
        int most = rows.Max(); using var w = acc.Allocate1D(raw); using var x = acc.Allocate1D(Enumerable.Range(0, most * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = acc.Allocate1D<float>((long)most * N);
        Console.WriteLine($"{type} {K} -> {N}");
        foreach (int M in rows)
        {
            string line = $"  {M,4} rows:"; float[]? plain = null;
            foreach (var (name, mma, min) in new[] { ("plain", false, (int?)null), ("packed", true, int.MaxValue), ("written out", true, 1), ("half", true, 1), ("half2", true, 1), ("inside", true, null), ("inside m32", true, null), ("inside half", true, null), ("default", true, null), ("act16", true, null), ("act8", true, null) })
            {
                if (name.StartsWith("act") && type != GGMLType.Q4_K || name.StartsWith("inside") && type is not (GGMLType.Q4_K or GGMLType.Q6_K or GGMLType.Q5_K or GGMLType.Q8_0 or GGMLType.Q4_0)) continue; FusedDequantMatMul.Packed16SmallTiles = name == "inside m32" ? int.MaxValue : name == "default" ? null : 0; FusedDequantMatMul.Packed16 = name is "inside" or "inside m32" ? 1 : name == "inside half" ? 2 : name == "default" ? null : 0; FusedDequantMatMul.HalfSums = name == "half" ? 1 : name == "half2" ? 2 : 0; FusedDequantMatMul.Act16 = name == "act16" ? true : name == "default" ? null : false; FusedDequantMatMul.Int8ActGemv = name == "act8"; FusedDequantMatMul.EnableMmaGemm = mma; FusedDequantMatMul.MmaScratchMinRows = min;
                double us = Time(() => mm.Forward(x.View, w.View, o.View, M, K, N, type)); var got = o.View.SubView(0, (long)M * N).GetAsArray1D(); plain ??= got;
                double top = 0, off = 0; for (int i = 0; i < got.Length; i++) { top = Math.Max(top, Math.Abs(plain[i])); off = Math.Max(off, Math.Abs(got[i] - plain[i])); }
                line += $"   {name} {us,7:F0} us ({mm.LastGemmKernel}{(off > 0 ? $", off {off / top:E0}" : "")})";
            }
            Console.WriteLine(line);
        }
    }
