#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// One row (a token) times a matrix, by type and shape, recorded as a chat's steps are, on weights that lie in copies exceeding the card's cache: us and GB/s of weights read, beside what a launch that only reads takes on an RTX 2060 (1.9 us + 295 GB/s).
//
//   dotnet run tools/llm-bench/one_row_types_bench.cs -c Release [Q4_K,Q5_K,...] [K:N,K:N,...]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); using var acc = context.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc);
Console.WriteLine($"# {acc.Name}"); var rng = new Random(1); var main = (CudaStream)acc.CreateStream(); var types = (args.ElementAtOrDefault(0) ?? "Q4_K,Q5_K,Q6_K,Q8_0").Split(',').Select(Enum.Parse<GGMLType>).ToArray();
var shapes = (args.ElementAtOrDefault(1) ?? "1024:2048,1024:6144,2048:1024,3584:1024,2560:6144,4096:2560,2560:2560,4096:4096").Split(',').Select(s => (K: int.Parse(s.Split(':')[0]), N: int.Parse(s.Split(':')[1]))).ToArray();
foreach (var type in types)
    foreach (var (K, N) in shapes)
    {
        int bv = type is GGMLType.Q8_0 or GGMLType.Q4_0 ? 32 : 256, bb = (int)GGMLTypes.TypeSize(type, bv); var raw = new byte[(long)N * K / bv * bb]; rng.NextBytes(raw); foreach (int at in type == GGMLType.Q6_K ? new[] { 208 } : bv == 32 ? [0] : [0, 2]) for (int b = 0; b < raw.Length; b += bb) raw[b + at + 1] = 0x10;
        int copies = (int)Math.Clamp((100L << 20) / raw.Length, 4, 40), calls = 80; var ws = Enumerable.Range(0, copies).Select(_ => acc.Allocate1D(raw)).ToArray(); using var x = acc.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = acc.Allocate1D<float>(N);
        using (acc.WithDefaultStream(main))
        {
            void All() { for (int i = 0; i < calls; i++) mm.ForwardRows(x.View, ws[i % copies].View, o.View, 1, K, N, type); }
            All(); main.Synchronize(); main.BeginCapture(CudaStreamCaptureMode.ThreadLocal); All(); using var graph = main.EndCapture(); using var exec = graph.Instantiate(); exec.Upload(main); exec.Launch(main); main.Synchronize();
            double best = 1e9; for (int r = 0; r < 10; r++) { var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 6; i++) exec.Launch(main); main.Synchronize(); best = Math.Min(best, t.Elapsed.TotalMilliseconds * 1000 / 6 / calls); }
            Console.WriteLine($"{type,-5} {K,5} -> {N,5} {raw.Length / 1e6,6:F2} MB  {best,6:F1} us  {raw.Length / best / 1000,4:F0} GB/s   reading alone {1.9 + raw.Length / 295e3,6:F1}   {mm.LastRowsKernel}");
        }
        foreach (var w in ws) w.Dispose();
    }
