#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// What the last, half-empty round of tiles costs a prompt's product on CUDA: a core works on two tiles at a time, so a grid of 96 tiles on 46 cores (92 at a time) runs as long as one of 184. Times one matrix with more and more
// columns, whole and cut over K as the library cuts it, and a gate and an up matrix with their activation as three launches and as one (FusedDequantMatMul.ForwardGated).
//
//   dotnet run tools/llm-bench/prompt_tiles_bench.cs -c Release [columns|gated] [Q4_0,Q4_K,...] [rows,...] [K:N,...]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels; using System.Reflection;
using var context = MLContext.Create().ToContext(); using var acc = context.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc); int cores = acc.NumMultiprocessors;
Console.WriteLine($"{acc.Name}, {cores} cores"); string what = args.ElementAtOrDefault(0) ?? "columns"; var rng = new Random(1);
var types = (args.ElementAtOrDefault(1) ?? "Q4_0,Q4_K").Split(',').Select(Enum.Parse<GGMLType>).ToArray(); var rows = (args.ElementAtOrDefault(2) ?? "256").Split(',').Select(int.Parse).ToArray();
double Time(Action run)
{
    run(); acc.Synchronize(); var once = System.Diagnostics.Stopwatch.StartNew(); run(); acc.Synchronize(); int calls = Math.Clamp((int)(20 / Math.Max(once.Elapsed.TotalMilliseconds, .05)), 2, 100); double best = 1e9;
    for (int r = 0; r < 5; r++) { var sw = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) run(); acc.Synchronize(); best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / calls); }
    return best;
}
MemoryBuffer1D<byte, Stride1D.Dense> Matrix(GGMLType type, int K, int N)
{
    bool small = type is GGMLType.Q4_0 or GGMLType.Q8_0; int bv = small ? 32 : 256, bb = (int)GGMLTypes.TypeSize(type, bv); int[] scales = small ? [0] : type == GGMLType.Q6_K ? [208] : [0, 2];
    var raw = new byte[(long)N * K / bv * bb]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += bb) foreach (int at in scales) raw[b + at + 1] = 0x10; return acc.Allocate1D(raw);
}
foreach (var type in types)
    foreach (int M in rows)
        if (what == "columns")
            foreach (int K in new[] { 1536, 2560, 10240 })
            {
                int across = (M + 127) / 128; using var w = Matrix(type, K, 128 * 4 * cores / across + 1024); using var x = acc.Allocate1D(Enumerable.Range(0, M * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = acc.Allocate1D<float>((long)M * (128 * 4 * cores / across + 1024));
                foreach (int tiles in new[] { cores / 2, cores - 2, cores + 2, cores * 3 / 2, 2 * cores - 2, 2 * cores, 2 * cores + across, 2 * cores + 8, 3 * cores, 4 * cores, 4 * cores + across })
                {
                    int N = tiles / across * 128; string line = $"{type} {M} x {K} -> {N,5}, {tiles / across * across,3} tiles:";
                    foreach (bool cut in new[] { false, true }) { FusedDequantMatMul.KqSplitK = FusedDequantMatMul.EvenTiles = FusedDequantMatMul.S8SplitK = cut; double us = Time(() => mm.Forward(x.View, w.View, o.View, M, K, N, type)); line += $"   {us,6:F0} us {(double)M * K * N / us / 1e6,5:F1} T/s {mm.LastGemmKernel}"; }
                    Console.WriteLine(line);
                }
            }
        else
        {
            var joined = typeof(FusedDequantMatMul).GetMethod("ForwardGated", BindingFlags.Instance | BindingFlags.NonPublic)!; var kind = typeof(FusedDequantMatMul).Assembly.GetType("SpawnDev.ILGPU.ML.Kernels.GateKind")!; var act = new ActivationKernels(acc);
            foreach (var (K, N) in args.ElementAtOrDefault(3)?.Split(',').Select(s => (int.Parse(s.Split(':')[0]), int.Parse(s.Split(':')[1]))).ToArray() ?? new[] { (1536, 6144), (1536, 12288), (2560, 9728), (2560, 10240), (4096, 14336) })
            {
                using var g = Matrix(type, K, N); using var u = Matrix(type, K, N); using var x = acc.Allocate1D(Enumerable.Range(0, M * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var og = acc.Allocate1D<float>((long)M * N); using var ou = acc.Allocate1D<float>((long)M * N); using var o = acc.Allocate1D<float>((long)M * N);
                double three = Time(() => { mm.Forward(x.View, g.View, og.View, M, K, N, type); mm.Forward(x.View, u.View, ou.View, M, K, N, type); act.SwiGLU(og.View, ou.View, o.View, M * N); }), two = Time(() => { mm.Forward(x.View, g.View, og.View, M, K, N, type); mm.Forward(x.View, u.View, ou.View, M, K, N, type); }); string by = mm.LastGemmKernel;
                string line = $"{type} {M} x {K} -> {N}: products {two,6:F0} us, with the activation {three,6:F0} ({by})"; bool took = false;
                double Of(string name) => Time(() => took = (bool)joined.Invoke(mm, new object[] { x.View, g.View, u.View, type, o.View, M, K, N, Enum.Parse(kind, name) })!);
                foreach (string name in new[] { "Silu", "GeluTanh" }) { double one = Of(name); line += took ? $", in one {name} {one,6:F0}" : ", not taken"; }
                Console.WriteLine(line + $" ({mm.LastGemmKernel})");
            }
        }
