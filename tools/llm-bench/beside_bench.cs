#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// The matrices of a block that read the same row, one behind another and side by side on a second stream (the step's graph then has a fork and a join there), recorded as a chat's steps are. The weights lie in copies that exceed the card's cache.
//
//   dotnet run tools/llm-bench/beside_bench.cs -c Release
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); using var acc = context.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc); using var mm2 = new FusedDequantMatMul(acc);
using var norm = new NormalizationKernels(acc); Console.WriteLine($"# {acc.Name}"); var rng = new Random(1); var main = (CudaStream)acc.CreateStream(); var side = (CudaStream)acc.CreateStream(); const int layers = 24;
foreach (var (name, K, set) in new (string, int, (GGMLType T, int N)[])[]
{
    ("Qwen3.5 0.8B, Gated DeltaNet", 1024, [(GGMLType.Q5_K, 6144), (GGMLType.Q4_K, 2048), (GGMLType.Q8_0, 16), (GGMLType.Q8_0, 16)]),
    ("Qwen3.5 4B, Gated DeltaNet", 2560, [(GGMLType.Q5_K, 6144), (GGMLType.Q4_K, 2048), (GGMLType.Q8_0, 16), (GGMLType.Q8_0, 16)]),
    ("q | k of Q4_K, v of Q6_K, 2560", 2560, [(GGMLType.Q4_K, 5120), (GGMLType.Q6_K, 1024)]),
})
{
    var w = Enumerable.Range(0, layers).Select(_ => set.Select(m => { int bv = m.T == GGMLType.Q8_0 ? 32 : 256, bb = (int)GGMLTypes.TypeSize(m.T, bv); var raw = new byte[(long)m.N * K / bv * bb]; rng.NextBytes(raw); foreach (int at in m.T == GGMLType.Q6_K ? new[] { 208 } : m.T == GGMLType.Q8_0 ? [0] : [0, 2]) for (int b = 0; b < raw.Length; b += bb) raw[b + at + 1] = 0x10; return acc.Allocate1D(raw); }).ToArray()).ToArray();
    using var x = acc.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var gain = acc.Allocate1D(Enumerable.Repeat(1f, K).ToArray()); using var row = acc.Allocate1D<float>(K); var o = set.Select(m => acc.Allocate1D<float>(m.N)).ToArray(); double floor = set.Sum(m => GGMLTypes.TypeSize(m.T, (long)m.N * K)) / 1e6;
    Console.WriteLine($"{name}: {floor:F2} MB a block"); float[][]? first = null;
    void Run(FusedDequantMatMul by, int l, int i) => by.ForwardRows(row.View, w[l][i].View, o[i].View, 1, K, set[i].N, set[i].T);
    foreach (var (way, beside) in new (string, int[])[] { ("norm alone", null!), ("one behind another", []), ("the second beside", [1]), ("all but the first beside", Enumerable.Range(1, set.Length - 1).ToArray()) })
    {
        void Block(int l)
        {
            norm.RMSNorm(x.View, row.View, gain.View, 1, K); if (beside == null) return;
            if (beside.Length > 0) { side.WaitFor(main); using (acc.WithDefaultStream(side)) foreach (int i in beside) Run(mm2, l, i); }
            for (int i = 0; i < set.Length; i++) if (!beside.Contains(i)) Run(mm, l, i);
            if (beside.Length > 0) main.WaitFor(side);
        }
        using (acc.WithDefaultStream(main))
        {
            for (int l = 0; l < layers; l++) Block(l); main.Synchronize(); side.Synchronize(); main.BeginCapture(CudaStreamCaptureMode.ThreadLocal); for (int l = 0; l < layers; l++) Block(l); using var graph = main.EndCapture(); using var exec = graph.Instantiate(); exec.Upload(main); exec.Launch(main); main.Synchronize();
            double best = 1e9; for (int r = 0; r < 12; r++) { var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 20; i++) exec.Launch(main); main.Synchronize(); best = Math.Min(best, t.Elapsed.TotalMilliseconds / 20); }
            var got = o.Select(b => b.GetAsArray1D()).ToArray(); if (beside != null) first ??= got; bool same = beside == null || first!.Zip(got).All(p => p.First.AsSpan().SequenceEqual(p.Second));
            Console.WriteLine($"  {way,-26} {best * 1000 / layers,6:F2} us a block{(same ? "" : "   OTHER BITS")}");
        }
    }
    foreach (var b in w.SelectMany(b => b).Concat<IDisposable>(o)) b.Dispose();
}
