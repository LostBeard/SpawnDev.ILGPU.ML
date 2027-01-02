#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AssemblyName=SpawnDev.ILGPU.ML.Demo.Shared
// Attention over a list of key blocks with Qwen4's shape (16 heads of 256, 2 K/V heads, 512 blocks of 4) over an fp16 store on CUDA, by turns: a query head a time in plain registers (what ran before), and the eight heads that share keys at once on the
// tensor cores (MmaListedHeads). "near": neighbours list nearly the same blocks, "far": every position lists others. (The assembly has the tests' name to see the library's internals.)
//
//   dotnet run tools/llm-bench/listed_cores_bench.cs -c Release [sm75]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.Kernels; using System.Diagnostics; using Half = ILGPU.Half;
FusedDequantMatMul.ForceSm75Mma = args.Contains("sm75"); const int H = 16, kvH = 2, D = 256, budget = 512, block = 4;
using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); using var fa = new FusedAttentionKernel(acc);
Console.WriteLine($"# {acc.Name}: ms an attention (median of 5), GB/s of keys and values if each position reads them once; before | tensor cores");
foreach (var (R, p, near) in new[] { (16, 4000, true), (64, 4000, true), (256, 8000, true), (1024, 0, true), (1024, 7168, true), (1024, 7168, false), (4096, 4096, true), (8192, 0, true), (8192, 0, false) })
{
    int keys = p + R; var rng = new Random(3); float N() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(6.283185307 * rng.NextDouble())); var some = Enumerable.Range(0, 1 << 16).Select(_ => N()).ToArray();
    Half[] Store() { var a = new Half[keys * kvH * D]; for (int i = 0; i < a.Length; i++) a[i] = (Half)some[(i * 7919L + i / 65536) & 65535]; return a; }
    var qh = new float[R * H * D]; for (int i = 0; i < qh.Length; i++) qh[i] = some[(i * 104729L + 11) & 65535];
    var list = new float[R * budget]; long read = 0; var chosen = new SortedSet<int>();
    for (int r = 0; r < R; r++)
    {
        int done = (p + r + 1) / block, n = Math.Min(budget, done); if (!near) chosen.Clear();
        for (int i = 0; near && i < 8 && chosen.Count == budget; i++) chosen.Remove(chosen.ElementAt(rng.Next(chosen.Count)));
        if (done <= budget) chosen.UnionWith(Enumerable.Range(0, done)); else while (chosen.Count < n) chosen.Add(rng.Next(done));
        int b = 0; foreach (int x in chosen) list[r * budget + b++] = x; read += n * block + (p + r + 1) % block;
    }
    using var q = acc.Allocate1D(qh); using var k = acc.Allocate1D(Store()); using var v = acc.Allocate1D(Store()); using var l = acc.Allocate1D(list); using var o = acc.Allocate1D<float>(qh.Length);
    var times = new[] { new List<double>(), new List<double>() };
    for (int round = -1; round < 5; round++) for (int way = 0; way < 2; way++)
    {
        FusedAttentionKernel.ListedCores = way == 1; int often = R < 1024 ? 10 : 1; long at = Stopwatch.GetTimestamp();
        for (int i = 0; i < often; i++) fa.ForwardStrided<Half>(q.View, k.View, v.View, o.View, H, kvH, R, keys, D, true, int.MaxValue, p, 1f / 16, keys * D, null, 0, true, true, true, l.View, budget, block);
        acc.Synchronize(); if (round >= 0) times[way].Add(Stopwatch.GetElapsedTime(at).TotalMilliseconds / often);
    }
    double gb = read * 2.0 * 2 * D * kvH / 1e9; var ms = times.Select(t => t.Order().ElementAt(2)).ToArray();
    Console.WriteLine($"{R,5} positions behind {p,5}, {(near ? "near" : "far "),4}: " + string.Join(" | ", ms.Select(x => $"{x,8:F2} ms {gb / x * 1000,6:F0} GB/s")) + $"   {ms[0] / ms[1]:F2} x");
}
