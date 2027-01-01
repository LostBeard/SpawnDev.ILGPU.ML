#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// The experts of one block of Qwen4-35B-A3B in a prompt of 256 tokens, one launch a matrix (FusedDequantMatMul.ForwardExpertRows): 145 experts of about 14 rows each, 2048 -> 512 (gate, up) and 512 -> 2048 (down), by weight type.
// Prints us a launch, and whether the outputs of the ways a type can be unpacked in are the same bits.
//
//   dotnet run tools/llm-bench/expert_parts_bench.cs -c Release [experts=145] [rows=14]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
int Arg(string name, int or) => args.FirstOrDefault(a => a.StartsWith(name + "=")) is { } a ? int.Parse(a[(name.Length + 1)..]) : or;
int experts = Arg("experts", 145), rows = Arg("rows", 14), M = experts * rows; using var context = MLContext.Create().ToContext();
using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); Console.WriteLine($"# {acc.Name}, {experts} experts of {rows} rows"); var rng = new Random(1);
using var mm = new FusedDequantMatMul(acc); using var x = acc.Allocate1D(Enumerable.Range(0, M * 2048).Select(_ => rng.NextSingle() - .5f).ToArray()); using var y = acc.Allocate1D<float>(M * 2048);
foreach (var (type, blockBytes, blockWeights, halfAt) in new[] { (GGMLType.IQ3_XXS, 98, 256, 0), (GGMLType.IQ3_S, 110, 256, 0), (GGMLType.IQ4_XS, 136, 256, 0), (GGMLType.Q2_K, 84, 256, 80), (GGMLType.Q8_0, 34, 32, 0), (GGMLType.Q4_K, 144, 256, 0), (GGMLType.Q6_K, 210, 256, 208) })
    foreach (var (K, N) in new[] { (2048, 512), (512, 2048) })
    {
        long matrix = (long)N * K / blockWeights * blockBytes, step = (matrix + 15) / 16 * 16; var raw = new byte[step * experts]; rng.NextBytes(raw);
        // scales between 2^-9 and 2^-8, plus and minus zero for the second scale of Q2_K and Q4_K
        for (int e = 0; e < experts; e++) for (long b = e * step; b + blockBytes <= e * step + matrix; b += blockBytes) { raw[b + halfAt + 1] = (byte)(0x18 | raw[b + halfAt + 1] & 3); if (type is GGMLType.Q2_K or GGMLType.Q4_K) { raw[b + halfAt + 2] = 0; raw[b + halfAt + 3] = 0; } }
        using var w = acc.Allocate1D(raw); int tile = mm.ExpertTileRows(type, K); var plan = new List<int>();
        for (int e = 0; e < experts; e++) for (int r = 0; r < rows; r += tile) { int at = (int)(e * step / 16); plan.AddRange(new[] { at, at, at, e * rows + r, Math.Min(tile, rows - r) }); }
        using var p = acc.Allocate1D(plan.ToArray()); int tiles = plan.Count / 5; float[]? first = null; string line = $"{type,-8} {K,4} -> {N,4}";
        foreach (bool halves in new[] { false, true })
        {
            FusedDequantMatMul.ExpertHalves = halves; double best = double.MaxValue; void Run() => mm.ForwardExpertRows(x.View.SubView(0, (long)M * K), w.View, y.View.SubView(0, (long)M * N), p.View, 0, tiles, K, N, type);
            for (int i = 0; i < 5; i++) Run(); acc.Synchronize();
            for (int round = 0; round < 8; round++) { var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 20; i++) Run(); acc.Synchronize(); best = Math.Min(best, t.Elapsed.TotalMilliseconds * 50); }
            var got = y.View.SubView(0, (long)M * N).GetAsArray1D(); long other = first == null ? 0 : got.Zip(first).LongCount(z => BitConverter.SingleToInt32Bits(z.First) != BitConverter.SingleToInt32Bits(z.Second)); first ??= got;
            line += halves ? $"   16 at once {best,7:F1} us, {other} of {got.Length} outputs differ" : $"   4 at once {best,7:F1} us";
        }
        Console.WriteLine(line + $"   ({(double)raw.Length / 1e6:F0} MB, sum {first!.Sum(v => Math.Abs((double)v)):G4})");
    }
