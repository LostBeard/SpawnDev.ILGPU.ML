#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// How far a single token's products are from the exact ones on CUDA, with the row as fp32 and as 16-bit integers (FusedDequantMatMul.Row16), for even and for very uneven rows. The exact weights are read back from the kernels themselves: the products
// with unit rows. An error is given as a part of the root of the sum of the squared terms, the size a sum of random terms has.
//   dotnet run tools/llm-bench/token_row_errors.cs -c Release [nocores]   (nocores: the tensor cores off, as the tests that pin the plain kernels do)
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.GGUF; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); using var acc = context.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(context); using var mm = new FusedDequantMatMul(acc); var rng = new Random(1);
double Normal() => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
var rows = new (string Name, Func<double> Next)[] { ("even", Normal), ("a product of three", () => Normal() * Normal() * Normal()), ("one value in 50 is 1,000 times larger", () => Normal() * (rng.Next(50) == 0 ? 1000 : 1)) };
foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q6_K, GGMLType.Q4_0 })
    foreach (var (K, N) in new[] { (256, 32), (256, 256), (256, 320), (256, 768), (2560, 2048) })
    {
        int block = type == GGMLType.Q4_0 ? 32 : 256, bb = (int)GGMLTypes.TypeSize(type, block); var raw = new byte[(long)N * K / block * bb]; rng.NextBytes(raw);
        for (int b = 0; b < raw.Length; b += bb) foreach (int at in type switch { GGMLType.Q6_K => new[] { 208 }, GGMLType.Q4_K => new[] { 0, 2 }, _ => new[] { 0 } }) raw[b + at + 1] = 0x10;
        using var w = acc.Allocate1D(raw); var exact = new float[N, K]; FusedDequantMatMul.Row16 = 0; FusedDequantMatMul.EnableMmaGemm = false;
        using (var unit = acc.Allocate1D<float>((long)K * K)) using (var o = acc.Allocate1D<float>((long)K * N))
        {
            var u = new float[(long)K * K]; for (int k = 0; k < K; k++) u[(long)k * K + k] = 1; unit.CopyFromCPU(u); mm.Forward(unit.View, w.View, o.View, K, K, N, type); var got = o.GetAsArray1D(); for (int k = 0; k < K; k++) for (int n = 0; n < N; n++) exact[n, k] = got[(long)k * N + n];
        }
        FusedDequantMatMul.EnableMmaGemm = !args.Contains("nocores");
        foreach (var (name, next) in rows)
        {
            string line = $"{type} {K} -> {N}, {name}:";
            foreach (int M in new[] { 1, 6 }) { line = $"{type} {M} x {K} -> {N}, {name}:";
            var x = Enumerable.Range(0, M * K).Select(_ => (float)next()).ToArray(); using var xb = acc.Allocate1D(x); using var yb = acc.Allocate1D<float>(M * N);
            foreach (int bits in new[] { 0, -1 })
            {
                FusedDequantMatMul.Row16 = bits; mm.Forward(xb.View, w.View, yb.View, M, K, N, type); var y = yb.GetAsArray1D(); double worst = 0, sum2 = 0;
                for (int i = 0; i < M * N; i++) { double want = 0, size = 0; for (int k = 0; k < K; k++) { double t = (double)exact[i % N, k] * x[i / N * K + k]; want += t; size += t * t; } double off = Math.Abs(y[i] - want) / Math.Sqrt(size); worst = Math.Max(worst, off); sum2 += off * off; }
                line += $"   {(bits == 0 ? "fp32" : "default")} worst {worst:E1}, usual {Math.Sqrt(sum2 / (M * N)):E1} ({mm.LastRowsKernel})";
            }
            Console.WriteLine(line); }
        }
    }
