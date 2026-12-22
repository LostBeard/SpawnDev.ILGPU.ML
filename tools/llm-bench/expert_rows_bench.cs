#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// A prompt through one mixture-of-experts block at qwen4exp's sizes (2048 -> 512 -> 2048, 256 experts, top 8). A 1,000-token prompt gives every expert ~31
// rows, so what counts is a product of FEW rows, not the GEMM at 512 rows that the prefill kernels were built for.
//   1. one expert matrix times M rows: time, the kernel it takes, time a row, and the share of the best rate a row reaches at any M
//   2. the whole block (MoEOperator, resident, router readback included) for T tokens with random routing: a launch an expert and matrix (next to the sum of its
//      products from part 1) against the grouped launches (FusedDequantMatMul.ForwardExpertRows), alternating, and how far their outputs are apart
//
//   dotnet run expert_rows_bench.cs -c Release -- [cuda|opencl] [tokens=1000] [reps=300]
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;

string which = args.Length > 0 ? args[0] : "cuda";
int tokens = args.Length > 1 ? int.Parse(args[1]) : 1000, reps = args.Length > 2 ? int.Parse(args[2]) : 300;
const int nEmbd = 2048, nFf = 512, topK = 8, nExpert = 256;
using var context = MLContext.Create().ToContext();
using var acc = which == "opencl" ? context.GetCLDevices()[0].CreateAccelerator(context) : context.GetCudaDevices()[0].CreateAccelerator(context);
Console.WriteLine($"{acc.Name} ({acc.AcceleratorType}), {nExpert} experts, top {topK}, {tokens} tokens");
var rng = new Random(1);

MemoryBuffer1D<byte, Stride1D.Dense> Blocks(GGMLType type, int experts)
{
    long bytes = GGMLTypes.TypeSize(type, (long)experts * nEmbd * nFf);
    var raw = new byte[bytes];
    rng.NextBytes(raw);
    // small valid fp16 scales (Q4_K / Q5_K: d, dmin at 0-3 of 144 / 176 bytes; Q6_K: d at 208-209 of 210)
    int blk = type == GGMLType.Q4_K ? 144 : type == GGMLType.Q5_K ? 176 : 210;
    for (long b = 0; b + blk <= bytes; b += blk)
        if (type == GGMLType.Q6_K) { raw[b + 208] = 0; raw[b + 209] = 0x10; }
        else { raw[b] = 0; raw[b + 1] = 0x10; raw[b + 2] = 0; raw[b + 3] = 0x10; }
    return acc.Allocate1D(raw);
}
float[] Values(int n) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() - 0.5); return v; }
static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
{
    var va = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(a);
    var vb = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(b);
    var sum = System.Numerics.Vector<float>.Zero;
    for (int i = 0; i < va.Length; i++) sum += va[i] * vb[i];
    return System.Numerics.Vector.Sum(sum);
}
double Time(Action run, int n, int warm = 10)
{
    for (int i = 0; i < warm; i++) run();
    acc.Synchronize();
    var sw = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < n; i++) run();
    acc.Synchronize();
    return sw.Elapsed.TotalMilliseconds * 1000 / n;
}

int[] rowCounts = { 1, 2, 4, 8, 9, 16, 24, 32, 48, 64, 128, 256, 512 };
var cost = new Dictionary<(GGMLType, bool Down), double[]>();
using (var mm = new FusedDequantMatMul(acc))
{
    using var a = acc.Allocate1D(Values(512 * nEmbd)); using var y = acc.Allocate1D<float>(512 * nEmbd);
    foreach (var (type, isDown) in new[] { (GGMLType.Q4_K, false), (GGMLType.Q5_K, false), (GGMLType.Q6_K, true), (GGMLType.Q5_K, true) })
    {
        int K = isDown ? nFf : nEmbd, N = isDown ? nEmbd : nFf;
        using var w = Blocks(type, 1);
        var us = new double[rowCounts.Length]; var names = new string[rowCounts.Length];
        for (int i = 0; i < rowCounts.Length; i++)
        {
            int M = rowCounts[i];
            us[i] = Math.Min(Time(() => mm.Forward(a.View, w.View, y.View, M, K, N, type), reps), Time(() => mm.Forward(a.View, w.View, y.View, M, K, N, type), reps));
            names[i] = M <= FusedDequantMatMul.RowsMax ? mm.LastRowsKernel : mm.LastGemmKernel;
        }
        cost[(type, isDown)] = us;
        double best = Enumerable.Range(0, us.Length).Min(i => us[i] / rowCounts[i]);
        Console.WriteLine($"--- {type} {K} -> {N}");
        for (int i = 0; i < us.Length; i++)
            Console.WriteLine($"{rowCounts[i],4} rows {us[i],7:F1} us, {us[i] / rowCounts[i],6:F2} us a row ({100 * best * rowCounts[i] / us[i],3:F0} % of the best rate), {2.0 * rowCounts[i] * K * N / us[i] / 1e6,6:F2} TFLOPS   {names[i]}");
    }
}

double Cost(GGMLType type, bool isDown, int rows)
{
    var us = cost[(type, isDown)];
    int i = Array.FindIndex(rowCounts, r => r >= rows);
    if (i < 0) return us[^1] * rows / rowCounts[^1];
    if (i == 0 || rowCounts[i] == rows) return us[i];
    double f = (rows - rowCounts[i - 1]) / (double)(rowCounts[i] - rowCounts[i - 1]);
    return us[i - 1] + f * (us[i] - us[i - 1]);
}

using var x = acc.Allocate1D(Values(tokens * nEmbd)); using var router = acc.Allocate1D(Values(nExpert * nEmbd));
using var output = acc.Allocate1D<float>(tokens * nEmbd); using var blank = acc.Allocate1D<float>(4);
foreach (var (gateUp, down) in new[] { (GGMLType.Q4_K, GGMLType.Q6_K), (GGMLType.Q5_K, GGMLType.Q5_K) })
{
    using var g = Blocks(gateUp, nExpert); using var u = Blocks(gateUp, nExpert); using var d = Blocks(down, nExpert);
    using var registry = new OperatorRegistry(acc) { QuantizedWeightTypes = new Dictionary<string, GGMLType> { ["g"] = gateUp, ["u"] = gateUp, ["d"] = down } };
    using var moe = new MoEOperator(registry);
    using var pool = new BufferPool(acc);
    var none = new Tensor(blank.View, new[] { 1, 4 }, "blank");
    var ctx = new OnnxOpContext
    {
        Inputs = new Tensor[] { new(x.View, new[] { tokens, nEmbd }, "x"), new(router.View, new[] { nExpert, nEmbd }, "r"), null!, none, null!, none, null!, none, null! },
        Outputs = new[] { new Tensor(output.View, new[] { tokens, nEmbd }, "out") },
        Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["act"] = "silu" },
        Pool = pool, InputNames = new[] { "x", "r", "", "g", "", "u", "", "d", "" }, Registry = registry,
        QuantizedWeights = new() { ["g"] = g.View, ["u"] = u.View, ["d"] = d.View },
    };
    FusedDequantMatMul.ExpertRows = false;
    double first = Time(() => moe.Execute(ctx), 1, 0), block = double.MaxValue, grouped = double.MaxValue;
    float[] before = Array.Empty<float>(), after = before;
    for (int round = 0; round < 3; round++)
    {
        FusedDequantMatMul.ExpertRows = false; block = Math.Min(block, Time(() => moe.Execute(ctx), 5, 2)); if (round == 0) before = output.GetAsArray1D();
        FusedDequantMatMul.ExpertRows = true; grouped = Math.Min(grouped, Time(() => moe.Execute(ctx), 10, 3)); if (round == 0) after = output.GetAsArray1D();
    }
    double norm = Math.Sqrt(before.Sum(v => (double)v * v)), diff = Math.Sqrt(before.Zip(after).Sum(p => Math.Pow((double)p.First - p.Second, 2)));
    // the same routing on the host, for the sum of the products
    var rows = new int[nExpert];
    var xh = x.GetAsArray1D(); var rh = router.GetAsArray1D(); var logit = new float[nExpert]; var ids = new int[nExpert];
    Parallel.For(0, tokens, () => (L: new float[nExpert], I: new int[nExpert]), (t, _, s) =>
    {
        for (int e = 0; e < nExpert; e++) { s.L[e] = -Dot(xh.AsSpan(t * nEmbd, nEmbd), rh.AsSpan(e * nEmbd, nEmbd)); s.I[e] = e; }
        Array.Sort(s.L, s.I);
        for (int k = 0; k < topK; k++) Interlocked.Increment(ref rows[s.I[k]]);
        return s;
    }, _ => { });
    double products = rows.Where(r => r > 0).Sum(r => 2 * Cost(gateUp, false, r) + Cost(down, true, r)) / 1000;
    Console.WriteLine($"=== {gateUp} / {down}, {tokens} tokens: {block / 1000:F1} ms a block (the first call {first / 1000:F0} ms); {rows.Count(r => r > 0)} experts of {rows.Where(r => r > 0).Min()}-{rows.Max()} rows,"
        + $" {rows.Where(r => r > 0).Distinct().Count()} different counts; their products alone {products:F1} ms by the table above; routing readback on the host included");
    Console.WriteLine($"    grouped: {grouped / 1000:F2} ms a block ({block / grouped:F1}x, {registry.FusedDequant.LastGemmKernel}); outputs differ by {diff / norm:E1} of their norm");
}
