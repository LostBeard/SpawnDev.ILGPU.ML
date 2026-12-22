#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// What one token's matrix products of a GGUF model cost, shape by shape: every 2-D block weight and the output head, by (type, K, N), one row of input through
// MatMulOperator as the graph runs it. Only the file's HEADER is read; the weights are random blocks (values do not change the time). No waits between the
// repeats, so unlike a per-node profile the figures hold no sync cost. Routed experts and embedding tables are left out (moe_token_bench.cs has the experts).
//
//   dotnet run gguf_row_products_bench.cs -c Release -- <model.gguf> [cuda|opencl] [reps=400]
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;

if (args.Length < 1) { Console.WriteLine("usage: gguf_row_products_bench.cs <model.gguf> [cuda|opencl] [reps]"); return; }
bool cl = args.Length > 1 && args[1] == "opencl";
int reps = args.Length > 2 ? int.Parse(args[2]) : 400;
GGUFModel model;
using (var file = GGUFSplitStream.OpenFile(args[0])) model = GGUFParser.ParseHeader(file);
var groups = model.Tensors
    .Where(t => t.Dimensions.Length == 2 && t.Dimensions[1] > 1 && t.Name.EndsWith(".weight") && (t.Name.StartsWith("blk.") || t.Name == "output.weight") && !t.Name.Contains("_exps") && !t.Name.Contains("embd"))
    .GroupBy(t => (t.Type, K: (int)t.Dimensions[0], N: (int)t.Dimensions[1]))
    .ToArray();

using var context = MLContext.Create().ToContext();
using var acc = cl ? context.GetCLDevices()[0].CreateAccelerator(context) : context.GetCudaDevices()[0].CreateAccelerator(context);
using var pool = new BufferPool(acc);
Console.WriteLine($"{acc.Name} ({acc.AcceleratorType}), {Path.GetFileName(args[0])}: {groups.Sum(g => g.Count())} matrices of {groups.Length} kinds, {reps} reps");
var rng = new Random(1);
var rows = new List<(double Total, string Line)>();
double totalUs = 0, bestUs = 0; long totalBytes = 0;
foreach (var g in groups)
{
    var (type, K, N) = g.Key;
    int count = g.Count();
    // what the loader keeps in blocks stays in blocks, the rest is fp32 on the device, laid out [K, N]
    bool quantized = FusedDequantMatMul.Supports(type);
    long bytes = quantized ? GGMLTypes.TypeSize(type, (long)K * N) : 4L * K * N;
    using var registry = new OperatorRegistry(acc) { QuantizedWeightTypes = new Dictionary<string, GGMLType> { ["w"] = type } };
    using var x = acc.Allocate1D(Enumerable.Range(0, K).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray());
    using var o = acc.Allocate1D<float>(N);
    MemoryBuffer1D<byte, Stride1D.Dense>? wq = null; MemoryBuffer1D<float, Stride1D.Dense>? wf = null;
    if (quantized)
    {
        var raw = new byte[(bytes + 3) / 4 * 4];
        rng.NextBytes(raw);
        // small valid fp16 scales where the type keeps them
        var (block, at) = type switch
        {
            GGMLType.Q4_K => (144, new[] { 0, 2 }), GGMLType.Q5_K => (176, new[] { 0, 2 }), GGMLType.Q6_K => (210, new[] { 208 }), GGMLType.Q8_0 => (34, new[] { 0 }),
            GGMLType.Q4_0 or GGMLType.IQ4_NL => (18, new[] { 0 }), GGMLType.Q4_1 => (20, new[] { 0, 2 }), GGMLType.Q5_0 => (22, new[] { 0 }), _ => (17, new int[0]),
        };
        for (long b = 0; b + block <= bytes; b += block) foreach (int f in at) { raw[b + f] = 0; raw[b + f + 1] = 0x10; }
        wq = acc.Allocate1D(raw);
    }
    else wf = acc.Allocate1D(Enumerable.Range(0, K * N).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray());
    var op = new MatMulOperator(registry);
    var ctx = new OnnxOpContext
    {
        Inputs = new Tensor[] { new(x.View, new[] { 1, K }, "x"), wf != null ? new(wf.View, new[] { K, N }, "w") : Tensor.ShapeOnly(new[] { K, N }, "w") },
        Outputs = new[] { new Tensor(o.View, new[] { 1, N }, "o") }, Attributes = new Dictionary<string, object>(), Pool = pool, InputNames = new[] { "x", "w" }, Registry = registry,
        QuantizedWeights = wq != null ? new() { ["w"] = wq.View } : null,
    };
    double Time(Action run)
    {
        for (int i = 0; i < 10; i++) run();
        acc.Synchronize();
        double best = double.MaxValue;
        for (int round = 0; round < 3; round++)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < reps; i++) run();
            acc.Synchronize();
            best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / reps);
        }
        return best;
    }
    FusedDequantMatMul.ShapedRows = false;
    double us = Time(() => op.Execute(ctx));
    string kernel = quantized ? registry.FusedDequant.LastRowsKernel : "fp32", shaped = "";
    if (quantized)
    {
        // the kernel laid out by the matrix's shape against the one above, once more each: a drift of the clocks must not read as a difference
        FusedDequantMatMul.ShapedRows = true; double s1 = Time(() => op.Execute(ctx)); string name = registry.FusedDequant.LastRowsKernel;
        FusedDequantMatMul.ShapedRows = false; us = Math.Min(us, Time(() => op.Execute(ctx)));
        FusedDequantMatMul.ShapedRows = true; double s2 = Math.Min(s1, Time(() => op.Execute(ctx)));
        FusedDequantMatMul.ShapedRows = false;
        shaped = name.StartsWith("shaped") ? $"{name} {s2:F1} us {bytes / (s2 * 1e3):F0} GB/s ({us / s2:F2}x)  " : "no shaped layout  ";
        bestUs += Math.Min(us, name.StartsWith("shaped") ? s2 : us) * count;
    }
    else bestUs += us * count;
    // an fp32 matrix read as [N, K] (what the MoE router does since 12-22): what a loader that keeps the file's layout would get
    double native = wf != null && K % 4 == 0 ? Time(() => registry.FusedDequant.TryF32Rows(x.View, wf.View, o.View, 1, K, N)) : 0;
    totalUs += us * count; totalBytes += bytes * count;
    rows.Add((us * count, $"{type,-7} {K,6} -> {N,-7} x{count,-4} {bytes / 1048576.0,8:F2} MiB {us,8:F1} us {bytes / (us * 1e3),5:F0} GB/s {us * count / 1000,8:F2} ms a token   {(native > 0 ? $"as stored {native:F1} us  " : "")}{kernel}   {shaped}{string.Join(", ", g.Select(t => t.Name.StartsWith("blk.") ? t.Name.Split('.')[2] : "output").Distinct().Take(6))}"));
    wq?.Dispose(); wf?.Dispose();
}
foreach (var (_, line) in rows.OrderByDescending(r => r.Total)) Console.WriteLine(line);
Console.WriteLine($"all: {totalUs / 1000:F2} ms a token for {totalBytes / 1048576.0:F0} MiB ({totalBytes / (totalUs * 1e3):F0} GB/s); with the faster kernel per shape {bestUs / 1000:F2} ms");
