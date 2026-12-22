#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// One decoded token through one mixture-of-experts block (MoEOperator, resident experts, the router readback included) at qwen4exp's sizes: 2048 -> 512 -> 2048,
// top 8. The two launches of FusedDequantMatMul.ExpertsGateUp / ExpertsDown against one GEMV per expert matrix, alternating, for both of the model's type mixes.
//
//   dotnet run moe_token_bench.cs -c Release -- [cuda|opencl] [reps=200] [experts=256]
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
int reps = args.Length > 1 ? int.Parse(args[1]) : 200, nExpert = args.Length > 2 ? int.Parse(args[2]) : 256;
const int nEmbd = 2048, nFf = 512, topK = 8;
using var context = MLContext.Create().ToContext();
using var acc = which == "opencl" ? context.GetCLDevices()[0].CreateAccelerator(context) : context.GetCudaDevices()[0].CreateAccelerator(context);
Console.WriteLine($"{acc.Name} ({acc.AcceleratorType}), {nExpert} experts, top {topK}, {reps} tokens a point");

var rng = new Random(1);
MemoryBuffer1D<byte, Stride1D.Dense> Blocks(GGMLType type)
{
    long bytes = GGMLTypes.TypeSize(type, (long)nExpert * nEmbd * nFf);
    var raw = new byte[bytes];
    rng.NextBytes(raw);
    // small valid fp16 scales (Q4_K / Q5_K: d, dmin at 0-3 of 144 / 176 bytes; Q6_K: d at 208-209 of 210)
    int blk = type == GGMLType.Q4_K ? 144 : type == GGMLType.Q5_K ? 176 : 210;
    for (long b = 0; b + blk <= bytes; b += blk)
        if (type == GGMLType.Q6_K) { raw[b + 208] = 0; raw[b + 209] = 0x10; }
        else { raw[b] = 0; raw[b + 1] = 0x10; raw[b + 2] = 0; raw[b + 3] = 0x10; }
    return acc.Allocate1D(raw);
}

using var x = acc.Allocate1D(Enumerable.Range(0, nEmbd).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray());
using var router = acc.Allocate1D(Enumerable.Range(0, nExpert * nEmbd).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray());
using var output = acc.Allocate1D<float>(nEmbd);
using var blank = acc.Allocate1D<float>(4);
foreach (var (gateUp, down) in new[] { (GGMLType.Q4_K, GGMLType.Q6_K), (GGMLType.Q5_K, GGMLType.Q5_K) })
{
    using var g = Blocks(gateUp); using var u = Blocks(gateUp); using var d = Blocks(down);
    using var registry = new OperatorRegistry(acc) { QuantizedWeightTypes = new Dictionary<string, GGMLType> { ["g"] = gateUp, ["u"] = gateUp, ["d"] = down } };
    using var moe = new MoEOperator(registry);
    using var pool = new BufferPool(acc);
    var none = new Tensor(blank.View, new[] { 1, 4 }, "blank");
    var ctx = new OnnxOpContext
    {
        Inputs = new Tensor[] { new(x.View, new[] { 1, nEmbd }, "x"), new(router.View, new[] { nExpert, nEmbd }, "r"), null!, none, null!, none, null!, none, null! },
        Outputs = new[] { new Tensor(output.View, new[] { 1, nEmbd }, "out") },
        Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["act"] = "silu" },
        Pool = pool, InputNames = new[] { "x", "r", "", "g", "", "u", "", "d", "" }, Registry = registry,
        QuantizedWeights = new() { ["g"] = g.View, ["u"] = u.View, ["d"] = d.View },
    };
    double Time(Action run, int n)
    {
        for (int i = 0; i < 10; i++) run();
        acc.Synchronize();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < n; i++) run();
        acc.Synchronize();
        return sw.Elapsed.TotalMilliseconds * 1000 / n;
    }
    long read = topK * (2 * GGMLTypes.TypeSize(gateUp, (long)nEmbd * nFf) + GGMLTypes.TypeSize(down, (long)nEmbd * nFf));
    Console.WriteLine($"--- gate / up {gateUp}, down {down}: {read / 1048576.0:F1} MiB of weights a token");
    for (int round = 0; round < 3; round++)
    {
        FusedDequantMatMul.F32RowKernel = false;
        FusedDequantMatMul.ExpertsOneLaunch = false; double old = Time(() => moe.Execute(ctx), reps);
        FusedDequantMatMul.ExpertsOneLaunch = true; double two = Time(() => moe.Execute(ctx), reps);
        FusedDequantMatMul.F32RowKernel = true; double now = Time(() => moe.Execute(ctx), reps);
        Console.WriteLine($"block: a GEMV a matrix {old,6:F0} us, two launches {two,6:F0} us, and the router read as stored {now,6:F0} us ({old / now:F1}x)");
    }
    // the parts: the two kernels alone, and the router with its readback (what is left of a block when the experts cost nothing)
    using var act = acc.Allocate1D<float>(topK * nFf);
    var at = new int[topK * FusedDequantMatMul.ExpertPlanInts];
    for (int e = 0; e < topK; e++)
    {
        int id = e * (nExpert / topK);
        at[e] = at[topK + e] = (int)(id * GGMLTypes.TypeSize(gateUp, (long)nEmbd * nFf) / FusedDequantMatMul.ExpertUnit);
        at[2 * topK + e] = (int)(id * GGMLTypes.TypeSize(down, (long)nEmbd * nFf) / FusedDequantMatMul.ExpertUnit);
        at[3 * topK + e] = BitConverter.SingleToInt32Bits(1f / topK); at[4 * topK + e] = e;
    }
    using var plan = acc.Allocate1D(at);
    var mm = registry.FusedDequant;
    double k1 = Time(() => mm.ExpertsGateUp(x.View, g.View, u.View, plan.View, act.View, topK, nEmbd, nFf, gateUp, true, 0, 0), reps * 5);
    double k2 = Time(() => mm.ExpertsDown(act.View, d.View, plan.View, output.View, topK, nFf, nEmbd, down), reps * 5);
    var logits = new float[nExpert];
    using var lb = acc.Allocate1D<float>(nExpert); using var routerT = acc.Allocate1D<float>(nExpert * nEmbd);
    double transposed = Time(() =>
    {
        registry.Transpose.Transpose(router.View, routerT.View, new[] { nExpert, nEmbd }, new[] { 1, 0 });
        registry.MatMul.MatMul(x.View, routerT.View, lb.View, 1, nEmbd, nExpert);
    }, reps * 5);
    double asStored = Time(() => mm.TryF32Row(x.View, router.View, lb.View, nEmbd, nExpert), reps * 5);
    Console.WriteLine($"router: transpose + matmul {transposed:F1} us, as stored {asStored:F1} us");
    double sync = Time(() => { lb.View.CopyFrom(router.View.SubView(0, nExpert)); lb.View.CopyToCPU(logits); }, reps * 5);
    Console.WriteLine($"parts: gate + up + act {k1:F1} us, down + sum {k2:F1} us ({read / ((k1 + k2) * 1e3):F0} GB/s together); a copy and its readback {sync:F0} us");
}
