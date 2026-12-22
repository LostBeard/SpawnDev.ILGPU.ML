#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AssemblyName=SpawnDev.ILGPU.ML.DemoConsole
// (the assembly name: ExpertStore is internal and visible to the demo console)
// What a decoded token pays for experts that are not on the device: one mixture-of-experts block at qwen4exp's sizes (2048 -> 512 -> 2048, top 8 of 256) through
// MoEOperator and ExpertStore, the router readback included, with 0 to 4 of the 8 experts missing at EVERY token. Uploads on the default stream (the device waits)
// against uploads on a second stream while the experts that are there compute, alternating, from page-locked and from pageable host memory.
//
//   dotnet run expert_miss_bench.cs -c Release -- [tokens=150] [rounds=7]
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;

int tokens = args.Length > 0 ? int.Parse(args[0]) : 150, rounds = args.Length > 1 ? int.Parse(args[1]) : 7;
const int nEmbd = 2048, nFf = 512, topK = 8, nExpert = 256, Slots = 64, Most = 4, Walkers = 240;
using var context = MLContext.Create().ToContext();
using var acc = context.GetCudaDevices()[0].CreateAccelerator(context);
Console.WriteLine($"{acc.Name}, {tokens} tokens a point, median of {rounds} rounds, us a token");

var rng = new Random(1);
byte[] Blocks(GGMLType type)
{
    var raw = new byte[GGMLTypes.TypeSize(type, (long)nExpert * nEmbd * nFf)];
    rng.NextBytes(raw);
    // small valid fp16 scales (Q4_K / Q5_K: d, dmin at 0-3 of 144 / 176 bytes; Q6_K: d at 208-209 of 210)
    int blk = type == GGMLType.Q4_K ? 144 : type == GGMLType.Q5_K ? 176 : 210;
    for (long b = 0; b + blk <= raw.Length; b += blk)
        if (type == GGMLType.Q6_K) { raw[b + 208] = 0; raw[b + 209] = 0x10; }
        else { raw[b] = 0; raw[b + 1] = 0x10; raw[b + 2] = 0; raw[b + 3] = 0x10; }
    return raw;
}

// expert e's logit is x[e]: a token picks the experts its first 256 values name
var r = new float[nExpert * nEmbd];
for (int e = 0; e < nExpert; e++) r[e * nEmbd + e] = 1f;
using var router = acc.Allocate1D(r);
using var output = acc.Allocate1D<float>(nEmbd);
using var blank = acc.Allocate1D<float>(4);
// experts 0 .. 7 - m stay; m others walk round and round through 240 more, far more than there are slots, so each of them is missing. The walk goes on where the
// last run stopped: a run that starts over finds the experts of the last one's end still on the device
var at = new int[Most + 1];
var xs = new MemoryBuffer1D<float, Stride1D.Dense>[Most + 1][];
for (int m = 0; m <= Most; m++)
{
    xs[m] = new MemoryBuffer1D<float, Stride1D.Dense>[Walkers / Math.Max(1, m)];
    for (int t = 0; t < xs[m].Length; t++)
    {
        var x = Enumerable.Range(0, nEmbd).Select(_ => (float)(rng.NextDouble() - 0.5) * 0.01f).ToArray();
        for (int k = 0; k < topK; k++) x[k < topK - m ? k : 8 + t * m + k - (topK - m)] = 2f + 0.1f * k;
        xs[m][t] = acc.Allocate1D(x);
    }
}

foreach (var (gateUp, down) in new[] { (GGMLType.Q4_K, GGMLType.Q6_K) })
{
    byte[] g = Blocks(gateUp), u = Blocks(gateUp), d = Blocks(down);
    foreach (bool pageable in new[] { false, true })
    {
        using var store = new ExpertStore(acc, 1, nExpert) { Pageable = pageable };
        store.AddTensor("g", 0, g.Length / nExpert); store.AddTensor("u", 0, u.Length / nExpert); store.AddTensor("d", 0, d.Length / nExpert);
        store.Fill("g", g); store.Fill("u", u); store.Fill("d", d);
        long slot = (g.Length / nExpert + 255L) / 256 * 256 * 2 + (d.Length / nExpert + 255L) / 256 * 256;
        store.Open(Slots * slot, topK);
        using var registry = new OperatorRegistry(acc) { QuantizedWeightTypes = new Dictionary<string, GGMLType> { ["g"] = gateUp, ["u"] = gateUp, ["d"] = down }, Experts = store };
        using var moe = new MoEOperator(registry);
        using var pool = new BufferPool(acc);
        var none = new Tensor(blank.View, new[] { 1, 4 }, "blank");
        double Run(int m, bool beside, bool warm = false)
        {
            ExpertStore.UploadBeside = beside;
            long before = store.Misses;
            acc.Synchronize();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int t = 0; t < tokens; t++, at[m]++)
                moe.Execute(new OnnxOpContext
                {
                    Inputs = new Tensor[] { new(xs[m][at[m] % xs[m].Length].View, new[] { 1, nEmbd }, "x"), new(router.View, new[] { nExpert, nEmbd }, "r"), null!, none, null!, none, null!, none, null! },
                    Outputs = new[] { new Tensor(output.View, new[] { 1, nEmbd }, "out") },
                    Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["act"] = "silu" },
                    Pool = pool, InputNames = new[] { "x", "r", "", "g", "", "u", "", "d", "" }, Registry = registry,
                });
            acc.Synchronize();
            double us = sw.Elapsed.TotalMilliseconds * 1000 / tokens;
            double missed = (store.Misses - before) / (double)tokens;
            if (!warm && missed != m) throw new Exception($"{missed:F2} misses a token, {m} were meant");
            return us;
        }
        for (int m = 0; m <= Most; m++) { Run(m, false, warm: true); Run(m, true, warm: true); }
        Console.WriteLine($"--- {gateUp} / {down}, {slot / 1048576.0:F2} MiB an expert, {(pageable ? "pageable" : "page-locked")} host memory ({store.PageLockedBytes >> 20} MB locked), route {moe.LastRoute}");
        double none0 = 0;
        for (int m = 0; m <= Most; m++)
        {
            var wait = new double[rounds]; var beside = new double[rounds];
            Run(m, false, warm: true);
            for (int i = 0; i < rounds; i++) { wait[i] = Run(m, false); beside[i] = Run(m, true); }
            Array.Sort(wait); Array.Sort(beside);
            double w = wait[rounds / 2], b = beside[rounds / 2];
            if (m == 0) none0 = w;
            Console.WriteLine($"{m} missing: the device waits {w,6:F0} (+{w - none0,5:F0})   beside {b,6:F0} (+{b - none0,5:F0})   saved {w - b,5:F0}   [{wait[0]:F0}-{wait[^1]:F0}] [{beside[0]:F0}-{beside[^1]:F0}]");
        }
    }
}
foreach (var row in xs) foreach (var b in row) b.Dispose();
