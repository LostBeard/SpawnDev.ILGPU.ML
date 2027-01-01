using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// One row times the matrices of Gemma 4's draft models (Q8_0, 256 wide), the head of 262,144 tokens above all: the kernel in use against the one laid out by shape. Lines start with [DraftRow].
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "Benchmark")]
    public async Task Benchmark_DraftModelRows() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity) throw new UnsupportedTestException("the shaped kernels do not run here, or not for their speed");
        bool? saved = FusedDequantMatMul.ShapedRows; using var mm = new FusedDequantMatMul(accelerator); var rng = new Random(7);
        try
        {
            foreach (var (K, N) in new[] { (256, 262144), (256, 65536), (256, 2048), (2048, 256), (256, 1024), (1024, 256), (3072, 256), (256, 1536) })
            {
                var raw = new byte[(long)N * K / 32 * 34]; rng.NextBytes(raw); for (int at = 1; at < raw.Length; at += 34) raw[at] = 0x10;       // 0x10xx as a half
                int copies = (int)Math.Clamp((160L << 20) / raw.Length, 1, 40), calls = N > 60000 ? 60 : 200; var ws = Enumerable.Range(0, copies).Select(_ => accelerator.Allocate1D(raw)).ToArray();
                try
                {
                    using var x = accelerator.Allocate1D(Enumerable.Range(0, K).Select(_ => (float)rng.NextDouble() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(N);
                    // by turns: a card that has just been idle takes several times as long for a while
                    var ways = new List<(string Name, bool? Shaped)> { ("rows", false), ("shaped", true) };
                    var ms = ways.ConvertAll(_ => new List<double>()); var outs = new float[ways.Count][]; string Median(int k) => $"{ms[k].Order().ElementAt(ms[k].Count / 2):F0} (at best {ms[k].Min():F0})";
                    for (int round = 0; round < 8; round++)
                        for (int k = 0; k < ways.Count; k++)
                        {
                            FusedDequantMatMul.ShapedRows = ways[k].Shaped; await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew();
                            for (int c = 0; c < calls; c++) mm.ForwardRows(x.View, ws[c % copies].View, o.View, 1, K, N, GGMLType.Q8_0);
                            await accelerator.SynchronizeAsync(); if (round > 0) ms[k].Add(t.Elapsed.TotalMilliseconds * 1000 / calls); else outs[k] = await o.View.CopyToHostAsync();       // the first round compiles
                        }
                    double most = outs[0].Max(v => Math.Abs((double)v)); for (int k = 1; k < ways.Count; k++) { double off = outs[0].Zip(outs[k], (p, q) => Math.Abs((double)p - q)).Max(); if (off > most * 1e-5) throw new Exception($"{K} -> {N}: {ways[k].Name} is off by {off:E1} of {most:E1}"); }
                    Console.WriteLine($"[DraftRow] {accelerator.AcceleratorType} Q8_0 {K} -> {N}, us: {string.Join("; ", ways.Select((w, k) => $"{w.Name} {Median(k)}"))}");
                }
                finally { foreach (var w in ws) w.Dispose(); }
            }
        }
        finally { FusedDequantMatMul.ShapedRows = saved; }
    });

    /// <summary>
    /// One row times a quantized matrix, a written token's products, with the shapes of the models we care about: the kernel a device takes by default beside the one laid out by the matrix's shape
    /// (<see cref="FusedDequantMatMul.ShapedRows"/>, by default on CUDA only). Decides where the second becomes the default. The matrix lies in memory several times and the calls take turns, as a model's blocks do:
    /// until 2026-12-29 one copy was read 40 times, and up to 36 MB of it came from an RTX 4070's cache. Lines start with [OneRow].
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_OneRow_ByTheMatrixShape() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity) throw new UnsupportedTestException("the shaped kernels do not run here, or not for speed");
        const int calls = 40, rounds = 4; bool? saved = FusedDequantMatMul.ShapedRows; int sets = FusedDequantMatMul.SplitSets; bool? even = FusedDequantMatMul.EvenRows; bool? packed = FusedDequantMatMul.PackedRows; FusedDequantMatMul.EvenRows = false; FusedDequantMatMul.PackedRows = false; var rng = new Random(5);
        using var mm = new FusedDequantMatMul(accelerator);
        try
        {
            foreach (var (type, blockValues, blockBytes) in new[] { (GGMLType.Q4_0, 32, 18), (GGMLType.Q8_0, 32, 34), (GGMLType.Q4_K, 256, 144), (GGMLType.Q5_K, 256, 176), (GGMLType.Q6_K, 256, 210) })
                foreach (var (K, N) in new[] { (256, 1536), (1536, 256), (1536, 2048), (2048, 1536), (1536, 12288), (12288, 1536), (2560, 10240), (10240, 2560), (4096, 4096), (2560, 2560), (3072, 9216), (9728, 2560), (14336, 4096), (4096, 14336) })
                {
                    if (K % blockValues != 0) continue;
                    var raw = new byte[(long)N * K / blockValues * blockBytes]; rng.NextBytes(raw);
                    // scales that are small ordinary numbers: 0x10xx as a half
                    for (int b = 0; b < raw.Length; b += blockBytes) foreach (int at in type is GGMLType.Q4_0 or GGMLType.Q8_0 ? new[] { 0 } : type == GGMLType.Q6_K ? new[] { 208 } : new[] { 0, 2 }) raw[b + at + 1] = 0x10;
                    int copies = (int)Math.Clamp((160L << 20) / raw.Length, 1, 40); var ws = Enumerable.Range(0, copies).Select(_ => accelerator.Allocate1D(raw)).ToArray(); try { using var x = accelerator.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(N);
                    async Task<(double Us, float[] Out, string? Kernel)> Time(bool shaped, int split)
                    {
                        FusedDequantMatMul.SplitSets = split;
                        FusedDequantMatMul.ShapedRows = shaped; double best = double.MaxValue;
                        for (int r = 0; r < rounds; r++)
                        {
                            await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew();
                            for (int i = 0; i < calls; i++) mm.ForwardRows(x.View, ws[i % copies].View, o.View, 1, K, N, type);
                            await accelerator.SynchronizeAsync(); if (r > 0) best = Math.Min(best, t.Elapsed.TotalMilliseconds * 1000 / calls);      // the first round compiles
                        }
                        return (best, await o.View.CopyToHostAsync(), mm.LastRowsKernel);
                    }
                    var a = await Time(false, sets); var b2 = await Time(true, 512); var c = await Time(true, 4096); double most = a.Out.Max(v => Math.Abs((double)v)), off = a.Out.Zip(b2.Out, (p, q) => Math.Abs((double)p - q)).Max();
                    double near = a.Kernel?.Contains("16") == true ? 1e-4 : 1e-5;      // a row rounded to 16 bits is off by 1 to 2E-5
                    if (most == 0 || !(off <= near * most)) throw new Exception($"{type} {K} -> {N}: {a.Kernel} and {b2.Kernel} differ by {off:E1} of {most:E1}");
                    off = a.Out.Zip(c.Out, (p, q) => Math.Abs((double)p - q)).Max(); if (!(off <= near * most)) throw new Exception($"{type} {K} -> {N}: {a.Kernel} and {c.Kernel} differ by {off:E1} of {most:E1}");
                    Console.WriteLine($"[OneRow] {accelerator.AcceleratorType} {type,-5} {K,5} -> {N,5}: {a.Us,7:F0} us ({a.Kernel}), {b2.Us,7:F0} us ({b2.Kernel}), {a.Us / b2.Us:F2}x; {raw.Length / b2.Us / 1000:F0} GB/s{(c.Kernel == b2.Kernel ? "" : $"; {c.Us:F0} us ({c.Kernel}), {a.Us / c.Us:F2}x")}");
                    // a thread a unit where a row does not divide into 32 lanes
                    foreach (var (shaped, before) in new[] { (false, a), (true, b2) })
                    {
                        FusedDequantMatMul.EvenRows = true; var e = await Time(shaped, 512); FusedDequantMatMul.EvenRows = false; if (e.Kernel == before.Kernel) continue;
                        off = before.Out.Zip(e.Out, (p, q) => Math.Abs((double)p - q)).Max(); if (!(off <= near * most)) throw new Exception($"{type} {K} -> {N}: {before.Kernel} and {e.Kernel} differ by {off:E1} of {most:E1}");
                        Console.WriteLine($"[OneRow] {accelerator.AcceleratorType} {type,-5} {K,5} -> {N,5}: {before.Us,7:F0} us ({before.Kernel}), full warps {e.Us,7:F0} us ({e.Kernel}), {before.Us / e.Us:F2}x");
                    }
                    if (type == GGMLType.Q4_K && accelerator.AcceleratorType != AcceleratorType.Cuda && mm.CanShuffle32)      // the sums of a warp by subgroup shuffles, as on CUDA: not measured in a browser before
                    {
                        bool? shuffle = FusedDequantMatMul.Q4KVecShuffle; (double Us, float[] Out, string? Kernel) e; try { FusedDequantMatMul.Q4KVecShuffle = true; e = await Time(false, 512); } finally { FusedDequantMatMul.Q4KVecShuffle = shuffle; }
                        off = a.Out.Zip(e.Out, (p, q) => Math.Abs((double)p - q)).Max(); if (!(off <= near * most)) throw new Exception($"{type} {K} -> {N}: {a.Kernel} and {e.Kernel} differ by {off:E1} of {most:E1}");
                        Console.WriteLine($"[OneRow] {accelerator.AcceleratorType} {type,-5} {K,5} -> {N,5}: {a.Us,7:F0} us ({a.Kernel}), subgroups {e.Us,7:F0} us ({e.Kernel}), {a.Us / e.Us:F2}x");
                    }
                    if (type == GGMLType.Q4_K)          // 16-bit inputs on packed dot products
                    {
                        FusedDequantMatMul.PackedRows = true; var e = await Time(false, 512); FusedDequantMatMul.PackedRows = false; if (e.Kernel?.Contains("packed") != true) continue;
                        off = a.Out.Zip(e.Out, (p, q) => Math.Abs((double)p - q)).Max(); if (!(off <= 1e-4 * most)) throw new Exception($"{type} {K} -> {N}: {a.Kernel} and {e.Kernel} differ by {off:E1} of {most:E1}");
                        Console.WriteLine($"[OneRow] {accelerator.AcceleratorType} {type,-5} {K,5} -> {N,5}: {a.Us,7:F0} us ({a.Kernel}), packed {e.Us,7:F0} us ({e.Kernel}), {a.Us / e.Us:F2}x; off by {off / most:E0}");
                    }
                    } finally { foreach (var one in ws) one.Dispose(); }
                }
        }
        finally { FusedDequantMatMul.ShapedRows = saved; FusedDequantMatMul.SplitSets = sets; FusedDequantMatMul.EvenRows = even; FusedDequantMatMul.PackedRows = packed; }
    });

    /// <summary>
    /// The ways one row of Q4_K can go, by turns: every round runs each way once, 60 calls long, and the medians are compared. In a browser the card's clock falls while nothing runs and climbs over many milliseconds; ways that are measured one after another
    /// (<see cref="Benchmark_OneRow_ByTheMatrixShape"/>) get different clocks: the same bytes took 90 us in one line and 229 in another (Chrome, RTX 4070, 2026-12-29). Lines start with [OneRowTurns].
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_OneRow_Q4K_ByTurns() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity) throw new UnsupportedTestException("these kernels do not run here, or not for speed");
        bool? even = FusedDequantMatMul.EvenRows, shaped = FusedDequantMatMul.ShapedRows, shuffle = FusedDequantMatMul.Q4KVecShuffle; bool? packed = FusedDequantMatMul.PackedRows; const int calls = 60, rounds = 14; var rng = new Random(5);
        using var mm = new FusedDequantMatMul(accelerator);
        void Set(string way) { FusedDequantMatMul.EvenRows = way == "even"; FusedDequantMatMul.PackedRows = way == "packed"; FusedDequantMatMul.ShapedRows = way == "shaped" ? true : shaped; FusedDequantMatMul.Q4KVecShuffle = way == "subgroups" ? true : shuffle; }
        try
        {
            foreach (var (K, N) in new[] { (2560, 10240), (10240, 2560), (2560, 2560), (1536, 12288), (12288, 1536), (1536, 2048), (4096, 14336), (14336, 4096), (2560, 1024), (1024, 2560) })
            {
                var raw = new byte[(long)N * K / 256 * 144]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += 144) raw[b + 1] = raw[b + 3] = 0x10;      // scales that are small ordinary numbers
                int copies = (int)Math.Clamp((160L << 20) / raw.Length, 1, 60); var ws = Enumerable.Range(0, copies).Select(_ => accelerator.Allocate1D(raw)).ToArray();
                try
                {
                    using var x = accelerator.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(N);
                    var ways = new List<(string Way, string Kernel, List<double> Us)>();
                    foreach (string way in new[] { "usual", "even", "packed", "shaped", "subgroups" })
                    {
                        if (way == "subgroups" && !mm.CanShuffle32) continue; Set(way); mm.ForwardRows(x.View, ws[0].View, o.View, 1, K, N, GGMLType.Q4_K); await accelerator.SynchronizeAsync();
                        if (!ways.Any(w => w.Kernel == mm.LastRowsKernel)) ways.Add((way, mm.LastRowsKernel!, new()));
                    }
                    for (int r = 0; r < rounds; r++)
                        foreach (var (way, _, us) in ways)
                        {
                            Set(way); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) mm.ForwardRows(x.View, ws[i % copies].View, o.View, 1, K, N, GGMLType.Q4_K); await accelerator.SynchronizeAsync();
                            if (r > 1) us.Add(t.Elapsed.TotalMilliseconds * 1000 / calls);
                        }
                    double Middle(List<double> v) => v.Order().ElementAt(v.Count / 2); double first = Middle(ways[0].Us);
                    Console.WriteLine($"[OneRowTurns] {accelerator.AcceleratorType} {K,5} -> {N,5}: " + string.Join(", ", ways.Select(w => $"{w.Kernel} {Middle(w.Us):F0} us ({w.Us.Min():F0}; {raw.Length / Middle(w.Us) / 1000:F0} GB/s; {first / Middle(w.Us):F2}x)")));
                }
                finally { foreach (var one in ws) one.Dispose(); }
            }
        }
        finally { FusedDequantMatMul.EvenRows = even; FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.ShapedRows = shaped; FusedDequantMatMul.Q4KVecShuffle = shuffle; }
    });

    /// <summary>One row of Q4_0 by turns, as <see cref="Benchmark_OneRow_Q4K_ByTurns"/>: the shaped kernel and the packed dot products, for the widths of Gemma 4 E2B. Lines start with [OneRowTurns].</summary>
    [TestMethod(Timeout = 200000, Category = "Benchmark")]
    public Task Benchmark_OneRow_Q40_ByTurns() => OneRowByTurns(GGMLType.Q4_0, 18, 1, (1536, 12288), (12288, 1536), (1536, 6144), (6144, 1536), (1536, 4096), (4096, 1536), (1536, 2048), (2048, 1536), (1536, 256));

    /// <summary>The same for Q6_K: a half of a model's output matrix (262,144 tokens) and what Q4_K_M files have in Q6_K besides.</summary>
    [TestMethod(Timeout = 200000, Category = "Benchmark")]
    public Task Benchmark_OneRow_Q6K_ByTurns() => OneRowByTurns(GGMLType.Q6_K, 210, 209, (2560, 131072), (1536, 131072), (2048, 65536), (10240, 2560), (2560, 10240), (9728, 2560), (2560, 2560), (2560, 1024));

    private Task OneRowByTurns(GGMLType type, int blockBytes, int scaleByte, params (int K, int N)[] shapes) => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity) throw new UnsupportedTestException("these kernels do not run here, or not for speed");
        bool? packed = FusedDequantMatMul.PackedRows, shaped = FusedDequantMatMul.ShapedRows; int blockValues = type == GGMLType.Q6_K ? 256 : 32; const int calls = 60, rounds = 14; var rng = new Random(5); using var mm = new FusedDequantMatMul(accelerator);
        void Set(string way) { FusedDequantMatMul.PackedRows = way == "packed"; FusedDequantMatMul.ShapedRows = way == "shaped" ? true : null; }
        try
        {
            foreach (var (K, N) in shapes)
            {
                var raw = new byte[(long)N * K / blockValues * blockBytes]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += blockBytes) raw[b + scaleByte] = 0x10;      // scales that are small ordinary numbers
                int copies = (int)Math.Clamp((160L << 20) / raw.Length, 1, 60); var ws = Enumerable.Range(0, copies).Select(_ => accelerator.Allocate1D(raw)).ToArray();
                try
                {
                    using var x = accelerator.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(N);
                    var ways = new List<(string Way, string Kernel, List<double> Us)>();
                    foreach (string way in new[] { "usual", "shaped", "packed" }) { Set(way); mm.ForwardRows(x.View, ws[0].View, o.View, 1, K, N, type); await accelerator.SynchronizeAsync(); if (!ways.Any(w => w.Kernel == mm.LastRowsKernel)) ways.Add((way, mm.LastRowsKernel!, new())); }
                    for (int r = 0; r < rounds; r++)
                        foreach (var (way, _, us) in ways)
                        {
                            Set(way); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) mm.ForwardRows(x.View, ws[i % copies].View, o.View, 1, K, N, type); await accelerator.SynchronizeAsync();
                            if (r > 1) us.Add(t.Elapsed.TotalMilliseconds * 1000 / calls);
                        }
                    double Middle(List<double> v) => v.Order().ElementAt(v.Count / 2); double first = Middle(ways[0].Us);
                    Console.WriteLine($"[OneRowTurns] {accelerator.AcceleratorType} {type} {K,5} -> {N,6}: " + string.Join(", ", ways.Select(w => $"{w.Kernel} {Middle(w.Us):F0} us ({w.Us.Min():F0}; {raw.Length / Middle(w.Us) / 1000:F0} GB/s; {first / Middle(w.Us):F2}x)")));
                }
                finally { foreach (var one in ws) one.Dispose(); }
            }
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.ShapedRows = shaped; }
    });

    /// <summary>A token's row times dense fp32 matrices, as Gemma 4 E2B and E4B have them in every block (down to 256 values and up again), and Qwen4's gate with one output: the general product beside <see cref="DenseRows"/>.</summary>
    [TestMethod(Timeout = 200000, Category = "Benchmark")]
    public async Task Benchmark_OneRow_DenseFp32() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity) throw new UnsupportedTestException("the kernel does not run here, or not for speed");
        const int calls = 40, rounds = 4; var rng = new Random(9); var general = new MatMulKernel(accelerator); bool? saved = DenseRows.Enabled; DenseRows.Enabled = true; var rows = new DenseRows(accelerator); int? saveMost = DenseRows.MostParts; int parts = DenseRows.MostOf(accelerator.AcceleratorType);
        try
        {
            foreach (var (K, N) in new[] { (2560, 256), (256, 2560), (1536, 256), (256, 1536), (2048, 1), (1536, 8960) })
            {
                using var x = accelerator.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var w = accelerator.Allocate1D(Enumerable.Range(0, K * N).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(Math.Max(N, 4));
                async Task<(double Us, float[] Out)> Time(Action run)
                {
                    double best = double.MaxValue;
                    for (int r = 0; r < rounds; r++) { await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < calls; i++) run(); await accelerator.SynchronizeAsync(); if (r > 0) best = Math.Min(best, t.Elapsed.TotalMilliseconds * 1000 / calls); }
                    return (best, await o.View.CopyToHostAsync());
                }
                var a = await Time(() => general.MatMul(x.View, w.View, o.View.SubView(0, N), 1, K, N)); var b = await Time(() => { if (!rows.TryRun(x.View, w.View, o.View.SubView(0, N), 1, K, N)) throw new Exception("not taken"); });
                double most0 = a.Out.Take(N).Max(v => Math.Abs((double)v)), off = a.Out.Take(N).Zip(b.Out, (p, q) => Math.Abs((double)p - q)).Max(); if (most0 == 0 || !(off <= 1e-5 * most0 + 1e-4)) throw new Exception($"{K} -> {N}: off by {off:E1} of {most0:E1}");
                Console.WriteLine($"[OneRow] {accelerator.AcceleratorType} fp32 {K,5} -> {N,5}: general {a.Us,6:F1} us, DenseRows {b.Us,6:F1} us, {a.Us / b.Us:F2}x");
                foreach (int most in new[] { 32, 64, 128 }.Where(m => m != parts))          // more threads for the same outputs, or fewer
                {
                    if (DenseRows.PartsOf(K, N, most) < most) break; DenseRows.MostParts = most;
                    var e = await Time(() => { if (!rows.TryRun(x.View, w.View, o.View.SubView(0, N), 1, K, N)) throw new Exception("not taken"); }); DenseRows.MostParts = saveMost;
                    off = a.Out.Take(N).Zip(e.Out, (p, q) => Math.Abs((double)p - q)).Max(); if (!(off <= 1e-5 * most0 + 1e-4)) throw new Exception($"{K} -> {N} with {most} threads an output: off by {off:E1}");
                    Console.WriteLine($"[OneRow] {accelerator.AcceleratorType} fp32 {K,5} -> {N,5}: {most} threads an output {e.Us,6:F1} us");
                }
            }
        }
        finally { DenseRows.Enabled = saved; DenseRows.MostParts = saveMost; }
    });
}
