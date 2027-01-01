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
    /// A prompt's rows on packed dot products (<see cref="FusedDequantMatMul.PromptDots"/>) against float64: numbers of rows that fill groups of 64 and 128 and that do not, both in one product, numbers of outputs that do not fill a thread's three or the
    /// last group, large values beside small ones, blocks of zeros. An output's error as a part of |row| |matrix row|; what lies behind the outputs stays.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public Task<string> PromptDots_MatchFloat64() => PromptDotsMatch(false);

    /// <summary>The same with inputs of 8 bits (<see cref="FusedDequantMatMul.PromptBytes"/>): the product is the exact one of the rows as ggml's q8_0 rounds them, so the kernels round nothing but the inputs, and those not more than llama.cpp.</summary>
    [TestMethod(Timeout = 240000)]
    public Task<string> PromptDots_InBytes_MatchTheRoundedRows() => PromptDotsMatch(true);

    private static string Piece(int piece) => piece == 0 ? "" : piece == 1 ? "-few" : "-least";

    private async Task<string> PromptDotsMatch(bool bytes) => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("graphics cards with groups");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.PromptDots, FusedDequantMatMul.PromptBytes, FusedDequantMatMul.WholeRows, FusedDequantMatMul.Packed16, FusedDequantMatMul.EnableMmaGemm, FusedDequantMatMul.Act16, FusedDequantMatMul.RowGroupsTo); double worst = 0, rounds = 0, least = double.MaxValue; int products = 0; var rounding = FusedDequantMatMul.Rounding;
        try
        {
            (FusedDequantMatMul.PromptDots, FusedDequantMatMul.PromptBytes, FusedDequantMatMul.WholeRows, FusedDequantMatMul.Packed16, FusedDequantMatMul.EnableMmaGemm, FusedDequantMatMul.Act16, FusedDequantMatMul.RowGroupsTo) = (true, bytes, false, 0, false, false, 0);      // no tensor cores
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q6_K, GGMLType.Q5_K, GGMLType.Q8_0, GGMLType.Q8_0G, GGMLType.Q4_0 })
                foreach (var (K, N) in new[] { (256, 1), (512, 37), (1536, 24), (2560, 133) })
                {
                    var rng = new Random(K + N + (int)type); var plain = type == GGMLType.Q8_0G ? GGMLType.Q8_0 : type; int rowBytes = RowBytes(plain, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                    for (int n = 0; n < N; n++) { var one = MakeBlocks(plain, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(plain, one, K); }
                    using var wb = AllocatePadded(accelerator, raw); if (plain != type) mm.RepackQ8_0Grouped(wb.View, N * K / 256);
                    foreach (int M in new[] { 9, 20, 32, 33, 64, 65, 128, 150, 200 })
                    {
                        if (K == 2560 && M is 20 or 33 or 65 or 128) continue;
                        var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 100f : i % 5 == 0 ? 1e-3f : 1f) * (1 + i / K);
                        using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(M * N + 8); ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray()); string what = $"{type} {M} x {K} -> {N}"; rounds = 0;
                        mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); if (mm.LastGemmKernel != $"dots{(bytes ? "8" : "")}-{type}{(bytes ? Piece(FusedDequantMatMul.PieceOf(type, M, N)) : "")}") throw new Exception($"{what}: ran {mm.LastGemmKernel}");
                        await accelerator.SynchronizeAsync(); var gots = new List<float[]> { await ob.CopyToHostAsync<float>(0, M * N + 8) }; products++;
                        for (int piece = 0; bytes && piece < 3; piece++)      // every size of the pieces, whatever the choice is
                        {
                            FusedDequantMatMul.PromptPiece = piece; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray()); mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); string ran = mm.LastGemmKernel; FusedDequantMatMul.PromptPiece = null;
                            if (ran != $"dots8-{type}{Piece(piece)}") throw new Exception($"{what}: ran {ran} instead of piece {piece}"); await accelerator.SynchronizeAsync(); gots.Add(await ob.CopyToHostAsync<float>(0, M * N + 8)); products++;
                        }
                        var of = bytes ? RoundedAsGgmlDoes(x) : Array.ConvertAll(x, v => (double)v);
                        for (int m = 0; m < M; m++)
                            for (int n = 0; n < N; n++)
                            {
                                double s = 0, e = 0, a = 0, b = 0; var row = rows[n]; for (int k = 0; k < K; k++) { double p = of[m * K + k], q = row[k]; s += p * q; e += x[m * K + k] * q; a += p * p; b += q * q; } rounds = Math.Max(rounds, Math.Abs(s - e) / Math.Max(Math.Sqrt(a * b), 1e-9)); 
                                foreach (var got in gots) { double off = Math.Abs(got[m * N + n] - s) / Math.Max(Math.Sqrt(a * b), 1e-9); worst = Math.Max(worst, off); if (!(off < 1e-4)) throw new Exception($"{what}, run {gots.IndexOf(got)} of the choice and the pieces 0 to 2: [{m}, {n}] = {got[m * N + n]:G9}, expected {s:G9}, off by {off:E1}"); }
                            }
                        if (bytes && N > 1) least = Math.Min(least, rounds);      // what the rounding of the inputs itself does
                        foreach (var got in gots) for (int i = M * N; i < M * N + 8; i++) if (got[i] != -7f) throw new Exception($"{what}: wrote behind its outputs");
                    }
                    // who takes which: the default rounds as llama.cpp does for matrices of some size, Exact never
                    FusedDequantMatMul.PromptBytes = null; using var some = accelerator.Allocate1D<float>(40 * K); using var to = accelerator.Allocate1D<float>(40 * N);
                    foreach (var kind in new[] { ProductRounding.LikeLlamaCpp, ProductRounding.Exact })
                    {
                        FusedDequantMatMul.Rounding = kind; mm.Forward(some.View, wb.View, to.View, 40, K, N, type); if (mm.LastGemmKernel != $"dots{(kind == ProductRounding.Exact || K * N < FusedDequantMatMul.PromptBytesMinWeights ? "" : "8")}-{type}{(kind == ProductRounding.Exact || K * N < FusedDequantMatMul.PromptBytesMinWeights ? "" : Piece(FusedDequantMatMul.PieceOf(type, 40, N)))}") throw new Exception($"{type}, {kind}: ran {mm.LastGemmKernel}");
                    }
                    (FusedDequantMatMul.Rounding, FusedDequantMatMul.PromptBytes) = (rounding, bytes); await accelerator.SynchronizeAsync();
                }
        }
        finally { FusedDequantMatMul.PromptPiece = null; FusedDequantMatMul.Rounding = rounding; (FusedDequantMatMul.PromptDots, FusedDequantMatMul.PromptBytes, FusedDequantMatMul.WholeRows, FusedDequantMatMul.Packed16, FusedDequantMatMul.EnableMmaGemm, FusedDequantMatMul.Act16, FusedDequantMatMul.RowGroupsTo) = saved; }
        if (bytes && least < 2 * worst) throw new Exception($"the rounding of the inputs ({least:E1}) is not told apart from the kernels' own ({worst:E1})");
        return $"{products} products off by {worst:E1} of |row| |matrix row| at most" + (bytes ? $", the inputs' rounding itself {least:E1} or more" : "");
    });

    /// <summary>A prompt's rows on packed dot products beside what a device takes without them and beside eight rows after the other, with the shapes of Qwen3 4B and a model's narrow products; "first" is the first call, with the kernel's build. Lines start with [PromptDots].</summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_PromptDots() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity || accelerator.MaxGroupSize.X < 256) throw new UnsupportedTestException("the kernels do not run here");
        using var simt = PinSimtGemm(); using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.PromptDots, FusedDequantMatMul.PromptBytes, FusedDequantMatMul.RowGroupsTo);
        try
        {
            foreach (var (type, K, N) in new[] { (GGMLType.Q4_K, 2560, 9728), (GGMLType.Q4_K, 9728, 2560), (GGMLType.Q4_K, 2560, 4096), (GGMLType.Q4_K, 2560, 1024), (GGMLType.Q4_K, 1536, 256), (GGMLType.Q6_K, 2560, 9728), (GGMLType.Q6_K, 9728, 2560), (GGMLType.Q6_K, 2560, 1024), (GGMLType.Q8_0G, 2048, 6144), (GGMLType.Q8_0G, 1024, 3072), (GGMLType.Q8_0, 2048, 6144), (GGMLType.Q5_K, 2560, 9728), (GGMLType.Q4_0, 2560, 9728) })
            {
                var rng = new Random(3); using var wb = AllocatePadded(accelerator, MakeBlocks(type == GGMLType.Q8_0G ? GGMLType.Q8_0 : type, N * K, rng)); if (type == GGMLType.Q8_0G) mm.RepackQ8_0Grouped(wb.View, N * K / 256);
                foreach (int M in new[] { 9, 16, 32, 64, 128, 256, 512 })
                {
                    using var xb = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var ob = accelerator.Allocate1D<float>(M * N); var line = $"[PromptDots] {accelerator.AcceleratorType} {type} {M,3} x {K,4} -> {N,4}:"; double before = 0;
                    foreach (var (dots, bytes, groups) in new[] { (false, false, 0), (false, false, 64), (true, false, 0), (true, true, 0) })
                    {
                        if (groups > 0 && M > groups) continue;
                        (FusedDequantMatMul.PromptDots, FusedDequantMatMul.PromptBytes, FusedDequantMatMul.RowGroupsTo) = (dots, bytes, groups); await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); mm.Forward(xb.View, wb.View, ob.View, M, K, N, type); await accelerator.SynchronizeAsync(); double first = t.Elapsed.TotalMilliseconds, best = double.MaxValue;
                        t.Restart(); mm.Forward(xb.View, wb.View, ob.View, M, K, N, type); await accelerator.SynchronizeAsync(); int calls = (int)Math.Clamp(30 / t.Elapsed.TotalMilliseconds, 3, 40);
                        for (int r = 0; r < 4; r++) { t.Restart(); for (int i = 0; i < calls; i++) mm.Forward(xb.View, wb.View, ob.View, M, K, N, type); await accelerator.SynchronizeAsync(); best = Math.Min(best, t.Elapsed.TotalMilliseconds * 1000 / calls); }
                        if (before == 0) before = best; line += $" {mm.LastGemmKernel} {best:F0} us ({(double)M * K * N / best / 1e6:F2} T, {before / best:F2}x, first {first:F0} ms)";
                    }
                    Console.WriteLine(line);
                }
            }
        }
        finally { (FusedDequantMatMul.PromptDots, FusedDequantMatMul.PromptBytes, FusedDequantMatMul.RowGroupsTo) = saved; }
    });
}
