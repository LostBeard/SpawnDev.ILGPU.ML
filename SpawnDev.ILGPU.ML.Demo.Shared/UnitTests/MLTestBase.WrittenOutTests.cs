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
    /// A prompt's rows times matrices of every weight type that is written out as fp16 for the tensor cores (FusedDequantMatMul.TryWrittenOut), and of Q8_0 and Q4_0 in widths that are no multiple of 256 (960, 1152, 576), against float64, with
    /// today's kernels and Turing's: they are taken, right, and write nothing behind their outputs. An output's error is a part of |row| |matrix row|. The same for the kernels with sums in fp16 (HalfSums), which scale every row:
    /// there one row is 20,000 times as large, one a millionth, and one all zeros.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemm_WrittenOut_EveryType_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_75+");
        using var mm = new FusedDequantMatMul(accelerator); bool saved = FusedDequantMatMul.ForceSm75Mma; int savedHalf = FusedDequantMatMul.HalfSums; int? savedInside = FusedDequantMatMul.Packed16; var worst = new double[3]; int runs = 0;
        try
        {
            FusedDequantMatMul.Packed16 = 0;
            var cases = QuadTypes.Concat(new[] { GGMLType.Q5_K, GGMLType.MXFP4, GGMLType.IQ4_NL }).Select(t => (Type: t, K: 768)).Concat(new[] { GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q5_0, GGMLType.Q4_1 }.SelectMany(t => new[] { 960, 576 }, (t, k) => (Type: t, K: k))).Append((Type: GGMLType.Q8_0, K: 1152)).Distinct().ToArray();
            foreach (var (type, K) in cases)
            {
                const int N = 130; var rng = new Random((int)type * 7 + K); int rowBytes = RowBytes(type, K); var raw = MakeBlocks(type, N * K, rng); var weights = ReferenceDequant(type, raw, N * K);
                using var wb = AllocatePadded(accelerator, raw);
                foreach (int half in new[] { 0, 1, 2 })
                foreach (int M in half == 2 ? new[] { 9, 300 } : new[] { 9, 140 })
                {
                    FusedDequantMatMul.HalfSums = half;
                    var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1); if (half > 0) for (int k = 0; k < K; k++) { x[k] *= 20000; x[K + k] *= 1e-6f; x[2 * K + k] = 0; }
                    using var xb = accelerator.Allocate1D(x);
                    foreach (bool turing in CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true })
                    {
                        FusedDequantMatMul.ForceSm75Mma = turing; using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, M * N + 8).ToArray());
                        mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); await accelerator.SynchronizeAsync(); string what = $"{type}, {M} x {K} -> {N} ({mm.LastGemmKernel})";
                        if (!mm.LastGemmKernel.StartsWith("mma-") || !mm.LastGemmKernel.Contains("-written") || mm.LastGemmKernel.Contains("-sm75") != turing || mm.LastGemmKernel.Contains("-half") != (half > 0)) throw new Exception($"{what}: not the written-out product");
                        var got = await ob.CopyToHostAsync<float>(0, M * N + 8);
                        for (int m = 0; m < M; m++)
                            for (int n = 0; n < N; n++)
                            {
                                double s = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = x[m * K + k], q = weights[n * K + k]; s += p * q; a += p * p; b += q * q; }
                                double off = Math.Abs(got[m * N + n] - s) / Math.Max(Math.Sqrt(a * b), 1e-9); if (!(off < 1e-3)) throw new Exception($"{what}: row {m}, output {n} = {got[m * N + n]:G9}, expected {s:G9}, off by {off:E1}"); worst[half] = Math.Max(worst[half], off);
                            }
                        for (int i = M * N; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{what}: wrote behind its outputs"); runs++;
                    }
                }
            }
        }
        finally { FusedDequantMatMul.ForceSm75Mma = saved; FusedDequantMatMul.HalfSums = savedHalf; FusedDequantMatMul.Packed16 = savedInside; }
        Console.WriteLine($"[WrittenOut] {runs} products, off by {worst[0]:E1} of |row| |matrix row| at most; sums in fp16 {worst[1]:E1} and {worst[2]:E1}");
    });

    /// <summary>
    /// How a product's tiles are shared out, for an RTX 2060's 34 cores: rows that outgrow its cache are gone through in step (as many parts for every tile, Gemma 3's 10240 -> 2560 in five as it was measured fastest), others are cut
    /// wherever that fills the cores; and always a whole number of groups for each tile down, no more than there are steps.
    /// </summary>
    [TestMethod]
    public async Task SharedGroups_InStepOrAnywhere() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("a rule for CUDA's tensor cores; no kernel runs here"); await Task.CompletedTask;
        int wide = FusedDequantMatMul.SharedGroups(2, 20, 320, 34, FusedDequantMatMul.Tiles128, inStep: true), narrow = FusedDequantMatMul.SharedGroups(2, 20, 64, 34, FusedDequantMatMul.Tiles128);
        if (wide != 200 || narrow != 68) throw new Exception($"10240 -> 2560 in {wide} groups (200 wanted), 2048 -> 2560 in {narrow} (68 wanted)");
        foreach (var costs in new[] { FusedDequantMatMul.Tiles128, FusedDequantMatMul.Tiles32, FusedDequantMatMul.Tiles128Of16Bits, FusedDequantMatMul.Tiles32Of16Bits })
            foreach (int cores in new[] { 14, 34, 46 }) foreach (int down in new[] { 1, 2, 3, 8 }) foreach (int across in new[] { 1, 2, 8, 20, 97 }) foreach (int steps in new[] { 1, 4, 30, 320 }) foreach (bool inStep in new[] { false, true })
            {
                int groups = FusedDequantMatMul.SharedGroups(down, across, steps, cores, costs, inStep); string what = $"{down} x {across} tiles, {steps} steps, {cores} cores, in step: {inStep}: {groups} groups";
                if (groups < 1 || groups % down != 0 || groups > (long)down * across * steps) throw new Exception(what); if (inStep && groups % (down * across) != 0) throw new Exception($"{what}, not the same number for every tile");
            }
    });

    /// <summary>Q6_K for a prompt with the tensor cores' sums in fp16 over 32 products (FusedDequantMatMul.Rows16Half, off by default): off by less than 1E-3 of the largest output from the exact sums, whole tiles and shared ones, also in a row past fp16's range.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> Gemm_Q6KRowsHalf_CloseToTheExactSums() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("this kernel runs on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.Packed16, FusedDequantMatMul.Packed16SmallTiles, FusedDequantMatMul.Rows16, FusedDequantMatMul.Rows16Half, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.KqSplitK); var report = new List<string>();
        try
        {
            foreach (var (M, K, N) in new[] { (70, 256, 130), (140, 768, 257), (300, 1280, 70) })
            {
                var rng = new Random(K); using var wb = AllocatePadded(accelerator, MakeBlocks(GGMLType.Q6_K, N * K, rng)); using var xb = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(i => (float)(rng.NextDouble() * 2 - 1) * (i / K == 5 ? 200000f : 1f)).ToArray());
                async Task<float[]> Run(bool half, int? groups)
                {
                    (FusedDequantMatMul.Packed16, FusedDequantMatMul.Packed16SmallTiles, FusedDequantMatMul.Rows16, FusedDequantMatMul.Rows16Half, FusedDequantMatMul.ProductGroups) = (1, 0, true, half, groups); FusedDequantMatMul.EvenTiles = FusedDequantMatMul.KqSplitK = groups != null; using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, M * N + 8).ToArray());
                    mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q6_K); await accelerator.SynchronizeAsync(); if (!mm.LastGemmKernel.StartsWith("mma-packed16-Q6_K-rows") || mm.LastGemmKernel.Contains("-half") != half || mm.LastGemmKernel.Contains("-shared") != (groups != null)) throw new Exception($"ran {mm.LastGemmKernel}");
                    var got = await ob.CopyToHostAsync<float>(0, M * N + 8); for (int i = M * N; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{mm.LastGemmKernel}: wrote behind its outputs"); return got;
                }
                var want = await Run(false, null); double worst = 0; bool same = true;
                foreach (int? groups in new int?[] { null, 7 })
                {
                    var got = await Run(true, groups);
                    for (int r = 0; r < M; r++)
                    {
                        float top = want.AsSpan(r * N, N).ToArray().Max(MathF.Abs);
                        for (int i = r * N; i < r * N + N; i++) { double off = Math.Abs(got[i] - want[i]) / top; if (!(off < 1e-3)) throw new Exception($"{M} x {K} -> {N}, row {r}, output {i % N}: {got[i]:G7}, with exact sums {want[i]:G7}"); worst = Math.Max(worst, off); same &= got[i] == want[i]; }
                    }
                }
                if (same) throw new Exception("the same numbers: these were not sums in fp16"); report.Add($"{M} x {K} -> {N} {worst:E1}");
            }
        }
        finally { (FusedDequantMatMul.Packed16, FusedDequantMatMul.Packed16SmallTiles, FusedDequantMatMul.Rows16, FusedDequantMatMul.Rows16Half, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.KqSplitK) = saved; }
        return string.Join("; ", report);
    });

    /// <summary>
    /// A prompt's rows times packed weights that are unpacked inside the cores (MmaPacked): the bits of the product with all weights written out as fp16 first, with sums in fp32 and in fp16, for rows and outputs that fill their tiles and
    /// that do not, and nothing written behind the outputs. A small grid cut over K adds its slices up in another order: close to the same.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Gemm_Packed16_HasTheBitsOfTheWrittenOutWeights() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("these kernels run on CUDA sm_75+");
        using var mm = new FusedDequantMatMul(accelerator); int? savedSmall = FusedDequantMatMul.Packed16SmallTiles; bool savedRows = FusedDequantMatMul.Rows16; var saved = (FusedDequantMatMul.Packed16, FusedDequantMatMul.HalfSums, FusedDequantMatMul.Act16, FusedDequantMatMul.MmaScratchMinRows, FusedDequantMatMul.KqSplitK, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ForceSm75Mma, FusedDequantMatMul.TokenRows); double worst = 0; int runs = 0;
        try
        {
            FusedDequantMatMul.Act16 = false; FusedDequantMatMul.MmaScratchMinRows = 1;
            foreach (bool turing in CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true })
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q6_K, GGMLType.Q5_K, GGMLType.Q8_0, GGMLType.Q8_0G, GGMLType.Q4_0 })
                foreach (var (M, K, N) in new[] { (9, 256, 130), (128, 512, 128), (140, 768, 257), (300, 1280, 70), (9, 2048, 3) })
                {
                    FusedDequantMatMul.ForceSm75Mma = turing;
                    var rng = new Random((int)type * 7 + K); using var wb = AllocatePadded(accelerator, MakeBlocks(type == GGMLType.Q8_0G ? GGMLType.Q8_0 : type, N * K, rng)); if (type == GGMLType.Q8_0G) mm.RepackQ8_0Grouped(wb.View, N * K / 256); using var xb = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray());
                    foreach (int form in new[] { 1, 2 })
                    foreach (int smallTo in new[] { 0, int.MaxValue })      // tiles of 128 rows, then of 32
                    foreach (bool fragments in type == GGMLType.Q6_K && form == 1 && smallTo == 0 && !turing ? new[] { true, false } : new[] { true })      // Q6_K has two kernels with 128 rows
                    {
                        async Task<float[]> Run(int packed, bool cut)
                        {
                            FusedDequantMatMul.Packed16 = packed; FusedDequantMatMul.Rows16 = fragments; FusedDequantMatMul.Packed16SmallTiles = smallTo; FusedDequantMatMul.HalfSums = form - 1; FusedDequantMatMul.KqSplitK = FusedDequantMatMul.EvenTiles = cut; using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, M * N + 8).ToArray());
                            mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); await accelerator.SynchronizeAsync(); string ran = mm.LastGemmKernel ?? "";
                            if (ran.Contains("-packed16") != (packed > 0) || packed > 0 && ran.Contains("-m32") != (smallTo > 0) || packed == 0 && !ran.Contains("-scratch") && !ran.Contains("-written") || ran.Contains("-half") != (form == 2) || ran.Contains("-sm75") != turing || ran.Contains("-shared") != cut || ran.Contains("Q6_K-rows") != (packed == 1 && type == GGMLType.Q6_K && fragments && smallTo == 0 && !turing)) throw new Exception($"{type}, {M} x {K} -> {N}: ran {ran}");
                            var got = await ob.CopyToHostAsync<float>(0, M * N + 8); for (int i = M * N; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{type}, {M} x {K} -> {N} ({ran}): wrote behind its outputs"); runs++; return got;
                        }
                        var want = await Run(0, false); var inside = await Run(form, false); float top = want.Take(M * N).Max(MathF.Abs); if (!(top > 0)) throw new Exception("only zeros");
                        for (int i = 0; i < M * N; i++)
                        {
                            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(inside[i])) throw new Exception($"{type}, {M} x {K} -> {N}, form {form}: row {i / N}, output {i % N} is {inside[i]:R}, with the weights written out {want[i]:R}");
                        }
                        // the work of all tiles in equal parts for some number of groups: fewer than tiles, more, several to a tile, one that does all (the numbers of tiles are left out: that is the way above)
                        foreach (int groups in new[] { 5, 7, 31, 61 })
                        {
                            FusedDequantMatMul.ProductGroups = groups; float[] shared; try { shared = await Run(form, true); } finally { FusedDequantMatMul.ProductGroups = null; }
                            for (int i = 0; i < M * N; i++)
                            {
                                double off = Math.Abs(shared[i] - want[i]) / top; worst = Math.Max(worst, off); if (!(off < 1e-5)) throw new Exception($"{type}, {M} x {K} -> {N}, form {form}, shared by {groups} groups: row {i / N}, output {i % N} is {shared[i]:R}, whole {want[i]:R}");
                            }
                        }
                    }
                }
            // by default Q8_0 as the batch engine keeps it goes the way of Q8_0 (it did not know these kernels up to 5.8.89-local.6: Qwen3 1.7B read 3,600 tokens a second there and 4,300 on the Generator)
            foreach (bool turing in CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true })
                foreach (int M in new[] { 20, 48, 256 })
                {
                    const int K = 1024, N = 512; (FusedDequantMatMul.Packed16, FusedDequantMatMul.HalfSums, FusedDequantMatMul.MmaScratchMinRows, FusedDequantMatMul.Packed16SmallTiles, FusedDequantMatMul.ForceSm75Mma) = (null, 0, null, null, turing); var names = new List<string>();
                    foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q8_0G })
                    {
                        using var wb = AllocatePadded(accelerator, MakeBlocks(GGMLType.Q8_0, N * K, new Random(5))); if (type == GGMLType.Q8_0G) mm.RepackQ8_0Grouped(wb.View, N * K / 256); using var xb = accelerator.Allocate1D<float>(M * K); xb.MemSetToZero(); using var ob = accelerator.Allocate1D<float>(M * N);
                        mm.Forward(xb.View, wb.View, ob.View, M, K, N, type); await accelerator.SynchronizeAsync(); names.Add((mm.LastGemmKernel ?? "").Replace("Q8_0G", "Q8_0"));
                    }
                    if (names[0] != names[1] || !names[0].Contains("-packed16")) throw new Exception($"{M} rows: Q8_0 ran {names[0]}, regrouped {names[1]}");
                }
        }
        finally { FusedDequantMatMul.Rows16 = savedRows; FusedDequantMatMul.Packed16SmallTiles = savedSmall; (FusedDequantMatMul.Packed16, FusedDequantMatMul.HalfSums, FusedDequantMatMul.Act16, FusedDequantMatMul.MmaScratchMinRows, FusedDequantMatMul.KqSplitK, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ForceSm75Mma, FusedDequantMatMul.TokenRows) = saved; }
        Console.WriteLine($"[Packed16] {runs} products with the bits of the written-out weights; shared by other numbers of groups {worst:E1} of the largest output away");
    });
}
