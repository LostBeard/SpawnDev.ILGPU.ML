using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>The values as ggml's q8_1 keeps them: 32 values share the step largest / 127.</summary>
    private static double[] RoundedAsGgmlDoes(float[] x)
    {
        var rounded = new double[x.Length];
        for (int b = 0; b < x.Length; b += 32) { float most = 0f; for (int i = b; i < b + 32; i++) most = MathF.Max(most, MathF.Abs(x[i])); float d = most / 127f; if (d > 0f) for (int i = b; i < b + 32; i++) { float t = x[i] / d; rounded[i] = (int)(t + (t >= 0f ? .5f : -.5f)) * (double)d; } }
        return rounded;
    }

    /// <summary>
    /// A prompt's rows times Q4_K with 8-bit inputs (<see cref="ProductRounding.LikeLlamaCpp"/>) against the same product in float64 with the inputs rounded as ggml's q8_1 rounds them (32 values share the step largest / 127): so it rounds what llama.cpp rounds and
    /// next to nothing else. Rows that do not fill the last tile, odd numbers of 256-weight blocks, blocks of zeros, a row of zeros, a row past fp16's range, values a thousand times their neighbours, whole tiles and tiles cut anywhere over K.
    /// And who takes it: the default where it is faster, never with <see cref="ProductRounding.Exact"/>, whose results stay within 1E-4.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> Gemm_Rows8_RoundsAsGgmlDoes() => await Rows8RoundsAsGgmlDoes(GGMLType.Q4_K);

    /// <summary>The same for Q5_K, whose fifth bits lie apart (<see cref="FusedDequantMatMul.Rows8OfQ5K"/>).</summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> Gemm_Rows8OfQ5K_RoundsAsGgmlDoes() => await Rows8RoundsAsGgmlDoes(GGMLType.Q5_K);

    /// <summary>A prompt's rows times Q5_K with 8-bit inputs and the kernels it has without them, us a product with everything around it (<see cref="FusedDequantMatMul.Rows8OfQ5KFaster"/>).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Benchmark_Rows8OfQ5K() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); bool? saved = FusedDequantMatMul.Rows8OfQ5K; var said = new List<string>();
        try
        {
            foreach (var (K, N) in new[] { (1024, 6144), (1024, 2048), (2048, 1024), (1024, 1024), (2560, 2560), (4096, 4096), (4096, 1024) })
            {
                var rng = new Random(3); int rowBytes = RowBytes(GGMLType.Q5_K, K); var one = MakeBlocks(GGMLType.Q5_K, K, rng); var raw = new byte[N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes);
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(Enumerable.Range(0, 1024 * K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray()); using var ob = accelerator.Allocate1D<float>(1024 * N);
                foreach (int M in new[] { 128, 256, 512, 1024 })
                {
                    var best = new[] { double.MaxValue, double.MaxValue }; string other = "";
                    for (int turn = 0; turn < 6; turn++) for (int way = 0; way < 2; way++)
                    {
                        FusedDequantMatMul.Rows8OfQ5K = way == 1; void Run() => mm.Forward(xb.View.SubView(0, M * K), wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q5_K);
                        Run(); await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 40; i++) Run(); await accelerator.SynchronizeAsync(); best[way] = Math.Min(best[way], t.Elapsed.TotalMilliseconds * 25); if (way == 0) other = mm.LastGemmKernel;
                    }
                    said.Add($"{M} x {K} -> {N} {best[0]:F0} / {best[1]:F0}"); Console.WriteLine($"[Rows8OfQ5K] {said[^1]} us, {best[1] / best[0]:F2}, without: {other}");
                }
            }
        }
        finally { FusedDequantMatMul.Rows8OfQ5K = saved; }
        return string.Join("; ", said);
    });

    /// <summary>A prompt's rows times Q6_K with 8-bit inputs and the kernels it has without them, us a product with everything around it (<see cref="FusedDequantMatMul.Rows8OfQ6KFaster"/>).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Benchmark_Rows8OfQ6K() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); bool? saved = FusedDequantMatMul.Rows8OfQ6K; var said = new List<string>();
        try
        {
            foreach (var (K, N) in new[] { (9216, 3072), (14336, 4096), (9728, 2560), (8192, 3072), (2560, 2560), (4096, 1024), (3072, 1024), (1024, 1024) })
            {
                var rng = new Random(3); int rowBytes = RowBytes(GGMLType.Q6_K, K); var one = MakeBlocks(GGMLType.Q6_K, K, rng); var raw = new byte[N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes);
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(Enumerable.Range(0, 1024 * K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray()); using var ob = accelerator.Allocate1D<float>(1024 * N);
                foreach (int M in new[] { 128, 256, 512, 1024 })
                {
                    var best = new[] { double.MaxValue, double.MaxValue }; string other = "";
                    for (int turn = 0; turn < 6; turn++) for (int way = 0; way < 2; way++)
                    {
                        FusedDequantMatMul.Rows8OfQ6K = way == 1; void Run() => mm.Forward(xb.View.SubView(0, M * K), wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q6_K);
                        Run(); await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 40; i++) Run(); await accelerator.SynchronizeAsync(); best[way] = Math.Min(best[way], t.Elapsed.TotalMilliseconds * 25); if (way == 0) other = mm.LastGemmKernel;
                    }
                    said.Add($"{M} x {K} -> {N} {best[0]:F0} / {best[1]:F0}"); Console.WriteLine($"[Rows8OfQ6K] {said[^1]} us, {best[1] / best[0]:F2}, without: {other}");
                }
            }
        }
        finally { FusedDequantMatMul.Rows8OfQ6K = saved; }
        return string.Join("; ", said);
    });

    /// <summary>Short prompts, the matrices of Qwen3 4B: Q4_K and Q6_K with 8-bit inputs and the kernels they have without them, us a product with everything around it (<see cref="FusedDequantMatMul.Rows8Faster"/>, <see cref="FusedDequantMatMul.Rows8OfQ6KFaster"/>).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Benchmark_Rows8OfShortPrompts() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.Rows8, FusedDequantMatMul.Rows8OfQ6K); var said = new List<string>();
        try
        {
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q6_K }) foreach (var (K, N) in new[] { (2560, 9728), (9728, 2560), (2560, 4096), (4096, 2560), (2560, 1024), (14336, 4096) })
            {
                var rng = new Random(3); int rowBytes = RowBytes(type, K); var one = MakeBlocks(type, K, rng); var raw = new byte[N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes);
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(Enumerable.Range(0, 128 * K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray()); using var ob = accelerator.Allocate1D<float>(128 * N);
                foreach (int M in new[] { 16, 24, 32, 40, 48, 64, 96, 128 })
                {
                    var best = new[] { double.MaxValue, double.MaxValue }; var ran = new string[2];
                    for (int turn = 0; turn < 5; turn++) for (int way = 0; way < 2; way++)
                    {
                        FusedDequantMatMul.Rows8 = FusedDequantMatMul.Rows8OfQ6K = way == 1; void Run() => mm.Forward(xb.View.SubView(0, M * K), wb.View, ob.View.SubView(0, M * N), M, K, N, type);
                        Run(); ran[way] = mm.LastGemmKernel; await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 40; i++) Run(); await accelerator.SynchronizeAsync(); best[way] = Math.Min(best[way], t.Elapsed.TotalMilliseconds * 25);
                    }
                    said.Add($"{type} {M} x {K} -> {N} {best[0]:F0} / {best[1]:F0}" + (M is 16 or 64 ? $" ({ran[0]})" : ""));
                }
            }
        }
        finally { (FusedDequantMatMul.Rows8, FusedDequantMatMul.Rows8OfQ6K) = saved; }
        return string.Join("; ", said);
    });

    /// <summary>The norm that rounds its rows for the product behind it (<see cref="FusedDequantMatMul.TryAddNormRounded"/>) has the bits of the two launches, in the sum, the norm and the product: prompts of every kind of tile, with rows of zeros and very large and small ones.
    /// The rounded rows are good for one product of that input, and for none when the norm runs without them.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Gemm_Rows8_RoundedWithTheNorm_HasTheSameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); using var norm = new NormalizationKernels(accelerator); var saved = (FusedDequantMatMul.Rows8, FusedDequantMatMul.RoundAhead); var rng = new Random(31);
        try
        {
            FusedDequantMatMul.Rows8 = true;
            foreach (var (M, K, N) in new[] { (13, 2560, 512), (16, 4096, 256), (24, 2560, 512), (40, 1024, 384), (64, 2048, 256), (65, 2560, 256), (128, 1024, 512), (200, 4096, 256) })
            {
                int rowBytes = RowBytes(GGMLType.Q4_K, K); var one = MakeBlocks(GGMLType.Q4_K, K, rng); var raw = new byte[(long)N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); for (int i = 0; i < raw.Length; i += 7) if (i % 144 is > 16) raw[i] = (byte)rng.Next(256);
                float[] Rows() => Enumerable.Range(0, M * K).Select(i => (i / K) switch { 1 => 0f, 2 => 1e6f, 3 => 1e-4f, _ => 1f } * (rng.NextSingle() * 2 - 1)).ToArray();
                using var w = accelerator.Allocate1D(raw); using var a = accelerator.Allocate1D(Rows()); using var b = accelerator.Allocate1D(Rows()); using var g = accelerator.Allocate1D(Enumerable.Range(0, K).Select(_ => rng.NextSingle() + .5f).ToArray());
                async Task<float[][]> Both(bool ahead)
                {
                    using var sum = accelerator.Allocate1D<float>(M * K); using var normed = accelerator.Allocate1D<float>(M * K); using var o = accelerator.Allocate1D<float>(M * N); using var again = accelerator.Allocate1D<float>(M * N); FusedDequantMatMul.RoundAhead = ahead;
                    if (mm.TryAddNormRounded(norm, a.View, b.View, sum.View, normed.View, g.View, M, K, N, 1e-6f) != ahead) throw new Exception($"{M} x {K}: rounded ahead is not {ahead}");
                    if (!ahead && !norm.AddRMSNormFused(a.View, b.View, sum.View, normed.View, g.View, M, K, 1e-6f, 1)) throw new Exception("no joint norm");
                    long before = mm.RoundedAheadUsed; mm.Forward(normed.View, w.View, o.View, M, K, N, GGMLType.Q4_K); if (!mm.LastGemmKernel.StartsWith("mma-s8-q4k")) throw new Exception($"ran {mm.LastGemmKernel}"); if (mm.RoundedAheadUsed - before != (ahead ? 1 : 0)) throw new Exception($"{M} x {K}, {ahead}: used {mm.RoundedAheadUsed - before} times");
                    mm.Forward(normed.View, w.View, again.View, M, K, N, GGMLType.Q4_K); if (mm.RoundedAheadUsed - before != (ahead ? 1 : 0)) throw new Exception("used a second time");
                    await accelerator.SynchronizeAsync(); return new[] { await sum.CopyToHostAsync<float>(0, M * K), await normed.CopyToHostAsync<float>(0, M * K), await o.CopyToHostAsync<float>(0, M * N), await again.CopyToHostAsync<float>(0, M * N) };
                }
                var two = await Both(false); var joint = await Both(true); if (two[2].All(v => v == 0f)) throw new Exception("only zeros");
                for (int part = 0; part < 4; part++) for (int i = 0; i < two[part].Length; i++) if (BitConverter.SingleToInt32Bits(two[part][i]) != BitConverter.SingleToInt32Bits(joint[part][i])) throw new Exception($"{M} x {K} -> {N}, {new[] { "sum", "norm", "product", "product once more" }[part]}[{i}]: {joint[part][i]:R}, in two launches {two[part][i]:R}");
                // another input in the meantime: the rounded rows are not its own
                using var s2 = accelerator.Allocate1D<float>(M * K); using var n2 = accelerator.Allocate1D<float>(M * K); using var o2 = accelerator.Allocate1D<float>(M * N); mm.TryAddNormRounded(norm, a.View, b.View, s2.View, n2.View, g.View, M, K, N, 1e-6f); long used = mm.RoundedAheadUsed;
                mm.Forward(a.View, w.View, o2.View, M, K, N, GGMLType.Q4_K); mm.ForgetRounded(); mm.Forward(n2.View, w.View, o2.View, M, K, N, GGMLType.Q4_K); if (mm.RoundedAheadUsed != used) throw new Exception("rows of another input, or forgotten ones, were used");
            }
        }
        finally { (FusedDequantMatMul.Rows8, FusedDequantMatMul.RoundAhead) = saved; }
    });

    /// <summary>
    /// The products of a layer of Qwen3 4B for short prompts as a model meets them: each matrix comes from the card's memory. The matrices are taken in turns from 120 MB, more than the L2 cache of any card we have (36 MB on an RTX 4070); one matrix over and over is read from
    /// that cache, which hid that a prompt of 16 to 32 rows waits for memory. us a product with its rounding: one row (what the reading alone takes), the kernels without 8-bit inputs, those with them and cut into other numbers of groups.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Benchmark_ShortPromptsFromMemory() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.Rows8, FusedDequantMatMul.Rows8OfQ6K, FusedDequantMatMul.ProductGroups); var said = new List<string>(); string? sizes = Environment.GetEnvironmentVariable("ROWS8_SIZES"), rowCounts = Environment.GetEnvironmentVariable("ROWS8_ROWS"), groupCounts = Environment.GetEnvironmentVariable("ROWS8_GROUPS");      // "Q4_K:4096:4096 Q4_K:2560:9728:gated", "16 24", "46 92"
        int[] Numbers(string? text, params int[] otherwise) => text?.Split(' ').Select(int.Parse).ToArray() ?? otherwise; var counts = Numbers(groupCounts, 46, 92, 184);
        try
        {
            foreach (var (type, K, N, gated) in sizes?.Split(' ').Select(s => s.Split(':')).Select(s => (Enum.Parse<GGMLType>(s[0]), int.Parse(s[1]), int.Parse(s[2]), s.Length > 3)).ToArray() ?? new[] { (GGMLType.Q4_K, 2560, 9728, true), (GGMLType.Q4_K, 9728, 2560, false), (GGMLType.Q6_K, 9728, 2560, false), (GGMLType.Q4_K, 2560, 6144, false), (GGMLType.Q4_K, 4096, 2560, false), (GGMLType.Q4_K, 4096, 14336, true), (GGMLType.Q4_K, 14336, 4096, false), (GGMLType.Q6_K, 14336, 4096, false), (GGMLType.Q4_K, 3072, 9216, true), (GGMLType.Q6_K, 9216, 3072, false) })
            {
                var rng = new Random(3); int rowBytes = RowBytes(type, K); long size = ((long)N * rowBytes + 255) / 256 * 256; int copies = Environment.GetEnvironmentVariable("ROWS8_COPIES") is { } c0 ? int.Parse(c0) : Math.Max(4, (int)(120_000_000 / size) & ~1); var one = MakeBlocks(type, K, rng); var raw = new byte[size]; for (int n = 0; n < N; n++) Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes);
                using var wb = accelerator.Allocate1D<byte>(size * copies + 256); for (int c = 0; c < copies; c++) wb.View.SubView(size * c, size).CopyFromCPU(raw); using var xb = accelerator.Allocate1D(Enumerable.Range(0, 128 * K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray()); using var ob = accelerator.Allocate1D<float>(128 * N); int next = 0;
                foreach (int M in Numbers(rowCounts, 1, 16, 24, 32, 40, 64, 128))
                {
                    var x = xb.View.SubView(0, M * K); var o = ob.View.SubView(0, M * N); var ways = new List<(string Name, bool Eight, int? Groups)> { ("", false, null) }; if (M > 1) { ways.Add(("8 bits", true, null)); foreach (int g in counts) ways.Add(($"{g}", true, g)); } var best = Enumerable.Repeat(double.MaxValue, ways.Count).ToArray(); var ran = new string[2];
                    ArrayView1D<byte, Stride1D.Dense> Matrix() => wb.View.SubView(size * (next++ % copies), (long)N * rowBytes);
                    void Run() { if (!gated) mm.Forward(x, Matrix(), o, M, K, N, type); else if (!mm.ForwardGated(x, Matrix(), Matrix(), type, o, M, K, N, GateKind.Silu)) { mm.Forward(x, Matrix(), o, M, K, N, type); mm.Forward(x, Matrix(), o, M, K, N, type); } }
                    for (int turn = 0; turn < 4; turn++) for (int way = 0; way < ways.Count; way++)
                    {
                        FusedDequantMatMul.Rows8 = FusedDequantMatMul.Rows8OfQ6K = ways[way].Eight; FusedDequantMatMul.ProductGroups = ways[way].Groups; Run(); if (way < 2) ran[way] = mm.LastGemmKernel;
                        await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 40; i++) Run(); await accelerator.SynchronizeAsync(); best[way] = Math.Min(best[way], t.Elapsed.TotalMilliseconds * 25);
                    }
                    said.Add($"{type} {M} x {K} -> {N}{(gated ? " gated" : "")}: " + string.Join(", ", ways.Select((w, i) => $"{w.Name} {best[i]:F0}".Trim())) + (M > 1 ? $" ({ran[0]}, {ran[1]})" : $" ({size * (gated ? 2 : 1) / best[0] / 1000:F0} GB/s)"));
                }
            }
        }
        finally { (FusedDequantMatMul.Rows8, FusedDequantMatMul.Rows8OfQ6K, FusedDequantMatMul.ProductGroups) = saved; }
        return string.Join("; ", said);
    });

    /// <summary>The same rounding for Q6_K as it lies in the file, a scale for 16 weights (<see cref="FusedDequantMatMul.Rows8OfQ6K"/>).</summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> Gemm_Rows8OfQ6K_RoundsAsGgmlDoes() => await Rows8RoundsAsGgmlDoes(GGMLType.Q6_K);

    /// <summary>
    /// The same with blocks whose weights have no minimum: that term is a product in fp16 (1.9E-4 of the sizes), behind which a tensor sum moved by one cannot be seen. Without it the kernels are exact to 1E-6.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> Gemm_Rows8_WithoutMinima_IsExact() => await Rows8RoundsAsGgmlDoes(GGMLType.Q4_K, minima: false);

    /// <summary>Q5_K without minima.</summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> Gemm_Rows8OfQ5K_WithoutMinima_IsExact() => await Rows8RoundsAsGgmlDoes(GGMLType.Q5_K, minima: false);

    private async Task<string> Rows8RoundsAsGgmlDoes(GGMLType type, bool minima = true) => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.Rounding, FusedDequantMatMul.Rows8, FusedDequantMatMul.Act16, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups); bool five = type == GGMLType.Q5_K, six = type == GGMLType.Q6_K; bool? of5 = FusedDequantMatMul.Rows8OfQ5K, of6 = FusedDequantMatMul.Rows8OfQ6K, fewWas = FusedDequantMatMul.Few, restWas = FusedDequantMatMul.RestApart; string name = six ? "mma-s8-q6k-rows" : five ? "mma-s8-q5k-rows" : "mma-s8-q4k-rows"; double worst = 0, least = double.MaxValue; var ran = new SortedSet<string>();
        try
        {
            foreach (var (M, K, N) in new[] { (9, 512, 128), (16, 1280, 2100), (23, 1280, 300), (32, 3072, 1000), (40, 3072, 4096), (57, 1536, 300), (64, 1280, 2100), (65, 256, 200), (128, 768, 1024), (133, 1280, 131), (200, 2560, 1000), (300, 1536, 2100), (256, 3072, 4096) })
            {
                if (five && M <= 64) continue;
                var rng = new Random(M + K + N); int rowBytes = RowBytes(type, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); if (!minima) for (int at = 0; at < one.Length; at += one.Length / (K / 256)) one[at + 2] = one[at + 3] = 0; Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); }
                var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = i / K == 5 ? 0f : (float)(rng.NextDouble() * 2 - .8) * (i % K / 32 % 7 == 3 ? 0f : i % 611 == 0 ? 1000f : i % 5 == 0 ? 1e-3f : 1f) * (i / K == M / 2 ? 400000f : i / K == 7 ? 1e-6f : 1f);
                var rounded = RoundedAsGgmlDoes(x);
                var want = new double[M * N]; var size = new double[M * N]; var exact = new double[M * N];
                Parallel.For(0, M, m => { for (int n = 0; n < N; n++) { double s = 0, e = 0, a = 0, b = 0; var w = rows[n]; for (int k = 0; k < K; k++) { double p = rounded[m * K + k], q = w[k]; s += p * q; e += x[m * K + k] * q; a += p * p; b += q * q; } want[m * N + n] = s; exact[m * N + n] = e; size[m * N + n] = Math.Sqrt(a * b); } });
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(M * N + 8);
                async Task<double> Off(double[] truth, bool eight)
                {
                    ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray()); mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, M * N + 8);
                    if (mm.LastGemmKernel.StartsWith(name) != eight) throw new Exception($"{M} x {K} -> {N}: ran {mm.LastGemmKernel}"); double most = 0;
                    for (int i = 0; i < truth.Length; i++)
                    {
                        double off = size[i] > 0 ? Math.Abs(got[i] - truth[i]) / size[i] : Math.Abs(got[i]); if (!(off < (!eight ? six ? 1e-3 : 4e-4 : minima && !six ? 4e-4 : 1e-6))) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}, {FusedDequantMatMul.ProductGroups} parts, row {i / N}, output {i % N}: {got[i]:G7}, float64 {truth[i]:G7}, off by {off:E1}"); most = Math.Max(most, off);
                    }
                    for (int i = truth.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}: wrote behind its outputs"); return most;
                }
                FusedDequantMatMul.Act16 = true; if (six) FusedDequantMatMul.Rows8OfQ6K = true; else if (five) FusedDequantMatMul.Rows8OfQ5K = true; else FusedDequantMatMul.Rows8 = true;
                FusedDequantMatMul.RestApart = false;
                foreach (var (groups, few) in new (int?, bool)[] { (null, true), (null, false), (3, false), (5, false), (7, false), (11, false) })
                {
                    FusedDequantMatMul.Few = few; if (few && !(!five && FusedDequantMatMul.FewServes(type, M, K, N))) continue;
                    (FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups) = (groups != null, groups); worst = Math.Max(worst, await Off(want, true)); ran.Add(mm.LastGemmKernel); if (few != mm.LastGemmKernel.Contains("-few")) throw new Exception($"{M} x {K} -> {N}, few {few}: ran {mm.LastGemmKernel}");
                }
                (FusedDequantMatMul.RestApart, FusedDequantMatMul.Few, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups) = (null, null, true, null);      // the rows behind the last whole tile on the kernels for few rows
                if (!five && M > 64) { worst = Math.Max(worst, await Off(want, true)); bool apart = mm.LastGemmKernel.Contains(" + "); if (apart != M is 65 or 133 or 300) throw new Exception($"{M} x {K} -> {N}: ran {mm.LastGemmKernel}"); if (apart) ran.Add("a rest apart"); }
                double rounds = 0; for (int i = 0; i < want.Length; i++) if (size[i] > 0) rounds = Math.Max(rounds, Math.Abs(want[i] - exact[i]) / size[i]); least = Math.Min(least, rounds);      // what the rounding itself does: much more than the kernel may be off
                (FusedDequantMatMul.Rows8, FusedDequantMatMul.Act16, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups) = (null, null, true, null); FusedDequantMatMul.Rows8OfQ5K = null; FusedDequantMatMul.Rows8OfQ6K = null; FusedDequantMatMul.Few = null;
                FusedDequantMatMul.Rounding = ProductRounding.LikeLlamaCpp; bool faster = six ? FusedDequantMatMul.Rows8OfQ6KFaster(M, K, N) : five ? FusedDequantMatMul.Rows8OfQ5KFaster(M, K, N) : FusedDequantMatMul.Rows8Faster(M, K, N); faster |= !five && FusedDequantMatMul.FewServes(type, M, K, N); mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type);
                if (mm.LastGemmKernel.StartsWith(name) != faster) throw new Exception($"{M} x {K} -> {N}, by default: ran {mm.LastGemmKernel}"); if (faster) ran.Add(M <= 64 ? "by default for few rows" : "by default");
                FusedDequantMatMul.Rounding = ProductRounding.Exact; await Off(exact, false);
            }
        }
        finally { FusedDequantMatMul.Rows8OfQ5K = of5; FusedDequantMatMul.Rows8OfQ6K = of6; FusedDequantMatMul.Few = fewWas; FusedDequantMatMul.RestApart = restWas; (FusedDequantMatMul.Rounding, FusedDequantMatMul.Rows8, FusedDequantMatMul.Act16, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups) = saved; }
        if (ran.Count != (five ? 3 : six ? 16 : 18)) throw new Exception($"only these ran: {string.Join(", ", ran)}"); if (least < 2 * worst) throw new Exception($"the rounding of the inputs ({least:E1}) is not told apart from the kernel's own ({worst:E1})");
        return $"off by {worst:E1} of |row| |matrix row| at most, the inputs' rounding itself {least:E1} or more; {string.Join(", ", ran)}";
    });

    /// <summary>The weights of one matrix row as <see cref="FusedDequantMatMul.Rows8Of8"/> writes them out: as they are, only of Q6_K's two groups of 16 the one with the smaller scale in quarters of the other's step, halves away from zero.</summary>
    private static double[] WeightsOfRows8Of8(GGMLType type, byte[] one, float[] row)
    {
        var kept = Array.ConvertAll(row, v => (double)v); if (type != GGMLType.Q6_K) return kept;
        for (int b = 0; b < row.Length / 32; b++)
        {
            int at = b / 8 * 210; sbyte s0 = (sbyte)one[at + 192 + b % 8 * 2], s1 = (sbyte)one[at + 193 + b % 8 * 2]; int big = Math.Abs((int)s0) >= Math.Abs((int)s1) ? s0 : s1; double d = (double)BitConverter.ToHalf(one, at + 208);
            for (int k = b * 32; k < b * 32 + 32; k++) { int own = k % 32 < 16 ? s0 : s1; if (d == 0 || own == 0) { kept[k] = 0; continue; } kept[k] = Math.Min((double)Math.Round(4m * (int)Math.Round(row[k] / (d * own)) * own / big, MidpointRounding.AwayFromZero), 127) * d * big / 4; }
        }
        return kept;
    }

    /// <summary>
    /// A prompt's rows with 8-bit inputs times Q6_K, Q8_0 and Q4_0 written out as int8 (<see cref="FusedDequantMatMul.Rows8Of8"/>) against the same product in float64: inputs rounded as ggml's q8_1 rounds them, Q8_0's and Q4_0's weights as they are, of Q6_K's two
    /// groups of 16 the one with the smaller scale in quarters of the other's step. Tiles of 64 and 128 rows, whole and cut over K, columns that fill no tile, a row of zeros, a row past fp16's range, blocks of zeros.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> Gemm_Rows8Of8_MatchesFloat64() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.Rows8Of8, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.Rounding); double worst = 0, ofWeights = 0, ofInputs = 0; int byDefault = 0; var ran = new SortedSet<string>();
        try
        {
            foreach (var asked in new[] { GGMLType.Q6_K, GGMLType.Q8_0, GGMLType.Q8_0G, GGMLType.Q4_0 })
                foreach (var (M, K, N) in new[] { (9, 512, 128), (64, 1280, 1003), (133, 1280, 131), (300, 1536, 1100), (350, 2560, 1600) })
                {
                    var type = asked == GGMLType.Q8_0G ? GGMLType.Q8_0 : asked; var rng = new Random(M + K + N); int rowBytes = RowBytes(type, K); var raw = new byte[N * rowBytes]; var rows = new float[N][]; var kept = new double[N][];
                    for (int n = 0; n < N; n++)
                    {
                        var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); kept[n] = WeightsOfRows8Of8(type, one, rows[n]);
                    }
                    var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = i / K == 5 ? 0f : (float)(rng.NextDouble() * 2 - .8) * (i % K / 32 % 7 == 3 ? 0f : i % 611 == 0 ? 30f : 1f) * (i / K == M / 2 ? 400000f : 1f); var rounded = RoundedAsGgmlDoes(x);
                    var want = new double[M * N]; var size = new double[M * N]; var noWeights = new double[M * N]; var exact = new double[M * N];
                    Parallel.For(0, M, m => { for (int n = 0; n < N; n++) { double s = 0, w0 = 0, e = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = rounded[m * K + k], q = kept[n][k], w = rows[n][k], v = x[m * K + k]; s += p * q; w0 += p * w; e += v * w; a += v * v; b += w * w; } want[m * N + n] = s; noWeights[m * N + n] = w0; exact[m * N + n] = e; size[m * N + n] = Math.Sqrt(a * b); } });
                    for (int i = 0; i < want.Length; i++) if (size[i] > 0) { ofWeights = Math.Max(ofWeights, Math.Abs(want[i] - noWeights[i]) / size[i]); ofInputs = Math.Max(ofInputs, Math.Abs(noWeights[i] - exact[i]) / size[i]); }
                    using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(M * N + 8); FusedDequantMatMul.Rows8Of8 = true; if (asked != type) { type = asked; mm.RepackQ8_0Grouped(wb.View, (long)N * K / 256); }
                    foreach (int? groups in new int?[] { null, 3, 7 })
                    {
                        (FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups) = (groups != null, groups); ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray());
                        mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, M * N + 8);
                        if (!mm.LastGemmKernel.StartsWith("mma-s8-w8-rows")) throw new Exception($"{type} {M} x {K} -> {N}: ran {mm.LastGemmKernel}"); ran.Add(mm.LastGemmKernel);
                        for (int i = 0; i < want.Length; i++)
                        {
                            double off = size[i] > 0 ? Math.Abs(got[i] - want[i]) / size[i] : Math.Abs(got[i]); if (!(off < 2e-6)) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}, {groups} parts, row {i / N}, output {i % N}: {got[i]:G7}, float64 {want[i]:G7}, off by {off:E1}"); worst = Math.Max(worst, off);
                        }
                        for (int i = want.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}: wrote behind its outputs");
                    }
                    // who takes it by itself: the default where it is faster (here the 350 rows), the exact way never
                    (FusedDequantMatMul.Rows8Of8, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups) = (null, true, null);
                    foreach (var rounding in new[] { ProductRounding.LikeLlamaCpp, ProductRounding.Exact })
                    {
                        FusedDequantMatMul.Rounding = rounding; mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, type); bool took = mm.LastGemmKernel.StartsWith("mma-s8-w8-rows"), should = rounding == ProductRounding.LikeLlamaCpp && M == 350;
                        if (took != should) throw new Exception($"{type} {M} x {K} -> {N}, {rounding}: ran {mm.LastGemmKernel}"); if (took) byDefault++;
                    }
                }
            // sizes of real models, only which kernel: long prompts through the layers of a 4B model take it, few rows do not
            foreach (var (M, K, N, want) in new[] { (1024, 9728, 2560, true), (512, 2560, 1024, true), (400, 2560, 2560, true), (256, 2560, 2560, false), (128, 9728, 2560, false), (256, 9728, 2560, false) }) if (FusedDequantMatMul.Rows8Of8Faster(M, K, N) != want) throw new Exception($"{M} x {K} -> {N}: the rule says {!want}");
        }
        finally { (FusedDequantMatMul.Rows8Of8, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.Rounding) = saved; }
        if (byDefault != 4) throw new Exception($"taken by default {byDefault} times"); if (ran.Count != 16) throw new Exception($"only these ran: {string.Join(", ", ran)}");
        return $"off by {worst:E1} of |row| |matrix row| at most; the rounding of the inputs {ofInputs:E1}, that of Q6_K's weights {ofWeights:E1} at most; {string.Join(", ", ran)}";
    });
}
