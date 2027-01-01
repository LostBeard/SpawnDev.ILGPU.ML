using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// GGUF quantization correctness suite. THE ORACLE IS THE GGML SPEC: the test-local
/// reference decoders below are line-for-line ports of ggml-quants.c dequantize_row_*
/// (fetched verbatim 2026-06-11; see the seven P1 DevComms thread). Synthetic blocks are
/// encoded in the REAL GGUF byte layout - never in "whatever the kernel reads" order;
/// the previous version of this file encoded test data in the GPU kernel's own
/// (incorrect, interleaved) nibble order, so kernel and test were consistently wrong
/// together while every real GGUF file decoded as garbage.
///
/// Layers locked here:
///  1. GGUFModel CPU dequant == ggml reference, for ALL TEN quantized types.
///  2. FusedDequantMatMul GPU == reference-dequant + CPU matmul, per fused type.
///  3. FusedDequantGather GPU == reference rows, per fused type.
///  4. MatMulOperator routing carries the GGMLType (and refuses to guess without one).
///  5. GGUFGraphBuilder declares orientation/typing/tied-head per the contracts.
/// </summary>
public abstract partial class MLTestBase
{
    // ═════════════════════════════════════════════════════════════════════
    //  1. CPU dequant family lock - every type GGUFModel claims to support
    // ═════════════════════════════════════════════════════════════════════

    [TestMethod]
    public async Task GGUFDequant_CPU_MatchesGgmlReference_AllTypes() => await RunTest(async accelerator =>
    {
        // 512 elements = 16 legacy blocks or 2 K-quant super-blocks.
        var types = new[]
        {
            GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.Q5_1, GGMLType.Q8_0,
            GGMLType.Q2_K, GGMLType.Q3_K, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K,
            GGMLType.MXFP4, GGMLType.IQ4_NL,
        };
        foreach (var type in types)
        {
            const int elements = 512;
            var bytes = MakeBlocks(type, elements, new Random(7 + (int)type));
            var model = new GGUFModel
            {
                RawData = bytes,
                DataStartOffset = 0,
                Tensors = new[] { new GGUFTensorInfo { Name = "t", Dimensions = new long[] { elements }, Type = type, DataOffset = 0 } },
            };
            var got = model.GetTensorFloat32(model.Tensors[0])
                ?? throw new Exception($"{type}: GetTensorFloat32 returned null");
            var want = ReferenceDequant(type, bytes, elements);
            for (int i = 0; i < elements; i++)
                if (MathF.Abs(got[i] - want[i]) > 1e-6f)
                    throw new Exception(
                        $"{type}: CPU dequant diverges from the ggml reference at element {i}: " +
                        $"got {got[i]}, want {want[i]} (first divergence shown).");
        }
        Console.WriteLine($"[GGUFDequant] CPU dequant matches the ggml reference for all {types.Length} types");
    });

    // ═════════════════════════════════════════════════════════════════════
    //  2. Fused dequant MatMul GPU oracle - per fused type
    // ═════════════════════════════════════════════════════════════════════

    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_Q4_0() => await FusedMatMulOracle(GGMLType.Q4_0);
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_Q4_1() => await FusedMatMulOracle(GGMLType.Q4_1);
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_Q5_0() => await FusedMatMulOracle(GGMLType.Q5_0);
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_Q8_0() => await FusedMatMulOracle(GGMLType.Q8_0);
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_Q4_K() => await FusedMatMulOracle(GGMLType.Q4_K);
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_Q6_K() => await FusedMatMulOracle(GGMLType.Q6_K);
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_MXFP4() => await FusedMatMulOracle(GGMLType.MXFP4);
    // IQ4_NL: Qwen4's token_embd and per-layer n-gram table (ggml's non-linear 4-bit levels on Q4_0's block layout)
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_IQ4_NL() => await FusedMatMulOracle(GGMLType.IQ4_NL);
    [TestMethod]
    public async Task FusedDequantMatMul_MatchesOracle_Q5_K() => await FusedMatMulOracle(GGMLType.Q5_K);
    [TestMethod]
    public async Task FusedDequantMatMul_MultiRow_MatchesOracle_IQ4_NL() => await MultiRowMatMulOracle(GGMLType.IQ4_NL, 40);
    [TestMethod]
    public async Task FusedDequantMatMul_MultiRow_MatchesOracle_Q5_K() => await MultiRowMatMulOracle(GGMLType.Q5_K, 40);
    [TestMethod]
    public async Task FusedDequantMatMul_RegBlocked_MatchesOracle_IQ4_NL() => await MultiRowMatMulOracle(GGMLType.IQ4_NL, 80);
    [TestMethod]
    public async Task FusedDequantMatMul_RegBlocked_MatchesOracle_Q5_K() => await MultiRowMatMulOracle(GGMLType.Q5_K, 80);

    /// <summary>
    /// One MoE expert as Qwen4's expert store runs it: gate / up 2048 -> 512 and down 512 -> 2048, for one token, a few and more than a GEMM tile, on the default
    /// kernels, with the weights at a 256-byte aligned offset inside a bigger buffer of other bytes. Q4_K, Q5_K and Q6_K are what its files mix. The error is
    /// measured against the sum of |terms| (every eighth output and the last, so the host oracle stays cheap in a browser).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedDequantMatMul_ExpertShapes_AtAnOffset_MatchOracle() => await RunTest(async accelerator =>
    {
        using var _fp32 = PinFp32Rows();      // inputs rounded to 16 bits have tests of their own, at their accuracy
        using var fused = new FusedDequantMatMul(accelerator);
        // The CPU backend emulates 64- and 256-thread groups: at the full sizes this took minutes on 8 threads and starved the lanes beside it (2026-12-21).
        // There: an eighth of the outputs and no 70-row case (TiledGemm_AllTypes covers that kernel); row lengths, types and offset stay.
        bool cpu = accelerator.AcceleratorType == AcceleratorType.CPU;
        var rowCounts = cpu ? new[] { 1, 5 } : new[] { 1, 5, 70 };
        var report = new List<string>();
        foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K })
            foreach (var (K, N) in cpu ? new[] { (2048, 64), (512, 256) } : new[] { (2048, 512), (512, 2048) })
            {
                const int offset = 768;
                // CUDA runs Q4_K / Q6_K on the tensor cores, whose weights are rounded to f16 (the bound of MmaKQuantGemmTests); every other route is fp32 (measured 1.3e-7)
                var rng = new Random(300 + (int)type + K);
                int rowBytes = RowBytes(type, K);
                var weights = MakeBlocks(type, N * K, rng);
                var pool = new byte[offset + weights.Length + 1024];
                rng.NextBytes(pool);
                weights.CopyTo(pool, offset);
                var columns = Enumerable.Range(0, N).Where(n => n % 8 == 0 || n == N - 1).ToArray();
                var rows = columns.Select(n => ReferenceDequant(type, weights.AsSpan(n * rowBytes, rowBytes).ToArray(), K)).ToArray();
                using var weightBuf = AllocatePadded(accelerator, pool);
                foreach (int M in rowCounts)
                {
                    double bound = accelerator.AcceleratorType == AcceleratorType.Cuda && (type != GGMLType.Q5_K || M > FusedDequantMatMul.RowsMax) ? 2e-3 : 1e-6;      // tensor cores with 16-bit floats; Q5_K has them for a prompt
                    var input = RandomFloats(M * K, seed: 310 + M);
                    using var inputBuf = accelerator.Allocate1D(input); using var outBuf = accelerator.Allocate1D<float>(M * N);
                    fused.Forward(inputBuf.View, weightBuf.View.SubView(offset, weights.Length), outBuf.View, M, K, N, type);
                    await accelerator.SynchronizeAsync();
                    var got = await outBuf.CopyToHostAsync<float>(0, M * N);
                    double worst = 0;
                    for (int m = 0; m < M; m++)
                        for (int c = 0; c < columns.Length; c++)
                        {
                            double sum = 0, abs = 0;
                            for (int k = 0; k < K; k++) { double v = (double)input[m * K + k] * rows[c][k]; sum += v; abs += Math.Abs(v); }
                            double err = Math.Abs(got[m * N + columns[c]] - sum) / abs;
                            if (!(err <= bound)) throw new Exception($"{type} {K} -> {N}, M = {M}: output [{m}, {columns[c]}] is {got[m * N + columns[c]]}, the reference gives {sum} ({err:E2} of the sum of |terms|)");
                            worst = Math.Max(worst, err);
                        }
                    report.Add($"{type} {K}->{N} M={M} {worst:E1}");
                }
            }
        Console.WriteLine("[ExpertShapes] " + string.Join(", ", report));
    });

    /// <summary>
    /// The rows of several experts in one launch (<see cref="FusedDequantMatMul.ForwardExpertRows"/>), called directly for each of the plan's three matrices: every
    /// supported type, on the tensor cores both generations. The tensor cores round the rows and the unpacked weights to 16 bits, and so does the reference; with the
    /// rows given exactly nothing else can round differently, so the limit needs no allowance (MoE_PromptRows_QuantizedExperts_MatchReference, where the activations come
    /// from the device, needs one). An expert has more rows than a tile, one a single row, one none; the outputs do not fill the last tile; the values around
    /// the output must stay as they were.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedDequantMatMul_ExpertRows_MatchOracle() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm || accelerator.MaxGroupSize.X < 256)
            throw new UnsupportedTestException("the grouped launch needs shared memory and groups of 256 threads");
        bool sm80 = CudaCaps.TensorCores(accelerator), cores = sm80 || CudaCaps.TuringTensorCores(accelerator), forceSaved = FusedDequantMatMul.ForceSm75Mma;
        const int N = 136, Experts = 4, Matrices = 3 * Experts, Before = 7, Ints = FusedDequantMatMul.ExpertTileInts;
        const float Untouched = -777f;
        static int Slot(int posAt, int expert) => (posAt * Experts + expert) * 7 % Matrices;      // the matrices lie in the buffer in no useful order
        var report = new List<string>();
        try
        {
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.MXFP4, GGMLType.IQ4_NL }.Concat(QuadTypes))
            {
                bool mma = cores;
                int K = mma ? 512 : 256;
                var rng = new Random(1200 + (int)type);
                long matrix = (long)RowBytes(type, K) * N;
                var blocks = MakeBlocks(type, Matrices * N * K, rng);
                var file = new byte[16 + blocks.Length]; blocks.CopyTo(file, 16);                 // the first matrix does not start at 0
                float Round(float v) => mma ? (float)(System.Half)v : v;
                var w = ReferenceDequant(type, blocks, Matrices * N * K).Select(Round).ToArray();
                using var wBuf = AllocatePadded(accelerator, file);
                // without tensor cores the kernels with 4 x 8 outputs a thread and those before them
                foreach (var (turing, tiles8) in mma ? sm80 ? new[] { (false, 0), (true, 0) } : new[] { (true, 0) } : new[] { (!sm80, 0), (!sm80, 4) })
                {
                    using var _old = PinOldTiles(); FusedDequantMatMul.PromptTiles = tiles8; FusedDequantMatMul.ForceSm75Mma = turing;
                    using var mm = new FusedDequantMatMul(accelerator);
                    int tile = mm.ExpertTileRows(type, K);
                    if (tile <= 0) throw new Exception($"{type}: no grouped launch here");
                    var rowsOf = new[] { tile + 3, 1, 0, 9 };
                    var expertOf = Enumerable.Range(0, Experts).SelectMany(e => Enumerable.Repeat(e, rowsOf[e])).ToArray();
                    int M = expertOf.Length;
                    var plan = Enumerable.Repeat(-1, Ints).ToList();                              // the plan does not start at 0 either
                    for (int e = 0, first = 0; e < Experts; first += rowsOf[e++])
                        for (int r = 0; r < rowsOf[e]; r += tile)
                        {
                            for (int p = 0; p < 3; p++) plan.Add((int)((16 + Slot(p, e) * matrix) / FusedDequantMatMul.ExpertUnit));
                            plan.Add(first + r); plan.Add(Math.Min(tile, rowsOf[e] - r));
                        }
                    int tiles = plan.Count / Ints - 1;
                    var x = Enumerable.Range(0, 4 + M * K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
                    var blank = Enumerable.Repeat(Untouched, Before + (M + 1) * N).ToArray();
                    using var xBuf = accelerator.Allocate1D(x); using var planBuf = accelerator.Allocate1D(plan.ToArray()); using var outBuf = accelerator.Allocate1D<float>(blank.Length);
                    double worst = 0;
                    for (int posAt = 0; posAt < 3; posAt++)
                    {
                        outBuf.View.CopyFromCPU(blank);
                        mm.ForwardExpertRows(xBuf.View.SubView(4, (long)M * K), wBuf.View, outBuf.View.SubView(Before, (long)M * N), planBuf.View.SubView(Ints, tiles * Ints), posAt, tiles, K, N, type);
                        await accelerator.SynchronizeAsync();
                        var got = await outBuf.CopyToHostAsync<float>(0, blank.Length);
                        string what = $"{type}, matrix {posAt} ({mm.LastGemmKernel})", wanted = mma ? $"experts-mma-{type}{(turing ? "-sm75" : "")}" : tiles8 > 0 ? $"experts-tiles-{type}" : $"experts-tiled-{type}";
                        if (mm.LastGemmKernel != wanted) throw new Exception($"{what}: expected {wanted}");
                        for (int i = 0; i < got.Length; i++)
                            if ((i < Before || i >= Before + M * N) && got[i] != Untouched) throw new Exception($"{what}: wrote {got[i]:G7} at {i - Before}, outside the output of {M} x {N}");
                        for (int m = 0; m < M; m++)
                        {
                            int at = Slot(posAt, expertOf[m]) * N * K;
                            for (int n = 0; n < N; n++)
                            {
                                double sum = 0, abs = 0;
                                for (int k = 0; k < K; k++) { double v = (double)Round(x[4 + m * K + k]) * w[at + n * K + k]; sum += v; abs += Math.Abs(v); }
                                double err = Math.Abs(got[Before + m * N + n] - sum) / abs;
                                if (!(err <= 1e-5)) throw new Exception($"{what}: row {m} (expert {expertOf[m]}), output {n} is {got[Before + m * N + n]:G7}, the reference gives {sum:G7} ({err:E2} of the sum of |terms|)");
                                worst = Math.Max(worst, err);
                            }
                        }
                    }
                    report.Add($"{mm.LastGemmKernel} {worst:E1}");
                }
            }
        }
        finally { FusedDequantMatMul.ForceSm75Mma = forceSaved; }
        Console.WriteLine("[ExpertRows] " + string.Join(", ", report));
    });

    /// <summary>
    /// The experts of IQ3_XXS, IQ3_S and IQ4_XS unpacked 16 weights at a time as pairs of 16-bit floats (<see cref="FusedDequantMatMul.ExpertHalves"/>) against four at a time through 32-bit floats: the same bits, on the kernels of both
    /// generations of tensor cores, with random blocks, scales from the smallest 16-bit floats to large ones among them, and matrices that begin at an odd and at an even block.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedDequantMatMul_ExpertHalves_SameBits() => await RunTest(async accelerator =>
    {
        bool sm80 = CudaCaps.TensorCores(accelerator);
        if (!sm80 && !CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("needs CUDA with tensor cores");
        bool turingWas = FusedDequantMatMul.ForceSm75Mma, halvesWas = FusedDequantMatMul.ExpertHalves; var report = new List<string>(); const int N = 256, Experts = 3, Rows = 20;
        try
        {
            using var mm = new FusedDequantMatMul(accelerator);
            foreach (var (type, blockBytes) in new[] { (GGMLType.IQ3_XXS, 98), (GGMLType.IQ3_S, 110), (GGMLType.IQ4_XS, 136) })
                foreach (int K in new[] { 256, 512, 2048 })
                {
                    var rng = new Random(77 + K + (int)type); long matrix = (long)N * K / 256 * blockBytes, step = (matrix + 15) / 16 * 16; var raw = new byte[step * Experts]; rng.NextBytes(raw);
                    // d is a 16-bit float at the start of a block: all below 8, the subnormal ones too, both signs: times 127 * 32 they stay finite
                    for (int e = 0; e < Experts; e++) for (long b = e * step; b + blockBytes <= e * step + matrix; b += blockBytes) raw[b + 1] = (byte)(rng.Next(18) << 2 | rng.Next(4) | rng.Next(2) << 7);
                    var plan = Enumerable.Range(0, Experts).SelectMany(e => new[] { (int)(e * step / FusedDequantMatMul.ExpertUnit), 0, 0, e * Rows, Rows }).ToArray();
                    // one row of each expert is a unit vector in turn, so single weights show, the others are random
                    var x = new float[Experts * Rows * K]; for (int m = 0; m < Experts * Rows; m++) { if (m % 2 == 0) x[m * K + rng.Next(K)] = 1f; else for (int k = 0; k < K; k++) x[m * K + k] = rng.NextSingle() - 0.5f; }
                    using var w = accelerator.Allocate1D(raw); using var p = accelerator.Allocate1D(plan); using var input = accelerator.Allocate1D(x); using var output = accelerator.Allocate1D<float>(Experts * Rows * N);
                    foreach (bool turing in sm80 ? new[] { false, true } : new[] { true })
                    {
                        FusedDequantMatMul.ForceSm75Mma = turing; var got = new float[2][];
                        foreach (bool halves in new[] { false, true })
                        {
                            FusedDequantMatMul.ExpertHalves = halves; output.MemSetToZero(); mm.ForwardExpertRows(input.View, w.View, output.View, p.View, 0, Experts, K, N, type);
                            await accelerator.SynchronizeAsync(); got[halves ? 1 : 0] = await output.CopyToHostAsync<float>(0, output.Length);
                        }
                        int zeros = got[0].Count(v => v == 0f), wild = got[0].Count(v => !float.IsFinite(v));
                        if (zeros > got[0].Length / 10 || wild > got[0].Length / 10) throw new Exception($"{type} {K}: {zeros} zeros and {wild} values that are no numbers among {got[0].Length}: nothing to compare");
                        for (int i = 0; i < got[0].Length; i++)
                            if (BitConverter.SingleToInt32Bits(got[0][i]) != BitConverter.SingleToInt32Bits(got[1][i])) throw new Exception($"{type} {K} -> {N}{(turing ? ", Turing" : "")}: row {i / N}, output {i % N} is {got[1][i]:G9} with 16 weights at a time, {got[0][i]:G9} with four");
                        report.Add($"{type} {K}{(turing ? " Turing" : "")}: {got[0].Length} outputs");
                    }
                }
        }
        finally { FusedDequantMatMul.ForceSm75Mma = turingWas; FusedDequantMatMul.ExpertHalves = halvesWas; }
        Console.WriteLine("[ExpertHalves] the same bits: " + string.Join(", ", report));
    });

    /// <summary>
    /// One row times a matrix on the kernel whose group is laid out by the matrix's shape (<see cref="FusedDequantMatMul.ShapedRows"/>), against the reference:
    /// rows of 4, 8, 32 and 128 units, output counts that fill the last group and that leave sets of it empty, and the matrix at an offset in its buffer.
    /// WebGL and Wasm keep their own kernels; the numbers must hold there too.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedDequantMatMul_ShapedRows_MatchOracle() => await RunTest(async accelerator =>
    {
        bool? saved = FusedDequantMatMul.ShapedRows; bool runs = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm); bool? even = FusedDequantMatMul.EvenRows;
        using var fused = new FusedDequantMatMul(accelerator);
        var report = new List<string>();
        try
        {
            FusedDequantMatMul.ShapedRows = true;
            foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K })
                foreach (var (K, N, full) in new[] { (256, 128, false), (512, 68, false), (2048, 132, false), (8192, 20, false), (1536, 1028, true), (2560, 1036, true) })
                {
                    FusedDequantMatMul.EvenRows = full;      // a thread a unit where a row does not divide into 32 lanes
                    if (full && accelerator.MaxGroupSize.X >= 256 && type != GGMLType.Q6_K && FusedDequantMatMul.ShapeOf(type, K, N, 256) != (K / 64, 4)) throw new Exception($"{type} {K} -> {N}: a group is {FusedDequantMatMul.ShapeOf(type, K, N, 256)}");
                    const int offset = 784, xAt = 12;        // 16-byte aligned, but not on WebGPU's 256-byte binding grid
                    var rng = new Random(700 + (int)type + K);
                    int rowBytes = RowBytes(type, K);
                    var weights = MakeBlocks(type, N * K, rng);
                    var pool = new byte[offset + weights.Length + 1024];
                    rng.NextBytes(pool);
                    weights.CopyTo(pool, offset);
                    float[] stored = RandomFloats(xAt + K, seed: 710 + K), input = stored[xAt..];
                    using var weightBuf = AllocatePadded(accelerator, pool); using var inputBuf = accelerator.Allocate1D(stored); using var outBuf = accelerator.Allocate1D<float>(N + 16);
                    outBuf.View.CopyFromCPU(Enumerable.Repeat(-7f, N + 16).ToArray());
                    fused.Forward(inputBuf.View.SubView(xAt, K), weightBuf.View.SubView(offset, weights.Length), outBuf.View, 1, K, N, type);
                    var (lanes, sets) = FusedDequantMatMul.ShapeOf(type, K, N, accelerator.MaxGroupSize.X);
                    if (runs && fused.LastRowsKernel != $"shaped-{type}-{lanes}x{sets}") throw new Exception($"{type} {K} -> {N}: ran {fused.LastRowsKernel}, expected {lanes} lanes x {sets} sets");
                    await accelerator.SynchronizeAsync();
                    var got = await outBuf.CopyToHostAsync<float>(0, N + 16);
                    double worst = 0;
                    for (int n = 0; n < N; n++)
                    {
                        if (n >= 8 && n < N - 8 && n % 5 != 0) continue;         // the first and last rows, and every fifth between them
                        var row = ReferenceDequant(type, weights.AsSpan(n * rowBytes, rowBytes).ToArray(), K);
                        double sum = 0, abs = 0;
                        for (int k = 0; k < K; k++) { double v = (double)input[k] * row[k]; sum += v; abs += Math.Abs(v); }
                        double err = Math.Abs(got[n] - sum) / abs;
                        if (!(err <= 1e-6)) throw new Exception($"{type} {K} -> {N} ({fused.LastRowsKernel}): output {n} is {got[n]}, the reference gives {sum} ({err:E2} of the sum of |terms|)");
                        worst = Math.Max(worst, err);
                    }
                    for (int n = N; n < N + 16; n++) if (got[n] != -7f) throw new Exception($"{type} {K} -> {N}: wrote past the last output ({n})");
                    report.Add($"{type} {K}->{N} {lanes}x{sets} {worst:E1}");
                }
        }
        finally { FusedDequantMatMul.ShapedRows = saved; FusedDequantMatMul.EvenRows = even; }
        Console.WriteLine("[ShapedRows] " + string.Join(", ", report));
    });

    /// <summary>One to eight rows times a dense fp32 matrix on the kernel for a token's row (<see cref="DenseRows"/>), against sums in double: few and many outputs, a last group that is not full, and several rows with the bits of each alone.</summary>
    [TestMethod(Timeout = 240000)]
    public async Task DenseRows_MatchTheReference() => await RunTest(async accelerator =>
    {
        bool? saved = DenseRows.Enabled; bool runs = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && accelerator.MaxGroupSize.X >= 128;
        try
        {
            DenseRows.Enabled = true; var dense = new DenseRows(accelerator);
            foreach (var (K, N) in new[] { (2560, 256), (256, 2560), (300, 132), (7, 20), (7, 600), (20, 1024), (64, 8192), (2048, 1), (2050, 3), (40, 8) })
            {
                float[] x = RandomFloats(8 * K, seed: 760 + K), w = RandomFloats(K * N, seed: 770 + N); using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var ob = accelerator.Allocate1D<float>(8 * N + 16);
                async Task<float[]> Run(int from, int M)
                {
                    ob.View.CopyFromCPU(Enumerable.Repeat(-7f, 8 * N + 16).ToArray()); bool ran = dense.TryRun(xb.View.SubView(from * K, M * K), wb.View, ob.View, M, K, N); if (ran != runs) throw new Exception($"{K} -> {N}: ran {ran}");
                    await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, 8 * N + 16); for (int i = M * N; ran && i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{K} -> {N}, {M} rows: wrote past the last output ({i})"); return got;
                }
                var all = await Run(0, 8); if (!runs) continue;
                foreach (var (from, M) in new[] { (0, 2), (1, 3), (3, 5), (1, 7) })
                {
                    var some = await Run(from, M); for (int i = 0; i < M * N; i++) if (BitConverter.SingleToInt32Bits(some[i]) != BitConverter.SingleToInt32Bits(all[from * N + i])) throw new Exception($"{K} -> {N}: output {i % N} of row {from + i / N} is {some[i]:G9} among {M} rows and {all[from * N + i]:G9} among eight");
                }
                for (int m = 0; m < 8; m++)
                {
                    var one = await Run(m, 1);
                    for (int n = 0; n < N; n++)
                    {
                        if (BitConverter.SingleToInt32Bits(one[n]) != BitConverter.SingleToInt32Bits(all[m * N + n])) throw new Exception($"{K} -> {N}: output {n} of row {m} is {all[m * N + n]:G9} beside others and {one[n]:G9} alone");
                        double sum = 0, abs = 0; for (int k = 0; k < K; k++) { double v = (double)x[m * K + k] * w[k * N + n]; sum += v; abs += Math.Abs(v); }
                        if (!(Math.Abs(one[n] - sum) <= 1e-6 * abs)) throw new Exception($"{K} -> {N}: output {n} of row {m} is {one[n]}, the reference gives {sum}");
                    }
                }
            }
        }
        finally { DenseRows.Enabled = saved; }
    });

    /// <summary>
    /// Two to eight rows times a Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K matrix on the shaped kernels: every row has the bits it has on the one-row kernel, for the same shapes (a group of several sets, one set over several warps, a last group
    /// that is not full), and nothing behind the last row is written. WebGL and Wasm: their own kernels, close to the one-row result.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedDequantMatMul_ShapedRows_SeveralRowsHaveTheBitsOfOne() => await RunTest(async accelerator =>
    {
        using var _fp32 = PinFp32Rows();
        bool? saved = FusedDequantMatMul.ShapedRows; bool runs = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
        using var fused = new FusedDequantMatMul(accelerator);
        try
        {
            FusedDequantMatMul.ShapedRows = true;
            foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K })
            foreach (var (K, N) in type == GGMLType.Q8_0 ? new[] { (256, 128), (512, 68), (2048, 132), (8192, 20) } : new[] { (256, 128), (2048, 132) })
            {
                const int offset = 784, most = FusedDequantMatMul.RowsMax;
                var weights = MakeBlocks(type, N * K, new Random(720 + K));
                var stored = new byte[offset + weights.Length + 1024]; weights.CopyTo(stored, offset);
                using var weightBuf = AllocatePadded(accelerator, stored); using var inputBuf = accelerator.Allocate1D(RandomFloats(most * K, seed: 730 + K));
                using var outBuf = accelerator.Allocate1D<float>(most * N + 16);
                var weight = weightBuf.View.SubView(offset, weights.Length);
                for (int m = 0; m < most; m++) fused.Forward(inputBuf.View.SubView(m * K, K), weight, outBuf.View.SubView(m * N, N), 1, K, N, type);
                await accelerator.SynchronizeAsync();
                var alone = await outBuf.CopyToHostAsync<float>(0, most * N);
                foreach (int M in type == GGMLType.Q8_0 ? new[] { 2, 3, 4, 5, 6, 7, 8 } : new[] { 2, 5 })
                {
                    outBuf.View.CopyFromCPU(Enumerable.Repeat(-7f, most * N + 16).ToArray());
                    fused.Forward(inputBuf.View.SubView(0, M * K), weight, outBuf.View, M, K, N, type);
                    if (runs && !fused.LastRowsKernel.StartsWith(type == GGMLType.Q8_0 ? "shaped-rows-Q8_0-" : $"shaped-{type}-")) throw new Exception($"{type}, {M} rows, {K} -> {N}: ran {fused.LastRowsKernel}");
                    await accelerator.SynchronizeAsync();
                    var got = await outBuf.CopyToHostAsync<float>(0, most * N + 16);
                    for (int i = 0; i < got.Length; i++)
                    {
                        float want = i < M * N ? alone[i] : -7f;
                        if (runs || i >= M * N ? BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want) : !(MathF.Abs(got[i] - want) <= 1e-4f * (1f + MathF.Abs(want))))
                            throw new Exception($"{type}, {M} rows, {K} -> {N} ({fused.LastRowsKernel}): value {i} (row {i / N}) is {got[i]:G9}, expected {want:G9}");
                    }
                }
            }
        }
        finally { FusedDequantMatMul.ShapedRows = saved; }
    });

    /// <summary>
    /// With <see cref="FusedDequantMatMul.EnableWebGPUGemv"/> on (what the AI Chat and Image Generation pages set) every fused type must still COMPILE and match the oracle at M = 1 (decode) and M = 5 (prefill):
    /// WebGPU rejects WGSL that puts a barrier under data-dependent control flow (found with Qwen3-4B Q4_K_M / Q4_0 in Chrome).
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedDequantMatMul_WebGpuGemvOn_AllTypes_CompileAndMatchOracle() => await RunTest(async accelerator =>
    {
        // the SIMT GEMM route (see PinSimtGemm): this test is not about the f16 tensor-core GEMM
        using var _simt = PinSimtGemm();
        bool saved = FusedDequantMatMul.EnableWebGPUGemv;
        try
        {
            FusedDequantMatMul.EnableWebGPUGemv = true;
            foreach (var type in new[] { GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.Q8_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.IQ4_NL }.Concat(QuadTypes))
                foreach (int M in new[] { 1, 5 })
                {
                    const int K = 512, N = 8;
                    var rng = new Random(900 + (int)type + M);
                    var input = new float[M * K];
                    for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);
                    int bytesPerRow = RowBytes(type, K);
                    var weightBytes = new byte[N * bytesPerRow];
                    var wRows = new float[N][];
                    for (int n = 0; n < N; n++)
                    {
                        var rowBytes = MakeBlocks(type, K, rng);
                        Buffer.BlockCopy(rowBytes, 0, weightBytes, n * bytesPerRow, bytesPerRow);
                        wRows[n] = ReferenceDequant(type, rowBytes, K);
                    }
                    var expected = new float[M * N];
                    for (int m = 0; m < M; m++)
                        for (int n = 0; n < N; n++)
                        {
                            float sum = 0f;
                            for (int k = 0; k < K; k++) sum += input[m * K + k] * wRows[n][k];
                            expected[m * N + n] = sum;
                        }
                    using var inputBuf = accelerator.Allocate1D(input);
                    using var weightBuf = AllocatePadded(accelerator, weightBytes);
                    using var outputBuf = accelerator.Allocate1D<float>(M * N);
                    using var fused = new FusedDequantMatMul(accelerator);
                    fused.Forward(inputBuf.View, weightBuf.View, outputBuf.View, M, K, N, type);
                    await accelerator.SynchronizeAsync();
                    var got = await outputBuf.CopyToHostAsync<float>(0, M * N);
                    AssertCloseQuant(got, expected, 2e-3f, $"WebGpuGemvOn {type} M={M}");
                }
        }
        finally { FusedDequantMatMul.EnableWebGPUGemv = saved; }
        Console.WriteLine("[FusedDequantMatMul] EnableWebGPUGemv on: Q4_0 Q4_1 Q5_0 Q8_0 Q4_K Q6_K at M=1 and M=5 match the oracle");
    });

    /// <summary>
    /// The per-type group GEMVs themselves (<see cref="FusedDequantMatMul.ForceGenericRows"/>: the default M = 1 route is ForwardRows, which reaches none of them).
    /// The Q4_K one barriers under `if (n &lt; N)` with N read from a view: WebGPU rejected it until SpawnDev.ILGPU 5.4.47, and ML kept it off WebGPU.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedDequantMatMul_GenericGemv_WebGpuGemvOn_CompilesAndMatchesOracle() => await RunTest(async accelerator =>
    {
        bool savedGemv = FusedDequantMatMul.EnableWebGPUGemv, savedRows = FusedDequantMatMul.ForceGenericRows;
        try
        {
            FusedDequantMatMul.EnableWebGPUGemv = true;
            FusedDequantMatMul.ForceGenericRows = true;
            foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.IQ4_NL })
            {
                const int K = 512, N = 70;   // N past one group and not a multiple of it
                var rng = new Random(1700 + (int)type);
                var input = new float[K];
                for (int i = 0; i < K; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);
                int bytesPerRow = RowBytes(type, K);
                var weightBytes = new byte[N * bytesPerRow];
                var expected = new float[N];
                for (int n = 0; n < N; n++)
                {
                    var rowBytes = MakeBlocks(type, K, rng);
                    Buffer.BlockCopy(rowBytes, 0, weightBytes, n * bytesPerRow, bytesPerRow);
                    var row = ReferenceDequant(type, rowBytes, K);
                    for (int k = 0; k < K; k++) expected[n] += input[k] * row[k];
                }
                using var inputBuf = accelerator.Allocate1D(input);
                using var weightBuf = AllocatePadded(accelerator, weightBytes);
                using var outputBuf = accelerator.Allocate1D<float>(N);
                using var fused = new FusedDequantMatMul(accelerator);
                fused.Forward(inputBuf.View, weightBuf.View, outputBuf.View, 1, K, N, type);
                await accelerator.SynchronizeAsync();
                AssertCloseQuant(await outputBuf.CopyToHostAsync<float>(0, N), expected, 2e-3f, $"GenericGemv {type}");
            }
        }
        finally { FusedDequantMatMul.EnableWebGPUGemv = savedGemv; FusedDequantMatMul.ForceGenericRows = savedRows; }
        Console.WriteLine("[FusedDequantMatMul] generic group GEMVs Q8_0 Q4_K Q6_K at M=1 match the oracle");
    });

    private async Task FusedMatMulOracle(GGMLType type) => await RunTest(async accelerator =>
    {
        // the SIMT GEMM route (see PinSimtGemm): this test is not about the f16 tensor-core GEMM
        using var _simt = PinSimtGemm();
        // K is a multiple of 256 so the same dims serve legacy and K-quant blocks.
        const int M = 2, K = 512, N = 3;
        var rng = new Random(42 + (int)type);

        var input = new float[M * K];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);

        // Weight = GGUF storage orientation: N rows, each a quantized run of K elements.
        int bytesPerRow = RowBytes(type, K);
        var weightBytes = new byte[N * bytesPerRow];
        var wRows = new float[N][];
        for (int n = 0; n < N; n++)
        {
            var rowBytes = MakeBlocks(type, K, rng);
            Buffer.BlockCopy(rowBytes, 0, weightBytes, n * bytesPerRow, bytesPerRow);
            wRows[n] = ReferenceDequant(type, rowBytes, K);
        }

        // Oracle: out[m,n] = sum_k input[m,k] * W[n,k] (the fused transposed-read contract).
        var expected = new float[M * N];
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++)
            {
                float sum = 0f;
                for (int k = 0; k < K; k++) sum += input[m * K + k] * wRows[n][k];
                expected[m * N + n] = sum;
            }

        using var inputBuf = accelerator.Allocate1D(input);
        using var weightBuf = AllocatePadded(accelerator, weightBytes);
        using var outputBuf = accelerator.Allocate1D<float>(M * N);

        using var fused = new FusedDequantMatMul(accelerator);
        // This test's purpose is the PER-ELEMENT M>1 kernel. Since EnableMultiRowGemm now defaults ON,
        // force it OFF here so M=2 Q4_K/Q6_K still exercise per-element (the multi-row/register-blocked paths
        // have their own oracle tests below). Other types (Q4_0/Q8_0/MXFP4) are per-element at M>1 regardless.
        bool saved = FusedDequantMatMul.EnableMultiRowGemm;
        try
        {
            FusedDequantMatMul.EnableMultiRowGemm = false;
            fused.Forward(inputBuf.View, weightBuf.View, outputBuf.View, M, K, N, type);
            await accelerator.SynchronizeAsync();
        }
        finally { FusedDequantMatMul.EnableMultiRowGemm = saved; }
        var gpuOut = await outputBuf.CopyToHostAsync<float>(0, M * N);

        AssertCloseQuant(gpuOut, expected, 2e-3f, $"FusedDequantMatMul[{type}]");
        Console.WriteLine($"[FusedDequantMatMul] {type}: GPU matches the ggml-reference oracle");
    });

    // EnableMultiRowGemm dequant GEMM oracle (the M>1 prefill paths). The plain FusedMatMulOracle above uses M=2
    // with MultiRowGemm OFF (per-element kernel), so it never exercises EITHER opt-in prefill path. Here we force
    // EnableMultiRowGemm and cover both: M=40 → groups of eight rows (9..63); M=80 → the register-blocked
    // tiled kernel (>=RB_TILE, group 256) with its metadata-cached B-tile load. Non-tile-aligned N=70/M force the
    // bounds/padding handling. On a backend whose max group-X < 256 (CPU) the M=80 case falls back to multi-row.
    // WebGL/WebGPU keep the per-element kernel. All must match the ggml-reference oracle.
    [TestMethod]
    public async Task FusedDequantMatMul_MultiRow_MatchesOracle_Q4_K() => await MultiRowMatMulOracle(GGMLType.Q4_K, 40);
    [TestMethod]
    public async Task FusedDequantMatMul_MultiRow_MatchesOracle_Q6_K() => await MultiRowMatMulOracle(GGMLType.Q6_K, 40);
    [TestMethod]
    public async Task FusedDequantMatMul_RegBlocked_MatchesOracle_Q4_K() => await MultiRowMatMulOracle(GGMLType.Q4_K, 80);
    [TestMethod]
    public async Task FusedDequantMatMul_RegBlocked_MatchesOracle_Q6_K() => await MultiRowMatMulOracle(GGMLType.Q6_K, 80);

    /// <summary>More rows than eight in groups of eight: every row with the bits its group gives alone, right by the reference, and nothing written behind the last one.</summary>
    [TestMethod]
    public async Task FusedDequantMatMul_RowGroups_MatchOracle_Q4_K() => await RowGroups(GGMLType.Q4_K);
    [TestMethod]
    public async Task FusedDequantMatMul_RowGroups_MatchOracle_Q6_K() => await RowGroups(GGMLType.Q6_K);
    [TestMethod]
    public async Task FusedDequantMatMul_RowGroups_MatchOracle_Q5_K() => await RowGroups(GGMLType.Q5_K);
    [TestMethod]
    public async Task FusedDequantMatMul_RowGroups_MatchOracle_Q8_0() => await RowGroups(GGMLType.Q8_0);

    private async Task RowGroups(GGMLType type) => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("these two have a kernel of their own for any number of rows");
        using var _simt = PinSimtGemm(); using var _old = PinOldTiles(); using var _fp32 = PinFp32Rows(); const int K = 512, N = 70, Most = 63; const float Untouched = -12345f; var rng = new Random(5 + (int)type); int rowBytes = RowBytes(type, K); var weights = new byte[N * rowBytes]; var rows = new float[N][];
        for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, weights, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); }
        var input = new float[Most * K]; for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() * 2 - 1; bool standard = accelerator.AcceleratorType != AcceleratorType.WebGPU && type is GGMLType.Q4_K or GGMLType.Q6_K;
        using var inputBuf = accelerator.Allocate1D(input); using var weightBuf = AllocatePadded(accelerator, weights); using var fused = new FusedDequantMatMul(accelerator); int? saved = FusedDequantMatMul.RowGroupsTo;
        try
        {
            int limit = accelerator.MaxGroupSize.X < 256 ? Most : accelerator is not global::ILGPU.Runtime.OpenCL.CLAccelerator card ? 20 : card.Vendor == global::ILGPU.Runtime.OpenCL.CLDeviceVendor.Intel ? Most : card.Vendor == global::ILGPU.Runtime.OpenCL.CLDeviceVendor.Nvidia ? 0 : 16;
            foreach (int M in new[] { 9, 16, 20, 21, Most })
            {
                var blank = Enumerable.Repeat(Untouched, M * N + 64).ToArray(); using var all = accelerator.Allocate1D(blank); using var alone = accelerator.Allocate1D(blank);
                if (standard)
                {
                    // without a number: groups as far as they were measured to be faster on such a device, the tiled product for more, where the device has groups of 256 threads
                    string expect = M <= limit ? "row-groups" : "tiled"; FusedDequantMatMul.RowGroupsTo = null;
                    fused.Forward(inputBuf.View.SubView(0, M * K), weightBuf.View, all.View.SubView(0, M * N), M, K, N, type); if (fused.LastGemmKernel != expect) throw new Exception($"{type}, {M} rows went to {fused.LastGemmKernel}, not to {expect}");
                }
                FusedDequantMatMul.RowGroupsTo = Most; fused.Forward(inputBuf.View.SubView(0, M * K), weightBuf.View, all.View.SubView(0, M * N), M, K, N, type); string route = fused.LastGemmKernel;
                for (int first = 0; first < M; first += 8) { int some = Math.Min(8, M - first); fused.ForwardRows(inputBuf.View.SubView(first * K, some * K), weightBuf.View, alone.View.SubView(first * N, some * N), some, K, N, type); }
                await accelerator.SynchronizeAsync(); var got = await all.CopyToHostAsync<float>(0, blank.Length); var want = await alone.CopyToHostAsync<float>(0, blank.Length);
                if (route != "row-groups") throw new Exception($"{type}, {M} rows went to {route}"); for (int i = 0; i < blank.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{type}, {M} rows: value {i} is {got[i]:R}, its group alone gives {want[i]:R}");
                var expected = new float[M * N]; for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) { float sum = 0; for (int k = 0; k < K; k++) sum += input[m * K + k] * rows[n][k]; expected[m * N + n] = sum; }
                AssertCloseQuant(got[..(M * N)], expected, 2e-3f, $"{type}, {M} rows in groups"); for (int i = M * N; i < got.Length; i++) if (got[i] != Untouched) throw new Exception($"{type}, {M} rows: value {i - M * N} behind the last row was written");
                FusedDequantMatMul.RowGroupsTo = 0; fused.Forward(inputBuf.View.SubView(0, M * K), weightBuf.View, all.View.SubView(0, M * N), M, K, N, type); if (fused.LastGemmKernel == "row-groups") throw new Exception("0 does not turn it off");
                await accelerator.SynchronizeAsync(); AssertCloseQuant((await all.CopyToHostAsync<float>(0, blank.Length))[..(M * N)], expected, 2e-3f, $"{type}, {M} rows without groups");
            }
        }
        finally { FusedDequantMatMul.RowGroupsTo = saved; }
    });

    /// <summary>Whole tiles and a few rows more: those go the way of a short prompt, because a tile takes as long for one row as for all of its rows. Right by the reference on both sides of the seam, nothing written behind the last row,
    /// and as many rows as a tile is faster for stay with the tiles.</summary>
    [TestMethod]
    public async Task FusedDequantMatMul_RowsBehindTiles_MatchOracle_Q4_K() => await RowsBehindTiles(GGMLType.Q4_K);
    [TestMethod]
    public async Task FusedDequantMatMul_RowsBehindTiles_MatchOracle_Q6_K() => await RowsBehindTiles(GGMLType.Q6_K);

    private async Task RowsBehindTiles(GGMLType type) => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU || accelerator.MaxGroupSize.X < 256) throw new UnsupportedTestException("no tiles of 64 or 128 rows here");
        using var _simt = PinSimtGemm(); using var _old = PinOldTiles(); using var _rows = PinFp32Rows(); const int K = 512, N = 70; const float Untouched = -12345f; var rng = new Random(9 + (int)type); int rowBytes = RowBytes(type, K); var weights = new byte[N * rowBytes]; var rows = new float[N][];
        for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, weights, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); }
        int tile = accelerator.AcceleratorType == AcceleratorType.Cuda && type == GGMLType.Q4_K ? 128 : 64, limit = accelerator is not global::ILGPU.Runtime.OpenCL.CLAccelerator card ? 20 : card.Vendor == global::ILGPU.Runtime.OpenCL.CLDeviceVendor.Intel ? 48 : card.Vendor == global::ILGPU.Runtime.OpenCL.CLDeviceVendor.Nvidia ? 8 : 16;
        int[] sizes = { tile - 1, tile, tile + 1, tile + 8, tile + limit, tile + limit + 1, 2 * tile, 2 * tile + 9 }; var input = new float[sizes.Max() * K]; for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() * 2 - 1;
        using var inputBuf = accelerator.Allocate1D(input); using var weightBuf = AllocatePadded(accelerator, weights); using var fused = new FusedDequantMatMul(accelerator); int? saved = FusedDequantMatMul.RowGroupsTo; bool few = FusedDequantMatMul.FewRows; int split = 0;
        try
        {
            FusedDequantMatMul.RowGroupsTo = null;
            foreach (int M in sizes)
            {
                var expected = new float[M * N]; for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) { float sum = 0; for (int k = 0; k < K; k++) sum += input[m * K + k] * rows[n][k]; expected[m * N + n] = sum; }
                foreach (bool on in new[] { true, false })
                {
                    FusedDequantMatMul.FewRows = on; using var all = accelerator.Allocate1D(Enumerable.Repeat(Untouched, M * N + 64).ToArray()); fused.Forward(inputBuf.View.SubView(0, M * K), weightBuf.View, all.View.SubView(0, M * N), M, K, N, type);
                    string route = fused.LastGemmKernel; bool behind = on && M > tile && M % tile is int rest && rest > 0 && rest <= limit; await accelerator.SynchronizeAsync(); var got = await all.CopyToHostAsync<float>(0, M * N + 64);
                    if (route == "blocked-and-rows" != behind) throw new Exception($"{type}, {M} rows with tiles of {tile} went to {route}"); if (behind) split++;
                    AssertCloseQuant(got[..(M * N)], expected, 2e-3f, $"{type}, {M} rows ({route})"); for (int i = M * N; i < got.Length; i++) if (got[i] != Untouched) throw new Exception($"{type}, {M} rows ({route}): value {i - M * N} behind the last row was written");
                }
            }
            if (split < 3) throw new Exception($"only {split} sizes had rows behind their tiles");
        }
        finally { FusedDequantMatMul.RowGroupsTo = saved; FusedDequantMatMul.FewRows = few; }
    });

    private async Task MultiRowMatMulOracle(GGMLType type, int M) => await RunTest(async accelerator =>
    {
        // the SIMT GEMM route (see PinSimtGemm): this test is not about the f16 tensor-core GEMM
        using var _simt = PinSimtGemm(); using var _fp32 = PinFp32Rows();
        const int K = 512, N = 70;  // N not a 64-multiple → padding path; M=40 multi-row, M=80 register-blocked
        var rng = new Random(77 + (int)type + M);

        var input = new float[M * K];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);

        int bytesPerRow = RowBytes(type, K);
        var weightBytes = new byte[N * bytesPerRow];
        var wRows = new float[N][];
        for (int n = 0; n < N; n++)
        {
            var rowBytes = MakeBlocks(type, K, rng);
            Buffer.BlockCopy(rowBytes, 0, weightBytes, n * bytesPerRow, bytesPerRow);
            wRows[n] = ReferenceDequant(type, rowBytes, K);
        }

        var expected = new float[M * N];
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++)
            {
                float sum = 0f;
                for (int k = 0; k < K; k++) sum += input[m * K + k] * wRows[n][k];
                expected[m * N + n] = sum;
            }

        using var inputBuf = accelerator.Allocate1D(input);
        using var weightBuf = AllocatePadded(accelerator, weightBytes);
        using var outputBuf = accelerator.Allocate1D<float>(M * N);

        bool saved = FusedDequantMatMul.EnableMultiRowGemm;
        try
        {
            FusedDequantMatMul.EnableMultiRowGemm = true;
            using var fused = new FusedDequantMatMul(accelerator);
            fused.Forward(inputBuf.View, weightBuf.View, outputBuf.View, M, K, N, type);
            await accelerator.SynchronizeAsync();
        }
        finally { FusedDequantMatMul.EnableMultiRowGemm = saved; }

        var gpuOut = await outputBuf.CopyToHostAsync<float>(0, M * N);
        AssertCloseQuant(gpuOut, expected, 2e-3f, $"FusedDequantMatMul-RegBlocked[{type}]");
        Console.WriteLine($"[FusedDequantMatMul-RegBlocked] {type}: M={M} K={K} N={N} matches the ggml-reference oracle");
    });

    // ═════════════════════════════════════════════════════════════════════
    //  3. Fused dequant Gather GPU oracle (quantized embedding lookup)
    // ═════════════════════════════════════════════════════════════════════

    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_Q4_K() => await FusedGatherOracle(GGMLType.Q4_K);
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_Q4_1() => await FusedGatherOracle(GGMLType.Q4_1);
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_Q5_0() => await FusedGatherOracle(GGMLType.Q5_0);
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_Q6_K() => await FusedGatherOracle(GGMLType.Q6_K);
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_MXFP4() => await FusedGatherOracle(GGMLType.MXFP4);
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_IQ4_NL() => await FusedGatherOracle(GGMLType.IQ4_NL);
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_Q5_K() => await FusedGatherOracle(GGMLType.Q5_K);
    // F16 / BF16 raw tables (smollm2's token_embd; 2026-11-29: they stay two bytes a value on the device instead of a host-widened float[])
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_F16() => await FusedGatherOracle(GGMLType.F16);
    [TestMethod]
    public async Task FusedDequantGather_MatchesOracle_BF16() => await FusedGatherOracle(GGMLType.BF16);

    private async Task FusedGatherOracle(GGMLType type) => await RunTest(async accelerator =>
    {
        const int rows = 8, rowLength = 256;
        var rng = new Random(11 + (int)type);
        int bytesPerRow = RowBytes(type, rowLength);
        var tableBytes = new byte[rows * bytesPerRow];
        var refRows = new float[rows][];
        for (int r = 0; r < rows; r++)
        {
            var rowBytes = MakeBlocks(type, rowLength, rng);
            Buffer.BlockCopy(rowBytes, 0, tableBytes, r * bytesPerRow, bytesPerRow);
            refRows[r] = ReferenceDequant(type, rowBytes, rowLength);
        }

        var indices = new float[] { 3, 0, 7, 3, 5 };
        int numIdx = indices.Length;
        var expected = new float[numIdx * rowLength];
        for (int i = 0; i < numIdx; i++)
            Array.Copy(refRows[(int)indices[i]], 0, expected, i * rowLength, rowLength);

        using var tableBuf = AllocatePadded(accelerator, tableBytes);
        using var idxBuf = accelerator.Allocate1D(indices);
        using var outBuf = accelerator.Allocate1D<float>(numIdx * rowLength);

        using var gather = new FusedDequantGather(accelerator);
        gather.GatherAxis0(tableBuf.View, idxBuf.View, outBuf.View, numIdx, rowLength, rows, type);
        await accelerator.SynchronizeAsync();
        var gpuOut = await outBuf.CopyToHostAsync<float>(0, numIdx * rowLength);

        AssertCloseQuant(gpuOut, expected, 1e-5f, $"FusedDequantGather[{type}]");
        Console.WriteLine($"[FusedDequantGather] {type}: gathered rows match the reference");
    });

    // ═════════════════════════════════════════════════════════════════════
    //  4. Operator routing: type travels with the bytes; no type = refuse
    // ═════════════════════════════════════════════════════════════════════

    [TestMethod]
    public async Task QuantDequantRouting_ViaOperator_TypeRequired() => await RunTest(async accelerator =>
    {
        const int M = 2, K = 256, N = 2;
        var type = GGMLType.Q4_K;
        var rng = new Random(99);

        var input = new float[M * K];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);
        int bytesPerRow = RowBytes(type, K);
        var weightBytes = new byte[N * bytesPerRow];
        for (int n = 0; n < N; n++)
            Buffer.BlockCopy(MakeBlocks(type, K, rng), 0, weightBytes, n * bytesPerRow, bytesPerRow);

        using var inputBuf = accelerator.Allocate1D(input);
        using var weightBuf = AllocatePadded(accelerator, weightBytes);
        using var directOut = accelerator.Allocate1D<float>(M * N);
        using var routedOut = accelerator.Allocate1D<float>(M * N);

        using var registry = new OperatorRegistry(accelerator);
        registry.FusedDequant.Forward(inputBuf.View, weightBuf.View, directOut.View, M, K, N, type);
        await accelerator.SynchronizeAsync();
        var direct = await directOut.CopyToHostAsync<float>(0, M * N);

        var matmulOp = registry.Resolve("MatMul");
        var pool = new BufferPool(accelerator);
        OnnxOpContext MakeCtx() => new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(inputBuf.View, new[] { M, K }),
                Tensor.ShapeOnly(new[] { K, N }, "w_q"),
            },
            Outputs = new[] { new Tensor(routedOut.View, new[] { M, N }) },
            Attributes = new Dictionary<string, object>(),
            Pool = pool,
            InputNames = new[] { "input", "w_q" },
            QuantizedWeights = new Dictionary<string, ArrayView1D<byte, Stride1D.Dense>> { ["w_q"] = weightBuf.View },
        };

        // Without a registered type the operator must refuse - guessing a block layout
        // is the exact bug class this suite exists to kill.
        registry.QuantizedWeightTypes = null;
        bool threw = false;
        try { matmulOp.Execute(MakeCtx()); }
        catch (InvalidOperationException) { threw = true; }
        if (!threw) throw new Exception("MatMul accepted a quantized weight WITHOUT a GGML type.");

        registry.QuantizedWeightTypes = new Dictionary<string, GGMLType> { ["w_q"] = type };
        matmulOp.Execute(MakeCtx());
        await accelerator.SynchronizeAsync();
        var routed = await routedOut.CopyToHostAsync<float>(0, M * N);

        AssertCloseQuant(routed, direct, 0f, "QuantMatMul routed-vs-direct");
        Console.WriteLine("[QuantRouting] MatMulOperator routes by GGMLType and refuses untyped quantized weights");
    });

    // ═════════════════════════════════════════════════════════════════════
    //  5. Graph-builder contracts: typing, orientation, tied head
    // ═════════════════════════════════════════════════════════════════════

    [TestMethod]
    public async Task GGUFDequant_GraphBuilder_Typing_Orientation_TiedHead() => await RunTest(async accelerator =>
    {
        const int embd = 256, vocab = 32, ffn = 320;
        var rng = new Random(5);

        var raw = new List<byte>();
        var tensors = new List<GGUFTensorInfo>();
        void Add(string name, long[] ne, GGMLType type, byte[] bytes)
        {
            tensors.Add(new GGUFTensorInfo { Name = name, Dimensions = ne, Type = type, DataOffset = (ulong)raw.Count });
            raw.AddRange(bytes);
        }
        byte[] F32(int count)
        {
            var b = new byte[count * 4];
            rng.NextBytes(b);
            // Re-write as small sane floats
            for (int i = 0; i < count; i++)
                BitConverter.GetBytes((float)(rng.NextDouble() - 0.5)).CopyTo(b, i * 4);
            return b;
        }
        byte[] QRows(GGMLType t, int k, int n)
        {
            var all = new byte[n * RowBytes(t, k)];
            for (int r = 0; r < n; r++)
                Buffer.BlockCopy(MakeBlocks(t, k, rng), 0, all, r * RowBytes(t, k), RowBytes(t, k));
            return all;
        }

        // GGUF ne order is fastest-dim-first: linear ne=[K,N] (storage [N][K]),
        // embedding ne=[embd, vocab] (storage [vocab][embd]).
        Add("token_embd.weight", new long[] { embd, vocab }, GGMLType.Q6_K, QRows(GGMLType.Q6_K, embd, vocab));
        Add("blk.0.attn_norm.weight", new long[] { embd }, GGMLType.F32, F32(embd));
        Add("blk.0.attn_q.weight", new long[] { embd, embd }, GGMLType.Q4_K, QRows(GGMLType.Q4_K, embd, embd));
        Add("blk.0.attn_k.weight", new long[] { embd, embd }, GGMLType.Q4_K, QRows(GGMLType.Q4_K, embd, embd));
        Add("blk.0.attn_v.weight", new long[] { embd, embd }, GGMLType.Q4_K, QRows(GGMLType.Q4_K, embd, embd));
        Add("blk.0.attn_output.weight", new long[] { embd, embd }, GGMLType.Q4_K, QRows(GGMLType.Q4_K, embd, embd));
        Add("blk.0.ffn_norm.weight", new long[] { embd }, GGMLType.F32, F32(embd));
        Add("blk.0.ffn_gate.weight", new long[] { embd, ffn }, GGMLType.Q4_K, QRows(GGMLType.Q4_K, embd, ffn));
        Add("blk.0.ffn_up.weight", new long[] { embd, ffn }, GGMLType.Q4_K, QRows(GGMLType.Q4_K, embd, ffn));
        // F32 linear: must land in TransposeOnUpload (storage [N][K] -> declared [K,N]).
        Add("blk.0.ffn_down.weight", new long[] { ffn, embd }, GGMLType.F32, F32(ffn * embd));
        Add("output_norm.weight", new long[] { embd }, GGMLType.F32, F32(embd));
        // NO output.weight -> tied-embedding LM head.

        var model = new GGUFModel
        {
            RawData = raw.ToArray(),
            DataStartOffset = 0,
            Tensors = tensors.ToArray(),
            Metadata = new Dictionary<string, object>
            {
                ["general.architecture"] = "llama",
                ["general.name"] = "tiny-test",
                ["llama.embedding_length"] = (long)embd,
                ["llama.block_count"] = 1L,
                ["llama.attention.head_count"] = 4L,
                ["llama.attention.head_count_kv"] = 4L,
                ["llama.vocab_size"] = (long)vocab,
                ["llama.feed_forward_length"] = (long)ffn,
                ["llama.context_length"] = 64L,
            },
        };

        var (graph, weights, quantized, transposeOnUpload, _) = GGUFGraphBuilder.BuildGraph(model);

        // Embedding declared in PHYSICAL order [vocab, embd] (reversed ne) for Gather.
        var embedDecl = graph.Initializers["token_embd.weight"];
        if (embedDecl[0] != vocab || embedDecl[1] != embd)
            throw new Exception($"Embedding declared [{embedDecl[0]},{embedDecl[1]}], want [{vocab},{embd}] (physical order).");

        // Quantized types recorded; linears declared [K, N] = ne order.
        if (quantized["blk.0.attn_q.weight"].Type != GGMLType.Q4_K)
            throw new Exception("attn_q type not recorded as Q4_K.");
        var qDecl = graph.Initializers["blk.0.attn_q.weight"];
        if (qDecl[0] != embd || qDecl[1] != embd)
            throw new Exception("attn_q declaration is not [K, N].");

        // F32 linear marked for GPU transpose at upload; quantized linears are NOT.
        if (!transposeOnUpload.Contains("blk.0.ffn_down.weight"))
            throw new Exception("F32 linear ffn_down missing from TransposeOnUpload.");
        if (transposeOnUpload.Contains("blk.0.attn_q.weight"))
            throw new Exception("Quantized linear attn_q must NOT be transposed (fused kernels read storage order).");

        // Tied head: alias shares the SAME bytes (single upload), declared [embd, vocab],
        // consumed by a direct MatMul - no Transpose node on the embedding.
        var head = quantized["token_embd.weight#lm_head"];
        if (!ReferenceEquals(head.Bytes, quantized["token_embd.weight"].Bytes))
            throw new Exception("Tied head alias does not share the embedding's byte array.");
        var headDecl = graph.Initializers["token_embd.weight#lm_head"];
        if (headDecl[0] != embd || headDecl[1] != vocab)
            throw new Exception($"Tied head declared [{headDecl[0]},{headDecl[1]}], want [{embd},{vocab}].");
        if (graph.Nodes.Any(n => n.OpType == "Transpose" && n.Inputs.Contains("token_embd.weight")))
            throw new Exception("Embedding must not be consumed by a Transpose node (tied head reads storage directly).");
        if (!graph.Nodes.Any(n => n.OpType == "MatMul" && n.Inputs.Contains("token_embd.weight#lm_head")
                && n.Outputs.Contains("logits")))
            throw new Exception("Tied-head MatMul against the alias not found.");

        Console.WriteLine("[GGUFGraphBuilder] typing, orientation, and tied-head contracts hold");
        await Task.CompletedTask;
    });

    /// <summary>
    /// no-needless-upcast: a BF16 linear weight must route to the NATIVE low-p channel (BuildGraph's
    /// LowPWeights, decoded in-register by MatMulLowPWeight&lt;BFloat16&gt;), NOT be upcast to f32 (the float
    /// `weights` dict + the float TransposeOnUpload set). The transpose is carried natively (record flag);
    /// norms stay f32. Guards the GGUF loader bf16-native fix (2026-06-19).
    /// </summary>
    [TestMethod]
    public async Task GGUFGraphBuilder_BF16Linear_RoutesToNativeLowP() => await RunTest(async accelerator =>
    {
        const int embd = 32, ffn = 64, vocab = 16;
        var rng = new Random(7);
        var raw = new List<byte>();
        var tensors = new List<GGUFTensorInfo>();
        void Add(string name, long[] ne, GGMLType type, byte[] bytes)
        {
            tensors.Add(new GGUFTensorInfo { Name = name, Dimensions = ne, Type = type, DataOffset = (ulong)raw.Count });
            raw.AddRange(bytes);
        }
        byte[] F32(int count)
        {
            var b = new byte[count * 4];
            for (int i = 0; i < count; i++) BitConverter.GetBytes((float)(rng.NextDouble() - 0.5)).CopyTo(b, i * 4);
            return b;
        }
        byte[] BF16(int count)
        {
            var arr = new global::ILGPU.BFloat16[count];
            for (int i = 0; i < count; i++) arr[i] = (global::ILGPU.BFloat16)(float)(rng.NextDouble() - 0.5);
            return System.Runtime.InteropServices.MemoryMarshal.AsBytes<global::ILGPU.BFloat16>(arr).ToArray();
        }

        // token_embd F32 (Gather/tied-head, stays f32); the per-layer linears are BF16 (the native path).
        Add("token_embd.weight", new long[] { embd, vocab }, GGMLType.F32, F32(embd * vocab));
        Add("blk.0.attn_norm.weight", new long[] { embd }, GGMLType.F32, F32(embd));
        Add("blk.0.attn_q.weight", new long[] { embd, embd }, GGMLType.BF16, BF16(embd * embd));
        Add("blk.0.attn_k.weight", new long[] { embd, embd }, GGMLType.BF16, BF16(embd * embd));
        Add("blk.0.attn_v.weight", new long[] { embd, embd }, GGMLType.BF16, BF16(embd * embd));
        Add("blk.0.attn_output.weight", new long[] { embd, embd }, GGMLType.BF16, BF16(embd * embd));
        Add("blk.0.ffn_norm.weight", new long[] { embd }, GGMLType.F32, F32(embd));
        Add("blk.0.ffn_gate.weight", new long[] { embd, ffn }, GGMLType.BF16, BF16(embd * ffn));
        Add("blk.0.ffn_up.weight", new long[] { embd, ffn }, GGMLType.BF16, BF16(embd * ffn));
        Add("blk.0.ffn_down.weight", new long[] { ffn, embd }, GGMLType.BF16, BF16(ffn * embd));
        Add("output_norm.weight", new long[] { embd }, GGMLType.F32, F32(embd));

        var model = new GGUFModel
        {
            RawData = raw.ToArray(),
            DataStartOffset = 0,
            Tensors = tensors.ToArray(),
            Metadata = new Dictionary<string, object>
            {
                ["general.architecture"] = "llama",
                ["general.name"] = "tiny-bf16",
                ["llama.embedding_length"] = (long)embd,
                ["llama.block_count"] = 1L,
                ["llama.attention.head_count"] = 4L,
                ["llama.attention.head_count_kv"] = 4L,
                ["llama.vocab_size"] = (long)vocab,
                ["llama.feed_forward_length"] = (long)ffn,
                ["llama.context_length"] = 64L,
            },
        };

        var (graph, weights, quantized, transposeOnUpload, lowP) = GGUFGraphBuilder.BuildGraph(model);

        foreach (var lin in new[] { "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
                                    "blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                                    "blk.0.ffn_down.weight" })
        {
            if (!lowP.TryGetValue(lin, out var lp))
                throw new Exception($"BF16 linear '{lin}' was NOT routed to the native LowPWeights channel (upcast to f32?).");
            if (lp.DType != SpawnDev.ILGPU.ML.Tensors.TensorDataType.BFloat16)
                throw new Exception($"'{lin}' native dtype {lp.DType}, expected BFloat16.");
            if (!lp.Transpose)
                throw new Exception($"'{lin}' linear-B weight must be marked for native transpose.");
            if (lp.StreamOffset != -1)
                throw new Exception($"'{lin}' in-memory load must carry raw Bytes, not a stream offset.");
            if (weights[lin].Length != 0)
                throw new Exception($"'{lin}' must be an empty float presence marker (no f32 upcast), got {weights[lin].Length} floats.");
            if (transposeOnUpload.Contains(lin))
                throw new Exception($"'{lin}' must NOT be in the float TransposeOnUpload set (it transposes natively).");
            if (quantized.ContainsKey(lin))
                throw new Exception($"'{lin}' must NOT be in the quantized channel.");
        }

        // attn_q stored [embd,embd] bf16 = embd*embd*2 bytes.
        if (lowP["blk.0.attn_q.weight"].Bytes.Length != embd * embd * 2)
            throw new Exception("attn_q bf16 byte count wrong.");
        // Norms stay f32 (not native low-p).
        if (lowP.ContainsKey("blk.0.attn_norm.weight"))
            throw new Exception("F32 norm must NOT be in the native LowPWeights channel.");
        if (weights["blk.0.attn_norm.weight"].Length != embd)
            throw new Exception("F32 norm should be a real f32 weight array.");

        Console.WriteLine("[GGUFGraphBuilder] BF16 linears route native (no f32 upcast); norms stay f32");
        await Task.CompletedTask;
    });

    // ═════════════════════════════════════════════════════════════════════
    //  Synthetic block encoding (REAL GGUF layout) + ggml reference decoders
    // ═════════════════════════════════════════════════════════════════════

    private static int BlockBytes(GGMLType t) => t switch
    {
        GGMLType.F32 => 4, GGMLType.F16 or GGMLType.BF16 => 2,
        GGMLType.Q4_0 => 18, GGMLType.Q4_1 => 20, GGMLType.Q5_0 => 22, GGMLType.Q5_1 => 24,
        GGMLType.Q8_0 => 34,
        GGMLType.Q2_K => 84, GGMLType.Q3_K => 110, GGMLType.Q4_K => 144,
        GGMLType.Q5_K => 176, GGMLType.Q6_K => 210,
        GGMLType.MXFP4 => 17, GGMLType.IQ4_NL => 18,
        _ when IQBlocks.BlockBytes(t) is > 0 and var bytes => bytes,         // GGUF_IQTypes_DecodeAsGgufPy holds them to the sizes of gguf-py's blocks
        _ => throw new ArgumentException($"no block size for {t}"),
    };

    /// <summary>The types on the kernels of FusedDequantMatMul.IQ.cs.</summary>
    private static readonly GGMLType[] QuadTypes = { GGMLType.IQ3_XXS, GGMLType.IQ3_S, GGMLType.IQ4_XS, GGMLType.Q2_K, GGMLType.Q3_K, GGMLType.IQ2_XXS, GGMLType.IQ2_XS, GGMLType.IQ2_S, GGMLType.IQ1_S, GGMLType.IQ1_M,
        GGMLType.TQ1_0, GGMLType.PTQ1_0, GGMLType.TQ2_0, GGMLType.Q1_0, GGMLType.Q2_0, GGMLType.NVFP4, GGMLType.Q5_1, GGMLType.F8_E4M3 };

    private static int BlockElems(GGMLType t) =>
        IQBlocks.BlockWeights(t) is > 0 and var weights ? weights : t is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K ? 256 : t is GGMLType.F16 or GGMLType.BF16 or GGMLType.F32 ? 1 : 32;

    private static int RowBytes(GGMLType t, int k) => k / BlockElems(t) * BlockBytes(t);

    /// <summary>Random-but-valid quantized blocks: random quant/scale-index bytes with the
    /// fp16 scale fields patched to small sane values (random fp16 bits could be NaN/Inf).
    /// Any byte pattern decodes deterministically, so random bytes exercise every bit path.</summary>
    private static byte[] MakeBlocks(GGMLType type, int elements, Random rng)
    {
        int nBlocks = elements / BlockElems(type);
        int bs = BlockBytes(type);
        var bytes = new byte[nBlocks * bs];
        rng.NextBytes(bytes);
        if (type == GGMLType.F32) { for (int i = 0; i < elements; i++) BitConverter.TryWriteBytes(bytes.AsSpan(4 * i), (float)(rng.NextDouble() * 2 - 1)); return bytes; }
        // F16 / BF16: real values in [-1, 1) (random bits would hold NaN / Inf), a few tiny ones (F16 subnormals)
        if (type is GGMLType.F16 or GGMLType.BF16)
        {
            for (int i = 0; i < elements; i++)
            {
                float v = (float)(rng.NextDouble() * 2 - 1) * (i % 53 == 0 ? 1e-6f : 1f);
                ushort h = type == GGMLType.F16 ? BitConverter.HalfToUInt16Bits((System.Half)v) : (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
                bytes[2 * i] = (byte)h; bytes[2 * i + 1] = (byte)(h >> 8);
            }
            return bytes;
        }
        // MXFP4: the per-block scale is a single E8M0 byte (no fp16 fields). Random bytes decode fine, but
        // patch the scale byte to a sane exponent (~127 -> scale ~O(1)) so magnitudes stay comparable to the
        // other types (a random e up to 255 would give 2^127). The 16 nibble bytes stay fully random.
        if (type == GGMLType.MXFP4)
        {
            for (int b = 0; b < nBlocks; b++)
                bytes[b * bs] = (byte)(126 + rng.Next(0, 4)); // e in 126..129 -> 2^(e-128) in 0.25..2
            return bytes;
        }
        if (type == GGMLType.NVFP4)      // four scales of a byte: 0x7F is no number, 48 is 1 / 4
        {
            for (int b = 0; b < nBlocks; b++) for (int i = 0; i < 4; i++) bytes[b * bs + i] = (byte)(b < 4 ? rng.Next(1, 8) : rng.Next(20, 64));       // the first 256 weights have the smallest scales, which have no leading one
            return bytes;
        }
        if (type == GGMLType.F8_E4M3) { for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)(bytes[i] & 128 | rng.Next(0, 72)); return bytes; }       // up to 3.75, and the small ones without a leading one
        int[] halfOffsets = type switch
        {
            GGMLType.IQ1_M => new[] { 48 },         // put where it belongs below
            GGMLType.TQ1_0 => new[] { 52 },
            GGMLType.TQ2_0 => new[] { 64 },
            GGMLType.PTQ1_0 => new[] { 26 },
            GGMLType.IQ2_XXS or GGMLType.IQ2_XS or GGMLType.IQ2_S or GGMLType.IQ1_S or GGMLType.Q1_0 or GGMLType.Q2_0 => new[] { 0 },
            GGMLType.Q4_0 or GGMLType.Q5_0 or GGMLType.Q8_0 or GGMLType.IQ4_NL or GGMLType.IQ3_XXS or GGMLType.IQ3_S or GGMLType.IQ4_XS => new[] { 0 },
            GGMLType.Q4_1 or GGMLType.Q5_1 or GGMLType.Q4_K or GGMLType.Q5_K => new[] { 0, 2 },
            GGMLType.Q2_K => new[] { 80, 82 },
            GGMLType.Q3_K => new[] { 108 },
            GGMLType.Q6_K => new[] { 208 },
            _ => throw new ArgumentException($"{type}"),
        };
        for (int b = 0; b < nBlocks; b++)
            foreach (int off in halfOffsets)
            {
                int h = FloatToHalf(0.02f + (float)rng.NextDouble() * 0.2f);
                if (type == GGMLType.IQ1_M) { for (int k = 0; k < 4; k++) bytes[b * bs + off + 2 * k + 1] = (byte)(bytes[b * bs + off + 2 * k + 1] & 15 | (h >> (4 * k) & 15) << 4); continue; }
                bytes[b * bs + off] = (byte)(h & 0xFF);
                bytes[b * bs + off + 1] = (byte)((h >> 8) & 0xFF);
            }
        return bytes;
    }

    /// <summary>Dispatch to the per-type ggml reference decoder.</summary>
    private static float[] ReferenceDequant(GGMLType type, byte[] data, int elements) => type switch
    {
        GGMLType.Q4_0 => RefQ4_0(data, elements),
        GGMLType.Q4_1 => RefQ4_1(data, elements),
        GGMLType.Q5_0 => RefQ5_0(data, elements),
        GGMLType.Q5_1 => RefQ5_1(data, elements),
        GGMLType.Q8_0 => RefQ8_0(data, elements),
        GGMLType.Q2_K => RefQ2_K(data, elements),
        GGMLType.Q3_K => RefQ3_K(data, elements),
        GGMLType.Q4_K => RefQ4_K(data, elements),
        GGMLType.Q5_K => RefQ5_K(data, elements),
        GGMLType.Q6_K => RefQ6_K(data, elements),
        GGMLType.MXFP4 => RefMXFP4(data, elements),
        GGMLType.IQ4_NL => RefIQ4_NL(data, elements),
        // the library's host decoders: GGUF_IQTypes_DecodeAsGgufPy holds them to gguf-py's values bit for bit
        _ when IQBlocks.BlockBytes(type) > 0 => IQBlocks.Decode(type, data, 0, elements),
        GGMLType.F16 => Enumerable.Range(0, elements).Select(i => (float)BitConverter.UInt16BitsToHalf((ushort)(data[2 * i] | (data[2 * i + 1] << 8)))).ToArray(),
        GGMLType.BF16 => Enumerable.Range(0, elements).Select(i => BitConverter.UInt32BitsToSingle((uint)(data[2 * i] | (data[2 * i + 1] << 8)) << 16)).ToArray(),
        _ => throw new ArgumentException($"{type}"),
    };

    private static float Half(byte[] d, int off) => HalfToFloatCPU(d[off] | (d[off + 1] << 8));

    /// <summary>ggml dequantize_row_mxfp4: 17 B/block ([e:E8M0][16 nibble bytes]); low nibble of byte j is
    /// element j, high nibble is element j+16; value = kvalues_mxfp4[nibble] * 2^(e-128). kvalues table
    /// {0,1,2,3,4,6,8,12, 0,-1,..,-12} written out literally here (independent of the production bit-math).</summary>
    private static readonly int[] KvaluesMXFP4 = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    private static float[] RefMXFP4(byte[] d, int n)
    {
        var y = new float[n];
        for (int i = 0; i < n / 32; i++)
        {
            int o = i * 17;
            float s = MathF.Pow(2f, d[o] - 128f);
            for (int j = 0; j < 16; j++)
            {
                y[i * 32 + j] = KvaluesMXFP4[d[o + 1 + j] & 0xF] * s;
                y[i * 32 + j + 16] = KvaluesMXFP4[d[o + 1 + j] >> 4] * s;
            }
        }
        return y;
    }

    // ggml-common.h kvalues_iq4nl, copied here on purpose (the oracle must not share the library's table)
    private static readonly int[] KvaluesIQ4NL = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    // ggml dequantize_row_iq4_nl: y[j] = d * kvalues[qs[j] & 0xf], y[j + 16] = d * kvalues[qs[j] >> 4]
    private static float[] RefIQ4_NL(byte[] d, int n)
    {
        var y = new float[n];
        for (int i = 0; i < n / 32; i++)
        {
            int o = i * 18; float s = Half(d, o);
            for (int j = 0; j < 16; j++)
            {
                y[i * 32 + j] = s * KvaluesIQ4NL[d[o + 2 + j] & 0xF];
                y[i * 32 + j + 16] = s * KvaluesIQ4NL[d[o + 2 + j] >> 4];
            }
        }
        return y;
    }

    private static float[] RefQ4_0(byte[] d, int n)
    {
        var y = new float[n];
        for (int i = 0; i < n / 32; i++)
        {
            int o = i * 18; float s = Half(d, o);
            for (int j = 0; j < 16; j++)
            {
                y[i * 32 + j] = ((d[o + 2 + j] & 0xF) - 8) * s;
                y[i * 32 + j + 16] = ((d[o + 2 + j] >> 4) - 8) * s;
            }
        }
        return y;
    }

    private static float[] RefQ4_1(byte[] d, int n)
    {
        var y = new float[n];
        for (int i = 0; i < n / 32; i++)
        {
            int o = i * 20; float s = Half(d, o); float m = Half(d, o + 2);
            for (int j = 0; j < 16; j++)
            {
                y[i * 32 + j] = (d[o + 4 + j] & 0xF) * s + m;
                y[i * 32 + j + 16] = (d[o + 4 + j] >> 4) * s + m;
            }
        }
        return y;
    }

    private static float[] RefQ5_0(byte[] d, int n)
    {
        var y = new float[n];
        for (int i = 0; i < n / 32; i++)
        {
            int o = i * 22; float s = Half(d, o);
            uint qh = (uint)(d[o + 2] | (d[o + 3] << 8) | (d[o + 4] << 16) | (d[o + 5] << 24));
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)((qh >> j) << 4) & 0x10;
                int xh1 = (int)(qh >> (j + 12)) & 0x10;
                y[i * 32 + j] = (((d[o + 6 + j] & 0xF) | xh0) - 16) * s;
                y[i * 32 + j + 16] = (((d[o + 6 + j] >> 4) | xh1) - 16) * s;
            }
        }
        return y;
    }

    private static float[] RefQ5_1(byte[] d, int n)
    {
        var y = new float[n];
        for (int i = 0; i < n / 32; i++)
        {
            int o = i * 24; float s = Half(d, o); float m = Half(d, o + 2);
            uint qh = (uint)(d[o + 4] | (d[o + 5] << 8) | (d[o + 6] << 16) | (d[o + 7] << 24));
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)((qh >> j) << 4) & 0x10;
                int xh1 = (int)(qh >> (j + 12)) & 0x10;
                y[i * 32 + j] = ((d[o + 8 + j] & 0xF) | xh0) * s + m;
                y[i * 32 + j + 16] = ((d[o + 8 + j] >> 4) | xh1) * s + m;
            }
        }
        return y;
    }

    private static float[] RefQ8_0(byte[] d, int n)
    {
        var y = new float[n];
        for (int i = 0; i < n / 32; i++)
        {
            int o = i * 34; float s = Half(d, o);
            for (int j = 0; j < 32; j++) y[i * 32 + j] = (sbyte)d[o + 2 + j] * s;
        }
        return y;
    }

    private static float[] RefQ2_K(byte[] d, int n)
    {
        var y = new float[n]; int yi = 0;
        for (int i = 0; i < n / 256; i++)
        {
            int o = i * 84;
            float dd = Half(d, o + 80); float dm = Half(d, o + 82);
            int q = o + 16; int isx = 0;
            for (int half = 0; half < 2; half++)
            {
                for (int shift = 0; shift <= 6; shift += 2)
                {
                    byte sc = d[o + isx++];
                    float dl = dd * (sc & 0xF); float ml = dm * (sc >> 4);
                    for (int l = 0; l < 16; l++) y[yi++] = dl * ((d[q + l] >> shift) & 3) - ml;
                    sc = d[o + isx++];
                    dl = dd * (sc & 0xF); ml = dm * (sc >> 4);
                    for (int l = 0; l < 16; l++) y[yi++] = dl * ((d[q + l + 16] >> shift) & 3) - ml;
                }
                q += 32;
            }
        }
        return y;
    }

    private static float[] RefQ3_K(byte[] d, int n)
    {
        var y = new float[n]; int yi = 0;
        for (int i = 0; i < n / 256; i++)
        {
            int o = i * 110;
            float dAll = Half(d, o + 108);
            int hm = o, q = o + 32, scOff = o + 96;
            uint a0 = (uint)(d[scOff] | (d[scOff + 1] << 8) | (d[scOff + 2] << 16) | (d[scOff + 3] << 24));
            uint a1 = (uint)(d[scOff + 4] | (d[scOff + 5] << 8) | (d[scOff + 6] << 16) | (d[scOff + 7] << 24));
            uint tmp = (uint)(d[scOff + 8] | (d[scOff + 9] << 8) | (d[scOff + 10] << 16) | (d[scOff + 11] << 24));
            const uint k1 = 0x03030303, k2 = 0x0f0f0f0f;
            var aux = new uint[4];
            aux[2] = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4);
            aux[3] = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4);
            aux[0] = (a0 & k2) | (((tmp >> 0) & k1) << 4);
            aux[1] = (a1 & k2) | (((tmp >> 2) & k1) << 4);
            int Scale(int j) => (sbyte)(byte)(aux[j / 4] >> ((j % 4) * 8));
            int isx = 0; int mBit = 1;
            for (int half = 0; half < 2; half++)
            {
                for (int shift = 0; shift <= 6; shift += 2)
                {
                    float dl = dAll * (Scale(isx++) - 32);
                    for (int l = 0; l < 16; l++)
                        y[yi++] = dl * (((d[q + l] >> shift) & 3) - ((d[hm + l] & mBit) != 0 ? 0 : 4));
                    dl = dAll * (Scale(isx++) - 32);
                    for (int l = 0; l < 16; l++)
                        y[yi++] = dl * (((d[q + l + 16] >> shift) & 3) - ((d[hm + l + 16] & mBit) != 0 ? 0 : 4));
                    mBit <<= 1;
                }
                q += 32;
            }
        }
        return y;
    }

    private static (int sc, int m) ScaleMinK4(byte[] d, int scOff, int j)
    {
        if (j < 4) return (d[scOff + j] & 63, d[scOff + j + 4] & 63);
        return ((d[scOff + j + 4] & 0xF) | ((d[scOff + j - 4] >> 6) << 4),
                (d[scOff + j + 4] >> 4) | ((d[scOff + j] >> 6) << 4));
    }

    private static float[] RefQ4_K(byte[] d, int n)
    {
        var y = new float[n]; int yi = 0;
        for (int i = 0; i < n / 256; i++)
        {
            int o = i * 144;
            float dd = Half(d, o); float dm = Half(d, o + 2);
            int q = o + 16; int isx = 0;
            for (int j = 0; j < 256; j += 64)
            {
                var (sc1, m1) = ScaleMinK4(d, o + 4, isx + 0);
                var (sc2, m2) = ScaleMinK4(d, o + 4, isx + 1);
                float d1 = dd * sc1, mm1 = dm * m1, d2 = dd * sc2, mm2 = dm * m2;
                for (int l = 0; l < 32; l++) y[yi + l] = d1 * (d[q + l] & 0xF) - mm1;
                for (int l = 0; l < 32; l++) y[yi + 32 + l] = d2 * (d[q + l] >> 4) - mm2;
                yi += 64; q += 32; isx += 2;
            }
        }
        return y;
    }

    private static float[] RefQ5_K(byte[] d, int n)
    {
        var y = new float[n]; int yi = 0;
        for (int i = 0; i < n / 256; i++)
        {
            int o = i * 176;
            float dd = Half(d, o); float dm = Half(d, o + 2);
            int qh = o + 16, ql = o + 48; int isx = 0; int u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64)
            {
                var (sc1, m1) = ScaleMinK4(d, o + 4, isx + 0);
                var (sc2, m2) = ScaleMinK4(d, o + 4, isx + 1);
                float d1 = dd * sc1, mm1 = dm * m1, d2 = dd * sc2, mm2 = dm * m2;
                for (int l = 0; l < 32; l++)
                    y[yi + l] = d1 * ((d[ql + l] & 0xF) + ((d[qh + l] & u1) != 0 ? 16 : 0)) - mm1;
                for (int l = 0; l < 32; l++)
                    y[yi + 32 + l] = d2 * ((d[ql + l] >> 4) + ((d[qh + l] & u2) != 0 ? 16 : 0)) - mm2;
                yi += 64; ql += 32; isx += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return y;
    }

    private static float[] RefQ6_K(byte[] d, int n)
    {
        var y = new float[n]; int yi = 0;
        for (int i = 0; i < n / 256; i++)
        {
            int o = i * 210;
            float dd = Half(d, o + 208);
            int ql = o, qh = o + 128, sc = o + 192;
            for (int half = 0; half < 2; half++)
            {
                for (int l = 0; l < 32; l++)
                {
                    int isx = l / 16;
                    int q1 = ((d[ql + l] & 0xF) | (((d[qh + l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((d[ql + l + 32] & 0xF) | (((d[qh + l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((d[ql + l] >> 4) | (((d[qh + l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((d[ql + l + 32] >> 4) | (((d[qh + l] >> 6) & 3) << 4)) - 32;
                    y[yi + l] = dd * (sbyte)d[sc + isx] * q1;
                    y[yi + l + 32] = dd * (sbyte)d[sc + isx + 2] * q2;
                    y[yi + l + 64] = dd * (sbyte)d[sc + isx + 4] * q3;
                    y[yi + l + 96] = dd * (sbyte)d[sc + isx + 6] * q4;
                }
                yi += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return y;
    }

    // ═════════════════════════════════════════════════════════════════════
    //  Small shared helpers
    // ═════════════════════════════════════════════════════════════════════

    /// <summary>Upload bytes padded to a 4-byte multiple (the fused kernels read packed
    /// int words; Cast&lt;byte,int&gt; truncates a ragged tail) - mirrors the loader.</summary>
    private static MemoryBuffer1D<byte, Stride1D.Dense> AllocatePadded(Accelerator acc, byte[] bytes)
    {
        int padded = (bytes.Length + 3) & ~3;
        var buf = acc.Allocate1D<byte>(padded);
        buf.View.SubView(0, bytes.Length).CopyFromCPU(bytes);
        return buf;
    }

    private static void AssertCloseQuant(float[] got, float[] want, float relTol, string what)
    {
        for (int i = 0; i < want.Length; i++)
        {
            float tol = relTol == 0f ? 0f : MathF.Max(relTol, MathF.Abs(want[i]) * relTol);
            if (MathF.Abs(got[i] - want[i]) > tol || float.IsNaN(got[i]))
                throw new Exception(
                    $"{what} mismatch @{i}: got {got[i]}, want {want[i]} (tol {tol}). " +
                    $"got=[{string.Join(", ", got.Take(8).Select(v => v.ToString("F4")))}...] " +
                    $"want=[{string.Join(", ", want.Take(8).Select(v => v.ToString("F4")))}...]");
        }
    }

    /// <summary>FP32 → FP16 bits (test data generation; normal range only).</summary>
    private static int FloatToHalf(float f)
    {
        if (f == 0) return 0;
        int sign = f < 0 ? 1 : 0;
        f = MathF.Abs(f);
        int exp = (int)MathF.Floor(MathF.Log2(f));
        float frac = f / MathF.Pow(2, exp) - 1f;
        int biasedExp = exp + 15;
        if (biasedExp <= 0) return (sign << 15);
        if (biasedExp >= 31) return (sign << 15) | 0x7C00;
        int mant = (int)(frac * 1024f + 0.5f);
        if (mant > 1023) mant = 1023;
        return (sign << 15) | (biasedExp << 10) | mant;
    }

    /// <summary>FP16 bits → FP32 (matches the kernel/CPU HalfToFloat formula).</summary>
    private static float HalfToFloatCPU(int h)
    {
        int sign = (h >> 15) & 1;
        int exp = (h >> 10) & 0x1F;
        int mant = h & 0x3FF;
        if (exp == 0) return mant == 0 ? (sign == 1 ? -0f : 0f) : (sign == 1 ? -1 : 1) * mant / 1024f * (1f / 16384f);
        if (exp == 31) return mant == 0 ? (sign == 1 ? float.NegativeInfinity : float.PositiveInfinity) : float.NaN;
        float result = (1f + mant / 1024f) * MathF.Pow(2, exp - 15);
        return sign == 1 ? -result : result;
    }
}
