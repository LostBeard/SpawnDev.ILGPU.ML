using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

// Many rows through a mixture of experts (a prompt): every expert multiplies only the few rows that picked it. MEASURED 2026-12-22 (RTX 2060, tools/llm-bench/
// expert_rows_bench.cs, qwen4exp's sizes, 1,000 tokens = ~31 rows an expert): a launch an expert and matrix took 90 ms a block (Q4_K / Q6_K) and 268 ms (Q5_K),
// because one such product is 4 to 16 groups and leaves most of the card idle; the time was nearly the same for 9 rows and for 64. Here ONE launch multiplies the
// rows of all experts of a batch: a group is a tile of one expert's rows, and a plan on the device says which.
public partial class FusedDequantMatMul
{
    /// <summary>A/B: false launches a product for every expert and matrix of a batch (env GGUF_EXPERT_ROWS=0).</summary>
    public static bool ExpertRows = Environment.GetEnvironmentVariable("GGUF_EXPERT_ROWS") != "0";
    /// <summary>
    /// Ints a tile of the plan has: where its expert's gate, up and down matrices start (in units of <see cref="ExpertUnit"/> bytes, <c>posAt</c> 0, 1, 2), its
    /// first row in the batch, its number of rows.
    /// </summary>
    public const int ExpertTileInts = 5;

    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, int, int>? _expRowsQ4, _expRowsQ5;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, int, int>? _expRowsQ6;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int, int, int, int>? _expRowsTiled;

    private bool ExpertRowsOnTensorCores(GGMLType type, int K) => type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K && K % 256 == 0 && EnableMmaGemm
        && (CudaCaps.TensorCores(_accelerator) || CudaCaps.TuringTensorCores(_accelerator));

    /// <summary>A/B: the experts of every type with a decoder for four weights (IQ3_XXS, IQ4_XS, Q2_K, Q8_0 ...) on the tensor cores in a prompt; false leaves them on the ordinary cores (env GGUF_EXPERT_PARTS_MMA=0).</summary>
    public static bool ExpertPartsOnTensorCores = Environment.GetEnvironmentVariable("GGUF_EXPERT_PARTS_MMA") != "0";
    private readonly Dictionary<(GGMLType, bool Turing, bool Halves), Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, int, int>> _expRowsParts = new();
    private bool ExpertPartsOnCores(GGMLType type, int K) => ExpertPartsOnTensorCores && EnableMmaGemm && HasParts(type) && K % Math.Max(32, BlockElements(type)) == 0 && (CudaCaps.TensorCores(_accelerator) || CudaCaps.TuringTensorCores(_accelerator));

    /// <summary>
    /// The most rows one tile of <see cref="ForwardExpertRows"/> holds for these matrices here; 0 where it does not apply: WebGL (no shared memory), Wasm (its
    /// own SIMD kernel), groups of fewer than 256 threads (the CPU backend), types <see cref="Supports"/> does not take.
    /// </summary>
    public int ExpertTileRows(GGMLType type, int K)
    {
        if (!ExpertRows || !Supports(type) || _accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) return 0;
        if (ExpertRowsOnTensorCores(type, K) || ExpertPartsOnCores(type, K)) return MmaKQuantGemm.BMS;
        if (IsIQ(type)) return IqTiles(K) ? TgM : 0;
        return EnableTiledGemm && _accelerator.MaxGroupSize.X >= TgThreads && K % TgK == 0 && K % BlockElements(type) == 0 ? TgM : 0;
    }

    /// <summary>
    /// output[r, :] = W_e input[r, :] for every row r of a batch, e being the expert of the tile that holds r: input [rows, <paramref name="K"/>], output [rows,
    /// <paramref name="N"/>], every W_e [<paramref name="N"/>][<paramref name="K"/>] of <paramref name="type"/> inside <paramref name="weights"/>.
    /// <paramref name="plan"/>: <see cref="ExpertTileInts"/> ints for each of the <paramref name="tiles"/> tiles, a tile at most <see cref="ExpertTileRows"/> rows;
    /// <paramref name="posAt"/> says which of its three positions is this matrix. input and weights start at multiples of 16 bytes.
    /// </summary>
    public void ForwardExpertRows(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weights, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> plan, int posAt, int tiles, int K, int N, GGMLType type)
    {
        if (ExpertRowsOnTensorCores(type, K))
        {
            bool turing = !CudaCaps.TensorCores(_accelerator) || ForceSm75Mma;
            var config = new KernelConfig(tiles * ((N + MmaKQuantGemm.BN - 1) / MmaKQuantGemm.BN), MmaKQuantGemm.Threads);
            var a4 = input.BaseView.Cast<Vec4LoadMatMul.F4>();
            if (type == GGMLType.Q6_K)
                (_expRowsQ6 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<ushort>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, int, int>(
                    turing ? MmaKQuantGemm.Q6KSm75Experts : MmaKQuantGemm.Q6KExperts))(config, a4, weights.BaseView.Cast<ushort>(), output, plan.BaseView, posAt, tiles, K, N);
            else if (type == GGMLType.Q5_K)
                (_expRowsQ5 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, int, int>(
                    turing ? MmaKQuantGemm.Q5KSm75Experts : MmaKQuantGemm.Q5KExperts))(config, a4, weights.BaseView.Cast<W16>(), output, plan.BaseView, posAt, tiles, K, N);
            else
                (_expRowsQ4 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<int>, int, int, int, int>(
                    turing ? MmaKQuantGemm.Q4KSm75Experts : MmaKQuantGemm.Q4KExperts))(config, a4, weights.BaseView.Cast<W16>(), output, plan.BaseView, posAt, tiles, K, N);
            LastGemmKernel = $"experts-mma-{type}" + (turing ? "-sm75" : "");
            return;
        }
        if (ExpertPartsOnCores(type, K))
        {
            bool turing = !CudaCaps.TensorCores(_accelerator) || ForceSm75Mma; var halves = HalvesOf(type, turing); var key = (type, turing, halves != null);
            if (!_expRowsParts.TryGetValue(key, out var kernel)) _expRowsParts[key] = kernel = _accelerator.LoadStreamKernel(halves ?? (turing ? MethodsOf(type).CoresTuring : MethodsOf(type).Cores));
            kernel(new KernelConfig(tiles * ((N + MmaKQuantGemm.BN - 1) / MmaKQuantGemm.BN), MmaKQuantGemm.Threads), input.BaseView.Cast<Vec4LoadMatMul.F4>(), weights.Cast<byte, int>(), halves != null ? IQPairs(type) : IQTable(type), output, plan.BaseView, posAt, tiles, K, N);
            LastGemmKernel = $"experts-mma-{type}" + (turing ? "-sm75" : ""); return;
        }
        if (TryExpertTiles(input, weights.Cast<byte, int>(), output, plan, posAt, tiles, K, N, type)) return;
        if (IsIQ(type)) { IqExpertRows(input, weights.Cast<byte, int>(), output, plan, posAt, tiles, K, N, type); return; }
        _expRowsTiled ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<int, Stride1D.Dense>, int, int, int, int, int>(TiledExpertRowsImpl);
        _expRowsTiled(new KernelConfig(tiles * ((N + TgN - 1) / TgN), TgThreads), input, weights.Cast<byte, int>(), output, plan, posAt, tiles, K, N, TypeCode(type));
        LastGemmKernel = $"experts-tiled-{type}";
    }

    // TiledGemmImpl with the tile's matrix and rows taken from the plan: a 64 x 64 output tile, 16 values of K staged at a time, 256 threads of 4 x 4 outputs
    private static void TiledExpertRowsImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> weights, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> plan, int posAt, int tiles, int K, int N, int code)
    {
        int g = Grid.IdxX, t = Group.IdxX;
        int tileCol = g / tiles, tile = g - tileCol * tiles, n0 = tileCol * TgN;
        int m0 = plan[ExpertTileInts * tile + 3], M = m0 + plan[ExpertTileInts * tile + 4];        // the tile's rows are [m0, M)
        int rowBytes = RowBytesOf(code, K);
        // the expert's own matrix: positions in a pool of several GB do not fit the decoders' int byte offsets
        var w = weights.SubView((long)plan[ExpertTileInts * tile + posAt] * (ExpertUnit / 4), (long)N * rowBytes / 4);
        var As = SharedMemory.Allocate<float>(TgK * TgM);           // [k][m]
        var Ws = SharedMemory.Allocate<float>(TgK * TgN);           // [k][n]
        int tm = (t / 16) * 4, tn = (t % 16) * 4;
        float c00 = 0f, c01 = 0f, c02 = 0f, c03 = 0f, c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f;
        float c20 = 0f, c21 = 0f, c22 = 0f, c23 = 0f, c30 = 0f, c31 = 0f, c32 = 0f, c33 = 0f;
        for (int k0 = 0; k0 < K; k0 += TgK)
        {
            for (int e = t; e < TgM * TgK; e += TgThreads)
            {
                int r = e / TgK, kk = e % TgK, k = k0 + kk;
                int m = m0 + r, n = n0 + r;
                As[kk * TgM + r] = m < M ? input[(long)m * K + k] : 0f;
                Ws[kk * TgN + r] = n < N ? DecodeOf(code, w, n * rowBytes, k) : 0f;
            }
            Group.Barrier();
            for (int kk = 0; kk < TgK; kk++)
            {
                float a0 = As[kk * TgM + tm], a1 = As[kk * TgM + tm + 1], a2 = As[kk * TgM + tm + 2], a3 = As[kk * TgM + tm + 3];
                float b0 = Ws[kk * TgN + tn], b1 = Ws[kk * TgN + tn + 1], b2 = Ws[kk * TgN + tn + 2], b3 = Ws[kk * TgN + tn + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }
        StoreTile(output, M, N, m0 + tm, n0 + tn, c00, c01, c02, c03);
        StoreTile(output, M, N, m0 + tm + 1, n0 + tn, c10, c11, c12, c13);
        StoreTile(output, M, N, m0 + tm + 2, n0 + tn, c20, c21, c22, c23);
        StoreTile(output, M, N, m0 + tm + 3, n0 + tn, c30, c31, c32, c33);
    }
}
