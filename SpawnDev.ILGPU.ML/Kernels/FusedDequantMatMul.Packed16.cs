using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using U4 = SpawnDev.ILGPU.ML.Trellis2.U4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// A prompt's rows as fp16 times packed weights that are unpacked inside the cores, a tile ahead of the products (MmaPacked), instead of all weights written out as fp16 for each product and read again for every 128 rows. The same words are
// multiplied in the same order, so with fp32 sums every output keeps its bits.
public partial class FusedDequantMatMul
{
    /// <summary>
    /// Prompts unpack their weights inside the cores (CUDA with tensor cores). null, the default: where it was measured faster, on an RTX 4070 and an RTX 2060 (<see cref="PacksInside"/>); 1: Q4_K, Q5_K, Q6_K, Q8_0 and Q4_0 always, on Turing by
    /// kernels of its own; 2: the same with sums in fp16 over 32 products as well (<see cref="HalfSums"/>); 0: never. Env GGUF_PACKED16. The weights are the fp16 values of the written-out way, multiplied and added in its order: the same bits, unless
    /// the product is cut over K, which adds the slices up at the end.
    /// </summary>
    public static int? Packed16 = int.TryParse(Environment.GetEnvironmentVariable("GGUF_PACKED16"), out int packed16) ? packed16 : null;

    /// <summary>
    /// Where <see cref="Packed16"/> = null takes it. MEASURED (RTX 4070, 12-29, five shapes from 2560 -> 2048 to 10240 -> 2560), us a product before -> with it: Q8_0 3072 -> 9216 with 16 / 96 / 256 / 1,024 rows 414 -> 159, 428 -> 193, 583 -> 384,
    /// 1,446 -> 1,323; Q5_K 702 -> 186, 721 -> 236, 871 -> 452, 1,735 -> 1,490; Q4_0 (from 33 rows, below it the 32-row tiles) 311 -> 184, 532 -> 370, 1,415 -> 1,314; Q6_K 346 -> 194, 557 -> 417, but 1,397 -> 1,474. Q4_K has the 16-bit kernel
    /// (<see cref="Act16"/>), which is faster at every size it takes; the products too small for it go here with 32-row tiles.
    /// Turing has no such kernel: Q4_K_M models (Q4_K and Q6_K) on an RTX 2060 read 48 / 256 / 512 / 1,024 tokens 1.17 to 1.27 / 1.42 to 1.54 / 1.09 to 1.16 / 0.97 to 1.02 times as fast with it, Q8_0 ones 1.00 to 1.02 (Lore, 12-29);
    /// Qwen4's Q8_0 and Q5_K matrices at 256 rows 1.2 to 3.7 times (8192 -> 260 830 us -> 224, 2048 -> 12288 1,372 -> 703), its Q2 file 303 / 314 -> 347 / 352 tokens a second, Q4 184 / 185 -> 193 / 197 (Lore, 12-30).
    /// </summary>
    private static bool PacksInside(GGMLType type, int M, int K, int N, bool turing) => MmaScratchMinRows == null && HalfSums == 0 && !(Int8ActGemv && Int8ActGemm) && M > RowsMax && (turing ? type is GGMLType.Q4_K or GGMLType.Q6_K or GGMLType.Q5_K or GGMLType.Q8_0 or GGMLType.Q8_0G && M <= 512
        : type switch { GGMLType.Q5_K or GGMLType.Q8_0 or GGMLType.Q8_0G => true, _ when M <= 64 && !LargeForFewRows(M, K, N) => false, GGMLType.Q4_0 => true, GGMLType.Q6_K => M > 32 ? M <= 512 : SmallTiles(type, M, N, turing), GGMLType.Q4_K => SmallTiles(type, M, N, turing) && !Act16Wanted(M, K, N), _ => false });

    // Q4_K, Q6_K and Q4_0 have 32-row tiles that do all in one launch, without packing the rows first: faster for the small matrices. MEASURED (RTX 4070), us with them -> inside the cores, 16 / 48 rows: 1536 -> 256 13 -> 19, 14 -> 20;
    // 1536 -> 1536 20 -> 21, 37 -> 25 (Q4_K), 18 -> 22, 36 -> 25 (Q4_0); 2048 -> 2048 28 -> 23, 48 -> 32.
    private static bool LargeForFewRows(int M, int K, int N) => (long)K * N >= (M > 32 ? 2_000_000 : 4_000_000);

    /// <summary>
    /// Up to how many rows <see cref="Packed16"/> takes tiles of 32 rows instead of 128 (env GGUF_PACKED16_M32, 0: none); null, the default: where it was measured faster. The numbers are the same either way, bit for bit, unless the product is
    /// cut over K differently.
    /// </summary>
    public static int? Packed16SmallTiles = int.TryParse(Environment.GetEnvironmentVariable("GGUF_PACKED16_M32"), out int smallTiles) ? smallTiles : null;

    // A 128-row tile does all its products for 16 rows as well. MEASURED (RTX 4070, 12-29), us a product with 16 / 32 / 48 / 64 rows, the way before -> 32-row tiles, 3072 -> 9216: Q5_K 188 -> 91, 194 -> 109, 232 -> 194, 233 -> 197; Q8_0 163 -> 78, 171 -> 94,
    // 180 -> 168, 182 -> 170; Q4_0 114 -> 73, 118 -> 89, 179 -> 157, 181 -> 158; Q6_K 154 -> 132, 155 -> 162, then slower; 2560 -> 2048: Q4_K 32 -> 24, 35 -> 28 (the 16-bit kernel from 48 rows on: 36, 37 against 36, 39), Q6_K 42 -> 33, 44 -> 36.
    // Turing: MEASURED (RTX 2060, Lore, 12-29) with 16 tokens Qwen3 4B 271 -> 328 tokens a second, Llama 3.2 3B 315 -> 406; with 48 no difference beyond the scatter; 32 not measured.
    private static bool SmallTiles(GGMLType type, int M, int N, bool turing) => Packed16SmallTiles is { } most ? M <= most : turing && type != GGMLType.Q6_K ? M <= 32 : (type == GGMLType.Q6_K ? M <= 16 || M <= 32 && N <= 4096 : M <= 64);

    private readonly Dictionary<(GGMLType Type, bool Half, bool Turing, bool Small, GateKind Gate), Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, FV, FV, FV, int, int, int, int>> _packed16By16 = new();
    private readonly Dictionary<(GGMLType Type, bool Half, bool Turing, bool Small, GateKind Gate), Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView<int>, ArrayView<int>, FV, FV, FV, int, int, int, int>> _packed16By4 = new();

    private bool TryPacked16(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type, ArrayView1D<byte, Stride1D.Dense> up = default, GateKind gate = GateKind.None)
    {
        if (TryWholeRows(input, weight, output, M, K, N, type, up, gate)) return true;
        bool by16 = type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q8_0G; if (Packed16 == 0 || Packed16 == null && !PacksInside(type, M, K, N, ForceSm75Mma || !CudaCaps.TensorCores(_accelerator)) || M <= 1 || !by16 && type is not (GGMLType.Q6_K or GGMLType.Q8_0 or GGMLType.Q4_0) || !EnableMmaGemm || K % (type is GGMLType.Q8_0 or GGMLType.Q4_0 ? 32 : 256) != 0 || (long)M * K > int.MaxValue / 2 || !CudaCaps.TuringTensorCores(_accelerator)) return false;
        bool turing = ForceSm75Mma || !CudaCaps.TensorCores(_accelerator);
        if ((((IContiguousArrayView)weight.BaseView).IndexInBytes & (by16 ? 15 : 3)) != 0) return false;
        bool gated = gate != GateKind.None, small = SmallTiles(type, M, N, turing); int high = small ? 32 : 128, tiles = (M + high - 1) / high * ((N + 127) / 128);
        if (gated && (((IContiguousArrayView)up.BaseView).IndexInBytes & (by16 ? 15 : 3)) != 0) return false; if (gated) tiles = (M + high - 1) / high * ((N + 63) / 64);
        if (Rows16 && type == GGMLType.Q6_K && !small && !turing && Packed16 != 2) { Q6RowsProduct(input, weight, output, M, K, N, tiles, up, gate); return true; }
        bool half = Packed16 == 2; long aWords = (long)M * K / 2, mn = (long)M * N; var a16 = GrowScratch(ref _scratchA16, aWords); FV scale;
        if (half)
        {
            scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>();
            (_packScaled ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, int, int>(PackScaledImpl))(new KernelConfig(M, 256), input.SubView(0, (long)M * K), a16.View.BaseView, scale, K, HalfTop);
        }
        else
        {
            scale = PackRows(input, a16.View.BaseView, M, K);
        }
        // a core works on two groups: one waits for its own loads half of the time (32-row tiles: 22 KB of shared memory, so four fit)
        int groups = !KqSplitK && !EvenTiles ? tiles : SharedGroups((M + high - 1) / high, tiles / ((M + high - 1) / high), K / 32, _accelerator.NumMultiprocessors, small ? Tiles32 : Tiles128, InStep(M, K)); bool shared = groups != tiles; var parts = PartsOf(shared, groups, high);
        var a = a16.View.SubView(0, aWords).Cast<uint, U4>(); var config = new KernelConfig(groups, MmaPacked.Threads); var key = (type, half, turing, small, gate); if (!gated) up = weight;
        if (by16)
        {
            if (!_packed16By16.TryGetValue(key, out var kernel))
                _packed16By16[key] = kernel = gate switch { GateKind.Silu => Packed16Of16<Gates.Silu>(type, half, turing, small), GateKind.GeluTanh => Packed16Of16<Gates.GeluTanh>(type, half, turing, small), GateKind.Gelu => Packed16Of16<Gates.Gelu>(type, half, turing, small), _ => Packed16Of16<Gates.None>(type, half, turing, small) };
            kernel(config, a, weight.BaseView.Cast<W16>(), up.BaseView.Cast<W16>(), scale, output, parts, M, K, N, groups);
        }
        else
        {
            if (!_packed16By4.TryGetValue(key, out var kernel))
                _packed16By4[key] = kernel = gate switch { GateKind.Silu => Packed16Of4<Gates.Silu>(type, half, turing, small), GateKind.GeluTanh => Packed16Of4<Gates.GeluTanh>(type, half, turing, small), GateKind.Gelu => Packed16Of4<Gates.Gelu>(type, half, turing, small), _ => Packed16Of4<Gates.None>(type, half, turing, small) };
            kernel(config, a, weight.BaseView.Cast<int>(), up.BaseView.Cast<int>(), scale, output, parts, M, K, N, groups);
        }
        if (shared) JoinParts(parts, scale, output, M, N, K / 32, tiles, groups, high, small ? 16 : 32, gate);
        LastGemmKernel = $"mma-packed16-{type}{(small ? "-m32" : "")}{(turing ? "-sm75" : "")}{(half ? "-half" : "")}{(shared ? "-shared" : "")}{(gated ? "-gated" : "")}"; return true;
    }

    // Q6_K for more than a few rows: the rows laid out as the tensor instructions take them (MmaPacked.Q6KRows says why), filled up to whole tiles of 128. The same bits as the staged kernel's, unless the product is cut over K differently
    private void Q6RowsProduct(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, int tiles, ArrayView1D<byte, Stride1D.Dense> up, GateKind gate)
    {
        const int rows = 128; int down = (M + rows - 1) / rows, steps = K / 32; long words = (long)down * rows * K / 2;
        var a16 = GrowScratch(ref _scratchA16, words).View.SubView(0, words); var scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>();
        bool half = Rows16Half;      // sums in fp16 over 32 products: off by default, it rounds more, and whole models read no faster with it (12-31, Gemma 3 4B and Gemma 4 E4B, 256 to 1,000 tokens)
        if (half) (_packRowsHalf ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, int, int, int>(PackRowsHalfImpl))(new KernelConfig(down * rows, 256), input.SubView(0, (long)M * K), a16.BaseView, scale, M, K, HalfTop);
        else (_packFragments ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, int, int>(PackRowsFragmentsImpl))(new KernelConfig(down * rows, 256), input.SubView(0, (long)M * K), a16.BaseView, scale, M, K);
        int groups = !KqSplitK && !EvenTiles ? tiles : SharedGroups(down, tiles / down, steps, _accelerator.NumMultiprocessors, half ? Tiles128OfQ6RowsHalf : Tiles128OfQ6Rows, InStep(M, K)); bool shared = groups != tiles; var parts = PartsOf(shared, groups, rows);
        var a = a16.BaseView.Cast<W16>(); var w = weight.BaseView.Cast<int>(); var config = new KernelConfig(groups, MmaPacked.RowsThreads);
        if (gate != GateKind.None)
        {
            if (!_q6RowsGated.TryGetValue((gate, half), out var product)) _q6RowsGated[(gate, half)] = product = gate switch { GateKind.Silu => Q6RowsGated<Gates.Silu>(half), GateKind.GeluTanh => Q6RowsGated<Gates.GeluTanh>(half), _ => Q6RowsGated<Gates.Gelu>(half) };
            product(config, a, w, up.BaseView.Cast<int>(), scale, output, parts, M, K, N, groups);
        }
        else
        {
            ref var kernel = ref (half ? ref _q6RowsHalf : ref _q6Rows);
            kernel ??= _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<int>, FV, FV, FV, int, int, int, int>(half ? MmaPacked.Q6KRowsHalf : MmaPacked.Q6KRows);
            kernel(config, a, w, scale, output, parts, M, K, N, groups);
        }
        if (shared) JoinParts(parts, scale, output, M, N, steps, tiles, groups, rows, 8, gate);
        LastGemmKernel = "mma-packed16-Q6_K-rows" + (half ? "-half" : "") + (shared ? "-shared" : "") + (gate != GateKind.None ? "-gated" : "");
    }

    private Action<KernelConfig, FV, ArrayView<uint>, FV, int, int>? _packFragments;
    private Action<KernelConfig, ArrayView<W16>, ArrayView<int>, FV, FV, FV, int, int, int, int>? _q6Rows, _q6RowsHalf;
    private readonly Dictionary<(GateKind Gate, bool Half), Action<KernelConfig, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, FV, FV, int, int, int, int>> _q6RowsGated = new();
    private Action<KernelConfig, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, FV, FV, int, int, int, int> Q6RowsGated<TG>(bool half) where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, FV, FV, int, int, int, int>(half ? MmaPacked.Q6KRowsHalfSwiGLU<TG> : MmaPacked.Q6KRowsSwiGLU<TG>);

    // PackRowsImpl (a group a row, only rows over fp16's range are divided) with the fragments' places of PackRowsHalfImpl; rows from M on are zeros
    private static void PackRowsFragmentsImpl(FV x, ArrayView<uint> o, FV scale, int M, int K)
    {
        int m = Grid.IdxX, tid = Group.IdxX, threads = Group.Dimension.X; long row = (long)m * K; float most = 0f; bool real = m < M;
        long to = (long)(m >> 6) * (K >> 5) * 1024 + ((m >> 4) & 3) * 128 + (m & 7) * 16 + ((m >> 3) & 1);
        for (int i = tid; i < K >> 1; i += threads)
        {
            float a = real ? x[row + 2 * i] : 0f, b = real ? x[row + 2 * i + 1] : 0f; most = MathF.Max(most, MathF.Max(MathF.Abs(a), MathF.Abs(b)));
            int word = i & 7; o[to + (i >> 4) * 1024L + ((i >> 3) & 1) * 512 + (word & 3) * 4 + 2 * (word >> 2)] = Halves(a, b);
        }
        if (!Group.BarrierOr(most >= Fp16Ends)) { if (tid == 0 && real) scale[m] = 1f; return; }
        most = GroupExtensions.AllReduce<float, MaxFloat>(most); RangeOf(most, out float up, out float down); if (tid == 0) scale[m] = down;      // only a real row gets here
        for (int i = tid; i < K >> 1; i += threads) { int word = i & 7; o[to + (i >> 4) * 1024L + ((i >> 3) & 1) * 512 + (word & 3) * 4 + 2 * (word >> 2)] = Halves(x[row + 2 * i] * up, x[row + 2 * i + 1] * up); }
    }

    private Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, FV, FV, FV, int, int, int, int> Packed16Of16<TG>(GGMLType type, bool half, bool turing, bool small) where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, FV, FV, FV, int, int, int, int>(type switch
        {
            GGMLType.Q4_K => Pick(small, turing, half, MmaPacked.Q4K<TG>, MmaPacked.Q4KHalf<TG>, MmaPacked.Q4KSm75<TG>, MmaPacked.Q4KHalfSm75<TG>, MmaPacked.Q4KM32<TG>, MmaPacked.Q4KHalfM32<TG>, MmaPacked.Q4KSm75M32<TG>, MmaPacked.Q4KHalfSm75M32<TG>),
            GGMLType.Q8_0G => Pick(small, turing, half, MmaPacked.Q8G<TG>, MmaPacked.Q8GHalf<TG>, MmaPacked.Q8GSm75<TG>, MmaPacked.Q8GHalfSm75<TG>, MmaPacked.Q8GM32<TG>, MmaPacked.Q8GHalfM32<TG>, MmaPacked.Q8GSm75M32<TG>, MmaPacked.Q8GHalfSm75M32<TG>),
            _ => Pick(small, turing, half, MmaPacked.Q5K<TG>, MmaPacked.Q5KHalf<TG>, MmaPacked.Q5KSm75<TG>, MmaPacked.Q5KHalfSm75<TG>, MmaPacked.Q5KM32<TG>, MmaPacked.Q5KHalfM32<TG>, MmaPacked.Q5KSm75M32<TG>, MmaPacked.Q5KHalfSm75M32<TG>),
        });

    private Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView<int>, ArrayView<int>, FV, FV, FV, int, int, int, int> Packed16Of4<TG>(GGMLType type, bool half, bool turing, bool small) where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView1D<U4, Stride1D.Dense>, ArrayView<int>, ArrayView<int>, FV, FV, FV, int, int, int, int>(type switch
        {
            GGMLType.Q6_K => Pick(small, turing, half, MmaPacked.Q6K<TG>, MmaPacked.Q6KHalf<TG>, MmaPacked.Q6KSm75<TG>, MmaPacked.Q6KHalfSm75<TG>, MmaPacked.Q6KM32<TG>, MmaPacked.Q6KHalfM32<TG>, MmaPacked.Q6KSm75M32<TG>, MmaPacked.Q6KHalfSm75M32<TG>),
            GGMLType.Q8_0 => Pick(small, turing, half, MmaPacked.Q80<TG>, MmaPacked.Q80Half<TG>, MmaPacked.Q80Sm75<TG>, MmaPacked.Q80HalfSm75<TG>, MmaPacked.Q80M32<TG>, MmaPacked.Q80HalfM32<TG>, MmaPacked.Q80Sm75M32<TG>, MmaPacked.Q80HalfSm75M32<TG>),
            _ => Pick(small, turing, half, MmaPacked.Q40<TG>, MmaPacked.Q40Half<TG>, MmaPacked.Q40Sm75<TG>, MmaPacked.Q40HalfSm75<TG>, MmaPacked.Q40M32<TG>, MmaPacked.Q40HalfM32<TG>, MmaPacked.Q40Sm75M32<TG>, MmaPacked.Q40HalfSm75M32<TG>),
        });

    // in the generator's order: fp32 sums, half, Turing, Turing half; then the same with 32-row tiles
    private static T Pick<T>(bool small, bool turing, bool half, params T[] kernels) => kernels[(small ? 4 : 0) + (turing ? 2 : 0) + (half ? 1 : 0)];
}
