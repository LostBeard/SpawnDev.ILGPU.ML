using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>How much the products of a language model with quantized weights may round (<see cref="FusedDequantMatMul.Rounding"/>).</summary>
public enum ProductRounding
{
    /// <summary>As much as llama.cpp's own kernels: the inputs of a prompt's products in 8 bits with a step size for 32 values, where that is faster. Never more. The default.</summary>
    LikeLlamaCpp,
    /// <summary>Inputs in 16 bits or more everywhere: scores next to those of the fp32 kernels, prompts read more slowly.</summary>
    Exact,
}

// A prompt's rows times a Q4_K matrix with the inputs as llama.cpp's CUDA backend has them (ggml's q8_1). TJ, 2026-12-31: "I am willing to allow our quality to go down to llama.cpp's but no lower. We can have the option for the slower
// but higher quality options if they are available and default to the same quality as llama.cpp/Unsloth."
public partial class FusedDequantMatMul
{
    /// <summary>
    /// What a language model's products may round: as much as llama.cpp's (<see cref="ProductRounding.LikeLlamaCpp"/>, the default) or less, for less speed (<see cref="ProductRounding.Exact"/>). For all models of a process; set it before the first prompt.
    /// Env GGUF_ROUNDING=exact. A single token's products have 16-bit inputs either way on CUDA, that costs no time there; in a browser they gain by 8 bits (<see cref="OneTokenIn8Bits"/>), and beside a draft model one token has to run on the kernels for several (<see cref="TokensAlike"/>), which gain much.
    /// </summary>
    public static ProductRounding Rounding = string.Equals(Environment.GetEnvironmentVariable("GGUF_ROUNDING"), "exact", StringComparison.OrdinalIgnoreCase) ? ProductRounding.Exact : ProductRounding.LikeLlamaCpp;

    /// <summary>Prompts over Q4_K weights with 8-bit inputs on the tensor cores (CUDA sm_80+): true for all it can take, false for none, null: where <see cref="Rounding"/> allows it and it is faster. Env GGUF_ROWS8=1 / 0.</summary>
    internal static bool? Rows8 = Environment.GetEnvironmentVariable("GGUF_ROWS8") switch { "1" => true, "0" => false, _ => null };
    private const int Rows8MostK = 32768;
    private static bool Rows8Wanted(int M, int K, int N) => K <= Rows8MostK && M > RowsMax && (Rows8 ?? (Rounding == ProductRounding.LikeLlamaCpp && Act16 == null && !Rows16Half && Rows8Faster(M, K, N)));

    /// <summary>
    /// Where 8-bit inputs are the faster way for a Q4_K prompt; elsewhere the more exact kernels stay. MEASURED 2026-12-31 (RTX 4070, us a product with its rounding, the exact way / this; 128, 256 and 512 rows): 3072 -> 9216 160 / 133, 288 / 227, 589 / 446;
    /// 9216 -> 3072 156 / 127, 294 / 233, 589 / 456; 2560 -> 9728 141 / 107, 252 / 206, 492 / 369; 2560 -> 2560 57 / 60, 86 / 69, 185 / 128; 1024 -> 4096 41 / 35, 75 / 62, 162 / 96; 1024 -> 1024 26 / 30, 39 / 32, 56 / 40; 2048 -> 512 26 / 35, 40 / 41, 88 / 61.
    /// Up to 64 rows (tiles of 64), 32 / 40 / 48 / 64 rows: 2560 -> 9728 62 / 58, 92 / 59, 105 / 59, 105 / 59; 9216 -> 3072 76 / 76, 118 / 77, 108 / 78, 111 / 78; 2560 -> 2560 28 / 38, 38 / 38, 43 / 38, 44 / 38; 2048 -> 2048 at 64 33 / 37; 16 rows of 2560 -> 9728 43 / 57.
    /// Again on 2027-01-01, without conversions (Benchmark_Rows8OfShortPrompts), 24 / 32 / 40 / 48 / 64 rows: 2560 -> 9728 53 / 57, 62 / 57, 89 / 58, 105 / 59, 107 / 61; 9728 -> 2560 71 / 69, 78 / 69, 108 / 69, 95 / 70, 98 / 70; 4096 -> 2560 25 / 42, 36 / 43, 48 / 43, 49 / 43, 50 / 43; 2560 -> 1024 28 / 30 at 64.
    /// </summary>
    internal static bool Rows8Faster(int M, int K, int N) => M <= 64 ? M > 32 && ((long)K * N >= 10_000_000 || M > 40 && (long)K * N >= 6_500_000) || Rows8OfFew && M > 28 && (long)K * N >= 10_000_000 || M > (Rows8OfFew ? K > N || (long)K * N >= 28_000_000 ? 12 : 16 : 28) && (long)K * N >= 20_000_000
        : (long)M * K * N >= 190_000_000 && (M > 256 || M > 128 && N >= 1024 || (long)K * N >= 10_000_000 || N >= 4096);

    private Action<KernelConfig, FV, ArrayView<uint>, FV, ArrayView<uint>, FV, int, int, int>? _quantRows8;
    private readonly Dictionary<(GGMLType Type, int High), Action<KernelConfig, ArrayView<W16>, FV, ArrayView<uint>, FV, ArrayView<W16>, FV, FV, int, int, int, int>> _s8Rows = new();
    private readonly Dictionary<(GateKind Gate, int High), Action<KernelConfig, ArrayView<W16>, FV, ArrayView<uint>, FV, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>> _s8RowsGated = new();
    private MemoryBuffer1D<uint, Stride1D.Dense>? _s8Az;

    /// <summary>The same over Q5_K weights, for more than 64 rows: true for all it can take, false for none, null: where <see cref="Rounding"/> allows it and it is faster. Env GGUF_ROWS8_OF_Q5K=1 / 0.</summary>
    internal static bool? Rows8OfQ5K = Environment.GetEnvironmentVariable("GGUF_ROWS8_OF_Q5K") switch { "1" => true, "0" => false, _ => null };
    /// <summary>
    /// Where that is the faster way. MEASURED 2026-12-31 (RTX 4070, Benchmark_Rows8OfQ5K, us a product with its rounding, the fp16 kernels / this; 128, 256, 512 and 1,024 rows): 1024 -> 6144 89 / 61, 138 / 94, 238 / 157, 372 / 264; 1024 -> 2048 43 / 31, 64 / 36, 88 / 67, 142 / 104;
    /// 2048 -> 1024 42 / 35, 59 / 58, 90 / 68, 156 / 126; 1024 -> 1024 32 / 31, 44 / 33, 65 / 40, 89 / 73; 2560 -> 2560 75 / 63, 126 / 71, 207 / 135, 393 / 258; 4096 -> 4096 144 / 103, 253 / 164, 496 / 305, 937 / 603. Smaller matrices and fewer rows: not measured, they stay.
    /// </summary>
    internal static bool Rows8OfQ5KFaster(int M, int K, int N) => M > 96 && (long)K * N >= 1_000_000;
    private bool TryRows8OfQ5K(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type)
    {
        if (type != GGMLType.Q5_K || M <= 64 || K % 256 != 0 || K > Rows8MostK || (M + 127L) * K > int.MaxValue / 2 || !CudaCaps.TensorCores(_accelerator) || !CanShuffle32 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 15) != 0) return false;
        if (!(Rows8OfQ5K ?? (Rounding == ProductRounding.LikeLlamaCpp && Rows8OfQ5KFaster(M, K, N) && EnableMmaGemm && !ForceSm75Mma && Act16 == null && Packed16 == null && Packed16SmallTiles == null && MmaScratchMinRows == null && HalfSums == 0 && !Rows16Half && !(Int8ActGemv && Int8ActGemm)))) return false;
        Rows8Product(input, weight, output, M, K, N, default, GateKind.None, GGMLType.Q5_K); return true;
    }

    /// <summary>The same over Q6_K weights, as they lie in the file: true for all it can take, false for none, null: where <see cref="Rounding"/> allows it and it is faster. Env GGUF_ROWS8_OF_Q6K=1 / 0.</summary>
    internal static bool? Rows8OfQ6K = Environment.GetEnvironmentVariable("GGUF_ROWS8_OF_Q6K") switch { "1" => true, "0" => false, _ => null };
    /// <summary>
    /// Where that is the faster way. MEASURED 2027-01-01 (RTX 4070, Benchmark_Rows8OfQ6K, us a product with its rounding, the way without it / this; 128, 256 and 512 rows): 9216 -> 3072 185 / 160, 356 / 293, 552 / 582; 14336 -> 4096 352 / 299, 726 / 572, 1,099 / 1,163;
    /// 9728 -> 2560 156 / 138, 301 / 269, 509 / 545; 2560 -> 2560 61 / 73, 94 / 81, 126 / 154; 4096 -> 1024 47 / 47, 69 / 68, 104 / 130; 1024 -> 1024 31 / 35, 35 / 36, 39 / 44. For more than 320 rows the weights written out as int8 are faster (<see cref="Rows8Of8Faster"/>).
    /// Short prompts (Benchmark_Rows8OfShortPrompts), 32 / 40 / 48 / 64 / 96 rows: 9728 -> 2560 94 / 87, 129 / 87, 155 / 86, 155 / 86, 157 / 139; 2560 -> 9728 69 / 73, 102 / 73, 160 / 73, 161 / 74, 163 / 136; 14336 -> 4096 210 / 206, 357 / 207, 364 / 207, 364 / 208, 368 / 305;
    /// 4096 -> 2560 42 / 47, 58 / 47, 78 / 47, 78 / 48, 79 / 73; 2560 -> 1024 17 / 29, 26 / 28, 37 / 28, 38 / 28, 38 / 39.
    /// </summary>
    internal static bool Rows8OfQ6KFaster(int M, int K, int N) => M <= 64 ? M > 40 && (long)K * N >= 2_000_000 || M > 32 && (long)K * N >= 8_000_000 || Rows8OfFew && M > (K > N ? 12 : 24) && (long)K * N >= 20_000_000 : M <= 320 && (long)K * N >= (M > 192 ? 6_000_000 : 10_000_000);
    private bool TryRows8OfQ6K(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type)
    {
        if (type != GGMLType.Q6_K || M <= RowsMax || N < 2 || K % 256 != 0 || K > Rows8MostK || (M + 127L) * K > int.MaxValue / 2 || !CudaCaps.TensorCores(_accelerator) || !CanShuffle32 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 15) != 0) return false;
        if (!(Rows8OfQ6K ?? (Rounding == ProductRounding.LikeLlamaCpp && Rows8OfQ6KFaster(M, K, N) && EnableMmaGemm && !ForceSm75Mma && Act16 == null && Packed16 == null && Packed16SmallTiles == null && MmaScratchMinRows == null && HalfSums == 0 && !Rows16Half && !(Int8ActGemv && Int8ActGemm)))) return false;
        Rows8Product(input, weight, output, M, K, N, default, GateKind.None, GGMLType.Q6_K); return true;
    }

    /// <summary>Tiles of 48, 32 and 16 rows for prompts that short (A/B, benchmarks). Env GGUF_ROWS8_FEW=0.</summary>
    internal static bool Rows8OfFew = Environment.GetEnvironmentVariable("GGUF_ROWS8_FEW") != "0";

    /// <summary>Threads that round a row, a group a row: 256 go through 9,728 values in 38 turns, one after another, which few rows do not make up for by their number. Env GGUF_ROWS8_ROUNDING: another number for all (A/B).</summary>
    private int RoundingThreads(int M, int K) => RoundingThreadsAsked ?? (M <= 64 && _accelerator.MaxGroupSize.X >= 1024 ? M <= 32 ? 1024 : 512 : 256);
    internal static int? RoundingThreadsAsked = int.TryParse(Environment.GetEnvironmentVariable("GGUF_ROWS8_ROUNDING"), out int roundingThreads) ? roundingThreads : null;

    private void Rows8Product(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, ArrayView1D<byte, Stride1D.Dense> up, GateKind gate, GGMLType type = GGMLType.Q4_K)
    {
        // high: rows of a tile; the rounded rows lie 64 together in any case, a tile of 48, 32 or 16 is the first of them
        bool few = Rows8OfFew && type != GGMLType.Q5_K; int high = few && M <= 16 ? 16 : few && M <= 32 ? 32 : few && M <= 48 ? 48 : M <= 64 ? 64 : MmaS8Gemm.BM, down = (M + high - 1) / high, laid = Math.Max(64, down * high), steps = K / MmaS8Gemm.BK, tiles = down * (gate != GateKind.None ? N / 64 : (N + MmaS8Gemm.BN - 1) / MmaS8Gemm.BN); long values = (long)laid * K, sums = (long)laid * ((K + 511) >> 9) * 8;
        var qs = GrowScratch(ref _s8A, values / 4).View.SubView(0, values / 4); var ds = GrowScratch(ref _s8As, values / 32).View.SubView(0, values / 32).Cast<uint, float>(); var z = GrowScratch(ref _s8Az, sums).View.SubView(0, sums).BaseView; var scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>();
        (_quantRows8 ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, ArrayView<uint>, FV, int, int, int>(QuantizeRows8Impl))(new KernelConfig(down * high, RoundingThreads(M, K)), input.SubView(0, (long)M * K), qs.BaseView, ds, z, scale, M, K, type == GGMLType.Q6_K ? 0 : 1);
        var costs = high switch { <= 32 when type == GGMLType.Q6_K => Tiles32Of6, 16 => Tiles16OfRows8, 32 => Tiles32OfRows8, 48 or 64 => Tiles64OfRows8, _ => Tiles128OfRows8 };
        // 16 rows wait for memory, and a group a core reads fastest: of 1, 2 and 4 a core and a group a tile it was the first or level in all ten sizes of Benchmark_ShortPromptsFromMemory (RTX 4070; 4096 -> 2 x 14336: 177 us, 195 a tile each)
        int cores = _accelerator.NumMultiprocessors, groups = !EvenTiles ? tiles : high == 16 && down == 1 && tiles > cores && ProductGroups == null ? cores : SharedGroups(down, tiles / down, steps, cores, costs, InStep(M, K)); bool shared = groups != tiles; var parts = PartsOf(shared, groups, high);
        var a = qs.BaseView.Cast<W16>(); var w = weight.BaseView.Cast<W16>(); var config = new KernelConfig(groups, high <= 64 ? MmaS8Gemm.Threads / 2 : MmaS8Gemm.Threads);
        if (gate != GateKind.None)
        {
            if (!_s8RowsGated.TryGetValue((gate, high), out var product)) _s8RowsGated[(gate, high)] = product = gate switch { GateKind.Silu => Rows8Gated<Gates.Silu>(high), GateKind.GeluTanh => Rows8Gated<Gates.GeluTanh>(high), _ => Rows8Gated<Gates.Gelu>(high) };
            product(config, a, ds, z, scale, w, up.BaseView.Cast<W16>(), output, parts, M, K, N, groups);
        }
        else
        {
            if (!_s8Rows.TryGetValue((type, high), out var kernel))
                _s8Rows[(type, high)] = kernel = _accelerator.LoadStreamKernel<ArrayView<W16>, FV, ArrayView<uint>, FV, ArrayView<W16>, FV, FV, int, int, int, int>((type, high) switch
                {
                    (GGMLType.Q6_K, 16) => MmaS8Gemm.S8Q6KRowsM16, (GGMLType.Q6_K, 32) => MmaS8Gemm.S8Q6KRowsM32, (GGMLType.Q6_K, 48) => MmaS8Gemm.S8Q6KRowsM48, (GGMLType.Q6_K, 64) => MmaS8Gemm.S8Q6KRowsM64, (GGMLType.Q6_K, _) => MmaS8Gemm.S8Q6KRows,
                    (GGMLType.Q5_K, _) => MmaS8Gemm.S8Q5KRows, (_, 16) => MmaS8Gemm.S8Q4KRowsM16, (_, 32) => MmaS8Gemm.S8Q4KRowsM32, (_, 48) => MmaS8Gemm.S8Q4KRowsM48, (_, 64) => MmaS8Gemm.S8Q4KRowsM64, _ => MmaS8Gemm.S8Q4KRows,
                });
            kernel(config, a, ds, z, scale, w, output, parts, M, K, N, groups);
        }
        if (shared) JoinParts(parts, scale, output, M, N, steps, tiles, groups, high, 8, gate);
        LastGemmKernel = (type switch { GGMLType.Q6_K => "mma-s8-q6k-rows", GGMLType.Q5_K => "mma-s8-q5k-rows", _ => "mma-s8-q4k-rows" }) + (high < 128 ? $"-m{high}" : "") + (shared ? "-shared" : "") + (gate != GateKind.None ? "-gated" : "");
    }

    private Action<KernelConfig, ArrayView<W16>, FV, ArrayView<uint>, FV, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int> Rows8Gated<TG>(int high) where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, FV, ArrayView<uint>, FV, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>(high switch { 16 => MmaS8Gemm.S8Q4KRowsM16SwiGLU<TG>, 32 => MmaS8Gemm.S8Q4KRowsM32SwiGLU<TG>, 48 => MmaS8Gemm.S8Q4KRowsM48SwiGLU<TG>, 64 => MmaS8Gemm.S8Q4KRowsM64SwiGLU<TG>, _ => MmaS8Gemm.S8Q4KRowsSwiGLU<TG> });

    // A group a row (rows behind the last: zeros), a warp 32 values: q = round(x / d), d = their largest / 127, ggml's q8_1. The bytes go where the tensor instructions take them (S8Q4KRows), four of a lane quartet in one store. The steps, and
    // the negated sums in fp16, are multiplied by the power of two that brings the row's largest value to between 512 and 1,024 (32 of them stay below 32,768); scale: what undoes it.
    private static void QuantizeRows8Impl(FV x, ArrayView<uint> qs, FV ds, ArrayView<uint> z, FV scale, int M, int K, int paired)
    {
        var step = SharedMemory.Allocate<float>(Rows8MostK / 32); var sums = SharedMemory.Allocate<int>(Rows8MostK / 32);
        int m = Grid.IdxX, tid = Group.IdxX, threads = Group.Dimension.X, lane = tid & 31, blocks = K >> 5, wide = (K + 511) >> 9; bool real = m < M; long row = (long)m * K, part64 = m >> 6, place = ((m >> 4) & 3) * 128 + (m & 7) * 16 + ((m >> 3) & 1);
        for (int k = tid; k < K; k += threads)
        {
            float v = real ? x[row + k] : 0f, amax = MathF.Abs(v); for (int off = 16; off > 0; off >>= 1) amax = MathF.Max(amax, Warp.ShuffleXor(amax, off));
            float d = amax / 127f; int q = 0; if (d > 0f) { float t = v / d; q = (int)(t + (t >= 0f ? .5f : -.5f)); }
            uint four = (uint)(q & 0xFF) << (lane & 3) * 8; int sum = q; four |= Warp.ShuffleXor(four, 1); four |= Warp.ShuffleXor(four, 2); for (int off = 16; off > 0; off >>= 1) sum += Warp.ShuffleXor(sum, off);
            int b = k >> 5, word = lane >> 2; if ((lane & 3) == 0) qs[(part64 * blocks + b) * 512 + place + (paired != 0 ? (word >> 1) * 4 + 2 * (word & 1) : (word & 3) * 4 + 2 * (word >> 2))] = four;
            if (lane == 0) { step[b] = d; sums[b] = sum; }
        }
        Group.Barrier();
        float most = 0f; for (int b = tid; b < blocks; b += threads) most = MathF.Max(most, step[b]);
        most = GroupExtensions.AllReduce<float, MaxFloat>(most) * 127f;
        int e = (int)((Interop.FloatAsInt(most) >> 23) & 255); bool scales = e > 20 && e < 250;      // zero, next to nothing, or no number: as it is
        float by = scales ? Interop.IntAsFloat((uint)((254 + 9 - e) << 23)) : 1f; if (tid == 0 && real) scale[m] = scales ? Interop.IntAsFloat((uint)((e - 9) << 23)) : 1f;
        for (int b = tid; b < blocks; b += threads) ds[(part64 * blocks + b) * 64 + (m & 63)] = step[b] * by;
        for (int w = tid; w < wide * 8; w += threads)
        {
            int b0 = 2 * w, b1 = b0 + 1, word = w & 7; float first = b0 < blocks ? -(step[b0] * by * sums[b0]) : 0f, next = b1 < blocks ? -(step[b1] * by * sums[b1]) : 0f;
            z[(part64 * wide + (w >> 3)) * 512 + place + (word & 3) * 4 + 2 * (word >> 2)] = Halves(first, next);
        }
    }
}
