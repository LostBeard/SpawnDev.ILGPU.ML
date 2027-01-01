using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using U4 = SpawnDev.ILGPU.ML.Trellis2.U4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// A prompt's rows times a Q4_K matrix on the int8 tensor cores, with the ACTIVATIONS IN 16 BITS. The weights are whole numbers of four bits with a scale for 32 of them, so a product of whole numbers loses nothing
// of them; what an int8 product loses (llama.cpp's way, Int8ActGemm here) is in the activations, rounded to 255 steps. Here a value is q * amax / 32512 with q = 256 h + l, h and l int8: two products on the tensor
// cores, put together as int32 before the one conversion and scaling, which are the dear part (NVIDIA's CUDA C++ Best Practices Guide, 12.1.1: 64 conversions a clock and processor beside 1,024 int8
// multiply-adds). A value's rounding error is at most amax / 65,024 with amax the largest of its 32; the fp16 activations of the MmaKQuantGemm kernels lose up to x / 2,048 of each value x. So small values beside a
// very large one are rounded more coarsely than in fp16, but the row as a whole is not. MEASURED 2026-12-29 on real text (GGUFKVDIST, 1,500 tokens read, 300 more; KL against the plain fp32 kernels, fp16 / this /
// 8-bit activations): Gemma 3 4B 7.2E-7 / 9.9E-8 / 8.7E-4, Gemma 4 E4B 1.0E-6 / 1.7E-7 / 2.2E-3, Mistral 7B 6.8E-8 / below 1E-8 / 1.6E-4, Qwen3 4B 5.6E-8 / below 1E-8 / 2.3E-4.
public partial class FusedDequantMatMul
{
    /// <summary>Prompts over Q4_K weights with 16-bit activations on the int8 tensor cores (CUDA sm_80+): true for all it can take, false for none, null for the sizes where it is faster (<see cref="Act16Faster"/>). Env GGUF_ACT16=1 / 0.</summary>
    public static bool? Act16 = Environment.GetEnvironmentVariable("GGUF_ACT16") switch { "1" => true, "0" => false, _ => null };

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _quantA16;
    private Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, FV, FV, int, int, int, int>? _s16Q4K, _s16Q4KM32;
    private readonly Dictionary<(bool Few, GateKind Gate), Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>> _s16Q4KGated = new();

    /// <summary>Env GGUF_ROWS16=0: more than <see cref="S8M32Max"/> rows go through the kernels that stage them in shared memory, as up to 5.8.89-local.8; same bits (tests, A/B).</summary>
    internal static bool Rows16 = Environment.GetEnvironmentVariable("GGUF_ROWS16") != "0";
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _quantRows16;
    private Action<KernelConfig, ArrayView<W16>, ArrayView<long>, ArrayView<W16>, FV, FV, int, int, int, int>? _s16Rows;
    private readonly Dictionary<GateKind, Action<KernelConfig, ArrayView<W16>, ArrayView<long>, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>> _s16RowsGated = new();

    /// <summary>Rows and weights in fp16 with the tensor cores' sums in fp16 over 32 products, in place of the 16-bit integers (more than <see cref="S8M32Max"/> rows): faster, and rounds more (5.6E-4 against 4.2E-5 of the size of the products). Off. Env GGUF_ROWS16_HALF=1.</summary>
    public static bool Rows16Half = Environment.GetEnvironmentVariable("GGUF_ROWS16_HALF") == "1";
    private Action<KernelConfig, FV, ArrayView<uint>, FV, int, int, int>? _packRowsHalf;
    private Action<KernelConfig, ArrayView<W16>, FV, ArrayView<W16>, FV, FV, int, int, int, int>? _h16Rows;
    private readonly Dictionary<GateKind, Action<KernelConfig, ArrayView<W16>, FV, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>> _h16RowsGated = new();

    /// <summary>
    /// Where 16-bit activations are the faster way for a Q4_K prompt. MEASURED 2026-12-29 (RTX 4070, tools/llm-bench/prompt_products_bench.cs, 35 sizes: 1536 to 10240 wide, 32 to 512 rows): from 200 million multiply-adds on it takes
    /// 0.55 to 0.99 of the time of the fp16 kernels; below that 1.1 to 1.4 of it (its quantizing launch); and with 512 rows and a matrix of 3 million weights 1.13, where the written-out fp16 weights are already ahead.
    /// 1,024 rows (the parts a long prompt runs in), us, written out / this: 3072 x 9216 1,377 / 1,285, 9216 x 3072 1,679 / 1,490, 2560 x 2048 331 / 279.
    /// </summary>
    internal static bool Act16Faster(int M, int K, int N) => (long)M * K * N >= 190_000_000 && (M <= 256 || (long)K * N >= 8_000_000 || M >= 1024 && (long)K * N >= 5_000_000);

    // a switch that names another way (8-bit activations, no tensor cores, Turing's, a set limit for the written-out weights) is followed
    private static bool Act16Wanted(int M, int K, int N) => Act16 ?? (EnableMmaGemm && !ForceSm75Mma && MmaScratchMinRows == null && !(Int8ActGemv && Int8ActGemm) && (Act16Faster(M, K, N) || Rows8Wanted(M, K, N)));

    /// <summary>Env GGUF_EVEN_TILES=0 (and GGUF_KQ_SPLITK=0 for the packed kernels): a group a tile, nothing is shared (<see cref="SharedGroups"/>).</summary>
    public static bool EvenTiles = Environment.GetEnvironmentVariable("GGUF_EVEN_TILES") != "0";

    private bool TryAct16(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type, ArrayView1D<byte, Stride1D.Dense> up = default, GateKind gate = GateKind.None)
    {
        if (M <= 1 || type != GGMLType.Q4_K || !Act16Wanted(M, K, N) || K % 256 != 0 || (M + 127L) * K > int.MaxValue / 2 || !CudaCaps.TensorCores(_accelerator) || !CanShuffle32 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 15) != 0) return false;
        bool few = M <= S8M32Max; int rows = few ? MmaS8Gemm.BMS : MmaS8Gemm.BM, tiles = (M + rows - 1) / rows * ((N + MmaS8Gemm.BN - 1) / MmaS8Gemm.BN);
        if (gate != GateKind.None && ((((IContiguousArrayView)up.BaseView).IndexInBytes & 15) != 0 || N % 64 != 0)) return false; if (gate != GateKind.None) tiles = (M + rows - 1) / rows * (N / 64);
        if (Rows8Wanted(M, K, N)) { Rows8Product(input, weight, output, M, K, N, up, gate); return true; }
        if (!few && Rows16Half) { Rows16HalfProduct(input, weight, output, M, K, N, tiles, up, gate); return true; }
        if (!few && Rows16) { Rows16Product(input, weight, output, M, K, N, tiles, up, gate); return true; }
        int values = M * K; var qs = GrowScratch(ref _s8A, values / 2); var ds = GrowScratch(ref _s8As, values / 16);
        (_quantA16 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(QuantizeA16Impl))(
            values, input.SubView(0, values), qs.View.SubView(0, values / 2).Cast<uint, byte>(), ds.View.SubView(0, values / 16).Cast<uint, float>(), values);
        var a = qs.View.SubView(0, values / 2).Cast<uint, U4>(); var s = ds.View.SubView(0, values / 16).Cast<uint, U4>(); var w = weight.BaseView.Cast<W16>();
        // MEASURED 2026-12-29 (RTX 4070): 2.0 us a step of a 128 x 128 tile (64 values of K) in every shape, one group on a core: 9216 -> 3072 569 us (2 tiles x 144 steps), 3072 -> 9216 402 (4 x 48), 4096 -> 3072 264 (2 x 64)
        int steps = K / MmaS8Gemm.BK, groups = EvenTiles ? SharedGroups((M + rows - 1) / rows, tiles / ((M + rows - 1) / rows), steps, _accelerator.NumMultiprocessors, few ? Tiles32Of16Bits : Tiles128Of16Bits, InStep(M, K)) : tiles; bool shared = groups != tiles; var parts = PartsOf(shared, groups, rows);
        if (gate != GateKind.None)
        {
            if (!_s16Q4KGated.TryGetValue((few, gate), out var product))
                _s16Q4KGated[(few, gate)] = product = gate switch { GateKind.Silu => S16Gated<Gates.Silu>(few), GateKind.GeluTanh => S16Gated<Gates.GeluTanh>(few), _ => S16Gated<Gates.Gelu>(few) };
            product(new KernelConfig(groups, MmaS8Gemm.Threads), a, s, w, up.BaseView.Cast<W16>(), output, parts, M, K, N, groups);
        }
        else
        {
            ref var kernel = ref (few ? ref _s16Q4KM32 : ref _s16Q4K);
            kernel ??= _accelerator.LoadStreamKernel<ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, FV, FV, int, int, int, int>(few ? MmaS8Gemm.S16Q4KDirectM32 : MmaS8Gemm.S16Q4KDirect);
            kernel(new KernelConfig(groups, MmaS8Gemm.Threads), a, s, w, output, parts, M, K, N, groups);
        }
        if (shared) JoinParts(parts, parts.SubView(0, 0), output, M, N, steps, tiles, groups, rows, 8, gate);
        LastGemmKernel = "mma-s16-q4k" + (few ? "-m32" : "") + (shared ? "-shared" : "") + (gate != GateKind.None ? "-gated" : ""); return true;
    }

    // the rows rounded into the order in which the tensor instructions take them (MmaS8Gemm.S16Q4KRows says why), filled up to whole tiles of 128
    private void Rows16Product(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, int tiles, ArrayView1D<byte, Stride1D.Dense> up, GateKind gate)
    {
        const int rows = MmaS8Gemm.BM; int down = (M + rows - 1) / rows, values = down * rows * K, steps = K / MmaS8Gemm.BK;
        var qs = GrowScratch(ref _s8A, values / 2).View.SubView(0, values / 2); var ds = GrowScratch(ref _s8As, values / 16).View.SubView(0, values / 16);
        (_quantRows16 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(QuantizeRows16Impl))(
            values, input.SubView(0, (long)M * K), qs.Cast<uint, byte>(), ds.Cast<uint, float>(), M, K);
        int groups = EvenTiles ? SharedGroups(down, tiles / down, steps, _accelerator.NumMultiprocessors, Tiles128OfRows16, InStep(M, K)) : tiles; bool shared = groups != tiles; var parts = PartsOf(shared, groups, rows);
        var a = qs.BaseView.Cast<W16>(); var s = ds.BaseView.Cast<long>(); var w = weight.BaseView.Cast<W16>(); var config = new KernelConfig(groups, MmaS8Gemm.Threads);
        if (gate != GateKind.None)
        {
            if (!_s16RowsGated.TryGetValue(gate, out var product)) _s16RowsGated[gate] = product = gate switch { GateKind.Silu => Rows16Gated<Gates.Silu>(), GateKind.GeluTanh => Rows16Gated<Gates.GeluTanh>(), _ => Rows16Gated<Gates.Gelu>() };
            product(config, a, s, w, up.BaseView.Cast<W16>(), output, parts, M, K, N, groups);
        }
        else (_s16Rows ??= _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<long>, ArrayView<W16>, FV, FV, int, int, int, int>(MmaS8Gemm.S16Q4KRows))(config, a, s, w, output, parts, M, K, N, groups);
        if (shared) JoinParts(parts, parts.SubView(0, 0), output, M, N, steps, tiles, groups, rows, 8, gate);
        LastGemmKernel = "mma-s16-q4k-rows" + (shared ? "-shared" : "") + (gate != GateKind.None ? "-gated" : "");
    }

    private void Rows16HalfProduct(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, int tiles, ArrayView1D<byte, Stride1D.Dense> up, GateKind gate)
    {
        const int rows = MmaS8Gemm.BM; int down = (M + rows - 1) / rows, steps = K / MmaS8Gemm.BK; long words = (long)down * rows * K / 2;
        var a16 = GrowScratch(ref _s8A, words).View.SubView(0, words); var scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>();
        (_packRowsHalf ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, int, int, int>(PackRowsHalfImpl))(new KernelConfig(down * rows, 256), input.SubView(0, (long)M * K), a16.BaseView, scale, M, K, HalfTop);
        int groups = EvenTiles ? SharedGroups(down, tiles / down, steps, _accelerator.NumMultiprocessors, Tiles128OfRows16Half, InStep(M, K)) : tiles; bool shared = groups != tiles; var parts = PartsOf(shared, groups, rows);
        var a = a16.BaseView.Cast<W16>(); var w = weight.BaseView.Cast<W16>(); var config = new KernelConfig(groups, MmaS8Gemm.Threads);
        if (gate != GateKind.None)
        {
            if (!_h16RowsGated.TryGetValue(gate, out var product)) _h16RowsGated[gate] = product = gate switch { GateKind.Silu => Rows16HalfGated<Gates.Silu>(), GateKind.GeluTanh => Rows16HalfGated<Gates.GeluTanh>(), _ => Rows16HalfGated<Gates.Gelu>() };
            product(config, a, scale, w, up.BaseView.Cast<W16>(), output, parts, M, K, N, groups);
        }
        else (_h16Rows ??= _accelerator.LoadStreamKernel<ArrayView<W16>, FV, ArrayView<W16>, FV, FV, int, int, int, int>(MmaS8Gemm.H16Q4KRows))(config, a, scale, w, output, parts, M, K, N, groups);
        if (shared) JoinParts(parts, scale, output, M, N, steps, tiles, groups, rows, 8, gate);
        LastGemmKernel = "mma-h16-q4k-rows" + (shared ? "-shared" : "") + (gate != GateKind.None ? "-gated" : "");
    }

    private Action<KernelConfig, ArrayView<W16>, FV, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int> Rows16HalfGated<TG>() where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, FV, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>(MmaS8Gemm.H16Q4KRowsSwiGLU<TG>);

    // PackScaledImpl (a group a row) with the fragments' places: 64 rows x 32 values are 1,024 words, values 0 to 15 first, 128 words for 16 rows, four words a thread as in QuantizeRows16Impl
    private static void PackRowsHalfImpl(FV x, ArrayView<uint> o, FV scale, int M, int K, int top)
    {
        int m = Grid.IdxX, tid = Group.IdxX, threads = Group.Dimension.X; long row = (long)m * K; float most = 0f; bool real = m < M;
        if (real) for (int k = tid; k < K; k += threads) most = MathF.Max(most, MathF.Abs(x[row + k]));
        most = GroupExtensions.AllReduce<float, MaxFloat>(most);
        int e = (int)((Interop.FloatAsInt(most) >> 23) & 255); bool scales = e > 8 && e < 250;          // zero, next to nothing, or no number: as it is
        float up = scales ? Interop.IntAsFloat((uint)((254 + top - e) << 23)) : 1f, down = scales ? Interop.IntAsFloat((uint)((e - top) << 23)) : 1f;
        if (tid == 0 && real) scale[m] = down;
        long to = (long)(m >> 6) * (K >> 5) * 1024 + ((m >> 4) & 3) * 128 + (m & 7) * 16 + ((m >> 3) & 1);
        for (int i = tid; i < K >> 1; i += threads) { int word = i & 7; o[to + (i >> 4) * 1024L + ((i >> 3) & 1) * 512 + (word & 3) * 4 + 2 * (word >> 2)] = real ? Halves(x[row + 2 * i] * up, x[row + 2 * i + 1] * up) : 0u; }
    }

    private Action<KernelConfig, ArrayView<W16>, ArrayView<long>, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int> Rows16Gated<TG>() where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<long>, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>(MmaS8Gemm.S16Q4KRowsSwiGLU<TG>);

    // QuantizeA16Impl with another place for the results: 64 rows x 32 values are 4,096 bytes, h before l, 512 bytes for 16 rows, 16 bytes a thread (row g of 8, word t of 4) with its words (g, t), (g + 8, t), (g, t + 4), (g + 8, t + 4)
    private static void QuantizeRows16Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<byte, Stride1D.Dense> qs, ArrayView1D<float, Stride1D.Dense> ds, int M, int K)
    {
        int at = i, lane = at & 31, m = at / K, k = at - m * K; float v = m < M ? x[at] : 0f, amax = MathF.Abs(v);
        for (int off = 16; off > 0; off >>= 1) amax = MathF.Max(amax, Warp.ShuffleXor(amax, off));
        float d = amax / 32512f; int q = 0;
        if (d > 0f) { float t = v / d; q = (int)(t + (t >= 0f ? .5f : -.5f)); q = Math.Max(-32512, Math.Min(32512, q)); }
        int l = (q << 24) >> 24, part = (m >> 6) * (K >> 5) + (k >> 5), word = lane >> 2;
        long to = part * 4096L + ((m >> 4) & 3) * 512 + (m & 7) * 64 + (word & 3) * 16 + (((m >> 3) & 1) + 2 * (word >> 2)) * 4 + (lane & 3);
        qs[to] = (byte)(((q - l) >> 8) & 0xFF); qs[to + 2048] = (byte)(l & 0xFF);
        int sum = q; for (int off = 16; off > 0; off >>= 1) sum += Warp.ShuffleXor(sum, off);
        if (lane == 0) { long b = part * 128L + 2 * (m & 63); ds[b] = d; ds[b + 1] = d * sum; }
    }

    private Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int> S16Gated<TG>(bool few) where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, FV, FV, int, int, int, int>(few ? MmaS8Gemm.S16Q4KDirectSwiGLUM32<TG> : MmaS8Gemm.S16Q4KDirectSwiGLU<TG>);

    // a lane a value, a warp a block of 32: q = round(x / d), d = amax / 32512; q = 256 h + l with l in -128..127, so h is in -127..127. ds: d and d * sum of q (the sum is a whole number below 2^24: exact)
    private static void QuantizeA16Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<byte, Stride1D.Dense> qs, ArrayView1D<float, Stride1D.Dense> ds, int low)
    {
        int at = i, lane = at & 31; float v = x[at], amax = MathF.Abs(v);
        for (int off = 16; off > 0; off >>= 1) amax = MathF.Max(amax, Warp.ShuffleXor(amax, off));
        float d = amax / 32512f; int q = 0;
        if (d > 0f) { float t = v / d; q = (int)(t + (t >= 0f ? .5f : -.5f)); q = Math.Max(-32512, Math.Min(32512, q)); }
        int l = (q << 24) >> 24; qs[at] = (byte)(((q - l) >> 8) & 0xFF); qs[low + at] = (byte)(l & 0xFF);
        int sum = q; for (int off = 16; off > 0; off >>= 1) sum += Warp.ShuffleXor(sum, off);
        if (lane == 0) { int b = at >> 5; ds[2 * b] = d; ds[2 * b + 1] = d * sum; }
    }
}
