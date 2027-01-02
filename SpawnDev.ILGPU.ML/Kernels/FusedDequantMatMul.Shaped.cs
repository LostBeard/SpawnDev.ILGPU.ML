using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

// One row times a quantized matrix, the group laid out by the matrix's SHAPE. The vector kernels give 32 lanes to four outputs whatever the shape is:
//  - a short row has fewer units than lanes (K = 256: 4 of 64 values), so most lanes compute nothing;
//  - a few long rows make few warps (8192 -> 260: 65), so most of the card computes nothing.
// MEASURED 2026-12-22 (RTX 2060, tools/llm-bench/gguf_row_products_bench.cs, Qwen4-35B-A3B): Q8_0 256 -> 8192 at 81 GB/s and 8192 -> 260 at 127 GB/s, where
// 2048 -> 12288 runs at 260; the model has 80 of each. Here a group holds several SETS of four outputs for short rows, or up to four warps on one set for long ones.
public partial class FusedDequantMatMul
{
    /// <summary>
    /// One to eight rows times a Q8_0 / Q4_K / Q5_K / Q6_K matrix on the kernels laid out by shape, each row with the bits it has alone. Null: on CUDA, for the types and shapes they are the faster ones for
    /// (<see cref="ShapedIsFaster"/>), and for all in a model that drafts (<see cref="RowsAlike"/>). True: wherever <see cref="ShapeOf"/> finds a layout (not WebGL, not Wasm); false: nowhere. Env GGUF_SHAPED_ROWS=1 / 0.
    /// MEASURED (tools/llm-bench/q8_rows_bench.cs, RTX 4070, all Q8_0 products of Qwen4-35B-A3B's 40 blocks): 1 row 4.2 ms, 2 rows 6.3, 4 rows 9.3, 5 rows 11.0, 8 rows 22.4; the kernels before 4.9 / 12.1 / 14.4 / 16.0 / 22.4.
    /// </summary>
    public static bool? ShapedRows = Environment.GetEnvironmentVariable("GGUF_SHAPED_ROWS") switch { "1" => true, "0" => false, _ => null };
    /// <summary>Whether the kernels of <see cref="ShapedRows"/> serve this device.</summary>
    internal static bool ShapedRowsServe(Accelerator accelerator)
        => accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && (ShapedRows ?? accelerator.AcceleratorType == AcceleratorType.Cuda);
    private const int ShapedMaxThreads = 128;
    // The shared memory a group reserves, in cells of four floats, one for a thread. On NVIDIA's cards it comes out of the memory that is also the core's cache: groups of 64 threads that reserve the 4 KB of 256 leave less of it for the row.
    // MEASURED 2027-01-01 (RTX 2060, tools/llm-bench/shared_memory_bench.cs, the same bits), 4 KB for every group -> what it needs: Q8_0 2048 -> 12288 120.8 -> 103.0 us, 4096 -> 14336 292 -> 237, 14336 -> 4096 300 -> 250, 4096 -> 4096 90.6 -> 75.7,
    // groups of 128 and more threads as before; Q4_0 0 to 8 % less. The rows in 16 bits (EvenRow16Impl, 8 KB a group) gained nothing from it with Q4_K and Q5_K and keep theirs.
    private interface ICells { static abstract int Count { get; } }
    private struct Cells64 : ICells { public static int Count => 64; }
    private struct Cells128 : ICells { public static int Count => 128; }
    private struct Cells256 : ICells { public static int Count => 256; }
    private const int CellSizes = 3;
    /// <summary>A/B: a group reserves the shared memory it needs; false: every kernel the most any shape needs.</summary>
    internal static bool FittingCells = Environment.GetEnvironmentVariable("GGUF_FITTING_CELLS") != "0";
    private static int CellSizeOf(int threads) => !FittingCells || threads > 128 ? 2 : threads > 64 ? 1 : 0;
    private const int ShapedMostThreads = 256;      // with a thread a unit (EvenRows); the shared memory has room for them
    /// <summary>Several rows shall each have the bits of one row alone, which only the shaped kernels promise for every type: a model that checks its own drafts (set by the session that loads its block).</summary>
    internal bool RowsAlike { get; set; }

    private bool TakesShaped(GGMLType type, int M, int K, int N)
        => ShapedRows == null && _accelerator.AcceleratorType == AcceleratorType.WebGPU ? !ForceGenericRows && M == 1 && ShapedIsFasterInTheBrowser(type, K, N) :
           !ForceGenericRows && ShapedRowsServe(_accelerator) && (ShapedRows == true || RowsAlike || ShapedIsFaster(type, M, K, N, MmvTensorCores && CudaCaps.TensorCores(_accelerator)));

    /// <summary>
    /// The same for one row on WebGPU. MEASURED 2026-12-29 (RTX 4070, Chrome, <c>Benchmark_OneRow_ByTheMatrixShape</c>, K and N 256..12288; before / shaped, the time to launch included): Q4_0, which ran a thread per output,
    /// 1.4-2.9 for every shape (2560 -> 10240: 244 / 97 us); Q6_K 1.15-1.97 from 16 million values on, below that 0.85-1.43; Q4_K 0.64-1.18, Q5_K 0.89-1.22 and Q8_0 0.63-1.0 stay on their own.
    /// A model's head (2026-12-30, by turns, <c>Benchmark_OneRow_Q6K_ByTurns</c>): Q6_K 2560 -> 131072 1146 / 642 us, 1536 -> 131072 858 / 399, 2048 -> 65536 476 / 270. On packed dot products (<see cref="PackedRows"/>) it took 800, 406 and 314 us, and 15 to 22 % longer for the
    /// widths of a block: there is no such kernel for Q6_K.
    /// The head of a small draft model (2026-12-31, by turns, <c>Benchmark_DraftModelRows</c>), Q8_0 256 -> 262144: RTX 4070 640 / 241 us, RTX 2060 1,267 / 401; 256 -> 65536: 205 / 85, 387 / 144. Four threads for four rows on packed dot products with
    /// 8-bit inputs took 317 us on the RTX 4070 (CUDA 234 against 172) and 327 on the RTX 2060 (CUDA 298 against 359): not kept.
    /// </summary>
    internal static bool ShapedIsFasterInTheBrowser(GGMLType type, int K, int N) => type == GGMLType.Q4_0 || type == GGMLType.Q6_K && (long)K * N >= 1L << 24 || type == GGMLType.Q8_0 && K <= 256 && N >= 1 << 14;

    /// <summary>
    /// Where the shaped kernels beat the ones before them. MEASURED 2026-12-26 (RTX 4070, 1 / 2 / 4 / 8 rows over K 256..14336 and N 256..131072; before us / shaped us):
    /// Q5_K, which had no vector kernel: one row 1.0-7.9, 2 rows 1.1-4.7 for large matrices, 4 rows 0.8-1.0. Q8_0: one row 0.9-4.2, 2 and 4 rows 0.9-5.7, 8 rows of small matrices 0.4-1.0.
    /// Q4_K: one short row (K up to 1024) 1.0-5.7, few outputs 1.0-1.9, else 0.92-1.08; several rows 0.15-0.9 against the tensor cores, and without those 1.1-6.1 only for short rows with many outputs.
    /// Q6_K: 1.2-1.9 for one row of 256, else 0.53-1.05 (the head of Qwen3-1.7B, 2048 -> 151,936: 555 us before, 898 shaped); several rows 0.2-0.9.
    /// </summary>
    /// <param name="tensorCores">Whether several rows of Q4_K and Q6_K would run on the tensor cores.</param>
    internal static bool ShapedIsFaster(GGMLType type, int M, int K, int N, bool tensorCores)
    {
        bool shortRow = (type == GGMLType.Q6_K ? K / 16 : K / 64) <= 16;
        return type switch
        {
            GGMLType.Q8_0 => M <= 4 || N > 2048,
            GGMLType.Q5_K => M == 1 || M == 2 && (N >= 8192 || (long)K * N >= 1L << 22),
            GGMLType.Q4_K => M == 1 ? shortRow || N <= 1024 : !tensorCores && shortRow && N >= 8192,
            GGMLType.Q6_K => shortRow && (M == 1 ? N >= 2048 : N >= 8192 && (M == 2 || !tensorCores)),
            GGMLType.Q4_0 => M == 1,
            _ => false,
        };
    }

    /// <summary>Up to how many sets of four outputs a row is spread over several warps: fewer warps than the card holds leave it partly idle (an RTX 4070 has room for 2,944). Env GGUF_SPLIT_SETS, for measurements.</summary>
    internal static int SplitSets = int.TryParse(Environment.GetEnvironmentVariable("GGUF_SPLIT_SETS"), out var sets) ? sets : 512;

    /// <summary>
    /// The group for one row times a [<paramref name="N"/>][<paramref name="K"/>] matrix: <c>Sets</c> sets of four outputs, <c>Lanes</c> threads each; (0, 0)
    /// where the kernel does not apply. A row's unit is 64 values (Q6_K: 16). <paramref name="maxThreads"/>: the device's largest group.
    /// </summary>
    internal static (int Lanes, int Sets) ShapeOf(GGMLType type, int K, int N, int maxThreads, bool cuda = false, bool evenRows = false)
    {
        if (type is not (GGMLType.Q8_0 or GGMLType.Q4_0 or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K) || maxThreads < 64 || N % 4 != 0 || K % (type is GGMLType.Q8_0 or GGMLType.Q4_0 ? 64 : 256) != 0) return (0, 0);
        int units = type == GGMLType.Q6_K ? K / 16 : K / 64;
        // a row of 24 or 40 units (1,536 or 2,560 values) leaves lanes of a warp without work: a thread a unit then, and as many sets as fill whole warps
        if ((evenRows || EvenRowsFor(type, K, cuda)) && N >= EvenMinOutputs && units > 4 && units % 32 != 0 && (units & units - 1) != 0)
            for (int even = 2; even * units <= Math.Min(maxThreads, ShapedMostThreads); even++) if (even * units % 32 == 0) return (units, even);
        if (units >= 32) return N / 4 <= SplitSets ? (Math.Min((units + 31) / 32, Math.Min(maxThreads, ShapedMaxThreads) / 32) * 32, 1) : (32, 2);      // few rows: a row over several warps
        int lanes = 4;                                                  // short rows: a lane a unit (at least 4: a set's four sums are added by four threads)
        while (lanes < units) lanes *= 2;
        return (lanes, 64 / lanes);
    }

    private readonly Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>?[] _shapedQ8 = new Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>?[CellSizes], _shapedQ6 = new Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>?[CellSizes], _shapedQ40 = new Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>?[CellSizes];
    private readonly Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>?[] _shapedQ4 = new Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>?[CellSizes], _shapedQ5 = new Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>?[CellSizes];

    /// <summary>output[N] = weight [N][K] x input[K] on the shaped kernel; false, and nothing launched, where it does not apply.</summary>
    private bool TryShapedRow(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int K, int N, GGMLType type)
    {
        var (lanes, sets) = ShapeOf(type, K, N, _accelerator.MaxGroupSize.X, _accelerator.AcceleratorType == AcceleratorType.Cuda, EvenByItself);
        bool wide = type is GGMLType.Q4_K or GGMLType.Q5_K;             // 16-byte weight loads
        if (lanes == 0 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0
            || (((IContiguousArrayView)weight.BaseView).IndexInBytes & (wide ? 15 : 3)) != 0) return false;
        var config = new KernelConfig((N / 4 + sets - 1) / sets, lanes * sets); int size = CellSizeOf(lanes * sets);
        var x4 = input.SubView(0, K).BaseView.Cast<F4>();
        if (wide)
        {
            bool q4 = type == GGMLType.Q4_K;
            ref var kernel = ref (q4 ? ref _shapedQ4[size] : ref _shapedQ5[size]);
            kernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(size switch { 0 => Of<Cells64>(), 1 => Of<Cells128>(), _ => Of<Cells256>() });
            Action<ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int> Of<TC>() where TC : struct, ICells => q4 ? ShapedQ4Impl<TC> : ShapedQ5Impl<TC>;
            kernel(config, x4, weight.BaseView.Cast<W16>(), output, K, N, lanes, sets);
        }
        else
        {
            ref var kernel = ref (type == GGMLType.Q8_0 ? ref _shapedQ8[size] : ref (type == GGMLType.Q4_0 ? ref _shapedQ40[size] : ref _shapedQ6[size]));
            kernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(size switch { 0 => Of<Cells64>(), 1 => Of<Cells128>(), _ => Of<Cells256>() });
            Action<ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int> Of<TC>() where TC : struct, ICells => type switch { GGMLType.Q8_0 => ShapedQ8Impl<TC>, GGMLType.Q4_0 => ShapedQ40Impl<TC>, _ => ShapedQ6Impl<TC> };
            kernel(config, x4, weight.Cast<byte, int>(), output, K, N, lanes, sets);
        }
        LastRowsKernel = $"shaped-{type}-{lanes}x{sets}";
        return true;
    }

    // Q8_0, unit = two blocks (64 values, 17 words): the first row's at word wi, rows rowI words apart, inputs at float4 index xb
    private static F4 Unit4Q8(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, int wi, int rowI, int xb)
    {
        var a0 = x4.AsAligned16()[xb]; var a1 = x4.AsAligned16()[xb + 1]; var a2 = x4.AsAligned16()[xb + 2]; var a3 = x4.AsAligned16()[xb + 3];
        var a4 = x4.AsAligned16()[xb + 4]; var a5 = x4.AsAligned16()[xb + 5]; var a6 = x4.AsAligned16()[xb + 6]; var a7 = x4.AsAligned16()[xb + 7];
        var b0 = x4.AsAligned16()[xb + 8]; var b1 = x4.AsAligned16()[xb + 9]; var b2 = x4.AsAligned16()[xb + 10]; var b3 = x4.AsAligned16()[xb + 11];
        var b4 = x4.AsAligned16()[xb + 12]; var b5 = x4.AsAligned16()[xb + 13]; var b6 = x4.AsAligned16()[xb + 14]; var b7 = x4.AsAligned16()[xb + 15];
        return new F4
        {
            A = Q8Pair(w, wi, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
            B = Q8Pair(w, wi + rowI, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
            C = Q8Pair(w, wi + 2 * rowI, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
            D = Q8Pair(w, wi + 3 * rowI, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
        };
    }

    // eight Q4_0 values against two input quads: the low halves of the bytes of q are values 0..3 for lo, the high halves values 16..19 of the block for hi. A half h stands for h - 8, which is h ^ 8 read as a
    // signed number of four bits: exact, and no more work than reading it unsigned
    private static float Q40x8(int q, F4 lo, F4 hi)
    {
        int s = q ^ unchecked((int)0x88888888);
        return lo.A * ((s << 28) >> 28) + lo.B * ((s << 20) >> 28) + lo.C * ((s << 12) >> 28) + lo.D * ((s << 4) >> 28)
             + hi.A * ((s << 24) >> 28) + hi.B * ((s << 16) >> 28) + hi.C * ((s << 8) >> 28) + hi.D * (s >> 28);
    }
    // Q4_0, unit = two blocks of 18 bytes (64 values, 9 words): d of the first in bytes 0-1, its quants in 2-17 (half a word off), d of the second in 18-19, its quants in 20-35
    private static float Q40Pair(ArrayView1D<int, Stride1D.Dense> w, int wi, F4 a0, F4 a1, F4 a2, F4 a3, F4 a4, F4 a5, F4 a6, F4 a7,
        F4 b0, F4 b1, F4 b2, F4 b3, F4 b4, F4 b5, F4 b6, F4 b7)
    {
        int i0 = w[wi], i1 = w[wi + 1], i2 = w[wi + 2], i3 = w[wi + 3], i4 = w[wi + 4], i5 = w[wi + 5], i6 = w[wi + 6], i7 = w[wi + 7], i8 = w[wi + 8];
        float sa = Q40x8((int)(((uint)i0 >> 16) | ((uint)i1 << 16)), a0, a4) + Q40x8((int)(((uint)i1 >> 16) | ((uint)i2 << 16)), a1, a5)
                 + Q40x8((int)(((uint)i2 >> 16) | ((uint)i3 << 16)), a2, a6) + Q40x8((int)(((uint)i3 >> 16) | ((uint)i4 << 16)), a3, a7);
        float sb = Q40x8(i5, b0, b4) + Q40x8(i6, b1, b5) + Q40x8(i7, b2, b6) + Q40x8(i8, b3, b7);
        return HalfBits(i0 & 0xFFFF) * sa + HalfBits((i4 >> 16) & 0xFFFF) * sb;
    }
    private static F4 Unit4Q40(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, int wi, int rowI, int xb)
    {
        var a0 = x4.AsAligned16()[xb]; var a1 = x4.AsAligned16()[xb + 1]; var a2 = x4.AsAligned16()[xb + 2]; var a3 = x4.AsAligned16()[xb + 3];
        var a4 = x4.AsAligned16()[xb + 4]; var a5 = x4.AsAligned16()[xb + 5]; var a6 = x4.AsAligned16()[xb + 6]; var a7 = x4.AsAligned16()[xb + 7];
        var b0 = x4.AsAligned16()[xb + 8]; var b1 = x4.AsAligned16()[xb + 9]; var b2 = x4.AsAligned16()[xb + 10]; var b3 = x4.AsAligned16()[xb + 11];
        var b4 = x4.AsAligned16()[xb + 12]; var b5 = x4.AsAligned16()[xb + 13]; var b6 = x4.AsAligned16()[xb + 14]; var b7 = x4.AsAligned16()[xb + 15];
        return new F4
        {
            A = Q40Pair(w, wi, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
            B = Q40Pair(w, wi + rowI, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
            C = Q40Pair(w, wi + 2 * rowI, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
            D = Q40Pair(w, wi + 3 * rowI, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7),
        };
    }
    private static void ShapedQ40Impl<TC>(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int lanes, int sets) where TC : struct, ICells => ShapedQ40Body<TC>(x4, w, output, K, N, lanes, sets, Grid.IdxX);
    private static void ShapedQ40Body(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int lanes, int sets, int grid) => ShapedQ40Body<Cells256>(x4, w, output, K, N, lanes, sets, grid);
    private static void ShapedQ40Body<TC>(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int lanes, int sets, int grid) where TC : struct, ICells
    {
        int set = Group.IdxX / lanes, lane = Group.IdxX - set * lanes, n0 = (grid * sets + set) * 4, units = K >> 6, rowI = units * 9;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        if (n0 < N)
            for (int u = lane; u < units; u += lanes)
            {
                var s = Unit4Q40(x4, w, n0 * rowI + u * 9, rowI, u << 4);
                a += s.A; b += s.B; c += s.C; d += s.D;
            }
        StoreShaped<TC>(a, b, c, d, output, N, lanes, sets, grid);
    }

    // a set's sums, one per lane and output, added up after one barrier: thread 4 * set + r writes output r of the set
    private static void StoreShaped(float a, float b, float c, float d, ArrayView1D<float, Stride1D.Dense> output, int N, int lanes, int sets, int grid) => StoreShaped<Cells256>(a, b, c, d, output, N, lanes, sets, grid);
    private static void StoreShaped<TC>(float a, float b, float c, float d, ArrayView1D<float, Stride1D.Dense> output, int N, int lanes, int sets, int grid) where TC : struct, ICells
    {
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(TC.Count * 4);
        sh[4 * tid] = a; sh[4 * tid + 1] = b; sh[4 * tid + 2] = c; sh[4 * tid + 3] = d;
        Group.Barrier();
        int set = tid >> 2, r = tid & 3, n = (grid * sets + set) * 4 + r;
        if (set < sets && n < N)
        {
            float o = 0f;
            for (int i = 0; i < lanes; i++) o += sh[4 * (set * lanes + i) + r];
            output[n] = o;
        }
    }

    private static void ShapedQ8Impl<TC>(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int lanes, int sets) where TC : struct, ICells
    {
        int set = Group.IdxX / lanes, lane = Group.IdxX - set * lanes, n0 = (Grid.IdxX * sets + set) * 4, units = K >> 6, rowI = units * 17;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        if (n0 < N)
            for (int u = lane; u < units; u += lanes)
            {
                var s = Unit4Q8(x4, w, n0 * rowI + u * 17, rowI, u << 4);
                a += s.A; b += s.B; c += s.C; d += s.D;
            }
        StoreShaped<TC>(a, b, c, d, output, N, lanes, sets, Grid.IdxX);
    }
    private static void ShapedQ4Impl<TC>(ArrayView<F4> x4, ArrayView<W16> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int lanes, int sets) where TC : struct, ICells
    {
        int set = Group.IdxX / lanes, lane = Group.IdxX - set * lanes, n0 = (Grid.IdxX * sets + set) * 4, units = K >> 6, rowW = (K >> 8) * 9;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        if (n0 < N)
            for (int u = lane; u < units; u += lanes)
            {
                int sb = u >> 2, t = u & 3;
                var s = Unit4Q4K(x4, w, n0 * rowW + sb * 9, rowW, t, u << 4);
                a += s.A; b += s.B; c += s.C; d += s.D;
            }
        StoreShaped<TC>(a, b, c, d, output, N, lanes, sets, Grid.IdxX);
    }
    private static void ShapedQ5Impl<TC>(ArrayView<F4> x4, ArrayView<W16> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int lanes, int sets) where TC : struct, ICells
    {
        int set = Group.IdxX / lanes, lane = Group.IdxX - set * lanes, n0 = (Grid.IdxX * sets + set) * 4, units = K >> 6, rowW = (K >> 8) * 11;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        if (n0 < N)
            for (int u = lane; u < units; u += lanes)
            {
                int sb = u >> 2, t = u & 3;
                var s = Unit4Q5K(x4, w, n0 * rowW + sb * 11, rowW, t, u << 4);
                a += s.A; b += s.B; c += s.C; d += s.D;
            }
        StoreShaped<TC>(a, b, c, d, output, N, lanes, sets, Grid.IdxX);
    }
    private static void ShapedQ6Impl<TC>(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int lanes, int sets) where TC : struct, ICells
    {
        int set = Group.IdxX / lanes, lane = Group.IdxX - set * lanes, n0 = (Grid.IdxX * sets + set) * 4, units = K >> 4, rowB = (K >> 8) * 210;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        if (n0 < N)
            for (int u = lane; u < units; u += lanes)
            {
                int sb = u >> 4, h = (u >> 3) & 1, l = (u & 7) << 2;
                var s = Unit4Q6K(x4, w, n0 * rowB + sb * 210, rowB, h, l, ((sb << 8) + (h << 7) + l) >> 2);
                a += s.A; b += s.B; c += s.C; d += s.D;
            }
        StoreShaped<TC>(a, b, c, d, output, N, lanes, sets, Grid.IdxX);
    }

    // ---- 2 to 8 rows of input (several tokens a step): a unit's weights times every row before the next unit, so they come from the cache for all rows but the first ----
    // MEASURED (RTX 2060, all Q8_0 products of Qwen4-35B-A3B's 40 blocks): 4 rows 24.8 ms, 5 rows 31.1, 8 rows 47.2; the word-wise rows kernel 42.8 / 48.9 / 66.7, one row after another 34.7 / 43.3 / 69.5.
    private readonly Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>?[] _shapedRowsQ8 = new Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>?[CellSizes];

    /// <summary>output [M, N] = weight [N][K] x input [M, K] for 2..<see cref="RowsMax"/> rows, the group laid out as for one row and each row with the bits it has alone; false where
    /// it does not apply. Q8_0 has a kernel for several rows. Q4_K, Q5_K and Q6_K run the one-row kernel once a row: a kernel like Q8_0's was slower for the first two (4 rows of Q5_K 2048 -> 8192:
    /// 566 us, one by one 274) and within 8 % for Q6_K. The head of Qwen4-35B-A3B (Q6_K, 2048 -> 248,320) at 5 rows, RTX 2060: 7.7 ms, the word-wise rows kernel 11.7.</summary>
    private bool TryShapedRows(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        var (lanes, sets) = ShapeOf(type, K, N, _accelerator.MaxGroupSize.X, _accelerator.AcceleratorType == AcceleratorType.Cuda, EvenByItself);
        if (type != GGMLType.Q8_0)
        {
            for (int m = 0; m < M; m++)
                if (!TryShapedRow(input.SubView((long)m * K, K), weight, output.SubView((long)m * N, N), K, N, type))
                    return m == 0 ? false : throw new InvalidOperationException($"{type} {K} -> {N}: row 0 ran on the shaped kernel, row {m} does not.");
            return true;
        }
        if (lanes == 0 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 3) != 0) return false;
        int size = CellSizeOf(lanes * sets); ref var rows = ref _shapedRowsQ8[size]; rows ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(size switch { 0 => ShapedRowsQ8Impl<Cells64>, 1 => ShapedRowsQ8Impl<Cells128>, _ => ShapedRowsQ8Impl<Cells256> });
        rows(new KernelConfig((N / 4 + sets - 1) / sets, lanes * sets), input.SubView(0, (long)M * K).BaseView.Cast<F4>(), weight.Cast<byte, int>(), output, M, K, N, lanes, sets);
        LastRowsKernel = $"shaped-rows-{type}-{lanes}x{sets}";
        return true;
    }

    // Every row stands behind its own condition, the second too although there always is one: without it the compiler puts the first two into one block, keeps both rows' inputs in registers and runs
    // out of them. MEASURED (RTX 2060, 2048 -> 12288): 497 us for 2 rows then, 182 with the condition, 126 for one row. Holding the weights in registers for all rows was slower still (520).
    private static void ShapedRowsQ8Impl<TC>(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, int lanes, int sets) where TC : struct, ICells
    {
        int tid = Group.IdxX, set = tid / lanes, lane = tid - set * lanes, n0 = (Grid.IdxX * sets + set) * 4, units = K >> 6, rowI = units * 17, rowX = K >> 2;
        float a0 = 0f, b0 = 0f, c0 = 0f, d0 = 0f, a1 = 0f, b1 = 0f, c1 = 0f, d1 = 0f, a2 = 0f, b2 = 0f, c2 = 0f, d2 = 0f, a3 = 0f, b3 = 0f, c3 = 0f, d3 = 0f, a4 = 0f, b4 = 0f, c4 = 0f, d4 = 0f, a5 = 0f, b5 = 0f, c5 = 0f, d5 = 0f, a6 = 0f, b6 = 0f, c6 = 0f, d6 = 0f, a7 = 0f, b7 = 0f, c7 = 0f, d7 = 0f;
        if (n0 < N)
            for (int u = lane; u < units; u += lanes)
            {
                int wi = n0 * rowI + u * 17, xb = u << 4;
                { var s = Unit4Q8(x4, w, wi, rowI, xb); a0 += s.A; b0 += s.B; c0 += s.C; d0 += s.D; }
                if (M > 1) { var s = Unit4Q8(x4, w, wi, rowI, xb + 1 * rowX); a1 += s.A; b1 += s.B; c1 += s.C; d1 += s.D; }
                if (M > 2) { var s = Unit4Q8(x4, w, wi, rowI, xb + 2 * rowX); a2 += s.A; b2 += s.B; c2 += s.C; d2 += s.D; }
                if (M > 3) { var s = Unit4Q8(x4, w, wi, rowI, xb + 3 * rowX); a3 += s.A; b3 += s.B; c3 += s.C; d3 += s.D; }
                if (M > 4) { var s = Unit4Q8(x4, w, wi, rowI, xb + 4 * rowX); a4 += s.A; b4 += s.B; c4 += s.C; d4 += s.D; }
                if (M > 5) { var s = Unit4Q8(x4, w, wi, rowI, xb + 5 * rowX); a5 += s.A; b5 += s.B; c5 += s.C; d5 += s.D; }
                if (M > 6) { var s = Unit4Q8(x4, w, wi, rowI, xb + 6 * rowX); a6 += s.A; b6 += s.B; c6 += s.C; d6 += s.D; }
                if (M > 7) { var s = Unit4Q8(x4, w, wi, rowI, xb + 7 * rowX); a7 += s.A; b7 += s.B; c7 += s.C; d7 += s.D; }
            }
        // the sums of one row after another through the shared memory of one
        var sh = SharedMemory.Allocate<float>(TC.Count * 4);
        StoreRow(sh, a0, b0, c0, d0, 0, output, N, lanes, sets);
        if (M > 1) StoreRow(sh, a1, b1, c1, d1, 1, output, N, lanes, sets);
        if (M > 2) StoreRow(sh, a2, b2, c2, d2, 2, output, N, lanes, sets);
        if (M > 3) StoreRow(sh, a3, b3, c3, d3, 3, output, N, lanes, sets);
        if (M > 4) StoreRow(sh, a4, b4, c4, d4, 4, output, N, lanes, sets);
        if (M > 5) StoreRow(sh, a5, b5, c5, d5, 5, output, N, lanes, sets);
        if (M > 6) StoreRow(sh, a6, b6, c6, d6, 6, output, N, lanes, sets);
        if (M > 7) StoreRow(sh, a7, b7, c7, d7, 7, output, N, lanes, sets);
    }

    // StoreShaped for row m, in the same order, so a row has the bits it has alone
    private static void StoreRow(ArrayView<float> sh, float a, float b, float c, float d, int m, ArrayView1D<float, Stride1D.Dense> output, int N, int lanes, int sets)
    {
        int tid = Group.IdxX;
        sh[4 * tid] = a; sh[4 * tid + 1] = b; sh[4 * tid + 2] = c; sh[4 * tid + 3] = d;
        Group.Barrier();
        int set = tid >> 2, r = tid & 3, n = (Grid.IdxX * sets + set) * 4 + r;
        if (set < sets && n < N)
        {
            float o = 0f;
            for (int i = 0; i < lanes; i++) o += sh[4 * (set * lanes + i) + r];
            output[(long)m * N + n] = o;
        }
        Group.Barrier();
    }
}
