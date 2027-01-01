using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

// One row (a token) times a Q4_K matrix whose rows do not divide into 32 lanes. The kernels before give a warp of 32 lanes a few outputs, and a lane every 32nd unit (64 weights) of their rows: 2,560 weights are 40 units,
// so each warp goes twice, the second time with 8 lanes of 32, and asks for its last data when the first have come. 2,560 is the width of Gemma 3 4B, Gemma 4 E4B and Qwen3 4B, and their two largest products (2560 -> 10240)
// take 50 us where the same bytes as 10240 -> 2560 take 40. Here a group holds as many sets of eight outputs as make its threads a whole number of warps (four sets of 40 units: 160 threads), every thread has one unit
// and goes once. The sums go through shared memory: two values written and read for a unit of an output, where the shuffles of a warp take five a lane.
public partial class FusedDequantMatMul
{
    /// <summary>Whether one row of Q4_K whose units of 64 weights are no multiple of 32 (K = 2,560: 40) runs one thread a unit in groups of several sets of outputs, and the same for the types with a kernel by the matrix's shape (<see cref="ShapeOf"/>: Q4_0, 1,536 values: 24). null = on CUDA for Q4_K, Q4_0 and Q8_0 from 2,048 values on, and in the browser on the chips of <see cref="EvenByItself"/>. Env GGUF_EVEN_ROWS=0 / 1.
    /// MEASURED (RTX 4070, 2026-12-29, several copies of a matrix by turns): Q4_K with 16-bit rows 2560 -> 10240 46 -> 41 us, 2560 -> 2560 15 -> 13, 3072 -> 9216 46 -> 42, but 1536 -> 2048 8 -> 10 and 1536 -> 12288 28 -> 31; Q4_0 6 to 7 % faster from 2,560 on, Q8_0 1 to 4 %; Q5_K 3 to 13 % slower.
    /// Whole chats: Gemma 3 4B writes 112.0 -> 117.6 tokens a second, Gemma 4 E4B 87.6 -> 92.1, E2B (1,536 values wide) 168.0 -> 165.9.</summary>
    public static bool? EvenRows = Environment.GetEnvironmentVariable("GGUF_EVEN_ROWS") switch { "1" => true, "0" => false, _ => null };
    private static bool EvenRowsFor(GGMLType type, int K, bool cuda) => EvenRows ?? (cuda && K >= 2048 && type is GGMLType.Q4_K or GGMLType.Q4_0 or GGMLType.Q8_0);
    /// <summary>The browser's chips that gained by it, at every width: a GeForce 940MX writes 7.1 tokens a second instead of 6.6, an Intel HD 620 5.5 instead of 5.1 (Worf, 2026-12-29 and 30, Chromium, by turns). Measured with Qwen2.5 1.5B Q4_K_M, 1,536 wide; on the HD 620 also Qwen3.5 0.8B, 3 % faster, and the same text (64 tokens an answer) for both.</summary>
    private bool EvenByItself => EvenRows == null && _accelerator.Device is global::SpawnDev.ILGPU.WebGPU.WebGPUILGPUDevice { NativeDevice.Architecture: "maxwell" or "gen-9" };
    /// <summary>With fewer outputs the larger groups would leave some of the card without one.</summary>
    private const int EvenMinOutputs = 1024;
    private const int EvenOutputs = 8;       // outputs a set: a thread reads its 64 inputs once for them

    /// <summary>How many sets of <see cref="EvenOutputs"/> outputs a group holds for rows of <paramref name="K"/> weights; 0 where the warps come out even anyway or no group of <paramref name="most"/> threads does.</summary>
    internal static int EvenSets(int K, int most)
    {
        int units = K / 64; if (K % 256 != 0 || units % 32 == 0 || units < 16) return 0;
        for (int sets = 1; sets * units <= Math.Min(most, 256); sets++) if (sets * units % 32 == 0) return sets;
        return 0;
    }

    /// <summary>The same for the row in 16 bits (CUDA): 0 where <see cref="Row16Body{TO}"/> is as fast or faster. A thread without a unit costs little here, an uneven share of the groups much: 2,560 outputs in groups of 32 are 80, so of an RTX 2060's 34 cores some get three and others two.
    /// MEASURED 2026-12-30, us before -> now (RTX 2060 / RTX 4070): 2560 -> 9728 63.1 -> 57.0 / 40.1 -> 36.0; 3584 -> 14336 138.5 -> 105.3 / 79.5 -> 67.0; 2304 -> 9216 71.1 -> 50.3 / 41.8 -> 32.0; 1536 -> 8960 38.1 -> 36.1 / 23.4 -> 22.7; 8960 -> 1536 45.3 -> 35.0 / 29.2 -> 24.9.
    /// RTX 2060 alone: 9728 -> 2560 63.4 -> 55.8, 4096 -> 14336 124.1 -> 119.0; on the RTX 4070 the other kernel is 5 and 0 % faster there. <see cref="EvenRows"/> = true: every width that fits.</summary>
    private int EvenSets16(int K)
    {
        int units = K / 64; if (EvenRows == false || K % 256 != 0 || units < 16 || units > 256) return 0; bool uneven = units % 32 != 0, turing = EvenRows == true || !CudaCaps.TensorCores(_accelerator);
        return units <= 128 ? uneven || turing && (units > 32 || EvenRows == true) ? 2 : 0 : turing || uneven && units % 32 < 16 ? 1 : 0;
    }

    private Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _evenRow, _evenRow16, _evenRowRounded;

    /// <summary>output[N] = weight [N][K] x input[K]; false, and nothing launched, where it does not apply. <paramref name="bits16"/>: the row in 16 bits (<see cref="Row16"/>), else in fp32.</summary>
    private bool TryEvenRow(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int K, int N, bool bits16, string? row = null)
    {
        if (!bits16 && !EvenByItself && !EvenRowsFor(GGMLType.Q4_K, K, _accelerator.AcceleratorType == AcceleratorType.Cuda) || N < EvenMinOutputs || _accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) return false;
        int sets = bits16 ? EvenSets16(K) : EvenSets(K, _accelerator.MaxGroupSize.X); if (sets == 0) return false;
        ArrayView<F4> x4 = input.SubView(0, (long)K).BaseView.Cast<F4>(); bool rounded = bits16 && RowFor(input, K, row, out x4);
        ref var kernel = ref (rounded ? ref _evenRowRounded : ref bits16 ? ref _evenRow16 : ref _evenRow);
        kernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(rounded ? EvenRow16Impl<Weights4, EightOutputs, IsRounded> : bits16 ? EvenRow16Impl<Weights4, EightOutputs, RoundsItself> : EvenRowImpl);
        kernel(new KernelConfig((N + sets * EvenOutputs - 1) / (sets * EvenOutputs), sets * (K / 64)), x4, weight.BaseView.Cast<W16>(), output, K, N, sets);
        LastRowsKernel = $"q4k-even{(bits16 ? "16" : "")}-{sets}x{K / 64}"; return true;
    }

    private const int EvenCells = 512;       // of four outputs' share each: two for a thread, 256 threads at most (8 KB)

    // the first half of EvenStore: afterwards the sums of a set of four outputs are in its first eight cells
    private static void EvenParts(ArrayView<F4> cells, int tid, int units, int fours)
    {
        if (tid < 8 * fours)
        {
            int at = (tid >> 3) * units, part = tid & 7; float a = 0f, b = 0f, c = 0f, d = 0f;
            for (int u = part; u < units; u += 8) { var v = cells[at + u]; a += v.A; b += v.B; c += v.C; d += v.D; }
            cells[at + part] = new F4 { A = a, B = b, C = c, D = d };
        }
        Group.Barrier();
    }

    // the units' shares of every output added: cells[fours * units + unit] holds unit's share of four outputs. Eight threads for four outputs, each every eighth unit; then the first adds their eight sums.
    // Read by one thread only: unit u belongs to thread u % 8, which writes its sum over its own first cell.
    private static void EvenStore(ArrayView<F4> cells, ArrayView1D<float, Stride1D.Dense> output, int tid, int units, int fours, int n0, int N)
    {
        EvenParts(cells, tid, units, fours);
        if (tid < fours)
        {
            int at = tid * units, n = n0 + 4 * tid; float a = 0f, b = 0f, c = 0f, d = 0f;
            for (int part = 0; part < 8; part++) { var v = cells[at + part]; a += v.A; b += v.B; c += v.C; d += v.D; }
            if (n < N) output[n] = a; if (n + 1 < N) output[n + 1] = b; if (n + 2 < N) output[n + 2] = c; if (n + 3 < N) output[n + 3] = d;
        }
    }

    private static void EvenRowImpl(ArrayView<F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int sets)
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * EvenOutputs, n = first + set * EvenOutputs;
        var cells = SharedMemory.Allocate<F4>(EvenCells); F4 low = default, high = default;
        if (n < N)
        {
            int super = unit >> 2, t = unit & 3, row = (K >> 8) * 9, so = n * row + super * 9, xb = unit * 16;
            var l0 = x4.AsAligned16()[xb]; var l1 = x4.AsAligned16()[xb + 1]; var l2 = x4.AsAligned16()[xb + 2]; var l3 = x4.AsAligned16()[xb + 3]; var l4 = x4.AsAligned16()[xb + 4]; var l5 = x4.AsAligned16()[xb + 5]; var l6 = x4.AsAligned16()[xb + 6]; var l7 = x4.AsAligned16()[xb + 7];
            var h0 = x4.AsAligned16()[xb + 8]; var h1 = x4.AsAligned16()[xb + 9]; var h2 = x4.AsAligned16()[xb + 10]; var h3 = x4.AsAligned16()[xb + 11]; var h4 = x4.AsAligned16()[xb + 12]; var h5 = x4.AsAligned16()[xb + 13]; var h6 = x4.AsAligned16()[xb + 14]; var h7 = x4.AsAligned16()[xb + 15];
            float sl = Sum16(l0, l1, l2, l3) + Sum16(l4, l5, l6, l7), sh = Sum16(h0, h1, h2, h3) + Sum16(h4, h5, h6, h7);
            low.A = Q4KTUnit(w16, so, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
            if (n + 1 < N) low.B = Q4KTUnit(w16, so + row, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
            if (n + 2 < N) low.C = Q4KTUnit(w16, so + 2 * row, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
            if (n + 3 < N) low.D = Q4KTUnit(w16, so + 3 * row, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
            if (n + 4 < N) high.A = Q4KTUnit(w16, so + 4 * row, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
            if (n + 5 < N) high.B = Q4KTUnit(w16, so + 5 * row, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
            if (n + 6 < N) high.C = Q4KTUnit(w16, so + 6 * row, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
            if (n + 7 < N) high.D = Q4KTUnit(w16, so + 7 * row, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh);
        }
        cells[2 * set * units + unit] = low; cells[(2 * set + 1) * units + unit] = high;
        Group.Barrier();
        EvenStore(cells, output, tid, units, 2 * sets, first, N);
    }

    /// <summary>One row times Q5_K, and times the Q4_K matrices that ran on the kernels by shape before (short rows, few outputs), with the row in 16 bits (<see cref="Row16"/>) in the groups of <see cref="Shape16"/>. Env GGUF_ROW16_SHAPES=0 is the A/B, "4x1" or the like runs every matrix in that shape, for measurements.</summary>
    internal static bool Row16Shapes = Environment.GetEnvironmentVariable("GGUF_ROW16_SHAPES") != "0";
    internal static (int Outputs, int Sets)? Row16Shape = Environment.GetEnvironmentVariable("GGUF_ROW16_SHAPES")?.Split('x') is [var row16Outputs, var row16Sets] ? (int.Parse(row16Outputs), int.Parse(row16Sets)) : null;
    private readonly Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>?[] _shaped16 = new Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>?[8];

    /// <summary>Whether a group of these sets can add its sums: eight threads for every four outputs, at most 256 (two cells of the shared memory for each).</summary>
    internal static bool Fits16(int K, int outputs, int sets) { int units = K / 64; return K % 256 == 0 && units >= 2 * outputs && sets * units <= 256; }

    /// <summary>
    /// The outputs a thread computes and the sets of them a group holds, for one row in 16 bits; (0, 0): the kernels before are as good. MEASURED 2026-12-31 (RTX 2060, recorded, weights outside the cache), us before -> now, in brackets what reading the weights alone takes:
    /// Q5_K 1024 -> 6144 30.2 -> 23.7 (16.6), 2048 -> 1024 11.9 -> 10.0 (6.8), 3584 -> 1024 21.1 -> 14.9 (10.5), 2560 -> 6144 81.4 -> 47.0 (38.6), 2560 -> 10240 131 -> 73 (63), 4096 -> 14336 211 -> 146 (139), 14336 -> 4096 216 -> 181 (139); Q4_K 1024 -> 6144 25.3 -> 20.6 (13.9), 3584 -> 1024 23.2 -> 13.0 (8.9),
    /// 1536 -> 8960 39.1 -> 36.2 (28.1), 2048 -> 12288 60.2 -> 56.7 (49.9). A group takes 8 KB of shared memory, whatever its size, so a core holds eight: groups of 32 threads left half of it idle (1024 -> 4096, 256 groups, 15.4 us; 1024 -> 5120, 320 groups, 21.9; in groups of 64 17.8).
    /// Few outputs: a chain half as long, 1 us less (1024 -> 512 7.7 -> 5.6).
    /// RTX 4070 (cards with tensor cores of the 30 and 40 series, <paramref name="cores"/>): Q5_K in the same groups 2560 -> 6144 40.4 -> 27.9, 2560 -> 10240 62.1 -> 43.0, 1024 -> 6144 14.5 -> 12.4, 4096 -> 14336 99 -> 91. Q4_K only for few outputs and short rows:
    /// 3584 -> 1024 11.2 -> 7.6, 2560 -> 1024 7.1 -> 6.1, 6144 -> 1536 16.3 -> 15.0, 1024 -> 6144 12.5 -> 10.8, 1024 -> 2048 5.5 -> 5.2; the rest (1536 -> 8960, 2560 -> 10240, 4096 -> 14336) is as fast on the kernels before, 4096 -> 4096 faster there, and 8192 -> 2048 (26.7 here, 24.8 there: SmolLM2 1.7B writes 283 -> 289 tokens a second).
    /// </summary>
    internal static (int Outputs, int Sets) Shape16(GGMLType type, int K, int N, int evenSets, bool cores)
    {
        int units = K / 64;
        if (type == GGMLType.Q4_K && cores)
        {
            if (units > 16 && N > 1024 && (4 * N > K || units == 128)) return (0, 0);
            var shape = units == 16 && N >= 4096 || units > 40 ? (8, 2) : units > 16 ? (4, 4) : (4, 2); return Fits16(K, shape.Item1, shape.Item2) ? shape : (0, 0);
        }
        if (N <= 1024 && units <= 16 || N <= 512 && units <= 40) return Fits16(K, 4, 1) ? (4, 1) : (0, 0);
        if (units <= 32) return Fits16(K, 8, 4) ? (8, 4) : (0, 0);
        if (type == GGMLType.Q5_K && units <= 48 && N >= 2048) return (4, 4);       // five pieces of 16 bytes an output instead of three: eight outputs a thread take 9 to 11 % longer
        // RTX 4070, 2027-01-01, with the row rounded before (RoundOnce): Q5_K 4096 -> 4096 52.3 -> 51.4, 4096 -> 2048 28.3 -> 26.9
        if (type == GGMLType.Q5_K && cores && units == 64) return (4, 2);
        return evenSets > 0 && Fits16(K, 8, evenSets) ? (8, evenSets) : (0, 0);
    }

    private bool TryShaped16(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int K, int N, GGMLType type, string? row = null)
    {
        if (!Row16Shapes || type is not (GGMLType.Q4_K or GGMLType.Q5_K) || Row16Way != 8 || RowsAlike || ForceGenericRows || ShapedRows != null || EvenRows != null || Int8ActGemv || PackedRows == true || !Q4KVec || K % 256 != 0) return false;
        bool q5 = type == GGMLType.Q5_K;
        if ((((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 15) != 0) return false;
        var (outputs, sets) = Row16Shape ?? Shape16(type, K, N, EvenSets16(K) is > 0 and var even ? even : K / 64 > 128 ? 1 : 2, CudaCaps.TensorCores(_accelerator)); if (outputs == 0 || !Fits16(K, outputs, sets)) return false;
        bool rounded = RowFor(input, K, row, out var x4); ref var kernel = ref _shaped16[(rounded ? 4 : 0) + (q5 ? 2 : 0) + (outputs == 4 ? 1 : 0)];
        kernel ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(rounded ? Shaped<IsRounded>() : Shaped<RoundsItself>());
        kernel(new KernelConfig((N + sets * outputs - 1) / (sets * outputs), sets * (K / 64)), x4, weight.BaseView.Cast<W16>(), output, K, N, sets);
        LastRowsKernel = $"{(q5 ? "q5k" : "q4k")}-shaped16-{outputs}x{sets}x{K / 64}"; return true;
        Action<ArrayView<F4>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int> Shaped<TR>() where TR : struct, IRowFrom
            => q5 ? outputs == 4 ? EvenRow16Impl<Weights5, FourOutputs, TR> : EvenRow16Impl<Weights5, EightOutputs, TR> : outputs == 4 ? EvenRow16Impl<Weights4, FourOutputs, TR> : EvenRow16Impl<Weights4, EightOutputs, TR>;
    }

    private static void EvenRow16Impl<TW, TO, TR>(ArrayView<F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int sets) where TW : unmanaged, IWeights16<TW> where TO : struct, IOutputs where TR : struct, IRowFrom => EvenRow16Body<TW, TO, TR>(x4, w16, output, K, N, sets, Grid.IdxX);
    private static void EvenRow16Body<TW, TO, TR>(ArrayView<F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int sets, int grid) where TW : unmanaged, IWeights16<TW> where TO : struct, IOutputs where TR : struct, IRowFrom
        => EvenRow16Body<TW, TO, TR>(x4, w16, output, K, N, sets, grid, SharedMemory.Allocate<F4>(EvenCells));
    private static void EvenRow16Body<TW, TO, TR>(ArrayView<F4> x4, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int sets, int grid, ArrayView<F4> cells) where TW : unmanaged, IWeights16<TW> where TO : struct, IOutputs where TR : struct, IRowFrom
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = grid * sets * TO.Count, n = first + set * TO.Count, fours = TO.Count / 4;
        int t = unit & 3, row = (K >> 8) * TW.Pieces, at = (unit >> 2) * TW.Pieces; TR.Unit(x4, unit, out var l, out var h);
        cells[fours * set * units + unit] = Units16<TW>(w16, n, N, row, at, t, l, h); if (TO.Count == 8) cells[(2 * set + 1) * units + unit] = Units16<TW>(w16, n + 4, N, row, at, t, l, h);
        Group.Barrier();
        EvenStore(cells, output, tid, units, fours * sets, first, N);
    }
}
