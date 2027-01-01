using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// One row (a token) times two or three matrices in one launch: a block's gate and up, or its q, k and v, which all read the same input. A launch needs about 7 us to fill the card and to run empty again, and nothing else may run meanwhile in a
// recorded step. MEASURED 2026-12-29 (RTX 4070, recorded, Q4_K): 2560 -> 10240 39.6 us, 2560 -> 20480 71.7. The groups count through the matrices one after another; each does what it does in the launch of its own matrix.
// Small matrices (up to 1,024 outputs), which by themselves take the kernels by shape with fp32 rows, have the 16-bit rows of the others here.
public partial class FusedDequantMatMul
{
    /// <summary>A step of one token multiplies the matrices that read the same input in one launch (CUDA). Read when a session is made. Env GGUF_JOINED_ROWS=0 is the A/B.</summary>
    public static bool JoinedRows = Environment.GetEnvironmentVariable("GGUF_JOINED_ROWS") != "0";

    /// <summary>For <see cref="StepFusion"/>: the type of a matrix that may be multiplied with others in one launch on this accelerator; null: none may.</summary>
    internal static Func<string, GGMLType?>? OneLaunch(Accelerator accelerator, Func<string, GGMLType?> typeOf)
        => JoinedRows && accelerator.AcceleratorType == AcceleratorType.Cuda ? name => typeOf(name) is GGMLType.Q4_K or GGMLType.Q4_0 ? typeOf(name) : null : null;

    // up to three matrices and their outputs; a matrix that is not there has no outputs
    internal struct Three<T> where T : unmanaged { public ArrayView1D<T, Stride1D.Dense> W0, W1, W2; public FV O0, O1, O2; public int N0, N1, N2; }
    private readonly Action<KernelConfig, ArrayView<F4>, Three<W16>, int, int>?[] _joinedEven = new Action<KernelConfig, ArrayView<F4>, Three<W16>, int, int>?[2], _joinedRow16 = new Action<KernelConfig, ArrayView<F4>, Three<W16>, int, int>?[2];
    private Action<KernelConfig, ArrayView<F4>, Three<int>, int, int, int>? _joinedQ40;

    /// <summary>outputs[i] = weights[i] [ns[i]][K] x input[K] for matrices of one type; false, and nothing launched, where one launch does not apply.</summary>
    internal bool ForwardJoinedRow(FV input, IReadOnlyList<ArrayView1D<byte, Stride1D.Dense>> weights, GGMLType type, IReadOnlyList<int> ns, IReadOnlyList<FV> outputs, int K, string? row = null)
    {
        int count = weights.Count; if (!JoinedRows || RoundAll != 0 || count is < 2 or > 3 || _accelerator.AcceleratorType != AcceleratorType.Cuda || ForceGenericRows || RowsAlike || Int8ActGemv || type is not (GGMLType.Q4_K or GGMLType.Q4_0 or GGMLType.Q8_0) || K % 256 != 0) return false;
        int wide = type == GGMLType.Q4_K ? 15 : 3; if ((((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || weights.Any(w => (((IContiguousArrayView)w.BaseView).IndexInBytes & wide) != 0)) return false;
        var x4 = input.SubView(0, (long)K).BaseView.Cast<F4>(); int Groups(int each) => ns.Sum(n => (n + each - 1) / each);
        if (type == GGMLType.Q4_K)
        {
            if (Row16Way != 8 || !Q4KVec || ShapedRows != null || PackedRows == true) return false;
            int sets = Row16Shapes && EvenRows == null && !CudaCaps.TensorCores(_accelerator) && K <= 2048 && Fits16(K, EvenOutputs, 4) ? 4 : EvenSets16(K); var m = Of<W16>(); int form = RowFor(input, K, row, out x4) ? 1 : 0;
            if (sets > 0) (_joinedEven[form] ??= _accelerator.LoadStreamKernel<ArrayView<F4>, Three<W16>, int, int>(form == 1 ? JoinedEvenImpl<IsRounded> : JoinedEvenImpl<RoundsItself>))(new KernelConfig(Groups(sets * EvenOutputs), sets * (K / 64)), x4, m, K, sets);
            else (_joinedRow16[form] ??= _accelerator.LoadStreamKernel<ArrayView<F4>, Three<W16>, int, int>(form == 1 ? JoinedRow16Impl<IsRounded> : JoinedRow16Impl<RoundsItself>))(new KernelConfig(Groups(Q4KVecCols * 8), Q4KVecCols * 32), x4, m, K, Q4KVecCols * 8);
            LastRowsKernel = $"q4k-joined{count}-{(sets > 0 ? $"even16-{sets}x{K / 64}" : "row16-8")}"; return true;
        }
        if (type == GGMLType.Q8_0)
        {
            if (!JoinedQ8 || !Row16Shapes || Row16Way != 8 || !Fits16(K, EvenOutputs, JoinedQ8Sets) || ns.Any(n => n % 4 != 0 || n > JoinedQ8Most)) return false;
            (_joinedQ8 ??= _accelerator.LoadStreamKernel<ArrayView<F4>, Three<int>, int, int>(JoinedQ8Impl))(new KernelConfig(Groups(4 * JoinedQ8Sets), JoinedQ8Sets * (K / 64)), x4, Of<int>(), K, JoinedQ8Sets);
            LastRowsKernel = $"q8-joined{count}-{JoinedQ8Sets}x{K / 64}"; return true;
        }
        int most = ns.Max(); var (lanes, shaped) = ShapeOf(type, K, most, _accelerator.MaxGroupSize.X, true, EvenByItself); if (lanes == 0 || ns.Any(n => !TakesShaped(type, 1, K, n))) return false;
        (_joinedQ40 ??= _accelerator.LoadStreamKernel<ArrayView<F4>, Three<int>, int, int, int>(JoinedQ40Impl))(new KernelConfig(Groups(4 * shaped), lanes * shaped), x4, Of<int>(), K, lanes, shaped);
        LastRowsKernel = $"q4_0-joined{count}-{lanes}x{shaped}"; return true;

        Three<T> Of<T>() where T : unmanaged
        {
            ArrayView1D<T, Stride1D.Dense> W(int i) => weights[i < count ? i : 0].Cast<byte, T>(); FV O(int i) => outputs[i < count ? i : 0];
            return new() { W0 = W(0), W1 = W(1), W2 = W(2), O0 = O(0), O1 = O(1), O2 = O(2), N0 = ns[0], N1 = ns[1], N2 = count > 2 ? ns[2] : 0 };
        }
    }

    /// <summary>
    /// Matrices of Q8_0 over one input in one launch: the gate and the decay of a delta net layer, 4096 -> 32 each in Qwen3.5 9B, where the four products of the layer are too wide for one launch (<see cref="MixedFits"/>) and these two took 4.4 us each (Nsight Systems, RTX 4070, 2027-01-01; llama.cpp, two in one launch, 2.1).
    /// Env GGUF_JOINED_Q8=0 is the A/B, 1, 2 or 4 the sets of four outputs a group holds.
    /// </summary>
    internal static readonly bool JoinedQ8 = Environment.GetEnvironmentVariable("GGUF_JOINED_Q8") != "0";
    internal const int JoinedQ8Most = 256;      // outputs a matrix: larger ones have their own kernel
    private static readonly int JoinedQ8Sets = int.TryParse(Environment.GetEnvironmentVariable("GGUF_JOINED_Q8"), out int q8Sets) && q8Sets > 0 ? q8Sets : 1;
    private Action<KernelConfig, ArrayView<F4>, Three<int>, int, int>? _joinedQ8;
    private static void JoinedQ8Impl(ArrayView<F4> x4, Three<int> m, int K, int sets)
    {
        int grid = Grid.IdxX; Pick(m, 4 * sets, ref grid, out var w, out var o, out int matrixN); var cells = SharedMemory.Allocate<F4>(EvenCells);
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = grid * sets * 4, n = first + set * 4, row = units * 17;
        cells[set * units + unit] = n < matrixN ? Unit4Q8(x4, w, n * row + unit * 17, row, unit << 4) : default;     // all four outputs are there or none
        Group.Barrier();
        EvenStore(cells, o, tid, units, sets, first, matrixN);
    }

    // the matrix group `grid` works on, with the group's number within it; `each`: outputs a group
    private static void Pick<T>(Three<T> m, int each, ref int grid, out ArrayView1D<T, Stride1D.Dense> w, out FV o, out int n) where T : unmanaged
    {
        w = m.W0; o = m.O0; n = m.N0; int groups = (n + each - 1) / each; if (grid < groups) return;
        grid -= groups; w = m.W1; o = m.O1; n = m.N1; groups = (n + each - 1) / each; if (grid < groups) return;
        grid -= groups; w = m.W2; o = m.O2; n = m.N2;
    }
    private static void JoinedEvenImpl<TR>(ArrayView<F4> x4, Three<W16> m, int K, int sets) where TR : struct, IRowFrom { int grid = Grid.IdxX; Pick(m, sets * EvenOutputs, ref grid, out var w, out var o, out int n); EvenRow16Body<Weights4, EightOutputs, TR>(x4, w.BaseView, o, K, n, sets, grid); }
    private static void JoinedRow16Impl<TR>(ArrayView<F4> x4, Three<W16> m, int K, int each) where TR : struct, IRowFrom { int grid = Grid.IdxX; Pick(m, each, ref grid, out var w, out var o, out int n); Row16Body<EightOutputs, TR>(x4, w.BaseView, o, K, n, grid); }
    private static void JoinedQ40Impl(ArrayView<F4> x4, Three<int> m, int K, int lanes, int sets) { int grid = Grid.IdxX; Pick(m, 4 * sets, ref grid, out var w, out var o, out int n); ShapedQ40Body(x4, w, o, K, n, lanes, sets, grid); }
}
