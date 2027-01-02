using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// ForwardJoinedRow for matrices of different types: one row times up to four of them in one launch. A delta net layer of Qwen3.5 0.8B multiplies its input with four matrices: 1024 -> 6144 in Q5_K, 1024 -> 2048 in Q4_K and twice 1024 -> 16 in Q8_0,
// and the two small ones took a launch each. All groups have the same number of threads and share one piece of shared memory; a group works on one matrix, with the kernel body of its type.
public partial class FusedDequantMatMul
{
    /// <summary>A step of one token multiplies matrices of different types (Q4_K, Q5_K, Q8_0) that read the same input in one launch (CUDA, and where a browser has <see cref="JoinsPacked"/>). Read when a session is made. Env GGUF_MIXED_ROWS=0 is the A/B.</summary>
    public static bool MixedRows = Environment.GetEnvironmentVariable("GGUF_MIXED_ROWS") != "0";
    private const int MixedSets = 4, MixedWidth = 2048;     // the sets of outputs a group holds, and the longest row: a thread a unit of 64 weights, 128 threads at most

    /// <summary>For <see cref="StepFusion"/>: the type of a matrix that may be multiplied with others of other types in one launch on this accelerator; null: none may.</summary>
    internal static Func<string, GGMLType?>? MixedLaunch(Accelerator accelerator, Func<string, GGMLType?> typeOf)
        => MixedRows && JoinedRows && (accelerator.AcceleratorType == AcceleratorType.Cuda || JoinsPacked(accelerator)) ? name => typeOf(name) is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q8_0 ? typeOf(name) : null : null;
    /// <summary>Whether a row of this many weights runs in one launch. Longer ones do not gain by it: MEASURED 2026-12-31 (RTX 4070), Qwen3.5 9B, 4,096 wide, in groups of two sets, writes 77.7 tokens a second, with a launch a matrix 78.0. Their products are one step of the graph all the same:
    /// with 282 steps instead of 354 that model reads a prompt of 256 tokens at 3,401 to 3,422 tokens a second instead of 3,193 to 3,197; the kernels take as long, the card waits less between them.</summary>
    private static bool MixedFits(int K) => K <= MixedWidth && Fits16(K, EvenOutputs, MixedSets);

    // up to four matrices, each seen as pieces of 16 bytes (Q4_K, Q5_K) and as integers (Q8_0), and their outputs; Type: 4, 5 or 8; a matrix that is not there has no outputs
    internal struct MixedMatrices { public ArrayView1D<W16, Stride1D.Dense> W0, W1, W2, W3; public ArrayView1D<int, Stride1D.Dense> I0, I1, I2, I3; public FV O0, O1, O2, O3; public int N0, N1, N2, N3, T0, T1, T2, T3; }
    private Action<KernelConfig, ArrayView<F4>, MixedMatrices, int>? _mixedRow;

    /// <summary>outputs[i] = weights[i] [ns[i]][K] x input[K] for two to four matrices of the types of <see cref="MixedLaunch"/>; false, and nothing launched, where one launch does not apply.</summary>
    internal bool ForwardMixedRow(FV input, IReadOnlyList<ArrayView1D<byte, Stride1D.Dense>> weights, IReadOnlyList<GGMLType> types, IReadOnlyList<int> ns, IReadOnlyList<FV> outputs, int K, string? row = null)
    {
        if (TryPackedDelta(input, weights, types, ns, outputs, K, row)) return true;
        int count = weights.Count; if (!MixedRows || !JoinedRows || RoundAll != 0 || count is < 2 or > 4 || !MixedFits(K) || _accelerator.AcceleratorType != AcceleratorType.Cuda || ForceGenericRows || RowsAlike || Int8ActGemv || !Row16Shapes || Row16Shape != null || Row16Way != 8 || !Q4KVec || EvenRows != null || ShapedRows != null || PackedRows == true) return false;
        if (types.Any(t => t is not (GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q8_0)) || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || weights.Any(w => (((IContiguousArrayView)w.BaseView).IndexInBytes & 15) != 0)) return false;
        for (int i = 0; i < count; i++) if (types[i] == GGMLType.Q8_0 && ns[i] % 4 != 0) return false;
        int From(int i) => i < count ? i : 0; ArrayView1D<W16, Stride1D.Dense> W(int i) => weights[From(i)].Cast<byte, W16>(); ArrayView1D<int, Stride1D.Dense> I(int i) => weights[From(i)].Cast<byte, int>(); int N(int i) => i < count ? ns[i] : 0; int T(int i) => types[From(i)] switch { GGMLType.Q5_K => 5, GGMLType.Q4_K => 4, _ => 8 };
        int groups = 0; for (int i = 0; i < count; i++) groups += MixedGroups(N(i), T(i));
        (_mixedRow ??= _accelerator.LoadStreamKernel<ArrayView<F4>, MixedMatrices, int>(MixedRowImpl))(new KernelConfig(groups, MixedSets * (K / 64)), input.SubView(0, (long)K).BaseView.Cast<F4>(), new() { W0 = W(0), W1 = W(1), W2 = W(2), W3 = W(3), I0 = I(0), I1 = I(1), I2 = I(2), I3 = I(3),
            O0 = outputs[0], O1 = outputs[1], O2 = outputs[From(2)], O3 = outputs[From(3)], N0 = N(0), N1 = N(1), N2 = N(2), N3 = N(3), T0 = T(0), T1 = T(1), T2 = T(2), T3 = T(3) }, K);
        LastRowsKernel = $"mixed{count}-{MixedSets}x{K / 64}"; return true;
    }

    private static int MixedGroups(int n, int type) { int each = MixedSets * (type == 8 ? 4 : EvenOutputs); return (n + each - 1) / each; }

    // the matrix group `grid` works on, with the group's number within it
    private static void PickMixed(MixedMatrices m, ref int grid, out ArrayView1D<W16, Stride1D.Dense> w, out ArrayView1D<int, Stride1D.Dense> ints, out FV o, out int n, out int type)
    {
        w = m.W0; ints = m.I0; o = m.O0; n = m.N0; type = m.T0; int groups = MixedGroups(n, type); if (grid < groups) return;
        grid -= groups; w = m.W1; ints = m.I1; o = m.O1; n = m.N1; type = m.T1; groups = MixedGroups(n, type); if (grid < groups) return;
        grid -= groups; w = m.W2; ints = m.I2; o = m.O2; n = m.N2; type = m.T2; groups = MixedGroups(n, type); if (grid < groups) return;
        grid -= groups; w = m.W3; ints = m.I3; o = m.O3; n = m.N3; type = m.T3;
    }

    private static void MixedRowImpl(ArrayView<F4> x4, MixedMatrices all, int K)
    {
        int grid = Grid.IdxX; PickMixed(all, ref grid, out var pieces, out var ints, out var output, out int matrixN, out int type);
        var cells = SharedMemory.Allocate<F4>(EvenCells);
        if (type == 5) EvenRow16Body<Weights5, EightOutputs, RoundsItself>(x4, pieces.BaseView, output, K, matrixN, MixedSets, grid, cells);
        else if (type == 4) EvenRow16Body<Weights4, EightOutputs, RoundsItself>(x4, pieces.BaseView, output, K, matrixN, MixedSets, grid, cells);
        else
        {
            int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = grid * MixedSets * 4, n = first + set * 4, row = units * 17;
            // all four outputs are there or none: ForwardMixedRow takes only multiples of four
            cells[set * units + unit] = n < matrixN ? Unit4Q8(x4, ints, n * row + unit * 17, row, unit << 4) : default;
            Group.Barrier();
            EvenStore(cells, output, tid, units, MixedSets, first, matrixN);
        }
    }
}
