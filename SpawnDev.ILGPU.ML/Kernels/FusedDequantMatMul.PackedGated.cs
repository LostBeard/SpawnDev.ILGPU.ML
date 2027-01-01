using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using F4 = Vec4LoadMatMul.F4;

// A token's feed-forward on packed dot products (PackedRows): gate, up and their activation in one launch in place of three. A launch waits until the one before it has left the card, and nothing else runs meanwhile. A set of eight sums has
// four of the gate and the four of the up matrix that belong to them, so a group writes its outputs without asking another one, and there is one output: WGSL cannot choose between two at run time.
public partial class FusedDequantMatMul
{
    private readonly Dictionary<(GGMLType, GateKind), Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, FV, int, int, int>> _packedGatedQ4K = new();
    private readonly Dictionary<(GGMLType, GateKind), Action<KernelConfig, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, int, int, int>> _packedGatedQ40 = new();

    /// <summary>output[N] = act(wGate x input) * (wUp x input) for one row and two matrices [N][K] of one type, Q4_K or Q4_0; false, and nothing launched, where the two would not run on packed dot products by themselves.</summary>
    internal bool TryPackedGatedRow(FV input, ArrayView1D<byte, Stride1D.Dense> wGate, ArrayView1D<byte, Stride1D.Dense> wUp, GGMLType type, FV output, int K, int N, GateKind gate, string? row = null)
    {
        if (!GatedProducts || gate == GateKind.None || type is not (GGMLType.Q4_K or GGMLType.Q4_0) || RowsAlike || ForceGenericRows || ShapedRows != null || Int8ActGemv || _accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) return false;
        if (OneIn8Bits && (long)N * K >= (type == GGMLType.Q4_K ? PackedMinWeights : PackedQ40MinWeights)) return type == GGMLType.Q4_K ? PackedGatedTokensQ4K(input, wGate, wUp, output, 1, K, N, gate, true, row) : PackedGatedTokensQ40(input, wGate, wUp, output, 1, K, N, gate, true, row);
        if (!(PackedRows ?? (long)N * K >= (type == GGMLType.Q4_K ? PackedMinWeights : PackedQ40MinWeights) && PackedByItself)) return false;
        int sets = PackedSets(K, _accelerator.MaxGroupSize.X), wide = type == GGMLType.Q4_K ? 15 : 3; long At(IContiguousArrayView v) => v.IndexInBytes;
        if (sets == 0 || (At(input.BaseView) & 15) != 0 || ((At(wGate.BaseView) | At(wUp.BaseView)) & wide) != 0) return false;
        var config = new KernelConfig((N + sets * 4 - 1) / (sets * 4), sets * (K / 64)); var x16 = PackedInput(input, K, row);
        if (type == GGMLType.Q4_K)
        {
            if (!_packedGatedQ4K.TryGetValue((type, gate), out var kernel)) _packedGatedQ4K[(type, gate)] = kernel = gate switch { GateKind.Silu => GatedQ4K<Gates.Silu>(), GateKind.GeluTanh => GatedQ4K<Gates.GeluTanh>(), _ => GatedQ4K<Gates.Gelu>() };
            kernel(config, x16, wGate.BaseView.Cast<W16>(), wUp.BaseView.Cast<W16>(), output, K, N, sets);
        }
        else
        {
            if (!_packedGatedQ40.TryGetValue((type, gate), out var kernel)) _packedGatedQ40[(type, gate)] = kernel = gate switch { GateKind.Silu => GatedQ40<Gates.Silu>(), GateKind.GeluTanh => GatedQ40<Gates.GeluTanh>(), _ => GatedQ40<Gates.Gelu>() };
            kernel(config, x16, wGate.BaseView.Cast<int>(), wUp.BaseView.Cast<int>(), output, K, N, sets);
        }
        LastRowsKernel = $"{(type == GGMLType.Q4_K ? "q4k" : "q40")}-packed-gated-{sets}x{K / 64}"; return true;
    }
    private Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, FV, int, int, int> GatedQ4K<TG>() where TG : unmanaged, IGate => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, FV, int, int, int>(PackedGatedQ4KImpl<TG>);
    private Action<KernelConfig, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, int, int, int> GatedQ40<TG>() where TG : unmanaged, IGate => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, int, int, int>(PackedGatedQ40Impl<TG>);

    private static void PackedGatedQ4KImpl<TG>(ArrayView<W16> x16, ArrayView<W16> wGate, ArrayView<W16> wUp, FV output, int K, int N, int sets) where TG : unmanaged, IGate
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4;
        var cells = SharedMemory.Allocate<F4>(EvenCells); F4 gate = default, up = default;
        if (n < N)
        {
            int t = unit & 3, row = (K >> 8) * 9, so = n * row + (unit >> 2) * 9; var l = Ready32(x16, unit * 10); var h = Ready32(x16, unit * 10 + 5);
            gate.A = UnitPacked(wGate, so, t, l, h); up.A = UnitPacked(wUp, so, t, l, h); if (n + 1 < N) { gate.B = UnitPacked(wGate, so + row, t, l, h); up.B = UnitPacked(wUp, so + row, t, l, h); }
            if (n + 2 < N) { gate.C = UnitPacked(wGate, so + 2 * row, t, l, h); up.C = UnitPacked(wUp, so + 2 * row, t, l, h); } if (n + 3 < N) { gate.D = UnitPacked(wGate, so + 3 * row, t, l, h); up.D = UnitPacked(wUp, so + 3 * row, t, l, h); }
        }
        cells[2 * set * units + unit] = gate; cells[(2 * set + 1) * units + unit] = up;
        Group.Barrier();
        GatedStore<TG>(cells, output, tid, units, sets, first, N);
    }

    private static void PackedGatedQ40Impl<TG>(ArrayView<W16> x16, ArrayView<int> wGate, ArrayView<int> wUp, FV output, int K, int N, int sets) where TG : unmanaged, IGate
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4;
        var cells = SharedMemory.Allocate<F4>(EvenCells); F4 gate = default, up = default;
        if (n < N)
        {
            int row = units * 9, so = (n * units + unit) * 9; var l = Ready32(x16, unit * 10); var h = Ready32(x16, unit * 10 + 5);
            gate.A = UnitQ40(wGate, so, l, h); up.A = UnitQ40(wUp, so, l, h); if (n + 1 < N) { gate.B = UnitQ40(wGate, so + row, l, h); up.B = UnitQ40(wUp, so + row, l, h); }
            if (n + 2 < N) { gate.C = UnitQ40(wGate, so + 2 * row, l, h); up.C = UnitQ40(wUp, so + 2 * row, l, h); } if (n + 3 < N) { gate.D = UnitQ40(wGate, so + 3 * row, l, h); up.D = UnitQ40(wUp, so + 3 * row, l, h); }
        }
        cells[2 * set * units + unit] = gate; cells[(2 * set + 1) * units + unit] = up;
        Group.Barrier();
        GatedStore<TG>(cells, output, tid, units, sets, first, N);
    }

    // EvenStore for sets whose first four sums are the gate's and whose other four the up matrix's
    private static void GatedStore<TG>(ArrayView<F4> cells, FV output, int tid, int units, int sets, int n0, int N) where TG : unmanaged, IGate
    {
        EvenParts(cells, tid, units, 2 * sets);
        if (tid < sets)
        {
            int at = 2 * tid * units, n = n0 + 4 * tid; float a = 0f, b = 0f, c = 0f, d = 0f, e = 0f, f = 0f, g = 0f, h = 0f;
            for (int part = 0; part < 8; part++) { var v = cells[at + part]; var w = cells[at + units + part]; a += v.A; b += v.B; c += v.C; d += v.D; e += w.A; f += w.B; g += w.C; h += w.D; }
            var act = default(TG); if (n < N) output[n] = act.Of(a, e); if (n + 1 < N) output[n + 1] = act.Of(b, f); if (n + 2 < N) output[n + 2] = act.Of(c, g); if (n + 3 < N) output[n + 3] = act.Of(d, h);
        }
    }
}
