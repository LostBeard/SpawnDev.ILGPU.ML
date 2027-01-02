using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// The four products of a delta net layer over one input (MixedRows) on packed dot products, above all for WebGPU: two large matrices in Q4_K or Q5_K and two small ones in Q8_0. In a browser on Direct3D no launch overlaps another, not even where
// both only read what they share and the shader says so: each writes a buffer that an earlier step wrote, and Chrome puts a barrier before that (tried with var<storage, read>, Chrome on an RTX 4070, 2027-01-02: 2.52 ms a token both ways).
// A group works on one matrix. The inputs are rounded to 8 bits, as llama.cpp does for all three types.
public partial class FusedDequantMatMul
{
    /// <summary>Whether a token's products of different types run in one launch on packed dot products: where a single token's inputs are rounded to 8 bits by themselves (<see cref="OneTokenIn8Bits"/>), and ten buffers fit a launch.</summary>
    internal static bool JoinsPacked(Accelerator accelerator) => accelerator is global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web && web.MaxStorageBufferBindings >= 10 && (OneTokenIn8Bits ?? PackedRows == null && TokensIn8Bits && PacksByItself(accelerator));

    private readonly Dictionary<(GGMLType, GGMLType), Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, FV, FV, FV, DeltaShape>> _packedDelta = new();
    public struct DeltaShape { public int K, Sets, N0, N1, N2, N3; }

    /// <summary>One output's share of 64 weights of a large matrix.</summary>
    internal interface ISuperUnit { int Pieces { get; } float Of(ArrayView<W16> w, int super, int t, Unit8Bits x); }
    internal struct SuperQ4K : ISuperUnit { public readonly int Pieces => 9; public readonly float Of(ArrayView<W16> w, int super, int t, Unit8Bits x) => default(In8).Q4K(TwelveAt(w, super, t), x); }
    internal struct SuperQ5K : ISuperUnit { public readonly int Pieces => 11; public readonly float Of(ArrayView<W16> w, int super, int t, Unit8Bits x) => UnitQ5K(w, super, t, x); }

    private bool TryPackedDelta(FV input, IReadOnlyList<ArrayView1D<byte, Stride1D.Dense>> w, IReadOnlyList<GGMLType> types, IReadOnlyList<int> ns, IReadOnlyList<FV> o, int K, string? row)
    {
        if (!MixedRows || RoundAll != 0 || w.Count != 4 || TokensAlike || !JoinsPacked(_accelerator) || !OneIn8Bits) return false;
        return PackedDelta(input, w, types, ns, o, K, row);
    }

    /// <summary>The launch itself, for tests on every device that has the instruction; false where the matrices are others or the layout does not fit.</summary>
    internal bool PackedDelta(FV input, IReadOnlyList<ArrayView1D<byte, Stride1D.Dense>> w, IReadOnlyList<GGMLType> types, IReadOnlyList<int> ns, IReadOnlyList<FV> o, int K, string? row = null)
    {
        static bool Large(GGMLType t) => t is GGMLType.Q4_K or GGMLType.Q5_K; long At(IContiguousArrayView v) => v.IndexInBytes;
        int sets = PackedSets(K, _accelerator.MaxGroupSize.X); if (sets == 0 || !Large(types[0]) || !Large(types[1]) || types[2] != GGMLType.Q8_0 || types[3] != GGMLType.Q8_0) return false;
        if (((At(input.BaseView) | At(w[0].BaseView) | At(w[1].BaseView)) & 15) != 0 || ((At(w[2].BaseView) | At(w[3].BaseView)) & 3) != 0) return false;
        int groups = 0; for (int i = 0; i < 4; i++) groups += GroupsOf(ns[i], 4 * sets); if (groups > 65535) return false;
        if (!_packedDelta.TryGetValue((types[0], types[1]), out var kernel)) _packedDelta[(types[0], types[1])] = kernel = (types[0], types[1]) switch
        {
            (GGMLType.Q4_K, GGMLType.Q4_K) => Load<SuperQ4K, SuperQ4K>(), (GGMLType.Q5_K, GGMLType.Q4_K) => Load<SuperQ5K, SuperQ4K>(), (GGMLType.Q4_K, _) => Load<SuperQ4K, SuperQ5K>(), _ => Load<SuperQ5K, SuperQ5K>(),
        };
        kernel(new KernelConfig(groups, sets * (K / 64)), TokenInputs(input, K, true, row), w[0].BaseView.Cast<W16>(), w[1].BaseView.Cast<W16>(), w[2].BaseView.Cast<int>(), w[3].BaseView.Cast<int>(), o[0], o[1], o[2], o[3], new() { K = K, Sets = sets, N0 = ns[0], N1 = ns[1], N2 = ns[2], N3 = ns[3] });
        LastRowsKernel = $"packed-delta-{sets}x{K / 64}"; return true;
        Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, FV, FV, FV, DeltaShape> Load<TA, TB>() where TA : unmanaged, ISuperUnit where TB : unmanaged, ISuperUnit
            => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, FV, FV, FV, DeltaShape>(PackedDeltaImpl<TA, TB>);
    }
    private static int GroupsOf(int n, int each) => (n + each - 1) / each;

    private static void PackedDeltaImpl<TA, TB>(ArrayView<W16> x16, ArrayView<W16> w0, ArrayView<W16> w1, ArrayView<int> w2, ArrayView<int> w3, FV o0, FV o1, FV o2, FV o3, DeltaShape s) where TA : unmanaged, ISuperUnit where TB : unmanaged, ISuperUnit
    {
        int units = s.K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, each = s.Sets * 4, which = 0, grid = Grid.IdxX, N = s.N0, groups = GroupsOf(s.N0, each);
        if (grid >= groups) { grid -= groups; which = 1; N = s.N1; groups = GroupsOf(s.N1, each); if (grid >= groups) { grid -= groups; which = 2; N = s.N2; groups = GroupsOf(s.N2, each); if (grid >= groups) { grid -= groups; which = 3; N = s.N3; } } }
        int first = grid * each, n = first + set * 4; var cells = SharedMemory.Allocate<F4>(EvenCells); F4 o = default;
        if (n < N)
        {
            var x = default(In8).Read(x16, unit);
            if (which == 0) o = FourOf<TA>(w0, n, N, s.K, unit, x); else if (which == 1) o = FourOf<TB>(w1, n, N, s.K, unit, x); else if (which == 2) o = FourQ8(w2, n, N, units, unit, x); else o = FourQ8(w3, n, N, units, unit, x);
        }
        cells[set * units + unit] = o;
        Group.Barrier();
        EvenParts(cells, tid, units, s.Sets);
        if (tid < s.Sets)
        {
            int at = tid * units; n = first + 4 * tid; float a = 0f, b = 0f, c = 0f, d = 0f; for (int part = 0; part < 8; part++) { var v = cells[at + part]; a += v.A; b += v.B; c += v.C; d += v.D; }
            if (which == 0) Four(o0, n, N, a, b, c, d); else if (which == 1) Four(o1, n, N, a, b, c, d); else if (which == 2) Four(o2, n, N, a, b, c, d); else Four(o3, n, N, a, b, c, d);
        }
    }
    private static void Four(FV output, int n, int N, float a, float b, float c, float d) { if (n < N) output[n] = a; if (n + 1 < N) output[n + 1] = b; if (n + 2 < N) output[n + 2] = c; if (n + 3 < N) output[n + 3] = d; }

    private static F4 FourOf<TS>(ArrayView<W16> w, int n, int N, int K, int unit, Unit8Bits x) where TS : unmanaged, ISuperUnit
    {
        var of = default(TS); int row = (K >> 8) * of.Pieces, so = n * row + (unit >> 2) * of.Pieces, t = unit & 3; var o = new F4 { A = of.Of(w, so, t, x) };
        if (n + 1 < N) o.B = of.Of(w, so + row, t, x); if (n + 2 < N) o.C = of.Of(w, so + 2 * row, t, x); if (n + 3 < N) o.D = of.Of(w, so + 3 * row, t, x); return o;
    }

    // Q8_0: a unit of 64 weights is two blocks of 34 bytes, 17 words, a step and 32 signed bytes each; the first block's bytes begin half a word off
    private static F4 FourQ8(ArrayView<int> w, int n, int N, int units, int unit, Unit8Bits x)
    {
        int row = units * 17, at = n * row + unit * 17; var o = new F4 { A = UnitQ80(w, at, x) };
        if (n + 1 < N) o.B = UnitQ80(w, at + row, x); if (n + 2 < N) o.C = UnitQ80(w, at + 2 * row, x); if (n + 3 < N) o.D = UnitQ80(w, at + 3 * row, x); return o;
    }
    private static float UnitQ80(ArrayView<int> w, int at, Unit8Bits x)
    {
        int a = w[at], b = w[at + 1], c = w[at + 2], d = w[at + 3], e = w[at + 4], f = w[at + 5], g = w[at + 6], h = w[at + 7], i = w[at + 8];
        int p = IntrinsicMath.Dot4I8Packed(x.A, (uint)Shifted(a, b), 0); p = IntrinsicMath.Dot4I8Packed(x.B, (uint)Shifted(b, c), p); p = IntrinsicMath.Dot4I8Packed(x.C, (uint)Shifted(c, d), p); p = IntrinsicMath.Dot4I8Packed(x.D, (uint)Shifted(d, e), p);
        p = IntrinsicMath.Dot4I8Packed(x.E, (uint)Shifted(e, f), p); p = IntrinsicMath.Dot4I8Packed(x.F, (uint)Shifted(f, g), p); p = IntrinsicMath.Dot4I8Packed(x.G, (uint)Shifted(g, h), p); p = IntrinsicMath.Dot4I8Packed(x.H, (uint)Shifted(h, i), p);
        int q = IntrinsicMath.Dot4I8Packed(x.I, (uint)w[at + 9], 0); q = IntrinsicMath.Dot4I8Packed(x.J, (uint)w[at + 10], q); q = IntrinsicMath.Dot4I8Packed(x.K, (uint)w[at + 11], q); q = IntrinsicMath.Dot4I8Packed(x.L, (uint)w[at + 12], q);
        q = IntrinsicMath.Dot4I8Packed(x.M, (uint)w[at + 13], q); q = IntrinsicMath.Dot4I8Packed(x.N, (uint)w[at + 14], q); q = IntrinsicMath.Dot4I8Packed(x.O, (uint)w[at + 15], q); q = IntrinsicMath.Dot4I8Packed(x.P, (uint)w[at + 16], q);
        return HalfBits(a & 0xFFFF) * (x.Step0 * p) + HalfBits((i >> 16) & 0xFFFF) * (x.Step1 * q);
    }
}
