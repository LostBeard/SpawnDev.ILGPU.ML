using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

// PackedRows for Q4_0 (Gemma 4 E2B's file from Google): the same 16-bit inputs, packed dot products and layout, a thread for each unit of 64 weights. A unit is two blocks of 18 bytes, 36 in all, so its nine words begin at any word of 16 bytes.
// They are read one by one: in three loads of 16 bytes, moved to the front by where the unit begins, 12288 -> 1536 took 81 us, so 69, and no other width gained (Chrome, RTX 4070, by turns, 2026-12-30).
public partial class FusedDequantMatMul
{
    /// <summary>
    /// From this many weights on by itself (<see cref="PackedRows"/> = null). MEASURED (Chrome, RTX 4070, Gemma 4 E2B Q4_0, 2026-12-30, mean us in a token, shaped kernel -> this one): 1536 -> 12288 55.7 -> 38.2, 12288 -> 1536 59.8 -> 52.6 (before it read by words), 1536 <-> 6144 30.9 and 35.6 -> 21.7,
    /// 1536 <-> 2048 (3.1 M) 12.9 and 13.1 -> 11.5 and 9.7; 1536 <-> 256 (0.4 M) 6.3 -> 7.9. The whole model 71.7 -> 79 to 80 tokens a second.
    /// </summary>
    private const long PackedQ40MinWeights = 3_000_000;
    private Action<KernelConfig, ArrayView<W16>, ArrayView<int>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _packedQ40;

    /// <summary>output[N] = weight [N][K] x input[K] for a Q4_0 matrix; false, and nothing launched, where it does not apply (<see cref="PackedRows"/>).</summary>
    private bool TryPackedRowQ40(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int K, int N, string? row)
    {
        if (!(PackedRows ?? (long)N * K >= PackedQ40MinWeights && PackedByItself) || _accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) return false;
        int sets = PackedSets(K, _accelerator.MaxGroupSize.X); if (sets == 0 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 3) != 0) return false;
        _packedQ40 ??= _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<int>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(PackedQ40Impl);
        _packedQ40(new KernelConfig((N + sets * EvenOutputs - 1) / (sets * EvenOutputs), sets * (K / 64)), PackedInput(input, K, row), weight.BaseView.Cast<int>(), output, K, N, sets);
        LastRowsKernel = $"q40-packed-{sets}x{K / 64}"; return true;
    }

    // a block's 32 half bytes times 32 inputs: the low halves of its 16 bytes are weights 0..15, the high ones 16..31
    private static int SumBlock(int p, int q, int r, int s, Bytes16 x)
    {
        const uint m = 0x0F0F0F0Fu; uint a = (uint)p & m, b = (uint)q & m, c = (uint)r & m, d = (uint)s & m, e = (uint)p >> 4 & m, f = (uint)q >> 4 & m, g = (uint)r >> 4 & m, h = (uint)s >> 4 & m;
        uint low = IntrinsicMath.Dot4U8Packed(x.A, a, 0u); low = IntrinsicMath.Dot4U8Packed(x.B, b, low); low = IntrinsicMath.Dot4U8Packed(x.C, c, low); low = IntrinsicMath.Dot4U8Packed(x.D, d, low);
        low = IntrinsicMath.Dot4U8Packed(x.E, e, low); low = IntrinsicMath.Dot4U8Packed(x.F, f, low); low = IntrinsicMath.Dot4U8Packed(x.G, g, low); low = IntrinsicMath.Dot4U8Packed(x.H, h, low);
        int high = IntrinsicMath.Dot4I8Packed(x.I, a, 0); high = IntrinsicMath.Dot4I8Packed(x.J, b, high); high = IntrinsicMath.Dot4I8Packed(x.K, c, high); high = IntrinsicMath.Dot4I8Packed(x.L, d, high);
        high = IntrinsicMath.Dot4I8Packed(x.M, e, high); high = IntrinsicMath.Dot4I8Packed(x.N, f, high); high = IntrinsicMath.Dot4I8Packed(x.O, g, high); high = IntrinsicMath.Dot4I8Packed(x.P, h, high);
        return high * 256 + (int)low;
    }

    // the unit's nine words: d of the first block in the low half of the first, its quants half a word off, d of the second block in the high half of the fifth, its quants in the last four. A weight is d * (half byte - 8)
    private static float UnitQ40(ArrayView<int> w, int at, Bytes16 l, Bytes16 h)
    {
        int a = w[at], b = w[at + 1], c = w[at + 2], d = w[at + 3], e = w[at + 4];
        int s0 = SumBlock((int)((uint)a >> 16 | (uint)b << 16), (int)((uint)b >> 16 | (uint)c << 16), (int)((uint)c >> 16 | (uint)d << 16), (int)((uint)d >> 16 | (uint)e << 16), l), s1 = SumBlock(w[at + 5], w[at + 6], w[at + 7], w[at + 8], h);
        return HalfBits(a & 0xFFFF) * (l.Step * s0 - 8f * l.Sum) + HalfBits((e >> 16) & 0xFFFF) * (h.Step * s1 - 8f * h.Sum);
    }

    private static void PackedQ40Impl(ArrayView<W16> x16, ArrayView<int> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int sets)
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * EvenOutputs, n = first + set * EvenOutputs;
        var cells = SharedMemory.Allocate<F4>(EvenCells); F4 low = default, high = default;
        if (n < N)
        {
            int next = units * 9, so = (n * units + unit) * 9; var l = Ready32(x16, unit * 10); var h = Ready32(x16, unit * 10 + 5);
            low.A = UnitQ40(w, so, l, h); if (n + 1 < N) low.B = UnitQ40(w, so + next, l, h); if (n + 2 < N) low.C = UnitQ40(w, so + 2 * next, l, h); if (n + 3 < N) low.D = UnitQ40(w, so + 3 * next, l, h);
            if (n + 4 < N) high.A = UnitQ40(w, so + 4 * next, l, h); if (n + 5 < N) high.B = UnitQ40(w, so + 5 * next, l, h); if (n + 6 < N) high.C = UnitQ40(w, so + 6 * next, l, h); if (n + 7 < N) high.D = UnitQ40(w, so + 7 * next, l, h);
        }
        cells[2 * set * units + unit] = low; cells[(2 * set + 1) * units + unit] = high;
        Group.Barrier();
        EvenStore(cells, output, tid, units, 2 * sets, first, N);
    }
}
