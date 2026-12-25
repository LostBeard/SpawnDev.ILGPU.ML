using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Weights of 2, 4 or 8 bits in blocks with a scale each, as ONNX Runtime's MatMulNBits and GatherBlockQuantized have them, decoded to floats. A tensor of bytes holds one byte an element here.</summary>
public class BlockWeightKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Blocks>? _turned;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Blocks>? _rows;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>? _quick;

    /// <summary>A table of weights. Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct Blocks
    {
        /// <summary>Rows, values of a row, bits of a value, values of a block, blocks of a row.</summary>
        public int Rows, Wide, Bits, Block, Count;
        /// <summary>Elements from one row of the codes to the next, and from one row of the packed zero points to the next.</summary>
        public int RowStride, ZeroStride;
        /// <summary>What a code of 0 stands for: 0: <see cref="Middle"/>, the same for all; 1: zero points packed like the codes; 2: one zero point an element.</summary>
        public int Zeros, Middle;
        /// <summary>1: the codes are one an element, not packed; 1: they are signed.</summary>
        public int Loose, Signed;
    }

    /// <summary>output [wide, rows]: the matrix that a row of activations is multiplied with.</summary>
    internal void Turned(ArrayView1D<float, Stride1D.Dense> codes, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> zeros, ArrayView1D<float, Stride1D.Dense> output, Blocks s)
        => (_turned ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Blocks>(TurnedImpl))
            (checked(s.Rows * s.Wide), codes, scales, zeros, output, s);

    /// <summary>output [chosen, wide]: the rows that <paramref name="choice"/> names, from the end if negative, zeros for one that is not there.</summary>
    internal void Rows(ArrayView1D<float, Stride1D.Dense> codes, ArrayView1D<float, Stride1D.Dense> choice, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> zeros,
        ArrayView1D<float, Stride1D.Dense> output, int chosen, Blocks s)
    {
        if (chosen > 0) (_rows ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Blocks>(RowsImpl))
            (checked(chosen * s.Wide), codes, choice, scales, zeros, output, s);
    }

    /// <summary>x * sigmoid(alpha * x).</summary>
    internal void QuickGelu(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y, int count, float alpha)
        => (_quick ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(QuickImpl))(count, x, y, alpha);

    private static float Value(int row, int at, ArrayView1D<float, Stride1D.Dense> codes, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> zeros, Blocks s)
    {
        int block = at / s.Block, mask = (1 << s.Bits) - 1, code;
        if (s.Loose != 0) code = (int)codes[row * s.RowStride + at];
        else { int bit = at * s.Bits; code = ((int)codes[row * s.RowStride + bit / 8] >> (bit % 8)) & mask; }
        float zero = s.Middle;
        if (s.Zeros == 1) { int bit = block * s.Bits; zero = ((int)zeros[row * s.ZeroStride + bit / 8] >> (bit % 8)) & mask; }
        else if (s.Zeros == 2) zero = zeros[row * s.ZeroStride + block];
        return (code - zero) * scales[row * s.Count + block];
    }

    private static void TurnedImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> codes, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> zeros, ArrayView1D<float, Stride1D.Dense> output, Blocks s)
        => output[i] = Value(i % s.Rows, i / s.Rows, codes, scales, zeros, s);

    private static void RowsImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> codes, ArrayView1D<float, Stride1D.Dense> choice, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> zeros,
        ArrayView1D<float, Stride1D.Dense> output, Blocks s)
    {
        int row = (int)choice[i / s.Wide]; if (row < 0) row += s.Rows;
        float value = 0f;
        if (row >= 0 && row < s.Rows) value = Value(row, i % s.Wide, codes, scales, zeros, s);
        output[i] = value;
    }

    private static void QuickImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y, float alpha) => y[i] = x[i] / (1f + MathF.Exp(-alpha * x[i]));

    /// <summary>Nothing to free: the kernels belong to the accelerator.</summary>
    public void Dispose() { }
}
