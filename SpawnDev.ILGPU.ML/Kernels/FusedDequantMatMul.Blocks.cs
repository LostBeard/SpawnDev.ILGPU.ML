using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The product with weights of 2, 4 or 8 bits as ONNX Runtime's MatMulNBits stores them: the codes, a scale a block and, if the model has them, a zero point a block, each a table of its own. The three lie
/// one behind the other in one buffer, byte for byte as in the file: value = (code - zero point) * scale, decoded where it is multiplied.
/// </summary>
public partial class FusedDequantMatMul
{
    /// <summary>Where the parts of such a table are. Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct BlockLayout
    {
        /// <summary>Bits of a code, the mask for one, log2 of the values in a block, the words of a row's codes, the blocks of a row.</summary>
        public int Bits, Mask, Shift, RowWords, Count;
        /// <summary>Flips the sign bit of a signed code (<see cref="Middle"/> is then half the range), else 0.</summary>
        public int Flip;
        /// <summary>The word where the scales begin; 1: they are fp16, two a word.</summary>
        public int ScaleAt, HalfScales;
        /// <summary>The zero points: 0: <see cref="Middle"/> for all, 1: packed like the codes, 2: a float a block, 3: an fp16 a block. The word where they begin; the bytes of a row of packed ones.</summary>
        public int Zeros, ZeroAt, ZeroStride, Middle;
    }

    /// <summary>A table of such weights on the device.</summary>
    public sealed class BlockTable
    {
        /// <summary>The bytes of the codes, the scales and the zero points.</summary>
        public ArrayView1D<byte, Stride1D.Dense> Bytes { get; init; }
        /// <summary>Where they are.</summary>
        public BlockLayout Layout { get; init; }
        /// <summary>Rows, and the values of one.</summary>
        public int Rows { get; init; }
        /// <inheritdoc cref="Rows"/>
        public int Wide { get; init; }
    }

    private const int BlockCode = 12;       // its number among the Wasm kernel's row decoders
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int, int>? _blockRows, _blockTiled;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int>? _blockElement, _blockGather;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int, int>? _blockPartial;

    /// <summary>input [M, Wide] x table [Rows, Wide] -> output [M, Rows].</summary>
    public void Forward(ArrayView1D<float, Stride1D.Dense> input, BlockTable table, ArrayView1D<float, Stride1D.Dense> output, int M)
    {
        int K = table.Wide, N = table.Rows; var s = table.Layout; var w = table.Bytes.Cast<byte, int>(); bool webGL = _accelerator.AcceleratorType == AcceleratorType.WebGL;
        if (webGL && K > WebGLSerialKMax)
        {
            _blockPartial ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int, int>(BlockPartialImpl);
            ChunkedWebGL(output, M, K, N, (threads, partials, first) => _blockPartial(threads, input, w, partials, s, first, K, N));
        }
        else if (!webGL && TryWasm(input, w, output, M, K, N, BlockCode, s)) { }
        else if (!webGL && M <= RowsMax && K % 8 == 0)
        {
            (_blockRows ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int, int>(BlockRowsImpl))
                (new KernelConfig(N, GemvGroupSize), input, w, output, s, M, K, N);
            LastRowsKernel = "blocks";
        }
        else if (!webGL && _accelerator.MaxGroupSize.X >= TgThreads && K % TgK == 0)
        {
            (_blockTiled ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int, int>(BlockTiledImpl))
                (TileGroups(M, N), input, w, output, s, M, K, N);
            LastGemmKernel = "blocks-tiled";
        }
        else
        {
            (_blockElement ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int>(BlockElementImpl))
                (checked(M * N), input, w, output, s, K, N);
            LastGemmKernel = "blocks-element";
        }
    }

    /// <summary>output [count, Wide]: the rows of the table that <paramref name="choice"/> names, from the end if negative, zeros for one that is not there.</summary>
    public void Rows(ArrayView1D<float, Stride1D.Dense> choice, BlockTable table, ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        if (count > 0) (_blockGather ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, BlockLayout, int, int>(BlockGatherImpl))
            (checked(count * table.Wide), choice, table.Bytes.Cast<byte, int>(), output, table.Layout, table.Rows, table.Wide);
    }

    /// <summary>The scale of block <paramref name="index"/>, counted over the whole table.</summary>
    private static float BlockScale(ArrayView1D<int, Stride1D.Dense> w, int index, BlockLayout s)
        => s.HalfScales == 0 ? Interop.IntAsFloat((uint)w[s.ScaleAt + index]) : HalfBits((w[s.ScaleAt + (index >> 1)] >> ((index & 1) << 4)) & 0xFFFF);

    /// <summary>The code that stands for 0 in block <paramref name="block"/> of row <paramref name="row"/>.</summary>
    private static float BlockZero(ArrayView1D<int, Stride1D.Dense> w, int row, int block, BlockLayout s)
    {
        float zero = s.Middle;
        if (s.Zeros == 1)
        {
            int bit = block * s.Bits, at = row * s.ZeroStride + (bit >> 3);
            zero = ((w[s.ZeroAt + (at >> 2)] >> (((at & 3) << 3) + (bit & 7))) & s.Mask) ^ s.Flip;
        }
        else if (s.Zeros == 2) zero = Interop.IntAsFloat((uint)w[s.ZeroAt + row * s.Count + block]);
        else if (s.Zeros == 3) { int index = row * s.Count + block; zero = HalfBits((w[s.ZeroAt + (index >> 1)] >> ((index & 1) << 4)) & 0xFFFF); }
        return zero;
    }

    /// <summary>One value.</summary>
    private static float DecodeBlock(ArrayView1D<int, Stride1D.Dense> w, int row, int k, BlockLayout s)
    {
        int bit = k * s.Bits, code = ((w[row * s.RowWords + (bit >> 5)] >> (bit & 31)) & s.Mask) ^ s.Flip, block = k >> s.Shift;
        return (code - BlockZero(w, row, block, s)) * BlockScale(w, row * s.Count + block, s);
    }

    // One to eight rows of input: a group an output column, a thread for 8 neighbouring weights, which share a scale and a zero point (a block has 16 values at least). Neighbouring threads read
    // neighbouring words. The sums of the group are added in shared memory (ReduceRows).
    private static void BlockRowsImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, BlockLayout s, int M, int K, int N)
    {
        int n = Grid.IdxX, tid = Group.IdxX; float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, a4 = 0f, a5 = 0f, a6 = 0f, a7 = 0f;
        if (n < N)
        {
            int codes = n * s.RowWords, scales = n * s.Count, bits = s.Bits;
            for (int k = 8 * tid; k < K; k += 8 * GemvGroupSize)
            {
                int bit = k * bits, at = codes + (bit >> 5), low = w[at] >> (bit & 31), high = low >> ((4 * bits) & 31), block = k >> s.Shift;
                if (bits == 8) high = w[at + 1];
                float scale = BlockScale(w, scales + block, s), zero = BlockZero(w, n, block, s);
                float l0 = scale * (((low & s.Mask) ^ s.Flip) - zero), l1 = scale * ((((low >> bits) & s.Mask) ^ s.Flip) - zero);
                float l2 = scale * ((((low >> (2 * bits)) & s.Mask) ^ s.Flip) - zero), l3 = scale * ((((low >> (3 * bits)) & s.Mask) ^ s.Flip) - zero);
                float h0 = scale * (((high & s.Mask) ^ s.Flip) - zero), h1 = scale * ((((high >> bits) & s.Mask) ^ s.Flip) - zero);
                float h2 = scale * ((((high >> (2 * bits)) & s.Mask) ^ s.Flip) - zero), h3 = scale * ((((high >> (3 * bits)) & s.Mask) ^ s.Flip) - zero);
                a0 += Dot4(input, k, l0, l1, l2, l3) + Dot4(input, k + 4, h0, h1, h2, h3);
                if (M > 1) a1 += Dot4(input, K + k, l0, l1, l2, l3) + Dot4(input, K + k + 4, h0, h1, h2, h3);
                if (M > 2) a2 += Dot4(input, 2 * K + k, l0, l1, l2, l3) + Dot4(input, 2 * K + k + 4, h0, h1, h2, h3);
                if (M > 3) a3 += Dot4(input, 3 * K + k, l0, l1, l2, l3) + Dot4(input, 3 * K + k + 4, h0, h1, h2, h3);
                if (M > 4) a4 += Dot4(input, 4 * K + k, l0, l1, l2, l3) + Dot4(input, 4 * K + k + 4, h0, h1, h2, h3);
                if (M > 5) a5 += Dot4(input, 5 * K + k, l0, l1, l2, l3) + Dot4(input, 5 * K + k + 4, h0, h1, h2, h3);
                if (M > 6) a6 += Dot4(input, 6 * K + k, l0, l1, l2, l3) + Dot4(input, 6 * K + k + 4, h0, h1, h2, h3);
                if (M > 7) a7 += Dot4(input, 7 * K + k, l0, l1, l2, l3) + Dot4(input, 7 * K + k + 4, h0, h1, h2, h3);
            }
        }
        ReduceRows(output, M, N, n, tid, a0, a1, a2, a3, a4, a5, a6, a7);
    }

    // More rows: TiledGemmImpl with these weights: 64 rows x 64 outputs a group (32 x 128 for up to 32 rows), both tiles once into shared memory, 16 values of K a step.
    private static void BlockTiledImpl(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, BlockLayout s, int M, int K, int N)
    {
        int rows = TileRows(M), columns = TileOutputs / rows, across = columns / 4;
        int g = Grid.IdxX, t = Group.IdxX, tilesN = (N + columns - 1) / columns, m0 = g / tilesN * rows, n0 = g % tilesN * columns, tm = t / across * 4, tn = t % across * 4;
        var inputs = SharedMemory.Allocate<float>(TgK * TgM); var weights = SharedMemory.Allocate<float>(TgK * TgN * 2);     // [k][m], [k][n]
        float c00 = 0f, c01 = 0f, c02 = 0f, c03 = 0f, c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f, c20 = 0f, c21 = 0f, c22 = 0f, c23 = 0f, c30 = 0f, c31 = 0f, c32 = 0f, c33 = 0f;
        for (int k0 = 0; k0 < K; k0 += TgK)
        {
            for (int e = t; e < rows * TgK; e += TgThreads)
            {
                int r = e / TgK, kk = e % TgK, m = m0 + r;
                inputs[kk * rows + r] = m < M ? input[(long)m * K + k0 + kk] : 0f;
            }
            for (int e = t; e < columns * TgK; e += TgThreads)
            {
                int c = e / TgK, kk = e % TgK, n = n0 + c;
                weights[kk * columns + c] = n < N ? DecodeBlock(w, n, k0 + kk, s) : 0f;
            }
            Group.Barrier();
            for (int kk = 0; kk < TgK; kk++)
            {
                int a = kk * rows + tm, b = kk * columns + tn;
                float a0 = inputs[a], a1 = inputs[a + 1], a2 = inputs[a + 2], a3 = inputs[a + 3];
                float b0 = weights[b], b1 = weights[b + 1], b2 = weights[b + 2], b3 = weights[b + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }
        StoreTile(output, M, N, m0 + tm, n0 + tn, c00, c01, c02, c03); StoreTile(output, M, N, m0 + tm + 1, n0 + tn, c10, c11, c12, c13);
        StoreTile(output, M, N, m0 + tm + 2, n0 + tn, c20, c21, c22, c23); StoreTile(output, M, N, m0 + tm + 3, n0 + tn, c30, c31, c32, c33);
    }

    // a thread an output: WebGL, which has no shared memory, and rows of odd lengths
    private static void BlockElementImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, BlockLayout s, int K, int N)
    {
        int row = i / N * K, n = i % N; float sum = 0f;
        for (int k = 0; k < K; k++) sum = float.MultiplyAddEstimate(input[row + k], DecodeBlock(w, n, k, s), sum);
        output[i] = sum;
    }

    private static void BlockPartialImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> partials, BlockLayout s, int first, int K, int N)
    {
        int parts = (K + WebGLKChunk - 1) / WebGLKChunk, o = first + i / parts, k0 = i % parts * WebGLKChunk, k1 = IntrinsicMath.Min(k0 + WebGLKChunk, K), row = o / N * K, n = o % N; float sum = 0f;
        for (int k = k0; k < k1; k++) sum = float.MultiplyAddEstimate(input[row + k], DecodeBlock(w, n, k, s), sum);
        partials[i] = sum;
    }

    private static void BlockGatherImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> choice, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, BlockLayout s, int rows, int wide)
    {
        int row = (int)choice[i / wide]; if (row < 0) row += rows;
        float value = 0f; if (row >= 0 && row < rows) value = DecodeBlock(w, row, i % wide, s);
        output[i] = value;
    }

    // Wasm: a whole row into a thread's own floats, its scale and zero point read once a block
    private static void WasmRowBlocks(ArrayView1D<int, Stride1D.Dense> w, int n, ArrayView1D<float, Stride1D.Dense> row, int at, int K, BlockLayout s)
    {
        int size = 1 << s.Shift, codes = n * s.RowWords;
        for (int block = 0; block < s.Count; block++)
        {
            float scale = BlockScale(w, n * s.Count + block, s), zero = BlockZero(w, n, block, s); int from = block * size, count = IntrinsicMath.Min(size, K - from);
            for (int l = 0; l < count; l++)
            {
                int bit = (from + l) * s.Bits;
                row[at + from + l] = ((((w[codes + (bit >> 5)] >> (bit & 31)) & s.Mask) ^ s.Flip) - zero) * scale;
            }
        }
    }
}
