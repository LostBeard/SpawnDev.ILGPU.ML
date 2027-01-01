using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Fused dequantizing axis-0 Gather — embedding lookup directly from a GGUF-quantized
/// table that stays COMPRESSED in GPU memory. Each output element decodes exactly one
/// weight element from its quantization block in-register; the table is never expanded
/// to F32 (a 262k×3840 Q6_K gemma table is ~770MB compressed vs ~4GB as F32, and the
/// alternative CPU dequant pass is unacceptable in interpreted Blazor WASM).
///
/// Table layout: raw GGUF storage = [rows][rowLength contiguous] (row = vocab entry,
/// rowLength = n_embd), the same orientation contract as <see cref="FusedDequantMatMul"/> -
/// for tied embeddings ONE compressed buffer serves both this Gather and the LM-head
/// fused MatMul. Indices arrive as a float GPU tensor (token IDs), cast in-kernel,
/// mirroring GatherKernel.GatherAxis0Float.
///
/// Block layouts are the same verified ggml ports as FusedDequantMatMul; the per-element
/// random-access decode here must agree with the sequential decode there (asserted by the
/// unit tests via the shared CPU oracle). Decode helpers are SHARED (FusedDequantMatMul
/// internals) - one copy of every layout rule.
/// </summary>
public class FusedDequantGather : IDisposable
{
    private readonly Accelerator _accelerator;

    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>>? _kernelQ4_0, _kernelQ8_0, _kernelQ4_K, _kernelQ6_K, _kernelMXFP4, _kernelQ5_0, _kernelQ4_1, _kernelF32, _kernelF16, _kernelBF16, _kernelIQ4NL, _kernelQ5_K;

    // Per-shape params cache: one for each length of prompt; freed by ReleaseScratch only.
    private readonly Dictionary<(int numIdx, int rowLength, int rows), MemoryBuffer1D<int, Stride1D.Dense>> _paramsBufs = new();

    public FusedDequantGather(Accelerator accelerator) => _accelerator = accelerator;
    private InterleavedRows? _interleaved;      // the processor's layout

    /// <summary>Same fused-supported set as <see cref="FusedDequantMatMul.Supports"/>.</summary>
    public static bool Supports(GGMLType type) => FusedDequantMatMul.Supports(type);

    /// <summary>
    /// Every table type <see cref="GatherAxis0"/> reads: <see cref="Supports"/>'s block types plus F32 rows (a table nothing else reads, e.g. the positions of a vision tower) and F16 / BF16 raw rows (an F16 / BF16 embedding table,
    /// e.g. smollm2's, stays two bytes a value on the device and doubles as the tied LM head through <see cref="FusedDequantMatMul.Accepts"/>; until
    /// 2026-11-29 it was widened to a host float[] and uploaded as f32).
    /// </summary>
    public static bool Accepts(GGMLType type) => Supports(type) || type is GGMLType.F32 or GGMLType.F16 or GGMLType.BF16;

    private static int BlockOf(GGMLType type) => type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K ? 256 : FusedDequantMatMul.IsIQ(type) ? IQBlocks.BlockWeights(type) : type is GGMLType.F32 or GGMLType.F16 or GGMLType.BF16 ? 1 : 32;

    /// <summary>Whether <see cref="GatherAxis0"/> reads rows of this type and length.</summary>
    internal static bool Reads(GGMLType type, int rowLength) => Accepts(type) && InterleavedRows.InFile(type) == null && rowLength % BlockOf(type) == 0;

    /// <summary>
    /// output[i, :] = dequantize(table[indices[i], :]) for i in 0..numIdx-1.
    /// table = raw GGUF quantized bytes, [rows][rowLength]; indices = float GPU tensor
    /// (values cast to int in-kernel); rowLength must be a multiple of the block size.
    /// </summary>
    public void GatherAxis0(
        ArrayView1D<byte, Stride1D.Dense> tableQuant,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        int numIdx, int rowLength, int rows, GGMLType type)
    {
        if (InterleavedRows.InFile(type) is { } inFile) { (_interleaved ??= new InterleavedRows(_accelerator)).Gather(tableQuant, indices, output, numIdx, rowLength, rows, inFile); return; }
        if (!Accepts(type))
            throw new NotSupportedException(
                $"FusedDequantGather does not support GGML type {type}.");
        int blockElems = BlockOf(type);
        if (rowLength % blockElems != 0)
            throw new ArgumentException(
                $"rowLength={rowLength} is not a multiple of the {type} block size {blockElems}.");

        if (!_paramsBufs.TryGetValue((numIdx, rowLength, rows), out var paramsBuf))
        {
            paramsBuf = _accelerator.Allocate1D(new[] { numIdx, rowLength, rows });
            _paramsBufs[(numIdx, rowLength, rows)] = paramsBuf;
        }

        var intView = tableQuant.Cast<byte, int>();
        int total = numIdx * rowLength;

        switch (type)
        {
            case GGMLType.Q4_0:
                _kernelQ4_0 ??= Load(GatherQ4_0Impl);
                _kernelQ4_0(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.Q4_1:
                _kernelQ4_1 ??= Load(GatherQ4_1Impl);
                _kernelQ4_1(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.Q5_0:
                _kernelQ5_0 ??= Load(GatherQ5_0Impl);
                _kernelQ5_0(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.Q8_0:
                _kernelQ8_0 ??= Load(GatherQ8_0Impl);
                _kernelQ8_0(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.Q4_K:
                _kernelQ4_K ??= Load(GatherQ4_KImpl);
                _kernelQ4_K(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.Q5_K:
                _kernelQ5_K ??= Load(GatherQ5_KImpl);
                _kernelQ5_K(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.Q6_K:
                _kernelQ6_K ??= Load(GatherQ6_KImpl);
                _kernelQ6_K(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.MXFP4:
                _kernelMXFP4 ??= Load(GatherMXFP4Impl);
                _kernelMXFP4(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.IQ4_NL:
                _kernelIQ4NL ??= Load(GatherIQ4NLImpl);
                _kernelIQ4NL(total, intView, indices, output, paramsBuf.View);
                break;
            case var _ when FusedDequantMatMul.IsIQ(type):
                _iqTable ??= _accelerator.Allocate1D(IQTables.Words());
                if (!_kernelsIQ.TryGetValue(type, out var kernel)) _kernelsIQ[type] = kernel = _accelerator.LoadAutoGroupedStreamKernel(FusedDequantMatMul.GatherOf(type));
                var (start, count) = IQTables.Of(type);
                kernel(total, intView, _iqTable.View.SubView(start, count), indices, output, numIdx, rowLength, rows);
                break;
            case GGMLType.F32:
                _kernelF32 ??= Load(GatherF32Impl);
                _kernelF32(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.F16:
                _kernelF16 ??= Load(GatherF16Impl);
                _kernelF16(total, intView, indices, output, paramsBuf.View);
                break;
            case GGMLType.BF16:
                _kernelBF16 ??= Load(GatherBF16Impl);
                _kernelBF16(total, intView, indices, output, paramsBuf.View);
                break;
            default:
                // Supports() admitted this type but no kernel case handles it - fail loud rather than leave
                // output unwritten (silent garbage). Any type added to Supports MUST get a case above.
                throw new NotSupportedException(
                    $"FusedDequantGather.Supports admits {type} but no gather kernel handles it - add the case.");
        }
    }

    /// <summary>
    /// output[i, :] = row ids[i] of a table of a type that has no decoder for one value (<see cref="FusedDequantMatMul.IsIQ"/>), for callers whose ids are whole numbers and rows of the table: the batch decoder,
    /// which looks the other types up through <see cref="FusedDequantMatMul.DecodeOf"/>.
    /// </summary>
    internal void IQRows(ArrayView1D<byte, Stride1D.Dense> table, ArrayView1D<int, Stride1D.Dense> ids, ArrayView1D<float, Stride1D.Dense> output, int count, int rowLength, GGMLType type)
    {
        _iqTable ??= _accelerator.Allocate1D(IQTables.Words()); var (start, entries) = IQTables.Of(type);
        if (!_rowsIQ.TryGetValue(type, out var kernel)) _rowsIQ[type] = kernel = _accelerator.LoadAutoGroupedStreamKernel(FusedDequantMatMul.TableRowsOf(type));
        kernel(count * rowLength, ids, table.Cast<byte, int>(), _iqTable.View.SubView(start, entries), output, rowLength);
    }

    private readonly Dictionary<GGMLType, Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>> _rowsIQ = new();

    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<int, Stride1D.Dense>> Load(
        Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>> impl) =>
        _accelerator.LoadAutoGroupedStreamKernel(impl);

    // Thread layout for all kernels: idx = gatherIdx * rowLength + col.
    // row = (int)indices[gatherIdx] (clamped); decode element col of table row.

    private static void GatherQ4_0Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 32 * 18;
        int bOff = row * bytesPerRow + (col / 32) * 18;
        int i = col % 32;
        float d = FusedDequantMatMul.HalfToFloat(
            FusedDequantMatMul.ReadByte(w, bOff) | (FusedDequantMatMul.ReadByte(w, bOff + 1) << 8));
        // ggml split order: element i<16 = low nibble of byte i; i>=16 = high nibble of byte i-16.
        int packed = FusedDequantMatMul.ReadByte(w, bOff + 2 + (i < 16 ? i : i - 16));
        int nibble = i < 16 ? (packed & 0xF) : (packed >> 4);
        output[idx] = (nibble - 8) * d;
    }

    // Q4_1 (20 B/block: [d:fp16][m:fp16][16 nibble bytes]). Same ggml split order as Q4_0; value = nibble * d + m.
    private static void GatherQ4_1Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 32 * 20;
        int bOff = row * bytesPerRow + (col / 32) * 20;
        int i = col % 32;
        float d = FusedDequantMatMul.HalfToFloat(
            FusedDequantMatMul.ReadByte(w, bOff) | (FusedDequantMatMul.ReadByte(w, bOff + 1) << 8));
        float m = FusedDequantMatMul.HalfToFloat(
            FusedDequantMatMul.ReadByte(w, bOff + 2) | (FusedDequantMatMul.ReadByte(w, bOff + 3) << 8));
        int packed = FusedDequantMatMul.ReadByte(w, bOff + 4 + (i < 16 ? i : i - 16));
        int nibble = i < 16 ? (packed & 0xF) : (packed >> 4);
        output[idx] = nibble * d + m;
    }

    // Q5_0 (22 B/block: [d:fp16][qh:u32 LE][16 nibble bytes]). Same ggml split order as Q4_0, plus a 5th
    // (high) bit per element from the qh bitmask (bit `i` of qh, placed at bit 4); value = ((nibble|xh)-16)·d.
    private static void GatherQ5_0Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 32 * 22;
        int bOff = row * bytesPerRow + (col / 32) * 22;
        int i = col % 32;
        float d = FusedDequantMatMul.HalfToFloat(
            FusedDequantMatMul.ReadByte(w, bOff) | (FusedDequantMatMul.ReadByte(w, bOff + 1) << 8));
        int qh = FusedDequantMatMul.ReadByte(w, bOff + 2) | (FusedDequantMatMul.ReadByte(w, bOff + 3) << 8)
               | (FusedDequantMatMul.ReadByte(w, bOff + 4) << 16) | (FusedDequantMatMul.ReadByte(w, bOff + 5) << 24);
        int packed = FusedDequantMatMul.ReadByte(w, bOff + 6 + (i < 16 ? i : i - 16));
        int nibble = i < 16 ? (packed & 0xF) : (packed >> 4);
        int xh = ((qh >> i) & 1) << 4;
        output[idx] = ((nibble | xh) - 16) * d;
    }

    // MXFP4 (17 B/block: [e:E8M0][16 nibble bytes]). Same ggml split order as Q4_0 (element i<16 = low nibble
    // of byte i, i>=16 = high nibble of byte i-16); value = E2M1[nibble] * 2^(e-127). Mirrors
    // FusedDequantMatMul's MXFP4 decode (Float8E8M0Extensions.RawBitsToFloat scale × Float4E2M1Extensions.RawBitsToFloat element).
    private static void GatherMXFP4Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 32 * 17;
        int bOff = row * bytesPerRow + (col / 32) * 17;
        int i = col % 32;
        float d = Float8E8M0Extensions.RawBitsToFloat(FusedDequantMatMul.ReadByte(w, bOff));
        int packed = FusedDequantMatMul.ReadByte(w, bOff + 1 + (i < 16 ? i : i - 16));
        int nibble = i < 16 ? (packed & 0xF) : (packed >> 4);
        output[idx] = Float4E2M1Extensions.RawBitsToFloat(nibble) * d;
    }

    // IQ4_NL (18 B/block: [d:fp16][16 nibble bytes], Q4_0's layout; value = d * the ggml level table). Long row offsets: Qwen4's per-layer n-gram table
    // runs past 2^31 bytes in its file; a device table that size is out of reach anyway, so the int offset matches the other gathers.
    private static void GatherIQ4NLImpl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }
        output[idx] = FusedDequantMatMul.DecodeIQ4NLElement(w, row * (rowLength / 32 * 18), col);
    }

    // the types of FusedDequantMatMul.IQ.cs and .Formats.cs: the value's quad, then one of its four
    private readonly Dictionary<GGMLType, Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>> _kernelsIQ = new();
    private MemoryBuffer1D<int, Stride1D.Dense>? _iqTable;
    internal static void GatherIQImpl<T>(Index1D idx, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<int, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> output,
        int numIdx, int rowLength, int rows) where T : struct, FusedDequantMatMul.IIQ
    {
        int at = idx / rowLength, col = idx % rowLength;
        if (at >= numIdx) return;
        int row = (int)indices[at];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }
        var v = T.Quad(w, table, row * T.RowBytes(rowLength), col >> 2); int i = col & 3;
        output[idx] = i == 0 ? v.A : i == 1 ? v.B : i == 2 ? v.C : v.D;
    }

    internal static void IQRowsImpl<T>(Index1D idx, ArrayView1D<int, Stride1D.Dense> ids, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<int, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> output, int rowLength)
        where T : struct, FusedDequantMatMul.IIQ
    {
        int at = idx / rowLength, col = idx % rowLength;
        var v = T.Quad(w, table, ids[at] * T.RowBytes(rowLength), col >> 2); int i = col & 3;
        output[idx] = i == 0 ? v.A : i == 1 ? v.B : i == 2 ? v.C : v.D;
    }

    // F16 / BF16 raw rows (2 B a value, [rows][rowLength]): element col of row is the 16-bit half of word (row * rowLength + col) / 2
    // (low half for an even element: GGUF is little-endian). Widening is exact, so the gathered rows equal the old f32 table's.
    private static int Raw16(ArrayView1D<int, Stride1D.Dense> w, int e)
    {
        int word = w[e >> 1];
        return (e & 1) == 0 ? word & 0xFFFF : (word >> 16) & 0xFFFF;
    }

    private static void GatherF32Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int rowLength = p[1], rows = p[2], row = (int)indices[idx / rowLength];
        if (row < 0) row += rows;
        output[idx] = row < 0 || row >= rows ? 0f : Interop.IntAsFloat((uint)w[row * rowLength + idx % rowLength]);
    }

    private static void GatherF16Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }
        output[idx] = FusedDequantMatMul.HalfToFloat(Raw16(w, row * rowLength + col));
    }

    private static void GatherBF16Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }
        output[idx] = Interop.IntAsFloat((uint)Raw16(w, row * rowLength + col) << 16);
    }

    private static void GatherQ8_0Impl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 32 * 34;
        int bOff = row * bytesPerRow + (col / 32) * 34;
        int i = col % 32;
        float d = FusedDequantMatMul.HalfToFloat(
            FusedDequantMatMul.ReadByte(w, bOff) | (FusedDequantMatMul.ReadByte(w, bOff + 1) << 8));
        int q = FusedDequantMatMul.SignExtend8(FusedDequantMatMul.ReadByte(w, bOff + 2 + i));
        output[idx] = q * d;
    }

    private static void GatherQ4_KImpl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 256 * 144;
        output[idx] = FusedDequantMatMul.DecodeQ4KElement(w, row * bytesPerRow, col);
    }

    private static void GatherQ5_KImpl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 256 * 176;
        output[idx] = FusedDequantMatMul.DecodeQ5KElement(w, row * bytesPerRow, col);
    }

    private static void GatherQ6_KImpl(Index1D idx,
        ArrayView1D<int, Stride1D.Dense> w,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int numIdx = p[0], rowLength = p[1], rows = p[2];
        int gatherIdx = idx / rowLength;
        int col = idx % rowLength;
        if (gatherIdx >= numIdx) return;
        int row = (int)indices[gatherIdx];
        if (row < 0) row += rows;
        if (row < 0 || row >= rows) { output[idx] = 0f; return; }

        int bytesPerRow = rowLength / 256 * 210;
        int sbOff = row * bytesPerRow + (col / 256) * 210;
        int r = col % 256;
        // Inverse of the sequential Q6_K walk: half = r/128; within-half wPos = r%128;
        // quarter q = wPos/32; lane l = wPos%32. ql byte = 64*half + (q%2)*32 + l, low
        // nibble for q<2 else high; qh byte = 32*half + l, bits 2q..2q+1; scale index =
        // 8*half + l/16 + 2q (signed int8).
        int half = r / 128;
        int wPos = r % 128;
        int quarter = wPos / 32;
        int l = wPos % 32;

        float d = FusedDequantMatMul.HalfToFloat(
            FusedDequantMatMul.ReadByte(w, sbOff + 208) | (FusedDequantMatMul.ReadByte(w, sbOff + 209) << 8));
        int qlByte = FusedDequantMatMul.ReadByte(w, sbOff + 64 * half + (quarter % 2) * 32 + l);
        int lo4 = quarter < 2 ? (qlByte & 0xF) : (qlByte >> 4);
        int hb = FusedDequantMatMul.ReadByte(w, sbOff + 128 + 32 * half + l);
        int hi2 = (hb >> (2 * quarter)) & 3;
        int q = (lo4 | (hi2 << 4)) - 32;
        int sc = FusedDequantMatMul.SignExtend8(
            FusedDequantMatMul.ReadByte(w, sbOff + 192 + 8 * half + l / 16 + 2 * quarter));
        output[idx] = d * sc * q;
    }

    public void Dispose() { ReleaseScratch(); _interleaved?.Dispose(); _interleaved = null; }

    /// <summary>Frees the parameter buffers and the code book; a gather that needs them makes them again. Only when every launch issued so far has finished. Returns the bytes freed.</summary>
    internal long ReleaseScratch()
    {
        long freed = _iqTable?.LengthInBytes ?? 0;
        foreach (var buf in _paramsBufs.Values) { freed += buf.LengthInBytes; buf.Dispose(); }
        _paramsBufs.Clear();
        _iqTable?.Dispose(); _iqTable = null;
        return freed;
    }
}
