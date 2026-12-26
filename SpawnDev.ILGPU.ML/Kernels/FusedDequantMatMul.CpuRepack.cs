using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Q4_0 repacked eight rows at a time for the CPU backends (2026-12-26, Joshua Bredwell + Kira Bredwell), llama.cpp's
/// "repack" idea in C#. The row-at-a-time kernel (DotQ4_0Row) spends ~27 instructions a block on one row, and on a small CPU
/// (4 cores) that, not RAM, is the limit: E2B decoded at 6.7 tok/s on 4 of Kamino's cores where llama.cpp did 15.
///
/// Layout, per group of 8 weight rows and per 32-weight block b (144 bytes, the same as 8 GGUF blocks, so the same bytes from RAM):
///   [ 8 × fp16 scale d (row 0..7) ][ row 0 qs (16 B) ][ row 1 qs ] ... [ row 7 qs ]
/// One 32-byte load then holds rows 2p and 2p+1, and one activation block feeds all 8 rows. The nibbles stay UNSIGNED (0..15):
/// vpmaddubsw takes them as its unsigned operand directly, and the "- 8" of Q4_0 becomes  dot(q, x) - 8·Σx  per block, with Σx
/// computed once when the activation row is quantized (so no vpabsb / vpsignb). The 8 rows' int32 lanes reduce with an hadd tree
/// into ONE vector (row r in lane r), the 8 fp16 scales convert in one vector, and one FMA a block accumulates all 8 rows.
///
/// The repack is a COPY, made on a weight's first use and tied to its MemoryBuffer (freed with it): the original stays as it was,
/// because a Q4_0 tensor can also be read elsewhere (a tied output head is also the embedding table Gather reads). It costs that
/// much RAM again. A tensor with an inf / NaN scale isn't repacked; it keeps the row path. GGUF_CPU_REPACK=0 / EnableCpuRepack = false turns it off.
/// </summary>
public partial class FusedDequantMatMul
{
    public static bool EnableCpuRepack = Environment.GetEnvironmentVariable("GGUF_CPU_REPACK") != "0";

    private const int RepackRows = 8, RepackBlockBytes = 16 + RepackRows * 16;   // 144

    /// <summary>A weight's repacked copy (null Data = can't be repacked, use the row path), pinned so pointers stay valid.</summary>
    private sealed class Q4x8(byte[]? data, int groups) { public readonly byte[]? Data = data; public readonly int Groups = groups; }

    private static readonly ConditionalWeakTable<MemoryBuffer, ConcurrentDictionary<(long Index, int N, int K, GGMLType Type), Q4x8>> RepackCache = new();

    /// <summary>Repacks made so far and their bytes (for benchmarks).</summary>
    public static long CpuRepacks, CpuRepackBytes;

    private int[] _cpuXs = Array.Empty<int>();

    private unsafe Q4x8 GetRepacked(ArrayView1D<byte, Stride1D.Dense> weight, byte* w, int N, int K, GGMLType type)
    {
        // the owning buffer + the byte offset of this view in it (GraphExecutor identifies views the same way)
        var buffer = ((IArrayView)weight).Buffer;
        long offset = ((IContiguousArrayView)weight.BaseView).IndexInBytes;
        var perBuffer = RepackCache.GetValue(buffer, _ => new());
        // return perBuffer.GetOrAdd((offset, N, K, type), _ => type switch
        return perBuffer.GetOrAdd((offset, N, K, type), _ =>
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            var made = type switch
            {
                GGMLType.Q6_K => RepackQ6_K(w, N, K),
                GGMLType.Q4_K => RepackKQuant(w, N, K, q5: false),
                GGMLType.Q5_K => RepackKQuant(w, N, K, q5: true),
                GGMLType.IQ4_XS => RepackIQ4_XS(w, N, K),
                _ => Repack(w, N, K),   // Q4_0, IQ4_NL: the same 18-byte blocks, the same 8-row layout
            };
            Interlocked.Add(ref CpuRepackTicks, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
            return made;
        });
    }

    /// <summary>Stopwatch ticks spent building repacked copies (for load-time benchmarks).</summary>
    public static long CpuRepackTicks;

    private static unsafe Q4x8 Repack(byte* w, int N, int K)
    {
        int nb = K / CpuBlock, groups = N / RepackRows;
        // every scale must be finite (see Fp16x8ToFloat)
        long blocks = (long)N * nb;
        for (long i = 0; i < blocks; i++)
        {
            ushort h = Unsafe.ReadUnaligned<ushort>(w + i * CpuQ4_0Bytes);
            int e = h & 0x7C00;
            if (e == 0x7C00) return new Q4x8(null, 0);   // inf / NaN
        }
        var data = GC.AllocateUninitializedArray<byte>(checked((int)((long)groups * nb * RepackBlockBytes)), pinned: true);
        fixed (byte* d0 = data)
        {
            nint D = (nint)d0, W = (nint)w;
            var pool = CpuPool.Value;
            int parts = Math.Max(1, Math.Min(groups, pool.Threads * 4)), chunk = (groups + parts - 1) / parts;
            pool.Run((groups + chunk - 1) / chunk, c =>
            {
                int g1 = Math.Min(groups, (c + 1) * chunk);
                for (int g = c * chunk; g < g1; g++)
                    for (int b = 0; b < nb; b++)
                    {
                        byte* dst = (byte*)D + ((long)g * nb + b) * RepackBlockBytes;
                        for (int r = 0; r < RepackRows; r++)
                        {
                            byte* src = (byte*)W + ((long)(g * RepackRows + r) * nb + b) * CpuQ4_0Bytes;
                            Unsafe.WriteUnaligned(dst + r * 2, Unsafe.ReadUnaligned<ushort>(src));                 // the scale
                            Unsafe.WriteUnaligned(dst + 16 + r * 16, Unsafe.ReadUnaligned<Vector128<byte>>(src + 2));  // 16 B of nibbles
                        }
                    }
            });
        }
        Interlocked.Increment(ref CpuRepacks);
        Interlocked.Add(ref CpuRepackBytes, data.LongLength);
        return new Q4x8(data, groups);
    }

    // ── Q6_K, eight rows ──
    // Per group of 8 rows and per 256-weight super-block:
    //   [ 8 × fp16 d ][ int8 scales TRANSPOSED: scale i of rows 0..7 at 8·i (128 B) ][ row 0: ql 128 B | qh 64 B ] ... [ row 7 ]
    // = 16 + 128 + 8 × 192 = 1680 bytes (8 GGUF blocks are 8 × 210, the same bytes). What the 8 rows share: the activation block,
    // its "- 32" correction, the scales (one 8-byte load gives scale i of all 8 rows), the reduce and the FMA.
    private const int Q6Row = 192, Q6Group = 16 + 128 + RepackRows * Q6Row;   // 1680

    private static unsafe Q4x8 RepackQ6_K(byte* w, int N, int K)
    {
        int nsb = K / 256, groups = N / RepackRows;
        long blocks = (long)N * nsb;
        for (long i = 0; i < blocks; i++)
        {
            ushort h = Unsafe.ReadUnaligned<ushort>(w + i * CpuQ6_KBytes + 208);
            int e = h & 0x7C00;
            if (e == 0x7C00) return new Q4x8(null, 0);   // inf / NaN
        }
        var data = GC.AllocateUninitializedArray<byte>(checked((int)((long)groups * nsb * Q6Group)), pinned: true);
        fixed (byte* d0 = data)
        {
            nint D = (nint)d0, W = (nint)w;
            var pool = CpuPool.Value;
            int parts = Math.Max(1, Math.Min(groups, pool.Threads * 4)), chunk = (groups + parts - 1) / parts;
            pool.Run((groups + chunk - 1) / chunk, c =>
            {
                int g1 = Math.Min(groups, (c + 1) * chunk);
                for (int g = c * chunk; g < g1; g++)
                    for (int sb = 0; sb < nsb; sb++)
                    {
                        byte* dst = (byte*)D + ((long)g * nsb + sb) * Q6Group;
                        for (int r = 0; r < RepackRows; r++)
                        {
                            byte* src = (byte*)W + ((long)(g * RepackRows + r) * nsb + sb) * CpuQ6_KBytes;
                            Unsafe.WriteUnaligned(dst + r * 2, Unsafe.ReadUnaligned<ushort>(src + 208));   // d
                            for (int i = 0; i < 16; i++) dst[16 + i * RepackRows + r] = src[192 + i];      // scale i of row r
                            Buffer.MemoryCopy(src, dst + 144 + r * Q6Row, Q6Row, Q6Row);                   // ql, qh
                        }
                    }
            });
        }
        Interlocked.Increment(ref CpuRepacks);
        Interlocked.Add(ref CpuRepackBytes, data.LongLength);
        return new Q4x8(data, groups);
    }

    // One row's part j (0..3) of a 128-weight half: 32 weights q = 4 low bits from ql | 2 high bits from qh (DotQ6_KRow's q1..q4),
    // dotted with x as unsigned 0..63 minus the shared 32·x correction. 8 int32 lanes: 0-3 = weights 0-15, 4-7 = weights 16-31
    // (the two 16-weight groups, scaled after the reduce).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<int> Q6Part8(byte* row, int half, int j, Vector256<sbyte> x, Vector256<short> corr, Vector256<short> ones)
    {
        var m4 = Vector256.Create((byte)0x0F);
        var m3 = Vector256.Create((byte)0x03);
        var ql = Avx.LoadVector256(row + half * 64 + (j & 1) * 32);                  // j 0, 2: ql[l]; j 1, 3: ql[l + 32]
        var low = j < 2 ? Avx2.And(ql, m4) : Avx2.And(Avx2.ShiftRightLogical(ql.AsUInt16(), 4).AsByte(), m4);
        var qh = Avx.LoadVector256(row + 128 + half * 32);
        var hb = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qh.AsUInt16(), Vector128.CreateScalar((ushort)(2 * j))).AsByte(), m3).AsUInt16(), 4).AsByte();
        var p = Avx2.Subtract(Avx2.MultiplyAddAdjacent(Avx2.Or(low, hb), x), corr);   // Σ pairs (q - 32)·x, as int16
        return Avx2.MultiplyAddAdjacent(p, ones);
    }

    // Reduce8 stopped one step early: the 8 rows' sums of lanes 0-3 (lo) and of lanes 4-7 (hi), row r in lane r of each.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (Vector256<int> Lo, Vector256<int> Hi) Reduce8Halves(Vector256<int> r0, Vector256<int> r1, Vector256<int> r2, Vector256<int> r3,
        Vector256<int> r4, Vector256<int> r5, Vector256<int> r6, Vector256<int> r7)
    {
        var h0123 = Avx2.HorizontalAdd(Avx2.HorizontalAdd(r0, r1), Avx2.HorizontalAdd(r2, r3));   // [rows 0-3 lanes 0-3 | rows 0-3 lanes 4-7]
        var h4567 = Avx2.HorizontalAdd(Avx2.HorizontalAdd(r4, r5), Avx2.HorizontalAdd(r6, r7));
        return (Avx2.Permute2x128(h0123, h4567, 0x20), Avx2.Permute2x128(h0123, h4567, 0x31));
    }

    // 8 vectors of 8 int32 → one vector, vector r's sum in lane r (vphaddd works within 128-bit halves; the last step adds the halves)
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Reduce8(Vector256<int> r0, Vector256<int> r1, Vector256<int> r2, Vector256<int> r3,
        Vector256<int> r4, Vector256<int> r5, Vector256<int> r6, Vector256<int> r7)
    {
        var h0123 = Avx2.HorizontalAdd(Avx2.HorizontalAdd(r0, r1), Avx2.HorizontalAdd(r2, r3));
        var h4567 = Avx2.HorizontalAdd(Avx2.HorizontalAdd(r4, r5), Avx2.HorizontalAdd(r6, r7));
        return Avx2.Add(Avx2.Permute2x128(h0123, h4567, 0x20), Avx2.Permute2x128(h0123, h4567, 0x31));
    }

    /// <summary>The 8 rows of one Q6_K group against one activation row (same math as DotQ6_KRow, 8 rows at once).</summary>
    private static unsafe void DotQ6_Kx8(byte* g, int nsb, sbyte* xq, float* xd, float* out8)
    {
        var acc = Vector256<float>.Zero;
        var c32 = Vector256.Create((byte)32);
        var ones = Vector256.Create((short)1);
        for (int sb = 0; sb < nsb; sb++, g += Q6Group)
        {
            var d8 = Fp16x8ToFloat(g);
            sbyte* scT = (sbyte*)(g + 16);   // scale i of rows 0..7 at scT + 8·i
            byte* rows = g + 144;
            for (int half = 0; half < 2; half++)
                for (int j = 0; j < 4; j++)
                {
                    int xb = sb * 8 + half * 4 + j, si = half * 8 + 2 * j;   // this part's two 16-weight scales: si, si + 1
                    var x = Avx.LoadVector256(xq + xb * CpuBlock);
                    var corr = Avx2.MultiplyAddAdjacent(c32, x);   // 32·x pair sums, shared by the 8 rows
                    var (lo, hi) = Reduce8Halves(
                        Q6Part8(rows, half, j, x, corr, ones), Q6Part8(rows + Q6Row, half, j, x, corr, ones),
                        Q6Part8(rows + 2 * Q6Row, half, j, x, corr, ones), Q6Part8(rows + 3 * Q6Row, half, j, x, corr, ones),
                        Q6Part8(rows + 4 * Q6Row, half, j, x, corr, ones), Q6Part8(rows + 5 * Q6Row, half, j, x, corr, ones),
                        Q6Part8(rows + 6 * Q6Row, half, j, x, corr, ones), Q6Part8(rows + 7 * Q6Row, half, j, x, corr, ones));
                    var dots = Avx2.Add(Avx2.MultiplyLow(lo, Avx2.ConvertToVector256Int32(scT + si * RepackRows)),
                                        Avx2.MultiplyLow(hi, Avx2.ConvertToVector256Int32(scT + (si + 1) * RepackRows)));
                    acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(d8, Vector256.Create(xd[xb])), acc);
                }
        }
        Avx.Store(out8, acc);
    }

    // One activation row as Q8_0 blocks plus each block's Σq (for the unsigned-nibble trick). Same values as QuantizeRowQ8.
    private static unsafe void QuantizeRowQ8Sums(float* x, int k, sbyte* qs, float* ds, int* sums)
    {
        QuantizeRowQ8(x, k, qs, ds);
        for (int b = 0; b < k / CpuBlock; b++)
        {
            int s = 0;
            for (int i = 0; i < CpuBlock; i++) s += qs[b * CpuBlock + i];
            sums[b] = s;
        }
    }

    /// <summary>8 fp16 scales (finite: inf / NaN are refused at repack) → 8 floats, exactly. Normal numbers: exponent rebias by bit
    /// arithmetic. Exponent 0 (zero and subnormals, which gemma4's Q6_K token_embd has plenty of): mantissa · 2^-24.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<float> Fp16x8ToFloat(byte* p)
    {
        var h = Avx2.ConvertToVector256Int32((ushort*)p);                                             // zero-extended
        var abs = Avx2.And(h, Vector256.Create(0x7FFF));
        var normal = Avx2.Add(Avx2.ShiftLeftLogical(abs, 13), Vector256.Create(0x38000000)).AsSingle();
        var small = Avx.Multiply(Avx.ConvertToVector256Single(abs), Vector256.Create(1f / 16777216f));   // exponent 0: abs is the mantissa
        var expZero = Avx2.CompareEqual(Avx2.And(h, Vector256.Create(0x7C00)), Vector256<int>.Zero).AsSingle();
        var mag = Avx.BlendVariable(normal, small, expZero);
        return Avx.Or(mag, Avx2.ShiftLeftLogical(Avx2.And(h, Vector256.Create(0x8000)), 16).AsSingle());
    }

    /// <summary>The 8 rows of one group against one activation row: out[r] = Σ_b d_r·d_x·(Σ q·x − 8·Σx).</summary>
    private static unsafe void DotQ4_0x8(byte* g, int nb, sbyte* xq, float* xd, int* xs, float* out8)
    {
        var acc = Vector256<float>.Zero;
        var low4 = Vector256.Create((byte)0x0F);
        var ones = Vector256.Create((short)1);
        for (int b = 0; b < nb; b++, g += RepackBlockBytes)
        {
            var x = Avx.LoadVector256(xq + b * CpuBlock);
            Vector256<int> r0, r1, r2, r3, r4, r5, r6, r7;
            {
                var v = Avx.LoadVector256(g + 16);  var lo = Avx2.And(v, low4); var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
                r0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x20), x), ones);
                r1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x31), x), ones);
            }
            {
                var v = Avx.LoadVector256(g + 48);  var lo = Avx2.And(v, low4); var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
                r2 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x20), x), ones);
                r3 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x31), x), ones);
            }
            {
                var v = Avx.LoadVector256(g + 80);  var lo = Avx2.And(v, low4); var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
                r4 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x20), x), ones);
                r5 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x31), x), ones);
            }
            {
                var v = Avx.LoadVector256(g + 112); var lo = Avx2.And(v, low4); var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
                r6 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x20), x), ones);
                r7 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Permute2x128(lo, hi, 0x31), x), ones);
            }
            // 8 vectors of 8 int32 partial sums → one vector, row r in lane r (vphaddd works within 128-bit halves; the last
            // step adds the halves)
            var h0123 = Avx2.HorizontalAdd(Avx2.HorizontalAdd(r0, r1), Avx2.HorizontalAdd(r2, r3));
            var h4567 = Avx2.HorizontalAdd(Avx2.HorizontalAdd(r4, r5), Avx2.HorizontalAdd(r6, r7));
            var dots = Avx2.Add(Avx2.Permute2x128(h0123, h4567, 0x20), Avx2.Permute2x128(h0123, h4567, 0x31));
            dots = Avx2.Subtract(dots, Vector256.Create(xs[b] * 8));                                   // the Q4_0 "- 8", for all rows
            var scale = Avx.Multiply(Fp16x8ToFloat(g), Vector256.Create(xd[b]));
            acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), scale, acc);
        }
        Avx.Store(out8, acc);
    }

    // One block's 8 unpacked rows (u0..u7, 32 nibbles each) against one activation block: row r's int dot in lane r.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q4Dots8(Vector256<byte> u0, Vector256<byte> u1, Vector256<byte> u2, Vector256<byte> u3,
        Vector256<byte> u4, Vector256<byte> u5, Vector256<byte> u6, Vector256<byte> u7, Vector256<sbyte> x, Vector256<short> ones)
    {
        var h0123 = Avx2.HorizontalAdd(
            Avx2.HorizontalAdd(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u0, x), ones), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u1, x), ones)),
            Avx2.HorizontalAdd(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u2, x), ones), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u3, x), ones)));
        var h4567 = Avx2.HorizontalAdd(
            Avx2.HorizontalAdd(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u4, x), ones), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u5, x), ones)),
            Avx2.HorizontalAdd(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u6, x), ones), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u7, x), ones)));
        return Avx2.Add(Avx2.Permute2x128(h0123, h4567, 0x20), Avx2.Permute2x128(h0123, h4567, 0x31));
    }

    /// <summary>
    /// DotQ4_0x8 for FOUR activation rows at once (a prompt in one pass, 2026-12-26): each block's nibbles are unpacked and its
    /// fp16 scales converted once, then shared by the 4 rows. Per row the integer dots and the float steps are the same, in the
    /// same order, as DotQ4_0x8, so the results are bit-identical. Row m's inputs at xq + m·K, xd / xs + m·nb; out row m at out + 8·m.
    /// </summary>
    private static unsafe void DotQ4_0x8x4(byte* g, int nb, int K, sbyte* xq, float* xd, int* xs, float* out32)
    {
        var acc0 = Vector256<float>.Zero; var acc1 = acc0; var acc2 = acc0; var acc3 = acc0;
        var low4 = Vector256.Create((byte)0x0F);
        var ones = Vector256.Create((short)1);
        sbyte* x1 = xq + K, x2 = xq + 2 * K, x3 = xq + 3 * K;
        for (int b = 0; b < nb; b++, g += RepackBlockBytes)
        {
            var v = Avx.LoadVector256(g + 16); var lo = Avx2.And(v, low4); var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
            var u0 = Avx2.Permute2x128(lo, hi, 0x20); var u1 = Avx2.Permute2x128(lo, hi, 0x31);
            v = Avx.LoadVector256(g + 48); lo = Avx2.And(v, low4); hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
            var u2 = Avx2.Permute2x128(lo, hi, 0x20); var u3 = Avx2.Permute2x128(lo, hi, 0x31);
            v = Avx.LoadVector256(g + 80); lo = Avx2.And(v, low4); hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
            var u4 = Avx2.Permute2x128(lo, hi, 0x20); var u5 = Avx2.Permute2x128(lo, hi, 0x31);
            v = Avx.LoadVector256(g + 112); lo = Avx2.And(v, low4); hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
            var u6 = Avx2.Permute2x128(lo, hi, 0x20); var u7 = Avx2.Permute2x128(lo, hi, 0x31);
            var d8 = Fp16x8ToFloat(g);
            int o = b * CpuBlock;
            var dots = Avx2.Subtract(Q4Dots8(u0, u1, u2, u3, u4, u5, u6, u7, Avx.LoadVector256(xq + o), ones), Vector256.Create(xs[b] * 8));
            acc0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(d8, Vector256.Create(xd[b])), acc0);
            dots = Avx2.Subtract(Q4Dots8(u0, u1, u2, u3, u4, u5, u6, u7, Avx.LoadVector256(x1 + o), ones), Vector256.Create(xs[nb + b] * 8));
            acc1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(d8, Vector256.Create(xd[nb + b])), acc1);
            dots = Avx2.Subtract(Q4Dots8(u0, u1, u2, u3, u4, u5, u6, u7, Avx.LoadVector256(x2 + o), ones), Vector256.Create(xs[2 * nb + b] * 8));
            acc2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(d8, Vector256.Create(xd[2 * nb + b])), acc2);
            dots = Avx2.Subtract(Q4Dots8(u0, u1, u2, u3, u4, u5, u6, u7, Avx.LoadVector256(x3 + o), ones), Vector256.Create(xs[3 * nb + b] * 8));
            acc3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(d8, Vector256.Create(xd[3 * nb + b])), acc3);
        }
        Avx.Store(out32, acc0); Avx.Store(out32 + 8, acc1); Avx.Store(out32 + 16, acc2); Avx.Store(out32 + 24, acc3);
    }

    /// <summary>Rows-at-once tiling for prefill (GGUF_CPU_TILE=0 turns it off, for comparing).</summary>
    public static bool EnableCpuTile = Environment.GetEnvironmentVariable("GGUF_CPU_TILE") != "0";

    /// <summary>
    /// The quantized types with an 8-row CPU kernel: Q4_0 and Q6_K (which otherwise fall back to TryCpuSimd's row loop), and
    /// Q4_K, Q5_K, IQ4_NL, IQ4_XS (whose only CPU path this is: without a repack every row runs on the row kernel).
    /// </summary>
    private static bool HasCpuRowKernelOnlyHere(GGMLType t) => t is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.IQ4_NL or GGMLType.IQ4_XS;

    /// <summary>Q4_0 / Q6_K / Q4_K / Q5_K / IQ4_NL / IQ4_XS through the repacked copy, rows past the last group of 8 on the row
    /// kernels. False = the caller's row path (Q4_0 / Q6_K) or the device kernels.</summary>
    private unsafe bool TryCpuRepacked(ArrayView1D<byte, Stride1D.Dense> weight, byte* w, float* x, float* o, int M, int K, int N, GGMLType type)
    {
        if (type is not (GGMLType.Q4_0 or GGMLType.Q6_K or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.IQ4_NL or GGMLType.IQ4_XS)) return false;
        bool super = type is GGMLType.Q6_K or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.IQ4_XS;   // 256-weight blocks
        if (super && K % 256 != 0) return false;
        var rp = EnableCpuRepack && N >= RepackRows ? GetRepacked(weight, w, N, K, type) : null;
        if (rp?.Data is null && !HasCpuRowKernelOnlyHere(type)) return false;
        int nb = K / CpuBlock, nsb = K / 256, groups = rp?.Data is null ? 0 : rp.Groups, tail = groups * RepackRows;
        long rowBytes = type switch
        {
            GGMLType.Q6_K => (long)nsb * CpuQ6_KBytes,
            GGMLType.Q4_K => (long)nsb * CpuQ4_KBytes,
            GGMLType.Q5_K => (long)nsb * CpuQ5_KBytes,
            GGMLType.IQ4_XS => (long)nsb * CpuIQ4_XSBytes,
            _ => (long)nb * CpuQ4_0Bytes,   // Q4_0, IQ4_NL: 18-byte blocks of 32
        };
        long groupBytes = type switch
        {
            GGMLType.Q6_K => (long)nsb * Q6Group,
            GGMLType.Q4_K => (long)nsb * KqGroupBytes(false),
            GGMLType.Q5_K => (long)nsb * KqGroupBytes(true),
            GGMLType.IQ4_XS => (long)nsb * Iq4xsGroup,
            _ => (long)nb * RepackBlockBytes,
        };
        byte[] packed = rp?.Data ?? Array.Empty<byte>();
        if (_cpuXq.Length < (long)M * K) { _cpuXq = new sbyte[(long)M * K]; _cpuXd = new float[(long)M * nb]; }
        if (_cpuXs.Length < (long)M * nb) _cpuXs = new int[(long)M * nb];
        long q0 = System.Diagnostics.Stopwatch.GetTimestamp();
        fixed (sbyte* xq = _cpuXq) fixed (float* xd = _cpuXd) fixed (int* xs = _cpuXs) fixed (byte* r0 = packed)
        {
            // for (int m = 0; m < M; m++) QuantizeRowQ8Sums(x + (long)m * K, K, xq + (long)m * K, xd + (long)m * nb, xs + (long)m * nb);
            // A prompt in one pass (M = hundreds of rows): the rows are independent, so they go over the pool too (2026-12-26: on one
            // thread this was ~0.7 s of a 784-token E2B prefill). A few rows stay on the caller.
            if (M >= 16)
            {
                nint QX = (nint)x, QQ = (nint)xq, QD = (nint)xd, QS = (nint)xs;
                var qpool = CpuPool.Value;
                int qparts = Math.Min(M, qpool.Threads * 2), qchunk = (M + qparts - 1) / qparts;
                qparts = (M + qchunk - 1) / qchunk;
                qpool.Run(qparts, c =>
                {
                    int m1 = Math.Min(M, (c + 1) * qchunk);
                    for (int m = c * qchunk; m < m1; m++)
                        QuantizeRowQ8Sums((float*)QX + (long)m * K, K, (sbyte*)QQ + (long)m * K, (float*)QD + (long)m * nb, (int*)QS + (long)m * nb);
                });
            }
            else for (int m = 0; m < M; m++) QuantizeRowQ8Sums(x + (long)m * K, K, xq + (long)m * K, xd + (long)m * nb, xs + (long)m * nb);
            long q1 = System.Diagnostics.Stopwatch.GetTimestamp();
            CpuQuantTicks += q1 - q0;
            nint R = (nint)r0, W = (nint)w, XQ = (nint)xq, XD = (nint)xd, XS = (nint)xs, O = (nint)o;
            var pool = CpuPool.Value;
            int parts = Math.Max(1, Math.Min(groups, pool.Threads * CpuChunksPerThread)), chunk = Math.Max(1, (groups + parts - 1) / parts);
            int groupParts = groups == 0 ? 0 : (groups + chunk - 1) / chunk;
            // the rows past the last full group of 8 (all of them when nothing was repacked), on the row kernels, in their own parts
            int tailRows = N - tail, tailParts = tailRows == 0 ? 0 : Math.Min(tailRows, groups == 0 ? pool.Threads * CpuChunksPerThread : 1);
            int tailChunk = tailParts == 0 ? 1 : (tailRows + tailParts - 1) / tailParts;
            tailParts = tailParts == 0 ? 0 : (tailRows + tailChunk - 1) / tailChunk;
            pool.Run(groupParts + tailParts, c =>
            {
                float* oo = (float*)O;
                if (c >= groupParts)
                {
                    int n0 = tail + (c - groupParts) * tailChunk, n1 = Math.Min(N, n0 + tailChunk);
                    for (int n = n0; n < n1; n++)
                    {
                        byte* p = (byte*)W + n * rowBytes;
                        for (int m = 0; m < M; m++)
                        {
                            sbyte* xqm = (sbyte*)XQ + (long)m * K; float* xdm = (float*)XD + (long)m * nb; int* xsm = (int*)XS + (long)m * nb;
                            oo[(long)m * N + n] = type switch
                            {
                                GGMLType.Q6_K => DotQ6_KRow(p, nsb, xqm, xdm),
                                GGMLType.Q4_K => DotKQuantRow(p, nsb, xqm, xdm, xsm, false),
                                GGMLType.Q5_K => DotKQuantRow(p, nsb, xqm, xdm, xsm, true),
                                GGMLType.IQ4_NL => DotIQ4_NLRow(p, nb, xqm, xdm),
                                GGMLType.IQ4_XS => DotIQ4_XSRow(p, nsb, xqm, xdm),
                                _ => DotQ4_0Row(p, nb, xqm, xdm),
                            };
                        }
                    }
                    return;
                }
                // float* tmp = stackalloc float[RepackRows];
                float* tmp = stackalloc float[RepackRows * 4];
                int g1 = Math.Min(groups, (c + 1) * chunk);
                bool tile4 = EnableCpuTile && type == GGMLType.Q4_0 && M >= 4;
                for (int g = c * chunk; g < g1; g++)
                {
                    byte* gp = (byte*)R + g * groupBytes;
                    int mDone = 0;
                    if (tile4)   // a prompt in one pass: 4 activation rows per unpacked block (DotQ4_0x8x4)
                        for (; mDone + 4 <= M; mDone += 4)
                        {
                            DotQ4_0x8x4(gp, nb, K, (sbyte*)XQ + (long)mDone * K, (float*)XD + (long)mDone * nb, (int*)XS + (long)mDone * nb, tmp);
                            for (int t = 0; t < 4; t++)
                            {
                                float* dst4 = oo + (long)(mDone + t) * N + (long)g * RepackRows;
                                for (int r = 0; r < RepackRows; r++) dst4[r] = tmp[t * RepackRows + r];
                            }
                        }
                    // for (int m = 0; m < M; m++)   // M > 1: the group's weights stay in L1/L2 across the rows
                    for (int m = mDone; m < M; m++)   // M > 1: the group's weights stay in L1/L2 across the rows
                    {
                        sbyte* xqm = (sbyte*)XQ + (long)m * K; float* xdm = (float*)XD + (long)m * nb; int* xsm = (int*)XS + (long)m * nb;
                        switch (type)
                        {
                            case GGMLType.Q6_K: DotQ6_Kx8(gp, nsb, xqm, xdm, tmp); break;
                            case GGMLType.Q4_K: DotKQuantx8(gp, nsb, xqm, xdm, xsm, tmp, false); break;
                            case GGMLType.Q5_K: DotKQuantx8(gp, nsb, xqm, xdm, xsm, tmp, true); break;
                            case GGMLType.IQ4_NL: DotIQ4_NLx8(gp, nb, xqm, xdm, tmp); break;
                            case GGMLType.IQ4_XS: DotIQ4_XSx8(gp, nsb, xqm, xdm, tmp); break;
                            default: DotQ4_0x8(gp, nb, xqm, xdm, xsm, tmp); break;
                        }
                        float* dst = oo + (long)m * N + (long)g * RepackRows;
                        for (int r = 0; r < RepackRows; r++) dst[r] = tmp[r];
                    }
                }
            });
            long dt = System.Diagnostics.Stopwatch.GetTimestamp() - q1;
            CpuDotTicks += dt;
            if (CpuShapeProfile is { } sp)
            {
                sp.TryGetValue((type, K, N), out var e);
                sp[(type, K, N)] = (e.Calls + 1, e.Ticks + dt, e.Bytes + rowBytes * N);
            }
        }
        LastGemmKernel = "cpu-simd-" + type.ToString().ToLowerInvariant() + (groups > 0 ? "x8" : "") + (M > 1 ? "-rows" : "");
        return true;
    }
}
