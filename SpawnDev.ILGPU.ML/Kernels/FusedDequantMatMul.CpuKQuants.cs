using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Q4_K and Q5_K on the CPU backends (2026-12-26, Joshua Bredwell + Kira Bredwell): the K-quants most GGUFs ship as (Q4_K_M,
/// Q5_K_M, and mradermacher's imatrix "i1-" files, which are the same block formats). Math of GGUFModel.DequantizeQ4_K / Q5_K
/// (ggml's): a 256-weight super-block has fp16 d and dmin and eight 32-weight sub-blocks, each with a 6-bit scale sc and min m
/// (get_scale_min_k4), and  w = d·sc·q − dmin·m  with q the 4-bit (Q5_K: 5-bit) value. Against a Q8_0 activation block x (scale
/// xd, Σx = the sum of its int8 values) a sub-block gives  xd·(d·sc·Σq·x − dmin·m·Σx), so the integer part is a plain unsigned
/// nibble dot (vpmaddubsw, no sign tricks) and the min part needs only Σx.
///
/// Repacked (eight rows, FusedDequantMatMul.CpuRepack.cs's scheme), per group of 8 rows and per super-block:
///   [ 8 × fp16 d ][ 8 × fp16 dmin ][ sc: sub-block i of rows 0..7 at 8·i (64 B) ][ m: same (64 B) ][ row 0: qs 128 B (| qh 32 B) ] ... [ row 7 ]
/// = 1184 bytes (Q4_K, 8 GGUF blocks are 1152) or 1440 (Q5_K, 1408). The 6-bit scales are decoded once, here, not every token.
/// </summary>
public partial class FusedDequantMatMul
{
    private const int CpuQ4_KBytes = 144, CpuQ5_KBytes = 176;
    private const int KqHeader = 16 + 16 + 64 + 64;   // d8, dmin8, sc[8][8], m[8][8]

    private static int KqRowBytes(bool q5) => q5 ? 160 : 128;
    private static int KqGroupBytes(bool q5) => KqHeader + RepackRows * KqRowBytes(q5);

    // ggml get_scale_min_k4: the j-th 6-bit (scale, min) pair from a K-quant super-block's 12 packed bytes
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ScaleMinK4(byte* s, int j, out int sc, out int m)
    {
        if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
        else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
    }

    private static unsafe Q4x8 RepackKQuant(byte* w, int N, int K, bool q5)
    {
        int nsb = K / 256, groups = N / RepackRows, blockBytes = q5 ? CpuQ5_KBytes : CpuQ4_KBytes;
        long blocks = (long)N * nsb;
        for (long i = 0; i < blocks; i++)
        {
            byte* b = w + i * blockBytes;
            if ((Unsafe.ReadUnaligned<ushort>(b) & 0x7C00) == 0x7C00 || (Unsafe.ReadUnaligned<ushort>(b + 2) & 0x7C00) == 0x7C00)
                return new Q4x8(null, 0);   // inf / NaN scale: keep the row path
        }
        int groupBytes = KqGroupBytes(q5), rowBytes = KqRowBytes(q5);
        var data = GC.AllocateUninitializedArray<byte>(checked((int)((long)groups * nsb * groupBytes)), pinned: true);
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
                        byte* dst = (byte*)D + ((long)g * nsb + sb) * groupBytes;
                        for (int r = 0; r < RepackRows; r++)
                        {
                            byte* src = (byte*)W + ((long)(g * RepackRows + r) * nsb + sb) * blockBytes;
                            Unsafe.WriteUnaligned(dst + r * 2, Unsafe.ReadUnaligned<ushort>(src));            // d
                            Unsafe.WriteUnaligned(dst + 16 + r * 2, Unsafe.ReadUnaligned<ushort>(src + 2));   // dmin
                            for (int i = 0; i < 8; i++)
                            {
                                ScaleMinK4(src + 4, i, out int sc, out int m);
                                dst[32 + i * RepackRows + r] = (byte)sc;
                                dst[96 + i * RepackRows + r] = (byte)m;
                            }
                            byte* row = dst + KqHeader + r * rowBytes;
                            Buffer.MemoryCopy(src + (q5 ? 48 : 16), row, 128, 128);              // qs
                            if (q5) Buffer.MemoryCopy(src + 16, row + 128, 32, 32);              // qh
                        }
                    }
            });
        }
        Interlocked.Increment(ref CpuRepacks);
        Interlocked.Add(ref CpuRepackBytes, data.LongLength);
        return new Q4x8(data, groups);
    }

    // Sub-block b (0..7) of one row as 32 unsigned values: nibbles of qs chunk b/2 (low for even b, high for odd), plus for Q5_K
    // bit b of each qh byte as 16.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<byte> KqSub(byte* qs, byte* qh, int b, bool q5)
    {
        var low4 = Vector256.Create((byte)0x0F);
        var v = Avx.LoadVector256(qs + (b >> 1) * 32);
        var q = (b & 1) == 0 ? Avx2.And(v, low4) : Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
        if (q5)
        {
            var hb = Avx2.And(Avx2.ShiftRightLogical(Avx.LoadVector256(qh).AsUInt16(), Vector128.CreateScalar((ushort)b)).AsByte(), Vector256.Create((byte)1));
            q = Avx2.Or(q, Avx2.ShiftLeftLogical(hb.AsUInt16(), 4).AsByte());
        }
        return q;
    }

    /// <summary>One Q4_K / Q5_K row (the GGUF layout) against one activation row: the leftover rows and the no-repack path.</summary>
    private static unsafe float DotKQuantRow(byte* p, int nsb, sbyte* xq, float* xd, int* xs, bool q5)
    {
        var acc = Vector256<float>.Zero;
        var ones = Vector256.Create((short)1);
        float mins = 0f;
        int blockBytes = q5 ? CpuQ5_KBytes : CpuQ4_KBytes;
        for (int sb = 0; sb < nsb; sb++, p += blockBytes)
        {
            float d = (float)Unsafe.ReadUnaligned<System.Half>(p), dmin = (float)Unsafe.ReadUnaligned<System.Half>(p + 2);
            byte* qs = p + (q5 ? 48 : 16), qh = p + 16;
            for (int b = 0; b < 8; b++)
            {
                ScaleMinK4(p + 4, b, out int sc, out int m);
                int xb = sb * 8 + b;
                var dot = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(qs, qh, b, q5), Avx.LoadVector256(xq + xb * CpuBlock)), ones);
                acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dot), Vector256.Create(d * sc * xd[xb]), acc);
                mins += dmin * m * xd[xb] * xs[xb];
            }
        }
        return HorizontalSum(acc) - mins;
    }

    /// <summary>The 8 rows of one repacked Q4_K / Q5_K group against one activation row.</summary>
    private static unsafe void DotKQuantx8(byte* g, int nsb, sbyte* xq, float* xd, int* xs, float* out8, bool q5)
    {
        var acc = Vector256<float>.Zero;
        var accMin = Vector256<float>.Zero;
        var ones = Vector256.Create((short)1);
        int groupBytes = KqGroupBytes(q5), rowBytes = KqRowBytes(q5);
        for (int sb = 0; sb < nsb; sb++, g += groupBytes)
        {
            var d8 = Fp16x8ToFloat(g);
            var dmin8 = Fp16x8ToFloat(g + 16);
            byte* scT = g + 32, mT = g + 96, rows = g + KqHeader;
            for (int b = 0; b < 8; b++)
            {
                int xb = sb * 8 + b;
                var x = Avx.LoadVector256(xq + xb * CpuBlock);
                var dots = Reduce8(
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows, rows + 128, b, q5), x), ones),
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows + rowBytes, rows + rowBytes + 128, b, q5), x), ones),
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows + 2 * rowBytes, rows + 2 * rowBytes + 128, b, q5), x), ones),
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows + 3 * rowBytes, rows + 3 * rowBytes + 128, b, q5), x), ones),
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows + 4 * rowBytes, rows + 4 * rowBytes + 128, b, q5), x), ones),
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows + 5 * rowBytes, rows + 5 * rowBytes + 128, b, q5), x), ones),
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows + 6 * rowBytes, rows + 6 * rowBytes + 128, b, q5), x), ones),
                    Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(KqSub(rows + 7 * rowBytes, rows + 7 * rowBytes + 128, b, q5), x), ones));
                dots = Avx2.MultiplyLow(dots, Avx2.ConvertToVector256Int32(scT + b * RepackRows));   // × each row's 6-bit scale
                acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(d8, Vector256.Create(xd[xb])), acc);
                var mins = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(mT + b * RepackRows));
                accMin = Fma.MultiplyAdd(mins, Avx.Multiply(dmin8, Vector256.Create(xd[xb] * xs[xb])), accMin);
            }
        }
        Avx.Store(out8, Avx.Subtract(acc, accMin));
    }
}
