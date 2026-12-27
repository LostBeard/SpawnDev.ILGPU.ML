using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// IQ4_NL and IQ4_XS on the CPU backends (2026-12-26, Joshua Bredwell + Kira Bredwell). Both store 4-bit INDICES into ggml's
/// 16 non-uniform int8 levels (kvalues_iq4nl, GGUFModel.IQ4NLValues), so a nibble becomes its level with one vpshufb (the table
/// sits in both 128-bit halves), then it's a signed int8 dot like Q8_0.
///   IQ4_NL: blocks of 32 as Q4_0 ([fp16 d][16 nibble bytes]); repacked exactly like Q4_0 (same 144-byte 8-row layout).
///   IQ4_XS: super-blocks of 256 ([fp16 d][u16: the 8 scales' high 2 bits][4 B: their low 4 bits][128 B nibbles]); a part's scale
///           is d·(6-bit − 32) (GGUF.IQBlocks.Xs4). Repacked per 8 rows: [ 8 × fp16 d ][ scale−32 of part i, rows 0..7, at 8·i (64 B) ]
///           [ row 0 qs 128 B ] ... [ row 7 ] = 1104 bytes (8 GGUF blocks are 1088).
/// </summary>
public partial class FusedDequantMatMul
{
    private const int CpuIQ4_XSBytes = 136, Iq4xsHeader = 16 + 64, Iq4xsGroup = Iq4xsHeader + RepackRows * 128;   // 1104

    private static readonly Vector256<sbyte> Iq4Levels = Vector256.Create(
        (sbyte)-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

    // 32 nibbles (16 bytes: low = values 0..15, high = 16..31) → their 32 int8 levels
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<sbyte> Iq4Values16(byte* q16)
    {
        var low4 = Vector128.Create((byte)0x0F);
        var q = Sse2.LoadVector128(q16);
        var idx = Vector256.Create(Sse2.And(q, low4), Sse2.And(Sse2.ShiftRightLogical(q.AsUInt16(), 4).AsByte(), low4));
        return Avx2.Shuffle(Iq4Levels, idx.AsSByte());
    }

    // the same from the 8-row layout: a 32-byte load holds rows 2p and 2p+1 (Q4_0's repack)
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (Vector256<sbyte> A, Vector256<sbyte> B) Iq4ValuesPair(Vector256<byte> v)
    {
        var low4 = Vector256.Create((byte)0x0F);
        var lo = Avx2.And(v, low4); var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low4);
        return (Avx2.Shuffle(Iq4Levels, Avx2.Permute2x128(lo, hi, 0x20).AsSByte()), Avx2.Shuffle(Iq4Levels, Avx2.Permute2x128(lo, hi, 0x31).AsSByte()));
    }

    // ── IQ4_NL ──

    private static unsafe float DotIQ4_NLRow(byte* p, int nb, sbyte* xq, float* xd)
    {
        var acc = Vector256<float>.Zero;
        for (int b = 0; b < nb; b++, p += CpuQ4_0Bytes)
        {
            var s = Avx.ConvertToVector256Single(DotI8(Iq4Values16(p + 2), Avx.LoadVector256(xq + b * CpuBlock)));
            acc = Fma.MultiplyAdd(s, Vector256.Create((float)Unsafe.ReadUnaligned<System.Half>(p) * xd[b]), acc);
        }
        return HorizontalSum(acc);
    }

    private static unsafe void DotIQ4_NLx8(byte* g, int nb, sbyte* xq, float* xd, float* out8)
    {
        var acc = Vector256<float>.Zero;
        for (int b = 0; b < nb; b++, g += RepackBlockBytes)
        {
            var x = Avx.LoadVector256(xq + b * CpuBlock);
            var (a0, a1) = Iq4ValuesPair(Avx.LoadVector256(g + 16));
            var (a2, a3) = Iq4ValuesPair(Avx.LoadVector256(g + 48));
            var (a4, a5) = Iq4ValuesPair(Avx.LoadVector256(g + 80));
            var (a6, a7) = Iq4ValuesPair(Avx.LoadVector256(g + 112));
            var dots = Reduce8(DotI8(a0, x), DotI8(a1, x), DotI8(a2, x), DotI8(a3, x), DotI8(a4, x), DotI8(a5, x), DotI8(a6, x), DotI8(a7, x));
            acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(Fp16x8ToFloat(g), Vector256.Create(xd[b])), acc);
        }
        Avx.Store(out8, acc);
    }

    // ── IQ4_XS ──

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe int Iq4XsScale(byte* blk, int part)   // 6-bit scale − 32 (GGUF.IQBlocks.Xs4)
    {
        int high = Unsafe.ReadUnaligned<ushort>(blk + 2);
        return ((blk[4 + part / 2] >> (4 * (part % 2)) & 15) | ((high >> (2 * part) & 3) << 4)) - 32;
    }

    private static unsafe float DotIQ4_XSRow(byte* p, int nsb, sbyte* xq, float* xd)
    {
        var acc = Vector256<float>.Zero;
        for (int sb = 0; sb < nsb; sb++, p += CpuIQ4_XSBytes)
        {
            float d = (float)Unsafe.ReadUnaligned<System.Half>(p);
            for (int part = 0; part < 8; part++)
            {
                int xb = sb * 8 + part;
                var s = Avx.ConvertToVector256Single(DotI8(Iq4Values16(p + 8 + 16 * part), Avx.LoadVector256(xq + xb * CpuBlock)));
                acc = Fma.MultiplyAdd(s, Vector256.Create(d * Iq4XsScale(p, part) * xd[xb]), acc);
            }
        }
        return HorizontalSum(acc);
    }

    private static unsafe Q4x8 RepackIQ4_XS(byte* w, int N, int K)
    {
        int nsb = K / 256, groups = N / RepackRows;
        long blocks = (long)N * nsb;
        for (long i = 0; i < blocks; i++)
            if ((Unsafe.ReadUnaligned<ushort>(w + i * CpuIQ4_XSBytes) & 0x7C00) == 0x7C00) return new Q4x8(null, 0);   // inf / NaN d
        var data = GC.AllocateUninitializedArray<byte>(checked((int)((long)groups * nsb * Iq4xsGroup)), pinned: true);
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
                        byte* dst = (byte*)D + ((long)g * nsb + sb) * Iq4xsGroup;
                        for (int r = 0; r < RepackRows; r++)
                        {
                            byte* src = (byte*)W + ((long)(g * RepackRows + r) * nsb + sb) * CpuIQ4_XSBytes;
                            Unsafe.WriteUnaligned(dst + r * 2, Unsafe.ReadUnaligned<ushort>(src));
                            for (int part = 0; part < 8; part++) ((sbyte*)dst)[16 + part * RepackRows + r] = (sbyte)Iq4XsScale(src, part);
                            Buffer.MemoryCopy(src + 8, dst + Iq4xsHeader + r * 128, 128, 128);
                        }
                    }
            });
        }
        Interlocked.Increment(ref CpuRepacks);
        Interlocked.Add(ref CpuRepackBytes, data.LongLength);
        return new Q4x8(data, groups);
    }

    private static unsafe void DotIQ4_XSx8(byte* g, int nsb, sbyte* xq, float* xd, float* out8)
    {
        var acc = Vector256<float>.Zero;
        for (int sb = 0; sb < nsb; sb++, g += Iq4xsGroup)
        {
            var d8 = Fp16x8ToFloat(g);
            sbyte* scT = (sbyte*)(g + 16);
            byte* rows = g + Iq4xsHeader;
            for (int part = 0; part < 8; part++)
            {
                int xb = sb * 8 + part;
                var x = Avx.LoadVector256(xq + xb * CpuBlock);
                byte* q = rows + 16 * part;
                var dots = Reduce8(
                    DotI8(Iq4Values16(q), x), DotI8(Iq4Values16(q + 128), x), DotI8(Iq4Values16(q + 256), x), DotI8(Iq4Values16(q + 384), x),
                    DotI8(Iq4Values16(q + 512), x), DotI8(Iq4Values16(q + 640), x), DotI8(Iq4Values16(q + 768), x), DotI8(Iq4Values16(q + 896), x));
                dots = Avx2.MultiplyLow(dots, Avx2.ConvertToVector256Int32(scT + part * RepackRows));
                acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(dots), Avx.Multiply(d8, Vector256.Create(xd[xb])), acc);
            }
        }
        Avx.Store(out8, acc);
    }
}
