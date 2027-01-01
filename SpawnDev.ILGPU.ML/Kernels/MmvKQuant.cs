using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using W16 = FusedDequantMatMul.W16;

/// <summary>
/// Few-row GEMVs on the tensor cores (CUDA sm_80+): C[M, N] = A[M, K] * W[N, K]^T for M = 2..8 rows (batched decode steps, a speculative check) over
/// Q4_K weights, at the float kernels' accuracy, for about the cost of ONE row: a warp's m16n8k16 MMA takes 16 output columns (the weights, A operand)
/// against all 8 rows (the B operand: rows past M are zero), so a weight is decoded once for every row.
/// <para>
/// Exactness of the operands: a Q4_K nibble q (0..15) is exact in f16 (built as 1024 + q, minus 1024, both exact); the activations are split into
/// hi = f16(x) and lo = f16(x - hi) (~22 bits together: EnableMmaF16's trick), each multiplied by the nibbles in its own MMA (f16 x f16 products are exact
/// in the fp32 accumulator). The sub-block scales stay out of the MMA: per 32-value sub-block, d * sc * sum(q x) - dmin * m * sum(x), in fp32, as the
/// float kernels compute it (sum(x) per row and sub-block comes from the prepass, from the fp32 x).
/// </para>
/// Why: the float few-row kernels are issue-bound (each row repeats the decode and the input loads), so M rows cost ~M x one row; a speculative check
/// of 3 rows took 2.2x a decode step on qwen3:8b (Plans/speculative-decoding-2026-11-29.md).
/// </summary>
internal static class MmvKQuant
{
    /// <summary>Warps a group: they split K and add their partials in a fixed order (deterministic).</summary>
    public const int Warps = 4;
    /// <summary>Output columns a group computes (the MMA's 16 rows).</summary>
    public const int Cols = 16;

    // the prepass: per row m (8 rows; rows past M zero), hi / lo f16 pairs of consecutive values (word i = values 2i, 2i + 1) and the fp32 sum of each
    // 32-value block. Thread = one pair (8 * K / 2 threads, a multiple of 32): a block's 16 pairs are 16 adjacent lanes, its sum a 16-lane shuffle
    // reduction (with a thread a block walking its 16 pairs in turn, the small shapes paid ~17 us over the one-row kernel: q 4096 x 4096 40 vs 23 us)
    // Each block is first divided by a power of two s >= its largest |x| (exact), so hi and lo stay in f16's normal range: real activations overflow f16
    // (Qwen's SwiGLU outputs, ffn_down's input, reach past 65504: MEASURED on qwen3:8b, unscaled the check's logits were garbage, rel-rms 1.11) and tiny ones
    // fall into its subnormals. The kernel multiplies each block's MMA sum back by s (scl).
    public static void SplitImpl(Index1D i, FV x, ArrayView1D<uint, Stride1D.Dense> hi, ArrayView1D<uint, Stride1D.Dense> lo, FV sums, FV scl, int M, int K)
    {
        int kw = K >> 1, m = i / kw, p = i - m * kw;
        float x0 = 0f, x1 = 0f;
        if (m < M) { x0 = x[(long)m * K + 2 * p]; x1 = x[(long)m * K + 2 * p + 1]; }
        float s = x0 + x1, a = MathF.Max(MathF.Abs(x0), MathF.Abs(x1));
        s += Warp.ShuffleXor(s, 8); s += Warp.ShuffleXor(s, 4); s += Warp.ShuffleXor(s, 2); s += Warp.ShuffleXor(s, 1);
        a = MathF.Max(a, Warp.ShuffleXor(a, 8)); a = MathF.Max(a, Warp.ShuffleXor(a, 4)); a = MathF.Max(a, Warp.ShuffleXor(a, 2)); a = MathF.Max(a, Warp.ShuffleXor(a, 1));
        // s = 2^(e + 1) for a's exponent field e (>= a), its inverse 2^-(e + 1) built from bits; a zero block keeps 1
        int e = (int)((Interop.FloatAsInt(a) >> 23) & 0xFF);
        if (e == 0) e = 126;                                                  // zero or subnormal block: scale 1
        if (e > 252) e = 252;
        float sc = Interop.IntAsFloat((uint)((e + 1) << 23)), inv = Interop.IntAsFloat((uint)((253 - e) << 23));
        float y0 = x0 * inv, y1 = x1 * inv;
        uint h = PackF16(y0, y1);
        hi[i] = h;
        lo[i] = PackF16(y0 - UnpackLo(h), y1 - UnpackHi(h));
        if ((p & 15) == 0) { long bi = (long)m * (K >> 5) + (p >> 4); sums[bi] = s; scl[bi] = sc; }
    }

    private static uint PackF16(float lo, float hi)
    {
        CudaAsm.Emit("cvt.rn.f16x2.f32 %0, %2, %1;", out uint packed, lo, hi);   // %1 -> low half, %2 -> high half
        return packed;
    }
    private static float UnpackLo(uint p)
    {
        CudaAsm.Emit("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l; }", out float f, p);
        return f;
    }
    private static float UnpackHi(uint p)
    {
        CudaAsm.Emit("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h; }", out float f, p);
        return f;
    }
    // two nibbles as an exact f16 pair: (0x6400 | q) is the f16 1024 + q; minus 1024 (0x6400) is q, exact
    private static uint Nib2(int v, int sh)
    {
        uint w = (uint)(v >> sh);
        uint packed = 0x64006400u | (w & 0xFu) | ((w << 8) & 0xF0000u);
        // ptxas takes f16x2 operands only in untyped .b32 registers (ILGPU's are .u32: "Arguments mismatch for instruction 'sub'")
        CudaAsm.Emit("{ .reg .b32 ta, tb, td; mov.b32 ta, %1; mov.b32 tb, %2; sub.f16x2 td, ta, tb; mov.b32 %0, td; }", out uint r, packed, 0x64006400u);
        return r;
    }
    private static void Mma(uint a0, uint a1, uint a2, uint a3, uint b0, uint b1, ref float c0, ref float c1, ref float c2, ref float c3)
    {
        CudaAsm.Emit("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};",
            out float d0, out float d1, out float d2, out float d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        c0 = d0; c1 = d1; c2 = d2; c3 = d3;
    }
    // byte i (0..11) of a Q4_K header's packed scales (words b, c, d)
    private static int ScaleByte(W16 h, int i) { int v = i < 4 ? h.b : i < 8 ? h.c : h.d; return (v >> (8 * (i & 3))) & 0xFF; }

    /// <summary>
    /// Q4_K, M &lt;= 8: a group of <see cref="Warps"/> warps per <see cref="Cols"/> outputs, warp w taking super-blocks w, w + Warps, ...; grid = ceil(N / 16).
    /// Lane (g, t) = (lane / 4, lane % 4): the MMA's A rows are outputs n0 + g and n0 + g + 8, its B column token g, its C (outputs g / g + 8, tokens 2t, 2t + 1).
    /// </summary>
    public static void Q4KImpl(ArrayView<W16> wq, ArrayView<W16> hi4, ArrayView<W16> lo4, FV sums, FV scl, FV output, int M, int K, int N)
    {
        int tid = Group.IdxX, nw = Group.DimX >> 5, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        int n0 = Grid.IdxX * Cols, rA = n0 + g, rB = n0 + g + 8;
        bool okA = rA < N, okB = rB < N;
        int nsb = K >> 8, rowW16 = nsb * 9, kw = K >> 1, nb = K >> 5;
        // the lane's two C rows' accumulators: (output g, tokens 2t, 2t + 1), (output g + 8, same tokens)
        float acc0 = 0f, acc1 = 0f, acc2 = 0f, acc3 = 0f;
        int tok0 = 2 * t, tok1 = 2 * t + 1, cw = (t >> 1);
        bool odd = (t & 1) != 0;
        long xg = (long)g * (kw >> 2) + t;
        for (int sb = warp; sb < nsb; sb += nw)
        {
            // the whole super-block's loads first (the header and the lane's four chunk vectors of both rows: 10 x 128 bits in flight), then the math.
            // The qs bytes start at W16 1 of the super-block; chunk c (32 bytes = 2 W16) holds sub-blocks 2c (low nibbles) and 2c + 1 (high).
            // K is PERMUTED within a sub-block (the MMA sums over k, so any order both operands share is the same sum): lane t takes bytes 8t..8t+7,
            // i.e. ints 2t (step 0) and 2t + 1 (step 1) of the chunk; in step s its logical columns (2t, 2t + 1) are the int's low two bytes and
            // (2t + 8, 2t + 9) its high two. One 128-bit load a row a chunk (lanes t and t ^ 1 share it); the B side reads the same values.
            long sA = (long)rA * rowW16 + sb * 9, sB = (long)rB * rowW16 + sb * 9;
            W16 hA = okA ? wq.AsAligned16()[sA] : default(W16), hB = okB ? wq.AsAligned16()[sB] : default(W16);
            W16 qa0 = okA ? wq.AsAligned16()[sA + 1 + cw] : default(W16), qb0 = okB ? wq.AsAligned16()[sB + 1 + cw] : default(W16);
            W16 qa1 = okA ? wq.AsAligned16()[sA + 3 + cw] : default(W16), qb1 = okB ? wq.AsAligned16()[sB + 3 + cw] : default(W16);
            W16 qa2 = okA ? wq.AsAligned16()[sA + 5 + cw] : default(W16), qb2 = okB ? wq.AsAligned16()[sB + 5 + cw] : default(W16);
            W16 qa3 = okA ? wq.AsAligned16()[sA + 7 + cw] : default(W16), qb3 = okB ? wq.AsAligned16()[sB + 7 + cw] : default(W16);
            float dA = FusedDequantMatMul.HalfToFloat(hA.a & 0xFFFF), mA = FusedDequantMatMul.HalfToFloat((hA.a >> 16) & 0xFFFF);
            float dB = FusedDequantMatMul.HalfToFloat(hB.a & 0xFFFF), mB = FusedDequantMatMul.HalfToFloat((hB.a >> 16) & 0xFFFF);
            long xs = xg + 32L * sb;                                          // token g's W16 of block 8 sb, the lane's values
            long ss = (long)sb * 8;
            Chunk(0, qa0, qb0, odd, hA, hB, dA, mA, dB, mB, hi4, lo4, sums, scl, xs, ss, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
            Chunk(1, qa1, qb1, odd, hA, hB, dA, mA, dB, mB, hi4, lo4, sums, scl, xs, ss, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
            Chunk(2, qa2, qb2, odd, hA, hB, dA, mA, dB, mB, hi4, lo4, sums, scl, xs, ss, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
            Chunk(3, qa3, qb3, odd, hA, hB, dA, mA, dB, mB, hi4, lo4, sums, scl, xs, ss, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
        }
        // (the 128 sums are strided over the group's threads: 2 or 3 warps are fewer than 128, and a single pass left outputs 8..15 of every tile
        // unwritten, which only qwen3:8b's gate|up shape reached - its grid takes 2 warps a group)
        Store(output, acc0, acc1, acc2, acc3, tid, nw, warp, g, tok0, tok1, n0, M, N);
    }

    /// <summary>Tuning: warps in the whole grid <see cref="WarpsFor"/> aims at (env GGUF_MMV_TARGET_WARPS), and a forced warps-a-group (env GGUF_MMV_WARPS; 0 = choose).</summary>
    public static int TargetWarps = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MMV_TARGET_WARPS"), out var tw) && tw > 0 ? tw : 2048;
    /// <summary><see cref="TargetWarps"/>'s companion: a fixed warps-a-group (1..8), 0 = from the grid size.</summary>
    public static int ForceWarps = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MMV_WARPS"), out var fw) ? fw : 0;
    /// <summary>Most warps a group (the K split); the launch picks 1..this from the grid size.</summary>
    public const int MaxWarps = 8;

    // chunk c of a super-block: its two sub-blocks (2c: low nibbles, 2c + 1: high), each 4 MMAs (2 k-steps x hi / lo) and the fp32 scale step
    private static void Chunk(int c, W16 qa, W16 qb, bool odd, W16 hA, W16 hB, float dA, float mA, float dB, float mB, ArrayView<W16> hi4, ArrayView<W16> lo4, FV sums, FV scl,
        long xs, long ss, int tok0, int tok1, int nb, ref float acc0, ref float acc1, ref float acc2, ref float acc3)
    {
        int a0i = odd ? qa.c : qa.a, a1i = odd ? qa.d : qa.b, b0i = odd ? qb.c : qb.a, b1i = odd ? qb.d : qb.b;
        for (int half = 0; half < 2; half++)
        {
            int j = 2 * c + half, nsh = 4 * half;                             // sub-block j: low nibbles (half 0) or high (half 1)
            // B: token g's values 8t..8t+7 of the block (the lane's permuted k): hi / lo words 16 blk + 4t .. + 3, one 128-bit load each;
            // step s: b0 = word 2s (values 8t + 4s, + 1), b1 = word 2s + 1 (values 8t + 4s + 2, + 3)
            W16 xh = hi4.AsAligned16()[xs + 4 * j], xl = lo4.AsAligned16()[xs + 4 * j];
            float sx0 = sums[tok0 * nb + ss + j], sx1 = sums[tok1 * nb + ss + j], k0 = scl[tok0 * nb + ss + j], k1 = scl[tok1 * nb + ss + j];
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f, e0 = 0f, e1 = 0f, e2 = 0f, e3 = 0f;
            // A: row g (output A) and row g + 8 (output B); a0 / a1 = the int's low pair, a2 / a3 its high pair
            uint s0a0 = Nib2(a0i, nsh), s0a1 = Nib2(b0i, nsh), s0a2 = Nib2(a0i, 16 + nsh), s0a3 = Nib2(b0i, 16 + nsh);
            uint s1a0 = Nib2(a1i, nsh), s1a1 = Nib2(b1i, nsh), s1a2 = Nib2(a1i, 16 + nsh), s1a3 = Nib2(b1i, 16 + nsh);
            // two independent chains (hi, lo), added after: half the dependent MMA latency
            Mma(s0a0, s0a1, s0a2, s0a3, (uint)xh.a, (uint)xh.b, ref c0, ref c1, ref c2, ref c3);
            Mma(s0a0, s0a1, s0a2, s0a3, (uint)xl.a, (uint)xl.b, ref e0, ref e1, ref e2, ref e3);
            Mma(s1a0, s1a1, s1a2, s1a3, (uint)xh.c, (uint)xh.d, ref c0, ref c1, ref c2, ref c3);
            Mma(s1a0, s1a1, s1a2, s1a3, (uint)xl.c, (uint)xl.d, ref e0, ref e1, ref e2, ref e3);
            // the sub-block's scales (llama.cpp get_scale_min_k4) for rows A and B
            int scA, mnA, scB, mnB;
            if (j < 4) { scA = ScaleByte(hA, j) & 63; mnA = ScaleByte(hA, j + 4) & 63; scB = ScaleByte(hB, j) & 63; mnB = ScaleByte(hB, j + 4) & 63; }
            else
            {
                scA = (ScaleByte(hA, j + 4) & 0xF) | ((ScaleByte(hA, j - 4) >> 6) << 4); mnA = (ScaleByte(hA, j + 4) >> 4) | ((ScaleByte(hA, j) >> 6) << 4);
                scB = (ScaleByte(hB, j + 4) & 0xF) | ((ScaleByte(hB, j - 4) >> 6) << 4); mnB = (ScaleByte(hB, j + 4) >> 4) | ((ScaleByte(hB, j) >> 6) << 4);
            }
            float SA = dA * scA, MA = mA * mnA, SB = dB * scB, MB = mB * mnB;
            // the MMA summed q * (x / s): times s (a power of two, exact) gives sum(q x)
            acc0 += SA * ((c0 + e0) * k0) - MA * sx0; acc1 += SA * ((c1 + e1) * k1) - MA * sx1;
            acc2 += SB * ((c2 + e2) * k0) - MB * sx0; acc3 += SB * ((c3 + e3) * k1) - MB * sx1;
        }
    }

    // ---- Q6_K (210 bytes a super-block of 256: ql[128] low nibbles, qh[64] high bit pairs, 16 int8 scales, f16 d; value = d * sc * (q - 32)) ----
    // 32 bits at an even byte offset (two words when it is not 4-aligned: a super-block is 2-byte aligned only)
    private static int WordAt(ArrayView1D<int, Stride1D.Dense> w, long byteOff)
    {
        long i = byteOff >> 2; int s = (int)(byteOff & 3) << 3;
        int lo = w[i];
        if (s == 0) return lo;
        int hi = w[i + 1];
        return (int)(((uint)lo >> s) | ((uint)hi << (32 - s)));
    }
    /// <summary>Words a staged Q6_K row takes in shared memory (53 used; 68 = 4 mod 32 keeps the MMA lanes' reads on distinct banks).</summary>
    public const int StageStride = 68;
    // 32 bits at an even byte offset of a staged row (base: the row's first word in st)
    private static int SWord(ArrayView<int> st, int b, int byteOff)
    {
        int i = b + (byteOff >> 2), s = (byteOff & 3) << 3;
        int lo = st[i];
        if (s == 0) return lo;
        return (int)(((uint)lo >> s) | ((uint)st[i + 1] << (32 - s)));
    }
    // two 6-bit values (bytes 0, 1 of ql at nibble shift ls, of qh at bit shift hs) minus 32, as an exact f16 pair: 1024 + q minus 1056
    private static uint Q6Pair(int ql, int qh, int ls, int hs)
    {
        uint l = (uint)ql >> ls, h = (uint)qh >> hs;
        uint packed = 0x64006400u | (l & 0xFu) | ((l << 8) & 0xF0000u) | ((h & 3u) << 4) | ((h << 12) & 0x300000u);
        CudaAsm.Emit("{ .reg .b32 ta, tb, td; mov.b32 ta, %1; mov.b32 tb, %2; sub.f16x2 td, ta, tb; mov.b32 %0, td; }", out uint r, packed, 0x64206420u);
        return r;
    }

    /// <summary>
    /// Q6_K, M &lt;= 8: <see cref="Q4KImpl"/>'s layout. A 16-value group (one int8 scale) is one k16 MMA step: group (half n, quarter r, sixteen is) holds
    /// values 128 n + 32 r + 16 is .. + 15 (llama.cpp's q1..q4 = r): ql bytes 64 n + 32 (r &amp; 1) + 16 is + l at nibble 4 (r &gt;&gt; 1), qh bytes 32 n + 16 is + l
    /// at bits 2 r, scale 8 n + is + 2 r. K permuted inside the group: lane t takes l = 4t..4t+3 (one ql int and one qh int), its pairs (2t, 2t + 1) the
    /// int's low two bytes and (2t + 8, 2t + 9) its high two; the B side reads the same values (hi / lo words 2t, 2t + 1 of the group).
    /// </summary>
    public static void Q6KImpl(ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<uint, Stride1D.Dense> hi, ArrayView1D<uint, Stride1D.Dense> lo, FV scl, FV output, int M, int K, int N)
    {
        int tid = Group.IdxX, nw = Group.DimX >> 5, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        int n0 = Grid.IdxX * Cols, rA = n0 + g, rB = n0 + g + 8;
        bool okA = rA < N, okB = rB < N;
        int nsb = K >> 8, nb = K >> 5;
        long rowB = (long)nsb * 210;
        float acc0 = 0f, acc1 = 0f, acc2 = 0f, acc3 = 0f;
        int tok0 = 2 * t, tok1 = 2 * t + 1;
        long xg = (long)g * (K >> 1) + 2 * t;                                // token g's hi / lo words, the lane's pair in a group
        // the warp's staging: 16 rows x StageStride words (a super-block's 210 bytes span 53 words; the stride is 4 mod 32 so the MMA lanes' reads,
        // row g word t + c, fall in 32 distinct banks)
        var st = SharedMemory.Allocate<int>(MaxWarps * Cols * StageStride);
        int wbase = warp * Cols * StageStride, bA = wbase + g * StageStride, bB = wbase + (g + 8) * StageStride;
        long wLast = w.Length - 1;
        for (int sb = warp; sb < nsb; sb += nw)
        {
            // stage the 16 rows' super-blocks, a row at a time with all 32 lanes on consecutive words (coalesced), then the lanes read their words from
            // shared memory: read straight from global, each lane's words were 4-byte pieces of 8 rows a load (half of each sector used, half the words
            // split over two): MEASURED 170 GB/s against the one-row kernel's 400+
            Warp.Barrier();                                                   // the previous super-block's reads are done
            for (int rr = 0; rr < Cols; rr++)
            {
                if (n0 + rr < N)
                {
                    long w0 = ((n0 + rr) * rowB + sb * 210L) >> 2;
                    int sbase = wbase + rr * StageStride;
                    st[sbase + lane] = w[w0 + lane];
                    if (lane < 21) st[sbase + 32 + lane] = w[Math.Min(w0 + 32 + lane, wLast)];   // the last word can pass the view's end (210 = 2 mod 4)
                }
            }
            // (realigning the rows here instead, a second global load and a funnel shift a word so every read below is one aligned shared load, was SLOWER:
            // MEASURED down 12288 x 4096 at 4 rows 191 -> 249 us, the head 2098 -> 2829: the staging is the cost, not the reads. ncu at 191 us: DRAM 46 %,
            // SM 37 %, occupancy 33 % (38.9 KB of shared memory a group: 2 groups an SM), 59 % of stalls on shared-memory loads.)
            Warp.Barrier();
            int oA = (int)((rA * rowB + sb * 210L) & 3), oB = (int)((rB * rowB + sb * 210L) & 3);   // 0 or 2: the super-block's offset in its first word
            float dA = okA ? FusedDequantMatMul.HalfToFloat(SWord(st, bA, oA + 208) & 0xFFFF) : 0f;
            float dB = okB ? FusedDequantMatMul.HalfToFloat(SWord(st, bB, oB + 208) & 0xFFFF) : 0f;
            // the 16 scales of each row (four words, sign-extended per byte below)
            int sA0 = okA ? SWord(st, bA, oA + 192) : 0, sA1 = okA ? SWord(st, bA, oA + 196) : 0, sA2 = okA ? SWord(st, bA, oA + 200) : 0, sA3 = okA ? SWord(st, bA, oA + 204) : 0;
            int sB0 = okB ? SWord(st, bB, oB + 192) : 0, sB1 = okB ? SWord(st, bB, oB + 196) : 0, sB2 = okB ? SWord(st, bB, oB + 200) : 0, sB3 = okB ? SWord(st, bB, oB + 204) : 0;
            // per row: four qh words and eight ql words, one a (half n, sixteen is) quad and ql parity
            int h0o = 128 + 4 * t, l0o = 4 * t;
            int hA00 = okA ? SWord(st, bA, oA + h0o) : 0, hA01 = okA ? SWord(st, bA, oA + h0o + 16) : 0, hA10 = okA ? SWord(st, bA, oA + h0o + 32) : 0, hA11 = okA ? SWord(st, bA, oA + h0o + 48) : 0;
            int hB00 = okB ? SWord(st, bB, oB + h0o) : 0, hB01 = okB ? SWord(st, bB, oB + h0o + 16) : 0, hB10 = okB ? SWord(st, bB, oB + h0o + 32) : 0, hB11 = okB ? SWord(st, bB, oB + h0o + 48) : 0;
            // ql word of (n, is, parity p): 64 n + 32 p + 16 is
            int lA000 = okA ? SWord(st, bA, oA + l0o) : 0, lA001 = okA ? SWord(st, bA, oA + l0o + 32) : 0, lA010 = okA ? SWord(st, bA, oA + l0o + 16) : 0, lA011 = okA ? SWord(st, bA, oA + l0o + 48) : 0;
            int lA100 = okA ? SWord(st, bA, oA + l0o + 64) : 0, lA101 = okA ? SWord(st, bA, oA + l0o + 96) : 0, lA110 = okA ? SWord(st, bA, oA + l0o + 80) : 0, lA111 = okA ? SWord(st, bA, oA + l0o + 112) : 0;
            int lB000 = okB ? SWord(st, bB, oB + l0o) : 0, lB001 = okB ? SWord(st, bB, oB + l0o + 32) : 0, lB010 = okB ? SWord(st, bB, oB + l0o + 16) : 0, lB011 = okB ? SWord(st, bB, oB + l0o + 48) : 0;
            int lB100 = okB ? SWord(st, bB, oB + l0o + 64) : 0, lB101 = okB ? SWord(st, bB, oB + l0o + 96) : 0, lB110 = okB ? SWord(st, bB, oB + l0o + 80) : 0, lB111 = okB ? SWord(st, bB, oB + l0o + 112) : 0;
            long xs = xg + (long)sb * 128, bs = (long)sb * 8;
            Q6Quad(0, 0, hA00, hB00, lA000, lA001, lB000, lB001, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
            Q6Quad(0, 1, hA01, hB01, lA010, lA011, lB010, lB011, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
            Q6Quad(1, 0, hA10, hB10, lA100, lA101, lB100, lB101, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
            Q6Quad(1, 1, hA11, hB11, lA110, lA111, lB110, lB111, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
        }
        Store(output, acc0, acc1, acc2, acc3, tid, nw, warp, g, tok0, tok1, n0, M, N);
    }

    // one (half n, sixteen is) of a Q6_K super-block: its four groups r (ql parity r & 1, nibble r >> 1, qh bits 2r), each one k16 step x hi / lo
    private static void Q6Quad(int n, int is_, int hA, int hB, int lA0, int lA1, int lB0, int lB1, float dA, float dB,
        int sA0, int sA1, int sA2, int sA3, int sB0, int sB1, int sB2, int sB3, ArrayView1D<uint, Stride1D.Dense> hi, ArrayView1D<uint, Stride1D.Dense> lo, FV scl,
        long xs, long bs, int tok0, int tok1, int nb, ref float acc0, ref float acc1, ref float acc2, ref float acc3)
    {
        // the four groups as four calls with a literal r (not a loop): after inlining, the scale word, its byte shift and the nibble / bit shifts are
        // constants (a loop left them as per-group ternary chains and variable shifts: Q6_K has twice Q4_K's groups a value)
        Q6Group(n, is_, 0, hA, hB, lA0, lB0, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
        Q6Group(n, is_, 1, hA, hB, lA1, lB1, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
        Q6Group(n, is_, 2, hA, hB, lA0, lB0, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
        Q6Group(n, is_, 3, hA, hB, lA1, lB1, dA, dB, sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3, hi, lo, scl, xs, bs, tok0, tok1, nb, ref acc0, ref acc1, ref acc2, ref acc3);
    }

    // one 16-value group r of a Q6_K quad (lA / lB: the ql word of parity r & 1)
    private static void Q6Group(int n, int is_, int r, int hA, int hB, int lA, int lB, float dA, float dB,
        int sA0, int sA1, int sA2, int sA3, int sB0, int sB1, int sB2, int sB3, ArrayView1D<uint, Stride1D.Dense> hi, ArrayView1D<uint, Stride1D.Dense> lo, FV scl,
        long xs, long bs, int tok0, int tok1, int nb, ref float acc0, ref float acc1, ref float acc2, ref float acc3)
    {
        {
            int ls = (r >> 1) * 4, hs = 2 * r;
            uint a0 = Q6Pair(lA, hA, ls, hs), a1 = Q6Pair(lB, hB, ls, hs), a2 = Q6Pair(lA, hA, ls + 16, hs + 16), a3 = Q6Pair(lB, hB, ls + 16, hs + 16);
            long xi = xs + 64 * n + 16 * r + 8 * is_;
            uint h0 = hi[xi], h1 = hi[xi + 1], l0 = lo[xi], l1 = lo[xi + 1];
            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f, e0 = 0f, e1 = 0f, e2 = 0f, e3 = 0f;
            Mma(a0, a1, a2, a3, h0, h1, ref c0, ref c1, ref c2, ref c3);
            Mma(a0, a1, a2, a3, l0, l1, ref e0, ref e1, ref e2, ref e3);
            int si = 8 * n + is_ + 2 * r;                                     // the group's scale byte
            int wA = si < 4 ? sA0 : si < 8 ? sA1 : si < 12 ? sA2 : sA3, wB = si < 4 ? sB0 : si < 8 ? sB1 : si < 12 ? sB2 : sB3;
            int scA = (((wA >> ((si & 3) << 3)) & 0xFF) ^ 0x80) - 0x80, scB = (((wB >> ((si & 3) << 3)) & 0xFF) ^ 0x80) - 0x80;
            long bi = bs + 4 * n + r;                                         // the 32-value activation block (its power-of-two scale)
            float k0 = scl[tok0 * nb + bi], k1 = scl[tok1 * nb + bi];
            float SA = dA * scA, SB = dB * scB;
            acc0 += SA * ((c0 + e0) * k0); acc1 += SA * ((c1 + e1) * k1);
            acc2 += SB * ((c2 + e2) * k0); acc3 += SB * ((c3 + e3) * k1);
        }
    }

    // a group's results: one warp writes its sums; more add their partials in warp order (deterministic), the 128 (output, token) sums strided
    // over the group's threads
    internal static void Store(FV output, float acc0, float acc1, float acc2, float acc3, int tid, int nw, int warp, int g, int tok0, int tok1, int n0, int M, int N)
    {
        if (nw == 1)
        {
            int nA = n0 + g, nB = n0 + g + 8;
            if (nA < N) { if (tok0 < M) output[(long)tok0 * N + nA] = acc0; if (tok1 < M) output[(long)tok1 * N + nA] = acc1; }
            if (nB < N) { if (tok0 < M) output[(long)tok0 * N + nB] = acc2; if (tok1 < M) output[(long)tok1 * N + nB] = acc3; }
            return;
        }
        var sh = SharedMemory.Allocate<float>(MaxWarps * Cols * 8);
        int wb = warp * Cols * 8;
        sh[wb + g * 8 + tok0] = acc0; sh[wb + g * 8 + tok1] = acc1;
        sh[wb + (g + 8) * 8 + tok0] = acc2; sh[wb + (g + 8) * 8 + tok1] = acc3;
        Group.Barrier();
        for (int e = tid; e < Cols * 8; e += nw * 32)
        {
            int o = e >> 3, m = e & 7, n = n0 + o;
            if (m < M && n < N)
            {
                float s = 0f;
                for (int k = 0; k < nw; k++) s += sh[k * Cols * 8 + e];
                output[(long)m * N + n] = s;
            }
        }
    }

    /// <summary>
    /// Q6_K's K split: the most warps (its 4-byte, often unaligned word loads leave a warp latency-bound, so more warps in flight win on every shape;
    /// MEASURED RTX 4070, M = 4, warps 1 / 2 / 4 / 8: head 4096 x 151936 3627 / 3531 / 2859 / 1985 us, down 12288 x 4096 453 / 318 / 259 / 240, v 4096 x 1024
    /// 78 / 44 / 26 / 21).
    /// </summary>
    public static int WarpsForQ6(int K) => ForceWarps > 0 ? Math.Min(Math.Min(MaxWarps, K >> 8), ForceWarps) : Math.Max(1, Math.Min(MaxWarps, K >> 8));

    /// <summary>Warps a group for N outputs (the K split): enough warps in the grid to fill the GPU, at most one a super-block.</summary>
    public static int WarpsFor(int N, int K)
    {
        int tiles = (N + Cols - 1) / Cols, nsb = K >> 8;
        if (ForceWarps > 0) return Math.Min(Math.Min(MaxWarps, nsb), ForceWarps);
        int nw = (TargetWarps + tiles - 1) / tiles;
        return Math.Max(1, Math.Min(Math.Min(MaxWarps, nsb), nw));
    }
}
