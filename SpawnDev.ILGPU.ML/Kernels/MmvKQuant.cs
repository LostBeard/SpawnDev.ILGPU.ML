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
        if (nw == 1)
        {
            // one warp a group: no reduction
            int nA = n0 + g, nB = n0 + g + 8;
            if (nA < N) { if (tok0 < M) output[(long)tok0 * N + nA] = acc0; if (tok1 < M) output[(long)tok1 * N + nA] = acc1; }
            if (nB < N) { if (tok0 < M) output[(long)tok0 * N + nB] = acc2; if (tok1 < M) output[(long)tok1 * N + nB] = acc3; }
            return;
        }
        // the warps' partials, added in warp order (deterministic): sh[warp][output 0..15][token 0..7]
        var sh = SharedMemory.Allocate<float>(MaxWarps * Cols * 8);
        int wb = warp * Cols * 8;
        sh[wb + g * 8 + tok0] = acc0; sh[wb + g * 8 + tok1] = acc1;
        sh[wb + (g + 8) * 8 + tok0] = acc2; sh[wb + (g + 8) * 8 + tok1] = acc3;
        Group.Barrier();
        // the 128 (output, token) sums, strided over the group's threads (2 or 3 warps are fewer than 128: a single pass left outputs 8..15 of every
        // tile unwritten, which only qwen3:8b's gate|up shape reached - its grid takes 2 warps a group)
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

    /// <summary>Warps a group for N outputs (the K split): enough warps in the grid to fill the GPU, at most one a super-block.</summary>
    public static int WarpsFor(int N, int K)
    {
        int tiles = (N + Cols - 1) / Cols, nsb = K >> 8;
        if (ForceWarps > 0) return Math.Min(Math.Min(MaxWarps, nsb), ForceWarps);
        int nw = (TargetWarps + tiles - 1) / tiles;
        return Math.Max(1, Math.Min(Math.Min(MaxWarps, nsb), nw));
    }
}
