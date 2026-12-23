using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

// The GGUF weight types IQ3_XXS, IQ3_S and IQ4_XS (layouts: GGUF.IQBlocks): nearly all experts of Qwen4-35B-A3B UD-Q2_K_XL (gate and up IQ3_XXS, down IQ3_S or IQ4_XS), 1.37 MB an expert instead of Q4_K_XL's 2.2,
// so a pool holds more of them. They stay as they are on the device: four weights of an IQ3 type are one entry of a code book, a word with a byte a weight. IQ4_XS needs no table (Level).
// These types have no TypeCode and no part in DecodeOf: every kernel that decodes through a runtime code would carry their table and grow by them. They have kernels of their own here, for every route.
public partial class FusedDequantMatMul
{
    /// <summary>The types whose kernels are in this file.</summary>
    internal static bool IsIQ(GGMLType type) => IQBlocks.BlockBytes(type) > 0;

    /// <summary>A/B: where the kernels of a group read the code book from: true = a copy in the group's shared memory, false = the buffer (env GGUF_IQ_TABLE_SHARED=1 / 0).</summary>
    public static bool? IQTableShared = Environment.GetEnvironmentVariable("GGUF_IQ_TABLE_SHARED") is { } shared ? shared != "0" : null;
    private bool TableShared => IQTableShared ?? false;

    private MemoryBuffer1D<int, Stride1D.Dense>? _iqTable;
    /// <summary>The code book of <paramref name="type"/> on the device, a byte a weight. Both lie in one buffer; the second begins at a multiple of 256 bytes, as WebGPU wants it.</summary>
    internal IV IQTable(GGMLType type)
    {
        _iqTable ??= _accelerator.Allocate1D(IQTables.Words());
        return type == GGMLType.IQ3_S ? _iqTable.View.SubView(IQTables.Grid3XXS.Length, IQTables.Grid3S.Length) : _iqTable.View.SubView(0, IQTables.Grid3XXS.Length);
    }

    // ---- the formats ----

    /// <summary>A block is 256 weights: 8 parts of 32 with a scale each, 64 quads of 4. <c>b</c> is the byte a block begins at (even), t the type's code book.</summary>
    internal interface IIQ
    {
        /// <summary>Bytes of a block.</summary>
        static abstract int Bytes();
        /// <summary>The sum over a part's 32 weights of weight * x.</summary>
        static abstract float Part(IV w, IV t, int b, int part, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7);
        /// <summary>The weights 4 q .. 4 q + 3 of the block.</summary>
        static abstract F4 Quad(IV w, IV t, int b, int q);
        /// <summary>Entries of the code book; 0 = none.</summary>
        static abstract int Entries();
    }

    private static int U8(IV w, int at) => (w[at >> 2] >> ((at & 3) << 3)) & 0xFF;
    // a word that begins in the middle of one when half is set; the word behind it is read only then, so nothing past the end is
    private static int Joined(int low, int high, bool half) { int both = (int)((uint)low >> 16) | (high << 16); return half ? both : low; }
    // the sizes of four weights (a byte each, 1..62) with the signs of four bits, set = minus: a byte becomes 256 - size, which carries into no other
    private static int Signed(int sizes, int signs) { int minus = (signs * 0x00204081) & 0x01010101; return (sizes ^ (minus * 255)) + minus; }
    private static float Dot(int q, F4 x) => x.A * ((q << 24) >> 24) + x.B * ((q << 16) >> 24) + x.C * ((q << 8) >> 24) + x.D * (q >> 24);
    private static F4 Scaled(int q, float scale) => new() { A = scale * ((q << 24) >> 24), B = scale * ((q << 16) >> 24), C = scale * ((q << 8) >> 24), D = scale * (q >> 24) };
    // IQ3_XXS: the eighth sign of 8 weights is not stored, it makes the number of minus signs even: 7 bits -> the signs of weights 4..7
    private static int UpperSigns(int seven) { int f = seven ^ (seven >> 4); return (seven >> 4) | (((0x6996 >> (f & 15)) & 1) << 3); }

    internal struct Iq3Xxs : IIQ
    {
        public static int Bytes() => 98;
        public static int Entries() => 256;
        private static float Scale(int d, int word) => HalfBits(d) * (0.25f + 0.5f * (int)((uint)word >> 28));
        public static float Part(IV w, IV t, int b, int part, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = (b + 2 + 8 * part) >> 2, j = (b + 66 + 4 * part) >> 2, next = ((b + 2) >> 1) & 1; bool half = next != 0;      // both begin at the same half of a word
            int middle = w[i + 1], e0 = Joined(w[i], middle, half), e1 = Joined(middle, w[i + 1 + next], half), word = Joined(w[j], w[j + next], half);
            int s0 = word & 127, s1 = (word >> 7) & 127, s2 = (word >> 14) & 127, s3 = (word >> 21) & 127;
            float sum = Dot(Signed(t[e0 & 255], s0 & 15), x0) + Dot(Signed(t[(e0 >> 8) & 255], UpperSigns(s0)), x1) + Dot(Signed(t[(e0 >> 16) & 255], s1 & 15), x2) + Dot(Signed(t[(e0 >> 24) & 255], UpperSigns(s1)), x3)
                      + Dot(Signed(t[e1 & 255], s2 & 15), x4) + Dot(Signed(t[(e1 >> 8) & 255], UpperSigns(s2)), x5) + Dot(Signed(t[(e1 >> 16) & 255], s3 & 15), x6) + Dot(Signed(t[(e1 >> 24) & 255], UpperSigns(s3)), x7);
            return Scale(ReadU16(w, b), word) * sum;
        }
        public static F4 Quad(IV w, IV t, int b, int q)
        {
            int j = (b + 66 + 4 * (q >> 3)) >> 2, next = ((b + 2) >> 1) & 1, word = Joined(w[j], w[j + next], next != 0), seven = (word >> (7 * ((q >> 1) & 3))) & 127;
            int signs = (q & 1) == 0 ? seven & 15 : UpperSigns(seven);
            return Scaled(Signed(t[U8(w, b + 2 + q)], signs), Scale(ReadU16(w, b), word));
        }
    }

    internal struct Iq3S : IIQ
    {
        public static int Bytes() => 110;
        public static int Entries() => 512;
        private static float Scale(IV w, int b, int part) => HalfBits(ReadU16(w, b)) * (1 + 2 * ((U8(w, b + 106 + (part >> 1)) >> ((part & 1) << 2)) & 15));
        public static float Part(IV w, IV t, int b, int part, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = (b + 2 + 8 * part) >> 2, j = (b + 74 + 4 * part) >> 2, next = ((b + 2) >> 1) & 1; bool half = next != 0;
            int middle = w[i + 1], e0 = Joined(w[i], middle, half), e1 = Joined(middle, w[i + 1 + next], half), s = Joined(w[j], w[j + next], half), ninth = U8(w, b + 66 + part) << 8;
            float sum = Dot(Signed(t[(e0 & 255) | (ninth & 256)], s & 15), x0) + Dot(Signed(t[((e0 >> 8) & 255) | ((ninth >> 1) & 256)], (s >> 4) & 15), x1)
                      + Dot(Signed(t[((e0 >> 16) & 255) | ((ninth >> 2) & 256)], (s >> 8) & 15), x2) + Dot(Signed(t[((e0 >> 24) & 255) | ((ninth >> 3) & 256)], (s >> 12) & 15), x3)
                      + Dot(Signed(t[(e1 & 255) | ((ninth >> 4) & 256)], (s >> 16) & 15), x4) + Dot(Signed(t[((e1 >> 8) & 255) | ((ninth >> 5) & 256)], (s >> 20) & 15), x5)
                      + Dot(Signed(t[((e1 >> 16) & 255) | ((ninth >> 6) & 256)], (s >> 24) & 15), x6) + Dot(Signed(t[((e1 >> 24) & 255) | ((ninth >> 7) & 256)], (s >> 28) & 15), x7);
            return Scale(w, b, part) * sum;
        }
        public static F4 Quad(IV w, IV t, int b, int q)
        {
            int part = q >> 3, entry = U8(w, b + 2 + q) | (((U8(w, b + 66 + part) >> (q & 7)) & 1) << 8), signs = (U8(w, b + 74 + (q >> 1)) >> ((q & 1) << 2)) & 15;
            return Scaled(Signed(t[entry], signs), Scale(w, b, part));
        }
    }

    /// <summary>
    /// ggml's level for a 4-bit index (<c>kvalues_iq4nl</c>, <see cref="IQ4NLValue"/>) without a table: a polynomial that is never further than 0.434 from the level, rounded. fp32 moves it by less than 0.0001, fused or not.
    /// </summary>
    internal static float Level(int index)
    {
        float q = index;
        return MathF.Floor((((0.00158604f * q + 0.0310864f) * q - 1.37193f) * q + 24.1738f) * q - 126.067f);       // -126.567 + 0.5
    }

    internal struct Iq4Xs : IIQ
    {
        public static int Bytes() => 136;             // whole words, so every field begins at one
        public static int Entries() => 0;
        private static float Scale(IV w, int i, int part)
        {
            int first = w[i], low = w[i + 1];
            return HalfBits(first & 0xFFFF) * ((((low >> (4 * part)) & 15) | (((first >> (16 + 2 * part)) & 3) << 4)) - 32);
        }
        private static float Dot4(int c, int shift, F4 x) => x.A * Level((c >> shift) & 15) + x.B * Level((c >> (shift + 8)) & 15) + x.C * Level((c >> (shift + 16)) & 15) + x.D * Level((c >> (shift + 24)) & 15);
        public static float Part(IV w, IV t, int b, int part, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = b >> 2, at = i + 2 + 4 * part, c0 = w[at], c1 = w[at + 1], c2 = w[at + 2], c3 = w[at + 3];
            float sum = Dot4(c0, 0, x0) + Dot4(c1, 0, x1) + Dot4(c2, 0, x2) + Dot4(c3, 0, x3) + Dot4(c0, 4, x4) + Dot4(c1, 4, x5) + Dot4(c2, 4, x6) + Dot4(c3, 4, x7);
            return Scale(w, i, part) * sum;
        }
        public static F4 Quad(IV w, IV t, int b, int q)
        {
            int i = b >> 2, part = q >> 3, c = w[i + 2 + 4 * part + (q & 3)] >> (q & 4); float scale = Scale(w, i, part);         // quads 0..3 of a part: the low nibbles, 4..7 the high ones
            return new F4 { A = scale * Level(c & 15), B = scale * Level((c >> 8) & 15), C = scale * Level((c >> 16) & 15), D = scale * Level((c >> 24) & 15) };
        }
    }

    // ---- where a group reads the code book ----

    private interface IBook { static abstract IV Of(IV t, int entries, int threads); }
    private struct InBuffer : IBook { public static IV Of(IV t, int entries, int threads) => t; }
    private struct InGroup : IBook
    {
        public static IV Of(IV t, int entries, int threads)
        {
            var own = SharedMemory.Allocate<int>(512);
            for (int i = Group.IdxX; i < entries; i += threads) own[i] = t[i];
            Group.Barrier();
            return own;
        }
    }

    // ---- a unit is a part: 32 inputs against the same part of four rows ----

    private static F4 Rows4<T>(ArrayView<F4> x4, int x, IV w, IV t, int b, int rowB, int part) where T : struct, IIQ
    {
        var x0 = x4.AsAligned16()[x]; var x1 = x4.AsAligned16()[x + 1]; var x2 = x4.AsAligned16()[x + 2]; var x3 = x4.AsAligned16()[x + 3];
        var x5 = x4.AsAligned16()[x + 5]; var x6 = x4.AsAligned16()[x + 6]; var x7 = x4.AsAligned16()[x + 7]; var xm = x4.AsAligned16()[x + 4];
        return new F4
        {
            A = T.Part(w, t, b, part, x0, x1, x2, x3, xm, x5, x6, x7), B = T.Part(w, t, b + rowB, part, x0, x1, x2, x3, xm, x5, x6, x7),
            C = T.Part(w, t, b + 2 * rowB, part, x0, x1, x2, x3, xm, x5, x6, x7), D = T.Part(w, t, b + 3 * rowB, part, x0, x1, x2, x3, xm, x5, x6, x7),
        };
    }

    // one lane's share of the rows n0 .. n0 + 3 of the matrix w, times the row of x at float4 index x
    private static F4 LaneRowsIQ<T>(ArrayView<F4> x4, int x, IV w, IV t, int K, int n0, int lane, int lanes) where T : struct, IIQ
    {
        int parts = K >> 5, rowB = (K >> 8) * T.Bytes(); float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = lane; u < parts; u += lanes)
        {
            var s = Rows4<T>(x4, x + 8 * u, w, t, n0 * rowB + (u >> 3) * T.Bytes(), rowB, u & 7);
            a += s.A; b += s.B; c += s.C; d += s.D;
        }
        return new F4 { A = a, B = b, C = c, D = d };
    }
    // an expert's own matrix: byte offsets inside one fit an int, in the whole pool they do not
    private static IV MatrixAt<T>(IV pool, int at, int K, int N) where T : struct, IIQ =>
        pool.SubView((long)at * (ExpertUnit / 4), ((long)N * ((K >> 8) * T.Bytes()) + 3) / 4);         // rows of an odd number of 98- or 110-byte blocks may end inside a word

    // ---- experts: ExpertsGateUp and ExpertsDown (FusedDequantMatMul.Experts.cs) ----

    private static void IqGateUpImpl<T, TBook>(ArrayView<F4> x4, IV gate, IV up, IV table, IV plan,
        FV act, int P, int K, int N, int silu, float alpha, float limit) where T : struct, IIQ where TBook : struct, IBook
    {
        int tid = Group.IdxX, lane = tid & 31, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, x = plan[2 * P + p] * (K >> 2);
        var t = TBook.Of(table, T.Entries(), ExpertGateUpThreads);
        F4 s;
        if (tid < 32) s = LaneRowsIQ<T>(x4, x, MatrixAt<T>(gate, plan[p], K, N), t, K, n0, lane, 32); else s = LaneRowsIQ<T>(x4, x, MatrixAt<T>(up, plan[P + p], K, N), t, K, n0, lane, 32);
        ActOfGroup(s, act, p * N + n0, silu, alpha, limit);
    }
    private static void IqGateUpOneImpl<T, TBook>(ArrayView<F4> x4, IV w, IV table, IV plan,
        FV act, int P, int K, int N, int silu, float alpha, float limit) where T : struct, IIQ where TBook : struct, IBook
    {
        int tid = Group.IdxX, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, x = plan[2 * P + p] * (K >> 2);
        var t = TBook.Of(table, T.Entries(), ExpertGateUpThreads);
        ActOfGroup(LaneRowsIQ<T>(x4, x, MatrixAt<T>(w, plan[(tid >> 5) * P + p], K, N), t, K, n0, tid & 31, 32), act, p * N + n0, silu, alpha, limit);
    }
    private static void IqDownImpl<T, TBook>(ArrayView<F4> x4, IV w, IV table, IV plan, FV output,
        int tokens, int E, int K, int N, int threads) where T : struct, IIQ where TBook : struct, IBook
    {
        int n0 = Grid.IdxX / tokens * 4, token = Grid.IdxX % tokens, P = tokens * E, row = K >> 5, rowB = (K >> 8) * T.Bytes(); float a = 0f, b = 0f, c = 0f, d = 0f;
        var t = TBook.Of(table, T.Entries(), threads);
        for (int u = Group.IdxX; u < E * row; u += threads)
        {
            int e = u / row, v = u - e * row, p = token * E + e; float we = Interop.IntAsFloat((uint)plan[P + p]);
            var s = Rows4<T>(x4, plan[2 * P + p] * (K >> 2) + 8 * v, MatrixAt<T>(w, plan[p], K, N), t, n0 * rowB + (v >> 3) * T.Bytes(), rowB, v & 7);
            a += we * s.A; b += we * s.B; c += we * s.C; d += we * s.D;
        }
        SumOfGroup(new F4 { A = a, B = b, C = c, D = d }, output, token * N + n0, threads);
    }

    // kernels by type and by where the code book is
    private static int IqSlot(GGMLType type, bool shared) => (type == GGMLType.IQ3_XXS ? 0 : type == GGMLType.IQ3_S ? 1 : 2) + (shared ? 3 : 0);
    private readonly Action<KernelConfig, ArrayView<F4>, IV, IV, IV, IV, FV,
        int, int, int, int, float, float>?[] _iqGateUp = new Action<KernelConfig, ArrayView<F4>, IV, IV, IV, IV,
        FV, int, int, int, int, float, float>?[6];
    private readonly Action<KernelConfig, ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, float, float>?[]
        _iqGateUpOne = new Action<KernelConfig, ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, float, float>?[6];
    private readonly Action<KernelConfig, ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, int>?[]
        _iqDown = new Action<KernelConfig, ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, int>?[6];

    private void IqGateUp(KernelConfig config, ArrayView<F4> x4, IV gate, IV? up, IV plan, FV act,
        int pairs, int K, int N, GGMLType type, int silu, float alpha, float limit)
    {
        bool shared = TableShared && type != GGMLType.IQ4_XS; int slot = IqSlot(type, shared);
        if (up is { } u)
        {
            _iqGateUp[slot] ??= _accelerator.LoadStreamKernel<ArrayView<F4>, IV, IV, IV, IV,
                FV, int, int, int, int, float, float>(slot switch
                {
                    0 => IqGateUpImpl<Iq3Xxs, InBuffer>, 1 => IqGateUpImpl<Iq3S, InBuffer>, 2 => IqGateUpImpl<Iq4Xs, InBuffer>, 3 => IqGateUpImpl<Iq3Xxs, InGroup>, _ => IqGateUpImpl<Iq3S, InGroup>,
                });
            _iqGateUp[slot]!(config, x4, gate, u, IQTable(type), plan, act, pairs, K, N, silu, alpha, limit);
            return;
        }
        _iqGateUpOne[slot] ??= _accelerator.LoadStreamKernel<ArrayView<F4>, IV, IV, IV, FV,
            int, int, int, int, float, float>(slot switch
            {
                0 => IqGateUpOneImpl<Iq3Xxs, InBuffer>, 1 => IqGateUpOneImpl<Iq3S, InBuffer>, 2 => IqGateUpOneImpl<Iq4Xs, InBuffer>, 3 => IqGateUpOneImpl<Iq3Xxs, InGroup>, _ => IqGateUpOneImpl<Iq3S, InGroup>,
            });
        _iqGateUpOne[slot]!(config, x4, gate, IQTable(type), plan, act, pairs, K, N, silu, alpha, limit);
    }

    private void IqDown(KernelConfig config, ArrayView<F4> x4, IV down, IV plan, FV output, int tokens, int experts, int K, int N,
        GGMLType type, int threads)
    {
        bool shared = TableShared && type != GGMLType.IQ4_XS; int slot = IqSlot(type, shared);
        _iqDown[slot] ??= _accelerator.LoadStreamKernel<ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, int>(
            slot switch { 0 => IqDownImpl<Iq3Xxs, InBuffer>, 1 => IqDownImpl<Iq3S, InBuffer>, 2 => IqDownImpl<Iq4Xs, InBuffer>, 3 => IqDownImpl<Iq3Xxs, InGroup>, _ => IqDownImpl<Iq3S, InGroup> });
        _iqDown[slot]!(config, x4, down, IQTable(type), plan, output, tokens, experts, K, N, threads);
    }

    // ---- one matrix, any number of rows: Forward and ForwardRows ----

    // group -> four outputs of row m; the next group has the same matrix rows and the next row of x, so a row's outputs have the same bits however many rows there are
    private static void IqRowsImpl<T, TBook>(ArrayView<F4> x4, IV w, IV table, FV output, int M, int K, int N) where T : struct, IIQ where TBook : struct, IBook
    {
        int tid = Group.IdxX, n0 = Grid.IdxX / M * 4, m = Grid.IdxX % M;
        var t = TBook.Of(table, T.Entries(), IqRowThreads);
        var s = LaneRowsIQ<T>(x4, m * (K >> 2), w, t, K, n0, tid, IqRowThreads);
        var sh = SharedMemory.Allocate<float>(IqRowThreads * 4);
        sh[4 * tid] = s.A; sh[4 * tid + 1] = s.B; sh[4 * tid + 2] = s.C; sh[4 * tid + 3] = s.D;
        Group.Barrier();
        if (tid < 4)
        {
            float o = 0f;
            for (int i = 0; i < IqRowThreads; i++) o += sh[4 * i + tid];
            output[m * N + n0 + tid] = o;
        }
    }
    private const int IqRowThreads = 64;

    // TiledExpertRowsImpl (FusedDequantMatMul.ExpertRows.cs) for these types: 256 threads stage 16 values of 64 rows, and a thread decodes one quad, one entry of the code book, instead of four single weights
    private static void IqTiledImpl<T>(FV input, IV weights, IV t, FV output, IV plan, int posAt, int tiles, int K, int N) where T : struct, IIQ
    {
        int g = Grid.IdxX, tid = Group.IdxX, tileCol = g / tiles, tile = g - tileCol * tiles, n0 = tileCol * TgN;
        int m0 = plan[ExpertTileInts * tile + 3], M = m0 + plan[ExpertTileInts * tile + 4];        // the tile's rows are [m0, M)
        int rowB = (K >> 8) * T.Bytes(); var w = MatrixAt<T>(weights, plan[ExpertTileInts * tile + posAt], K, N);
        var As = SharedMemory.Allocate<float>(TgK * TgM); var Ws = SharedMemory.Allocate<float>(TgK * TgN);             // [k][m], [k][n]
        int tm = (tid / 16) * 4, tn = (tid % 16) * 4, r = tid >> 2, quad = tid & 3, m = m0 + r, n = n0 + r;
        float c00 = 0f, c01 = 0f, c02 = 0f, c03 = 0f, c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f, c20 = 0f, c21 = 0f, c22 = 0f, c23 = 0f, c30 = 0f, c31 = 0f, c32 = 0f, c33 = 0f;
        for (int k0 = 0; k0 < K; k0 += TgK)
        {
            int k = k0 + 4 * quad, at = 4 * quad * TgM + r; long from = (long)m * K + k;
            F4 a = default, b = default;
            if (m < M) { a.A = input[from]; a.B = input[from + 1]; a.C = input[from + 2]; a.D = input[from + 3]; }
            if (n < N) b = T.Quad(w, t, n * rowB + (k >> 8) * T.Bytes(), (k & 255) >> 2);
            As[at] = a.A; As[at + TgM] = a.B; As[at + 2 * TgM] = a.C; As[at + 3 * TgM] = a.D;
            Ws[at] = b.A; Ws[at + TgN] = b.B; Ws[at + 2 * TgN] = b.C; Ws[at + 3 * TgN] = b.D;                         // TgN = TgM
            Group.Barrier();
            for (int kk = 0; kk < TgK; kk++)
            {
                float a0 = As[kk * TgM + tm], a1 = As[kk * TgM + tm + 1], a2 = As[kk * TgM + tm + 2], a3 = As[kk * TgM + tm + 3];
                float b0 = Ws[kk * TgN + tn], b1 = Ws[kk * TgN + tn + 1], b2 = Ws[kk * TgN + tn + 2], b3 = Ws[kk * TgN + tn + 3];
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

    // a thread an output, no shared memory: WebGL, Wasm, small groups, inputs that do not begin at a multiple of 16 bytes
    private static void IqEachImpl<T>(Index1D idx, FV input, IV w, IV t, FV output, int M, int K, int N) where T : struct, IIQ
    {
        int m = idx / N, n = idx % N, rowB = (K >> 8) * T.Bytes(), row = n * rowB, from = m * K; float sum = 0f;
        for (int q = 0; q < K >> 2; q++)
        {
            var v = T.Quad(w, t, row + (q >> 6) * T.Bytes(), q & 63); int k = from + 4 * q;
            sum += input[k] * v.A + input[k + 1] * v.B + input[k + 2] * v.C + input[k + 3] * v.D;
        }
        output[idx] = sum;
    }

    // WebGL, rows longer than WebGLSerialKMax: a thread adds up WebGLKChunk weights of one output (ChunkedWebGL)
    private static void IqPartialImpl<T>(Index1D idx, FV input, IV w, IV t, FV partials, int o0, int K, int N) where T : struct, IIQ
    {
        int parts = (K + WebGLKChunk - 1) / WebGLKChunk, o = o0 + idx / parts, q0 = idx % parts * (WebGLKChunk / 4), q1 = IntrinsicMath.Min(q0 + WebGLKChunk / 4, K >> 2);
        int row = (o % N) * ((K >> 8) * T.Bytes()), from = o / N * K; float sum = 0f;
        for (int q = q0; q < q1; q++)
        {
            var v = T.Quad(w, t, row + (q >> 6) * T.Bytes(), q & 63); int k = from + 4 * q;
            sum += input[k] * v.A + input[k + 1] * v.B + input[k + 2] * v.C + input[k + 3] * v.D;
        }
        partials[idx] = sum;
    }

    private readonly Action<Index1D, FV, IV, IV, FV, int, int, int>?[] _iqPartial = new Action<Index1D, FV, IV, IV, FV, int, int, int>?[3];
    private readonly Action<KernelConfig, ArrayView<F4>, IV, IV, FV, int, int, int>?[] _iqRows = new Action<KernelConfig, ArrayView<F4>, IV, IV, FV, int, int, int>?[6];
    private readonly Action<KernelConfig, FV, IV, IV, FV, IV, int, int, int, int>?[] _iqTiled = new Action<KernelConfig, FV, IV, IV, FV, IV, int, int, int, int>?[3];
    private readonly Action<Index1D, FV, IV, IV, FV, int, int, int>?[] _iqEach = new Action<Index1D, FV, IV, IV, FV, int, int, int>?[3];
    private readonly Dictionary<int, MemoryBuffer1D<int, Stride1D.Dense>> _iqPlans = new();          // the tiles of M rows of one matrix

    private bool IqTiles(int K) => EnableTiledGemm && K % 256 == 0 && _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && _accelerator.MaxGroupSize.X >= TgThreads;

    /// <summary><see cref="ForwardExpertRows"/> for the types of this file.</summary>
    private void IqExpertRows(FV input, IV weights, FV output, IV plan, int posAt, int tiles, int K, int N, GGMLType type)
    {
        int slot = IqSlot(type, false);
        _iqTiled[slot] ??= _accelerator.LoadStreamKernel<FV, IV, IV, FV, IV, int, int, int, int>(slot switch { 0 => IqTiledImpl<Iq3Xxs>, 1 => IqTiledImpl<Iq3S>, _ => IqTiledImpl<Iq4Xs> });
        _iqTiled[slot]!(new KernelConfig(tiles * ((N + TgN - 1) / TgN), TgThreads), input, weights, IQTable(type), output, plan, posAt, tiles, K, N);
        LastGemmKernel = $"experts-tiled-{type}";
    }

    /// <summary><see cref="Forward"/> and <see cref="ForwardRows"/> for the types of this file, [M, K] x [N][K]: a few rows on a kernel that shares each row out over a group, many in tiles, else a thread an output.</summary>
    private void IqForward(FV input, ArrayView1D<byte, Stride1D.Dense> weights, FV output, int M, int K, int N, GGMLType type)
    {
        var w = weights.Cast<byte, int>(); bool groups = _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
        if (groups && M <= RowsMax && N % 4 == 0 && !ForceGenericRows && _accelerator.MaxGroupSize.X >= IqRowThreads && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0)
        {
            bool shared = TableShared && type != GGMLType.IQ4_XS; int slot = IqSlot(type, shared);
            _iqRows[slot] ??= _accelerator.LoadStreamKernel<ArrayView<F4>, IV, IV, FV, int, int, int>(
                slot switch { 0 => IqRowsImpl<Iq3Xxs, InBuffer>, 1 => IqRowsImpl<Iq3S, InBuffer>, 2 => IqRowsImpl<Iq4Xs, InBuffer>, 3 => IqRowsImpl<Iq3Xxs, InGroup>, _ => IqRowsImpl<Iq3S, InGroup> });
            _iqRows[slot]!(new KernelConfig(M * (N / 4), IqRowThreads), input.SubView(0, (long)M * K).BaseView.Cast<F4>(), w, IQTable(type), output, M, K, N);
            LastRowsKernel = LastGemmKernel = "iq-rows";
            return;
        }
        if (M > 1 && IqTiles(K))
        {
            int tiles = (M + TgM - 1) / TgM;
            if (!_iqPlans.TryGetValue(M, out var plan))
                _iqPlans[M] = plan = _accelerator.Allocate1D(Enumerable.Range(0, tiles).SelectMany(i => new[] { 0, 0, 0, i * TgM, Math.Min(TgM, M - i * TgM) }).ToArray());
            IqExpertRows(input, w, output, plan.View, 0, tiles, K, N, type);
            LastGemmKernel = "iq-tiled";
            return;
        }
        int each = IqSlot(type, false);
        if (_accelerator.AcceleratorType == AcceleratorType.WebGL && K > WebGLSerialKMax)
        {
            var partial = _iqPartial[each] ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, IV, IV, FV, int, int, int>(each switch { 0 => IqPartialImpl<Iq3Xxs>, 1 => IqPartialImpl<Iq3S>, _ => IqPartialImpl<Iq4Xs> });
            var table = IQTable(type);
            ChunkedWebGL(output, M, K, N, (threads, partials, o0) => partial(threads, input, w, table, partials, o0, K, N));
            LastRowsKernel = LastGemmKernel;
            return;
        }
        _iqEach[each] ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, IV, IV, FV, int, int, int>(each switch { 0 => IqEachImpl<Iq3Xxs>, 1 => IqEachImpl<Iq3S>, _ => IqEachImpl<Iq4Xs> });
        _iqEach[each]!(M * N, input, w, IQTable(type), output, M, K, N);
        LastRowsKernel = LastGemmKernel = "iq-each";
    }
}
