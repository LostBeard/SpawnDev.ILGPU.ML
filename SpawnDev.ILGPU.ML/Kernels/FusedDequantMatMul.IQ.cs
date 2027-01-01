using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

// The GGUF weight types that are read four weights at a time (layouts: GGUF.IQBlocks), on every route. Here are the kernels and IQ3_XXS, IQ3_S and IQ4_XS, nearly all experts of Qwen4-35B-A3B UD-Q2_K_XL (gate and up IQ3_XXS,
// down IQ3_S or IQ4_XS): 1.37 MB an expert instead of Q4_K_XL's 2.2, so a pool holds more of them. The other types are in FusedDequantMatMul.Formats.cs. All stay as they are on the device: four weights of an IQ3 type are one
// entry of a code book, a word with a byte a weight. IQ4_XS needs no table (Level).
// These types have no TypeCode and no part in DecodeOf: every kernel that decodes through a runtime code would carry their table and grow by them. A new type needs an IIQ, a line in MethodsOf and its sizes in IQBlocks.
public partial class FusedDequantMatMul
{
    /// <summary>The types that run on the kernels of this file.</summary>
    internal static bool IsIQ(GGMLType type) => IQBlocks.BlockBytes(type) > 0;

    /// <summary>A/B: where the kernels of a group read the code book from: true = a copy in the group's shared memory, false = the buffer (env GGUF_IQ_TABLE_SHARED=1 / 0).</summary>
    public static bool? IQTableShared = Environment.GetEnvironmentVariable("GGUF_IQ_TABLE_SHARED") is { } shared ? shared != "0" : null;
    private static bool TableShared(GGMLType type) => type is GGMLType.IQ3_XXS or GGMLType.IQ3_S && (IQTableShared ?? false);

    private MemoryBuffer1D<int, Stride1D.Dense>? _iqTable;
    /// <summary>The code book of <paramref name="type"/> on the device. All lie in one buffer; each begins at a multiple of 256 bytes, as WebGPU wants it. A type without one gets the first: its kernels do not read it.</summary>
    internal IV IQTable(GGMLType type)
    {
        _iqTable ??= _accelerator.Allocate1D(IQTables.Words());
        var (start, count) = IQTables.Of(type); return _iqTable.View.SubView(start, count);
    }

    // ---- the formats ----

    /// <summary>A row's blocks lie one behind the other. It is read in parts of 32 weights (every block is one or more of them) or in quads of 4. <c>row</c> is the byte the row begins at (even), t the type's code book.</summary>
    internal interface IIQ : IQuads
    {
        /// <summary>The sum over the weights 32 u .. 32 u + 31 of the row of weight * x.</summary>
        static abstract float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7);
        /// <summary>Entries of the code book; 0 = none.</summary>
        static abstract int Entries();
    }
    /// <summary>A weight type whose row can be read four weights at a time; the K-quants are of this kind only.</summary>
    internal interface IQuads
    {
        /// <summary>Bytes of a row of K weights.</summary>
        static abstract int RowBytes(int K);
        /// <summary>The weights 4 q .. 4 q + 3 of the row.</summary>
        static abstract F4 Quad(IV w, IV t, int row, int q);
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
        public static int RowBytes(int K) => (K >> 8) * 98;
        public static int Entries() => 256;
        private static float Scale(int d, int word) => HalfBits(d) * (0.25f + 0.5f * (int)((uint)word >> 28));
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 98;
            int i = (b + 2 + 8 * part) >> 2, j = (b + 66 + 4 * part) >> 2, next = ((b + 2) >> 1) & 1; bool half = next != 0;      // both begin at the same half of a word
            int middle = w[i + 1], e0 = Joined(w[i], middle, half), e1 = Joined(middle, w[i + 1 + next], half), word = Joined(w[j], w[j + next], half);
            int s0 = word & 127, s1 = (word >> 7) & 127, s2 = (word >> 14) & 127, s3 = (word >> 21) & 127;
            float sum = Dot(Signed(t[e0 & 255], s0 & 15), x0) + Dot(Signed(t[(e0 >> 8) & 255], UpperSigns(s0)), x1) + Dot(Signed(t[(e0 >> 16) & 255], s1 & 15), x2) + Dot(Signed(t[(e0 >> 24) & 255], UpperSigns(s1)), x3)
                      + Dot(Signed(t[e1 & 255], s2 & 15), x4) + Dot(Signed(t[(e1 >> 8) & 255], UpperSigns(s2)), x5) + Dot(Signed(t[(e1 >> 16) & 255], s3 & 15), x6) + Dot(Signed(t[(e1 >> 24) & 255], UpperSigns(s3)), x7);
            return Scale(ReadU16(w, b), word) * sum;
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int b = row + (q >> 6) * 98; q &= 63;
            int j = (b + 66 + 4 * (q >> 3)) >> 2, next = ((b + 2) >> 1) & 1, word = Joined(w[j], w[j + next], next != 0), seven = (word >> (7 * ((q >> 1) & 3))) & 127;
            int signs = (q & 1) == 0 ? seven & 15 : UpperSigns(seven);
            return Scaled(Signed(t[U8(w, b + 2 + q)], signs), Scale(ReadU16(w, b), word));
        }
    }

    internal struct Iq3S : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 110;
        public static int Entries() => 512;
        private static float Scale(IV w, int b, int part) => HalfBits(ReadU16(w, b)) * (1 + 2 * ((U8(w, b + 106 + (part >> 1)) >> ((part & 1) << 2)) & 15));
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 110;
            int i = (b + 2 + 8 * part) >> 2, j = (b + 74 + 4 * part) >> 2, next = ((b + 2) >> 1) & 1; bool half = next != 0;
            int middle = w[i + 1], e0 = Joined(w[i], middle, half), e1 = Joined(middle, w[i + 1 + next], half), s = Joined(w[j], w[j + next], half), ninth = U8(w, b + 66 + part) << 8;
            float sum = Dot(Signed(t[(e0 & 255) | (ninth & 256)], s & 15), x0) + Dot(Signed(t[((e0 >> 8) & 255) | ((ninth >> 1) & 256)], (s >> 4) & 15), x1)
                      + Dot(Signed(t[((e0 >> 16) & 255) | ((ninth >> 2) & 256)], (s >> 8) & 15), x2) + Dot(Signed(t[((e0 >> 24) & 255) | ((ninth >> 3) & 256)], (s >> 12) & 15), x3)
                      + Dot(Signed(t[(e1 & 255) | ((ninth >> 4) & 256)], (s >> 16) & 15), x4) + Dot(Signed(t[((e1 >> 8) & 255) | ((ninth >> 5) & 256)], (s >> 20) & 15), x5)
                      + Dot(Signed(t[((e1 >> 16) & 255) | ((ninth >> 6) & 256)], (s >> 24) & 15), x6) + Dot(Signed(t[((e1 >> 24) & 255) | ((ninth >> 7) & 256)], (s >> 28) & 15), x7);
            return Scale(w, b, part) * sum;
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int b = row + (q >> 6) * 110; q &= 63;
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

    // the levels of four 4-bit indices, bits shift .. shift + 3 of each byte, times x
    private static float DotLevels(int c, int shift, F4 x) => x.A * Level((c >> shift) & 15) + x.B * Level((c >> (shift + 8)) & 15) + x.C * Level((c >> (shift + 16)) & 15) + x.D * Level((c >> (shift + 24)) & 15);

    internal struct Iq4Xs : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 136;             // whole words, so every field begins at one
        public static int Entries() => 0;
        private static float Scale(IV w, int i, int part)
        {
            int first = w[i], low = w[i + 1];
            return HalfBits(first & 0xFFFF) * ((((low >> (4 * part)) & 15) | (((first >> (16 + 2 * part)) & 3) << 4)) - 32);
        }
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 136;
            int i = b >> 2, at = i + 2 + 4 * part, c0 = w[at], c1 = w[at + 1], c2 = w[at + 2], c3 = w[at + 3];
            float sum = DotLevels(c0, 0, x0) + DotLevels(c1, 0, x1) + DotLevels(c2, 0, x2) + DotLevels(c3, 0, x3) + DotLevels(c0, 4, x4) + DotLevels(c1, 4, x5) + DotLevels(c2, 4, x6) + DotLevels(c3, 4, x7);
            return Scale(w, i, part) * sum;
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int b = row + (q >> 6) * 136; q &= 63;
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

    private static F4 Rows4<T>(ArrayView<F4> x4, int x, IV w, IV t, int row, int rowB, int u) where T : struct, IIQ
    {
        var x0 = x4.AsAligned16()[x]; var x1 = x4.AsAligned16()[x + 1]; var x2 = x4.AsAligned16()[x + 2]; var x3 = x4.AsAligned16()[x + 3];
        var x5 = x4.AsAligned16()[x + 5]; var x6 = x4.AsAligned16()[x + 6]; var x7 = x4.AsAligned16()[x + 7]; var xm = x4.AsAligned16()[x + 4];
        return new F4
        {
            A = T.Part(w, t, row, u, x0, x1, x2, x3, xm, x5, x6, x7), B = T.Part(w, t, row + rowB, u, x0, x1, x2, x3, xm, x5, x6, x7),
            C = T.Part(w, t, row + 2 * rowB, u, x0, x1, x2, x3, xm, x5, x6, x7), D = T.Part(w, t, row + 3 * rowB, u, x0, x1, x2, x3, xm, x5, x6, x7),
        };
    }

    // one lane's share of the rows n0 .. n0 + 3 of the matrix w, times the row of x at float4 index x
    private static F4 LaneRowsIQ<T>(ArrayView<F4> x4, int x, IV w, IV t, int K, int n0, int lane, int lanes) where T : struct, IIQ
    {
        int parts = K >> 5, rowB = T.RowBytes(K); float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = lane; u < parts; u += lanes)
        {
            var s = Rows4<T>(x4, x + 8 * u, w, t, n0 * rowB, rowB, u);
            a += s.A; b += s.B; c += s.C; d += s.D;
        }
        return new F4 { A = a, B = b, C = c, D = d };
    }
    // an expert's own matrix: byte offsets inside one fit an int, in the whole pool they do not
    internal static IV MatrixAt<T>(IV pool, int at, int K, int N) where T : struct, IQuads =>
        pool.SubView((long)at * (ExpertUnit / 4), ((long)N * T.RowBytes(K) + 3) / 4);         // rows of an odd number of 98- or 110-byte blocks may end inside a word

    // ---- experts: ExpertsGateUp and ExpertsDown (FusedDequantMatMul.Experts.cs) ----

    private static void IqGateUpImpl<T, TBook>(ArrayView<F4> x4, IV gate, IV up, IV table, IV plan,
        FV act, int P, int K, int N, int kind, float alpha, float limit) where T : struct, IIQ where TBook : struct, IBook
    {
        int tid = Group.IdxX, lane = tid & 31, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, x = plan[2 * P + p] * (K >> 2);
        var t = TBook.Of(table, T.Entries(), ExpertGateUpThreads);
        F4 s;
        if (tid < 32) s = LaneRowsIQ<T>(x4, x, MatrixAt<T>(gate, plan[p], K, N), t, K, n0, lane, 32); else s = LaneRowsIQ<T>(x4, x, MatrixAt<T>(up, plan[P + p], K, N), t, K, n0, lane, 32);
        ActOfGroup(s, act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }
    private static void IqGateUpOneImpl<T, TBook>(ArrayView<F4> x4, IV w, IV table, IV plan,
        FV act, int P, int K, int N, int kind, float alpha, float limit) where T : struct, IIQ where TBook : struct, IBook
    {
        int tid = Group.IdxX, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, x = plan[2 * P + p] * (K >> 2);
        var t = TBook.Of(table, T.Entries(), ExpertGateUpThreads);
        ActOfGroup(LaneRowsIQ<T>(x4, x, MatrixAt<T>(w, plan[(tid >> 5) * P + p], K, N), t, K, n0, tid & 31, 32), act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }
    private static void IqDownImpl<T, TBook>(ArrayView<F4> x4, IV w, IV table, IV plan, FV output,
        int tokens, int E, int K, int N, int threads) where T : struct, IIQ where TBook : struct, IBook
    {
        int n0 = Grid.IdxX / tokens * 4, token = Grid.IdxX % tokens, P = tokens * E, row = K >> 5, rowB = T.RowBytes(K); float a = 0f, b = 0f, c = 0f, d = 0f;
        var t = TBook.Of(table, T.Entries(), threads);
        for (int u = Group.IdxX; u < E * row; u += threads)
        {
            int e = u / row, v = u - e * row, p = token * E + e; float we = Interop.IntAsFloat((uint)plan[P + p]);
            var s = Rows4<T>(x4, plan[2 * P + p] * (K >> 2) + 8 * v, MatrixAt<T>(w, plan[p], K, N), t, n0 * rowB, rowB, v);
            a += we * s.A; b += we * s.B; c += we * s.C; d += we * s.D;
        }
        SumOfGroup(new F4 { A = a, B = b, C = c, D = d }, output, token * N + n0, threads);
    }

    /// <summary>The kernels of a type, as methods.</summary>
    private sealed record IqMethods(Action<ArrayView<F4>, IV, IV, IV, IV, FV, int, int, int, int, float, float> GateUp, Action<ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, float, float> GateUpOne,
        Action<ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, int> Down, Action<ArrayView<F4>, IV, IV, FV, int, int, int> Rows, Action<FV, IV, IV, FV, IV, int, int, int, int> Tiled,
        Action<Index1D, FV, IV, IV, FV, int, int, int> Each, Action<Index1D, FV, IV, IV, FV, int, int, int> Partial, Action<Index1D, IV, IV, FV, FV, int, int, int> Gather, Action<Index1D, IV, IV, IV, FV, int> TableRows,
        Action<Index1D, IV, IV, ArrayView<uint>, int> AsF16,
        Action<ArrayView<F4>, IV, IV, FV, ArrayView<int>, int, int, int, int> Cores, Action<ArrayView<F4>, IV, IV, FV, ArrayView<int>, int, int, int, int> CoresTuring, QuadTiles Tiles)
    {
        public static IqMethods Of<T, TBook>() where T : struct, IIQ where TBook : struct, IBook => new(IqGateUpImpl<T, TBook>, IqGateUpOneImpl<T, TBook>, IqDownImpl<T, TBook>, IqRowsImpl<T, TBook>, IqTiledImpl<T>,
            IqEachImpl<T>, IqPartialImpl<T>, FusedDequantGather.GatherIQImpl<T>, FusedDequantGather.IQRowsImpl<T>, AsF16Impl<T>, MmaKQuantGemm.PartsExperts<T, ByQuads<T>>, MmaKQuantGemm.PartsSm75Experts<T, ByQuadsSm75<T>>, QuadTiles.Of<T>());
    }
    private static IqMethods MethodsOf(GGMLType type, bool shared = false) => type switch
    {
        GGMLType.IQ3_XXS => shared ? IqMethods.Of<Iq3Xxs, InGroup>() : IqMethods.Of<Iq3Xxs, InBuffer>(), GGMLType.IQ3_S => shared ? IqMethods.Of<Iq3S, InGroup>() : IqMethods.Of<Iq3S, InBuffer>(),
        GGMLType.IQ4_XS => IqMethods.Of<Iq4Xs, InBuffer>(), GGMLType.Q2_K => IqMethods.Of<Q2K, InBuffer>(), GGMLType.Q3_K => IqMethods.Of<Q3K, InBuffer>(), GGMLType.IQ2_XXS => IqMethods.Of<Iq2Xxs, InBuffer>(),
        GGMLType.IQ2_XS => IqMethods.Of<Iq2Xs, InBuffer>(), GGMLType.IQ2_S => IqMethods.Of<Iq2S, InBuffer>(), GGMLType.IQ1_S => IqMethods.Of<Iq1S, InBuffer>(), GGMLType.IQ1_M => IqMethods.Of<Iq1M, InBuffer>(),
        GGMLType.TQ1_0 => IqMethods.Of<Tq1, InBuffer>(), GGMLType.PTQ1_0 => IqMethods.Of<Ptq1, InBuffer>(), GGMLType.TQ2_0 => IqMethods.Of<Tq2, InBuffer>(), GGMLType.Q2_0 => IqMethods.Of<Q20, InBuffer>(),
        GGMLType.Q1_0 => IqMethods.Of<Q10, InBuffer>(), GGMLType.NVFP4 => IqMethods.Of<Nvfp4, InBuffer>(), GGMLType.Q5_1 => IqMethods.Of<Q51, InBuffer>(), GGMLType.F8_E4M3 => IqMethods.Of<F8, InBuffer>(),
        GGMLType.Q4_0 => IqMethods.Of<Q40, InBuffer>(), GGMLType.Q4_1 => IqMethods.Of<Q41, InBuffer>(), GGMLType.Q5_0 => IqMethods.Of<Q50, InBuffer>(), GGMLType.Q8_0 => IqMethods.Of<Q80, InBuffer>(),
        GGMLType.IQ4_NL => IqMethods.Of<Iq4Nl, InBuffer>(), GGMLType.MXFP4 => IqMethods.Of<Mxfp4, InBuffer>(),
        _ => throw new NotSupportedException($"FusedDequantMatMul: no decoder for {type}."),
    };
    internal static Action<Index1D, IV, IV, FV, FV, int, int, int> GatherOf(GGMLType type) => MethodsOf(type).Gather;
    internal static Action<Index1D, IV, IV, IV, FV, int> TableRowsOf(GGMLType type) => MethodsOf(type).TableRows;

    // kernels by type and by where the code book is
    private static int IqKey(GGMLType type, bool shared) => 2 * (int)type + (shared ? 1 : 0);
    private readonly Dictionary<int, Action<KernelConfig, ArrayView<F4>, IV, IV, IV, IV, FV, int, int, int, int, float, float>> _iqGateUp = new();
    private readonly Dictionary<int, Action<KernelConfig, ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, float, float>> _iqGateUpOne = new();
    private readonly Dictionary<int, Action<KernelConfig, ArrayView<F4>, IV, IV, IV, FV, int, int, int, int, int>> _iqDown = new();

    private void IqGateUp(KernelConfig config, ArrayView<F4> x4, IV gate, IV? up, IV plan, FV act,
        int pairs, int K, int N, GGMLType type, int kind, float alpha, float limit)
    {
        bool shared = TableShared(type); int key = IqKey(type, shared);
        if (up is { } u)
        {
            if (!_iqGateUp.TryGetValue(key, out var two)) _iqGateUp[key] = two = _accelerator.LoadStreamKernel(MethodsOf(type, shared).GateUp);
            two(config, x4, gate, u, IQTable(type), plan, act, pairs, K, N, kind, alpha, limit);
            return;
        }
        if (!_iqGateUpOne.TryGetValue(key, out var one)) _iqGateUpOne[key] = one = _accelerator.LoadStreamKernel(MethodsOf(type, shared).GateUpOne);
        one(config, x4, gate, IQTable(type), plan, act, pairs, K, N, kind, alpha, limit);
    }

    private void IqDown(KernelConfig config, ArrayView<F4> x4, IV down, IV plan, FV output, int tokens, int experts, int K, int N,
        GGMLType type, int threads)
    {
        bool shared = TableShared(type); int key = IqKey(type, shared);
        if (!_iqDown.TryGetValue(key, out var kernel)) _iqDown[key] = kernel = _accelerator.LoadStreamKernel(MethodsOf(type, shared).Down);
        kernel(config, x4, down, IQTable(type), plan, output, tokens, experts, K, N, threads);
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
        int rowB = T.RowBytes(K); var w = MatrixAt<T>(weights, plan[ExpertTileInts * tile + posAt], K, N);
        var As = SharedMemory.Allocate<float>(TgK * TgM); var Ws = SharedMemory.Allocate<float>(TgK * TgN);             // [k][m], [k][n]
        int tm = (tid / 16) * 4, tn = (tid % 16) * 4, r = tid >> 2, quad = tid & 3, m = m0 + r, n = n0 + r;
        float c00 = 0f, c01 = 0f, c02 = 0f, c03 = 0f, c10 = 0f, c11 = 0f, c12 = 0f, c13 = 0f, c20 = 0f, c21 = 0f, c22 = 0f, c23 = 0f, c30 = 0f, c31 = 0f, c32 = 0f, c33 = 0f;
        for (int k0 = 0; k0 < K; k0 += TgK)
        {
            int k = k0 + 4 * quad, at = 4 * quad * TgM + r; long from = (long)m * K + k;
            F4 a = default, b = default;
            if (m < M) { a.A = input[from]; a.B = input[from + 1]; a.C = input[from + 2]; a.D = input[from + 3]; }
            if (n < N) b = T.Quad(w, t, n * rowB, k >> 2);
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
        int m = idx / N, n = idx % N, row = n * T.RowBytes(K), from = m * K; float sum = 0f;
        for (int q = 0; q < K >> 2; q++)
        {
            var v = T.Quad(w, t, row, q); int k = from + 4 * q;
            sum += input[k] * v.A + input[k + 1] * v.B + input[k + 2] * v.C + input[k + 3] * v.D;
        }
        output[idx] = sum;
    }

    // WebGL, rows longer than WebGLSerialKMax: a thread adds up WebGLKChunk weights of one output (ChunkedWebGL)
    private static void IqPartialImpl<T>(Index1D idx, FV input, IV w, IV t, FV partials, int o0, int K, int N) where T : struct, IIQ
    {
        int parts = (K + WebGLKChunk - 1) / WebGLKChunk, o = o0 + idx / parts, q0 = idx % parts * (WebGLKChunk / 4), q1 = IntrinsicMath.Min(q0 + WebGLKChunk / 4, K >> 2);
        int row = (o % N) * T.RowBytes(K), from = o / N * K; float sum = 0f;
        for (int q = q0; q < q1; q++)
        {
            var v = T.Quad(w, t, row, q); int k = from + 4 * q;
            sum += input[k] * v.A + input[k + 1] * v.B + input[k + 2] * v.C + input[k + 3] * v.D;
        }
        partials[idx] = sum;
    }

    private readonly Dictionary<GGMLType, Action<Index1D, FV, IV, IV, FV, int, int, int>> _iqPartial = new(), _iqEach = new();
    private readonly Dictionary<int, Action<KernelConfig, ArrayView<F4>, IV, IV, FV, int, int, int>> _iqRows = new();
    private readonly Dictionary<GGMLType, Action<KernelConfig, FV, IV, IV, FV, IV, int, int, int, int>> _iqTiled = new();
    private readonly Dictionary<int, MemoryBuffer1D<int, Stride1D.Dense>> _iqPlans = new();          // the tiles of M rows of one matrix

    private bool IqTiles(int K) => EnableTiledGemm && K % TgK == 0 && _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && _accelerator.MaxGroupSize.X >= TgThreads;

    /// <summary><see cref="ForwardExpertRows"/> for the types of this file.</summary>
    private void IqExpertRows(FV input, IV weights, FV output, IV plan, int posAt, int tiles, int K, int N, GGMLType type)
    {
        if (!_iqTiled.TryGetValue(type, out var kernel)) _iqTiled[type] = kernel = _accelerator.LoadStreamKernel(MethodsOf(type).Tiled);
        kernel(new KernelConfig(tiles * ((N + TgN - 1) / TgN), TgThreads), input, weights, IQTable(type), output, plan, posAt, tiles, K, N);
        LastGemmKernel = $"experts-tiled-{type}";
    }

    /// <summary><see cref="Forward"/> and <see cref="ForwardRows"/> for the types of this file, [M, K] x [N][K]: a few rows on a kernel that shares each row out over a group, many in tiles, else a thread an output.</summary>
    private void IqForward(FV input, ArrayView1D<byte, Stride1D.Dense> weights, FV output, int M, int K, int N, GGMLType type)
    {
        var w = weights.Cast<byte, int>(); bool groups = _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
        if (groups && M <= RowsMax && N % 4 == 0 && !ForceGenericRows && _accelerator.MaxGroupSize.X >= IqRowThreads && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0)
        {
            bool shared = TableShared(type); int key = IqKey(type, shared);
            if (!_iqRows.TryGetValue(key, out var rows)) _iqRows[key] = rows = _accelerator.LoadStreamKernel(MethodsOf(type, shared).Rows);
            rows(new KernelConfig(M * (N / 4), IqRowThreads), input.SubView(0, (long)M * K).BaseView.Cast<F4>(), w, IQTable(type), output, M, K, N);
            LastRowsKernel = LastGemmKernel = "iq-rows";
            return;
        }
        if (TryWrittenOut(input, weights, output, M, K, N, type) || TryPromptTiles(input, w, output, M, K, N, type)) return;
        if (M > 1 && IqTiles(K))
        {
            int tiles = (M + TgM - 1) / TgM;
            if (!_iqPlans.TryGetValue(M, out var plan))
                _iqPlans[M] = plan = _accelerator.Allocate1D(Enumerable.Range(0, tiles).SelectMany(i => new[] { 0, 0, 0, i * TgM, Math.Min(TgM, M - i * TgM) }).ToArray());
            IqExpertRows(input, w, output, plan.View, 0, tiles, K, N, type);
            LastGemmKernel = "iq-tiled";
            return;
        }
        if (_accelerator.AcceleratorType == AcceleratorType.WebGL && K > WebGLSerialKMax)
        {
            if (!_iqPartial.TryGetValue(type, out var partial)) _iqPartial[type] = partial = _accelerator.LoadAutoGroupedStreamKernel(MethodsOf(type).Partial);
            var table = IQTable(type);
            ChunkedWebGL(output, M, K, N, (threads, partials, o0) => partial(threads, input, w, table, partials, o0, K, N));
            LastRowsKernel = LastGemmKernel;
            return;
        }
        if (!_iqEach.TryGetValue(type, out var each)) _iqEach[type] = each = _accelerator.LoadAutoGroupedStreamKernel(MethodsOf(type).Each);
        each(M * N, input, w, IQTable(type), output, M, K, N);
        LastRowsKernel = LastGemmKernel = "iq-each";
    }
}
