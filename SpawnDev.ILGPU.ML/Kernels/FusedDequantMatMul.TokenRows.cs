using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

// A few tokens times a quantized matrix, as the step has them that checks drafts. The matrix is what takes the time: read once, it should serve five tokens for little more than one. The kernels before repeat for every token what costs most
// beside that, the decoding and the loads of the inputs for each output (RTX 4070, Gemma 4 E4B: a step of 2 to 5 tokens 19.7 ms, of one 10.9), and Q4_0 had none for several tokens. Here a thread has one unit of 64 weights of each of
// its outputs in registers and goes through the tokens: a token's 64 inputs are rounded to 16 bits once for all those outputs (Row16), and the products are whole numbers, two an instruction. The sums of a token go through shared memory
// before the next token, so a group needs no more of it than for one, and each token gets the bits it has alone.
public partial class FusedDequantMatMul
{
    /// <summary>One to eight tokens times Q4_K, Q5_K, Q6_K, Q4_0 or Q8_0 on the kernel that reads the weights once for all of them, with 16-bit inputs (CUDA, wherever <see cref="Row16"/> has its kernel for eight outputs). Null: where it is the faster one. Env GGUF_TOKEN_ROWS=1 / 0.</summary>
    public static bool? TokenRows = Environment.GetEnvironmentVariable("GGUF_TOKEN_ROWS") switch { "1" => true, "0" => false, _ => null };

    /// <summary>64 weights of one output with their scales, in registers.</summary>
    private interface ITokenUnit<TSelf> where TSelf : unmanaged, ITokenUnit<TSelf>
    {
        /// <summary>Outputs a thread has a unit of: 4 or 8, as the registers allow.</summary>
        static abstract int Outputs { get; }
        static abstract TSelf Load(ArrayView<int> w, int output, int unit, int K);
        /// <summary>Where the inputs of the unit's first and second 32 weights are, in quads.</summary>
        static abstract int First(int unit);
        static abstract int Second(int unit);
        /// <summary>The unit's share of its output for one token.</summary>
        static abstract float Share(TSelf unit, Inputs16 l, Inputs16 h);
    }

    /// <summary>Two sub-blocks of 32 half bytes that share their bytes (Unit16 is the same work for one token).</summary>
    private struct TokenQ4K : ITokenUnit<TokenQ4K>
    {
        public W16 U, V; public float D, Dmin; public int S0, S1;
        public static int Outputs => 8;
        public static int First(int unit) => unit * 16;
        public static int Second(int unit) => unit * 16 + 8;
        public static TokenQ4K Load(ArrayView<int> w, int output, int unit, int K)
        {
            var w16 = w.Cast<W16>(); int so = output * ((K >> 8) * 9) + (unit >> 2) * 9, t = unit & 3; W16 head = w16.AsAligned16()[so];
            return new TokenQ4K
            {
                U = w16.AsAligned16()[so + 1 + 2 * t], V = w16.AsAligned16()[so + 2 + 2 * t], D = HalfBits(head.a & 0xFFFF), Dmin = HalfBits((head.a >> 16) & 0xFFFF),
                S0 = ScaleMinRegs(head.b, head.c, head.d, 2 * t), S1 = ScaleMinRegs(head.b, head.c, head.d, 2 * t + 1),
            };
        }
        public static float Share(TokenQ4K o, Inputs16 l, Inputs16 h)
        {
            const int m = 0x0F0F0F0F; W16 u = o.U, v = o.V;
            int low = Four(u.a & m, l.A, l.B, 0); low = Four(u.b & m, l.C, l.D, low); low = Four(u.c & m, l.E, l.F, low); low = Four(u.d & m, l.G, l.H, low);
            low = Four(v.a & m, l.I, l.J, low); low = Four(v.b & m, l.K, l.L, low); low = Four(v.c & m, l.M, l.N, low); low = Four(v.d & m, l.O, l.P, low);
            int high = Four((u.a >> 4) & m, h.A, h.B, 0); high = Four((u.b >> 4) & m, h.C, h.D, high); high = Four((u.c >> 4) & m, h.E, h.F, high); high = Four((u.d >> 4) & m, h.G, h.H, high);
            high = Four((v.a >> 4) & m, h.I, h.J, high); high = Four((v.b >> 4) & m, h.K, h.L, high); high = Four((v.c >> 4) & m, h.M, h.N, high); high = Four((v.d >> 4) & m, h.O, h.P, high);
            return o.D * ((o.S0 & 0xFF) * (l.Step * low) + (o.S1 & 0xFF) * (h.Step * high)) - o.Dmin * ((o.S0 >> 8) * l.Sum + (o.S1 >> 8) * h.Sum);
        }
    }

    /// <summary>Two blocks of 18 bytes: a scale and 32 half bytes, the low ones values 0 to 15, the high ones 16 to 31, each standing for itself less 8.</summary>
    private struct TokenQ40 : ITokenUnit<TokenQ40>
    {
        public W16 U, V; public float D0, D1;
        public static int Outputs => 8;
        public static int First(int unit) => unit * 16;
        public static int Second(int unit) => unit * 16 + 8;
        public static TokenQ40 Load(ArrayView<int> w, int output, int unit, int K)
        {
            int at = (output * (K >> 6) + unit) * 9; int a = w[at], b = w[at + 1], c = w[at + 2], d = w[at + 3], e = w[at + 4];       // the first block's quants begin in the middle of a word
            return new TokenQ40
            {
                U = new W16 { a = Behind(a, b), b = Behind(b, c), c = Behind(c, d), d = Behind(d, e) }, V = new W16 { a = w[at + 5], b = w[at + 6], c = w[at + 7], d = w[at + 8] },
                D0 = HalfBits(a & 0xFFFF), D1 = HalfBits((e >> 16) & 0xFFFF),
            };
        }
        private static int Block(W16 q, Inputs16 x)
        {
            const int m = 0x0F0F0F0F;
            int s = Four(q.a & m, x.A, x.B, 0); s = Four(q.b & m, x.C, x.D, s); s = Four(q.c & m, x.E, x.F, s); s = Four(q.d & m, x.G, x.H, s);
            s = Four((q.a >> 4) & m, x.I, x.J, s); s = Four((q.b >> 4) & m, x.K, x.L, s); s = Four((q.c >> 4) & m, x.M, x.N, s); return Four((q.d >> 4) & m, x.O, x.P, s);
        }
        public static float Share(TokenQ40 o, Inputs16 l, Inputs16 h) => o.D0 * (l.Step * Block(o.U, l) - 8f * l.Sum) + o.D1 * (h.Step * Block(o.V, h) - 8f * h.Sum);
    }

    /// <summary>Two blocks of 34 bytes: a scale and 32 signed bytes.</summary>
    private struct TokenQ80 : ITokenUnit<TokenQ80>
    {
        public W16 U, V, X, Y; public float D0, D1;
        public static int Outputs => 4;
        public static int First(int unit) => unit * 16;
        public static int Second(int unit) => unit * 16 + 8;
        public static TokenQ80 Load(ArrayView<int> w, int output, int unit, int K)
        {
            int at = (output * (K >> 6) + unit) * 17; int a = w[at], b = w[at + 1], c = w[at + 2], d = w[at + 3], e = w[at + 4], f = w[at + 5], g = w[at + 6], h = w[at + 7], i = w[at + 8];
            return new TokenQ80
            {
                U = new W16 { a = Behind(a, b), b = Behind(b, c), c = Behind(c, d), d = Behind(d, e) }, V = new W16 { a = Behind(e, f), b = Behind(f, g), c = Behind(g, h), d = Behind(h, i) },
                X = new W16 { a = w[at + 9], b = w[at + 10], c = w[at + 11], d = w[at + 12] }, Y = new W16 { a = w[at + 13], b = w[at + 14], c = w[at + 15], d = w[at + 16] },
                D0 = HalfBits(a & 0xFFFF), D1 = HalfBits((i >> 16) & 0xFFFF),
            };
        }
        private static int Block(W16 p, W16 q, Inputs16 x)
        {
            int s = Four(p.a, x.A, x.B, 0); s = Four(p.b, x.C, x.D, s); s = Four(p.c, x.E, x.F, s); s = Four(p.d, x.G, x.H, s);
            s = Four(q.a, x.I, x.J, s); s = Four(q.b, x.K, x.L, s); s = Four(q.c, x.M, x.N, s); return Four(q.d, x.O, x.P, s);
        }
        public static float Share(TokenQ80 o, Inputs16 l, Inputs16 h) => o.D0 * (l.Step * Block(o.U, o.V, l)) + o.D1 * (h.Step * Block(o.X, o.Y, h));
    }

    /// <summary>
    /// Of a super-block of 210 bytes (256 values: 128 bytes with four low bits of two values each, 64 with two high bits of four, 16 signed scales, one common scale) the values 0-31 and 64-95 (unit 0), 32-63 and 96-127 (1), and the same
    /// 128 further on: those that share their bytes. A value stands for itself less 32.
    /// </summary>
    private struct TokenQ6K : ITokenUnit<TokenQ6K>
    {
        public W16 U, V, X, Y; public float D; public int S0, S1;        // the values' low bits, their high bits moved to where a value has them (for the first 32: bits 4-5, for the second: 0-1), two scales each
        public static int Outputs => 4;
        public static int First(int unit) => (unit >> 2) * 64 + (unit & 2) * 16 + (unit & 1) * 8;
        public static int Second(int unit) => First(unit) + 16;
        public static TokenQ6K Load(ArrayView<int> w, int output, int unit, int K)
        {
            int block = (output * (K >> 8) + (unit >> 2)) * 105, half = (unit >> 1) & 1, odd = unit & 1;        // in 16 bits
            int q = block + half * 32 + odd * 16, h = block + 64 + half * 16, s = block + 96 + half * 4 + odd;
            var up = Eight16(w, h); var far = Eight16(w, h + 8); int by = odd * 2; const int m = 0x03030303;
            // two bits for a value of the first 32, two for one of the second 32: bits 0-1 / 4-5 (even unit) or 2-3 / 6-7 of a byte
            up = new W16 { a = Highs(up.a, by, m), b = Highs(up.b, by, m), c = Highs(up.c, by, m), d = Highs(up.d, by, m) };
            far = new W16 { a = Highs(far.a, by, m), b = Highs(far.b, by, m), c = Highs(far.c, by, m), d = Highs(far.d, by, m) };
            return new TokenQ6K { U = Eight16(w, q), V = Eight16(w, q + 8), X = up, Y = far, D = HalfBits(Word16(w, block + 104)), S0 = Word16(w, s), S1 = Word16(w, s + 2) };
        }
        // the first 32 values' high bits in bits 4-5 of each byte, the second 32 values' in bits 0-1
        private static int Highs(int v, int by, int m) => (((v >> by) & m) << 4) | ((v >> (by + 4)) & m);
        private static int Word16(ArrayView<int> w, int at) => (w[at >> 1] >> ((at & 1) << 4)) & 0xFFFF;
        // 16 bytes from an even address
        private static W16 Eight16(ArrayView<int> w, int at)
        {
            int i = at >> 1, a = w[i], b = w[i + 1], c = w[i + 2], d = w[i + 3]; if ((at & 1) == 0) return new W16 { a = a, b = b, c = c, d = d };
            int e = w[i + 4]; return new W16 { a = Behind(a, b), b = Behind(b, c), c = Behind(c, d), d = Behind(d, e) };
        }
        private static int Sixteen(int a, int b, int c, int d, int p, int q, int r, int s, int t, int u, int v, int x) => Four(d, v, x, Four(c, t, u, Four(b, r, s, Four(a, p, q, 0))));
        private static int LowOf(int q, int h) => (q & 0x0F0F0F0F) | (h & 0x30303030);
        private static int HighOf(int q, int h) => ((q >> 4) & 0x0F0F0F0F) | ((h & 0x03030303) << 4);
        public static float Share(TokenQ6K o, Inputs16 l, Inputs16 h)
        {
            int a = Sixteen(LowOf(o.U.a, o.X.a), LowOf(o.U.b, o.X.b), LowOf(o.U.c, o.X.c), LowOf(o.U.d, o.X.d), l.A, l.B, l.C, l.D, l.E, l.F, l.G, l.H) - 32 * l.SumFirst;
            int b = Sixteen(LowOf(o.V.a, o.Y.a), LowOf(o.V.b, o.Y.b), LowOf(o.V.c, o.Y.c), LowOf(o.V.d, o.Y.d), l.I, l.J, l.K, l.L, l.M, l.N, l.O, l.P) - 32 * l.SumSecond;
            int c = Sixteen(HighOf(o.U.a, o.X.a), HighOf(o.U.b, o.X.b), HighOf(o.U.c, o.X.c), HighOf(o.U.d, o.X.d), h.A, h.B, h.C, h.D, h.E, h.F, h.G, h.H) - 32 * h.SumFirst;
            int d = Sixteen(HighOf(o.V.a, o.Y.a), HighOf(o.V.b, o.Y.b), HighOf(o.V.c, o.Y.c), HighOf(o.V.d, o.Y.d), h.I, h.J, h.K, h.L, h.M, h.N, h.O, h.P) - 32 * h.SumSecond;
            int s0 = (o.S0 << 24) >> 24, s1 = (o.S0 << 16) >> 24, s2 = (o.S1 << 24) >> 24, s3 = (o.S1 << 16) >> 24;
            return o.D * (l.Step * (s0 * (float)a + s1 * (float)b) + h.Step * (s2 * (float)c + s3 * (float)d));
        }
    }

    /// <summary>As Q4_K, with a fifth bit of every value in 32 bytes of its own behind the scales: 176 bytes a super-block, 11 times 16.</summary>
    private struct TokenQ5K : ITokenUnit<TokenQ5K>
    {
        public W16 U, V, X, Y; public float D, Dmin; public int S0, S1;        // X, Y: the fifth bits of the unit's first 32 values in bit 4 of each byte, those of its second in bit 0
        public static int Outputs => 4;
        public static int First(int unit) => unit * 16;
        public static int Second(int unit) => unit * 16 + 8;
        public static TokenQ5K Load(ArrayView<int> w, int output, int unit, int K)
        {
            var w16 = w.Cast<W16>(); int so = output * ((K >> 8) * 11) + (unit >> 2) * 11, t = unit & 3; W16 head = w16.AsAligned16()[so], p = w16.AsAligned16()[so + 1], q = w16.AsAligned16()[so + 2];
            return new TokenQ5K
            {
                U = w16.AsAligned16()[so + 3 + 2 * t], V = w16.AsAligned16()[so + 4 + 2 * t], X = Fifths(p, 2 * t), Y = Fifths(q, 2 * t), D = HalfBits(head.a & 0xFFFF), Dmin = HalfBits((head.a >> 16) & 0xFFFF),
                S0 = ScaleMinRegs(head.b, head.c, head.d, 2 * t), S1 = ScaleMinRegs(head.b, head.c, head.d, 2 * t + 1),
            };
        }
        private static W16 Fifths(W16 v, int by) => new W16 { a = Fifth(v.a, by), b = Fifth(v.b, by), c = Fifth(v.c, by), d = Fifth(v.d, by) };
        private static int Fifth(int v, int by) => (((v >> by) & 0x01010101) << 4) | ((v >> (by + 1)) & 0x01010101);
        private static int LowOf(int q, int f) => (q & 0x0F0F0F0F) | (f & 0x10101010);
        private static int HighOf(int q, int f) => ((q >> 4) & 0x0F0F0F0F) | ((f & 0x01010101) << 4);
        public static float Share(TokenQ5K o, Inputs16 l, Inputs16 h)
        {
            W16 u = o.U, v = o.V, x = o.X, y = o.Y;
            int low = Four(LowOf(u.a, x.a), l.A, l.B, 0); low = Four(LowOf(u.b, x.b), l.C, l.D, low); low = Four(LowOf(u.c, x.c), l.E, l.F, low); low = Four(LowOf(u.d, x.d), l.G, l.H, low);
            low = Four(LowOf(v.a, y.a), l.I, l.J, low); low = Four(LowOf(v.b, y.b), l.K, l.L, low); low = Four(LowOf(v.c, y.c), l.M, l.N, low); low = Four(LowOf(v.d, y.d), l.O, l.P, low);
            int high = Four(HighOf(u.a, x.a), h.A, h.B, 0); high = Four(HighOf(u.b, x.b), h.C, h.D, high); high = Four(HighOf(u.c, x.c), h.E, h.F, high); high = Four(HighOf(u.d, x.d), h.G, h.H, high);
            high = Four(HighOf(v.a, y.a), h.I, h.J, high); high = Four(HighOf(v.b, y.b), h.K, h.L, high); high = Four(HighOf(v.c, y.c), h.M, h.N, high); high = Four(HighOf(v.d, y.d), h.O, h.P, high);
            return o.D * ((o.S0 & 0xFF) * (l.Step * low) + (o.S1 & 0xFF) * (h.Step * high)) - o.Dmin * ((o.S0 >> 8) * l.Sum + (o.S1 >> 8) * h.Sum);
        }
    }

    // the upper half of one word and the lower half of the next: 32 bits from the middle of a word
    private static int Behind(int a, int b) => (int)((uint)a >> 16) | (b << 16);

    private static void TokenRowsImpl<TUnit>(ArrayView<F4> x4, ArrayView<int> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, int sets) where TUnit : unmanaged, ITokenUnit<TUnit>
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * TUnit.Outputs, n = first + set * TUnit.Outputs, last = N - 1; bool eight = TUnit.Outputs == 8;
        var cells = SharedMemory.Allocate<F4>(EvenCells); if (first >= N) return;
        // an output behind the last one is the last one again, and is not stored
        TUnit a = TUnit.Load(w, XMath.Min(n, last), unit, K), b = TUnit.Load(w, XMath.Min(n + 1, last), unit, K), c = TUnit.Load(w, XMath.Min(n + 2, last), unit, K), d = TUnit.Load(w, XMath.Min(n + 3, last), unit, K);
        TUnit e = default, f = default, g = default, h = default;
        if (eight) { e = TUnit.Load(w, XMath.Min(n + 4, last), unit, K); f = TUnit.Load(w, XMath.Min(n + 5, last), unit, K); g = TUnit.Load(w, XMath.Min(n + 6, last), unit, K); h = TUnit.Load(w, XMath.Min(n + 7, last), unit, K); }
        int fours = eight ? 2 * sets : sets, most = eight ? units >> 1 : units, parts = most < 8 ? most : 8;
        for (int m = 0; m < M; m++)
        {
            var p = Round32(x4, m * (K >> 2) + TUnit.First(unit)); var q = Round32(x4, m * (K >> 2) + TUnit.Second(unit));
            int at = eight ? 2 * set * units + unit : tid;
            cells[at] = new F4 { A = TUnit.Share(a, p, q), B = TUnit.Share(b, p, q), C = TUnit.Share(c, p, q), D = TUnit.Share(d, p, q) };
            if (eight) cells[at + units] = new F4 { A = TUnit.Share(e, p, q), B = TUnit.Share(f, p, q), C = TUnit.Share(g, p, q), D = TUnit.Share(h, p, q) };
            Group.Barrier();
            // EvenStore's order: `parts` threads for four outputs, each every parts-th unit, then the first adds their sums
            if (tid < parts * fours)
            {
                int four = tid / parts, part = tid - four * parts, from = four * units; float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
                for (int u = part; u < units; u += parts) { var v = cells[from + u]; s0 += v.A; s1 += v.B; s2 += v.C; s3 += v.D; }
                cells[from + part] = new F4 { A = s0, B = s1, C = s2, D = s3 };
            }
            Group.Barrier();
            if (tid < fours)
            {
                int from = tid * units, o = first + 4 * tid; float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
                for (int part = 0; part < parts; part++) { var v = cells[from + part]; s0 += v.A; s1 += v.B; s2 += v.C; s3 += v.D; }
                long to = (long)m * N + o; if (o < N) output[to] = s0; if (o + 1 < N) output[to + 1] = s1; if (o + 2 < N) output[to + 2] = s2; if (o + 3 < N) output[to + 3] = s3;
            }
            Group.Barrier();
        }
    }

    /// <summary>How many sets of outputs a group has for rows of <paramref name="units"/> units: as many as make its threads whole warps; 0 where no group of up to 256 does.</summary>
    internal static int TokenSets(int units, int most)
    {
        for (int sets = 1; units >= 2 && sets * units <= Math.Min(most, 256); sets++) if (sets * units % 32 == 0) return sets;
        return 0;
    }

    private readonly Dictionary<GGMLType, Action<KernelConfig, ArrayView<F4>, ArrayView<int>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>> _tokenRows = new();

    /// <summary>output [M, N] = input [M, K] x weight [N][K]; false, and nothing launched, where it does not apply.</summary>
    private bool TryTokenRows(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        if (!TakesTokens(input, weight, M, K, N, type)) return false;
        if (CoresForTokens)
        {
            bool turing = ForceSm75Mma || !CudaCaps.TensorCores(_accelerator); if (!_tokenCores.TryGetValue((type, turing), out var cores)) _tokenCores[(type, turing)] = cores = MmvTokens.KernelFor(_accelerator, type, turing); int warps = MmvTokens.WarpsFor(N, K);
            cores(new KernelConfig(MmvTokens.GroupsFor(N), 32 * warps), input.SubView(0, (long)M * K).BaseView.Cast<F4>(), weight.BaseView.Cast<long>(), output, M, K, N); LastRowsKernel = $"tokens-cores{(turing ? "75" : "")}-{type}-{warps}"; return true;
        }
        int sets = TokenSets(K >> 6, _accelerator.MaxGroupSize.X), outputs = type is GGMLType.Q4_K or GGMLType.Q4_0 ? 8 : 4;
        if (!_tokenRows.TryGetValue(type, out var kernel))
            _tokenRows[type] = kernel = _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<int>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(type switch
            { GGMLType.Q4_K => TokenRowsImpl<TokenQ4K>, GGMLType.Q5_K => TokenRowsImpl<TokenQ5K>, GGMLType.Q6_K => TokenRowsImpl<TokenQ6K>, GGMLType.Q4_0 => TokenRowsImpl<TokenQ40>, _ => TokenRowsImpl<TokenQ80> });
        kernel(new KernelConfig((N + sets * outputs - 1) / (sets * outputs), sets * (K >> 6)), input.SubView(0, (long)M * K).BaseView.Cast<F4>(), weight.BaseView.Cast<int>(), output, M, K, N, sets);
        LastRowsKernel = $"tokens-{type}-{sets}x{K >> 6}"; return true;
    }

    private bool CoresForTokens => TokenCores && (CudaCaps.TensorCores(_accelerator) || CudaCaps.TuringTensorCores(_accelerator));
    /// <summary>Whether <see cref="TryTokenRows"/> serves these rows. Not by itself where a row must have the bits of one row alone (<see cref="RowsAlike"/>): one token runs on other kernels.</summary>
    private bool TakesTokens(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, int M, int K, int N, GGMLType type)
        => TokenRows != false && !Int8ActGemv && !ForceGenericRows && Row16Way == 8 && M is >= 1 and <= RowsMax && type is (GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K or GGMLType.Q4_0 or GGMLType.Q8_0)
            && K % (type is GGMLType.Q4_0 or GGMLType.Q8_0 ? 64 : 256) == 0 && (TokenRows == true || !RowsAlike && TokenRowsFaster(type, M, K, N)) && (CoresForTokens || TokenSets(K >> 6, _accelerator.MaxGroupSize.X) > 0)
            && (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) == 0 && (((IContiguousArrayView)weight.BaseView).IndexInBytes & 15) == 0;

    internal static bool TokenCores = Environment.GetEnvironmentVariable("GGUF_TOKEN_CORES") != "0";
    private readonly Dictionary<(GGMLType Type, bool Turing), Action<KernelConfig, ArrayView<F4>, ArrayView<long>, ArrayView1D<float, Stride1D.Dense>, int, int, int>> _tokenCores = new();

    /// <summary>
    /// Where the kernels for several tokens are the faster ones. MEASURED RTX 4070, five tokens, the kernel before / this one, us: Q4_0 1536 x 12288 212 / 44, Q6_K 10240 x 2560 166 / 79, Q5_K 2560 x 10240 189 / 78, Q8_0 2048 x 12288 132 / 66,
    /// Q4_K 2560 x 2048 21 / 18, but Q4_K 2560 x 10240 48 / 70: <see cref="MmvKQuant"/> keeps the large ones of that type. One token has kernels of its own. On Turing (RTX 2060, by Lore) every type is faster from two tokens on, large Q4_K too: 2560 x 10240 five tokens 596 / 140, two 298 / 165, Q6_K 2560 x 262144 15,541 / 3,808; one token is not (Q4_K 2560 x 10240 84 / 164).
    /// Not measured on a GTX 16, which takes the same instructions without cores for them. Without either only Q4_0 is measured, which had no kernel for several tokens.
    /// </summary>
    private bool TokenRowsFaster(GGMLType type, int M, int K, int N) => M > 1 && (type == GGMLType.Q4_0 || TokenCores && (CudaCaps.TensorCores(_accelerator) ? type != GGMLType.Q4_K || (long)K * N <= 2560 * 2560 : CudaCaps.TuringTensorCores(_accelerator)));
}
