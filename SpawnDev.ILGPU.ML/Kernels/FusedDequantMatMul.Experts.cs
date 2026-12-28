using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

// A few tokens through all the experts their router picked, in TWO launches: gate + up + activation, then down + the weighted sum over a token's experts.
// One GEMV per matrix is 24 launches a block for 8 experts (plus the activation and the combine), and an expert's matrices are small: qwen4exp reads
// ~16 MB of weights a block, so the launches cost more than the arithmetic (MEASURED 2026-12-21, RTX 2060: 0.7 ms a block).
// The experts are found through a PLAN of ints on the device, so they may lie anywhere in the bound buffer (ExpertStore's slots, or one resident tensor).
// Several tokens (a draft that is checked, a short message) are more PAIRS of a token and an expert, not other arithmetic: every token gets the bits it gets alone.
public partial class FusedDequantMatMul
{
    /// <summary>
    /// The plan <see cref="ExpertsGateUp"/> reads, for P pairs of a token and an expert: 4 * P ints. Pair p's gate and up matrices begin at <c>[p]</c> and
    /// <c>[P + p]</c>, in units of <see cref="ExpertUnit"/> bytes from the start of the view passed for them; <c>[2P + p]</c> is its token's row of x, <c>[3P + p]</c> the bits of a number (a float) both products are multiplied by. It
    /// writes row p of act, so the pairs can run in several launches, each with a plan of its own. Pairs of one expert belong next to each other: their
    /// groups run at about the same time and read the same weights.
    /// </summary>
    public const int ExpertGateUpPlanInts = 4;
    /// <summary>
    /// The plan <see cref="ExpertsDown"/> reads, for T tokens with E experts each, P = T * E: 3 * P ints. Token t's expert e is pair p = t * E + e. Its down
    /// matrix begins at <c>[p]</c> (units as above), <c>[P + p]</c> holds the bits of its weight (a float) in the sum, <c>[2P + p]</c> its row of act. A
    /// token's sum runs in the plan's order, whatever rows its experts have.
    /// </summary>
    public const int ExpertDownPlanInts = 3;
    /// <summary>The unit of the plan's positions: with 16 bytes an int reaches 32 GB.</summary>
    public const int ExpertUnit = 16;
    private const int ExpertGateUpThreads = 64;      // a group's threads 0..31 compute four gate outputs, 32..63 the same four of up
    private const int ExpertDownMaxThreads = 128;

    /// <summary>A/B: false runs one GEMV per expert matrix (env GGUF_MOE_ONE_LAUNCH=0).</summary>
    public static bool ExpertsOneLaunch = Environment.GetEnvironmentVariable("GGUF_MOE_ONE_LAUNCH") != "0";

    /// <summary>
    /// Whether <see cref="ExpertsGateUp"/> (<paramref name="nEmbd"/> -> <paramref name="nFf"/>) and <see cref="ExpertsDown"/> (back) run these types here.
    /// Not on WebGL (no shared memory) and not on Wasm, whose GEMV is a SIMD kernel of its own.
    /// </summary>
    public bool SupportsExperts(GGMLType gateUp, GGMLType down, int nEmbd, int nFf) =>
        ExpertsOneLaunch && !ForceGenericRows && _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm)
        && ExpertRow(gateUp, nEmbd) && ExpertRow(down, nFf) && nEmbd % 4 == 0 && nFf % 4 == 0 && _accelerator.MaxGroupSize.X >= ExpertGateUpThreads;

    /// <summary>Whether <see cref="ExpertsDown"/> alone runs matrices of a type here (<paramref name="K"/> -> <paramref name="N"/>).</summary>
    public bool SupportsExpertsDown(GGMLType type, int K, int N) => SupportsExperts(type, type, K, K) && N % 4 == 0;

    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>? _expGateUpQ4, _expGateUpQ5;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>? _expGateUpQ4One, _expGateUpQ5One;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>? _expGateUpQ6;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>? _expGateUpQ6One;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _expDownQ4, _expDownQ5;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _expDownQ6;

    /// <summary>
    /// act[p, :] = activation(gate_p x[row_p, :], up_p x[row_p, :]) for each of the plan's <paramref name="pairs"/> pairs (<see cref="ExpertGateUpPlanInts"/>);
    /// x has rows of <paramref name="K"/> values, act is [pairs, <paramref name="N"/>]. <paramref name="activation"/>, with <paramref name="alpha"/> and <paramref name="limit"/>: see <see cref="ExpertActivation"/>.
    /// <paramref name="gate"/> and <paramref name="up"/> hold the matrices of <paramref name="type"/>.
    /// When both lie in one buffer pass it once, with <paramref name="up"/> null (WebGPU refuses overlapping bindings). x, act and the matrices start at
    /// multiples of 16 bytes.
    /// </summary>
    public void ExpertsGateUp(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<byte, Stride1D.Dense> gate, ArrayView1D<byte, Stride1D.Dense>? up,
        ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> act, int pairs, int K, int N, GGMLType type, ExpertActivation activation, float alpha, float limit)
    {
        var config = new KernelConfig(pairs * (N / 4), ExpertGateUpThreads);
        var x4 = x.BaseView.Cast<Vec4LoadMatMul.F4>();
        int s = (int)activation;
        if (HasParts(type)) { IqGateUp(config, x4, gate.Cast<byte, int>(), up?.Cast<byte, int>(), plan, act, pairs, K, N, type, s, alpha, limit); return; }
        if (type == GGMLType.Q6_K)
        {
            if (up is { } u6)
                (_expGateUpQ6 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>(ExpertsGateUpQ6Impl))
                    (config, x4, gate.Cast<byte, int>(), u6.Cast<byte, int>(), plan, act, pairs, K, N, s, alpha, limit);
            else
                (_expGateUpQ6One ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>(ExpertsGateUpQ6OneImpl))
                    (config, x4, gate.Cast<byte, int>(), plan, act, pairs, K, N, s, alpha, limit);
            return;
        }
        if (type is not (GGMLType.Q4_K or GGMLType.Q5_K)) throw new NotSupportedException($"ExpertsGateUp: {type}");
        bool q4 = type == GGMLType.Q4_K;
        var g16 = gate.BaseView.Cast<W16>();
        if (up is { } u)
        {
            ref var two = ref (q4 ? ref _expGateUpQ4 : ref _expGateUpQ5);
            two ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>(q4 ? ExpertsGateUpQ4Impl : ExpertsGateUpQ5Impl);
            two(config, x4, g16, u.BaseView.Cast<W16>(), plan, act, pairs, K, N, s, alpha, limit);
            return;
        }
        ref var one = ref (q4 ? ref _expGateUpQ4One : ref _expGateUpQ5One);
        one ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, float>(q4 ? ExpertsGateUpQ4OneImpl : ExpertsGateUpQ5OneImpl);
        one(config, x4, g16, plan, act, pairs, K, N, s, alpha, limit);
    }

    /// <summary>
    /// output[t, :] = the sum over token t's <paramref name="experts"/> experts of weight * (down act[row, :]), for <paramref name="tokens"/> tokens
    /// (<see cref="ExpertDownPlanInts"/>); act has rows of <paramref name="K"/> values, output is [tokens, <paramref name="N"/>] and is overwritten. An
    /// expert's rows are short (qwen4exp: 512 values, two super-blocks, fewer than a warp's lanes), so a group's threads share out the units of ALL the
    /// token's experts instead of one row's.
    /// </summary>
    public void ExpertsDown(ArrayView1D<float, Stride1D.Dense> act, ArrayView1D<byte, Stride1D.Dense> down, ArrayView1D<int, Stride1D.Dense> plan,
        ArrayView1D<float, Stride1D.Dense> output, int tokens, int experts, int K, int N, GGMLType type)
    {
        int units = experts * (HasParts(type) ? K >> 5 : (K >> 8) * (type == GGMLType.Q6_K ? 16 : 4));
        int threads = Math.Clamp((units + 63) / 64, 1, Math.Min(ExpertDownMaxThreads, _accelerator.MaxGroupSize.X) / 32) * 32;     // about two units a thread; more where the device's groups are smaller
        var config = new KernelConfig(tokens * (N / 4), threads);
        var x4 = act.SubView(0, (long)tokens * experts * K).BaseView.Cast<Vec4LoadMatMul.F4>();
        if (HasParts(type)) { IqDown(config, x4, down.Cast<byte, int>(), plan, output, tokens, experts, K, N, type, threads); return; }
        if (type == GGMLType.Q6_K)
        {
            (_expDownQ6 ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(ExpertsDownQ6Impl))
                (config, x4, down.Cast<byte, int>(), plan, output, tokens, experts, K, N, threads);
            return;
        }
        if (type is not (GGMLType.Q4_K or GGMLType.Q5_K)) throw new NotSupportedException($"ExpertsDown: {type}");
        bool q4 = type == GGMLType.Q4_K;
        ref var kernel = ref (q4 ? ref _expDownQ4 : ref _expDownQ5);
        kernel ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<W16>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(q4 ? ExpertsDownQ4Impl : ExpertsDownQ5Impl);
        kernel(config, x4, down.BaseView.Cast<W16>(), plan, output, tokens, experts, K, N, threads);
    }

    /// <summary>A/B: false makes a few rows times an fp32 matrix transpose the matrix first (env GGUF_F32_ROW=0).</summary>
    public static bool F32RowKernel = Environment.GetEnvironmentVariable("GGUF_F32_ROW") != "0";
    /// <summary>The most rows <see cref="TryF32Rows"/> takes.</summary>
    public const int F32RowsMax = 8;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _f32Rows;
    private const int F32RowThreads = 64;

    /// <summary>
    /// output[m, n] = the sum over k of x[m, k] * w[n, k] for <paramref name="M"/> rows and an fp32 matrix stored as GGUF stores it, [<paramref name="N"/>]
    /// [<paramref name="K"/>]: a group an output, a thread four values. The plain matmul wants [K, N], so a decode step transposed the whole matrix first (a
    /// 256-expert router: 524,288 values a block and step). A row's outputs have the same bits however many rows there are. False, and nothing launched,
    /// where it does not apply: more than <see cref="F32RowsMax"/> rows, WebGL (no shared memory), Wasm (interpreted barriers), K not a multiple of 4, or a
    /// view that does not start at a multiple of 16 bytes.
    /// </summary>
    public bool TryF32Rows(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N)
    {
        if (!F32RowKernel || M > F32RowsMax || _accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm || _accelerator.MaxGroupSize.X < F32RowThreads || K % 4 != 0
            || (((IContiguousArrayView)x.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)w.BaseView).IndexInBytes & 15) != 0) return false;
        _f32Rows ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(F32RowsImpl);
        _f32Rows(new KernelConfig(M * N, F32RowThreads), x.SubView(0, (long)M * K).BaseView.Cast<Vec4LoadMatMul.F4>(), w.SubView(0, (long)N * K).BaseView.Cast<Vec4LoadMatMul.F4>(), output, M, N, K >> 2);
        return true;
    }

    // group -> output n of row m; the next group has the same matrix row and the next row of x
    private static void F32RowsImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<Vec4LoadMatMul.F4> w4, ArrayView1D<float, Stride1D.Dense> output, int M, int N, int quads)
    {
        int tid = Group.IdxX, n = Grid.IdxX / M, m = Grid.IdxX % M, row = n * quads, xRow = m * quads;
        float s = 0f;
        for (int q = tid; q < quads; q += F32RowThreads)
        {
            var a = x4.AsAligned16()[xRow + q]; var b = w4.AsAligned16()[row + q];
            s += a.A * b.A + a.B * b.B + a.C * b.C + a.D * b.D;
        }
        var sh = SharedMemory.Allocate<float>(F32RowThreads);
        sh[tid] = s;
        Group.Barrier();
        if (tid == 0)
        {
            float o = 0f;
            for (int i = 0; i < F32RowThreads; i++) o += sh[i];
            output[m * N + n] = o;
        }
    }

    // ---- one unit of four consecutive rows: the unit's inputs are read once for all four ----

    // Q4_K, unit = 64 values (sub-blocks 2t, 2t + 1): the super-block of the first row at W16 index so, rows rowW apart, inputs at float4 index xb
    private static Vec4LoadMatMul.F4 Unit4Q4K(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w, int so, int rowW, int t, int xb)
    {
        var l0 = x4.AsAligned16()[xb]; var l1 = x4.AsAligned16()[xb + 1]; var l2 = x4.AsAligned16()[xb + 2]; var l3 = x4.AsAligned16()[xb + 3];
        var l4 = x4.AsAligned16()[xb + 4]; var l5 = x4.AsAligned16()[xb + 5]; var l6 = x4.AsAligned16()[xb + 6]; var l7 = x4.AsAligned16()[xb + 7];
        var h0 = x4.AsAligned16()[xb + 8]; var h1 = x4.AsAligned16()[xb + 9]; var h2 = x4.AsAligned16()[xb + 10]; var h3 = x4.AsAligned16()[xb + 11];
        var h4 = x4.AsAligned16()[xb + 12]; var h5 = x4.AsAligned16()[xb + 13]; var h6 = x4.AsAligned16()[xb + 14]; var h7 = x4.AsAligned16()[xb + 15];
        float sl = Sum16(l0, l1, l2, l3) + Sum16(l4, l5, l6, l7), sh = Sum16(h0, h1, h2, h3) + Sum16(h4, h5, h6, h7);
        return new Vec4LoadMatMul.F4
        {
            A = Q4KTUnit(w, so, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
            B = Q4KTUnit(w, so + rowW, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
            C = Q4KTUnit(w, so + 2 * rowW, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
            D = Q4KTUnit(w, so + 3 * rowW, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
        };
    }

    // Q5_K: Q4_K's unit (the same header and packed scales) with a fifth bit per value from the 32 bytes at +16; 176 B a super-block = 11 W16
    private static Vec4LoadMatMul.F4 Unit4Q5K(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w, int so, int rowW, int t, int xb)
    {
        var l0 = x4.AsAligned16()[xb]; var l1 = x4.AsAligned16()[xb + 1]; var l2 = x4.AsAligned16()[xb + 2]; var l3 = x4.AsAligned16()[xb + 3];
        var l4 = x4.AsAligned16()[xb + 4]; var l5 = x4.AsAligned16()[xb + 5]; var l6 = x4.AsAligned16()[xb + 6]; var l7 = x4.AsAligned16()[xb + 7];
        var h0 = x4.AsAligned16()[xb + 8]; var h1 = x4.AsAligned16()[xb + 9]; var h2 = x4.AsAligned16()[xb + 10]; var h3 = x4.AsAligned16()[xb + 11];
        var h4 = x4.AsAligned16()[xb + 12]; var h5 = x4.AsAligned16()[xb + 13]; var h6 = x4.AsAligned16()[xb + 14]; var h7 = x4.AsAligned16()[xb + 15];
        float sl = Sum16(l0, l1, l2, l3) + Sum16(l4, l5, l6, l7), sh = Sum16(h0, h1, h2, h3) + Sum16(h4, h5, h6, h7);
        return new Vec4LoadMatMul.F4
        {
            A = Q5KTUnit(w, so, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
            B = Q5KTUnit(w, so + rowW, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
            C = Q5KTUnit(w, so + 2 * rowW, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
            D = Q5KTUnit(w, so + 3 * rowW, t, l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7, sl, sh),
        };
    }

    // four values 0..31: a nibble of every byte of q (shift sh) with bit b of the same byte of h above it
    private static float Q5x4(int q, int sh, int h, int b, Vec4LoadMatMul.F4 x)
    {
        int v = ((q >> sh) & 0x0F0F0F0F) | (((h >> b) & 0x01010101) << 4);
        return x.A * (v & 0xFF) + x.B * ((v >> 8) & 0xFF) + x.C * ((v >> 16) & 0xFF) + x.D * ((v >> 24) & 0xFF);
    }

    private static float Q5KTUnit(ArrayView<W16> w16, int so16, int t,
        Vec4LoadMatMul.F4 xl0, Vec4LoadMatMul.F4 xl1, Vec4LoadMatMul.F4 xl2, Vec4LoadMatMul.F4 xl3, Vec4LoadMatMul.F4 xl4, Vec4LoadMatMul.F4 xl5, Vec4LoadMatMul.F4 xl6, Vec4LoadMatMul.F4 xl7,
        Vec4LoadMatMul.F4 xh0, Vec4LoadMatMul.F4 xh1, Vec4LoadMatMul.F4 xh2, Vec4LoadMatMul.F4 xh3, Vec4LoadMatMul.F4 xh4, Vec4LoadMatMul.F4 xh5, Vec4LoadMatMul.F4 xh6, Vec4LoadMatMul.F4 xh7,
        float sl, float shh)
    {
        W16 h = w16.AsAligned16()[so16], b0 = w16.AsAligned16()[so16 + 1], b1 = w16.AsAligned16()[so16 + 2];
        float d = HalfBits(h.a & 0xFFFF), dmin = HalfBits((h.a >> 16) & 0xFFFF);
        int sm0 = ScaleMinRegs(h.b, h.c, h.d, 2 * t), sm1 = ScaleMinRegs(h.b, h.c, h.d, 2 * t + 1);
        W16 c0 = w16.AsAligned16()[so16 + 3 + 2 * t], c1 = w16.AsAligned16()[so16 + 4 + 2 * t];
        int p = 2 * t, q = 2 * t + 1;            // the fifth bits of sub-block j are bit j of the 32 bytes
        float lo = Q5x4(c0.a, 0, b0.a, p, xl0) + Q5x4(c0.b, 0, b0.b, p, xl1) + Q5x4(c0.c, 0, b0.c, p, xl2) + Q5x4(c0.d, 0, b0.d, p, xl3)
                 + Q5x4(c1.a, 0, b1.a, p, xl4) + Q5x4(c1.b, 0, b1.b, p, xl5) + Q5x4(c1.c, 0, b1.c, p, xl6) + Q5x4(c1.d, 0, b1.d, p, xl7);
        float hi = Q5x4(c0.a, 4, b0.a, q, xh0) + Q5x4(c0.b, 4, b0.b, q, xh1) + Q5x4(c0.c, 4, b0.c, q, xh2) + Q5x4(c0.d, 4, b0.d, q, xh3)
                 + Q5x4(c1.a, 4, b1.a, q, xh4) + Q5x4(c1.b, 4, b1.b, q, xh5) + Q5x4(c1.c, 4, b1.c, q, xh6) + Q5x4(c1.d, 4, b1.d, q, xh7);
        return d * (sm0 & 0xFF) * lo - dmin * (sm0 >> 8) * sl + d * (sm1 & 0xFF) * hi - dmin * (sm1 >> 8) * shh;
    }

    // Q6_K, unit = 16 values (Q6Unit): the super-block of the first row at BYTE so, rows rowB bytes apart
    private static Vec4LoadMatMul.F4 Unit4Q6K(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, int so, int rowB, int h, int l, int xb)
    {
        var x0 = x4.AsAligned16()[xb]; var x1 = x4.AsAligned16()[xb + 8]; var x2 = x4.AsAligned16()[xb + 16]; var x3 = x4.AsAligned16()[xb + 24];
        return new Vec4LoadMatMul.F4
        {
            A = Q6Unit(w, so, h, l, x0, x1, x2, x3), B = Q6Unit(w, so + rowB, h, l, x0, x1, x2, x3),
            C = Q6Unit(w, so + 2 * rowB, h, l, x0, x1, x2, x3), D = Q6Unit(w, so + 3 * rowB, h, l, x0, x1, x2, x3),
        };
    }

    // ---- gate + up: one lane's share of four rows of one matrix that begins at W16 index at, times the row of x that begins at float4 index xb ----

    private static Vec4LoadMatMul.F4 LaneRowsQ4(ArrayView<Vec4LoadMatMul.F4> x4, int xb, ArrayView<W16> w, int at, int K, int n0, int lane)
    {
        int nsb = K >> 8, rowW = nsb * 9;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = lane; u < nsb * 4; u += 32)
        {
            int sb = u >> 2, t = u & 3;
            var s = Unit4Q4K(x4, w, at + n0 * rowW + sb * 9, rowW, t, xb + (sb << 6) + 16 * t);
            a += s.A; b += s.B; c += s.C; d += s.D;
        }
        return new Vec4LoadMatMul.F4 { A = a, B = b, C = c, D = d };
    }
    private static Vec4LoadMatMul.F4 LaneRowsQ5(ArrayView<Vec4LoadMatMul.F4> x4, int xb, ArrayView<W16> w, int at, int K, int n0, int lane)
    {
        int nsb = K >> 8, rowW = nsb * 11;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = lane; u < nsb * 4; u += 32)
        {
            int sb = u >> 2, t = u & 3;
            var s = Unit4Q5K(x4, w, at + n0 * rowW + sb * 11, rowW, t, xb + (sb << 6) + 16 * t);
            a += s.A; b += s.B; c += s.C; d += s.D;
        }
        return new Vec4LoadMatMul.F4 { A = a, B = b, C = c, D = d };
    }
    private static Vec4LoadMatMul.F4 LaneRowsQ6(ArrayView<Vec4LoadMatMul.F4> x4, int xb, ArrayView1D<int, Stride1D.Dense> w, int at, int K, int N, int n0, int lane)
    {
        int nsb = K >> 8, rowB = nsb * 210;
        var m = w.SubView((long)at * (ExpertUnit / 4), (long)N * rowB / 4);          // byte offsets inside one matrix fit an int, in the whole pool they do not
        float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = lane; u < nsb * 16; u += 32)
        {
            int sb = u >> 4, h = (u >> 3) & 1, l = (u & 7) << 2;
            var s = Unit4Q6K(x4, m, n0 * rowB + sb * 210, rowB, h, l, xb + (((sb << 8) + (h << 7) + l) >> 2));
            a += s.A; b += s.B; c += s.C; d += s.D;
        }
        return new Vec4LoadMatMul.F4 { A = a, B = b, C = c, D = d };
    }

    // the group's 32 gate sums and 32 up sums of four outputs, added up and through the activation: one barrier, then a thread per output
    private static void ActOfGroup(Vec4LoadMatMul.F4 s, ArrayView1D<float, Stride1D.Dense> act, int at, int kind, float factor, float alpha, float limit)
    {
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(ExpertGateUpThreads * 4);
        sh[4 * tid] = s.A; sh[4 * tid + 1] = s.B; sh[4 * tid + 2] = s.C; sh[4 * tid + 3] = s.D;
        Group.Barrier();
        if (tid < 4)
        {
            float g = 0f, u = 0f;
            for (int i = 0; i < 32; i++) { g += sh[4 * i + tid]; u += sh[4 * (i + 32) + tid]; }
            act[at + tid] = MoEKernels.ActivationOf(kind, g * factor, u * factor, alpha, limit);
        }
    }

    // group -> pair p and its values n0 .. n0 + 3; the next group has the same values of the next pair. The two halves read through their own views in branches: WebGPU cannot choose a buffer at run time.
    private static void ExpertsGateUpQ4Impl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> gate, ArrayView<W16> up, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> act, int P, int K, int N, int kind, float alpha, float limit)
    {
        int tid = Group.IdxX, lane = tid & 31, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, xb = plan[2 * P + p] * (K >> 2);
        Vec4LoadMatMul.F4 s;
        if (tid < 32) s = LaneRowsQ4(x4, xb, gate, plan[p], K, n0, lane); else s = LaneRowsQ4(x4, xb, up, plan[P + p], K, n0, lane);
        ActOfGroup(s, act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }
    private static void ExpertsGateUpQ5Impl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> gate, ArrayView<W16> up, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> act, int P, int K, int N, int kind, float alpha, float limit)
    {
        int tid = Group.IdxX, lane = tid & 31, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, xb = plan[2 * P + p] * (K >> 2);
        Vec4LoadMatMul.F4 s;
        if (tid < 32) s = LaneRowsQ5(x4, xb, gate, plan[p], K, n0, lane); else s = LaneRowsQ5(x4, xb, up, plan[P + p], K, n0, lane);
        ActOfGroup(s, act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }
    private static void ExpertsGateUpQ6Impl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> gate, ArrayView1D<int, Stride1D.Dense> up, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> act, int P, int K, int N, int kind, float alpha, float limit)
    {
        int tid = Group.IdxX, lane = tid & 31, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, xb = plan[2 * P + p] * (K >> 2);
        Vec4LoadMatMul.F4 s;
        if (tid < 32) s = LaneRowsQ6(x4, xb, gate, plan[p], K, N, n0, lane); else s = LaneRowsQ6(x4, xb, up, plan[P + p], K, N, n0, lane);
        ActOfGroup(s, act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }
    // gate and up in one buffer: one view, so the half only chooses the position
    private static void ExpertsGateUpQ4OneImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> act, int P, int K, int N, int kind, float alpha, float limit)
    {
        int tid = Group.IdxX, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, xb = plan[2 * P + p] * (K >> 2);
        ActOfGroup(LaneRowsQ4(x4, xb, w, plan[(tid >> 5) * P + p], K, n0, tid & 31), act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }
    private static void ExpertsGateUpQ5OneImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> act, int P, int K, int N, int kind, float alpha, float limit)
    {
        int tid = Group.IdxX, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, xb = plan[2 * P + p] * (K >> 2);
        ActOfGroup(LaneRowsQ5(x4, xb, w, plan[(tid >> 5) * P + p], K, n0, tid & 31), act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }
    private static void ExpertsGateUpQ6OneImpl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> act, int P, int K, int N, int kind, float alpha, float limit)
    {
        int tid = Group.IdxX, n0 = Grid.IdxX / P * 4, p = Grid.IdxX % P, xb = plan[2 * P + p] * (K >> 2);
        ActOfGroup(LaneRowsQ6(x4, xb, w, plan[(tid >> 5) * P + p], K, N, n0, tid & 31), act, p * N + n0, kind, Interop.IntAsFloat((uint)plan[3 * P + p]), alpha, limit);
    }

    // ---- down + weighted sum: a thread's units run over the rows of all the token's experts, unit u belongs to expert u / (units of a row) ----

    private static void SumOfGroup(Vec4LoadMatMul.F4 s, ArrayView1D<float, Stride1D.Dense> output, int at, int threads)
    {
        int tid = Group.IdxX;
        var sh = SharedMemory.Allocate<float>(ExpertDownMaxThreads * 4);
        sh[4 * tid] = s.A; sh[4 * tid + 1] = s.B; sh[4 * tid + 2] = s.C; sh[4 * tid + 3] = s.D;
        Group.Barrier();
        if (tid < 4)
        {
            float o = 0f;
            for (int i = 0; i < threads; i++) o += sh[4 * i + tid];
            output[at + tid] = o;
        }
    }

    private static void ExpertsDownQ4Impl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> output, int T, int E, int K, int N, int threads)
    {
        int n0 = Grid.IdxX / T * 4, token = Grid.IdxX % T, P = T * E, nsb = K >> 8, rowW = nsb * 9, row = nsb * 4;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = Group.IdxX; u < E * row; u += threads)
        {
            int e = u / row, v = u - e * row, p = token * E + e, sb = v >> 2, t = v & 3;
            float we = Interop.IntAsFloat((uint)plan[P + p]);
            var s = Unit4Q4K(x4, w, plan[p] + n0 * rowW + sb * 9, rowW, t, plan[2 * P + p] * (K >> 2) + (sb << 6) + 16 * t);
            a += we * s.A; b += we * s.B; c += we * s.C; d += we * s.D;
        }
        SumOfGroup(new Vec4LoadMatMul.F4 { A = a, B = b, C = c, D = d }, output, token * N + n0, threads);
    }
    private static void ExpertsDownQ5Impl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView<W16> w, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> output, int T, int E, int K, int N, int threads)
    {
        int n0 = Grid.IdxX / T * 4, token = Grid.IdxX % T, P = T * E, nsb = K >> 8, rowW = nsb * 11, row = nsb * 4;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = Group.IdxX; u < E * row; u += threads)
        {
            int e = u / row, v = u - e * row, p = token * E + e, sb = v >> 2, t = v & 3;
            float we = Interop.IntAsFloat((uint)plan[P + p]);
            var s = Unit4Q5K(x4, w, plan[p] + n0 * rowW + sb * 11, rowW, t, plan[2 * P + p] * (K >> 2) + (sb << 6) + 16 * t);
            a += we * s.A; b += we * s.B; c += we * s.C; d += we * s.D;
        }
        SumOfGroup(new Vec4LoadMatMul.F4 { A = a, B = b, C = c, D = d }, output, token * N + n0, threads);
    }
    private static void ExpertsDownQ6Impl(ArrayView<Vec4LoadMatMul.F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<int, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> output, int T, int E, int K, int N, int threads)
    {
        int n0 = Grid.IdxX / T * 4, token = Grid.IdxX % T, P = T * E, nsb = K >> 8, rowB = nsb * 210, row = nsb * 16;
        float a = 0f, b = 0f, c = 0f, d = 0f;
        for (int u = Group.IdxX; u < E * row; u += threads)
        {
            int e = u / row, v = u - e * row, p = token * E + e, sb = v >> 4, h = (v >> 3) & 1, l = (v & 7) << 2;
            float we = Interop.IntAsFloat((uint)plan[P + p]);
            var m = w.SubView((long)plan[p] * (ExpertUnit / 4), (long)N * rowB / 4);
            var s = Unit4Q6K(x4, m, n0 * rowB + sb * 210, rowB, h, l, plan[2 * P + p] * (K >> 2) + (((sb << 8) + (h << 7) + l) >> 2));
            a += we * s.A; b += we * s.B; c += we * s.C; d += we * s.D;
        }
        SumOfGroup(new Vec4LoadMatMul.F4 { A = a, B = b, C = c, D = d }, output, token * N + n0, threads);
    }
}
