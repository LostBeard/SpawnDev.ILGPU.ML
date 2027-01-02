using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// Several tokens (a check of drafts) times a Q4_0 matrix on packed dot products, above all for WebGPU, where such rows ran a thread for each output (GemvRowsImpl): 5 rows of 12288 -> 1536 took 5 times as long as one (Chrome, RTX 4070, 2026-12-31).
// The layout of PackedRows: a thread has one unit of 64 weights of eight outputs. It reads them once and keeps them, then takes one row after another: the card waits for weights, not for arithmetic. Each row goes through the same operations in the same
// order as in the kernel for one row, so it has the bits it has alone, and a check chooses what single steps would.
public partial class FusedDequantMatMul
{
    /// <summary>How a kernel for tokens reads 64 inputs, and what it makes of them and 64 weights: a type, so that each form has a kernel of its own.</summary>
    internal interface ITokenInputs<TU> where TU : unmanaged
    {
        /// <summary>The inputs of a unit; <paramref name="unit"/> counts through all rows.</summary>
        TU Read(ArrayView<W16> x16, int unit);
        /// <summary>One output's share.</summary>
        float Q40(Nine w, TU x);
        float Q4K(Twelve w, TU x);
    }

    /// <summary>16 bits, as <see cref="PackedRows"/> has them.</summary>
    internal struct In16 : ITokenInputs<Unit16Bits>
    {
        public readonly Unit16Bits Read(ArrayView<W16> x16, int unit) => new() { L = Ready32(x16, unit * 10), H = Ready32(x16, unit * 10 + 5) };
        public readonly float Q40(Nine w, Unit16Bits x) => UnitQ40(w, x.L, x.H);
        public readonly float Q4K(Twelve w, Unit16Bits x)
        {
            W16 u = new() { a = w.A, b = w.B, c = w.C, d = w.D }, v = new() { a = w.E, b = w.F, c = w.G, d = w.H };
            return w.S0 * (x.L.Step * Sum32(u, v, 0, x.L)) + w.S1 * (x.H.Step * Sum32(u, v, 4, x.H)) - (w.M0 * x.L.Sum + w.M1 * x.H.Sum);
        }
    }
    internal struct Unit16Bits { internal Bytes16 L, H; }

    /// <summary>8 bits, a step for 32 inputs, as llama.cpp's q8_1.</summary>
    internal struct In8 : ITokenInputs<Unit8Bits>
    {
        public readonly Unit8Bits Read(ArrayView<W16> x16, int unit)
        {
            var from = x16.AsAligned16(); int at = unit * 5; W16 a = from[at], b = from[at + 1], c = from[at + 2], d = from[at + 3], e = from[at + 4];
            return new Unit8Bits { A = (uint)a.a, B = (uint)a.b, C = (uint)a.c, D = (uint)a.d, E = (uint)b.a, F = (uint)b.b, G = (uint)b.c, H = (uint)b.d, I = (uint)c.a, J = (uint)c.b, K = (uint)c.c, L = (uint)c.d, M = (uint)d.a, N = (uint)d.b, O = (uint)d.c, P = (uint)d.d,
                Step0 = Interop.IntAsFloat((uint)e.a), Sum0 = Interop.IntAsFloat((uint)e.b), Step1 = Interop.IntAsFloat((uint)e.c), Sum1 = Interop.IntAsFloat((uint)e.d) };
        }
        public readonly float Q40(Nine w, Unit8Bits x)
        {
            int s0 = Sum8(Shifted(w.A, w.B), Shifted(w.B, w.C), Shifted(w.C, w.D), Shifted(w.D, w.E), x.A, x.B, x.C, x.D, x.E, x.F, x.G, x.H), s1 = Sum8(w.F, w.G, w.H, w.I, x.I, x.J, x.K, x.L, x.M, x.N, x.O, x.P);
            return TwoBlocks(w, x.Step0, s0, x.Sum0, x.Step1, s1, x.Sum1);
        }
        public readonly float Q4K(Twelve w, Unit8Bits x)
            => w.S0 * (x.Step0 * Sum8K(w, 0, x.A, x.B, x.C, x.D, x.E, x.F, x.G, x.H)) + w.S1 * (x.Step1 * Sum8K(w, 4, x.I, x.J, x.K, x.L, x.M, x.N, x.O, x.P)) - (w.M0 * x.Sum0 + w.M1 * x.Sum1);
    }
    internal struct Unit8Bits { internal uint A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P; internal float Step0, Sum0, Step1, Sum1; }

    // a block's 32 half bytes times 32 signed bytes: the low halves are weights 0..15
    private static int Sum8(int p, int q, int r, int s, uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h)
    {
        const uint m = 0x0F0F0F0Fu;
        int o = IntrinsicMath.Dot4I8Packed(a, (uint)p & m, 0); o = IntrinsicMath.Dot4I8Packed(b, (uint)q & m, o); o = IntrinsicMath.Dot4I8Packed(c, (uint)r & m, o); o = IntrinsicMath.Dot4I8Packed(d, (uint)s & m, o);
        o = IntrinsicMath.Dot4I8Packed(e, (uint)p >> 4 & m, o); o = IntrinsicMath.Dot4I8Packed(f, (uint)q >> 4 & m, o); o = IntrinsicMath.Dot4I8Packed(g, (uint)r >> 4 & m, o); return IntrinsicMath.Dot4I8Packed(h, (uint)s >> 4 & m, o);
    }

    /// <summary>The nine words of a Q4_0 unit (two blocks of 18 bytes).</summary>
    internal struct Nine { internal int A, B, C, D, E, F, G, H, I; }
    private static Nine NineAt(ArrayView<int> w, int at) => new() { A = w[at], B = w[at + 1], C = w[at + 2], D = w[at + 3], E = w[at + 4], F = w[at + 5], G = w[at + 6], H = w[at + 7], I = w[at + 8] };
    private static int Shifted(int a, int b) => (int)((uint)a >> 16 | (uint)b << 16);
    // Which of the operations are fused is written out: left to the compiler, NVIDIA's OpenCL chose differently in the kernels for one row and for several (last bits, 2026-12-31). 8 * a sum is exact. MultiplyAddEstimate: the device's own instruction, where FusedMultiplyAdd is computed with integers in a browser, minutes of compiling here
    private static float TwoBlocks(Nine w, float step0, int s0, float sum0, float step1, int s1, float sum1)
        => float.MultiplyAddEstimate(HalfBits(w.A & 0xFFFF), float.MultiplyAddEstimate(step0, s0, -8f * sum0), HalfBits((w.E >> 16) & 0xFFFF) * float.MultiplyAddEstimate(step1, s1, -8f * sum1));
    // d of the first block in the low half of the first word, its quants half a word off, d of the second block in the high half of the fifth, its quants in the last four. A weight is d * (half byte - 8)
    private static float UnitQ40(Nine w, Bytes16 l, Bytes16 h)
    {
        int s0 = SumBlock(Shifted(w.A, w.B), Shifted(w.B, w.C), Shifted(w.C, w.D), Shifted(w.D, w.E), l), s1 = SumBlock(w.F, w.G, w.H, w.I, h);
        return TwoBlocks(w, l.Step, s0, l.Sum, h.Step, s1, h.Sum);
    }

    private readonly Dictionary<(bool Eight, bool One), Action<KernelConfig, ArrayView<W16>, ArrayView<int>, FV, int, int, int, int>> _tokensQ40 = new();
    private readonly Dictionary<(bool Eight, GateKind, bool One), Action<KernelConfig, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, int, int, int, int>> _tokensGatedQ40 = new();
    private Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, FV, int, int, int, int, int>? _tokensShapedQ40;

    /// <summary>A model in the browser that checks its own drafts: one token runs on the same kernels as several, for each has the bits it has alone only there. Set when a draft model is attached (InferenceSession.AttachDraftModel).</summary>
    internal bool TokensAlike { get; set; }
    /// <summary>Those kernels take their inputs in 8 bits, as llama.cpp does, or in 16 (<see cref="Rounding"/>).</summary>
    internal static bool TokensIn8Bits => Rounding == ProductRounding.LikeLlamaCpp;
    /// <summary>
    /// Whether a single token's products take inputs of 8 bits on packed dot products, with a step for 32 values as llama.cpp's do (Q4_K, Q6_K, Q4_0). null: in the browser on the chips that run packed dot products by themselves
    /// (<see cref="PackedRows"/>), where <see cref="Rounding"/> allows it. Env GGUF_TOKEN8 = 1 / 0. MEASURED (Chrome, RTX 2060, 2026-12-31, us in a recorded step, 16 bits -> 8): Gemma 4 E4B, Q4_K gate and up 2560 -> 10240 131.5 -> 116.1,
    /// Q6_K 10240 -> 2560 114.6 -> 88.0 (fp32 inputs before), Q4_K head 1,414 -> 1,258; E2B, Q4_0 gate and up 89.3 -> 87.8, 12288 -> 1536 38.7 -> 35.4, Q6_K head 1,342 -> 1,093. Tokens a second: E4B 54.5 -> 60.6, E2B 89.6 -> 92.2.
    /// </summary>
    internal static bool? OneTokenIn8Bits = Environment.GetEnvironmentVariable("GGUF_TOKEN8") switch { "1" => true, "0" => false, _ => null };
    private bool OneIn8Bits => !ForceGenericRows && !RowsAlike && ShapedRows == null && !Int8ActGemv && _accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL
        && (OneTokenIn8Bits ?? _accelerator.AcceleratorType == AcceleratorType.WebGPU && PackedRows == null && TokensIn8Bits && PackedByItself);
    /// <summary>The types <see cref="TokensAlike"/> has kernels for.</summary>
    internal static bool HasTokensAlike(GGMLType type) => type is GGMLType.Q4_0 or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K or GGMLType.Q8_0;

    /// <summary>A few tokens of a matrix [N, K] have the bits each has alone in a model of <see cref="TokensAlike"/>: the types above in the sizes their kernels take, and unpacked values (tested with the real weights of Gemma 4, Gemma4E4B_CheckStep_HasTheBitsOfSingleSteps).</summary>
    internal static bool HasTokensAlike(GGMLType type, long K, long N) => type is GGMLType.F16 or GGMLType.BF16 or GGMLType.F32 || HasTokensAlike(type) && N % 4 == 0 && K % (type is GGMLType.Q8_0 or GGMLType.Q4_0 ? 64 : 256) == 0;
    /// <summary>Whether several tokens cost clearly less than one after another on this device.</summary>
    internal static bool TokensServe(Accelerator accelerator) => accelerator.AcceleratorType == AcceleratorType.WebGPU && (PackedRows ?? PacksByItself(accelerator));

    // 1 to 8 rows in a model of TokensAlike. Which kernel it is goes by the matrix alone, never by the number of rows.
    private bool TryTokensAlike(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type, string? row)
    {
        if (M == 1 && !TokensAlike && OneIn8Bits && (long)N * K >= (type == GGMLType.Q4_0 ? PackedQ40MinWeights : PackedMinWeights)) return type switch
        {
            GGMLType.Q4_0 => PackedTokensQ40(input, weight, output, 1, K, N, true, row), GGMLType.Q4_K => PackedTokensQ4K(input, weight, output, 1, K, N, true, row),
            GGMLType.Q6_K => PackedTokensQ6(input, weight, output, 1, K, N, true, row), GGMLType.Q5_K => PackedTokenQ5K(input, weight, output, K, N, row), _ => false,
        };
        if (!TokensAlike || M > RowsMax || ForceGenericRows) return false;
        bool packed = PackedRows ?? PackedByItself;     // the packed dot products only where they are faster
        return type == GGMLType.Q4_0 ? packed && (long)N * K >= PackedQ40MinWeights && PackedTokensQ40(input, weight, output, M, K, N, TokensIn8Bits, row) || ShapedTokensQ40(input, weight, output, M, K, N)
            : packed && (type == GGMLType.Q6_K && PackedTokensQ6(input, weight, output, M, K, N, TokensIn8Bits, row) || type == GGMLType.Q4_K && PackedTokensQ4K(input, weight, output, M, K, N, TokensIn8Bits, row))
            || HasTokensAlike(type) && N % 4 == 0 && (M == 1 ? TryShapedRow(input, weight, output, K, N, type) : TryShapedRows(input, weight, output, M, K, N, type));      // each row with the bits it has alone, Q8_0 in one launch
    }

    /// <summary>output [M, N] = input [M, K] x a Q4_0 matrix for a few rows, wherever one row runs on packed dot products by itself, or in the browser on the kernel laid out by shape: each row with the bits it has alone. False, and nothing launched, elsewhere.</summary>
    private bool TryTokensQ40(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, string? row)
    {
        if (ForceGenericRows || ShapedRows != null || _accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) return false;
        if (!RowsAlike && (PackedRows ?? (long)N * K >= PackedQ40MinWeights && PackedByItself) && PackedTokensQ40(input, weight, output, M, K, N, false, row)) return true;
        return _accelerator.AcceleratorType == AcceleratorType.WebGPU && TakesShaped(GGMLType.Q4_0, 1, K, N) && ShapedTokensQ40(input, weight, output, M, K, N);
    }

    /// <summary>1 to 8 rows on packed dot products, the inputs in 16 or 8 bits; false where the layout does not fit.</summary>
    internal bool PackedTokensQ40(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, bool eight, string? row = null)
    {
        int sets = PackedSets(K, _accelerator.MaxGroupSize.X); if (sets == 0 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 3) != 0) return false;
        if (!_tokensQ40.TryGetValue((eight, M == 1), out var kernel)) _tokensQ40[(eight, M == 1)] = kernel = _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<int>, FV, int, int, int, int>(M == 1 ? eight ? PackedTokenQ40Impl<In8, Unit8Bits> : PackedTokenQ40Impl<In16, Unit16Bits> : eight ? PackedTokensQ40Impl<In8, Unit8Bits> : PackedTokensQ40Impl<In16, Unit16Bits>);
        kernel(new KernelConfig((N + sets * EvenOutputs - 1) / (sets * EvenOutputs), sets * (K / 64)), TokenInputs(input, M * K, eight, row), weight.BaseView.Cast<int>(), output, M, K, N, sets);
        LastRowsKernel = $"q40-tokens{(eight ? 8 : 16)}-{sets}x{K / 64}"; return true;
    }

    /// <summary><see cref="TryPackedGatedRow"/> for a few rows of a Q4_0 pair, each with the bits it has alone.</summary>
    internal bool TryPackedGatedTokens(FV input, ArrayView1D<byte, Stride1D.Dense> wGate, ArrayView1D<byte, Stride1D.Dense> wUp, GGMLType type, FV output, int M, int K, int N, GateKind gate, string? row = null)
        => RoundAll != 0 ? false : TokensAlike ? GatedProducts && (PackedRows ?? PackedByItself) && M <= RowsMax && !ForceGenericRows && (type == GGMLType.Q4_0 ? PackedGatedTokensQ40(input, wGate, wUp, output, M, K, N, gate, TokensIn8Bits, row) : type == GGMLType.Q4_K && PackedGatedTokensQ4K(input, wGate, wUp, output, M, K, N, gate, TokensIn8Bits, row))
            : GatedProducts && type == GGMLType.Q4_0 && M <= RowsMax && !RowsAlike && !ForceGenericRows && ShapedRows == null && !Int8ActGemv && _accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU
            && (PackedRows ?? (long)N * K >= PackedQ40MinWeights && PackedByItself) && PackedGatedTokensQ40(input, wGate, wUp, output, M, K, N, gate, false, row);

    /// <summary>1 to 8 rows of a gate and an up matrix with their activation, the inputs in 16 or 8 bits; false where the layout does not fit.</summary>
    internal bool PackedGatedTokensQ40(FV input, ArrayView1D<byte, Stride1D.Dense> wGate, ArrayView1D<byte, Stride1D.Dense> wUp, FV output, int M, int K, int N, GateKind gate, bool eight, string? row = null)
    {
        int sets = PackedSets(K, _accelerator.MaxGroupSize.X); long At(IContiguousArrayView v) => v.IndexInBytes;
        if (gate == GateKind.None || sets == 0 || (At(input.BaseView) & 15) != 0 || ((At(wGate.BaseView) | At(wUp.BaseView)) & 3) != 0) return false;
        if (!_tokensGatedQ40.TryGetValue((eight, gate, M == 1), out var kernel)) _tokensGatedQ40[(eight, gate, M == 1)] = kernel = gate switch
        {
            GateKind.Silu => eight ? GatedTokens<In8, Unit8Bits, Gates.Silu>(M == 1) : GatedTokens<In16, Unit16Bits, Gates.Silu>(M == 1),
            GateKind.GeluTanh => eight ? GatedTokens<In8, Unit8Bits, Gates.GeluTanh>(M == 1) : GatedTokens<In16, Unit16Bits, Gates.GeluTanh>(M == 1),
            _ => eight ? GatedTokens<In8, Unit8Bits, Gates.Gelu>(M == 1) : GatedTokens<In16, Unit16Bits, Gates.Gelu>(M == 1),
        };
        kernel(new KernelConfig((N + sets * 4 - 1) / (sets * 4), sets * (K / 64)), TokenInputs(input, M * K, eight, row), wGate.BaseView.Cast<int>(), wUp.BaseView.Cast<int>(), output, M, K, N, sets);
        LastRowsKernel = $"q40-gated-tokens{(eight ? 8 : 16)}-{sets}x{K / 64}"; return true;
    }
    private Action<KernelConfig, ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, int, int, int, int> GatedTokens<TI, TU, TG>(bool one) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<int>, ArrayView<int>, FV, int, int, int, int>(one ? PackedGatedTokenQ40Impl<TI, TU, TG> : PackedGatedTokensQ40Impl<TI, TU, TG>);

    /// <summary>A few rows on the kernel for one row that is laid out by shape (<see cref="TryShapedRow"/>), for the small matrices that packed inputs do not pay for: one launch in place of one a row.</summary>
    internal bool ShapedTokensQ40(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N)
    {
        var (lanes, sets) = ShapeOf(GGMLType.Q4_0, K, N, _accelerator.MaxGroupSize.X, _accelerator.AcceleratorType == AcceleratorType.Cuda, EvenByItself);
        if (lanes == 0 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 3) != 0) return false;
        _tokensShapedQ40 ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, FV, int, int, int, int, int>(ShapedTokensQ40Impl);
        _tokensShapedQ40(new KernelConfig((N / 4 + sets - 1) / sets, lanes * sets), input.SubView(0, (long)M * K).BaseView.Cast<F4>(), weight.Cast<byte, int>(), output, M, K, N, lanes, sets);
        LastRowsKernel = $"shaped-tokens-Q4_0-{lanes}x{sets}"; return true;
    }

    // ---- Q4_K ----
    /// <summary>A Q4_K unit: 32 bytes whose low halves are the first 32 weights, and what those and the other 32 are multiplied by and have taken off.</summary>
    internal struct Twelve { internal int A, B, C, D, E, F, G, H; internal float S0, S1, M0, M1; }
    private static Twelve TwelveAt(ArrayView<W16> w16, int super, int t)
    {
        var w = w16.AsAligned16(); W16 head = w[super], u = w[super + 1 + 2 * t], v = w[super + 2 + 2 * t]; float d = HalfBits(head.a & 0xFFFF), dmin = HalfBits((head.a >> 16) & 0xFFFF);
        int s0 = ScaleMinRegs(head.b, head.c, head.d, 2 * t), s1 = ScaleMinRegs(head.b, head.c, head.d, 2 * t + 1);
        return new Twelve { A = u.a, B = u.b, C = u.c, D = u.d, E = v.a, F = v.b, G = v.c, H = v.d, S0 = d * (s0 & 0xFF), S1 = d * (s1 & 0xFF), M0 = dmin * (s0 >> 8), M1 = dmin * (s1 >> 8) };
    }
    private static int Sum8K(Twelve w, int from, uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h)
    {
        const uint m = 0x0F0F0F0Fu;
        int o = IntrinsicMath.Dot4I8Packed(a, (uint)w.A >> from & m, 0); o = IntrinsicMath.Dot4I8Packed(b, (uint)w.B >> from & m, o); o = IntrinsicMath.Dot4I8Packed(c, (uint)w.C >> from & m, o); o = IntrinsicMath.Dot4I8Packed(d, (uint)w.D >> from & m, o);
        o = IntrinsicMath.Dot4I8Packed(e, (uint)w.E >> from & m, o); o = IntrinsicMath.Dot4I8Packed(f, (uint)w.F >> from & m, o); o = IntrinsicMath.Dot4I8Packed(g, (uint)w.G >> from & m, o); return IntrinsicMath.Dot4I8Packed(h, (uint)w.H >> from & m, o);
    }

    private readonly Dictionary<(bool Eight, bool One), Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, FV, int, int, int, int>> _tokensQ4K = new();
    private readonly Dictionary<(bool Eight, GateKind, bool One), Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, FV, int, int, int, int>> _tokensGatedQ4K = new();

    /// <summary>1 to 8 rows times a Q4_K matrix on packed dot products, the inputs in 16 or 8 bits; false where the layout does not fit. A row has the same bits whatever the number of rows.</summary>
    internal bool PackedTokensQ4K(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, bool eight, string? row = null)
    {
        int sets = K % 256 == 0 ? PackedSets(K, _accelerator.MaxGroupSize.X) : 0; if (sets == 0 || ((((IContiguousArrayView)input.BaseView).IndexInBytes | ((IContiguousArrayView)weight.BaseView).IndexInBytes) & 15) != 0) return false;
        int groups = (N + sets * 4 - 1) / (sets * 4); if (groups > 65535) return false;
        if (!_tokensQ4K.TryGetValue((eight, M == 1), out var kernel)) _tokensQ4K[(eight, M == 1)] = kernel = _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<W16>, FV, int, int, int, int>(M == 1 ? eight ? PackedTokenQ4KImpl<In8, Unit8Bits> : PackedTokenQ4KImpl<In16, Unit16Bits> : eight ? PackedTokensQ4KImpl<In8, Unit8Bits> : PackedTokensQ4KImpl<In16, Unit16Bits>);
        kernel(new KernelConfig(groups, sets * (K / 64)), TokenInputs(input, M * K, eight, row), weight.BaseView.Cast<W16>(), output, M, K, N, sets);
        LastRowsKernel = $"q4k-tokens{(eight ? 8 : 16)}-{sets}x{K / 64}"; return true;
    }

    /// <summary>1 to 8 rows of a Q4_K gate and up matrix with their activation.</summary>
    internal bool PackedGatedTokensQ4K(FV input, ArrayView1D<byte, Stride1D.Dense> wGate, ArrayView1D<byte, Stride1D.Dense> wUp, FV output, int M, int K, int N, GateKind gate, bool eight, string? row = null)
    {
        int sets = K % 256 == 0 ? PackedSets(K, _accelerator.MaxGroupSize.X) : 0; long At(IContiguousArrayView v) => v.IndexInBytes;
        if (gate == GateKind.None || sets == 0 || ((At(input.BaseView) | At(wGate.BaseView) | At(wUp.BaseView)) & 15) != 0) return false;
        if (!_tokensGatedQ4K.TryGetValue((eight, gate, M == 1), out var kernel)) _tokensGatedQ4K[(eight, gate, M == 1)] = kernel = gate switch
        {
            GateKind.Silu => eight ? GatedTokensQ4K<In8, Unit8Bits, Gates.Silu>(M == 1) : GatedTokensQ4K<In16, Unit16Bits, Gates.Silu>(M == 1),
            GateKind.GeluTanh => eight ? GatedTokensQ4K<In8, Unit8Bits, Gates.GeluTanh>(M == 1) : GatedTokensQ4K<In16, Unit16Bits, Gates.GeluTanh>(M == 1),
            _ => eight ? GatedTokensQ4K<In8, Unit8Bits, Gates.Gelu>(M == 1) : GatedTokensQ4K<In16, Unit16Bits, Gates.Gelu>(M == 1),
        };
        kernel(new KernelConfig((N + sets * 4 - 1) / (sets * 4), sets * (K / 64)), TokenInputs(input, M * K, eight, row), wGate.BaseView.Cast<W16>(), wUp.BaseView.Cast<W16>(), output, M, K, N, sets);
        LastRowsKernel = $"q4k-gated-tokens{(eight ? 8 : 16)}-{sets}x{K / 64}"; return true;
    }
    private Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, FV, int, int, int, int> GatedTokensQ4K<TI, TU, TG>(bool one) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<W16>, ArrayView<W16>, FV, int, int, int, int>(one ? PackedGatedTokenQ4KImpl<TI, TU, TG> : PackedGatedTokensQ4KImpl<TI, TU, TG>);

    // One row: the same operations, but each output's weights are used as soon as they are read. The kernels for more rows keep all of them, 48 bytes for each output, which took a gated pair of 2560 -> 10240 from 73 us to 93 (Chrome, RTX 4070, 2026-12-31).
    private static void PackedTokenQ4KImpl<TI, TU>(ArrayView<W16> x16, ArrayView<W16> w, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4, t = unit & 3, row = (K >> 8) * 9;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); F4 o = default;
        if (n < N)
        {
            int so = n * row + (unit >> 2) * 9; var x = inputs.Read(x16, unit); o.A = inputs.Q4K(TwelveAt(w, so, t), x);
            if (n + 1 < N) o.B = inputs.Q4K(TwelveAt(w, so + row, t), x); if (n + 2 < N) o.C = inputs.Q4K(TwelveAt(w, so + 2 * row, t), x); if (n + 3 < N) o.D = inputs.Q4K(TwelveAt(w, so + 3 * row, t), x);
        }
        cells[set * units + unit] = o;
        Group.Barrier();
        EvenStore(cells, output, tid, units, sets, first, N);
    }

    private static void PackedGatedTokenQ4KImpl<TI, TU, TG>(ArrayView<W16> x16, ArrayView<W16> wGate, ArrayView<W16> wUp, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged where TG : unmanaged, IGate
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4, t = unit & 3, row = (K >> 8) * 9;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); F4 gate = default, up = default;
        if (n < N)
        {
            int so = n * row + (unit >> 2) * 9; var x = inputs.Read(x16, unit); gate.A = inputs.Q4K(TwelveAt(wGate, so, t), x); up.A = inputs.Q4K(TwelveAt(wUp, so, t), x);
            if (n + 1 < N) { gate.B = inputs.Q4K(TwelveAt(wGate, so + row, t), x); up.B = inputs.Q4K(TwelveAt(wUp, so + row, t), x); }
            if (n + 2 < N) { gate.C = inputs.Q4K(TwelveAt(wGate, so + 2 * row, t), x); up.C = inputs.Q4K(TwelveAt(wUp, so + 2 * row, t), x); }
            if (n + 3 < N) { gate.D = inputs.Q4K(TwelveAt(wGate, so + 3 * row, t), x); up.D = inputs.Q4K(TwelveAt(wUp, so + 3 * row, t), x); }
        }
        cells[2 * set * units + unit] = gate; cells[(2 * set + 1) * units + unit] = up;
        Group.Barrier();
        GatedStore<TG>(cells, output, tid, units, sets, first, N);
    }

    private static void PackedTokensQ4KImpl<TI, TU>(ArrayView<W16> x16, ArrayView<W16> w, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4, t = unit & 3, row = (K >> 8) * 9;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); Twelve a = default, b = default, c = default, d = default;
        if (n < N) { int so = n * row + (unit >> 2) * 9; a = TwelveAt(w, so, t); if (n + 1 < N) b = TwelveAt(w, so + row, t); if (n + 2 < N) c = TwelveAt(w, so + 2 * row, t); if (n + 3 < N) d = TwelveAt(w, so + 3 * row, t); }
        for (int m = 0; m < M; m++)
        {
            F4 o = default;
            if (n < N) { var x = inputs.Read(x16, m * units + unit); o.A = inputs.Q4K(a, x); o.B = inputs.Q4K(b, x); o.C = inputs.Q4K(c, x); o.D = inputs.Q4K(d, x); }
            cells[set * units + unit] = o;
            Group.Barrier();
            EvenStore(cells, output.SubView(m * N, N), tid, units, sets, first, N);
            Group.Barrier();
        }
    }

    private static void PackedGatedTokensQ4KImpl<TI, TU, TG>(ArrayView<W16> x16, ArrayView<W16> wGate, ArrayView<W16> wUp, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged where TG : unmanaged, IGate
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4, t = unit & 3, row = (K >> 8) * 9;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); Twelve a = default, b = default, c = default, d = default, e = default, f = default, g = default, h = default;
        if (n < N)
        {
            int so = n * row + (unit >> 2) * 9; a = TwelveAt(wGate, so, t); e = TwelveAt(wUp, so, t); if (n + 1 < N) { b = TwelveAt(wGate, so + row, t); f = TwelveAt(wUp, so + row, t); }
            if (n + 2 < N) { c = TwelveAt(wGate, so + 2 * row, t); g = TwelveAt(wUp, so + 2 * row, t); } if (n + 3 < N) { d = TwelveAt(wGate, so + 3 * row, t); h = TwelveAt(wUp, so + 3 * row, t); }
        }
        for (int m = 0; m < M; m++)
        {
            F4 gate = default, up = default;
            if (n < N)
            {
                var x = inputs.Read(x16, m * units + unit); gate.A = inputs.Q4K(a, x); gate.B = inputs.Q4K(b, x); gate.C = inputs.Q4K(c, x); gate.D = inputs.Q4K(d, x);
                up.A = inputs.Q4K(e, x); up.B = inputs.Q4K(f, x); up.C = inputs.Q4K(g, x); up.D = inputs.Q4K(h, x);
            }
            cells[2 * set * units + unit] = gate; cells[(2 * set + 1) * units + unit] = up;
            Group.Barrier();
            GatedStore<TG>(cells, output.SubView(m * N, N), tid, units, sets, first, N);
            Group.Barrier();
        }
    }

    // ---- Q5_K ----
    // Q4_K's super-block with 32 bytes more behind the head: byte i holds the fifth bit of the eight weights i + 32 * b
    private Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, FV, int, int, int>? _tokenQ5K;

    /// <summary>One row times a Q5_K matrix on packed dot products, the inputs in 8 bits; false where the layout does not fit.</summary>
    internal bool PackedTokenQ5K(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int K, int N, string? row = null)
    {
        int sets = K % 256 == 0 ? PackedSets(K, _accelerator.MaxGroupSize.X) : 0; if (sets == 0 || ((((IContiguousArrayView)input.BaseView).IndexInBytes | ((IContiguousArrayView)weight.BaseView).IndexInBytes) & 15) != 0) return false;
        int groups = (N + sets * 4 - 1) / (sets * 4); if (groups > 65535) return false;
        _tokenQ5K ??= _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<W16>, FV, int, int, int>(PackedTokenQ5KImpl);
        _tokenQ5K(new KernelConfig(groups, sets * (K / 64)), TokenInputs(input, K, true, row), weight.BaseView.Cast<W16>(), output, K, N, sets);
        LastRowsKernel = $"q5k-tokens8-{sets}x{K / 64}"; return true;
    }

    private static int Sum8Five(W16 u, W16 v, W16 high, W16 high2, int from, int bit, uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h)
    {
        int o = IntrinsicMath.Dot4I8Packed(a, FiveOf(u.a, from, high.a, bit), 0); o = IntrinsicMath.Dot4I8Packed(b, FiveOf(u.b, from, high.b, bit), o); o = IntrinsicMath.Dot4I8Packed(c, FiveOf(u.c, from, high.c, bit), o); o = IntrinsicMath.Dot4I8Packed(d, FiveOf(u.d, from, high.d, bit), o);
        o = IntrinsicMath.Dot4I8Packed(e, FiveOf(v.a, from, high2.a, bit), o); o = IntrinsicMath.Dot4I8Packed(f, FiveOf(v.b, from, high2.b, bit), o); o = IntrinsicMath.Dot4I8Packed(g, FiveOf(v.c, from, high2.c, bit), o); return IntrinsicMath.Dot4I8Packed(h, FiveOf(v.d, from, high2.d, bit), o);
    }
    private static uint FiveOf(int low, int from, int high, int bit) => ((uint)low >> from & 0x0F0F0F0Fu) | ((uint)high >> bit & 0x01010101u) << 4;

    private static float UnitQ5K(ArrayView<W16> w16, int super, int t, Unit8Bits x)
    {
        var w = w16.AsAligned16(); W16 head = w[super], high = w[super + 1], high2 = w[super + 2], u = w[super + 3 + 2 * t], v = w[super + 4 + 2 * t]; float d = HalfBits(head.a & 0xFFFF), dmin = HalfBits((head.a >> 16) & 0xFFFF);
        int s0 = ScaleMinRegs(head.b, head.c, head.d, 2 * t), s1 = ScaleMinRegs(head.b, head.c, head.d, 2 * t + 1);
        return d * (s0 & 0xFF) * (x.Step0 * Sum8Five(u, v, high, high2, 0, 2 * t, x.A, x.B, x.C, x.D, x.E, x.F, x.G, x.H)) + d * (s1 & 0xFF) * (x.Step1 * Sum8Five(u, v, high, high2, 4, 2 * t + 1, x.I, x.J, x.K, x.L, x.M, x.N, x.O, x.P))
            - (dmin * (s0 >> 8) * x.Sum0 + dmin * (s1 >> 8) * x.Sum1);
    }

    private static void PackedTokenQ5KImpl(ArrayView<W16> x16, ArrayView<W16> w, FV output, int K, int N, int sets)
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4, t = unit & 3, row = (K >> 8) * 11;
        var cells = SharedMemory.Allocate<F4>(EvenCells); F4 o = default;
        if (n < N)
        {
            int so = n * row + (unit >> 2) * 11; var x = default(In8).Read(x16, unit); o.A = UnitQ5K(w, so, t, x);
            if (n + 1 < N) o.B = UnitQ5K(w, so + row, t, x); if (n + 2 < N) o.C = UnitQ5K(w, so + 2 * row, t, x); if (n + 3 < N) o.D = UnitQ5K(w, so + 3 * row, t, x);
        }
        cells[set * units + unit] = o;
        Group.Barrier();
        EvenStore(cells, output, tid, units, sets, first, N);
    }

    // ---- Q6_K: the head ----
    // A super-block of 256 weights is 210 bytes: 128 with the low four bits, 32 weights of a half beside those 64 further on; 64 with the high two bits of four weights 32 apart; 16 signed scales, one for 16 weights; and d.
    // So a thread's 64 weights are four times 16, 32 apart, which share 12 words, and it takes 16 inputs out of each of four blocks of 32.
    /// <summary>How a Q6_K kernel for tokens reads 16 inputs, and what it makes of them and 16 weights.</summary>
    internal interface ISixInputs<TU> where TU : unmanaged
    {
        /// <summary>The first (<paramref name="t"/> = 0) or last 16 inputs of a block of 32; <paramref name="block"/> counts through all rows.</summary>
        TU Read(ArrayView<W16> x16, int block, int t);
        /// <summary>Four weights + 32, as they are kept for all rows.</summary>
        uint Kept(uint q);
        float Q6(uint a, uint b, uint c, uint d, TU x);
    }
    internal struct Half16 { internal uint A, B, C, D, E, F, G, H; internal float Step; internal int Less; }
    internal struct Half8 { internal uint A, B, C, D; internal float Step; }

    // the low bytes have no sign, and there is no product of bytes with and without one: the weights stay 0 to 63
    internal struct Six16 : ISixInputs<Half16>
    {
        public readonly Half16 Read(ArrayView<W16> x16, int block, int t)
        {
            var from = x16.AsAligned16(); int at = block * 5; W16 l = from[at + t], h = from[at + 2 + t], e = from[at + 4];
            return new Half16 { A = (uint)l.a, B = (uint)l.b, C = (uint)l.c, D = (uint)l.d, E = (uint)h.a, F = (uint)h.b, G = (uint)h.c, H = (uint)h.d, Step = Interop.IntAsFloat((uint)e.a), Less = 32 * (t == 0 ? e.c : e.d) };
        }
        public readonly uint Kept(uint q) => q;
        public readonly float Q6(uint a, uint b, uint c, uint d, Half16 x)
        {
            uint low = IntrinsicMath.Dot4U8Packed(x.A, a, 0u); low = IntrinsicMath.Dot4U8Packed(x.B, b, low); low = IntrinsicMath.Dot4U8Packed(x.C, c, low); low = IntrinsicMath.Dot4U8Packed(x.D, d, low);
            int high = IntrinsicMath.Dot4I8Packed(x.E, a, 0); high = IntrinsicMath.Dot4I8Packed(x.F, b, high); high = IntrinsicMath.Dot4I8Packed(x.G, c, high); high = IntrinsicMath.Dot4I8Packed(x.H, d, high);
            return x.Step * (high * 256 + (int)low - x.Less);
        }
    }
    internal struct Six8 : ISixInputs<Half8>
    {
        public readonly Half8 Read(ArrayView<W16> x16, int block, int t)
        {
            var from = x16.AsAligned16(); int at = (block >> 1) * 5, second = block & 1; W16 l = from[at + 2 * second + t], e = from[at + 4];
            return new Half8 { A = (uint)l.a, B = (uint)l.b, C = (uint)l.c, D = (uint)l.d, Step = Interop.IntAsFloat((uint)(second == 0 ? e.a : e.c)) };
        }
        public readonly uint Kept(uint q) => ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;       // 32 less in each byte
        public readonly float Q6(uint a, uint b, uint c, uint d, Half8 x)
        {
            int o = IntrinsicMath.Dot4I8Packed(x.A, a, 0); o = IntrinsicMath.Dot4I8Packed(x.B, b, o); o = IntrinsicMath.Dot4I8Packed(x.C, c, o); return x.Step * IntrinsicMath.Dot4I8Packed(x.D, d, o);
        }
    }

    /// <summary>64 weights of one output, four a word, and what each 16 are multiplied by.</summary>
    internal struct Six64 { internal uint A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P; internal float S0, S1, S2, S3; }
    private static int SignedByte(int word, int from) => (word << (24 - from)) >> 24;

    // block: the super-block's number in the matrix (every second one begins in the middle of a word); h: its half; t: the first or the last 16 of each 32
    private static Six64 Six64At<TI, TU>(ArrayView<int> w, int block, int h, int t) where TI : unmanaged, ISixInputs<TU> where TU : unmanaged
    {
        var inputs = default(TI); int odd = block & 1, at = (block * 105) >> 1, qa = at + 16 * h + 4 * t, qb = qa + 8, qh = at + 32 + 8 * h + 4 * t, sc = at + 48 + 2 * h;
        int a0 = w[qa], a1 = w[qa + 1], a2 = w[qa + 2], a3 = w[qa + 3], b0 = w[qb], b1 = w[qb + 1], b2 = w[qb + 2], b3 = w[qb + 3], h0 = w[qh], h1 = w[qh + 1], h2 = w[qh + 2], h3 = w[qh + 3], s = w[sc], r = w[sc + 1], e = w[at + 52];
        if (odd != 0)
        {
            a0 = Shifted(a0, a1); a1 = Shifted(a1, a2); a2 = Shifted(a2, a3); a3 = Shifted(a3, w[qa + 4]); b0 = Shifted(b0, b1); b1 = Shifted(b1, b2); b2 = Shifted(b2, b3); b3 = Shifted(b3, w[qb + 4]);
            h0 = Shifted(h0, h1); h1 = Shifted(h1, h2); h2 = Shifted(h2, h3); h3 = Shifted(h3, w[qh + 4]); s = Shifted(s, r); r = Shifted(r, w[sc + 2]); e >>= 16;
        }
        float d = HalfBits(e & 0xFFFF); int by = 8 * t;
        return new Six64
        {
            A = inputs.Kept(SixOf(a0, 0, h0, 0)), B = inputs.Kept(SixOf(a1, 0, h1, 0)), C = inputs.Kept(SixOf(a2, 0, h2, 0)), D = inputs.Kept(SixOf(a3, 0, h3, 0)),
            E = inputs.Kept(SixOf(b0, 0, h0, 2)), F = inputs.Kept(SixOf(b1, 0, h1, 2)), G = inputs.Kept(SixOf(b2, 0, h2, 2)), H = inputs.Kept(SixOf(b3, 0, h3, 2)),
            I = inputs.Kept(SixOf(a0, 4, h0, 4)), J = inputs.Kept(SixOf(a1, 4, h1, 4)), K = inputs.Kept(SixOf(a2, 4, h2, 4)), L = inputs.Kept(SixOf(a3, 4, h3, 4)),
            M = inputs.Kept(SixOf(b0, 4, h0, 6)), N = inputs.Kept(SixOf(b1, 4, h1, 6)), O = inputs.Kept(SixOf(b2, 4, h2, 6)), P = inputs.Kept(SixOf(b3, 4, h3, 6)),
            S0 = d * SignedByte(s, by), S1 = d * SignedByte(s, by + 16), S2 = d * SignedByte(r, by), S3 = d * SignedByte(r, by + 16),
        };
    }
    private static uint SixOf(int low, int from, int high, int bit) => ((uint)low >> from & 0x0F0F0F0Fu) | ((uint)high >> bit & 0x03030303u) << 4;

    private static float UnitQ6<TI, TU>(Six64 w, TU a, TU b, TU c, TU d) where TI : unmanaged, ISixInputs<TU> where TU : unmanaged
    {
        var inputs = default(TI); return w.S0 * inputs.Q6(w.A, w.B, w.C, w.D, a) + w.S1 * inputs.Q6(w.E, w.F, w.G, w.H, b) + w.S2 * inputs.Q6(w.I, w.J, w.K, w.L, c) + w.S3 * inputs.Q6(w.M, w.N, w.O, w.P, d);
    }

    private readonly Dictionary<bool, Action<KernelConfig, ArrayView<W16>, ArrayView<int>, FV, int, int, int, int>> _tokensQ6 = new();

    /// <summary>1 to 8 rows times a Q6_K matrix on packed dot products, the inputs in 16 or 8 bits; false where the layout does not fit. A row has the same bits whatever the number of rows.</summary>
    internal bool PackedTokensQ6(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, bool eight, string? row = null)
    {
        int sets = K % 256 == 0 ? PackedSets(K, _accelerator.MaxGroupSize.X) : 0; if (sets == 0 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 3) != 0) return false;
        int groups = (N + sets * 4 - 1) / (sets * 4); if (groups > 65535) return false;
        if (!_tokensQ6.TryGetValue(eight, out var kernel)) _tokensQ6[eight] = kernel = _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<int>, FV, int, int, int, int>(eight ? PackedTokensQ6Impl<Six8, Half8> : PackedTokensQ6Impl<Six16, Half16>);
        kernel(new KernelConfig(groups, sets * (K / 64)), TokenInputs(input, M * K, eight, row), weight.BaseView.Cast<int>(), output, M, K, N, sets);
        LastRowsKernel = $"q6k-tokens{(eight ? 8 : 16)}-{sets}x{K / 64}"; return true;
    }

    private static void PackedTokensQ6Impl<TI, TU>(ArrayView<W16> x16, ArrayView<int> w, FV output, int M, int K, int N, int sets) where TI : unmanaged, ISixInputs<TU> where TU : unmanaged
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4, super = unit >> 2, h = (unit >> 1) & 1, t = unit & 1, blocks = K >> 8;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); Six64 a = default, b = default, c = default, d = default;
        if (n < N)
        {
            int at = n * blocks + super; a = Six64At<TI, TU>(w, at, h, t); if (n + 1 < N) b = Six64At<TI, TU>(w, at + blocks, h, t); if (n + 2 < N) c = Six64At<TI, TU>(w, at + 2 * blocks, h, t); if (n + 3 < N) d = Six64At<TI, TU>(w, at + 3 * blocks, h, t);
        }
        for (int m = 0; m < M; m++)
        {
            F4 o = default;
            if (n < N)
            {
                int block = (m * blocks + super) * 8 + 4 * h; TU x = inputs.Read(x16, block, t), y = inputs.Read(x16, block + 1, t), z = inputs.Read(x16, block + 2, t), v = inputs.Read(x16, block + 3, t);
                o.A = UnitQ6<TI, TU>(a, x, y, z, v); o.B = UnitQ6<TI, TU>(b, x, y, z, v); o.C = UnitQ6<TI, TU>(c, x, y, z, v); o.D = UnitQ6<TI, TU>(d, x, y, z, v);
            }
            cells[set * units + unit] = o;
            Group.Barrier();
            EvenStore(cells, output.SubView(m * N, N), tid, units, sets, first, N);
            Group.Barrier();
        }
    }

    // ---- the inputs ----
    private readonly Dictionary<int, (MemoryBuffer1D<int, Stride1D.Dense> Bytes, long Run, string? Row, (MemoryBuffer, long) Of)> _packedInputs8 = new();
    private Action<KernelConfig, ArrayView<F4>, ArrayView<int>, int>? _packInput8;

    /// <summary>All rows' <paramref name="values"/> inputs rounded in one launch, or as they were rounded for another product of the same rows (<see cref="PackedInput"/>).</summary>
    internal ArrayView<W16> TokenInputs(FV input, int values, bool eight, string? row)
    {
        if (!eight) return PackedInput(input, values, row);
        var x = input.SubView(0, (long)values).BaseView; var of = PlaceOf(input, values); long run = Graph.GraphExecutor.ForwardGeneration; int units = values / 64; if (row != null) _rowsRounded[(row, values)] = true;
        bool there = _packedInputs8.TryGetValue(values, out var last); if (!there) last.Bytes = RoundedBytes(values, true);
        if (!there || row == null || last.Row != row || last.Run != run || last.Of != of)
        {
            _packInput8 ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<int>, int>(PackInput8Impl);
            _packInput8(new KernelConfig((2 * units + 63) / 64, 64), x.Cast<F4>(), last.Bytes.View.BaseView, 2 * units); _packedInputs8[values] = (last.Bytes, run, row, of); PackedInputLaunches++;
        }
        return last.Bytes.View.BaseView.Cast<W16>();
    }

    private struct Signed32 { public uint A, B, C, D, E, F, G, H; public float Step, Sum; }

    // A thread for each block of 32, as in PackInputImpl: with one for a unit of 64 a launch took 12 us where the one for 16 bits takes 7 (Chrome, RTX 2060)
    private static void PackInput8Impl(ArrayView<F4> x4, ArrayView<int> to, int blocks)
    {
        int block = Grid.IdxX * Group.DimX + Group.IdxX; if (block >= blocks) return;
        var p = Signed32Of(x4, block * 8); int unit = (block >> 1) * 20, second = block & 1, at = unit + second * 8, step = unit + 16 + second * 2;
        to[at] = (int)p.A; to[at + 1] = (int)p.B; to[at + 2] = (int)p.C; to[at + 3] = (int)p.D; to[at + 4] = (int)p.E; to[at + 5] = (int)p.F; to[at + 6] = (int)p.G; to[at + 7] = (int)p.H;
        to[step] = (int)Interop.FloatAsInt(p.Step); to[step + 1] = (int)Interop.FloatAsInt(p.Sum);
    }

    private static Signed32 Signed32Of(ArrayView<F4> x4, int at)
    {
        var from = x4.AsAligned16(); F4 a = from[at], b = from[at + 1], c = from[at + 2], d = from[at + 3], e = from[at + 4], f = from[at + 5], g = from[at + 6], h = from[at + 7];
        float most = MathF.Max(MathF.Max(MathF.Max(Largest(a), Largest(b)), MathF.Max(Largest(c), Largest(d))), MathF.Max(MathF.Max(Largest(e), Largest(f)), MathF.Max(Largest(g), Largest(h))));
        float by = most > 1e-30f ? 127f / most : 0f; var o = new Signed32 { Step = most / 127f }; int sum = 0, p, q, r, s;
        p = Rounded(a.A * by); q = Rounded(a.B * by); r = Rounded(a.C * by); s = Rounded(a.D * by); o.A = LowBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(b.A * by); q = Rounded(b.B * by); r = Rounded(b.C * by); s = Rounded(b.D * by); o.B = LowBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(c.A * by); q = Rounded(c.B * by); r = Rounded(c.C * by); s = Rounded(c.D * by); o.C = LowBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(d.A * by); q = Rounded(d.B * by); r = Rounded(d.C * by); s = Rounded(d.D * by); o.D = LowBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(e.A * by); q = Rounded(e.B * by); r = Rounded(e.C * by); s = Rounded(e.D * by); o.E = LowBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(f.A * by); q = Rounded(f.B * by); r = Rounded(f.C * by); s = Rounded(f.D * by); o.F = LowBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(g.A * by); q = Rounded(g.B * by); r = Rounded(g.C * by); s = Rounded(g.D * by); o.G = LowBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(h.A * by); q = Rounded(h.B * by); r = Rounded(h.C * by); s = Rounded(h.D * by); o.H = LowBytes(p, q, r, s); sum += p + q + r + s;
        o.Sum = o.Step * (sum - unchecked(32 * RoundBits)); return o;
    }

    // ---- the kernels ----
    // One row of Q4_0, each output's weights used as soon as they are read: see PackedTokenQ4KImpl
    private static void PackedTokenQ40Impl<TI, TU>(ArrayView<W16> x16, ArrayView<int> w, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * EvenOutputs, n = first + set * EvenOutputs;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); F4 low = default, high = default;
        if (n < N)
        {
            int next = units * 9, so = (n * units + unit) * 9; var x = inputs.Read(x16, unit); low.A = inputs.Q40(NineAt(w, so), x);
            if (n + 1 < N) low.B = inputs.Q40(NineAt(w, so + next), x); if (n + 2 < N) low.C = inputs.Q40(NineAt(w, so + 2 * next), x); if (n + 3 < N) low.D = inputs.Q40(NineAt(w, so + 3 * next), x);
            if (n + 4 < N) high.A = inputs.Q40(NineAt(w, so + 4 * next), x); if (n + 5 < N) high.B = inputs.Q40(NineAt(w, so + 5 * next), x); if (n + 6 < N) high.C = inputs.Q40(NineAt(w, so + 6 * next), x); if (n + 7 < N) high.D = inputs.Q40(NineAt(w, so + 7 * next), x);
        }
        cells[2 * set * units + unit] = low; cells[(2 * set + 1) * units + unit] = high;
        Group.Barrier();
        EvenStore(cells, output, tid, units, 2 * sets, first, N);
    }

    private static void PackedGatedTokenQ40Impl<TI, TU, TG>(ArrayView<W16> x16, ArrayView<int> wGate, ArrayView<int> wUp, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged where TG : unmanaged, IGate
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); F4 gate = default, up = default;
        if (n < N)
        {
            int next = units * 9, so = (n * units + unit) * 9; var x = inputs.Read(x16, unit); gate.A = inputs.Q40(NineAt(wGate, so), x); up.A = inputs.Q40(NineAt(wUp, so), x);
            if (n + 1 < N) { gate.B = inputs.Q40(NineAt(wGate, so + next), x); up.B = inputs.Q40(NineAt(wUp, so + next), x); }
            if (n + 2 < N) { gate.C = inputs.Q40(NineAt(wGate, so + 2 * next), x); up.C = inputs.Q40(NineAt(wUp, so + 2 * next), x); }
            if (n + 3 < N) { gate.D = inputs.Q40(NineAt(wGate, so + 3 * next), x); up.D = inputs.Q40(NineAt(wUp, so + 3 * next), x); }
        }
        cells[2 * set * units + unit] = gate; cells[(2 * set + 1) * units + unit] = up;
        Group.Barrier();
        GatedStore<TG>(cells, output, tid, units, sets, first, N);
    }

    private static void PackedTokensQ40Impl<TI, TU>(ArrayView<W16> x16, ArrayView<int> w, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * EvenOutputs, n = first + set * EvenOutputs;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); Nine a = default, b = default, c = default, d = default, e = default, f = default, g = default, h = default;
        if (n < N)
        {
            int next = units * 9, so = (n * units + unit) * 9; a = NineAt(w, so); if (n + 1 < N) b = NineAt(w, so + next); if (n + 2 < N) c = NineAt(w, so + 2 * next); if (n + 3 < N) d = NineAt(w, so + 3 * next);
            if (n + 4 < N) e = NineAt(w, so + 4 * next); if (n + 5 < N) f = NineAt(w, so + 5 * next); if (n + 6 < N) g = NineAt(w, so + 6 * next); if (n + 7 < N) h = NineAt(w, so + 7 * next);
        }
        for (int m = 0; m < M; m++)
        {
            F4 low = default, high = default;
            if (n < N)
            {
                var x = inputs.Read(x16, m * units + unit); low.A = inputs.Q40(a, x); low.B = inputs.Q40(b, x); low.C = inputs.Q40(c, x); low.D = inputs.Q40(d, x);
                high.A = inputs.Q40(e, x); high.B = inputs.Q40(f, x); high.C = inputs.Q40(g, x); high.D = inputs.Q40(h, x);
            }
            cells[2 * set * units + unit] = low; cells[(2 * set + 1) * units + unit] = high;
            Group.Barrier();
            EvenStore(cells, output.SubView(m * N, N), tid, units, 2 * sets, first, N);
            Group.Barrier();
        }
    }

    private static void PackedGatedTokensQ40Impl<TI, TU, TG>(ArrayView<W16> x16, ArrayView<int> wGate, ArrayView<int> wUp, FV output, int M, int K, int N, int sets) where TI : unmanaged, ITokenInputs<TU> where TU : unmanaged where TG : unmanaged, IGate
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * 4, n = first + set * 4;
        var cells = SharedMemory.Allocate<F4>(EvenCells); var inputs = default(TI); Nine a = default, b = default, c = default, d = default, e = default, f = default, g = default, h = default;
        if (n < N)
        {
            int next = units * 9, so = (n * units + unit) * 9; a = NineAt(wGate, so); e = NineAt(wUp, so); if (n + 1 < N) { b = NineAt(wGate, so + next); f = NineAt(wUp, so + next); }
            if (n + 2 < N) { c = NineAt(wGate, so + 2 * next); g = NineAt(wUp, so + 2 * next); } if (n + 3 < N) { d = NineAt(wGate, so + 3 * next); h = NineAt(wUp, so + 3 * next); }
        }
        for (int m = 0; m < M; m++)
        {
            F4 gate = default, up = default;
            if (n < N)
            {
                var x = inputs.Read(x16, m * units + unit); gate.A = inputs.Q40(a, x); gate.B = inputs.Q40(b, x); gate.C = inputs.Q40(c, x); gate.D = inputs.Q40(d, x);
                up.A = inputs.Q40(e, x); up.B = inputs.Q40(f, x); up.C = inputs.Q40(g, x); up.D = inputs.Q40(h, x);
            }
            cells[2 * set * units + unit] = gate; cells[(2 * set + 1) * units + unit] = up;
            Group.Barrier();
            GatedStore<TG>(cells, output.SubView(m * N, N), tid, units, sets, first, N);
            Group.Barrier();
        }
    }

    private static void ShapedTokensQ40Impl(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, FV output, int M, int K, int N, int lanes, int sets)
    {
        int set = Group.IdxX / lanes, lane = Group.IdxX - set * lanes, n0 = (Grid.IdxX * sets + set) * 4, units = K >> 6, rowI = units * 9;
        var sh = SharedMemory.Allocate<float>(ShapedMostThreads * 4);
        for (int m = 0; m < M; m++)
        {
            float a = 0f, b = 0f, c = 0f, d = 0f;
            if (n0 < N)
                for (int u = lane; u < units; u += lanes)
                {
                    var s = Unit4Q40(x4, w, n0 * rowI + u * 9, rowI, (m * units + u) << 4);
                    a += s.A; b += s.B; c += s.C; d += s.D;
                }
            StoreRow(sh, a, b, c, d, m, output, N, lanes, sets);
        }
    }
}
