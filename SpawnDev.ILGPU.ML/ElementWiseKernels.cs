using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>Binary operations for GPU broadcast kernels.</summary>
public enum BroadcastOp { Add, Sub, Mul, Div, Pow, Less, Greater, Equal, LessOrEqual, GreaterOrEqual, And, Or, Xor, Min, Max, PRelu, Mod, BitwiseAnd, BitwiseOr, BitwiseXor, BitShiftLeft, BitShiftRight, FloorMod, IntDiv }

/// <summary>
/// Element-wise neural network operations: GELU, ReLU, Add, Mul, AddBias.
/// All use auto-grouped 1D kernels (no shared memory needed).
///
/// Future home: SpawnDev.ILGPU.ML
/// </summary>
public class ElementWiseKernels : IDisposable
{
    // The DelegateSpecialization arguments, built ONCE. Constructing one per launch allocated a delegate (and made
    // the launch path resolve that new delegate's Method every time) - MEASURED 2026-10-02, AOT CPU profile.
    private static class Specs
    {
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastAddOp = new(ElementWiseKernels.BroadcastAddOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastSubOp = new(ElementWiseKernels.BroadcastSubOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastMulOp = new(ElementWiseKernels.BroadcastMulOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastDivOp = new(ElementWiseKernels.BroadcastDivOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastPowOp = new(ElementWiseKernels.BroadcastPowOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastLessOp = new(ElementWiseKernels.BroadcastLessOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastGreaterOp = new(ElementWiseKernels.BroadcastGreaterOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastEqualOp = new(ElementWiseKernels.BroadcastEqualOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastLessOrEqualOp = new(ElementWiseKernels.BroadcastLessOrEqualOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastGreaterOrEqualOp = new(ElementWiseKernels.BroadcastGreaterOrEqualOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastAndOp = new(ElementWiseKernels.BroadcastAndOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastOrOp = new(ElementWiseKernels.BroadcastOrOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastXorOp = new(ElementWiseKernels.BroadcastXorOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastMinOp = new(ElementWiseKernels.BroadcastMinOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastMaxOp = new(ElementWiseKernels.BroadcastMaxOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastPReluOp = new(ElementWiseKernels.BroadcastPReluOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastIntDivOp = new(ElementWiseKernels.BroadcastIntDivOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastModOp = new(ElementWiseKernels.BroadcastModOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastFloorModOp = new(ElementWiseKernels.BroadcastFloorModOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastBitwiseAndOp = new(ElementWiseKernels.BroadcastBitwiseAndOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastBitwiseOrOp = new(ElementWiseKernels.BroadcastBitwiseOrOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastBitwiseXorOp = new(ElementWiseKernels.BroadcastBitwiseXorOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastBitShiftLeftOp = new(ElementWiseKernels.BroadcastBitShiftLeftOp);
        internal static readonly DelegateSpecialization<Func<float, float, float>> BroadcastBitShiftRightOp = new(ElementWiseKernels.BroadcastBitShiftRightOp);
        internal static readonly DelegateSpecialization<Func<float, float>> AcosOp = new(ElementWiseKernels.AcosOp);
        internal static readonly DelegateSpecialization<Func<float, float>> AcoshOp = new(ElementWiseKernels.AcoshOp);
        internal static readonly DelegateSpecialization<Func<float, float>> AsinOp = new(ElementWiseKernels.AsinOp);
        internal static readonly DelegateSpecialization<Func<float, float>> AsinhOp = new(ElementWiseKernels.AsinhOp);
        internal static readonly DelegateSpecialization<Func<float, float>> AtanOp = new(ElementWiseKernels.AtanOp);
        internal static readonly DelegateSpecialization<Func<float, float>> AtanhOp = new(ElementWiseKernels.AtanhOp);
        internal static readonly DelegateSpecialization<Func<float, float>> CoshOp = new(ElementWiseKernels.CoshOp);
        internal static readonly DelegateSpecialization<Func<float, float>> SinhOp = new(ElementWiseKernels.SinhOp);
        internal static readonly DelegateSpecialization<Func<float, float>> EluOp = new(ElementWiseKernels.EluOp);
        internal static readonly DelegateSpecialization<Func<float, float>> CeluOp = new(ElementWiseKernels.CeluOp);
        internal static readonly DelegateSpecialization<Func<float, float>> SeluOp = new(ElementWiseKernels.SeluOp);
        internal static readonly DelegateSpecialization<Func<float, float>> SoftplusOp = new(ElementWiseKernels.SoftplusOp);
        internal static readonly DelegateSpecialization<Func<float, float>> SoftsignOp = new(ElementWiseKernels.SoftsignOp);
        internal static readonly DelegateSpecialization<Func<float, float>> MishOp = new(ElementWiseKernels.MishOp);
        internal static readonly DelegateSpecialization<Func<float, float>> IsInfOp = new(ElementWiseKernels.IsInfOp);
    }

    private readonly Accelerator _accelerator;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _geluKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _reluKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _addKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _mulKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _addBiasKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _addRowBiasKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _broadcastMulKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _broadcastDivKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _broadcastSubKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>? _scaleKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _transposeLastTwoKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>>? _geluInPlaceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>>? _reluInPlaceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>>? _truncateInPlaceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float>? _scaleInPlaceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float>? _addScalarInPlaceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float>? _fillKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, DelegateSpecialization<Func<float, float, float>>>? _broadcastBinaryKernel;
    // Broadcast / Where strides params: one write-once device buffer per distinct content (see ContentParamBuffers).
    private Kernels.ContentParamBuffers<float>? _stridesParams;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _addInPlaceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>? _addScaledInPlaceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _concatLastDimKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _bilinearUpsampleKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _bilinearUpsampleACKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float, int>? _bicubicResizeKernel;

    public ElementWiseKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Broadcast/Where strides buffers held: one per DISTINCT strides content, not one per call (diagnostic).</summary>
    public int DistinctStridesBuffers => _stridesParams?.Count ?? 0;

    // ─────────────────────────────────────────────────────────────
    //  Kernel implementations
    // ─────────────────────────────────────────────────────────────

    /// <summary>
    /// GELU activation using erf approximation (matches PyTorch nn.GELU default):
    /// GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    /// </summary>
    private static void GELUImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        float x = input[idx];
        if (x > 10f) { output[idx] = x; return; }
        if (x < -10f) { output[idx] = 0f; return; }
        const float INV_SQRT2 = 0.7071067811865475f;
        float z = x * INV_SQRT2;
        float az = z < 0f ? -z : z;
        const float p = 0.3275911f;
        const float a1 = 0.254829592f;
        const float a2 = -0.284496736f;
        const float a3 = 1.421413741f;
        const float a4 = -1.453152027f;
        const float a5 = 1.061405429f;
        float t = 1f / (1f + p * az);
        float t2 = t * t;
        float t3 = t2 * t;
        float t4 = t3 * t;
        float t5 = t4 * t;
        float erfAbs = 1f - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * MathF.Exp(-az * az);
        float erf = z < 0f ? -erfAbs : erfAbs;
        output[idx] = 0.5f * x * (1f + erf);
    }

    /// <summary>ReLU: y = max(0, x)</summary>
    private static void ReLUImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        float x = input[idx];
        output[idx] = x > 0f ? x : 0f;
    }

    /// <summary>In-place ReLU: data[i] = max(0, data[i]). Single binding.</summary>
    private static void ReLUInPlaceImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data)
    {
        float x = data[idx];
        if (x < 0f) data[idx] = 0f;
    }

    /// <summary>Element-wise add: out = a + b</summary>
    private static void AddImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        output[idx] = a[idx] + b[idx];
    }

    /// <summary>Element-wise multiply: out = a * b</summary>
    private static void MulImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        output[idx] = a[idx] * b[idx];
    }

    /// <summary>
    /// Add bias to each row: output[r*C + c] = input[r*C + c] + bias[c].
    /// Used after MatMul for linear layers.
    /// </summary>
    private static void AddBiasImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data,  // in-place [rows * C]
        ArrayView1D<float, Stride1D.Dense> bias,   // [C]
        int C)
    {
        data[idx] += bias[idx % C];
    }

    /// <summary>
    /// Broadcast multiply: out[i] = a[i] * b[i % C].
    /// Used for LayerScale: gamma[C] broadcast across T rows.
    /// </summary>
    private static void BroadcastMulImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> scale,  // [C] — broadcast
        ArrayView1D<float, Stride1D.Dense> output,
        int C)
    {
        output[idx] = input[idx] * scale[idx % C];
    }

    private static void BroadcastDivImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> divisor, ArrayView1D<float, Stride1D.Dense> output, int C)
    {
        output[idx] = a[idx] / divisor[idx % C];
    }

    /// <summary>Per-ROW broadcast add, in place: data[i] += bias[i / rowLength]. Row-major [rows, rowLength].</summary>
    private static void AddRowBiasImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data,   // in-place [rows * rowLength]
        ArrayView1D<float, Stride1D.Dense> bias,    // [rows]
        int rowLength)
    {
        data[idx] += bias[idx / rowLength];
    }

    /// <summary>Broadcast subtract: out[i] = input[i] - sub[i % C]. The DequantizeLinear zero-point.</summary>
    private static void BroadcastSubImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> sub,     // [C] — broadcast
        ArrayView1D<float, Stride1D.Dense> output,
        int C)
    {
        output[idx] = input[idx] - sub[idx % C];
    }

    /// <summary>Scale all elements: out[i] = input[i] * scalar.</summary>
    private static void ScaleImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        float scalar)
    {
        output[idx] = input[idx] * scalar;
    }

    /// <summary>
    /// In-place GELU using erf approximation (matches PyTorch nn.GELU default / ONNX Erf subgraph):
    /// GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    /// erf approximated via Abramowitz &amp; Stegun (max error 1.5e-7).
    /// </summary>
    private static void GELUInPlaceImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data)
    {
        float x = data[idx];
        // For large |x|, GELU(x) ≈ x (positive) or 0 (negative)
        if (x > 10f) { return; }
        if (x < -10f) { data[idx] = 0f; return; }
        // erf(x/√2) via Abramowitz & Stegun 5-term approximation
        const float INV_SQRT2 = 0.7071067811865475f;
        float z = x * INV_SQRT2;
        float az = z < 0f ? -z : z; // |z|
        const float p = 0.3275911f;
        const float a1 = 0.254829592f;
        const float a2 = -0.284496736f;
        const float a3 = 1.421413741f;
        const float a4 = -1.453152027f;
        const float a5 = 1.061405429f;
        float t = 1f / (1f + p * az);
        float t2 = t * t;
        float t3 = t2 * t;
        float t4 = t3 * t;
        float t5 = t4 * t;
        float erfAbs = 1f - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * MathF.Exp(-az * az);
        float erf = z < 0f ? -erfAbs : erfAbs;
        data[idx] = 0.5f * x * (1f + erf);
    }

    // ═══════════════════════════════════════════════════════════
    //  Broadcast Binary Kernel (N-D stride-based, DelegateSpecialization)
    //  Supports arbitrary broadcast shapes up to 5D.
    //  Strides encode how each output index maps to input indices.
    //  Operation selected at dispatch time via DelegateSpecialization.
    // ═══════════════════════════════════════════════════════════

    static float BroadcastAddOp(float a, float b) => a + b;
    static float BroadcastSubOp(float a, float b) => a - b;
    static float BroadcastMulOp(float a, float b) => a * b;
    static float BroadcastDivOp(float a, float b) => a / b;                 // x / 0 is infinite, 0 / 0 is NaN: as ONNX has it, and as the other two division kernels here
    /// <summary>The quotient of two integers, cut off toward zero; 0 for a division by 0.</summary>
    internal static float BroadcastIntDivOp(float a, float b)
    {
        if (MathF.Abs(a) >= 2147483648f || MathF.Abs(b) >= 2147483648f) return b != 0f ? MathF.Truncate(a / b) : 0f;       // int64 values beyond an int: fp32 has no exact quotient for them anyway
        int ib = (int)b;
        return ib != 0 ? (int)a / ib : 0;
    }
    static float BroadcastPowOp(float a, float b) => MathF.Pow(a, b);
    // Comparison broadcast ops (return 1.0/0.0). Needed so Less/Greater/Equal actually compare on the GPU
    // N-D broadcast path — without these they silently fell through to Add, collapsing the CLIP causal mask.
    static float BroadcastLessOp(float a, float b) => a < b ? 1f : 0f;
    static float BroadcastGreaterOp(float a, float b) => a > b ? 1f : 0f;
    static float BroadcastEqualOp(float a, float b) => a == b ? 1f : 0f;
    static float BroadcastLessOrEqualOp(float a, float b) => a <= b ? 1f : 0f;
    static float BroadcastGreaterOrEqualOp(float a, float b) => a >= b ? 1f : 0f;
    // Logical ops on ONNX bool tensors (carried here as 0f/1f). These were MISSING from BroadcastOp, so
    // And/Or/Xor fell through to BroadcastBinaryOp's `gpuOp = BroadcastOp.Add` DEFAULT and silently performed
    // ADDITION on the GPU path. Whisper's causal mask then came back holding 1s and 2s instead of 0s and 1s -
    // but only once the operands stopped being CPU-resolvable, so short sequences took the correct CPU lambda
    // and long ones did not: the transcript started correctly and then degenerated into a repeating loop.
    // Written WITHOUT `&&`/`||`: these bodies are transpiled to GPU shaders (WGSL/GLSL/Wasm), and a
    // short-circuiting boolean operator is a control-flow construct there, not an arithmetic one. Reducing
    // each to a 0/1 indicator and combining with min/max/add keeps them pure arithmetic, which every
    // backend lowers identically.
    static float BroadcastAndOp(float a, float b)
    {
        float ia = a != 0f ? 1f : 0f, ib = b != 0f ? 1f : 0f;
        return ia * ib;
    }
    static float BroadcastOrOp(float a, float b)
    {
        float ia = a != 0f ? 1f : 0f, ib = b != 0f ? 1f : 0f;
        return ia + ib > 0f ? 1f : 0f;
    }
    static float BroadcastXorOp(float a, float b)
    {
        float ia = a != 0f ? 1f : 0f, ib = b != 0f ? 1f : 0f;
        return ia + ib == 1f ? 1f : 0f;
    }
    // Min/Max/PRelu had NO BroadcastOp member, so their broadcasting call sites fell through the same
    // `gpuOp = BroadcastOp.Add` default that made And/Or/Xor perform ADDITION on the GPU. The CPU lambda
    // handed to BroadcastBinaryOp is correct, and the both-inputs-constant branch uses it - so a small test
    // passes while the two GPU branches quietly add. That is why the selector no longer has a default:
    // omitting it is now a compile error rather than a wrong answer.
    static float BroadcastMinOp(float a, float b) => MathF.Min(a, b);
    static float BroadcastMaxOp(float a, float b) => MathF.Max(a, b);
    // PRelu(x, slope) = x >= 0 ? x : slope * x. Operand order matters: a is x, b is the slope.
    static float BroadcastPReluOp(float a, float b) => a >= 0f ? a : a * b;
    // Mod and the bitwise/shift family were in the same silently-adding group. ONNX carries integer tensors
    // through this float path, so each converts, operates, and converts back - the same expression the CPU
    // lambda at the call site uses, so the two paths cannot drift.
    // ONNX Mod fmod=1: truncated remainder, sign of the DIVIDEND (C fmod; exact in IEEE float).
    static float BroadcastModOp(float a, float b) => b != 0f ? a % b : 0f;
    // ONNX Mod fmod=0 (the default; integer inputs only, per the spec): floored remainder, sign of the DIVISOR
    // (Python %). Computed in INTEGERS: a float % is not exact on every backend (CUDA returned -7 % 3 = -1.0000005).
    static float BroadcastFloorModOp(float a, float b)
    {
        int ia = (int)a, ib = (int)b;
        if (ib == 0) return 0f;
        int r = ia % ib;
        if (r != 0 && (r < 0) != (ib < 0)) r += ib;
        return r;
    }
    static float BroadcastBitwiseAndOp(float a, float b) => (float)((int)a & (int)b);
    static float BroadcastBitwiseOrOp(float a, float b) => (float)((int)a | (int)b);
    static float BroadcastBitwiseXorOp(float a, float b) => (float)((int)a ^ (int)b);
    static float BroadcastBitShiftLeftOp(float a, float b) => (float)((int)a << (int)b);
    static float BroadcastBitShiftRightOp(float a, float b) => (float)((int)a >> (int)b);

    /// <summary>
    /// Unified broadcast binary kernel: output[i] = op(a[mapA(i)], b[mapB(i)]).
    /// The operation is selected at dispatch time via DelegateSpecialization —
    /// Add, Sub, Mul, or Div are inlined into the kernel at compile time.
    /// </summary>
    private static void BroadcastBinaryKernel(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> strides,
        DelegateSpecialization<Func<float, float, float>> op)
    {
        // strides layout: [rank, aStrides[0..rank], bStrides[0..rank], outStrides[0..rank]]
        // outStrides are always dense (non-zero) per the BroadcastBinaryOpND host-side
        // computation. aStrides/bStrides may be 0 for broadcast positions; those are only
        // multiplied here (coord * stride), never divided, so divide-by-zero is impossible.
        int rank = (int)strides[0];
        int aIdx = 0, bIdx = 0, remaining = idx;
        for (int d = 0; d < rank; d++)
        {
            int outStride = (int)strides[1 + 2 * rank + d];
            int coord = remaining / outStride;
            remaining = remaining % outStride;
            aIdx += coord * (int)strides[1 + d];
            bIdx += coord * (int)strides[1 + rank + d];
        }
        output[idx] = op.Value(a[aIdx], b[bIdx]);
    }

    /// <summary>Fill: data[i] = value. Sets every element to a constant.</summary>
    private static void FillImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data,
        float value)
    {
        data[idx] = value;
    }

    /// <summary>In-place scale: data[i] *= scalar. Single binding, no aliasing.</summary>
    private static void ScaleInPlaceImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data,
        float scalar)
    {
        data[idx] *= scalar;
    }

    private static void AddScalarInPlaceImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data,
        float scalar)
    {
        data[idx] += scalar;
    }

    /// <summary>In-place add: data[i] += other[i]. Two separate bindings.</summary>
    private static void AddInPlaceImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data,
        ArrayView1D<float, Stride1D.Dense> other)
    {
        data[idx] += other[idx];
    }

    /// <summary>In-place axpy: data[i] += other[i] * scalar. Two separate bindings.</summary>
    private static void AddScaledInPlaceImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> data,
        ArrayView1D<float, Stride1D.Dense> other,
        float scalar)
    {
        data[idx] += other[idx] * scalar;
    }

    /// <summary>
    /// Transpose last two dims: [batch, rows, cols] → [batch, cols, rows].
    /// One thread per element.
    /// </summary>
    private static void TransposeLastTwoImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int rows, int cols)
    {
        int batchStride = rows * cols;
        int b = idx / batchStride;
        int rem = idx % batchStride;
        int r = rem / cols;
        int c = rem % cols;
        // output[b, c, r] = input[b, r, c]
        output[b * batchStride + c * rows + r] = input[idx];
    }

    /// <summary>
    /// Concatenate two [T, C] tensors along the last dim → [T, 2C].
    /// Inputs flat [T*C], output flat [T*2C].
    /// output[t, :C] = a[t, :]; output[t, C:] = b[t, :]
    /// </summary>
    private static void ConcatLastDimImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output,
        int T, int C)
    {
        int C2 = C * 2;
        int t = idx / C2;
        int c = idx % C2;
        output[idx] = (c < C) ? a[t * C + c] : b[t * C + (c - C)];
    }

    /// <summary>
    /// Bilinear upsample: [C, inH, inW] → [C, outH, outW]. Align-corners=false.
    /// </summary>
    private static void BilinearUpsampleImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int outH, int outW)
    {
        int ox = idx % outW;
        int rem = idx / outW;
        int oy = rem % outH;
        int c = rem / outH;

        float fy = ((oy + 0.5f) * inH / outH) - 0.5f;
        float fx = ((ox + 0.5f) * inW / outW) - 0.5f;

        float floorY = MathF.Floor(fy); float floorX = MathF.Floor(fx);
        int y0 = (int)floorY; int y1 = y0 + 1;
        int x0 = (int)floorX; int x1 = x0 + 1;
        float ty = fy - floorY; float tx = fx - floorX;
        if (y0 < 0) y0 = 0; if (y1 >= inH) y1 = inH - 1;
        if (x0 < 0) x0 = 0; if (x1 >= inW) x1 = inW - 1;

        int b = c * inH * inW;
        float v00 = input[b + y0 * inW + x0]; float v01 = input[b + y0 * inW + x1];
        float v10 = input[b + y1 * inW + x0]; float v11 = input[b + y1 * inW + x1];
        output[idx] = v00 * (1f - ty) * (1f - tx) + v01 * (1f - ty) * tx
                    + v10 * ty * (1f - tx) + v11 * ty * tx;
    }

    /// <summary>
    /// Bilinear upsample: [C, inH, inW] → [C, outH, outW]. Align-corners=true.
    /// Matches ONNX Resize with coordinate_transformation_mode=align_corners.
    /// </summary>
    private static void BilinearUpsampleACImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int outH, int outW)
    {
        int ox = idx % outW;
        int rem = idx / outW;
        int oy = rem % outH;
        int c = rem / outH;

        float fy = (outH > 1) ? (float)oy * (inH - 1) / (outH - 1) : 0f;
        float fx = (outW > 1) ? (float)ox * (inW - 1) / (outW - 1) : 0f;

        float floorY = MathF.Floor(fy); float floorX = MathF.Floor(fx);
        int y0 = (int)floorY; int y1 = y0 + 1;
        int x0 = (int)floorX; int x1 = x0 + 1;
        float ty = fy - floorY; float tx = fx - floorX;
        if (y1 >= inH) y1 = inH - 1;
        if (x1 >= inW) x1 = inW - 1;

        int b = c * inH * inW;
        float v00 = input[b + y0 * inW + x0]; float v01 = input[b + y0 * inW + x1];
        float v10 = input[b + y1 * inW + x0]; float v11 = input[b + y1 * inW + x1];
        output[idx] = v00 * (1f - ty) * (1f - tx) + v01 * (1f - ty) * tx
                    + v10 * ty * (1f - tx) + v11 * ty * tx;
    }

    /// <summary>Keys cubic convolution weight, coeff a (ONNX Resize cubic_coeff_a, default -0.75).</summary>
    private static float CubicWeight(float t, float a)
    {
        t = MathF.Abs(t);
        if (t <= 1f) return ((a + 2f) * t - (a + 3f)) * t * t + 1f;
        if (t < 2f) return (((t - 5f) * t + 8f) * t - 4f) * a;
        return 0f;
    }

    // ONNX Resize mode="cubic": Keys cubic convolution, 4x4 taps per output pixel. DAv3's DINOv2 backbone interpolates the pretrained
    // position embeddings (37x37 -> the patch grid) with cubic half_pixel; approximating it with bilinear seeded a ~0.003 error at the
    // pos-embed Add that 12 blocks accumulated into the depth output's ~1% scale. CLAP's HTSAT stretches its 1001-frame log-mel to 1024
    // with cubic ALIGN_CORNERS (torch interpolate bicubic, align_corners=True): the operator used to fall back to bilinear for that mode,
    // 2.6% off at the Resize and audio_embeds at cosine 0.9996 to onnxruntime (MEASURED 2026-11-03).
    //   ctMode: 0 half_pixel, 1 align_corners, 2 asymmetric, 3 pytorch_half_pixel (the ONNX coordinate_transformation_mode, sizes form:
    //   scale = out / in). a = cubic_coeff_a. excludeOutside = 1: taps outside the input get weight 0 and the rest are renormalised;
    //   0: an outside tap reads the edge sample (onnxruntime's clamp).
    private static float ResizeSourceCoord(int o, int inLen, int outLen, int ctMode)
    {
        if (ctMode == 1) return outLen > 1 ? (float)o * (inLen - 1) / (outLen - 1) : 0f;
        if (ctMode == 2) return (float)o * inLen / outLen;
        if (ctMode == 3 && outLen <= 1) return 0f;
        return ((float)o + 0.5f) * inLen / outLen - 0.5f;
    }

    /// <summary>
    /// ONNX Resize scalars for <see cref="ResizeLinearScaledImpl"/> / <see cref="ResizeCubicScaledImpl"/>: shapes, the coordinate mode (0 half_pixel,
    /// 1 align_corners, 2 asymmetric, 3 pytorch_half_pixel), the cubic coefficient and exclude_outside, and the SCALES the graph gave per axis.
    /// </summary>
    public struct ResizeDims
    {
        /// <summary>Folded leading axes.</summary>
        public int C;
        /// <summary>Input / output spatial sizes.</summary>
        public int InH, InW, OutH, OutW;
        /// <summary>coordinate_transformation_mode code.</summary>
        public int CtMode;
        /// <summary>cubic_coeff_a.</summary>
        public float A;
        /// <summary>exclude_outside (cubic).</summary>
        public int ExcludeOutside;
        /// <summary>The scales input for the last two axes (out = floor(in x scale)).</summary>
        public float ScaleH, ScaleW;
    }

    // ONNX Resize, scales form: the source coordinate divides by the GIVEN scale, not by out / in. They differ whenever in x scale is not an
    // integer: DINOv2 interpolates its 37 x 37 position embedding with scale (16 + 0.1) / 37 = 0.43514 to 16 x 16, and out / in = 0.43243
    // put every sample up to 0.2 px off (tokens 5% off onnxruntime, MEASURED 2026-11-04). align_corners does not use the scale.
    private static float ResizeSourceCoordScaled(int o, int inLen, int outLen, int ctMode, float scale)
    {
        if (ctMode == 1) return outLen > 1 ? (float)o * (inLen - 1) / (outLen - 1) : 0f;
        if (ctMode == 2) return (float)o / scale;
        if (ctMode == 3 && outLen <= 1) return 0f;
        return ((float)o + 0.5f) / scale - 0.5f;
    }

    private static void ResizeLinearScaledImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ResizeDims d)
    {
        int ox = idx % d.OutW; int rem = idx / d.OutW; int oy = rem % d.OutH; int c = rem / d.OutH;
        float fy = ResizeSourceCoordScaled(oy, d.InH, d.OutH, d.CtMode, d.ScaleH);
        float fx = ResizeSourceCoordScaled(ox, d.InW, d.OutW, d.CtMode, d.ScaleW);
        // onnxruntime clamps the source coordinate into [0, in - 1]
        if (fy < 0f) fy = 0f; if (fy > d.InH - 1) fy = d.InH - 1;
        if (fx < 0f) fx = 0f; if (fx > d.InW - 1) fx = d.InW - 1;
        float floorY = MathF.Floor(fy); float floorX = MathF.Floor(fx);
        int y0 = (int)floorY; int x0 = (int)floorX;
        int y1 = y0 + 1 < d.InH ? y0 + 1 : d.InH - 1; int x1 = x0 + 1 < d.InW ? x0 + 1 : d.InW - 1;
        float ty = fy - floorY; float tx = fx - floorX;
        int b = c * d.InH * d.InW;
        float v00 = input[b + y0 * d.InW + x0]; float v01 = input[b + y0 * d.InW + x1];
        float v10 = input[b + y1 * d.InW + x0]; float v11 = input[b + y1 * d.InW + x1];
        output[idx] = v00 * (1f - ty) * (1f - tx) + v01 * (1f - ty) * tx + v10 * ty * (1f - tx) + v11 * ty * tx;
    }

    private static void ResizeCubicScaledImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ResizeDims d)
    {
        int ox = idx % d.OutW; int rem = idx / d.OutW; int oy = rem % d.OutH; int c = rem / d.OutH;
        float fy = ResizeSourceCoordScaled(oy, d.InH, d.OutH, d.CtMode, d.ScaleH);
        float fx = ResizeSourceCoordScaled(ox, d.InW, d.OutW, d.CtMode, d.ScaleW);
        int iy = (int)MathF.Floor(fy); int ix = (int)MathF.Floor(fx);
        float dy = fy - iy; float dx = fx - ix;
        int bC = c * d.InH * d.InW;
        float acc = 0f, wySum = 0f;
        for (int m = -1; m <= 2; m++)
        {
            int yy = iy + m;
            float wy = CubicWeight((float)m - dy, d.A);
            if (yy < 0 || yy >= d.InH)
            {
                if (d.ExcludeOutside != 0) continue;
                yy = yy < 0 ? 0 : d.InH - 1;
            }
            float row = 0f, wxSum = 0f;
            for (int n = -1; n <= 2; n++)
            {
                int xx = ix + n;
                float wx = CubicWeight((float)n - dx, d.A);
                if (xx < 0 || xx >= d.InW)
                {
                    if (d.ExcludeOutside != 0) continue;
                    xx = xx < 0 ? 0 : d.InW - 1;
                }
                row += input[bC + yy * d.InW + xx] * wx;
                wxSum += wx;
            }
            if (d.ExcludeOutside != 0) row /= wxSum;
            acc += row * wy;
            wySum += wy;
        }
        output[idx] = d.ExcludeOutside != 0 ? acc / wySum : acc;
    }

    private static void BicubicResizeImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int outH, int outW, int ctMode, float a, int excludeOutside)
    {
        int ox = idx % outW; int rem = idx / outW; int oy = rem % outH; int c = rem / outH;
        float fy = ResizeSourceCoord(oy, inH, outH, ctMode);
        float fx = ResizeSourceCoord(ox, inW, outW, ctMode);
        int iy = (int)MathF.Floor(fy); int ix = (int)MathF.Floor(fx);
        float dy = fy - iy; float dx = fx - ix;
        int bC = c * inH * inW;
        float acc = 0f, wySum = 0f;
        for (int m = -1; m <= 2; m++)
        {
            int yy = iy + m;
            float wy = CubicWeight((float)m - dy, a);
            if (yy < 0 || yy >= inH)
            {
                if (excludeOutside != 0) continue;
                yy = yy < 0 ? 0 : inH - 1;
            }
            float row = 0f, wxSum = 0f;
            for (int n = -1; n <= 2; n++)
            {
                int xx = ix + n;
                float wx = CubicWeight((float)n - dx, a);
                if (xx < 0 || xx >= inW)
                {
                    if (excludeOutside != 0) continue;
                    xx = xx < 0 ? 0 : inW - 1;
                }
                row += input[bC + yy * inW + xx] * wx;
                wxSum += wx;
            }
            if (excludeOutside != 0) row /= wxSum;
            acc += row * wy;
            wySum += wy;
        }
        output[idx] = excludeOutside != 0 ? acc / wySum : acc;
    }

    // ─────────────────────────────────────────────────────────────
    //  Public API
    // ─────────────────────────────────────────────────────────────

    public void GELU(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        GeluKernel(count, input, output);
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _geluTanhKernel;
    private static void GELUTanhImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output) => output[idx] = Trellis2.KernelMath.Activate(input[idx], 2);
    /// <summary>GELU in its tanh form (ONNX approximate = "tanh", PyTorch gelu_pytorch_tanh): up to 5e-4 from the exact one.</summary>
    public void GELUTanh(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
        => (_geluTanhKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(GELUTanhImpl))(count, input, output);

    public void ReLU(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        ReluKernel(count, input, output);
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _subKernel;
    /// <summary>Element-wise subtract: output = a - b</summary>
    public void Sub(ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        _subKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>>(
            (Index1D idx, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y,
             ArrayView1D<float, Stride1D.Dense> o) => { o[idx] = x[idx] - y[idx]; });
        _subKernel(count, a, b, output);
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>? _leakyReluKernel;
    /// <summary>LeakyReLU: output = x >= 0 ? x : alpha * x</summary>
    public void LeakyReLU(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int count, float alpha)
    {
        _leakyReluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(
            (Index1D idx, ArrayView1D<float, Stride1D.Dense> inp, ArrayView1D<float, Stride1D.Dense> outp, float a) =>
            {
                float x = inp[idx];
                outp[idx] = x >= 0f ? x : a * x;
            });
        _leakyReluKernel(count, input, output, alpha);
    }

    public void Add(ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        AddKernel(count, a, b, output);
    }

    public void Mul(ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        MulKernel(count, a, b, output);
    }

    /// <summary>In-place bias addition: data[i] += bias[i % C].</summary>
    public void AddBias(ArrayView1D<float, Stride1D.Dense> data,
        ArrayView1D<float, Stride1D.Dense> bias, int totalElements, int C)
    {
        AddBiasKernel(totalElements, data, bias, C);
    }

    /// <summary>
    /// Per-ROW broadcast add, in place: <c>data[i] += bias[i / rowLength]</c> over a row-major
    /// <c>[rows, rowLength]</c> buffer.
    /// </summary>
    /// <remarks>
    /// The row-wise counterpart to <see cref="AddBias"/>, which indexes <c>bias[i % C]</c> and is therefore
    /// per-COLUMN. Both shapes occur in ONNX quantization: <c>MatMulInteger</c>'s <c>a_zero_point</c> is
    /// per-row of A <c>[M,K]</c>, while <c>b_zero_point</c> is per-column of B <c>[K,N]</c>. Using the
    /// column form for a row-wise zero point compiles and runs and silently computes the wrong thing.
    /// </remarks>
    /// <param name="data">Buffer updated in place, <paramref name="totalElements"/> elements.</param>
    /// <param name="bias">One value per row; must have at least <c>totalElements / rowLength</c> entries.</param>
    /// <param name="totalElements">Elements to update.</param>
    /// <param name="rowLength">Elements per row; must be at least 1.</param>
    public void AddRowBias(ArrayView1D<float, Stride1D.Dense> data,
        ArrayView1D<float, Stride1D.Dense> bias, int totalElements, int rowLength)
    {
        if (rowLength < 1) throw new ArgumentOutOfRangeException(nameof(rowLength), rowLength, "row length must be >= 1");
        AddRowBiasKernel(totalElements, data, bias, rowLength);
    }

    /// <summary>
    /// Broadcast subtract: <c>out[i] = a[i] - sub[i % C]</c>, the out-of-place counterpart to
    /// <see cref="AddBias"/> and the mirror of <see cref="BroadcastMul"/>.
    /// </summary>
    /// <remarks>
    /// Exists because <see cref="Sub"/> indexes BOTH operands with the dispatch index, so subtracting a
    /// 1-element zero-point from an N-element tensor reads N-1 elements past the end of it - the same
    /// hazard <c>QuantizeLinear</c> already avoided ("Div reads OOB for 1-element scale against count>1").
    /// </remarks>
    /// <param name="a">Left operand, <paramref name="totalElements"/> elements.</param>
    /// <param name="sub">Right operand, <paramref name="C"/> elements, broadcast.</param>
    /// <param name="output">Destination, <paramref name="totalElements"/> elements.</param>
    /// <param name="totalElements">Elements to write.</param>
    /// <param name="C">Length of <paramref name="sub"/>; must be at least 1.</param>
    public void BroadcastSub(ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> sub,
        ArrayView1D<float, Stride1D.Dense> output, int totalElements, int C)
    {
        if (C < 1) throw new ArgumentOutOfRangeException(nameof(C), C, "broadcast length must be >= 1");
        BroadcastSubKernel(totalElements, a, sub, output, C);
    }

    /// <summary>Broadcast multiply: out[i] = a[i] * scale[i % C]. For LayerScale.</summary>
    public void BroadcastMul(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> scale,
        ArrayView1D<float, Stride1D.Dense> output, int totalElements, int C)
    {
        BroadcastMulKernel(totalElements, input, scale, output, C);
    }

    /// <summary>Broadcast divide: out[i] = a[i] / divisor[i % C].</summary>
    public void BroadcastDiv(ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> divisor,
        ArrayView1D<float, Stride1D.Dense> output, int totalElements, int C)
    {
        if (C < 1) throw new ArgumentOutOfRangeException(nameof(C), C, "broadcast length must be >= 1");
        BroadcastDivKernel(totalElements, a, divisor, output, C);
    }

    /// <summary>Scale all elements by a constant: out[i] = in[i] * scalar.</summary>
    public void Scale(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int count, float scalar)
    {
        ScaleKernel(count, input, output, scalar);
    }

    // ── GPU RGBA pack (Tuvok 2026-07-12): VAE output NCHW [3,H,W] in [-1,1] -> packed RGBA int per pixel.
    //    Replaces the old GPU->.NET float readback (3*H*W floats) + a per-pixel .NET pack loop — Rule 4, no
    //    unnecessary copies. Math is bit-identical to the former loop ((v+1)*0.5*255, round, clamp, A=255). ──
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>? _nchwDenormToRgbaKernel;
    private static void NchwDenormToRgbaImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> nchw,   // planar NCHW [3,H,W] in [-1,1]
        ArrayView1D<int, Stride1D.Dense> rgba,     // [H*W] packed little-endian R | G<<8 | B<<16 | A<<24
        int pixelCount)                            // H*W = per-channel plane stride
    {
        int p = idx;
        float rf = (nchw[p] + 1f) * 0.5f * 255f;
        float gf = (nchw[pixelCount + p] + 1f) * 0.5f * 255f;
        float bf = (nchw[2 * pixelCount + p] + 1f) * 0.5f * 255f;
        int r = (int)(rf + 0.5f); int g = (int)(gf + 0.5f); int b = (int)(bf + 0.5f);
        r = r < 0 ? 0 : (r > 255 ? 255 : r);
        g = g < 0 ? 0 : (g > 255 ? 255 : g);
        b = b < 0 ? 0 : (b > 255 ? 255 : b);
        rgba[p] = r | (g << 8) | (b << 16) | (255 << 24);
    }
    /// <summary>
    /// GPU pack: VAE-decoder output NCHW [3,H,W] in [-1,1] -&gt; packed little-endian RGBA int per pixel
    /// (R | G&lt;&lt;8 | B&lt;&lt;16 | 255&lt;&lt;24 — canvas/putImageData byte order). Replaces a GPU-&gt;.NET float
    /// readback + a per-pixel .NET pack loop (Rule 4). <paramref name="pixelCount"/> = H*W.
    /// </summary>
    public void NchwDenormToRgba(ArrayView1D<float, Stride1D.Dense> nchw,
        ArrayView1D<int, Stride1D.Dense> rgba, int pixelCount)
    {
        _nchwDenormToRgbaKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<int, Stride1D.Dense>, int>(NchwDenormToRgbaImpl);
        _nchwDenormToRgbaKernel(pixelCount, nchw, rgba, pixelCount);
    }

    /// <summary>Transpose last two dims: [batch, rows, cols] → [batch, cols, rows].</summary>
    public void TransposeLastTwo(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int batch, int rows, int cols)
    {
        TransposeLastTwoKernel(batch * rows * cols, input, output, rows, cols);
    }

    /// <summary>In-place GELU. No aliasing (single buffer binding).</summary>
    public void GELUInPlace(ArrayView1D<float, Stride1D.Dense> data, int count)
    {
        GeluInPlaceKernel(count, data);
    }

    /// <summary>In-place ReLU: data[i] = max(0, data[i]). Single buffer binding.</summary>
    public void ReLUInPlace(ArrayView1D<float, Stride1D.Dense> data, int count)
    {
        ReluInPlaceKernel(count, data);
    }

    /// <summary>In-place truncate toward zero (ONNX integer-Div post-step). Single buffer binding (WebGPU-safe).</summary>
    public void TruncateInPlace(ArrayView1D<float, Stride1D.Dense> data, int count)
    {
        TruncateInPlaceKernel(count, data);
    }

    /// <summary>
    /// Concatenate two [T, C] tensors along last dim → [T, 2C].
    /// Inputs flat [T*C], output flat [T*2C]. output must be a separate buffer.
    /// </summary>
    public void ConcatLastDim(
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output,
        int T, int C)
    {
        ConcatLastDimKernel(T * 2 * C, a, b, output, T, C);
    }

    /// <summary>
    /// General N-D broadcast binary operation on GPU.
    /// Handles arbitrary shape combinations: [N,T,C] op [N,T,1], [B,C,H,W] op [1,C,1,1], etc.
    /// Uses stride-based index mapping — same algorithm as CPU BroadcastHelper but runs on GPU.
    /// </summary>
    public void BroadcastBinaryOpND(
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output,
        int[] aShape, int[] bShape, int[] outShape,
        BroadcastOp op)
    {
        int rank = outShape.Length;
        int outCount = 1;
        for (int i = 0; i < rank; i++) outCount *= outShape[i];

        // Compute broadcast strides for inputs (broadcast positions get 0).
        // For OUTPUT strides we use plain dense strides (never 0) because the kernel
        // divides idx by outStrides[d] to decompose coordinates - any 0 stride traps
        // with divide-by-zero on Wasm (ILGPU codegen does not short-circuit conditional
        // divides). Input aStrides/bStrides still get 0 for broadcast positions, but
        // those are only multiplied (coord * stride), never divided.
        var aStrides = Operators.BroadcastHelper.ComputeStrides(aShape, outShape);
        var bStrides = Operators.BroadcastHelper.ComputeStrides(bShape, outShape);
        var outStrides = new int[rank];
        int denseStride = 1;
        for (int i = rank - 1; i >= 0; i--)
        {
            outStrides[i] = denseStride;
            denseStride *= outShape[i];
        }

        // Pack strides: [rank, aStrides[0..rank], bStrides[0..rank], outStrides[0..rank]]
        // CRITICAL: never OVERWRITE a params buffer - WebGPU dispatch is async, and rewriting a shared
        // buffer races the BroadcastBinaryOpND calls still queued (e.g., decomposed LayerNorm: Sub, Pow,
        // Div, Mul all dispatch in sequence without sync). ContentParamBuffers writes each content once.
        int paramsSize = 1 + 3 * rank;
        var paramsData = new float[paramsSize];
        paramsData[0] = rank;
        for (int i = 0; i < rank; i++) paramsData[1 + i] = aStrides[i];
        for (int i = 0; i < rank; i++) paramsData[1 + rank + i] = bStrides[i];
        for (int i = 0; i < rank; i++) paramsData[1 + 2 * rank + i] = outStrides[i];
        ArrayView1D<float, Stride1D.Dense> paramsView;
        if (Graph.GraphExecutor.UseCaptureParamSlots)
        {
            // CUDA-graph capture: stable per-forward float slot (no per-call cuMemAlloc/H2D mid-capture).
            paramsView = Kernels.CaptureParamArena.Shared(_accelerator).RentStableSlotFloat(paramsData);
        }
        else
        {
            // Write-once buffer per distinct strides content: never overwritten or freed before Dispose(), so a
            // dispatch still pending in the command encoder always reads its own params. (A fresh buffer per call,
            // retired until Dispose(), leaked one buffer per call - ~64 per DAv3 pass, 2026-09-27.)
            paramsView = (_stridesParams ??= new Kernels.ContentParamBuffers<float>(_accelerator)).Get(paramsData);
        }

        var opSpec = op switch
        {
            BroadcastOp.Add => Specs.BroadcastAddOp,
            BroadcastOp.Sub => Specs.BroadcastSubOp,
            BroadcastOp.Mul => Specs.BroadcastMulOp,
            BroadcastOp.Div => Specs.BroadcastDivOp,
            BroadcastOp.Pow => Specs.BroadcastPowOp,
            BroadcastOp.Less => Specs.BroadcastLessOp,
            BroadcastOp.Greater => Specs.BroadcastGreaterOp,
            BroadcastOp.Equal => Specs.BroadcastEqualOp,
            BroadcastOp.LessOrEqual => Specs.BroadcastLessOrEqualOp,
            BroadcastOp.GreaterOrEqual => Specs.BroadcastGreaterOrEqualOp,
            BroadcastOp.And => Specs.BroadcastAndOp,
            BroadcastOp.Or => Specs.BroadcastOrOp,
            BroadcastOp.Xor => Specs.BroadcastXorOp,
            BroadcastOp.Min => Specs.BroadcastMinOp,
            BroadcastOp.Max => Specs.BroadcastMaxOp,
            BroadcastOp.PRelu => Specs.BroadcastPReluOp,
            BroadcastOp.IntDiv => Specs.BroadcastIntDivOp,
            BroadcastOp.Mod => Specs.BroadcastModOp,
            BroadcastOp.FloorMod => Specs.BroadcastFloorModOp,
            BroadcastOp.BitwiseAnd => Specs.BroadcastBitwiseAndOp,
            BroadcastOp.BitwiseOr => Specs.BroadcastBitwiseOrOp,
            BroadcastOp.BitwiseXor => Specs.BroadcastBitwiseXorOp,
            BroadcastOp.BitShiftLeft => Specs.BroadcastBitShiftLeftOp,
            BroadcastOp.BitShiftRight => Specs.BroadcastBitShiftRightOp,
            _ => throw new ArgumentException($"Unsupported broadcast op: {op}")
        };
        BroadcastBinaryKernelLazy(outCount, a, b, output, paramsView, opSpec);
    }

    /// <summary>Fill every element with a constant value. Handles -Infinity, Infinity, NaN.</summary>
    public void Fill(ArrayView1D<float, Stride1D.Dense> data, int count, float value)
    {
        FillKernel(count, data, value);
    }

    /// <summary>In-place scale: data[i] *= scalar. No aliasing (single buffer binding).</summary>
    public void ScaleInPlace(ArrayView1D<float, Stride1D.Dense> data, int count, float scalar)
    {
        ScaleInPlaceKernel(count, data, scalar);
    }

    /// <summary>Add a constant to every element, in place.</summary>
    /// <remarks>
    /// ⚠️ The additive sibling of <see cref="ScaleInPlace"/>, and it exists to remove a per-call
    /// HOST-TO-DEVICE COPY. Adding a constant used to mean renting a 1-element buffer and doing
    /// <c>CopyFromCPU(new[]{ value })</c> on every single call - one synchronous H2D transfer to deliver one
    /// float. That is wasteful in a hot operator, and on CUDA it is worse than wasteful: a synchronous copy
    /// implicitly synchronises the stream, which is ILLEGAL while a graph capture is recording. It aborted
    /// the capture of ZipVoice's decoder with "operation not permitted when stream is capturing".
    /// Passing the scalar as a kernel argument, exactly as ScaleInPlace does, has neither problem.
    /// </remarks>
    public void AddScalarInPlace(ArrayView1D<float, Stride1D.Dense> data, int count, float scalar)
    {
        AddScalarInPlaceKernel(count, data, scalar);
    }

    /// <summary>
    /// Bilinear upsample [C, inH, inW] → [C, outH, outW]. Align-corners=false.
    /// </summary>
    public void BilinearUpsample(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int outH, int outW)
    {
        BilinearUpsampleKernel(C * outH * outW, input, output, C, inH, inW, outH, outW);
    }

    /// <summary>
    /// Nearest-neighbor upsample for 4D NCHW tensors. Pure GPU — no CPU readback.
    /// Each output element copies from the nearest input element based on scale ratios.
    /// params: [inC, inH, inW, outH, outW]
    /// </summary>
    private static void NearestUpsample4DImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> p)
    {
        int inC = (int)p[0]; int inH = (int)p[1]; int inW = (int)p[2];
        int outH = (int)p[3]; int outW = (int)p[4];

        int outHW = outH * outW;
        int c = idx / outHW;
        int rem = idx % outHW;
        int oy = rem / outW;
        int ox = rem % outW;

        // Nearest-neighbor mapping (floor of scaled coordinate)
        int iy = oy * inH / outH;
        int ix = ox * inW / outW;
        if (iy >= inH) iy = inH - 1;
        if (ix >= inW) ix = inW - 1;

        output[idx] = input[c * inH * inW + iy * inW + ix];
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _nearestUpsampleKernel;
    private MemoryBuffer1D<float, Stride1D.Dense>? _nearestParamsBuf;

    /// <summary>
    /// Nearest-neighbor upsample: maps each output element to the nearest input element.
    /// Handles 4D NCHW tensors. Pure GPU kernel — no CPU readback, works on all backends.
    /// </summary>
    public void NearestUpsample(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int[] inputShape, int[] outputShape)
    {
        _nearestUpsampleKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>>(NearestUpsample4DImpl);

        // For 4D NCHW: C = product of all dims except last 2
        int rank = inputShape.Length;
        int inH = rank >= 2 ? inputShape[rank - 2] : 1;
        int inW = rank >= 1 ? inputShape[rank - 1] : 1;
        int outH = rank >= 2 ? outputShape[rank - 2] : 1;
        int outW = rank >= 1 ? outputShape[rank - 1] : 1;
        int inC = 1;
        for (int i = 0; i < rank - 2; i++) inC *= inputShape[i];

        int totalOut = inC * outH * outW;

        var nearestParams = new float[] { inC, inH, inW, outH, outW };
        ArrayView1D<float, Stride1D.Dense> paramsView;
        if (Graph.GraphExecutor.UseCaptureParamSlots)
        {
            // CUDA-graph capture: stable per-forward float slot. The shared _nearestParamsBuf + synchronous
            // CopyFromCPU is a stream sync = illegal mid-capture (SD-Turbo VAE upsampler Resize aborted the
            // whole capture: node 2589 SynchronizeStream, 2026-07-10). Same migration Gather/Slice/Pad got.
            paramsView = Kernels.CaptureParamArena.Shared(_accelerator).RentStableSlotFloat(nearestParams);
        }
        else
        {
            _nearestParamsBuf ??= _accelerator.Allocate1D<float>(5);
            _nearestParamsBuf.CopyFromCPU(nearestParams);
            paramsView = _nearestParamsBuf.View;
        }

        _nearestUpsampleKernel(totalOut, input, output, paramsView);
    }

    /// <summary>
    /// Bilinear upsample [C, inH, inW] → [C, outH, outW]. Align-corners=true.
    /// Matches ONNX Resize with coordinate_transformation_mode=align_corners.
    /// </summary>
    public void BilinearUpsampleAlignCorners(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int outH, int outW)
    {
        BilinearUpsampleACKernel(C * outH * outW, input, output, C, inH, inW, outH, outW);
    }

    /// <summary>
    /// ONNX Resize mode="cubic" over the last two axes of [C, inH, inW] -> [C, outH, outW]: Keys cubic convolution with coefficient
    /// <paramref name="a"/> (cubic_coeff_a, default -0.75). <paramref name="ctMode"/>: 0 half_pixel, 1 align_corners, 2 asymmetric,
    /// 3 pytorch_half_pixel. <paramref name="excludeOutside"/>: drop and renormalise taps outside the input instead of clamping them.
    /// </summary>
    public void BicubicResize(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int C, int inH, int inW, int outH, int outW, int ctMode = 0, float a = -0.75f, bool excludeOutside = false)
    {
        BicubicResizeKernel(C * outH * outW, input, output, C, inH, inW, outH, outW, ctMode, a, excludeOutside ? 1 : 0);
    }

    /// <summary>
    /// ONNX Resize mode="linear" or "cubic" in the SCALES form (<see cref="ResizeDims"/>: the coordinate mapping divides by the given scale). The
    /// sizes form keeps <see cref="BilinearUpsample"/> / <see cref="BicubicResize"/>.
    /// </summary>
    public void ResizeScaled(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ResizeDims d, bool cubic)
    {
        if (cubic)
        {
            _resizeCubicScaledKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ResizeDims>(ResizeCubicScaledImpl);
            _resizeCubicScaledKernel(d.C * d.OutH * d.OutW, input, output, d);
        }
        else
        {
            _resizeLinearScaledKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ResizeDims>(ResizeLinearScaledImpl);
            _resizeLinearScaledKernel(d.C * d.OutH * d.OutW, input, output, d);
        }
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ResizeDims>? _resizeLinearScaledKernel, _resizeCubicScaledKernel;

    /// <summary>In-place add: data[i] += other[i]. Two separate buffers required.</summary>
    public void AddInPlace(ArrayView1D<float, Stride1D.Dense> data,
        ArrayView1D<float, Stride1D.Dense> other, int count)
    {
        AddInPlaceKernel(count, data, other);
    }

    /// <summary>In-place axpy: data[i] += other[i] * scalar. Two separate buffers required.
    /// The Euler diffusion step (latent += epsilon * dt) as ONE dispatch - replaces the per-step
    /// readback/host-loop/re-upload round trip in the image-generation denoise loop.</summary>
    public void AddScaledInPlace(ArrayView1D<float, Stride1D.Dense> data,
        ArrayView1D<float, Stride1D.Dense> other, int count, float scalar)
    {
        AddScaledInPlaceKernel(count, data, other, scalar);
    }

    // ─────────────────────────────────────────────────────────────
    //  Additional element-wise ops (Sqrt, Exp, Div, Pow, Abs, Neg, Reciprocal, Erf)
    // ─────────────────────────────────────────────────────────────

    private static void SqrtImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Sqrt(input[idx]); }

    private static void SinImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Sin(input[idx]); }

    private static void CosImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Cos(input[idx]); }

    private static void TanImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Tan(input[idx]); }

    /// <summary>ArgMax along axis: each thread handles one output element (outer × inner).</summary>
    private static void ArgMaxImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int axisSize, int innerSize)
    {
        int outIdx = idx;
        if (outIdx >= outerSize * innerSize) return;
        int o = outIdx / innerSize;
        int inn = outIdx % innerSize;

        float maxVal = float.NegativeInfinity;
        int maxIdx = 0;
        for (int a = 0; a < axisSize; a++)
        {
            float val = input[(o * axisSize + a) * innerSize + inn];
            if (val > maxVal) { maxVal = val; maxIdx = a; }
        }
        output[outIdx] = maxIdx;
    }

    private static void ExpImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    {
        float x = input[idx];
        // Guard at float's TRUE limits only (WGSL leaves an overflowing exp indeterminate): exp(x) is finite up to
        // ln(FLT_MAX) = 88.72284 and non-zero down to ln(smallest subnormal) = -103.97208. The old +-80 guard returned
        // +inf for exp(85) = 8.2e36 and 0 for exp(-85) = 1.2e-37 (2026-10-01).
        output[idx] = x > 88.72284f ? float.PositiveInfinity : (x < -103.97208f ? 0f : MathF.Exp(x));
    }

    private static void DivImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = a[idx] / b[idx]; }

    private static void PowImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Pow(a[idx], b[idx]); }

    // Scalar exponent. The ONNX Pow in every normalisation is x^2 with a scalar exponent, and the operator
    // used to BROADCAST that scalar by allocating a managed float[] the size of the whole output tensor,
    // filling it in a CPU loop, and uploading it - per node, per call. MEASURED 2026-09-15 on Kokoro
    // (WebGPU): 62 Pow nodes, 1,144.8 ms of the 2,126 ms new-shape penalty (96% of everything attributable
    // to nodes) and the bulk of 215 MB of managed allocation per utterance, on a non-concurrent WASM GC.
    // Bulk data built in .NET and shoved at the GPU is exactly what the zero-copy rule forbids.
    // mode (uniform, chosen on the host from the exponent): 1 = x^2 as x * x (one correctly rounded product: pow's exact result), 2 = x^0.5 as sqrt
    // with pow's edges (pow(-0, 0.5) = +0, pow(-inf, 0.5) = +inf, where sqrt gives -0 / NaN), 3 = x^-1 as 1 / x, 4 = x^3 as x * x * x (two roundings:
    // within ~2 ulp; GELU-tanh exports carry Pow(x, 3) over activations), else the general pow. 12-14: ILGPU
    // 5.4.75 makes MathF.Pow accurate on WebGPU / WebGL (~0.3 ns a call against ~0.001 native, RTX 4070) and the normalisations' Pow(x, 2) runs over
    // whole activations; the special forms are exact in every math mode.
    private static void PowScalarImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, float exponent,
        ArrayView1D<float, Stride1D.Dense> output, int mode)
    {
        float x = a[idx];
        if (mode == 1) output[idx] = x * x;
        else if (mode == 2) output[idx] = x == 0f ? 0f : (float.IsNegativeInfinity(x) ? float.PositiveInfinity : MathF.Sqrt(x));
        else if (mode == 3) output[idx] = 1f / x;
        else if (mode == 4) output[idx] = x * x * x;
        else output[idx] = MathF.Pow(x, exponent);
    }
    internal static int PowScalarMode(float exponent) => exponent == 2f ? 1 : exponent == 0.5f ? 2 : exponent == -1f ? 3 : exponent == 3f ? 4 : 0;

    private static void AbsImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { float x = input[idx]; output[idx] = x < 0f ? -x : x; }

    private static void NegImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = -input[idx]; }

    private static void ReciprocalImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = 1f / input[idx]; }

    /// <summary>Erf approximation (Abramowitz &amp; Stegun 5-term, max error 1.5e-7).</summary>
    private static void ErfImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    {
        float x = input[idx];
        float ax = x < 0f ? -x : x;
        const float p = 0.3275911f;
        const float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f;
        const float a4 = -1.453152027f, a5 = 1.061405429f;
        float t = 1f / (1f + p * ax);
        float t2 = t * t; float t3 = t2 * t; float t4 = t3 * t; float t5 = t4 * t;
        float erfAbs = 1f - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * MathF.Exp(-ax * ax);
        output[idx] = x < 0f ? -erfAbs : erfAbs;
    }

    private static void FloorImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Floor(input[idx]); }

    private static void CeilImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Ceiling(input[idx]); }

    private static void LogImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Log(input[idx]); }

    private static void RoundImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    {
        // ONNX Round = round-half-to-even (banker's rounding).
        // MathF.Round doesn't map to ILGPU intrinsic on all backends.
        // Implement using only Floor + arithmetic (works on all backends):
        float x = input[idx];
        float rounded = MathF.Floor(x + 0.5f);
        // If exactly halfway (x+0.5 is integer), round to even:
        // check if rounded is odd via Floor(r/2)*2 != r
        float xp = x + 0.5f;
        if (xp == rounded && MathF.Floor(rounded * 0.5f) * 2f != rounded)
            rounded -= 1f;
        output[idx] = rounded;
    }

    /// <summary>Truncate: round toward zero (C-style cast from float to int).</summary>
    private static void TruncateImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = MathF.Truncate(input[idx]); }

    /// <summary>In-place truncate toward zero. Single buffer binding (WebGPU-safe).</summary>
    private static void TruncateInPlaceImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> data)
    { data[idx] = MathF.Truncate(data[idx]); }

    // atan2(y, x) with IEEE quadrant and signed-zero semantics, written out rather than calling
    // MathF.Atan2 - MathF.Atan2 has no ILGPU intrinsic on every backend, and the two-argument form is
    // what makes this correct where the one-argument form cannot be.
    //
    // 🔴 WHY THIS OPERATOR EXISTS. Exporters emit atan2 as Div -> Atan -> Greater/Less -> Where, and that
    // decomposition is NOT atan2: at y == +0 with x < 0 it yields -pi where atan2 yields +pi, because
    // `y > 0` is false for a positive zero. MEASURED on Kokoro-82M, whose generator takes the phase of an
    // STFT: the DC bin of a real signal has an EXACTLY zero imaginary part, so that one case covered an
    // entire phase channel - 1 of the 11 fed to conv_post - with the wrong sign of pi. Correlation of the
    // final waveform against onnxruntime: 0.9503 with the decomposition, 0.9936 with atan2.
    // (onnxruntime is not bitten by it only because its FFT leaves a ~1e-7 residue in that bin instead of
    // a true zero - i.e. it is right by accident, and only for inputs that never land on the zero.)
    //
    // It is also far better conditioned: y/x overflows toward +-inf as x -> 0 and collapses the angle onto
    // +-pi/2 with a sign decided by rounding noise, while atan2 uses the two components directly.
    private static void Atan2Impl(Index1D idx, ArrayView1D<float, Stride1D.Dense> y, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> output)
    {
        var yy = y[idx];
        var xx = x[idx];
        const float PI = 3.14159265358979f;
        float r;
        if (xx > 0f) r = MathF.Atan(yy / xx);
        else if (xx < 0f) r = MathF.Atan(yy / xx) + (IsNegative(yy) ? -PI : PI);
        else if (yy > 0f) r = PI * 0.5f;
        else if (yy < 0f) r = -PI * 0.5f;
        // Both zero. IEEE: the angle is +-pi when x is a NEGATIVE zero and +-0 when it is positive, the
        // sign taken from y in both cases - i.e. the limit approached along each axis, which is what makes
        // the function continuous from every direction. Worth spelling out rather than returning 0: a
        // silent frame gives an all-zero STFT frame, this is the case that produces, and the decomposition
        // it replaces does not merely differ here - `0/0` is a NaN, and a NaN in a phase channel poisons
        // every sample a convolution touches it with.
        else r = IsNegative(xx) ? (IsNegative(yy) ? -PI : PI) : (IsNegative(yy) ? -0f : 0f);
        output[idx] = r;
    }

    // `v < 0` is false for -0.0, which is exactly the case this operator exists to get right. The sign BIT answers on every backend; the 1 / v < 0 this
    // used to ask does not: Metal's fast math may take the reciprocal of either zero as +infinity (12-16, Apple GPU, WebGL: atan2(-0, -1) came out +pi).
    private static bool IsNegative(float v) => (int)Interop.FloatAsInt(v) < 0;

    private static void MinImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = a[idx] < b[idx] ? a[idx] : b[idx]; }

    private static void MaxImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = a[idx] > b[idx] ? a[idx] : b[idx]; }

    private static void EqualImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = a[idx] == b[idx] ? 1f : 0f; }

    private static void GreaterImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = a[idx] > b[idx] ? 1f : 0f; }

    private static void LessImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = a[idx] < b[idx] ? 1f : 0f; }

    private static void ClipImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, float minVal, float maxVal)
    {
        float x = input[idx];
        if (x < minVal) x = minVal;
        if (x > maxVal) x = maxVal;
        output[idx] = x;
    }

    private static void ThresholdedReluImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, float alpha)
    { output[idx] = input[idx] > alpha ? input[idx] : 0f; }

    private static void ShrinkParamImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> fparams)
    {
        float lambd = fparams[0]; float bias = fparams[1];
        float x = input[idx];
        output[idx] = x > lambd ? x - bias : x < -lambd ? x + bias : 0f;
    }

    private static void IsNaNImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { float x = input[idx]; output[idx] = (x != x) ? 1f : 0f; }

    private static void TriluImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [rows, cols, k, upper, batchStride] (float-stored, cast to int)
        int rows = (int)paramsArr[0]; int cols = (int)paramsArr[1]; int k = (int)paramsArr[2];
        int upper = (int)paramsArr[3]; int batchStride = (int)paramsArr[4];
        int inBatch = idx / batchStride;
        int posInBatch = idx - inBatch * batchStride;
        int r = posInBatch / cols;
        int c = posInBatch - r * cols;
        bool keep = upper != 0 ? (c >= r + k) : (c <= r + k);
        output[idx] = keep ? input[idx] : 0f;
    }

    private static void LRNImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr,
        ArrayView1D<float, Stride1D.Dense> fparams)
    {
        // int params: [C, spatial, halfSize, size] (float-stored, cast to int)
        // float params: [alpha, beta, bias]
        int C = (int)paramsArr[0]; int spatial = (int)paramsArr[1]; int halfSize = (int)paramsArr[2]; int size = (int)paramsArr[3];
        float alpha = fparams[0]; float beta = fparams[1]; float bias = fparams[2];
        // idx = n * C * spatial + c * spatial + s
        int n_cs = idx;
        int s = n_cs % spatial; n_cs /= spatial;
        int c = n_cs % C; int n = n_cs / C;
        int cStart = c - halfSize; if (cStart < 0) cStart = 0;
        int cEnd = c + halfSize; if (cEnd >= C) cEnd = C - 1;
        float sqSum = 0f;
        int nOff = n * C * spatial;
        for (int cp = cStart; cp <= cEnd; cp++)
        {
            float v = input[nOff + cp * spatial + s];
            sqSum += v * v;
        }
        float denom = MathF.Pow(bias + alpha / size * sqSum, beta);
        output[idx] = input[idx] / denom;
    }

    private static void LpNormImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [axisSize, inner, p] (float-stored, cast to int)
        // One thread per output element: idx = (o * axisSize + a) * inner + inn.
        // Gather-only — no scatter writes, so WebGL Transform Feedback works.
        int axisSize = (int)paramsArr[0]; int inner = (int)paramsArr[1]; int p = (int)paramsArr[2];
        int inn = idx % inner;
        int oa = idx / inner;
        int a = oa % axisSize;
        int o = oa / axisSize;
        // Compute Lp norm along axis for this (outer, inner) position
        float norm = 0f;
        for (int j = 0; j < axisSize; j++)
        {
            int srcIdx = (o * axisSize + j) * inner + inn;
            float v = input[srcIdx]; if (v < 0f) v = -v;
            norm += p == 1 ? v : v * v;
        }
        if (norm < 1e-10f) norm = 1e-10f;
        if (p != 1) norm = MathF.Sqrt(norm);
        int selfIdx = (o * axisSize + a) * inner + inn;
        output[selfIdx] = input[selfIdx] / norm;
    }

    private static void GlobalLpPoolImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [C, spatial, p] (float-stored, cast to int)
        // idx = n * C + c (one thread per channel per batch)
        int C = (int)paramsArr[0]; int spatial = (int)paramsArr[1]; int p = (int)paramsArr[2];
        int n = idx / C; int c = idx - n * C;
        float sum = 0f;
        int off = (n * C + c) * spatial;
        for (int s = 0; s < spatial; s++)
        {
            float v = input[off + s]; if (v < 0f) v = -v;
            sum += p == 1 ? v : v * v;
        }
        output[idx] = p == 1 ? sum : MathF.Sqrt(sum);
    }

    private static void AffineGridImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> theta,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [H, W, alignCorners] (float-stored, cast to int)
        // One thread per scalar output: idx = ((n * H * W + pixelIdx) * 2 + ri)
        // where ri ∈ {0=ox, 1=oy}. Gather-only — WebGL TF compatible.
        int H = (int)paramsArr[0]; int W = (int)paramsArr[1]; int alignCorners = (int)paramsArr[2];
        int ri = idx % 2;
        int tmp = idx / 2;
        int hw = H * W;
        int n = tmp / hw;
        int pixelIdx = tmp - n * hw;
        int iy = pixelIdx / W;
        int ix = pixelIdx - iy * W;
        // Compute normalized coordinates
        float nx, ny;
        if (alignCorners != 0)
        {
            nx = W > 1 ? 2f * ix / (W - 1) - 1f : 0f;
            ny = H > 1 ? 2f * iy / (H - 1) - 1f : 0f;
        }
        else
        {
            nx = (2f * ix + 1f) / W - 1f;
            ny = (2f * iy + 1f) / H - 1f;
        }
        // theta[n] is [2,3]: [[a,b,c],[d,e,f]]
        int tOff = n * 6 + ri * 3;
        output[idx] = theta[tOff + 0] * nx + theta[tOff + 1] * ny + theta[tOff + 2];
    }

    private static void LpPoolImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [C, H, W, outH, outW, kH, kW, sH, sW, pH, pW, p] (float-stored, cast to int)
        int C = (int)paramsArr[0]; int H = (int)paramsArr[1]; int W = (int)paramsArr[2];
        int outH = (int)paramsArr[3]; int outW = (int)paramsArr[4];
        int kH = (int)paramsArr[5]; int kW = (int)paramsArr[6];
        int sH = (int)paramsArr[7]; int sW = (int)paramsArr[8];
        int pH = (int)paramsArr[9]; int pW = (int)paramsArr[10]; int p = (int)paramsArr[11];
        // idx = n * C * outH * outW + c * outH * outW + oh * outW + ow
        int tmp = idx;
        int ow = tmp % outW; tmp /= outW;
        int oh = tmp % outH; tmp /= outH;
        int c = tmp % C; int n = tmp / C;
        float sum = 0f;
        int hStart = oh * sH - pH; int wStart = ow * sW - pW;
        for (int kh = 0; kh < kH; kh++)
        {
            int ih = hStart + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < kW; kw++)
            {
                int iw = wStart + kw;
                if (iw < 0 || iw >= W) continue;
                float v = input[((n * C + c) * H + ih) * W + iw];
                if (v < 0f) v = -v;
                sum += p == 2 ? v * v : (p == 1 ? v : MathF.Pow(v, p));
            }
        }
        output[idx] = p == 2 ? MathF.Sqrt(sum) : (p == 1 ? sum : MathF.Pow(sum, 1f / p));
    }

    /// <summary>
    /// PyTorch's reflect_coordinates: <paramref name="x"/> mirrored into [twiceLow / 2, twiceHigh / 2] (the bounds are passed doubled so the
    /// half-pixel edges of align_corners = 0 stay integers). One pixel along the axis (twiceLow == twiceHigh) maps everything to 0.
    /// </summary>
    private static float GridSampleReflect(float x, float twiceLow, float twiceHigh)
    {
        if (twiceLow == twiceHigh) return 0f;
        float min = twiceLow * 0.5f, span = (twiceHigh - twiceLow) * 0.5f;
        x = MathF.Abs(x - min);
        float flips = MathF.Floor(x / span);
        float extra = x - flips * span;                  // fmod for x >= 0
        int odd = (int)flips & 1;
        return odd == 0 ? extra + min : span - extra + min;
    }

    private static void GridSampleImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> grid, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [N, C, Hin, Win, Hout, Wout, alignCorners, paddingMode] (float-stored, cast to int); paddingMode 0 zeros, 1 border, 2 reflection
        int C = (int)paramsArr[1]; int Hin = (int)paramsArr[2]; int Win = (int)paramsArr[3];
        int Hout = (int)paramsArr[4]; int Wout = (int)paramsArr[5]; int alignCorners = (int)paramsArr[6]; int paddingMode = (int)paramsArr[7];
        // idx = n * C * Hout * Wout + c * Hout * Wout + h * Wout + w
        int tmp = idx;
        int w = tmp % Wout; tmp /= Wout;
        int h = tmp % Hout; tmp /= Hout;
        int c = tmp % C; int n = tmp / C;
        // Read grid coords for this pixel
        int gridIdx = ((n * Hout + h) * Wout + w) * 2;
        float gx = grid[gridIdx]; float gy = grid[gridIdx + 1];
        // Denormalize
        float ix, iy;
        if (alignCorners != 0)
        {
            ix = (gx + 1f) * 0.5f * (Win - 1);
            iy = (gy + 1f) * 0.5f * (Hin - 1);
        }
        else
        {
            ix = ((gx + 1f) * Win - 1f) * 0.5f;
            iy = ((gy + 1f) * Hin - 1f) * 0.5f;
        }
        // padding (PyTorch grid_sampler_compute_source_index, which ONNX and onnxruntime follow): border clamps the source coordinate to the image;
        // reflection mirrors it about the image edges (the pixel centres with align_corners, the outer pixel edges without), then clamps. After either,
        // a tap that falls outside has zero weight, so the zero-padding reads below stay correct. Zeros (0) samples the coordinate as it is.
        if (paddingMode == 2)
        {
            if (alignCorners != 0) { ix = GridSampleReflect(ix, 0f, 2f * (Win - 1)); iy = GridSampleReflect(iy, 0f, 2f * (Hin - 1)); }
            else { ix = GridSampleReflect(ix, -1f, 2f * Win - 1f); iy = GridSampleReflect(iy, -1f, 2f * Hin - 1f); }
        }
        if (paddingMode != 0)
        {
            ix = MathF.Min(MathF.Max(ix, 0f), Win - 1);
            iy = MathF.Min(MathF.Max(iy, 0f), Hin - 1);
        }
        // Bilinear interpolation
        int x0 = (int)MathF.Floor(ix); int y0 = (int)MathF.Floor(iy);
        int x1 = x0 + 1; int y1 = y0 + 1;
        float tx = ix - x0; float ty = iy - y0;
        int chOff = (n * C + c) * Hin;
        float v00 = 0f, v01 = 0f, v10 = 0f, v11 = 0f;
        if (x0 >= 0 && x0 < Win && y0 >= 0 && y0 < Hin) v00 = input[(chOff + y0) * Win + x0];
        if (x1 >= 0 && x1 < Win && y0 >= 0 && y0 < Hin) v01 = input[(chOff + y0) * Win + x1];
        if (x0 >= 0 && x0 < Win && y1 >= 0 && y1 < Hin) v10 = input[(chOff + y1) * Win + x0];
        if (x1 >= 0 && x1 < Win && y1 >= 0 && y1 < Hin) v11 = input[(chOff + y1) * Win + x1];
        output[idx] = v00 * (1f - tx) * (1f - ty) + v01 * tx * (1f - ty)
            + v10 * (1f - tx) * ty + v11 * tx * ty;
    }

    private static void RoiAlignImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> rois, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsArr, ArrayView1D<float, Stride1D.Dense> fparams)
    {
        // int params: [C, Hin, Win, outH, outW, samplingRatio, hasBatchIdx] (float-stored)
        // float params: [spatialScale]
        // rois: [numRois, 4] (x1,y1,x2,y2). When hasBatchIdx!=0, batch indices live in fparams[1..]
        int C = (int)paramsArr[0]; int Hin = (int)paramsArr[1]; int Win = (int)paramsArr[2];
        int outH = (int)paramsArr[3]; int outW = (int)paramsArr[4]; int samplingRatio = (int)paramsArr[5];
        int hasBatchIdx = (int)paramsArr[6];
        float spatialScale = fparams[0];
        int tmp = idx;
        int ow = tmp % outW; tmp /= outW;
        int oh = tmp % outH; tmp /= outH;
        int c = tmp % C; int r = tmp / C;
        int batchIdx = hasBatchIdx != 0 ? (int)fparams[1 + r] : 0;
        int roiOff = r * 4;
        float x1 = rois[roiOff] * spatialScale;
        float y1 = rois[roiOff + 1] * spatialScale;
        float x2 = rois[roiOff + 2] * spatialScale;
        float y2 = rois[roiOff + 3] * spatialScale;
        float roiW = x2 - x1; float roiH = y2 - y1;
        if (roiW < 1f) roiW = 1f; if (roiH < 1f) roiH = 1f;
        float binH = roiH / outH; float binW = roiW / outW;
        int sH = samplingRatio > 0 ? samplingRatio : (int)MathF.Ceiling(binH);
        int sW = samplingRatio > 0 ? samplingRatio : (int)MathF.Ceiling(binW);
        if (sH < 1) sH = 1; if (sW < 1) sW = 1;
        float sum = 0f;
        int chOff = (batchIdx * C + c) * Hin;
        for (int sh = 0; sh < sH; sh++)
        {
            float fy = y1 + binH * (oh + (sh + 0.5f) / sH);
            for (int sw = 0; sw < sW; sw++)
            {
                float fx = x1 + binW * (ow + (sw + 0.5f) / sW);
                int x0i = (int)MathF.Floor(fx); int y0i = (int)MathF.Floor(fy);
                float tx = fx - x0i; float ty = fy - y0i;
                float v00 = 0f, v01 = 0f, v10 = 0f, v11 = 0f;
                if (x0i >= 0 && x0i < Win && y0i >= 0 && y0i < Hin) v00 = input[(chOff + y0i) * Win + x0i];
                if (x0i + 1 < Win && y0i >= 0 && y0i < Hin) v01 = input[(chOff + y0i) * Win + x0i + 1];
                if (x0i >= 0 && x0i < Win && y0i + 1 < Hin) v10 = input[(chOff + y0i + 1) * Win + x0i];
                if (x0i + 1 < Win && y0i + 1 < Hin) v11 = input[(chOff + y0i + 1) * Win + x0i + 1];
                sum += v00 * (1f - tx) * (1f - ty) + v01 * tx * (1f - ty)
                    + v10 * (1f - tx) * ty + v11 * tx * ty;
            }
        }
        output[idx] = sum / (sH * sW);
    }

    private static void ReverseSequenceImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> seqLens,
        ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [batchAxis, timeAxis, batchSize, timeSize, innerSize] (float-stored, cast to int)
        int batchAxis = (int)paramsArr[0]; int timeAxis = (int)paramsArr[1];
        int batchSize = (int)paramsArr[2]; int timeSize = (int)paramsArr[3]; int innerSize = (int)paramsArr[4];
        // Decode idx → (batch, time, inner) assuming shape [batch, time, inner] or [time, batch, inner]
        int inn = idx % innerSize;
        int tmp = idx / innerSize;
        int timeIdx, batchIdx;
        if (batchAxis == 0) { timeIdx = tmp % timeSize; batchIdx = tmp / timeSize; }
        else { batchIdx = tmp % batchSize; timeIdx = tmp / batchSize; }
        int seqLen = (int)seqLens[batchIdx];
        int srcTime = (timeIdx < seqLen) ? (seqLen - 1 - timeIdx) : timeIdx;
        int srcIdx;
        if (batchAxis == 0) srcIdx = (batchIdx * timeSize + srcTime) * innerSize + inn;
        else srcIdx = (srcTime * batchSize + batchIdx) * innerSize + inn;
        output[idx] = input[srcIdx];
    }

    private static void DFTImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [N, dftLength, outputN, isComplex, inverse] (float-stored, cast to int)
        // One thread per scalar output: idx = ((b * outputN + k) * 2 + ri)
        // where ri ∈ {0=real, 1=imag}. Gather-only — WebGL TF compatible.
        int N = (int)paramsArr[0]; int dftLength = (int)paramsArr[1]; int outputN = (int)paramsArr[2];
        int isComplex = (int)paramsArr[3]; int inverse = (int)paramsArr[4];
        int ri = idx % 2;
        int bk = idx / 2;
        int k = bk % outputN;
        int b = bk / outputN;
        float sign = inverse != 0 ? 1f : -1f;
        float scale = inverse != 0 ? 1f / dftLength : 1f;
        float sumReal = 0f, sumImag = 0f;
        int limit = N < dftLength ? N : dftLength;
        for (int n = 0; n < limit; n++)
        {
            float angle = sign * 2f * MathF.PI * k * n / dftLength;
            float cosA = MathF.Cos(angle);
            float sinA = MathF.Sin(angle);
            float xReal, xImag;
            if (isComplex != 0)
            {
                xReal = input[(b * N + n) * 2];
                xImag = input[(b * N + n) * 2 + 1];
            }
            else
            {
                xReal = input[b * N + n];
                xImag = 0f;
            }
            sumReal += xReal * cosA - xImag * sinA;
            sumImag += xReal * sinA + xImag * cosA;
        }
        output[idx] = (ri == 0 ? sumReal : sumImag) * scale;
    }

    private static void Col2ImImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // One thread per output position (n, c, oh, ow) — gather, not scatter.
        // Replaces a scatter-add that was WebGL-broken AND race-prone for overlapping
        // kernels on every backend. Now correct on all backends, all stride/kernel combos.
        // params: [C, L, kH, kW, outH, outW, sH, sW, pTop, pLeft, blocksW, colDim, dH, dW] (float-stored, cast to int)
        int C = (int)paramsArr[0]; int L = (int)paramsArr[1];
        int kH = (int)paramsArr[2]; int kW = (int)paramsArr[3];
        int outH = (int)paramsArr[4]; int outW = (int)paramsArr[5];
        int sH = (int)paramsArr[6]; int sW = (int)paramsArr[7];
        int pH = (int)paramsArr[8]; int pW = (int)paramsArr[9];
        int blocksW = (int)paramsArr[10]; int colDim = (int)paramsArr[11];
        int dH = (int)paramsArr[12]; int dW = (int)paramsArr[13];
        int blocksH = L / blocksW;

        // Decode idx → (n, c, oh, ow)
        int tmp = idx;
        int ow = tmp % outW; tmp /= outW;
        int oh = tmp % outH; tmp /= outH;
        int c = tmp % C; int n = tmp / C;

        float sum = 0f;
        int kHW = kH * kW;
        // For every (kh, kw) in the kernel window: if the inverse-im2col mapping
        // points to a valid (bh, bw) col block, accumulate that input entry.
        for (int kh = 0; kh < kH; kh++)
        {
            int bhNum = oh + pH - kh * dH;
            if (bhNum >= 0)
            {
                int bh = bhNum / sH;
                int bhRem = bhNum - bh * sH;
                if (bhRem == 0 && bh < blocksH)
                {
                    for (int kw = 0; kw < kW; kw++)
                    {
                        int bwNum = ow + pW - kw * dW;
                        if (bwNum >= 0)
                        {
                            int bw = bwNum / sW;
                            int bwRem = bwNum - bw * sW;
                            if (bwRem == 0 && bw < blocksW)
                            {
                                int colIdx = c * kHW + kh * kW + kw;
                                int l = bh * blocksW + bw;
                                sum += input[(n * colDim + colIdx) * L + l];
                            }
                        }
                    }
                }
            }
        }
        output[idx] = sum;
    }

    private static void STFTImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> signal,
        ArrayView1D<float, Stride1D.Dense> window, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [signalLength, frameStep, frameLength, fftOutputLen, numFrames, hasWindow] (float-stored, cast to int)
        // One thread per scalar output: idx = (((b * numFrames + f) * fftOutputLen + k) * 2 + ri)
        // where ri ∈ {0=real, 1=imag}. Gather-only — WebGL TF compatible.
        int signalLength = (int)paramsArr[0]; int frameStep = (int)paramsArr[1]; int frameLength = (int)paramsArr[2];
        int fftOutputLen = (int)paramsArr[3]; int numFrames = (int)paramsArr[4]; int hasWindow = (int)paramsArr[5];
        int ri = idx % 2;
        int tmp = idx / 2;
        int k = tmp % fftOutputLen; tmp /= fftOutputLen;
        int f = tmp % numFrames; int b = tmp / numFrames;
        int frameStart = f * frameStep;
        float sumReal = 0f, sumImag = 0f;
        for (int n = 0; n < frameLength; n++)
        {
            int sIdx = frameStart + n;
            float x = sIdx < signalLength ? signal[b * signalLength + sIdx] : 0f;
            if (hasWindow != 0 && n < frameLength) x *= window[n];

            // The twiddle for exp(-2*pi*i*k*n/L).
            //
            // ⚠️ DO NOT "improve" this by reducing k*n modulo L, or by special-casing the quarter turns
            // to exact 0/+-1. Both look strictly better and neither is: MEASURED against onnxruntime on
            // Kokoro-82M, per frequency bin, the two forms are the same accuracy on every bin whose value
            // is well determined (relRMS 1e-6..3e-4 either way, some bins better, some worse).
            //
            // What they DO change is the Nyquist bin. For a real signal its imaginary part is
            // mathematically EXACTLY zero, so its phase is +-pi and WHICH sign comes out is decided
            // entirely by the transform's rounding residue - and every implementation has one. Reducing
            // the angle makes our residue exactly zero, so atan2 returns a deterministic +pi, while
            // onnxruntime's FFT residue there is negative about 90% of the time and it returns -pi.
            // Waveform correlation against onnxruntime: 0.9936 as written, 0.9829 with the reduction,
            // 0.9862 with the reduction plus exact quarter turns. The angle is genuinely ambiguous
            // (+pi and -pi are the same angle); carrying a residue of the same kind the reference
            // carries is the closer answer, and there is no accuracy being traded away for it.
            float angle = -2f * MathF.PI * k * n / frameLength;
            sumReal += x * MathF.Cos(angle);
            sumImag += x * MathF.Sin(angle);
        }
        output[idx] = ri == 0 ? sumReal : sumImag;
    }

    private static void CumSumImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [axisSize, inner, exclusive, reverse] (float-stored, cast to int)
        // One thread per output element: idx = (o * axisSize + a) * inner + inn.
        // Gather-only — no scatter writes, so WebGL Transform Feedback works.
        int axisSize = (int)paramsArr[0]; int inner = (int)paramsArr[1];
        int exclusive = (int)paramsArr[2]; int reverse = (int)paramsArr[3];
        int inn = idx % inner;
        int oa = idx / inner;
        int a = oa % axisSize;
        int o = oa / axisSize;
        // a is the output position along the axis. Effective scan position (where this
        // element sits in the scan order) depends on reverse; we sum from scan start
        // to (a) inclusive or (a) exclusive depending on the exclusive flag.
        int aEff = reverse != 0 ? axisSize - 1 - a : a;
        float sum = 0f;
        int limit = exclusive != 0 ? aEff : aEff + 1;
        for (int s = 0; s < limit; s++)
        {
            int j = reverse != 0 ? axisSize - 1 - s : s;
            int srcIdx = (o * axisSize + j) * inner + inn;
            sum += input[srcIdx];
        }
        int selfIdx = (o * axisSize + a) * inner + inn;
        output[selfIdx] = sum;
    }

    // ONNX DeformConv (opset 19, torchvision's deform_conv2d): one thread per output element.
    // Rewritten 2026-11-08 after its first operator-level test against onnxruntime (Op_DeformConv_MatchesOnnxRuntime: max rel 3.48 on every
    // backend, and an ILLEGAL MEMORY ACCESS on CUDA). The corner checks tested only the upper bound of the +1 neighbours, so a sample at x0 = -2 read
    // input[-1]; the bias was added along the LAST dimension (AddBias) instead of per output channel; dilations were ignored; pads were taken as
    // symmetric; the optional mask (DCNv2) was ignored. Bias and mask are fused here (flags in params; a placeholder view when absent).
    private static void DeformConvImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights, ArrayView1D<float, Stride1D.Dense> offsets,
        ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [inC, H, W, outC, outH, outW, kH, kW, sH, sW, pTop, pLeft, groups, offsetGroups, dH, dW, hasMask, hasBias] (float-stored)
        int inC = (int)paramsArr[0]; int H = (int)paramsArr[1]; int W = (int)paramsArr[2];
        int outC = (int)paramsArr[3]; int outH = (int)paramsArr[4]; int outW = (int)paramsArr[5];
        int kH = (int)paramsArr[6]; int kW = (int)paramsArr[7];
        int sH = (int)paramsArr[8]; int sW = (int)paramsArr[9];
        int pH = (int)paramsArr[10]; int pW = (int)paramsArr[11];
        int groups = (int)paramsArr[12]; int offsetGroups = (int)paramsArr[13];
        int dH = (int)paramsArr[14]; int dW = (int)paramsArr[15];
        bool hasMask = paramsArr[16] != 0f; bool hasBias = paramsArr[17] != 0f;
        int tmp = idx;
        int ow = tmp % outW; tmp /= outW;
        int oh = tmp % outH; tmp /= outH;
        int oc = tmp % outC; int n = tmp / outC;
        int cPerGroup = inC / groups;
        int ocPerGroup = outC / groups;
        int g = oc / ocPerGroup;
        int cPerOffGrp = inC / offsetGroups;
        int hw = outH * outW;
        int kHW = kH * kW;
        float sum = 0f;
        int icEnd = (g + 1) * cPerGroup;
        for (int ic = g * cPerGroup; ic < icEnd; ic++)
        {
            int offGrp = ic / cPerOffGrp;
            int chOff = (n * inC + ic) * H;
            for (int kh = 0; kh < kH; kh++)
            {
                for (int kw = 0; kw < kW; kw++)
                {
                    int k = kh * kW + kw;
                    // offset [N, offsetGroups * kH * kW * 2, outH, outW]: (dy, dx) per kernel tap; mask [N, offsetGroups * kH * kW, outH, outW]
                    int offBase = ((n * offsetGroups + offGrp) * kHW + k) * 2 * hw + oh * outW + ow;
                    float fy = oh * sH - pH + kh * dH + offsets[offBase];
                    float fx = ow * sW - pW + kw * dW + offsets[offBase + hw];
                    float floorY = MathF.Floor(fy), floorX = MathF.Floor(fx);
                    int y0 = (int)floorY; int x0 = (int)floorX;
                    int y1 = y0 + 1; int x1 = x0 + 1;
                    float ty = fy - floorY; float tx = fx - floorX;
                    // Branch-free corners: each index clamped into the image (always a legal load), the value weighted by an in-bounds factor (an
                    // out-of-image corner contributes 0) - no divergent loads.
                    // ⚠️ WebGL (SpawnDev.ILGPU 5.4.17): wrong whenever a +1 corner carries weight (any fractional offset), right otherwise, in this form
                    // and the guarded-load form alike; every step passes in isolation (Bilinear_FractionalSteps_MatchHost). Reported to SpawnDev.ILGPU with
                    // DeformConv_Kernel_MatchesHostReference_Configs as the repro (2026-11-08).
                    float fy0 = (y0 >= 0 && y0 < H) ? 1f : 0f, fy1 = (y1 >= 0 && y1 < H) ? 1f : 0f;
                    float fx0 = (x0 >= 0 && x0 < W) ? 1f : 0f, fx1 = (x1 >= 0 && x1 < W) ? 1f : 0f;
                    int cy0 = Math.Min(Math.Max(y0, 0), H - 1), cy1 = Math.Min(Math.Max(y1, 0), H - 1);
                    int cx0 = Math.Min(Math.Max(x0, 0), W - 1), cx1 = Math.Min(Math.Max(x1, 0), W - 1);
                    float v00 = input[(chOff + cy0) * W + cx0] * (fy0 * fx0);
                    float v01 = input[(chOff + cy0) * W + cx1] * (fy0 * fx1);
                    float v10 = input[(chOff + cy1) * W + cx0] * (fy1 * fx0);
                    float v11 = input[(chOff + cy1) * W + cx1] * (fy1 * fx1);
                    float interp = v00 * (1f - ty) * (1f - tx) + v01 * (1f - ty) * tx
                        + v10 * ty * (1f - tx) + v11 * ty * tx;
                    if (hasMask) interp *= mask[((n * offsetGroups + offGrp) * kHW + k) * hw + oh * outW + ow];
                    int wIdx = ((oc * cPerGroup + (ic - g * cPerGroup)) * kH + kh) * kW + kw;
                    sum += interp * weights[wIdx];
                }
            }
        }
        if (hasBias) sum += bias[oc];
        output[idx] = sum;
    }

    private static void BernoulliImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> probs,
        ArrayView1D<float, Stride1D.Dense> output, int seed)
    {
        // Per-thread xorshift32 PRNG seeded from global seed + thread index
        uint state = (uint)(seed + idx * 2654435761); // golden ratio hash
        if (state == 0) state = 1;
        state ^= state << 13; state ^= state >> 17; state ^= state << 5; // xorshift32
        float u = (state & 0x7FFFFF) / (float)0x800000; // [0, 1)
        output[idx] = u < probs[idx] ? 1f : 0f;
    }

    private static void CenterCropPadImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsArr)
    {
        // params: [rank, inShape..., outShape..., inStrides...] (float-stored, cast to int)
        int rank = (int)paramsArr[0];
        // Decode output flat index to coordinates
        int tmp = idx;
        bool inBounds = true;
        int srcIdx = 0;
        for (int d = rank - 1; d >= 0; d--)
        {
            int inSize = (int)paramsArr[1 + d];
            int outSize = (int)paramsArr[1 + rank + d];
            int inStride = (int)paramsArr[1 + 2 * rank + d];
            int outCoord = tmp % outSize;
            tmp /= outSize;
            // Center offset: input is centered within output (or vice versa)
            int inCoord = outCoord - (outSize - inSize) / 2;
            if (inCoord < 0 || inCoord >= inSize) { inBounds = false; break; }
            srcIdx += inCoord * inStride;
        }
        output[idx] = inBounds ? input[srcIdx] : 0f;
    }

    private static void MaxRoiPoolImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> rois, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsArr, ArrayView1D<float, Stride1D.Dense> fparams)
    {
        // params: [C, H, W, outH, outW, roiStride] (float-stored, cast to int)
        //   roiStride=5 → ONNX [batch, x1, y1, x2, y2]; roiStride=4 → [x1,y1,x2,y2] batch 0
        // fparams: [spatialScale]
        int C = (int)paramsArr[0]; int H = (int)paramsArr[1]; int W = (int)paramsArr[2];
        int outH = (int)paramsArr[3]; int outW = (int)paramsArr[4];
        int roiStride = (int)paramsArr[5];
        float spatialScale = fparams[0];
        int tmp = idx;
        int ow = tmp % outW; tmp /= outW;
        int oh = tmp % outH; tmp /= outH;
        int c = tmp % C; int r = tmp / C;
        int roiOff = r * roiStride;
        int batchIdx = 0;
        int xyOff = roiOff;
        if (roiStride >= 5)
        {
            batchIdx = (int)rois[roiOff];
            xyOff = roiOff + 1;
        }
        float x1 = rois[xyOff] * spatialScale;
        float y1 = rois[xyOff + 1] * spatialScale;
        float x2 = rois[xyOff + 2] * spatialScale;
        float y2 = rois[xyOff + 3] * spatialScale;
        // ONNX / Caffe MaxRoiPool: inclusive end (+1), matching the former CPU path.
        float roiW = x2 - x1 + 1f; if (roiW < 1f) roiW = 1f;
        float roiH = y2 - y1 + 1f; if (roiH < 1f) roiH = 1f;
        float binH = roiH / outH; float binW = roiW / outW;
        int hStart = (int)MathF.Floor(y1 + binH * oh);
        int hEnd = (int)MathF.Ceiling(y1 + binH * (oh + 1));
        int wStart = (int)MathF.Floor(x1 + binW * ow);
        int wEnd = (int)MathF.Ceiling(x1 + binW * (ow + 1));
        if (hStart < 0) hStart = 0; if (hEnd > H) hEnd = H;
        if (wStart < 0) wStart = 0; if (wEnd > W) wEnd = W;
        float maxVal = -1e10f;
        int chOff = (batchIdx * C + c) * H;
        for (int ih = hStart; ih < hEnd; ih++)
            for (int iw = wStart; iw < wEnd; iw++)
            {
                float v = input[(chOff + ih) * W + iw];
                if (v > maxVal) maxVal = v;
            }
        output[idx] = maxVal < -1e9f ? 0f : maxVal;
    }

    private static void MaxUnpoolImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> vals,
        ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> output,
        int inputCount)
    {
        // One thread per output position (gather, not scatter — WebGL TF compatible).
        // ONNX MaxUnpool guarantees each output position is the target of at most one
        // input index (it's the inverse of MaxPool), so we can simply scan and overwrite.
        // No early-break — keeps codegen uniform across WGSL / GLSL / Wasm.
        float val = 0f;
        for (int i = 0; i < inputCount; i++)
        {
            if ((int)indices[i] == idx) val = vals[i];
        }
        output[idx] = val;
    }

    private static void HardmaxImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int axisSize)
    {
        // One thread per output element (gather, not scatter — WebGL TF compatible).
        // idx = outer * axisSize + i.
        int i = idx % axisSize;
        int outerIdx = idx / axisSize;
        int offset = outerIdx * axisSize;
        // Re-find the argmax for this row (axisSize reads per thread — same arithmetic
        // intensity as the prior single-thread-per-batch loop, but parallelized across i).
        float maxVal = input[offset];
        int maxIdx = 0;
        for (int j = 1; j < axisSize; j++)
        {
            float v = input[offset + j];
            if (v > maxVal) { maxVal = v; maxIdx = j; }
        }
        output[idx] = (i == maxIdx) ? 1f : 0f;
    }

    private static void DynamicQuantizeImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> scaleOut, ArrayView1D<float, Stride1D.Dense> zpOut,
        ArrayView1D<float, Stride1D.Dense> maxMin)
    {
        // Compute scale and zero_point from pre-reduced max/min (read from GPU buffers)
        float xMax = maxMin[0]; if (xMax < 0f) xMax = 0f;
        float xMin = maxMin[1]; if (xMin > 0f) xMin = 0f;
        float yScale = (xMax - xMin) / 255f;
        if (yScale == 0f) yScale = 1f;
        float yZeroPoint = RoundHalfEven(-xMin / yScale);
        if (yZeroPoint < 0f) yZeroPoint = 0f;
        if (yZeroPoint > 255f) yZeroPoint = 255f;
        // First thread writes scale and zero_point
        if (idx == 0)
        {
            scaleOut[0] = yScale;
            zpOut[0] = yZeroPoint;
        }
        // Quantize: y = clamp(round(x / scale) + zero_point, 0, 255)
        float val = RoundHalfEven(input[idx] / yScale) + yZeroPoint;
        if (val < 0f) val = 0f;
        if (val > 255f) val = 255f;
        output[idx] = val;
    }

    // ONNX quantizes with "round half to even"; floor(v + 0.5) rounds 0.5, 2.5, 4.5 ... up
    private static float RoundHalfEven(float v)
    {
        float down = MathF.Floor(v), rest = v - down;
        if (rest < 0.5f) return down;
        if (rest > 0.5f) return down + 1f;
        float half = down * 0.5f;
        return MathF.Floor(half) == half ? down : down + 1f;
    }

    /// <summary>Where: output[i] = condition[i] != 0 ? x[i] : y[i].</summary>
    private static void WhereImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> cond,
        ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y,
        ArrayView1D<float, Stride1D.Dense> output)
    { output[idx] = cond[idx] != 0f ? x[idx] : y[idx]; }

    /// <summary>
    /// N-D broadcast Where: output[i] = cond[mapC(i)] != 0 ? x[mapX(i)] : y[mapY(i)].
    /// strides layout: [rank, cStrides[0..rank], xStrides[0..rank], yStrides[0..rank], outStrides[0..rank]].
    /// outStrides are dense (never 0) so the coordinate-decompose divide is safe on Wasm;
    /// cond/x/y strides may be 0 for broadcast dims (only multiplied here, never divided).
    /// </summary>
    private static void WhereBroadcastKernel(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> cond,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView1D<float, Stride1D.Dense> y,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> strides)
    {
        int rank = (int)strides[0];
        int cIdx = 0, xIdx = 0, yIdx = 0, remaining = idx;
        for (int d = 0; d < rank; d++)
        {
            int outStride = (int)strides[1 + 3 * rank + d];
            int coord = remaining / outStride;
            remaining = remaining % outStride;
            cIdx += coord * (int)strides[1 + d];
            xIdx += coord * (int)strides[1 + rank + d];
            yIdx += coord * (int)strides[1 + 2 * rank + d];
        }
        output[idx] = cond[cIdx] != 0f ? x[xIdx] : y[yIdx];
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _sqrtKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _sinKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _cosKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _tanKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _argMaxKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _expKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _divKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _powKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _absKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _negKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _reciprocalKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _erfKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _whereKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _whereBroadcastKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _floorKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _ceilKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _logKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _roundKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _atan2Kernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _minKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _maxKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float, float>? _clipKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>? _thresholdedReluKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _shrinkParamKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _dynamicQuantizeKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _isNaNKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _triluKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _lrnKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _hardmaxKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _lpNormKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _globalLpPoolKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _affineGridKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _lpPoolKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _gridSampleKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _roiAlignKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _reverseSequenceKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int>? _maxUnpoolKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _dftKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _col2ImKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _maxRoiPoolKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _stftKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _cumSumKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _deformConvKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _bernoulliKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>>? _centerCropPadKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _equalKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _greaterKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _lessKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _truncateKernel;

    public void Sqrt(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { SqrtKernel(count, input, output); }
    public void Sin(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { SinKernel(count, input, output); }
    public void Cos(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { CosKernel(count, input, output); }
    public void Tan(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { TanKernel(count, input, output); }
    public void ArgMax(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int outerSize, int axisSize, int innerSize)
    { ArgMaxKernel(outerSize * innerSize, input, output, outerSize, axisSize, innerSize); }
    public void Exp(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { ExpKernel(count, input, output); }
    public void Div(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count)
    { DivKernel(count, a, b, output); }
    public void Pow(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count)
    { PowKernel(count, a, b, output); }

    /// <summary>output[i] = a[i] ^ exponent. No exponent BUFFER at all - so no managed array, no CPU
    /// expansion loop, no host-to-device upload, and nothing for the pool to allocate per shape.</summary>
    public void PowScalar(ArrayView1D<float, Stride1D.Dense> a, float exponent,
        ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        if (exponent == 1f) { output.SubView(0, count).CopyFrom(a.SubView(0, count)); return; }      // x^1 = x (pow(NaN, 1) = NaN too)
        _powScalarKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, float, ArrayView1D<float, Stride1D.Dense>, int>(PowScalarImpl);
        _powScalarKernel(count, a, exponent, output, PowScalarMode(exponent));
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float,
        ArrayView1D<float, Stride1D.Dense>, int>? _powScalarKernel;
    public void Abs(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { AbsKernel(count, input, output); }
    public void Neg(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { NegKernel(count, input, output); }
    public void Reciprocal(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { ReciprocalKernel(count, input, output); }
    public void Erf(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { ErfKernel(count, input, output); }
    public void Where(ArrayView1D<float, Stride1D.Dense> cond, ArrayView1D<float, Stride1D.Dense> x,
        ArrayView1D<float, Stride1D.Dense> y, ArrayView1D<float, Stride1D.Dense> output, int count)
    { WhereKernel(count, cond, x, y, output); }

    /// <summary>
    /// N-D broadcast Where on GPU: output = cond != 0 ? x : y, with each input broadcast
    /// (stride-0 on size-1/missing dims) up to outShape. Fixes the transformer causal-mask
    /// case Where(mask[1,1,s,s], scores[1,heads,s,s], scalar mask_value) where the previous
    /// min-element-count fallback computed only 1 element (y is scalar) and left the rest of
    /// the output as stale pooled-buffer garbage — silently destroying every decoder's mask.
    /// </summary>
    public void WhereBroadcastND(
        ArrayView1D<float, Stride1D.Dense> cond,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView1D<float, Stride1D.Dense> y,
        ArrayView1D<float, Stride1D.Dense> output,
        int[] condShape, int[] xShape, int[] yShape, int[] outShape)
    {
        int rank = outShape.Length;
        int outCount = 1;
        for (int i = 0; i < rank; i++) outCount *= outShape[i];

        var cStrides = Operators.BroadcastHelper.ComputeStrides(condShape, outShape);
        var xStrides = Operators.BroadcastHelper.ComputeStrides(xShape, outShape);
        var yStrides = Operators.BroadcastHelper.ComputeStrides(yShape, outShape);
        // Dense output strides (never 0) — the kernel divides idx by these to decompose
        // coordinates; a 0 stride would trap with divide-by-zero on Wasm (same rule as
        // BroadcastBinaryOpND). Input strides may be 0 for broadcast dims (only multiplied).
        var outStrides = new int[rank];
        int denseStride = 1;
        for (int i = rank - 1; i >= 0; i--) { outStrides[i] = denseStride; denseStride *= outShape[i]; }

        // Pack: [rank, cStrides, xStrides, yStrides, outStrides].
        int paramsSize = 1 + 4 * rank;
        var paramsData = new float[paramsSize];
        paramsData[0] = rank;
        for (int i = 0; i < rank; i++) paramsData[1 + i] = cStrides[i];
        for (int i = 0; i < rank; i++) paramsData[1 + rank + i] = xStrides[i];
        for (int i = 0; i < rank; i++) paramsData[1 + 2 * rank + i] = yStrides[i];
        for (int i = 0; i < rank; i++) paramsData[1 + 3 * rank + i] = outStrides[i];

        ArrayView1D<float, Stride1D.Dense> paramsView;
        if (Graph.GraphExecutor.UseCaptureParamSlots)
        {
            // Graph capture: stable per-forward slot - a per-call cuMemAlloc mid-capture is a
            // native 0xC0000005 (SD-Turbo CLIP Where under CudaGraphCapture, 2026-07-03). Same
            // pattern d0cd5a6 gave BroadcastBinaryOpND; this op was missed.
            paramsView = Kernels.CaptureParamArena.Shared(_accelerator).RentStableSlotFloat(paramsData);
        }
        else
        {
            // Write-once buffer per distinct strides content (browser dispatch is async; overwriting races
            // pending dispatches, and a fresh buffer per call leaked one per call).
            paramsView = (_stridesParams ??= new Kernels.ContentParamBuffers<float>(_accelerator)).Get(paramsData);
        }

        WhereBroadcastKernelLazy(outCount, cond, x, y, output, paramsView);
    }

    public void Floor(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { FloorKernel(count, input, output); }
    public void Ceil(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { CeilKernel(count, input, output); }
    public void Log(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { LogKernel(count, input, output); }

    // Reduce-family helpers (2026-10-01). ReduceL2 / ReduceSumSquare squared with Mul(x, x, out) and finished with
    // Sqrt(out, out) / Log(out, out): the same buffer in two storage bindings, which WebGPU forbids (RaCo-ALIKED's
    // descriptor ReduceL2 failed its first browser forward). One input binding each.

    /// <summary>output[i] = input[i] * input[i]. One input binding (Mul(x, x) aliases on WebGPU).</summary>
    public void Square(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        _squareKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>>(SquareImpl);
        _squareKernel(count, input, output);
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _squareKernel;
    private static void SquareImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output)
    { float x = input[idx]; output[idx] = x * x; }

    /// <summary>In-place sqrt. Single buffer binding (WebGPU-safe).</summary>
    public void SqrtInPlace(ArrayView1D<float, Stride1D.Dense> data, int count)
    {
        _sqrtInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>(SqrtInPlaceImpl);
        _sqrtInPlaceKernel(count, data);
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>>? _sqrtInPlaceKernel;
    private static void SqrtInPlaceImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> data)
    { data[idx] = MathF.Sqrt(data[idx]); }

    /// <summary>In-place natural log. Single buffer binding (WebGPU-safe).</summary>
    public void LogInPlace(ArrayView1D<float, Stride1D.Dense> data, int count)
    {
        _logInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>(LogInPlaceImpl);
        _logInPlaceKernel(count, data);
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>>? _logInPlaceKernel;
    private static void LogInPlaceImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> data)
    { data[idx] = MathF.Log(data[idx]); }
    public void Round(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { RoundKernel(count, input, output); }
    /// <summary>atan2(y, x) elementwise, with IEEE quadrant and signed-zero semantics.</summary>
    public void Atan2(ArrayView1D<float, Stride1D.Dense> y, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> output, int count)
    { Atan2Kernel(count, y, x, output); }
    public void Min(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count)
    { MinKernel(count, a, b, output); }
    public void Max(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count)
    { MaxKernel(count, a, b, output); }
    public void Clip(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, float minVal, float maxVal)
    { ClipKernel(count, input, output, minVal, maxVal); }
    public void ThresholdedRelu(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, float alpha)
    { ThresholdedReluKernel(count, input, output, alpha); }
    public void ShrinkParam(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> fparamsBuf, int count)
    { ShrinkParamKernel(count, input, output, fparamsBuf); }
    /// <summary>DynamicQuantizeLinear from the input's maximum and minimum (<paramref name="maxMin"/>, see <see cref="Kernels.ReductionKernels.MaxMin"/>).</summary>
    public void DynamicQuantize(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> scaleOut, ArrayView1D<float, Stride1D.Dense> zpOut, ArrayView1D<float, Stride1D.Dense> maxMin, int count)
    { DynamicQuantizeKernel(count, input, output, scaleOut, zpOut, maxMin); }
    public void IsNaN(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { IsNaNKernel(count, input, output); }
    public void Trilu(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int count)
    { TriluKernel(count, input, output, paramsBuf); }
    public void LRN(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, ArrayView1D<float, Stride1D.Dense> fparamsBuf, int count)
    { LrnKernel(count, input, output, paramsBuf, fparamsBuf); }
    public void Hardmax(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int axisSize)
    { HardmaxKernel(outerSize, input, output, axisSize); }
    public void LpNorm(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int outerTimesInner)
    { LpNormKernel(outerTimesInner, input, output, paramsBuf); }
    public void GlobalLpPool(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int nTimesC)
    { GlobalLpPoolKernel(nTimesC, input, output, paramsBuf); }
    public void AffineGrid(ArrayView1D<float, Stride1D.Dense> theta, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalPixels)
    { AffineGridKernel(totalPixels, theta, output, paramsBuf); }
    public void LpPool(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalOutput)
    { LpPoolKernel(totalOutput, input, output, paramsBuf); }
    public void GridSample(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> grid,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalOutput)
    { GridSampleKernel(totalOutput, input, grid, output, paramsBuf); }
    public void RoiAlign(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> rois,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsBuf,
        ArrayView1D<float, Stride1D.Dense> fparamsBuf, int totalOutput)
    { RoiAlignKernel(totalOutput, input, rois, output, paramsBuf, fparamsBuf); }
    public void ReverseSequence(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> seqLens, ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalElements)
    { ReverseSequenceKernel(totalElements, input, output, seqLens, paramsBuf); }
    public void MaxUnpool(ArrayView1D<float, Stride1D.Dense> vals, ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output, int inputCount, int outSize)
    { MaxUnpoolKernel(outSize, vals, indices, output, inputCount); }
    public void DFT(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalOutputBins)
    { DftKernel(totalOutputBins, input, output, paramsBuf); }
    public void Col2Im(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalScatterOps)
    { Col2ImKernel(totalScatterOps, input, output, paramsBuf); }
    public void MaxRoiPool(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> rois,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsBuf,
        ArrayView1D<float, Stride1D.Dense> fparamsBuf, int totalOutput)
    { MaxRoiPoolKernel(totalOutput, input, rois, output, paramsBuf, fparamsBuf); }
    public void STFT(ArrayView1D<float, Stride1D.Dense> signal, ArrayView1D<float, Stride1D.Dense> window,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalBins)
    { StftKernel(totalBins, signal, window, output, paramsBuf); }
    public void CumSum(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int outerTimesInner)
    { CumSumKernel(outerTimesInner, input, output, paramsBuf); }
    /// <summary>ONNX DeformConv; mask / bias are read only when params flag them (pass distinct placeholder views otherwise).</summary>
    public void DeformConv(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> offsets, ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalOutput)
    { DeformConvKernel(totalOutput, input, weights, offsets, mask, bias, output, paramsBuf); }
    public void Bernoulli(ArrayView1D<float, Stride1D.Dense> probs, ArrayView1D<float, Stride1D.Dense> output,
        int count, int seed)
    { BernoulliKernel(count, probs, output, seed); }
    public void CenterCropPad(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> paramsBuf, int totalOutput)
    { CenterCropPadKernel(totalOutput, input, output, paramsBuf); }
    public void Equal(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count)
    { EqualKernel(count, a, b, output); }
    public void Greater(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count)
    { GreaterKernel(count, a, b, output); }
    public void Less(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count)
    { LessKernel(count, a, b, output); }

    /// <summary>Truncate: round toward zero. output[i] = MathF.Truncate(input[i]).</summary>
    public void Truncate(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    { TruncateKernel(count, input, output); }

    // Each kernel loads on its first use. They were all loaded on the first call of any one: MobileNetV2's first run compiled about 30 kernels it never runs
    // (every element-wise kernel for one ReLU, every normalization for one BatchNorm; ColdStart_MobileNetV2_ShaderCompile_SerialVsParallel, 2026-11-25).
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> SqrtKernel => _sqrtKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(SqrtImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> SinKernel => _sinKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(SinImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> CosKernel => _cosKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(CosImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> TanKernel => _tanKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(TanImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int> ArgMaxKernel => _argMaxKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(ArgMaxImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> ExpKernel => _expKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ExpImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> DivKernel => _divKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(DivImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> PowKernel => _powKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(PowImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> AbsKernel => _absKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(AbsImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> NegKernel => _negKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(NegImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> ReciprocalKernel => _reciprocalKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ReciprocalImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> ErfKernel => _erfKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ErfImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> WhereKernel => _whereKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(WhereImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> WhereBroadcastKernelLazy => _whereBroadcastKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(WhereBroadcastKernel);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> FloorKernel => _floorKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(FloorImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> CeilKernel => _ceilKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(CeilImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> LogKernel => _logKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(LogImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> RoundKernel => _roundKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(RoundImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> Atan2Kernel => _atan2Kernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(Atan2Impl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> MinKernel => _minKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(MinImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> MaxKernel => _maxKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(MaxImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float, float> ClipKernel => _clipKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float, float>(ClipImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float> ThresholdedReluKernel => _thresholdedReluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(ThresholdedReluImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> ShrinkParamKernel => _shrinkParamKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ShrinkParamImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> DynamicQuantizeKernel => _dynamicQuantizeKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(DynamicQuantizeImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> IsNaNKernel => _isNaNKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(IsNaNImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> TriluKernel => _triluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(TriluImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> LrnKernel => _lrnKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(LRNImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> HardmaxKernel => _hardmaxKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(HardmaxImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> LpNormKernel => _lpNormKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(LpNormImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> GlobalLpPoolKernel => _globalLpPoolKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(GlobalLpPoolImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> AffineGridKernel => _affineGridKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(AffineGridImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> LpPoolKernel => _lpPoolKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(LpPoolImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> GridSampleKernel => _gridSampleKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(GridSampleImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> RoiAlignKernel => _roiAlignKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(RoiAlignImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> ReverseSequenceKernel => _reverseSequenceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ReverseSequenceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> MaxUnpoolKernel => _maxUnpoolKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(MaxUnpoolImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> DftKernel => _dftKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(DFTImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> Col2ImKernel => _col2ImKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(Col2ImImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> MaxRoiPoolKernel => _maxRoiPoolKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(MaxRoiPoolImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> StftKernel => _stftKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(STFTImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> CumSumKernel => _cumSumKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(CumSumImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> DeformConvKernel => _deformConvKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(DeformConvImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> BernoulliKernel => _bernoulliKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(BernoulliImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> CenterCropPadKernel => _centerCropPadKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(CenterCropPadImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> EqualKernel => _equalKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(EqualImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> GreaterKernel => _greaterKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(GreaterImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> LessKernel => _lessKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(LessImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> TruncateKernel => _truncateKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(TruncateImpl);

    // Each kernel loads on its first use. They were all loaded on the first call of any one: MobileNetV2's first run compiled about 30 kernels it never runs
    // (every element-wise kernel for one ReLU, every normalization for one BatchNorm; ColdStart_MobileNetV2_ShaderCompile_SerialVsParallel, 2026-11-25).
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> GeluKernel => _geluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(GELUImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> ReluKernel => _reluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ReLUImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> AddKernel => _addKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(AddImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> MulKernel => _mulKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(MulImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> AddBiasKernel => _addBiasKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(AddBiasImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> BroadcastMulKernel => _broadcastMulKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(BroadcastMulImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> BroadcastDivKernel => _broadcastDivKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(BroadcastDivImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> BroadcastSubKernel => _broadcastSubKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(BroadcastSubImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int> AddRowBiasKernel => _addRowBiasKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(AddRowBiasImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float> ScaleKernel => _scaleKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(ScaleImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int> TransposeLastTwoKernel => _transposeLastTwoKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(TransposeLastTwoImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>> GeluInPlaceKernel => _geluInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>(GELUInPlaceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>> ReluInPlaceKernel => _reluInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>(ReLUInPlaceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>> TruncateInPlaceKernel => _truncateInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>(TruncateInPlaceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float> ScaleInPlaceKernel => _scaleInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float>(ScaleInPlaceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float> AddScalarInPlaceKernel => _addScalarInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float>(AddScalarInPlaceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float> FillKernel => _fillKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float>(FillImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, DelegateSpecialization<Func<float, float, float>>> BroadcastBinaryKernelLazy => _broadcastBinaryKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, DelegateSpecialization<Func<float, float, float>>>(BroadcastBinaryKernel);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> AddInPlaceKernel => _addInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(AddInPlaceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float> AddScaledInPlaceKernel => _addScaledInPlaceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(AddScaledInPlaceImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int> ConcatLastDimKernel => _concatLastDimKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(ConcatLastDimImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int> BilinearUpsampleKernel => _bilinearUpsampleKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(BilinearUpsampleImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int> BilinearUpsampleACKernel => _bilinearUpsampleACKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(BilinearUpsampleACImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float, int> BicubicResizeKernel => _bicubicResizeKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float, int>(BicubicResizeImpl);

    // ─────────────────────────────────────────────────────────────
    //  Generic unary op via DelegateSpecialization (trig, activation, etc.)
    // ─────────────────────────────────────────────────────────────

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        DelegateSpecialization<Func<float, float>>>? _unaryOpKernel;

    private static void UnaryOpKernel(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        DelegateSpecialization<Func<float, float>> op)
    {
        output[idx] = op.Value(input[idx]);
    }

    private void EnsureUnaryLoaded()
    {
        _unaryOpKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            DelegateSpecialization<Func<float, float>>>(UnaryOpKernel);
    }

    /// <summary>Apply a generic unary function element-wise via DelegateSpecialization.</summary>
    public void UnaryOp(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int count,
        DelegateSpecialization<Func<float, float>> op)
    {
        EnsureUnaryLoaded();
        _unaryOpKernel!(count, input, output, op);
    }

    // Trig functions
    private static float AcosOp(float x) => MathF.Acos(x);
    // Acosh/Asinh/Atanh use mathematical identities — MathF.Acosh etc. cause PTX JIT failure on CUDA
    private static float AcoshOp(float x) => MathF.Log(x + MathF.Sqrt(x * x - 1f));
    private static float AsinOp(float x) => MathF.Asin(x);
    private static float AsinhOp(float x) => MathF.Log(x + MathF.Sqrt(x * x + 1f));
    private static float AtanOp(float x) => MathF.Atan(x);
    private static float AtanhOp(float x) => 0.5f * MathF.Log((1f + x) / (1f - x));
    private static float CoshOp(float x) => MathF.Cosh(x);
    private static float SinhOp(float x) => MathF.Sinh(x);

    // Activations
    private static float EluOp(float x) => x >= 0f ? x : MathF.Exp(x) - 1f;
    private static float CeluOp(float x) => MathF.Max(0f, x) + MathF.Min(0f, MathF.Exp(x) - 1f);
    private static float SeluOp(float x) => x > 0f ? 1.0507f * x : 1.0507f * 1.67326f * (MathF.Exp(x) - 1f);
    private static float SoftplusOp(float x) => MathF.Log(1f + MathF.Exp(x));
    private static float SoftsignOp(float x) => x / (1f + MathF.Abs(x));
    private static float MishOp(float x) => x * MathF.Tanh(MathF.Log(1f + MathF.Exp(x)));
    private static float ThresholdedReluOp(float x) => x > 1f ? x : 0f; // default alpha=1
    internal static float ShrinkOp(float x) => x > 0.5f ? x : x < -0.5f ? x : 0f; // default lambd=0.5, bias=0 — output is x unchanged outside threshold
    // float.IsInfinity generates invalid GLSL on WebGL — use comparison instead
    private static float IsInfOp(float x) => (x == float.PositiveInfinity || x == float.NegativeInfinity) ? 1f : 0f;

    public void Acos(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.AcosOp);
    public void Acosh(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.AcoshOp);
    public void Asin(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.AsinOp);
    public void Asinh(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.AsinhOp);
    public void Atan(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.AtanOp);
    public void Atanh(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.AtanhOp);
    public void Cosh(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.CoshOp);
    public void Sinh(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.SinhOp);
    public void Elu(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.EluOp);
    public void Celu(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.CeluOp);
    public void Selu(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.SeluOp);
    public void Softplus(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.SoftplusOp);
    public void Softsign(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.SoftsignOp);
    public void Mish(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.MishOp);
    public void IsInf(ArrayView1D<float, Stride1D.Dense> i, ArrayView1D<float, Stride1D.Dense> o, int n)
        => UnaryOp(i, o, n, Specs.IsInfOp);

    /// <summary>Validate GELU against CPU reference.</summary>
    public async Task ValidateGELUAsync(int count = 1000)
    {
        
        var accelerator = _accelerator;

        var rng = new Random(42);
        var input = new float[count];
        for (int i = 0; i < count; i++) input[i] = (float)(rng.NextDouble() * 6 - 3);

        // CPU reference (erf-based GELU matching GPU implementation)
        var cpuOut = new float[count];
        for (int i = 0; i < count; i++)
        {
            float x = input[i];
            // erf-based GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
            double erfVal = Erf(x / Math.Sqrt(2.0));
            cpuOut[i] = (float)(0.5 * x * (1.0 + erfVal));
        }

        // Abramowitz & Stegun erf approximation (same as GPU kernel)
        static double Erf(double x)
        {
            double ax = Math.Abs(x);
            const double p = 0.3275911;
            const double a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
            const double a4 = -1.453152027, a5 = 1.061405429;
            double t = 1.0 / (1.0 + p * ax);
            double erfAbs = 1.0 - (a1 * t + a2 * t * t + a3 * t * t * t + a4 * t * t * t * t + a5 * t * t * t * t * t) * Math.Exp(-ax * ax);
            return x < 0 ? -erfAbs : erfAbs;
        }

        using var inputBuf = accelerator.Allocate1D(input);
        using var outputBuf = accelerator.Allocate1D<float>(count);
        GELU(inputBuf.View, outputBuf.View, count);
        await accelerator.SynchronizeAsync();
        var gpuOut = await outputBuf.CopyToHostAsync<float>(0, count);

        float maxErr = 0f;
        for (int i = 0; i < count; i++)
            maxErr = MathF.Max(maxErr, MathF.Abs(cpuOut[i] - gpuOut[i]));

        if (InferenceSession.VerboseLogging) Console.WriteLine($"[GELU] Validate {count} elements: maxErr={maxErr:E3}");
    }

    // ─────────────────────────────────────────────────────────────
    //  GPU-side verification (no large CPU readbacks)
    // ─────────────────────────────────────────────────────────────

    private MemoryBuffer1D<float, Stride1D.Dense>? _compareResultBuf;

    /// <summary>
    /// GPU kernel: compute |actual[i] - expected[i]|, atomically accumulate sum and max
    /// into results[0] (sum) and results[1] (max). Results buffer must be zeroed first.
    /// </summary>
    // ── Two-stage compare reduction ──
    //
    // 🔴 WHAT THE ATOMIC VERSION COST. Every element did Atomic.Add and Atomic.Max against THE SAME TWO
    // ADDRESSES, so N elements meant N serialized read-modify-writes on one dword - a parallel dispatch that
    // executes end to end. MEASURED 2026-09-15 on a 1,605,632-element compare (RTX 4070):
    //
    //     WebGPU 6,180 ms   OpenCL 14,032 ms   CUDA 4.6 ms   Wasm 58 ms   WebGL 45 ms
    //
    // linear in N at ~3.9 µs/element on WebGPU. CUDA hides it in hardware float atomics; WebGL never ran it
    // (it took the readback fallback). This is the TEST HARNESS - AssertCloseGpu - so every test comparing a
    // large tensor paid it, and on WebGPU a 6-12 s dispatch is squarely in Windows TDR territory. That is
    // what hung the D3D12 device in InstanceNorm_StyleMosaicShape_MatchesCpu and cost the whole WebGPU lane,
    // twice. OpenCL never hung, so it simply paid 14 s a compare in silence.
    //
    // ⚠️ AND IT HID FROM ITS OWN BENCHMARK. A first attempt to price it built `actual` FROM `expected`, so
    // every absDiff was 0 and Atomic.Max never had to swap - it reported 43.5 ms and "exonerated" the
    // atomics. Pick the fixture from the PROPERTY (contention needs a max that keeps moving), not from
    // convenience. See [[fb-choose-fixture-violate]].
    //
    // The replacement is the shape [[ref-one-thread-per-output]] already records for ReduceMin/Max: a fixed
    // number of threads stride through the tensor into per-thread partials, then ONE thread folds the
    // partials. No atomics and no shared memory, so it is identical on every backend - which is also why the
    // WebGL special case and its full-tensor CopyToHostAsync could be deleted rather than kept in parallel.
    private const int ComparePartials = 1024;

    private static void ComparePartialImpl(Index1D p,
        ArrayView1D<float, Stride1D.Dense> actual,
        ArrayView1D<float, Stride1D.Dense> expected,
        ArrayView1D<float, Stride1D.Dense> partialSums,
        ArrayView1D<float, Stride1D.Dense> partialMaxes,
        int count)
    {
        // Stride equals the launched thread count, so the reads are coalesced across threads and every
        // element is visited exactly once.
        float sum = 0f, max = 0f;
        for (int i = p; i < count; i += ComparePartials)
        {
            float a = actual[i], e = expected[i];
            float d = a == e ? 0f : a - e;   // equal infinities are a match (inf - inf is NaN)
            if (d < 0f) d = -d;
            sum += d;                        // a NaN never raises max, but it sticks in the sum: CompareOnGpuAsync reads it there
            if (d > max) max = d;
        }
        partialSums[p] = sum;
        partialMaxes[p] = max;
    }

    /// <summary>Folds the <see cref="ComparePartials"/> partials into results[0]=sum, results[1]=max.
    /// One thread, <see cref="ComparePartials"/> iterations - trivial next to the strided pass, and it keeps
    /// the readback at the 2 floats the caller already expected.</summary>
    private static void CompareFoldImpl(Index1D _,
        ArrayView1D<float, Stride1D.Dense> partialSums,
        ArrayView1D<float, Stride1D.Dense> partialMaxes,
        ArrayView1D<float, Stride1D.Dense> results,
        int used)
    {
        float sum = 0f, max = 0f;
        for (int i = 0; i < used; i++)
        {
            sum += partialSums[i];
            float m = partialMaxes[i];
            if (m > max) max = m;
        }
        results[0] = sum;
        results[1] = max;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _comparePartialKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int>? _compareFoldKernel;
    private MemoryBuffer1D<float, Stride1D.Dense>? _comparePartialSums, _comparePartialMaxes;

    // (The WebGL-only per-element absDiff kernel and its full-tensor buffer lived here. Both existed solely
    // because WebGL has no Atomic.Max; the two-stage reduction above uses no atomics on any backend, so the
    // fallback had nothing left to fall back from. It is deleted rather than kept beside the general path -
    // a second implementation of one job is where a fix lands on only one of them.)

    /// <summary>
    /// Compare two GPU buffers and return (meanError, maxError). A NaN in either buffer returns (+Infinity, +Infinity),
    /// so a caller's "maxError &gt; tolerance" fails: before 2026-12-21 a NaN left maxError at 0 and an all-NaN output passed.
    /// On atomics-capable backends (WebGPU/Wasm/CUDA/OpenCL/CPU) the reduction
    /// runs on GPU via Atomic.Add+Atomic.Max and only 2 floats read back.
    /// WebGL has no atomics so we use a per-element absDiff kernel + CPU
    /// reduction over the readback array. Slower for large tensors but
    /// correct (WebGL is a fallback backend; perf parity isn't expected).
    /// </summary>
    public async Task<(float meanError, float maxError)> CompareOnGpuAsync(
        ArrayView1D<float, Stride1D.Dense> actual,
        ArrayView1D<float, Stride1D.Dense> expected,
        int count)
    {
        // ONE path for every backend now. The WebGL fork that used to live here ran a per-element absDiff
        // kernel and then CopyToHostAsync'd the WHOLE tensor to reduce it on the CPU - 6.4 MB across the
        // boundary for two floats, which is the bulk-copy rule's exact prohibition. It existed only because
        // WebGL has no Atomic.Max. Removing the atomics removed the reason for the fork, and a single path
        // cannot develop the "a guard on only one of the two" disease.
        _comparePartialKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(ComparePartialImpl);
        _compareFoldKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int>(CompareFoldImpl);

        // 🔴 ALWAYS EXACTLY ComparePartials THREADS. The stride inside ComparePartialImpl is the compile-time
        // constant, so launching min(ComparePartials, count) threads instead - which looks like the thrifty
        // thing to do - leaves every element between `count` and ComparePartials VISITED BY NOBODY, and the
        // comparison silently reports a smaller error over a subset. When a strided loop's stride is a
        // constant, the launch width is not a free parameter: it must equal that constant.
        // For count < ComparePartials the surplus threads simply run zero iterations and publish the correct
        // identities (0 for sum, 0 for max), so the fold stays exact with no special case.
        _comparePartialSums ??= _accelerator.Allocate1D<float>(ComparePartials);
        _comparePartialMaxes ??= _accelerator.Allocate1D<float>(ComparePartials);
        _compareResultBuf ??= _accelerator.Allocate1D<float>(2);

        _comparePartialKernel(ComparePartials, actual, expected,
            _comparePartialSums.View, _comparePartialMaxes.View, count);
        _compareFoldKernel(1, _comparePartialSums.View, _comparePartialMaxes.View,
            _compareResultBuf.View, ComparePartials);
        await _accelerator.SynchronizeAsync();

        var results = await _compareResultBuf.CopyToHostAsync<float>(0, 2);
        if (float.IsNaN(results[0]) || float.IsNaN(results[1])) return (float.PositiveInfinity, float.PositiveInfinity);
        return (results[0] / count, results[1]);
    }

    // ─────────────────────────────────────────────────────────────
    //  GPU-side finite-check verification (no large CPU readback)
    // ─────────────────────────────────────────────────────────────

    private MemoryBuffer1D<float, Stride1D.Dense>? _finiteCheckResultBuf;

    /// <summary>
    /// GPU kernel: classify v as NaN/Inf/finite, atomically accumulate
    /// nanCount(results[0]) + absSum(results[1]) + absMax(results[2]).
    /// AggressiveInlining per `feedback_methodimpl_inlining_directives.md`.
    /// </summary>
    // 🔴 THE IDENTICAL DEFECT THE COMPARE PATH JUST SHED, in the sibling twenty lines away.
    // FiniteCheckReduceImpl used to do Atomic.Add(results[1]) + Atomic.Max(results[2]) per element against
    // the SAME addresses - the exact contention that cost 6,180 ms on WebGPU and 14,032 ms on OpenCL for a
    // 1.6M compare, and hung the D3D12 device. It was found by grepping the library for every Atomic.Add /
    // Atomic.Max after fixing the first one, because fixing one of two siblings and leaving the other is
    // this codebase's recurring failure (see the InstanceNorm/RMSNorm cooperative path, and the scratch-ring
    // note in NormalizationKernels).
    //
    // Same two-stage shape: ComparePartials threads stride into per-thread partials, one thread folds. No
    // atomics anywhere, so the WebGL tag-buffer fallback - which read the WHOLE tensor back to the host to
    // produce three numbers - is deleted with it.
    private static void FiniteCheckPartialImpl(Index1D p,
        ArrayView1D<float, Stride1D.Dense> data,
        ArrayView1D<float, Stride1D.Dense> partialNaN,
        ArrayView1D<float, Stride1D.Dense> partialSums,
        ArrayView1D<float, Stride1D.Dense> partialMaxes,
        int count)
    {
        float nan = 0f, sum = 0f, max = 0f;
        for (int i = p; i < count; i += ComparePartials)
        {
            float v = data[i];
            bool isNaN = v != v;
            bool isInf = v > 1.7e38f || v < -1.7e38f;
            if (isNaN || isInf) nan += 1f;
            else
            {
                float absV = v < 0f ? -v : v;
                sum += absV;
                if (absV > max) max = absV;
            }
        }
        partialNaN[p] = nan;
        partialSums[p] = sum;
        partialMaxes[p] = max;
    }

    /// <summary>Folds the finite-check partials into results[0]=nanCount, [1]=absSum, [2]=absMax.</summary>
    private static void FiniteCheckFoldImpl(Index1D _,
        ArrayView1D<float, Stride1D.Dense> partialNaN,
        ArrayView1D<float, Stride1D.Dense> partialSums,
        ArrayView1D<float, Stride1D.Dense> partialMaxes,
        ArrayView1D<float, Stride1D.Dense> results,
        int used)
    {
        float nan = 0f, sum = 0f, max = 0f;
        for (int i = 0; i < used; i++)
        {
            nan += partialNaN[i];
            sum += partialSums[i];
            float m = partialMaxes[i];
            if (m > max) max = m;
        }
        results[0] = nan;
        results[1] = sum;
        results[2] = max;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _finiteCheckPartialKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _finiteCheckFoldKernel;
    private MemoryBuffer1D<float, Stride1D.Dense>? _finiteCheckPartialNaN,
        _finiteCheckPartialSums, _finiteCheckPartialMaxes;

    /// <summary>
    /// GPU-side finite check + reduction. Returns (nanCount, absSum, absMax).
    /// Reads only 3 floats back on atomics-capable backends; falls back to a
    /// per-element absV+NaN-tag kernel on WebGL with CPU reduction over the tag
    /// buffer. Use this in tests instead of `CopyToHostAsync` + CPU loop per
    /// the project CLAUDE.md "tests must not waste resources" rule.
    /// </summary>
    public async Task<(int nanCount, float absSum, float absMax)> FiniteCheckOnGpuAsync(
        ArrayView1D<float, Stride1D.Dense> data, int count)
    {
        // One path for every backend - see the note on the kernels above. The launch width must equal the
        // stride constant, so it is always ComparePartials; surplus threads run zero iterations and publish
        // the correct identities.
        _finiteCheckPartialKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(FiniteCheckPartialImpl);
        _finiteCheckFoldKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(FiniteCheckFoldImpl);

        _finiteCheckPartialNaN ??= _accelerator.Allocate1D<float>(ComparePartials);
        _finiteCheckPartialSums ??= _accelerator.Allocate1D<float>(ComparePartials);
        _finiteCheckPartialMaxes ??= _accelerator.Allocate1D<float>(ComparePartials);
        _finiteCheckResultBuf ??= _accelerator.Allocate1D<float>(3);

        _finiteCheckPartialKernel(ComparePartials, data,
            _finiteCheckPartialNaN.View, _finiteCheckPartialSums.View, _finiteCheckPartialMaxes.View, count);
        _finiteCheckFoldKernel(1, _finiteCheckPartialNaN.View, _finiteCheckPartialSums.View,
            _finiteCheckPartialMaxes.View, _finiteCheckResultBuf.View, ComparePartials);
        await _accelerator.SynchronizeAsync();
        var results = await _finiteCheckResultBuf.CopyToHostAsync<float>(0, 3);
        return ((int)results[0], results[1], results[2]);
    }

    public void Dispose()
    {
        _stridesParams?.Dispose();
        _stridesParams = null;
        _compareResultBuf?.Dispose();
        _comparePartialSums?.Dispose();
        _comparePartialMaxes?.Dispose();
        _nearestParamsBuf?.Dispose();
        _finiteCheckResultBuf?.Dispose();
        _finiteCheckPartialNaN?.Dispose();
        _finiteCheckPartialSums?.Dispose();
        _finiteCheckPartialMaxes?.Dispose();
    }
}
