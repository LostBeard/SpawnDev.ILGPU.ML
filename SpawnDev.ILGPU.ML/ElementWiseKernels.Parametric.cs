using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>Element by element functions with up to two numbers beside the element (a slope, a threshold, a width of an integer type), and the functions themselves.</summary>
public partial class ElementWiseKernels
{
    /// <summary>The functions for <see cref="Unary"/> and <see cref="Binary"/>: element (or two), then the numbers.</summary>
    internal static class Functions
    {
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> Elu = new(ElementWiseKernels.EluOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> Celu = new(ElementWiseKernels.CeluOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> Selu = new(ElementWiseKernels.SeluOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> Swish = new(ElementWiseKernels.SwishOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> IsInf = new(ElementWiseKernels.IsInfOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> Log1p = new(ElementWiseKernels.Log1pOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> Expm1 = new(ElementWiseKernels.Expm1Of);
        /// <summary>|x|^p</summary>
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> PowerOfMagnitude = new(ElementWiseKernels.PowerOfMagnitudeOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> Above = new(ElementWiseKernels.AboveOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> SubtractFrom = new(ElementWiseKernels.SubtractFromOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> WrapInteger = new(ElementWiseKernels.WrapIntegerOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> IsNotZero = new(ElementWiseKernels.IsNotZeroOf);
        /// <summary>The nearest whole number (of two the even one) from p to q.</summary>
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> RoundWithin = new(ElementWiseKernels.RoundWithinOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> ToInteger = new(ElementWiseKernels.ToIntegerOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> ToSmallFloat = new(ElementWiseKernels.ToSmallFloatOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> ToPowerOfTwo = new(ElementWiseKernels.ToPowerOfTwoOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> BitsOf = new(ElementWiseKernels.BitsOfNumber);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> FromBits = new(ElementWiseKernels.NumberOfBits);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> OtherSign = new(ElementWiseKernels.OtherSignOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> ProductTimes = new(ElementWiseKernels.ProductTimesOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> GatedSwish = new(ElementWiseKernels.GatedSwishOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> GatedGelu = new(ElementWiseKernels.GatedGeluOf);
        internal static readonly DelegateSpecialization<Func<float, float, float, float>> GatedGeluTanh = new(ElementWiseKernels.GatedGeluTanhOf);
    }

    internal static float EluOf(float x, float alpha, float _) => x >= 0f ? x : alpha * (MathF.Exp(x) - 1f);
    internal static float CeluOf(float x, float alpha, float _) => x >= 0f ? x : alpha * (MathF.Exp(x / alpha) - 1f);
    internal static float SeluOf(float x, float alpha, float gamma) => x > 0f ? gamma * x : gamma * (alpha * (MathF.Exp(x) - 1f));
    internal static float SwishOf(float x, float alpha, float _) => x / (1f + MathF.Exp(-alpha * x));
    internal static float PowerOfMagnitudeOf(float x, float p, float _) => p == 1f ? MathF.Abs(x) : x == 0f ? 0f : MathF.Pow(MathF.Abs(x), p);
    internal static float AboveOf(float x, float threshold, float _) => x > threshold ? 1f : 0f;
    internal static float SubtractFromOf(float x, float from, float _) => from - x;

    // compared, not float.IsInfinity: that is invalid GLSL on WebGL
    internal static float IsInfOf(float x, float negative, float positive)
    {
        float below = x == float.NegativeInfinity ? 1f : 0f, above = x == float.PositiveInfinity ? 1f : 0f;
        return below * negative + above * positive > 0f ? 1f : 0f;
    }

    /// <summary>log(1 + x) without losing a small x in the sum: near zero it is 2 atanh(x / (2 + x)), whose series needs four terms for |x| below a quarter.</summary>
    internal static float Log1pOf(float x, float _, float __)
    {
        if (x > 0.25f || x < -0.25f) return MathF.Log(1f + x);
        float s = x / (2f + x), s2 = s * s;
        return 2f * s * (1f + s2 * (1f / 3f + s2 * (1f / 5f + s2 * (1f / 7f + s2 * (1f / 9f)))));
    }

    /// <summary>exp(x) - 1 without losing a small x in the difference: the series near zero.</summary>
    internal static float Expm1Of(float x, float _, float __)
    {
        if (x > 0.5f || x < -0.5f) return MathF.Exp(x) - 1f;
        return x * (1f + x * (1f / 2f) * (1f + x * (1f / 3f) * (1f + x * (1f / 4f) * (1f + x * (1f / 5f) * (1f + x * (1f / 6f) * (1f + x * (1f / 7f) * (1f + x * (1f / 8f))))))));
    }

    /// <summary>What an integer type of <paramref name="bits"/> bits keeps of a whole number: the value modulo 2^bits, in the type's range. A value in the range already is left alone: a small negative one plus 2^32 has no place in a float.</summary>
    internal static float WrapIntegerOf(float x, float bits, float signed)
    {
        float range = PowerOfTwo((int)bits), low = signed > 0f ? range * -0.5f : 0f;
        if (x >= low && x < low + range) return x;
        return x - MathF.Floor(x * PowerOfTwo(-(int)bits) + (signed > 0f ? 0.5f : 0f)) * range;
    }

    /// <summary>The nearest whole number, of two the even one; without MathF.Round, which not every backend has as such.</summary>
    internal static float RoundToEven(float x)
    {
        if (MathF.Abs(x) >= 8388608f) return x;      // whole already; adding a half would be rounded itself
        float up = x + 0.5f, r = MathF.Floor(up);
        return up == r && MathF.Floor(r * 0.5f) * 2f != r ? r - 1f : r;
    }

    internal static float IsNotZeroOf(float x, float _, float __) => x != 0f ? 1f : 0f;
    internal static float RoundWithinOf(float x, float low, float high) { float r = RoundToEven(x); return r < low ? low : r > high ? high : r; }
    internal static float ProductTimesOf(float a, float b, float factor) => a * b * factor;

    /// <summary>The whole number of <paramref name="x"/> in an integer type: the fraction goes, and of a number that does not fit the lowest <paramref name="bits"/> bits stay (0 bits: a type as wide as
    /// a float or wider, nothing goes). <paramref name="kind"/>: 1 = signed; 2 more = 0 for what does not fit.</summary>
    internal static float ToIntegerOf(float x, float bits, float kind)
    {
        float whole = x < 0f ? MathF.Ceiling(x) : MathF.Floor(x);
        if (bits == 0f) return whole;
        float wrapped = WrapIntegerOf(whole, bits, kind == 1f || kind == 3f ? 1f : 0f);
        return kind >= 2f && wrapped != whole ? 0f : wrapped;
    }

    /// <summary>
    /// <paramref name="x"/> rounded to a float type of 8 or 4 bits (ONNX's data types 17 to 20 and 23), halves to the even neighbour. <paramref name="beyond"/>: what a magnitude above the type's largest becomes.
    /// </summary>
    internal static float ToSmallFloatOf(float x, float type, float beyond)
    {
        // digits after the leading one, the exponent of the smallest normal number, the largest number
        int digits = type < 19f ? 3 : type < 21f ? 2 : 1, smallest = type == 17f ? -6 : type == 18f ? -7 : type == 19f ? -14 : type == 20f ? -15 : 0;
        float most = type == 17f ? 448f : type == 18f ? 240f : type < 21f ? 57344f : 6f;
        uint bits = Interop.FloatAsInt(x); int exponent = (int)((bits >> 23) & 255u) - 127;
        if (exponent == 128) return (bits & 0x7FFFFFu) != 0u ? x : bits >> 31 != 0u ? -beyond : beyond;
        if (exponent < smallest) exponent = smallest;
        if (exponent > 100) exponent = 100;          // far above every type's largest: the powers below stay finite
        float rounded = RoundHalfEven(x * PowerOfTwo(digits - exponent)) * PowerOfTwo(exponent - digits);
        if (rounded > most) return beyond;
        if (rounded < -most) return -beyond;
        return rounded == 0f && (type == 18f || type == 20f) ? 0f : rounded;      // these two have no negative zero
    }

    /// <summary>The magnitude of <paramref name="x"/> as a power of two from 2^-127 to 2^127 (FLOAT8E8M0). <paramref name="mode"/>: 0 = the next one below, 1 = above, 2 = the nearest, a half up.
    /// <paramref name="saturate"/>: 1, or not a number for the result of what is too large.</summary>
    internal static float ToPowerOfTwoOf(float x, float mode, float saturate)
    {
        uint bits = Interop.FloatAsInt(x) & 0x7FFFFFFFu;
        int exponent = (int)(bits >> 23) - 127; uint rest = bits & 0x7FFFFFu;
        if (exponent == 128) return Interop.IntAsFloat(bits | 0x7FC00000u);      // infinity and what is not a number become the latter
        if (exponent > -127 && (mode == 1f && rest != 0u || mode == 2f && rest >= 0x400000u)) exponent++;
        if (exponent > 127) return PowerOfTwo(127) * saturate;
        return PowerOfTwo(exponent);
    }

    /// <summary>The bits of a float as a whole number, <paramref name="unsigned"/> or signed.</summary>
    internal static float BitsOfNumber(float x, float unsigned, float _)
    {
        uint bits = Interop.FloatAsInt(x);
        return unsigned > 0f ? (float)(bits >> 16) * 65536f + (float)(bits & 0xFFFFu) : (float)(int)bits;
    }

    /// <summary>The float with the bits of a whole number of 32 bits.</summary>
    internal static float NumberOfBits(float x, float _, float __)
    {
        float whole = x < 0f ? x + 4294967296f : x, high = MathF.Floor(whole * (1f / 65536f));
        return Interop.IntAsFloat(((uint)(int)high << 16) | (uint)(int)(whole - high * 65536f));
    }

    /// <summary>A whole number of 32 bits, its highest bit read as part of the number (<paramref name="unsigned"/>) or as the sign.</summary>
    internal static float OtherSignOf(float x, float unsigned, float _) => unsigned > 0f ? (x < 0f ? x + 4294967296f : x) : x >= 2147483648f ? x - 4294967296f : x;

    /// <summary>2^n exactly, for n from -127 to 127: a product of powers of two (on a GPU neither MathF.Pow nor a division has to be exact).</summary>
    internal static float PowerOfTwo(int n)
    {
        int k = n < 0 ? -n : n;
        float p = 1f, f = n < 0 ? 0.5f : 2f;
        if ((k & 1) != 0) p *= f;
        f *= f; if ((k & 2) != 0) p *= f;
        f *= f; if ((k & 4) != 0) p *= f;
        f *= f; if ((k & 8) != 0) p *= f;
        f *= f; if ((k & 16) != 0) p *= f;
        f *= f; if ((k & 32) != 0) p *= f;
        f *= f; if ((k & 64) != 0) p *= f;
        return p;
    }

    internal static float GatedSwishOf(float a, float b, float alpha) => a / (1f + MathF.Exp(-alpha * a)) * b;

    // outside of -10 .. 10 the tanh is -1 or 1; a driver that computes it from exponentials would give no number for the cube of a large one
    internal static float GatedGeluTanhOf(float a, float b, float _)
        => a > 10f ? a * b : a < -10f ? 0f : 0.5f * a * (1f + MathF.Tanh(0.7978845608028654f * (a + 0.044715f * a * a * a))) * b;

    internal static float GatedGeluOf(float a, float b, float _)
    {
        if (a > 10f) return a * b;
        if (a < -10f) return 0f;
        float z = a * 0.7071067811865475f, az = z < 0f ? -z : z, t = 1f / (1f + 0.3275911f * az);
        float erf = 1f - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * MathF.Exp(-az * az);
        return 0.5f * a * (1f + (z < 0f ? -erf : erf)) * b;
    }

    // ONNX BitShift. The shifted value is computed in floats, where a power of two only moves the exponent; the operator then keeps what the type has room for (WrapInteger).
    // A shift below zero or past the type's width moves every bit out: 0, or -1 for a negative number shifted right.
    internal static float BroadcastBitShiftLeftOp(float a, float b)
    {
        if (b < 0f || b >= 64f) return 0f;
        return a * PowerOfTwo((int)b);
    }
    internal static float BroadcastBitShiftRightOp(float a, float b)
    {
        if (b < 0f || b >= 64f) return a < 0f ? -1f : 0f;
        return MathF.Floor(a * PowerOfTwo(-(int)b));
    }

    /// <summary>ONNX Mod with fmod = 0 on floats: the remainder with the sign of the divisor, as Python's %. NaN for a divisor of zero and for a dividend that is not finite.</summary>
    internal static float BroadcastFloatFloorModOp(float a, float b)
    {
        if (b == 0f || !(a > float.NegativeInfinity) || !(a < float.PositiveInfinity)) return float.NaN;
        float r = b == float.PositiveInfinity || b == float.NegativeInfinity ? a : a % b;
        if (r != 0f && (r < 0f) != (b < 0f)) r += b;
        return r;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float, float, DelegateSpecialization<Func<float, float, float, float>>>? _unaryWithNumbers;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float, float, DelegateSpecialization<Func<float, float, float, float>>>? _unaryInPlace;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float, DelegateSpecialization<Func<float, float, float, float>>>? _binaryWithNumber;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float, int>? _argExtreme;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _hardmaxAlong;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _oneHot;

    private static void UnaryWithNumbersImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, float p, float q,
        DelegateSpecialization<Func<float, float, float, float>> f) => output[i] = f.Value(input[i], p, q);

    private static void UnaryInPlaceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> data, float p, float q, DelegateSpecialization<Func<float, float, float, float>> f)
        => data[i] = f.Value(data[i], p, q);

    private static void BinaryWithNumberImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, float p,
        DelegateSpecialization<Func<float, float, float, float>> f) => output[i] = f.Value(a[i], b[i], p);

    internal const float SeluAlpha = 1.67326319217681884765625f, SeluGamma = 1.05070102214813232421875f;

    /// <summary>x, or alpha * (exp(x) - 1) below zero.</summary>
    public void Elu(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, float alpha = 1f) => Unary(input, output, count, Functions.Elu, alpha);
    /// <summary>x, or alpha * (exp(x / alpha) - 1) below zero.</summary>
    public void Celu(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, float alpha = 1f) => Unary(input, output, count, Functions.Celu, alpha);
    /// <summary>gamma * x, or gamma * alpha * (exp(x) - 1) below zero.</summary>
    public void Selu(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, float alpha = SeluAlpha, float gamma = SeluGamma)
        => Unary(input, output, count, Functions.Selu, alpha, gamma);
    /// <summary>1 for an infinity of a kind asked for, else 0.</summary>
    public void IsInf(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, bool negative = true, bool positive = true)
        => Unary(input, output, count, Functions.IsInf, negative ? 1f : 0f, positive ? 1f : 0f);

    /// <summary>output = f(input, p, q), element by element.</summary>
    internal void Unary(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, DelegateSpecialization<Func<float, float, float, float>> f, float p = 0f, float q = 0f)
    {
        if (count == 0) return;
        (_unaryWithNumbers ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float, float,
            DelegateSpecialization<Func<float, float, float, float>>>(UnaryWithNumbersImpl))(count, input, output, p, q, f);
    }

    /// <summary>data = f(data, p, q), element by element.</summary>
    internal void UnaryInPlace(ArrayView1D<float, Stride1D.Dense> data, int count, DelegateSpecialization<Func<float, float, float, float>> f, float p = 0f, float q = 0f)
    {
        if (count == 0) return;
        (_unaryInPlace ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float, float,
            DelegateSpecialization<Func<float, float, float, float>>>(UnaryInPlaceImpl))(count, data, p, q, f);
    }

    /// <summary>output = f(a, b, p), element by element.</summary>
    internal void Binary(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> output, int count,
        DelegateSpecialization<Func<float, float, float, float>> f, float p = 0f)
    {
        if (count == 0) return;
        (_binaryWithNumber ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float,
            DelegateSpecialization<Func<float, float, float, float>>>(BinaryWithNumberImpl))(count, a, b, output, p, f);
    }

    /// <summary>One thread an output element: the place of the largest value along the axis (sign 1) or of the smallest (sign -1), of equal ones the first or the last.</summary>
    private static void ArgExtremeImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int axisSize, int inner, float sign, int last)
    {
        int row = i / inner, first = row * axisSize * inner + (i - row * inner), at = 0;
        float best = float.NegativeInfinity;
        for (int a = 0; a < axisSize; a++)
        {
            float v = input[first + a * inner] * sign;
            bool better = last != 0 ? v >= best : v > best;
            if (better) { best = v; at = a; }
        }
        output[i] = at;
    }

    /// <summary>The index of the largest value along an axis; of equal ones the first.</summary>
    public void ArgMax(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int outerSize, int axisSize, int innerSize)
        => ArgExtreme(input, output, outerSize, axisSize, innerSize, false, false);

    /// <summary>The index of the largest or smallest value along an axis; of equal ones the first or the last.</summary>
    public void ArgExtreme(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int outerSize, int axisSize, int innerSize, bool smallest, bool selectLast)
    {
        if (outerSize * innerSize == 0) return;
        (_argExtreme ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float, int>(ArgExtremeImpl))
            (outerSize * innerSize, input, output, axisSize, innerSize, smallest ? -1f : 1f, selectLast ? 1 : 0);
    }

    /// <summary>One thread an output element: 1 at the first of the largest values along the axis, else 0.</summary>
    private static void HardmaxAlongImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int axisSize, int inner)
    {
        int slice = i / inner, row = slice / axisSize, first = row * axisSize * inner + (i - slice * inner), at = 0;
        float best = input[first];
        for (int a = 1; a < axisSize; a++)
        {
            float v = input[first + a * inner];
            if (v > best) { best = v; at = a; }
        }
        output[i] = slice - row * axisSize == at ? 1f : 0f;
    }

    /// <summary>1 where the largest value along an axis stands (of equal ones the first), else 0.</summary>
    public void Hardmax(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int outerSize, int axisSize, int innerSize)
    {
        if (outerSize * axisSize * innerSize == 0) return;
        (_hardmaxAlong ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(HardmaxAlongImpl))
            (outerSize * axisSize * innerSize, input, output, axisSize, innerSize);
    }

    private static void OneHotImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> values, ArrayView1D<float, Stride1D.Dense> output, int depth, int inner)
    {
        int slice = i / inner, row = slice / depth;
        int wanted = (int)indices[row * inner + (i - slice * inner)];
        if (wanted < 0) wanted += depth;
        output[i] = values[slice - row * depth == wanted ? 1 : 0];
    }

    /// <summary>[outer, inner] indices to [outer, depth, inner]: values[1] where the index points (counted from the end below zero), values[0] everywhere else.</summary>
    public void OneHot(ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> values, ArrayView1D<float, Stride1D.Dense> output, int outer, int depth, int inner)
    {
        if (outer * depth * inner == 0) return;
        (_oneHot ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(OneHotImpl))
            (outer * depth * inner, indices, values, output, depth, inner);
    }
}
