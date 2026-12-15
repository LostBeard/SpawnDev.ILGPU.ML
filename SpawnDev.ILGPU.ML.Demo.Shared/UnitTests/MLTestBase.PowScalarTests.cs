using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="ElementWiseKernels.PowScalar"/>'s special forms (12-14, ahead of ILGPU 5.4.75 making MathF.Pow accurate and ~300x slower on WebGPU):
    /// exponent 2 = x * x, 0.5 = sqrt with pow's edges (pow(-0, 0.5) = +0, pow(-inf, 0.5) = +inf), -1 = 1 / x, 1 = a copy. Each must equal the correctly
    /// rounded pow (float64 Math.Pow rounded to float: exact for these four) bit for bit on every backend, over normal, subnormal, signed-zero, infinite and
    /// NaN inputs (desktop; the browser backends: x^0.5 and x^-1 within 4 ulp, subnormals may flush); x^3 = x * x * x within 2 ulp; exponent 2.5 (the
    /// general path) within the backend's pow bound (16 ulp; WebGL's exp2(y log2 x) ~|y log2 x| ulp).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> PowScalar_SpecialExponents_MatchCorrectlyRoundedPow() => await RunTest(async accelerator =>
    {
        var ew = new ElementWiseKernels(accelerator);
        var xs = new List<float> { 0f, -0f, 1f, -1f, 2f, -2f, 0.5f, 3.75f, -7.25f, 1e-30f, -1e-30f, 1e30f, -1e30f, 1e-40f, -1e-40f, 1.17549435e-38f,
            float.MaxValue, float.MinValue, float.Epsilon, -float.Epsilon, float.PositiveInfinity, float.NegativeInfinity, float.NaN, 18446.7f, 1.0000001f };
        var rng = new Random(1214);
        while (xs.Count < 4096) xs.Add(BitConverter.Int32BitsToSingle(rng.Next()) * (rng.Next(2) == 0 ? 1f : -1f));
        var xa = xs.ToArray();
        using var xb = accelerator.Allocate1D(xa);
        using var ob = accelerator.Allocate1D<float>(xa.Length);
        var notes = new List<string>();
        // WGSL / GLSL do not promise a correctly rounded sqrt or division (D3D: a few ulp) and may flush subnormals: on the browser backends x^0.5
        // and x^-1 get 4 ulp and a flushed subnormal input / output counts as right; x * x and the copy are exact everywhere (a WGSL product is
        // correctly rounded). The desktop backends must be bit-exact on all four.
        bool browser = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm;
        static long Ulps(float a, float b)
        {
            int ia = BitConverter.SingleToInt32Bits(a), ib = BitConverter.SingleToInt32Bits(b);
            if (ia < 0) ia = int.MinValue - ia; if (ib < 0) ib = int.MinValue - ib;
            return Math.Abs((long)ia - ib);
        }
        static bool Sub(float v) => v != 0f && Math.Abs(v) < 1.17549435e-38f;
        foreach (float e in new[] { 2f, 0.5f, -1f, 1f, 3f, 2.5f })
        {
            ew.PowScalar(xb.View, e, ob.View, xa.Length);
            var got = await ob.View.CopyToHostAsync();
            int bad = 0, flushed = 0; long maxUlp = 0; string first = "";
            long allow = e == 2.5f ? -1 : e == 3f ? 2 : (browser && (e == 0.5f || e == -1f) ? 4 : 0);   // x^3 = x * x * x: two roundings
            for (int i = 0; i < xa.Length; i++)
            {
                float want = (float)Math.Pow(xa[i], e), g = got[i];
                if (BitConverter.SingleToInt32Bits(g) == BitConverter.SingleToInt32Bits(want) || (float.IsNaN(want) && float.IsNaN(g))) continue;
                if (browser && (Sub(xa[i]) || Sub(want)))
                {
                    // flushing: the input read as a signed 0 (so pow of that 0: pow(-1e-40, 0.5) is NaN, but the flushed -0 gives +0), or a subnormal
                    // result written as 0
                    float asZero = (float)Math.Pow(xa[i] < 0f ? -0.0 : 0.0, e);
                    if (g == 0f || BitConverter.SingleToInt32Bits(g) == BitConverter.SingleToInt32Bits(asZero) || (float.IsInfinity(g) && float.IsInfinity(asZero))) { flushed++; continue; }
                }
                if (float.IsNaN(want)) { if (bad++ == 0) first = $"x={xa[i]:R}: got {g:R}, want NaN"; continue; }
                bool ok;
                if (e == 2.5f)
                {
                    // the general path: the backend's pow. WebGL's is exp2(y log2 x) (SpawnDev.ILGPU 5.4.75's ANGLE workaround: within ~|y log2 x| ulp);
                    // elsewhere within 16 ulp
                    long uw = accelerator.AcceleratorType == AcceleratorType.WebGL ? 4 + (long)Math.Ceiling(Math.Abs(e * Math.Log2(Math.Abs((double)xa[i])))) : 16;
                    ok = float.IsInfinity(want) || Math.Abs(want) < 1e-37f || Ulps(g, want) <= uw;
                }
                else { long u = Ulps(g, want); maxUlp = Math.Max(maxUlp, u); ok = u <= allow && !float.IsNaN(g); }
                if (!ok && bad++ == 0) first = $"x={xa[i]:R} ({BitConverter.SingleToInt32Bits(xa[i]):X8}): got {g:R}, want {want:R}";
            }
            if (bad > 0) throw new Exception($"PowScalar exponent {e}: {bad} of {xa.Length} outside the bound ({(e == 2.5f ? "the backend pow bound" : allow + " ulp")}); first {first} on {accelerator.AcceleratorType}");
            notes.Add(e == 2.5f ? $"x^2.5 (general pow) within its bound" : $"x^{e} max {maxUlp} ulp{(flushed > 0 ? $", {flushed} subnormal flushed" : "")}");
        }
        return $"PowScalar {xa.Length} inputs on {accelerator.AcceleratorType}: " + string.Join(", ", notes);
    });
}
