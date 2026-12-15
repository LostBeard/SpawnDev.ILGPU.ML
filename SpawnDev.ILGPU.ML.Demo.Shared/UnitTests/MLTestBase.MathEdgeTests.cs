using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private static void MathEdgeImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> o, int n)
    {
        float v = x[i];
        o[i] = MathF.Exp(v); o[n + i] = MathF.Log(v); o[2 * n + i] = MathF.Tanh(v); o[3 * n + i] = MathF.Exp(v - 3f) / (1f + MathF.Exp(v - 3f));
    }

    /// <summary>
    /// exp / log / tanh on the special and extreme inputs softmax, cross-entropy and masking produce (-inf, -1e30, -200, -104, -88, -0, +0, 88, 89, +inf, NaN,
    /// 1e-40): each must equal .NET's MathF (NaN for NaN, the same infinities and zeros, finite values within 4 ulp, WebGL's native exp within 3 + 2|x|; a flushed
    /// subnormal counts as 0). 12-14:
    /// ML's full gate on SpawnDev.ILGPU 5.4.75-local.2 (accurate default math) gave NaN losses in the WebGL training tests while the logits matched.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task<string> MathEdge_ExpLogTanh_SpecialValues_MatchDotNet() => await RunTest(async accelerator =>
    {
        float[] xs = { float.NegativeInfinity, -1e30f, -200f, -104f, -88f, -20f, -1f, -0f, 0f, 1e-40f, 0.5f, 1f, 20f, 88f, 89f, float.PositiveInfinity, float.NaN };
        int n = xs.Length;
        using var xb = accelerator.Allocate1D(xs); using var ob = accelerator.Allocate1D<float>(4 * n);
        var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(MathEdgeImpl);
        k(n, xb.View, ob.View, n);
        var got = await ob.View.CopyToHostAsync();
        string[] fn = { "exp", "log", "tanh", "sigmoid(x-3)" };
        var bad = new List<string>();
        for (int f = 0; f < 4; f++)
            for (int i = 0; i < n; i++)
            {
                float v = xs[i];
                float want = f switch { 0 => MathF.Exp(v), 1 => MathF.Log(v), 2 => MathF.Tanh(v), _ => MathF.Exp(v - 3f) / (1f + MathF.Exp(v - 3f)) };
                float g = got[f * n + i];
                // finite values: 4 ulp, except WebGL's exp-based results: GLSL's own exp (SpawnDev.ILGPU 5.4.75 keeps it on WebGL: an NVIDIA D3D11 driver
                // miscompiles the accurate one next to a log) is only promised within 3 + 2|x| ulp (measured: exp(88) ~31 ulp, sigmoid(-23) ~22)
                long ulpBound = accelerator.AcceleratorType == AcceleratorType.WebGL && (f == 0 || f == 3) ? 4 + (long)Math.Ceiling(2 * Math.Abs(f == 3 ? v - 3f : v)) : 4;
                bool ok = float.IsNaN(want) ? float.IsNaN(g) : float.IsInfinity(want) ? g == want : want == 0f || Math.Abs(want) < 1.2e-38f ? Math.Abs(g) < 1.2e-38f
                    : (!float.IsNaN(g) && Math.Abs((long)BitConverter.SingleToInt32Bits(g) - BitConverter.SingleToInt32Bits(want)) <= ulpBound);
                if (v == 1e-40f && f == 1 && (float.IsNegativeInfinity(g) || Math.Abs(g - want) < 1e-3)) ok = true;   // log of a flushed subnormal: -inf allowed
                if (!ok) bad.Add($"{fn[f]}({v:R}) = {g:R}, want {want:R}");
            }
        if (bad.Count > 0) throw new Exception($"{bad.Count} special values wrong on {accelerator.AcceleratorType}: {string.Join("; ", bad)}");
        return $"exp/log/tanh/sigmoid special values match .NET on {accelerator.AcceleratorType}";
    });
}
