using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Qwen 3.5's gated delta-rule scan against the same recurrence in double on the host: outputs and the state it leaves behind, with fewer key heads than value
    /// heads (they tile). It had no test; its parameters became scalars on 2026-12-16 (as a view they made 11 storage bindings on WebGPU, an Apple GPU binds 10).
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task GatedDeltaNet_Scan_MatchesHost() => await GdnScanMatchesHost(T: 6, KH: 2, KD: 5, VH: 4, VD: 3, tolerance: 1e-5);

    /// <summary>The scan at the size of Qwen3-Next / Qwen4 (32 heads of 128 x 128, 16 key heads), for a decode step and for a prompt.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GatedDeltaNet_Scan_RealDims_MatchesHost()
    {
        await GdnScanMatchesHost(T: 1, KH: 16, KD: 128, VH: 32, VD: 128, tolerance: 1e-5);
        await GdnScanMatchesHost(T: 9, KH: 16, KD: 128, VH: 32, VD: 128, tolerance: 1e-5);
        await GdnScanMatchesHost(T: 3, KH: 16, KD: 128, VH: 32, VD: 128, tolerance: 1e-5, sideBySide: 2);      // Qwen3-Next
    }

    /// <summary>The scan of Kimi Linear and Ling 3, in which each channel of a key fades at its own pace: by a softplus (forget 1) and by a sigmoid with a floor (below 0), at their size and with fewer channels than a group has threads.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GatedDeltaNet_Scan_EachChannelFadesAlone_MatchesHost()
    {
        foreach (float forget in new[] { 1f, -5f, -0.5f })
        {
            await GdnScanMatchesHost(T: 6, KH: 3, KD: 5, VH: 3, VD: 7, tolerance: 1e-5, forget: forget);
            await GdnScanMatchesHost(T: 4, KH: 16, KD: 128, VH: 16, VD: 128, tolerance: 1e-5, forget: forget);
        }
    }

    private async Task GdnScanMatchesHost(int T, int KH, int KD, int VH, int VD, double tolerance, int sideBySide = 1, float forget = 0f) => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // each thread writes its column of the state
        var rnd = new Random(11);
        float[] R(int n, double s, double at = 0) => Enumerable.Range(0, n).Select(_ => (float)(at + (rnd.NextDouble() * 2 - 1) * s)).ToArray();
        var q = R(T * KH * KD, 0.5); var k = R(T * KH * KD, 0.5); var v = R(T * VH * VD, 1); int paces = forget == 0f ? 1 : KD; var a = R(T * VH * paces, forget == 0f ? 1 : 3); var b = R(T * VH, 1);
        foreach (var x in new[] { q, k })   // the operator hands them over L2-normalised per head; without that the recurrence diverges
            for (int h = 0; h < T * KH; h++)
            {
                double norm = 0; for (int j = 0; j < KD; j++) norm += (double)x[h * KD + j] * x[h * KD + j];
                for (int j = 0; j < KD; j++) x[h * KD + j] = (float)(x[h * KD + j] / Math.Sqrt(norm));
            }
        var ssmA = forget < 0f ? R(VH, 0.6, 1.2) : R(VH, 0.2, -0.5); var ssmDt = R(VH * paces, 0.3);   // ssm_a is stored as -exp(A_log): negative; with a floor as exp(A_log)
        var s0 = R(VH * VD * KD, 0.3);                         // a carried-over state, not zero

        var state = s0.Select(f => (double)f).ToArray(); var expected = new double[T * VH * VD];
        for (int t = 0; t < T; t++)
            for (int hv = 0; hv < VH; hv++)
            {
                int kh = hv / sideBySide % KH;
                double Decay(int channel)
                {
                    int own = paces == 1 ? 0 : channel; double x = (double)a[(t * VH + hv) * paces + own] + ssmDt[hv * paces + own];
                    return Math.Exp(forget < 0f ? forget / (1 + Math.Exp(-ssmA[hv] * x)) : ssmA[hv] * Math.Log(1 + Math.Exp(x)));
                }
                double beta = 1 / (1 + Math.Exp(-(double)b[t * VH + hv]));
                for (int d = 0; d < VD; d++)
                {
                    int s = (hv * VD + d) * KD, qk = (t * KH + kh) * KD, at = (t * VH + hv) * VD + d;
                    double kv = 0, o = 0;
                    for (int j = 0; j < KD; j++) { state[s + j] *= Decay(j); kv += state[s + j] * k[qk + j]; }
                    double delta = (v[at] - kv) * beta;
                    for (int j = 0; j < KD; j++) { state[s + j] += k[qk + j] * delta; o += state[s + j] * q[qk + j] / Math.Sqrt(KD); }
                    expected[at] = o;
                }
            }

        // a token's q, k and v side by side
        var qkv = Enumerable.Range(0, T).SelectMany(t => q.Skip(t * KH * KD).Take(KH * KD).Concat(k.Skip(t * KH * KD).Take(KH * KD)).Concat(v.Skip(t * VH * VD).Take(VH * VD))).ToArray(); using var qkvB = accelerator.Allocate1D(qkv);
        using var aB = accelerator.Allocate1D(a); using var bB = accelerator.Allocate1D(b); using var sA = accelerator.Allocate1D(ssmA); using var sDt = accelerator.Allocate1D(ssmDt);
        using var st = accelerator.Allocate1D(s0); using var o1 = accelerator.Allocate1D<float>(T * VH * VD);
        using var scan = new GatedDeltaNetKernel(accelerator);
        scan.Forward(qkvB.View, aB.View, bB.View, sA.View, sDt.View, o1.View, st.View, T, KH, KD, VH, VD, sideBySide, forget);
        await accelerator.SynchronizeAsync();
        foreach (var (name, got, want) in new[] { ("output", await o1.CopyToHostAsync<float>(0, expected.Length), expected), ("state", await st.CopyToHostAsync<float>(0, state.Length), state) })
        {
            int i = Enumerable.Range(0, want.Length).MaxBy(n => Math.Abs(got[n] - want[n]));
            if (!(Math.Abs(got[i] - want[i]) <= tolerance)) throw new Exception($"GatedDeltaNet {T} x {VH} x {VD} x {KD}, forget {forget}: {name}[{i}] is {got[i]:G7}, the host gives {want[i]:G7}");
        }
    });
}
