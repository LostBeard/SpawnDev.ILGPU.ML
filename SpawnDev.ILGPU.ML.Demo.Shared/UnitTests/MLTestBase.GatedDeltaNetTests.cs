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
    public async Task GatedDeltaNet_Scan_MatchesHost() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // each thread writes its column of the state
        const int T = 6, KH = 2, KD = 5, VH = 4, VD = 3;
        var rnd = new Random(11);
        float[] R(int n, double s, double at = 0) => Enumerable.Range(0, n).Select(_ => (float)(at + (rnd.NextDouble() * 2 - 1) * s)).ToArray();
        var q = R(T * KH * KD, 0.5); var k = R(T * KH * KD, 0.5); var v = R(T * VH * VD, 1); var a = R(T * VH, 1); var b = R(T * VH, 1);
        var ssmA = R(VH, 0.2, -0.5); var ssmDt = R(VH, 0.3);   // ssm_a is stored as -exp(A_log): negative
        var s0 = R(VH * VD * KD, 0.3);                         // a carried-over state, not zero

        var state = s0.Select(f => (double)f).ToArray(); var expected = new double[T * VH * VD];
        for (int t = 0; t < T; t++)
            for (int hv = 0; hv < VH; hv++)
            {
                int kh = hv % KH;
                double decay = Math.Exp(ssmA[hv] * Math.Log(1 + Math.Exp((double)a[t * VH + hv] + ssmDt[hv]))), beta = 1 / (1 + Math.Exp(-(double)b[t * VH + hv]));
                for (int d = 0; d < VD; d++)
                {
                    int s = (hv * VD + d) * KD, qk = (t * KH + kh) * KD, at = (t * VH + hv) * VD + d;
                    double kv = 0, o = 0;
                    for (int j = 0; j < KD; j++) { state[s + j] *= decay; kv += state[s + j] * k[qk + j]; }
                    double delta = (v[at] - kv) * beta;
                    for (int j = 0; j < KD; j++) { state[s + j] += k[qk + j] * delta; o += state[s + j] * q[qk + j] / Math.Sqrt(KD); }
                    expected[at] = o;
                }
            }

        using var qB = accelerator.Allocate1D(q); using var kB = accelerator.Allocate1D(k); using var vB = accelerator.Allocate1D(v);
        using var aB = accelerator.Allocate1D(a); using var bB = accelerator.Allocate1D(b); using var sA = accelerator.Allocate1D(ssmA); using var sDt = accelerator.Allocate1D(ssmDt);
        using var st = accelerator.Allocate1D(s0); using var o1 = accelerator.Allocate1D<float>(T * VH * VD);
        using var scan = new GatedDeltaNetKernel(accelerator);
        scan.Forward(qB.View, kB.View, vB.View, aB.View, bB.View, sA.View, sDt.View, o1.View, st.View, T, KH, KD, VH, VD);
        await accelerator.SynchronizeAsync();
        foreach (var (name, got, want) in new[] { ("output", await o1.CopyToHostAsync<float>(0, expected.Length), expected), ("state", await st.CopyToHostAsync<float>(0, state.Length), state) })
        {
            int i = Enumerable.Range(0, want.Length).MaxBy(n => Math.Abs(got[n] - want[n]));
            if (!(Math.Abs(got[i] - want[i]) <= 1e-5)) throw new Exception($"GatedDeltaNet {name}[{i}] is {got[i]:G7}, the host gives {want[i]:G7}");
        }
    });
}
