using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The Conv operator on [N, C, L] against the definition on the host: batches, groups, strides, dilations, kernels longer than the input, and pads that differ
    /// at the two ends (a causal model). Until 2026-12-17 the 1-D kernel computed the first item of a batch only and sized its output from the begin pad alone.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Conv1D_BatchGroupsDilationCausalPads_MatchesHost() => await RunTest(async accelerator =>
    {
        var rnd = new Random(17);
        using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator);
        var cases = new[]
        {
            (1, 3, 20, 4, 5, 1, 1, 1, 2, 2), (2, 4, 17, 6, 3, 1, 2, 2, 4, 0), (3, 2, 9, 2, 4, 2, 1, 1, 0, 3), (1, 6, 31, 6, 7, 3, 3, 6, 9, 5), (2, 5, 4, 3, 7, 1, 1, 1, 6, 6), (1, 1, 1, 1, 1, 1, 1, 1, 0, 0),
        };
        int at = 0;
        try
        {
        foreach (var (n, inC, inL, outC, k, s, d, g, p0, p1) in cases.Concat(cases))   // the second time Wasm takes its convolution with a padded copy (as long rows do)
        {
            Conv2DKernel.WasmConvPacked = at++ < cases.Length ? null : true;
            int outL = (inL + p0 + p1 - d * (k - 1) - 1) / s + 1, icg = inC / g, ocg = outC / g;
            float[] R(int c) => Enumerable.Range(0, c).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
            var x = R(n * inC * inL); var w = R(outC * icg * k); var b = R(outC);
            var want = new double[n * outC * outL];
            for (int i = 0; i < n; i++) for (int oc = 0; oc < outC; oc++) for (int ox = 0; ox < outL; ox++)
            {
                double sum = b[oc];
                for (int c = 0; c < icg; c++) for (int t = 0; t < k; t++)
                {
                    int ix = ox * s - p0 + t * d;
                    if (ix >= 0 && ix < inL) sum += (double)x[(i * inC + oc / ocg * icg + c) * inL + ix] * w[(oc * icg + c) * k + t];
                }
                want[(i * outC + oc) * outL + ox] = sum;
            }
            using var xB = accelerator.Allocate1D(x); using var wB = accelerator.Allocate1D(w); using var bB = accelerator.Allocate1D(b); using var o = accelerator.Allocate1D<float>(want.Length);
            await reg.Resolve("Conv")!.ExecuteAsync(new OnnxOpContext
            {
                Inputs = new[] { new Tensor(xB.View, new[] { n, inC, inL }), new Tensor(wB.View, new[] { outC, icg, k }), new Tensor(bB.View, new[] { outC }) },
                Outputs = new[] { new Tensor(o.View, new[] { n, outC, outL }) },
                Attributes = new Dictionary<string, object> { ["strides"] = new long[] { s }, ["dilations"] = new long[] { d }, ["pads"] = new long[] { p0, p1 }, ["group"] = (long)g, ["kernel_shape"] = new long[] { k } },
                Pool = pool, InputNames = new[] { "x", "w", "b" }, ConstantValues = new Dictionary<string, float[]>(),
            });
            await CheckConv1D(accelerator, o, want, $"Conv1D n{n} c{inC}->{outC} L{inL} k{k} s{s} d{d} g{g} pads {p0}/{p1}" + (at > cases.Length ? " (padded copy)" : ""));
        }
        }
        finally { Conv2DKernel.WasmConvPacked = null; }
    });

    /// <summary>The 1-D transposed convolution against the definition on the host, over strides, dilations, pads and kernels shorter than the stride (some outputs get no tap).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ConvTranspose1D_StridesDilationsPads_MatchesHost() => await RunTest(async accelerator =>
    {
        var rnd = new Random(19);
        using var kernel = new Kernels.ConvTranspose1DKernel(accelerator);
        foreach (var (n, inC, inL, outC, k, s, d, g, p0, p1, op) in new[]
        {
            (1, 3, 13, 2, 20, 10, 1, 1, 5, 5, 0), (2, 4, 7, 4, 5, 3, 2, 2, 1, 4, 1), (1, 2, 9, 3, 2, 5, 1, 1, 0, 0, 2), (1, 2, 6, 2, 4, 4, 2, 1, 3, 0, 0), (3, 1, 5, 1, 3, 1, 3, 1, 2, 2, 0), (1, 2, 8, 2, 6, 4, 6, 2, 7, 1, 3),
        })
        {
            int outL = Kernels.ConvTranspose1DKernel.OutputLength(inL, k, s, p0, p1, d, op), icg = inC / g, ocg = outC / g;
            float[] R(int c) => Enumerable.Range(0, c).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
            var x = R(n * inC * inL); var w = R(inC * ocg * k); var b = R(outC);
            var want = new double[n * outC * outL];
            for (int i = 0; i < n; i++) for (int oc = 0; oc < outC; oc++)
            {
                for (int ox = 0; ox < outL; ox++) want[(i * outC + oc) * outL + ox] = b[oc];
                for (int c = 0; c < icg; c++) for (int ix = 0; ix < inL; ix++) for (int t = 0; t < k; t++)
                {
                    int ox = ix * s + t * d - p0, ic = oc / ocg * icg + c;
                    if (ox >= 0 && ox < outL) want[(i * outC + oc) * outL + ox] += (double)x[(i * inC + ic) * inL + ix] * w[(ic * ocg + oc % ocg) * k + t];
                }
            }
            using var xB = accelerator.Allocate1D(x); using var wB = accelerator.Allocate1D(w); using var bB = accelerator.Allocate1D(b); using var o = accelerator.Allocate1D<float>(want.Length);
            kernel.Forward(xB.View, wB.View, bB.View, o.View, n, inC, inL, outC, k, s, p0, p1, d, g, op);
            await CheckConv1D(accelerator, o, want, $"ConvTranspose1D n{n} c{inC}->{outC} L{inL} k{k} s{s} d{d} g{g} pads {p0}/{p1}+{op}");
        }
    });

    private static async Task CheckConv1D(Accelerator accelerator, MemoryBuffer1D<float, Stride1D.Dense> o, double[] want, string what)
    {
        await accelerator.SynchronizeAsync();
        var got = await o.CopyToHostAsync<float>(0, want.Length);
        int at = Enumerable.Range(0, want.Length).MaxBy(i => float.IsNaN(got[i]) ? double.PositiveInfinity : Math.Abs(got[i] - want[i]));
        if (!(Math.Abs(got[at] - want[at]) <= 5e-6)) throw new Exception($"{what}: value {at} of {want.Length} is {got[at]:G7}, the definition gives {want[at]:G7}");
    }
}
