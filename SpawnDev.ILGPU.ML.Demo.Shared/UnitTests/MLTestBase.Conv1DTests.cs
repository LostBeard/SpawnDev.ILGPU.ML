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

    /// <summary>
    /// 1-D convolutions with enough channels run on Conv2DKernel's tiled products (2026-12-24; the direct kernel ran past Windows' 2 s on a slow chip in Kokoro's vocoder): against the
    /// definition on the host, with strides, dilations, batches and uneven pads, and against the direct kernel at a vocoder's size, where the grid of tiles is large.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Conv1D_Tiled_MatchesHostAndDirect() => await RunTest(async accelerator =>
    {
        var rnd = new Random(23);
        using var kernel = new Kernels.Conv1DKernel(accelerator);
        float[] R(int c) => Enumerable.Range(0, c).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        bool gpu = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL, saved = Kernels.Conv1DKernel.UseTiles;
        try
        {
            foreach (var (n, inC, inL, outC, k, s, d, p0, p1) in new[]
            {
                (1, 16, 200, 32, 7, 1, 3, 9, 9), (2, 20, 130, 37, 3, 2, 3, 6, 0), (1, 24, 90, 20, 4, 3, 2, 0, 5), (3, 8, 70, 66, 5, 1, 1, 4, 0), (1, 64, 65, 4, 1, 1, 1, 0, 0), (1, 12, 9, 6, 11, 1, 5, 25, 25),
            })
            {
                int outL = (inL + p0 + p1 - d * (k - 1) - 1) / s + 1;
                if (gpu && !Kernels.Conv1DKernel.TilesTake(accelerator, inC, outC, k, s, p0, d)) throw new Exception($"c{inC}->{outC} k{k} does not take the tiled products: this case tests nothing");
                var x = R(n * inC * inL); var w = R(outC * inC * k); var b = R(outC);
                var want = new double[n * outC * outL];
                for (int i = 0; i < n; i++) for (int oc = 0; oc < outC; oc++) for (int ox = 0; ox < outL; ox++)
                {
                    double sum = b[oc];
                    for (int c = 0; c < inC; c++) for (int t = 0; t < k; t++)
                    {
                        int ix = ox * s - p0 + t * d;
                        if (ix >= 0 && ix < inL) sum += (double)x[(i * inC + c) * inL + ix] * w[(oc * inC + c) * k + t];
                    }
                    want[(i * outC + oc) * outL + ox] = sum;
                }
                using var xB = accelerator.Allocate1D(x); using var wB = accelerator.Allocate1D(w); using var bB = accelerator.Allocate1D(b); using var o = accelerator.Allocate1D<float>(want.Length);
                foreach (bool tiles in new[] { true, false })
                {
                    Kernels.Conv1DKernel.UseTiles = tiles;
                    int before = kernel.ByConv2D;
                    o.MemSetToZero(); kernel.Forward(xB.View, wB.View, bB.View, o.View, inC, inL, outC, k, s, p0, d, 1, n, outL);
                    bool should = tiles && Kernels.Conv1DKernel.TilesTake(accelerator, inC, outC, k, s, p0, d), took = kernel.ByConv2D > before;
                    if (should != took && accelerator.AcceleratorType != AcceleratorType.Wasm) throw new Exception($"c{inC}->{outC} k{k}, {(tiles ? "tiles" : "direct")}: the tiled products {(took ? "ran" : "did not run")}");      // Wasm always takes Conv2DKernel
                    await CheckConv1D(accelerator, o, want, $"Conv1D n{n} c{inC}->{outC} L{inL} k{k} s{s} d{d} pads {p0}/{p1}, {(tiles ? "tiles" : "direct")}", 2e-5);
                }
            }
            if (!gpu) return;
            {
                const int c = 128, L = 20011, k = 11, d = 5, pad = 25;
                using var x = accelerator.Allocate1D(R(c * L)); using var w = accelerator.Allocate1D(R(c * c * k)); using var b = accelerator.Allocate1D(R(c));
                using var direct = accelerator.Allocate1D<float>(c * L); using var tiled = accelerator.Allocate1D<float>(c * L);
                Kernels.Conv1DKernel.UseTiles = false; kernel.Forward(x.View, w.View, b.View, direct.View, c, L, c, k, 1, pad, d);
                Kernels.Conv1DKernel.UseTiles = true; kernel.Forward(x.View, w.View, b.View, tiled.View, c, L, c, k, 1, pad, d);
                await accelerator.SynchronizeAsync();
                var want = (await direct.CopyToHostAsync<float>(0, c * L)).Select(v => (double)v).ToArray();
                if (want.Max(Math.Abs) < 10) throw new Exception("the direct kernel gave next to nothing: nothing to compare with");
                await CheckConv1D(accelerator, tiled, want, $"Conv1D c{c}->{c} L{L} k{k} d{d}, tiles against the direct kernel", 2e-4);
            }
        }
        finally { Kernels.Conv1DKernel.UseTiles = saved; }
    });

    /// <summary>
    /// The direct 1-D kernel against the tiled products (<see cref="Kernels.Conv1DKernel.UseTiles"/>), from a voice activity model's few channels over Whisper's front end to Kokoro's vocoder.
    /// A measurement: it says from which size on the tiles are worth it.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "Benchmark")]
    public async Task<string> Conv1D_DirectVsTiled_Crossover() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the GPU backends the tiled products run on");
        using var kernel = new Kernels.Conv1DKernel(accelerator);
        var rnd = new Random(29); bool saved = Kernels.Conv1DKernel.UseTiles; var lines = new List<string>(); const int reps = 9;
        float[] R(int c, float scale) => Enumerable.Range(0, c).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * scale).ToArray();
        try
        {
            foreach (var (inC, outC, L, k, s, d) in new[]
            {
                (8, 4, 16, 3, 1, 1), (16, 16, 64, 3, 1, 1), (64, 64, 7, 3, 1, 1), (128, 128, 32, 3, 1, 1), (80, 384, 3000, 3, 1, 1), (384, 384, 3000, 3, 2, 1), (512, 512, 200, 5, 1, 1), (512, 512, 600, 1, 1, 1),
                (256, 256, 2000, 7, 1, 3), (128, 128, 7801, 3, 1, 1), (128, 128, 7801, 11, 1, 5), (128, 128, 40000, 11, 1, 5),
            })
            {
                int pad = d * (k - 1) / 2, outL = (L + 2 * pad - d * (k - 1) - 1) / s + 1;
                using var x = accelerator.Allocate1D(R(inC * L, 1)); using var w = accelerator.Allocate1D(R(outC * inC * k, 0.05f)); using var b = accelerator.Allocate1D(R(outC, 0.1f)); using var o = accelerator.Allocate1D<float>(outC * outL);
                async Task<double> Time(bool tiles)
                {
                    Kernels.Conv1DKernel.UseTiles = tiles; var t = new List<double>();
                    for (int i = -1; i < reps; i++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew(); kernel.Forward(x.View, w.View, b.View, o.View, inC, L, outC, k, s, pad, d); await accelerator.SynchronizeAsync();
                        if (i >= 0) t.Add(sw.Elapsed.TotalMilliseconds);
                    }
                    t.Sort(); return t[reps / 2];
                }
                double d1 = await Time(false), t1 = await Time(true), d2 = await Time(false), t2 = await Time(true);      // interleaved, so that a drift of the clock favours neither
                lines.Add($"{inC}->{outC} L{L} k{k} s{s} d{d}: direct {Math.Min(d1, d2):F2} ms, tiles {Math.Min(t1, t2):F2} ms ({Math.Min(d1, d2) / Math.Min(t1, t2):F2}x)");
            }
        }
        finally { Kernels.Conv1DKernel.UseTiles = saved; }
        var report = $"{accelerator.AcceleratorType} median of {reps}: " + string.Join("; ", lines);
        Console.WriteLine("[Conv1DPath] " + report);
        return report;
    });

    private static async Task CheckConv1D(Accelerator accelerator, MemoryBuffer1D<float, Stride1D.Dense> o, double[] want, string what, double tolerance = 5e-6)
    {
        await accelerator.SynchronizeAsync();
        var got = await o.CopyToHostAsync<float>(0, want.Length);
        int at = Enumerable.Range(0, want.Length).MaxBy(i => float.IsNaN(got[i]) ? double.PositiveInfinity : Math.Abs(got[i] - want[i]));
        if (!(Math.Abs(got[at] - want[at]) <= tolerance)) throw new Exception($"{what}: value {at} of {want.Length} is {got[at]:G7}, the definition gives {want[at]:G7}");
    }
}
