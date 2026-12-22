using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Every kernel Qwen4 (GGUF arch qwen4exp) added, at the dimensions of Qwen4-35B-A3B (n_embd 2048, 4 hyper-connection
    // streams, low rank 256; conv width 8192), against the same maths in double on the host. The tiny-model tests
    // (Qwen4ExpTests) prove the graph; these prove the index arithmetic at the sizes production runs, one kernel at a time,
    // so a wrong backend translation names its kernel. Formulas: Plans/qwen4exp-arch-spec-2026-12-21.md.
    private const int Q4N = 2048, Q4Hc = 4, Q4Width = Q4N * Q4Hc, Q4Lr = 256, Q4Rows = 64;

    private static double Q4Sigmoid(double x) => 1 / (1 + Math.Exp(-x));
    private static double Q4Silu(double x) => x * Q4Sigmoid(x);

    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_HCExpandAndCombine_MatchHost() => await RunTest(async accelerator =>
    {
        var x = RandomFloats(Q4Rows * Q4N, seed: 501, scale: 3f);
        var blockOut = RandomFloats(Q4Rows * Q4N, seed: 502, scale: 2f);
        var w = RandomFloats(Q4Rows * Q4Hc, seed: 503, scale: 2f);
        var res = RandomFloats(Q4Rows * Q4Width, seed: 504, scale: 3f);
        var wantExpand = new float[Q4Rows * Q4Width]; var wantCombine = new float[Q4Rows * Q4Width];
        for (int r = 0, i = 0; r < Q4Rows; r++)
            for (int s = 0; s < Q4Hc; s++)
                for (int d = 0; d < Q4N; d++, i++)
                {
                    wantExpand[i] = x[r * Q4N + d];
                    wantCombine[i] = (float)(res[i] + (double)blockOut[r * Q4N + d] * w[r * Q4Hc + s]);
                }

        var k = new HyperConnectionKernels(accelerator);
        using var xB = accelerator.Allocate1D(x); using var bB = accelerator.Allocate1D(blockOut); using var wB = accelerator.Allocate1D(w);
        using var rB = accelerator.Allocate1D(res); using var o1 = accelerator.Allocate1D<float>(res.Length); using var o2 = accelerator.Allocate1D<float>(res.Length);
        k.Expand(xB.View, o1.View, Q4Rows, Q4N, Q4Hc);
        k.Combine(rB.View, bB.View, wB.View, o2.View, Q4Rows, Q4N, Q4Hc);
        await accelerator.SynchronizeAsync();
        float e1 = await AssertCloseGpu(accelerator, o1.View, wantExpand, 0f, "HCExpand: ");
        float e2 = await AssertCloseGpu(accelerator, o2.View, wantCombine, 2e-6f, "HCCombine: ");
        Console.WriteLine($"[Qwen4Kernel] HCExpand {e1:E2}, HCCombine {e2:E2}");
    });

    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_HCNorm_MatchesHost() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // one thread writes a whole stream
        const float eps = 1e-6f;
        var x = RandomFloats(Q4Rows * Q4Width, seed: 511, scale: 3f);
        var gamma = RandomFloats(Q4Width, seed: 512, scale: 0.5f);
        for (int i = 0; i < gamma.Length; i++) gamma[i] += 1f;
        // one stream so small that eps decides its norm (mean square ~3e-7), and one all zero
        for (int d = 0; d < Q4N; d++) { x[(1 * Q4Hc + 2) * Q4N + d] *= 3e-4f; x[(2 * Q4Hc + 3) * Q4N + d] = 0f; }
        var want = new float[x.Length];
        for (int rs = 0; rs < Q4Rows * Q4Hc; rs++)
        {
            double s2 = 0;
            for (int d = 0; d < Q4N; d++) { double v = x[rs * Q4N + d]; s2 += v * v; }
            double inv = 1 / Math.Sqrt(s2 / Q4N + eps);
            for (int d = 0; d < Q4N; d++) want[rs * Q4N + d] = (float)(x[rs * Q4N + d] * inv * gamma[(rs % Q4Hc) * Q4N + d]);
        }
        using var xB = accelerator.Allocate1D(x); using var gB = accelerator.Allocate1D(gamma); using var o = accelerator.Allocate1D<float>(x.Length);
        new HyperConnectionKernels(accelerator).NormScale(xB.View, gB.View, o.View, Q4Rows, Q4N, Q4Hc, eps);
        await accelerator.SynchronizeAsync();
        float all = await AssertCloseGpu(accelerator, o.View, want, 1e-5f, "HCNorm: ");
        using var one = accelerator.Allocate1D<float>(Q4Width);   // a decode step: one row
        new HyperConnectionKernels(accelerator).NormScale(xB.View.SubView(Q4Width, Q4Width), gB.View, one.View, 1, Q4N, Q4Hc, eps);
        await accelerator.SynchronizeAsync();
        Console.WriteLine($"[Qwen4Kernel] HCNorm {all:E2}, one row {await AssertCloseGpu(accelerator, one.View, want[Q4Width..(2 * Q4Width)], 1e-5f, "HCNorm, one row: "):E2}");
    });

    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_HCGate_MatchesHost() => await RunTest(async accelerator =>
    {
        const int width = Q4Lr + Q4Hc;
        const float scale = 1f / Q4Hc;
        var head = RandomFloats(Q4Rows * Q4Lr, seed: 522, scale: 32f);
        var wantHead = head.Select(v => (float)Q4Silu((double)v * scale)).ToArray();
        var k = new HyperConnectionKernels(accelerator);
        using var hB = accelerator.Allocate1D(head); using var hO = accelerator.Allocate1D<float>(head.Length);
        k.ScaledSilu(hB.View, hO.View, head.Length, scale);
        await accelerator.SynchronizeAsync();
        float e0 = await AssertCloseGpu(accelerator, hO.View, wantHead, 1e-5f, "HCGate head: ");

        RequireAtomicsAndScatter(accelerator);   // the split routes each thread to one of two outputs
        var li = RandomFloats(Q4Rows * width, seed: 521, scale: 32f);   // +-8 after the scale: both tails of the sigmoid
        var wantLo = new float[Q4Rows * Q4Lr]; var wantW = new float[Q4Rows * Q4Hc];
        for (int r = 0; r < Q4Rows; r++)
        {
            for (int c = 0; c < Q4Lr; c++) wantLo[r * Q4Lr + c] = (float)Q4Silu((double)li[r * width + c] * scale);
            for (int s = 0; s < Q4Hc; s++) wantW[r * Q4Hc + s] = (float)(2 * Q4Sigmoid((double)li[r * width + Q4Lr + s] * scale));
        }
        using var lB = accelerator.Allocate1D(li); using var lo = accelerator.Allocate1D<float>(wantLo.Length); using var w = accelerator.Allocate1D<float>(wantW.Length);
        k.GateSplit(lB.View, lo.View, w.View, Q4Rows, Q4Lr, Q4Hc, scale);
        await accelerator.SynchronizeAsync();
        float e1 = await AssertCloseGpu(accelerator, lo.View, wantLo, 1e-5f, "HCGate lo: ");
        float e2 = await AssertCloseGpu(accelerator, w.View, wantW, 2e-6f, "HCGate inject: ");
        Console.WriteLine($"[Qwen4Kernel] HCGate head {e0:E2}, lo {e1:E2}, inject {e2:E2}");
    });

    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_HCMix_MatchesHost() => await RunTest(async accelerator =>
    {
        var xn = RandomFloats(Q4Rows * Q4Width, seed: 531, scale: 3f);
        var gate = RandomFloats(Q4Rows * Q4Width, seed: 532, scale: 8f);
        var want = new float[Q4Rows * Q4N];
        for (int r = 0; r < Q4Rows; r++)
            for (int d = 0; d < Q4N; d++)
            {
                double acc = 0;
                for (int s = 0; s < Q4Hc; s++) { int j = (r * Q4Hc + s) * Q4N + d; acc += xn[j] * Q4Sigmoid(gate[j]); }
                want[r * Q4N + d] = (float)(acc / Q4Hc);
            }
        using var xB = accelerator.Allocate1D(xn); using var gB = accelerator.Allocate1D(gate); using var o = accelerator.Allocate1D<float>(want.Length);
        new HyperConnectionKernels(accelerator).MixReduce(xB.View, gB.View, o.View, Q4Rows, Q4N, Q4Hc);
        await accelerator.SynchronizeAsync();
        Console.WriteLine($"[Qwen4Kernel] HCMix {await AssertCloseGpu(accelerator, o.View, want, 5e-6f, "HCMix: "):E2}");
    });

    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_PleGate_MatchesHost() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // one thread writes a whole stream
        var key = RandomFloats(Q4Rows * Q4Width, seed: 541, scale: 3f);
        var query = RandomFloats(Q4Rows * Q4Width, seed: 542, scale: 2f);
        var value = RandomFloats(Q4Rows * Q4N, seed: 543, scale: 2f);
        // the signed square root near zero: no overlap at all (gate exactly 1/2), then |s| far below the 1e-6 floor, both signs
        for (int d = 0; d < 3 * Q4N; d++) key[d] = 0f;
        key[Q4N + 5] = 1e-4f; query[Q4N + 5] = 1e-3f;
        key[2 * Q4N + 9] = 1e-4f; query[2 * Q4N + 9] = -1e-3f;
        var want = new float[key.Length];
        int positive = 0, negative = 0;
        for (int rs = 0; rs < Q4Rows * Q4Hc; rs++)
        {
            double s = 0;
            for (int d = 0; d < Q4N; d++) s += (double)key[rs * Q4N + d] * query[rs * Q4N + d];
            s /= Math.Sqrt(Q4N);
            if (s > 0) positive++; else if (s < 0) negative++;
            double g = Q4Sigmoid(Math.Sign(s) * Math.Sqrt(Math.Max(Math.Abs(s), 1e-6)));
            for (int d = 0; d < Q4N; d++) want[rs * Q4N + d] = (float)(value[(rs / Q4Hc) * Q4N + d] * g);
        }
        if (positive < 50 || negative < 50) throw new Exception($"the inputs do not exercise both signs ({positive} positive, {negative} negative)");
        using var kB = accelerator.Allocate1D(key); using var qB = accelerator.Allocate1D(query); using var vB = accelerator.Allocate1D(value);
        using var o = accelerator.Allocate1D<float>(want.Length);
        new PleKernels(accelerator).Gate(kB.View, qB.View, vB.View, o.View, Q4Rows, Q4N, Q4Hc);
        await accelerator.SynchronizeAsync();
        float all = await AssertCloseGpu(accelerator, o.View, want, 1e-5f, "PLEGate: ");
        using var one = accelerator.Allocate1D<float>(Q4Width);   // a decode step: one row
        new PleKernels(accelerator).Gate(kB.View.SubView(0, Q4Width), qB.View.SubView(0, Q4Width), vB.View.SubView(0, Q4N), one.View, 1, Q4N, Q4Hc);
        await accelerator.SynchronizeAsync();
        Console.WriteLine($"[Qwen4Kernel] PLEGate {all:E2}, one row {await AssertCloseGpu(accelerator, one.View, want[..Q4Width], 1e-5f, "PLEGate, one row: "):E2}");
    });

    /// <summary>
    /// The PLE conv (8192 channels, kernel 4, dilation 3: a 9-row history) over 24 tokens, in one call and in the chunks a
    /// decode makes (prefill 5, single tokens, 9 = exactly the history, ...) with the history carried by
    /// RecurrentStateCache. Both must give the host's answer. The chunk at position 6 runs twice around a snapshot, as
    /// WebGPU decode capture does: without the restore its history would already hold its own token.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_PleConv_WholeAndInSteps_MatchHost() => await RunTest(async accelerator =>
    {
        const int C = Q4Width, K = 4, dil = 3, T = 24;
        var x = RandomFloats(T * C, seed: 551); var w = RandomFloats(C * K, seed: 552);
        var res = RandomFloats(T * C, seed: 553); var gated = RandomFloats(T * C, seed: 554);
        var want = new float[T * C];
        for (int t = 0; t < T; t++)
            for (int c = 0; c < C; c++)
            {
                double acc = 0;
                for (int k = 0; k < K; k++) { int tt = t - (K - 1 - k) * dil; if (tt >= 0) acc += (double)w[c * K + k] * x[tt * C + c]; }
                want[t * C + c] = (float)(res[t * C + c] + (double)gated[t * C + c] + Q4Silu(acc));
            }
        const int H = (K - 1) * dil;
        var ple = new PleKernels(accelerator);
        using var xB = accelerator.Allocate1D(x); using var wB = accelerator.Allocate1D(w); using var rB = accelerator.Allocate1D(res);
        using var gB = accelerator.Allocate1D(gated); using var o = accelerator.Allocate1D<float>(want.Length); using var zero = accelerator.Allocate1D<float>(H * C);
        zero.MemSetToZero();
        ple.ConvAdd(xB.View, wB.View, zero.View, rB.View, gB.View, o.View, T, C, K, dil);
        await accelerator.SynchronizeAsync();
        float whole = await AssertCloseGpu(accelerator, o.View, want, 2e-6f, "PLEConv, one call: ");

        o.MemSetToZero();
        using var cache = new RecurrentStateCache(accelerator);
        void Step(int pos, int n)
        {
            ple.ConvAdd(xB.View.SubView(pos * C, n * C), wB.View, cache.History(1, RecurrentStateCache.SlotPleConv, H, C),
                rB.View.SubView(pos * C, n * C), gB.View.SubView(pos * C, n * C), o.View.SubView(pos * C, n * C), n, C, K, dil);
            cache.Push(1, RecurrentStateCache.SlotPleConv, xB.View.SubView(pos * C, n * C), n, pos);
        }
        await Qwen4RunInSteps(accelerator, cache, Step, 5, 1, 1, 9, 1, 7);
        float steps = await AssertCloseGpu(accelerator, o.View, want, 2e-6f, "PLEConv, in steps: ");
        Console.WriteLine($"[Qwen4Kernel] PLEConv one call {whole:E2}, in steps {steps:E2}");
    });

    /// <summary>Runs the chunks in order; the third one twice, around a snapshot of the state.</summary>
    private static async Task Qwen4RunInSteps(Accelerator accelerator, RecurrentStateCache cache, Action<int, int> step, params int[] chunks)
    {
        int pos = 0;
        for (int i = 0; i < chunks.Length; i++)
        {
            if (i == 2)
            {
                using var snap = cache.CreateSnapshot();
                step(pos, chunks[i]);
                cache.RestoreSnapshot(snap);
                await accelerator.SynchronizeAsync();   // the snapshot buffers go: drain first (Wasm)
                if (cache.StatePos != pos) throw new Exception($"StatePos {cache.StatePos} after a restore at {pos}");
            }
            step(pos, chunks[i]);
            pos += chunks[i];
            if (cache.StatePos != pos) throw new Exception($"StatePos {cache.StatePos} after the step that ends at {pos}");
        }
        await accelerator.SynchronizeAsync();
    }

    /// <summary>The Gated DeltaNet conv (kernel 4 over [q 2048 | k 2048 | v 4096]) in one call and in decode-sized steps with
    /// the 3-row history from RecurrentStateCache: all three outputs match the host.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_GdnConv_WholeAndInSteps_MatchHost() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // each thread routes to one of three outputs
        const int qDim = 2048, kDim = 2048, vDim = 4096, C = qDim + kDim + vDim, L = 4, T = 16;
        var x = RandomFloats(T * C, seed: 561, scale: 2f); var w = RandomFloats(C * L, seed: 562);
        var wantQ = new float[T * qDim]; var wantK = new float[T * kDim]; var wantV = new float[T * vDim];
        for (int t = 0; t < T; t++)
            for (int c = 0; c < C; c++)
            {
                double acc = 0;
                for (int j = 0; j < L; j++) { int tt = t - (L - 1) + j; if (tt >= 0) acc += (double)w[c * L + j] * x[tt * C + c]; }
                float y = (float)Q4Silu(acc);
                if (c < qDim) wantQ[t * qDim + c] = y;
                else if (c < qDim + kDim) wantK[t * kDim + c - qDim] = y;
                else wantV[t * vDim + c - qDim - kDim] = y;
            }
        using var ops = new GatedDeltaNetOps(accelerator);
        using var xB = accelerator.Allocate1D(x); using var wB = accelerator.Allocate1D(w); using var zero = accelerator.Allocate1D<float>((L - 1) * C);
        using var q = accelerator.Allocate1D<float>(wantQ.Length); using var k = accelerator.Allocate1D<float>(wantK.Length); using var v = accelerator.Allocate1D<float>(wantV.Length);
        async Task<float> Check(string how)
        {
            float a = await AssertCloseGpu(accelerator, q.View, wantQ, 3e-6f, $"GDN conv q, {how}: ");
            float b = await AssertCloseGpu(accelerator, k.View, wantK, 3e-6f, $"GDN conv k, {how}: ");
            return MathF.Max(MathF.Max(a, b), await AssertCloseGpu(accelerator, v.View, wantV, 3e-6f, $"GDN conv v, {how}: "));
        }
        zero.MemSetToZero();
        ops.CausalConvSiluSplitWithHistory(xB.View, wB.View, zero.View, q.View, k.View, v.View, T, qDim, kDim, vDim, L);
        await accelerator.SynchronizeAsync();
        float whole = await Check("one call");

        q.MemSetToZero(); k.MemSetToZero(); v.MemSetToZero();
        using var cache = new RecurrentStateCache(accelerator);
        void Step(int pos, int n)
        {
            ops.CausalConvSiluSplitWithHistory(xB.View.SubView(pos * C, n * C), wB.View, cache.History(0, RecurrentStateCache.SlotGdnConv, L - 1, C),
                q.View.SubView(pos * qDim, n * qDim), k.View.SubView(pos * kDim, n * kDim), v.View.SubView(pos * vDim, n * vDim), n, qDim, kDim, vDim, L);
            cache.Push(0, RecurrentStateCache.SlotGdnConv, xB.View.SubView(pos * C, n * C), n, pos);
        }
        await Qwen4RunInSteps(accelerator, cache, Step, 2, 1, 1, 3, 1, 8);
        Console.WriteLine($"[Qwen4Kernel] GDN conv one call {whole:E2}, in steps {await Check("in steps"):E2}");
    });

    /// <summary>The gated RMSNorm with both output gates (silu: Qwen3-Next; sigmoid: Qwen4), 32 heads of 128.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Qwen4Kernel_GdnGatedNorm_BothGates_MatchHost() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // one thread writes a whole head
        const int heads = 32, D = 128, rows = Q4Rows * heads;
        var scan = RandomFloats(rows * D, seed: 571, scale: 2f); var norm = RandomFloats(D, seed: 572, scale: 1.5f); var z = RandomFloats(rows * D, seed: 573, scale: 8f);
        using var ops = new GatedDeltaNetOps(accelerator);
        using var sB = accelerator.Allocate1D(scan); using var nB = accelerator.Allocate1D(norm); using var zB = accelerator.Allocate1D(z); using var o = accelerator.Allocate1D<float>(scan.Length);
        foreach (bool sigmoid in new[] { false, true })
        {
            var want = new float[scan.Length];
            for (int r = 0; r < rows; r++)
            {
                double s2 = 0;
                for (int d = 0; d < D; d++) s2 += (double)scan[r * D + d] * scan[r * D + d];
                double inv = 1 / Math.Sqrt(s2 / D + 1e-6);
                for (int d = 0; d < D; d++)
                    want[r * D + d] = (float)(scan[r * D + d] * inv * norm[d] * (sigmoid ? Q4Sigmoid(z[r * D + d]) : Q4Silu(z[r * D + d])));
            }
            ops.GatedRmsNorm(sB.View, nB.View, zB.View, o.View, rows, D, sigmoidGate: sigmoid);
            await accelerator.SynchronizeAsync();
            string gate = sigmoid ? "sigmoid" : "silu";
            Console.WriteLine($"[Qwen4Kernel] GDN gated norm, {gate}: {await AssertCloseGpu(accelerator, o.View, want, sigmoid ? 3e-6f : 2e-5f, $"GDN gated norm ({gate}): "):E2}");
        }
    });
}
