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
    public async Task GatedDeltaNet_Scan_MatchesHost()
    {
        await GdnScanMatchesHost(T: 6, KH: 2, KD: 5, VH: 4, VD: 3, tolerance: 1e-5);
        await GdnScanMatchesHost(T: 6, KH: 2, KD: 12, VH: 4, VD: 11, tolerance: 1e-5);      // the processor's kernel takes keys in twos and values in eights: here the last eight are three
    }

    /// <summary>The scan at the size of Qwen3-Next / Qwen4 (32 heads of 128 x 128, 16 key heads), for a decode step and for a prompt.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GatedDeltaNet_Scan_RealDims_MatchesHost()
    {
        await GdnScanMatchesHost(T: 1, KH: 16, KD: 128, VH: 32, VD: 128, tolerance: 1e-5);
        await GdnScanMatchesHost(T: 9, KH: 16, KD: 128, VH: 32, VD: 128, tolerance: 1e-5);
        await GdnScanMatchesHost(T: 3, KH: 16, KD: 128, VH: 32, VD: 128, tolerance: 1e-5, sideBySide: 2);      // Qwen3-Next
    }

    /// <summary>
    /// A prompt, which goes through the recurrence in blocks of 32 tokens: whole blocks, a last one with fewer, at Qwen4's size and at a smaller one, value heads side by side, and Dory 2.0's three steps a token, whose blocks end in the middle of a token.
    /// The state it leaves is what the next call goes on from, so it is compared as well.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GatedDeltaNet_Blocks_MatchHost()
    {
        await GdnScanMatchesHost(T: 24, KH: 2, KD: 8, VH: 4, VD: 16, tolerance: 1e-5, blocks: true);
        await GdnScanMatchesHost(T: 64, KH: 2, KD: 12, VH: 4, VD: 8, tolerance: 1e-5, blocks: true);
        await GdnScanMatchesHost(T: 40, KH: 2, KD: 20, VH: 4, VD: 8, tolerance: 1e-5, blocks: true);      // the products take 16 channels at a time: 4 are left
        await GdnScanMatchesHost(T: 40, KH: 2, KD: 96, VH: 4, VD: 16, tolerance: 1e-5, blocks: true);     // more than 16 threads learn, but not all 32
        await GdnScanMatchesHost(T: 101, KH: 2, KD: 64, VH: 4, VD: 24, tolerance: 1e-5, sideBySide: 2, blocks: true);
        await GdnScanMatchesHost(T: 35, KH: 16, KD: 128, VH: 32, VD: 128, tolerance: 1e-5, blocks: true);
        await GdnScanMatchesHost(T: 23, KH: 2, KD: 64, VH: 6, VD: 32, tolerance: 1e-5, sideBySide: 3, steps: 3, blocks: true);
    }

    /// <summary>What a prompt's 1,024 tokens cost in the scan token by token and in blocks, at Qwen4's size and at Dory 2.0's.</summary>
    [TestMethod(Timeout = 120000, Category = "Benchmark")]
    public async Task Benchmark_GatedDeltaNet_Blocks() => await RunTest(async accelerator =>
    {
        if (!HyperConnectionKernels.UseGroups(accelerator)) throw new UnsupportedTestException("the blocks need groups");
        bool saved = GatedDeltaNetKernel.Blocks; var rng = new Random(3);
        try
        {
            foreach (var (T, KH, KD, VH, VD, side, steps) in new[] { (1024, 16, 128, 16, 128, 1, 1), (256, 16, 128, 16, 128, 1, 1), (64, 16, 128, 16, 128, 1, 1), (1024, 16, 128, 32, 128, 1, 1), (256, 16, 128, 32, 128, 1, 1), (64, 16, 128, 32, 128, 1, 1), (32, 16, 128, 32, 128, 1, 1), (24, 16, 128, 32, 128, 1, 1), (1024, 8, 64, 96, 32, 12, 3), (256, 8, 64, 96, 32, 12, 3), (64, 8, 64, 96, 32, 12, 3), (16, 8, 64, 96, 32, 12, 3) })
            {
                int width = (1 + steps) * KH * KD + steps * VH * VD; float scale = 1f / MathF.Sqrt(KD);
                using var x = accelerator.Allocate1D(Enumerable.Range(0, T * width).Select(_ => (rng.NextSingle() * 2 - 1) * scale).ToArray()); using var a = accelerator.Allocate1D(new float[T * VH]); using var b = accelerator.Allocate1D(new float[T * steps * VH]);
                using var sa = accelerator.Allocate1D(Enumerable.Repeat(-0.5f, VH).ToArray()); using var dt = accelerator.Allocate1D(new float[VH]); using var o = accelerator.Allocate1D<float>((long)T * VH * VD); using var state = accelerator.Allocate1D(new float[VH * VD * KD]);
                using var scan = new GatedDeltaNetKernel(accelerator); var ms = new[] { new List<double>(), new List<double>() }; const int times = 10;
                for (int r = 0; r < 8; r++)
                    for (int way = 0; way < 2; way++)
                    {
                        GatedDeltaNetKernel.Blocks = way == 1; var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < times; i++) scan.Forward(x.View, a.View, b.View, sa.View, dt.View, o.View, state.View, T, KH, KD, VH, VD, side, 0f, steps);
                        await accelerator.SynchronizeAsync(); if (r > 1) ms[way].Add(t.Elapsed.TotalMilliseconds / times);
                    }
                double Middle(List<double> v) => v.Order().ElementAt(v.Count / 2);
                string launches = ""; if (scan.LastRoute == "blocks") foreach (int one in new[] { 1, 2 }) { GatedDeltaNetKernel.OnlyLaunch = one; try { var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 40; i++) scan.Forward(x.View, a.View, b.View, sa.View, dt.View, o.View, state.View, T, KH, KD, VH, VD, side, 0f, steps); await accelerator.SynchronizeAsync(); launches += $"; launch {one} alone {t.Elapsed.TotalMilliseconds / 40:F2}"; } finally { GatedDeltaNetKernel.OnlyLaunch = 0; } }
                // the launches around the scan, at the same size: the convolution with SiLU, the norms of the keys and queries, the gated norm behind it
                if (steps == 1)
                {
                    using var ops = new GatedDeltaNetOps(accelerator); using var w = accelerator.Allocate1D(new float[width * 4]); using var hist = accelerator.Allocate1D(new float[width * 3]); using var mixed = accelerator.Allocate1D<float>((long)T * width); using var z = accelerator.Allocate1D(new float[T * VH * VD]); using var nw = accelerator.Allocate1D(new float[VD]);
                    foreach (var (what, run) in new (string, Action)[] { ("convolution", () => ops.CausalConvSiluWithHistory(x.View, w.View, hist.View, mixed.View, T, width, 4)), ("norms of q and k", () => ops.L2NormHeads(mixed.View, T * 2 * KH, KD, 2 * KH, width)), ("gated norm", () => ops.GatedRmsNorm(o.View, nw.View, z.View, mixed.View, T * VH, VD)) })
                    {
                        run(); await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 60; i++) run(); await accelerator.SynchronizeAsync(); launches += $"; {what} {t.Elapsed.TotalMilliseconds / 60:F3}";
                    }
                }
                Console.WriteLine($"[DeltaBlocks] {accelerator.AcceleratorType} {T} tokens x {steps}, {VH} heads of {VD} x {KD}: token by token {Middle(ms[0]):F2} ms, in blocks {Middle(ms[1]):F2} ms, {Middle(ms[0]) / Middle(ms[1]):F1}x{launches}");
            }
        }
        finally { GatedDeltaNetKernel.Blocks = saved; }
    });

    /// <summary>The scan of Kimi Linear and Ling 3, in which each channel of a key fades at its own pace: by a softplus (forget 1) and by a sigmoid with a floor (below 0), at their size and with fewer channels than a group has threads.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GatedDeltaNet_Scan_EachChannelFadesAlone_MatchesHost()
    {
        foreach (float forget in new[] { 1f, -5f, -0.5f })
        {
            await GdnScanMatchesHost(T: 6, KH: 3, KD: 5, VH: 3, VD: 7, tolerance: 1e-5, forget: forget);
            await GdnScanMatchesHost(T: 5, KH: 3, KD: 8, VH: 3, VD: 11, tolerance: 1e-5, forget: forget);
            await GdnScanMatchesHost(T: 4, KH: 16, KD: 128, VH: 16, VD: 128, tolerance: 1e-5, forget: forget);
        }
    }

    /// <summary>Dory 2.0's scan (Gated DeltaProduct): three steps a token, each with a key, a value and a gate of its own, keys of 64 and values of 32 numbers, 12 value heads to a key head.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GatedDeltaNet_Scan_SeveralStepsAToken_MatchesHost()
    {
        await GdnScanMatchesHost(T: 5, KH: 2, KD: 5, VH: 4, VD: 3, tolerance: 1e-5, sideBySide: 2, steps: 2);
        await GdnScanMatchesHost(T: 1, KH: 8, KD: 64, VH: 96, VD: 32, tolerance: 1e-5, sideBySide: 12, steps: 3);
        await GdnScanMatchesHost(T: 7, KH: 8, KD: 64, VH: 96, VD: 32, tolerance: 1e-5, sideBySide: 12, steps: 3);
        await GdnScanMatchesHost(T: 4, KH: 3, KD: 8, VH: 3, VD: 11, tolerance: 1e-5, forget: 1f, steps: 3);
        await GdnScanMatchesHost(T: 4, KH: 3, KD: 6, VH: 3, VD: 7, tolerance: 1e-5, forget: 1f, steps: 3);       // each channel fades alone, and on the first step only as well
    }

    /// <summary>The convolution in front of the delta net behind a history that is not empty, for one token, for fewer tokens than its window, and for numbers that are and are not multiples of it; nothing may be written behind the last token.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task GatedDeltaNet_ConvolutionBehindAHistory_MatchesHost() => await RunTest(async accelerator =>
    {
        using var ops = new GatedDeltaNetOps(accelerator);
        foreach (var (T, C, L) in new[] { (1, 70, 4), (3, 70, 4), (4, 70, 4), (5, 70, 4), (7, 70, 4), (34, 200, 4), (64, 130, 4), (9, 70, 3) })
        {
            var rnd = new Random(7); float[] R(int n, double s) => Enumerable.Range(0, n).Select(_ => (float)((rnd.NextDouble() * 2 - 1) * s)).ToArray();
            var x = R(T * C, 2); var w = R(C * L, 1); var h = R((L - 1) * C, 2); var room = Enumerable.Repeat(77f, (T + 4) * C).ToArray();
            using var xB = accelerator.Allocate1D(x); using var wB = accelerator.Allocate1D(w); using var hB = accelerator.Allocate1D(h); using var o = accelerator.Allocate1D(room);
            ops.CausalConvSiluWithHistory(xB.View, wB.View, hB.View, o.View, T, C, L); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<float>(0, room.Length);
            for (int i = 0; i < room.Length; i++)
            {
                double want = 77;
                if (i < T * C) { double sum = 0; for (int j = 0; j < L; j++) { int from = i / C - (L - 1) + j; sum += (double)w[i % C * L + j] * (from >= 0 ? x[from * C + i % C] : h[(L - 1 + from) * C + i % C]); } want = sum / (1 + Math.Exp(-sum)); }
                if (!(Math.Abs(got[i] - want) <= 2e-6 * Math.Max(1, Math.Abs(want)))) throw new Exception($"{T} tokens x {C}, window {L}: token {i / C} channel {i % C} is {got[i]:G7}, the host gives {want:G7}");
            }
        }
    });

    /// <summary>One token's convolution with the norms of its q and k in one launch against the two launches: the same bits; heads smaller than a group, values behind the heads that do and do not fill their groups, and none.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task GatedDeltaNet_ConvolutionWithNorms_SameBits() => await RunTest(async accelerator =>
    {
        using var ops = new GatedDeltaNetOps(accelerator); int ran = 0;
        foreach (var (C, L, D, heads) in new[] { (6144, 4, 128, 32), (1000, 4, 64, 8), (530, 3, 20, 12), (256, 4, 128, 2) })
        {
            var rnd = new Random(C); float[] R(int n, double s) => Enumerable.Range(0, n).Select(_ => (float)((rnd.NextDouble() * 2 - 1) * s)).ToArray();
            using var x = accelerator.Allocate1D(R(C, 2)); using var w = accelerator.Allocate1D(R(C * L, 1)); using var h = accelerator.Allocate1D(R((L - 1) * C, 2)); using var one = accelerator.Allocate1D(Enumerable.Repeat(77f, C + 200).ToArray()); using var two = accelerator.Allocate1D(Enumerable.Repeat(77f, C + 200).ToArray());
            if (!ops.TryConvAndNorm(x.View, w.View, h.View, one.View, C, L, D, heads, 1e-6f)) continue; ran++;
            ops.CausalConvSiluWithHistory(x.View, w.View, h.View, two.View, 1, C, L); ops.L2NormHeads(two.View, heads, D, heads, C); await accelerator.SynchronizeAsync();
            var a = await one.CopyToHostAsync<float>(0, C + 200); var b = await two.CopyToHostAsync<float>(0, C + 200);
            for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) throw new Exception($"{C} values, {heads} heads of {D}, window {L}: [{i}] is {a[i]:G9} in one launch and {b[i]:G9} in two");
        }
        if (ran == 0) throw new UnsupportedTestException("groups of 128 threads do not run here");
    });

    /// <summary>The same launch moving the history on by itself, three tokens in a row, against the convolution and <see cref="RecurrentStateCache.Push"/> with its copies: the same bits in what comes out and in the history, for windows of 2 to 5 tokens.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task GatedDeltaNet_ConvolutionMovesItsHistory_SameBits() => await RunTest(async accelerator =>
    {
        using var ops = new GatedDeltaNetOps(accelerator); using var copied = new RecurrentStateCache(accelerator); using var moved = new RecurrentStateCache(accelerator); int ran = 0, layer = 0;
        foreach (var (C, L, D, heads) in new[] { (6144, 4, 128, 32), (1000, 2, 64, 8), (530, 3, 20, 12), (256, 5, 128, 2) })
        {
            var rnd = new Random(C); float[] R(int n, double s) => Enumerable.Range(0, n).Select(_ => (float)((rnd.NextDouble() * 2 - 1) * s)).ToArray(); layer++; const int slot = RecurrentStateCache.SlotGdnConv;
            if (!ops.CanConvAndNorm(C, D, heads)) continue; ran++; var start = R((L - 1) * C, 2); var h1 = copied.History(layer, slot, L - 1, C).SubView(0, start.Length); var h2 = moved.History(layer, slot, L - 1, C).SubView(0, start.Length);
            using var w = accelerator.Allocate1D(R(C * L, 1)); using var from = accelerator.Allocate1D(start); h1.CopyFrom(from.View); h2.CopyFrom(from.View); using var one = accelerator.Allocate1D<float>(C); using var two = accelerator.Allocate1D<float>(C);
            for (int t = 0; t < 3; t++)
            {
                using var x = accelerator.Allocate1D(R(C, 2)); if (!ops.TryConvAndNorm(x.View, w.View, h1, one.View, C, L, D, heads, 1e-6f)) throw new Exception("the launch without the history refused"); copied.Push(layer, slot, x.View, 1, t);
                moved.Moves(layer, slot, x.View, 1, t); if (!ops.TryConvAndNorm(x.View, w.View, h2, two.View, C, L, D, heads, 1e-6f, moves: true)) throw new Exception("the launch with the history refused"); await accelerator.SynchronizeAsync();
                using var k1 = accelerator.Allocate1D<float>(start.Length); using var k2 = accelerator.Allocate1D<float>(start.Length); k1.View.CopyFrom(h1); k2.View.CopyFrom(h2); await accelerator.SynchronizeAsync();
                foreach (var (what, a, b) in new[] { ("output", await one.CopyToHostAsync<float>(0, C), await two.CopyToHostAsync<float>(0, C)), ("history", await k1.CopyToHostAsync<float>(0, start.Length), await k2.CopyToHostAsync<float>(0, start.Length)) })
                    for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) throw new Exception($"{C} values, window {L}, token {t}: {what}[{i}] is {a[i]:G9} with copies and {b[i]:G9} moved by the launch");
                if (copied.StatePos != moved.StatePos) throw new Exception($"the cursor is {copied.StatePos} with copies and {moved.StatePos} without");
            }
        }
        if (ran == 0) throw new UnsupportedTestException("groups of 128 threads do not run here");
    });

    /// <summary>The output of Dory 2.0's delta net: gated first, then a norm over the values of each key head, at its size and with fewer values than a group has threads, and with a number that is no multiple of them.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task GatedDeltaNet_GateThenNorm_MatchesHost() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // a thread writes a whole norm
        using var ops = new GatedDeltaNetOps(accelerator);
        foreach (var (T, groups, D) in new[] { (3, 8, 384), (2, 3, 20), (1, 2, 130) })
        {
            var rnd = new Random(5); float[] R(int n, double s) => Enumerable.Range(0, n).Select(_ => (float)((rnd.NextDouble() * 2 - 1) * s)).ToArray();
            var x = R(T * groups * D, 0.2); var z = R(T * groups * D, 4); var w = R(groups * D, 1.5); var want = new double[x.Length];
            for (int g = 0; g < T * groups; g++)
            {
                double Gate(int i) => (double)x[i] * z[i] / (1 + Math.Exp(-(double)z[i]));
                double sum = 0; for (int d = 0; d < D; d++) sum += Gate(g * D + d) * Gate(g * D + d);
                for (int d = 0; d < D; d++) want[g * D + d] = Gate(g * D + d) / Math.Sqrt(sum / D + 1e-5) * w[g % groups * D + d];
            }
            using var xB = accelerator.Allocate1D(x); using var zB = accelerator.Allocate1D(z); using var wB = accelerator.Allocate1D(w); using var o = accelerator.Allocate1D<float>(x.Length);
            ops.GateThenRmsNorm(xB.View, wB.View, zB.View, o.View, T * groups, D, groups, 1e-5f); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<float>(0, x.Length); int at = Enumerable.Range(0, want.Length).MaxBy(i => Math.Abs(got[i] - want[i]));
            if (!(Math.Abs(got[at] - want[at]) <= 1e-5)) throw new Exception($"{T} x {groups} x {D}: [{at}] is {got[at]:G7}, the host gives {want[at]:G7}");
        }
    });

    private async Task GdnScanMatchesHost(int T, int KH, int KD, int VH, int VD, double tolerance, int sideBySide = 1, float forget = 0f, int steps = 1, bool blocks = false) => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // each thread writes its column of the state
        var rnd = new Random(11);
        float[] R(int n, double s, double at = 0) => Enumerable.Range(0, n).Select(_ => (float)(at + (rnd.NextDouble() * 2 - 1) * s)).ToArray();
        var q = R(T * KH * KD, 0.5); var k = R(T * steps * KH * KD, 0.5); var v = R(T * steps * VH * VD, 1); int paces = forget == 0f ? 1 : KD; var a = R(T * VH * paces, forget == 0f ? 1 : 3); var b = R(T * steps * VH, 1);
        foreach (var x in new[] { q, k })   // the operator hands them over L2-normalised per head; without that the recurrence diverges
            for (int h = 0; h < x.Length / KD; h++)
            {
                double norm = 0; for (int j = 0; j < KD; j++) norm += (double)x[h * KD + j] * x[h * KD + j];
                for (int j = 0; j < KD; j++) x[h * KD + j] = (float)(x[h * KD + j] / Math.Sqrt(norm));
            }
        var ssmA = forget < 0f ? R(VH, 0.6, 1.2) : R(VH, 0.2, -0.5); var ssmDt = R(VH * paces, 0.3);   // ssm_a is stored as -exp(A_log): negative; with a floor as exp(A_log)
        var s0 = R(VH * VD * KD, 0.3);                         // a carried-over state, not zero

        var state = s0.Select(f => (double)f).ToArray(); var expected = new double[T * VH * VD];
        for (int n = 0; n < T * steps; n++)
            for (int hv = 0; hv < VH; hv++)
            {
                int t = n / steps, step = n % steps;
                int kh = hv / sideBySide % KH;
                double Decay(int channel)
                {
                    int own = paces == 1 ? 0 : channel; double x = (double)a[(t * VH + hv) * paces + own] + ssmDt[hv * paces + own];
                    return Math.Exp(forget < 0f ? forget / (1 + Math.Exp(-ssmA[hv] * x)) : ssmA[hv] * Math.Log(1 + Math.Exp(x)));
                }
                double beta = 1 / (1 + Math.Exp(-(double)b[n * VH + hv]));
                for (int d = 0; d < VD; d++)
                {
                    int s = (hv * VD + d) * KD, qAt = (t * KH + kh) * KD, kAt = (n * KH + kh) * KD, at = (t * VH + hv) * VD + d;
                    double kv = 0, o = 0;
                    for (int j = 0; j < KD; j++) { if (step == 0) state[s + j] *= Decay(j); kv += state[s + j] * k[kAt + j]; }
                    double delta = (v[(n * VH + hv) * VD + d] - kv) * beta;
                    for (int j = 0; j < KD; j++) { state[s + j] += k[kAt + j] * delta; o += state[s + j] * q[qAt + j] / Math.Sqrt(KD); }
                    if (step == steps - 1) expected[at] = o;
                }
            }

        // a token's q, the k of its steps and the v of its steps, side by side
        var qkv = Enumerable.Range(0, T).SelectMany(t => q.Skip(t * KH * KD).Take(KH * KD).Concat(k.Skip(t * steps * KH * KD).Take(steps * KH * KD)).Concat(v.Skip(t * steps * VH * VD).Take(steps * VH * VD))).ToArray(); using var qkvB = accelerator.Allocate1D(qkv);
        using var aB = accelerator.Allocate1D(a); using var bB = accelerator.Allocate1D(b); using var sA = accelerator.Allocate1D(ssmA); using var sDt = accelerator.Allocate1D(ssmDt);
        using var st = accelerator.Allocate1D(s0); using var o1 = accelerator.Allocate1D<float>(T * VH * VD);
        using var scan = new GatedDeltaNetKernel(accelerator);
        scan.Forward(qkvB.View, aB.View, bB.View, sA.View, sDt.View, o1.View, st.View, T, KH, KD, VH, VD, sideBySide, forget, steps);
        await accelerator.SynchronizeAsync();
        // a prompt goes in blocks of 32 where kernels have groups; the rest, and few tokens anywhere, token by token
        bool groups = blocks && HyperConnectionKernels.UseGroups(accelerator); if ((scan.LastRoute == "blocks") != groups) throw new Exception($"{T} x {steps} tokens ran as {scan.LastRoute ?? "a scan"}");
        foreach (var (name, got, want) in new[] { ("output", await o1.CopyToHostAsync<float>(0, expected.Length), expected), ("state", await st.CopyToHostAsync<float>(0, state.Length), state) })
        {
            int i = Enumerable.Range(0, want.Length).MaxBy(n => Math.Abs(got[n] - want[n]));
            if (!(Math.Abs(got[i] - want[i]) <= tolerance)) throw new Exception($"GatedDeltaNet {T} x {VH} x {VD} x {KD}, forget {forget}, {steps} steps: {name}[{i}] is {got[i]:G7}, the host gives {want[i]:G7}");
        }
    });
}
