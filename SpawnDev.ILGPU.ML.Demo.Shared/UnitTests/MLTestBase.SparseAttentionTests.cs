using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>The selection alone, on whole numbers: every score is exact in fp32, so equal scores are really equal and the lists must be the host's to the last entry.
    /// Many ties and zeros, a decode step and a prompt, rows below, at and above the budget, and scratch for only a few rows at a time.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task SparseAttention_Select_MatchesHost() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // a thread writes several list entries
        var kernels = new SparseAttentionKernels(accelerator);
        bool host = accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Wasm;
        int ties = 0, chosen = 0;
        // rows, first position, heads, width, ratio, budget, values up to, rows of scratch
        foreach (var (rows, past, heads, width, ratio, budget, most, room) in new[] {
            (1, 3100, 4, 128, 4, 512, 9, 1), (1, 2050, 4, 128, 4, 512, 9, 1), (1, 2051, 4, 128, 4, 512, 9, 1), (host ? 9 : 40, 2047, 4, 128, 4, 512, 9, 7),
            (90, 0, 2, 16, 4, 5, 1, 90), (90, 0, 2, 16, 4, 5, 2, 16), (33, 7, 1, 8, 2, 3, 1, 5), (1, 131071, 4, 128, 4, 512, 9, 1) })
        {
            if (host && past > 100000) continue;
            var rnd = new Random(rows * 31 + past); int blocks = (past + rows) / ratio;
            float[] R(int n) => Enumerable.Range(0, n).Select(_ => (float)rnd.Next(-most, most + 1)).ToArray();
            var q = R(rows * heads * width); var keys = R(blocks * width);
            using var qB = accelerator.Allocate1D(q); using var fB = accelerator.Allocate1D(keys); using var kB = accelerator.Allocate1D<float>(SparseAttentionKernels.StoreLength(blocks, width));
            using var lists = accelerator.Allocate1D(Enumerable.Repeat(-7f, rows * budget).ToArray()); using var scores = accelerator.Allocate1D<float>(room * blocks);
            int half = blocks / 2;                                                          // two parts, as a prompt and the steps after it
            if (half > 0) kernels.Store(fB.View.SubView(0, half * width), kB.View, 0, half, width);
            kernels.Store(fB.View.SubView(half * width, (blocks - half) * width), kB.View, half, blocks - half, width);
            kernels.Select(qB.View, kB.View, lists.View, scores.View, rows, past, heads, width, ratio, budget);
            await accelerator.SynchronizeAsync();
            var got = await lists.CopyToHostAsync<float>(0, rows * budget);
            for (int r = 0; r < rows; r++)
            {
                int seen = (past + r + 1) / ratio;
                var score = new long[seen];
                for (int b = 0; b < seen; b++)
                    for (int h = 0; h < heads; h++)
                    {
                        long dot = 0; for (int d = 0; d < width; d++) dot += (long)q[(r * heads + h) * width + d] * (long)keys[b * width + d];
                        score[b] += Math.Max(0, dot);
                    }
                var order = Enumerable.Range(0, seen).OrderByDescending(b => score[b]).ThenBy(b => b).ToArray();
                var want = order.Take(budget).OrderBy(b => b).ToArray();
                if (seen > budget) { chosen++; if (score[order[budget - 1]] == score[order[budget]]) ties++; }
                for (int i = 0; i < budget; i++)
                {
                    float w = i < want.Length ? want[i] : -7f;                              // behind the list nothing is written
                    if (got[r * budget + i] != w) throw new Exception($"{rows} rows from {past}, {heads} x {width}, budget {budget}: row {r} ({seen} blocks), entry {i} is {got[r * budget + i]}, the host gives {w}");
                }
            }
        }
        if (ties < 20) throw new Exception($"only {ties} rows had a tie at the cut");
        Console.WriteLine($"[SparseSelect] {chosen} rows chose, {ties} of them with a tie at the cut");
    });

    /// <summary>The operator: block keys (mean, norm, rotation to the block's first position), scores and lists against a double reference, for a prompt in one pass, token by token,
    /// in uneven steps that cut blocks, and again from a snapshot taken in the middle of a block.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task SparseAttention_BlockSelect_WholeAndInSteps_MatchesHost()
    {
        await BlockSelectMatchesHost(asStored: false);
        await BlockSelectMatchesHost(asStored: true);
    }

    private async Task BlockSelectMatchesHost(bool asStored) => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        const int T = 61, Heads = 2, Width = 16, N = 24, Ratio = 4, Budget = 3, Rotary = 8; const float Base = 1e4f, Eps = 1e-6f;
        var rnd = new Random(77);
        float[] R(int n, double at = 0) => Enumerable.Range(0, n).Select(_ => (float)(at + rnd.NextDouble() * 2 - 1)).ToArray();
        var x = R(T * N); var qProj = R(N * Heads * Width); var kProj = R(N * Width); var qNorm = R(Width, 2); var norm = R(Width, 2);
        double[] Times(int t, float[] w, int to) => Enumerable.Range(0, to).Select(o => Enumerable.Range(0, N).Sum(k => (double)x[t * N + k] * w[k * to + o])).ToArray();     // a weight is [in, out]
        void Rotate(double[] m, int position)
        {
            for (int i = 0; i < Rotary / 2; i++)
            {
                double a = position * Math.Pow(Base, -2.0 * i / Rotary), u = m[i], v = m[i + Rotary / 2];
                m[i] = u * Math.Cos(a) - v * Math.Sin(a); m[i + Rotary / 2] = u * Math.Sin(a) + v * Math.Cos(a);
            }
        }
        double[] Norm(double[] m, float[] w) { double inv = 1 / Math.Sqrt(m.Sum(v => v * v) / Width + Eps); return m.Select((v, d) => v * inv * w[d]).ToArray(); }

        var keys = new double[T / Ratio][];
        for (int b = 0; b < keys.Length; b++)
        {
            var m = new double[Width];                                                      // as llama.cpp: the mean of the projected keys
            for (int j = 0; j < Ratio; j++) { var raw = Times(b * Ratio + j, kProj, Width); for (int d = 0; d < Width; d++) m[d] += raw[d] / Ratio; }
            m = Norm(m, norm); Rotate(m, b * Ratio);
            keys[b] = m;
        }
        var want = new int[T][]; double gap = double.MaxValue;
        for (int t = 0; t < T; t++)
        {
            int seen = (t + 1) / Ratio;
            var all = Times(t, qProj, Heads * Width);
            var q = Enumerable.Range(0, Heads).Select(h => { var m = Norm(all[(h * Width)..((h + 1) * Width)], qNorm); Rotate(m, t); return m; }).ToArray();
            var score = Enumerable.Range(0, seen).Select(b => Enumerable.Range(0, Heads).Sum(h => Math.Max(0, Enumerable.Range(0, Width).Sum(d => q[h][d] * keys[b][d])))).ToArray();
            var order = Enumerable.Range(0, seen).OrderByDescending(b => score[b]).ThenBy(b => b).ToArray();
            want[t] = order.Take(Budget).OrderBy(b => b).ToArray();
            if (seen > Budget && score[order[Budget]] > 0) gap = Math.Min(gap, score[order[Budget - 1]] - score[order[Budget]]);
        }
        if (gap < 1e-4) throw new Exception($"the seed gives a gap of {gap:E1} at the cut: fp32 may order it the other way");

        float[] Laid(float[] w, int to) => asStored ? Enumerable.Range(0, to * N).Select(i => w[i % N * to + i / N]).ToArray() : w;     // [out][in] as a GGUF stores it
        using var xB = accelerator.Allocate1D(x); using var qP = accelerator.Allocate1D(Laid(qProj, Heads * Width)); using var kP = accelerator.Allocate1D(Laid(kProj, Width)); using var qN = accelerator.Allocate1D(qNorm); using var kN = accelerator.Allocate1D(norm);
        using var registry = new OperatorRegistry(accelerator); using var op = new BlockSelectOperator(registry); using var state = new RecurrentStateCache(accelerator) { MaxPositions = 64 };
        var pool = new BufferPool(accelerator);
        async Task Step(string what, int past, int seq)
        {
            using var lists = accelerator.Allocate1D(Enumerable.Repeat(-7f, seq * Budget).ToArray());
            Launch(lists, past, seq);
            await Check(what, lists, past, seq);
        }
        void Launch(MemoryBuffer1D<float, Stride1D.Dense> lists, int past, int seq)
            => op.Execute(new OnnxOpContext
            {
                Inputs = new Tensor[] { new(xB.View.SubView(past * N, seq * N), new[] { 1, seq, N }, "x"), new(qP.View, new[] { N, Heads * Width }, "qProj"), new(kP.View, new[] { N, Width }, "kProj"), new(qN.View, new[] { Width }, "qNorm"), new(kN.View, new[] { Width }, "kNorm") },
                Outputs = new[] { new Tensor(lists.View, new[] { seq, Budget }, "lists") }, Pool = pool, InputNames = new[] { "x", "qProj", "kProj", "qNorm", "kNorm" }, Registry = registry,
                Attributes = new Dictionary<string, object> { ["layer"] = 5L, ["q_as_stored"] = asStored ? 1L : 0L, ["k_as_stored"] = asStored ? 1L : 0L, ["heads"] = (long)Heads, ["width"] = (long)Width, ["ratio"] = (long)Ratio, ["budget"] = (long)Budget, ["epsilon"] = Eps, ["rope_base"] = Base, ["rotary_dim"] = (long)Rotary, ["past_len"] = (long)past },
            });
        async Task Check(string what, MemoryBuffer1D<float, Stride1D.Dense> lists, int past, int seq)
        {
            await accelerator.SynchronizeAsync();
            var got = await lists.CopyToHostAsync<float>(0, seq * Budget);
            bool written = BlockSelectOperator.NeedsSelection(past + seq, Ratio, Budget);
            for (int t = past; t < past + seq; t++)
                for (int i = 0; i < Budget; i++)
                {
                    float w = written && i < want[t].Length ? want[t][i] : -7f;
                    if (got[(t - past) * Budget + i] != w) throw new Exception($"{what}, position {t}, entry {i} is {got[(t - past) * Budget + i]}, the host gives {w}");
                }
        }
        try
        {
            await Step("one pass without state", 0, T);
            registry.RecurrentState = state;
            foreach (var (what, steps) in new[] { ("one step", new[] { T }), ("token by token", Enumerable.Repeat(1, T).ToArray()), ("uneven steps", new[] { 2, 1, 7, 3, 9, 1, 1, 14, 6, 17 }) })
            {
                state.Reset();
                int at = 0; foreach (int n in steps) { await Step(what, at, n); at += n; }
                if (at != T) throw new Exception($"{what}: {at} positions");
            }
            state.Reset();
            await Step("before the snapshot", 0, 22);                                       // 22 = five blocks and two positions of the sixth
            using (var snapshot = state.CreateSnapshot())
            {
                await Step("after the snapshot", 22, 9);
                for (int again = 0; again < 2; again++)
                {
                    state.RestoreSnapshot(snapshot);
                    if (state.StatePos != 22) throw new Exception($"the snapshot is at {state.StatePos}");
                    await Step("from the snapshot", 22, 1); await Step("from the snapshot", 23, 2); await Step("from the snapshot", 25, 30);
                }
            }
            // a chat with a longer context on the same session: the key store is replaced while the work of the chat before is still queued
            using (var chats = new RecurrentStateCache(accelerator) { MaxPositions = 64 })
            using (var a = accelerator.Allocate1D(Enumerable.Repeat(-7f, T * Budget).ToArray()))
            using (var b = accelerator.Allocate1D(Enumerable.Repeat(-7f, T * Budget).ToArray()))
            using (var c = accelerator.Allocate1D(Enumerable.Repeat(-7f, T * Budget).ToArray()))
            {
                registry.RecurrentState = chats;
                Launch(a, 0, T); chats.Reset(); chats.MaxPositions = 512; Launch(b, 0, T); chats.Reset(); chats.MaxPositions = 64; Launch(c, 0, T);
                await Check("before the longer context", a, 0, T); await Check("with the longer context", b, 0, T); await Check("back to the shorter one", c, 0, T);
            }
            Console.WriteLine($"[BlockSelect] {T} positions, smallest gap at the cut {gap:E1}");
        }
        finally { registry.RecurrentState = null; await accelerator.SynchronizeAsync(); pool.Dispose(); }
    });
}
