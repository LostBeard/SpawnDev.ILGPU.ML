using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The split-KV decode kernels (FusedAttentionKernel.SplitKv.cs) against attention computed here in float64: heads of 64, 128 and 256, one to four queries, chunks of 128 keys that end
    /// exactly, one early and one late, a sliding window, sinks, both store types and layouts, and key lists of several block sizes. The register kernel's own error is printed beside it.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task FusedAttention_SplitKv_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("the split-KV kernels run on CUDA");
        await AttentionAgainstFloat64(accelerator, "split", fa => fa.SplitKvCalls, new[]
            {
                (32, 8, 128, 1, new[] { 1, 127, 128, 129, 700 }, 0, 0, 0, 0), (32, 8, 128, 4, new[] { 5, 260 }, 0, 0, 0, 0), (16, 1, 128, 1, new[] { 300 }, 100, 0, 0, 0),
                (16, 2, 256, 1, new[] { 1, 127, 128, 129, 2051 }, 0, 0, 0, 0), (8, 1, 256, 1, new[] { 640 }, 200, 0, 0, 0), (8, 2, 256, 2, new[] { 2, 385 }, 0, 0, 0, 0), (4, 4, 256, 4, new[] { 257 }, 90, 0, 0, 0),
                (16, 2, 256, 1, new[] { 2052, 2500 }, 0, 512, 4, 0), (16, 2, 256, 4, new[] { 300 }, 0, 40, 4, 0), (32, 8, 128, 3, new[] { 400, 401 }, 0, 32, 8, 0), (4, 2, 256, 2, new[] { 200 }, 0, 130, 1, 0),
                // gpt-oss: 64 heads of 64 on 8, a sink a head
                (64, 8, 64, 1, new[] { 1, 127, 128, 129, 2500 }, 0, 0, 0, 64), (16, 8, 64, 4, new[] { 260 }, 0, 0, 0, 0), (64, 8, 64, 1, new[] { 640 }, 200, 0, 0, 64), (16, 2, 64, 2, new[] { 300 }, 0, 40, 4, 16),
                (32, 8, 128, 1, new[] { 300 }, 0, 0, 0, 32), (8, 2, 256, 2, new[] { 385 }, 0, 0, 0, 8), (8, 2, 256, 3, new[] { 385 }, 150, 0, 0, 8),
            },
            // below the limit, or with more query rows than a block holds, the other kernels serve it
            new[] { (8, 1, 511), (8, 2, 600), (16, 1, 600) });
    });

    /// <summary>
    /// The kernels for rows that share their keys (prompts) against float64, query by query: a prompt from its first token and a later part, Qwen4's heads with and without key lists (its real budget among
    /// them), gpt-oss' heads with sinks and window, one to sixteen queries a block with a last block that is not full, tiles of 128 keys that end early or exactly, both store types and layouts.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task FusedAttention_GroupRows_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("the kernels for rows that share their keys run on CUDA");
        await AttentionAgainstFloat64(accelerator, "rows", fa => fa.GroupRowCalls, new[]
            {
                (16, 2, 256, 40, new[] { 40, 300 }, 0, 0, 0, 0), (16, 2, 256, 33, new[] { 300 }, 0, 40, 4, 0), (16, 2, 256, 6, new[] { 2100 }, 0, 512, 4, 0),
                (64, 8, 64, 21, new[] { 21, 256 }, 0, 0, 0, 64), (64, 8, 64, 21, new[] { 300 }, 128, 0, 0, 64), (64, 8, 64, 5, new[] { 300 }, 200, 0, 0, 64),
                (32, 8, 128, 13, new[] { 129 }, 0, 0, 0, 32), (8, 8, 128, 19, new[] { 150 }, 0, 0, 0, 0), (8, 2, 256, 30, new[] { 200 }, 50, 0, 0, 8), (16, 1, 128, 6, new[] { 140 }, 0, 0, 0, 0),
                (4, 4, 256, 12, new[] { 130 }, 0, 0, 0, 0), (32, 8, 128, 9, new[] { 260 }, 0, 20, 8, 0), (16, 2, 64, 11, new[] { 90 }, 0, 9, 8, 16),
            },
            // a decode step's queries, or more heads on a K/V head than a block has rows
            new[] { (8, 4, 600), (16, 8, 600) });
    });

    /// <summary>
    /// The decode kernels without subgroups (FusedAttentionKernel.SplitKeys.cs) against float64: chunks of 64 keys that end exactly, one early and one late, one to sixteen query rows a group (also counts
    /// that are no multiple of four), steps of up to eight queries that need several groups a chunk, the last one not full, window, sinks and key lists, both store types and layouts. On CUDA they serve the heads the split-KV kernels have no shape for, and with
    /// <see cref="FusedAttentionKernel.SplitKeysBeforeSplitKv"/> all of them.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_SplitKeys_MatchesFloat64() => await RunTest(async accelerator =>
    {
        var type = accelerator.AcceleratorType;
        if (type is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("these kernels run on WebGPU, OpenCL and CUDA");
        var narrow = new[]
        {
            (4, 2, 48, 1, new[] { 1, 63, 64, 65, 300 }, 0, 0, 0, 0), (12, 2, 80, 2, new[] { 130 }, 0, 0, 0, 12), (3, 1, 96, 1, new[] { 140 }, 70, 0, 0, 3), (5, 1, 8, 3, new[] { 200 }, 0, 20, 4, 0), (16, 1, 32, 1, new[] { 90 }, 0, 0, 0, 0),
            (12, 2, 80, 5, new[] { 200 }, 0, 0, 0, 12), (4, 2, 48, 8, new[] { 100 }, 0, 0, 0, 0), (6, 2, 96, 7, new[] { 150 }, 60, 0, 0, 0),
        };
        var wide = new[]
        {
            (32, 8, 128, 1, new[] { 1, 64, 65, 700 }, 0, 0, 0, 0), (32, 8, 128, 4, new[] { 5, 130 }, 0, 0, 0, 0), (6, 2, 128, 1, new[] { 300 }, 100, 0, 0, 0), (16, 2, 256, 1, new[] { 127, 2051 }, 0, 0, 0, 0),
            (4, 4, 256, 4, new[] { 257 }, 90, 0, 0, 0), (16, 2, 256, 1, new[] { 2100 }, 0, 512, 4, 0), (16, 2, 256, 4, new[] { 300 }, 0, 40, 4, 0), (4, 2, 256, 2, new[] { 200 }, 0, 130, 1, 0),
            (64, 8, 64, 1, new[] { 1, 129, 1500 }, 0, 0, 0, 64), (64, 8, 64, 1, new[] { 640 }, 200, 0, 0, 64), (16, 2, 64, 2, new[] { 300 }, 0, 40, 4, 16), (10, 2, 64, 3, new[] { 100 }, 0, 0, 0, 10),
            (16, 2, 256, 3, new[] { 70, 300 }, 0, 0, 0, 0), (32, 8, 128, 8, new[] { 130 }, 0, 0, 0, 0), (16, 2, 256, 8, new[] { 2060 }, 0, 512, 4, 0), (64, 8, 64, 5, new[] { 200 }, 0, 0, 0, 64),
        };
        // more query rows than a group holds, more queries than a decode step has; where today's length decides (not WebGPU: the room in the store does) also too few keys
        var not = new List<(int, int, int)> { (17, 1, 600), (4, 9, 600) };
        if (type == AcceleratorType.OpenCL) not.Add((8, 1, FusedAttentionKernel.SplitKeysMinKeys - 1));
        bool first = FusedAttentionKernel.SplitKeysBeforeSplitKv;
        try
        {
            if (type == AcceleratorType.Cuda) { FusedAttentionKernel.SplitKeysBeforeSplitKv = false; await AttentionAgainstFloat64(accelerator, "keys", fa => fa.SplitKeysCalls, narrow, new[] { (8, 1, 600) }); }
            FusedAttentionKernel.SplitKeysBeforeSplitKv = true;
            await AttentionAgainstFloat64(accelerator, "keys", fa => fa.SplitKeysCalls, narrow.Concat(wide).ToArray(), not.ToArray());
        }
        finally { FusedAttentionKernel.SplitKeysBeforeSplitKv = first; }

        // WebGPU: a store with room for fewer keys than the limit is not served, one with more is, whatever the context's length today
        if (type != AcceleratorType.WebGPU) return;
        using var fa = new FusedAttentionKernel(accelerator); using var q = accelerator.Allocate1D<float>(4 * 64); using var k = accelerator.Allocate1D<float>(4 * 256 * 64); using var v = accelerator.Allocate1D<float>(4 * 256 * 64);
        using var o = accelerator.Allocate1D<float>(4 * 64);
        foreach (var (room, served) in new[] { (FusedAttentionKernel.SplitKeysMinKeys - 1, 0), (FusedAttentionKernel.SplitKeysMinKeys, 1) })
        {
            long before = fa.SplitKeysCalls;
            fa.ForwardStrided<float>(q.View, k.View.SubView(0, 4 * room * 64), v.View.SubView(0, 4 * room * 64), o.View, 4, 4, 1, 10, 64, true, int.MaxValue, 9, 0f, room * 64, null, 0, true, true, true);
            await accelerator.SynchronizeAsync();
            if (fa.SplitKeysCalls - before != served) throw new Exception($"10 keys in a store for {room}: {fa.SplitKeysCalls - before} attentions on these kernels, wanted {served}");
        }
    });

    /// <summary>
    /// A step of two to eight queries (a check of drafted tokens) on the decode kernels without subgroups has the bits of the same queries one step at a time: the last chunk ends later for the step, keys a
    /// query must not see weigh nothing, and the groups are cut by what fits. Dense keys, a window and key lists; lengths where the step crosses into another chunk.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_SplitKeys_AStepHasTheBitsOfSingleQueries() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("these kernels run on WebGPU, OpenCL and CUDA");
        bool first = FusedAttentionKernel.SplitKeysBeforeSplitKv; int minKeys = FusedAttentionKernel.SplitKeysMinKeys;
        try
        {
            FusedAttentionKernel.SplitKeysBeforeSplitKv = true; FusedAttentionKernel.SplitKeysMinKeys = 1;
            using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(53);
            float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
            foreach (var (H, KvH, D, before, window, budget, block, sinks) in new[]
            {
                (16, 2, 256, 60, 0, 0, 0, 0), (16, 2, 256, 253, 0, 0, 0, 16), (32, 8, 128, 126, 0, 0, 0, 0), (64, 8, 64, 190, 70, 0, 0, 64), (12, 2, 80, 62, 0, 0, 0, 0), (16, 2, 256, 2050, 0, 512, 4, 0), (16, 2, 256, 300, 0, 16, 4, 0),
            })
                foreach (int queries in new[] { 2, 3, 5, 8 })
                {
                    int room = before + 8, eff = window > 0 ? window : int.MaxValue;
                    using var q = accelerator.Allocate1D(R(H * queries * D)); using var k = accelerator.Allocate1D(R(KvH * room * D)); using var v = accelerator.Allocate1D(R(KvH * room * D));
                    var list = new float[Math.Max(1, queries * budget)];
                    for (int s = 0; s < queries; s++)
                        for (int b = 0; b < budget; b++) { int complete = (before + s + 1) / block, skip = Math.Max(0, complete - budget); list[s * budget + b] = b + skip < complete ? b + skip : 1e6f; }
                    using var l = accelerator.Allocate1D(list); using var sink = accelerator.Allocate1D(R(Math.Max(1, sinks)));
                    using var together = accelerator.Allocate1D<float>(H * queries * D); using var alone = accelerator.Allocate1D<float>(H * queries * D);
                    ArrayView1D<float, Stride1D.Dense>? sinkView = sinks > 0 ? sink.View : null;
                    long ran = fa.SplitKeysCalls;
                    void Run(ArrayView1D<float, Stride1D.Dense> to, int from, int count) => fa.ForwardStrided<float>(q.View.SubView(from * H * D, count * H * D), k.View, v.View, to.SubView(from * H * D, count * H * D), H, KvH, count,
                        before + from + count, D, true, eff, before + from, 0f, room * D, sinkView, sinks, true, true, true, budget > 0 ? l.View.SubView(from * budget, count * budget) : null, budget, block);
                    Run(together.View, 0, queries);
                    for (int s = 0; s < queries; s++) Run(alone.View, s, 1);
                    if (fa.SplitKeysCalls - ran != queries + 1) throw new Exception($"{H}/{KvH} heads of {D}, {queries} queries after {before}: {fa.SplitKeysCalls - ran} of {queries + 1} attentions ran on these kernels");
                    await accelerator.SynchronizeAsync();
                    var a = await together.View.CopyToHostAsync(); var o = await alone.View.CopyToHostAsync();
                    if (o.All(x => x == 0f)) throw new Exception("only zeros");
                    for (int i = 0; i < a.Length; i++)
                        if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(o[i]))
                            throw new Exception($"{H}/{KvH} heads of {D}, window {window}, budget {budget}: query {i / (H * D)} of {queries} after {before} keys, value {i}: {a[i]:R} in the step, {o[i]:R} alone");
                }
        }
        finally { FusedAttentionKernel.SplitKeysBeforeSplitKv = first; FusedAttentionKernel.SplitKeysMinKeys = minKeys; }
    });

    /// <summary>
    /// The time of one decode step's attention (one query a head, bf16 store) with the keys spread over many groups and without, by context length: where the first begins to pay is
    /// <see cref="FusedAttentionKernel.SplitKeysMinKeys"/>. The last rows have few keys in a large store: on WebGPU the launch has groups for all of it. Lines start with [DecodeStep].
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_DecodeStep_Benchmark() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda)) throw new UnsupportedTestException("the split kernels run on WebGPU, OpenCL and CUDA");
        const int calls = 40, rounds = 4;
        bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda, first = FusedAttentionKernel.SplitKeysBeforeSplitKv;
        bool keysWere = FusedAttentionKernel.EnableSplitKeys, splitWas = FusedAttentionKernel.EnableSplitKvDecode; int minKeys = FusedAttentionKernel.SplitKeysMinKeys, minSplit = FusedAttentionKernel.SplitKvMinKeys;
        try
        {
            FusedAttentionKernel.SplitKeysMinKeys = FusedAttentionKernel.SplitKvMinKeys = 1;
            foreach (var (H, KvH, D) in new[] { (32, 8, 128), (16, 2, 256), (64, 8, 64), (12, 12, 64) })
                foreach (var (queries, keys, room) in new[] { (1, 64, 64), (1, 128, 128), (1, 256, 256), (1, 512, 512), (1, 1024, 1024), (1, 4096, 4096), (1, 100, 4096), (1, 1000, 16384), (4, 1024, 1024), (8, 1024, 1024) })
                {
                    using var fa = new FusedAttentionKernel(accelerator);
                    using var q = accelerator.Allocate1D<float>(H * queries * D); using var o = accelerator.Allocate1D<float>(H * queries * D);
                    using var k = accelerator.Allocate1D<BFloat16>(KvH * room * D); using var v = accelerator.Allocate1D<BFloat16>(KvH * room * D);
                    q.MemSetToZero(); k.MemSetToZero(); v.MemSetToZero();
                    async Task<double> Time(bool spread, bool keysFirst)
                    {
                        FusedAttentionKernel.EnableSplitKeys = FusedAttentionKernel.EnableSplitKvDecode = spread; FusedAttentionKernel.SplitKeysBeforeSplitKv = keysFirst; long before = fa.SplitKeysCalls; double best = double.MaxValue;
                        for (int r = 0; r < rounds; r++)
                        {
                            await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew();
                            for (int i = 0; i < calls; i++) fa.ForwardStrided<BFloat16>(q.View, k.View, v.View, o.View, H, KvH, queries, keys, D, true, int.MaxValue, keys - queries, 0f, room * D, null, 0, true, true, true);
                            await accelerator.SynchronizeAsync();
                            if (r > 0) best = Math.Min(best, t.Elapsed.TotalMilliseconds * 1000 / calls);   // the first round compiles
                        }
                        long ran = fa.SplitKeysCalls - before;
                        if (ran != (spread && (keysFirst || !cuda) ? rounds * calls : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {queries} queries, {keys} keys: {ran} of {rounds * calls} attentions ran on the split kernels without subgroups, spread {spread}, first {keysFirst}");
                        return best;
                    }
                    double whole = await Time(false, false), kv = cuda ? await Time(true, false) : 0, parts = await Time(true, true);
                    Console.WriteLine($"[DecodeStep] {accelerator.AcceleratorType} {H}/{KvH} heads of {D}, {queries} queries, {keys} keys in a store for {room}: {whole:F0} us in one group a query, {(cuda ? $"{kv:F0} us split-KV, " : "")}{parts:F0} us split keys ({(cuda ? kv : whole) / parts:F2}x)");
                }
        }
        finally { FusedAttentionKernel.SplitKeysBeforeSplitKv = first; FusedAttentionKernel.EnableSplitKeys = keysWere; FusedAttentionKernel.EnableSplitKvDecode = splitWas; FusedAttentionKernel.SplitKeysMinKeys = minKeys; FusedAttentionKernel.SplitKvMinKeys = minSplit; }
    });

    private static async Task AttentionAgainstFloat64(Accelerator accelerator, string which, Func<FusedAttentionKernel, long> callsOf,
        (int H, int KvH, int D, int SeqQ, int[] Lengths, int Window, int Budget, int Block, int Sinks)[] attentions, (int H, int SeqQ, int SeqKV)[] notServed)
    {
        bool enabled = FusedAttentionKernel.EnableSplitKvDecode, rowsWere = FusedAttentionKernel.EnableGroupRows, keysWere = FusedAttentionKernel.EnableSplitKeys;
        int minKeys = FusedAttentionKernel.SplitKvMinKeys, minSplitKeys = FusedAttentionKernel.SplitKeysMinKeys;
        using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(41);
        float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
        double worst = 0, worstRegister = 0; int cases = 0;
        try
        {
            foreach (var (H, KvH, D, seqQ, lengths, window, budget, block, sinks) in attentions)
                foreach (int seqKV in lengths)
                    foreach (bool low in new[] { false, true })
                    {
                        bool seqMajor = cases % 2 == 0; int maxSeq = seqKV + 3, kvOffset = seqKV - seqQ, eff = window > 0 ? window : int.MaxValue; float scale = 3f / MathF.Sqrt(D);
                        float[] q = R(H * seqQ * D), k = R(KvH * maxSeq * D), v = R(KvH * maxSeq * D);
                        if (low) { k = k.Select(x => (float)(BFloat16)x).ToArray(); v = v.Select(x => (float)(BFloat16)x).ToArray(); }
                        var list = new float[Math.Max(1, seqQ * budget)]; var keysOf = new List<int>[seqQ];
                        for (int s = 0; s < seqQ; s++)
                        {
                            int pos = kvOffset + s; keysOf[s] = new List<int>();
                            if (budget == 0) { for (int j = Math.Max(0, window > 0 ? pos - window + 1 : 0); j <= pos; j++) keysOf[s].Add(j); continue; }
                            int complete = (pos + 1) / block, need = Math.Min(budget, complete), at = 0;
                            for (int b = 0; b < budget; b++) list[s * budget + b] = 1e6f;                                     // entries past a query's own blocks are never to be read
                            for (int b = 0; b < complete && need > 0; b++) if (rnd.Next(complete - b) < need) { list[s * budget + at++] = b; need--; for (int j = 0; j < block; j++) keysOf[s].Add(b * block + j); }
                            for (int j = complete * block; j <= pos; j++) keysOf[s].Add(j);
                        }
                        int QAt(int h, int s) => (seqMajor ? s * H + h : h * seqQ + s) * D;
                        int KvAt(int h, int j) => (seqMajor ? j * KvH + h : h * maxSeq + j) * D;
                        var sink = R(Math.Max(1, sinks)).Select(x => x * 4).ToArray();
                        var want = new double[H * seqQ * D];
                        for (int h = 0; h < H; h++)
                            for (int s = 0; s < seqQ; s++)
                            {
                                var scores = keysOf[s].Select(j => { double x = 0; int a = QAt(h, s), b = KvAt(h / (H / KvH), j); for (int d = 0; d < D; d++) x += (double)q[a + d] * k[b + d]; return x * scale; }).ToArray();
                                double max = scores.Max(); if (sinks > 0) max = Math.Max(max, sink[h]);
                                double sum = scores.Sum(x => Math.Exp(x - max)) + (sinks > 0 ? Math.Exp(sink[h] - max) : 0);
                                for (int i = 0; i < scores.Length; i++) { double w = Math.Exp(scores[i] - max) / sum; int b = KvAt(h / (H / KvH), keysOf[s][i]), o = QAt(h, s); for (int d = 0; d < D; d++) want[o + d] += w * v[b + d]; }
                            }
                        using var qb = accelerator.Allocate1D(q); using var lb = accelerator.Allocate1D(list); using var ob = accelerator.Allocate1D<float>(H * seqQ * D);
                        using var kf = accelerator.Allocate1D(k); using var vf = accelerator.Allocate1D(v);
                        using var kl = accelerator.Allocate1D(k.Select(x => (BFloat16)x).ToArray()); using var vl = accelerator.Allocate1D(v.Select(x => (BFloat16)x).ToArray());
                        using var sb = accelerator.Allocate1D(sink); ArrayView1D<float, Stride1D.Dense>? sv = sinks > 0 ? sb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                        async Task<double> Error(bool split)
                        {
                            FusedAttentionKernel.EnableSplitKvDecode = FusedAttentionKernel.EnableGroupRows = split; FusedAttentionKernel.EnableSplitKeys = split && which == "keys"; FusedAttentionKernel.SplitKvMinKeys = FusedAttentionKernel.SplitKeysMinKeys = 1;
                            long before = callsOf(fa); ArrayView1D<float, Stride1D.Dense>? l = budget > 0 ? lb.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                            ob.MemSetToZero();
                            if (low) fa.ForwardStrided<BFloat16>(qb.View, kl.View, vl.View, ob.View, H, KvH, seqQ, seqKV, D, true, eff, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor, l, budget, block);
                            else fa.ForwardStrided<float>(qb.View, kf.View, vf.View, ob.View, H, KvH, seqQ, seqKV, D, true, eff, kvOffset, scale, maxSeq * D, sv, sinks, seqMajor, seqMajor, seqMajor, l, budget, block);
                            await accelerator.SynchronizeAsync();
                            if (callsOf(fa) - before != (split ? 1 : 0)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, budget {budget}: the {which} kernels ran {callsOf(fa) - before} times with the switch {(split ? "on" : "off")}");
                            var got = await ob.View.CopyToHostAsync(); double e = 0;
                            for (int row = 0; row < H * seqQ; row++)
                            {
                                double num = 0, den = 0; for (int d = row * D; d < (row + 1) * D; d++) { num += (got[d] - want[d]) * (got[d] - want[d]); den += want[d] * want[d]; }
                                double x = Math.Sqrt(num / den); e = Math.Max(e, double.IsNaN(x) ? double.PositiveInfinity : x);
                            }
                            return e;
                        }
                        double mine = await Error(true), register = await Error(false);
                        worst = Math.Max(worst, mine); worstRegister = Math.Max(worstRegister, register); cases++;
                        if (!(mine < 2e-6)) throw new Exception($"{H}/{KvH} heads of {D}, {seqQ} queries over {seqKV} keys, window {window}, budget {budget} of {block}, {(low ? "bf16" : "fp32")}: {mine:E2} from float64 (the register kernel: {register:E2})");
                    }
            FusedAttentionKernel.EnableSplitKvDecode = FusedAttentionKernel.EnableGroupRows = true; FusedAttentionKernel.EnableSplitKeys = which == "keys"; FusedAttentionKernel.SplitKvMinKeys = minKeys; FusedAttentionKernel.SplitKeysMinKeys = minSplitKeys;
            long calls = callsOf(fa);
            using (var qf = accelerator.Allocate1D(R(16 * 8 * 256))) using (var kf = accelerator.Allocate1D(R(600 * 256))) using (var vf = accelerator.Allocate1D(R(600 * 256))) using (var o = accelerator.Allocate1D<float>(16 * 40 * 256))
                foreach (var (H, seqQ, seqKV) in notServed)
                    fa.ForwardStrided<float>(qf.View, kf.View, vf.View, o.View, H, 1, seqQ, seqKV, 256, true, int.MaxValue, seqKV - seqQ, 0f, 600 * 256, null, 0, true, true, true);
            await accelerator.SynchronizeAsync();
            if (callsOf(fa) != calls) throw new Exception($"{callsOf(fa) - calls} attentions the {which} kernels cannot serve ran on them");
        }
        finally
        {
            FusedAttentionKernel.EnableSplitKvDecode = enabled; FusedAttentionKernel.EnableGroupRows = rowsWere; FusedAttentionKernel.EnableSplitKeys = keysWere;
            FusedAttentionKernel.SplitKvMinKeys = minKeys; FusedAttentionKernel.SplitKeysMinKeys = minSplitKeys;
        }
        Console.WriteLine($"[SplitKv] {cases} attentions, largest difference to float64: {which} {worst:E1}, register {worstRegister:E1}");
    }
}
