using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Attention over a list of key blocks (Qwen4's sparse attention): FusedAttentionKernel.KeyList.cs.

    /// <summary>Runs <paramref name="body"/> on each kernel this device can take for these heads: the default one, without shuffles, a thread a query, and with
    /// <paramref name="split"/> the one that spreads a few queries' keys over many groups (CUDA; at any length here), with <paramref name="keys"/> its counterpart without subgroups.</summary>
    private static async Task OnEachAttentionKernel(Func<string, Task> body, bool split = false, bool rows = false, bool keys = false)
    {
        int minKeys = FusedAttentionKernel.SplitKvMinKeys, minQueries = FusedAttentionKernel.GroupRowsMinQueries, minRows = FusedAttentionKernel.GroupRowsMinRows, minSplitKeys = FusedAttentionKernel.SplitKeysMinKeys;
        bool splitKeys = FusedAttentionKernel.EnableSplitKeys;
        bool reg = FusedAttentionKernel.EnableRegisterAttention, lanes = FusedAttentionKernel.EnableLaneSplitAttention, splitKv = FusedAttentionKernel.EnableSplitKvDecode, groupRows = FusedAttentionKernel.EnableGroupRows;
        try
        {
            FusedAttentionKernel.EnableGroupRows = FusedAttentionKernel.EnableSplitKeys = false;
            if (split) { FusedAttentionKernel.EnableSplitKvDecode = true; FusedAttentionKernel.SplitKvMinKeys = 1; await body("split"); }
            FusedAttentionKernel.EnableSplitKvDecode = false;   // its sums run in another order: not the dense counterpart of any of these
            if (rows) { FusedAttentionKernel.EnableGroupRows = true; FusedAttentionKernel.GroupRowsMinQueries = FusedAttentionKernel.GroupRowsMinRows = 1; await body("rows"); FusedAttentionKernel.EnableGroupRows = false; }
            if (keys) { FusedAttentionKernel.EnableSplitKeys = true; FusedAttentionKernel.SplitKeysMinKeys = 1; await body("keys"); FusedAttentionKernel.EnableSplitKeys = false; }
            await body("default");
            FusedAttentionKernel.EnableRegisterAttention = false; await body("no shuffles");
            FusedAttentionKernel.EnableLaneSplitAttention = false; await body("a thread a query");
        }
        finally { FusedAttentionKernel.EnableSplitKeys = splitKeys; FusedAttentionKernel.SplitKeysMinKeys = minSplitKeys; FusedAttentionKernel.EnableRegisterAttention = reg; FusedAttentionKernel.EnableLaneSplitAttention = lanes; FusedAttentionKernel.EnableSplitKvDecode = splitKv; FusedAttentionKernel.SplitKvMinKeys = minKeys; FusedAttentionKernel.EnableGroupRows = groupRows; FusedAttentionKernel.GroupRowsMinQueries = minQueries; FusedAttentionKernel.GroupRowsMinRows = minRows; }
    }

    /// <summary>One attention step over given lists against numpy (test-models/qsa-attention, float64): every tail length, fewer blocks than the budget, exactly the budget, more.
    /// A query a dispatch as in decode, then all positions in one as in a prompt, with fp32 (both load widths) and bf16 keys and values, and through the operator.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_KeyList_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory (and does not run Qwen4)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var info = JsonDocument.Parse(await http.GetStringAsync("test-models/qsa-attention.json")).RootElement;
        var bin = await http.GetByteArrayAsync("test-models/qsa-attention.bin");
        int block = info.GetProperty("block").GetInt32(), budget = info.GetProperty("budget").GetInt32();
        float scale = info.GetProperty("scale").GetSingle();
        int[] positions = info.GetProperty("positions").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        int[][] lists = info.GetProperty("lists").EnumerateArray().Select(r => r.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToArray();
        (float[] Values, int[] Shape) Load(string name)
        {
            var a = info.GetProperty("arrays").GetProperty(name);
            int at = a.GetProperty("offset").GetInt32(); float by = a.GetProperty("divide_by").GetSingle();
            var shape = a.GetProperty("shape").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var v = new float[shape.Aggregate(1, (x, y) => x * y)];
            bool i8 = a.GetProperty("type").GetString() == "i8";
            for (int i = 0; i < v.Length; i++) v[i] = i8 ? (sbyte)bin[at + i] / by : BitConverter.ToSingle(bin, at + i * 4);
            return (v, shape);
        }
        var (q, qs) = Load("q"); var (k, ks) = Load("k"); var (v, _) = Load("v"); var (want, _) = Load("out");
        int H = qs[1], D = qs[2], T = ks[0], KvH = ks[1], row = H * D;

        // Entries past a query's own blocks are never to be read: a block far outside the store
        const float NotRead = 1e6f;
        float[] ListOf(int i) { int n = Math.Min(budget, (positions[i] + 1) / block); return lists[i].Select((b, j) => j < n ? b : NotRead).ToArray(); }

        // All positions in one step: the rows the fixture does not have ask with zeros and attend to their first blocks
        var qAll = new float[T * row]; var listAll = new float[T * budget];
        for (int p = 0; p < T; p++)
        {
            int i = Array.IndexOf(positions, p), n = Math.Min(budget, (p + 1) / block);
            for (int j = 0; j < budget; j++) listAll[p * budget + j] = i >= 0 ? ListOf(i)[j] : j < n ? j : NotRead;
            if (i >= 0) Array.Copy(q, i * row, qAll, p * row, row);
        }

        using var fa = new FusedAttentionKernel(accelerator);
        using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v);
        // the same store 4 bytes further: not on a 16-byte boundary, so the 32-bit loads take it
        using var kOdd = accelerator.Allocate1D(new float[1].Concat(k).ToArray()); using var vOdd = accelerator.Allocate1D(new float[1].Concat(v).ToArray());
        using var kLow = accelerator.Allocate1D(k.Select(x => (BFloat16)x).ToArray()); using var vLow = accelerator.Allocate1D(v.Select(x => (BFloat16)x).ToArray());
        using var qb = accelerator.Allocate1D(q); using var qAllB = accelerator.Allocate1D(qAll); using var listAllB = accelerator.Allocate1D(listAll);
        using var outAll = accelerator.Allocate1D<float>(T * row); using var outOne = accelerator.Allocate1D<float>(row);
        var lines = new List<string>(); double worst = 0; long splitWas = 0, keysWas = 0;

        double Error(float[] got, int at, int i)
        {
            double num = 0, den = 0;
            for (int c = 0; c < row; c++) { double d = got[at + c] - (double)want[i * row + c]; num += d * d; den += (double)want[i * row + c] * want[i * row + c]; }
            double e = Math.Sqrt(num / den);
            return double.IsNaN(e) ? double.PositiveInfinity : e;
        }

        await OnEachAttentionKernel(async kernels =>
        {
            foreach (var store in new[] { "f32", "f32 off by 4 bytes", "bf16" })
            {
                void Run(ArrayView1D<float, Stride1D.Dense> qv, ArrayView1D<float, Stride1D.Dense> o, ArrayView1D<float, Stride1D.Dense> list, int seqQ, int seqKV, int kvOffset)
                {
                    if (store == "bf16") fa.ForwardStrided<BFloat16>(qv, kLow.View, vLow.View, o, H, KvH, seqQ, seqKV, D, true, int.MaxValue, kvOffset, scale, T * D, null, 0, true, true, true, list, budget, block);
                    else
                    {
                        var (kv, vv) = store == "f32" ? (kb.View, vb.View) : (kOdd.View.SubView(1, k.Length), vOdd.View.SubView(1, v.Length));
                        fa.ForwardStrided<float>(qv, kv, vv, o, H, KvH, seqQ, seqKV, D, true, int.MaxValue, kvOffset, scale, T * D, null, 0, true, true, true, list, budget, block);
                    }
                }
                double one = 0, all = 0;
                for (int i = 0; i < positions.Length; i++)
                {
                    using var list = accelerator.Allocate1D(ListOf(i));
                    Run(qb.View.SubView(i * row, row), outOne.View, list.View, 1, positions[i] + 1, positions[i]);
                    await accelerator.SynchronizeAsync();
                    one = Math.Max(one, Error(await outOne.CopyToHostAsync<float>(0, row), 0, i));
                }
                Run(qAllB.View, outAll.View, listAllB.View, T, T, 0);
                await accelerator.SynchronizeAsync();
                var got = await outAll.CopyToHostAsync<float>(0, T * row);
                for (int i = 0; i < positions.Length; i++) all = Math.Max(all, Error(got, positions[i] * row, i));
                worst = Math.Max(worst, Math.Max(one, all));
                if (kernels == "split" && fa.SplitKvCalls != (splitWas += positions.Length)) throw new Exception($"{fa.SplitKvCalls} of {splitWas} single queries ran on the split kernels");
                if (kernels == "keys" && fa.SplitKeysCalls != (keysWas += store == "f32 off by 4 bytes" ? 0 : positions.Length)) throw new Exception($"{store}: {fa.SplitKeysCalls} of {keysWas} single queries ran on the split kernels without subgroups");
                lines.Add($"{(kernels is "split" or "keys" ? kernels + ", then " : "")}{fa.LastListedKernel} {store}: {one:E1} / {all:E1}");
            }
        }, split: accelerator.AcceleratorType == AcceleratorType.Cuda, rows: accelerator.AcceleratorType == AcceleratorType.Cuda, keys: accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda);

        // Through the operator, as the graph runs it: once on the cache's store, once without a cache
        using (var registry = new OperatorRegistry(accelerator))
        {
            var op = registry.Resolve("FusedAttention"); var pool = new BufferPool(accelerator);
            foreach (bool cached in new[] { true, false })
            {
                var attrs = new Dictionary<string, object>
                {
                    ["n_heads"] = H, ["n_kv_heads"] = KvH, ["head_dim"] = D, ["causal"] = 1, ["scale"] = scale, ["kv_offset"] = 0,
                    ["seq_major_out"] = 1, ["seq_major_q"] = 1, ["seq_major_kv"] = 1, ["key_block_size"] = block,
                };
                if (cached) attrs["kv_seq_len"] = T;
                outAll.MemSetToZero();
                op.Execute(new OnnxOpContext
                {
                    Inputs = new[] { new Tensor(qAllB.View, new[] { 1, T, H, D }), new Tensor(kb.View, new[] { 1, T, KvH, D }), new Tensor(vb.View, new[] { 1, T, KvH, D }), null!, new Tensor(listAllB.View, new[] { T, budget }) },
                    Outputs = new[] { new Tensor(outAll.View, new[] { 1, T, H, D }) },
                    Attributes = attrs, Pool = pool, InputNames = new[] { "q", "k", "v", "", "key_blocks" },
                });
                await accelerator.SynchronizeAsync();
                var got = await outAll.CopyToHostAsync<float>(0, T * row);
                double e = 0; for (int i = 0; i < positions.Length; i++) e = Math.Max(e, Error(got, positions[i] * row, i));
                worst = Math.Max(worst, e); lines.Add($"operator{(cached ? " on the store" : "")}: {e:E1}");
            }
            // While every query has all its blocks the list is not written, so it must not be read: up to 19 tokens with 4 blocks of 4; from 20 on it is
            using var junk = accelerator.Allocate1D(Enumerable.Repeat(float.NaN, T * budget).ToArray()); using var plain = accelerator.Allocate1D<float>(row);
            foreach (int length in new[] { 1, 16, 19, 20 })
            {
                async Task<float[]> Last(Tensor? list)
                {
                    var attrs = new Dictionary<string, object>
                    {
                        ["n_heads"] = H, ["n_kv_heads"] = KvH, ["head_dim"] = D, ["causal"] = 1, ["scale"] = scale, ["kv_offset"] = length - 1, ["kv_seq_len"] = length,
                        ["seq_major_out"] = 1, ["seq_major_q"] = 1, ["seq_major_kv"] = 1, ["key_block_size"] = block,
                    };
                    op.Execute(new OnnxOpContext
                    {
                        Inputs = list == null ? new[] { new Tensor(qb.View.SubView(0, row), new[] { 1, 1, H, D }), new Tensor(kb.View, new[] { 1, T, KvH, D }), new Tensor(vb.View, new[] { 1, T, KvH, D }) }
                            : new[] { new Tensor(qb.View.SubView(0, row), new[] { 1, 1, H, D }), new Tensor(kb.View, new[] { 1, T, KvH, D }), new Tensor(vb.View, new[] { 1, T, KvH, D }), null!, list },
                        Outputs = new[] { new Tensor(plain.View, new[] { 1, 1, H, D }) }, Attributes = attrs, Pool = pool, InputNames = list == null ? new[] { "q", "k", "v" } : new[] { "q", "k", "v", "", "key_blocks" },
                    });
                    await accelerator.SynchronizeAsync();
                    return await plain.CopyToHostAsync<float>(0, row);
                }
                var dense = await Last(null);
                if (length < 20)
                {
                    var unread = await Last(new Tensor(junk.View.SubView(0, budget), new[] { 1, budget }));
                    if (!dense.AsSpan().SequenceEqual(unread)) throw new Exception($"{length} tokens have at most {budget} blocks, but the list was read");
                }
                else
                {
                    using var some = accelerator.Allocate1D(new float[] { 1, 2, 3, 4 });   // block 0 left out
                    var chosen = await Last(new Tensor(some.View, new[] { 1, budget }));
                    if (dense.AsSpan().SequenceEqual(chosen)) throw new Exception($"{length} tokens have more than {budget} blocks, but the list was not read");
                }
            }
        }
        var text = $"[KeyList] {accelerator.AcceleratorType}: one query / all positions, difference to float64: {string.Join(", ", lines.Distinct())}";
        Console.WriteLine(text);
        if (!(worst < 2e-6)) throw new Exception(text);   // the limit of FusedAttention_WideHeads: fp32 sums against float64
    });

    /// <summary>With every block listed the keys come in the dense order: the same bits as dense attention on the same kernel, up to the last length where Qwen4 attends
    /// everything (2,051 = 512 blocks and a tail of 3), for grouped heads, both layouts and sinks.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task FusedAttention_KeyList_AllBlocks_GivesTheDenseBits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory (and does not run Qwen4)");
        using var fa = new FusedAttentionKernel(accelerator);
        var rng = new Random(31);
        float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
        var ran = new HashSet<string>(); int compared = 0;
        await OnEachAttentionKernel(async kernels =>
        {
            foreach (var (H, KvH, D, seqKV, seqQ, budget, seqMajor, sinks) in new[]
            {
                (4, 2, 256, 35, 35, 8, true, 0), (4, 2, 256, 35, 35, 8, false, 4), (6, 2, 128, 34, 5, 8, false, 0), (4, 4, 64, 20, 7, 16, true, 0), (16, 2, 256, 2051, 3, 512, true, 0),
            })
            {
                const int block = 4;
                int maxSeq = seqKV + 5, kvOffset = seqKV - seqQ;
                var list = new float[seqQ * budget];
                for (int s = 0; s < seqQ; s++) for (int b = 0; b < budget; b++) list[s * budget + b] = b < (kvOffset + s + 1) / block ? b : 1e6f;
                using var q = accelerator.Allocate1D(R(H * seqQ * D)); using var k = accelerator.Allocate1D(R(KvH * maxSeq * D)); using var v = accelerator.Allocate1D(R(KvH * maxSeq * D));
                using var l = accelerator.Allocate1D(list); using var sink = accelerator.Allocate1D(R(Math.Max(1, sinks)));
                using var dense = accelerator.Allocate1D<float>(H * seqQ * D); using var listed = accelerator.Allocate1D<float>(H * seqQ * D);
                ArrayView1D<float, Stride1D.Dense>? sinkView = sinks > 0 ? sink.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                long start = fa.SplitKeysCalls;
                fa.ForwardStrided<float>(q.View, k.View, v.View, dense.View, H, KvH, seqQ, seqKV, D, true, int.MaxValue, kvOffset, 0f, maxSeq * D, sinkView, sinks, seqMajor, seqMajor, seqMajor);
                long denseRan = fa.SplitKeysCalls - start;
                fa.ForwardStrided<float>(q.View, k.View, v.View, listed.View, H, KvH, seqQ, seqKV, D, true, int.MaxValue, kvOffset, 0f, maxSeq * D, sinkView, sinks, seqMajor, seqMajor, seqMajor, l.View, budget, block);
                if (fa.SplitKeysCalls - start != 2 * denseRan) throw new Exception($"{kernels}, {H} / {KvH} heads of {D}, {seqQ} queries: dense and listed attention ran on different kernels, so their bits cannot be compared");
                await accelerator.SynchronizeAsync();
                var a = await dense.View.CopyToHostAsync(); var b2 = await listed.View.CopyToHostAsync();
                if (a.All(x => x == 0f)) throw new Exception($"{kernels}, {H} heads of {D}: dense attention gave only zeros");
                for (int i = 0; i < a.Length; i++)
                    if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b2[i]))
                        throw new Exception($"{fa.LastListedKernel}, {H} / {KvH} heads of {D}, {seqQ} queries over {seqKV} keys: value {i} is {b2[i]:R} with every block listed and {a[i]:R} dense");
                ran.Add(fa.LastListedKernel!); compared += a.Length;
            }
        }, rows: accelerator.AcceleratorType == AcceleratorType.Cuda, keys: accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda);
        // Nonsense in the list (a NaN upstream) may give a wrong answer, but never reads outside the store: every kernel runs on it, then the device still works
        await OnEachAttentionKernel(async kernels =>
        {
            const int H = 2, D = 256, T = 40, budget = 3, block = 4;
            using var q = accelerator.Allocate1D(R(H * T * D)); using var k = accelerator.Allocate1D(R(H * T * D)); using var v = accelerator.Allocate1D(R(H * T * D)); using var o = accelerator.Allocate1D<float>(H * T * D);
            using var bad = accelerator.Allocate1D(Enumerable.Range(0, T * budget).Select(i => (i % 4) switch { 0 => float.NaN, 1 => -1e8f, 2 => 1e30f, _ => float.NegativeInfinity }).ToArray());
            void Run(ArrayView1D<float, Stride1D.Dense>? list) => fa.ForwardStrided<float>(q.View, k.View, v.View, o.View, H, H, T, T, D, true, int.MaxValue, 0, 0f, T * D, null, 0, true, true, true, list, budget, block);
            Run(null); await accelerator.SynchronizeAsync(); var before = await o.View.CopyToHostAsync();
            Run(bad.View); await accelerator.SynchronizeAsync();
            long few = fa.SplitKeysCalls;
            fa.ForwardStrided<float>(q.View, k.View, v.View, o.View, H, H, 2, T, D, true, int.MaxValue, T - 2, 0f, T * D, null, 0, true, true, true, bad.View, budget, block);   // a decode step's few queries
            await accelerator.SynchronizeAsync();
            if (fa.SplitKeysCalls - few != (kernels == "keys" ? 1 : 0)) throw new Exception($"{kernels}: two queries over a nonsense list ran {fa.SplitKeysCalls - few} times on the split kernels without subgroups");
            Run(null); await accelerator.SynchronizeAsync(); var after = await o.View.CopyToHostAsync();
            if (!before.AsSpan().SequenceEqual(after)) throw new Exception($"{kernels}: dense attention differs after a run over a nonsense list");
        }, rows: accelerator.AcceleratorType == AcceleratorType.Cuda, keys: accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda);
        // A list the kernel cannot honour is refused, not attended some other way
        using var small = accelerator.Allocate1D<float>(64 * 4);
        foreach (var (causal, budget, block, why) in new[] { (false, 2, 4, "not causal"), (true, 2, 3, "a block size of 3"), (true, 9, 4, "a list too short"), (true, 0, 4, "a budget of 0") })
        {
            bool refused = false;
            try { fa.ForwardStrided<float>(small.View, small.View, small.View, small.View, 1, 1, 1, 4, 64, causal, int.MaxValue, 3, 0f, 256, null, 0, true, true, true, small.View.SubView(0, 8), budget, block); }
            catch (ArgumentException) { refused = true; }
            if (!refused) throw new Exception($"a key list with {why} was not refused");
        }
        Console.WriteLine($"[KeyList] {accelerator.AcceleratorType}: every block listed: the dense bits in {compared} values on {string.Join(", ", ran)}");
    });
}
