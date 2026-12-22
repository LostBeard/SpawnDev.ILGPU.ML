using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Qwen4 (GGUF arch qwen4exp) on the tiny synthetic model test-models/qwen4exp-tiny.gguf: real structure (4 hyper-
    // connection streams, Gated DeltaNet blocks with the sigmoid gate and merged projections, a gated full-attention
    // block, PLE n-gram hash on block 1, 8 experts top 2 + shared expert), toy sizes, IQ4_NL / Q8_0 / Q4_K / F32 weights.
    // The expected values come from the numpy reference (tools/qwen4exp-ref/make_synthetic_gguf.py, seeded), which
    // matches llama.cpp to 0.0003 in log-probability on an F32 cut of the real 35B model; llama.cpp also loads this
    // very file and agrees to 0.003 (its CPU path quantizes activations).

    private async Task<(byte[] Gguf, JsonElement Expected)> LoadQwen4Tiny()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var gguf = await http.GetByteArrayAsync("test-models/qwen4exp-tiny.gguf");
        var json = await http.GetStringAsync("test-models/qwen4exp-tiny.expected.json");
        return (gguf, JsonDocument.Parse(json).RootElement);
    }

    private static float[][] Qwen4Logits(JsonElement expected)
        => expected.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();

    /// <summary>Logits within tolerance of the reference at every vocabulary entry, and the same top token wherever the
    /// reference's own margin is clear. Returns the largest absolute error.</summary>
    private static float Qwen4CompareLogits(string what, int pos, ReadOnlySpan<float> got, float[] want, float top1Margin)
    {
        float worst = 0f; int argGot = 0, argWant = 0;
        for (int v = 0; v < want.Length; v++)
        {
            float err = MathF.Abs(got[v] - want[v]);
            if (float.IsNaN(got[v]) || err > 1e-4f + 1e-4f * MathF.Abs(want[v]))   // measured 2e-6 on CPU and CUDA
                throw new Exception($"[qwen4exp {what}] position {pos}, token {v}: logit {got[v]:G7}, the reference gives {want[v]:G7}");
            worst = MathF.Max(worst, err);
            if (got[v] > got[argGot]) argGot = v;
            if (want[v] > want[argWant]) argWant = v;
        }
        if (top1Margin > 0.02f && argGot != argWant)
            throw new Exception($"[qwen4exp {what}] position {pos}: top token {argGot}, the reference gives {argWant} (margin {top1Margin:G3})");
        return worst;
    }

    /// <summary>One prefill pass over the 12-token prompt (an EOS inside the n-gram window): the logits of every position
    /// match the numpy reference.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_TinyModel_PrefillMatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        var margins = expected.GetProperty("top1_margin").EnumerateArray().Select(m => m.GetSingle()).ToArray();
        int vocab = want[0].Length, T = tokens.Length;

        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        // the expert routing and the PLE row lookup both follow the token: no capture may record this graph
        string dispatched = string.Join(",", session.DataDispatchedOperatorTypes);
        if (dispatched != "MoE,PLEEmbed") throw new Exception($"DataDispatchedOperatorTypes = '{dispatched}', expected 'MoE,PLEEmbed'");
        using var ids = accelerator.Allocate1D(tokens);
        var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, T }, "input_ids") });
        var logitsT = outputs.TryGetValue("logits", out var lt) ? lt : outputs.Values.First();
        using var read = accelerator.Allocate1D<float>(T * vocab);
        await read.View.CopyFromAsync(logitsT.Data.SubView(0, T * vocab));
        await accelerator.SynchronizeAsync();
        var got = await read.CopyToHostAsync<float>(0, T * vocab);

        float worst = 0f;
        for (int pos = 0; pos < T; pos++)
            worst = MathF.Max(worst, Qwen4CompareLogits("prefill", pos, got.AsSpan(pos * vocab, vocab), want[pos], margins[pos]));
        Console.WriteLine($"[qwen4exp prefill] {T} positions x {vocab} logits match the reference, largest error {worst:G3}");
    });

    /// <summary>The decode cache as production sizes it (<see cref="GGUF.GGUFGraphBuilder.GetKvCacheGeometry"/>). F32: these tests compare
    /// with the reference at 1e-4; the default bf16 store rounds every K and V by up to 0.4%.</summary>
    private static Kernels.GGUFDecodeKVCache Qwen4KvCache(Accelerator accelerator, byte[] bytes, int maxSeq)
    {
        var (kv, hd) = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(SpawnDev.ILGPU.ML.GGUF.GGUFParser.Parse(bytes));
        return new Kernels.GGUFDecodeKVCache(accelerator, kv, hd, maxSeqLen: maxSeq, precision: Kernels.KVCachePrecision.F32);
    }

    /// <summary>
    /// The decode cache holds K/V for the attention blocks only: the tiny model has 3 Gated DeltaNet blocks and 1 attention block (1 KV
    /// head x 32), so 64 tokens cost one block's K and V. Asking for a DeltaNet block's store throws, and an MTP block is not counted.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_KvCache_OnlyAttentionBlocksTakeMemory() => await RunTest(async accelerator =>
    {
        var (bytes, _) = await LoadQwen4Tiny();
        var model = SpawnDev.ILGPU.ML.GGUF.GGUFParser.Parse(bytes);
        var (kv, hd) = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(model);
        if (string.Join(",", kv) != "0,0,0,1" || hd[3] != 32) throw new Exception($"KV heads [{string.Join(",", kv)}], head dims [{string.Join(",", hd)}]: expected heads 0,0,0,1 and head dim 32 on block 3");

        using var cache = Qwen4KvCache(accelerator, bytes, 64);
        const long want = 2L * 64 * 1 * 32 * sizeof(float);
        if (cache.DeviceBytes != want) throw new Exception($"the cache holds {cache.DeviceBytes} bytes, one attention block needs {want}");
        cache.StoreK(3, "k3");
        bool threw = false;
        try { cache.StoreK(0, "k0"); } catch (InvalidOperationException) { threw = true; }
        if (!threw) throw new Exception("StoreK of a Gated DeltaNet block returned a store");

        model.Metadata["qwen4exp.nextn_predict_layers"] = 1u;   // the real file counts its MTP block in block_count
        int trunk = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(model).KvHeads.Length;
        if (trunk != 3) throw new Exception($"with one MTP block of 4 the cache covers {trunk} blocks, expected 3");
    });

    private static async Task<float[]> Qwen4DecodeStep(Accelerator accelerator, InferenceSession session, float[] tokens, int vocab)
    {
        using var ids = accelerator.Allocate1D(tokens);
        var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids") });
        var t = o.TryGetValue("logits", out var l) ? l : o.Values.First();
        int n = tokens.Length * vocab;
        using var read = accelerator.Allocate1D<float>(n);
        await read.View.CopyFromAsync(t.Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        return await read.CopyToHostAsync<float>(0, n);
    }

    /// <summary>
    /// Incremental decode equals the reference at every position, three ways: every token fed one at a time; a prefill
    /// of 5 then single tokens (the conv histories, the scan state, the PLE 9-row history and the 2-token hash memory
    /// cross the prefill/decode boundary; token 4 is the EOS, so the first decoded tokens hash across it); and the same
    /// prompt again on the same session after a reset (nothing of the first pass may survive).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_TinyModel_DecodeMatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        var margins = expected.GetProperty("top1_margin").EnumerateArray().Select(m => m.GetSingle()).ToArray();
        int vocab = want[0].Length, T = tokens.Length;

        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var kv = Qwen4KvCache(accelerator, bytes, 64);
        session.EnableGGUFDecode(kv);
        try
        {
            float worst = 0f;
            foreach (var (what, prefill) in new[] { ("token by token", 1), ("prefill 5 + decode", 5), ("again after reset", 3) })
            {
                session.ResetGGUFDecode();
                var first = await Qwen4DecodeStep(accelerator, session, tokens[..prefill], vocab);
                for (int pos = 0; pos < prefill; pos++)
                    worst = MathF.Max(worst, Qwen4CompareLogits(what, pos, first.AsSpan(pos * vocab, vocab), want[pos], margins[pos]));
                for (int pos = prefill; pos < T; pos++)
                {
                    var step = await Qwen4DecodeStep(accelerator, session, new[] { tokens[pos] }, vocab);
                    worst = MathF.Max(worst, Qwen4CompareLogits(what, pos, step, want[pos], margins[pos]));
                }
            }
            Console.WriteLine($"[qwen4exp decode] 3 passes x {T} positions match the reference, largest error {worst:G3}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// The recurrent state describes ONE cursor. Running a step twice at the same cursor without a restore must be
    /// visible (else the snapshot would be untested), and with CreateSnapshot / RestoreSnapshot the second run must
    /// reproduce the first: the contract WebGPU decode capture and KV-prefix reuse rely on.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_TinyModel_StateSnapshotRestoresTheCursor() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        int vocab = want[0].Length;
        const int P = 6;

        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var kv = Qwen4KvCache(accelerator, bytes, 64);
        session.EnableGGUFDecode(kv);
        try
        {
            await Qwen4DecodeStep(accelerator, session, tokens[..P], vocab);
            var state = session.RecurrentState ?? throw new Exception("no RecurrentStateCache for a Gated DeltaNet model");
            if (state.StatePos != P) throw new Exception($"StatePos {state.StatePos} after a prefill of {P}");
            using var snap = state.CreateSnapshot();
            await accelerator.SynchronizeAsync();

            var a = await Qwen4DecodeStep(accelerator, session, new[] { tokens[P] }, vocab);
            Qwen4CompareLogits("first run at the cursor", P, a, want[P], 0f);
            if (state.StatePos != P + 1) throw new Exception($"StatePos {state.StatePos} after one step at {P}");

            // the same cursor again WITHOUT a restore: the state has moved on, so the logits must differ
            session.SetGGUFDecodePastLen(P);
            var b = await Qwen4DecodeStep(accelerator, session, new[] { tokens[P] }, vocab);
            float moved = 0f;
            for (int v = 0; v < vocab; v++) moved = MathF.Max(moved, MathF.Abs(b[v] - want[P][v]));
            if (moved < 1e-3f) throw new Exception($"re-running cursor {P} without a restore changed nothing ({moved:G3}): the state is not being carried");

            // with the snapshot restored it reproduces the reference
            state.RestoreSnapshot(snap);
            await accelerator.SynchronizeAsync();
            if (state.StatePos != P) throw new Exception($"StatePos {state.StatePos} after the restore");
            session.SetGGUFDecodePastLen(P);
            var c = await Qwen4DecodeStep(accelerator, session, new[] { tokens[P] }, vocab);
            float err = Qwen4CompareLogits("after the restore", P, c, want[P], 0f);
            Console.WriteLine($"[qwen4exp state] unrestored re-run differs by {moved:G3}; restored re-run matches (error {err:G3})");
        }
        finally { session.DisableGGUFDecode(); }
    });
}
