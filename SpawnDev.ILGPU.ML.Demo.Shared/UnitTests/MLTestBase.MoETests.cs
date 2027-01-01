using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Mixture-of-Experts (gpt-oss / OpenAI-MoE) operator tests. The reference is a self-contained CPU port of
/// llama.cpp build_moe_ffn for the gpt-oss config (SOFTMAX_WEIGHT gating, top-k, per-expert gate/up/down +
/// biases, SwiGLU-OAI alpha=1.702/limit=7), matched against MoEOperator on the GPU (fp32 experts isolate the
/// routing + activation logic from quantized weight decode, which is covered by the FusedDequant MXFP4 tests).
/// </summary>
public abstract partial class MLTestBase
{
    /// <summary>
    /// Attention sinks (gpt-oss): a per-head learned logit joins the softmax denominator (its value is 0).
    /// FusedAttentionKernel with sinks vs a CPU softmax-with-sink reference. Also implicitly proves the
    /// no-sinks path is unchanged (sinkCount=0 leaves the kernel identical).
    /// </summary>
    [TestMethod]
    public Task Attention_Sinks_MatchesCpuReference() => RunTest(async accelerator =>
    {
        int nHeads = 2, seqQ = 2, seqKV = 3, D = 4;
        float scale = 1f / MathF.Sqrt(D);
        var rng = new Random(83);
        float R() => (float)(rng.NextDouble() * 2 - 1);
        var Q = new float[nHeads * seqQ * D];
        var K = new float[nHeads * seqKV * D];
        var V = new float[nHeads * seqKV * D];
        var sinks = new float[nHeads];
        foreach (var a in new[] { Q, K, V, sinks }) for (int i = 0; i < a.Length; i++) a[i] = R();

        // CPU reference: bidirectional (no mask), sink in the softmax max + denominator, 0 value contribution.
        var expected = new float[nHeads * seqQ * D];
        for (int h = 0; h < nHeads; h++)
            for (int q = 0; q < seqQ; q++)
            {
                var sc = new float[seqKV];
                float m = sinks[h];
                for (int kv = 0; kv < seqKV; kv++)
                {
                    float dot = 0f;
                    for (int dd = 0; dd < D; dd++) dot += Q[(h * seqQ + q) * D + dd] * K[(h * seqKV + kv) * D + dd];
                    sc[kv] = dot * scale; m = MathF.Max(m, sc[kv]);
                }
                float denom = MathF.Exp(sinks[h] - m);
                for (int kv = 0; kv < seqKV; kv++) denom += MathF.Exp(sc[kv] - m);
                for (int dd = 0; dd < D; dd++)
                {
                    float acc = 0f;
                    for (int kv = 0; kv < seqKV; kv++) acc += MathF.Exp(sc[kv] - m) * V[(h * seqKV + kv) * D + dd];
                    expected[(h * seqQ + q) * D + dd] = acc / denom;
                }
            }

        using var qb = accelerator.Allocate1D(Q);
        using var kb = accelerator.Allocate1D(K);
        using var vb = accelerator.Allocate1D(V);
        using var sb = accelerator.Allocate1D(sinks);
        using var ob = accelerator.Allocate1D<float>(nHeads * seqQ * D);
        using var attn = new Kernels.FusedAttentionKernel(accelerator);
        int bigWindow = seqKV + seqQ + 8;
        attn.Forward(qb.View, kb.View, vb.View, ob.View, nHeads, nHeads, seqQ, seqKV, D,
            causal: false, window: bigWindow, kvOffset: 0, scale: scale, sinks: sb.View, sinkCount: nHeads);
        await accelerator.SynchronizeAsync();
        var gpu = await ob.CopyToHostAsync<float>(0, nHeads * seqQ * D);

        float maxErr = 0f;
        for (int i = 0; i < expected.Length; i++) maxErr = MathF.Max(maxErr, MathF.Abs(gpu[i] - expected[i]));
        if (maxErr > 1e-4f) throw new Exception($"Attention sinks vs CPU maxErr={maxErr:E3} (expected < 1e-4)");

        // Also exercise the OPERATOR path: a 4th input (sinks) must route to the kernel's sink fold.
        var registry = new OperatorRegistry(accelerator);
        using var ob2 = accelerator.Allocate1D<float>(nHeads * seqQ * D);
        var pool = new BufferPool(accelerator);
        try
        {
            var ctx = new OnnxOpContext
            {
                Inputs = new[]
                {
                    new Tensor(qb.View, new[] { nHeads, seqQ, D }, "q"),
                    new Tensor(kb.View, new[] { nHeads, seqKV, D }, "k"),
                    new Tensor(vb.View, new[] { nHeads, seqKV, D }, "v"),
                    new Tensor(sb.View, new[] { nHeads }, "sinks"),
                },
                Outputs = new[] { new Tensor(ob2.View, new[] { nHeads, seqQ, D }, "out") },
                Attributes = new Dictionary<string, object>
                {
                    ["n_heads"] = (long)nHeads, ["n_kv_heads"] = (long)nHeads, ["head_dim"] = (long)D,
                    ["causal"] = 0L, ["window"] = (long)bigWindow, ["scale"] = scale,
                },
                Pool = pool,
                InputNames = new[] { "q", "k", "v", "sinks" },
                Registry = registry,
            };
            new FusedAttentionOperator(registry).Execute(ctx);
            await accelerator.SynchronizeAsync();
            var gpuOp = await ob2.CopyToHostAsync<float>(0, nHeads * seqQ * D);
            float opErr = 0f;
            for (int i = 0; i < expected.Length; i++) opErr = MathF.Max(opErr, MathF.Abs(gpuOp[i] - expected[i]));
            if (opErr > 1e-4f) throw new Exception($"FusedAttentionOperator sinks (4th input) vs CPU maxErr={opErr:E3}");
        }
        finally { pool.Dispose(); }
    });

    [TestMethod]
    public Task MoE_GptOss_MatchesCpuReference() => RunTest(accelerator => RunMoEAgainstCpuReference(accelerator, nEmbd: 8, nFf: 16, nExpert: 4, topK: 2, T: 3, batchRows: 2048));

    /// <summary>
    /// The operator runs an expert once for all the tokens that picked it, in batches of at most BatchRows (token, expert) rows. 40 tokens x top 3 = 120 rows
    /// in batches of 48: expert 0 is picked by every token, expert 5 by none, and a token's three experts land in different batches.
    /// </summary>
    [TestMethod]
    public Task MoE_GroupedRows_SeveralBatches_MatchCpuReference() => RunTest(accelerator => RunMoEAgainstCpuReference(accelerator, nEmbd: 32, nFf: 48, nExpert: 6, topK: 3, T: 40, batchRows: 48,
        routerBias: e => e == 0 ? 50f : e == 5 ? -50f : 0f));

    /// <summary>One decoded token: every picked expert reads the same row (no gather), also when the rows do not fit in one batch.</summary>
    [TestMethod]
    public Task MoE_OneToken_MatchesCpuReference() => RunTest(accelerator => RunMoEAgainstCpuReference(accelerator, nEmbd: 32, nFf: 48, nExpert: 6, topK: 4, T: 1, batchRows: 3));

    /// <summary>
    /// One row and a few rows times an fp32 matrix read as stored (the MoE router of a decode step), against a double reference: rows shorter than a pass of
    /// the group, one pass, and several with a rest; the matrix at an offset in its buffer, as an expert's slice is. Row lengths it cannot read, and more rows
    /// than it is meant for, are refused, not computed.
    /// </summary>
    [TestMethod]
    public Task MoE_F32Row_MatchesReference() => RunTest(async accelerator =>
    {
        using var mm = new FusedDequantMatMul(accelerator);
        bool runs = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
        double worst = 0;
        // where x, the matrix and the output start in their buffers, in values. 48 is where an expert's row of 48 hidden values starts: 16-byte aligned, but
        // not on WebGPU's 256-byte binding grid, where the start reaches the shader as an offset of its own (wrong there up to ILGPU 5.4.94)
        foreach (var (xAt, offset, oAt) in new[] { (0, 64, 0), (48, 4, 7), (4, 48, 48) })
        foreach (var (M, K, N) in new[] { (1, 32, 6), (3, 32, 6), (1, 256, 5), (1, 2048 + 36, 9), (FusedDequantMatMul.F32RowsMax, 2048 + 36, 9) })
        {
            float[] xAll = RandomFloats(xAt + M * K, seed: 40 + K), x = xAll[xAt..], w = RandomFloats(offset + N * K + 64, seed: 41 + K);
            using var xBuf = accelerator.Allocate1D(xAll); using var wb = accelerator.Allocate1D(w); using var o = accelerator.Allocate1D<float>(oAt + M * N);
            var xb = xBuf.View.SubView(xAt, M * K); var oView = o.View.SubView(oAt, M * N);
            bool ran = mm.TryF32Rows(xb, wb.View.SubView(offset, N * K), oView, M, K, N);
            if (ran != runs) throw new Exception($"{M} x {K} x {N}: {(ran ? "ran" : "refused")} on {accelerator.AcceleratorType}");
            if (mm.TryF32Rows(xb, wb.View.SubView(offset, N * K), oView, M, K - 2, N)) throw new Exception($"a row of {K - 2} values was not refused");
            if (mm.TryF32Rows(xb, wb.View.SubView(offset, N * K), oView, FusedDequantMatMul.F32RowsMax + 1, K, N)) throw new Exception($"{FusedDequantMatMul.F32RowsMax + 1} rows were not refused");
            if (!ran) continue;
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<float>(oAt, M * N);
            for (int i = 0; i < M * N; i++)
            {
                int m = i / N, n = i % N; double sum = 0, abs = 0;
                for (int k = 0; k < K; k++) { double v = (double)x[m * K + k] * w[offset + n * K + k]; sum += v; abs += Math.Abs(v); }
                double err = Math.Abs(got[i] - sum) / abs;
                if (!(err <= 1e-6)) throw new Exception($"{M} x {K} x {N}, starts {xAt} / {offset} / {oAt}: row {m}, output {n} is {got[i]:G7}, the reference gives {sum:G7} ({err:E2} of the sum of |terms|)");
                worst = Math.Max(worst, err);
            }
        }
        Console.WriteLine($"[F32Row] {(runs ? $"worst {worst:E1} of the sum of |terms|" : "refused here, as it should be")}");
    });

    /// <summary>
    /// One decoded token through QUANTIZED experts, as qwen4exp stores them: all picked experts in two launches (FusedDequantMatMul.ExpertsGateUp / ExpertsDown),
    /// with the experts resident and from an <see cref="ExpertStore"/> that has one slot more than a token picks, against a double reference. Several tokens in a
    /// row, so the picks change, slots are given away and the plan is rewritten. WebGL and Wasm take the one-GEMV-a-matrix path; the numbers must hold there too.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task MoE_OneToken_QuantizedExperts_MatchReference() => RunTest(async accelerator =>
    {
        bool cpu = accelerator.AcceleratorType == AcceleratorType.CPU, browser = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm;
        // 8 experts of 512 hidden values = the most threads a group of the second launch gets (Q6_K). The CPU backend emulates every thread of a group: smaller there.
        int fullEmbd = cpu || browser ? 512 : 1024, fullFf = cpu ? 256 : 512, nExpert = cpu ? 5 : 10, topK = cpu ? 3 : 8, tokens = cpu ? 2 : 3;
        bool oneLaunch = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
        var report = new List<string>();
        foreach (var (gateUpType, downType, silu) in new[] { (GGMLType.Q4_K, GGMLType.Q6_K, true), (GGMLType.Q5_K, GGMLType.Q5_K, true), (GGMLType.Q6_K, GGMLType.Q4_K, false),
            (GGMLType.IQ3_XXS, GGMLType.IQ3_S, true), (GGMLType.IQ3_S, GGMLType.IQ4_XS, true), (GGMLType.IQ4_XS, GGMLType.IQ3_XXS, false),
            (GGMLType.Q2_K, GGMLType.Q3_K, true), (GGMLType.IQ2_XXS, GGMLType.IQ2_XS, true), (GGMLType.IQ2_S, GGMLType.IQ1_S, false), (GGMLType.IQ1_M, GGMLType.Q3_K, true), (GGMLType.PTQ1_0, GGMLType.TQ2_0, true), (GGMLType.NVFP4, GGMLType.Q1_0, false),
            (GGMLType.IQ4_NL, GGMLType.Q5_0, true), (GGMLType.MXFP4, GGMLType.Q4_0, false), (GGMLType.Q8_0, GGMLType.IQ4_NL, true), (GGMLType.Q4_1, GGMLType.MXFP4, true) })
        {
            // blocks of 32 weights allow widths no K-quant has: 13 (29) and 7 (15) blocks
            bool narrow = BlockElems(gateUpType) == 32; int nEmbd = fullEmbd - (narrow ? 96 : 0), nFf = fullFf - (narrow ? 32 : 0);
            const float alpha = 1.702f, limit = 7.0f, wScale = 1.25f;
            var rng = new Random(900 + (int)gateUpType);
            string[] names = { "x", "gate_inp", "", "gate_exps", "", "up_exps", "", "down_exps", "" };
            int matrix = nEmbd * nFf;
            var file = new Dictionary<string, byte[]> { ["gate_exps"] = MakeBlocks(gateUpType, nExpert * matrix, rng), ["up_exps"] = MakeBlocks(gateUpType, nExpert * matrix, rng), ["down_exps"] = MakeBlocks(downType, nExpert * matrix, rng) };
            float[] gate = ReferenceDequant(gateUpType, file["gate_exps"], nExpert * matrix), up = ReferenceDequant(gateUpType, file["up_exps"], nExpert * matrix), down = ReferenceDequant(downType, file["down_exps"], nExpert * matrix);
            var router = Enumerable.Range(0, nExpert * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 100f).ToArray();
            // small inputs: the weights are large, and the activation should see values on both sides of its bend, not only its linear ends
            float[] Input() => Enumerable.Range(0, nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 2e-3f).ToArray();
            var xs = Enumerable.Range(0, tokens).Select(_ => Input()).ToArray();
            HashSet<int> Best(float[] x) => Enumerable.Range(0, nExpert).OrderByDescending(e => { double s = 0; for (int k = 0; k < nEmbd; k++) s += (double)x[k] * router[e * nEmbd + k]; return s; }).Take(topK).ToHashSet();
            while (xs.Skip(1).All(x => Best(x).SetEquals(Best(xs[0])))) xs[^1] = Input();       // with 2 tokens and 3 of 5 experts they agree one time in ten, and then no slot would move

            // ── reference, in double ──
            var expected = new double[tokens][]; var scale = new double[tokens][]; var picked = new HashSet<int>[tokens];
            for (int t = 0; t < tokens; t++)
            {
                var x = xs[t];
                var logit = Enumerable.Range(0, nExpert).Select(e => { double s = 0; for (int k = 0; k < nEmbd; k++) s += (double)x[k] * router[e * nEmbd + k]; return s; }).ToArray();
                var sel = Enumerable.Range(0, nExpert).OrderByDescending(e => logit[e]).Take(topK).ToArray();
                double sum = sel.Sum(e => Math.Exp(logit[e] - logit[sel[0]]));
                picked[t] = sel.ToHashSet(); expected[t] = new double[nEmbd]; scale[t] = new double[nEmbd];
                foreach (int e in sel)
                {
                    double w = Math.Exp(logit[e] - logit[sel[0]]) / sum * wScale;
                    var act = new double[nFf];
                    for (int n = 0; n < nFf; n++)
                    {
                        double g = 0, u = 0; int at = e * matrix + n * nEmbd;
                        for (int k = 0; k < nEmbd; k++) { g += (double)x[k] * gate[at + k]; u += (double)x[k] * up[at + k]; }
                        act[n] = silu ? g / (1 + Math.Exp(-g)) * u : Math.Min(g, limit) / (1 + Math.Exp(-alpha * Math.Min(g, limit))) * (Math.Clamp(u, -limit, limit) + 1);
                    }
                    for (int n = 0; n < nEmbd; n++)
                    {
                        double s = 0, a = 0; int at = e * matrix + n * nFf;
                        for (int k = 0; k < nFf; k++) { double v = act[k] * down[at + k]; s += v; a += Math.Abs(v); }
                        expected[t][n] += w * s; scale[t][n] += w * a;
                    }
                }
            }
            if (Enumerable.Range(1, tokens - 1).All(t => picked[t].SetEquals(picked[0]))) throw new Exception("every token picks the same experts: the test would not move a slot");

            using var routerBuf = accelerator.Allocate1D(router); using var outBuf = accelerator.Allocate1D<float>(nEmbd); using var none = accelerator.Allocate1D<float>(4);
            using var gateBuf = AllocatePadded(accelerator, file["gate_exps"]); using var upBuf = AllocatePadded(accelerator, file["up_exps"]); using var downBuf = AllocatePadded(accelerator, file["down_exps"]);
            var residentRun = new float[tokens][];
            foreach (bool stored in new[] { false, true })
            {
                using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = new Dictionary<string, GGMLType> { ["gate_exps"] = gateUpType, ["up_exps"] = gateUpType, ["down_exps"] = downType } };
                using var store = stored ? new ExpertStore(accelerator, 1, nExpert) : null;
                if (store != null)
                {
                    foreach (var (name, bytes) in file) store.AddTensor(name, 0, bytes.Length / nExpert);
                    foreach (var (name, bytes) in file) store.Fill(name, bytes);
                    store.Open((topK + 1) * file.Values.Sum(b => (b.Length / nExpert + 255L) / 256 * 256), topK);
                    if (store.Slots != topK + 1) throw new Exception($"{store.Slots} slots, expected {topK + 1}");
                    registry.Experts = store;
                }
                using var moe = new MoEOperator(registry);
                var pool = new BufferPool(accelerator);
                try
                {
                    double worst = 0;
                    for (int t = 0; t < tokens; t++)
                    {
                        using var xBuf = accelerator.Allocate1D(xs[t]);
                        var blank = new Tensor(none.View, new[] { 1, 4 }, "blank");      // a quantized input's data comes from QuantizedWeights or the store
                        var ctx = new OnnxOpContext
                        {
                            Inputs = new Tensor[] { new(xBuf.View, new[] { 1, nEmbd }, "x"), new(routerBuf.View, new[] { nExpert, nEmbd }, "gate_inp"), null!, blank, null!, blank, null!, blank, null! },
                            Outputs = new[] { new Tensor(outBuf.View, new[] { 1, nEmbd }, "out") },
                            Attributes = new Dictionary<string, object>
                            {
                                ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["alpha"] = alpha, ["limit"] = limit, ["w_scale"] = wScale, ["act"] = silu ? "silu" : "swiglu_oai",
                            },
                            Pool = pool, InputNames = names, Registry = registry,
                            QuantizedWeights = stored ? null : new() { ["gate_exps"] = gateBuf.View, ["up_exps"] = upBuf.View, ["down_exps"] = downBuf.View },
                        };
                        await moe.ExecuteAsync(ctx);
                        await accelerator.SynchronizeAsync();
                        var got = await outBuf.CopyToHostAsync<float>(0, nEmbd);
                        string route = oneLaunch ? "one-launch" : "per-expert", what = $"{gateUpType} / {downType}, {(stored ? "store" : "resident")}, token {t}";
                        if (moe.LastRoute != route) throw new Exception($"{what}: ran {moe.LastRoute}, expected {route}");
                        // which experts had to be uploaded, and that gate and up then ran in two launches, must not show in the result
                        if (!stored) residentRun[t] = got;
                        else for (int n = 0; n < nEmbd; n++)
                            if (BitConverter.SingleToInt32Bits(got[n]) != BitConverter.SingleToInt32Bits(residentRun[t][n])) throw new Exception($"{what}: value {n} is {got[n]:G9}, with every expert resident {residentRun[t][n]:G9}");
                        for (int n = 0; n < nEmbd; n++)
                        {
                            double err = Math.Abs(got[n] - expected[t][n]) / scale[t][n];
                            if (!(err <= 1e-5)) throw new Exception($"{what}: value {n} is {got[n]:G7}, the reference gives {expected[t][n]:G7} ({err:E2} of the sum of |terms|)");
                            worst = Math.Max(worst, err);
                        }
                    }
                    if (store != null && store.Misses <= topK) throw new Exception($"{store.Misses} uploads: no expert was brought in after the first token");
                    if (store != null && accelerator.AcceleratorType == AcceleratorType.Cuda && store.StepsBeside < 2) throw new Exception($"{store.StepsBeside} tokens uploaded their experts beside the kernels");
                    report.Add($"{gateUpType}/{downType} {(stored ? "store" : "resident")} {worst:E1}");
                }
                finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
            }
        }
        Console.WriteLine($"[MoEOneToken] {(oneLaunch ? "two launches" : "one GEMV a matrix")}: " + string.Join(", ", report));
    });

    /// <summary>
    /// A step of several tokens (a draft that is checked, a short message) runs its experts as pairs of a token and an expert, in the launches of one token: every token's output must have the bits
    /// it has when the token runs alone, which <see cref="MoE_OneToken_QuantizedExperts_MatchReference"/> holds against a double reference. Two blocks in turns, steps of different lengths over one
    /// plan, tokens that share experts, with the experts resident and from an <see cref="ExpertStore"/> that cannot keep both blocks, so experts arrive while the step runs. Behind the output
    /// nothing may be written.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task MoE_FewTokens_SameBitsAsOneByOne() => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("no launch over several experts here: every expert is multiplied on its own");
        bool cpu = accelerator.AcceleratorType == AcceleratorType.CPU, browser = accelerator.AcceleratorType == AcceleratorType.WebGPU;
        int nEmbd = cpu || browser ? 512 : 1024, nFf = cpu ? 256 : 512, nExpert = cpu ? 5 : 14, topK = cpu ? 2 : 4, matrix = nEmbd * nFf;
        const int Blocks = 2, Tail = 8;
        int[] steps = cpu ? new[] { 3, 1 } : new[] { 4, 1, MoEOperator.FewTokens, 2, 3 };
        int tokens = steps.Sum();
        var report = new List<string>(); var traceWas = MoEOperator.Trace; int[] picked = Array.Empty<int>();
        MoEOperator.Trace = (_, _, _, _, sel) => picked = sel;
        try
        {
            foreach (var (gateUp, downType) in new[] { (GGMLType.Q4_K, GGMLType.Q6_K), (GGMLType.Q5_K, GGMLType.Q5_K), (GGMLType.Q6_K, GGMLType.Q4_K), (GGMLType.IQ3_XXS, GGMLType.IQ3_S), (GGMLType.IQ3_XXS, GGMLType.IQ4_XS), (GGMLType.Q2_K, GGMLType.Q3_K), (GGMLType.IQ2_XXS, GGMLType.IQ1_M) })
            {
                var rng = new Random(300 + (int)gateUp);
                var types = new Dictionary<string, GGMLType>(); var file = new Dictionary<string, byte[]>();
                for (int b = 0; b < Blocks; b++)
                    foreach (var (part, type) in new[] { ("gate", gateUp), ("up", gateUp), ("down", downType) }) { types[$"{part}{b}"] = type; file[$"{part}{b}"] = MakeBlocks(type, nExpert * matrix, rng); }
                float[] Values(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();
                var xs = Values(tokens * nEmbd, 2e-3f);
                using var none = accelerator.Allocate1D<float>(4);
                var routers = Enumerable.Range(0, Blocks).Select(_ => accelerator.Allocate1D(Values(nExpert * nEmbd, 100f))).ToArray();
                var resident = file.ToDictionary(f => f.Key, f => AllocatePadded(accelerator, f.Value));
                try
                {
                    async Task<float[]> Step(MoEOperator moe, OperatorRegistry registry, BufferPool pool, int block, int from, int T)
                    {
                        using var xBuf = accelerator.Allocate1D(xs[(from * nEmbd)..((from + T) * nEmbd)]);
                        using var outBuf = accelerator.Allocate1D(Enumerable.Repeat(float.NaN, T * nEmbd + Tail).ToArray());
                        var blank = new Tensor(none.View, new[] { 1, 4 }, "blank");
                        await moe.ExecuteAsync(new OnnxOpContext
                        {
                            Inputs = new Tensor[] { new(xBuf.View, new[] { T, nEmbd }, "x"), new(routers[block].View, new[] { nExpert, nEmbd }, $"router{block}"), null!, blank, null!, blank, null!, blank, null! },
                            Outputs = new[] { new Tensor(outBuf.View.SubView(0, T * nEmbd), new[] { T, nEmbd }, "out") },
                            Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["w_scale"] = 1.25f, ["act"] = "silu" },
                            Pool = pool, InputNames = new[] { "x", $"router{block}", "", $"gate{block}", "", $"up{block}", "", $"down{block}", "" }, Registry = registry,
                            QuantizedWeights = registry.Experts != null ? null : resident.ToDictionary(r => r.Key, r => (ArrayView1D<byte, Stride1D.Dense>)r.Value.View),
                        });
                        if (moe.LastRoute != "one-launch") throw new Exception($"{gateUp} / {downType}, {T} tokens: ran {moe.LastRoute}");
                        await accelerator.SynchronizeAsync();
                        return await outBuf.CopyToHostAsync<float>(0, T * nEmbd + Tail);
                    }

                    var alone = new float[Blocks][];
                    foreach (bool stored in new[] { false, true })
                    {
                        using var store = stored ? new ExpertStore(accelerator, Blocks, nExpert) : null;
                        if (store != null)
                        {
                            foreach (var (name, bytes) in file) store.AddTensor(name, name[^1] - '0', bytes.Length / nExpert);
                            foreach (var (name, bytes) in file) store.Fill(name, bytes);
                            store.Open((nExpert + 2) * new[] { "gate0", "up0", "down0" }.Sum(n => (file[n].Length / nExpert + 255L) / 256 * 256), topK);
                            if (store.Slots != nExpert + 2) throw new Exception($"{store.Slots} slots, expected {nExpert + 2}");
                        }
                        using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = types, Experts = store };
                        using var moe = new MoEOperator(registry);
                        var pool = new BufferPool(accelerator);
                        try
                        {
                            if (!stored)
                                for (int b = 0; b < Blocks; b++)
                                {
                                    alone[b] = new float[tokens * nEmbd];
                                    for (int t = 0; t < tokens; t++) (await Step(moe, registry, pool, b, t, 1)).AsSpan(0, nEmbd).CopyTo(alone[b].AsSpan(t * nEmbd));
                                }
                            int shared = 0, from = 0;
                            foreach (int T in steps)
                            {
                                for (int b = 0; b < Blocks; b++)
                                {
                                    var got = await Step(moe, registry, pool, b, from, T);
                                    int distinct = picked.Distinct().Count();
                                    if (T > 1 && distinct > topK && distinct < picked.Length) shared++;
                                    string what = $"{gateUp} / {downType}, {(stored ? "store" : "resident")}, block {b}, tokens {from} to {from + T - 1}";
                                    for (int i = 0; i < T * nEmbd; i++)
                                        if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(alone[b][from * nEmbd + i]))
                                            throw new Exception($"{what}: value {i % nEmbd} of token {from + i / nEmbd} is {got[i]:G9}, alone {alone[b][from * nEmbd + i]:G9}");
                                    for (int i = T * nEmbd; i < got.Length; i++) if (!float.IsNaN(got[i])) throw new Exception($"{what}: {got[i]:G9} was written behind the output");
                                }
                                from += T;
                            }
                            if (shared < Blocks) throw new Exception("no step had tokens that share some of their experts and not all");
                            if (store != null && (store.Misses <= nExpert || accelerator.AcceleratorType == AcceleratorType.Cuda && store.StepsBeside < 3))
                                throw new Exception($"{store.Misses} uploads, {store.StepsBeside} steps with uploads beside the kernels");
                            report.Add($"{gateUp}/{downType} {(stored ? $"store ({store!.Misses} uploads, {store.StepsBeside} steps beside)" : "resident")}");
                        }
                        finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
                    }
                }
                finally { foreach (var r in routers) r.Dispose(); foreach (var r in resident.Values) r.Dispose(); }
            }
        }
        finally { MoEOperator.Trace = traceWas; }
        Console.WriteLine($"[MoE few tokens] steps of {string.Join(", ", steps)} tokens, the bits of one token at a time: {string.Join(", ", report)}");
    });

    /// <summary>
    /// CUDA: a decode step whose missing experts are uploaded beside its kernels (<see cref="ExpertStore.TryAdmitBeside"/>). Three blocks, a pool for 10 of their 36 experts, 16 tokens: every output has
    /// the bits it has when every upload is waited for.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public Task MoE_OneToken_UploadsBesideTheKernels_SameBits() => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("uploads on a second stream: CUDA only");
        const int Blocks = 3, nEmbd = 1024, nFf = 512, nExpert = 12, topK = 4, Tokens = 16, SlotCount = 10, matrix = nEmbd * nFf;
        const GGMLType gateUp = GGMLType.Q4_K, downType = GGMLType.Q6_K;
        var rng = new Random(77);
        var types = new Dictionary<string, GGMLType>(); var file = new Dictionary<string, byte[]>();
        for (int b = 0; b < Blocks; b++)
            foreach (var (part, type) in new[] { ("gate", gateUp), ("up", gateUp), ("down", downType) }) { types[$"{part}{b}"] = type; file[$"{part}{b}"] = MakeBlocks(type, nExpert * matrix, rng); }
        var routers = new float[Blocks][];
        routers[0] = Enumerable.Range(0, nExpert * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 100f).ToArray();
        for (int b = 1; b < Blocks; b++) routers[b] = routers[b - 1].Select(v => v + (float)(rng.NextDouble() * 2 - 1) * 60f).ToArray();
        using var none = accelerator.Allocate1D<float>(4); using var outBuf = accelerator.Allocate1D<float>(nEmbd);
        var routerBufs = routers.Select(r => accelerator.Allocate1D(r)).ToArray();
        var xs = Enumerable.Range(0, Tokens).Select(_ => accelerator.Allocate1D(Enumerable.Range(0, nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 2e-3f).ToArray())).ToArray();
        bool besideWas = ExpertStore.UploadBeside;
        try
        {
            async Task<(float[][] Out, long Beside, long Misses)> Run(bool beside)
            {
                ExpertStore.UploadBeside = beside;
                using var store = new ExpertStore(accelerator, Blocks, nExpert, halfLifeTokens: 0.5);
                foreach (var (name, bytes) in file) store.AddTensor(name, name[^1] - '0', bytes.Length / nExpert);
                foreach (var (name, bytes) in file) store.Fill(name, bytes);
                store.Open(SlotCount * Enumerable.Range(0, 3).Sum(i => (file[new[] { "gate0", "up0", "down0" }[i]].Length / nExpert + 255L) / 256 * 256), topK);
                if (store.Slots != SlotCount) throw new Exception($"{store.Slots} slots, expected {SlotCount}");
                using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = types, Experts = store };
                using var moe = new MoEOperator(registry);
                var pool = new BufferPool(accelerator); var result = new List<float[]>();
                try
                {
                    for (int t = 0; t < Tokens; t++)
                        for (int b = 0; b < Blocks; b++)
                        {
                            var blank = new Tensor(none.View, new[] { 1, 4 }, "blank");
                            await moe.ExecuteAsync(new OnnxOpContext
                            {
                                Inputs = new Tensor[] { new(xs[t].View, new[] { 1, nEmbd }, "x"), new(routerBufs[b].View, new[] { nExpert, nEmbd }, $"router{b}"), null!, blank, null!, blank, null!, blank, null! },
                                Outputs = new[] { new Tensor(outBuf.View, new[] { 1, nEmbd }, "out") },
                                Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["act"] = "silu" },
                                Pool = pool, InputNames = new[] { "x", $"router{b}", "", $"gate{b}", "", $"up{b}", "", $"down{b}", "" }, Registry = registry,
                            });
                            if (moe.LastRoute != "one-launch") throw new Exception($"ran {moe.LastRoute}");
                            result.Add(await outBuf.CopyToHostAsync<float>(0, nEmbd));
                        }
                    return (result.ToArray(), store.StepsBeside, store.Misses);
                }
                finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
            }
            var plain = await Run(beside: false); var beside = await Run(beside: true);
            if (plain.Beside != 0 || beside.Beside < Tokens * Blocks / 2 || beside.Misses != plain.Misses) throw new Exception($"{beside.Beside} of {Tokens * Blocks} steps uploaded beside the kernels ({plain.Beside} with that off), {beside.Misses} misses ({plain.Misses})");
            for (int i = 0; i < plain.Out.Length; i++)
                for (int n = 0; n < nEmbd; n++)
                    if (BitConverter.SingleToInt32Bits(beside.Out[i][n]) != BitConverter.SingleToInt32Bits(plain.Out[i][n]))
                        throw new Exception($"token {i / Blocks} block {i % Blocks}: value {n} is {beside.Out[i][n]:G9}, with every upload waited for {plain.Out[i][n]:G9}");
            Console.WriteLine($"[MoE beside] {Tokens} tokens x {Blocks} blocks: {beside.Misses} misses, {beside.Beside} steps uploaded beside the kernels; same bits");
        }
        finally
        {
            ExpertStore.UploadBeside = besideWas;
            foreach (var b in routerBufs) b.Dispose(); foreach (var b in xs) b.Dispose();
        }
    });

    /// <summary>
    /// A prompt in three parts that pass each block together, the last one short, and four decoded tokens through three blocks whose 36 experts share 26 slots (ExpertStore.BeginPrompt: evictions follow
    /// the walk through the blocks, and on CUDA the uploads run beside the kernels, the next block's before its routing is known). Every output has the bits it has when one part follows the other, each
    /// batch waits for its own uploads and the least used expert goes.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public Task MoE_Prompt_WalkThroughTheBlocks_SameBits() => RunTest(async accelerator =>
    {
        // On the CPU accelerator every output value of a row's product is a group of 64 threads, about 1 ms: 8 rows a part of 256 x 256 matrices took 426 s. Small matrices, then, and block types that allow them
        bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda, cpu = accelerator.AcceleratorType == AcceleratorType.CPU;
        int nEmbd = cuda ? 1024 : cpu ? 64 : 256, nFf = cuda ? 512 : cpu ? 32 : 256, matrix = nEmbd * nFf;
        const int Blocks = 3, nExpert = 12, topK = 4, Parts = 3, Tokens = 4, SlotCount = 26;
        int Rows = cpu ? 8 : 48;
        GGMLType gateUp = cpu ? GGMLType.Q4_0 : GGMLType.Q4_K, downType = cpu ? GGMLType.Q8_0 : GGMLType.Q6_K;
        var rng = new Random(78);
        var types = new Dictionary<string, GGMLType>(); var file = new Dictionary<string, byte[]>();
        for (int b = 0; b < Blocks; b++)
            foreach (var (part, type) in new[] { ("gate", gateUp), ("up", gateUp), ("down", downType) }) { types[$"{part}{b}"] = type; file[$"{part}{b}"] = MakeBlocks(type, nExpert * matrix, rng); }
        float[] Values(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();
        using var none = accelerator.Allocate1D<float>(4); using var outBuf = accelerator.Allocate1D<float>(Rows * nEmbd);
        var routerBufs = Enumerable.Range(0, Blocks).Select(_ => accelerator.Allocate1D(Values(nExpert * nEmbd, 100f))).ToArray();
        var steps = Enumerable.Range(0, Parts + Tokens).Select(i => i < Parts - 1 ? Rows : i < Parts ? 2 : 1).ToArray();
        var xs = steps.Select(t => accelerator.Allocate1D(Values(t * nEmbd, 2e-3f))).ToArray();
        bool walkWas = ExpertStore.PromptWalk;
        try
        {
            async Task<(float[][] Out, long Uploads, long Ahead, long Used, long Walked)> Run(bool walk)
            {
                ExpertStore.PromptWalk = walk;
                using var store = new ExpertStore(accelerator, Blocks, nExpert);
                foreach (var (name, bytes) in file) store.AddTensor(name, name[^1] - '0', bytes.Length / nExpert);
                foreach (var (name, bytes) in file) store.Fill(name, bytes);
                long expert = new[] { "gate0", "up0", "down0" }.Sum(n => (file[n].Length / nExpert + 255L) / 256 * 256);
                store.Open(SlotCount * expert, topK);
                using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = types, Experts = store };
                using var moe = new MoEOperator(registry) { BatchRows = cpu ? 12 : 64 };      // several batches a block
                var pool = new BufferPool(accelerator); var result = new float[steps.Length * Blocks][];
                var order = Enumerable.Range(0, steps.Length * Blocks).Select(i => (Step: i / Blocks, Block: i % Blocks));
                if (walk) order = order.OrderBy(o => o.Step < Parts ? o.Block * Parts + o.Step : o.Step * 1000 + o.Block).ToArray();       // all parts through a block, then the next block
                try
                {
                    foreach (var (s, b) in order)
                    {
                        if (walk && s < Parts) store.BeginPart(s, Parts, false, steps.Take(s + 1).Sum(), steps.Take(Parts).Sum()); else store.EndParts();
                        {
                            int T = steps[s];
                            var blank = new Tensor(none.View, new[] { 1, 4 }, "blank");
                            await moe.ExecuteAsync(new OnnxOpContext
                            {
                                Inputs = new Tensor[] { new(xs[s].View, new[] { T, nEmbd }, "x"), new(routerBufs[b].View, new[] { nExpert, nEmbd }, $"router{b}"), null!, blank, null!, blank, null!, blank, null! },
                                Outputs = new[] { new Tensor(outBuf.View.SubView(0, T * nEmbd), new[] { T, nEmbd }, "out") },
                                Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["act"] = "silu" },
                                Pool = pool, InputNames = new[] { "x", $"router{b}", "", $"gate{b}", "", $"up{b}", "", $"down{b}", "" }, Registry = registry,
                            });
                            result[s * Blocks + b] = await outBuf.CopyToHostAsync<float>(0, T * nEmbd);
                        }
                    }
                    return (result, store.UploadedBytes / expert, store.SentAhead, store.SentAheadUsed, store.BlocksWalked);
                }
                finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
            }
            var plain = await Run(false); var walked = await Run(true);
            if (cuda ? walked.Used < 5 : walked.Ahead != 0) throw new Exception($"{walked.Ahead} experts sent ahead of their block, {walked.Used} of them needed");
            // the last part has two tokens, few enough for the kernels of a decode step: it still has to end the walk through each block, or the block keeps its slots
            if (walked.Walked != Blocks || plain.Walked != 0) throw new Exception($"the last part ended the walk through {walked.Walked} of {Blocks} blocks ({plain.Walked} without a walk)");
            if (walked.Uploads >= plain.Uploads) throw new Exception($"{walked.Uploads} uploads along the walk, {plain.Uploads} without");
            for (int i = 0; i < plain.Out.Length; i++)
                for (int n = 0; n < plain.Out[i].Length; n++)
                    if (BitConverter.SingleToInt32Bits(walked.Out[i][n]) != BitConverter.SingleToInt32Bits(plain.Out[i][n]))
                        throw new Exception($"step {i / Blocks} block {i % Blocks}: value {n} is {walked.Out[i][n]:G9}, {plain.Out[i][n]:G9} when every batch waits for its uploads");
            Console.WriteLine($"[MoE walk] {Parts} parts of {Rows} rows (the last: 2) and {Tokens} tokens through {Blocks} blocks: {plain.Uploads} uploads, along the walk {walked.Uploads}; {walked.Ahead} ahead of their block, {walked.Used} right; same bits");
        }
        finally
        {
            ExpertStore.PromptWalk = walkWas;
            foreach (var b in routerBufs) b.Dispose(); foreach (var b in xs) b.Dispose();
        }
    });

    /// <summary>
    /// Short prompts through experts that are not all on the device: those that are there run first, while the others arrive (<see cref="ExpertStore.ShortPromptsHereFirst"/>). The output has the bits of the usual order, prompt after prompt, whatever is on
    /// the device, and as many experts are uploaded. CUDA: only there uploads and kernels run beside each other.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task MoE_ShortPrompt_ExpertsThatAreHereFirst_SameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("uploads beside kernels: CUDA");
        const int nEmbd = 1024, nFf = 512, Blocks = 3, nExpert = 40, topK = 4, Prompts = 6, matrix = nEmbd * nFf, SlotCount = 82; int[] lengths = { 24, 40, 9, 64, 33, 24 }; var rng = new Random(79);
        var types = new Dictionary<string, GGMLType>(); var file = new Dictionary<string, byte[]>();
        for (int b = 0; b < Blocks; b++) foreach (var (part, type) in new[] { ("gate", GGMLType.Q4_K), ("up", GGMLType.Q4_K), ("down", GGMLType.Q6_K) }) { types[$"{part}{b}"] = type; file[$"{part}{b}"] = MakeBlocks(type, nExpert * matrix, rng); }
        float[] Values(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();
        using var none = accelerator.Allocate1D<float>(4); using var outBuf = accelerator.Allocate1D<float>(lengths.Max() * nEmbd); var routers = Enumerable.Range(0, Blocks).Select(_ => accelerator.Allocate1D(Values(nExpert * nEmbd, 100f))).ToArray();
        var xs = lengths.Select(t => accelerator.Allocate1D(Values(t * nEmbd, 2e-3f))).ToArray(); bool was = ExpertStore.ShortPromptsHereFirst;
        try
        {
            async Task<(float[][] Out, long Uploads, long Changed)> Run(bool hereFirst)
            {
                ExpertStore.ShortPromptsHereFirst = hereFirst; using var store = new ExpertStore(accelerator, Blocks, nExpert);
                foreach (var (name, bytes) in file) store.AddTensor(name, name[^1] - '0', bytes.Length / nExpert);
                foreach (var (name, bytes) in file) store.Fill(name, bytes);
                long expert = new[] { "gate0", "up0", "down0" }.Sum(n => (file[n].Length / nExpert + 255L) / 256 * 256); store.Open(SlotCount * expert, topK);
                using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = types, Experts = store }; using var moe = new MoEOperator(registry); var pool = new BufferPool(accelerator); var result = new List<float[]>();
                try
                {
                    for (int s = 0; s < Prompts; s++)
                        for (int b = 0; b < Blocks; b++)
                        {
                            int T = lengths[s]; var blank = new Tensor(none.View, new[] { 1, 4 }, "blank");
                            await moe.ExecuteAsync(new OnnxOpContext
                            {
                                Inputs = new Tensor[] { new(xs[s].View, new[] { T, nEmbd }, "x"), new(routers[b].View, new[] { nExpert, nEmbd }, $"router{b}"), null!, blank, null!, blank, null!, blank, null! },
                                Outputs = new[] { new Tensor(outBuf.View.SubView(0, T * nEmbd), new[] { T, nEmbd }, "out") },
                                Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["act"] = "silu" },
                                Pool = pool, InputNames = new[] { "x", $"router{b}", "", $"gate{b}", "", $"up{b}", "", $"down{b}", "" }, Registry = registry,
                            });
                            result.Add(await outBuf.CopyToHostAsync<float>(0, T * nEmbd));
                        }
                    return (result.ToArray(), store.UploadedBytes / expert, store.BlocksHereFirst);
                }
                finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
            }
            var usual = await Run(false); var first = await Run(true);
            if (usual.Changed != 0 || first.Changed < 6) throw new Exception($"the order changed in {first.Changed} blocks, {usual.Changed} with the switch off: this test shows little");
            if (first.Uploads != usual.Uploads) throw new Exception($"{first.Uploads} uploads, {usual.Uploads} in the usual order");
            if (!usual.Out.Any(o => o.Any(v => v != 0))) throw new Exception("only zeros");
            for (int i = 0; i < usual.Out.Length; i++) for (int n = 0; n < usual.Out[i].Length; n++)
                if (BitConverter.SingleToInt32Bits(first.Out[i][n]) != BitConverter.SingleToInt32Bits(usual.Out[i][n])) throw new Exception($"prompt {i / Blocks}, block {i % Blocks}: value {n} is {first.Out[i][n]:G9}, {usual.Out[i][n]:G9} in the usual order");
            Console.WriteLine($"[MoE here first] {Prompts} prompts through {Blocks} blocks: the order changed in {first.Changed}, {first.Uploads} uploads, same bits");
        }
        finally { ExpertStore.ShortPromptsHereFirst = was; foreach (var b in routers) b.Dispose(); foreach (var b in xs) b.Dispose(); }
    });

    /// <summary>
    /// A prompt through QUANTIZED experts: the rows of all experts of a batch in one launch a matrix (FusedDequantMatMul.ForwardExpertRows), against a double
    /// reference. One expert is picked by every token (more rows than a tile holds), one by none, the others by uneven numbers; the rows run in several batches,
    /// from resident tensors and from an <see cref="ExpertStore"/> with fewer slots than experts. Where the grouped launch does not apply (WebGL, Wasm, groups
    /// under 256 threads) every expert is multiplied on its own; the numbers must hold there too.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task MoE_PromptRows_QuantizedExperts_MatchReference() => RunTest(async accelerator =>
    {
        bool grouped = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && accelerator.MaxGroupSize.X >= 256;
        // expert by expert (no grouped launch): one mix, small and once; MoE_OneToken_QuantizedExperts_MatchReference covers the types there
        int nEmbd = 512, nFf = 256, nExpert = grouped ? 7 : 4, topK = grouped ? 3 : 2, T = grouped ? 70 : 12, matrix = nEmbd * nFf;
        const float wScale = 1.25f;
        // a card with sm_80 tensor cores runs the Turing kernels too: no other test machine would notice a mistake in them
        bool sm80 = CudaCaps.TensorCores(accelerator), tensorCores = sm80 || CudaCaps.TuringTensorCores(accelerator), forceSaved = FusedDequantMatMul.ForceSm75Mma;
        var report = new List<string>();
        try
        {
        var mixes = new[] { (GGMLType.Q4_K, GGMLType.Q6_K), (GGMLType.Q5_K, GGMLType.Q5_K), (GGMLType.Q6_K, GGMLType.Q4_K), (GGMLType.Q8_0, GGMLType.Q8_0), (GGMLType.IQ3_XXS, GGMLType.IQ3_S), (GGMLType.IQ4_XS, GGMLType.IQ4_XS), (GGMLType.Q2_K, GGMLType.Q3_K), (GGMLType.IQ2_XXS, GGMLType.IQ1_M) };
        static bool OnCores(GGMLType type) => type is not (GGMLType.F16 or GGMLType.BF16 or GGMLType.F32);
        foreach (var (gateType, downType) in grouped ? mixes : mixes[..1])
        {
            var rng = new Random(950 + (int)gateType);
            string[] names = { "x", "gate_inp", "gate_inp_b", "gate_exps", "", "up_exps", "", "down_exps", "" };
            var file = new Dictionary<string, byte[]> { ["gate_exps"] = MakeBlocks(gateType, nExpert * matrix, rng), ["up_exps"] = MakeBlocks(gateType, nExpert * matrix, rng), ["down_exps"] = MakeBlocks(downType, nExpert * matrix, rng) };
            float[] gate = ReferenceDequant(gateType, file["gate_exps"], nExpert * matrix), up = ReferenceDequant(gateType, file["up_exps"], nExpert * matrix), down = ReferenceDequant(downType, file["down_exps"], nExpert * matrix);
            var router = Enumerable.Range(0, nExpert * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 100f).ToArray();
            var bias = Enumerable.Range(0, nExpert).Select(e => e == 1 ? 30f : e == nExpert - 1 ? -30f : 0.4f * e).ToArray();
            var x = Enumerable.Range(0, T * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 2e-3f).ToArray();

            // ── reference, in double. The tensor cores multiply 16-bit floats, so for them a second one rounds where the kernel does: the row, the unpacked
            // weights and the activations. An activation the device's fp32 sums may put on the other side of a rounding boundary counts as one 16-bit step
            // of slack; every other rounding must come out the same. ──
            var rows = new int[nExpert];
            (double[] Values, double[] Scale, double[] Slack) Reference(bool rounded)
            {
                double H(double v) => rounded ? (double)(System.Half)(float)v : v;
                const double Fp32Sum = 2e-7, Fp32Act = 3e-7;                                // how far off an fp32 sum of 512 products is, as a part of its |terms| (1e-7 at most in 140,000 simulated ones), and the silu and product after it
                Array.Clear(rows);
                double[] values = new double[T * nEmbd], scale = new double[T * nEmbd], slack = new double[T * nEmbd], act = new double[nFf], step = new double[nFf];
                for (int t = 0; t < T; t++)
                {
                    var logit = new double[nExpert];
                    for (int e = 0; e < nExpert; e++) { double sum0 = bias[e]; for (int k = 0; k < nEmbd; k++) sum0 += (double)x[t * nEmbd + k] * router[e * nEmbd + k]; logit[e] = sum0; }
                    var sel = Enumerable.Range(0, nExpert).OrderByDescending(e => logit[e]).Take(topK).ToArray();
                    double sum = sel.Sum(e => Math.Exp(logit[e] - logit[sel[0]]));
                    foreach (int e in sel)
                    {
                        rows[e]++;
                        double w = Math.Exp(logit[e] - logit[sel[0]]) / sum * wScale;
                        for (int n = 0; n < nFf; n++)
                        {
                            double g = 0, u = 0, gAbs = 0, uAbs = 0; int at = e * matrix + n * nEmbd;
                            for (int k = 0; k < nEmbd; k++)
                            {
                                double v = H(x[t * nEmbd + k]), gv = v * H(gate[at + k]), uv = v * H(up[at + k]);
                                g += gv; u += uv; gAbs += Math.Abs(gv); uAbs += Math.Abs(uv);
                            }
                            double silu = g / (1 + Math.Exp(-g)), a = silu * u;
                            act[n] = H(a);
                            double off = (1.1 * Math.Abs(u) * gAbs + Math.Abs(silu) * uAbs) * Fp32Sum + Math.Abs(a) * Fp32Act;     // |silu'| < 1.1
                            step[n] = Math.Max(Math.Abs(H(a + off) - act[n]), Math.Abs(H(a - off) - act[n]));
                        }
                        for (int n = 0; n < nEmbd; n++)
                        {
                            double y = 0, abs = 0, may = 0; int at = e * matrix + n * nFf;
                            for (int k = 0; k < nFf; k++) { double d = H(down[at + k]), v = act[k] * d; y += v; abs += Math.Abs(v); may += step[k] * Math.Abs(d); }
                            values[t * nEmbd + n] += w * y; scale[t * nEmbd + n] += w * abs; slack[t * nEmbd + n] += w * may;
                        }
                    }
                }
                return (values, scale, slack);
            }
            var exact = Reference(false);
            var cores = tensorCores && OnCores(downType) ? Reference(true) : default;
            if (rows[1] != T || rows[nExpert - 1] != 0 || rows.Where(r => r > 0).Distinct().Count() < 2)
                throw new Exception($"the experts got {string.Join(", ", rows)} rows: one of {T}, one of 0 and uneven ones are needed");

            using var xBuf = accelerator.Allocate1D(x); using var routerBuf = accelerator.Allocate1D(router); using var biasBuf = accelerator.Allocate1D(bias);
            using var outBuf = accelerator.Allocate1D<float>(T * nEmbd); using var none = accelerator.Allocate1D<float>(4);
            using var gateBuf = AllocatePadded(accelerator, file["gate_exps"]); using var upBuf = AllocatePadded(accelerator, file["up_exps"]); using var downBuf = AllocatePadded(accelerator, file["down_exps"]);
            foreach (bool turing in sm80 && OnCores(gateType) ? new[] { false, true } : new[] { !sm80 })
            foreach (bool stored in new[] { false, true })
            {
                FusedDequantMatMul.ForceSm75Mma = turing;
                using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = new Dictionary<string, GGMLType> { ["gate_exps"] = gateType, ["up_exps"] = gateType, ["down_exps"] = downType } };
                int slots = nExpert - 3 < topK ? topK : nExpert - 3;
                using var store = stored ? new ExpertStore(accelerator, 1, nExpert) : null;
                if (store != null)
                {
                    foreach (var (name, bytes) in file) store.AddTensor(name, 0, bytes.Length / nExpert);
                    foreach (var (name, bytes) in file) store.Fill(name, bytes);
                    store.Open(slots * file.Values.Sum(b => (b.Length / nExpert + 255L) / 256 * 256), topK);
                    registry.Experts = store;
                }
                using var moe = new MoEOperator(registry) { BatchRows = T + 20 };           // the expert with T rows shares its batch with few others
                var pool = new BufferPool(accelerator);
                try
                {
                    var blank = new Tensor(none.View, new[] { 1, 4 }, "blank");
                    var ctx = new OnnxOpContext
                    {
                        Inputs = new Tensor[] { new(xBuf.View, new[] { T, nEmbd }, "x"), new(routerBuf.View, new[] { nExpert, nEmbd }, "gate_inp"), new(biasBuf.View, new[] { nExpert }, "gate_inp_b"), blank, null!, blank, null!, blank, null! },
                        Outputs = new[] { new Tensor(outBuf.View, new[] { T, nEmbd }, "out") },
                        Attributes = new Dictionary<string, object> { ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf, ["w_scale"] = wScale, ["act"] = "silu" },
                        Pool = pool, InputNames = names, Registry = registry,
                        QuantizedWeights = stored ? null : new() { ["gate_exps"] = gateBuf.View, ["up_exps"] = upBuf.View, ["down_exps"] = downBuf.View },
                    };
                    for (int run = 0; run < (grouped ? 2 : 1); run++)                                       // the second time over the plan and the slots the first one left
                    {
                        await moe.ExecuteAsync(ctx);
                        await accelerator.SynchronizeAsync();
                        var got = await outBuf.CopyToHostAsync<float>(0, T * nEmbd);
                        string route = grouped ? "expert-rows" : "per-expert", what = $"{gateType} / {downType}, {(stored ? "store" : "resident")}, run {run}";
                        if (moe.LastRoute != route) throw new Exception($"{what}: ran {moe.LastRoute}, expected {route}");
                        string kernel = registry.FusedDequant.LastGemmKernel;
                        string wanted = tensorCores && OnCores(downType) ? $"experts-mma-{downType}{(turing ? "-sm75" : "")}" : $"experts-{(accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL ? "tiles" : "tiled")}-{downType}";
                        if (grouped && kernel != wanted) throw new Exception($"{what}: the down product ran {kernel}, expected {wanted}");
                        bool mma = kernel.Contains("mma");
                        var (want, scale, slack) = mma ? cores : exact;
                        double tolerance = mma ? 2e-5 : 1e-5, unrounded = 0, raw = 0, tieMax = 0, tieMean = 0;
                        int over = 0, overAt = 0; double most = 0;
                        for (int i = 0; i < got.Length; i++)
                        {
                            double off = Math.Abs(got[i] - want[i]), err = Math.Max(0, off - (mma ? slack[i] : 0)) / scale[i];
                            unrounded = Math.Max(unrounded, Math.Abs(got[i] - exact.Values[i]) / exact.Scale[i]);
                            raw = Math.Max(raw, off / scale[i]);
                            tieMax = Math.Max(tieMax, slack[i] / scale[i]); tieMean += slack[i] / scale[i] / got.Length;
                            if (!(err <= most)) { most = err; overAt = i; }
                            if (!(err <= tolerance)) over++;
                        }
                        string numbers = $"{most:E1}" + (mma ? $" (with the ties {raw:E1}, for which {tieMean:E1} is allowed on average and {tieMax:E1} at most; from the exact one {unrounded:E1})" : "");
                        if (over > 0) throw new Exception($"{what} ({kernel}): {over} of {got.Length} values are off; token {overAt / nEmbd}, value {overAt % nEmbd} is {got[overAt]:G7}, the reference gives {want[overAt]:G7}; {numbers} of the sum of |terms|; rows {string.Join(" ", rows)}");
                        if (run == 0) report.Add($"{gateType}/{downType} {(stored ? "store" : "resident")} {numbers} {kernel}");
                    }
                }
                finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
            }
        }
        }
        finally { FusedDequantMatMul.ForceSm75Mma = forceSaved; }
        Console.WriteLine("[MoEPromptRows] " + string.Join(", ", report));
    });

    private static async Task RunMoEAgainstCpuReference(Accelerator accelerator, int nEmbd, int nFf, int nExpert, int topK, int T, int batchRows, Func<int, float>? routerBias = null)
    {
        const float alpha = 1.702f, limit = 7.0f;
        var rng = new Random(71);
        float R() => (float)(rng.NextDouble() * 2 - 1);

        var x = new float[T * nEmbd];
        var gateInp = new float[nExpert * nEmbd];          // [n_expert][n_embd]
        var gateInpB = new float[nExpert];
        var gateExps = new float[nExpert * nFf * nEmbd];   // [e][n_ff][n_embd]
        var gateExpsB = new float[nFf * nExpert];          // [n_ff][n_expert] -> e slice at e*nFf
        var upExps = new float[nExpert * nFf * nEmbd];
        var upExpsB = new float[nFf * nExpert];
        var downExps = new float[nExpert * nEmbd * nFf];   // [e][n_embd][n_ff]
        var downExpsB = new float[nEmbd * nExpert];        // [n_embd][n_expert] -> e slice at e*nEmbd
        foreach (var a in new[] { x, gateInp, gateInpB, gateExps, gateExpsB, upExps, upExpsB, downExps, downExpsB })
            for (int i = 0; i < a.Length; i++) a[i] = R();
        if (routerBias != null) for (int e = 0; e < nExpert; e++) gateInpB[e] += routerBias(e);

        // ── CPU reference ──
        var picks = new int[nExpert];
        static float SwiGluOai(float g, float u, float al, float lim)
        {
            float xg = MathF.Min(g, lim);
            float yu = MathF.Max(-lim, MathF.Min(u, lim));
            return (xg / (1f + MathF.Exp(al * (-xg)))) * (yu + 1f);
        }
        var expected = new float[T * nEmbd];
        for (int t = 0; t < T; t++)
        {
            var logit = new float[nExpert];
            for (int e = 0; e < nExpert; e++)
            {
                float s = gateInpB[e];
                for (int k = 0; k < nEmbd; k++) s += x[t * nEmbd + k] * gateInp[e * nEmbd + k];
                logit[e] = s;
            }
            // top-k by logit
            var used = new bool[nExpert]; var sel = new int[topK]; var w = new float[topK];
            for (int i = 0; i < topK; i++)
            {
                int best = -1; float bv = float.NegativeInfinity;
                for (int e = 0; e < nExpert; e++) if (!used[e] && logit[e] > bv) { bv = logit[e]; best = e; }
                used[best] = true; sel[i] = best; w[i] = bv; picks[best]++;
            }
            float m = float.NegativeInfinity; for (int i = 0; i < topK; i++) m = MathF.Max(m, w[i]);
            float sum = 0f; for (int i = 0; i < topK; i++) { w[i] = MathF.Exp(w[i] - m); sum += w[i]; }
            for (int i = 0; i < topK; i++) w[i] /= sum;

            for (int i = 0; i < topK; i++)
            {
                int e = sel[i];
                var act = new float[nFf];
                for (int ff = 0; ff < nFf; ff++)
                {
                    // expert e's gate/up bias slice is contiguous at e*nFf (matches MoEOperator.AddExpertBias).
                    float gg = gateExpsB[e * nFf + ff];
                    float uu = upExpsB[e * nFf + ff];
                    for (int k = 0; k < nEmbd; k++)
                    {
                        gg += x[t * nEmbd + k] * gateExps[(e * nFf + ff) * nEmbd + k];
                        uu += x[t * nEmbd + k] * upExps[(e * nFf + ff) * nEmbd + k];
                    }
                    act[ff] = SwiGluOai(gg, uu, alpha, limit);
                }
                for (int mm = 0; mm < nEmbd; mm++)
                {
                    float dn = downExpsB[e * nEmbd + mm];
                    for (int k = 0; k < nFf; k++) dn += act[k] * downExps[(e * nEmbd + mm) * nFf + k];
                    expected[t * nEmbd + mm] += w[i] * dn;
                }
            }
        }

        if (routerBias != null && (picks[0] != T || picks[nExpert - 1] != 0))
            throw new Exception($"the test's routing is not what it claims: picks [{string.Join(", ", picks)}]");

        // ── GPU via MoEOperator ──
        var registry = new OperatorRegistry(accelerator);
        using var moe = new MoEOperator(registry) { BatchRows = batchRows };
        using var xb = accelerator.Allocate1D(x);
        using var giB = accelerator.Allocate1D(gateInp);
        using var giBb = accelerator.Allocate1D(gateInpB);
        using var geB = accelerator.Allocate1D(gateExps);
        using var geBb = accelerator.Allocate1D(gateExpsB);
        using var ueB = accelerator.Allocate1D(upExps);
        using var ueBb = accelerator.Allocate1D(upExpsB);
        using var deB = accelerator.Allocate1D(downExps);
        using var deBb = accelerator.Allocate1D(downExpsB);
        using var outb = accelerator.Allocate1D<float>(T * nEmbd);
        var pool = new BufferPool(accelerator);
        try
        {
            var inputs = new[]
            {
                new Tensor(xb.View, new[] { T, nEmbd }, "x"),
                new Tensor(giB.View, new[] { nExpert, nEmbd }, "gate_inp"),
                new Tensor(giBb.View, new[] { nExpert }, "gate_inp_b"),
                new Tensor(geB.View, new[] { nExpert, nFf, nEmbd }, "gate_exps"),
                new Tensor(geBb.View, new[] { nFf, nExpert }, "gate_exps_b"),
                new Tensor(ueB.View, new[] { nExpert, nFf, nEmbd }, "up_exps"),
                new Tensor(ueBb.View, new[] { nFf, nExpert }, "up_exps_b"),
                new Tensor(deB.View, new[] { nExpert, nEmbd, nFf }, "down_exps"),
                new Tensor(deBb.View, new[] { nEmbd, nExpert }, "down_exps_b"),
            };
            var ctx = new OnnxOpContext
            {
                Inputs = inputs,
                Outputs = new[] { new Tensor(outb.View, new[] { T, nEmbd }, "out") },
                Attributes = new Dictionary<string, object>
                {
                    ["n_expert"] = (long)nExpert, ["n_expert_used"] = (long)topK, ["n_ff"] = (long)nFf,
                    ["alpha"] = alpha, ["limit"] = limit,
                },
                Pool = pool,
                InputNames = inputs.Select(i => i.Name!).ToArray(),
                Registry = registry,
            };
            // ExecuteAsync = the production (GraphExecutor.RunAsync) path: browser-safe router readback via
            // CopyToHostAsync (sync Execute's GetAsArray1D throws on WebGPU/WebGL/Wasm).
            await moe.ExecuteAsync(ctx);
            await accelerator.SynchronizeAsync();
            var gpu = await outb.CopyToHostAsync<float>(0, T * nEmbd);

            for (int i = 0; i < expected.Length; i++)
                if (!(MathF.Abs(gpu[i] - expected[i]) <= 2e-4f))      // a NaN fails too
                    throw new Exception($"MoE vs CPU reference: token {i / nEmbd}, value {i % nEmbd} is {gpu[i]:G7}, expected {expected[i]:G7} (tolerance 2e-4; {T} tokens, top {topK} of {nExpert}, batches of {batchRows} rows)");
        }
        finally { pool.Dispose(); }
    }
}
