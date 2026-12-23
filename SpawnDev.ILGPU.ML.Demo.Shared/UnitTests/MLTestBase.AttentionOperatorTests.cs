using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// RoPE + FusedAttention OPERATOR tests - the production node path (Resolve -> Execute
/// with attributes), per the gemma4 contract: GQA head grouping, explicit scale
/// (query_pre_attn_scalar), multi-head rows_per_position RoPE, per-layer window/base.
/// Oracles are independent CPU implementations.
/// </summary>
public abstract partial class MLTestBase
{
    [TestMethod]
    public async Task AttnOp_RoPE_MultiHeadRowsPerPosition_MatchesCPU() => await RunTest(async accelerator =>
    {
        // Pre-transpose layout [seq, heads, headDim]: every head of a position rotates
        // by THAT position's angle (rows_per_position = heads).
        const int seq = 6, heads = 3, headDim = 16;
        const float ropeBase = 1000000f; // gemma4 global-layer base
        const int kvOffset = 4;
        var rng = new Random(61);
        var x = new float[seq * heads * headDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

        var expected = (float[])x.Clone();
        int half = headDim / 2;
        for (int s = 0; s < seq; s++)
            for (int h = 0; h < heads; h++)
                for (int i = 0; i < half; i++)
                {
                    long pos = kvOffset + s;
                    double theta = pos / Math.Pow(ropeBase, 2.0 * i / headDim);
                    double c = Math.Cos(theta), sn = Math.Sin(theta);
                    int row = (s * heads + h) * headDim;
                    double x0 = x[row + i], x1 = x[row + i + half];
                    expected[row + i] = (float)(x0 * c - x1 * sn);
                    expected[row + i + half] = (float)(x0 * sn + x1 * c);
                }

        using var inBuf = accelerator.Allocate1D(x);
        using var outBuf = accelerator.Allocate1D<float>(x.Length);
        using var registry = new OperatorRegistry(accelerator);
        var op = registry.Resolve("RoPE");
        var pool = new BufferPool(accelerator);
        op.Execute(new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { seq, heads, headDim }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { seq, heads, headDim }) },
            Attributes = new Dictionary<string, object>
            {
                ["rope_base"] = ropeBase,
                ["kv_offset"] = kvOffset,
                ["rows_per_position"] = heads,
            },
            Pool = pool,
            InputNames = new[] { "x" },
        });
        await accelerator.SynchronizeAsync();
        var got = await outBuf.CopyToHostAsync<float>(0, x.Length);

        AssertCloseQuant(got, expected, 2e-3f, "RoPE op multi-head");
        Console.WriteLine("[AttnOp] RoPE rows_per_position=heads matches CPU oracle");
    });

    [TestMethod]
    public async Task AttnOp_RoPE_FreqFactors_NTK_MatchesCPU() => await RunTest(async accelerator =>
    {
        // gemma4 global layer: base 1e6 + rope_freqs.weight as the OPTIONAL 2nd input.
        // ggml semantics: per-pair theta is DIVIDED by its factor (verified verbatim
        // against llama.cpp rope kernels - freq_factors[i0/2]).
        const int seq = 5, heads = 2, headDim = 16;
        const float ropeBase = 1000000f;
        const int kvOffset = 3;
        int half = headDim / 2;
        var rng = new Random(83);
        var x = new float[seq * heads * headDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var factors = new float[half];
        for (int i = 0; i < half; i++) factors[i] = 1f + i * 0.5f; // 1.0 .. 4.5

        var expected = (float[])x.Clone();
        for (int s = 0; s < seq; s++)
            for (int h = 0; h < heads; h++)
                for (int i = 0; i < half; i++)
                {
                    long pos = kvOffset + s;
                    double theta = pos / (Math.Pow(ropeBase, 2.0 * i / headDim) * factors[i]);
                    double c = Math.Cos(theta), sn = Math.Sin(theta);
                    int row = (s * heads + h) * headDim;
                    double x0 = x[row + i], x1 = x[row + i + half];
                    expected[row + i] = (float)(x0 * c - x1 * sn);
                    expected[row + i + half] = (float)(x0 * sn + x1 * c);
                }

        using var inBuf = accelerator.Allocate1D(x);
        using var ffBuf = accelerator.Allocate1D(factors);
        using var outBuf = accelerator.Allocate1D<float>(x.Length);
        using var registry = new OperatorRegistry(accelerator);
        var op = registry.Resolve("RoPE");
        var pool = new BufferPool(accelerator);
        op.Execute(new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(inBuf.View, new[] { seq, heads, headDim }),
                new Tensor(ffBuf.View, new[] { half }),
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { seq, heads, headDim }) },
            Attributes = new Dictionary<string, object>
            {
                ["rope_base"] = ropeBase,
                ["kv_offset"] = kvOffset,
                ["rows_per_position"] = heads,
            },
            Pool = pool,
            InputNames = new[] { "x", "freq_factors" },
        });
        await accelerator.SynchronizeAsync();
        var got = await outBuf.CopyToHostAsync<float>(0, x.Length);

        AssertCloseQuant(got, expected, 2e-3f, "RoPE op freq_factors");
        Console.WriteLine("[AttnOp] RoPE freq_factors (NTK, theta/ff) matches CPU oracle");
    });

    [TestMethod]
    public async Task AttnOp_FusedAttention_GQA_SWA_MatchesCPU() => await RunTest(async accelerator =>
        // gemma4-shaped: 4 query heads on 2 kv heads, causal + window 4.
        await FusedAttnOpOracle(accelerator, nHeads: 4, kvHeads: 2, seqQ: 10, seqKV: 10,
            headDim: 16, causal: true, window: 4, scale: 0f, kvOffset: 0));

    /// <summary>
    /// The browser's GPU-watchdog chunking of the FusedAttention operator (Lore 12-07: SD 1.5's 32 x 9216 x 9216 self-attention hung an RTX 2060 in
    /// Chrome): with <see cref="Trellis2.DiTKernels.MaxAttentionPairsPerDispatch"/> forced small, the gemma4-shaped GQA + causal + window case runs as
    /// chunks of whole kv groups (cap = one group) and then as query-row chunks of single heads (cap below one head: kv_offset moves with the rows),
    /// each against the CPU oracle. Desktop backends take the one-dispatch path (the chunking is browser-only), so they pass trivially.
    /// </summary>
    [TestMethod]
    public async Task AttnOp_FusedAttention_BrowserChunks_MatchCPU() => await RunTest(async accelerator =>
    {
        long saved = Trellis2.DiTKernels.MaxAttentionPairsPerDispatch;
        try
        {
            Trellis2.DiTKernels.MaxAttentionPairsPerDispatch = 2L * 10 * 10;      // one kv group (2 query heads x 10 x 10): head chunks
            await FusedAttnOpOracle(accelerator, nHeads: 4, kvHeads: 2, seqQ: 10, seqKV: 10, headDim: 16, causal: true, window: 4, scale: 0f, kvOffset: 0);
            Trellis2.DiTKernels.MaxAttentionPairsPerDispatch = 3L * 10;             // 3 query rows of one head: row chunks
            await FusedAttnOpOracle(accelerator, nHeads: 4, kvHeads: 2, seqQ: 10, seqKV: 10, headDim: 16, causal: true, window: 4, scale: 0f, kvOffset: 0);
            await FusedAttnOpOracle(accelerator, nHeads: 2, kvHeads: 2, seqQ: 7, seqKV: 12, headDim: 16, causal: true, window: 0, scale: 0f, kvOffset: 5);
        }
        finally { Trellis2.DiTKernels.MaxAttentionPairsPerDispatch = saved; }
    });

    /// <summary>
    /// Plain attention at the portable-flash head widths runs on DiTKernels' tiled kernels (12-07: the SD 1.5 ONNX UNet's 40 / 80-wide heads were 92.5% of
    /// a 768 x 768 call on the per-query kernel). Against the CPU oracle: widths 40 / 80 / 160, odd sequence lengths (the 256-byte-aligned per-head
    /// copies pad, and the output is copied back), self- and cross-shaped (Sq != Sk), the default scale and an explicit one (the pre-scaled export's
    /// scale = 1 path goes through the q copy at the ratio). Where those kernels do not run (WebGL, the CPU accelerator) the operator keeps its own.
    /// </summary>
    [TestMethod]
    public async Task AttnOp_FusedAttention_TiledFlashRoute_MatchesCPU() => await RunTest(async accelerator =>
    {
        await FusedAttnOpOracle(accelerator, nHeads: 3, kvHeads: 3, seqQ: 33, seqKV: 33, headDim: 40, causal: false, window: 0, scale: 0f, kvOffset: 0);
        await FusedAttnOpOracle(accelerator, nHeads: 2, kvHeads: 2, seqQ: 29, seqKV: 7, headDim: 80, causal: false, window: 0, scale: 1f, kvOffset: 0);
        await FusedAttnOpOracle(accelerator, nHeads: 2, kvHeads: 2, seqQ: 17, seqKV: 19, headDim: 160, causal: false, window: 0, scale: 0.05f, kvOffset: 0);
    });

    /// <summary>
    /// The head widths 40 / 64 / 72 / 80 / 160 on the tensor cores at fp32 accuracy (Trellis2.MmaAttentionWidths, 12-08; 64 and 72 12-22): DiTKernels.TryAttentionHeadMajor
    /// against a float64 oracle, the sm_80 kernels (m16n8k16 with an m16n8k8 tail at 40) and the Turing ones (m16n8k8 only, forced on an sm_80+ card so
    /// their arithmetic is gated where no RTX 20 card is). Shapes cross both tiles (128 queries, 32 keys) with ragged ends, self- and cross-shaped, an
    /// explicit scale, and keys with a large common part (what the centring is for; 600 keys: more than its 256-key sample). The portable fp32 flash kernel (the tensor cores off; FusedAttentionKernel at 72, where there is none) is the
    /// control: the tensor-core error must be no worse than twice it. The forced Turing run must load no sm_80-only kernel. CUDA sm_75+.
    /// </summary>
    [TestMethod]
    public async Task Attn_WidthTensorCores_MatchFloat64() => await RunTest(async accelerator =>
    {
        if (!SpawnDev.ILGPU.ML.Kernels.CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        var notes = new List<string>();
        var cases = new (int H, int Sq, int Sk, int D, float Scale)[] { (2, 150, 150, 40, 0f), (3, 137, 70, 80, 0f), (2, 129, 161, 160, 0.05f), (1, 33, 9, 40, 1f), (1, 40, 600, 80, 0f), (3, 150, 150, 80, -1f),
            (2, 150, 150, 72, 0f), (1, 40, 600, 72, 0.05f), (3, 137, 70, 72, -1f), (2, 129, 161, 64, 0f), (1, 33, 9, 64, 1f), (3, 150, 150, 64, -1f) };   // 600 keys: past the centring mean's 256-key sample; scale -1: the last head 256x quieter (per-head scales)
        bool saved = Trellis2.DiTKernels.ForceSm75WidthKernels, saved64 = Trellis2.DiTKernels.TensorCoreWidth64; using var _any = Width64AtAnyLength();
        try
        {
            foreach (var (H, Sq, Sk, D, scaleIn) in cases)
            {
                var rng = new Random(1000 + D + Sq);
                float[] R(int n, float off) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * 1.5f + off; return a; }
                var q = R(H * Sq * D, 0f); var k = R(H * Sk * D, 3f); var v = R(H * Sk * D, 0f);
                bool quiet = scaleIn < 0; float scale = quiet ? 0f : scaleIn;
                if (quiet)      // the last head's q, k, v all 256x smaller: one scale shared across heads would leave it 8 bits short
                {
                    for (int i = (H - 1) * Sq * D; i < H * Sq * D; i++) q[i] *= 1f / 256f;
                    for (int i = (H - 1) * Sk * D; i < H * Sk * D; i++) { k[i] *= 1f / 256f; v[i] *= 1f / 256f; }
                }
                double sc = scale > 0 ? scale : 1 / Math.Sqrt(D);
                var expected = new double[q.Length];
                for (int h = 0; h < H; h++)
                    for (int i = 0; i < Sq; i++)
                    {
                        var sj = new double[Sk]; double m = double.NegativeInfinity;
                        for (int j = 0; j < Sk; j++)
                        {
                            double dot = 0; for (int e = 0; e < D; e++) dot += (double)q[(h * Sq + i) * D + e] * k[(h * Sk + j) * D + e];
                            sj[j] = dot * sc; m = Math.Max(m, sj[j]);
                        }
                        double z = 0; for (int j = 0; j < Sk; j++) { sj[j] = Math.Exp(sj[j] - m); z += sj[j]; }
                        for (int e = 0; e < D; e++)
                        {
                            double acc = 0; for (int j = 0; j < Sk; j++) acc += sj[j] * v[(h * Sk + j) * D + e];
                            expected[(h * Sq + i) * D + e] = acc / z;
                        }
                    }
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v);
                using var ob = accelerator.Allocate1D<float>(q.Length);
                async Task<double> Run(bool tensorCores, bool sm75)
                {
                    Trellis2.DiTKernels.ForceSm75WidthKernels = sm75;
                    var dit = new Trellis2.DiTKernels(accelerator) { WidthTensorCoreAttention = tensorCores };
                    ob.MemSetToZero(); Trellis2.DiTKernels.TensorCoreWidth64 = tensorCores;
                    if (!tensorCores && D == 72)
                    {
                        using var fa = new Kernels.FusedAttentionKernel(accelerator);
                        fa.ForwardStrided<float>(qb.View, kb.View, vb.View, ob.View, H, H, Sq, Sk, D, false, int.MaxValue, 0, scale, Sk * D, null, 0, false, false, false);
                        await accelerator.SynchronizeAsync();
                    }
                    else if (!dit.TryAttentionHeadMajor(qb.View, kb.View, vb.View, ob.View, H, Sq, Sk, D, scale)) throw new Exception($"D={D}: TryAttentionHeadMajor declined");
                    // the Turing path must not LOAD any sm_80 kernel: this card's JIT accepts their PTX, an RTX 20 card's does not (Lore 12-08, local.13:
                    // SplitPairs' cvt.rn.f16x2.f32 failed at the first SD attention on a 2060)
                    if (tensorCores && sm75 && dit.LoadedSm80ExactKernels) throw new Exception($"D={D}: the sm_75 path loaded an sm_80-only kernel");
                    var got = await ob.CopyToHostAsync<float>();
                    // max error relative to each head's own largest |output| (a quiet head's absolute error would hide among the loud ones')
                    double err = 0;
                    for (int h = 0; h < H; h++)
                    {
                        double mx = 1e-30; for (int i = h * Sq * D; i < (h + 1) * Sq * D; i++) mx = Math.Max(mx, Math.Abs(expected[i]));
                        for (int i = h * Sq * D; i < (h + 1) * Sq * D; i++) err = Math.Max(err, Math.Abs(got[i] - expected[i]) / mx);
                    }
                    return err;
                }
                bool newer = SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(accelerator);   // a Turing card has only the sm_75 kernels: asked for the others, it runs those
                double ePortable = await Run(false, false), eSm80 = newer ? await Run(true, false) : 0, eSm75 = await Run(true, true);
                notes.Add($"H{H} {Sq}x{Sk} D{D} scale {scale}{(quiet ? " quiet head" : "")}: max rel err portable fp32 {ePortable:E2}, tensor cores {(newer ? $"sm80 {eSm80:E2}, " : "")}sm75 {eSm75:E2}");
                double tol = Math.Max(2 * ePortable, 2e-6);
                if (eSm80 > tol || eSm75 > tol) throw new Exception($"D={D}: tensor-core error over {tol:E2}. " + string.Join("; ", notes));
            }
        }
        finally { Trellis2.DiTKernels.ForceSm75WidthKernels = saved; Trellis2.DiTKernels.TensorCoreWidth64 = saved64; }
        Console.WriteLine("[WidthTC] " + string.Join("; ", notes));
        return string.Join("; ", notes);
    });

    [TestMethod]
    public async Task AttnOp_FusedAttention_ExplicitScale_MatchesCPU() => await RunTest(async accelerator =>
        // gemma's query_pre_attn_scalar path: scale != 1/sqrt(headDim).
        await FusedAttnOpOracle(accelerator, nHeads: 2, kvHeads: 2, seqQ: 6, seqKV: 6,
            headDim: 16, causal: true, window: 0, scale: 0.0883883476f, kvOffset: 0));

    [TestMethod]
    public async Task AttnOp_FusedAttention_GQA_DecodeShape_MatchesCPU() => await RunTest(async accelerator =>
        // Single-token decode: 1 kv head (gemma4 global layer), query at cache position 11.
        await FusedAttnOpOracle(accelerator, nHeads: 4, kvHeads: 1, seqQ: 1, seqKV: 12,
            headDim: 32, causal: true, window: 0, scale: 0f, kvOffset: 11));

    /// <summary>
    /// A training graph's attention (GraphAutograd marks it train_tc = 1) on the tensor-core flash kernel: seq-major q / k / v / out, head dim 128,
    /// causal GQA, 150 rows (crossing the kernel's 128-row tile), against the float64 CPU oracle; and the same node unmarked (the generic
    /// kernel) as the control. CUDA sm_80+. Added 2026-11-05.
    /// </summary>
    [TestMethod]
    public async Task AttnOp_FusedAttention_TrainTensorCore_MatchesCPU() => await RunTest(async accelerator =>
    {
        if (!SpawnDev.ILGPU.ML.Kernels.CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        const int nHeads = 4, kvHeads = 2, seq = 150, hd = 128;
        var rng = new Random(905);
        float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
        var q = R(seq * nHeads * hd); var k = R(seq * kvHeads * hd); var v = R(seq * kvHeads * hd);
        double sc = 1 / Math.Sqrt(hd);
        var expected = new float[q.Length];
        for (int h = 0; h < nHeads; h++)
        {
            int kvh = h / (nHeads / kvHeads);
            for (int i = 0; i < seq; i++)
            {
                var s = new double[i + 1]; double m = double.NegativeInfinity;
                for (int j = 0; j <= i; j++)
                {
                    double dot = 0; for (int e = 0; e < hd; e++) dot += q[(i * nHeads + h) * hd + e] * k[(j * kvHeads + kvh) * hd + e];
                    s[j] = dot * sc; m = Math.Max(m, s[j]);
                }
                double z = 0; for (int j = 0; j <= i; j++) z += Math.Exp(s[j] - m);
                for (int e = 0; e < hd; e++)
                {
                    double a = 0; for (int j = 0; j <= i; j++) a += Math.Exp(s[j] - m) / z * v[(j * kvHeads + kvh) * hd + e];
                    expected[(i * nHeads + h) * hd + e] = (float)a;
                }
            }
        }
        using var qBuf = accelerator.Allocate1D(q); using var kBuf = accelerator.Allocate1D(k); using var vBuf = accelerator.Allocate1D(v);
        using var outBuf = accelerator.Allocate1D<float>(expected.Length);
        using var registry = new OperatorRegistry(accelerator);
        var op = registry.Resolve("FusedAttention");
        var pool = new BufferPool(accelerator);
        var notes = new List<string>();
        bool savedForce = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma;
        try
        {
        // (train_tc, force the Turing kernel): the sm_80 kernel, the sm_75 kernel, then the generic kernel as the control
        foreach (var (tc, forceSm75) in new[] { (1, false), (1, true), (0, false) })
        {
            SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = forceSm75;
            op.Execute(new OnnxOpContext
            {
                Inputs = new[] { new Tensor(qBuf.View, new[] { 1, seq, nHeads, hd }), new Tensor(kBuf.View, new[] { 1, seq, kvHeads, hd }), new Tensor(vBuf.View, new[] { 1, seq, kvHeads, hd }) },
                Outputs = new[] { new Tensor(outBuf.View, new[] { 1, seq, nHeads, hd }) },
                Attributes = new Dictionary<string, object>
                {
                    ["n_heads"] = nHeads, ["n_kv_heads"] = kvHeads, ["head_dim"] = hd, ["causal"] = 1, ["window"] = 0, ["scale"] = 0f, ["kv_offset"] = 0,
                    ["seq_major_out"] = 1, ["seq_major_q"] = 1, ["seq_major_kv"] = 1, ["train_tc"] = tc,
                },
                Pool = pool,
                InputNames = new[] { "q", "k", "v" },
            });
            await accelerator.SynchronizeAsync();
            var got = await outBuf.CopyToHostAsync<float>(0, expected.Length);
            double worst = 0; for (int i = 0; i < got.Length; i++) worst = Math.Max(worst, Math.Abs(got[i] - expected[i]));
            notes.Add($"train_tc={tc}{(forceSm75 ? " sm75" : "")}: max |diff| {worst:E2}");
            // f16 Q, K, V and P with fp32 accumulation (the batch decoder's prefill kernel); the generic kernel is fp32
            // MEASURED 2026-11-05 CUDA: train_tc 2.8e-4, generic 1.2e-7
            if (worst > (tc == 1 ? 2e-3 : 2e-4)) throw new Exception($"FusedAttention train_tc={tc} differs from the CPU oracle: " + string.Join("; ", notes));
        }
        }
        finally { SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = savedForce; }
        var line = "FusedAttention seq-major hd 128, 150 rows: " + string.Join("; ", notes);
        Console.WriteLine("[AttnOp] " + line);
        return line;
    });

    private static async Task FusedAttnOpOracle(Accelerator accelerator,
        int nHeads, int kvHeads, int seqQ, int seqKV, int headDim,
        bool causal, int window, float scale, int kvOffset)
    {
        var rng = new Random(71 + nHeads + window);
        var q = new float[nHeads * seqQ * headDim];
        var k = new float[kvHeads * seqKV * headDim];
        var v = new float[kvHeads * seqKV * headDim];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < k.Length; i++) k[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);

        float effScale = scale > 0f ? scale : 1f / MathF.Sqrt(headDim);
        long effWindow = window <= 0 ? long.MaxValue : window;
        int group = nHeads / kvHeads;

        var expected = new float[nHeads * seqQ * headDim];
        for (int h = 0; h < nHeads; h++)
        {
            int kvh = h / group;
            for (int sq = 0; sq < seqQ; sq++)
            {
                long qPos = kvOffset + sq;
                var scores = new double[seqKV];
                var valid = new bool[seqKV];
                double max = double.NegativeInfinity;
                for (int kv = 0; kv < seqKV; kv++)
                {
                    valid[kv] = (!causal || kv <= qPos) && kv > qPos - effWindow;
                    if (!valid[kv]) continue;
                    double dot = 0;
                    for (int dd = 0; dd < headDim; dd++)
                        dot += q[(h * seqQ + sq) * headDim + dd] * k[(kvh * seqKV + kv) * headDim + dd];
                    scores[kv] = dot * effScale;
                    if (scores[kv] > max) max = scores[kv];
                }
                double sum = 0;
                for (int kv = 0; kv < seqKV; kv++)
                    if (valid[kv]) sum += Math.Exp(scores[kv] - max);
                for (int dd = 0; dd < headDim; dd++)
                {
                    double acc = 0;
                    for (int kv = 0; kv < seqKV; kv++)
                        if (valid[kv])
                            acc += Math.Exp(scores[kv] - max) / sum * v[(kvh * seqKV + kv) * headDim + dd];
                    expected[(h * seqQ + sq) * headDim + dd] = (float)acc;
                }
            }
        }

        using var qBuf = accelerator.Allocate1D(q);
        using var kBuf = accelerator.Allocate1D(k);
        using var vBuf = accelerator.Allocate1D(v);
        using var outBuf = accelerator.Allocate1D<float>(expected.Length);
        using var registry = new OperatorRegistry(accelerator);
        var op = registry.Resolve("FusedAttention");
        var pool = new BufferPool(accelerator);
        op.Execute(new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(qBuf.View, new[] { nHeads, seqQ, headDim }),
                new Tensor(kBuf.View, new[] { kvHeads, seqKV, headDim }),
                new Tensor(vBuf.View, new[] { kvHeads, seqKV, headDim }),
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { nHeads, seqQ, headDim }) },
            Attributes = new Dictionary<string, object>
            {
                ["n_heads"] = nHeads,
                ["n_kv_heads"] = kvHeads,
                ["head_dim"] = headDim,
                ["causal"] = causal ? 1 : 0,
                ["window"] = window,
                ["scale"] = scale,
                ["kv_offset"] = kvOffset,
            },
            Pool = pool,
            InputNames = new[] { "q", "k", "v" },
        });
        await accelerator.SynchronizeAsync();
        var got = await outBuf.CopyToHostAsync<float>(0, expected.Length);

        AssertCloseQuant(got, expected, 2e-3f,
            $"FusedAttention op GQA {nHeads}/{kvHeads} window={window} scale={scale}");
        Console.WriteLine($"[AttnOp] FusedAttention nH={nHeads} kvH={kvHeads} window={window} " +
            $"scale={(scale > 0 ? scale.ToString("F4") : "default")} kvOffset={kvOffset}: matches CPU oracle");
    }

    /// <summary>Warp-cooperative REGISTER per-query attention (FusedAttentionKernel.EnableRegisterAttention) matches
    /// the CPU oracle. CUDA-only (warp==32 + Warp.Shuffle, the gate); other backends keep the shared-slice. hd=64 is
    /// a multiple of RegTileD(16) → 4 lanes/query. GQA + a multi-query + kvOffset shape exercises the bases.</summary>
    [TestMethod]
    public async Task Attn_RegisterPerQuery_MatchesCpu_Cuda() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda)
        { Console.WriteLine($"[Attn] register per-query: CUDA-only, skipped on {accelerator.AcceleratorType}"); return; }

        const int nHeads = 4, kvHeads = 2, seqQ = 3, seqKV = 20, kvOffset = 5;
        const bool causal = true; const int window = 0; const float scale = 0f;
        foreach (int headDim in new[] { 64, 128, 256 })  // nLanes = hd/16 = 4, 8, 16 lanes/query
        {
        var rng = new Random(417 + headDim);
        var q = new float[nHeads * seqQ * headDim];
        var k = new float[kvHeads * seqKV * headDim];
        var v = new float[kvHeads * seqKV * headDim];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < k.Length; i++) k[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);

        float effScale = scale > 0f ? scale : 1f / MathF.Sqrt(headDim);
        long effWindow = window <= 0 ? long.MaxValue : window;
        int group = nHeads / kvHeads;
        var expected = new float[nHeads * seqQ * headDim];
        for (int h = 0; h < nHeads; h++)
        {
            int kvh = h / group;
            for (int sq = 0; sq < seqQ; sq++)
            {
                long qPos = kvOffset + sq;
                var scores = new double[seqKV]; var valid = new bool[seqKV]; double max = double.NegativeInfinity;
                for (int kv = 0; kv < seqKV; kv++)
                {
                    valid[kv] = (!causal || kv <= qPos) && kv > qPos - effWindow;
                    if (!valid[kv]) continue;
                    double dot = 0;
                    for (int dd = 0; dd < headDim; dd++)
                        dot += q[(h * seqQ + sq) * headDim + dd] * k[(kvh * seqKV + kv) * headDim + dd];
                    scores[kv] = dot * effScale; if (scores[kv] > max) max = scores[kv];
                }
                double sum = 0;
                for (int kv = 0; kv < seqKV; kv++) if (valid[kv]) sum += Math.Exp(scores[kv] - max);
                for (int dd = 0; dd < headDim; dd++)
                {
                    double acc = 0;
                    for (int kv = 0; kv < seqKV; kv++)
                        if (valid[kv]) acc += Math.Exp(scores[kv] - max) / sum * v[(kvh * seqKV + kv) * headDim + dd];
                    expected[(h * seqQ + sq) * headDim + dd] = (float)acc;
                }
            }
        }

        using var qBuf = accelerator.Allocate1D(q);
        using var kBuf = accelerator.Allocate1D(k);
        using var vBuf = accelerator.Allocate1D(v);
        using var outBuf = accelerator.Allocate1D<float>(expected.Length);
        using var fa = new Kernels.FusedAttentionKernel(accelerator);
        bool saved = Kernels.FusedAttentionKernel.EnableRegisterAttention, split = Kernels.FusedAttentionKernel.EnableSplitKeys;
        try
        {
            Kernels.FusedAttentionKernel.EnableRegisterAttention = true; Kernels.FusedAttentionKernel.EnableSplitKeys = false;
            // Contiguous K/V store ([kvHeads, seqKV, hd]): kvRowStride = seqKV*hd, seq-major flags default off.
            fa.ForwardStrided<float>(qBuf.View, kBuf.View, vBuf.View, outBuf.View,
                nHeads, kvHeads, seqQ, seqKV, headDim, causal, window <= 0 ? int.MaxValue : window,
                kvOffset, scale, seqKV * headDim);
            await accelerator.SynchronizeAsync();
        }
        finally { Kernels.FusedAttentionKernel.EnableRegisterAttention = saved; Kernels.FusedAttentionKernel.EnableSplitKeys = split; }
        var got = await outBuf.CopyToHostAsync<float>(0, expected.Length);

        AssertCloseQuant(got, expected, 2e-3f, $"register per-query attention hd={headDim} vs CPU oracle");
        Console.WriteLine($"[Attn] register per-query nH={nHeads} kvH={kvHeads} hd={headDim} ({headDim / 16} lanes/query): matches CPU oracle");
        }
    });
}
