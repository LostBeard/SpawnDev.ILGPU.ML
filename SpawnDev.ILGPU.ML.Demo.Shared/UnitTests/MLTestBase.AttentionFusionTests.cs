using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Verifies the GraphOptimizer self-attention fusion pass (Plans/...): the standard diffusers/torch decomposed
/// self-attention subgraph (K→Transpose, Q·Kᵀ MatMul → Mul(scale) → Add(zero-bias) → Softmax → Cast → probs·V
/// MatMul) is rewritten into ONE flash-style FusedAttention node — and the FUSED graph produces the same result
/// as a CPU reference attention on every backend. This is the SD-UNet memory win (the [B·H,S,S] scores are
/// never materialized). Mirrors the exact SD-Turbo down_block.0/attn1 pattern (mask is identically zero).
/// </summary>
public abstract partial class MLTestBase
{
    private static GraphNode N(string op, string[] ins, string[] outs, Dictionary<string, JsonElement>? attrs = null)
        => new() { OpType = op, Inputs = ins.ToList(), Outputs = outs.ToList(), Attributes = attrs };

    // CPU reference: out[h,i,:] = sum_j softmax_j(scale * Q[h,i,·]·K[h,j,·]) * V[h,j,:]
    private static float[] AttentionCpu(float[] q, float[] k, float[] v, int heads, int seq, int hd, float scale)
    {
        var o = new float[heads * seq * hd];
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < seq; i++)
            {
                var sc = new double[seq];
                double mx = double.NegativeInfinity;
                for (int j = 0; j < seq; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < hd; d++) dot += q[(h * seq + i) * hd + d] * (double)k[(h * seq + j) * hd + d];
                    sc[j] = dot * scale; if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0;
                for (int j = 0; j < seq; j++) { sc[j] = Math.Exp(sc[j] - mx); sum += sc[j]; }
                for (int d = 0; d < hd; d++)
                {
                    double acc = 0;
                    for (int j = 0; j < seq; j++) acc += sc[j] / sum * v[(h * seq + j) * hd + d];
                    o[(h * seq + i) * hd + d] = (float)acc;
                }
            }
        return o;
    }

    [TestMethod]
    public async Task AttentionFusion_FusedMatchesCpu_AllBackends() => await RunTest(async accelerator =>
    {
        const int heads = 2, seq = 6, hd = 4;
        const float scale = 0.5f;
        var je0 = JsonSerializer.SerializeToElement(0);
        var perm = JsonSerializer.SerializeToElement(new[] { 0, 2, 1 });   // transpose last two dims
        var axisNeg1 = JsonSerializer.SerializeToElement(-1);

        // Decomposed self-attention matching SD-Turbo down_block.0/attn1 (scale Mul + zero-bias Add + Softmax).
        var graph = new ModelGraph
        {
            Name = "attn_fuse_test",
            Inputs = new()
            {
                new() { Name = "Q", Shape = new[] { heads, seq, hd } },
                new() { Name = "K", Shape = new[] { heads, seq, hd } },
                new() { Name = "V", Shape = new[] { heads, seq, hd } },
            },
            Outputs = new() { new() { Name = "attn_out", Shape = new[] { heads, seq, hd } } },
            Initializers = new() { ["scale_c"] = new[] { 1 }, ["zero_bias"] = new[] { 1 } },
            Nodes = new()
            {
                N("Transpose", new[] { "K" }, new[] { "Kt" }, new() { ["perm"] = perm }),
                N("MatMul", new[] { "Q", "Kt" }, new[] { "scores" }),
                N("Mul", new[] { "scores", "scale_c" }, new[] { "scaled" }),
                N("Add", new[] { "scaled", "zero_bias" }, new[] { "biased" }),
                N("Softmax", new[] { "biased" }, new[] { "probs" }, new() { ["axis"] = axisNeg1 }),
                N("Cast", new[] { "probs" }, new[] { "probs_c" }, new() { ["to"] = JsonSerializer.SerializeToElement(1) }),
                N("MatMul", new[] { "probs_c", "V" }, new[] { "attn_out" }),
            },
        };
        // The scale constant must be resolvable at fusion time (FloatConstantData), like a real Constant-as-init.
        graph.FloatConstantData = new() { ["scale_c"] = new[] { scale }, ["zero_bias"] = new[] { 0f } };
        graph.ConstantData = new() { ["scale_c"] = new[] { 0 }, ["zero_bias"] = new[] { 0 } };

        // ── Rewrite assertions: the pass must fire and collapse the core into one FusedAttention node. ──
        var optimized = GraphOptimizer.Optimize(graph);
        int fused = optimized.Nodes.Count(n => n.OpType == "FusedAttention");
        if (fused != 1) throw new Exception($"expected 1 FusedAttention node, got {fused} on {BackendName}");
        if (optimized.Nodes.Any(n => n.OpType is "Softmax" or "Transpose"))
            throw new Exception($"fusion left Softmax/Transpose behind on {BackendName}");
        var fa = optimized.Nodes.First(n => n.OpType == "FusedAttention");
        if (fa.Inputs[0] != "Q" || fa.Inputs[1] != "K" || fa.Inputs[2] != "V" || fa.Outputs[0] != "attn_out")
            throw new Exception($"FusedAttention wiring wrong: in=[{string.Join(",", fa.Inputs)}] out={fa.Outputs[0]} on {BackendName}");
        float faScale = fa.Attributes!["scale"].GetSingle();
        if (MathF.Abs(faScale - scale) > 1e-6f) throw new Exception($"fused scale {faScale} != {scale} on {BackendName}");

        // ── Execution equivalence: run the FUSED graph, compare to the CPU reference. ──
        var rng = new Random(909);
        var q = RandFloats(heads * seq * hd, rng);
        var k = RandFloats(heads * seq * hd, rng);
        var v = RandFloats(heads * seq * hd, rng);
        var expected = AttentionCpu(q, k, v, heads, seq, hd, scale);

        var registry = new OperatorRegistry(accelerator);
        var compiled = new GraphCompiler(registry).Compile(graph);   // Compile re-runs Optimize internally
        using var pool = new BufferPool(accelerator);
        using var ex = new GraphExecutor(accelerator, compiled, new Dictionary<string, Tensor>());
        using var qB = accelerator.Allocate1D(q);
        using var kB = accelerator.Allocate1D(k);
        using var vB = accelerator.Allocate1D(v);
        int n = heads * seq * hd;
        using var host = accelerator.Allocate1D<float>(n);
        var outs = await ex.RunAsync(new Dictionary<string, Tensor>
        {
            ["Q"] = new Tensor(qB.View, new[] { heads, seq, hd }),
            ["K"] = new Tensor(kB.View, new[] { heads, seq, hd }),
            ["V"] = new Tensor(vB.View, new[] { heads, seq, hd }),
        });
        await host.View.CopyFromAsync(outs["attn_out"].Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        var got = await host.CopyToHostAsync<float>(0, n);

        float worst = 0;
        for (int i = 0; i < n; i++) worst = MathF.Max(worst, MathF.Abs(got[i] - expected[i]));
        if (worst > 2e-3f)
            throw new Exception($"fused attention diverged from CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
        Console.WriteLine($"[AttentionFusion] fused graph matches CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
    });

    private static float[] RandFloats(int n, Random rng)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        return a;
    }

    /// <summary>
    /// DINOv2/DAv3 export form: Q and K are PRE-SCALED before the QK^T MatMul by the SAME runtime-computed
    /// scalar (s = sqrt(1/sqrt(head_dim)) via a Shape → Slice(-1,MAX) → Cast → Sqrt → Div → Sqrt chain), the
    /// K side as Mul(Transpose(K), s), and there is NO scale node between the MatMul and the Softmax. The
    /// fusion must (a) prove s is scalar (the Slice-of-Shape rule), (b) commute the K-side Mul with the
    /// Transpose (retarget the Mul to un-transposed K, drop the Transpose), and (c) emit scale=1.0 - the
    /// kernel's 1/sqrt(hd) default would double-scale. Numeric gate: fused graph vs CPU reference at the
    /// chain's true total scale s² = 1/sqrt(hd). This is the exact structure of all 12 DAv3-Small blocks.
    /// </summary>
    [TestMethod]
    public async Task AttentionFusion_PreScaledQK_DAv3Form_FusedMatchesCpu_AllBackends() => await RunTest(async accelerator =>
    {
        const int heads = 2, seq = 6, hd = 4;
        float expectedTotalScale = 1f / MathF.Sqrt(hd); // s² where s = sqrt(1/sqrt(hd))
        var axisNeg1 = JsonSerializer.SerializeToElement(-1);
        // The scale chain is RUNTIME-computed from Shape(K) like the real export (a fully const-derived
        // chain gets constant-folded and its intermediates then have no backing tensors), but uses
        // Gather(idx=3) instead of the export's Slice(-1,MAX): positive-index Gather-of-Shape is the
        // bog-standard runtime form, deterministic on every backend, and hits IsProvablyScalar's Gather
        // rule. s = sqrt(1/sqrt(shape[3]=4)) -> total s² = 0.5. The export's exact Slice(-1,MAX) chain is
        // covered structurally by AttentionFusion_PreScaledQK_SliceShapeScaleChain_FusesStatically below
        // and end-to-end by the DAv3 rig (its indices are int64-typed initializers there).
        var graph = new ModelGraph
        {
            Name = "attn_fuse_dav3_prescaled",
            Inputs = new()
            {
                new() { Name = "Q", Shape = new[] { 1, heads, seq, hd } },
                new() { Name = "K", Shape = new[] { 1, heads, seq, hd } },
                new() { Name = "V", Shape = new[] { 1, heads, seq, hd } },
            },
            Outputs = new() { new() { Name = "attn_out", Shape = new[] { 1, heads, seq, hd } } },
            Initializers = new() { ["c_idx3"] = new[] { 1 }, ["c_one"] = new[] { 1 } },
            Nodes = new()
            {
                // s = sqrt(1 / sqrt(head_dim)) - computed at RUNTIME from Shape(K), like the real export.
                N("Shape", new[] { "K" }, new[] { "kshape" }),
                N("Gather", new[] { "kshape", "c_idx3" }, new[] { "hd_i" }, new() { ["axis"] = JsonSerializer.SerializeToElement(0) }),
                N("Cast", new[] { "hd_i" }, new[] { "hd_f" }, new() { ["to"] = JsonSerializer.SerializeToElement(1) }),
                N("Sqrt", new[] { "hd_f" }, new[] { "sqrt_hd" }),
                N("Div", new[] { "c_one", "sqrt_hd" }, new[] { "inv_sqrt_hd" }),
                N("Sqrt", new[] { "inv_sqrt_hd" }, new[] { "s" }),
                // Pre-scaled Q and K; K transposed BEFORE its scale Mul (the guard-killing order).
                N("Mul", new[] { "Q", "s" }, new[] { "qs" }),
                N("Transpose", new[] { "K" }, new[] { "kt" }, new() { ["perm"] = JsonSerializer.SerializeToElement(new[] { 0, 1, 3, 2 }) }),
                N("Mul", new[] { "kt", "s" }, new[] { "kts" }),
                N("MatMul", new[] { "qs", "kts" }, new[] { "scores" }),
                N("Softmax", new[] { "scores" }, new[] { "probs" }, new() { ["axis"] = axisNeg1 }),
                N("MatMul", new[] { "probs", "V" }, new[] { "attn_out" }),
            },
            ConstantData = new() { ["c_idx3"] = new[] { 3 }, ["c_one"] = new[] { 1 } },
            FloatConstantData = new() { ["c_idx3"] = new[] { 3f }, ["c_one"] = new[] { 1f } },
        };

        var optimized = GraphOptimizer.Optimize(graph);
        int fused = optimized.Nodes.Count(n => n.OpType == "FusedAttention");
        if (fused != 1) throw new Exception($"expected 1 FusedAttention node, got {fused} on {BackendName}");
        if (optimized.Nodes.Any(n => n.OpType is "Softmax" or "Transpose"))
            throw new Exception($"fusion left Softmax/Transpose behind on {BackendName}");
        var fa = optimized.Nodes.First(n => n.OpType == "FusedAttention");
        if (fa.Inputs[0] != "qs" || fa.Inputs[1] != "kts" || fa.Inputs[2] != "V")
            throw new Exception($"FusedAttention wiring wrong: in=[{string.Join(",", fa.Inputs)}] on {BackendName}");
        float faScale = fa.Attributes!["scale"].GetSingle();
        if (MathF.Abs(faScale - 1f) > 1e-6f)
            throw new Exception($"pre-scaled form must fuse with scale=1.0 (graph scaling lives in the Muls), got {faScale} on {BackendName}");
        // The K-side Mul must be RETARGETED to the un-transposed K (the commute rewrite).
        var kMul = optimized.Nodes.First(n => n.OpType == "Mul" && n.Outputs[0] == "kts");
        if (kMul.Inputs[0] != "K")
            throw new Exception($"K-side Mul not retargeted to un-transposed K: in=[{string.Join(",", kMul.Inputs)}] on {BackendName}");

        // Numeric gate through the real Compile→Execute path (the runtime s-chain executes too).
        var rng = new Random(31337);
        var q = RandFloats(heads * seq * hd, rng);
        var k = RandFloats(heads * seq * hd, rng);
        var v = RandFloats(heads * seq * hd, rng);
        var expected = AttentionCpu(q, k, v, heads, seq, hd, expectedTotalScale);

        var registry = new OperatorRegistry(accelerator);
        var compiled = new GraphCompiler(registry).Compile(graph);
        using var pool = new BufferPool(accelerator);
        // The runtime s-chain (Shape -> Gather -> ... -> Sqrt) STAYS in the fused graph and executes, so its
        // small constant initializers must exist as real tensors (production uploads every initializer).
        using var cIdx3 = accelerator.Allocate1D(new[] { 3f });
        using var cOne = accelerator.Allocate1D(new[] { 1f });
        var weights = new Dictionary<string, Tensor>
        {
            ["c_idx3"] = new Tensor(cIdx3.View, new[] { 1 }),
            ["c_one"] = new Tensor(cOne.View, new[] { 1 }),
        };
        using var ex = new GraphExecutor(accelerator, compiled, weights);
        using var qB = accelerator.Allocate1D(q);
        using var kB = accelerator.Allocate1D(k);
        using var vB = accelerator.Allocate1D(v);
        int n = heads * seq * hd;
        using var host = accelerator.Allocate1D<float>(n);
        var outs = await ex.RunAsync(new Dictionary<string, Tensor>
        {
            ["Q"] = new Tensor(qB.View, new[] { 1, heads, seq, hd }),
            ["K"] = new Tensor(kB.View, new[] { 1, heads, seq, hd }),
            ["V"] = new Tensor(vB.View, new[] { 1, heads, seq, hd }),
        });
        await host.View.CopyFromAsync(outs["attn_out"].Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        var got = await host.CopyToHostAsync<float>(0, n);

        float worst = 0;
        for (int i = 0; i < n; i++) worst = MathF.Max(worst, MathF.Abs(got[i] - expected[i]));
        if (worst > 2e-3f)
            throw new Exception($"DAv3-form fused attention diverged from CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
        Console.WriteLine($"[AttentionFusion] DAv3 pre-scaled form fused graph matches CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
    });

    /// <summary>
    /// torch's decomposed <c>scaled_dot_product_attention</c> export (a420/stable-diffusion-v1-5_onnx, 12-07: SD 1.5 at 768^2 batch 2 asked WebGPU for a
    /// 4 GB scores tensor because this form was not fused): Q and K arrive as [B, S, H, D] reshapes; Q = Transpose([0,2,1,3]) * sqrt(scale), K^T made in
    /// ONE transpose (perm [0,2,3,1]) and THEN multiplied by sqrt(scale); MatMul straight into Softmax. The fusion must rewrite the K transpose to
    /// [0,2,1,3] (K itself), keep both scale Muls (a scalar commutes with the transpose) and emit scale 1. Numeric gate against the CPU reference
    /// at the total scale 1/sqrt(hd).
    /// </summary>
    [TestMethod]
    public async Task AttentionFusion_TorchSdpaForm_PreScaledSeqMajorK_FusedMatchesCpu_AllBackends() => await RunTest(async accelerator =>
    {
        const int heads = 2, seq = 6, hd = 4;
        var axisNeg1 = JsonSerializer.SerializeToElement(-1);
        var graph = new ModelGraph
        {
            Name = "attn_fuse_torch_sdpa",
            Inputs = new()
            {
                new() { Name = "Q4", Shape = new[] { 1, seq, heads, hd } },
                new() { Name = "K4", Shape = new[] { 1, seq, heads, hd } },
                new() { Name = "V", Shape = new[] { 1, heads, seq, hd } },
            },
            Outputs = new() { new() { Name = "attn_out", Shape = new[] { 1, heads, seq, hd } } },
            Initializers = new() { ["c_idx3"] = new[] { 1 }, ["c_one"] = new[] { 1 } },
            Nodes = new()
            {
                // s = sqrt(1 / sqrt(head_dim)) at runtime from Shape(K4) (the export computes it from the head dim the same way)
                N("Shape", new[] { "K4" }, new[] { "kshape" }),
                N("Gather", new[] { "kshape", "c_idx3" }, new[] { "hd_i" }, new() { ["axis"] = JsonSerializer.SerializeToElement(0) }),
                N("Cast", new[] { "hd_i" }, new[] { "hd_f" }, new() { ["to"] = JsonSerializer.SerializeToElement(1) }),
                N("Sqrt", new[] { "hd_f" }, new[] { "sqrt_hd" }),
                N("Div", new[] { "c_one", "sqrt_hd" }, new[] { "inv_sqrt_hd" }),
                N("Sqrt", new[] { "inv_sqrt_hd" }, new[] { "s" }),
                N("Transpose", new[] { "Q4" }, new[] { "qt" }, new() { ["perm"] = JsonSerializer.SerializeToElement(new[] { 0, 2, 1, 3 }) }),
                N("Mul", new[] { "qt", "s" }, new[] { "qs" }),
                N("Transpose", new[] { "K4" }, new[] { "kt" }, new() { ["perm"] = JsonSerializer.SerializeToElement(new[] { 0, 2, 3, 1 }) }),
                N("Mul", new[] { "kt", "s" }, new[] { "kts" }),
                N("MatMul", new[] { "qs", "kts" }, new[] { "scores" }),
                N("Softmax", new[] { "scores" }, new[] { "probs" }, new() { ["axis"] = axisNeg1 }),
                N("MatMul", new[] { "probs", "V" }, new[] { "attn_out" }),
            },
            ConstantData = new() { ["c_idx3"] = new[] { 3 }, ["c_one"] = new[] { 1 } },
            FloatConstantData = new() { ["c_idx3"] = new[] { 3f }, ["c_one"] = new[] { 1f } },
        };

        var optimized = GraphOptimizer.Optimize(graph);
        int fused = optimized.Nodes.Count(n => n.OpType == "FusedAttention");
        if (fused != 1) throw new Exception($"expected 1 FusedAttention node, got {fused} on {BackendName}");
        if (optimized.Nodes.Any(n => n.OpType == "Softmax")) throw new Exception($"fusion left the Softmax behind on {BackendName}");
        var fa = optimized.Nodes.First(n => n.OpType == "FusedAttention");
        if (fa.Inputs[0] != "qs" || fa.Inputs[1] != "kts" || fa.Inputs[2] != "V")
            throw new Exception($"FusedAttention wiring wrong: in=[{string.Join(",", fa.Inputs)}] on {BackendName}");
        float faScale = fa.Attributes!["scale"].GetSingle();
        if (MathF.Abs(faScale - 1f) > 1e-6f) throw new Exception($"pre-scaled form must fuse with scale=1.0, got {faScale} on {BackendName}");
        var kT = optimized.Nodes.First(n => n.OpType == "Transpose" && n.Outputs[0] == "kt");
        var perm = kT.Attributes!["perm"].EnumerateArray().Select(e => e.GetInt32()).ToArray();
        if (!perm.SequenceEqual(new[] { 0, 2, 1, 3 })) throw new Exception($"K transpose not rewritten to [0,2,1,3]: [{string.Join(",", perm)}] on {BackendName}");

        var rng = new Random(4242);
        var q4 = RandFloats(seq * heads * hd, rng); var k4 = RandFloats(seq * heads * hd, rng); var v = RandFloats(heads * seq * hd, rng);
        // the reference's [heads, seq, hd] layout from the [seq, heads, hd] inputs
        float[] ToHsd(float[] x) { var o = new float[x.Length]; for (int si = 0; si < seq; si++) for (int h = 0; h < heads; h++) for (int d = 0; d < hd; d++) o[(h * seq + si) * hd + d] = x[(si * heads + h) * hd + d]; return o; }
        var expected = AttentionCpu(ToHsd(q4), ToHsd(k4), v, heads, seq, hd, 1f / MathF.Sqrt(hd));

        var registry = new OperatorRegistry(accelerator);
        var compiled = new GraphCompiler(registry).Compile(graph);
        using var pool = new BufferPool(accelerator);
        using var cIdx3 = accelerator.Allocate1D(new[] { 3f });
        using var cOne = accelerator.Allocate1D(new[] { 1f });
        var weights = new Dictionary<string, Tensor> { ["c_idx3"] = new Tensor(cIdx3.View, new[] { 1 }), ["c_one"] = new Tensor(cOne.View, new[] { 1 }) };
        using var ex = new GraphExecutor(accelerator, compiled, weights);
        using var qB = accelerator.Allocate1D(q4); using var kB = accelerator.Allocate1D(k4); using var vB = accelerator.Allocate1D(v);
        int n = heads * seq * hd;
        using var host = accelerator.Allocate1D<float>(n);
        var outs = await ex.RunAsync(new Dictionary<string, Tensor>
        {
            ["Q4"] = new Tensor(qB.View, new[] { 1, seq, heads, hd }),
            ["K4"] = new Tensor(kB.View, new[] { 1, seq, heads, hd }),
            ["V"] = new Tensor(vB.View, new[] { 1, heads, seq, hd }),
        });
        await host.View.CopyFromAsync(outs["attn_out"].Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        var got = await host.CopyToHostAsync<float>(0, n);
        float worst = 0;
        for (int i = 0; i < n; i++) worst = MathF.Max(worst, MathF.Abs(got[i] - expected[i]));
        if (worst > 2e-3f) throw new Exception($"torch-SDPA-form fused attention diverged from CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
        Console.WriteLine($"[AttentionFusion] torch SDPA form (pre-scaled, seq-major K transpose) fused graph matches CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
    });

    /// <summary>
    /// OPTIMIZER-ONLY gate for the EXACT DAv3 scale-chain structure: s comes from
    /// Shape(K) → Slice(starts=-1, ends=INT64MAX, step=1) → Cast → Sqrt → Div → Sqrt (the `IsProvablyScalar`
    /// Slice-of-Shape rule with int64-MAX sentinel ends). Asserts the fusion FIRES and rewires correctly.
    /// No execution here: the end-to-end runtime semantics of this chain are gated on the real DAv3 rig,
    /// where the indices are int64-typed initializers (a float-wired synthetic Slice executes differently).
    /// Verified offline against the real DAv3-Small graph: 12/12 blocks fuse with this rule.
    /// </summary>
    [TestMethod]
    public async Task AttentionFusion_PreScaledQK_SliceShapeScaleChain_FusesStatically() => await RunTest(accelerator =>
    {
        const int heads = 2, seq = 6, hd = 4;
        var graph = new ModelGraph
        {
            Name = "attn_fuse_dav3_slice_chain",
            Inputs = new()
            {
                new() { Name = "Q", Shape = new[] { 1, heads, seq, hd } },
                new() { Name = "K", Shape = new[] { 1, heads, seq, hd } },
                new() { Name = "V", Shape = new[] { 1, heads, seq, hd } },
            },
            Outputs = new() { new() { Name = "attn_out", Shape = new[] { 1, heads, seq, hd } } },
            Initializers = new()
            {
                ["c_m1"] = new[] { 1 }, ["c_max"] = new[] { 1 }, ["c_ax0"] = new[] { 1 },
                ["c_st1"] = new[] { 1 }, ["c_one"] = new[] { 1 },
            },
            Nodes = new()
            {
                N("Shape", new[] { "K" }, new[] { "kshape" }),
                N("Slice", new[] { "kshape", "c_m1", "c_max", "c_ax0", "c_st1" }, new[] { "hd_last" }),
                N("Cast", new[] { "hd_last" }, new[] { "hd_f" }, new() { ["to"] = JsonSerializer.SerializeToElement(1) }),
                N("Sqrt", new[] { "hd_f" }, new[] { "sqrt_hd" }),
                N("Div", new[] { "c_one", "sqrt_hd" }, new[] { "inv_sqrt_hd" }),
                N("Sqrt", new[] { "inv_sqrt_hd" }, new[] { "s" }),
                N("Mul", new[] { "Q", "s" }, new[] { "qs" }),
                N("Transpose", new[] { "K" }, new[] { "kt" }, new() { ["perm"] = JsonSerializer.SerializeToElement(new[] { 0, 1, 3, 2 }) }),
                N("Mul", new[] { "kt", "s" }, new[] { "kts" }),
                N("MatMul", new[] { "qs", "kts" }, new[] { "scores" }),
                N("Softmax", new[] { "scores" }, new[] { "probs" }, new() { ["axis"] = JsonSerializer.SerializeToElement(-1) }),
                N("MatMul", new[] { "probs", "V" }, new[] { "attn_out" }),
            },
            ConstantData = new()
            {
                ["c_m1"] = new[] { -1 }, ["c_max"] = new[] { int.MaxValue }, ["c_ax0"] = new[] { 0 },
                ["c_st1"] = new[] { 1 }, ["c_one"] = new[] { 1 },
            },
            FloatConstantData = new()
            {
                ["c_m1"] = new[] { -1f }, ["c_max"] = new[] { 9.2e18f }, ["c_ax0"] = new[] { 0f },
                ["c_st1"] = new[] { 1f }, ["c_one"] = new[] { 1f },
            },
        };

        var optimized = GraphOptimizer.Optimize(graph);
        int fused = optimized.Nodes.Count(n => n.OpType == "FusedAttention");
        if (fused != 1) throw new Exception($"expected 1 FusedAttention node, got {fused} on {BackendName}");
        if (optimized.Nodes.Any(n => n.OpType is "Softmax" or "Transpose"))
            throw new Exception($"fusion left Softmax/Transpose behind on {BackendName}");
        var fa = optimized.Nodes.First(n => n.OpType == "FusedAttention");
        if (fa.Inputs[0] != "qs" || fa.Inputs[1] != "kts" || fa.Inputs[2] != "V")
            throw new Exception($"FusedAttention wiring wrong: in=[{string.Join(",", fa.Inputs)}] on {BackendName}");
        if (MathF.Abs(fa.Attributes!["scale"].GetSingle() - 1f) > 1e-6f)
            throw new Exception($"pre-scaled form must fuse with scale=1.0 on {BackendName}");
        var kMul = optimized.Nodes.First(n => n.OpType == "Mul" && n.Outputs[0] == "kts");
        if (kMul.Inputs[0] != "K")
            throw new Exception($"K-side Mul not retargeted to un-transposed K: in=[{string.Join(",", kMul.Inputs)}] on {BackendName}");
        Console.WriteLine($"[AttentionFusion] Slice-of-Shape scale chain fuses statically (scale=1.0, K retargeted) on {BackendName}");
        return Task.CompletedTask;
    });

    /// <summary>
    /// Whisper (onnx-community export) form: Q is pre-scaled on the FLAT [B, S, H*D] tensor and only then
    /// reshaped and transposed into per-head layout, so the scores MatMul's Q input is a Reshape - the Mul is
    /// three data-movement nodes upstream. K is a plain Transpose and there is no scale node before the
    /// Softmax.
    /// </summary>
    /// <remarks>
    /// This shipped broken. The pre-scale check only looked ONE node back, found a Reshape instead of a Mul,
    /// left scale at 0, and the kernel applied its 1/sqrt(head_dim) default on top of the graph's own - scores
    /// scaled by 0.125 twice, the softmax over 1500 keys flattened toward uniform, and whisper-tiny emitted a
    /// single token forever ("[ [ [ [ ..."). Reshape/Transpose only move elements and a scalar multiply
    /// commutes with them, so the fuser now walks back through them; this test pins that walk. The existing
    /// DAv3 pre-scaled test could not catch it - there the Mul feeds the MatMul directly.
    /// </remarks>
    [TestMethod]
    public async Task AttentionFusion_PreScaledQ_ThroughReshape_WhisperForm_FusedMatchesCpu_AllBackends() => await RunTest(async accelerator =>
    {
        const int heads = 2, seq = 6, hd = 4;
        const float scale = 0.125f;                       // whisper-tiny: 1/sqrt(64), the kernel's own default
        var permBSHD = JsonSerializer.SerializeToElement(new[] { 0, 2, 1, 3 });
        var permHDS = JsonSerializer.SerializeToElement(new[] { 0, 2, 1 });
        var axisNeg1 = JsonSerializer.SerializeToElement(-1);

        // Flat [1, S, H*D] -> Reshape [1, S, H, D] -> Transpose -> [1, H, S, D] -> Reshape [H, S, D],
        // exactly the shape plumbing whisper's exporter emits around every attention.
        GraphNode[] ToPerHead(string src, string tag) => new[]
        {
            N("Reshape", new[] { src, "shape_bshd" }, new[] { tag + "_bshd" }),
            N("Transpose", new[] { tag + "_bshd" }, new[] { tag + "_bhsd" }, new() { ["perm"] = permBSHD }),
            N("Reshape", new[] { tag + "_bhsd", "shape_hsd" }, new[] { tag + "3" }),
        };

        var nodes = new List<GraphNode> { N("Mul", new[] { "Qf", "scale_c" }, new[] { "Qs" }) };
        nodes.AddRange(ToPerHead("Qs", "q"));
        nodes.AddRange(ToPerHead("Kf", "k"));
        nodes.AddRange(ToPerHead("Vf", "v"));
        nodes.Add(N("Transpose", new[] { "k3" }, new[] { "kt" }, new() { ["perm"] = permHDS }));
        nodes.Add(N("MatMul", new[] { "q3", "kt" }, new[] { "scores" }));
        nodes.Add(N("Softmax", new[] { "scores" }, new[] { "probs" }, new() { ["axis"] = axisNeg1 }));
        nodes.Add(N("MatMul", new[] { "probs", "v3" }, new[] { "attn_out" }));

        var graph = new ModelGraph
        {
            Name = "attn_fuse_whisper_prescaled_q",
            Inputs = new()
            {
                new() { Name = "Qf", Shape = new[] { 1, seq, heads * hd } },
                new() { Name = "Kf", Shape = new[] { 1, seq, heads * hd } },
                new() { Name = "Vf", Shape = new[] { 1, seq, heads * hd } },
            },
            Outputs = new() { new() { Name = "attn_out", Shape = new[] { heads, seq, hd } } },
            Initializers = new()
            {
                ["scale_c"] = new[] { 1 },
                ["shape_bshd"] = new[] { 4 },
                ["shape_hsd"] = new[] { 3 },
            },
            Nodes = nodes,
            FloatConstantData = new() { ["scale_c"] = new[] { scale } },
            ConstantData = new()
            {
                ["scale_c"] = new[] { 0 },
                ["shape_bshd"] = new[] { 1, seq, heads, hd },
                ["shape_hsd"] = new[] { heads, seq, hd },
            },
        };

        // ── Rewrite assertion: the pass must fire AND must not re-apply the scale the graph already applied. ──
        var optimized = GraphOptimizer.Optimize(graph);
        int fusedCount = optimized.Nodes.Count(n => n.OpType == "FusedAttention");
        if (fusedCount != 1) throw new Exception($"expected 1 FusedAttention node, got {fusedCount} on {BackendName}");
        var fa = optimized.Nodes.First(n => n.OpType == "FusedAttention");
        float faScale = fa.Attributes!["scale"].GetSingle();
        if (MathF.Abs(faScale - 1f) > 1e-6f)
            throw new Exception($"Q pre-scaled through Reshape must fuse with scale=1.0, got {faScale} on {BackendName} "
                              + "- the kernel default would double-scale the scores");

        // ── Execution equivalence against the CPU reference at the graph's TRUE total scale. ──
        var rng = new Random(1500);
        int n = heads * seq * hd;
        var qf = RandFloats(n, rng);
        var kf = RandFloats(n, rng);
        var vf = RandFloats(n, rng);

        // Same reshape+transpose on the CPU side: per-head (h,s,d) sits at flat[s*H*D + h*D + d].
        float[] PerHead(float[] flat, float mul)
        {
            var o = new float[n];
            for (int h = 0; h < heads; h++)
                for (int s = 0; s < seq; s++)
                    for (int d = 0; d < hd; d++)
                        o[(h * seq + s) * hd + d] = flat[s * heads * hd + h * hd + d] * mul;
            return o;
        }
        // Q carries the graph's scale, so the reference attention itself must use scale 1.
        var expected = AttentionCpu(PerHead(qf, scale), PerHead(kf, 1f), PerHead(vf, 1f), heads, seq, hd, 1f);

        var registry = new OperatorRegistry(accelerator);
        var compiled = new GraphCompiler(registry).Compile(graph);
        using var pool = new BufferPool(accelerator);
        // Unlike the DAv3 form, fusion does NOT consume Q's scale Mul here - the fused node takes the
        // reshaped/transposed Q, so the Mul stays in the graph as an ordinary producer and EXECUTES. Its
        // scalar initializer therefore has to exist as a real tensor: `Initializers` carries shapes only
        // (the data is loaded via the WeightLoader in production, which uploads every initializer), and
        // ConstantData/FloatConstantData are compile-time only. Without this the run dies with
        // "Tensor 'scale_c' not found (needed by Mul)".
        // Production uploads EVERY initializer, so supply all three - the Reshape shape tensors survive
        // fusion exactly as the scale Mul does.
        using var scaleBuf = accelerator.Allocate1D(new[] { scale });
        using var shapeBshdBuf = accelerator.Allocate1D(new float[] { 1, seq, heads, hd });
        using var shapeHsdBuf = accelerator.Allocate1D(new float[] { heads, seq, hd });
        var weights = new Dictionary<string, Tensor>
        {
            ["scale_c"] = new Tensor(scaleBuf.View, new[] { 1 }),
            ["shape_bshd"] = new Tensor(shapeBshdBuf.View, new[] { 4 }),
            ["shape_hsd"] = new Tensor(shapeHsdBuf.View, new[] { 3 }),
        };
        using var ex = new GraphExecutor(accelerator, compiled, weights);
        using var qB = accelerator.Allocate1D(qf);
        using var kB = accelerator.Allocate1D(kf);
        using var vB = accelerator.Allocate1D(vf);
        using var host = accelerator.Allocate1D<float>(n);
        var outs = await ex.RunAsync(new Dictionary<string, Tensor>
        {
            ["Qf"] = new Tensor(qB.View, new[] { 1, seq, heads * hd }),
            ["Kf"] = new Tensor(kB.View, new[] { 1, seq, heads * hd }),
            ["Vf"] = new Tensor(vB.View, new[] { 1, seq, heads * hd }),
        });
        await host.View.CopyFromAsync(outs["attn_out"].Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        var got = await host.CopyToHostAsync<float>(0, n);

        float worst = 0;
        for (int i = 0; i < n; i++) worst = MathF.Max(worst, MathF.Abs(got[i] - expected[i]));
        if (worst > 2e-3f)
            throw new Exception($"whisper-form fused attention diverged from CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
        Console.WriteLine($"[AttentionFusion] whisper-form pre-scaled Q fuses with scale=1.0 and matches CPU ref "
                        + $"(worst |Δ|={worst:E3}) on {BackendName}");
    });

    /// <summary>
    /// The BERT export form (all-MiniLM-L6-v2 and the whole sentence-transformers family): K made by ONE
    /// Transpose(perm [0,2,3,1]) straight from the [B, S, H, D] reshape, scores Div by sqrt(head_dim), and an
    /// additive bias that is the ATTENTION MASK (Mul(Sub(1, mask), min) in the export). Builds that graph with a
    /// real mask and checks the result against a CPU reference that applies it. `withMask` false is the same
    /// graph with no Add: then attention must still fuse (the K transpose rewritten to [0,2,1,3]).
    /// Found 2026-10-10: the pass dropped the mask as a "zero bias" (padded tokens attended, unrelated sentences
    /// embedded at 0.86-0.95 cosine vs onnxruntime's 0.19-0.26) AND fed the [B,S,H,D] tensor as K.
    /// </summary>
    private async Task BertFormAttention(Accelerator accelerator, bool withMask, long? chunkFloats = null)
    {
        const int heads = 2, seq = 6, hd = 4;
        const float scale = 0.5f; // 1/sqrt(4), applied by a Div by 2 like the export
        var rng = new Random(withMask ? 4242 : 4343);
        var q = RandFloats(heads * seq * hd, rng);          // [1, H, S, D]
        var kBshd = RandFloats(seq * heads * hd, rng);      // [1, S, H, D] - the reshape output, before any transpose
        var v = RandFloats(heads * seq * hd, rng);          // [1, H, S, D]
        // Last two key positions are padding.
        var maskBias = new float[seq];
        for (int j = seq - 2; j < seq; j++) maskBias[j] = -3.4028235e38f;

        var nodes = new List<GraphNode>
        {
            N("Transpose", new[] { "Kbshd" }, new[] { "Kt" }, new() { ["perm"] = JsonSerializer.SerializeToElement(new[] { 0, 2, 3, 1 }) }),
            N("MatMul", new[] { "Q", "Kt" }, new[] { "scores" }),
            N("Div", new[] { "scores", "c_sqrt" }, new[] { "scaled" }),
        };
        if (withMask) nodes.Add(N("Add", new[] { "scaled", "mask_bias" }, new[] { "biased" }));
        nodes.Add(N("Softmax", new[] { withMask ? "biased" : "scaled" }, new[] { "probs" }, new() { ["axis"] = JsonSerializer.SerializeToElement(-1) }));
        nodes.Add(N("MatMul", new[] { "probs", "V" }, new[] { "attn_out" }));
        var inputs = new List<GraphValueInfo>
        {
            new() { Name = "Q", Shape = new[] { 1, heads, seq, hd } },
            new() { Name = "Kbshd", Shape = new[] { 1, seq, heads, hd } },
            new() { Name = "V", Shape = new[] { 1, heads, seq, hd } },
        };
        if (withMask) inputs.Add(new() { Name = "mask_bias", Shape = new[] { 1, 1, 1, seq } });
        var graph = new ModelGraph
        {
            Name = withMask ? "attn_bert_masked" : "attn_bert_unmasked",
            Inputs = inputs,
            Outputs = new() { new() { Name = "attn_out", Shape = new[] { 1, heads, seq, hd } } },
            Initializers = new() { ["c_sqrt"] = new[] { 1 } },
            Nodes = nodes,
            FloatConstantData = new() { ["c_sqrt"] = new[] { 2f } },
            ConstantData = new() { ["c_sqrt"] = new[] { 2 } },
        };

        var optimized = GraphOptimizer.Optimize(graph);
        int fused = optimized.Nodes.Count(n => n.OpType == "FusedAttention");
        if (withMask && fused != 0)
            throw new Exception($"a REAL mask bias was fused away ({fused} FusedAttention) on {BackendName} - FusedAttention has no mask input");
        if (!withMask && fused != 1)
            throw new Exception($"expected the unmasked BERT form to fuse (1 FusedAttention), got {fused} on {BackendName}");
        // a real mask: the chain becomes ONE ChunkedAttention node (the same operators, chunked past the buffer limit)
        int chunkedNodes = optimized.Nodes.Count(n => n.OpType == "ChunkedAttention");
        if (withMask && (chunkedNodes != 1 || optimized.Nodes.Any(n => n.OpType == "Softmax")))
            throw new Exception($"expected the masked BERT form as 1 ChunkedAttention node, got {chunkedNodes} (Softmax left: {optimized.Nodes.Any(n => n.OpType == "Softmax")}) on {BackendName}");
        var savedChunk = SpawnDev.ILGPU.ML.Operators.ChunkedAttentionOperator.ScoreFloatsOverride;
        SpawnDev.ILGPU.ML.Operators.ChunkedAttentionOperator.ScoreFloatsOverride = chunkFloats;
        try
        {

        // CPU reference: K in [H, S, D] from the [S, H, D] input; the mask on the keys.
        var kHsd = new float[heads * seq * hd];
        for (int h = 0; h < heads; h++)
            for (int j = 0; j < seq; j++)
                for (int d = 0; d < hd; d++)
                    kHsd[(h * seq + j) * hd + d] = kBshd[(j * heads + h) * hd + d];
        var expected = new float[heads * seq * hd];
        for (int h = 0; h < heads; h++)
            for (int i2 = 0; i2 < seq; i2++)
            {
                var sc = new double[seq];
                double mx = double.NegativeInfinity;
                for (int j = 0; j < seq; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < hd; d++) dot += q[(h * seq + i2) * hd + d] * (double)kHsd[(h * seq + j) * hd + d];
                    sc[j] = dot * scale + (withMask ? maskBias[j] : 0);
                    if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0;
                for (int j = 0; j < seq; j++) { sc[j] = Math.Exp(sc[j] - mx); sum += sc[j]; }
                for (int d = 0; d < hd; d++)
                {
                    double acc = 0;
                    for (int j = 0; j < seq; j++) acc += sc[j] / sum * v[(h * seq + j) * hd + d];
                    expected[(h * seq + i2) * hd + d] = (float)acc;
                }
            }

        var registry = new OperatorRegistry(accelerator);
        var compiled = new GraphCompiler(registry).Compile(graph);
        // The unfused (masked) path reads the scale divisor at run time, like a real export's initializer.
        using var sqrtB = accelerator.Allocate1D(new[] { 2f });
        using var ex = new GraphExecutor(accelerator, compiled, new Dictionary<string, Tensor> { ["c_sqrt"] = new Tensor(sqrtB.View, new[] { 1 }) });
        using var qB = accelerator.Allocate1D(q);
        using var kB = accelerator.Allocate1D(kBshd);
        using var vB = accelerator.Allocate1D(v);
        using var mB = accelerator.Allocate1D(maskBias);
        int n = heads * seq * hd;
        using var host = accelerator.Allocate1D<float>(n);
        var feeds = new Dictionary<string, Tensor>
        {
            ["Q"] = new Tensor(qB.View, new[] { 1, heads, seq, hd }),
            ["Kbshd"] = new Tensor(kB.View, new[] { 1, seq, heads, hd }),
            ["V"] = new Tensor(vB.View, new[] { 1, heads, seq, hd }),
        };
        if (withMask) feeds["mask_bias"] = new Tensor(mB.View, new[] { 1, 1, 1, seq });
        var outs = await ex.RunAsync(feeds);
        await host.View.CopyFromAsync(outs["attn_out"].Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        var got = await host.CopyToHostAsync<float>(0, n);

        float worst = 0;
        for (int i2 = 0; i2 < n; i2++) worst = MathF.Max(worst, MathF.Abs(got[i2] - expected[i2]));
        if (worst > 2e-3f)
            throw new Exception($"BERT-form attention ({(withMask ? "masked" : "unmasked")}) diverged from CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
        Console.WriteLine($"[AttentionFusion] BERT form, {(withMask ? (chunkFloats is long cf ? $"masked, ChunkedAttention in {cf}-float pieces" : "masked: ChunkedAttention whole") : "unmasked: fused")}, matches CPU ref (worst |Δ|={worst:E3}) on {BackendName}");
        }
        finally { SpawnDev.ILGPU.ML.Operators.ChunkedAttentionOperator.ScoreFloatsOverride = savedChunk; }
    }

    [TestMethod]
    public async Task AttentionFusion_BertForm_RealMaskIsNeverFusedAway_AllBackends() => await RunTest(async accelerator => await BertFormAttention(accelerator, withMask: true));

    /// <summary>
    /// 12-07 (Lore: an unfused attention past the buffer limit is the general form of SD 1.5's 4 GB scores): the masked BERT attention as a
    /// ChunkedAttention node with the score budget forced to 7 floats, so every head runs as query-row chunks of one row (6 keys a row) with the mask
    /// sliced to each chunk, against the CPU reference.
    /// </summary>
    [TestMethod]
    public async Task AttentionFusion_BertForm_RealMask_ChunkedMatchesCpu_AllBackends() => await RunTest(async accelerator => await BertFormAttention(accelerator, withMask: true, chunkFloats: 7));

    [TestMethod]
    public async Task AttentionFusion_BertForm_SeqMajorKTranspose_FusedMatchesCpu_AllBackends() => await RunTest(async accelerator => await BertFormAttention(accelerator, withMask: false));
}
