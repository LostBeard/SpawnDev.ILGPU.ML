using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// Graph-level optimization pass. Runs on ModelGraph BEFORE compilation.
/// Detects patterns like MatMul → Add → Activation and replaces them with
/// fused operator nodes that execute as a single kernel dispatch.
///
/// This eliminates unnecessary global memory round-trips between operators.
/// For a 12-layer transformer, this can save ~24 memory write cycles.
///
/// Usage:
///   var optimized = GraphOptimizer.Optimize(graph);
///   var compiled = compiler.Compile(optimized);
/// </summary>
public static class GraphOptimizer
{
    /// <summary>ML_OPT_TRACE=1: print each rewrite a fusion pass makes (with ML_OPT_SKIP, how a wrong fusion is found).</summary>
    public static bool OptTrace = Environment.GetEnvironmentVariable("ML_OPT_TRACE") is "1" or "true";

    /// <summary>
    /// Apply all optimization passes to a model graph.
    /// Returns a new graph with fused operators where possible.
    /// The original graph is not modified.
    /// </summary>
    public static ModelGraph Optimize(ModelGraph graph)
    {
        var optimized = CloneGraph(graph);
        ContribLowering.Lower(optimized);      // several operators in one become those again, for the fusions below to find

        // Normalize scalar initializer shapes: ONNX allows shape [] for scalars, but
        // weight loading and buffer allocation require at least [1].
        // NOTE: This does NOT affect Gather output shape inference — Gather's InferOutputShapes
        // handles single-element [1] indices as scalar (squeezes the extra dimension).
        foreach (var key in optimized.Initializers.Keys.ToList())
        {
            if (optimized.Initializers[key].Length == 0)
                optimized.Initializers[key] = new[] { 1 };
        }
        if (optimized.ConstantData != null)
        {
            foreach (var key in optimized.ConstantData.Keys.ToList())
            {
                if (optimized.ConstantData[key].Length == 0)
                    optimized.ConstantData[key] = new[] { 0 };
            }
        }
        if (optimized.FloatConstantData != null)
        {
            foreach (var key in optimized.FloatConstantData.Keys.ToList())
            {
                if (optimized.FloatConstantData[key].Length == 0)
                    optimized.FloatConstantData[key] = new[] { 0f };
            }
        }

        // A value that only the body of an If, Loop or Scan reads has no reader among the nodes: for the passes it is an output of the graph, or they take its producer away.
        int outputs = optimized.Outputs.Count;
        var protectedNames = new HashSet<string>(optimized.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        foreach (var node in optimized.Nodes)
            foreach (var name in CompiledNode.OuterScopeReads(node))
                if (protectedNames.Add(name)) optimized.Outputs.Add(new GraphValueInfo { Name = name });

        // Pass 1: Fold constant subgraphs (Shape → Gather → Cast chains become constants)
        // ML_OPT_SKIP=<pass>[,<pass>..] skips named passes (fold, identity, layernorm, instancenorm, atan2, gelu, groupnorm,
        // linear, attention, scaled, strength, constnodes, dead): the bisect switch for "optimized output differs from
        // enableOptimization:false" without a rebuild per pass (D-FINE, 2026-11-08).
        var skip = new HashSet<string>((Environment.GetEnvironmentVariable("ML_OPT_SKIP") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries), StringComparer.OrdinalIgnoreCase);
        int folded = skip.Contains("fold") ? 0 : FoldConstants(optimized);

        // Pass 2: Eliminate identity/constant-passthrough nodes
        int eliminated = skip.Contains("identity") ? 0 : EliminateIdentityNodes(optimized);

        // Conv -> BatchNormalization (inference) becomes one Conv that folds the BatchNorm into its weight and bias on its first run
        int fusedConvBn = skip.Contains("convbn") ? 0 : FuseConvBatchNorm(optimized);
        LastConvBatchNormFused = fusedConvBn;
        // Conv -> Relu / Clip(0, 6) becomes one Conv that applies the activation in its stores
        LastConvActivationFused = skip.Contains("convact") ? 0 : FuseConvActivation(optimized);

        // Pass 3: Fuse MatMul → Add (bias) → Activation into FusedLinear
        // LayerNorm FIRST: it matches a nine-node primitive chain, and the later passes rewrite some of
        // those same nodes (FuseLinearLayers claims Add, strength reduction rewrites Mul/Div). Matching
        // before they run keeps the pattern intact.
        int fusedLayerNorm = skip.Contains("layernorm") ? 0 : FuseLayerNorm(optimized);

        // Pass 3a2: Fuse the nine-node ADAPTIVE normalisation chain (per-CHANNEL scale/bias computed at
        // runtime) into one FusedInstanceNorm. Runs right after FuseLayerNorm, which gets first refusal on
        // any chain that is really a LayerNorm.
        int fusedInstNorm = skip.Contains("instancenorm") ? 0 : FuseInstanceNorm(optimized);

        // Pass 3b: Fuse the seven-node atan2 decomposition into ONE FusedAtan2 node.
        // 🔴 A CORRECTNESS pass that happens to also cut nodes - the chain it replaces is NOT atan2 at an
        // exactly-zero y. See FuseAtan2. Order: after LayerNorm (which claims its own Add/Sub/Div and
        // cannot overlap this) and BEFORE FuseLinearLayers and strength reduction, both of which rewrite
        // the Add/Sub/Mul this pattern is made of.
        int fusedAtan2 = skip.Contains("atan2") ? 0 : FuseAtan2(optimized);

        // Pass 3b2: torch's exact-GELU chain (Div, Erf, Add, Mul, Mul) -> ONE Gelu. BEFORE FuseLinearLayers, so the
        // Gelu then folds into the preceding Linear's epilogue. See FuseErfGelu.
        int fusedGelu = skip.Contains("gelu") ? 0 : FuseErfGelu(optimized);
        // Pass 3b3: torch's GroupNorm export (Reshape, InstanceNorm, Shape, Reshape, Mul, Add) -> ONE GroupNormalization.
        int fusedGroupNorm = skip.Contains("groupnorm") ? 0 : FuseGroupNorm(optimized);
        // Pass 3b4: Mul(x, Sigmoid(x)) -> ONE SiLU (the SD UNet's 47 resnet / time-embedding activations: two dispatches and an intermediate each). Bit-identical:
        // the SiLU kernel computes x * sigmoid(x) with the Sigmoid kernel's own expression. NOT folded into a FusedLinear epilogue (its SiLU is v / (1 + exp(-v)),
        // other bits).
        LastSiLUFused = skip.Contains("silu") ? 0 : FuseSiLU(optimized);
        // Pass 3b5: torch's chunk(2) GEGLU (two Slices of x with shape-derived bounds, Gelu on the second half, Mul) -> ONE GeGLU. After FuseErfGelu (it needs the
        // Gelu node), before FuseLinearLayers. See FuseGeGLU.
        LastGeGLUFused = skip.Contains("geglu") ? 0 : FuseGeGLU(optimized);

        int fusedLinear = skip.Contains("linear") ? 0 : FuseLinearLayers(optimized);

        // Pass 3b6: a dynamically quantized linear layer (MatMulInteger, Cast, Mul by the scales, Add) -> ONE MatMulIntegerToFloat
        LastMatMulIntegerFused = skip.Contains("mminteger") ? 0 : FuseMatMulIntegerToFloat(optimized);

        // Pass 3b: Fuse a full decomposed self-attention subgraph (Q·Kᵀ → scale → [+zero-bias] → Softmax →
        // [Cast] → probs·V) into ONE flash-style FusedAttention node — never materializes the [B·H, S, S]
        // scores. Runs BEFORE FuseScaledMatMul so the Q·Kᵀ MatMul is still raw. This is the SD-UNet memory
        // win (the [8,4096,4096] scores at down_block.0 were the pipeline peak).
        // ML_NO_ATTN_FUSION=1 disables both attention-fusion passes - the bisect/diagnosis switch
        // (the DA2 content-free-depth bug hid inside a mis-fused ViT attention for 6+ weeks; being
        // able to A/B the fusion without a rebuild is how it was isolated).
        bool noAttnFusion = Environment.GetEnvironmentVariable("ML_NO_ATTN_FUSION") == "1" || skip.Contains("attention");
        int fusedAttn = noAttnFusion ? 0 : FuseAttention(optimized);

        // Pass 3c: Same attention fusion for the EINSUM-form export (DINOv2/DAv3: Einsum(Q·Kᵀ) → scale →
        // Softmax → [Cast] → Einsum(probs·V)). The MatMul-form pass above never fires on these graphs, so
        // attention fell to EinsumOperator's per-batch MatMul loop (6 dispatches/node × 26 nodes on DAv3-518
        // = the dominant per-op cost on every backend). Emits the same FusedAttention node.
        int fusedAttnEinsum = noAttnFusion ? 0 : FuseAttentionEinsum(optimized);
        fusedAttn += fusedAttnEinsum;

        // Pass 3d: a FusedAttention fed by torch's per-head Reshape -> Transpose of plain to_q / to_k / to_v MatMuls, its output Transpose -> Reshape back
        // (the diffusers / SD UNet form) -> one node that owns the projections (packed into one GEMM) and reads them token-major: no head transposes, no
        // repacks. See FuseAttentionPackedProjections.
        LastAttentionPackedFused = noAttnFusion || skip.Contains("attnpack") ? 0 : FuseAttentionPackedProjections(optimized);

        // Pass 4: Fuse MatMul → Mul/Div (scale) into FusedScaledMatMul (attention Q*K^T/sqrt(d))
        int fusedScaled = skip.Contains("scaled") ? 0 : FuseScaledMatMul(optimized);

        // Pass 5: Strength reduction (Div by const → Mul, eliminate Mul by 1, Add by 0)
        int reduced = skip.Contains("strength") ? 0 : StrengthReduce(optimized);

        // Pass 6: Re-run identity elimination (strength reduction may create new Identity nodes)
        if (!skip.Contains("identity")) eliminated += EliminateIdentityNodes(optimized);

        // Pass 6b: an attention the flash fusion left (a real mask / bias, Where, an unknown form) -> ONE ChunkedAttention node carrying the original
        // nodes: the same operators on the whole tensors while the scores fit, query-row chunks past the buffer limit / browser dispatch cap
        // (ChunkedAttentionOperator). After FuseScaledMatMul and strength reduction, so the chain holds their final ops.
        int chunkedAttn = noAttnFusion || skip.Contains("chunkedattention") ? 0 : FuseChunkableAttention(optimized);

        // Pass 7: Drop Constant nodes the loader already turned into initializers - a third of every graph
        // measured here, all of it walked by the executor for an empty Execute. See EliminateConstantNodes.
        // ⚠️ Restricted to Constants whose initializer is exactly [1] - the only case where removal is
        // provably shape-neutral. An earlier unrestricted version crashed ZipVoice's text encoder, and a
        // green six-backend sweep did NOT catch it (HeavyModel is excluded from sweeps). See the method.
        int constNodes = skip.Contains("constnodes") ? 0 : EliminateConstantNodes(optimized);

        // Pass 8: Remove dead nodes (outputs never consumed)
        int dead = skip.Contains("dead") ? 0 : EliminateDeadNodes(optimized);
        optimized.Outputs.RemoveRange(outputs, optimized.Outputs.Count - outputs);

        int totalOpt = chunkedAttn + fusedLinear + fusedScaled + fusedAttn + eliminated + dead + folded + reduced + constNodes + fusedLayerNorm + fusedAtan2 + fusedInstNorm + fusedGelu + fusedGroupNorm;
        if (InferenceSession.VerboseLogging && totalOpt > 0)
            Console.WriteLine($"[GraphOptimizer] {totalOpt} optimizations: {folded} folded, {eliminated} identity, {fusedLinear} fused-linear, {fusedScaled} fused-scaled, {fusedAttn} fused-attention, {fusedLayerNorm} fused-layernorm, {fusedInstNorm} fused-instancenorm, {fusedAtan2} fused-atan2, {reduced} strength-reduced, {constNodes} constant-nodes, {dead} dead");

        return optimized;
    }

    /// <summary>
    /// How often each value is used: by the nodes, and once more when it is an output of the graph. A fusion may only swallow a value with one use, and an output has to stay.
    /// </summary>
    private static Dictionary<string, int> CountUses(ModelGraph graph)
    {
        var uses = new Dictionary<string, int>(graph.Nodes.Count * 2, StringComparer.Ordinal);
        void Count(string name) { if (!string.IsNullOrEmpty(name)) System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(uses, name, out _)++; }
        foreach (var node in graph.Nodes) foreach (var name in node.Inputs) Count(name);
        foreach (var o in graph.Outputs) Count(o.Name);
        return uses;
    }

    // A pass whose pattern holds an operator that the graph has nowhere is over before it has made its tables. A language model is compiled again for every new length of a prompt, in front of its first word.
    private static bool Has(ModelGraph graph, string op) { foreach (var node in graph.Nodes) if (node.OpType == op) return true; return false; }

    /// <summary>Where FuseInstanceNorm declined, by reason.</summary>
    public static Dictionary<string, int> LastInstanceNormRejects = new();

    /// <summary>How many chains the last FuseGroupNorm run claimed.</summary>
    public static int LastGroupNormFused;

    /// <summary>
    /// Fuse torch's GroupNorm export into ONE <c>GroupNormalization</c> node.
    /// </summary>
    /// <remarks>
    /// <code>
    ///   r = Reshape(x, [0, G, -1])   n = InstanceNormalization(r, ones[G], zeros[G], eps)   s = Shape(x)
    ///   b = Reshape(n, s)            m = Mul(b, gamma[C,1,..])                              y = Add(m, beta[C,1,..])
    /// </code>
    /// ⭐ WHY. MEASURED on Video Depth Anything (4 motion modules, GroupNorm(32) each): 5-6 dispatches per norm, and the
    /// gamma/beta Mul/Add are rank-4 broadcasts that ran ~4x slower than a plain elementwise op of the same size. The
    /// GroupNorm kernel takes per-channel weight/bias [C] - exactly torch's affine - so gamma/beta are bound as they are
    /// (a [C,1,1] initializer is [C] floats). Claimed only when the InstanceNorm's scale/bias are the export's unit
    /// constants and every intermediate has a single consumer.
    /// </remarks>
    private static int FuseGroupNorm(ModelGraph graph)
    {
        if (!Has(graph, "InstanceNormalization")) return 0;
        int fused = 0;
        var remove = new HashSet<int>();
        var consumers = CountUses(graph);
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);

        int ProducerOf(string name)
        {
            for (int j = 0; j < graph.Nodes.Count; j++)
                if (!remove.Contains(j) && graph.Nodes[j].Outputs.Count > 0 && graph.Nodes[j].Outputs[0] == name) return j;
            return -1;
        }
        int SoleConsumer(string name, string op)
        {
            if (consumers.GetValueOrDefault(name, 0) != 1 || graphOutputs.Contains(name)) return -1;
            for (int j = 0; j < graph.Nodes.Count; j++)
                if (!remove.Contains(j) && graph.Nodes[j].Inputs.Contains(name))
                    return graph.Nodes[j].OpType == op ? j : -1;
            return -1;
        }
        bool AllEqual(string name, float v, int count)
            => graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var c)
               && c.Length == count && c.All(x => x == v);
        // A per-channel affine initializer: [C] or [C,1,...,1].
        bool PerChannel(string name, out int channels)
        {
            channels = 0;
            if (!graph.Initializers.TryGetValue(name, out var s) || s.Length == 0) return false;
            for (int d = 1; d < s.Length; d++) if (s[d] != 1) return false;
            channels = s[0];
            return channels > 0;
        }
        string? Other(GraphNode n, string known) => n.Inputs.Count == 2 ? (n.Inputs[0] == known ? n.Inputs[1] : n.Inputs[1] == known ? n.Inputs[0] : null) : null;

        for (int k = 0; k < graph.Nodes.Count; k++)
        {
            if (remove.Contains(k)) continue;
            var inorm = graph.Nodes[k];
            if (inorm.OpType != "InstanceNormalization" || inorm.Inputs.Count < 3 || inorm.Outputs.Count == 0) continue;
            var r1Out = inorm.Inputs[0];
            if (consumers.GetValueOrDefault(r1Out, 0) != 1) continue;
            int r1 = ProducerOf(r1Out);
            if (r1 < 0 || graph.Nodes[r1].OpType != "Reshape" || graph.Nodes[r1].Inputs.Count < 2) continue;
            var x = graph.Nodes[r1].Inputs[0];
            if (graph.ConstantData == null || !graph.ConstantData.TryGetValue(graph.Nodes[r1].Inputs[1], out var tgt)
                || tgt.Length != 3 || tgt[0] != 0 || tgt[1] <= 0 || tgt[2] != -1) continue;
            int groups = tgt[1];
            if (!AllEqual(inorm.Inputs[1], 1f, groups) || !AllEqual(inorm.Inputs[2], 0f, groups)) continue;

            int r2 = SoleConsumer(inorm.Outputs[0], "Reshape");
            if (r2 < 0 || graph.Nodes[r2].Inputs.Count < 2) continue;
            int shp = ProducerOf(graph.Nodes[r2].Inputs[1]);
            if (shp < 0 || graph.Nodes[shp].OpType != "Shape" || graph.Nodes[shp].Inputs.Count < 1 || graph.Nodes[shp].Inputs[0] != x) continue;
            int mul = SoleConsumer(graph.Nodes[r2].Outputs[0], "Mul");
            if (mul < 0) continue;
            var gamma = Other(graph.Nodes[mul], graph.Nodes[r2].Outputs[0]);
            if (gamma == null || !PerChannel(gamma, out int c1)) continue;
            int add = SoleConsumer(graph.Nodes[mul].Outputs[0], "Add");
            if (add < 0) continue;
            var beta = Other(graph.Nodes[add], graph.Nodes[mul].Outputs[0]);
            if (beta == null || !PerChannel(beta, out int c2) || c1 != c2 || c1 % groups != 0) continue;

            float eps = 1e-5f;
            // a node built without an attribute dictionary (the TFLite loader) has Attributes == null: ONNX's default epsilon
            if (inorm.Attributes != null && inorm.Attributes.TryGetValue("epsilon", out var epsEl) && epsEl.ValueKind == JsonValueKind.Number)
                eps = epsEl.GetSingle();

            graph.Nodes[r1] = new GraphNode
            {
                OpType = "GroupNormalization",
                Inputs = new List<string> { x, gamma, beta },
                Outputs = new List<string> { graph.Nodes[add].Outputs[0] },
                Attributes = new Dictionary<string, JsonElement>
                {
                    ["num_groups"] = MLJson.ToElement(groups),
                    ["epsilon"] = MLJson.ToElement(eps),
                },
            };
            remove.Add(k); remove.Add(r2); remove.Add(mul); remove.Add(add);
            if (consumers.GetValueOrDefault(graph.Nodes[shp].Outputs[0], 0) == 1) remove.Add(shp);
            fused++;
        }

        foreach (var idx in remove.OrderByDescending(v => v)) graph.Nodes.RemoveAt(idx);
        LastGroupNormFused = fused;
        return fused;
    }

    /// <summary>How many chains the last FuseErfGelu run claimed.</summary>
    public static int LastErfGeluFused;

    /// <summary>
    /// Fuse torch's exact-GELU export - <c>x * 0.5 * (1 + erf(x / sqrt2))</c>, five nodes - into ONE <c>Gelu</c>.
    /// </summary>
    /// <remarks>
    /// <code>
    ///   d = Div(x, 1.41421356)  [or Mul(x, 0.70710678)]     e = Erf(d)     a = Add(e, 1)
    ///   y = Mul(Mul(x, a), 0.5)  |  Mul(Mul(x, 0.5), a)  |  Mul(x, Mul(a, 0.5))
    /// </code>
    /// ⭐ WHY. MEASURED on Video Depth Anything / DAv3 (DINOv2 ViT-S): 12 MLPs x 5 nodes = 60 dispatches per forward,
    /// at ~25-30 us each in a browser. And because it runs BEFORE <see cref="FuseLinearLayers"/>, the fused Gelu then
    /// folds into the fc1 FusedLinear's epilogue - the whole activation costs no node at all. The Gelu kernels are
    /// the exact erf form (same A&amp;S erf as the Erf kernel), so this changes nothing but float rounding.
    /// Every intermediate must have a single consumer and not be a graph output; constants come from
    /// FloatConstantData only (ConstantData is int and would read sqrt2 as 1).
    /// </remarks>
    private static int FuseErfGelu(ModelGraph graph)
    {
        if (!Has(graph, "Erf")) return 0;
        int fused = 0;
        var remove = new HashSet<int>();
        var consumers = CountUses(graph);
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);

        bool IsConst(string name, double v)
            => !string.IsNullOrEmpty(name) && graph.FloatConstantData != null
               && graph.FloatConstantData.TryGetValue(name, out var c) && c.Length == 1 && Math.Abs(c[0] - v) < 1e-5 * Math.Max(1, Math.Abs(v));

        int SoleConsumer(string name, string op)
        {
            if (consumers.GetValueOrDefault(name, 0) != 1 || graphOutputs.Contains(name)) return -1;
            for (int j = 0; j < graph.Nodes.Count; j++)
                if (!remove.Contains(j) && graph.Nodes[j].Inputs.Contains(name))
                    return graph.Nodes[j].OpType == op ? j : -1;
            return -1;
        }

        int ProducerOf(string name)
        {
            for (int j = 0; j < graph.Nodes.Count; j++)
                if (!remove.Contains(j) && graph.Nodes[j].Outputs.Count > 0 && graph.Nodes[j].Outputs[0] == name) return j;
            return -1;
        }

        string? Other(GraphNode n, string known) => n.Inputs.Count == 2 ? (n.Inputs[0] == known ? n.Inputs[1] : n.Inputs[1] == known ? n.Inputs[0] : null) : null;

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            if (remove.Contains(i)) continue;
            var scale = graph.Nodes[i];
            if (scale.Inputs.Count != 2 || scale.Outputs.Count == 0) continue;
            string? x = null;
            if (scale.OpType == "Div" && IsConst(scale.Inputs[1], Math.Sqrt(2))) x = scale.Inputs[0];
            else if (scale.OpType == "Mul" && IsConst(scale.Inputs[1], 1 / Math.Sqrt(2))) x = scale.Inputs[0];
            else if (scale.OpType == "Mul" && IsConst(scale.Inputs[0], 1 / Math.Sqrt(2))) x = scale.Inputs[1];
            if (string.IsNullOrEmpty(x)) continue;

            int erfIdx = SoleConsumer(scale.Outputs[0], "Erf");
            if (erfIdx < 0) continue;
            int addIdx = SoleConsumer(graph.Nodes[erfIdx].Outputs[0], "Add");
            if (addIdx < 0) continue;
            var a = graph.Nodes[addIdx].Outputs[0];
            if (!IsConst(Other(graph.Nodes[addIdx], graph.Nodes[erfIdx].Outputs[0]) ?? "", 1.0)) continue;

            int m1 = SoleConsumer(a, "Mul");
            if (m1 < 0) continue;
            var other = Other(graph.Nodes[m1], a);
            if (other == null) continue;
            int m2 = -1, half = -1;
            string? y = null;
            if (other == x || IsConst(other, 0.5))
            {
                // x*a then *0.5, or a*0.5 then *x.
                m2 = SoleConsumer(graph.Nodes[m1].Outputs[0], "Mul");
                if (m2 < 0) continue;
                var last = Other(graph.Nodes[m2], graph.Nodes[m1].Outputs[0]);
                if (other == x ? !IsConst(last ?? "", 0.5) : last != x) continue;
                y = graph.Nodes[m2].Outputs[0];
            }
            else
            {
                // (x*0.5) * a
                half = ProducerOf(other);
                if (half < 0 || graph.Nodes[half].OpType != "Mul" || consumers.GetValueOrDefault(other, 0) != 1
                    || graphOutputs.Contains(other)) continue;
                var hn = graph.Nodes[half];
                if (!((hn.Inputs[0] == x && IsConst(hn.Inputs[1], 0.5)) || (hn.Inputs[1] == x && IsConst(hn.Inputs[0], 0.5)))) continue;
                y = graph.Nodes[m1].Outputs[0];
            }

            graph.Nodes[i] = new GraphNode
            {
                OpType = "Gelu",
                Inputs = new List<string> { x },
                Outputs = new List<string> { y! },
                Attributes = new Dictionary<string, JsonElement>(),
            };
            foreach (var idx in new[] { erfIdx, addIdx, m1, m2, half })
                if (idx >= 0) remove.Add(idx);
            fused++;
        }

        foreach (var idx in remove.OrderByDescending(v => v)) graph.Nodes.RemoveAt(idx);
        LastErfGeluFused = fused;
        return fused;
    }

    /// <summary>How many attention modules the last FuseAttentionPackedProjections run claimed.</summary>
    public static int LastAttentionPackedFused;

    /// <summary>
    /// The diffusers / SD UNet attention after FuseAttention: q = Mul(Transpose(Reshape(MatMul(Xq, Wq), [B, -1, H, D]), 0213), s), k the same from Xkv (FuseAttention
    /// rewrote its perm to 0213), v = Transpose(Reshape(MatMul(Xkv, Wv))), the FusedAttention's output -> Transpose(0213) -> Reshape [B, -1, C]. Becomes ONE
    /// FusedAttention (layout tm_qkv_proj when Xq == Xkv, else tm_q_kv_proj; inputs X(s) and the raw weights) whose operator packs the weights once, runs one
    /// GEMM and the tiled kernels read q / k / v token-major in place (12-12: ~184 head transposes + the TmScale / TmPack / TmUnpack repacks of an SD 1.5 768 UNet
    /// call, ~25 ms on an RTX 2060). The q / k pre-scale must be torch's SDPA decomposition, sqrt(1 / sqrt(D)) computed from a shape whose last dim is D (proved
    /// node by node), so the kernels' own 1/sqrt(D) replaces it (scale 0); with no pre-scale the node's own scale carries over. Every intermediate has one
    /// consumer and is not a graph output; weights are rank-2 initializers. The left-over scale nodes go with the dead-node pass.
    /// </summary>
    private static int FuseAttentionPackedProjections(ModelGraph graph)
    {
        if (!graph.Nodes.Exists(n => n.OpType == "FusedAttention" && n.Inputs.Count == 3 && n.Outputs.Count == 1)) return 0;
        int fused = 0;
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        bool progress = true;
        while (progress)
        {
            progress = false;
            var nodes = graph.Nodes;
            var producer = new Dictionary<string, int>(StringComparer.Ordinal);
            var consumers = CountUses(graph);
            var consumerIdx = new Dictionary<string, List<int>>(StringComparer.Ordinal);   // tensor -> the nodes reading it (one index an iteration: the scans were O(n^2) a module)
            for (int i = 0; i < nodes.Count; i++)
            {
                foreach (var o in nodes[i].Outputs) if (!string.IsNullOrEmpty(o)) producer[o] = i;
                foreach (var inp in nodes[i].Inputs)
                {
                    if (string.IsNullOrEmpty(inp)) continue;
                    if (!consumerIdx.TryGetValue(inp, out var cl)) consumerIdx[inp] = cl = new List<int>();
                    if (cl.Count == 0 || cl[^1] != i) cl.Add(i);
                }
            }
            List<int> ReadersOf(string n) => consumerIdx.TryGetValue(n, out var cl) ? cl : new List<int>();
            int Prod(string n) => !string.IsNullOrEmpty(n) && producer.TryGetValue(n, out var j) ? j : -1;
            bool Sole(string n) => consumers.GetValueOrDefault(n, 0) == 1 && !graphOutputs.Contains(n);
            // one real consumer; any others are Shape nodes (their chains die with the rewrite: checked below)
            bool SoleButShapes(string n)
            {
                if (graphOutputs.Contains(n)) return false;
                int real = 0;
                foreach (var j in ReadersOf(n)) if (nodes[j].OpType != "Shape") real++;
                return real == 1;
            }
            int ConsumerOf(string n) { foreach (var j in ReadersOf(n)) if (nodes[j].OpType != "Shape") return j; return -1; }
            bool ConstIs(string n, double v)
            {
                if (string.IsNullOrEmpty(n)) return false;
                if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(n, out var f) && f.Length == 1) return Math.Abs(f[0] - v) < 1e-6;
                if (graph.ConstantData != null && graph.ConstantData.TryGetValue(n, out var c) && c.Length == 1) return c[0] == v;
                return false;
            }
            int? ConstInt(string n)
            {
                if (graph.ConstantData != null && graph.ConstantData.TryGetValue(n, out var c) && c.Length == 1) return c[0];
                int pi = Prod(n);   // Unsqueeze of a scalar constant
                if (pi >= 0 && nodes[pi].OpType == "Unsqueeze" && graph.ConstantData != null && graph.ConstantData.TryGetValue(nodes[pi].Inputs[0], out var u) && u.Length == 1) return u[0];
                return null;
            }
            int[]? Perm(GraphNode t)
            {
                if (t.Attributes == null || !t.Attributes.TryGetValue("perm", out var pe) || pe.ValueKind != JsonValueKind.Array) return null;
                return pe.EnumerateArray().Select(e => e.GetInt32()).ToArray();
            }
            bool Is0213(GraphNode t) => t.OpType == "Transpose" && Perm(t) is { Length: 4 } pp && pp[0] == 0 && pp[1] == 2 && pp[2] == 1 && pp[3] == 3;
            // the reshape to [B, -1, H, D]: a 4-input Concat (or a 4-element constant) whose third entry is the constant H
            int? HeadsOf(GraphNode reshape)
            {
                if (reshape.OpType != "Reshape" || reshape.Inputs.Count < 2) return null;
                string sh = reshape.Inputs[1];
                if (graph.ConstantData != null && graph.ConstantData.TryGetValue(sh, out var cs) && cs.Length == 4) return cs[2] > 0 ? cs[2] : null;
                int ci = Prod(sh);
                if (ci < 0 || nodes[ci].OpType != "Concat" || nodes[ci].Inputs.Count != 4) return null;
                var h = ConstInt(nodes[ci].Inputs[2]);
                return h is > 0 ? h : null;
            }
            // name -> (X, W, scale input or null, the chain's node indices); requires the single-consumer chain MatMul -> Reshape -> Transpose(0213) [-> Mul(s)]
            (string X, string W, string? S, int H, List<int> Chain, string T)? Proj(string name, bool allowScale)
            {
                var chain = new List<int>();
                string? sName = null;
                int ti = Prod(name);
                if (ti < 0) return null;
                if (nodes[ti].OpType == "Mul" && nodes[ti].Inputs.Count == 2 && allowScale)
                {
                    int a = Prod(nodes[ti].Inputs[0]), b = Prod(nodes[ti].Inputs[1]);
                    int slot = a >= 0 && nodes[a].OpType == "Transpose" ? 0 : b >= 0 && nodes[b].OpType == "Transpose" ? 1 : -1;
                    if (slot < 0) return null;
                    sName = nodes[ti].Inputs[1 - slot];
                    chain.Add(ti);
                    if (!SoleButShapes(nodes[ti].Inputs[slot])) return null;
                    ti = Prod(nodes[ti].Inputs[slot]);
                }
                if (ti < 0 || !Is0213(nodes[ti]) || nodes[ti].Inputs.Count != 1) return null;
                chain.Add(ti);
                string tOut = nodes[ti].Outputs[0];
                int ri = Prod(nodes[ti].Inputs[0]);
                if (ri < 0 || !SoleButShapes(nodes[ti].Inputs[0])) return null;
                var heads = HeadsOf(nodes[ri]);
                if (heads == null) return null;
                chain.Add(ri);
                int mi = Prod(nodes[ri].Inputs[0]);
                if (mi < 0 || !SoleButShapes(nodes[ri].Inputs[0]) || nodes[mi].OpType != "MatMul" || nodes[mi].Inputs.Count != 2) return null;
                string w = nodes[mi].Inputs[1];
                if (!graph.Initializers.TryGetValue(w, out var wShape) || wShape.Length != 2) return null;
                chain.Add(mi);
                return (nodes[mi].Inputs[0], w, sName, heads.Value, chain, tOut);
            }
            // s = Sqrt(Cast?(Div(1, Sqrt(Cast?(Slice(Shape(t), [-1]))))))  with t's last dim = D: torch's sqrt(1 / sqrt(D))
            bool IsQuarterRoot(string sName, HashSet<string> dTensors)
            {
                int a = Prod(sName);
                if (a < 0 || nodes[a].OpType != "Sqrt") return false;
                int b = Prod(nodes[a].Inputs[0]);
                if (b >= 0 && nodes[b].OpType == "Cast") b = Prod(nodes[b].Inputs[0]);
                if (b < 0 || nodes[b].OpType != "Div" || nodes[b].Inputs.Count != 2 || !ConstIs(nodes[b].Inputs[0], 1.0)) return false;
                int c = Prod(nodes[b].Inputs[1]);
                if (c < 0 || nodes[c].OpType != "Sqrt") return false;
                int d = Prod(nodes[c].Inputs[0]);
                if (d >= 0 && nodes[d].OpType == "Cast") d = Prod(nodes[d].Inputs[0]);
                if (d < 0 || nodes[d].OpType != "Slice" || nodes[d].Inputs.Count < 3 || !ConstIs(nodes[d].Inputs[1], -1)) return false;
                if (nodes[d].Inputs.Count > 3 && !string.IsNullOrEmpty(nodes[d].Inputs[3]) && !ConstIs(nodes[d].Inputs[3], 0)) return false;
                int e = Prod(nodes[d].Inputs[0]);
                return e >= 0 && nodes[e].OpType == "Shape" && nodes[e].Inputs.Count >= 1 && dTensors.Contains(nodes[e].Inputs[0]);
            }

            for (int fi = 0; fi < nodes.Count; fi++)
            {
                var f = nodes[fi];
                if (f.OpType != "FusedAttention" || f.Inputs.Count != 3 || f.Outputs.Count != 1) continue;
                var at = f.Attributes ?? new Dictionary<string, JsonElement>();
                if (at.ContainsKey("layout") || at.ContainsKey("n_kv_heads") || at.ContainsKey("kv_offset")) continue;
                if (at.TryGetValue("causal", out var ca) && ca.ValueKind == JsonValueKind.Number && ca.GetInt32() != 0) continue;
                if (at.TryGetValue("window", out var wi) && wi.ValueKind == JsonValueKind.Number && wi.GetInt32() != 0) continue;
                float fScale = at.TryGetValue("scale", out var sc) && sc.ValueKind == JsonValueKind.Number ? sc.GetSingle() : 0f;
                string fo0 = f.Outputs[0];

                void Why(string reason) { if (OptTrace) Console.WriteLine($"[GraphOptimizer] attnpack: skip {fo0}: {reason}"); }
                var q = Proj(f.Inputs[0], true); var k = Proj(f.Inputs[1], true); var v = Proj(f.Inputs[2], false);
                if (q == null || k == null || v == null) { Why($"projection chain not matched (q {q != null}, k {k != null}, v {v != null})"); continue; }
                if (k.Value.X != v.Value.X || q.Value.H != k.Value.H || q.Value.H != v.Value.H) { Why("k / v inputs or heads differ"); continue; }
                if (!SoleButShapes(f.Inputs[0]) || !SoleButShapes(f.Inputs[1]) || !SoleButShapes(f.Inputs[2])) { Why("an input has other consumers"); continue; }
                int H = q.Value.H;
                int C = graph.Initializers[q.Value.W][1];
                if (graph.Initializers[k.Value.W][1] != C || graph.Initializers[v.Value.W][1] != C || C % H != 0) continue;
                if (graph.Initializers[k.Value.W][0] != graph.Initializers[v.Value.W][0]) continue;
                int D = C / H;

                // the scale: both pre-scaled by torch's sqrt(1/sqrt(D)) (the node then carries scale 1) -> the kernels' default; or neither pre-scaled
                float newScale;
                if (q.Value.S != null || k.Value.S != null)
                {
                    if (q.Value.S == null || k.Value.S == null || Math.Abs(fScale - 1f) > 1e-6f) { Why($"pre-scale on one side only, or node scale {fScale}"); continue; }
                    var dTensors = new HashSet<string>(StringComparer.Ordinal) { q.Value.T, k.Value.T, v.Value.T };
                    foreach (var ci in q.Value.Chain.Concat(k.Value.Chain).Concat(v.Value.Chain))
                        if (nodes[ci].OpType == "Reshape") dTensors.Add(nodes[ci].Outputs[0]);
                    if (!IsQuarterRoot(q.Value.S, dTensors) || !IsQuarterRoot(k.Value.S, dTensors)) { Why("the pre-scale is not torch's sqrt(1/sqrt(D)) chain"); continue; }
                    newScale = 0f;
                }
                else newScale = fScale;

                // the output: Transpose(0213) -> Reshape to [_, -1, C]
                string fo = f.Outputs[0];
                if (!SoleButShapes(fo)) { Why("the output has other consumers"); continue; }
                int toi = ConsumerOf(fo);
                if (toi < 0 || !Is0213(nodes[toi]) || !SoleButShapes(nodes[toi].Outputs[0])) { Why("no output Transpose(0213)"); continue; }
                int roi = ConsumerOf(nodes[toi].Outputs[0]);
                if (roi < 0 || nodes[roi].OpType != "Reshape" || nodes[roi].Inputs.Count < 2) continue;
                bool outShapeOk = false;
                string osh = nodes[roi].Inputs[1];
                if (graph.ConstantData != null && graph.ConstantData.TryGetValue(osh, out var ocs)) outShapeOk = ocs.Length == 3 && ocs[2] == C;
                else
                {
                    int oci = Prod(osh);
                    if (oci >= 0 && nodes[oci].OpType == "Concat" && nodes[oci].Inputs.Count == 3 && ConstIs(nodes[oci].Inputs[1], -1))
                    {
                        var last = ConstInt(nodes[oci].Inputs[2]);
                        if (last == C) outShapeOk = true;
                        else
                        {
                            int ui = Prod(nodes[oci].Inputs[2]);   // Unsqueeze(Mul(x, H)): heads * head_dim
                            int mu = ui >= 0 && nodes[ui].OpType == "Unsqueeze" ? Prod(nodes[ui].Inputs[0]) : -1;
                            outShapeOk = mu >= 0 && nodes[mu].OpType == "Mul" && nodes[mu].Inputs.Count == 2 && (ConstIs(nodes[mu].Inputs[0], H) || ConstIs(nodes[mu].Inputs[1], H));
                        }
                    }
                }
                if (!outShapeOk) { Why("the output Transpose -> Reshape [_, -1, C] not matched"); continue; }

                // everything the rewrite removes, plus the nodes that die with it (torch's Shape -> scale / reshape-shape arithmetic): liveness from the graph
                // outputs through the rewritten node, then every node reachable forward from the removed chain that is not live
                bool selfAttn = q.Value.X == k.Value.X;
                var newInputs = selfAttn ? new List<string> { q.Value.X, q.Value.W, k.Value.W, v.Value.W }
                                         : new List<string> { q.Value.X, q.Value.W, k.Value.X, k.Value.W, v.Value.W };
                var chainSet = new HashSet<int>(q.Value.Chain.Concat(k.Value.Chain).Concat(v.Value.Chain)) { toi, roi };
                string finalOut = nodes[roi].Outputs[0];
                var liveNodes = new HashSet<int>();
                var seenT = new HashSet<string>(StringComparer.Ordinal);
                var work = new Stack<string>(graphOutputs);
                bool needsRemoved = false;
                while (work.Count > 0 && !needsRemoved)
                {
                    var t = work.Pop();
                    if (string.IsNullOrEmpty(t) || !seenT.Add(t)) continue;
                    if (t == finalOut) { foreach (var ni in newInputs) work.Push(ni); continue; }
                    int pj = Prod(t);
                    if (pj < 0) continue;                                  // a graph input or initializer
                    if (pj == fi || chainSet.Contains(pj)) { needsRemoved = true; Why($"needed tensor {t} comes from removed {nodes[pj].OpType}"); break; }
                    if (liveNodes.Add(pj)) foreach (var inp in nodes[pj].Inputs) work.Push(inp);
                }
                if (needsRemoved) { Why("a live node needs a tensor the rewrite removes"); continue; }
                var remove = new HashSet<int>(chainSet);
                var frontier = new Queue<string>(chainSet.SelectMany(ci2 => nodes[ci2].Outputs).Concat(nodes[fi].Outputs).Where(o => o != finalOut));   // the new node produces finalOut
                var seenF = new HashSet<string>(StringComparer.Ordinal);
                while (frontier.Count > 0)
                {
                    var t = frontier.Dequeue();
                    if (!seenF.Add(t)) continue;
                    foreach (var j in ReadersOf(t))
                        if (j != fi && !remove.Contains(j))
                        {
                            if (liveNodes.Contains(j)) { needsRemoved = true; break; }
                            remove.Add(j);
                            foreach (var o in nodes[j].Outputs) frontier.Enqueue(o);
                        }
                    if (needsRemoved) break;
                }
                if (needsRemoved) { Why("a live node still reads a tensor the rewrite removes"); continue; }

                bool self = selfAttn;
                var inputs = newInputs;
                nodes[fi] = new GraphNode
                {
                    OpType = "FusedAttention",
                    Inputs = inputs,
                    Outputs = new List<string> { nodes[roi].Outputs[0] },
                    Attributes = new Dictionary<string, JsonElement>
                    {
                        ["layout"] = MLJson.ToElement(self ? "tm_qkv_proj" : "tm_q_kv_proj"),
                        ["n_heads"] = MLJson.ToElement(H),
                        ["head_dim"] = MLJson.ToElement(D),
                        ["scale"] = MLJson.ToElement(newScale),
                        ["causal"] = MLJson.ToElement(0),
                        ["window"] = MLJson.ToElement(0),
                    },
                };
                if (OptTrace)
                    Console.WriteLine($"[GraphOptimizer] attnpack: {(self ? "self" : "cross")} H={H} D={D} scale={newScale} -> {nodes[fi].Outputs[0]}");
                foreach (var idx in remove.OrderByDescending(x => x)) nodes.RemoveAt(idx);
                fused++;
                progress = true;
                break;   // indices moved: rebuild the maps
            }
        }
        return fused;
    }

    /// <summary>How many GEGLU chains the last FuseGeGLU run claimed.</summary>
    public static int LastGeGLUFused;

    /// <summary>
    /// diffusers' GEGLU as torch exports it: h, gate = x.chunk(2, -1) becomes Slice(x, 0, H, -1) and Slice(x, H, E, -1) with H and E computed from Shape(x)
    /// (Gather the same axis -1, Add, Div, Mul), then Mul(h, Gelu(gate)). Becomes ONE GeGLU(x) when the bounds are PROVED to be the two halves: x's last dimension
    /// N is known from its producer (the bias of an Add, or a MatMul's weight), and H and E evaluate (int64 arithmetic) to N / 2 and >= N. Every intermediate has
    /// one consumer; the shape arithmetic is left for EliminateDeadNodes (it reads x, which stays). 12-12: the SD 1.5 UNet's 16 feed-forwards.
    /// </summary>
    private static int FuseGeGLU(ModelGraph graph)
    {
        if (!Has(graph, "Gelu")) return 0;
        int fused = 0;
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        var nodes = graph.Nodes;
        var producer = new Dictionary<string, int>(StringComparer.Ordinal);
        var consumers = CountUses(graph);
        for (int i = 0; i < nodes.Count; i++)
            foreach (var o in nodes[i].Outputs) if (!string.IsNullOrEmpty(o)) producer[o] = i;
        int Prod(string n) => !string.IsNullOrEmpty(n) && producer.TryGetValue(n, out var j) ? j : -1;
        bool Sole(string n) => consumers.GetValueOrDefault(n, 0) == 1 && !graphOutputs.Contains(n);
        long? ConstL(string n)
        {
            if (string.IsNullOrEmpty(n)) return null;
            if (graph.ConstantData != null && graph.ConstantData.TryGetValue(n, out var c) && c.Length == 1) return c[0];
            return null;
        }
        // the last dimension of x from its producer
        long? LastDim(string x)
        {
            int pi = Prod(x);
            if (pi < 0) return null;
            var pn = nodes[pi];
            if (pn.OpType == "Add" && pn.Inputs.Count == 2)
                foreach (var inp in pn.Inputs)
                    if (graph.Initializers.TryGetValue(inp, out var bs) && bs.Length == 1) return bs[0];
            if (pn.OpType == "MatMul" && pn.Inputs.Count == 2 && graph.Initializers.TryGetValue(pn.Inputs[1], out var ws) && ws.Length == 2) return ws[1];
            return null;
        }
        // int64 evaluation of the bound arithmetic: constants, Gather(Shape(x), -1) = N, and Add / Sub / Mul / Div of evaluable values
        long? Eval(string n, string x, long N, int depth = 0)
        {
            if (depth > 8) return null;
            var c = ConstL(n);
            if (c != null) return c;
            int pi = Prod(n);
            if (pi < 0) return null;
            var pn = nodes[pi];
            if (pn.OpType == "Gather" && pn.Inputs.Count == 2 && ConstL(pn.Inputs[1]) == -1)
            {
                int si = Prod(pn.Inputs[0]);
                return si >= 0 && nodes[si].OpType == "Shape" && nodes[si].Inputs.Count >= 1 && nodes[si].Inputs[0] == x ? N : null;
            }
            if (pn.OpType is "Add" or "Sub" or "Mul" or "Div" && pn.Inputs.Count == 2)
            {
                var a = Eval(pn.Inputs[0], x, N, depth + 1); var b = Eval(pn.Inputs[1], x, N, depth + 1);
                if (a == null || b == null) return null;
                return pn.OpType switch
                {
                    "Add" => a + b,
                    "Sub" => a - b,
                    "Mul" => a * b,
                    _ => b == 0 ? null : a / b,
                };
            }
            if (pn.OpType == "Cast" && pn.Inputs.Count == 1) return Eval(pn.Inputs[0], x, N, depth + 1);
            return null;
        }
        bool AxisLastUnitStep(GraphNode sl)
            => sl.Inputs.Count >= 4 && ConstL(sl.Inputs[3]) == -1 && (sl.Inputs.Count < 5 || string.IsNullOrEmpty(sl.Inputs[4]) || ConstL(sl.Inputs[4]) == 1);

        var remove = new HashSet<int>();
        for (int mi = 0; mi < nodes.Count; mi++)
        {
            var m = nodes[mi];
            if (m.OpType != "Mul" || m.Inputs.Count != 2 || m.Outputs.Count != 1 || remove.Contains(mi)) continue;
            int gi = -1, ai = -1;
            for (int slot = 0; slot < 2 && gi < 0; slot++)
            {
                int g = Prod(m.Inputs[slot]), a = Prod(m.Inputs[1 - slot]);
                if (g >= 0 && a >= 0 && nodes[g].OpType == "Gelu" && !IsTanhGelu(nodes[g]) && nodes[a].OpType == "Slice") { gi = g; ai = a; }
            }
            if (gi < 0) continue;
            var gelu = nodes[gi]; var sA = nodes[ai];
            if (gelu.Inputs.Count != 1 || !Sole(gelu.Outputs[0]) || !Sole(sA.Outputs[0])) continue;
            int bi = Prod(gelu.Inputs[0]);
            if (bi < 0 || nodes[bi].OpType != "Slice" || !Sole(gelu.Inputs[0])) continue;
            var sB = nodes[bi];
            string x = sA.Inputs[0];
            if (sB.Inputs[0] != x || !AxisLastUnitStep(sA) || !AxisLastUnitStep(sB)) continue;
            if (ConstL(sA.Inputs[1]) != 0 || sA.Inputs[2] != sB.Inputs[1]) continue;
            var N = LastDim(x);
            if (N == null || N.Value % 2 != 0) continue;
            var half = Eval(sA.Inputs[2], x, N.Value);
            var end = Eval(sB.Inputs[2], x, N.Value);
            if (half != N.Value / 2 || end == null || end.Value < N.Value) continue;

            nodes[mi] = new GraphNode
            {
                OpType = "GeGLU",
                Inputs = new List<string> { x },
                Outputs = new List<string> { m.Outputs[0] },
                Attributes = new Dictionary<string, JsonElement>(),
            };
            if (OptTrace) Console.WriteLine($"[GraphOptimizer] geglu: {x} [{N}] -> {m.Outputs[0]}");
            remove.Add(ai); remove.Add(bi); remove.Add(gi);
            fused++;
        }
        foreach (var idx in remove.OrderByDescending(v => v)) nodes.RemoveAt(idx);
        return fused;
    }

    /// <summary>How many Mul(x, Sigmoid(x)) pairs the last FuseSiLU run claimed.</summary>
    public static int LastSiLUFused;

    /// <summary>
    /// Mul(x, Sigmoid(x)) (either operand order) -> SiLU(x), when the Sigmoid's output feeds only that Mul and is not a graph output. The SiLU kernel computes
    /// x * sigmoid(x) with ActivationKernels.SigmoidImpl's expression, and a float product does not depend on operand order: the same bits as the pair.
    /// </summary>
    private static int FuseSiLU(ModelGraph graph)
    {
        if (!Has(graph, "Sigmoid")) return 0;
        var consumers = CountUses(graph);
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        var remove = new HashSet<int>();
        int fused = 0;
        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            var sig = graph.Nodes[i];
            if (sig.OpType != "Sigmoid" || sig.Inputs.Count != 1 || sig.Outputs.Count != 1) continue;
            string x = sig.Inputs[0], so = sig.Outputs[0];
            if (string.IsNullOrEmpty(x) || consumers.GetValueOrDefault(so, 0) != 1 || graphOutputs.Contains(so)) continue;
            int m = -1;
            for (int j = i + 1; j < graph.Nodes.Count; j++)
                if (graph.Nodes[j].Inputs.Contains(so)) { m = j; break; }
            if (m < 0) continue;
            var mul = graph.Nodes[m];
            if (mul.OpType != "Mul" || mul.Inputs.Count != 2 || mul.Outputs.Count != 1) continue;
            if (!((mul.Inputs[0] == x && mul.Inputs[1] == so) || (mul.Inputs[1] == x && mul.Inputs[0] == so))) continue;
            graph.Nodes[m] = new GraphNode
            {
                OpType = "SiLU",
                Inputs = new List<string> { x },
                Outputs = new List<string> { mul.Outputs[0] },
                Attributes = new Dictionary<string, JsonElement>(),
            };
            remove.Add(i);
            fused++;
        }
        foreach (var idx in remove.OrderByDescending(v => v)) graph.Nodes.RemoveAt(idx);
        return fused;
    }

    /// <summary>How many chains the last FuseInstanceNorm run claimed. A fusion that stops matching is
    /// silent everywhere else - the graph still computes the right answer, just slowly.</summary>
    public static int LastInstanceNormFused;

    /// <summary>How many chains the last FuseAtan2 run claimed.</summary>
    public static int LastAtan2Fused;

    /// <summary>
    /// Fuse the nine-node ADAPTIVE normalisation chain into one <c>FusedInstanceNorm</c> node.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <code>
    ///   mean = ReduceMean(x, axes)    d   = Sub(x, mean)     d2  = Mul(d, d)   [or Pow(d, 2)]
    ///   var  = ReduceMean(d2, axes)   ve  = Add(var, eps)    std = Sqrt(ve)
    ///   n    = Div(d, std)            y0  = Mul(n, scale)    y   = Add(y0, bias)
    /// </code>
    /// </para>
    /// <para>
    /// ⭐ WHY. MEASURED on Kokoro-82M: <b>65 of these, 585 nodes, 24% of a 2,463-node graph</b>, none of
    /// which <see cref="FuseLayerNorm"/> can claim. At the ~1 ms per real node this engine costs in a
    /// browser that is most of a second of pure host orchestration. Whisper's LayerNorm pass is the
    /// precedent: 20% fewer nodes bought 27% of the decode step.
    /// </para>
    /// <para>
    /// ⚠️ THREE THINGS MAKE IT INVISIBLE TO THE LAYERNORM PASS, and all three are the adaptive-norm
    /// signature rather than incidental: the square is <c>Mul(d, d)</c> rather than <c>Pow(d, 2)</c>; the
    /// axes arrive as an INPUT (opset 18+) rather than an attribute; and the scale and bias are computed
    /// at RUNTIME from a style vector rather than being weights. The last one is also the discriminator
    /// this pass relies on.
    /// </para>
    /// <para>
    /// 🔴 THE CONSERVATIVE RULE, AND WHY. The optimizer runs BEFORE shape inference, so nothing here can
    /// see whether scale is shaped like the normalised axis (LayerNorm) or like the channel axis
    /// (InstanceNorm) - and the two are the same nine nodes. So this claims a chain ONLY when scale and
    /// bias are NOT initializers: a classic LayerNorm's are always weights, an adaptive norm's never are.
    /// A longhand InstanceNorm with constant parameters is therefore left alone, which costs a fusion and
    /// cannot cost a wrong answer. <c>FusedInstanceNormOperator</c> then validates the channel count at
    /// execute time and throws rather than reading off the end of a buffer.
    /// </para>
    /// </remarks>
    private static int FuseInstanceNorm(ModelGraph graph)
    {
        var rej = new Dictionary<string, int>();
        void No(string why) { rej[why] = rej.GetValueOrDefault(why) + 1; }
        LastInstanceNormRejects = rej;
        if (!Has(graph, "ReduceMean")) return 0;
        int fused = 0;
        var remove = new HashSet<int>();

        var consumers = CountUses(graph);

        int SoleConsumer(string name, string expectedOp)
        {
            if (consumers.GetValueOrDefault(name, 0) != 1) return -1;
            for (int j = 0; j < graph.Nodes.Count; j++)
            {
                if (remove.Contains(j)) continue;
                if (graph.Nodes[j].Inputs.Contains(name))
                    return graph.Nodes[j].OpType == expectedOp ? j : -1;
            }
            return -1;
        }

        // The reduced axes, from the `axes` attribute (opset < 18) or input 1 (opset 18+). Exactly one
        // axis: this normalises a trailing run and takes its channels from the dim before it.
        bool TryAxis(GraphNode node, out int axis)
        {
            axis = 0;
            if (node.Attributes != null && node.Attributes.TryGetValue("axes", out var el))
            {
                var list = ReadIntList(el);
                if (list.Count != 1) return false;
                axis = list[0];
                return true;
            }
            if (node.Inputs.Count < 2 || string.IsNullOrEmpty(node.Inputs[1])) return false;
            if (graph.ConstantData != null && graph.ConstantData.TryGetValue(node.Inputs[1], out var iv)
                && iv.Length == 1) { axis = iv[0]; return true; }
            return false;
        }

        // keepdims must be on, or Sub(x, mean) would not broadcast back over the reduced axis.
        bool KeepsDims(GraphNode node)
            => node.Attributes == null || !node.Attributes.TryGetValue("keepdims", out var el)
               || ReadIntList(el) is { Count: 1 } l && l[0] == 1;

        bool IsInitializer(string name)
            => !string.IsNullOrEmpty(name) && graph.Initializers.ContainsKey(name);

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            if (remove.Contains(i)) continue;
            var meanNode = graph.Nodes[i];
            if (meanNode.OpType != "ReduceMean" || meanNode.Inputs.Count < 1) continue;
            No("candidates");
            var x = meanNode.Inputs[0];
            var meanOut = meanNode.Outputs.Count > 0 ? meanNode.Outputs[0] : null;
            if (string.IsNullOrEmpty(x) || string.IsNullOrEmpty(meanOut)) continue;
            if (!TryAxis(meanNode, out var axis)) { No("mean axes not a known single axis"); continue; }
            if (!KeepsDims(meanNode)) { No("mean does not keep dims"); continue; }

            int subIdx = SoleConsumer(meanOut, "Sub");
            if (subIdx < 0) { No("mean not solely consumed by Sub"); continue; }
            var sub = graph.Nodes[subIdx];
            if (sub.Inputs.Count != 2 || sub.Inputs[0] != x || sub.Inputs[1] != meanOut)
            { No("Sub is not (x, mean)"); continue; }
            var d = sub.Outputs[0];

            // d feeds the square (twice, when it is Mul(d,d)) and the Div.
            int sqIdx = -1, divIdx = -1;
            bool squareIsMul = false;
            for (int j = 0; j < graph.Nodes.Count; j++)
            {
                if (remove.Contains(j) || !graph.Nodes[j].Inputs.Contains(d)) continue;
                var nj = graph.Nodes[j];
                if (nj.OpType == "Div") divIdx = j;
                else if (nj.OpType == "Mul" && nj.Inputs.Count == 2 && nj.Inputs[0] == d && nj.Inputs[1] == d)
                { sqIdx = j; squareIsMul = true; }
                else if (nj.OpType == "Pow" && nj.Inputs.Count == 2 && nj.Inputs[0] == d) sqIdx = j;
            }
            if (sqIdx < 0 || divIdx < 0) { No("d does not feed a square and a Div"); continue; }
            // Mul(d,d) occupies TWO input slots, so d has three consumers in that form and two in Pow's.
            var expectedD = squareIsMul ? 3 : 2;
            if (consumers.GetValueOrDefault(d, 0) != expectedD)
            { No($"d consumers != {expectedD}"); continue; }
            if (!squareIsMul)
            {
                if (!TryConstScalar(graph, graph.Nodes[sqIdx].Inputs[1], out var exp)
                    || Math.Abs(exp - 2f) > 1e-6f) { No("Pow exponent not a known 2"); continue; }
            }

            int varIdx = SoleConsumer(graph.Nodes[sqIdx].Outputs[0], "ReduceMean");
            if (varIdx < 0) { No("square not solely consumed by ReduceMean"); continue; }
            var varNode = graph.Nodes[varIdx];
            if (!TryAxis(varNode, out var varAxis) || varAxis != axis)
            { No("variance reduces a different axis"); continue; }
            if (!KeepsDims(varNode)) { No("variance does not keep dims"); continue; }

            int epsIdx = SoleConsumer(varNode.Outputs[0], "Add");
            if (epsIdx < 0) { No("variance not solely consumed by Add"); continue; }
            var epsAdd = graph.Nodes[epsIdx];
            if (epsAdd.Inputs.Count != 2) continue;
            var epsName = epsAdd.Inputs[0] == varNode.Outputs[0] ? epsAdd.Inputs[1] : epsAdd.Inputs[0];
            if (!TryConstScalar(graph, epsName, out var epsilon)) { No("epsilon not a known constant"); continue; }

            int sqrtIdx = SoleConsumer(epsAdd.Outputs[0], "Sqrt");
            if (sqrtIdx < 0) { No("eps-Add not solely consumed by Sqrt"); continue; }

            var div = graph.Nodes[divIdx];
            if (div.Inputs.Count != 2 || div.Inputs[0] != d
                || div.Inputs[1] != graph.Nodes[sqrtIdx].Outputs[0]) { No("Div is not (d, std)"); continue; }
            if (consumers.GetValueOrDefault(div.Inputs[1]) != 1) { No("std not solely consumed by Div"); continue; }

            int mulIdx = SoleConsumer(div.Outputs[0], "Mul");
            if (mulIdx < 0) { No("Div not solely consumed by Mul"); continue; }
            var mul = graph.Nodes[mulIdx];
            if (mul.Inputs.Count != 2) continue;
            var scale = mul.Inputs[0] == div.Outputs[0] ? mul.Inputs[1] : mul.Inputs[0];

            int biasIdx = SoleConsumer(mul.Outputs[0], "Add");
            if (biasIdx < 0) { No("Mul not solely consumed by Add"); continue; }
            var biasAdd = graph.Nodes[biasIdx];
            if (biasAdd.Inputs.Count != 2) continue;
            var bias = biasAdd.Inputs[0] == mul.Outputs[0] ? biasAdd.Inputs[1] : biasAdd.Inputs[0];

            // See the remarks: initializer parameters mean this may be a LayerNorm, whose scale is shaped
            // like the NORMALISED axis, and nothing here can see shapes. Leave it to FuseLayerNorm.
            if (IsInitializer(scale) || IsInitializer(bias))
            { No("scale/bias are initializers - possibly a LayerNorm"); continue; }
            if (string.IsNullOrEmpty(scale) || string.IsNullOrEmpty(bias)) continue;

            graph.Nodes[i] = new GraphNode
            {
                OpType = "FusedInstanceNorm",
                Inputs = new List<string> { x, scale, bias },
                Outputs = new List<string> { biasAdd.Outputs[0] },
                Attributes = new Dictionary<string, JsonElement>
                {
                    ["axis"] = MLJson.ToElement(axis),
                    ["epsilon"] = MLJson.ToElement(epsilon),
                },
            };
            foreach (var idx in new[] { subIdx, sqIdx, varIdx, epsIdx, sqrtIdx, divIdx, mulIdx, biasIdx })
                remove.Add(idx);
            fused++;
        }

        foreach (var idx in remove.OrderByDescending(v => v)) graph.Nodes.RemoveAt(idx);
        LastInstanceNormFused = fused;
        return fused;
    }

    /// <summary>Where FuseAtan2 declined, by reason - a fusion that silently does nothing must say why.</summary>
    public static Dictionary<string, int> LastAtan2Rejects = new();

    /// <summary>
    /// Fuse an exporter's longhand <c>atan2</c> into one <c>FusedAtan2</c> node.
    /// </summary>
    /// <remarks>
    /// <para>
    /// ONNX has no Atan2, so every exporter writes the quadrant logic out by hand:
    /// <code>
    ///   d  = Div(y, x)            a  = Atan(d)
    ///   gt = Greater(y, 0)        lt = Less(x, 0)
    ///   ap = Add(a, pi)           am = Sub(a, pi)
    ///   w  = Where(gt, ap, am)    w1 = Where(lt, w, a)
    /// </code>
    /// </para>
    /// <para>
    /// THIS IS A CORRECTNESS FIX, not an optimization. The chain above is not atan2: at <c>y == +0</c>
    /// with <c>x &lt; 0</c> the <c>y &gt; 0</c> test is false, so it returns <c>-pi</c> where atan2
    /// returns <c>+pi</c>. That is not a corner case in a signal graph - the DC and Nyquist bins of the
    /// STFT of a REAL signal have an exactly zero imaginary part, so the entire DC phase channel takes
    /// the wrong sign of pi. MEASURED on Kokoro-82M: waveform correlation against onnxruntime 0.9503
    /// with the chain and 0.9936 with atan2, from that one channel of eleven. onnxruntime is not bitten
    /// by it only because its FFT leaves a ~1e-7 residue in that bin instead of a true zero.
    /// </para>
    /// <para>
    /// It is also far better conditioned: <c>y/x</c> overflows as x approaches 0 and the angle collapses
    /// onto +-pi/2 with its sign decided by rounding noise, while atan2 reads both components directly.
    /// </para>
    /// <para>
    /// Every internal tensor is single-consumer checked, and the Atan output is allowed EXACTLY its three
    /// consumers (Add, Sub, and the outer Where). A chain whose pieces are shared elsewhere is not this
    /// pattern, and fusing it would drop somebody's input.
    /// </para>
    /// </remarks>
    private static int FuseAtan2(ModelGraph graph)
    {
        var rej = new Dictionary<string, int>();
        void No(string why) { rej[why] = rej.GetValueOrDefault(why) + 1; }
        LastAtan2Rejects = rej;
        if (!Has(graph, "Atan")) return 0;
        int fused = 0;
        var remove = new HashSet<int>();

        var consumers = CountUses(graph);

        int SoleConsumer(string name, string expectedOp)
        {
            if (consumers.GetValueOrDefault(name, 0) != 1) return -1;
            for (int j = 0; j < graph.Nodes.Count; j++)
            {
                if (remove.Contains(j)) continue;
                if (graph.Nodes[j].Inputs.Contains(name))
                    return graph.Nodes[j].OpType == expectedOp ? j : -1;
            }
            return -1;
        }

        int ProducerOf(string name)
        {
            for (int j = 0; j < graph.Nodes.Count; j++)
            {
                if (remove.Contains(j)) continue;
                if (graph.Nodes[j].Outputs.Count > 0 && graph.Nodes[j].Outputs[0] == name) return j;
            }
            return -1;
        }

        // A constant that is pi. Read from FloatConstantData ONLY: ConstantData is int[] and reports pi
        // as 3, which would match a Add(a, 3) chain that is not this pattern at all.
        bool IsPi(string name)
            => !string.IsNullOrEmpty(name) && graph.FloatConstantData != null
               && graph.FloatConstantData.TryGetValue(name, out var v) && v.Length == 1
               && Math.Abs(v[0] - Math.PI) < 1e-5;

        bool IsZero(string name)
            => !string.IsNullOrEmpty(name) && graph.FloatConstantData != null
               && graph.FloatConstantData.TryGetValue(name, out var v) && v.Length == 1 && v[0] == 0f;

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            if (remove.Contains(i)) continue;
            var divNode = graph.Nodes[i];
            if (divNode.OpType != "Div" || divNode.Inputs.Count != 2) continue;
            No("candidates");
            var y = divNode.Inputs[0];
            var x = divNode.Inputs[1];
            var d = divNode.Outputs.Count > 0 ? divNode.Outputs[0] : null;
            if (string.IsNullOrEmpty(y) || string.IsNullOrEmpty(x) || string.IsNullOrEmpty(d)) continue;

            int atanIdx = SoleConsumer(d, "Atan");
            if (atanIdx < 0) { No("Div not solely consumed by Atan"); continue; }
            var a = graph.Nodes[atanIdx].Outputs[0];

            // The Atan output feeds exactly the two pi-adjustments and the outer Where.
            if (consumers.GetValueOrDefault(a, 0) != 3) { No("Atan consumers != 3"); continue; }
            int addIdx = -1, subIdx = -1, outerIdx = -1;
            for (int j = 0; j < graph.Nodes.Count; j++)
            {
                if (remove.Contains(j) || !graph.Nodes[j].Inputs.Contains(a)) continue;
                if (graph.Nodes[j].OpType == "Add") addIdx = j;
                else if (graph.Nodes[j].OpType == "Sub") subIdx = j;
                else if (graph.Nodes[j].OpType == "Where") outerIdx = j;
            }
            if (addIdx < 0 || subIdx < 0 || outerIdx < 0) { No("Atan does not feed Add, Sub and Where"); continue; }

            var add = graph.Nodes[addIdx];
            var sub = graph.Nodes[subIdx];
            if (add.Inputs.Count != 2 || sub.Inputs.Count != 2) continue;
            // Add(a, pi) in either order; Sub(a, pi) only in that order - pi - a is a different function.
            if (!IsPi(add.Inputs[0] == a ? add.Inputs[1] : add.Inputs[0])) { No("Add is not a + pi"); continue; }
            if (sub.Inputs[0] != a || !IsPi(sub.Inputs[1])) { No("Sub is not a - pi"); continue; }

            int innerIdx = SoleConsumer(add.Outputs[0], "Where");
            if (innerIdx < 0 || SoleConsumer(sub.Outputs[0], "Where") != innerIdx)
            { No("Add/Sub do not meet at one Where"); continue; }
            var inner = graph.Nodes[innerIdx];
            if (inner.Inputs.Count != 3 || inner.Inputs[1] != add.Outputs[0] || inner.Inputs[2] != sub.Outputs[0])
            { No("inner Where is not (gt, a+pi, a-pi)"); continue; }

            // The inner condition must be `y > 0`, on the SAME y the Div divides.
            int gtIdx = ProducerOf(inner.Inputs[0]);
            if (gtIdx < 0 || graph.Nodes[gtIdx].OpType != "Greater") { No("inner condition is not Greater"); continue; }
            var gt = graph.Nodes[gtIdx];
            if (gt.Inputs.Count != 2 || gt.Inputs[0] != y || !IsZero(gt.Inputs[1])) { No("Greater is not (y, 0)"); continue; }
            if (consumers.GetValueOrDefault(gt.Outputs[0], 0) != 1) { No("Greater output shared"); continue; }

            if (SoleConsumer(inner.Outputs[0], "Where") != outerIdx) { No("inner Where not consumed by outer"); continue; }
            var outer = graph.Nodes[outerIdx];
            if (outer.Inputs.Count != 3 || outer.Inputs[1] != inner.Outputs[0] || outer.Inputs[2] != a)
            { No("outer Where is not (lt, inner, a)"); continue; }

            // The outer condition must be `x < 0`, on the SAME x the Div divides by.
            int ltIdx = ProducerOf(outer.Inputs[0]);
            if (ltIdx < 0 || graph.Nodes[ltIdx].OpType != "Less") { No("outer condition is not Less"); continue; }
            var lt = graph.Nodes[ltIdx];
            if (lt.Inputs.Count != 2 || lt.Inputs[0] != x || !IsZero(lt.Inputs[1])) { No("Less is not (x, 0)"); continue; }
            if (consumers.GetValueOrDefault(lt.Outputs[0], 0) != 1) { No("Less output shared"); continue; }

            graph.Nodes[i] = new GraphNode
            {
                OpType = "FusedAtan2",
                Inputs = new List<string> { y, x },
                Outputs = new List<string> { outer.Outputs[0] },
                Attributes = new Dictionary<string, JsonElement>(),
            };
            foreach (var idx in new[] { atanIdx, addIdx, subIdx, innerIdx, outerIdx, gtIdx, ltIdx })
                remove.Add(idx);
            fused++;
        }

        foreach (var idx in remove.OrderByDescending(v => v)) graph.Nodes.RemoveAt(idx);
        LastAtan2Fused = fused;
        return fused;
    }

    /// <summary>
    /// Fuse the nine-node LayerNorm formula back into one <c>LayerNormalization</c> node.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Opset 14 has no <c>LayerNormalization</c> operator, so exporters emit the whole formula as
    /// primitives. MEASURED on Whisper's <c>decoder_with_past</c>: the chain below appears 13 times, so
    /// <b>117 of the 465 nodes a decode step walks - 25% - are one operator written out longhand</b>. This
    /// engine already has both a <c>LayerNormOperator</c> and a row-wise <c>LayerNormKernel</c>; the
    /// optimizer fused Linear, Attention and ScaledMatMul and had no LayerNorm pass at all.
    /// </para>
    /// <para>
    /// The exact shape, read off the graph rather than assumed (tools/probe-layernorm-pattern.cs):
    /// <code>
    ///   mean = ReduceMean(x)          d   = Sub(x, mean)      d2  = Pow(d, 2)
    ///   var  = ReduceMean(d2)         ve  = Add(var, eps)     std = Sqrt(ve)
    ///   n    = Div(d, std)            s   = Mul(n, weight)    y   = Add(s, bias)
    /// </code>
    /// </para>
    /// <para>
    /// ⚠️ WHY THIS IS WORTH MORE THAN THE NODE COUNT SUGGESTS, and why Constant elimination was not:
    /// Constants are ~36% of the node count and almost none of the node TIME - an empty Execute, nothing
    /// rented, nothing dispatched - so removing 284 of them moved a decode step by 4%. These nine are all
    /// REAL work: nine dispatches, nine sets of pool traffic and shape interpretation, replaced by one.
    /// At the ~1 ms per real node this engine costs in a browser, that is the difference.
    /// </para>
    /// <para>
    /// ⚠️ Every link is single-consumer checked. A partially-shared chain is not this pattern - some
    /// exports reuse the mean or the normalised value elsewhere - and fusing one would silently drop a
    /// consumer's input.
    /// </para>
    /// </remarks>
    /// <summary>Where FuseLayerNorm declined, by reason - a fusion that silently does nothing must say why.</summary>
    public static Dictionary<string, int> LastLayerNormRejects = new();

    private static int FuseLayerNorm(ModelGraph graph)
    {
        var rej = new Dictionary<string, int>();
        void No(string why) { rej[why] = rej.GetValueOrDefault(why) + 1; }
        LastLayerNormRejects = rej;
        if (!Has(graph, "ReduceMean")) return 0;
        int fused = 0;
        var remove = new HashSet<int>();

        var producer = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < graph.Nodes.Count; i++)
            foreach (var o in graph.Nodes[i].Outputs)
                if (!string.IsNullOrEmpty(o)) producer[o] = i;

        var consumers = CountUses(graph);

        // The single consumer of `name`, or -1 when it is shared, dead, or already claimed.
        int SoleConsumer(string name, string expectedOp)
        {
            if (consumers.GetValueOrDefault(name, 0) != 1) return -1;
            for (int j = 0; j < graph.Nodes.Count; j++)
            {
                if (remove.Contains(j)) continue;
                if (graph.Nodes[j].Inputs.Contains(name))
                    return graph.Nodes[j].OpType == expectedOp ? j : -1;
            }
            return -1;
        }

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            if (remove.Contains(i)) continue;
            var meanNode = graph.Nodes[i];
            if (meanNode.OpType != "ReduceMean" || meanNode.Inputs.Count < 1) continue;
            No("candidates");
            var x = meanNode.Inputs[0];
            var meanOut = meanNode.Outputs.Count > 0 ? meanNode.Outputs[0] : null;
            if (string.IsNullOrEmpty(x) || string.IsNullOrEmpty(meanOut)) continue;

            // mean -> Sub(x, mean)
            int subIdx = SoleConsumer(meanOut, "Sub");
            if (subIdx < 0) { No("mean not solely consumed by Sub"); continue; }
            var sub = graph.Nodes[subIdx];
            if (sub.Inputs.Count != 2 || sub.Inputs[0] != x || sub.Inputs[1] != meanOut) { No("Sub is not (x, mean)"); continue; }
            var d = sub.Outputs[0];

            // d feeds exactly two consumers: Pow (variance branch) and Div (normalise branch).
            if (consumers.GetValueOrDefault(d, 0) != 2) { No("d consumers != 2 (=" + consumers.GetValueOrDefault(d, 0) + ")"); continue; }
            int powIdx = -1, divIdx = -1;
            for (int j = 0; j < graph.Nodes.Count; j++)
            {
                if (remove.Contains(j) || !graph.Nodes[j].Inputs.Contains(d)) continue;
                if (graph.Nodes[j].OpType == "Pow") powIdx = j;
                else if (graph.Nodes[j].OpType == "Div") divIdx = j;
            }
            if (powIdx < 0 || divIdx < 0) { No("d does not feed Pow and Div"); continue; }

            // Pow's exponent must be 2 - anything else is not a variance.
            var pow = graph.Nodes[powIdx];
            if (pow.Inputs.Count != 2 || pow.Inputs[0] != d) continue;
            if (!TryConstScalar(graph, pow.Inputs[1], out var exponent) || Math.Abs(exponent - 2f) > 1e-6f)
            { No("Pow exponent not a known 2"); continue; }

            int varIdx = SoleConsumer(pow.Outputs[0], "ReduceMean");
            if (varIdx < 0) { No("Pow not solely consumed by ReduceMean"); continue; }
            int epsIdx = SoleConsumer(graph.Nodes[varIdx].Outputs[0], "Add");
            if (epsIdx < 0) { No("var not solely consumed by Add"); continue; }
            var epsAdd = graph.Nodes[epsIdx];
            if (epsAdd.Inputs.Count != 2) continue;
            var epsName = epsAdd.Inputs[0] == graph.Nodes[varIdx].Outputs[0] ? epsAdd.Inputs[1] : epsAdd.Inputs[0];
            if (!TryConstScalar(graph, epsName, out var epsilon)) { No("epsilon not a known constant"); continue; }

            int sqrtIdx = SoleConsumer(epsAdd.Outputs[0], "Sqrt");
            if (sqrtIdx < 0) { No("eps-Add not solely consumed by Sqrt"); continue; }

            // Div must be d / std, in that order - std / d is a different function entirely.
            var div = graph.Nodes[divIdx];
            if (div.Inputs.Count != 2 || div.Inputs[0] != d
                || div.Inputs[1] != graph.Nodes[sqrtIdx].Outputs[0]) { No("Div is not (d, std)"); continue; }
            if (consumers.GetValueOrDefault(div.Inputs[1]) != 1) { No("std not solely consumed by Div"); continue; }

            // Tail: Mul by the weight, then Add the bias. Both must be initializers - a runtime scale is
            // not a LayerNorm parameter and the kernel takes them as weights.
            int mulIdx = SoleConsumer(div.Outputs[0], "Mul");
            if (mulIdx < 0) { No("Div not solely consumed by Mul"); continue; }
            var mul = graph.Nodes[mulIdx];
            if (mul.Inputs.Count != 2) continue;
            var weight = mul.Inputs[0] == div.Outputs[0] ? mul.Inputs[1] : mul.Inputs[0];
            if (!graph.Initializers.ContainsKey(weight)) { No("weight not an initializer"); continue; }

            int biasIdx = SoleConsumer(mul.Outputs[0], "Add");
            if (biasIdx < 0) { No("Mul not solely consumed by Add"); continue; }
            var biasAdd = graph.Nodes[biasIdx];
            if (biasAdd.Inputs.Count != 2) continue;
            var bias = biasAdd.Inputs[0] == mul.Outputs[0] ? biasAdd.Inputs[1] : biasAdd.Inputs[0];
            if (!graph.Initializers.ContainsKey(bias)) { No("bias not an initializer"); continue; }

            // The normalised axis comes from the ReduceMean that produced the mean. ONNX allows `axes` as
            // an attribute (opset < 18) or as input 1; only the attribute form is handled, and a chain
            // whose axes cannot be read is left alone rather than guessed at.
            int axis;
            if (meanNode.Attributes != null && meanNode.Attributes.TryGetValue("axes", out var axesEl))
            {
                var axes = ReadIntList(axesEl);
                if (axes.Count != 1) continue;     // LayerNorm normalises one trailing axis
                axis = axes[0];
            }
            else { No("ReduceMean has no axes attribute"); continue; }

            var lnNode = new GraphNode
            {
                OpType = "LayerNormalization",
                Inputs = new List<string> { x, weight, bias },
                Outputs = new List<string> { biasAdd.Outputs[0] },
                Attributes = new Dictionary<string, JsonElement>
                {
                    ["axis"] = MLJson.ToElement(axis),
                    ["epsilon"] = MLJson.ToElement(epsilon),
                },
            };

            graph.Nodes[i] = lnNode;
            foreach (var idx in new[] { subIdx, powIdx, varIdx, epsIdx, sqrtIdx, divIdx, mulIdx, biasIdx })
                remove.Add(idx);
            fused++;
        }

        foreach (var idx in remove.OrderByDescending(v => v)) graph.Nodes.RemoveAt(idx);
        return fused;
    }

    /// <summary>GELU in its tanh form: the fused nodes have the exact one only, so it stays a node of its own.</summary>
    private static bool IsTanhGelu(GraphNode node) => node.OpType == "Gelu" && node.Attributes != null && node.Attributes.TryGetValue("approximate", out var a) && a.ValueKind == JsonValueKind.String && a.GetString() == "tanh";

    /// <summary>Read a 1-element constant (initializer or folded value) as a float, if it is known.</summary>
    private static bool TryConstScalar(ModelGraph graph, string name, out float value)
    {
        value = 0f;
        if (string.IsNullOrEmpty(name)) return false;
        if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var f)
            && f.Length == 1) { value = f[0]; return true; }
        if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var iv)
            && iv.Length == 1) { value = iv[0]; return true; }
        return false;
    }

    /// <summary>Read an attribute that is a single int or a list of ints.</summary>
    private static List<int> ReadIntList(JsonElement el)
    {
        var list = new List<int>();
        if (el.ValueKind == JsonValueKind.Number) list.Add(el.GetInt32());
        else if (el.ValueKind == JsonValueKind.Array)
            foreach (var item in el.EnumerateArray())
                if (item.ValueKind == JsonValueKind.Number) list.Add(item.GetInt32());
        return list;
    }

    /// <summary>
    /// True when adding a constant of <paramref name="biasShape"/> to this MatMul/Gemm's output is a per-column bias:
    /// every leading dimension is 1 and the last equals N. A scalar (or any other broadcast) is NOT a bias.
    /// </summary>
    private static bool IsPerColumnBias(ModelGraph graph, GraphNode matmul, int[] biasShape)
    {
        if (biasShape.Length == 0) return false;                                  // scalar
        for (int d = 0; d < biasShape.Length - 1; d++)
            if (biasShape[d] != 1) return false;
        int n = biasShape[^1];
        // A rank-1 constant B is a matrix-VECTOR product ([..,K] x [K] -> [..]): there are no output columns for a bias
        // to add to, and FusedLinear would read the vector as a [K, N] weight.
        if (matmul.Inputs.Count >= 2 && graph.Initializers.TryGetValue(matmul.Inputs[1], out var w1) && w1.Length < 2)
            return false;
        // N from the weight when it is a constant ([K,N]; transB Gemm never gets here). When the weight is an
        // activation its width is unknown at this point, so require a real vector (a 1-wide Add is a scalar).
        if (matmul.Inputs.Count >= 2 && graph.Initializers.TryGetValue(matmul.Inputs[1], out var w) && w.Length >= 2)
        {
            // [K, N] (ONNX MatMul) - or [N, K] for a weight a TFLite FullyConnected was converted with: FusedLinear detects either layout at
            // execute time, and EfficientNet-Lite0's dense layer ([1000, 1280] weight, [1000] bias) is exactly that. Accepting only [K, N] here
            // broke it (the plain MatMul then read the transposed weight: "no usable F32 data ... needs K*N=1638400"); caught by the full sweep.
            // A scalar bias (width 1) still matches neither dimension, so the nemo128 case stays unfused.
            return w.Length == 2 ? (n == w[0] || n == w[1]) : n == w[^1];
        }
        return n > 1;
    }

    /// <summary>
    /// Detect and fuse MatMul → Add → Activation patterns.
    /// Returns the number of fused sequences found.
    /// </summary>
    /// <summary>Conv + BatchNormalization pairs the last <see cref="Optimize"/> fused (pass "convbn").</summary>
    public static int LastConvBatchNormFused;

    /// <summary>
    /// Conv -> BatchNormalization becomes one Conv with the BatchNorm's parameters as inputs 3..6 and its epsilon as <see cref="Operators.ConvOperator.FusedBatchNormEpsilon"/>
    /// (ONNX Runtime does the same fold; MobileNetV2 has 53 such pairs, 53 of its 164 WebGPU dispatches). Only where it is safe to fold: the Conv's output feeds that BatchNorm
    /// alone and is not a graph output; the weight is an initializer no other node reads (it is folded in place); the bias, if any, an initializer too; the BatchNorm's
    /// parameters are initializers with one value per output channel; no training mode; not a channel-last Conv.
    /// </summary>
    private static int FuseConvBatchNorm(ModelGraph graph)
    {
        if (!Has(graph, "BatchNormalization")) return 0;
        var consumers = CountUses(graph);
        var consumerOf = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int j = 0; j < graph.Nodes.Count; j++)
            foreach (var input in graph.Nodes[j].Inputs)
                if (!string.IsNullOrEmpty(input)) consumerOf[input] = j;
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        static long Count(int[] shape) { long n = 1; foreach (var d in shape) n *= d; return n; }
        var remove = new HashSet<int>();
        int fused = 0;
        for (int ci = 0; ci < graph.Nodes.Count; ci++)
        {
            var conv = graph.Nodes[ci];
            if (conv.OpType != "Conv" || conv.Outputs.Count != 1 || conv.Inputs.Count < 2 || conv.Inputs.Count > 3) continue;
            if (conv.Attributes != null && conv.Attributes.TryGetValue("_data_format", out var df) && df.ValueKind == JsonValueKind.String && df.GetString() == "NHWC") continue;
            string y = conv.Outputs[0];
            if (graphOutputs.Contains(y) || consumers.GetValueOrDefault(y) != 1 || !consumerOf.TryGetValue(y, out int bi) || remove.Contains(bi)) continue;
            var bn = graph.Nodes[bi];
            if (bn.OpType != "BatchNormalization" || bn.Inputs.Count != 5 || bn.Outputs.Count != 1 || bn.Inputs[0] != y) continue;
            if (bn.Attributes != null && bn.Attributes.TryGetValue("training_mode", out var tm) && tm.ValueKind == JsonValueKind.Number && tm.GetDouble() != 0) continue;
            string w = conv.Inputs[1], b = conv.Inputs.Count > 2 ? conv.Inputs[2] : "";
            if (!graph.Initializers.TryGetValue(w, out var wShape) || wShape.Length < 3 || consumers.GetValueOrDefault(w) != 1) continue;
            if (!string.IsNullOrEmpty(b) && !graph.Initializers.ContainsKey(b)) continue;
            bool paramsOk = true;
            for (int p = 1; p < 5; p++) paramsOk &= graph.Initializers.TryGetValue(bn.Inputs[p], out var ps) && Count(ps) == wShape[0];
            if (!paramsOk) continue;
            var eps = bn.Attributes != null && bn.Attributes.TryGetValue("epsilon", out var e) && e.ValueKind == JsonValueKind.Number ? e : JsonDocument.Parse("1e-05").RootElement.Clone();
            conv.Inputs = new List<string> { conv.Inputs[0], w, b, bn.Inputs[1], bn.Inputs[2], bn.Inputs[3], bn.Inputs[4] };
            conv.Attributes ??= new Dictionary<string, JsonElement>();
            conv.Attributes[Operators.ConvOperator.FusedBatchNormEpsilon] = eps;
            conv.Outputs[0] = bn.Outputs[0];
            remove.Add(bi);
            fused++;
        }
        if (remove.Count > 0) graph.Nodes = graph.Nodes.Where((_, i) => !remove.Contains(i)).ToList();
        if (OptTrace && fused > 0) Console.WriteLine($"[GraphOptimizer] convbn: {fused} Conv + BatchNormalization pairs fused");
        return fused;
    }

    /// <summary>Conv + activation pairs the last <see cref="Optimize"/> fused (pass "convact").</summary>
    public static int LastConvActivationFused;

    /// <summary>
    /// Conv -> Relu, or -> Clip with constant min 0 and max 6 (ReLU6) or no max (ReLU), becomes one Conv with <see cref="Operators.ConvOperator.FusedActivation"/>: the kernels apply
    /// it in their stores (the same expression as the standalone ops, so the same bits), one dispatch and one pass over the activations fewer. Only where the Conv's output feeds
    /// that activation alone and is not a graph output. MobileNetV2: 36 Relu.
    /// </summary>
    private static int FuseConvActivation(ModelGraph graph)
    {
        if (!Has(graph, "Conv")) return 0;
        var consumers = CountUses(graph);
        var consumerOf = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int j = 0; j < graph.Nodes.Count; j++)
            foreach (var input in graph.Nodes[j].Inputs)
                if (!string.IsNullOrEmpty(input)) consumerOf[input] = j;
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        bool AttrFloat(GraphNode n, string name, out float v)
        {
            v = 0f;
            if (n.Attributes == null || !n.Attributes.TryGetValue(name, out var e) || e.ValueKind != JsonValueKind.Number) return false;
            v = (float)e.GetDouble(); return true;
        }
        int Code(GraphNode a)
        {
            if (a.OpType == "Relu") return Conv2DKernel.ActRelu;
            if (a.OpType != "Clip") return Conv2DKernel.ActNone;
            bool hasMin = a.Inputs.Count > 1 && !string.IsNullOrEmpty(a.Inputs[1]) ? TryConstScalar(graph, a.Inputs[1], out var min) : AttrFloat(a, "min", out min);
            bool maxGiven = a.Inputs.Count > 2 && !string.IsNullOrEmpty(a.Inputs[2]) || (a.Attributes?.ContainsKey("max") ?? false);
            bool hasMax = a.Inputs.Count > 2 && !string.IsNullOrEmpty(a.Inputs[2]) ? TryConstScalar(graph, a.Inputs[2], out var max) : AttrFloat(a, "max", out max);
            if (!hasMin || min != 0f) return Conv2DKernel.ActNone;
            if (!maxGiven) return Conv2DKernel.ActRelu;
            return hasMax && max == 6f ? Conv2DKernel.ActRelu6 : Conv2DKernel.ActNone;
        }
        var remove = new HashSet<int>();
        int fused = 0;
        for (int ci = 0; ci < graph.Nodes.Count; ci++)
        {
            var conv = graph.Nodes[ci];
            if (conv.OpType != "Conv" || conv.Outputs.Count != 1) continue;
            if (conv.Attributes != null && conv.Attributes.ContainsKey(Operators.ConvOperator.FusedActivation)) continue;
            string y = conv.Outputs[0];
            if (graphOutputs.Contains(y) || consumers.GetValueOrDefault(y) != 1 || !consumerOf.TryGetValue(y, out int ai) || remove.Contains(ai)) continue;
            var act = graph.Nodes[ai];
            if (act.Outputs.Count != 1 || act.Inputs.Count == 0 || act.Inputs[0] != y) continue;
            int code = Code(act);
            if (code == Conv2DKernel.ActNone) continue;
            conv.Attributes ??= new Dictionary<string, JsonElement>();
            conv.Attributes[Operators.ConvOperator.FusedActivation] = JsonDocument.Parse(code.ToString(System.Globalization.CultureInfo.InvariantCulture)).RootElement.Clone();
            conv.Outputs[0] = act.Outputs[0];
            remove.Add(ai);
            fused++;
        }
        if (remove.Count > 0) graph.Nodes = graph.Nodes.Where((_, i) => !remove.Contains(i)).ToList();
        if (OptTrace && fused > 0) Console.WriteLine($"[GraphOptimizer] convact: {fused} Conv + activation pairs fused");
        return fused;
    }

    private static int FuseLinearLayers(ModelGraph graph)
    {
        int fusedCount = 0;
        var nodesToRemove = new HashSet<int>();

        // Build output → node index map for fast lookup
        var outputToNodeIdx = new Dictionary<string, int>();
        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            foreach (var output in graph.Nodes[i].Outputs)
                outputToNodeIdx[output] = i;
        }

        // Build output → consumer count map (can only fuse if output has exactly 1 consumer)
        var outputConsumerCount = CountUses(graph);

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            if (nodesToRemove.Contains(i)) continue;
            var matmulNode = graph.Nodes[i];
            if (matmulNode.OpType != "MatMul" && matmulNode.OpType != "Gemm") continue;

            // Don't fuse Gemm nodes with transB=1 or non-default alpha/beta —
            // FusedLinearKernel assumes [K,N] weight layout, but transB=1 stores as [N,K]
            if (matmulNode.OpType == "Gemm" && matmulNode.Attributes != null)
            {
                bool hasTransB = matmulNode.Attributes.TryGetValue("transB", out var transB)
                    && transB.ValueKind == System.Text.Json.JsonValueKind.Number && transB.GetInt32() != 0;
                bool hasAlpha = matmulNode.Attributes.TryGetValue("alpha", out var alpha)
                    && alpha.ValueKind == System.Text.Json.JsonValueKind.Number && alpha.GetSingle() != 1.0f;
                bool hasBeta = matmulNode.Attributes.TryGetValue("beta", out var beta)
                    && beta.ValueKind == System.Text.Json.JsonValueKind.Number && beta.GetSingle() != 1.0f;
                if (hasTransB || hasAlpha || hasBeta) continue;
            }
            // A Gemm that already adds its own C: FusedLinear takes ONE bias (input 2), so [A, B, C, addBias] would add C
            // and silently drop the Add's bias.
            if (matmulNode.OpType == "Gemm" && matmulNode.Inputs.Count > 2 && !string.IsNullOrEmpty(matmulNode.Inputs[2])) continue;

            string matmulOutput = matmulNode.Outputs[0];

            // Check: does MatMul output go to exactly one consumer?
            if (outputConsumerCount.GetValueOrDefault(matmulOutput, 0) != 1) continue;

            // Look for Add (bias) consuming MatMul output
            int addIdx = -1;
            for (int j = i + 1; j < graph.Nodes.Count && j <= i + 5; j++)
            {
                if (nodesToRemove.Contains(j)) continue;
                var candidate = graph.Nodes[j];
                if (candidate.OpType == "Add" && candidate.Inputs.Contains(matmulOutput))
                {
                    addIdx = j;
                    break;
                }
            }

            if (addIdx < 0) continue;
            var addNode = graph.Nodes[addIdx];
            string addOutput = addNode.Outputs[0];

            // The bias is the other input to Add (not the MatMul output)
            string biasName = addNode.Inputs[0] == matmulOutput ? addNode.Inputs[1] : addNode.Inputs[0];

            // The bias must be a constant that adds ONE value per output column: shape [1,...,1,N] with N the
            // weight's last dimension. An initializer alone is not enough - nemo128's `mel + log_zero_guard_value`
            // adds a SCALAR 0 after a [257,128] MatMul, and fusing it made FusedLinear read a 1-element "bias" for
            // 128 columns (bounds mismatch, then wrong values on any build that skipped the check).
            if (!graph.Initializers.TryGetValue(biasName, out var biasShape) || !IsPerColumnBias(graph, matmulNode, biasShape)) continue;

            // Look for optional activation consuming Add output
            string? activationType = null;
            int actIdx = -1;

            if (outputConsumerCount.GetValueOrDefault(addOutput, 0) == 1)
            {
                for (int j = addIdx + 1; j < graph.Nodes.Count && j <= addIdx + 3; j++)
                {
                    if (nodesToRemove.Contains(j)) continue;
                    var candidate = graph.Nodes[j];
                    if (candidate.Inputs.Count > 0 && candidate.Inputs[0] == addOutput)
                    {
                        // 🔴 NOT Clip. FusedLinear has no clamp epilogue, and "Clip" used to be fused and then run as ReLU
                        // ("RELU6 approximation"): wrong for EVERY Clip - ReLU6 lost its upper bound, and D-FINE's
                        // query_pos_head `Clip(-10, 10)` zeroed every negative position embedding (logits off by 4,
                        // boxes by 0.3 against onnxruntime; MEASURED 2026-11-08). The Clip stays its own exact node
                        // after the fused MatMul+bias.
                        if (candidate.OpType is "Relu" or "Gelu" or "Sigmoid" or "Tanh" && !IsTanhGelu(candidate))
                        {
                            activationType = candidate.OpType;
                            actIdx = j;
                            break;
                        }
                    }
                }
            }

            // Build fused node
            string fusedOutput = actIdx >= 0 ? graph.Nodes[actIdx].Outputs[0] : addOutput;
            var fusedNode = new GraphNode
            {
                OpType = "FusedLinear",
                Inputs = new List<string>(matmulNode.Inputs) { biasName },
                Outputs = new List<string> { fusedOutput },
                Attributes = new Dictionary<string, JsonElement>
                {
                    ["activation"] = MLJson.ToElement(activationType ?? "none")
                }
            };

            if (OptTrace)
                Console.WriteLine($"[opt-trace] FusedLinear #{fusedCount} {matmulNode.OpType} {matmulOutput} w={matmulNode.Inputs[1]}"
                    + $"[{(graph.Initializers.TryGetValue(matmulNode.Inputs[1], out var trW) ? string.Join(",", trW) : "act")}] "
                    + $"bias={biasName}[{string.Join(",", biasShape)}] act={activationType ?? "none"} -> {fusedOutput}");
            // Replace MatMul node with fused node, mark Add and Activation for removal
            graph.Nodes[i] = fusedNode;
            nodesToRemove.Add(addIdx);
            if (actIdx >= 0)
                nodesToRemove.Add(actIdx);

            fusedCount++;
        }

        // Remove fused-away nodes (iterate in reverse to preserve indices)
        foreach (var idx in nodesToRemove.OrderByDescending(i => i))
            graph.Nodes.RemoveAt(idx);

        return fusedCount;
    }

    /// <summary>
    /// Detect and fuse MatMul → Mul/Div (by scalar) patterns.
    /// Common in attention: scores = (Q * K^T) / sqrt(d_k)
    /// The Mul/Div by a constant scalar is folded into the MatMul as a scale factor.
    /// </summary>
    /// <summary>How many layers the last FuseMatMulIntegerToFloat run claimed.</summary>
    public static int LastMatMulIntegerFused;

    /// <summary>
    /// ONNX Runtime's quantize_dynamic writes a linear layer as five nodes after its DynamicQuantizeLinear: y = MatMulInteger(x_q, W_q, x_zp, W_zp), c = Cast(y, float),
    /// s = Mul(x_scale, W_scale), m = Mul(c, s), out = Add(m, bias). One <c>MatMulIntegerToFloat</c> does all of it. ZipVoice's int8 decoder holds 298 of them, and on
    /// WebGL every dispatch costs 2-4 ms whatever it computes (2026-12-17). Claimed only when y, c and m have no other reader, both scales are one value (x_scale from a
    /// DynamicQuantizeLinear or an initializer, W_scale an initializer) and the bias is an initializer of the weight's N values; without such an Add the node keeps m's name.
    /// </summary>
    private static int FuseMatMulIntegerToFloat(ModelGraph graph)
    {
        if (!Has(graph, "MatMulInteger")) return 0;
        var nodes = graph.Nodes;
        var readers = new Dictionary<string, List<int>>(StringComparer.Ordinal); var producer = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int j = 0; j < nodes.Count; j++)
        {
            foreach (var i in nodes[j].Inputs) if (!string.IsNullOrEmpty(i)) { if (!readers.TryGetValue(i, out var l)) readers[i] = l = new(); l.Add(j); }
            foreach (var o in nodes[j].Outputs) if (!string.IsNullOrEmpty(o)) producer[o] = j;
        }
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        int Only(string name, string op) => !graphOutputs.Contains(name) && readers.TryGetValue(name, out var l) && l.Count == 1 && nodes[l[0]].OpType == op ? l[0] : -1;
        static int Count(int[] shape) => shape.Aggregate(1, (a, b) => a * b);
        bool OneValue(string name) => graph.Initializers.TryGetValue(name, out var shape) ? Count(shape) == 1
            : producer.TryGetValue(name, out int p) && nodes[p].OpType == "DynamicQuantizeLinear" && nodes[p].Outputs.Count > 1 && nodes[p].Outputs[1] == name;
        var remove = new HashSet<int>(); var replace = new Dictionary<int, GraphNode>();
        for (int i = 0; i < nodes.Count; i++)
        {
            var mm = nodes[i];
            if (mm.OpType != "MatMulInteger" || mm.Inputs.Count < 2 || !graph.Initializers.TryGetValue(mm.Inputs[1], out var weight) || weight.Length != 2) continue;
            int cast = Only(mm.Outputs[0], "Cast"); if (cast < 0) continue;
            if (nodes[cast].Attributes == null || !nodes[cast].Attributes.TryGetValue("to", out var to) || to.ValueKind != JsonValueKind.Number || to.GetInt32() != 1) continue;
            int mul = Only(nodes[cast].Outputs[0], "Mul"); if (mul < 0 || nodes[mul].Inputs.Count != 2) continue;
            string scale = nodes[mul].Inputs[nodes[mul].Inputs[0] == nodes[cast].Outputs[0] ? 1 : 0];
            if (!producer.TryGetValue(scale, out int sp) || nodes[sp].OpType != "Mul" || nodes[sp].Inputs.Count != 2) continue;
            string sa = nodes[sp].Inputs[0], sb = nodes[sp].Inputs[1];
            if (graph.Initializers.ContainsKey(sa) && !graph.Initializers.ContainsKey(sb)) (sa, sb) = (sb, sa);
            if (!graph.Initializers.ContainsKey(sb) || !OneValue(sa) || !OneValue(sb)) continue;
            int last = mul; string bias = "";
            int add = Only(nodes[mul].Outputs[0], "Add");
            if (add >= 0 && nodes[add].Inputs.Count == 2)
            {
                string other = nodes[add].Inputs[nodes[add].Inputs[0] == nodes[mul].Outputs[0] ? 1 : 0];
                if (graph.Initializers.TryGetValue(other, out var bs) && Count(bs) == weight[1] && (bs.Length == 0 || bs[^1] == weight[1]) && bs.Length <= 1) { last = add; bias = other; }
            }
            string Input(int k) => mm.Inputs.Count > k ? mm.Inputs[k] : "";
            var inputs = new List<string> { mm.Inputs[0], mm.Inputs[1], sa, sb, Input(2), Input(3) };
            if (bias.Length > 0) inputs.Add(bias);
            replace[last] = new GraphNode { OpType = "MatMulIntegerToFloat", Inputs = inputs, Outputs = new List<string> { nodes[last].Outputs[0] } };
            remove.Add(i); remove.Add(cast); if (last != mul) remove.Add(mul);
        }
        if (replace.Count == 0) return 0;
        graph.Nodes = nodes.Select((n, i) => replace.TryGetValue(i, out var f) ? f : n).Where((_, i) => !remove.Contains(i)).ToList();   // the scales' Mul goes with the dead nodes
        if (OptTrace) Console.WriteLine($"[GraphOptimizer] mminteger: {replace.Count} quantized linear layers fused");
        return replace.Count;
    }

    private static int FuseScaledMatMul(ModelGraph graph)
    {
        int fusedCount = 0;
        var nodesToRemove = new HashSet<int>();

        var outputConsumerCount = CountUses(graph);

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            if (nodesToRemove.Contains(i)) continue;
            var matmulNode = graph.Nodes[i];
            if (matmulNode.OpType != "MatMul") continue;

            // Do NOT fuse a WEIGHT matmul (B = a graph initializer). FusedScaledMatMul is an F32
            // activation×activation op meant for attention Q·Kᵀ·scale; a quantized weight B (e.g. the
            // gemma tied LM head, Q6_K) would be read as F32 — ~5x past the compressed buffer → illegal
            // memory access. Weight matmuls take the dequant/weight path; the scale stays a separate node.
            if (matmulNode.Inputs.Count >= 2 && graph.Initializers.ContainsKey(matmulNode.Inputs[1])) continue;

            string matmulOutput = matmulNode.Outputs[0];
            if (outputConsumerCount.GetValueOrDefault(matmulOutput, 0) != 1) continue;

            // Look for Mul or Div by a scalar constant following the MatMul
            for (int j = i + 1; j < graph.Nodes.Count && j <= i + 3; j++)
            {
                if (nodesToRemove.Contains(j)) continue;
                var candidate = graph.Nodes[j];
                if (candidate.OpType != "Mul" && candidate.OpType != "Div") continue;
                if (!candidate.Inputs.Contains(matmulOutput)) continue;

                // The other input should be a scalar constant (initializer with 1 element)
                string scalarName = candidate.Inputs[0] == matmulOutput ? candidate.Inputs[1] : candidate.Inputs[0];
                if (!graph.Initializers.TryGetValue(scalarName, out var scalarShape)) continue;

                // Must be a scalar (total elements = 1)
                int scalarElements = scalarShape.Aggregate(1, (a, b) => a * b);
                if (scalarElements != 1) continue;

                // Build FusedScaledMatMul node
                var fusedNode = new GraphNode
                {
                    OpType = "FusedScaledMatMul",
                    Inputs = new List<string>(matmulNode.Inputs) { scalarName },
                    Outputs = new List<string> { candidate.Outputs[0] },
                    Attributes = new Dictionary<string, JsonElement>
                    {
                        ["is_div"] = MLJson.ToElement(candidate.OpType == "Div")
                    }
                };
                // 🔴 Carry the scale VALUE when it is known now. The operator used to read it only from the
                // executor's pre-read constants and, when the scalar was not among them, skipped the scaling
                // SILENTLY - Q·Kᵀ unscaled, plausible-looking but wrong attention (found 2026-10-10 by a
                // BERT-form test whose divisor was a plain initializer: off by 0.2 on every backend).
                float? scalarValue =
                    graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(scalarName, out var fsv) && fsv.Length == 1 ? fsv[0]
                    : graph.ConstantData != null && graph.ConstantData.TryGetValue(scalarName, out var dsv) && dsv.Length == 1 ? dsv[0]
                    : null;
                if (scalarValue is float known)
                    fusedNode.Attributes["scale"] = MLJson.ToElement(candidate.OpType == "Div" ? 1f / known : known);

                graph.Nodes[i] = fusedNode;
                nodesToRemove.Add(j);
                fusedCount++;
                break;
            }
        }

        foreach (var idx in nodesToRemove.OrderByDescending(i => i))
            graph.Nodes.RemoveAt(idx);

        return fusedCount;
    }

    /// <summary>
    /// Fuse a full decomposed self-attention subgraph into ONE <c>FusedAttention</c> node (flash-style online
    /// softmax — the [B·H, seq, seq] scores are never materialized). Matches the standard diffusers/torch ONNX
    /// export shape, anchored at the <c>Softmax</c>:
    ///   K → Transpose ─┐
    ///   Q ────────────→ MatMul(Q·Kᵀ) → Mul(×scale) → [Add(+zero-bias)] → Softmax → [Cast] → MatMul(probs·V) → out
    /// becomes <c>FusedAttention(Q, K, V) → out</c> with attrs causal=0, window=0, scale (read from the scale
    /// constant). Q/K/V are the [B·H, seq, head_dim] tensors feeding the MatMuls (their producing reshapes stay).
    /// The zero-bias branch (ConstantOfShape → Mul × 0 → Add) becomes dead and is removed by dead-node
    /// elimination. The operator derives n_heads/head_dim from the rank-3 Q at runtime, so this is shape-agnostic
    /// (works for every attention block/resolution). Guards: single-consumer on every fused tensor, both QKᵀ
    /// inputs must be activations (not a weight MatMul), K must be transposed. Falls through (no fusion) on any
    /// mismatch — correctness is never at risk, only the memory/perf win.
    /// </summary>
    private static int FuseAttention(ModelGraph graph)
    {
        if (!Has(graph, "Softmax")) return 0;
        int fusedCount = 0;
        var nodes = graph.Nodes;

        var producer = new Dictionary<string, int>();
        for (int i = 0; i < nodes.Count; i++)
            foreach (var o in nodes[i].Outputs)
                if (!string.IsNullOrEmpty(o)) producer[o] = i;
        var consumerCount = CountUses(graph);

        bool IsActivation(string name) => !string.IsNullOrEmpty(name) && !graph.Initializers.ContainsKey(name);
        int Prod(string name) => producer.TryGetValue(name, out var idx) ? idx : -1;
        int SingleConsumer(string name)
        {
            for (int i = 0; i < nodes.Count; i++) if (nodes[i].Inputs.Contains(name)) return i;
            return -1;
        }
        float? ScalarConst(string name)
        {
            if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var f) && f.Length >= 1) return f[0];
            if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var d) && d.Length >= 1) return d[0];
            return null;
        }
        // True if `name` is produced - possibly through pure data-movement ops - by a multiply or divide by a
        // scalar. That is the graph having ALREADY applied attention's 1/sqrt(head_dim) to Q, which means the
        // fused kernel must not apply its default on top.
        //
        // The reshape walk is the whole point. Whisper (onnx-community export) scales Q on the flat
        // [B, S, H*D] tensor and only THEN reshapes and transposes it into [B, H, S, D], so the scores
        // MatMul's Q input is a Transpose, not the Mul - a one-node lookback sees no pre-scale, leaves
        // scale at 0, and the kernel's 1/sqrt(64) lands on already-scaled scores. Scores shrink 8x, the
        // softmax over 1500 keys goes near-uniform, every position attends to everything equally, and the
        // decoder emits ONE token forever ("[ [ [ [ ..."). Reshape/Transpose/Squeeze/Unsqueeze/Identity
        // only move elements, and a scalar multiply commutes with all of them, so the pre-scale is just as
        // real on the other side of them.
        bool HasScalarPreScale(string name, int depth)
        {
            if (depth > 6) return false;
            int p = Prod(name);
            if (p < 0) return false;
            var n = nodes[p];
            switch (n.OpType)
            {
                // Mul is commutative, so a scalar on EITHER side is a scale. Div is not: only a scalar
                // DENOMINATOR scales the tensor. `c / X` is a reciprocal, which does not commute with the
                // reshapes below and is not a pre-scale at all - accepting it would suppress the kernel's
                // own 1/sqrt(head_dim) on a graph that never applied one.
                case "Mul":
                    return n.Inputs.Count == 2
                        && (IsProvablyScalar(n.Inputs[0], 0) || IsProvablyScalar(n.Inputs[1], 0));
                case "Div":
                    return n.Inputs.Count == 2 && IsProvablyScalar(n.Inputs[1], 0);
                case "Reshape":
                case "Transpose":
                case "Squeeze":
                case "Unsqueeze":
                case "Identity":
                case "Flatten":
                    return n.Inputs.Count >= 1 && HasScalarPreScale(n.Inputs[0], depth + 1);
                default:
                    return false;
            }
        }

        // Walk back through Mul/Div/Cast from `name`; true if it reaches a MatMul of two activations (the scores
        // branch) rather than a ConstantOfShape (the zero-bias branch).
        bool ReachesScoresMatMul(string name, int depth)
        {
            if (depth > 4) return false;
            int p = Prod(name);
            if (p < 0) return false;
            var n = nodes[p];
            if (n.OpType == "MatMul" && n.Inputs.Count == 2 && IsActivation(n.Inputs[0]) && IsActivation(n.Inputs[1])) return true;
            if (n.OpType is "Mul" or "Div" or "Cast")
                foreach (var inp in n.Inputs)
                    if (IsActivation(inp) && ReachesScoresMatMul(inp, depth + 1)) return true;
            return false;
        }
        // TRUE only when `name` is PROVABLY a 1-element tensor (scalar or [1]/[1,1]... - all broadcast-
        // equivalent), so multiplying by it commutes with any transpose. Sound-by-construction rules only;
        // anything unproven returns false and the fusion falls through (correctness never at risk).
        // Covers the DINOv2 scale chain: Shape -> Gather(scalar idx) -> Cast -> Pow/Div/Sqrt -> ... -> Sqrt.
        bool IsProvablyScalar(string name, int depth)
        {
            if (depth > 10 || string.IsNullOrEmpty(name)) return false;
            if (graph.Initializers.TryGetValue(name, out var shp))
            {
                long prod = 1;
                foreach (var d in shp) prod *= d;
                return prod == 1; // [] is normalized to [1] by Optimize pass 0
            }
            if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var fc) && fc.Length == 1) return true;
            if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var dc) && dc.Length == 1) return true;
            int p = Prod(name);
            if (p < 0) return false;
            var n = nodes[p];
            switch (n.OpType)
            {
                case "Sqrt": case "Cast": case "Reciprocal": case "Neg": case "Exp":
                case "Log": case "Abs": case "Floor": case "Ceil": case "Identity":
                case "Squeeze": case "Unsqueeze": // 1 element stays 1 element
                    return n.Inputs.Count >= 1 && IsProvablyScalar(n.Inputs[0], depth + 1);
                case "Mul": case "Div": case "Add": case "Sub": case "Pow":
                    return n.Inputs.Count == 2
                        && IsProvablyScalar(n.Inputs[0], depth + 1) && IsProvablyScalar(n.Inputs[1], depth + 1);
                case "Gather":
                    // Gather(data, 1-element index) is 1-element only when data is 1-D; the one 1-D-by-
                    // construction source is a Shape output.
                    return n.Inputs.Count == 2
                        && Prod(n.Inputs[0]) >= 0 && nodes[Prod(n.Inputs[0])].OpType == "Shape"
                        && IsProvablyScalar(n.Inputs[1], depth + 1);
                case "Slice":
                    // Slice of a Shape output (1-D by construction) with resolvable starts/ends producing
                    // exactly ONE element. The element count is rank-independent when both indices share a
                    // sign regime: [a,b) both >=0 -> b-a; both <0 -> b-a; a<0 with b clamped to the end
                    // (int.MaxValue after the int64->int32 clamp) -> -a. DAv3's scale chain is
                    // Slice(Shape(q), starts=[-1], ends=[MAX]) = the head_dim - count 1.
                    {
                        if (n.Inputs.Count < 3) return false;
                        if (Prod(n.Inputs[0]) < 0 || nodes[Prod(n.Inputs[0])].OpType != "Shape") return false;
                        if (n.Inputs.Count >= 5 && !string.IsNullOrEmpty(n.Inputs[4]))
                        {
                            var st = ScalarConst(n.Inputs[4]);
                            if (st == null || st.Value != 1f) return false; // step must be 1
                        }
                        var s0 = ScalarConst(n.Inputs[1]);
                        var e0 = ScalarConst(n.Inputs[2]);
                        if (s0 == null || e0 == null) return false;
                        // Compare as float: int64.MaxValue sentinels arrive as ~9.2e18 (a float->int cast
                        // on that is undefined); small indices are exact in float.
                        float a = s0.Value, b = e0.Value;
                        if (a >= 0f && b >= 0f && b < int.MaxValue) return b - a == 1f;
                        if (a < 0f && b < 0f) return b - a == 1f;
                        if (a < 0f && b >= int.MaxValue) return a == -1f; // [-1, end) = last element
                        return false;
                    }
                default:
                    return false;
            }
        }

        // TRUE only when `name` is PROVABLY all zeros: the diffusers zero-bias branch (ConstantOfShape -> Mul x 0),
        // an all-zero constant, or a shape-only op on one of those. Anything unproven (a real attention mask)
        // returns false and the fusion falls through.
        bool IsProvablyZero(string name, int depth)
        {
            if (depth > 6 || string.IsNullOrEmpty(name)) return false;
            if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var fz)) return fz.Length > 0 && fz.All(v => v == 0f);
            if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var dz)) return dz.Length > 0 && dz.All(v => v == 0);
            int p = Prod(name);
            if (p < 0) return false;
            var n = nodes[p];
            switch (n.OpType)
            {
                case "Mul":
                    return n.Inputs.Count == 2 && (ScalarConst(n.Inputs[0]) == 0f || ScalarConst(n.Inputs[1]) == 0f
                        || IsProvablyZero(n.Inputs[0], depth + 1) || IsProvablyZero(n.Inputs[1], depth + 1));
                case "ConstantOfShape":
                    if (n.Attributes == null || !n.Attributes.TryGetValue("value", out var v)) return true; // ONNX default 0
                    return v.ValueKind switch
                    {
                        JsonValueKind.Number => v.GetDouble() == 0,
                        JsonValueKind.Array => v.GetArrayLength() > 0 && v.EnumerateArray().All(e => e.ValueKind == JsonValueKind.Number && e.GetDouble() == 0),
                        _ => false,
                    };
                case "Cast": case "Identity": case "Reshape": case "Expand": case "Unsqueeze": case "Squeeze": case "Transpose":
                    return n.Inputs.Count >= 1 && IsProvablyZero(n.Inputs[0], depth + 1);
                default:
                    return false;
            }
        }

        var remove = new HashSet<int>();

        for (int si = 0; si < nodes.Count; si++)
        {
            if (remove.Contains(si)) continue;
            var softmax = nodes[si];
            if (softmax.OpType != "Softmax" || softmax.Inputs.Count < 1 || softmax.Outputs.Count < 1) continue;

            var between = new List<int>();
            string scoresName = softmax.Inputs[0];
            if (consumerCount.GetValueOrDefault(scoresName, 0) != 1) continue;   // scores feed only softmax

            // Optional additive bias: Add(scaledScores, zeroBias). Keep the scores branch, drop the Add.
            // 🔴 ONLY when the other branch is PROVABLY ZERO (the diffusers export's ConstantOfShape -> Mul x 0).
            // FusedAttention has no mask input, so dropping a REAL bias silently removes it. BERT-family
            // exports (all-MiniLM-L6-v2, measured 2026-10-10) put the ATTENTION MASK here -
            // Mul(Sub(1, Cast(mask)), float.MinValue) - and fusing dropped it: every padded position was
            // attended, a 3-token command padded to 32 embedded as mostly padding, and unrelated sentences
            // scored 0.86-0.95 cosine (onnxruntime on the same file: 0.19-0.26). A real bias keeps the
            // unfused path, which is exact.
            int pAdd = Prod(scoresName);
            if (pAdd >= 0 && nodes[pAdd].OpType == "Add" && nodes[pAdd].Inputs.Count == 2)
            {
                var addN = nodes[pAdd];
                string br = ReachesScoresMatMul(addN.Inputs[0], 0) ? addN.Inputs[0]
                          : ReachesScoresMatMul(addN.Inputs[1], 0) ? addN.Inputs[1] : null!;
                if (br == null) continue;
                if (!IsProvablyZero(br == addN.Inputs[0] ? addN.Inputs[1] : addN.Inputs[0], 0)) continue;
                if (consumerCount.GetValueOrDefault(br, 0) != 1) continue;
                between.Add(pAdd);
                scoresName = br;
            }

            // Scale: Mul/Div by a scalar const on the QKᵀ output. (Absent → kernel default 1/sqrt(head_dim).)
            float scale = 0f;
            string matmulOut = scoresName;
            int pScale = Prod(scoresName);
            if (pScale >= 0 && (nodes[pScale].OpType == "Mul" || nodes[pScale].OpType == "Div") && nodes[pScale].Inputs.Count == 2)
            {
                var sN = nodes[pScale];
                float? sc = ScalarConst(sN.Inputs[1]); string actIn = sN.Inputs[0];
                if (sc == null) { sc = ScalarConst(sN.Inputs[0]); actIn = sN.Inputs[1]; }
                if (sc != null && IsActivation(actIn))
                {
                    if (consumerCount.GetValueOrDefault(actIn, 0) != 1) continue;
                    scale = sN.OpType == "Div" ? 1f / sc.Value : sc.Value;
                    matmulOut = actIn;
                    between.Add(pScale);
                }
            }

            // Scores MatMul (Q · Kᵀ), both activations.
            int pMM = Prod(matmulOut);
            if (pMM < 0 || nodes[pMM].OpType != "MatMul" || nodes[pMM].Inputs.Count != 2) continue;
            var mm = nodes[pMM];
            string qName = mm.Inputs[0], kTName = mm.Inputs[1];
            if (!IsActivation(qName) || !IsActivation(kTName)) continue;
            if (consumerCount.GetValueOrDefault(kTName, 0) != 1) continue;
            between.Add(pMM);

            // K side. Two export forms:
            //  (a) diffusers/SD: MatMul's K input is a direct Transpose - take its input as K.
            //  (b) DINOv2/DAv3: K is PRE-SCALED after the transpose - MatMul(Mul(q,s), Mul(Transpose(k),s))
            //      with NO scale node before the Softmax (the scale s lives in the two Muls; s is a computed
            //      scalar like sqrt(1/sqrt(d)), NOT resolvable at optimize time). A provably-SCALAR multiply
            //      commutes with the transpose, so we retarget the K-side Mul to the UN-transposed k and drop
            //      the Transpose: FusedAttention(q·s, k·s, V) computes (q·s)·(k·s)^T == s²·qk^T - exactly what
            //      the unfused graph computed. The kernel's scale attr must then be 1.0 (NOT the 1/sqrt(hd)
            //      default), unless an explicit between-scale node was ALSO found (then that value).
            //      The retarget mutates the Mul node, so it is DEFERRED until the whole pattern matches -
            //      a half-matched pattern must never edit the graph.
            int pKT = Prod(kTName);
            if (pKT < 0) continue;
            string kName;
            bool kPreScaled = false;
            int retargetMulIdx = -1, retargetSlot = -1, retargetTransposeIdx = -1;
            string retargetNewInput = "";
            int[]? kPermRewrite = null;
            int kPermRewriteIdx = pKT;                      // the Transpose whose perm the rewrite edits
            if (nodes[pKT].OpType == "Transpose" && nodes[pKT].Inputs.Count >= 1 && IsSwapLastTwoPerm(nodes[pKT]))
            {
                kName = nodes[pKT].Inputs[0];
                between.Add(pKT);
            }
            else if (nodes[pKT].OpType == "Transpose" && nodes[pKT].Inputs.Count >= 1 && TransposePerm(nodes[pKT]) is { Length: >= 2 } kPerm)
            {
                // 🔴 Kᵀ made in ONE transpose straight from the [B, S, H, D] reshape: BERT exports use
                // perm [0,2,3,1], so the Transpose's INPUT is [B,S,H,D], not K. Taking it as K (as the swap form
                // above does) feeds heads and seq swapped - wrong attention even with no padding at all
                // (all-MiniLM-L6-v2, 2026-10-10). K itself is that perm with its last two entries swapped
                // ([0,2,1,3] -> [B,H,S,D]): rewrite the Transpose (deferred until the whole pattern matches)
                // and keep it as K's producer. Its output had one consumer, the scores MatMul, now fused away.
                kPermRewrite = (int[])kPerm.Clone();
                (kPermRewrite[^1], kPermRewrite[^2]) = (kPermRewrite[^2], kPermRewrite[^1]);
                kName = kTName;
            }
            else if (nodes[pKT].OpType == "Mul" && nodes[pKT].Inputs.Count == 2)
            {
                var mulK = nodes[pKT];
                int tSlot = -1, pT = -1;
                for (int mi = 0; mi < 2; mi++)
                {
                    int cand = Prod(mulK.Inputs[mi]);
                    if (cand >= 0 && nodes[cand].OpType == "Transpose" && IsSwapLastTwoPerm(nodes[cand]))
                    { tSlot = mi; pT = cand; break; }
                }
                if (tSlot >= 0)
                {
                    if (consumerCount.GetValueOrDefault(mulK.Inputs[tSlot], 0) != 1) continue;
                    if (!IsProvablyScalar(mulK.Inputs[1 - tSlot], 0)) continue;
                    // Defer: retarget mulK.Inputs[tSlot] -> Transpose's input; remove the Transpose.
                    retargetMulIdx = pKT; retargetSlot = tSlot; retargetTransposeIdx = pT;
                    retargetNewInput = nodes[pT].Inputs[0];
                    kName = kTName; // the Mul's output = pre-scaled, un-transposed K (after the retarget)
                    kPreScaled = true;
                }
                else
                {
                    // torch's decomposed scaled_dot_product_attention (a420/stable-diffusion-v1-5_onnx, 12-07: 768^2 batch 2 asked for a 4 GB scores
                    // tensor): K^T made in ONE transpose from the [B, S, H, D] reshape (perm [0,2,3,1], the BERT form above) and THEN pre-scaled by
                    // sqrt(scale), Q pre-scaled the same way. Rewrite that Transpose's perm to give K itself ([0,2,1,3]: its last two entries
                    // swapped) and keep the Mul: a provably-scalar multiply commutes with the transpose, so the Mul's output is the pre-scaled K.
                    int pTg = -1, gSlot = -1;
                    for (int mi = 0; mi < 2; mi++)
                    {
                        int cand = Prod(mulK.Inputs[mi]);
                        if (cand >= 0 && nodes[cand].OpType == "Transpose" && nodes[cand].Inputs.Count >= 1 && TransposePerm(nodes[cand]) is { Length: >= 2 })
                        { gSlot = mi; pTg = cand; break; }
                    }
                    if (gSlot < 0) continue;
                    if (consumerCount.GetValueOrDefault(mulK.Inputs[gSlot], 0) != 1) continue;
                    if (!IsProvablyScalar(mulK.Inputs[1 - gSlot], 0)) continue;
                    kPermRewrite = (int[])TransposePerm(nodes[pTg])!.Clone();
                    (kPermRewrite[^1], kPermRewrite[^2]) = (kPermRewrite[^2], kPermRewrite[^1]);
                    kPermRewriteIdx = pTg;
                    kName = kTName;   // the Mul's output: the pre-scaled K once the perm is rewritten
                    kPreScaled = true;
                }
            }
            else continue;

            // DA2/onnx-community ViT form: Q PRE-scaled (Mul(Q, scalar)) with a PLAIN Transpose K
            // and no post-MatMul scale node. The graph already applies the full 1/sqrt(hd) on Q, so
            // the kernel must NOT add its default on top - double-scaling shrinks scores 8x, softmax
            // goes near-uniform, and the model emits plausible-range but CONTENT-FREE outputs (the
            // DepthAnythingV2 blank-depth bug hid exactly this way for 6 weeks; found by bisect +
            // ORT ground-truth diff 2026-07-03). Q's Mul stays in the graph as a normal producer.
            if (scale == 0f && !kPreScaled && HasScalarPreScale(qName, 0))
                scale = 1f;

            // Forward: softmax → [Cast] → MatMul(probs, V).
            string probs = softmax.Outputs[0];
            if (consumerCount.GetValueOrDefault(probs, 0) != 1) continue;
            int cIdx = SingleConsumer(probs);
            if (cIdx < 0) continue;
            if (nodes[cIdx].OpType == "Cast")
            {
                between.Add(cIdx);
                probs = nodes[cIdx].Outputs[0];
                if (consumerCount.GetValueOrDefault(probs, 0) != 1) continue;
                cIdx = SingleConsumer(probs);
                if (cIdx < 0) continue;
            }
            var av = nodes[cIdx];
            if (av.OpType != "MatMul" || av.Inputs.Count != 2) continue;
            string vName = av.Inputs[0] == probs ? av.Inputs[1] : av.Inputs[0];
            if (!IsActivation(vName)) continue;
            string attnOut = av.Outputs[0];

            // Full pattern matched - NOW apply the deferred K-side rewrites.
            if (kPermRewrite != null)
                nodes[kPermRewriteIdx].Attributes!["perm"] = MLJson.ToElement(kPermRewrite);
            if (kPreScaled && retargetMulIdx >= 0)
            {
                nodes[retargetMulIdx].Inputs[retargetSlot] = retargetNewInput;
                between.Add(retargetTransposeIdx);
            }
            if (kPreScaled)
            {
                // The graph's scaling lives in the q/k pre-scale Muls (now feeding the fused node's
                // tensors), so the kernel must NOT add its 1/sqrt(hd) default on top. An explicit
                // between-scale node, if one was also found, still folds in as usual.
                if (scale == 0f) scale = 1f;
            }

            // Replace the probs·V MatMul (produces the kept output) with FusedAttention; remove the rest.
            nodes[cIdx] = new GraphNode
            {
                OpType = "FusedAttention",
                Inputs = new List<string> { qName, kName, vName },
                Outputs = new List<string> { attnOut },
                Attributes = new Dictionary<string, JsonElement>
                {
                    ["causal"] = MLJson.ToElement(0),
                    ["window"] = MLJson.ToElement(0),
                    ["scale"] = MLJson.ToElement(scale),
                }
            };
            remove.Add(si);
            foreach (var b in between) remove.Add(b);
            fusedCount++;
        }

        foreach (var idx in remove.OrderByDescending(i => i)) nodes.RemoveAt(idx);
        return fusedCount;
    }

    /// <summary>
    /// Fold an attention the flash fusion did not take into ONE <c>ChunkedAttention</c> node (see <see cref="Operators.ChunkedAttentionOperator"/>):
    ///   A, B → MatMul | FusedScaledMatMul (both activations) → [Mul | Div | Add | Sub | Cast | Where, each with any other inputs]* → Softmax(axis −1)
    ///   → [Cast] → MatMul(probs, V)
    /// Every fused tensor must have one consumer. The node's inputs are [A, B, V, the chain's other inputs...]; the original nodes travel in the
    /// <c>subgraph</c> attribute (JSON) with their inputs as "$" (the previous step) or "#k" (input k), and run unchanged while the scores fit:
    /// the graph's result is the same. Falls through on any mismatch.
    /// </summary>
    private static int FuseChunkableAttention(ModelGraph graph)
    {
        if (!Has(graph, "Softmax")) return 0;
        var nodes = graph.Nodes;
        var producer = new Dictionary<string, int>();
        for (int i = 0; i < nodes.Count; i++)
            foreach (var o in nodes[i].Outputs)
                if (!string.IsNullOrEmpty(o)) producer[o] = i;
        var consumerCount = CountUses(graph);
        bool IsActivation(string name) => !string.IsNullOrEmpty(name) && !graph.Initializers.ContainsKey(name);
        int Prod(string name) => producer.TryGetValue(name, out var idx) ? idx : -1;
        bool IsScores(int p) => p >= 0 && nodes[p].OpType is "MatMul" or "FusedScaledMatMul" && nodes[p].Inputs.Count >= 2 && IsActivation(nodes[p].Inputs[0]) && IsActivation(nodes[p].Inputs[1]);
        bool ReachesScores(string name, int depth)
        {
            if (depth > 8) return false;
            int p = Prod(name);
            if (p < 0) return false;
            if (IsScores(p)) return true;
            if (nodes[p].OpType is "Mul" or "Div" or "Add" or "Sub" or "Cast" or "Where")
                foreach (var inp in nodes[p].Inputs) if (IsActivation(inp) && ReachesScores(inp, depth + 1)) return true;
            return false;
        }
        int SingleConsumer(string name) { for (int i = 0; i < nodes.Count; i++) if (nodes[i].Inputs.Contains(name)) return i; return -1; }

        var remove = new HashSet<int>();
        int fused = 0;
        for (int si = 0; si < nodes.Count; si++)
        {
            if (remove.Contains(si)) continue;
            var softmax = nodes[si];
            if (softmax.OpType != "Softmax" || softmax.Inputs.Count < 1 || softmax.Outputs.Count < 1) continue;
            if (softmax.Attributes == null || !softmax.Attributes.TryGetValue("axis", out var ax) || ax.ValueKind != JsonValueKind.Number || ax.GetInt64() != -1) continue;

            // backwards: the elementwise chain down to the scores product
            var chain = new List<(int Node, int Slot)>();
            string cur = softmax.Inputs[0];
            int pScores = -1; bool ok = true;
            for (int depth = 0; depth < 8; depth++)
            {
                if (consumerCount.GetValueOrDefault(cur, 0) != 1) { ok = false; break; }
                int p = Prod(cur);
                if (p < 0 || remove.Contains(p)) { ok = false; break; }
                if (IsScores(p)) { pScores = p; break; }
                var n = nodes[p];
                if (n.OpType is not ("Mul" or "Div" or "Add" or "Sub" or "Cast" or "Where")) { ok = false; break; }
                int slot = -1;
                for (int j = 0; j < n.Inputs.Count; j++) if (IsActivation(n.Inputs[j]) && ReachesScores(n.Inputs[j], 0)) { slot = j; break; }
                if (slot < 0) { ok = false; break; }
                chain.Insert(0, (p, slot));
                cur = n.Inputs[slot];
            }
            if (!ok || pScores < 0) continue;
            if (consumerCount.GetValueOrDefault(nodes[pScores].Outputs[0], 0) != 1) continue;

            // forwards: probs -> [Cast] -> MatMul(probs, V), probs as A
            string probs = softmax.Outputs[0];
            if (consumerCount.GetValueOrDefault(probs, 0) != 1) continue;
            int cIdx = SingleConsumer(probs);
            int castIdx = -1;
            if (cIdx >= 0 && nodes[cIdx].OpType == "Cast")
            {
                castIdx = cIdx; probs = nodes[cIdx].Outputs[0];
                if (consumerCount.GetValueOrDefault(probs, 0) != 1) continue;
                cIdx = SingleConsumer(probs);
            }
            if (cIdx < 0 || nodes[cIdx].OpType != "MatMul" || nodes[cIdx].Inputs.Count != 2 || nodes[cIdx].Inputs[0] != probs || !IsActivation(nodes[cIdx].Inputs[1])) continue;

            // the fused node's inputs and the sub-nodes
            var sc = nodes[pScores];
            var fin = new List<string> { sc.Inputs[0], sc.Inputs[1], nodes[cIdx].Inputs[1] };
            string RefOf(string name) { int k = fin.IndexOf(name, 3); if (k < 0) { k = fin.Count; fin.Add(name); } return "#" + k; }
            GraphNode Sub(GraphNode n, Func<int, string> map) => new()
            {
                OpType = n.OpType,
                Inputs = Enumerable.Range(0, n.Inputs.Count).Select(map).ToList(),
                Outputs = new List<string> { "_" },
                Attributes = n.Attributes == null ? null : new Dictionary<string, JsonElement>(n.Attributes),
            };
            var sub = new List<GraphNode> { Sub(sc, j => j == 0 ? "#0" : j == 1 ? "#1" : RefOf(sc.Inputs[j])) };
            foreach (var (node, slot) in chain) { var n = nodes[node]; sub.Add(Sub(n, j => j == slot ? "$" : RefOf(n.Inputs[j]))); }
            sub.Add(Sub(softmax, _ => "$"));
            if (castIdx >= 0) sub.Add(Sub(nodes[castIdx], _ => "$"));
            sub.Add(Sub(nodes[cIdx], j => j == 0 ? "$" : "#2"));

            var fusedNode = new GraphNode
            {
                OpType = "ChunkedAttention",
                Inputs = fin,
                Outputs = new List<string>(nodes[cIdx].Outputs),
                Attributes = new Dictionary<string, JsonElement> { ["subgraph"] = MLJson.ToElement(new ModelGraph { Nodes = sub }.ToJson()) },
            };
            nodes[cIdx] = fusedNode;
            remove.Add(pScores); remove.Add(si);
            foreach (var (node, _) in chain) remove.Add(node);
            if (castIdx >= 0) remove.Add(castIdx);
            fused++;
        }
        foreach (var idx in remove.OrderByDescending(i => i)) nodes.RemoveAt(idx);
        return fused;
    }

    /// <summary>Transpose whose perm is identity except the LAST TWO axes swapped (any rank >= 2) -
    /// the only transpose shape a scalar multiply is allowed to commute through in FuseAttention's
    /// pre-scaled-K rewrite.</summary>
    /// <summary>A Transpose node's perm attribute, or null when it has none (the reverse-axes default).</summary>
    private static int[]? TransposePerm(GraphNode transpose) =>
        transpose.Attributes != null && transpose.Attributes.TryGetValue("perm", out var permEl) && permEl.ValueKind == JsonValueKind.Array
            ? permEl.EnumerateArray().Select(e => e.GetInt32()).ToArray()
            : null;

    private static bool IsSwapLastTwoPerm(GraphNode transpose)
    {
        if (transpose.Attributes == null || !transpose.Attributes.TryGetValue("perm", out var permEl)
            || permEl.ValueKind != JsonValueKind.Array) return false;
        var perm = permEl.EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int r = perm.Length;
        if (r < 2) return false;
        for (int i = 0; i < r - 2; i++) if (perm[i] != i) return false;
        return perm[r - 2] == r - 1 && perm[r - 1] == r - 2;
    }

    /// <summary>
    /// Fuse the EINSUM-form self-attention subgraph into ONE <c>FusedAttention</c> node. DINOv2-lineage ONNX
    /// exports (Depth Anything V3) emit attention as Einsum instead of MatMul, so <see cref="FuseAttention"/>
    /// never matches them. Anchored at the <c>Softmax</c>:
    ///   Einsum(Q·Kᵀ: "P.id,P.jd->P.ij" or "P.id,P.dj->P.ij" with an explicit K-Transpose)
    ///     → [Mul/Div ×scale] → Softmax(last axis) → [Cast] → Einsum(probs·V: "P.ij,P.jd->P.id")
    /// becomes <c>FusedAttention(Q, K, V)</c> with attrs causal=0, window=0, scale. P is a shared batch
    /// prefix of 1 or 2 labels (rank-3/4 operands — the ranks FusedAttentionOperator derives heads/head_dim
    /// from at runtime). K reaches the kernel UN-transposed ([.., seqKV, head_dim]), matching the kernel's
    /// input contract, so the "P.dj" variant walks back through the producing Transpose and removes it.
    /// Scale semantics differ deliberately from the MatMul-form pass: an unfused graph with NO scale node
    /// between Q·Kᵀ and Softmax computed softmax(Q·Kᵀ·1.0) — any intended scaling is upstream (pre-scaled Q)
    /// or folded into weights — so the fused node must pass scale=1.0, NOT the kernel's 1/sqrt(head_dim)
    /// default, to stay bit-consistent with what the unfused graph actually did.
    /// Guards: explicit "->" equations, 2 activation inputs, exactly one contracted label, label-structure
    /// match on all three tensors, softmax over the last axis, single-consumer on every fused edge. Falls
    /// through (no fusion) on any mismatch — correctness is never at risk, only the perf win.
    /// </summary>
    private static int FuseAttentionEinsum(ModelGraph graph)
    {
        if (!Has(graph, "Einsum")) return 0;
        int fusedCount = 0;
        var nodes = graph.Nodes;

        var producer = new Dictionary<string, int>();
        for (int i = 0; i < nodes.Count; i++)
            foreach (var o in nodes[i].Outputs)
                if (!string.IsNullOrEmpty(o)) producer[o] = i;
        var consumerCount = CountUses(graph);

        bool IsActivation(string name) => !string.IsNullOrEmpty(name) && !graph.Initializers.ContainsKey(name);
        int Prod(string name) => producer.TryGetValue(name, out var idx) ? idx : -1;
        int SingleConsumer(string name)
        {
            for (int i = 0; i < nodes.Count; i++) if (nodes[i].Inputs.Contains(name)) return i;
            return -1;
        }
        float? ScalarConst(string name)
        {
            if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(name, out var f) && f.Length >= 1) return f[0];
            if (graph.ConstantData != null && graph.ConstantData.TryGetValue(name, out var d) && d.Length >= 1) return d[0];
            return null;
        }
        // Parse an explicit-form einsum equation ("P.id,P.jd->P.ij"). Implicit form falls through (no fusion).
        (char[] a, char[] b, char[] o)? ParseEq(GraphNode n)
        {
            if (n.Attributes == null || !n.Attributes.TryGetValue("equation", out var eqEl)) return null;
            string eq = (eqEl.ValueKind == JsonValueKind.String ? eqEl.GetString() : eqEl.ToString())?.Replace(" ", "") ?? "";
            if (!eq.Contains("->")) return null;
            var io = eq.Split("->");
            var terms = io[0].Split(',');
            if (terms.Length != 2) return null;
            return (terms[0].ToCharArray(), terms[1].ToCharArray(), io[1].ToCharArray());
        }
        static bool SamePrefix(char[] x, char[] y, int len)
        {
            for (int i = 0; i < len; i++) if (x[i] != y[i]) return false;
            return true;
        }

        var remove = new HashSet<int>();

        for (int si = 0; si < nodes.Count; si++)
        {
            if (remove.Contains(si)) continue;
            var softmax = nodes[si];
            if (softmax.OpType != "Softmax" || softmax.Inputs.Count < 1 || softmax.Outputs.Count < 1) continue;

            var between = new List<int>();
            string scoresName = softmax.Inputs[0];
            if (consumerCount.GetValueOrDefault(scoresName, 0) != 1) continue;

            // Optional scale: Mul/Div by scalar const between the scores Einsum and the Softmax.
            float scale = 1f; // no scale node => the unfused graph applied none here; fused must match (see doc)
            string scoresOut = scoresName;
            int pScale = Prod(scoresName);
            if (pScale >= 0 && !remove.Contains(pScale)
                && (nodes[pScale].OpType == "Mul" || nodes[pScale].OpType == "Div") && nodes[pScale].Inputs.Count == 2)
            {
                var sN = nodes[pScale];
                float? sc = ScalarConst(sN.Inputs[1]); string actIn = sN.Inputs[0];
                if (sc == null) { sc = ScalarConst(sN.Inputs[0]); actIn = sN.Inputs[1]; }
                if (sc != null && IsActivation(actIn) && consumerCount.GetValueOrDefault(actIn, 0) == 1)
                {
                    scale = sN.OpType == "Div" ? 1f / sc.Value : sc.Value;
                    scoresOut = actIn;
                    between.Add(pScale);
                }
            }

            // Scores Einsum: Q·Kᵀ as "P.id,P.jd->P.ij" (K natural) or "P.id,P.dj->P.ij" (K pre-transposed).
            int pQK = Prod(scoresOut);
            if (pQK < 0 || remove.Contains(pQK) || nodes[pQK].OpType != "Einsum" || nodes[pQK].Inputs.Count != 2) continue;
            var qk = nodes[pQK];
            if (!IsActivation(qk.Inputs[0]) || !IsActivation(qk.Inputs[1])) continue;
            var eqQK = ParseEq(qk);
            if (eqQK == null) continue;
            var (aL, bL, oL) = eqQK.Value;

            // Structure: aL = P+[i,d]; oL = P+[i,j]; P of length 1 or 2 (operator derives dims from rank 3/4).
            int pre = aL.Length - 2;
            if (pre < 1 || pre > 2) continue;
            if (bL.Length != pre + 2 || oL.Length != pre + 2) continue;
            if (!SamePrefix(aL, bL, pre) || !SamePrefix(aL, oL, pre)) continue;
            char iLbl = aL[pre], dLbl = aL[pre + 1];
            if (oL[pre] != iLbl) continue;
            char jLbl = oL[pre + 1];
            if (iLbl == jLbl || iLbl == dLbl || jLbl == dLbl) continue;

            string qName = qk.Inputs[0];
            string kName;
            if (bL[pre] == jLbl && bL[pre + 1] == dLbl)
            {
                // K natural [P, j, d] - exactly the kernel's K layout, feed directly.
                kName = qk.Inputs[1];
            }
            else if (bL[pre] == dLbl && bL[pre + 1] == jLbl)
            {
                // K pre-transposed [P, d, j] - walk back through the Transpose that swapped the last two axes.
                string kTName = qk.Inputs[1];
                if (consumerCount.GetValueOrDefault(kTName, 0) != 1) continue;
                int pKT = Prod(kTName);
                if (pKT < 0 || remove.Contains(pKT) || nodes[pKT].OpType != "Transpose" || nodes[pKT].Inputs.Count < 1) continue;
                // perm must be identity on the prefix and swap the last two dims.
                if (nodes[pKT].Attributes == null || !nodes[pKT].Attributes.TryGetValue("perm", out var permEl)
                    || permEl.ValueKind != JsonValueKind.Array) continue;
                var perm = permEl.EnumerateArray().Select(e => e.GetInt32()).ToArray();
                if (perm.Length != pre + 2) continue;
                bool identPrefix = true;
                for (int d0 = 0; d0 < pre; d0++) if (perm[d0] != d0) identPrefix = false;
                if (!identPrefix || perm[pre] != pre + 1 || perm[pre + 1] != pre) continue;
                kName = nodes[pKT].Inputs[0];
                between.Add(pKT);
            }
            else continue;
            if (!IsActivation(kName)) continue;
            between.Add(pQK);

            // Forward: Softmax(last axis) → [Cast] → Einsum(probs·V: "P.ij,P.jd->P.id").
            if (softmax.Attributes != null && softmax.Attributes.TryGetValue("axis", out var axEl)
                && axEl.ValueKind == JsonValueKind.Number)
            {
                int axis = axEl.GetInt32();
                if (axis != -1 && axis != pre + 1) continue; // must normalize over j (the last axis)
            }
            string probs = softmax.Outputs[0];
            if (consumerCount.GetValueOrDefault(probs, 0) != 1) continue;
            int cIdx = SingleConsumer(probs);
            if (cIdx < 0 || remove.Contains(cIdx)) continue;
            if (nodes[cIdx].OpType == "Cast")
            {
                between.Add(cIdx);
                probs = nodes[cIdx].Outputs[0];
                if (consumerCount.GetValueOrDefault(probs, 0) != 1) continue;
                cIdx = SingleConsumer(probs);
                if (cIdx < 0 || remove.Contains(cIdx)) continue;
            }
            var av = nodes[cIdx];
            if (av.OpType != "Einsum" || av.Inputs.Count != 2) continue;
            var eqAV = ParseEq(av);
            if (eqAV == null) continue;
            int probsPos = av.Inputs[0] == probs ? 0 : av.Inputs[1] == probs ? 1 : -1;
            if (probsPos < 0) continue;
            var pL = probsPos == 0 ? eqAV.Value.a : eqAV.Value.b; // probs term labels
            var vL = probsPos == 0 ? eqAV.Value.b : eqAV.Value.a; // V term labels
            var avOut = eqAV.Value.o;
            string vName = av.Inputs[1 - probsPos];
            if (!IsActivation(vName)) continue;
            // probs [P, i, j] × V [P, j, d] → out [P, i, d] (labels are per-equation; structure must match).
            if (pL.Length != pre + 2 || vL.Length != pre + 2 || avOut.Length != pre + 2) continue;
            if (!SamePrefix(pL, vL, pre) || !SamePrefix(pL, avOut, pre)) continue;
            char i2 = pL[pre], j2 = pL[pre + 1];
            if (i2 == j2) continue;
            if (vL[pre] != j2) continue;              // V's row label = the contracted (softmaxed) label
            char d2 = vL[pre + 1];
            if (d2 == i2 || d2 == j2) continue;
            if (avOut[pre] != i2 || avOut[pre + 1] != d2) continue; // out = [P, i, d] = q's layout

            // Replace the probs·V Einsum (produces the kept output) with FusedAttention; remove the rest.
            nodes[cIdx] = new GraphNode
            {
                OpType = "FusedAttention",
                Inputs = new List<string> { qName, kName, vName },
                Outputs = new List<string> { av.Outputs[0] },
                Attributes = new Dictionary<string, JsonElement>
                {
                    ["causal"] = MLJson.ToElement(0),
                    ["window"] = MLJson.ToElement(0),
                    ["scale"] = MLJson.ToElement(scale),
                }
            };
            remove.Add(si);
            foreach (var b in between) remove.Add(b);
            fusedCount++;
        }

        foreach (var idx in remove.OrderByDescending(i => i)) nodes.RemoveAt(idx);
        return fusedCount;
    }

    /// <summary>
    /// Fold constant subgraphs. Nodes whose ALL inputs are constants/initializers
    /// are marked for removal — their output shape is registered as an initializer.
    /// This eliminates Shape → Gather → Cast → Floor → Unsqueeze → Concat chains
    /// that compute upsample factors from fixed input dimensions.
    ///
    /// Note: we don't evaluate the node (that would require a CPU mini-interpreter).
    /// Instead, we mark the output as a zero-element initializer. The downstream node
    /// (typically Upsample/Resize) reads the shape from ConstantData which was
    /// pre-populated during session creation.
    /// </summary>
    /// <summary>ONNX integer element types (and BOOL): UINT8, INT8, UINT16, INT16, INT32, INT64, BOOL, UINT32, UINT64.</summary>
    private static bool IsIntegerDataType(long dt) => dt is 2 or 3 or 4 or 5 or 6 or 7 or 9 or 12 or 13;

    private static long GetIntAttr(GraphNode node, string name, long dflt)
        => node.Attributes != null && node.Attributes.TryGetValue(name, out var v)
           && v.ValueKind == System.Text.Json.JsonValueKind.Number ? v.GetInt64() : dflt;

    private static long[]? GetIntsAttr(GraphNode node, string name)
        => node.Attributes != null && node.Attributes.TryGetValue(name, out var v)
           && v.ValueKind == System.Text.Json.JsonValueKind.Array
            ? v.EnumerateArray().Select(e => e.GetInt64()).ToArray() : null;

    /// <summary>
    /// The ONNX output shape of an identity-like op (Identity, Dropout, Reshape, Unsqueeze, Squeeze, Flatten) on a
    /// constant of <paramref name="count"/> elements, or null when it cannot be resolved (then the node is not
    /// folded). [] = rank 0.
    /// </summary>
    private static int[]? FoldedOutputShape(GraphNode node, int count, bool inputIsScalar, int[]? inShape,
        Dictionary<string, int[]> constantData)
    {
        int[] input = inputIsScalar ? Array.Empty<int>() : inShape ?? new[] { count };
        if (input.Aggregate(1, (a, b) => a * b) != count) return null;
        switch (node.OpType)
        {
            case "Identity":
            case "Dropout":
                return input;
            case "Reshape":
            {
                if (node.Inputs.Count < 2 || !constantData.TryGetValue(node.Inputs[1], out var target)) return null;
                bool allowZero = GetIntAttr(node, "allowzero", 0) != 0;
                var outShape = new int[target.Length];
                int infer = -1, known = 1;
                for (int d = 0; d < target.Length; d++)
                {
                    int t = target[d];
                    if (t == -1) { if (infer >= 0) return null; infer = d; continue; }
                    if (t == 0 && !allowZero) { if (d >= input.Length) return null; t = input[d]; }
                    if (t < 0) return null;
                    outShape[d] = t; known *= t;
                }
                if (infer >= 0) { if (known == 0 || count % known != 0) return null; outShape[infer] = count / known; }
                return outShape.Aggregate(1, (a, b) => a * b) == count ? outShape : null;
            }
            case "Unsqueeze":
            {
                long[]? axes = GetIntsAttr(node, "axes");
                if (axes == null && node.Inputs.Count >= 2 && constantData.TryGetValue(node.Inputs[1], out var ax))
                    axes = ax.Select(a => (long)a).ToArray();
                if (axes == null) return null;
                int rank = input.Length + axes.Length;
                var isNew = new bool[rank];
                foreach (var a0 in axes) { long a = a0 < 0 ? a0 + rank : a0; if (a < 0 || a >= rank || isNew[a]) return null; isNew[a] = true; }
                var outShape = new int[rank];
                for (int d = 0, k = 0; d < rank; d++) outShape[d] = isNew[d] ? 1 : input[k++];
                return outShape;
            }
            case "Squeeze":
            {
                long[]? axes = GetIntsAttr(node, "axes");
                if (axes == null && node.Inputs.Count >= 2 && !string.IsNullOrEmpty(node.Inputs[1]))
                {
                    if (!constantData.TryGetValue(node.Inputs[1], out var ax)) return null;
                    axes = ax.Select(a => (long)a).ToArray();
                }
                var drop = new bool[input.Length];
                if (axes == null) { for (int d = 0; d < input.Length; d++) drop[d] = input[d] == 1; }
                else foreach (var a0 in axes) { long a = a0 < 0 ? a0 + input.Length : a0; if (a < 0 || a >= input.Length || input[a] != 1) return null; drop[a] = true; }
                return input.Where((_, d) => !drop[d]).ToArray();
            }
            case "Flatten":
            {
                long axis = GetIntAttr(node, "axis", 1);
                if (axis < 0) axis += input.Length;
                if (axis < 0 || axis > input.Length) return null;
                int lead = 1;
                for (int d = 0; d < axis; d++) lead *= input[d];
                return new[] { lead, count / Math.Max(1, lead) };
            }
            default:
                return null;
        }
    }

    private static int FoldConstants(ModelGraph graph)
    {
        // Set of tensor names that are constants (initializers + Constant node outputs)
        var constants = new HashSet<string>(graph.Initializers.Keys);
        // Track known shapes for Shape node evaluation
        var knownShapes = new Dictionary<string, int[]>();
        foreach (var (name, shape) in graph.Initializers)
            knownShapes[name] = shape;
        foreach (var input in graph.Inputs)
            if (input.Shape != null && input.Shape.Length > 0)
                knownShapes[input.Name] = input.Shape;
        // Track known constant values (for Shape→Gather→Concat evaluation)
        graph.ConstantData ??= new Dictionary<string, int[]>();

        // Constant node outputs are also constants
        foreach (var node in graph.Nodes)
        {
            if (node.OpType == "Constant")
            {
                foreach (var output in node.Outputs)
                    constants.Add(output);
            }
        }

        // Rank-0 through folds (ModelGraph.ScalarTensorNames): a folded output is STORED [n] like every constant, but
        // its true rank has to survive the fold or inference downstream keeps a dim ONNX does not have.
        graph.ScalarTensorNames ??= new HashSet<string>(StringComparer.Ordinal);
        var scalars = graph.ScalarTensorNames;
        bool IsScalar(string? name) => !string.IsNullOrEmpty(name) && scalars.Contains(name);
        // An element-wise fold's output has its input's (storage) shape - never a flattened [n].
        int[] SameShape(string input, int count) => graph.Initializers.TryGetValue(input, out var s) && s.Length > 0
            && s.Aggregate(1, (a, b) => a * b) == count ? (int[])s.Clone() : new[] { count };

        // ⚠️ INTEGER-TYPED tensors only. This pass folds SHAPE arithmetic over ConstantData, which is int[] - and
        // InferenceSession seeds a TRUNCATED int copy of EVERY small (<= 64 element) float constant into it too. A
        // fold that read it for a float tensor wrote truncated values back as the float result: RaCo-ALIKED's
        // conv bias Reshape(bias[64], [1,-1,1,1]) folded to integers (-0.622 -> 0, 3.26 -> 3) AND to shape [64]
        // instead of [1,64,1,1], and Add/Mul/Div of float constants evaluated in int arithmetic (2026-10-01).
        // Float-valued chains are left to the compiler's own float-aware fold (GraphCompiler), which keeps the nodes.
        var ints = new HashSet<string>(StringComparer.Ordinal);
        if (graph.InitializerDataTypes != null)
            foreach (var (n, dt) in graph.InitializerDataTypes)
                if (IsIntegerDataType(dt)) ints.Add(n);
        bool IsInt(string? name) => !string.IsNullOrEmpty(name) && ints.Contains(name);
        // A value fold's output: 1-D or scalar, by construction of the folds below.
        bool IsVector(string name) => knownShapes.TryGetValue(name, out var vs) && vs.Length <= 1;

        int folded = 0;
        bool changed = true;

        // Iterate until no more nodes can be folded (handles chains)
        while (changed)
        {
            changed = false;
            var nodesToRemove = new List<int>();

            for (int i = 0; i < graph.Nodes.Count; i++)
            {
                var node = graph.Nodes[i];
                if (node.OpType == "Constant") continue;
                if (!IsConstantFoldable(node.OpType)) continue;

                bool allConstant = node.Inputs.Count > 0 &&
                    node.Inputs.All(inp => string.IsNullOrEmpty(inp) || constants.Contains(inp));

                if (allConstant)
                {
                    // Try to evaluate Shape nodes to produce actual constant values
                    if (node.OpType == "Shape" && node.Inputs.Count >= 1
                        && knownShapes.TryGetValue(node.Inputs[0], out var inputShape))
                    {
                        var outputName = node.Outputs[0];
                        // The opset-15 [start, end) window - the whole shape was folded here too (RaCo's Shape(W, end=1)).
                        var (shS, shE) = Operators.ShapeOperator.Window(inputShape.Length, node.Attributes);
                        var shapeValues = inputShape[shS..shE];
                        graph.ConstantData[outputName] = shapeValues;
                        graph.FloatConstantData ??= new Dictionary<string, float[]>();
                        graph.FloatConstantData[outputName] = shapeValues.Select(v => (float)v).ToArray();
                        graph.Initializers[outputName] = new[] { shapeValues.Length };
                        knownShapes[outputName] = new[] { shapeValues.Length };
                        ints.Add(outputName);
                        constants.Add(outputName);
                        nodesToRemove.Add(i);
                        folded++;
                        changed = true;
                        continue;
                    }

                    // Try to evaluate Gather(axis=0) on known constant data
                    if (node.OpType == "Gather" && node.Inputs.Count >= 2
                        && IsInt(node.Inputs[0]) && IsInt(node.Inputs[1]) && IsVector(node.Inputs[0])
                        && GetIntAttr(node, "axis", 0) is 0 or -1
                        && graph.ConstantData.TryGetValue(node.Inputs[0], out var gatherData)
                        && graph.ConstantData.TryGetValue(node.Inputs[1], out var gatherIdx)
                        && gatherIdx.Length == 1)
                    {
                        var outputName = node.Outputs[0];
                        int idx = gatherIdx[0];
                        if (idx < 0) idx += gatherData.Length;
                        if (idx >= 0 && idx < gatherData.Length)
                        {
                            graph.ConstantData[outputName] = new[] { gatherData[idx] };
                            graph.FloatConstantData ??= new Dictionary<string, float[]>();
                            graph.FloatConstantData[outputName] = new[] { (float)gatherData[idx] };
                            graph.Initializers[outputName] = new[] { 1 };
                            knownShapes[outputName] = new[] { 1 };
                            // ONNX: out rank = data.rank - 1 + indices.rank; this fold is the 1-D-data case.
                            if (IsScalar(node.Inputs[1])) scalars.Add(outputName);
                            ints.Add(outputName);
                            constants.Add(outputName);
                            nodesToRemove.Add(i);
                            folded++;
                            changed = true;
                            continue;
                        }
                    }

                    // Try to evaluate Concat on known constant data
                    if (node.OpType == "Concat" && node.Inputs.Count >= 1
                        && node.Inputs.All(inp => IsInt(inp) && IsVector(inp) && graph.ConstantData.ContainsKey(inp)))
                    {
                        var outputName = node.Outputs[0];
                        var concatValues = node.Inputs.SelectMany(inp => graph.ConstantData[inp]).ToArray();
                        graph.ConstantData[outputName] = concatValues;
                        graph.FloatConstantData ??= new Dictionary<string, float[]>();
                        graph.FloatConstantData[outputName] = concatValues.Select(v => (float)v).ToArray();
                        graph.Initializers[outputName] = new[] { concatValues.Length };
                        knownShapes[outputName] = new[] { concatValues.Length };
                        ints.Add(outputName);
                        constants.Add(outputName);
                        nodesToRemove.Add(i);
                        folded++;
                        changed = true;
                        continue;
                    }

                    // Try to evaluate Cast on known constant data (identity for shape tensors)
                    bool castToInt = IsIntegerDataType(GetIntAttr(node, "to", 1));
                    if (node.OpType == "Cast" && node.Inputs.Count >= 1
                        && (IsInt(node.Inputs[0]) || castToInt)
                        && graph.FloatConstantData != null
                        && graph.FloatConstantData.TryGetValue(node.Inputs[0], out var castSrc)
                        && graph.ConstantData.TryGetValue(node.Inputs[0], out var castData))
                    {
                        var outputName = node.Outputs[0];
                        // From the FLOAT values: an integer source is exact either way; a float source cast to an
                        // integer type truncates toward zero, which is what ONNX Cast does.
                        int castTo = (int)GetIntAttr(node, "to", 1); bool fromFloat = !IsInt(node.Inputs[0]);
                        var castVals = Array.ConvertAll(castSrc, v => Operators.ElementTypes.Convert(v, castTo, fromFloat));
                        graph.ConstantData[outputName] = castVals.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
                        graph.FloatConstantData[outputName] = castVals;
                        if (castToInt) ints.Add(outputName);
                        graph.Initializers[outputName] = SameShape(node.Inputs[0], castData.Length);
                        knownShapes[outputName] = graph.Initializers[outputName];
                        if (IsScalar(node.Inputs[0])) scalars.Add(outputName);
                        constants.Add(outputName);
                        nodesToRemove.Add(i);
                        folded++;
                        changed = true;
                        continue;
                    }

                    // Try to evaluate Sqrt on known constant data
                    if (node.OpType == "Sqrt" && node.Inputs.Count >= 1
                        && graph.FloatConstantData != null
                        && graph.FloatConstantData.TryGetValue(node.Inputs[0], out var sqrtData))
                    {
                        var outputName = node.Outputs[0];
                        var result = sqrtData.Select(v => (int)MathF.Sqrt(v)).ToArray();
                        graph.ConstantData[outputName] = result;
                        graph.FloatConstantData[outputName] = sqrtData.Select(v => MathF.Sqrt(v)).ToArray();
                        graph.Initializers[outputName] = SameShape(node.Inputs[0], result.Length);
                        knownShapes[outputName] = graph.Initializers[outputName];
                        if (IsScalar(node.Inputs[0])) scalars.Add(outputName);
                        constants.Add(outputName);
                        nodesToRemove.Add(i);
                        folded++;
                        changed = true;
                        continue;
                    }

                    // Try to evaluate Slice on known constant data
                    if (node.OpType == "Slice" && node.Inputs.Count >= 3
                        && IsInt(node.Inputs[0]) && IsVector(node.Inputs[0])
                        && graph.ConstantData.TryGetValue(node.Inputs[0], out var sliceData)
                        && graph.ConstantData.TryGetValue(node.Inputs[1], out var sliceStarts)
                        && graph.ConstantData.TryGetValue(node.Inputs[2], out var sliceEnds))
                    {
                        var outputName = node.Outputs[0]; bool known = true;
                        long[]? Given(int input)
                        {
                            if (node.Inputs.Count <= input || string.IsNullOrEmpty(node.Inputs[input])) return null;
                            if (graph.ConstantData.TryGetValue(node.Inputs[input], out var of)) return Array.ConvertAll(of, v => (long)v); known = false; return null;
                        }
                        var axes = Given(3); var steps = Given(4);
                        if (known && Operators.SliceOperator.OfList(sliceData, new[] { sliceData.Length }, Array.ConvertAll(sliceStarts, v => (long)v), Array.ConvertAll(sliceEnds, v => (long)v), axes, steps) is { } sliced)
                        {
                            graph.ConstantData[outputName] = sliced.Values;
                            graph.FloatConstantData ??= new Dictionary<string, float[]>();
                            graph.FloatConstantData[outputName] = Array.ConvertAll(sliced.Values, v => (float)v);
                            graph.Initializers[outputName] = sliced.Shape;
                            knownShapes[outputName] = sliced.Shape;
                            ints.Add(outputName);
                            constants.Add(outputName);
                            nodesToRemove.Add(i);
                            folded++;
                            changed = true;
                            continue;
                        }
                    }

                    // ── Scalar arithmetic / comparison EVALUATION ────────────────────────────────────
                    //
                    // ⚠️ NOT the same thing as the generic propagation below, and the distinction is the
                    // whole reason this is safe. Propagation copies an input's data to the output, which is
                    // correct only for identity-like ops - the comment below is right that Add/Sub/Mul must
                    // never do that. This EVALUATES them instead, so the output data is what the op would
                    // actually have produced.
                    //
                    // ⚠️ WHY IT EARNS ITS KEEP. ZipVoice's fm_decoder contains FIVE `If` nodes, one per
                    // block, each the standard "reuse the cached positional table if it is long enough,
                    // else rebuild it". SessionGraphCapture must refuse any graph containing control flow -
                    // a device allocation inside a capture window is unrecoverable - so the decoder is
                    // NEVER captured, and MEASURED 2026-09-03 that decoder is 82% of a synthesis at ~8.4 s
                    // per Euler step. Lifting the refusal instead HUNG THE GPU (DXGI_ERROR_DEVICE_HUNG).
                    //
                    // The whole condition subtree is `Cast <- GreaterOrEqual <- [initializer, Sub <- Mul <-
                    // Gather <- Shape]`: every leaf is an initializer or a Shape, so it is decidable the
                    // moment input shapes are known - and a GraphExecutor is already shape-specialised.
                    // Every op in that chain was foldable EXCEPT the arithmetic (marked foldable but never
                    // evaluated) and the comparison (excluded outright). This closes both gaps, which is
                    // what lets the If itself fold and the graph become capture-eligible legitimately,
                    // rather than by overriding a guard that exists for a real reason.
                    //
                    // ⚠️ Comparisons stay excluded for TENSORS. The original exclusion is sound: Equal /
                    // Greater / Less on real tensors produce attention masks and boolean masks that
                    // generic folding cannot evaluate and would register as shape [1], destroying
                    // downstream shape inference and crashing the NLP models. The guard here is SIZE - only
                    // small (<= 64 element) constant operands, which is a shape scalar, never a mask.
                    if (node.Inputs.All(inp => string.IsNullOrEmpty(inp) || (IsInt(inp) && IsVector(inp)))
                        && TryEvaluateConstantOp(node, graph.ConstantData, out var evalData))
                    {
                        var outputName = node.Outputs.Count > 0 ? node.Outputs[0] : null;
                        if (outputName != null)
                        {
                            graph.ConstantData[outputName] = evalData;
                            graph.FloatConstantData ??= new Dictionary<string, float[]>();
                            graph.FloatConstantData[outputName] = evalData.Select(v => (float)v).ToArray();
                            // Preserve an existing scalar [] vs [1] distinction, exactly as the generic
                            // path does - overriding it breaks Gather index dimensions.
                            if (!graph.Initializers.ContainsKey(outputName))
                                graph.Initializers[outputName] = new[] { evalData.Length };
                            if (!knownShapes.ContainsKey(outputName))
                                knownShapes[outputName] = new[] { evalData.Length };
                            // Arithmetic/comparison on scalars only is a scalar (broadcasting [] with [] is []).
                            if (node.Inputs.Count > 0 && node.Inputs.All(inp => string.IsNullOrEmpty(inp) || IsScalar(inp)))
                                scalars.Add(outputName);
                            ints.Add(outputName);   // integer operands; comparisons give bool
                        }
                        foreach (var output in node.Outputs) constants.Add(output);
                        nodesToRemove.Add(i);
                        folded++;
                        changed = true;
                        continue;
                    }

                    // Generic folding: ONLY for identity-like ops that pass through data unchanged.
                    // Arithmetic ops (Add, Sub, Mul, Div, Sqrt, etc.) MUST NOT blindly propagate
                    // input data — they transform values. Wrong constants cascade through shape
                    // inference chains and cause DivideByZero (e.g., DepthAnything Softmax).
                    bool isIdentityLike = node.OpType is "Unsqueeze" or "Squeeze" or "Reshape"
                        or "Identity" or "Flatten" or "Dropout";
                    if (isIdentityLike && node.Inputs.Count >= 1
                        && IsInt(node.Inputs[0])
                        && graph.ConstantData.TryGetValue(node.Inputs[0], out var genData)
                        && PassesThrough(graph, node)
                        && FoldedOutputShape(node, genData.Length, IsScalar(node.Inputs[0]),
                               knownShapes.TryGetValue(node.Inputs[0], out var genIn) ? genIn : null, graph.ConstantData) is { } genShape)
                    {
                        bool hasLargeInput = genData.Length > 64;
                        if (hasLargeInput) continue; // Don't fold large tensors

                        var outputName = node.Outputs.Count > 0 ? node.Outputs[0] : null;
                        if (outputName != null)
                        {
                            // The op's TRUE output shape (it used to be flattened to [n]); rank-0 is stored [1] and
                            // recorded in ScalarTensorNames.
                            graph.ConstantData[outputName] = genData.ToArray();
                            graph.FloatConstantData ??= new Dictionary<string, float[]>();
                            graph.FloatConstantData[outputName] = genData.Select(v => (float)v).ToArray();
                            var genStore = genShape.Length == 0 ? new[] { 1 } : genShape;
                            graph.Initializers[outputName] = genStore;
                            knownShapes[outputName] = genStore;
                            if (genShape.Length == 0) scalars.Add(outputName);
                            ints.Add(outputName);
                        }
                        foreach (var output in node.Outputs)
                            constants.Add(output);
                        nodesToRemove.Add(i);
                        folded++;
                        changed = true;
                    }
                    // If no constant data available, don't fold — leave for runtime execution
                }
            }

            foreach (var idx in nodesToRemove.OrderByDescending(i => i))
                graph.Nodes.RemoveAt(idx);
        }

        // Record the integer dtype of every integer constant this pass CREATED: InitializerDataTypes is what the
        // executor's integer-semantics analysis (truncating Div, ...) starts from, and a folded constant had no
        // entry - RaCo-ALIKED's Range(Cast<int64>(0), Cast<int64>(n), Cast<int64>(1)) indices then divided as
        // FLOATS (195.27 where ONNX's int64 Div gives 195), shifting every keypoint (2026-10-01).
        graph.InitializerDataTypes ??= new Dictionary<string, int>();
        foreach (var n in ints)
            if (graph.Initializers.ContainsKey(n) && !graph.InitializerDataTypes.ContainsKey(n))
                graph.InitializerDataTypes[n] = 7;   // INT64: ONNX shape arithmetic's integer type

        return folded;
    }

    /// <summary>
    /// Evaluate an elementwise arithmetic or comparison op over KNOWN CONSTANT operands.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Returns false - leaving the node to run at runtime - unless every input has known constant data,
    /// every operand is small, and the op is one this can compute exactly. Refusing is always safe; a
    /// wrong constant is not, and cascades silently through shape inference.
    /// </para>
    /// <para>
    /// ⚠️ SIZE IS THE GUARD, and it is what keeps the original exclusion of comparisons intact. Equal /
    /// Greater / Less over real tensors are attention and boolean MASKS - large, and not shape values at
    /// all. The 64-element ceiling (the same one the generic path uses) admits shape scalars and nothing
    /// else.
    /// </para>
    /// <para>
    /// ⚠️ Integer semantics deliberately. <c>ConstantData</c> is int by design because these are shape
    /// values; evaluating in int is exact for them, and anything fractional has no business deciding a
    /// tensor dimension. Div refuses on a zero divisor rather than producing a plausible wrong number.
    /// </para>
    /// </remarks>
    private static bool TryEvaluateConstantOp(
        GraphNode node, Dictionary<string, int[]> constantData, out int[] result)
    {
        result = Array.Empty<int>();
        if (node.Outputs.Count == 0) return false;

        bool IsCmp = node.OpType is "Greater" or "GreaterOrEqual" or "Less" or "LessOrEqual"
                                 or "Equal" or "And" or "Or";
        bool IsBin = node.OpType is "Add" or "Sub" or "Mul" or "Div" or "Min" or "Max";
        bool IsUn = node.OpType is "Cast" or "Neg" or "Abs" or "Not";
        if (!IsCmp && !IsBin && !IsUn) return false;

        int need = IsUn ? 1 : 2;
        if (node.Inputs.Count < need) return false;

        var ops = new int[need][];
        for (int k = 0; k < need; k++)
        {
            var nm = node.Inputs[k];
            if (string.IsNullOrEmpty(nm) || !constantData.TryGetValue(nm, out var d)) return false;
            if (d.Length == 0 || d.Length > 64) return false;
            ops[k] = d;
        }

        if (IsUn)
        {
            var a0 = ops[0];
            var outU = new int[a0.Length];
            for (int k = 0; k < a0.Length; k++)
                outU[k] = node.OpType switch
                {
                    "Cast" => a0[k],          // int -> int is exact; shape values are what reach here
                    "Neg" => -a0[k],
                    "Abs" => Math.Abs(a0[k]),
                    "Not" => a0[k] != 0 ? 0 : 1,
                    _ => a0[k],
                };
            result = outU;
            return true;
        }

        var a = ops[0];
        var b = ops[1];
        // Numpy-style scalar broadcast only. Anything else is not a shape expression and is left alone.
        int n = Math.Max(a.Length, b.Length);
        if (a.Length != n && a.Length != 1) return false;
        if (b.Length != n && b.Length != 1) return false;
        if (node.OpType == "Div" && b.Any(v => v == 0)) return false;

        var outB = new int[n];
        for (int k = 0; k < n; k++)
        {
            int x = a[a.Length == 1 ? 0 : k];
            int y = b[b.Length == 1 ? 0 : k];
            outB[k] = node.OpType switch
            {
                "Add" => x + y,
                "Sub" => x - y,
                "Mul" => x * y,
                "Div" => x / y,
                "Min" => Math.Min(x, y),
                "Max" => Math.Max(x, y),
                "Greater" => x > y ? 1 : 0,
                "GreaterOrEqual" => x >= y ? 1 : 0,
                "Less" => x < y ? 1 : 0,
                "LessOrEqual" => x <= y ? 1 : 0,
                "Equal" => x == y ? 1 : 0,
                "And" => (x != 0 && y != 0) ? 1 : 0,
                "Or" => (x != 0 || y != 0) ? 1 : 0,
                _ => 0,
            };
        }
        result = outB;
        return true;
    }

    /// <summary>
    /// Check if an operator type is safe to constant-fold.
    /// Only shape-manipulation and simple math ops that produce small outputs.
    /// </summary>
    private static bool IsConstantFoldable(string opType) => opType is
        // Shape-manipulation ops that produce small int tensors — safe to fold.
        // Ops with explicit handlers (Shape, Gather, Concat, Slice) compute results correctly.
        // Generic folding handles the rest (Cast, Floor, Ceil, etc. — identity for shape tensors).
        "Shape" or "Gather" or "GatherND" or "Cast" or "Floor" or "Ceil" or
        "Unsqueeze" or "Squeeze" or "Concat" or "Reshape" or "Slice" or
        "Add" or "Sub" or "Mul" or "Div" or "Neg" or "Abs" or "Sqrt" or
        "Identity" or
        // ⚠️ Comparisons are admitted ONLY because TryEvaluateConstantOp computes them exactly and
        // refuses anything above 64 elements. The original exclusion below still holds for the case it
        // was written about: a mask-sized Equal/Greater/Less has no constant data here, so the evaluator
        // returns false, no other handler matches, and the node is left to run at runtime untouched.
        "Greater" or "GreaterOrEqual" or "Less" or "LessOrEqual" or "Equal" or "Not" or
        "And" or "Or" or "Min" or "Max";
        // NOT foldable: Range, ConstantOfShape, Expand, Where
        // These produce large runtime tensors (attention masks, fill tensors, boolean masks)
        // that generic folding can't evaluate — it registers them as shape [1], destroying
        // downstream shape inference. NLP models (DistilBERT, GPT-2) crash without this fix.

    /// <summary>
    /// Is the node's only effect to hand its input on? Not a Dropout that trains (or may: only the run knows its third input), nor one whose mask somebody reads.
    /// </summary>
    private static bool PassesThrough(ModelGraph graph, GraphNode node)
    {
        if (node.OpType != "Dropout") return true;
        if (node.Inputs.Count > 2 && !string.IsNullOrEmpty(node.Inputs[2])
            && !(graph.ConstantData?.TryGetValue(node.Inputs[2], out var training) == true && training.All(v => v == 0))) return false;
        return node.Outputs.Count < 2 || string.IsNullOrEmpty(node.Outputs[1])
            || !graph.Outputs.Any(o => o.Name == node.Outputs[1]) && !graph.Nodes.Any(n => n.Inputs.Contains(node.Outputs[1]));
    }

    /// <summary>
    /// Eliminate Identity and Dropout (inference mode) nodes.
    /// These are no-ops that just pass data through — removing them
    /// reduces node count and eliminates unnecessary tensor copies.
    /// </summary>
    private static int EliminateIdentityNodes(ModelGraph graph)
    {
        int eliminated = 0;
        var nodesToRemove = new List<int>();

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            var node = graph.Nodes[i];
            if (node.OpType is not ("Identity" or "Dropout") || !PassesThrough(graph, node)) continue;
            if (node.Inputs.Count == 0 || node.Outputs.Count == 0) continue;

            string inputName = node.Inputs[0];
            string outputName = node.Outputs[0];

            // ⚠️ An output NAME is part of the model's contract. Eliminating an Identity that feeds a
            // declared graph output used to RENAME that output to the Identity's input, so a caller asking
            // for it by name no longer found it - and when the input was itself a graph output, two entries
            // collapsed onto one name and compilation died with "An item with the same key has already been
            // added". A Scan body whose scan output is an Identity of its state output is exactly that
            // shape, and it is perfectly legal ONNX. One copy is cheaper than a broken contract.
            if (graph.Outputs.Any(o => o.Name == outputName)) continue;

            // Rewrite all downstream references from outputName to inputName
            for (int j = i + 1; j < graph.Nodes.Count; j++)
            {
                for (int k = 0; k < graph.Nodes[j].Inputs.Count; k++)
                {
                    if (graph.Nodes[j].Inputs[k] == outputName)
                        graph.Nodes[j].Inputs[k] = inputName;
                }
            }

            // Also rewrite graph outputs
            foreach (var graphOutput in graph.Outputs)
            {
                if (graphOutput.Name == outputName)
                    graphOutput.Name = inputName;
            }

            nodesToRemove.Add(i);
            eliminated++;
        }

        foreach (var idx in nodesToRemove.OrderByDescending(i => i))
            graph.Nodes.RemoveAt(idx);

        return eliminated;
    }

    /// <summary>
    /// Remove nodes whose outputs are never consumed by any other node or graph output.
    /// These are "dead" nodes — the result of fusion or other optimizations
    /// leaving orphaned intermediate nodes.
    /// </summary>
    /// <summary>
    /// Drop <c>Constant</c> nodes whose output the loader already registered as an initializer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// ⚠️ A THIRD OF EVERY GRAPH, MEASURED. <c>ConstantOperator.Execute</c> is an empty method - the value
    /// is served from the weights, because <c>OnnxLoader</c> registers each Constant node's output as an
    /// initializer at load and <c>ExtractWeights</c> puts its tensor in the weight map. The node itself
    /// therefore computes nothing, yet it stays in the compiled graph and the executor walks it every
    /// single run: shape interpretation, refcount bookkeeping, pool traffic, a readback eligibility test.
    /// </para>
    /// <para>
    /// MEASURED 2026-09-03, compiled node counts after every other optimization:
    /// Whisper <c>decoder_with_past</c> 749 nodes of which <b>271 are Constant (36%)</b>; Whisper encoder
    /// 463 of which 164 (35%); ZipVoice <c>fm_decoder</c> 8,616 of which <b>2,421 (28%)</b>. This engine
    /// costs roughly 0.87-1.0 ms per node in a browser - Whisper's decode step is 1,223 ms over ~749 nodes,
    /// ZipVoice's Euler step 8,578 ms over ~8,616 - so this is ~236 ms and ~2.4 s per step respectively,
    /// spent walking no-ops.
    /// </para>
    /// <para>
    /// ⚠️ THE GUARD IS THE INITIALIZER, not the op type. ONNX also allows <c>value_float</c>,
    /// <c>value_int</c>, <c>value_ints</c> and <c>sparse_value</c> forms, and the loader only registers the
    /// <c>value</c>-tensor form. A Constant carrying one of the others has NO weight behind it, so removing
    /// it would leave its consumers reading nothing - a silent wrong answer rather than a failure. Requiring
    /// the output to be present in <see cref="ModelGraph.Initializers"/> is exactly the condition under
    /// which the loader also populated the data.
    /// </para>
    /// <para>
    /// Runs before <see cref="EliminateDeadNodes"/> so anything left unconsumed by this pass is collected
    /// in the same fixpoint rather than surviving to the next compile.
    /// </para>
    /// </remarks>
    private static int EliminateConstantNodes(ModelGraph graph)
    {
        var graphOutputNames = new HashSet<string>(graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        var remove = new List<int>();
        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            var node = graph.Nodes[i];
            if (node.OpType != "Constant" || node.Outputs.Count != 1) continue;
            var outName = node.Outputs[0];
            if (string.IsNullOrEmpty(outName)) continue;
            // A graph OUTPUT must keep a producing node - the executor resolves results from node outputs.
            if (graphOutputNames.Contains(outName)) continue;
            // The value must already be available as a weight; see the remarks above.
            if (!graph.Initializers.TryGetValue(outName, out var initShape)) continue;
            // 🔴 REMOVE ONLY WHAT IS PROVABLY SHAPE-NEUTRAL: an initializer of exactly [1].
            //
            // ConstantOperator.InferOutputShapes returns [1] UNCONDITIONALLY, so while the node is present
            // the compiler sees [1] whatever the tensor really is. Removing it makes the shape come from
            // the initializer, and the two agree ONLY for a rank-1 single-element tensor.
            //
            // MEASURED on ZipVoice's text_encoder, 632 Constant nodes: 2 are 0-ELEMENT (shape [0], genuinely
            // empty tensors), 4 are multi-element, 250 are RANK-0 (shape []), 378 are exactly [1]. The first
            // attempt removed all of them and crashed the compile - "Node 46/1567 Reshape ...
            // shapes=([1]; [0])" - because a Reshape's target-shape input became a 0-element tensor.
            //
            // ⚠️ Rank-0 is excluded even though it is also ONE element. ONNX distinguishes rank-0 from [1],
            // and that difference changes Gather's output RANK - the failure recorded in
            // reference-onnx-rank0-scalar-is-not-a-one-element-vector, which surfaced ~200 nodes downstream
            // of its cause. Which of [1] or [] is the truer shape here is a real question and a separate
            // one; this pass removes only nodes whose removal changes NOTHING.
            //
            // ⚠️ AND A GREEN SWEEP IS NOT EVIDENCE FOR THIS. The six-backend sweep passed 4,980 tests with
            // the broken version in the tree, because ZipVoice and every other real model is
            // Category=HeavyModel, which every sweep excludes by default. Re-verify a change to this pass
            // with an explicit HeavyModel run.
            if (initShape == null || initShape.Length != 1 || initShape[0] != 1) continue;
            remove.Add(i);
        }
        foreach (var idx in remove.OrderByDescending(i => i)) graph.Nodes.RemoveAt(idx);
        return remove.Count;
    }

    private static int EliminateDeadNodes(ModelGraph graph)
    {
        var graphOutputNames = new HashSet<string>(graph.Outputs.Select(o => o.Name));
        int totalEliminated = 0;

        // Iterate to a fixpoint: removing a dead node can make its (now-unconsumed) producer dead too. A single
        // pass only catches one layer — e.g. fusing attention leaves Add dead; pass 1 removes Add, which leaves
        // Mul dead; pass 2 removes Mul, which leaves the [B·H,S,S] ConstantOfShape zero-bias dead; pass 3 removes
        // THAT (a 512 MiB buffer per attention block). Looping collects the whole transitive dead chain.
        bool changed = true;
        while (changed)
        {
            changed = false;
            var consumedOutputs = new HashSet<string>(graphOutputNames);
            foreach (var node in graph.Nodes)
                foreach (var input in node.Inputs)
                    if (!string.IsNullOrEmpty(input))
                        consumedOutputs.Add(input);

            var nodesToRemove = new List<int>();
            for (int i = 0; i < graph.Nodes.Count; i++)
                if (!graph.Nodes[i].Outputs.Any(o => consumedOutputs.Contains(o)))
                    nodesToRemove.Add(i);

            foreach (var idx in nodesToRemove.OrderByDescending(i => i))
                graph.Nodes.RemoveAt(idx);
            if (nodesToRemove.Count > 0) { changed = true; totalEliminated += nodesToRemove.Count; }
        }

        return totalEliminated;
    }

    /// <summary>
    /// Strength reduction — replace expensive ops with cheaper equivalents:
    /// - Div(x, const) → Mul(x, 1/const) — mul is faster than div on GPUs
    /// - Mul(x, 1.0) → identity → eliminated by pass 2
    /// - Add(x, 0.0) → identity → eliminated by pass 2
    /// </summary>
    private static int StrengthReduce(ModelGraph graph)
    {
        int reduced = 0;

        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            var node = graph.Nodes[i];

            // NOTE: Div→Mul strength reduction disabled.
            // The optimizer creates a copy of the graph, so new initializers added here
            // don't reach the InferenceSession's weight upload path. Div executes correctly
            // at runtime on all GPU backends. When CPU constant evaluation is implemented
            // in the optimizer, this can be re-enabled properly.

            // Mul by 1.0 or Add by 0.0 → convert to Identity (eliminated by pass 2)
            //
            // 🔴 THE VALUE MUST COME FROM FloatConstantData, NEVER FROM ConstantData. ConstantData is
            // int[] - every small initializer is stored there TRUNCATED, so 1e-5 reads back as 0 and 1.9
            // reads back as 1. Proving "this Add is + 0" from a truncated int deletes a real operation.
            // MEASURED on Kokoro-82M: every AdaIN's `Add(variance, 1e-5)` matched `Add(x, 0)` and was
            // eliminated, so `Sqrt(variance)` ran with no epsilon. On the near-constant channels the
            // epsilon exists to protect, that alone moved std by 0.5%, the following Div amplified it
            // ~1000x, and the f0 branch came out 3% wrong - enough to flip the SIGN of near-zero f0,
            // which the sine generator's frac() turns into a whole cycle of phase error. Final waveform
            // correlation against onnxruntime: 0.45.
            //
            // A constant known ONLY as an int is left alone. The optimization is worth nothing next to
            // changing what the graph computes, and a truncated value cannot prove the float was exact.
            //
            // 🔴 THE VALUE IS NOT ENOUGH - THE RANK MUST ALSO BE NEUTRAL. `x + 0` is the identity only when the
            // broadcast result has x's shape. A one-element zero of shape [1,1,1,1] added to a rank-3 x gives a
            // RANK-4 result with the same values: torch exports use exactly this to promote rank. MEASURED
            // 2026-11-08 on D-FINE-N and RT-DETRv2 (Riker, AssistZ): `Add([40,1,1], zeros[1,1,1,1])` was rewritten
            // to Identity, the anchor-grid Concat came out [3] instead of [4], and the session died at an Equal
            // ("Shapes [3] and [4] are not broadcastable"). A rank-0 constant can never change the shape, so it
            // always qualifies; a rank-r one qualifies only when the other operand's rank is KNOWN and >= r. The
            // optimizer runs before shape inference, so an unknown rank declines - see ConstantRankIsNeutral.
            if ((node.OpType == "Mul" || node.OpType == "Add") && node.Inputs.Count == 2)
            {
                for (int inp = 0; inp < 2; inp++)
                {
                    string constInput = node.Inputs[inp];
                    if (graph.FloatConstantData != null && graph.FloatConstantData.TryGetValue(constInput, out var vals))
                    {
                        bool isIdentityOp = false;
                        if (node.OpType == "Mul" && vals.Length == 1 && vals[0] == 1f)
                            isIdentityOp = true;
                        if (node.OpType == "Add" && vals.Length == 1 && vals[0] == 0f)
                            isIdentityOp = true;

                        if (isIdentityOp && ConstantRankIsNeutral(graph, constInput, node.Inputs[1 - inp]))
                        {
                            string otherInput = node.Inputs[1 - inp];
                            node.OpType = "Identity";
                            node.Inputs = new List<string> { otherInput };
                            reduced++;
                            break;
                        }
                    }
                }
            }
        }

        return reduced;
    }

    /// <summary>
    /// True when broadcasting the one-element constant <paramref name="constName"/> against <paramref name="otherName"/>
    /// provably leaves <paramref name="otherName"/>'s shape unchanged: the constant is rank 0, or its declared rank is
    /// no larger than the other operand's KNOWN rank. Initializer shapes are stored [1] for rank 0, so rank 0 is read
    /// from <see cref="ModelGraph.ScalarTensorNames"/>. An operand whose rank is not known statically declines.
    /// </summary>
    private static bool ConstantRankIsNeutral(ModelGraph graph, string constName, string otherName)
    {
        int? RankOf(string name)
        {
            if (graph.ScalarTensorNames != null && graph.ScalarTensorNames.Contains(name)) return 0;
            if (graph.Initializers.TryGetValue(name, out var s)) return s.Length;
            foreach (var gi in graph.Inputs)
                if (gi.Name == name && gi.Shape is { Length: > 0 } inShape) return inShape.Length;
            return null;
        }
        int? constRank = RankOf(constName);
        if (constRank == null) return false;
        if (constRank == 0) return true;
        int? otherRank = RankOf(otherName);
        return otherRank != null && otherRank >= constRank;
    }

    /// <summary>Deep clone a ModelGraph (nodes are mutable, so we need copies).</summary>
    private static ModelGraph CloneGraph(ModelGraph src)
    {
        return new ModelGraph
        {
            Name = src.Name,
            Inputs = src.Inputs.Select(i => new GraphValueInfo { Name = i.Name, Shape = i.Shape.ToArray() }).ToList(),
            Outputs = src.Outputs.Select(o => new GraphValueInfo { Name = o.Name, Shape = o.Shape.ToArray() }).ToList(),
            Nodes = src.Nodes.Select(n => new GraphNode
            {
                OpType = n.OpType,
                Inputs = new List<string>(n.Inputs),
                Outputs = new List<string>(n.Outputs),
                Attributes = n.Attributes != null
                    ? new Dictionary<string, JsonElement>(n.Attributes)
                    : null,
                // Subgraphs travel outside the JSON attributes (see GraphNode.RawAttributes). Dropping
                // them here silently disables control flow in any optimised graph - which is every graph.
                RawAttributes = n.RawAttributes != null
                    ? new Dictionary<string, object>(n.RawAttributes)
                    : null
            }).ToList(),
            Initializers = new Dictionary<string, int[]>(src.Initializers),
            ConstantData = src.ConstantData != null
                ? new Dictionary<string, int[]>(src.ConstantData)
                : null,
            FloatConstantData = src.FloatConstantData != null
                ? new Dictionary<string, float[]>(src.FloatConstantData)
                : null,
            // Without this copy the GraphExecutor's BuildTensorTypes sees
            // a null InitializerDataTypes after optimization, which silently breaks
            // ONNX integer-Div trunc semantics (MoveNet keypoint X-coord regression).
            InitializerDataTypes = src.InitializerDataTypes != null
                ? new Dictionary<string, int>(src.InitializerDataTypes)
                : null,
            // Same trap as InitializerDataTypes above: the optimizer rebuilds the graph, so anything not
            // copied here is silently NULL by the time GraphCompiler runs - and a null set reads exactly
            // like "no scalars", so the ONNX Gather rank rule just stops applying with no error anywhere.
            ScalarTensorNames = src.ScalarTensorNames != null
                ? new HashSet<string>(src.ScalarTensorNames, StringComparer.Ordinal)
                : null,
        };
    }
}
