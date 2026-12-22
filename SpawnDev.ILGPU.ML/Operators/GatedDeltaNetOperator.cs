using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Qwen3-Next "Gated DeltaNet" linear-attention mixer (custom op "GatedDeltaNet"), GGUF arch qwen35's 24
/// linear layers. Orchestrates: causal conv1d(k=4)+SiLU on the fused [q|k|v] (splitting into contiguous
/// q/k/v), per-head L2-norm of q/k, the delta-rule recurrence scan (<see cref="Kernels.GatedDeltaNetKernel"/>,
/// with the per-head decay/beta gates folded in), and a gated RMSNorm. The projections around it
/// (attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_out) are separate graph MatMul nodes.
///
///   inputs:  qkv [1,seq,qDim+kDim+vDim] (attn_qkv out), z [1,seq,vDim] (attn_gate out),
///            a [1,seq,numVHeads] (ssm_alpha out), b [1,seq,numVHeads] (ssm_beta out),
///            convW (ssm_conv1d [C,L]), ssmA (ssm_a [numVHeads]), ssmDt (ssm_dt [numVHeads]),
///            ssmNorm (ssm_norm [head_v_dim])
///   output:  o [1,seq,vDim]  (feeds the ssm_out projection)
///   attrs:   num_k_heads, head_k_dim, num_v_heads, head_v_dim, gate_sigmoid (1 = Qwen4's sigmoid(z) output gate; default silu)
///
/// Full recompute by default (state zeroed each call). In a decode-mode run the session puts a
/// <see cref="Kernels.RecurrentStateCache"/> on the registry and the executor passes the cursor (attr past_len): the conv
/// history and the scan state then carry over between calls, so a 1-token step costs O(1).
/// </summary>
public sealed class GatedDeltaNetOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GatedDeltaNet";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { (int[])inputs[1].Clone() };   // output shape == z shape [1, seq, vDim]

    public void Execute(OnnxOpContext ctx)
    {
        var qkv = ctx.Inputs[0];
        var z = ctx.Inputs[1];
        var a = ctx.Inputs[2];
        var b = ctx.Inputs[3];
        var convW = ctx.Inputs[4];
        var ssmA = ctx.Inputs[5];
        var ssmDt = ctx.Inputs[6];
        var ssmNorm = ctx.Inputs[7];

        int seq = qkv.Shape.Length >= 2 ? qkv.Shape[^2] : 1;
        int C = qkv.Shape[^1];
        int numKHeads = ctx.GetInt("num_k_heads");
        int headKDim = ctx.GetInt("head_k_dim");
        int numVHeads = ctx.GetInt("num_v_heads");
        int headVDim = ctx.GetInt("head_v_dim");
        int qDim = numKHeads * headKDim, kDim = qDim, vDim = numVHeads * headVDim;
        int L = C > 0 ? (int)(convW.ElementCount / C) : 0;
        if (L <= 0 || qDim + kDim + vDim != C)
            throw new InvalidOperationException($"GatedDeltaNet: bad dims C={C} qDim={qDim} kDim={kDim} vDim={vDim} L={L}.");

        var scan = reg.GatedDeltaNetScan;
        var ops = reg.GatedDeltaNetOps;

        // Scratch (returned to the pool after use).
        var q = ctx.Pool.Rent(new[] { 1, seq, qDim }, "gdn_q");
        var k = ctx.Pool.Rent(new[] { 1, seq, kDim }, "gdn_k");
        var v = ctx.Pool.Rent(new[] { 1, seq, vDim }, "gdn_v");
        var scanOut = ctx.Pool.Rent(new[] { 1, seq, vDim }, "gdn_scan");
        // Incremental decode (RecurrentStateCache on the registry, set by the session for a decode-mode run): the
        // conv history and the scan state live in the cache between steps; past_len is the absolute position of this
        // call's first token (0 = a fresh sequence: both start from zero). Without a cache: full recompute.
        var cache = reg.RecurrentState;
        int layer = ctx.GetInt("layer", -1), pastLen = ctx.GetInt("past_len", 0);
        bool stateful = cache != null && layer >= 0;
        int stateElems = numVHeads * headVDim * headKDim, histRows = L - 1;
        var stateRent = stateful ? null : ctx.Pool.Rent(new[] { numVHeads, headVDim, headKDim }, "gdn_state");
        var histRent = stateful ? null : ctx.Pool.Rent(new[] { Math.Max(1, histRows), C }, "gdn_hist0");
        var stateView = stateful ? cache!.ScanState(layer, stateElems) : stateRent!.Data;
        var histView = stateful ? cache!.History(layer, Kernels.RecurrentStateCache.SlotGdnConv, histRows, C) : histRent!.Data;
        try
        {
            if (!stateful || pastLen == 0)
            {
                // fresh sequence: zero conv history and scan state (dispatches, so they stay in command order)
                if (histRows > 0) ops.Zero(histView.SubView(0, (long)histRows * C), histRows * C);
                ops.Zero(stateView.SubView(0, stateElems), stateElems);
            }
            // conv(k=4)+SiLU on [q|k|v] with the preceding L-1 rows, split to contiguous q/k/v.
            ops.CausalConvSiluSplitWithHistory(qkv.Data, convW.Data, histView, q.Data, k.Data, v.Data, seq, qDim, kDim, vDim, L);
            // per-head L2 norm of q and k (over head_k_dim).
            ops.L2NormHeads(q.Data, seq * numKHeads, headKDim);
            ops.L2NormHeads(k.Data, seq * numKHeads, headKDim);
            // delta-rule scan (gates g/beta folded in from a,b,ssm_a,ssm_dt).
            if (stateful)
                cache!.Keep(layer, Kernels.RecurrentStateCache.SlotScan, stateView.SubView(0, stateElems), seq, (rows, kept) =>
                {
                    // the state only: what the scan puts out for these rows has been used already
                    var unread = ctx.Pool.Rent(new[] { 1, rows, vDim }, "gdn_scan_again");
                    scan.Forward(kept[0], kept[1], kept[2], kept[3], kept[4], ssmA.Data, ssmDt.Data, unread.Data, stateView, rows, numKHeads, headKDim, numVHeads, headVDim);
                    ctx.Pool.Return(unread);
                }, (q.Data, qDim), (k.Data, kDim), (v.Data, vDim), (a.Data, a.ElementCount / seq), (b.Data, b.ElementCount / seq));
            scan.Forward(q.Data, k.Data, v.Data, a.Data, b.Data, ssmA.Data, ssmDt.Data,
                scanOut.Data, stateView, seq, numKHeads, headKDim, numVHeads, headVDim);
            // gated RMSNorm: rmsnorm(scan_head, ssm_norm) * silu(z_head).
            ops.GatedRmsNorm(scanOut.Data, ssmNorm.Data, z.Data, ctx.Outputs[0].Data, seq * numVHeads, headVDim,
                sigmoidGate: ctx.GetInt("gate_sigmoid", 0) != 0);
            // advance the conv history AFTER the conv that read it (the copies are ordered behind that dispatch)
            if (stateful) cache!.Push(layer, Kernels.RecurrentStateCache.SlotGdnConv, qkv.Data, seq, pastLen);
        }
        finally
        {
            ctx.Pool.Return(q); ctx.Pool.Return(k); ctx.Pool.Return(v);
            ctx.Pool.Return(scanOut);
            if (stateRent != null) ctx.Pool.Return(stateRent);
            if (histRent != null) ctx.Pool.Return(histRent);
        }
    }
}
