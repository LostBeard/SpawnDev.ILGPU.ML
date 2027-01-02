using ILGPU;
using ILGPU.Runtime;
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
///            ssmNorm (ssm_norm [head_v_dim]); where the file has the convolution in three parts (Kimi Linear, Ling 3): convW is that of q, and behind ssmNorm come those of k and v
///   output:  o [1,seq,vDim]  (feeds the ssm_out projection)
///   attrs:   num_k_heads, head_k_dim, num_v_heads, head_v_dim, gate_sigmoid (1 = Qwen4's sigmoid(z) output gate; default silu),
///            steps (default 1: how often the scan learns from a token; qkv is then [q | k of each step | v of each step] and b [1,seq,steps*numVHeads]; Dory 2.0 has 3),
///            norm_groups (default 0: the norm as above; otherwise the output is gated first and normed over each vDim/norm_groups neighbours, and ssmNorm has vDim factors), key_epsilon (of the norm of q and k; default epsilon),
///            forget (not 0: a and ssmDt have a number for each channel of a head's keys, <see cref="Kernels.GatedDeltaNetKernel.Forward"/>; Kimi Linear, Ling 3)
///
/// Full recompute by default (state zeroed each call). In a decode-mode run the session puts a
/// <see cref="Kernels.RecurrentStateCache"/> on the registry and the executor passes the cursor (attr past_len): the conv
/// history and the scan state then carry over between calls, so a 1-token step costs O(1).
/// </summary>
public sealed class GatedDeltaNetOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    // The three convolutions of a block as one, by the name of the first: they are weights, joined once.
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _joined = new(StringComparer.Ordinal);

    /// <summary>Frees the joined convolutions.</summary>
    public void Dispose() { foreach (var buffer in _joined.Values) buffer.Dispose(); _joined.Clear(); }

    private ArrayView1D<float, Stride1D.Dense> Joined(OnnxOpContext ctx, params Tensor[] parts)
    {
        if (_joined.TryGetValue(ctx.InputNames[4], out var known)) return known.View;
        var all = reg.Accelerator.Allocate1D<float>(parts.Sum(p => (long)p.ElementCount)); long at = 0;
        foreach (var p in parts) { all.View.SubView(at, p.ElementCount).CopyFrom(p.Data.SubView(0, p.ElementCount)); at += p.ElementCount; }
        return (_joined[ctx.InputNames[4]] = all).View;
    }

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
        int headVDim = ctx.GetInt("head_v_dim"), sideBySide = ctx.GetInt("side_by_side", 1);        // the value heads of a key head: next to each other (their number), or numKHeads apart (1)
        float epsilon = ctx.GetFloat("epsilon", 1e-6f), forget = ctx.GetFloat("forget", 0f);     // epsilon: of both norms
        int steps = ctx.GetInt("steps", 1), normGroups = ctx.GetInt("norm_groups", 0);
        int qDim = numKHeads * headKDim, kDim = steps * qDim, vDim = numVHeads * headVDim;
        bool parts = ctx.Inputs.Length > 9 && ctx.Inputs[8] != null && ctx.Inputs[9] != null; long taps = convW.ElementCount + (parts ? (long)ctx.Inputs[8]!.ElementCount + ctx.Inputs[9]!.ElementCount : 0);
        int L = C > 0 && taps % C == 0 ? (int)(taps / C) : 0;
        if (parts && (convW.ElementCount != (long)qDim * L || ctx.Inputs[8]!.ElementCount != (long)kDim * L)) L = 0;
        if (L <= 0 || steps is < 1 or > 16 || qDim + kDim + steps * vDim != C || normGroups < 0 || ssmNorm.ElementCount != (normGroups == 0 ? headVDim : vDim) || normGroups > 0 && vDim % normGroups != 0)
            throw new InvalidOperationException($"GatedDeltaNet: bad dims C={C} qDim={qDim} kDim={kDim} vDim={vDim} L={L} steps={steps} norm={ssmNorm.ElementCount} in {normGroups} groups.");
        int paces = numVHeads * (forget == 0f ? 1 : headKDim);
        if (a.ElementCount != (long)seq * paces || ssmDt.ElementCount != paces || b.ElementCount != (long)seq * steps * numVHeads || ssmA.ElementCount != numVHeads)
            throw new InvalidOperationException($"GatedDeltaNet: {a.ElementCount} numbers for what {seq} tokens forget, with {ssmDt.ElementCount} of their own and {ssmA.ElementCount} factors, and {b.ElementCount} for what they learn; {paces} and {steps * numVHeads} a token are needed.");

        var conv = parts ? Joined(ctx, convW, ctx.Inputs[8]!, ctx.Inputs[9]!) : convW.Data;
        var scan = reg.GatedDeltaNetScan;
        var ops = reg.GatedDeltaNetOps;

        // Scratch (returned to the pool after use).
        var mixed = ctx.Pool.Rent(new[] { 1, seq, C }, "gdn_qkv");      // q, k and v of a token side by side: one storage binding of the scan instead of three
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
            // conv(k=4)+SiLU on [q|k|v] with the preceding L-1 rows.
            bool moves = stateful && seq == 1 && Kernels.GatedDeltaNetOps.ConvMovesHistory && ops.CanConvAndNorm(C, headKDim, (1 + steps) * numKHeads); if (moves) cache!.Moves(layer, Kernels.RecurrentStateCache.SlotGdnConv, qkv.Data, seq, pastLen);
            bool normed = seq == 1 && ops.TryConvAndNorm(qkv.Data, conv, histView, mixed.Data, C, L, headKDim, (1 + steps) * numKHeads, ctx.GetFloat("key_epsilon", epsilon), moves);
            if (!normed) ops.CausalConvSiluWithHistory(qkv.Data, conv, histView, mixed.Data, seq, C, L);
            // per-head L2 norm of q and k (over head_k_dim).
            if (!normed) ops.L2NormHeads(mixed.Data, seq * (1 + steps) * numKHeads, headKDim, (1 + steps) * numKHeads, C, ctx.GetFloat("key_epsilon", epsilon));
            // delta-rule scan (gates g/beta folded in from a,b,ssm_a,ssm_dt).
            if (stateful)
                cache!.Keep(layer, Kernels.RecurrentStateCache.SlotScan, stateView.SubView(0, stateElems), seq, (rows, kept) =>
                {
                    // the state only: what the scan puts out for these rows has been used already
                    var unread = ctx.Pool.Rent(new[] { 1, rows, vDim }, "gdn_scan_again");
                    scan.Forward(kept[0], kept[1], kept[2], ssmA.Data, ssmDt.Data, unread.Data, stateView, rows, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget, steps);
                    ctx.Pool.Return(unread);
                }, (mixed.Data, C), (a.Data, a.ElementCount / seq), (b.Data, b.ElementCount / seq));
            scan.Forward(mixed.Data, a.Data, b.Data, ssmA.Data, ssmDt.Data,
                scanOut.Data, stateView, seq, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget, steps);
            // gated RMSNorm: rmsnorm(scan_head, ssm_norm) * silu(z_head).
            if (normGroups > 0) ops.GateThenRmsNorm(scanOut.Data, ssmNorm.Data, z.Data, ctx.Outputs[0].Data, seq * normGroups, vDim / normGroups, normGroups, epsilon);
            else ops.GatedRmsNorm(scanOut.Data, ssmNorm.Data, z.Data, ctx.Outputs[0].Data, seq * numVHeads, headVDim,
                sigmoidGate: ctx.GetInt("gate_sigmoid", 0) != 0, epsilon: epsilon, also: seq == 1 ? reg.FusedDequant.RoundsToo(ctx.OutputNames.Length > 0 ? ctx.OutputNames[0] : null, ctx.Outputs[0].Data, numVHeads * headVDim) : null);
            // advance the conv history AFTER the conv that read it (the copies are ordered behind that dispatch)
            if (stateful && !moves) cache!.Push(layer, Kernels.RecurrentStateCache.SlotGdnConv, qkv.Data, seq, pastLen);
        }
        finally
        {
            ctx.Pool.Return(mixed);
            ctx.Pool.Return(scanOut);
            if (stateRent != null) ctx.Pool.Return(stateRent);
            if (histRent != null) ctx.Pool.Return(histRent);
        }
    }
}
