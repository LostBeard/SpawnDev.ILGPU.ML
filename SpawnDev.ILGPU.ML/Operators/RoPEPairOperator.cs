using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// The rotary position embedding of a block's queries and keys in one launch, made of two <see cref="RoPEOperator"/> nodes by <see cref="GGUF.StepFusion"/>: inputs (q, k, [freq_factors]), outputs (q, k turned).
/// Attributes as there, with rows_per_position for the queries and rows_per_position_k for the keys. The same bits as the two nodes, but for a prompt with "stretch", whose table of angles carries it.
/// </summary>
public class RoPEPairOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RoPEPair";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0], inputs[1] };
    public void Execute(OnnxOpContext ctx) => Turn(reg, ctx, ctx.Inputs[0], ctx.Inputs[1], 2);

    // q and k into the two outputs; input number `table` is the frequency factors
    internal static void Turn(OperatorRegistry reg, OnnxOpContext ctx, Tensor q, Tensor k, int table)
    {
        int width = q.Shape[^1], qRows = q.ElementCount / width, kRows = k.ElementCount / width; if (k.Shape[^1] != width) throw new InvalidOperationException($"RoPEPair: heads of {width} and {k.Shape[^1]}");
        int turned = ctx.GetInt("rotary_dim", 0), offset = ctx.GetInt("kv_offset", 0), qHeads = ctx.GetInt("rows_per_position", 1), kHeads = ctx.GetInt("rows_per_position_k", 1); if (turned <= 0) turned = width;
        bool neighbours = ctx.GetInt("interleaved", 0) == 1; float ropeBase = ctx.GetFloat("rope_base", 10000f); var factors = ctx.Inputs.Length > table && ctx.Inputs[table] is { ElementCount: > 0 } given ? given.Data : (global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense>?)null;
        float stretch = ctx.GetFloat("stretch", 0f); int every = Math.Max(1, ctx.GetInt("stretch_every", 1));
        if (reg.Pictures is { Pictures.Count: > 0 } pictures)
        {
            int count = qRows / qHeads;
            if (pictures.Shift(offset, count) is int moved) offset += moved;
            else
            {
                if (factors != null || stretch > 0f) throw new NotSupportedException("RoPE: pictures together with frequency factors");
                var angles = pictures.Table(offset, count, turned, ropeBase);
                reg.RoPE.ApplyTable(q.Data, ctx.Outputs[0].Data, angles, qRows, width, turned, neighbours, qHeads); reg.RoPE.ApplyTable(k.Data, ctx.Outputs[1].Data, angles, kRows, width, turned, neighbours, kHeads); return;
            }
        }
        if (reg.RoPE.TurnPair(q.Data, k.Data, ctx.Outputs[0].Data, ctx.Outputs[1].Data, qRows, kRows, width, offset, ropeBase, turned, neighbours, qHeads, kHeads, factors, stretch, every, RoPEOperator.FactorsStay(ctx, table))) return;
        reg.RoPE.Stretch(ctx.Outputs[0].Data, qRows, width, offset, qHeads, stretch, every); reg.RoPE.Stretch(ctx.Outputs[1].Data, kRows, width, offset, kHeads, stretch, every);
    }
}

/// <summary>
/// The norms of a block's queries and keys and their turn, made of two norms and a <see cref="RoPEPairOperator"/> by <see cref="GGUF.StepFusion"/>: inputs (q, its weights, k, its weights, [freq_factors]), outputs (q, k normed and turned). Attributes as there, with epsilon and epsilon_k,
/// and q_pairs = 1 where a row of q has the gate behind the query (<see cref="NormFirstHalfOperator"/>). One launch for a token (<see cref="Kernels.NormalizationKernels.TryNormTurn"/>), the norms and the turn by themselves for a prompt; the same bits.
/// </summary>
public class NormTurnPairOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "NormTurnPair";
    private static bool Pairs(Dictionary<string, object> attrs) => attrs.TryGetValue("q_pairs", out var v) && Convert.ToInt32(v) == 1;
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) { var q = (int[])inputs[0].Clone(); if (Pairs(attrs)) q[^1] /= 2; return new[] { q, (int[])inputs[2].Clone() }; }
    public void Execute(OnnxOpContext ctx)
    {
        Tensor q = ctx.Inputs[0], qWeight = ctx.Inputs[1], k = ctx.Inputs[2], kWeight = ctx.Inputs[3]; bool pairs = ctx.GetInt("q_pairs", 0) == 1; int C = k.Shape[^1], every = pairs ? 2 * C : C, qRows = q.ElementCount / every, kRows = k.ElementCount / C;
        if (q.Shape[^1] != every || qWeight.ElementCount != C || kWeight.ElementCount != C) throw new InvalidOperationException($"NormTurnPair: rows of {q.Shape[^1]} and {C}, {qWeight.ElementCount} and {kWeight.ElementCount} weights");
        int turned = ctx.GetInt("rotary_dim", 0), start = ctx.GetInt("kv_offset", 0), qHeads = Math.Max(1, ctx.GetInt("rows_per_position", 1)), kHeads = Math.Max(1, ctx.GetInt("rows_per_position_k", 1)); float epsilon = ctx.GetFloat("epsilon", 1e-6f), epsilonK = ctx.GetFloat("epsilon_k", epsilon);
        bool few = (RoPEOperator.FactorsStay(ctx, 4) || ctx.InputNames.Length > 4 && ctx.IsInitializer?.Invoke(ctx.InputNames[4]) == true) && ctx.GetInt("interleaved", 0) != 1 && ctx.GetFloat("stretch", 0f) <= 0f;
        if (few && reg.Pictures is { Pictures.Count: > 0 } pictures) { if (pictures.Shift(start, qRows / qHeads) is int moved) start += moved; else few = false; }
        if (few && reg.Normalization.TryNormTurn(q.Data, qWeight.Data, k.Data, kWeight.Data, ctx.Outputs[0].Data, ctx.Outputs[1].Data, kRows, new() { C = C, Turned = turned <= 0 ? C : turned, QRows = qRows, QEvery = every, KEvery = C, HeadsQ = qHeads, HeadsK = kHeads, EpsilonQ = epsilon, EpsilonK = epsilonK },
                start, ctx.GetFloat("rope_base", 10000f), ctx.Inputs.Length > 4 && ctx.Inputs[4] is { ElementCount: > 0 } factors ? factors.Data : null, ctx.Inputs.Length > 4 && ctx.InputNames.Length > 4 ? ctx.InputNames[4] : null)) return;
        Tensor a = ctx.Pool.Rent(ctx.Outputs[0].Shape, "normed_q"), b = ctx.Pool.Rent(ctx.Outputs[1].Shape, "normed_k");
        try
        {
            if (pairs) NormFirstHalfOperator.Norm(reg, ctx, q.Data, qWeight.Data, a.Data, qRows, C, epsilon); else reg.Normalization.RMSNorm(q.Data, a.Data, qWeight.Data, qRows, C, epsilon, 1, null);
            reg.Normalization.RMSNorm(k.Data, b.Data, kWeight.Data, kRows, C, epsilonK, 1, null); RoPEPairOperator.Turn(reg, ctx, a, b, 4);
        }
        finally { ctx.Pool.Return(a); ctx.Pool.Return(b); }
    }
}
