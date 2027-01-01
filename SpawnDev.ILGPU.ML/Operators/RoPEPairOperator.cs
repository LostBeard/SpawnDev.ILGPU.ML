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
    public void Execute(OnnxOpContext ctx)
    {
        Tensor q = ctx.Inputs[0], k = ctx.Inputs[1]; int width = q.Shape[^1], qRows = q.ElementCount / width, kRows = k.ElementCount / width; if (k.Shape[^1] != width) throw new InvalidOperationException($"RoPEPair: heads of {width} and {k.Shape[^1]}");
        int turned = ctx.GetInt("rotary_dim", 0), offset = ctx.GetInt("kv_offset", 0), qHeads = ctx.GetInt("rows_per_position", 1), kHeads = ctx.GetInt("rows_per_position_k", 1); if (turned <= 0) turned = width;
        bool neighbours = ctx.GetInt("interleaved", 0) == 1; float ropeBase = ctx.GetFloat("rope_base", 10000f); var factors = ctx.Inputs.Length > 2 && ctx.Inputs[2] is { ElementCount: > 0 } given ? given.Data : (global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense>?)null;
        float stretch = ctx.GetFloat("stretch", 0f); int every = Math.Max(1, ctx.GetInt("stretch_every", 1));
        if (reg.Pictures is { Pictures.Count: > 0 } pictures)
        {
            int count = qRows / qHeads;
            if (pictures.Shift(offset, count) is int moved) offset += moved;
            else
            {
                if (factors != null || stretch > 0f) throw new NotSupportedException("RoPE: pictures together with frequency factors");
                var table = pictures.Table(offset, count, turned, ropeBase);
                reg.RoPE.ApplyTable(q.Data, ctx.Outputs[0].Data, table, qRows, width, turned, neighbours, qHeads); reg.RoPE.ApplyTable(k.Data, ctx.Outputs[1].Data, table, kRows, width, turned, neighbours, kHeads); return;
            }
        }
        if (reg.RoPE.TurnPair(q.Data, k.Data, ctx.Outputs[0].Data, ctx.Outputs[1].Data, qRows, kRows, width, offset, ropeBase, turned, neighbours, qHeads, kHeads, factors, stretch, every, RoPEOperator.FactorsStay(ctx, 2))) return;
        reg.RoPE.Stretch(ctx.Outputs[0].Data, qRows, width, offset, qHeads, stretch, every); reg.RoPE.Stretch(ctx.Outputs[1].Data, kRows, width, offset, kHeads, stretch, every);
    }
}
