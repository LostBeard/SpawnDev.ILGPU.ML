namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// The rows of pictures in the places of their tokens (custom op "PictureRows"): in [x], [1, seq, n], the embedded tokens; attrs past_len (the executor sets it in decode mode); out: the same with the rows of
/// <see cref="OperatorRegistry.Pictures"/>. With attr level = n > 0, in is what a block gave, and the pictures' n-th inner rows are added to it. Only in graphs that were built for pictures.
/// </summary>
public sealed class PictureRowsOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "PictureRows";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int width = x.Shape[^1];
        (reg.Pictures ?? throw new InvalidOperationException("PictureRows: the session has no pictures.")).Place(x.Data, ctx.Outputs[0].Data, ctx.GetInt("past_len", 0), x.ElementCount / width, width, ctx.GetInt("level", 0));
    }
}
