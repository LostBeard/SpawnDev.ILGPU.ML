using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Gemma 4's per-layer gate, made by <see cref="GGUF.StepFusion"/>: inputs (x [.., K], w [K, N], table [.., T]), output gelu(x w) * table[.., start .. start + N]. Attributes: start, approximate ("tanh" or "none").
/// One launch for a token's row (<see cref="Kernels.DenseRows.TryRunGated"/>); the three steps for several rows, with the same bits.
/// </summary>
public class DenseGateOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "DenseGate";
    private Kernels.DenseRows? _rows;
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) { var o = (int[])inputs[0].Clone(); o[^1] = inputs[1][^1]; return new[] { o }; }
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], w = ctx.Inputs[1], table = ctx.Inputs[2]; int K = w.Shape[0], N = w.Shape[1], rows = x.ElementCount / K, start = ctx.GetInt("start", 0), wide = table.Shape[^1]; string how = ctx.GetString("approximate", "none");
        if (table.ElementCount != rows * wide || start < 0 || start + N > wide) throw new InvalidOperationException($"DenseGate: values {start} to {start + N} of a table [{string.Join(",", table.Shape)}] for {rows} rows");
        if (rows == 1 && (_rows ??= new Kernels.DenseRows(reg.Accelerator)).TryRunGated(x.Data, w, table.Data.SubView(start, N), ctx.Outputs[0].Data, K, N, how == "tanh")) return;

        var shape = ctx.Outputs[0].Shape; var gate = ctx.Pool.Rent(shape, "_dense_gate"); var up = ctx.Pool.Rent(shape, "_dense_up");
        try
        {
            OnnxOpContext Sub(Tensor[] ins, string[] names, Tensor to, Dictionary<string, object> attributes) => new()
            {
                Inputs = ins, Outputs = new[] { to }, Attributes = attributes, Pool = ctx.Pool, Format = ctx.Format, InputNames = names, ConstantValues = ctx.ConstantValues, IsInputTainted = ctx.IsInputTainted, HostValues = ctx.HostValues,
                QuantizedWeights = ctx.QuantizedWeights, Registry = ctx.Registry, ScopeTensors = ctx.ScopeTensors, IntegerTensorNames = ctx.IntegerTensorNames,
            };
            bool named = ctx.InputNames.Length == 3;
            reg.Resolve("MatMul").Execute(Sub(new[] { x, w }, named ? new[] { ctx.InputNames[0], ctx.InputNames[1] } : new[] { "", "" }, gate, new()));
            reg.Resolve("Slice").Execute(Sub(new[] { table }, new[] { "" }, up, new() { ["starts"] = new long[] { start }, ["ends"] = new long[] { start + N }, ["axes"] = new long[] { table.Shape.Length - 1 }, ["steps"] = new long[] { 1 } }));
            reg.Resolve("GeGLU").Execute(Sub(new[] { gate, up }, new[] { "", "" }, ctx.Outputs[0], new() { ["approximate"] = how }));
        }
        finally { ctx.Pool.Return(gate); ctx.Pool.Return(up); }
    }
}
