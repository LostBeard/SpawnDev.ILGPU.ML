using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// HeadLinear: every attention head has a matrix of its own (DeepSeek 2's latent attention). in: [x, w], x [1, tokens, heads, K] and w = the heads' matrices [N][K] behind one another (GGUF's order [K, N, heads]), quantized or fp32;
/// out [1, tokens, heads, N]: out[t, h, :] = W_h x[t, h, :]. attrs: heads, out = N.
/// A few tokens run as one launch (<see cref="FusedDequantMatMul.ExpertsDown"/>, a head being a token with one expert); more of them bring each head's rows together and run a product for each head.
/// </summary>
public sealed class HeadLinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <summary>The most tokens that run as one launch.</summary>
    public static int FewTokens { get; set; } = 8;

    /// <summary>How the last product ran: "one-launch" or "per-head".</summary>
    internal string LastRoute { get; private set; } = "";

    public string OpType => "HeadLinear";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var shape = (int[])inputs[0].Clone(); shape[^1] = Convert.ToInt32(attrs["out"]); return new[] { shape };
    }

    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int heads = ctx.GetInt("heads"), N = ctx.GetInt("out"), K = x.Shape[^1]; string name = ctx.InputNames[1]; long each = (long)K * N;
        if (heads <= 0 || N <= 0 || x.Shape[^2] != heads) throw new InvalidOperationException($"HeadLinear: rows [{string.Join(",", x.Shape)}] for {heads} heads with {N} values");
        int tokens = x.ElementCount / (heads * K), rows = tokens * heads; var output = ctx.Outputs[0].Data.SubView(0, (long)rows * N); var input = x.Data.SubView(0, (long)rows * K);

        ArrayView1D<byte, Stride1D.Dense> packed = default; bool quantized = ctx.QuantizedWeights?.TryGetValue(name, out packed) == true; GGMLType type = default; long bytes = 0;
        if (quantized)
        {
            var types = reg.QuantizedWeightTypes ?? ctx.Registry?.QuantizedWeightTypes;
            if (types == null || !types.TryGetValue(name, out type)) throw new InvalidOperationException($"HeadLinear: no type is known for '{name}'");
            bytes = GGMLTypes.TypeSize(type, each); if (packed.Length < heads * bytes) throw new InvalidOperationException($"HeadLinear: '{name}' has {packed.Length} bytes for {heads} matrices of {bytes}");
            if (tokens <= FewTokens && bytes % FusedDequantMatMul.ExpertUnit == 0 && reg.FusedDequant.SupportsExpertsDown(type, K, N) && Aligned(input) && Aligned(packed))
            {
                var plan = new int[FusedDequantMatMul.ExpertDownPlanInts * rows];
                for (int r = 0; r < rows; r++) { plan[r] = checked((int)(r % heads * bytes / FusedDequantMatMul.ExpertUnit)); plan[rows + r] = BitConverter.SingleToInt32Bits(1f); plan[2 * rows + r] = r; }
                reg.FusedDequant.ExpertsDown(input, packed, reg.IntParamsView(plan), output, rows, 1, K, N, type); LastRoute = "one-launch"; return;
            }
        }
        else if (ctx.Inputs[1].ElementCount != heads * each) throw new InvalidOperationException($"HeadLinear: '{name}' has {ctx.Inputs[1].ElementCount} values for {heads} matrices of {N} x {K}");

        LastRoute = "per-head"; bool turn = tokens > 1;        // one token's rows are in the heads' order already
        var ins = turn ? ctx.Pool.Rent(new[] { heads, tokens, K }, "_heads_in") : null; var outs = turn ? ctx.Pool.Rent(new[] { heads, tokens, N }, "_heads_out") : null; Tensor? matrix = null;
        if (turn) reg.Transpose.Transpose(input, ins!.Data, new[] { tokens, heads, K }, new[] { 1, 0, 2 });
        var from = turn ? ins!.Data : input; var to = turn ? outs!.Data : output;
        for (int h = 0; h < heads; h++)
        {
            var a = from.SubView((long)h * tokens * K, (long)tokens * K); var o = to.SubView((long)h * tokens * N, (long)tokens * N);
            if (quantized) { reg.FusedDequant.Forward(a, packed.SubView(h * bytes, bytes), o, tokens, K, N, type); continue; }
            var w = ctx.Inputs[1].Data.SubView(h * each, each);
            if (reg.FusedDequant.TryF32Rows(a, w, o, tokens, K, N)) continue;
            matrix ??= ctx.Pool.Rent(new[] { K, N }, "_head_matrix");
            reg.Transpose.Transpose(w, matrix.Data, new[] { N, K }, new[] { 1, 0 }); reg.MatMul.MatMul(a, matrix.Data, o, tokens, K, N);
        }
        if (turn) { reg.Transpose.Transpose(outs!.Data.SubView(0, (long)rows * N), output, new[] { heads, tokens, N }, new[] { 1, 0, 2 }); ctx.Pool.Return(ins!); ctx.Pool.Return(outs); }
        if (matrix != null) ctx.Pool.Return(matrix);
    }

    private static bool Aligned<T>(ArrayView1D<T, Stride1D.Dense> view) where T : unmanaged => (((IContiguousArrayView)view.BaseView).IndexInBytes & 15) == 0;
}
