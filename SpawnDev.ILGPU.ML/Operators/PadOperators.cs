using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>ONNX Pad: constant, edge, reflect and wrap; the amounts come from an attribute (before opset 11) or an input, for all dimensions or for given axes. Negative amounts cut off.</summary>
public class PadOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "Pad";

    private static long[]? Amounts(Dictionary<string, object> attrs) => attrs.TryGetValue("pads", out var pads) && pads is long[] p ? p : attrs.TryGetValue("paddings", out var old) && old is long[] o ? o : null;

    /// <summary>The amounts for all dimensions (all befores, then all afters) from those for <paramref name="axes"/>, or null when their number does not fit.</summary>
    internal static int[]? Full(int rank, IReadOnlyList<long> pads, IReadOnlyList<long>? axes)
    {
        int n = axes?.Count ?? rank;
        if (pads.Count != 2 * n) return null;
        var full = new int[2 * rank];
        for (int i = 0; i < n; i++)
        {
            int axis = (int)(axes?[i] ?? i); if (axis < 0) axis += rank;
            if (axis < 0 || axis >= rank) return null;
            full[axis] = (int)pads[i]; full[rank + axis] = (int)pads[n + i];
        }
        return full;
    }

    private static int[] Shape(int[] x, int[] pads) => x.Select((d, i) => d + pads[i] + pads[x.Length + i]).ToArray();

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // the compiler hands over amounts it knows; those of an input that only the run knows leave the shape as it is, and the run finds it
        var pads = Amounts(attrs) ?? (attrs.TryGetValue("_resolved_pads", out var resolved) ? resolved as long[] : null);
        return new[] { pads != null && Full(inputs[0].Length, pads, attrs.TryGetValue("_resolved_axes", out var axes) ? axes as long[] : null) is { } full && Shape(inputs[0], full) is var shape && shape.All(d => d >= 0) ? shape : inputs[0] };
    }

    private static bool Has(OnnxOpContext ctx, int input) => ctx.Inputs.Length > input && ctx.Inputs[input]?.ElementCount > 0 && (ctx.InputNames.Length <= input || ctx.InputNames[input] != "");

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        float[]? Of(int input, string name) => Has(ctx, input) ? OperatorInputReader.Require(reg, ctx, input, OpType, name) : null;
        Run(ctx, Of(1, "pads"), Of(2, "constant_value"), Of(3, "axes"));
    }

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        async Task<float[]?> Of(int input, string name) => Has(ctx, input) ? await OperatorInputReader.RequireAsync(reg, ctx, input, OpType, name).ConfigureAwait(false) : null;
        Run(ctx, await Of(1, "pads").ConfigureAwait(false), await Of(2, "constant_value").ConfigureAwait(false), await Of(3, "axes").ConfigureAwait(false));
    }

    private void Run(OnnxOpContext ctx, float[]? amounts, float[]? constant, float[]? axes)
    {
        var x = ctx.Inputs[0]; int rank = x.Shape.Length;
        static long[]? Whole(float[]? values) => values == null ? null : Array.ConvertAll(values, v => (long)MathF.Round(v));
        var given = Amounts(ctx.Attributes) ?? Whole(amounts) ?? new long[2 * rank];
        var pads = Full(rank, given, Whole(axes)) ?? throw new InvalidOperationException($"Pad: {given.Length} amounts for {axes?.Length ?? rank} dimensions of [{string.Join(",", x.Shape)}]");
        OutputShape.Set(ctx, 0, Shape(x.Shape, pads));
        string mode = ctx.GetString("mode", "constant");
        reg.Pad.Forward(x.Data, ctx.Outputs[0].Data, x.Shape, pads, mode switch { "constant" => 0, "edge" => 1, "reflect" => 2, "wrap" => 3, "symmetric" => 4 /* TensorFlow's */, _ => throw new NotSupportedException($"Pad: mode '{mode}'") },
            constant is { Length: > 0 } ? constant[0] : ctx.GetFloat("value", 0f));
    }
}
