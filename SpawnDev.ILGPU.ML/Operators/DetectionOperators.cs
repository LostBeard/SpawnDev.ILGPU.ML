using ILGPU;
using ILGPU.Runtime;
namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX NonMaxSuppression: per image and class the best boxes, without those that overlap a better one too much. Each choice depends on the ones before it, so boxes and scores are read back and
/// compared on the host.
/// </summary>
public class NonMaxSuppressionOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "NonMaxSuppression";
    /// <inheritdoc/>
    public bool DispatchDependsOnData => true;
    /// <summary>[boxes chosen, 3]; their number is only known when the operator has run.</summary>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { 200, 3 } };

    private static readonly string[] Names = { "boxes", "scores", "max_output_boxes_per_class", "iou_threshold", "score_threshold" };
    private static bool Has(OnnxOpContext ctx, int input) => ctx.Inputs.Length > input && ctx.Inputs[input]?.ElementCount > 0 && (ctx.InputNames.Length <= input || ctx.InputNames[input] != "");

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var values = new float[]?[Names.Length];
        for (int i = 0; i < values.Length; i++) if (Has(ctx, i)) values[i] = OperatorInputReader.Require(reg, ctx, i, OpType, Names[i]);
        Run(ctx, values);
    }

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        var values = new float[]?[Names.Length];
        for (int i = 0; i < values.Length; i++) if (Has(ctx, i)) values[i] = await OperatorInputReader.RequireAsync(reg, ctx, i, OpType, Names[i]).ConfigureAwait(false);
        Run(ctx, values);
    }

    private static void Run(OnnxOpContext ctx, float[]?[] values)
    {
        int[] b = ctx.Inputs[0].Shape, s = ctx.Inputs[1].Shape;
        if (b.Length != 3 || b[2] != 4 || s.Length != 3 || s[0] != b[0] || s[2] != b[1])
            throw new InvalidOperationException($"NonMaxSuppression: boxes [{string.Join(",", b)}] with scores [{string.Join(",", s)}]; they are [images, boxes, 4] and [images, classes, boxes]");
        // without a number of boxes there is no output: that is ONNX's default
        var chosen = values[0] == null || values[1] == null || values[2] is not { Length: > 0 } most ? new List<float>()
            : Choose(values[0]!, values[1]!, b[0], s[1], b[1], (long)most[0], values[3] is { Length: > 0 } iou ? iou[0] : 0f, values[4] is { Length: > 0 } score ? score[0] : null, ctx.GetInt("center_point_box", 0) != 0);
        OutputShape.Set(ctx, 0, new[] { chosen.Count / 3, 3 });
        if (chosen.Count > 0) ctx.Outputs[0].Data.SubView(0, chosen.Count).CopyFromCPU(chosen.ToArray());
    }

    /// <summary>(image, class, box) of every chosen box, the best first. <paramref name="centers"/>: a box is (x, y of its centre, width, height), else two opposite corners (y, x, y, x).</summary>
    internal static List<float> Choose(float[] boxes, float[] scores, int images, int classes, int count, long most, float iou, float? score, bool centers)
    {
        var chosen = new List<float>();
        // the corners in order, and the area
        var box = new (float Y1, float X1, float Y2, float X2, float Area)[count];
        for (int image = 0; image < images; image++)
        {
            for (int i = 0; i < count; i++)
            {
                int at = (image * count + i) * 4;
                float y1, x1, y2, x2;
                if (centers) (x1, y1, x2, y2) = (boxes[at] - boxes[at + 2] / 2, boxes[at + 1] - boxes[at + 3] / 2, boxes[at] + boxes[at + 2] / 2, boxes[at + 1] + boxes[at + 3] / 2);
                else (y1, x1, y2, x2) = (MathF.Min(boxes[at], boxes[at + 2]), MathF.Min(boxes[at + 1], boxes[at + 3]), MathF.Max(boxes[at], boxes[at + 2]), MathF.Max(boxes[at + 1], boxes[at + 3]));
                box[i] = (y1, x1, y2, x2, (y2 - y1) * (x2 - x1));
            }
            for (int c = 0; c < classes; c++)
            {
                int from = (image * classes + c) * count;
                var kept = new List<int>();
                foreach (int i in Enumerable.Range(0, count).Where(i => score == null || scores[from + i] > score).OrderByDescending(i => scores[from + i]))     // of equal ones the first
                {
                    if (kept.Count >= most) break;
                    if (kept.Any(k => Overlap(box[k], box[i]) > iou)) continue;
                    kept.Add(i); chosen.Add(image); chosen.Add(c); chosen.Add(i);
                }
            }
        }
        return chosen;
    }

    private static float Overlap((float Y1, float X1, float Y2, float X2, float Area) a, (float Y1, float X1, float Y2, float X2, float Area) b)
    {
        float high = MathF.Min(a.Y2, b.Y2) - MathF.Max(a.Y1, b.Y1), wide = MathF.Min(a.X2, b.X2) - MathF.Max(a.X1, b.X1);
        if (high <= 0 || wide <= 0 || a.Area <= 0 || b.Area <= 0) return float.NegativeInfinity;       // they do not touch
        return high * wide / (a.Area + b.Area - high * wide);
    }
}
