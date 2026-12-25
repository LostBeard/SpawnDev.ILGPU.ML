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
    /// <summary>[boxes chosen, 3]; their number is only known when the operator has run. With the attribute <c>soft_nms_sigma</c>, which is not ONNX's, their scores come second.</summary>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => attrs.ContainsKey("soft_nms_sigma") ? new[] { new[] { 200, 3 }, new[] { 200 } } : new[] { new[] { 200, 3 } };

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
        if (ctx.Attributes.ContainsKey("soft_nms_sigma")) { Lowering(ctx, values, b, s); return; }
        // without a number of boxes there is no output: that is ONNX's default
        var chosen = values[0] == null || values[1] == null || values[2] is not { Length: > 0 } most ? new List<float>()
            : Choose(values[0]!, values[1]!, b[0], s[1], b[1], (long)most[0], values[3] is { Length: > 0 } iou ? iou[0] : 0f, values[4] is { Length: > 0 } score ? score[0] : null, ctx.GetInt("center_point_box", 0) != 0);
        OutputShape.Set(ctx, 0, new[] { chosen.Count / 3, 3 });
        if (chosen.Count > 0) ctx.Outputs[0].Data.SubView(0, chosen.Count).CopyFromCPU(chosen.ToArray());
    }

    /// <summary>
    /// As TensorFlow does it: a box goes when it overlaps a chosen one by the limit or more, and with a sigma above 0 the score of one that overlaps less goes down by exp(-overlap² / 2 sigma). A box whose score went down
    /// waits until it is the best again.
    /// </summary>
    private static void Lowering(OnnxOpContext ctx, float[]?[] values, int[] b, int[] s)
    {
        float[] boxes = values[0] ?? Array.Empty<float>(), scores = values[1] ?? Array.Empty<float>(); long most = values[2] is { Length: > 0 } m ? (long)m[0] : 0; float iou = values[3] is { Length: > 0 } i ? i[0] : 0, low = values[4] is { Length: > 0 } l ? l[0] : float.NegativeInfinity;
        float sigma = ctx.GetFloat("soft_nms_sigma", 0), scale = sigma > 0 ? -0.5f / sigma : 0; var chosen = new List<float>(); var final = new List<float>(); int count = b[1];
        for (int image = 0; image < b[0]; image++)
        {
            var box = new (float Y1, float X1, float Y2, float X2, float Area)[count];
            for (int k = 0; k < count; k++) { var c = boxes.AsSpan((image * count + k) * 4, 4); float y1 = MathF.Min(c[0], c[2]), x1 = MathF.Min(c[1], c[3]), y2 = MathF.Max(c[0], c[2]), x2 = MathF.Max(c[1], c[3]); box[k] = (y1, x1, y2, x2, (y2 - y1) * (x2 - x1)); }
            for (int kind = 0; kind < s[1]; kind++)
            {
                int from = (image * s[1] + kind) * count; var kept = new List<int>(); var waiting = new PriorityQueue<(int Box, float Score, int Seen), (float, int)>();      // the best first, of equal ones the first in the list
                for (int k = 0; k < count; k++) if (scores[from + k] > low) waiting.Enqueue((k, scores[from + k], 0), (-scores[from + k], k));
                while (kept.Count < most && waiting.TryDequeue(out var next, out _))
                {
                    float score = next.Score; bool gone = false;
                    for (int k = kept.Count - 1; k >= next.Seen && score > low; k--) { float over = MathF.Max(0, Overlap(box[kept[k]], box[next.Box])); if (over >= iou) { gone = true; break; } if (sigma > 0) score *= MathF.Exp(scale * over * over); }
                    if (gone || !(score > low)) continue;
                    if (score == next.Score) { kept.Add(next.Box); chosen.Add(image); chosen.Add(kind); chosen.Add(next.Box); final.Add(score); } else waiting.Enqueue((next.Box, score, kept.Count), (-score, next.Box));
                }
            }
        }
        OutputShape.Set(ctx, 0, new[] { final.Count, 3 }); if (ctx.Wants(1)) OutputShape.Set(ctx, 1, new[] { final.Count }); if (final.Count == 0) return;
        ctx.Outputs[0].Data.SubView(0, chosen.Count).CopyFromCPU(chosen.ToArray()); if (ctx.Wants(1)) ctx.Outputs[1].Data.SubView(0, final.Count).CopyFromCPU(final.ToArray());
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
