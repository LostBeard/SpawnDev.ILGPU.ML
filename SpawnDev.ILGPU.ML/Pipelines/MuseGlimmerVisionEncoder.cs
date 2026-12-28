using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Muse Glimmer 1.0 and 1.5 (clip.vision.projector_type = muse-glimmer, muse-glimmer-1.5): one row per 28 x 28 pixels. A picture is brought to the whole blocks nearest to its own size, or to the largest that give no more
/// than <see cref="MaxTokens"/> rows, whichever keep its ratio best, as in the original (transformers, MuseGlimmerImageProcessor).
/// </summary>
public sealed class MuseGlimmerVisionEncoder : GgufVisionEncoder
{
    private readonly int _side;
    private readonly bool _byRow;
    private int _maxTokens = 4096;

    internal MuseGlimmerVisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 2), width: model.Tensors.First(t => t.Name == "mm.2.weight").Shape[1], mean: .5f, std: .5f)
    {
        _side = GGUFGraphBuilder.MuseGlimmerSide(model); _byRow = GGUFGraphBuilder.VisionProjector(model) != "muse-glimmer";
    }

    /// <summary>The most rows of one picture: 4,096 as in the original, 1792 x 1792 pixels. Fewer show less of small print and take much less time: every patch looks at every other one in a fourth of the blocks.</summary>
    public override int MaxTokens { get => _maxTokens; set => _maxTokens = value is >= 1 and <= 4096 ? value : throw new ArgumentOutOfRangeException(nameof(value), $"{value} rows for a picture: 1 to 4096"); }

    internal override (string? Before, string? Behind, int? Inside) Marks => ("<|image_start|>", "<|image_end|>", null);
    private protected override (double Base, bool ColumnFirst, int First) Rotary => (10000.0, true, 1);
    private protected override bool Lanczos => true;

    private protected override int[] Places(int rows, int columns) => PictureWindows.Places(rows, columns, _side);

    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns)
    {
        // Version 1.0 lays its learned square over columns x rows and reads it out line by line all the same, as it was trained.
        foreach (var x in _byRow ? SquareOfPlaces(places, rows, columns, _side, corners: false, beyond: false) : SquareOfPlaces(places, columns, rows, _side, corners: false, beyond: false)) yield return x;
        var at = new float[places.Length]; for (int p = 0; p < at.Length; p++) at[places[p]] = p;
        var order = Squares(rows, columns); var next = new float[order.Length]; for (int i = 0; i < next.Length; i++) next[i] = at[order[i]];
        yield return (GGUFGraphBuilder.VisionOrder, next, new[] { rows, columns });
    }

    /// <inheritdoc/>
    public override (int Width, int Height) FitSize(int width, int height) => FitSize(width, height, Block, MaxTokens);

    /// <summary>transformers' smart_resize of this model. Where two sizes keep the ratio equally well (a square picture between two sizes) the larger one is taken, as llama.cpp does; there the original's choice hangs on the order of a set.</summary>
    public static (int Width, int Height) FitSize(int width, int height, int block, int maxTokens)
    {
        if (width <= 0 || height <= 0) throw new ArgumentException($"a picture of {width} x {height} pixels");
        double rows = height / (double)block, columns = width / (double)block, ratio = columns / rows, wanted = height / (double)width, best = double.PositiveInfinity; int bestRows = 0, bestColumns = 0;
        if (rows * columns > maxTokens) { rows = Math.Sqrt(maxTokens / ratio); columns = rows * ratio; }
        foreach (double r in new[] { Math.Floor(rows), Math.Ceiling(rows) }) foreach (double c in new[] { Math.Floor(columns), Math.Ceiling(columns) })
        {
            if (r < 1 || c < 1 || r * c > maxTokens) continue; double far = Math.Abs(r / c - wanted);
            if (far < best || far == best && r * c > (double)bestRows * bestColumns) (best, bestRows, bestColumns) = (far, (int)r, (int)c);
        }
        if (bestRows == 0) (bestRows, bestColumns) = ((int)Math.Clamp(Math.Round(rows), 1, maxTokens), (int)Math.Clamp(Math.Round(columns), 1, maxTokens));       // a very thin one
        return (bestColumns * block, bestRows * block);
    }
}
