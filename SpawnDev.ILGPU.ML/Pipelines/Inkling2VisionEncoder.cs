using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Inkling 2 (clip.vision.projector_type = inkling2v): one row per 40 x 40 pixels. A picture is not resized: it stands in the upper left corner of whole blocks, and what is left of them is a level the model knows as
/// outside, as in the original (transformers, Inkling2ImageProcessor). Only one that would give more than <see cref="MaxTokens"/> rows is made smaller first, the ratio kept.
/// </summary>
public sealed class Inkling2VisionEncoder : GgufVisionEncoder
{
    private readonly int _side;
    private int _maxTokens = 1024;

    internal Inkling2VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 2), width: model.Tensors.First(t => t.Name == "mm.2.weight").Shape[1], mean: .5f, std: .5f) =>
        _side = (int)Math.Round(Math.Sqrt(model.Tensors.First(t => t.Name == "v.position_embd.weight").Shape[1]));

    /// <summary>The most rows of one picture. The original knows no limit; 1,024 rows are 1280 x 1280 pixels.</summary>
    public override int MaxTokens { get => _maxTokens; set => _maxTokens = value is >= 1 and <= 16384 ? value : throw new ArgumentOutOfRangeException(nameof(value), $"{value} rows for a picture: 1 to 16384"); }

    internal override (string[] Before, string[] Behind, int? Inside) Marks => (Array.Empty<string>(), Array.Empty<string>(), null);
    private protected override (double Base, bool ColumnFirst, int First) Rotary => (10000.0, true, 1);     // row 0, column 0 is the class row's place
    private protected override float Outside => -1f;
    private protected override bool ShowsAlpha => true;
    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns) => SquareOfPlaces(places, rows, columns, _side, corners: false);

    /// <inheritdoc/>
    public override (int Width, int Height) FitSize(int width, int height) { var (w, h) = SizeInside(width, height); return ((w + Block - 1) / Block * Block, (h + Block - 1) / Block * Block); }

    private protected override (int Width, int Height) SizeInside(int width, int height) => SizeWithin(width, height, Block, MaxTokens);

    /// <summary>The size of a picture that covers no more than <paramref name="maxTokens"/> blocks: its own, or the largest with its ratio that does.</summary>
    internal static (int Width, int Height) SizeWithin(int width, int height, int block, int maxTokens)
    {
        if (width <= 0 || height <= 0) throw new ArgumentException($"a picture of {width} x {height} pixels");
        long Blocks(int side) => ((long)side + block - 1) / block; if (Blocks(width) * Blocks(height) <= maxTokens) return (width, height);
        double best = 0; for (int columns = 1; columns <= maxTokens; columns++) best = Math.Max(best, Math.Min((double)columns * block / width, (double)(maxTokens / columns) * block / height));
        // the side that fills its blocks may come out a hair above them
        int Side(int side) => Math.Max(1, (int)Math.Floor(side * best + 1e-6)); return (Side(width), Side(height));
    }
}
