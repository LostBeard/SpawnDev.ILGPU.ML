using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// Pictures for Gemma 4: one row per 48 x 48 pixels. E2B, E4B, 26B and 31B have a vision tower (clip.vision.projector_type = gemma4v) and a row is the mean of nine patches; the 12B has none (gemma4uv), its rows are the pixels themselves through one
/// matrix. A picture is always brought to the largest size that gives no more than <see cref="MaxTokens"/> rows, small ones too, as in the original (transformers, Gemma4ImageProcessor).
/// </summary>
public sealed class Gemma4VisionEncoder : GgufVisionEncoder
{
    private readonly int _places;
    private readonly bool _tower;
    private int _maxTokens = 280;

    internal Gemma4VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, HasTower(model) ? GGUFGraphBuilder.Gemma4Merge(model) : 1, width: model.Tensors.First(t => t.Name == "mm.input_projection.weight").Shape[1], mean: 0f, std: 1f,
            patch: HasTower(model) ? null : (int)model.GetMetadataInt("clip.vision.patch_size") * GGUFGraphBuilder.Gemma4Merge(model), headDim: HasTower(model) ? null : 0)
    {
        _places = model.Tensors.First(t => t.Name == "v.position_embd.weight").Shape[1]; _tower = HasTower(model);
    }
    private static bool HasTower(GGUFModel model) => GGUFGraphBuilder.VisionProjector(model) == "gemma4v";

    /// <summary>The most rows of one picture. The model was trained with 70, 140, 280, 560 and 1,120; more show more of small print and take longer.</summary>
    public override int MaxTokens { get => _maxTokens; set => _maxTokens = value is >= 1 and <= 1120 ? value : throw new ArgumentOutOfRangeException(nameof(value), $"{value} rows for a picture: 70, 140, 280, 560 or 1120"); }

    internal override (string[] Before, string[] Behind, int? Inside) Marks => (new[] { "<|image>" }, new[] { "<image|>" }, 0);        // 0: the per-layer embeddings of E2B and E4B take the pad token's row in a picture's places
    private protected override (double Base, bool ColumnFirst, int First) Rotary => (100.0, true, 0);
    private protected override float Level(float normalised) => _tower ? 2f * (normalised - .5f) : normalised;

    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns)
    {
        int n = places.Length; var column = new float[n]; var row = new float[n];
        if (Math.Max(rows, columns) > _places) throw new ArgumentException($"a picture of {columns} x {rows} patches: the tower knows {_places} places a side");
        for (int p = 0; p < n; p++) { column[p] = places[p] % columns; row[p] = _places + places[p] / columns; }       // two tables, one behind the other
        yield return (GGUFGraphBuilder.VisionPosition + 0, column, new[] { 1, n }); yield return (GGUFGraphBuilder.VisionPosition + 1, row, new[] { 1, n });
    }

    /// <inheritdoc/>
    public override (int Width, int Height) FitSize(int width, int height) => FitSize(width, height, Block, MaxTokens);

    /// <summary>transformers' get_aspect_ratio_preserving_size: the largest sides that are multiples of <paramref name="block"/> and give no more than <paramref name="maxTokens"/> blocks.</summary>
    public static (int Width, int Height) FitSize(int width, int height, int block, int maxTokens)
    {
        if (width <= 0 || height <= 0) throw new ArgumentException($"a picture of {width} x {height} pixels");
        double factor = Math.Sqrt((double)maxTokens * block * block / ((double)height * width)); long rows = (long)Math.Floor(factor * height / block), columns = (long)Math.Floor(factor * width / block);
        if (rows == 0 && columns == 0) throw new ArgumentException($"{width} x {height} pixels do not give one block of {block} with {maxTokens} rows at most");
        if (rows == 0) { rows = 1; columns = Math.Min(width / height, maxTokens); } else if (columns == 0) { columns = 1; rows = Math.Min(height / width, maxTokens); }
        return checked(((int)columns * block, (int)rows * block));
    }
}
