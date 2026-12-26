using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Gemma 4's models that have one (clip.vision.projector_type = gemma4v: E2B, E4B, 26B, 31B): one row per 48 x 48 pixels, the mean of nine patches. A picture is always brought to the largest size that gives no more than
/// <see cref="MaxTokens"/> rows, small ones too, as in the original (transformers, Gemma4ImageProcessor). The 12B model's file has no tower (gemma4uv): <see cref="Gemma4MultimodalPipeline"/>.
/// </summary>
public sealed class Gemma4VisionEncoder : GgufVisionEncoder
{
    private readonly int _places;
    private int _maxTokens = 280;

    internal Gemma4VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, GGUFGraphBuilder.Gemma4Merge(model), width: model.Tensors.First(t => t.Name == "mm.input_projection.weight").Shape[1], mean: 0f, std: 1f) =>
        _places = model.Tensors.First(t => t.Name == "v.position_embd.weight").Shape[1];

    /// <summary>The most rows of one picture. The model was trained with 70, 140, 280, 560 and 1,120; more show more of small print and take longer.</summary>
    public override int MaxTokens { get => _maxTokens; set => _maxTokens = value is >= 1 and <= 1120 ? value : throw new ArgumentOutOfRangeException(nameof(value), $"{value} rows for a picture: 70, 140, 280, 560 or 1120"); }

    internal override (string Pad, string? Before, string? Behind, int? Inside) Marks => ("<|image|>", "<|image>", "<image|>", 0);        // 0: the per-layer embeddings of E2B and E4B take the pad token's row in a picture's places
    private protected override (double Base, bool ColumnFirst) Rotary => (100.0, true);
    private protected override float Level(float normalised) => 2f * (normalised - .5f);

    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int tokenRows, int tokenColumns)
    {
        int n = _merge * _merge * tokenRows * tokenColumns; var column = new float[n]; var row = new float[n];
        if (_merge * Math.Max(tokenRows, tokenColumns) > _places) throw new ArgumentException($"{tokenColumns} x {tokenRows} rows of a picture: the tower knows {_places} places a side");
        for (int p = 0; p < n; p++) { column[p] = PatchColumn(p, tokenColumns, _merge); row[p] = _places + PatchRow(p, tokenColumns, _merge); }       // two tables, one behind the other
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
