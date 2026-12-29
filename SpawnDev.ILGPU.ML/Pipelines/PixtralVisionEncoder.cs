using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Mistral's models (clip.projector_type = pixtral): Mistral Small 3.1 and 3.2, Ministral 3, Devstral, Pixtral 12B. One row per 28 x 28 pixels (Pixtral 12B: 16 x 16). A picture keeps its size up to 1540 pixels
/// on its longer side (Pixtral 12B: 1024), each side brought up to whole blocks; a larger one is made smaller first, the ratio kept, as in the original (transformers, PixtralImageProcessor). In the prompt a token stands between two lines of a picture.
/// </summary>
public sealed class PixtralVisionEncoder : GgufVisionEncoder
{
    private readonly int _edge, _most;
    private int _maxTokens;

    internal PixtralVisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, GGUFGraphBuilder.PixtralMerge(model), width: model.Tensors.First(t => t.Name == "mm.2.weight").Shape[1], mean: .5f, std: .5f)
    {
        _edge = (int)Math.Clamp(model.GetMetadataInt("clip.vision.preproc_image_size", model.GetMetadataInt("clip.vision.image_size", 1024)), Block, 1 << 14);
        int side = (_edge + Block - 1) / Block; _maxTokens = _most = side * side;
    }

    /// <summary>The most rows of one picture, without the tokens between its lines: 3,025 as in the original, 1540 x 1540 pixels (Pixtral 12B: 4,096). Fewer show less of small print and take much less time: every patch looks at every other one.</summary>
    public override int MaxTokens { get => _maxTokens; set => _maxTokens = value >= 1 && value <= _most ? value : throw new ArgumentOutOfRangeException(nameof(value), $"{value} rows for a picture: 1 to {_most}"); }

    internal override (string[] Before, string[] Behind, int? Inside) Marks => (Array.Empty<string>(), new[] { "[IMG_END]" }, null);
    internal override string? BetweenLines => "[IMG_BREAK]";
    private protected override (double Base, bool ColumnFirst, int First) Rotary => (10000.0, false, 0);
    private protected override bool SharesFrequencies => true;
    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns) => Array.Empty<(string, float[], int[])>();

    /// <inheritdoc/>
    public override (int Width, int Height) FitSize(int width, int height) => FitSize(width, height, Block, _edge, MaxTokens);

    /// <summary>transformers' get_resize_output_image_size, with the longer side a block less until the picture has no more than <paramref name="maxTokens"/> blocks.</summary>
    public static (int Width, int Height) FitSize(int width, int height, int block, int longestEdge, int maxTokens)
    {
        if (width <= 0 || height <= 0) throw new ArgumentException($"a picture of {width} x {height} pixels");
        for (int edge = longestEdge; ; )
        {
            double ratio = Math.Max(height / (double)edge, width / (double)edge); int w = width, h = height;
            if (ratio > 1) (w, h) = (Math.Max(1, (int)Math.Floor(width / ratio)), Math.Max(1, (int)Math.Floor(height / ratio)));
            int columns = (w - 1) / block + 1, rows = (h - 1) / block + 1; if ((long)columns * rows <= maxTokens) return (columns * block, rows * block);
            edge = (Math.Max(columns, rows) - 1) * block;
        }
    }
}
