using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Qwen2.5-VL (clip.projector_type = qwen2.5vl_merger): one row per 28 x 28 pixels. A picture is resized as for the later ones (<see cref="Qwen3VisionEncoder"/>), with other limits. Most blocks see windows of 112 x 112 pixels.
/// </summary>
public sealed class Qwen25VisionEncoder : GgufVisionEncoder
{
    internal Qwen25VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, (int)model.GetMetadataInt("clip.vision.spatial_merge_size", 2), width: model.Tensors.First(t => t.Name == "mm.2.weight").Shape[1], mean: .5f, std: .5f)
    {
        MinPixels = 4L * Block * Block; MaxPixels = 4096L * Block * Block;
    }

    internal override (string[] Before, string[] Behind, int? Inside) Marks => (Array.Empty<string>(), Array.Empty<string>(), null);
    private protected override (double Base, bool ColumnFirst, int First) Rotary => (10000.0, false, 0);
    private protected override int[] Places(int rows, int columns) => PictureWindows.Places(rows, columns, GGUFGraphBuilder.Qwen25Window);
    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns) => new[] { OrderOfSquares(places, rows, columns) };

    /// <summary>The fewest and the most pixels a picture has after <see cref="FitSize(int, int)"/>: 4 to 4,096 rows. The original allows 16,384 rows.</summary>
    public long MinPixels { get; set; }
    /// <inheritdoc cref="MinPixels"/>
    public long MaxPixels { get; set; }
    /// <summary><see cref="MaxPixels"/> as rows of <see cref="GgufVisionEncoder.Block"/> x <see cref="GgufVisionEncoder.Block"/> pixels.</summary>
    public override int MaxTokens { get => (int)Math.Min(int.MaxValue, MaxPixels / (Block * Block)); set { MaxPixels = value >= 1 ? (long)value * Block * Block : throw new ArgumentOutOfRangeException(nameof(value)); MinPixels = Math.Min(MinPixels, MaxPixels); } }

    /// <inheritdoc/>
    public override (int Width, int Height) FitSize(int width, int height) => Qwen3VisionEncoder.FitSize(width, height, Block, MinPixels, MaxPixels);
}
