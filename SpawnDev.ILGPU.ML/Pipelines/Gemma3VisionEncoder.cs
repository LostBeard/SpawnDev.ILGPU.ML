using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Gemma 3 from 4B on (clip.projector_type = gemma3), MedGemma's too. Every picture becomes a square of 896 x 896 pixels, whatever its shape, and gives 256 rows, as in the original (transformers, Gemma3ImageProcessor).
/// </summary>
public sealed class Gemma3VisionEncoder : GgufVisionEncoder
{
    private readonly int _side;

    internal Gemma3VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, (int)model.GetMetadataInt("clip.vision.projector.scale_factor", 4), width: model.Tensors.First(t => t.Name == "mm.input_projection.weight").Shape[0], mean: .5f, std: .5f, headDim: 0)
    {
        _side = GGUFGraphBuilder.Gemma3Side(model); if (_side <= 0 || _side % _merge != 0) throw new InvalidDataException($"vision tower: {_side} patches a side, squares of {_merge}");
    }

    /// <summary>Always 256: the tower takes one size. Another number is refused, a larger limit has no effect.</summary>
    public override int MaxTokens
    {
        get => _side / _merge * (_side / _merge);
        set { if (value < MaxTokens) throw new NotSupportedException($"Gemma 3's pictures have {MaxTokens} rows, never fewer: {value} are too few"); }
    }

    /// <summary>An empty line before and behind a picture, as in the original (transformers, Gemma3Processor). llama.cpp leaves them out: false gives its prompts, for comparisons.</summary>
    public bool EmptyLines { get; set; } = true;

    internal override (string[] Before, string[] Behind, int? Inside) Marks => EmptyLines ? (new[] { "\n\n", "<start_of_image>" }, new[] { "<end_of_image>", "\n\n" }, 0) : (new[] { "<start_of_image>" }, new[] { "<end_of_image>" }, 0);
    private protected override (double Base, bool ColumnFirst, int First) Rotary => (10000.0, false, 0);      // nothing turns
    private protected override bool Bilinear => true;
    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns) =>
        rows == _side && columns == _side ? new[] { (GGUFGraphBuilder.VisionPosition + 0, places.Select(p => (float)p).ToArray(), new[] { 1, places.Length }) } : throw new ArgumentException($"{rows} x {columns} patches: Gemma 3's pictures have {_side} x {_side}");

    /// <inheritdoc/>
    public override (int Width, int Height) FitSize(int width, int height) => width > 0 && height > 0 ? (_side * _patch, _side * _patch) : throw new ArgumentException($"a picture of {width} x {height} pixels");
}
