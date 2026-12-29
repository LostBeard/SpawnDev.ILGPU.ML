using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Qwen4, Qwen3.5 and Qwen3-VL (clip.projector_type = qwen3vl_merger): one row per 32 x 32 pixels, for the places of a picture's &lt;|image_pad|&gt; tokens. Qwen3-VL's gives rows for the first blocks of the language model too. See Plans/qwen4-vision-2026-12-22.md.
/// </summary>
public sealed class Qwen3VisionEncoder : GgufVisionEncoder
{
    private readonly int _side;
    internal override int Levels { get; }

    internal Qwen3VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, merge: 2, width: model.Tensors.First(t => t.Name == "mm.2.bias").Shape[0], mean: .5f, std: .5f)
    {
        int rows = model.Tensors.First(t => t.Name == "v.position_embd.weight").Shape[1]; _side = (int)Math.Round(Math.Sqrt(rows));
        if (_side * _side != rows) throw new InvalidDataException($"v.position_embd.weight has {rows} rows, no square.");
        Levels = 1 + model.Tensors.Count(t => t.Name.StartsWith("v.deepstack.", StringComparison.Ordinal) && t.Name.EndsWith(".norm.weight", StringComparison.Ordinal));
    }

    /// <summary>Loads the tower from an mmproj GGUF. The stream is read during the call only.</summary>
    public static new async Task<Qwen3VisionEncoder> CreateAsync(Accelerator accelerator, Stream mmproj, Action<string, int>? onProgress = null, CancellationToken ct = default)
    {
        var tower = await GgufVisionEncoder.CreateAsync(accelerator, mmproj, onProgress, ct).ConfigureAwait(false); if (tower is Qwen3VisionEncoder qwen) return qwen;
        tower.Dispose(); throw new NotSupportedException("not a vision tower of Qwen4, Qwen3.5 or Qwen3-VL: GgufVisionEncoder.CreateAsync loads it");
    }

    internal override (string[] Before, string[] Behind, int? Inside) Marks => (Array.Empty<string>(), Array.Empty<string>(), null);
    private protected override (double Base, bool ColumnFirst, int First) Rotary => (10000.0, false, 0);

    /// <summary>The graph's position inputs for a picture: the four rows of the position table around each patch, in merge order, with their weights.</summary>
    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns) => SquareOfPlaces(places, rows, columns, _side, corners: true);

    /// <summary>The fewest and the most pixels a picture has after <see cref="FitSize(int, int)"/>. Every 1,024 are one token. The original allows 65,536 to 16,777,216, llama.cpp stops at 4,194,304 (4,096 tokens), as here.</summary>
    public long MinPixels { get; set; } = 65_536;
    /// <inheritdoc cref="MinPixels"/>
    public long MaxPixels { get; set; } = 4_194_304;
    /// <summary><see cref="MaxPixels"/> as rows of <see cref="GgufVisionEncoder.Block"/> x <see cref="GgufVisionEncoder.Block"/> pixels.</summary>
    public override int MaxTokens { get => (int)Math.Min(int.MaxValue, MaxPixels / (Block * Block)); set { MaxPixels = value >= 1 ? (long)value * Block * Block : throw new ArgumentOutOfRangeException(nameof(value)); MinPixels = Math.Min(MinPixels, MaxPixels); } }

    /// <summary>The size a picture is resized to: both sides multiples of <see cref="GgufVisionEncoder.Block"/>, the ratio kept as well as that allows, within <see cref="MinPixels"/> and <see cref="MaxPixels"/>.</summary>
    public override (int Width, int Height) FitSize(int width, int height) => FitSize(width, height, Block, MinPixels, MaxPixels);

    /// <summary>transformers' smart_resize (Qwen2VLImageProcessor), with Python's rounding: a half goes to the even neighbour.</summary>
    public static (int Width, int Height) FitSize(int width, int height, int block, long minPixels, long maxPixels)
    {
        if (width <= 0 || height <= 0) throw new ArgumentException($"a picture of {width} x {height} pixels");
        if (Math.Max(width, height) / (double)Math.Min(width, height) > 200) throw new ArgumentException($"{width} x {height}: one side is more than 200 times the other");
        double w = width, h = height; long fitW = (long)Math.Round(w / block, MidpointRounding.ToEven) * block, fitH = (long)Math.Round(h / block, MidpointRounding.ToEven) * block;      // 0 for a thin side: then it grows below
        if (fitW * fitH > maxPixels)
        {
            double by = Math.Sqrt(h * w / maxPixels); fitH = Math.Max(block, (long)Math.Floor(h / by / block) * block); fitW = Math.Max(block, (long)Math.Floor(w / by / block) * block);
        }
        else if (fitW * fitH < minPixels)
        {
            double by = Math.Sqrt(minPixels / (h * w)); fitH = (long)Math.Ceiling(h * by / block) * block; fitW = (long)Math.Ceiling(w * by / block) * block;
        }
        return ((int)fitW, (int)fitH);
    }
}
