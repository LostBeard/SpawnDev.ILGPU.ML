using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Qwen4 and Qwen3.5 (clip.projector_type = qwen3vl_merger): one row per 32 x 32 pixels, for the places of a picture's &lt;|image_pad|&gt; tokens. See Plans/qwen4-vision-2026-12-22.md.
/// </summary>
public sealed class Qwen3VisionEncoder : GgufVisionEncoder
{
    private readonly int _side;

    internal Qwen3VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model)
        : base(session, accelerator, model, merge: 2, width: model.Tensors.First(t => t.Name == "mm.2.bias").Shape[0], mean: .5f, std: .5f)
    {
        int rows = model.Tensors.First(t => t.Name == "v.position_embd.weight").Shape[1]; _side = (int)Math.Round(Math.Sqrt(rows));
        if (_side * _side != rows) throw new InvalidDataException($"v.position_embd.weight has {rows} rows, no square.");
    }

    /// <summary>Loads the tower from an mmproj GGUF. The stream is read during the call only.</summary>
    public static new async Task<Qwen3VisionEncoder> CreateAsync(Accelerator accelerator, Stream mmproj, Action<string, int>? onProgress = null, CancellationToken ct = default)
    {
        var tower = await GgufVisionEncoder.CreateAsync(accelerator, mmproj, onProgress, ct).ConfigureAwait(false); if (tower is Qwen3VisionEncoder qwen) return qwen;
        tower.Dispose(); throw new NotSupportedException("not a vision tower of Qwen4 or Qwen3.5: GgufVisionEncoder.CreateAsync loads it");
    }

    internal override (string Pad, string? Before, string? Behind, int? Inside) Marks => ("<|image_pad|>", null, null, null);
    private protected override (double Base, bool ColumnFirst) Rotary => (10000.0, false);

    /// <summary>The graph's position inputs for a picture: the four rows of the position table around each patch, in merge order, with their weights.</summary>
    private protected override IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int tokenRows, int tokenColumns)
    {
        int rows = 2 * tokenRows, columns = 2 * tokenColumns, n = rows * columns, p = 0; var position = new float[4][]; var weight = new float[4][];
        for (int i = 0; i < 4; i++) { position[i] = new float[n]; weight[i] = new float[n]; }
        // where a row or column of patches lies in the table, corner on corner
        (int Low, int High, float Part) Between(int at, int count)
        {
            float s = count > 1 ? at * ((_side - 1) / (float)(count - 1)) : 0f; int low = Math.Min((int)s, _side - 1);
            return (low, Math.Min(low + 1, _side - 1), s - low);
        }
        for (int tr = 0; tr < tokenRows; tr++) for (int tc = 0; tc < tokenColumns; tc++) for (int dr = 0; dr < 2; dr++) for (int dc = 0; dc < 2; dc++, p++)
        {
            var (r0, r1, fr) = Between(2 * tr + dr, rows); var (c0, c1, fc) = Between(2 * tc + dc, columns);
            position[0][p] = r0 * _side + c0; weight[0][p] = (1 - fr) * (1 - fc); position[1][p] = r1 * _side + c0; weight[1][p] = fr * (1 - fc);
            position[2][p] = r0 * _side + c1; weight[2][p] = (1 - fr) * fc; position[3][p] = r1 * _side + c1; weight[3][p] = fr * fc;
        }
        for (int i = 0; i < 4; i++)
        {
            yield return (GGUFGraphBuilder.VisionPosition + i, position[i], new[] { 1, n });
            yield return (GGUFGraphBuilder.VisionPositionWeight + i, weight[i], new[] { 1, n, 1 });
        }
    }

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
