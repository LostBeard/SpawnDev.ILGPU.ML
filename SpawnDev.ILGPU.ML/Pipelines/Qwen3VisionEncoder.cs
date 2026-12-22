using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// The vision tower of Qwen3-VL and Qwen4 (an mmproj GGUF, clip.projector_type = qwen3vl_merger): a picture becomes one row of the language model's width per 32 x 32 pixels, for the places of its
/// &lt;|image_pad|&gt; tokens. The graph is <see cref="GGUFGraphBuilder"/>'s; this class makes its inputs on the host (patches in merge order, position rows, rotary table) and runs it. See Plans/qwen4-vision-2026-12-22.md.
/// </summary>
public sealed class Qwen3VisionEncoder : IDisposable
{
    private readonly InferenceSession _session;
    private readonly Accelerator _accelerator;
    private readonly int _patch, _headDim, _side;
    private readonly float[] _mean, _std;
    private readonly bool _ownsSession;

    /// <summary>The pixels per side of one output row: a merge block of 2 x 2 patches. Both sides of a picture are multiples of it.</summary>
    public int Block => 2 * _patch;
    /// <summary>The width of an output row, the language model's.</summary>
    public int Width { get; }

    private Qwen3VisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model, bool ownsSession)
    {
        _session = session; _accelerator = accelerator; _ownsSession = ownsSession;
        _patch = (int)model.GetMetadataInt("clip.vision.patch_size"); _headDim = (int)(model.GetMetadataInt("clip.vision.embedding_length") / model.GetMetadataInt("clip.vision.attention.head_count"));
        int rows = model.Tensors.First(t => t.Name == "v.position_embd.weight").Shape[1]; _side = (int)Math.Round(Math.Sqrt(rows));
        if (_side * _side != rows) throw new InvalidDataException($"v.position_embd.weight has {rows} rows, no square.");
        _mean = model.GetMetadataFloatArray("clip.vision.image_mean") ?? new[] { .5f, .5f, .5f }; _std = model.GetMetadataFloatArray("clip.vision.image_std") ?? new[] { .5f, .5f, .5f };
        Width = model.Tensors.First(t => t.Name == "mm.2.bias").Shape[0];
    }

    /// <summary>Loads the tower from an mmproj GGUF. The stream is read during the call only.</summary>
    public static async Task<Qwen3VisionEncoder> CreateAsync(Accelerator accelerator, Stream mmproj, Action<string, int>? onProgress = null, CancellationToken ct = default)
    {
        mmproj.Seek(0, SeekOrigin.Begin);
        var model = await GGUFParser.ParseHeaderAsync(mmproj, ct).ConfigureAwait(false);
        if (!GGUFGraphBuilder.IsQwen3Vision(model)) throw new NotSupportedException($"not a Qwen3-VL / Qwen4 vision tower: architecture {model.Architecture}, projector {model.GetMetadataString("clip.projector_type") ?? "none"}");
        mmproj.Seek(0, SeekOrigin.Begin);
        var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, mmproj, onProgress, ct, parsedHeader: model).ConfigureAwait(false);
        return new Qwen3VisionEncoder(session, accelerator, model, ownsSession: true);
    }

    /// <summary>The rows and columns of output tokens a picture of this size gives.</summary>
    public (int Rows, int Columns) Tokens(int width, int height)
    {
        if (width <= 0 || height <= 0 || width % Block != 0 || height % Block != 0) throw new ArgumentException($"the sides of a picture are multiples of {Block} here, got {width} x {height}");
        return (height / Block, width / Block);
    }

    /// <summary>The graph's inputs for a picture, on the host: pixels are RGB, one byte a channel, row by row.</summary>
    internal (float[] Patches, float[][] Position, float[][] PositionWeight, float[] Angles) Inputs(ReadOnlySpan<byte> rgb, int width, int height)
    {
        var (tokenRows, tokenColumns) = Tokens(width, height);
        if (rgb.Length != 3L * width * height) throw new ArgumentException($"{width} x {height} pixels of RGB are {3L * width * height} bytes, got {rgb.Length}", nameof(rgb));
        int rows = 2 * tokenRows, columns = 2 * tokenColumns, n = rows * columns, values = 3 * _patch * _patch, half = _headDim / 2, quarter = _headDim / 4;
        var patches = new float[(long)n * values]; var position = new float[4][]; var weight = new float[4][]; var angles = new float[(long)n * _headDim];
        for (int i = 0; i < 4; i++) { position[i] = new float[n]; weight[i] = new float[n]; }
        // a byte's normalised value
        var level = new float[3 * 256];
        for (int c = 0; c < 3; c++) for (int v = 0; v < 256; v++) level[c * 256 + v] = (v / 255f - _mean[c]) / _std[c];
        var inverse = new double[quarter]; for (int i = 0; i < quarter; i++) inverse[i] = Math.Pow(10000.0, -2.0 * i / half);
        // where a row or column of patches lies in the table, corner on corner
        (int Low, int High, float Part) Between(int at, int count)
        {
            float s = count > 1 ? at * ((_side - 1) / (float)(count - 1)) : 0f; int low = Math.Min((int)s, _side - 1);
            return (low, Math.Min(low + 1, _side - 1), s - low);
        }
        int p = 0;
        for (int tr = 0; tr < tokenRows; tr++) for (int tc = 0; tc < tokenColumns; tc++) for (int dr = 0; dr < 2; dr++) for (int dc = 0; dc < 2; dc++, p++)
        {
            int row = 2 * tr + dr, column = 2 * tc + dc, to = p * values;
            for (int c = 0; c < 3; c++) for (int y = 0; y < _patch; y++)
            {
                int from = 3 * ((row * _patch + y) * width + column * _patch) + c;
                for (int x = 0; x < _patch; x++, from += 3) patches[to++] = level[c * 256 + rgb[from]];
            }
            var (r0, r1, fr) = Between(row, rows); var (c0, c1, fc) = Between(column, columns);
            position[0][p] = r0 * _side + c0; weight[0][p] = (1 - fr) * (1 - fc); position[1][p] = r1 * _side + c0; weight[1][p] = fr * (1 - fc);
            position[2][p] = r0 * _side + c1; weight[2][p] = (1 - fr) * fc; position[3][p] = r1 * _side + c1; weight[3][p] = fr * fc;
            // the first half of the pairs turns by the row, the second by the column
            for (int i = 0; i < quarter; i++)
            {
                double a = row * inverse[i], b = column * inverse[i]; int o = p * _headDim;
                angles[o + i] = (float)Math.Cos(a); angles[o + quarter + i] = (float)Math.Cos(b); angles[o + half + i] = (float)Math.Sin(a); angles[o + half + quarter + i] = (float)Math.Sin(b);
            }
        }
        return (patches, position, weight, angles);
    }

    /// <summary>
    /// The picture's rows, [Rows * Columns, <see cref="Width"/>], row by row, in a buffer the caller owns. Pixels are RGB, one byte a channel; the sides are multiples of <see cref="Block"/>.
    /// </summary>
    public async Task<(MemoryBuffer1D<float, Stride1D.Dense> Rows, int TokenRows, int TokenColumns)> EncodeAsync(byte[] rgb, int width, int height)
    {
        var (tokenRows, tokenColumns) = Tokens(width, height);
        var (patches, position, weight, angles) = Inputs(rgb, width, height);
        int n = 4 * tokenRows * tokenColumns; var owned = new List<IDisposable>();
        Tensor Put(float[] data, string name, params int[] shape) { var b = _accelerator.Allocate1D(data); owned.Add(b); return new Tensor(b.View, shape, name); }
        try
        {
            var inputs = new Dictionary<string, Tensor>
            {
                [GGUFGraphBuilder.VisionPatches] = Put(patches, GGUFGraphBuilder.VisionPatches, 1, n, patches.Length / n),
                [GGUFGraphBuilder.VisionAngles] = Put(angles, GGUFGraphBuilder.VisionAngles, n, _headDim),
            };
            for (int i = 0; i < 4; i++)
            {
                inputs[GGUFGraphBuilder.VisionPosition + i] = Put(position[i], GGUFGraphBuilder.VisionPosition + i, 1, n);
                inputs[GGUFGraphBuilder.VisionPositionWeight + i] = Put(weight[i], GGUFGraphBuilder.VisionPositionWeight + i, 1, n, 1);
            }
            var o = (await _session.RunAsync(inputs).ConfigureAwait(false))[GGUFGraphBuilder.VisionOutput]; long count = (long)tokenRows * tokenColumns * Width;
            if (o.ElementCount != count) throw new InvalidOperationException($"the tower gave {o.ElementCount} values for {tokenRows} x {tokenColumns} tokens of {Width}");
            var rows = _accelerator.Allocate1D<float>(count);
            rows.View.CopyFrom(o.Data.SubView(0, count));
            await _accelerator.SynchronizeAsync().ConfigureAwait(false);
            return (rows, tokenRows, tokenColumns);
        }
        finally { foreach (var b in owned) b.Dispose(); }
    }

    public void Dispose() { if (_ownsSession) _session.Dispose(); }
}
