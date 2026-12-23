using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>A picture as the language model takes it: one row of its width per token, row by row. Dispose it when no answer needs it any more.</summary>
public sealed class EncodedPicture : IDisposable
{
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _rows;
    internal EncodedPicture(MemoryBuffer1D<float, Stride1D.Dense> rows, int tokenRows, int tokenColumns, string key) { _rows = rows; TokenRows = tokenRows; TokenColumns = tokenColumns; Key = key; }
    /// <summary>The picture's rows and columns of tokens.</summary>
    public int TokenRows { get; }
    /// <inheritdoc cref="TokenRows"/>
    public int TokenColumns { get; }
    /// <summary>The places it takes in the context.</summary>
    public int Tokens => TokenRows * TokenColumns;
    /// <summary>[<see cref="Tokens"/>, the model's width].</summary>
    public ArrayView1D<float, Stride1D.Dense> Rows => _rows.View;
    /// <summary>Tells pictures apart: a hash of the pixels the tower saw and their size. All tokens of all pictures have the same id.</summary>
    internal string Key { get; }
    public void Dispose() => _rows.Dispose();
}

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

    /// <summary>The fewest and the most pixels a picture has after <see cref="FitSize(int, int)"/>. Every 1,024 are one token. The original allows 65,536 to 16,777,216, llama.cpp stops at 4,194,304 (4,096 tokens), as here.</summary>
    public long MinPixels { get; set; } = 65_536;
    /// <inheritdoc cref="MinPixels"/>
    public long MaxPixels { get; set; } = 4_194_304;

    /// <summary>The size a picture is resized to: both sides multiples of <see cref="Block"/>, the ratio kept as well as that allows, within <see cref="MinPixels"/> and <see cref="MaxPixels"/>.</summary>
    public (int Width, int Height) FitSize(int width, int height) => FitSize(width, height, Block, MinPixels, MaxPixels);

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

    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int, int, int>? _resize;

    /// <summary>
    /// An RGB picture in another size, as torchvision's antialiased bicubic filter gives it (a = -0.5; when the picture gets smaller the filter gets wider), across first and then down, each pass rounded to whole levels:
    /// what the original's processor does. The order matters, up to 8 levels at hard edges.
    /// </summary>
    internal async Task<byte[]> ResizeAsync(byte[] rgb, int width, int height, int toWidth, int toHeight)
    {
        if (rgb.Length != 3L * width * height) throw new ArgumentException($"{width} x {height} pixels of RGB are {3L * width * height} bytes, got {rgb.Length}", nameof(rgb));
        if (width == toWidth && height == toHeight) return rgb;
        var packed = new int[width * height]; for (int i = 0, k = 0; i < packed.Length; i++, k += 3) packed[i] = rgb[k] | rgb[k + 1] << 8 | rgb[k + 2] << 16;
        _resize ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int, int, int>(ResizeImpl);
        using var source = _accelerator.Allocate1D(packed); using var wide = _accelerator.Allocate1D<int>(toWidth * height); using var done = _accelerator.Allocate1D<int>(toWidth * toHeight);
        _resize(toWidth * height, source.View, wide.View, toWidth, width, width, 0);
        _resize(toWidth * toHeight, wide.View, done.View, toWidth, toWidth, height, toHeight);
        await _accelerator.SynchronizeAsync().ConfigureAwait(false);
        var o = await done.CopyToHostAsync<int>(0, done.Length).ConfigureAwait(false); var result = new byte[3L * o.Length];
        for (int i = 0, k = 0; i < o.Length; i++, k += 3) { result[k] = (byte)o[i]; result[k + 1] = (byte)(o[i] >> 8); result[k + 2] = (byte)(o[i] >> 16); }
        return result;
    }

    private static float Cubic(float x)
    {
        x = MathF.Abs(x);
        if (x < 1f) return (1.5f * x - 2.5f) * x * x + 1f;
        if (x < 2f) return ((-.5f * x + 2.5f) * x - 4f) * x + 2f;
        return 0f;
    }

    // One pixel of one pass. toHeight 0: along the row, else down the column. from: the pixels there are along that line, stride: the source's row length.
    private static void ResizeImpl(Index1D index, ArrayView1D<int, Stride1D.Dense> source, ArrayView1D<int, Stride1D.Dense> target, int toWidth, int stride, int from, int toHeight)
    {
        int y = index / toWidth, x = index - y * toWidth, at = toHeight == 0 ? x : y, to = toHeight == 0 ? toWidth : toHeight;
        // the middle of the target pixel in the source, as a whole number and the rest: a float of its own loses the rest's last digits in large pictures
        int twice = (2 * at + 1) * from, whole = twice / (2 * to); float rest = (twice - whole * 2 * to) / (2f * to), scale = from > to ? from / (float)to : 1f, support = 2f * scale;
        int low = whole + (int)MathF.Floor(rest - support + .5f), high = whole + (int)MathF.Floor(rest + support + .5f);
        if (low < 0) low = 0;
        if (high > from) high = from;
        float r = 0f, g = 0f, b = 0f, all = 0f;
        for (int i = low; i < high; i++)
        {
            float w = Cubic((i - whole - rest + .5f) / scale); int pixel = source[toHeight == 0 ? y * stride + i : i * stride + x];
            all += w; r += w * (pixel & 255); g += w * ((pixel >> 8) & 255); b += w * ((pixel >> 16) & 255);
        }
        int R = (int)MathF.Floor(r / all + .5f), G = (int)MathF.Floor(g / all + .5f), B = (int)MathF.Floor(b / all + .5f);
        R = R < 0 ? 0 : R > 255 ? 255 : R; G = G < 0 ? 0 : G > 255 ? 255 : G; B = B < 0 ? 0 : B > 255 ? 255 : B;
        target[index] = R | G << 8 | B << 16;
    }

    /// <summary>A picture of any size for the language model: resized to <see cref="FitSize(int, int)"/>, then through the tower. Pixels are RGB, one byte a channel, row by row.</summary>
    public async Task<EncodedPicture> EncodeAsync(byte[] rgb, int width, int height)
    {
        var (w, h) = FitSize(width, height);
        return await EncodeExactAsync(await ResizeAsync(rgb, width, height, w, h).ConfigureAwait(false), w, h).ConfigureAwait(false);
    }

    /// <summary>A picture as it is through the tower; its sides are multiples of <see cref="Block"/>.</summary>
    internal async Task<EncodedPicture> EncodeExactAsync(byte[] rgb, int width, int height)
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
            var outputs = await _session.RunAsync(inputs).ConfigureAwait(false);
            var o = outputs[GGUFGraphBuilder.VisionOutput]; long count = (long)tokenRows * tokenColumns * Width;
            if (o.ElementCount != count) throw new InvalidOperationException($"the tower gave {o.ElementCount} values for {tokenRows} x {tokenColumns} tokens of {Width}");
            var rows = _accelerator.Allocate1D<float>(count);
            rows.View.CopyFrom(o.Data.SubView(0, count));
            await _accelerator.SynchronizeAsync().ConfigureAwait(false);
            _session.ReturnOutputs(outputs);
            return new EncodedPicture(rows, tokenRows, tokenColumns, $"{width}x{height}:{Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(rgb))}");
        }
        finally { foreach (var b in owned) b.Dispose(); }
    }

    public void Dispose() { if (_ownsSession) _session.Dispose(); }
}
