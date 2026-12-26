using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.SpawnJS.JSObjects;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using IV = ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense>;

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
    /// <summary>Tells pictures apart: 128 bits over the pixels the tower saw, made on the device, and their size. All tokens of all pictures have the same id.</summary>
    internal string Key { get; }
    public void Dispose() => _rows.Dispose();
}

/// <summary>
/// The vision tower of a GGUF model, a file of its own (mmproj-*.gguf): a picture becomes rows of the language model's width, for the places of its tokens in a prompt. <see cref="CreateAsync"/> takes the class that fits the file:
/// <see cref="Qwen3VisionEncoder"/> (Qwen4, Qwen3.5), <see cref="Gemma4VisionEncoder"/> (Gemma 4 with a tower of its own: E2B, E4B, 26B, 31B). The graph is <see cref="GGUFGraphBuilder"/>'s; these classes bring a picture to a size the tower takes, make the graph's inputs and
/// run it. The pixels stay on the device from the upload on.
/// </summary>
public abstract class GgufVisionEncoder : IDisposable, IDeviceSized
{
    private readonly InferenceSession _session;
    private protected readonly Accelerator _accelerator;
    private protected readonly int _patch, _merge, _headDim;
    private readonly float[] _mean, _std;

    /// <summary>The pixels per side of one output row: a block of patches that the tower makes one of. Both sides of a picture are multiples of it.</summary>
    public int Block => _merge * _patch;
    /// <summary>The width of an output row, the language model's.</summary>
    public int Width { get; }
    /// <summary>Bytes the tower holds on the device: its weights and what its runs keep. The pictures it gave are their owners'.</summary>
    public long DeviceBytes => _session.DeviceBytes;

    private protected GgufVisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model, int merge, int width, float mean, float std)
    {
        _session = session; _accelerator = accelerator; _merge = merge; Width = width;
        _patch = (int)model.GetMetadataInt("clip.vision.patch_size"); _headDim = (int)(model.GetMetadataInt("clip.vision.embedding_length") / model.GetMetadataInt("clip.vision.attention.head_count"));
        _mean = model.GetMetadataFloatArray("clip.vision.image_mean") ?? new[] { mean, mean, mean }; _std = model.GetMetadataFloatArray("clip.vision.image_std") ?? new[] { std, std, std };
    }

    /// <summary>Loads the tower from an mmproj GGUF. The stream is read during the call only.</summary>
    public static async Task<GgufVisionEncoder> CreateAsync(Accelerator accelerator, Stream mmproj, Action<string, int>? onProgress = null, CancellationToken ct = default)
    {
        mmproj.Seek(0, SeekOrigin.Begin);
        var model = await GGUFParser.ParseHeaderAsync(mmproj, ct).ConfigureAwait(false);
        if (!GGUFGraphBuilder.IsVisionTower(model)) throw new NotSupportedException($"not a vision tower that runs here: architecture {model.Architecture}, projector {GGUFGraphBuilder.VisionProjector(model) ?? "none"}");
        mmproj.Seek(0, SeekOrigin.Begin);
        var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, mmproj, onProgress, ct, parsedHeader: model).ConfigureAwait(false);
        try { return GGUFGraphBuilder.IsQwen3Vision(model) ? new Qwen3VisionEncoder(session, accelerator, model) : new Gemma4VisionEncoder(session, accelerator, model); }
        catch { session.Dispose(); throw; }
    }

    /// <summary>How a picture stands in a prompt: the token the chat template writes for it, which is repeated for each of its rows; the tokens around it that the template leaves out (null: none); and the id that the language model
    /// gets in its places (null: the token's own).</summary>
    internal abstract (string Pad, string? Before, string? Behind, int? Inside) Marks { get; }

    /// <summary>The most rows one picture gives, which are as many tokens of the context: more show more of small print and take longer.</summary>
    public abstract int MaxTokens { get; set; }
    /// <summary>The size a picture is resized to: both sides multiples of <see cref="Block"/>, the ratio kept as well as that allows.</summary>
    public abstract (int Width, int Height) FitSize(int width, int height);

    /// <summary>The graph's position inputs for a picture, by name: a value for each patch, in the patches' order (<see cref="PatchRow"/>), with the shape [1, patches] or [1, patches, 1].</summary>
    private protected abstract IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int tokenRows, int tokenColumns);
    /// <summary>[lines, 2, a quarter of the head]: the rotary cosines and sines of each row or column of patches.</summary>
    private protected float[] Turns(int lines, double turnBase)
    {
        int quarter = _headDim / 4; var turns = new float[lines * 2 * quarter];
        for (int line = 0; line < lines; line++) for (int i = 0; i < quarter; i++)
        {
            double a = line * Math.Pow(turnBase, -2.0 * i / (_headDim / 2)); turns[2 * line * quarter + i] = (float)Math.Cos(a); turns[(2 * line + 1) * quarter + i] = (float)Math.Sin(a);
        }
        return turns;
    }
    /// <summary>The base of the rotary angles, and whether the first half of a head turns by the column (else by the row).</summary>
    private protected abstract (double Base, bool ColumnFirst) Rotary { get; }
    /// <summary>What the tower takes of a level that was normalised with the file's mean and deviation.</summary>
    private protected virtual float Level(float normalised) => normalised;

    /// <summary>The rows and columns of output tokens a picture of this size gives.</summary>
    public (int Rows, int Columns) Tokens(int width, int height)
    {
        if (width <= 0 || height <= 0 || width % Block != 0 || height % Block != 0) throw new ArgumentException($"the sides of a picture are multiples of {Block} here, got {width} x {height}");
        return (height / Block, width / Block);
    }

    /// <summary>[3, 256]: the normalised value of each level of each channel. A table, so that every backend gets the same bits.</summary>
    private float[] Levels()
    {
        var level = new float[3 * 256];
        for (int c = 0; c < 3; c++) for (int v = 0; v < 256; v++) level[c * 256 + v] = Level((v / 255f - _mean[c]) / _std[c]);
        return level;
    }

    private Action<Index1D, IV, FV, FV, int, int, int, int>? _cut;
    private Action<Index1D, FV, FV, int, int, int, int>? _turn;
    private Action<Index1D, IV, IV, int>? _rowPrints, _print;

    // Patch p of the merge order: the merge x merge patches of a token stand together, the tokens row by row.
    private protected static int PatchRow(int p, int tokenColumns, int merge) { int token = p / (merge * merge); return merge * (token / tokenColumns) + (p - token * merge * merge) / merge; }
    private protected static int PatchColumn(int p, int tokenColumns, int merge) { int token = p / (merge * merge); return merge * (token % tokenColumns) + (p - token * merge * merge) % merge; }

    // One value of the patches [patch, channel, y, x] from packed pixels.
    private static void CutImpl(Index1D index, IV source, FV level, FV patches, int width, int tokenColumns, int patch, int merge)
    {
        int area = patch * patch, p = index / (3 * area), at = index - p * 3 * area, c = at / area, y = (at - c * area) / patch, x = at - c * area - y * patch;
        int pixel = source[(PatchRow(p, tokenColumns, merge) * patch + y) * width + PatchColumn(p, tokenColumns, merge) * patch + x];
        patches[index] = level[c * 256 + ((pixel >> (8 * c)) & 255)];
    }

    // The rotary table [patch, head]: cosines of the row's half and the column's half (columnFirst = 1: the other way round), then their sines.
    private static void TurnImpl(Index1D index, FV turns, FV angles, int tokenColumns, int headDim, int merge, int columnFirst)
    {
        int quarter = headDim / 4, p = index / headDim, k = index - p * headDim, part = k / quarter, line = (part & 1) == columnFirst ? PatchRow(p, tokenColumns, merge) : PatchColumn(p, tokenColumns, merge);
        angles[index] = turns[(2 * line + (part >> 1)) * quarter + k - part * quarter];
    }

    // A picture's fingerprint without atomics, for WebGL too: four running hashes a row of pixels, then each of the four over the rows. The fourth byte of a pixel is not looked at, nor is it by the tower.
    private static uint Factor(int lane) => lane == 0 ? 0x01000193u : lane == 1 ? 0x9E3779B1u : lane == 2 ? 0x85EBCA77u : 0xC2B2AE3Du;
    private static uint Mix(uint hash, uint value, uint factor) { hash = (hash ^ value) * factor; return hash ^ (hash >> 15); }
    private static void RowPrintImpl(Index1D index, IV source, IV rows, int width)
    {
        int y = index / 4, lane = index - 4 * y; uint factor = Factor(lane), hash = 0x811C9DC5u + (uint)lane;
        for (int x = 0; x < width; x++) hash = Mix(hash, (uint)(source[y * width + x] & 0xFFFFFF), factor);
        rows[index] = (int)hash;
    }
    private static void PrintImpl(Index1D lane, IV rows, IV print, int height)
    {
        uint factor = Factor(lane), hash = 0x811C9DC5u + (uint)(int)lane;
        for (int y = 0; y < height; y++) hash = Mix(hash, (uint)rows[4 * y + lane], factor);
        print[lane] = (int)hash;
    }

    private Action<Index1D, IV, IV, int, int, int, int>? _resize;

    /// <summary>
    /// A picture (packed, R in the low byte) in another size, as torchvision's antialiased bicubic filter gives it (a = -0.5; when the picture gets smaller the filter gets wider), across first and then down, each pass
    /// rounded to whole levels: what the original's processor does. The order matters, up to 8 levels at hard edges.
    /// </summary>
    internal async Task<MemoryBuffer1D<int, Stride1D.Dense>> ResizeAsync(IV pixels, int width, int height, int toWidth, int toHeight)
    {
        _resize ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, int, int, int, int>(ResizeImpl);
        using var wide = _accelerator.Allocate1D<int>(toWidth * height); var done = _accelerator.Allocate1D<int>(toWidth * toHeight);
        try
        {
            _resize(toWidth * height, pixels, wide.View, toWidth, width, width, 0);
            _resize(toWidth * toHeight, wide.View, done.View, toWidth, toWidth, height, toHeight);
            await _accelerator.SynchronizeAsync().ConfigureAwait(false);      // before "wide" goes
            return done;
        }
        catch { done.Dispose(); throw; }
    }

    private static float Cubic(float x)
    {
        x = MathF.Abs(x);
        if (x < 1f) return (1.5f * x - 2.5f) * x * x + 1f;
        if (x < 2f) return ((-.5f * x + 2.5f) * x - 4f) * x + 2f;
        return 0f;
    }

    // One pixel of one pass. toHeight 0: along the row, else down the column. from: the pixels there are along that line, stride: the source's row length.
    private static void ResizeImpl(Index1D index, IV source, IV target, int toWidth, int stride, int from, int toHeight)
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

    /// <summary>A picture of any size for the language model: resized to <see cref="FitSize(int, int)"/>, then through the tower. Pixels are RGB, one byte a channel, row by row, held on the host (uploaded once).</summary>
    public async Task<EncodedPicture> EncodeAsync(byte[] rgb, int width, int height)
    {
        using var pixels = Upload(rgb, width, height);
        return await EncodeAsync(pixels.View, width, height).ConfigureAwait(false);
    }

    /// <summary>As <see cref="EncodeAsync(byte[], int, int)"/>, from packed RGBA (R in the low byte) held on the host.</summary>
    public async Task<EncodedPicture> EncodeAsync(int[] rgba, int width, int height)
    {
        using var pixels = RgbaUpload.FromManaged(_accelerator, rgba, width, height);
        return await EncodeAsync(pixels.View, width, height).ConfigureAwait(false);
    }

    /// <summary>In a browser: RGBA bytes still in a JS typed array (ImageData.Data). They never enter the .NET heap.</summary>
    public async Task<EncodedPicture> EncodeAsync(TypedArray rgba, int width, int height)
    {
        using var pixels = RgbaUpload.FromTypedArray(_accelerator, rgba, width, height);
        return await EncodeAsync(pixels.View, width, height).ConfigureAwait(false);
    }

    /// <summary>Packed RGBA (R in the low byte) already on the device; alpha is ignored, as the original drops it.</summary>
    public async Task<EncodedPicture> EncodeAsync(IV rgba, int width, int height)
    {
        var (w, h) = FitSize(width, height);
        if (rgba.Length < (long)width * height) throw new ArgumentException($"{width} x {height} pixels, the view holds {rgba.Length}", nameof(rgba));
        if (w == width && h == height) return await EncodeExactAsync(rgba, w, h).ConfigureAwait(false);
        using var sized = await ResizeAsync(rgba, width, height, w, h).ConfigureAwait(false);
        return await EncodeExactAsync(sized.View, w, h).ConfigureAwait(false);
    }

    private MemoryBuffer1D<int, Stride1D.Dense> Upload(byte[] rgb, int width, int height)
    {
        if (rgb.Length != 3L * width * height) throw new ArgumentException($"{width} x {height} pixels of RGB are {3L * width * height} bytes, got {rgb.Length}", nameof(rgb));
        var packed = new int[width * height]; for (int i = 0, k = 0; i < packed.Length; i++, k += 3) packed[i] = rgb[k] | rgb[k + 1] << 8 | rgb[k + 2] << 16;
        return RgbaUpload.FromManaged(_accelerator, packed, width, height);
    }

    /// <summary>A picture as it is through the tower; its sides are multiples of <see cref="Block"/>.</summary>
    internal async Task<EncodedPicture> EncodeExactAsync(byte[] rgb, int width, int height)
    {
        using var pixels = Upload(rgb, width, height);
        return await EncodeExactAsync(pixels.View, width, height).ConfigureAwait(false);
    }

    /// <inheritdoc cref="EncodeExactAsync(byte[], int, int)"/>
    internal async Task<EncodedPicture> EncodeExactAsync(IV pixels, int width, int height)
    {
        var (tokenRows, tokenColumns) = Tokens(width, height); var (turnBase, columnFirst) = Rotary;
        int n = checked(_merge * _merge * tokenRows * tokenColumns), values = 3 * _patch * _patch; var owned = new List<IDisposable>();
        MemoryBuffer1D<T, Stride1D.Dense> Own<T>(MemoryBuffer1D<T, Stride1D.Dense> b) where T : unmanaged { owned.Add(b); return b; }
        Tensor Put(float[] data, string name, params int[] shape) => new(Own(_accelerator.Allocate1D(data)).View, shape, name);
        try
        {
            _cut ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, FV, FV, int, int, int, int>(CutImpl);
            _turn ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int, int, int, int>(TurnImpl);
            _rowPrints ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, int>(RowPrintImpl);
            _print ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, int>(PrintImpl);
            var patches = Own(_accelerator.Allocate1D<float>((long)n * values)); var angles = Own(_accelerator.Allocate1D<float>((long)n * _headDim));
            var rowPrints = Own(_accelerator.Allocate1D<int>(4 * height)); var print = Own(_accelerator.Allocate1D<int>(4));
            _cut(checked(n * values), pixels, Own(_accelerator.Allocate1D(Levels())).View, patches.View, width, tokenColumns, _patch, _merge);
            _turn(checked(n * _headDim), Own(_accelerator.Allocate1D(Turns(_merge * Math.Max(tokenRows, tokenColumns), turnBase))).View, angles.View, tokenColumns, _headDim, _merge, columnFirst ? 1 : 0);
            _rowPrints(4 * height, pixels, rowPrints.View, width); _print(4, rowPrints.View, print.View, height);
            var inputs = new Dictionary<string, Tensor>
            {
                [GGUFGraphBuilder.VisionPatches] = new(patches.View, new[] { 1, n, values }, GGUFGraphBuilder.VisionPatches),
                [GGUFGraphBuilder.VisionAngles] = new(angles.View, new[] { n, _headDim }, GGUFGraphBuilder.VisionAngles),
            };
            foreach (var (name, given, shape) in Positions(tokenRows, tokenColumns)) inputs[name] = Put(given, name, shape);
            var outputs = await _session.RunAsync(inputs).ConfigureAwait(false);
            var o = outputs[GGUFGraphBuilder.VisionOutput]; long count = (long)tokenRows * tokenColumns * Width;
            if (o.ElementCount != count) throw new InvalidOperationException($"the tower gave {o.ElementCount} values for {tokenRows} x {tokenColumns} tokens of {Width}");
            var rows = _accelerator.Allocate1D<float>(count);
            try
            {
                rows.View.CopyFrom(o.Data.SubView(0, count));
                var seen = await print.CopyToHostAsync<int>(0, 4).ConfigureAwait(false);      // the one thing that comes back
                await _accelerator.SynchronizeAsync().ConfigureAwait(false);
                // what the run used goes back to the device: the language model answers for hundreds of tokens before the next picture, and its experts need the room
                _session.ReturnOutputs(outputs); _session.ReleaseWorkingMemory();
                return new EncodedPicture(rows, tokenRows, tokenColumns, $"{width}x{height}:{seen[0]:X8}{seen[1]:X8}{seen[2]:X8}{seen[3]:X8}");
            }
            catch { rows.Dispose(); throw; }
        }
        finally { foreach (var b in owned) b.Dispose(); }
    }

    public void Dispose() => _session.Dispose();
}
