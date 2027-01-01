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
    private readonly int _levels;
    internal EncodedPicture(MemoryBuffer1D<float, Stride1D.Dense> rows, int tokenRows, int tokenColumns, string key, int levels = 1) { _rows = rows; _levels = levels; TokenRows = tokenRows; TokenColumns = tokenColumns; Key = key; }
    /// <summary>The picture's rows and columns of tokens.</summary>
    public int TokenRows { get; }
    /// <inheritdoc cref="TokenRows"/>
    public int TokenColumns { get; }
    /// <summary>The places it takes in the context.</summary>
    public int Tokens => TokenRows * TokenColumns;
    /// <summary>[<see cref="Tokens"/>, the model's width].</summary>
    public ArrayView1D<float, Stride1D.Dense> Rows => _rows.View.SubView(0, _rows.Length / _levels);
    /// <summary><see cref="Rows"/>, then those for the first blocks of the language model where it takes any (<see cref="GgufVisionEncoder.Levels"/>).</summary>
    internal ArrayView1D<float, Stride1D.Dense> AllRows => _rows.View;
    /// <summary>Tells pictures apart: 128 bits over the pixels the tower saw, made on the device, and their size. All tokens of all pictures have the same id.</summary>
    internal string Key { get; }
    public void Dispose() => _rows.Dispose();
}

/// <summary>
/// The vision tower of a GGUF model, a file of its own (mmproj-*.gguf): a picture becomes rows of the language model's width, for the places of its tokens in a prompt. <see cref="CreateAsync"/> takes the class that fits the file:
/// <see cref="Qwen3VisionEncoder"/> (Qwen4, Qwen3.5, Qwen3-VL), <see cref="Qwen25VisionEncoder"/> (Qwen2.5-VL), <see cref="Gemma3VisionEncoder"/> (Gemma 3), <see cref="Gemma4VisionEncoder"/> (Gemma 4), <see cref="Inkling2VisionEncoder"/> (Inkling 2), <see cref="MuseGlimmerVisionEncoder"/> (Muse Glimmer), <see cref="PixtralVisionEncoder"/> (Mistral Small, Ministral). The graph is <see cref="GGUFGraphBuilder"/>'s; these classes bring a picture to a size the tower takes, make the graph's inputs and
/// run it. The pixels stay on the device from the upload on.
/// </summary>
public abstract class GgufVisionEncoder : IDisposable, IDeviceSized
{
    private readonly InferenceSession _session;
    /// <summary>Tests: the tower's session.</summary>
    internal InferenceSession Session => _session;
    private protected readonly Accelerator _accelerator;
    private protected readonly int _patch, _merge, _headDim;
    private readonly float[] _mean, _std;

    /// <summary>The pixels per side of one output row: a block of patches that the tower makes one of. Both sides of a picture are multiples of it.</summary>
    public int Block => _merge * _patch;
    /// <summary>The width of an output row, the language model's.</summary>
    public int Width { get; }
    /// <summary>Bytes the tower holds on the device: its weights and what its runs keep. The pictures it gave are their owners'.</summary>
    public long DeviceBytes => _session.DeviceBytes;

    private protected GgufVisionEncoder(InferenceSession session, Accelerator accelerator, GGUFModel model, int merge, int width, float mean, float std, int? patch = null, int? headDim = null)
    {
        _session = session; _accelerator = accelerator; _merge = merge; Width = width;
        _patch = patch ?? (int)model.GetMetadataInt("clip.vision.patch_size"); _headDim = headDim ?? (int)(model.GetMetadataInt("clip.vision.embedding_length") / model.GetMetadataInt("clip.vision.attention.head_count"));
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
        try { return GGUFGraphBuilder.VisionProjector(model) switch { "qwen3vl_merger" => new Qwen3VisionEncoder(session, accelerator, model), "qwen2.5vl_merger" => new Qwen25VisionEncoder(session, accelerator, model), "inkling2v" => new Inkling2VisionEncoder(session, accelerator, model), "muse-glimmer" or "muse-glimmer-1.5" => new MuseGlimmerVisionEncoder(session, accelerator, model), "pixtral" => new PixtralVisionEncoder(session, accelerator, model), "gemma3" => new Gemma3VisionEncoder(session, accelerator, model), _ => new Gemma4VisionEncoder(session, accelerator, model) }; }
        catch { session.Dispose(); throw; }
    }

    /// <summary>What the tower in this file takes on the device beside its working memory. Reads the header only.</summary>
    internal static async Task<long> WeightBytesAsync(Stream mmproj, CancellationToken ct)
    {
        mmproj.Seek(0, SeekOrigin.Begin); var model = await GGUFParser.ParseHeaderAsync(mmproj, ct).ConfigureAwait(false);
        if (!GGUFGraphBuilder.IsVisionTower(model)) throw new NotSupportedException($"not a vision tower that runs here: architecture {model.Architecture}, projector {GGUFGraphBuilder.VisionProjector(model) ?? "none"}");
        return Kernels.ExpertStore.WholeBytes(ModelNeeds.GraphOf(model, mmproj.Length), model);
    }

    /// <summary>How a picture stands in a prompt, where the token that the chat template writes for it (<see cref="GGUFGraphBuilder.PictureToken"/>) is repeated for each of its rows: the tokens around it that the template leaves out
    /// (in order), and the id that the language model gets in its places (null: the token's own).</summary>
    internal abstract (string[] Before, string[] Behind, int? Inside) Marks { get; }
    /// <summary>The token that stands between two lines of a picture's rows, or null. It is one more token of the context for every line but the last.</summary>
    internal virtual string? BetweenLines => null;
    /// <summary>How often a picture's rows come: 1, and once more for each block of the language model that gets rows of its own (<see cref="GGUFGraphBuilder.InnerPictureLevels"/>).</summary>
    internal virtual int Levels => 1;

    /// <summary>The most rows one picture gives, which are as many tokens of the context: more show more of small print and take longer.</summary>
    public abstract int MaxTokens { get; set; }
    /// <summary>The size of what the tower sees of a picture: both sides multiples of <see cref="Block"/>. The picture is resized to it, or stands in its upper left corner (<see cref="SizeInside"/>).</summary>
    public abstract (int Width, int Height) FitSize(int width, int height);
    /// <summary>The size a picture is resized to. Where it is less than <see cref="FitSize"/>, the rest is <see cref="Outside"/>.</summary>
    private protected virtual (int Width, int Height) SizeInside(int width, int height) => FitSize(width, height);
    /// <summary>The level (of 255) of what the tower sees beside a picture.</summary>
    private protected virtual float Outside => 0f;
    /// <summary>Transparent pixels are laid over a grey checkerboard first; else alpha is ignored.</summary>
    private protected virtual bool ShowsAlpha => false;

    /// <summary>The place of each patch in a picture, row * columns + column, in the order the tower takes the patches.</summary>
    private protected virtual int[] Places(int rows, int columns) => Squares(rows, columns);
    /// <summary>The places in the order of the output rows: the merge x merge patches of a row stand together, the rows go line by line.</summary>
    private protected int[] Squares(int rows, int columns)
    {
        var place = new int[checked(rows * columns)]; int p = 0;
        for (int r = 0; r < rows; r += _merge) for (int c = 0; c < columns; c += _merge) for (int y = 0; y < _merge; y++) for (int x = 0; x < _merge; x++) place[p++] = (r + y) * columns + c + x;
        return place;
    }

    /// <summary><see cref="Squares"/> as an input of the graph: which patch, in the tower's order, is the next one of the output rows. For towers that take the patches in another order.</summary>
    private protected (string Name, float[] Values, int[] Shape) OrderOfSquares(int[] places, int rows, int columns)
    {
        var at = new float[places.Length]; for (int p = 0; p < at.Length; p++) at[places[p]] = p;
        var order = Squares(rows, columns); var next = new float[order.Length]; for (int i = 0; i < next.Length; i++) next[i] = at[order[i]];
        return (GGUFGraphBuilder.VisionOrder, next, new[] { rows, columns });
    }

    /// <summary>The graph's position inputs for a picture, by name: mostly a value for each patch, in the patches' order (<see cref="Places"/>), with the shape [1, patches] or [1, patches, 1].</summary>
    private protected abstract IEnumerable<(string Name, float[] Values, int[] Shape)> Positions(int[] places, int rows, int columns);
    /// <summary>The four rows around each patch of a learned square of places that is stretched over the picture, in the patches' order, with their weights. <paramref name="corners"/>: its corners lie on the picture's corner patches, else the
    /// edges on the edges (align_corners). <paramref name="beyond"/>: what lies beside the square counts as its edge, else as nothing.</summary>
    private protected static IEnumerable<(string Name, float[] Values, int[] Shape)> SquareOfPlaces(int[] places, int rows, int columns, int side, bool corners, bool beyond = true)
    {
        int n = places.Length; var position = new float[4][]; var weight = new float[4][];
        for (int i = 0; i < 4; i++) { position[i] = new float[n]; weight[i] = new float[n]; }
        (int Low, int High, float LowPart, float HighPart) Between(int at, int count)
        {
            float s = !corners ? (at + .5f) * side / count - .5f : count > 1 ? at * ((side - 1) / (float)(count - 1)) : 0f; int low = (int)MathF.Floor(s);
            return (Math.Clamp(low, 0, side - 1), Math.Clamp(low + 1, 0, side - 1), beyond || low >= 0 ? 1 - (s - low) : 0f, beyond || low + 1 < side ? s - low : 0f);
        }
        for (int p = 0; p < n; p++)
        {
            var (r0, r1, up, down) = Between(places[p] / columns, rows); var (c0, c1, left, right) = Between(places[p] % columns, columns);
            position[0][p] = r0 * side + c0; weight[0][p] = up * left; position[1][p] = r1 * side + c0; weight[1][p] = down * left;
            position[2][p] = r0 * side + c1; weight[2][p] = up * right; position[3][p] = r1 * side + c1; weight[3][p] = down * right;
        }
        for (int i = 0; i < 4; i++)
        {
            yield return (GGUFGraphBuilder.VisionPosition + i, position[i], new[] { 1, n });
            yield return (GGUFGraphBuilder.VisionPositionWeight + i, weight[i], new[] { 1, n, 1 });
        }
    }

    /// <summary>[lines, 2, a quarter of the head]: the rotary cosines and sines of each row or column of patches. between: with the frequencies that lie between those ones.</summary>
    private protected float[] Turns(int lines, double turnBase, int first, bool between = false)
    {
        int quarter = _headDim / 4; var turns = new float[lines * 2 * quarter];
        for (int line = 0; line < lines; line++) for (int i = 0; i < quarter; i++)
        {
            double a = (line + first) * Math.Pow(turnBase, -(2.0 * i + (between ? 1 : 0)) / (_headDim / 2)); turns[2 * line * quarter + i] = (float)Math.Cos(a); turns[(2 * line + 1) * quarter + i] = (float)Math.Sin(a);
        }
        return turns;
    }
    /// <summary>The base of the rotary angles, whether the first half of a head turns by the column (else by the row), and the number of the first row and column.</summary>
    private protected abstract (double Base, bool ColumnFirst, int First) Rotary { get; }
    /// <summary>Rows and columns share one series of frequencies, the rows with the first, third, fifth, the columns with those between; else both have the rows' ones.</summary>
    private protected virtual bool SharesFrequencies => false;
    /// <summary>What the tower takes of a level that was normalised with the file's mean and deviation.</summary>
    private protected virtual float Level(float normalised) => normalised;

    /// <summary>The rows and columns of output tokens a picture of this size gives.</summary>
    public (int Rows, int Columns) Tokens(int width, int height)
    {
        if (width <= 0 || height <= 0 || width % Block != 0 || height % Block != 0) throw new ArgumentException($"the sides of a picture are multiples of {Block} here, got {width} x {height}");
        return (height / Block, width / Block);
    }

    /// <summary>[3, 257]: the normalised value of each level of each channel, then of what lies outside. A table, so that every backend gets the same bits.</summary>
    private float[] LevelTable()
    {
        var level = new float[3 * 257];
        for (int c = 0; c < 3; c++) for (int v = 0; v <= 256; v++) level[c * 257 + v] = Level(((v < 256 ? v : Outside) / 255f - _mean[c]) / _std[c]);
        return level;
    }

    private Action<Index1D, IV, IV, FV, FV, int, int, int, int>? _cut;
    private Action<Index1D, IV, IV, int>? _over;
    private Action<Index1D, IV, FV, FV, int, int, int, int>? _turn;
    private Action<Index1D, IV, IV, int>? _rowPrints, _print;

    // One value of the patches [patch, channel, y, x] from packed pixels, which may be fewer than the patches cover.
    private static void CutImpl(Index1D index, IV source, IV places, FV level, FV patches, int width, int height, int columns, int patch)
    {
        int area = patch * patch, p = index / (3 * area), at = index - p * 3 * area, c = at / area, y = (at - c * area) / patch, x = at - c * area - y * patch;
        int place = places[p], down = place / columns, row = down * patch + y, column = (place - down * columns) * patch + x, value = 256;
        if (row < height && column < width) value = (source[row * width + column] >> (8 * c)) & 255;
        patches[index] = level[c * 257 + value];
    }

    // A pixel over a checkerboard of squares of 8 pixels, as the original of Inkling 2 lays it (Inkling2ImageProcessor.convert_to_rgb).
    private static void OverImpl(Index1D index, IV source, IV target, int width)
    {
        int y = index / width, x = index - y * width, pixel = source[index], alpha = (pixel >> 24) & 255, behind = (((y >> 3) + (x >> 3)) & 1) == 0 ? 204 : 153, rest = behind * (255 - alpha) + 127;
        int r = ((pixel & 255) * alpha + rest) / 255, g = (((pixel >> 8) & 255) * alpha + rest) / 255, b = (((pixel >> 16) & 255) * alpha + rest) / 255;
        target[index] = r | g << 8 | b << 16;
    }

    // The rotary table [patch, head]: cosines of the row's half and the column's half (columnFirst = 1: the other way round), then their sines.
    // The columns' turns begin columnsAt lines behind the rows' ones.
    private static void TurnImpl(Index1D index, IV places, FV turns, FV angles, int columns, int headDim, int columnFirst, int columnsAt)
    {
        int quarter = headDim / 4, p = index / headDim, k = index - p * headDim, part = k / quarter, place = places[p], down = place / columns, line = (part & 1) == columnFirst ? down : columnsAt + place - down * columns;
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

    private Action<Index1D, IV, IV, IV, IV, int, int, int, int, int>? _weigh;
    /// <summary>A picture is resized with Lanczos' filter over three lines to each side, else with the bicubic one.</summary>
    private protected virtual bool Lanczos => false;
    /// <summary>With straight lines between the pixels (bilinear) in place of the bicubic filter.</summary>
    private protected virtual bool Bilinear => false;

    /// <summary>For each line of the new size the first line of the old one it takes and how many ([2, to]), and their weights ([to, most]) as whole numbers with <c>Bits</c> bits behind the point: as many as
    /// keep the largest weight within 16 bits, as torch has them for bytes (aten/src/ATen/native/cpu/UpSampleKernel.cpp). So every device gives the original's levels exactly.</summary>
    internal static (int[] Lines, int[] Weights, int Most, int Bits) FilterWeights(int from, int to, bool lanczos, bool bilinear)
    {
        double scale = from / (double)to, wider = Math.Max(1, scale), support = (lanczos ? 3 : bilinear ? 1 : 2) * wider, largest = 0; int most = 2 * (int)Math.Ceiling(support) + 1; var lines = new int[2 * to]; var parts = new double[checked(to * most)];
        static double Sinc(double x) => x == 0 ? 1 : Math.Sin(x * Math.PI) / (x * Math.PI);
        double Of(double x)
        {
            if (lanczos) return x is >= -3 and < 3 ? Sinc(x) * Sinc(x / 3) : 0;
            x = Math.Abs(x); if (bilinear) return x < 1 ? 1 - x : 0;
            return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-.5 * x + 2.5) * x - 4) * x + 2 : 0;
        }
        for (int at = 0; at < to; at++)
        {
            double middle = (at + .5) * scale, all = 0; int first = Math.Max(0, (int)(middle - support + .5)), n = Math.Min(from, (int)(middle + support + .5)) - first;
            for (int i = 0; i < n; i++) all += parts[at * most + i] = Of((first + i + .5 - middle) / wider);
            for (int i = 0; i < n; i++) largest = Math.Max(largest, parts[at * most + i] /= all);
            lines[2 * at] = first; lines[2 * at + 1] = n;
        }
        int bits = 0; while (bits < 22 && (int)(.5 + largest * (1 << (bits + 1))) < 1 << 15) bits++;
        return (lines, System.Array.ConvertAll(parts, v => (int)(v * (1 << bits) + (v < 0 ? -.5 : .5))), most, bits);
    }

    // One pixel of one pass with weights from a table. down 0: along the row, else down the column. stride: the source's row length.
    private static void WeighImpl(Index1D index, IV source, IV lines, IV weights, IV target, int toWidth, int stride, int most, int down, int bits)
    {
        int y = index / toWidth, x = index - y * toWidth, at = down == 0 ? x : y, first = lines[2 * at], n = lines[2 * at + 1], r = 1 << (bits - 1), g = r, b = r;
        for (int i = 0; i < n; i++)
        {
            int w = weights[at * most + i], pixel = source[down == 0 ? y * stride + first + i : (first + i) * stride + x];
            r += w * (pixel & 255); g += w * ((pixel >> 8) & 255); b += w * ((pixel >> 16) & 255);
        }
        r >>= bits; g >>= bits; b >>= bits;
        r = r < 0 ? 0 : r > 255 ? 255 : r; g = g < 0 ? 0 : g > 255 ? 255 : g; b = b < 0 ? 0 : b > 255 ? 255 : b;
        target[index] = r | g << 8 | b << 16;
    }

    /// <summary>
    /// A picture (packed, R in the low byte) in another size, to the level what the original's processor gives: torchvision's antialiased bicubic filter (a = -0.5), its bilinear one (<see cref="Bilinear"/>) or its Lanczos filter
    /// (<see cref="Lanczos"/>). When the picture gets smaller the filter gets wider. Across first and then down, each pass rounded to whole levels: the order matters, up to 8 levels at hard edges.
    /// </summary>
    internal async Task<MemoryBuffer1D<int, Stride1D.Dense>> ResizeAsync(IV pixels, int width, int height, int toWidth, int toHeight)
    {
        _weigh ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, IV, IV, int, int, int, int, int>(WeighImpl); var done = _accelerator.Allocate1D<int>(checked(toWidth * toHeight));
        try
        {
            var across = FilterWeights(width, toWidth, Lanczos, Bilinear); var down = FilterWeights(height, toHeight, Lanczos, Bilinear);
            using var wide = _accelerator.Allocate1D<int>(checked(toWidth * height)); using var al = _accelerator.Allocate1D(across.Lines); using var aw = _accelerator.Allocate1D(across.Weights);
            using var dl = _accelerator.Allocate1D(down.Lines); using var dw = _accelerator.Allocate1D(down.Weights);
            _weigh(toWidth * height, pixels, al.View, aw.View, wide.View, toWidth, width, across.Most, 0, across.Bits); _weigh(toWidth * toHeight, wide.View, dl.View, dw.View, done.View, toWidth, toWidth, down.Most, 1, down.Bits);
            await _accelerator.SynchronizeAsync().ConfigureAwait(false);      // before the tables go
            return done;
        }
        catch { done.Dispose(); throw; }
    }

    /// <summary>A picture of any size for the language model: brought to <see cref="FitSize(int, int)"/>, then through the tower. Pixels are RGB, one byte a channel, row by row, held on the host (uploaded once).
    /// <paramref name="ct"/> ends the reading between two blocks of the tower (<see cref="OperationCanceledException"/>); the tower takes the next picture as before.</summary>
    public async Task<EncodedPicture> EncodeAsync(byte[] rgb, int width, int height, CancellationToken ct = default)
    {
        using var pixels = Upload(rgb, width, height);
        return await EncodeAsync(pixels.View, width, height, ct).ConfigureAwait(false);
    }

    /// <summary>As <see cref="EncodeAsync(byte[], int, int)"/>, from packed RGBA (R in the low byte) held on the host.</summary>
    public async Task<EncodedPicture> EncodeAsync(int[] rgba, int width, int height, CancellationToken ct = default)
    {
        using var pixels = RgbaUpload.FromManaged(_accelerator, rgba, width, height);
        return await EncodeAsync(pixels.View, width, height, ct).ConfigureAwait(false);
    }

    /// <summary>In a browser: RGBA bytes still in a JS typed array (ImageData.Data). They never enter the .NET heap.</summary>
    public async Task<EncodedPicture> EncodeAsync(TypedArray rgba, int width, int height, CancellationToken ct = default)
    {
        using var pixels = RgbaUpload.FromTypedArray(_accelerator, rgba, width, height);
        return await EncodeAsync(pixels.View, width, height, ct).ConfigureAwait(false);
    }

    /// <summary>Packed RGBA (R in the low byte) already on the device. Alpha is ignored where the model's original drops it; Inkling 2's lays a picture over a checkerboard.</summary>
    public async Task<EncodedPicture> EncodeAsync(IV rgba, int width, int height, CancellationToken ct = default)
    {
        var (toWidth, toHeight) = FitSize(width, height); var (w, h) = SizeInside(width, height);
        if (rgba.Length < (long)width * height) throw new ArgumentException($"{width} x {height} pixels, the view holds {rgba.Length}", nameof(rgba));
        using var over = ShowsAlpha ? _accelerator.Allocate1D<int>(width * height) : null;
        if (over != null) { _over ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, int>(OverImpl); _over(width * height, rgba, over.View, width); rgba = over.View; }
        if (w == width && h == height) return await EncodeExactAsync(rgba, w, h, toWidth, toHeight, ct).ConfigureAwait(false);
        using var sized = await ResizeAsync(rgba, width, height, w, h).ConfigureAwait(false);
        return await EncodeExactAsync(sized.View, w, h, toWidth, toHeight, ct).ConfigureAwait(false);
    }

    private MemoryBuffer1D<int, Stride1D.Dense> Upload(byte[] rgb, int width, int height)
    {
        if (rgb.Length != 3L * width * height) throw new ArgumentException($"{width} x {height} pixels of RGB are {3L * width * height} bytes, got {rgb.Length}", nameof(rgb));
        var packed = new int[width * height]; for (int i = 0, k = 0; i < packed.Length; i++, k += 3) packed[i] = rgb[k] | rgb[k + 1] << 8 | rgb[k + 2] << 16 | 255 << 24;
        return RgbaUpload.FromManaged(_accelerator, packed, width, height);
    }

    /// <summary>A picture as it is through the tower; its sides are multiples of <see cref="Block"/>.</summary>
    internal async Task<EncodedPicture> EncodeExactAsync(byte[] rgb, int width, int height, CancellationToken ct = default)
    {
        using var pixels = Upload(rgb, width, height);
        return await EncodeExactAsync(pixels.View, width, height, width, height, ct).ConfigureAwait(false);
    }

    // A picture of width x height pixels in the upper left corner of toWidth x toHeight, which are multiples of the block.
    private async Task<EncodedPicture> EncodeExactAsync(IV pixels, int width, int height, int toWidth, int toHeight, CancellationToken ct)
    {
        var (tokenRows, tokenColumns) = Tokens(toWidth, toHeight); var (turnBase, columnFirst, firstLine) = Rotary;
        int rowsOfPatches = _merge * tokenRows, columns = _merge * tokenColumns, n = checked(rowsOfPatches * columns), values = 3 * _patch * _patch; var places = Places(rowsOfPatches, columns); var owned = new List<IDisposable>();
        MemoryBuffer1D<T, Stride1D.Dense> Own<T>(MemoryBuffer1D<T, Stride1D.Dense> b) where T : unmanaged { owned.Add(b); return b; }
        Tensor Put(float[] data, string name, params int[] shape) => new(Own(_accelerator.Allocate1D(data)).View, shape, name);
        try
        {
            _cut ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, FV, FV, int, int, int, int>(CutImpl);
            _turn ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, FV, FV, int, int, int, int>(TurnImpl);
            _rowPrints ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, int>(RowPrintImpl);
            _print ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, IV, IV, int>(PrintImpl);
            var patches = Own(_accelerator.Allocate1D<float>((long)n * values));
            var rowPrints = Own(_accelerator.Allocate1D<int>(4 * height)); var print = Own(_accelerator.Allocate1D<int>(4));
            var placed = Own(_accelerator.Allocate1D(places)).View; _cut(checked(n * values), pixels, placed, Own(_accelerator.Allocate1D(LevelTable())).View, patches.View, width, height, columns, _patch);
            _rowPrints(4 * height, pixels, rowPrints.View, width); _print(4, rowPrints.View, print.View, height);
            var inputs = new Dictionary<string, Tensor>
            {
                [GGUFGraphBuilder.VisionPatches] = new(patches.View, new[] { 1, n, values }, GGUFGraphBuilder.VisionPatches),
            };
            if (_headDim > 0)       // 0: no heads that turn
            {
                var angles = Own(_accelerator.Allocate1D<float>((long)n * _headDim)); inputs[GGUFGraphBuilder.VisionAngles] = new(angles.View, new[] { n, _headDim }, GGUFGraphBuilder.VisionAngles);
                int lines = _merge * Math.Max(tokenRows, tokenColumns); var turns = Turns(lines, turnBase, firstLine); if (SharesFrequencies) turns = turns.Concat(Turns(lines, turnBase, firstLine, between: true)).ToArray();
                _turn(checked(n * _headDim), placed, Own(_accelerator.Allocate1D(turns)).View, angles.View, columns, _headDim, columnFirst ? 1 : 0, SharesFrequencies ? lines : 0);
            }
            foreach (var (name, given, shape) in Positions(places, rowsOfPatches, columns)) inputs[name] = Put(given, name, shape);
            var outputs = await _session.RunAsync(inputs, "FusedAttention", ct).ConfigureAwait(false);
            var o = outputs[GGUFGraphBuilder.VisionOutput]; long count = (long)tokenRows * tokenColumns * Width * Levels;
            if (o.ElementCount != count) throw new InvalidOperationException($"the tower gave {o.ElementCount} values for {tokenRows} x {tokenColumns} tokens of {Width}{(Levels > 1 ? $", {Levels} times" : "")}");
            var rows = _accelerator.Allocate1D<float>(count);
            try
            {
                rows.View.CopyFrom(o.Data.SubView(0, count));
                var seen = await print.CopyToHostAsync<int>(0, 4).ConfigureAwait(false);      // the one thing that comes back
                await _accelerator.SynchronizeAsync().ConfigureAwait(false);
                // what the run used goes back to the device: the language model answers for hundreds of tokens before the next picture, and its experts need the room
                _session.ReturnOutputs(outputs); _session.ReleaseWorkingMemory();
                return new EncodedPicture(rows, tokenRows, tokenColumns, $"{width}x{height}:{seen[0]:X8}{seen[1]:X8}{seen[2]:X8}{seen[3]:X8}", Levels);
            }
            catch { rows.Dispose(); throw; }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested) { await _accelerator.SynchronizeAsync().ConfigureAwait(false); _session.ReleaseWorkingMemory(); throw; }
        finally { foreach (var b in owned) b.Dispose(); }
    }

    public void Dispose() => _session.Dispose();
}
