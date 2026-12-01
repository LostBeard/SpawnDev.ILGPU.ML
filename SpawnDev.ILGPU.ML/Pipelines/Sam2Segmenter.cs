using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>A SAM 2 point prompt in the INPUT view's own pixel coordinates (x right, y down, origin top-left).</summary>
/// <param name="X">Column, in input pixels (fractions allowed).</param>
/// <param name="Y">Row, in input pixels.</param>
/// <param name="Include">true = the point is on the object (label 1), false = it is not (label 0).</param>
public readonly record struct Sam2Point(float X, float Y, bool Include = true);

/// <summary>A SAM 2 box prompt in the input view's pixel coordinates.</summary>
public readonly record struct Sam2Box(float X0, float Y0, float X1, float Y1);

/// <summary>
/// One image's SAM 2 embedding (<see cref="Sam2Segmenter.EncodeAsync"/>): the three feature levels of the vision encoder, on the device, owned by
/// this object. Encode once per view, prompt it as often as needed, dispose it when done (~17 MB of device memory for hiera-tiny).
/// </summary>
public sealed class Sam2ImageEmbedding : IDisposable
{
    internal MemoryBuffer1D<float, Stride1D.Dense>[] Levels { get; }
    internal int[][] Shapes { get; }
    /// <summary>Feature levels (hiera-tiny: [1,32,256,256], [1,64,128,128], [1,256,64,64]).</summary>
    public int LevelCount => Levels.Length;
    /// <summary>Level <paramref name="i"/> on the device (read it; do not keep it past <see cref="Dispose"/>).</summary>
    public ArrayView1D<float, Stride1D.Dense> Level(int i) => Levels[i].View;
    /// <summary>Level <paramref name="i"/>'s shape.</summary>
    public IReadOnlyList<int> LevelShape(int i) => Shapes[i];
    /// <summary>The input view's size: prompts and output masks are in these pixels.</summary>
    public int Width { get; }
    /// <summary>The input view's height.</summary>
    public int Height { get; }
    internal Sam2ImageEmbedding(MemoryBuffer1D<float, Stride1D.Dense>[] levels, int[][] shapes, int width, int height)
    { Levels = levels; Shapes = shapes; Width = width; Height = height; }
    /// <summary>Free the device buffers.</summary>
    public void Dispose() { foreach (var b in Levels) b.Dispose(); }
}

/// <summary>What a SAM 2 prompt returned besides the masks themselves (those are written into the caller's buffer).</summary>
public sealed class Sam2Prediction
{
    /// <summary>The model's predicted IoU for each of the <see cref="Sam2Segmenter.MaskCount"/> masks, in mask order.</summary>
    public required float[] IouScores { get; init; }
    /// <summary>The object-presence logit (above 0 = the model thinks the prompt hit an object).</summary>
    public float ObjectScore { get; init; }
    /// <summary>Index of the mask with the highest predicted IoU.</summary>
    public int BestMask => Array.IndexOf(IouScores, IouScores.Max());
}

/// <summary>
/// Segment Anything 2.1 (hiera-tiny, Apache-2.0; the ONNX export <see cref="Repo"/>), image mode: <see cref="EncodeAsync"/> runs the vision
/// encoder once per image, <see cref="PredictAsync"/> runs the prompt encoder + mask decoder per prompt (points with include / exclude labels,
/// an optional box) and writes <see cref="MaskCount"/> per-pixel probabilities at the INPUT resolution into a device buffer the caller owns.
/// </summary>
/// <remarks>
/// <para>Everything image-sized stays on the device (Rule 4): RGBA in as a packed device view, masks out into the caller's float buffer. Only the
/// prompt (a few floats in) and the scores (four floats out) cross to the host.</para>
/// <para>Preprocessing follows the checkpoint's processor (Sam2ImageProcessor): resize to exactly 1024 x 1024 (antialiased bilinear, as PIL's
/// BILINEAR), /255, ImageNet mean and std; one GPU kernel. Prompts are scaled from input pixels to that 1024 space. Masks: the decoder's
/// 256 x 256 logits are resized to the input size (bilinear, align_corners = false) and passed through a sigmoid in one kernel. The reference
/// post-processing goes 256 -> 1024 -> input size in two bilinear steps; this does it in one, so edges differ slightly from it (the gate
/// compares the decoder's own logits, which do not depend on this).</para>
/// </remarks>
public sealed class Sam2Segmenter : IDisposable
{
    /// <summary>SAM 2.1 hiera-tiny, ONNX (fp32 encoder ~128 MB, decoder ~20 MB, both with external data).</summary>
    public const string Repo = "onnx-community/sam2.1-hiera-tiny-ONNX";
    /// <summary>The vision encoder inside <see cref="Repo"/> (its weights in the <c>.onnx_data</c> beside it).</summary>
    public const string EncoderFile = "onnx/vision_encoder.onnx";
    /// <summary>The prompt encoder + mask decoder inside <see cref="Repo"/>.</summary>
    public const string DecoderFile = "onnx/prompt_encoder_mask_decoder.onnx";
    /// <summary>The encoder's input side.</summary>
    public const int InputSize = 1024;
    /// <summary>The decoder's mask side (before resizing to the input).</summary>
    public const int MaskSize = 256;
    /// <summary>Masks per prompt (multimask output: whole / part / sub-part).</summary>
    public const int MaskCount = 3;

    private static readonly float[] Mean = { 0.485f, 0.456f, 0.406f };
    private static readonly float[] Std = { 0.229f, 0.224f, 0.225f };

    private readonly Accelerator _acc;
    private readonly InferenceSession _encoder, _decoder;
    private readonly bool _owns;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _pixels;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _empty;   // backing for the zero-length box tensor
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PrepParams>? _prep;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _post;
    private bool _disposed;

    /// <summary>Wrap two loaded sessions (the encoder loaded with input shape [1, 3, 1024, 1024]).</summary>
    public Sam2Segmenter(Accelerator accelerator, InferenceSession encoder, InferenceSession decoder, bool ownsSessions = true)
    {
        _acc = accelerator; _encoder = encoder; _decoder = decoder; _owns = ownsSessions;
        _pixels = accelerator.Allocate1D<float>(3L * InputSize * InputSize);
        _empty = accelerator.Allocate1D<float>(4);
    }

    /// <summary>Load both graphs (and their external weight files) of <paramref name="repoId"/> from a model source (the models host / OPFS).</summary>
    public static async Task<Sam2Segmenter> CreateFromHubAsync(Accelerator accelerator, Hub.IModelSource source, string repoId = Repo,
        Action<string, int>? onProgress = null, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(source);
        async Task<InferenceSession> Load(string file, Dictionary<string, int[]>? shapes)
        {
            await using var graph = await source.OpenAsync(repoId, file, ct).ConfigureAwait(false);
            await using var data = await source.OpenAsync(repoId, file + "_data", ct).ConfigureAwait(false);
            return await InferenceSession.CreateFromStreamAsync(accelerator, graph, onProgress, inputShapes: shapes, externalDataStream: data, ct: ct)
                .ConfigureAwait(false);
        }
        var encoder = await Load(EncoderFile, new Dictionary<string, int[]> { ["pixel_values"] = new[] { 1, 3, InputSize, InputSize } }).ConfigureAwait(false);
        try { return new Sam2Segmenter(accelerator, encoder, await Load(DecoderFile, null).ConfigureAwait(false)); }
        catch { encoder.Dispose(); throw; }
    }

    /// <summary>
    /// The encoder input for an RGBA image (packed, R in the low byte): [3, 1024, 1024], resized (antialiased bilinear) and ImageNet-normalised.
    /// Exposed so the preprocessing can be checked on its own.
    /// </summary>
    public void Preprocess(ArrayView1D<int, Stride1D.Dense> rgba, int width, int height, ArrayView1D<float, Stride1D.Dense> pixels)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (width <= 0 || height <= 0 || rgba.Length < (long)width * height) throw new ArgumentException("the RGBA view is smaller than width x height");
        var p = new PrepParams
        {
            SrcW = width, SrcH = height, Size = InputSize,
            ScaleX = (float)width / InputSize, ScaleY = (float)height / InputSize,
            M0 = Mean[0], M1 = Mean[1], M2 = Mean[2], I0 = 1f / Std[0], I1 = 1f / Std[1], I2 = 1f / Std[2],
        };
        _prep ??= _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, PrepParams>(PrepImpl);
        _prep(3 * InputSize * InputSize, rgba, pixels, p);
    }

    /// <summary>Run the vision encoder on packed RGBA already on the device. The embedding is the caller's to dispose.</summary>
    public async Task<Sam2ImageEmbedding> EncodeAsync(ArrayView1D<int, Stride1D.Dense> rgba, int width, int height)
    {
        Preprocess(rgba, width, height, _pixels.View);
        return await EncodePixelsAsync(_pixels.View, width, height).ConfigureAwait(false);
    }

    /// <summary>Run the vision encoder on an already preprocessed input [3, 1024, 1024] (<see cref="Preprocess"/>); width / height = the
    /// size prompts and masks are given in.</summary>
    public async Task<Sam2ImageEmbedding> EncodePixelsAsync(ArrayView1D<float, Stride1D.Dense> pixels, int width, int height)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var outs = await _encoder.RunAsync(new Dictionary<string, Tensor>
        {
            [_encoder.InputNames[0]] = new Tensor(pixels, new[] { 1, 3, InputSize, InputSize })
        }).ConfigureAwait(false);
        // copied into buffers the embedding owns: the session's outputs are pool-rented and go back at its next run
        var levels = new MemoryBuffer1D<float, Stride1D.Dense>[_encoder.OutputNames.Length];
        var shapes = new int[levels.Length][];
        for (int i = 0; i < levels.Length; i++)
        {
            var t = outs[_encoder.OutputNames[i]];
            levels[i] = _acc.Allocate1D<float>(t.ElementCount);
            levels[i].View.CopyFrom(t.Data.SubView(0, t.ElementCount));
            shapes[i] = t.Shape.ToArray();
        }
        _encoder.ReturnOutputs(outs);   // the copies are queued before anything can re-rent them
        return new Sam2ImageEmbedding(levels, shapes, width, height);
    }

    /// <summary>
    /// Prompt an embedding: <paramref name="points"/> (and / or <paramref name="box"/>) in the input view's pixels. Writes
    /// <see cref="MaskCount"/> masks into <paramref name="probabilities"/> as [MaskCount, Height, Width] sigmoid probabilities (row-major,
    /// mask by mask); returns their predicted IoU scores and the object score. <paramref name="probabilities"/> must hold
    /// MaskCount x Width x Height floats. <paramref name="lowResLogits"/> (optional, MaskCount x 256 x 256 floats) also receives the decoder's
    /// raw logits: the parity gate compares those, and a later prompt can use them as a mask prompt.
    /// </summary>
    public async Task<Sam2Prediction> PredictAsync(Sam2ImageEmbedding embedding, IReadOnlyList<Sam2Point> points,
        ArrayView1D<float, Stride1D.Dense> probabilities, Sam2Box? box = null, ArrayView1D<float, Stride1D.Dense> lowResLogits = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(embedding);
        ArgumentNullException.ThrowIfNull(points);
        if (points.Count == 0 && box == null) throw new ArgumentException("give at least one point or a box");
        int w = embedding.Width, h = embedding.Height;
        if (probabilities.Length < (long)MaskCount * w * h) throw new ArgumentException($"the output holds {probabilities.Length} floats; {MaskCount} x {w} x {h} are needed");
        float sx = (float)InputSize / w, sy = (float)InputSize / h;

        // ⚠️ the ONNX graph needs at least one point row: a box-only prompt carries one padding point (label -1, as the processor pads)
        int n = Math.Max(1, points.Count);
        var pts = new float[n * 2]; var lbl = new float[n];
        for (int i = 0; i < n; i++)
        {
            if (i < points.Count) { pts[2 * i] = points[i].X * sx; pts[2 * i + 1] = points[i].Y * sy; lbl[i] = points[i].Include ? 1 : 0; }
            else lbl[i] = -1;
        }
        using var ptsBuf = _acc.Allocate1D(pts);
        using var lblBuf = _acc.Allocate1D(lbl);
        using var boxBuf = box is { } b ? _acc.Allocate1D(new[] { b.X0 * sx, b.Y0 * sy, b.X1 * sx, b.Y1 * sy }) : null;
        var inputs = new Dictionary<string, Tensor>
        {
            ["input_points"] = new Tensor(ptsBuf.View, new[] { 1, 1, n, 2 }),
            ["input_labels"] = new Tensor(lblBuf.View, new[] { 1, 1, n }),
            ["input_boxes"] = boxBuf != null ? new Tensor(boxBuf.View, new[] { 1, 1, 4 }) : new Tensor(_empty.View, new[] { 1, 0, 4 }),
        };
        for (int i = 0; i < embedding.Levels.Length; i++) inputs[$"image_embeddings.{i}"] = new Tensor(embedding.Levels[i].View, embedding.Shapes[i]);
        var outs = await _decoder.RunAsync(inputs).ConfigureAwait(false);

        var masks = outs["pred_masks"];
        _post ??= _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(PostImpl);
        _post(MaskCount * w * h, masks.Data.SubView(0, MaskCount * MaskSize * MaskSize), probabilities.SubView(0, (long)MaskCount * w * h), w, h);

        if (lowResLogits.Length > 0)
            lowResLogits.SubView(0, MaskCount * MaskSize * MaskSize).CopyFrom(masks.Data.SubView(0, MaskCount * MaskSize * MaskSize));
        var iouT = outs["iou_scores"]; var objT = outs["object_score_logits"];
        using var stage = _acc.Allocate1D<float>(MaskCount + 1);
        stage.View.SubView(0, MaskCount).CopyFrom(iouT.Data.SubView(0, MaskCount));
        stage.View.SubView(MaskCount, 1).CopyFrom(objT.Data.SubView(0, 1));
        var scores = await stage.CopyToHostAsync<float>(0, MaskCount + 1).ConfigureAwait(false);   // also completes the queued work above
        _decoder.ReturnOutputs(outs);
        return new Sam2Prediction { IouScores = scores.Take(MaskCount).ToArray(), ObjectScore = scores[MaskCount] };
    }

    /// <summary>Preprocessing parameters (one kernel).</summary>
    public struct PrepParams
    {
        /// <summary>Source size.</summary>
        public int SrcW, SrcH;
        /// <summary>Output side.</summary>
        public int Size;
        /// <summary>Source pixels per output pixel, per axis.</summary>
        public float ScaleX, ScaleY;
        /// <summary>Mean per channel.</summary>
        public float M0, M1, M2;
        /// <summary>1 / std per channel.</summary>
        public float I0, I1, I2;
    }

    // One thread per output value (c, y, x): PIL's antialiased bilinear (triangle filter, support max(scale, 1), weights normalised per axis).
    // At scale 1 it is an exact copy. RGBA packed with R in the low byte.
    private static void PrepImpl(Index1D idx, ArrayView1D<int, Stride1D.Dense> rgba, ArrayView1D<float, Stride1D.Dense> o, PrepParams p)
    {
        int hw = p.Size * p.Size;
        int c = idx / hw, rem = idx - c * hw;
        int oy = rem / p.Size, ox = rem - oy * p.Size;
        float ssx = p.ScaleX > 1f ? p.ScaleX : 1f, ssy = p.ScaleY > 1f ? p.ScaleY : 1f;
        float cx = (ox + 0.5f) * p.ScaleX, cy = (oy + 0.5f) * p.ScaleY;
        int x0 = (int)(cx - ssx + 0.5f), x1 = (int)(cx + ssx + 0.5f);
        int y0 = (int)(cy - ssy + 0.5f), y1 = (int)(cy + ssy + 0.5f);
        if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
        if (x1 > p.SrcW) x1 = p.SrcW; if (y1 > p.SrcH) y1 = p.SrcH;
        int shift = c * 8;
        float acc = 0f, wySum = 0f, wxSum = 0f;
        for (int x = x0; x < x1; x++) { float d = (x - cx + 0.5f) / ssx; if (d < 0f) d = -d; wxSum += d < 1f ? 1f - d : 0f; }
        for (int y = y0; y < y1; y++)
        {
            float dy = (y - cy + 0.5f) / ssy; if (dy < 0f) dy = -dy;
            float wy = dy < 1f ? 1f - dy : 0f;
            if (wy == 0f) continue;
            wySum += wy;
            float row = 0f;
            for (int x = x0; x < x1; x++)
            {
                float d = (x - cx + 0.5f) / ssx; if (d < 0f) d = -d;
                if (d < 1f) row += (1f - d) * ((rgba[y * p.SrcW + x] >> shift) & 0xFF);
            }
            acc += wy * row;
        }
        float v = acc / (wySum * wxSum) / 255f;
        float m = c == 0 ? p.M0 : c == 1 ? p.M1 : p.M2;
        float inv = c == 0 ? p.I0 : c == 1 ? p.I1 : p.I2;
        o[idx] = (v - m) * inv;
    }

    // One thread per output (k, y, x): bilinear (align_corners = false) from the k-th 256 x 256 logit map, then a sigmoid. One store per thread.
    private static void PostImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<float, Stride1D.Dense> o, int w, int h)
    {
        int hw = w * h;
        int k = idx / hw, rem = idx - k * hw;
        int y = rem / w, x = rem - y * w;
        float fx = (x + 0.5f) * MaskSize / w - 0.5f, fy = (y + 0.5f) * MaskSize / h - 0.5f;
        if (fx < 0f) fx = 0f; if (fy < 0f) fy = 0f;
        int x0 = (int)fx, y0 = (int)fy;
        int x1 = x0 + 1 < MaskSize ? x0 + 1 : MaskSize - 1, y1 = y0 + 1 < MaskSize ? y0 + 1 : MaskSize - 1;
        float ax = fx - x0, ay = fy - y0;
        int b = k * MaskSize * MaskSize;
        float top = logits[b + y0 * MaskSize + x0] * (1f - ax) + logits[b + y0 * MaskSize + x1] * ax;
        float bot = logits[b + y1 * MaskSize + x0] * (1f - ax) + logits[b + y1 * MaskSize + x1] * ax;
        float l = top * (1f - ay) + bot * ay;
        o[idx] = 1f / (1f + MathF.Exp(-l));
    }

    /// <summary>Free the buffers (and the sessions when owned).</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _pixels.Dispose(); _empty.Dispose();
        if (_owns) { _encoder.Dispose(); _decoder.Dispose(); }
    }
}
