using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Flux2;
using SpawnDev.ILGPU.ML.Hub;

namespace SpawnDev.ILGPU.ML.Flux3;

/// <summary>What to draw with FLUX 3.</summary>
public sealed class Flux3Request
{
    /// <summary>The caption the DiT is conditioned on. The model is trained on full scene captions (the authors' prompt upsampler writes them): a short prompt gives generic pictures.</summary>
    public string Caption { get; init; } = "";
    public int Seed { get; init; }
    /// <summary>Picture width and height in pixels, multiples of 16, 64..4096 (0 = 1024).</summary>
    public int Width { get; init; }
    public int Height { get; init; }
    /// <summary>Euler steps of the distilled flow-map model (16).</summary>
    public int Steps { get; init; } = 16;
    /// <summary>The schedule's shift: t = a * s / (1 + (a - 1) s). The reference code samples with 16.</summary>
    public float Alpha { get; init; } = 16f;
    /// <summary>Start latents [(Height/16) * (Width/16), 128] to use instead of seeded noise (tests feed the reference's).</summary>
    public float[]? Noise { get; init; }
    /// <summary>Up to <see cref="Flux3Pipeline.MaxReferences"/> pictures the result is conditioned on (edits, compositions): each is prepared like the reference code does (above 1024 x 1024 pixels it is shrunk, then centre-cropped to multiples of 16), encoded by the
    /// autoencoder and fed to the transformer as <c>image_cond</c> tokens with the position id l = -(1 + i). Needs the VAE encoder (<see cref="Flux3Pipeline.VaeEncoderFactory"/>).</summary>
    public IReadOnlyList<Flux2ReferenceImage>? References { get; init; }
    /// <summary>Called with (stage, step, steps) as the run moves along.</summary>
    public Action<string, int, int>? Progress { get; init; }
    /// <summary>Return the picture on the device (<see cref="Flux2Image.DeviceImage"/>: ComfyUI's IMAGE, owned by the caller) instead of <see cref="Flux2Image.Rgba"/> bytes: nothing is read back.</summary>
    public bool DeviceImage { get; init; }
    /// <summary>
    /// Stops the run with an <see cref="OperationCanceledException"/>: inside a weight load or its download, before each stage and denoise step, between the tiles of a large picture's decode and between pictures. The device
    /// holds then what a finished run leaves there, so the next run starts as after a finished one. (A transformer that comes from <see cref="Flux3Pipeline.Residency"/> is loaded to its end first: others may wait for it.)
    /// </summary>
    public CancellationToken Cancel { get; init; }
}

/// <summary>
/// FLUX 3 Image Klein (distilled, flow map) text to image: the Qwen3-VL text tower encodes the caption, the 5.6B flow-map transformer integrates 16 Euler steps from noise
/// (<see cref="Flux3Transformer"/>), the 16x autoencoder decodes. The three models never share the GPU: each is loaded, run and disposed in turn. Code Apache-2.0; weights under the FLUX Kommunity License.
/// </summary>
public sealed class Flux3Pipeline : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Qwen2Tokenizer _tokenizer;
    private Func<CancellationToken, Task<Flux2Weights>> _textWeights, _ditWeights;      // the token is the run's (Flux3Request.Cancel); a caller's own factories take none
    private readonly Flux2Pipeline _vae;       // the autoencoder is the FLUX.2 one in layout: decoder graph, batch-norm statistics, tiled decode (its own weights)
    private readonly Flux3Config _config;

    public Flux3Pipeline(Accelerator accelerator, Qwen2Tokenizer tokenizer, Func<Task<Flux2Weights>> textEncoderWeights, Func<Task<Flux2Weights>> transformerWeights,
        InferenceSession vaeDecoder, Flux2VaeNorm vaeNorm, Flux3Config? config = null)
    {
        _acc = accelerator; _tokenizer = tokenizer; _textWeights = _ => textEncoderWeights(); _ditWeights = _ => transformerWeights(); _config = config ?? new Flux3Config();
        _residencyTag = ModelResidency.NewTag(nameof(Flux3Pipeline));
        ResidencyKey = _residencyTag + "/transformer";
        _vae = new Flux2Pipeline(accelerator, null!, null!, null!, vaeDecoder, vaeNorm);
    }

    /// <summary>The most reference pictures one request takes.</summary>
    public const int MaxReferences = 10;

    /// <summary>Builds the VAE encoder's session for a picture of (height, width) pixels (the graph is fixed-shape): needed for <see cref="Flux3Request.References"/>. <see cref="CreateAsync"/> sets it; null = references unsupported.</summary>
    /// <summary>
    /// Side of the latent square the decoder's graph is built for (<see cref="CreateAsync"/>'s <c>vaeTileLatent</c>); larger pictures decode in overlapping tiles of it. The decoder's working memory is about 3.2 GB for a
    /// 64-cell tile (a 512 px picture in one piece) and falls with the tile's area: 48 cells = 1.8 GB (35.7 dB from the whole decode on CUDA, measured), 32 cells = 0.8 GB (29.9 dB), at the cost of overlap work.
    /// NOT understood yet: a 48-cell decoder lost the WebGPU device on Chrome 151 at the first tile (2 of 2 runs, 6.5 GB in use, a 64-cell decoder ran through 4 pictures), so the browser demo keeps 64.
    /// </summary>
    public int VaeTileLatent { get => _vae.VaeTileLatent; set => _vae.VaeTileLatent = value; }

    public Func<int, int, Task<InferenceSession>>? VaeEncoderFactory { get => _vae.VaeEncoderFactory; set => _vae.VaeEncoderFactory = value; }

    public const string TokenizerFile = "tokenizer.json", NormFile = "vae_norm.json", VaeFile = "vae_decoder.onnx", VaeEncoderFile = "vae_encoder.onnx";

    /// <summary>The stage files for 4-bit (default: 5.7 GB in all, 3.5 GB on the GPU at a time) or 8-bit weights (near lossless, 10.3 GB, 6.2 GB at a time: a desktop GPU's choice).</summary>
    public static (string Encoder, string Transformer) StageFiles(int bits) => bits == 8 ? ("text_encoder_q8.safetensors", "transformer_q8.safetensors") : ("text_encoder_q4.safetensors", "transformer_q4.safetensors");

    /// <summary>Files a run reads, as (repo, path): for storage planning (<see cref="RangeStreamModelSource.PlanCacheAsync(IEnumerable{ValueTuple{string, string}}, long, CancellationToken)"/>).</summary>
    public static IReadOnlyList<(string Repo, string Path)> HubFiles(string repo, bool references = false, int bits = 4)
    {
        var (enc, tr) = StageFiles(bits);
        return references ? new[] { (repo, enc), (repo, tr), (repo, VaeFile), (repo, VaeEncoderFile) } : new[] { (repo, enc), (repo, tr), (repo, VaeFile) };
    }

    /// <summary>
    /// Build the pipeline from a model source holding the export (<c>LostBeard/flux-3-image-klein-q4-ILGPU</c> layout: the stage files, <see cref="VaeFile"/>, <see cref="NormFile"/>, <see cref="TokenizerFile"/>).
    /// Only the tokenizer, the batch-norm statistics and the small decoder are loaded now (the decoder stays resident, ~200 MB); the two big stages stream in when a run needs them and leave when it is done with them.
    /// </summary>
    public static async Task<Flux3Pipeline> CreateAsync(Accelerator accelerator, IModelSource source, string repo, Action<string, int>? onProgress = null, CancellationToken cancellationToken = default, int bits = 4, int vaeTileLatent = 64)
    {
        if (vaeTileLatent < 16 || vaeTileLatent > 64 || vaeTileLatent % 2 != 0) throw new ArgumentOutOfRangeException(nameof(vaeTileLatent), "An even tile of 16 to 64 latent cells");
        onProgress?.Invoke("tokenizer", 0);
        var tok = new Qwen2Tokenizer(System.Text.Encoding.UTF8.GetString(await source.FetchBytesAsync(repo, TokenizerFile, cancellationToken)));
        var norm = Flux2VaeNorm.FromJson(System.Text.Encoding.UTF8.GetString(await source.FetchBytesAsync(repo, NormFile, cancellationToken)));
        onProgress?.Invoke("tokenizer", 100);
        InferenceSession vae;
        await using (var s = await source.OpenAsync(repo, VaeFile, cancellationToken))
            vae = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, s, onProgress: (st, pct) => onProgress?.Invoke("vae:" + st, pct),
                inputShapes: new Dictionary<string, int[]> { ["latents"] = new[] { 1, 32, vaeTileLatent, vaeTileLatent } }, ct: cancellationToken);
        var (encoderFile, transformerFile) = StageFiles(bits);
        var pipe = new Flux3Pipeline(accelerator, tok, null!, null!, vae, norm)
        {
            // the run's token, not this method's
            _textWeights = ct => Flux2Weights.LoadAsync(accelerator, source, repo, encoderFile, ct),
            _ditWeights = ct => Flux2Weights.LoadAsync(accelerator, source, repo, transformerFile, ct),
        };
        pipe.VaeTileLatent = vaeTileLatent;
        pipe._vae.LoadVaeEncoder = async (h, w, ct) =>
        {
            await using var es = await source.OpenAsync(repo, VaeEncoderFile, ct);
            return await InferenceSession.CreateFromOnnxStreamAsync(accelerator, es, inputShapes: new Dictionary<string, int[]> { ["image"] = new[] { 1, 3, h, w } }, ct: ct);
        };
        return pipe;
    }

    /// <summary>
    /// The reference pictures as <c>image_cond</c> inputs: their autoencoder tokens one after the other [N, 128] and their position ids [N, 4] = (0, row / 2, column / 2, -(1 + i)).
    /// </summary>
    public async Task<(float[] Tokens, float[] Ids)> EncodeReferencesAsync(IReadOnlyList<Flux2ReferenceImage>? references, Action<int, int>? progress = null)
    {
        var (tokens, ids) = await EncodeReferencesDeviceAsync(references, progress);
        if (tokens == null) return (Array.Empty<float>(), ids);
        using (tokens) return (await tokens.View.CopyToHostAsync(), ids);
    }

    /// <summary>
    /// <see cref="EncodeReferencesAsync"/> with the tokens left on the device ([tokens, 128] of every reference back to back, a buffer the caller owns; null for none) and their position
    /// ids (small, host). A reference given on the device (<see cref="Flux2ReferenceImage.Image01"/>) never crosses to the host.
    /// </summary>
    public Task<(MemoryBuffer1D<float, Stride1D.Dense>? Tokens, float[] Ids)> EncodeReferencesDeviceAsync(IReadOnlyList<Flux2ReferenceImage>? references, Action<int, int>? progress = null) => EncodeReferencesDeviceAsync(references, progress, default);

    private async Task<(MemoryBuffer1D<float, Stride1D.Dense>? Tokens, float[] Ids)> EncodeReferencesDeviceAsync(IReadOnlyList<Flux2ReferenceImage>? references, Action<int, int>? progress, CancellationToken cancel)
    {
        if (references == null || references.Count == 0) return (null, Array.Empty<float>());
        if (references.Count > MaxReferences) throw new ArgumentException($"At most {MaxReferences} reference images");
        var parts = new List<MemoryBuffer1D<float, Stride1D.Dense>>(); var ids = new List<float>();
        try
        {
            for (int r = 0; r < references.Count; r++)
            {
                progress?.Invoke(r, references.Count);
                var (t, rows, cols) = await _vae.EncodeReferenceToDeviceAsync(references[r], cancel);
                parts.Add(t); ids.AddRange(ImageIds(rows, cols, -(1 + r)));
            }
            if (parts.Count == 1) { var only = parts[0]; parts.Clear(); return (only, ids.ToArray()); }
            var all = _acc.Allocate1D<float>(parts.Sum(b => b.Length));
            long at = 0;
            foreach (var b in parts) { all.View.SubView(at, b.Length).CopyFrom(b.View); at += b.Length; }
            await _acc.SynchronizeAsync();                                                   // the parts go below
            return (all, ids.ToArray());
        }
        finally { foreach (var b in parts) b.Dispose(); }
    }

    /// <summary>The Qwen3-VL chat template for a caption: user turn, generation prompt, no thinking block.</summary>
    public static string ChatPrompt(string caption) => "<|im_start|>user\n" + caption + "<|im_end|>\n<|im_start|>assistant\n";

    /// <summary>Token ids of the chat-templated caption padded on the right with the pad token to a multiple of 80 (at most 4096), and the number of real tokens.</summary>
    public (int[] Ids, int Real) Tokenize(string caption)
    {
        var ids = _tokenizer.Encode(ChatPrompt(caption));
        int real = Math.Min(ids.Length, Flux3TextEncoder.MaxTokens);
        int len = Flux3TextEncoder.PaddedLength(real);
        var padded = new int[len];
        for (int i = 0; i < len; i++) padded[i] = i < real ? ids[i] : _tokenizer.PadId;
        return (padded, real);
    }

    /// <summary>Position ids of a rows x columns grid of picture tokens as the reference builds them: (0, row / 2, column / 2, 0).</summary>
    public static float[] ImageIds(int rows, int columns, float l = 0f)
    {
        var ids = new float[rows * columns * 4];
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < columns; x++) { int o = (y * columns + x) * 4; ids[o + 1] = y * 0.5f; ids[o + 2] = x * 0.5f; ids[o + 3] = l; }
        return ids;
    }

    /// <summary>The Euler schedule: t_i = a * s_i / (1 + (a - 1) s_i) with s linear from 1 to 0 (steps + 1 values).</summary>
    public static double[] Schedule(int steps, double alpha)
    {
        var t = new double[steps + 1];
        for (int i = 0; i <= steps; i++) { double s = 1.0 - (double)i / steps; t[i] = alpha * s / (1.0 + (alpha - 1.0) * s); }
        return t;
    }

    private string? _cachedCaption;
    private MemoryBuffer1D<float, Stride1D.Dense>? _cachedTextDev; private int _cachedTextTokens;     // the last caption's rows, on the device (6.5 MB at 80 tokens, 335 MB at 4096)
    private Flux2ReferenceImage[]? _cachedRefs;
    private (MemoryBuffer1D<float, Stride1D.Dense>? Tokens, float[] Ids) _cachedRefTokens = (null, Array.Empty<float>());     // on the device (a few MB per reference)

    private async Task CacheTextAsync(string caption, CancellationToken cancel)
    {
        var (rows, tokens) = await EncodeTextDeviceAsync(caption, cancel);
        _cachedTextDev?.Dispose();
        _cachedCaption = caption; _cachedTextDev = rows; _cachedTextTokens = tokens;
    }

    /// <summary>The caption's conditioning rows [tokens, 20480] and the token count (the text encoder is loaded for the call and freed after it).</summary>
    public async Task<(float[] Rows, int Tokens)> EncodeTextAsync(string caption)
    {
        var (rows, tokens) = await EncodeTextDeviceAsync(caption);
        using (rows) return (await rows.View.CopyToHostAsync(), tokens);
    }

    /// <summary><see cref="EncodeTextAsync"/> with the rows left on the device, in a buffer the caller owns.</summary>
    public Task<(MemoryBuffer1D<float, Stride1D.Dense> Rows, int Tokens)> EncodeTextDeviceAsync(string caption) => EncodeTextDeviceAsync(caption, default);

    private async Task<(MemoryBuffer1D<float, Stride1D.Dense> Rows, int Tokens)> EncodeTextDeviceAsync(string caption, CancellationToken cancel)
    {
        var (ids, real) = Tokenize(caption);
        using var w = await _textWeights(cancel);
        cancel.ThrowIfCancellationRequested();
        using var enc = new Flux3TextEncoder(_acc, w, ids.Length);
        enc.Encode(ids, real);
        var rows = _acc.Allocate1D<float>((long)ids.Length * Flux3TextEncoder.EmbedWidth);
        rows.View.CopyFrom(enc.Output.SubView(0, rows.Length));
        await _acc.SynchronizeAsync();                                                       // the encoder is disposed on return
        return (rows, ids.Length);
    }

    public Task<Flux2Image> RunAsync(Flux3Request request) => RunAsync(request, null);

    /// <summary>Draw with precomputed text rows (tests feed the reference's); null encodes the caption.</summary>
    public async Task<Flux2Image> RunAsync(Flux3Request request, (float[] Rows, int Tokens)? text)
    {
        var result = await RunCoreAsync(request, text).ConfigureAwait(false);
        // First complete run = this model's warm-up: free ILGPU's compiler caches once (CompilerCachePolicy, browser backends by default).
        CompilerCachePolicy.OnFirstRun(ref _compilerCachesReleased, _acc);
        return result;
    }

    private bool _compilerCachesReleased;

    private async Task<Flux2Image> RunCoreAsync(Flux3Request request, (float[] Rows, int Tokens)? text)
    {
        int width = request.Width > 0 ? request.Width : 1024, height = request.Height > 0 ? request.Height : 1024;
        if (width % 16 != 0 || height % 16 != 0 || width < 64 || height < 64 || width > 4096 || height > 4096) throw new ArgumentException("Width and height must be multiples of 16 between 64 and 4096");
        int rows = height / 16, cols = width / 16, nImg = rows * cols;
        var cancel = request.Cancel;
        cancel.ThrowIfCancellationRequested();
        // every stage and step begins here, with nothing queued on the device: the place where a stop is safe
        void Report(string s, int i, int n) { request.Progress?.Invoke(s, i, n); cancel.ThrowIfCancellationRequested(); }

        var clock = System.Diagnostics.Stopwatch.StartNew(); var timings = new List<(string Stage, double Seconds)>(); double mark = 0;
        void Lap(string stage) { double now = clock.Elapsed.TotalSeconds; timings.Add((stage, now - mark)); mark = now; }
        Report("text encoder", 0, 1);
        // the conditioning of the last caption is kept (host memory, 6.5 MB for 80 tokens): further pictures of the same caption (other seeds) skip loading and running the 2.3 GB text encoder
        // given rows (tests feed the reference's) go up once for this call; otherwise the caption's rows on the device
        using var givenText = text is { } tx ? _acc.Allocate1D(tx.Rows) : null;
        if (givenText == null && (_cachedCaption != request.Caption || _cachedTextDev == null)) await CacheTextAsync(request.Caption, cancel);
        var textDev = givenText?.View ?? _cachedTextDev!.View.SubView(0, (long)_cachedTextTokens * Flux3TextEncoder.EmbedWidth);
        int nTxt = text?.Tokens ?? _cachedTextTokens;

        // likewise the reference pictures' tokens (kept on the device), while the same picture objects are passed
        bool sameRefs = request.References != null && _cachedRefs != null && request.References.Count == _cachedRefs.Length && request.References.Zip(_cachedRefs, ReferenceEquals).All(x => x);
        if (!sameRefs)
        {
            var encoded = await EncodeReferencesDeviceAsync(request.References, (i, n) => Report("reference", i, n), cancel);
            _cachedRefTokens.Tokens?.Dispose();
            _cachedRefs = request.References?.ToArray(); _cachedRefTokens = encoded;
        }
        var (condDev, condIdArray) = _cachedRefTokens;
        Lap("text + references");
        int nCond = (int)((condDev?.Length ?? 0) / Flux3Config.InChannels);

        var latents = request.Noise?.ToArray() ?? Flux2Pipeline.GaussianNoise(nImg * Flux3Config.InChannels, request.Seed);
        var imageIds = ImageIds(rows, cols);
        var textIds = new float[nTxt * 4]; for (int i = 0; i < nTxt; i++) textIds[i * 4 + 3] = i;
        var schedule = Schedule(request.Steps, request.Alpha);
        Report("transformer", 0, 1);
        ModelLease<Flux2Weights>? lease = Residency == null ? null : await Residency.AcquireAsync(ResidencyKey, () => _ditWeights(default), tag: _residencyTag);      // without the token: others may wait for this load
        var w = lease?.Model ?? _resident ?? await _ditWeights(cancel);
        Lap("transformer weights (load)");
        MemoryBuffer1D<float, Stride1D.Dense> vaeIn;
        try
        {
            if (lease == null && KeepTransformerResident) _resident = w;
            cancel.ThrowIfCancellationRequested();
            using var tr = new Flux3Transformer(_acc, w, _config, nImg, nCond, nTxt);
            // the caption, references and rotary tables go up once; the latents stay on the device through every step (an Euler kernel updates them): nothing crosses to the CPU until the picture is done
            tr.Prepare(condDev?.View ?? default, textDev, imageIds, condIdArray, textIds);
            tr.UploadLatents(latents);
            for (int i = 0; i < request.Steps; i++)
            {
                Report("denoise", i, request.Steps);
                tr.Step((float)schedule[i], (float)schedule[i + 1]);
                tr.Euler((float)(schedule[i + 1] - schedule[i]));
                await _acc.SynchronizeAsync();                       // a wait, not a read-back: paces the command queue and lets the page report the step
            }
            vaeIn = _vae.ToVaeInput(tr.Latents, rows, cols);                 // the latents stay on the device into the decoder's input (they were read back and uploaded again)
            await _acc.SynchronizeAsync();                                   // the transformer is disposed below: its latents are read first
            Lap($"{request.Steps} steps");
        }
        finally
        {
            if (lease != null) await lease.DisposeAsync();
            else if (!KeepTransformerResident) { if (ReferenceEquals(w, _resident)) _resident = null; w.Dispose(); }
        }
        Flux2Image picture;
        using (vaeIn)
            try { Report("vae", 0, 1); picture = await _vae.DecodeCoreAsync(vaeIn.View, rows, cols, null, request.DeviceImage, cancel); }
            finally { _vae.ReleaseDecoderMemory(); }                     // the decoder's feature maps would stay parked beside the next picture's transformer
        Lap("vae decode");
        LastTimings = timings;
        return picture;
    }

    /// <summary>Seconds each stage of the last <see cref="RunAsync(Flux3Request, ValueTuple{float[], int}?)"/> took (text and references: 0 when cached; transformer load: 0 when resident; the steps; the VAE decode).</summary>
    public IReadOnlyList<(string Stage, double Seconds)> LastTimings { get; private set; } = Array.Empty<(string, double)>();

    /// <summary>
    /// Keep the transformer's weights on the device after a run, so the next picture skips the load (3.5 GB at 4 bits: about a minute in a browser). Off by default because the weights hold GPU memory until
    /// <see cref="ReleaseResident"/> (or <see cref="Dispose"/>) frees them.
    /// </summary>
    /// <remarks>
    /// A Chrome bug to know about when debugging (<c>Plans/chrome-151-resident-flux3-device-loss-2026-10-20.md</c>): MEASURED 2026-10-20, RTX 4070 12 GB, Release (interpreted) demo build, on Chrome 151.0.7922.174 with the weights resident
    /// the GPU process died ("died due to out of memory", no crash dump) on the FIRST denoise step of the THIRD picture, 5 of 5 runs; the same build passed on Chromium 153.0.8010.12. Update Chrome rather than work around it.
    /// </remarks>
    public bool KeepTransformerResident { get; set; }

    private Flux2Weights? _resident;

    /// <summary>
    /// The application's <see cref="ModelResidency"/> (one per accelerator). With one, the transformer's weights are leased from it for each run and stay on the device while there is room: the manager
    /// drops them when another model needs the room and them are loaded again on the next run. <see cref="KeepTransformerResident"/> applies only without one. Dispose releases what this pipeline holds there.
    /// </summary>
    public ModelResidency? Residency { get; set; }

    /// <summary>What <see cref="Residency"/> knows the transformer's weights by; pipelines given the same key share them. Default: this pipeline's own.</summary>
    public string ResidencyKey { get; set; }
    private readonly string _residencyTag;

    /// <summary>Free the transformer weights kept by <see cref="KeepTransformerResident"/>.</summary>
    public void ReleaseResident() { _resident?.Dispose(); _resident = null; }

    public void Dispose() { Residency?.ReleaseLater(_residencyTag); ReleaseResident(); _cachedRefTokens.Tokens?.Dispose(); _cachedRefTokens = (null, Array.Empty<float>()); _cachedRefs = null; _cachedTextDev?.Dispose(); _cachedTextDev = null; _vae.Dispose(); }
}
