using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.SafeTensors;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.Wan;

/// <summary>The Wan 2.2 TI2V-5B files (the exports of tools/wan-harness/reference: DiT bf16 / 8-bit / 4-bit, VAE fp16, umT5 bf16, the tokenizer), as names the pipeline model source resolves: paths on disk for a local folder, file names within the repo for the hub.</summary>
public sealed class Wan22Paths
{
    /// <summary><c>wan22_ti2v_5b_dit_bf16.safetensors</c> (10 GB), <c>..._q8</c> (5.6 GB, lossless in practice) or <c>..._q4</c> (3.1 GB).</summary>
    public required string Dit { get; init; }
    /// <summary><c>wan22_vae_f16.safetensors</c> (1.4 GB).</summary>
    public required string Vae { get; init; }
    /// <summary><c>umt5_xxl_enc_q8.safetensors</c> (6.4 GB) or <c>umt5_xxl_enc_bf16.safetensors</c> (11.4 GB), streamed layer by layer.</summary>
    public required string TextEncoder { get; init; }
    /// <summary>The umT5 <c>tokenizer.json</c>, or a umT5 <c>.safetensors</c> file that carries the SentencePiece model (ComfyUI's do).</summary>
    public required string Tokenizer { get; init; }

    /// <summary>
    /// ComfyUI's repackaged Wan 2.2 TI2V-5B files (Comfy-Org/Wan_2.2_ComfyUI_Repackaged) in a ComfyUI <c>models</c> folder: <c>diffusion_models/</c>, <c>vae/</c> and
    /// <c>text_encoders/</c>. All three load as they are; the tokenizer is read from the umT5 file itself, so no google/umt5-xxl download is needed.
    /// <paramref name="textEncoder"/> may be <c>umt5_xxl_fp8_e4m3fn_scaled.safetensors</c> (6.7 GB).
    /// </summary>
    public static Wan22Paths ComfyUI(string modelsFolder, string dit = "wan2.2_ti2v_5B_fp16.safetensors", string vae = "wan2.2_vae.safetensors", string textEncoder = "umt5_xxl_fp16.safetensors")
    {
        string te = Path.Combine(modelsFolder, "text_encoders", textEncoder);
        return new() { Dit = Path.Combine(modelsFolder, "diffusion_models", dit), Vae = Path.Combine(modelsFolder, "vae", vae), TextEncoder = te, Tokenizer = te };
    }

    /// <summary>
    /// The file names a model repo holds (relative, forward slashes). <see cref="Wan22Pipeline.DefaultRepo"/> on models.spawndev.com serves the 8-bit and 4-bit DiT, the VAE,
    /// the 8-bit umT5 (the 11.4 GB bf16 one is not hosted) and the tokenizer, so the text encoder defaults to the 8-bit file, as <c>LtxPaths.InRepo</c> does. It defaulted to the
    /// bf16 file until 2026-11-11, which the host answers 404 for: a default repo load failed at the text encoder (found by SpawnGen). The 8-bit umT5 is as faithful as the bf16
    /// one: 2.6e-2 to 3.4e-2 against the bf16 reference versus 2.3e-2, the reference itself 2.2e-2 to 2.8e-2 from exact math; the whole pipeline's decoded video 0.11 relRMS
    /// with it (Docs/video.md, <c>Wan_UmT5_Quantized_MatchesReference</c>).
    /// </summary>
    public static Wan22Paths InRepo(string dit = "wan22_ti2v_5b_dit_q8.safetensors", string textEncoder = "umt5_xxl_enc_q8.safetensors") => new()
    {
        Dit = dit, Vae = "wan22_vae_f16.safetensors", TextEncoder = textEncoder, Tokenizer = "google/umt5-xxl/tokenizer.json",
    };

    /// <summary>The DiT file for a precision: "bf16" (10 GB), "q8" (5.6 GB, lossless in practice) or "q4" (3.1 GB).</summary>
    public static string DitFile(string precision) => $"wan22_ti2v_5b_dit_{precision}.safetensors";
    /// <summary>The umT5 file for a precision: "bf16" (11.4 GB) or "q8" (6.4 GB).</summary>
    public static string TextEncoderFile(string precision) => $"umt5_xxl_enc_{precision}.safetensors";

    /// <summary>The conventional layout of one folder on disk: the file names the exporters write.</summary>
    public static Wan22Paths InFolder(string folder, string dit = "wan22_ti2v_5b_dit_q8.safetensors", string textEncoder = "umt5_xxl_enc_bf16.safetensors") => new()
    {
        Dit = Path.Combine(folder, dit), Vae = Path.Combine(folder, "wan22_vae_f16.safetensors"), TextEncoder = Path.Combine(folder, textEncoder),
        Tokenizer = Path.Combine(folder, "google", "umt5-xxl", "tokenizer.json"),
    };
}

/// <summary>The sampler: <see cref="UniPC"/> is the reference's (50 steps with guidance); <see cref="FewStep"/> is what a step-distilled model (Wan2.2-TI2V-5B-Turbo, trained with Self-Forcing / DMD)
/// is sampled with: predict x0 from the velocity, then re-noise it with FRESH noise to the next sigma (the last step returns x0).</summary>
public enum WanSampler { UniPC, FewStep }

/// <summary>One denoising step's x0 estimate (<c>x - sigma * v</c>) for a live preview: [48, Frames, Height, Width] channel-first, model space (<see cref="LatentPreview.Wan"/>).</summary>
public sealed record WanPreview(int Step, int Steps, float[] X0, int Frames, int Height, int Width);

/// <summary>What to generate.</summary>
public sealed class WanRequest
{
    public required string Prompt { get; init; }
    /// <summary>What to steer away from; null = the reference's default negative prompt.</summary>
    public string? NegativePrompt { get; init; }
    /// <summary>Output size, multiples of 32 (the DiT works on 1x2x2 patches of a 16x downsampled latent). The model's own sizes are 1280x704 and 704x1280.</summary>
    public int Width { get; init; } = 1280;
    public int Height { get; init; } = 704;
    /// <summary>Frame count, 4n + 1 (121 = five seconds at 24 fps).</summary>
    public int Frames { get; init; } = 121;
    public int Steps { get; init; } = 50;
    /// <summary>Classifier-free guidance scale. 1 (or less) runs ONE DiT forward per step and never encodes the negative prompt: what a guidance-distilled model (Wan2.2-TI2V-5B-Turbo) wants.</summary>
    public double GuidanceScale { get; init; } = 5.0;
    public double Shift { get; init; } = 5.0;
    public long Seed { get; init; } = 42;
    /// <summary>The sampler; <see cref="WanSampler.FewStep"/> with 4 steps and guidance 1 for the Turbo model.</summary>
    public WanSampler Sampler { get; init; } = WanSampler.UniPC;
    /// <summary>Starting noise [48, F/4 + 1, H/16, W/16] to use instead of one drawn from <see cref="Seed"/> (to reproduce another implementation's run exactly).</summary>
    public float[]? InitialNoise { get; init; }
    /// <summary>Log the time of every VAE decoder stage to the console (<c>[Wan] vae</c> lines).</summary>
    public bool Trace { get; init; }
    /// <summary>
    /// Decode in spatial tiles (diffusers' <c>AutoencoderKLWan.enable_tiling()</c>: 256 px tiles, 192 px stride; <see cref="WanVae.DecodeTiledAsync"/>): device memory follows the
    /// tile instead of the frame, so 720p decodes on an 8 GB card. The reference's own tiled mode, not the same numbers as the untiled decode (1.8e-2 apart in the reference).
    /// Not needed for the buffer limit: the default decode tiles EXACTLY on its own when a frame would pass it (<see cref="WanVae.TileHalo"/>, the same numbers as one frame).
    /// </summary>
    public bool TiledDecode { get; init; }
    /// <summary>
    /// Return the frames as RGBA bytes (<see cref="WanVideo.FramesRgba"/>, converted on the device a chunk at a time) instead of the float data: a quarter of the memory and no host
    /// array the size of the whole clip (the browser's .NET heap). With <see cref="TiledDecode"/> the conversion runs on the host after the tiles are blended.
    /// </summary>
    public bool RgbaFrames { get; init; }
    /// <summary>
    /// Return the frames on the device (<see cref="WanVideo.DeviceFrames"/>: [F, H, W, 3] in 0..1, ComfyUI's IMAGE, owned by the caller) instead of host data: every decoded chunk
    /// is converted on the device into one buffer and nothing is read back. Takes precedence over <see cref="RgbaFrames"/>.
    /// </summary>
    public bool DeviceFrames { get; init; }
    /// <summary>Optional first frame (image-to-video): RGB bytes, 3 per pixel, row-major; resized and centre-cropped to the output size.</summary>
    public byte[]? ImageRgb { get; init; }
    public int ImageWidth { get; init; }
    public int ImageHeight { get; init; }
    /// <summary>
    /// MagCache (<see cref="WanMagCache"/>): skip the transformer's blocks on calls whose residual is predicted by the calibrated magnitude ratios, null = every call runs.
    /// For the standard many-step sampler (its ratios are the 50-step UniPC run's); not for the 4-step Turbo model. Costs one [tokens, 3072] buffer per guidance branch.
    /// </summary>
    public WanMagCache? MagCache { get; init; }
    /// <summary>Measure MagCache's calibration ratios on this run (every call runs; <see cref="WanVideo.MagRatios"/>): to calibrate a model, a sampler or a size.</summary>
    public bool MeasureMagRatios { get; init; }
}

/// <summary>The result: frames as floats in [-1, 1], channel-first [3, Frames, Height, Width] (the VAE's own layout).</summary>
public sealed class WanVideo : IDisposable
{
    /// <summary>The frames [3, Frames, Height, Width] channel-first in [-1, 1]; empty when the pipeline was asked for <see cref="FramesRgba"/> or <see cref="DeviceFrames"/> instead.</summary>
    public required float[] Data { get; init; }
    /// <summary>
    /// The frames on the pipeline's accelerator when the request asked for them (<c>DeviceFrames</c>) and they fit one device buffer: [Frames, Height, Width, 3] channel-last in 0..1 =
    /// clamp((x + 1) / 2, 0, 1) of the decoder's [-1, 1] output (ComfyUI's VAEDecode and its IMAGE type). Nothing was read back to the host. The caller owns it: <see cref="Dispose"/> frees it.
    /// Null when the clip is larger than one buffer of the device (<see cref="Accelerator.MaxBufferLengthInBytes"/>): <see cref="DeviceFrameParts"/> always has them.
    /// </summary>
    public MemoryBuffer1D<float, Stride1D.Dense>? DeviceFrames { get => _parts is { Count: 1 } p ? p[0] : null; init => _parts = value == null ? null : new[] { value }; }
    /// <summary>
    /// The device frames as consecutive buffers of whole frames, each [n, Height, Width, 3] (n = its length / (3 Width Height)) and within the device's buffer limit: one buffer when
    /// the clip fits one (the same buffer as <see cref="DeviceFrames"/>), several when it does not (the LTX decoder at sizes past the limit). The caller owns them: <see cref="Dispose"/> frees them.
    /// </summary>
    public IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>? DeviceFrameParts { get => _parts; init => _parts = value; }
    private IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>? _parts;
    /// <summary>
    /// Hands <see cref="DeviceFrames"/> over to the caller: returns it and clears the property, so <see cref="Dispose"/> no longer frees it (the caller now owns it, e.g. an
    /// IMAGE that keeps the buffer). Null when there are none or they were taken already. Throws when the frames are in several buffers: take them with <see cref="TakeDeviceFrameParts"/>.
    /// </summary>
    public MemoryBuffer1D<float, Stride1D.Dense>? TakeDeviceFrames()
    {
        if (_parts is { Count: > 1 }) throw new InvalidOperationException($"the frames are in {_parts.Count} device buffers (the clip is larger than one): use TakeDeviceFrameParts");
        var b = _parts?[0]; _parts = null; return b;
    }
    /// <summary>Hands <see cref="DeviceFrameParts"/> over to the caller (see <see cref="TakeDeviceFrames"/>). Null when there are none or they were taken already.</summary>
    public IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>? TakeDeviceFrameParts() { var p = _parts; _parts = null; return p; }
    /// <summary>
    /// The frames on the device as packed RGBA8 when the request asked for them (<c>DeviceRgbaFrames</c>): consecutive buffers of whole frames, each [n, Height, Width] of one int a
    /// pixel (little-endian R, G, B, A; A = 255; <see cref="GetFrameRgba"/>'s rounding), within the device's buffer limit. A third of the float frames' memory, nothing read back.
    /// The caller owns them: <see cref="Dispose"/> frees them unless taken (<see cref="TakeDeviceRgbaParts"/>).
    /// </summary>
    public IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>? DeviceRgbaParts { get => _rgbaParts; init => _rgbaParts = value; }
    private IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>? _rgbaParts;
    /// <summary>Hands <see cref="DeviceRgbaParts"/> over to the caller (see <see cref="TakeDeviceFrames"/>). Null when there are none or they were taken already.</summary>
    public IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>? TakeDeviceRgbaParts() { var p = _rgbaParts; _rgbaParts = null; return p; }
    /// <summary>Frees the device frames unless they were taken (<see cref="TakeDeviceFrames"/>, <see cref="TakeDeviceFrameParts"/>, <see cref="TakeDeviceRgbaParts"/>); nothing else here holds device memory.</summary>
    public void Dispose()
    {
        if (_parts != null) foreach (var b in _parts) b.Dispose();
        _parts = null;
        if (_rgbaParts != null) foreach (var b in _rgbaParts) b.Dispose();
        _rgbaParts = null;
    }
    /// <summary>
    /// The frames as RGBA bytes, one array per frame, when the request asked for them (<c>RgbaFrames</c>): converted on the device and read back a frame at a time, a quarter of
    /// the float data's size and no array of hundreds of megabytes (the browser's .NET heap runs out after a few 704x480 x97 clips of floats).
    /// </summary>
    public IReadOnlyList<byte[]>? FramesRgba { get; init; }
    public required int Width { get; init; }
    public required int Height { get; init; }
    public required int Frames { get; init; }
    /// <summary>The denoised latent the video was decoded from, [48, F/4 + 1, H/16, W/16] (small; for tests and for re-decoding).</summary>
    public float[]? Latent { get; init; }
    /// <summary>With <see cref="WanRequest.MeasureMagRatios"/>: MagCache's ratio of every call (conditional and unconditional interleaved; 1 for each branch's first call).</summary>
    public IReadOnlyList<double>? MagRatios { get; init; }
    /// <summary>With <see cref="WanRequest.MagCache"/>: how many transformer calls reused the cached residual, of how many.</summary>
    public (int Skipped, int Calls) MagCacheSkips { get; init; }

    /// <summary>One frame as RGBA bytes (alpha 255).</summary>
    public byte[] GetFrameRgba(int frame)
    {
        if (FramesRgba != null) return FramesRgba[frame];
        var o = new byte[Width * Height * 4];
        long plane = (long)Frames * Height * Width;
        for (int p = 0; p < Width * Height; p++)
        {
            for (int c = 0; c < 3; c++)
            {
                float v = Data[c * plane + (long)frame * Width * Height + p];
                o[p * 4 + c] = (byte)Math.Clamp((int)MathF.Round((v + 1f) * 127.5f), 0, 255);
            }
            o[p * 4 + 3] = 255;
        }
        return o;
    }
}

/// <summary>Progress of a generation: the stage, how far through it (0..1), and a short message.</summary>
public readonly record struct WanProgress(string Stage, double Fraction, string Message);

/// <summary>
/// Wan 2.2 TI2V-5B, text to video and image to video: umT5 text encoding (streamed), the optional VAE encoding of the first frame, the DiT with classifier-free guidance and the UniPC
/// flow sampler, then the VAE decode. The stages run one after another so only ONE large model is on the device at a time (the 10 GB bf16 DiT, 5.6 GB 8-bit one, or 3.1 GB 4-bit
/// one; the 1.4 GB VAE; the umT5's single layer being streamed), which is what lets a 12 GB card, and later a browser tab, run a 5B-parameter video model.
/// Every stage is gated against the reference implementation (see <c>Plans/wan22-ti2v-5b-2026-10-22.md</c>).
/// </summary>
public sealed class Wan22Pipeline
{
    private readonly Accelerator _acc;
    private readonly Wan22Paths _paths;
    private readonly IModelSource _source;
    private readonly string _repo;
    private UnigramTokenizer? _tok;

    /// <summary>Called after every denoising step with the sampler's x0 estimate (a live preview; the latent is on the host already). Null = no preview.</summary>
    public Action<WanPreview>? Preview { get; set; }

    // the last few prompts' umT5 outputs (the encoder streams 6 GB of weights per pass; a new seed or another mode with the same prompts skips it)
    private readonly List<(string Text, float[] Embedding)> _prompts = new();
    private const int PromptCacheSize = 8;

    /// <summary>The reference's default negative prompt (Chinese; it lists the usual video defects).</summary>
    public const string DefaultNegativePrompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

    /// <summary>Files from a model source (the hub with its OPFS cache or range streaming in the browser, a local folder on the desktop): <paramref name="paths"/> are names within <paramref name="repo"/>.</summary>
    /// <summary>The model repo the SpawnDev models host serves the exports from (https://models.spawndev.com/&lt;repo&gt;/resolve/main/&lt;file&gt;).</summary>
    public const string DefaultRepo = "LostBeard/Wan2.2-TI2V-5B-ILGPU";

    public Wan22Pipeline(Accelerator accelerator, IModelSource source, string repo, Wan22Paths paths) { _acc = accelerator; _source = source; _repo = repo; _paths = paths; }

    /// <summary>Files on disk: <paramref name="paths"/> are file paths (<see cref="Wan22Paths.InFolder"/>).</summary>
    public Wan22Pipeline(Accelerator accelerator, Wan22Paths paths) : this(accelerator, new LocalFolderModelSource(""), "", paths) { }

    private Task<GpuWeights> LoadWeightsAsync(string file, CancellationToken ct) => LoadWeightsAsync(_acc, _source, _repo, file, ct);

    private async Task<int[]> TokenizeAsync(string text, CancellationToken ct)
    {
        _tok ??= await LoadTokenizerAsync(_source, _repo, _paths.Tokenizer, ct);
        return TokenizePrompt(_tok, text);
    }
    private const int WanDiT_TextLength = 512;

    // ---- the building blocks, for callers that run their own graph (SpawnGen's ComfyUI-style split Wan graph): the pipeline uses exactly these ----

    /// <summary>
    /// One of the model files (<see cref="Wan22Paths"/>: the DiT, the VAE; also ComfyUI's repackaged <c>wan2.2_vae.safetensors</c>: <see cref="WanComfyFormat"/>) as device weights, read from <paramref name="source"/> (the models host and its cache, OPFS, a
    /// local folder) as the pipeline reads it. The caller owns the result: build <c>new WanDiT(accelerator, new DiTKernels(accelerator), weights)</c> or
    /// <c>new WanVae(accelerator, weights)</c> over it and dispose the weights after them. The umT5 encoder loads itself: <see cref="UmT5Encoder.CreateAsync(Accelerator, IModelSource, string, string, CancellationToken)"/>.
    /// </summary>
    public static async Task<GpuWeights> LoadWeightsAsync(Accelerator accelerator, IModelSource source, string repo, string file, CancellationToken ct = default)
    {
        _ = Trellis2.DiTKernels.BuildGemmAhead(accelerator, Trellis2.TiledGemm.ModeBf16, Trellis2.TiledGemm.ModeF16, Trellis2.TiledGemm.ModeF16 | Trellis2.TiledGemm.ModeGather);      // the transformer, and the VAE's products and convolutions
        await using var stream = await source.OpenAsync(repo, file, ct);
        using var empty = System.Text.Json.JsonDocument.Parse("{}");
        var w = await GpuWeights.LoadAsync(accelerator, stream, empty.RootElement, file, cancellationToken: ct);
        try
        {
            // ComfyUI's repackaged files load as they are: rewritten into this library's layout on the device (WanComfyFormat)
            if (WanComfyFormat.IsComfyVae(w)) await WanComfyFormat.AdaptVaeAsync(accelerator, w);
            else if (WanComfyFormat.IsComfyDit(w)) await WanComfyFormat.AdaptDitAsync(accelerator, w);
            return w;
        }
        catch { w.Dispose(); throw; }
    }

    /// <summary>
    /// The umT5 tokenizer (<see cref="Wan22Paths.Tokenizer"/>) from <paramref name="source"/>: google/umt5-xxl's tokenizer.json, or a <c>.safetensors</c> file that carries the
    /// SentencePiece model as the U8 tensor <c>spiece_model</c> (ComfyUI's umT5 files do: <see cref="Wan22Paths.ComfyUI"/>), read by offset without the rest of the file.
    /// Both give the same tokenizer (256,000 pieces with identical scores, plus google's 300 sentinel pieces; gate <c>Wan_Tokenizer_ComfySpiece_MatchesTokenizerJson</c>).
    /// </summary>
    public static async Task<UnigramTokenizer> LoadTokenizerAsync(IModelSource source, string repo, string file, CancellationToken ct = default)
    {
        if (file.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            await using var stream = await source.OpenAsync(repo, file, ct);
            if (!stream.CanSeek) throw new NotSupportedException($"'{file}': the tokenizer is read from the safetensors file by offset; the model source must give a seekable stream");
            var headerBytes = await SafeTensors.SafeTensorsFileReader.ReadHeaderAsync(stream, file, ct);
            long dataStart = 8 + headerBytes.Length;
            var (tensors, _) = SafeTensorsFileReader.ParseHeader(file, headerBytes, dataStart, stream.Length - dataStart);
            var spm = tensors.FirstOrDefault(t => t.Name == "spiece_model") ?? throw new InvalidDataException($"'{file}' has no spiece_model tensor (the SentencePiece model); use google/umt5-xxl's tokenizer.json");
            if (spm.DType != "U8" || spm.DataLength <= 0 || spm.DataLength > 64 << 20) throw new InvalidDataException($"'{file}': spiece_model is {spm.DType}, {spm.DataLength} bytes; expected U8 bytes of a SentencePiece model");
            var bytes = new byte[spm.DataLength];
            stream.Seek(spm.DataOffset, SeekOrigin.Begin);
            await stream.ReadExactlyAsync(bytes, ct);
            return UnigramTokenizer.FromSentencePieceModel(bytes, UmT5SentinelCount);
        }
        using var ms = new MemoryStream(await source.FetchBytesAsync(repo, file, ct));
        return UnigramTokenizer.FromTokenizerJson(ms);
    }

    /// <summary>The T5 sentinel pieces (<c>&lt;extra_id_N&gt;</c>) google/umt5-xxl's tokenizer appends after the SentencePiece model's pieces.</summary>
    private const int UmT5SentinelCount = 300;

    /// <summary>
    /// The token ids the pipeline feeds <see cref="UmT5Encoder"/> for <paramref name="text"/>: the reference's whitespace clean-up, the Unigram ids with the trailing
    /// end-of-sequence token, truncated to 512 tokens (the reference's text length). No padding: the encoder and <c>WanDiT.SetContext</c> take the true row count.
    /// </summary>
    public static int[] TokenizePrompt(UnigramTokenizer tokenizer, string text)
    {
        var ids = tokenizer.Encode(UnigramTokenizer.CleanWhitespace(text));
        return ids.Length > WanDiT_TextLength ? ids[..WanDiT_TextLength] : ids;         // the reference truncates to 512 tokens
    }

    /// <summary>Standard normal samples, seeded (<see cref="SeededNoise"/>): the starting noise [48, F, h, w]. Not torch's generator, so a seed here is not a seed there; <see cref="WanRequest.InitialNoise"/> takes another implementation's noise.</summary>
    public static float[] Gaussian(long count, long seed) => SeededNoise.Gaussian(count, seed);

    /// <summary>
    /// The picture as the VAE wants it: scaled until it covers the output (the larger of the two ratios), centre-cropped, bilinear, channel-first [3, 1, H, W] in [-1, 1].
    /// </summary>
    public static float[] PrepareImage(byte[] rgb, int w, int h, int outW, int outH)
    {
        double scale = Math.Max((double)outW / w, (double)outH / h);
        double sw = w * scale, sh = h * scale, ox = (sw - outW) / 2, oy = (sh - outH) / 2;
        var o = new float[3L * outH * outW];
        for (int y = 0; y < outH; y++)
            for (int x = 0; x < outW; x++)
            {
                double fx = Math.Clamp((x + ox + 0.5) / scale - 0.5, 0, w - 1), fy = Math.Clamp((y + oy + 0.5) / scale - 0.5, 0, h - 1);
                int x0 = (int)fx, y0 = (int)fy, x1 = Math.Min(x0 + 1, w - 1), y1 = Math.Min(y0 + 1, h - 1);
                double ax = fx - x0, ay = fy - y0;
                for (int c = 0; c < 3; c++)
                {
                    double v = rgb[(y0 * w + x0) * 3 + c] * (1 - ax) * (1 - ay) + rgb[(y0 * w + x1) * 3 + c] * ax * (1 - ay) + rgb[(y1 * w + x0) * 3 + c] * (1 - ax) * ay + rgb[(y1 * w + x1) * 3 + c] * ax * ay;
                    o[((long)c * outH + y) * outW + x] = (float)(v / 127.5 - 1.0);
                }
            }
        return o;
    }

    public async Task<WanVideo> GenerateAsync(WanRequest req, IProgress<WanProgress>? progress = null, CancellationToken ct = default)
    {
        var result = await GenerateCoreAsync(req, progress, ct).ConfigureAwait(false);
        // First complete run = this model's warm-up: free ILGPU's compiler caches once (CompilerCachePolicy, browser backends by default).
        CompilerCachePolicy.OnFirstRun(ref _compilerCachesReleased, _acc);
        return result;
    }

    private bool _compilerCachesReleased;

    private async Task<WanVideo> GenerateCoreAsync(WanRequest req, IProgress<WanProgress>? progress = null, CancellationToken ct = default)
    {
        if (req.Width % 32 != 0 || req.Height % 32 != 0) throw new ArgumentException("width and height must be multiples of 32");
        if ((req.Frames - 1) % 4 != 0 || req.Frames < 1) throw new ArgumentException("the frame count must be 4n + 1");
        int Fz = (req.Frames - 1) / 4 + 1, h = req.Height / 16, w = req.Width / 16, per = h * w;
        bool i2v = req.ImageRgb != null;
        void Report(string stage, double f, string msg) => progress?.Report(new WanProgress(stage, f, msg));

        // 1. text: the prompt and the negative prompt through umT5, one layer of its weights on the device at a time
        // Each stage says "loading X" BEFORE it opens X and names its work only after: opening a hub file waits for its whole download (HubModelSource.OpenAsync
        // -> OpfsModelCache.OpenOrDownloadAsync), and 2026-11-27 the live /video page said "encoding the prompt" through the 6.4 GB umT5 download and "decoding
        // the video" through the 1.4 GB VAE download.
        float[] ctx, ctxNeg; int ctxRows, ctxNegRows;
        bool guided = req.GuidanceScale > 1.0 + 1e-9;                                      // guidance 1 = the conditional prediction alone (no negative prompt, one forward per step)
        var texts = guided ? new[] { req.Prompt, req.NegativePrompt ?? DefaultNegativePrompt } : new[] { req.Prompt };
        var enc = new float[texts.Length][];
        var missing = new List<int>();
        for (int i = 0; i < texts.Length; i++) { int hit = _prompts.FindIndex(p => p.Text == texts[i]); if (hit >= 0) enc[i] = _prompts[hit].Embedding; else missing.Add(i); }
        if (missing.Count > 0)
        {
            Report("text", 0, "loading the text encoder");
            var idss = new int[missing.Count][];
            for (int k = 0; k < missing.Count; k++) idss[k] = await TokenizeAsync(texts[missing[k]], ct);
            using var t5 = await UmT5Encoder.CreateAsync(_acc, _source, _repo, _paths.TextEncoder, ct);
            Report("text", 0, "encoding the prompt");
            t5.LayerDone = (done, of) => Report("text", (double)done / of, $"encoding the prompt: layer {done} of {of}");
            var got = await t5.EncodeManyAsync(idss, ct);                                  // one pass over the layers for every prompt not cached
            for (int k = 0; k < missing.Count; k++)
            {
                enc[missing[k]] = got[k];
                _prompts.Add((texts[missing[k]], got[k]));
                if (_prompts.Count > PromptCacheSize) _prompts.RemoveAt(0);
            }
        }
        ctx = enc[0]; ctxRows = ctx.Length / 4096;
        ctxNeg = guided ? enc[1] : Array.Empty<float>(); ctxNegRows = ctxNeg.Length / 4096;
        Report("text", 1, missing.Count == 0 ? "the prompts' encodings are cached" : $"{ctxRows} + {ctxNegRows} tokens");

        // 2. the first frame (image to video): the VAE encodes it to the latent that replaces the first latent frame at every step
        float[]? z0 = null;
        if (i2v)
        {
            Report("image", 0, "loading the VAE");
            var img = PrepareImage(req.ImageRgb!, req.ImageWidth, req.ImageHeight, req.Width, req.Height);
            using var vw = await LoadWeightsAsync(_paths.Vae, ct);
            using var vae = new WanVae(_acc, vw);
            Report("image", 0, "encoding the picture");
            z0 = await vae.EncodeImageAsync(img, req.Height, req.Width);        // [48, 1, h, w]
            Report("image", 1, "done");
        }

        // 3. the denoising loop
        var latent = req.InitialNoise != null ? (float[])req.InitialNoise.Clone() : Gaussian(48L * Fz * per, req.Seed);
        if (latent.Length != 48L * Fz * per) throw new ArgumentException("InitialNoise has the wrong length for this size");
        void PutPicture(float[] l) { if (z0 != null) for (int c = 0; c < 48; c++) Array.Copy(z0, (long)c * per, l, (long)c * Fz * per, per); }
        PutPicture(latent);
        Report("denoise", 0, "loading the transformer");
        IReadOnlyList<double>? magRatios = null; (int, int) magSkips = default;
        MemoryBuffer1D<float, Stride1D.Dense>? devLatent = null;                        // DeviceFrames: the latent never leaves the device
        using (var dw = await LoadWeightsAsync(_paths.Dit, ct))
        using (var dk = new DiTKernels(_acc))
        using (var dit = new WanDiT(_acc, dk, dw))
        {
            Report("denoise", 0, $"running step 1 of {req.Steps}");
            dit.SetGrid(Fz, h, w);
            dit.SetContext(0, ctx, ctxRows); if (guided) dit.SetContext(1, ctxNeg, ctxNegRows);
            var sched = new FlowUniPCScheduler(); sched.SetTimesteps(req.Steps, req.Shift);
            using var lIn = _acc.Allocate1D<float>(latent.Length); using var lOut = _acc.Allocate1D<float>(latent.Length);
            // MagCache: the calibrated skip rule per guidance branch (the unguided run uses the conditional branch's ratios)
            var mag = req.MagCache == null ? null : new WanMagCache.State(req.MagCache, i2v ? WanMagCache.Ti2v5bImageToVideo : WanMagCache.Ti2v5bTextToVideo, req.Steps);
            dit.CacheResiduals = mag != null || req.MeasureMagRatios;
            dit.MeasureResidualRatio = req.MeasureMagRatios;
            var ratios = req.MeasureMagRatios ? new List<double>() : null;
            int calls = 0;
            async Task<float[]> CallAsync(int s, int branch)
            {
                bool skip = mag != null && dit.HasResidual(branch) && mag.Skip(s, branch);
                dit.Forward(lIn.View, sched.Timesteps[s], i2v, branch, lOut.View, reuseResidual: skip);
                calls++;
                if (ratios != null) ratios.Add(await dit.ReadResidualRatioAsync() ?? 1.0);
                return await lOut.View.CopyToHostAsync();
            }
            if (req.DeviceFrames)
            {
                // rule 4 (2026-11-19, Lore / TJ): the latent, both guidance branches, the CFG combine, the sampler step and the i2v first frame stay on the device;
                // nothing is read back per step (a Preview, if set, reads the step's x0 back: a host picture by definition). UniPC steps on the device in float32
                // (FlowUniPCScheduler.StepDevice; the host loop's scheduler arithmetic is double).
                var wk = new WanKernels(_acc);
                int n = latent.Length;
                devLatent = _acc.Allocate1D(latent);
                using var devOther = _acc.Allocate1D<float>(n);
                using var devUncond = guided ? _acc.Allocate1D<float>(n) : null;
                using var z0Dev = z0 != null ? _acc.Allocate1D(z0) : null;
                using var fresh = req.Sampler == WanSampler.FewStep ? _acc.Allocate1D<float>(n) : null;
                var cur = devLatent; var nxt = devOther;
                async Task CallDeviceAsync(int s, int branch, ArrayView1D<float, Stride1D.Dense> o)
                {
                    bool skip = mag != null && dit.HasResidual(branch) && mag.Skip(s, branch);
                    dit.Forward(cur.View, sched.Timesteps[s], i2v, branch, o, reuseResidual: skip);
                    calls++;
                    if (ratios != null) ratios.Add(await dit.ReadResidualRatioAsync() ?? 1.0);
                }
                try
                {
                    for (int s = 0; s < req.Steps; s++)
                    {
                        ct.ThrowIfCancellationRequested();
                        await CallDeviceAsync(s, 0, lOut.View);
                        if (guided)
                        {
                            await CallDeviceAsync(s, 1, devUncond!.View);
                            wk.GuidanceCombine(lOut.View, devUncond.View, (float)req.GuidanceScale, n);
                        }
                        if (Preview != null)
                        {
                            float sg = sched.Sigmas[s];
                            var lh = await cur.View.CopyToHostAsync(); var ph = await lOut.View.CopyToHostAsync();
                            var x0p = new float[n];
                            for (int i = 0; i < n; i++) x0p[i] = lh[i] - sg * ph[i];
                            PutPicture(x0p);
                            Preview(new WanPreview(s + 1, req.Steps, x0p, Fz, h, w));
                        }
                        if (req.Sampler == WanSampler.FewStep)
                        {
                            bool last = s == req.Steps - 1;
                            if (!last) fresh!.View.CopyFromCPU(Gaussian(n, req.Seed + 7919L * (s + 1)));
                            wk.FewStepUpdate(cur.View, lOut.View, fresh!.View, nxt.View, sched.Sigmas[s], sched.Sigmas[s + 1], last, n);
                        }
                        else sched.StepDevice(_acc, lOut.View, cur.View, nxt.View);
                        if (z0Dev != null) wk.PutFirstFrame(nxt.View, z0Dev.View, Fz, per);
                        (cur, nxt) = (nxt, cur);
                        _acc.Flush();
                        Report("denoise", (s + 1.0) / req.Steps, $"step {s + 1} of {req.Steps}");
                    }
                    if (!ReferenceEquals(cur, devLatent)) devLatent.View.CopyFrom(cur.View);          // the final latent in the buffer that outlives this block
                    await _acc.SynchronizeAsync();                                                   // the loop's own buffers are released below
                }
                finally { sched.DisposeDevice(); }
            }
            else
            for (int s = 0; s < req.Steps; s++)
            {
                ct.ThrowIfCancellationRequested();
                lIn.View.CopyFromCPU(latent);
                var nc = await CallAsync(s, 0);
                if (guided)
                {
                    var nu = await CallAsync(s, 1);
                    float g = (float)req.GuidanceScale;
                    for (int i = 0; i < nc.Length; i++) nc[i] = nu[i] + g * (nc[i] - nu[i]);       // classifier-free guidance, in place
                }
                if (Preview != null)
                {
                    float sg = sched.Sigmas[s];
                    var x0p = new float[latent.Length];
                    for (int i = 0; i < x0p.Length; i++) x0p[i] = latent[i] - sg * nc[i];
                    PutPicture(x0p);
                    Preview(new WanPreview(s + 1, req.Steps, x0p, Fz, h, w));
                }
                if (req.Sampler == WanSampler.FewStep)
                {
                    float sigma = sched.Sigmas[s], sNext = sched.Sigmas[s + 1];
                    bool last = s == req.Steps - 1;
                    var fresh = last ? null : Gaussian(latent.Length, req.Seed + 7919L * (s + 1));
                    var next = new float[latent.Length];
                    for (int i = 0; i < next.Length; i++)
                    {
                        float x0 = latent[i] - sigma * nc[i];                                     // flow matching: x_t = (1 - sigma) x0 + sigma noise, v = noise - x0
                        next[i] = last ? x0 : (1f - sNext) * x0 + sNext * fresh![i];
                    }
                    latent = next;
                }
                else latent = sched.Step(nc, latent);
                PutPicture(latent);
                Report("denoise", (s + 1.0) / req.Steps, $"step {s + 1} of {req.Steps}");
            }
            magRatios = ratios; magSkips = (mag?.Skipped ?? 0, calls);
        }

        // 4. decode
        Report("decode", 0, "loading the VAE");
        float[] video = Array.Empty<float>(); byte[][]? rgba = null; IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>? deviceFrames = null;
        using (var vw = await LoadWeightsAsync(_paths.Vae, ct))
        using (var vae = new WanVae(_acc, vw))
        {
            Report("decode", 0, "decoding the video");
            vae.FramesDone = (done, of) => Report("decode", (double)done / of, $"decoding the video: {100 * done / of} %");
            vae.Trace = req.Trace;
            if (req.DeviceFrames)
            {
                try { deviceFrames = req.TiledDecode ? new[] { await vae.DecodeTiledDeviceFramesAsync(devLatent!.View, Fz, h, w) } : await vae.DecodeDeviceFramePartsAsync(devLatent!.View, Fz, h, w); }
                finally { devLatent?.Dispose(); devLatent = null; }
            }
            else if (req.RgbaFrames && !req.TiledDecode) rgba = await vae.DecodeRgbaFramesAsync(latent, Fz, h, w);
            else video = req.TiledDecode ? await vae.DecodeTiledAsync(latent, Fz, h, w) : await vae.DecodeAsync(latent, Fz, h, w);
            if (!req.DeviceFrames && req.RgbaFrames && req.TiledDecode)
            {
                var tmp = new WanVideo { Data = video, Width = req.Width, Height = req.Height, Frames = 4 * Fz - 3 };
                rgba = Enumerable.Range(0, tmp.Frames).Select(tmp.GetFrameRgba).ToArray();
                video = Array.Empty<float>();
            }
        }
        Report("decode", 1, "done");
        return new WanVideo { Data = video, FramesRgba = rgba, DeviceFrameParts = deviceFrames, Width = req.Width, Height = req.Height, Frames = 4 * Fz - 3,
            Latent = req.DeviceFrames ? null : latent, MagRatios = magRatios, MagCacheSkips = magSkips };
    }
}
