using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.ILGPU.ML.Wan;

namespace SpawnDev.ILGPU.ML.Ltx;

/// <summary>The LTX-Video 2B 0.9.8 distilled files (the exports of tools/ltx-harness/reference: DiT bf16, VAE fp16, T5-v1.1-XXL bf16, the tokenizer), as names the pipeline model source resolves.</summary>
public sealed class LtxPaths
{
    /// <summary><c>ltx_dit_bf16.safetensors</c> (3.9 GB).</summary>
    public required string Dit { get; init; }
    /// <summary><c>ltx_vae_f16.safetensors</c> (1.1 GB, the decoder).</summary>
    public required string Vae { get; init; }
    /// <summary><c>ltx_vae_encoder_f16.safetensors</c> (1.4 GB, the encoder: loaded only for image / video conditioning).</summary>
    public string? VaeEncoder { get; init; }
    /// <summary><c>ltx_upsampler_f16.safetensors</c> (253 MB, the x2 spatial latent upscaler: loaded only for <see cref="LtxRequest.Upscale"/>).</summary>
    public string? Upsampler { get; init; }
    /// <summary><c>t5_xxl_enc_bf16.safetensors</c> (9.5 GB, streamed layer by layer).</summary>
    public required string TextEncoder { get; init; }
    /// <summary>The <c>tokenizer.json</c> of google/t5-v1_1-xxl.</summary>
    public required string Tokenizer { get; init; }

    /// <summary>The DiT file for a precision: "bf16" (3.6 GB) or "q8" (2.0 GB).</summary>
    public static string DitFile(string precision) => $"ltx_dit_{precision}.safetensors";
    /// <summary>The T5 file for a precision: "bf16" (8.9 GB) or "q8" (5.0 GB).</summary>
    public static string TextEncoderFile(string precision) => $"t5_xxl_enc_{precision}.safetensors";

    /// <summary>
    /// The file names a model repo holds (relative, forward slashes). <see cref="LtxPipeline.DefaultRepo"/> on models.spawndev.com serves the bf16 and 8-bit DiT, the 8-bit
    /// T5 (the 9 GB bf16 one is not hosted), the VAE decoder and encoder, the latent upscaler and the tokenizer.
    /// </summary>
    public static LtxPaths InRepo(string dit = "ltx_dit_bf16.safetensors", string textEncoder = "t5_xxl_enc_q8.safetensors") => new()
    {
        Dit = dit, Vae = "ltx_vae_f16.safetensors", VaeEncoder = "ltx_vae_encoder_f16.safetensors", Upsampler = "ltx_upsampler_f16.safetensors", TextEncoder = textEncoder,
        Tokenizer = "google/t5-v1_1-xxl/tokenizer.json",
    };

    /// <summary>The conventional layout of one folder on disk: the file names the exporters write.</summary>
    public static LtxPaths InFolder(string folder, string dit = "ltx_dit_bf16.safetensors", string textEncoder = "t5_xxl_enc_bf16.safetensors") => new()
    {
        Dit = Path.Combine(folder, dit), Vae = Path.Combine(folder, "ltx_vae_f16.safetensors"), VaeEncoder = Path.Combine(folder, "ltx_vae_encoder_f16.safetensors"),
        Upsampler = Path.Combine(folder, "ltx_upsampler_f16.safetensors"), TextEncoder = Path.Combine(folder, textEncoder), Tokenizer = Path.Combine(folder, "google", "t5-v1_1-xxl", "tokenizer.json"),
    };
}

/// <summary>
/// A picture or a clip the video is conditioned on (LTXConditionPipeline's <c>image</c> / <c>video</c> with <c>frame_index</c> and <c>strength</c>): at frame 0 it replaces the first latent
/// frames (image-to-video, video continuation); at a later frame it is added as extra tokens placed at that time (keyframes; a clip longer than 2 latent frames also replaces the latent
/// frames after its first two). Give RGB bytes (resized to cover the output, centre-cropped), ready pixels at the output size, or ComfyUI's IMAGE on the device
/// (<see cref="Images01"/>: resized the same way on the device, nothing through the .NET heap).
/// </summary>
public sealed class LtxCondition
{
    /// <summary>RGB bytes, 3 per pixel, row-major: <see cref="Frames"/> pictures of <see cref="Width"/> x <see cref="Height"/> back to back.</summary>
    public byte[]? Rgb { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    /// <summary>Instead of <see cref="Rgb"/>: [3, Frames, H, W] channel-first in [-1, 1] at the request's output size.</summary>
    public float[]? Pixels { get; init; }
    /// <summary>
    /// Instead of <see cref="Rgb"/>: the pictures on the pipeline's accelerator as ComfyUI's IMAGE, [<see cref="Frames"/>, <see cref="Height"/>, <see cref="Width"/>, 3] channel-last in 0..1
    /// (read, not modified; keep it alive through the call), resized to cover the output and centre-cropped on the device as <see cref="Rgb"/> is on the host.
    /// </summary>
    public ArrayView1D<float, Stride1D.Dense>? Images01 { get; init; }
    /// <summary>1 for a picture; a clip is 8n + 1 frames (longer clips are cut to fit the video after <see cref="FrameIndex"/>, to 8n + 1).</summary>
    public int Frames { get; init; } = 1;
    /// <summary>The pixel frame the condition starts at (0 = the first frame).</summary>
    public int FrameIndex { get; init; }
    /// <summary>1 = hard conditioning (the frames stay the condition, the model only sees them); below 1 the condition is blended with the starting noise and denoised from (1 - strength).</summary>
    public float Strength { get; init; } = 1f;
    /// <summary>
    /// The model learned from compressed video and takes a flawless still, a drawing most of all, for a scene in which nothing happens. So a picture first gets a light blur and the losses of a JPEG of quality 100 - this, on the device
    /// (<see cref="JpegLossKernels"/>). null: 50 for <see cref="Rgb"/> and <see cref="Images01"/>, nothing for <see cref="Pixels"/>, which are ready. 0: nothing. 1 to 99: that much.
    /// Lightricks' own code blurs every picture the same way and passes it through one frame of H.264 at CRF 29; that takes from photos as much as quality 50 to 60, from drawings as much as 35 to 40 (<c>crf_vs_jpeg.py</c>, 2026-12-24).
    /// </summary>
    public int? Compression { get; init; }

    /// <summary>One picture at <paramref name="frameIndex"/> (0: image-to-video).</summary>
    public static LtxCondition Image(byte[] rgb, int width, int height, int frameIndex = 0, float strength = 1f)
        => new() { Rgb = rgb, Width = width, Height = height, FrameIndex = frameIndex, Strength = strength };

    /// <summary>Pictures already on the device (ComfyUI's IMAGE [frames, height, width, 3] in 0..1): <paramref name="frames"/> = 1 for a picture, 8n + 1 for a clip.</summary>
    public static LtxCondition Device(ArrayView1D<float, Stride1D.Dense> images01, int width, int height, int frames = 1, int frameIndex = 0, float strength = 1f)
        => new() { Images01 = images01, Width = width, Height = height, Frames = frames, FrameIndex = frameIndex, Strength = strength };
}

/// <summary>
/// One denoising step's x0 estimate (<c>x - sigma * v</c>, the clean latent the sampler is heading for), for a live preview: [128, <see cref="Frames"/>, <see cref="Height"/>,
/// <see cref="Width"/>] channel-first, model space (<see cref="LatentPreview.Ltx"/> turns it into colours). <see cref="Pass"/> is "first pass" / "second pass" in the two-pass recipe.
/// </summary>
public sealed record LtxPreview(string Pass, int Step, int Steps, float[] X0, int Frames, int Height, int Width);

/// <summary>
/// One denoising step's preview made on the device (<see cref="LatentPreview.DeviceRenderer"/>: x0 and the colour map there): <see cref="Rgba"/> holds every latent frame's picture, <see cref="Width"/> x
/// <see cref="Height"/> pixels (one per latent voxel), frame after frame. Only these bytes cross to the host, not the latent (at 1344x960 x 185 the x0 of <see cref="LtxPreview"/> is 15.5 MB a step).
/// </summary>
public sealed record LtxPreviewRgba(string Pass, int Step, int Steps, byte[] Rgba, int Frames, int Height, int Width);

/// <summary>What to generate.</summary>
public sealed class LtxRequest
{
    public required string Prompt { get; init; }
    /// <summary>Output size, multiples of 32 (the VAE compresses 32x spatially, the DiT works on every latent position). 704x480 is the model's native size; the 0.9.8 recipe runs a first pass at 2/3 of the final size.</summary>
    public int Width { get; init; } = 704;
    public int Height { get; init; } = 480;
    /// <summary>Frame count, 8n + 1 (121 = five seconds at 24 fps).</summary>
    public int Frames { get; init; } = 121;
    /// <summary>The sigmas of the denoising steps; null = the distilled recipe's first pass (7 steps, guidance 1, one DiT forward per step). A terminal 0 is appended.</summary>
    public float[]? Sigmas { get; init; }
    /// <summary>Frames per second the clip is meant to play at: it sets the temporal scale of the position embedding (8 / frame rate). The diffusers reference uses 25; the model was trained on 24-30.</summary>
    public float FrameRate { get; init; } = 24f;
    public long Seed { get; init; } = 42;
    /// <summary>The decode timestep and noise scale of the 0.9.8 recipe (the VAE is timestep-conditioned and decodes a slightly noised latent).</summary>
    public float DecodeTimestep { get; init; } = 0.05f;
    public float DecodeNoiseScale { get; init; } = 0.025f;
    /// <summary>Starting noise [128, (F - 1) / 8 + 1, H / 32, W / 32] to use instead of one drawn from <see cref="Seed"/> (to reproduce another implementation's run exactly).</summary>
    public float[]? InitialNoise { get; init; }
    /// <summary>
    /// A model-space latent to start from (the reference pipelines' <c>latents</c> with a schedule that starts below 1): the start is <c>sigma0 * noise + (1 - sigma0) * Latents</c>, sigma0
    /// the first of <see cref="Sigmas"/>, before the conditions are applied. The recipe's second pass starts from the upsampled first pass this way.
    /// </summary>
    public float[]? Latents { get; init; }

    /// <summary>
    /// The distilled model's multi-scale recipe (configs/ltxv-2b-0.9.8-distilled.yaml): a first pass at 2/3 of <see cref="Width"/> x <see cref="Height"/> (times 0.6666666, rounded
    /// down to multiples of 32, as the official code), the x2 latent upscaler with AdaIN, and a second pass at twice the first-pass size with <see cref="SecondPassSigmas"/>, then the
    /// decode. The second pass runs at twice the first-pass size (896x576 for 704x480: 480 x 0.6666666 floors to 319, then 288); with <see cref="ResizeToRequest"/> (the default) the frames
    /// are then resized to <see cref="Width"/> x <see cref="Height"/> as the official script does. Conditions must be given as
    /// <see cref="LtxCondition.Rgb"/> (each pass resizes them); the noise overrides are not used.
    /// </summary>
    public bool Upscale { get; init; }
    /// <summary>
    /// With <see cref="Upscale"/>: resize the decoded frames from the second-pass size to <see cref="Width"/> x <see cref="Height"/> on the device, the official LTXMultiScalePipeline's last
    /// step (F.interpolate bilinear, align_corners false, no antialias, on the clamped 0..1 frames; then each result form's own rounding: <see cref="Ltx.RgbaRounding.Truncate01"/> is the
    /// official script's uint8 save). Default true (12-13: TJ asked for 1024x768 and got the second pass's 1344x960). False: the frames stay at the second-pass size.
    /// </summary>
    public bool ResizeToRequest { get; init; } = true;
    /// <summary>The second pass's sigmas; null = the recipe's (0.9094, 0.7250, 0.4219).</summary>
    public float[]? SecondPassSigmas { get; init; }
    /// <summary>The upscaler's AdaIN blend (each channel's statistics moved to the first pass's): 1 in the recipe.</summary>
    public float AdainFactor { get; init; } = 1f;
    /// <summary>
    /// Return the frames as RGBA bytes (<see cref="WanVideo.FramesRgba"/>, converted on the device, read a frame at a time) instead of the float data: a quarter of the memory and
    /// no host array the size of the whole clip (in the browser, a few clips of floats exhaust the .NET heap).
    /// </summary>
    public bool RgbaFrames { get; init; }
    /// <summary>
    /// Return the frames on the device (<see cref="WanVideo.DeviceFrames"/>: [F, H, W, 3] in 0..1, ComfyUI's IMAGE, owned by the caller) instead of host data: converted on the
    /// device, nothing read back. Takes precedence over <see cref="RgbaFrames"/>.
    /// </summary>
    public bool DeviceFrames { get; init; }
    /// <summary>
    /// Return the frames on the device as packed RGBA8 (<see cref="WanVideo.DeviceRgbaParts"/>: one int a pixel, owned by the caller) instead of floats: a third of
    /// <see cref="DeviceFrames"/>' memory, and the decode plan gets the difference (TJ's 1344x960 x 257 in Chrome: 108 tiles instead of 3,080). Nothing read back.
    /// Takes precedence over <see cref="DeviceFrames"/> and <see cref="RgbaFrames"/>.
    /// </summary>
    public bool DeviceRgbaFrames { get; init; }
    /// <summary>How <see cref="DeviceRgbaFrames"/> rounds: <see cref="Ltx.RgbaRounding.Truncate01"/> matches ComfyUI's IMAGE + savers (and truncating <see cref="DeviceFrames"/>) byte for byte.</summary>
    public RgbaRounding RgbaRounding { get; init; } = RgbaRounding.Round;

    /// <summary>
    /// Pictures / clips to condition on (empty or null: text to video). With conditions the pipeline follows LTXConditionPipeline: per-token timesteps, the causal time positions
    /// (pixel frame <c>max(8 f - 7, 0)</c>) and the image-conditioning noise; without, LTXPipeline (the text-to-video reference, unchanged).
    /// </summary>
    public IReadOnlyList<LtxCondition>? Conditions { get; init; }
    /// <summary>The noise added to hard-conditioned tokens before every step, times (t / 1000)^2 (LTXConditionPipeline's <c>image_cond_noise_scale</c>; it helps the motion continue the picture).</summary>
    public float ImageCondNoiseScale { get; init; } = 0.15f;

    /// <summary>The prompt's T5 output [rows, 4096] (the real tokens only) to use instead of encoding <see cref="Prompt"/> (the reference's <c>prompt_embeds</c>): no text encoder is loaded.</summary>
    public float[]? PromptEmbedding { get; init; }

    /// <summary>
    /// The noise of the conditioned run, to reproduce another implementation's draws exactly (each null entry is drawn from <see cref="Seed"/>): the VAE posterior sample of each condition
    /// [128, latent frames, h, w], the noise a condition at a later frame is blended with [128, its latent frames (at most 2), h, w], and the image-conditioning noise of each step [tokens, 128].
    /// </summary>
    public float[]?[]? PosteriorNoise { get; init; }
    public float[]?[]? ConditionNoise { get; init; }
    public float[]?[]? StepNoise { get; init; }
}

/// <summary>
/// LTX-Video 2B 0.9.8 distilled, text to video and image / video conditioned: T5-v1.1-XXL text encoding (streamed layer by layer), the VAE encoding of the conditions, the DiT with the
/// distilled flow-matching Euler sampler (one forward per step, the latent stays on the device), then the timestep-conditioned VAE decode. The stages run one after another so only ONE
/// large model is on the device at a time. Returns the same container as the Wan pipeline (frames in [-1, 1], channel-first). Every stage is gated against the diffusers reference
/// (LTXPipeline for text to video, LTXConditionPipeline with conditions; see <c>Plans/ltx-video-2b-2026-10-22.md</c>).
/// </summary>
public sealed class LtxPipeline : IDisposable
{
    private readonly Accelerator _acc;
    private readonly LtxPaths _paths;
    private readonly IModelSource _source;
    private readonly string _repo;
    private UnigramTokenizer? _tok;

    /// <summary>
    /// Called after every denoising step with the sampler's x0 estimate as host floats: the whole latent is read back every step. For a picture prefer <see cref="PreviewRgba"/> (made on the
    /// device; only the preview's bytes come back). Null = no preview.
    /// </summary>
    public Action<LtxPreview>? Preview { get; set; }

    /// <summary>Called after every denoising step with the preview made on the device (<see cref="LtxPreviewRgba"/>: <see cref="LatentPreview.Ltx"/>'s colours, nothing else read back). Null = none.</summary>
    public Action<LtxPreviewRgba>? PreviewRgba { get; set; }

    private LatentPreview.DeviceRenderer? _previewRenderer;
    private async Task PreviewRgbaAsync(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> v, float[] frameSigma, int h, int w, int channelStride, int voxelStride, int offset, int step, int steps)
    {
        _previewRenderer ??= new LatentPreview.DeviceRenderer(_acc, LatentPreview.Ltx);
        var rgba = await _previewRenderer.FramesRgbaAsync(x, v, frameSigma, h * w, channelStride, voxelStride, offset);
        PreviewRgba!(new LtxPreviewRgba(_pass, step, steps, rgba, frameSigma.Length, h, w));
    }
    private string _pass = "";

    /// <summary>Test hook of the conditioned sampler: (step, the DiT's token-major input [tokens, 128], its prediction) after each step's forward; valid only during the call.</summary>
    public Action<int, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? StepTap { get; set; }

    /// <summary>
    /// Diagnostics: after every denoising step and after the x2 upscaler, one console line <c>[LtxStats]</c> with each latent frame's mean and its spatial standard deviation,
    /// both averaged over the 128 channels (a frame that lost its picture shows a deviation near 0). Computed on the device; two floats a channel and frame come back.
    /// 12-13: TJ's 1024x768 x 257 upscale clip came out as a constant grid in bands of whole latent frames; this says at which step and in which frames a run goes wrong.
    /// Off by default; env LTX_FRAME_STATS=1 turns it on for new pipelines.
    /// </summary>
    public bool LatentFrameStats { get; set; } = Environment.GetEnvironmentVariable("LTX_FRAME_STATS") == "1";
    private LtxKernels? _statsKernels;

    // x: [128, Fz, hw] channel-first, or token-major [extraTokens + Fz * hw, 128] (the conditioned sampler; its video tokens after the extras)
    private async Task LogFrameStatsAsync(string what, ArrayView1D<float, Stride1D.Dense> x, int Fz, int hw, bool tokenMajor, int extraTokens)
    {
        var lk = _statsKernels ??= new LtxKernels(_acc);
        int rows = 128 * Fz;
        using var st = _acc.Allocate1D<float>(2L * rows);
        using var am = _acc.Allocate1D<float>(rows); using var asd = _acc.Allocate1D<float>(rows);   // unread (affine off), but real buffers of the rows' size
        if (!tokenMajor) lk.ChannelStats(x, st.View, am.View, asd.View, rows, hw, hw, 1, affine: false);   // row c * Fz + f = channel c of frame f: hw values in a run
        else
            for (int f = 0; f < Fz; f++)
                lk.ChannelStats(x.SubView((long)(extraTokens + f * hw) * 128, (long)hw * 128), st.View.SubView((long)f * 256, 256), am.View, asd.View, 128, hw, 1, 128, affine: false);
        var s = await st.View.CopyToHostAsync();
        var sb = new System.Text.StringBuilder($"[LtxStats] {what} ({Fz} latent frames x {hw} tokens) frame:mean/sd");
        for (int f = 0; f < Fz; f++)
        {
            double m = 0, d = 0;
            for (int c = 0; c < 128; c++) { long r = tokenMajor ? (long)f * 128 + c : (long)c * Fz + f; m += s[2 * r]; d += s[2 * r + 1]; }
            sb.Append($" {f}:{m / 128:F3}/{d / 128:F3}");
        }
        Console.WriteLine(sb.ToString());
    }
    private string StatsLabel => _pass.Length > 0 ? _pass : "denoise";

    /// <summary>The model repo the SpawnDev models host serves the exports from (https://models.spawndev.com/&lt;repo&gt;/resolve/main/&lt;file&gt;).</summary>
    public const string DefaultRepo = "LostBeard/LTX-Video-2B-0.9.8-distilled-ILGPU";
    private const int TextLength = 128;
    private const int TemporalRatio = 8, SpatialRatio = 32;

    public LtxPipeline(Accelerator accelerator, IModelSource source, string repo, LtxPaths paths)
    {
        _acc = accelerator; _source = source; _repo = repo; _paths = paths;
        _residencyTag = ModelResidency.NewTag(nameof(LtxPipeline));
        ResidencyKey = _residencyTag;
    }

    /// <summary>
    /// The application's <see cref="ModelResidency"/> (one per accelerator). With one, the DiT, the VAE decoder and encoder and the latent upscaler are each leased from it for each run and stay on the device while there is room: the manager
    /// drops them when another model needs the room and them are each loaded again on the next run. <see cref="KeepLoaded"/> applies only without one. Dispose releases what this pipeline holds there.
    /// </summary>
    public ModelResidency? Residency { get; set; }

    /// <summary>What <see cref="Residency"/> knows these models (each file under it) by; pipelines given the same key share them. Default: this pipeline's own.</summary>
    public string ResidencyKey { get; set; }
    private readonly string _residencyTag;

    /// <summary>Files on disk: <paramref name="paths"/> are file paths (<see cref="LtxPaths.InFolder"/>).</summary>
    public LtxPipeline(Accelerator accelerator, LtxPaths paths) : this(accelerator, new LocalFolderModelSource(""), "", paths) { }

    internal async Task<GpuWeights> LoadWeightsAsync(string file, CancellationToken ct)
    {
        _ = Trellis2.DiTKernels.BuildGemmAhead(_acc, Trellis2.TiledGemm.ModeBf16, Trellis2.TiledGemm.ModeF16, Trellis2.TiledGemm.ModeF16 | Trellis2.TiledGemm.ModeGather);      // the transformer, and the VAE's products and convolutions
        await using var stream = await _source.OpenAsync(_repo, file, ct);
        using var empty = System.Text.Json.JsonDocument.Parse("{}");
        return await GpuWeights.LoadAsync(_acc, stream, empty.RootElement, file, cancellationToken: ct);
    }

    /// <summary>
    /// Keep the DiT, the VAE decoder and encoder and the latent upscaler on the device between generations instead of loading them for every clip (the T5 is streamed as
    /// always). In the browser (RTX 4070) a 704x480 x97 clip with a cached prompt went from 35 s to 30 s; it costs their size in device memory (about 5 GB with the 8-bit DiT)
    /// on top of every stage's own peak, so leave it off on an 8 GB GPU. <see cref="Dispose"/> (or setting it back to false) frees them.
    /// </summary>
    public bool KeepLoaded { get => _keep; set { _keep = value; if (!value) ReleaseKept(); } }
    private bool _keep;
    private readonly Dictionary<string, GpuWeights> _kept = new();

    /// <summary>The weights of <paramref name="file"/> for one stage: kept ones are shared (the lease does not free them), others are freed with the lease.</summary>
    private async Task<WeightsLease> AcquireAsync(string file, CancellationToken ct)
    {
        if (Residency != null)
        {
            var lease = await Residency.AcquireAsync(ResidencyKey + "/" + file, () => LoadWeightsAsync(file, ct), tag: _residencyTag);
            return new WeightsLease(lease.Model, owned: false, lease);
        }
        if (_keep && _kept.TryGetValue(file, out var w)) return new WeightsLease(w, owned: false);
        var loaded = await LoadWeightsAsync(file, ct);
        if (_keep) { _kept[file] = loaded; return new WeightsLease(loaded, owned: false); }
        return new WeightsLease(loaded, owned: true);
    }

    private sealed class WeightsLease(GpuWeights w, bool owned, ModelLease<GpuWeights>? lease = null) : IDisposable
    {
        public GpuWeights W { get; } = w;
        // a manager's lease ends here (its model stays until the manager needs the room); a sync end cannot drain, and needs none: nothing is freed
        public void Dispose() { if (lease != null) lease.Dispose(); else if (owned) W.Dispose(); }
    }

    private void ReleaseKept()
    {
        foreach (var w in _kept.Values) w.Dispose();
        _kept.Clear();
    }

    /// <summary>Frees the weights <see cref="KeepLoaded"/> kept on the device (the accelerator is the application's and is not touched).</summary>
    public void Dispose() { Residency?.ReleaseLater(_residencyTag); ReleaseKept(); _previewRenderer?.Dispose(); _previewRenderer = null; }

    // the last few prompts' T5 outputs: the encoder streams 5 GB of weights per prompt (in the browser about half of a short clip's time), so a new seed, another mode or an
    // extension with the same prompt skips it (an embedding is at most 128 x 4096 floats)
    private readonly List<(string Prompt, float[] Embedding)> _prompts = new();
    private const int PromptCacheSize = 8;

    /// <summary>The prompt's T5 output [tokens, 4096] (cached by prompt text).</summary>
    private async Task<float[]> EncodePromptAsync(string prompt, Action<string, double, string> report, CancellationToken ct)
    {
        int hit = _prompts.FindIndex(p => p.Prompt == prompt);
        if (hit >= 0)
        {
            var e = _prompts[hit];
            _prompts.RemoveAt(hit); _prompts.Add(e);
            report("text", 1, "the prompt's encoding is cached");
            return e.Embedding;
        }
        // "loading X" before X is opened, its work only after: opening a hub file waits for its whole download (the same rule as Wan22Pipeline)
        report("text", 0, "loading the text encoder");
        var ids = await TokenizeAsync(prompt, ct);
        float[] ctx;
        using (var t5 = await UmT5Encoder.CreateAsync(_acc, _source, _repo, _paths.TextEncoder, ct))
        {
            report("text", 0, "encoding the prompt");
            t5.LayerDone = (done, of) => report("text", (double)done / of, $"encoding the prompt: layer {done} of {of}");
            ctx = await t5.EncodeAsync(ids, ct);
        }
        _prompts.Add((prompt, ctx));
        if (_prompts.Count > PromptCacheSize) _prompts.RemoveAt(0);
        report("text", 1, $"{ids.Length} tokens");
        return ctx;
    }

    /// <summary>The T5 token ids of a prompt as the reference makes them: truncated to 128 tokens including the end-of-sequence token (the tokenizer cuts before adding it).</summary>
    private async Task<int[]> TokenizeAsync(string text, CancellationToken ct)
    {
        if (_tok == null) { using var ms = new MemoryStream(await _source.FetchBytesAsync(_repo, _paths.Tokenizer, ct)); _tok = UnigramTokenizer.FromTokenizerJson(ms); }
        var ids = _tok.Encode(UnigramTokenizer.CleanWhitespace(text));
        if (ids.Length <= TextLength) return ids;
        var cut = new int[TextLength];
        Array.Copy(ids, cut, TextLength - 1);
        cut[TextLength - 1] = ids[^1];
        return cut;
    }

    /// <summary>Standard normal samples, seeded (<see cref="SeededNoise"/>). Not torch's generator, so a seed here is not a seed there; <see cref="LtxRequest.InitialNoise"/> takes another implementation's noise.</summary>
    public static float[] Gaussian(long count, long seed) => SeededNoise.Gaussian(count, seed);

    /// <summary>The recipe's first-pass size for a requested size: <c>int(side * 0.6666666)</c> rounded down to a multiple of 32 (the official inference script's arithmetic).</summary>
    public static (int Width, int Height) FirstPassSize(int width, int height)
    {
        static int Side(int v) { int x = (int)(v * 0.6666666); return x - x % SpatialRatio; }
        return (Side(width), Side(height));
    }

    /// <summary>The x2 spatial latent upscaler on a model-space latent [128, Fz, h, w] -> [128, Fz, 2h, 2w] (<see cref="LtxLatentUpsampler"/>; the weights are loaded for the call).</summary>
    public async Task<float[]> UpsampleLatentAsync(float[] latent, int Fz, int h, int w, float adainFactor = 1f, CancellationToken ct = default)
    {
        if (_paths.Upsampler == null) throw new InvalidOperationException("the latent upscaler needs LtxPaths.Upsampler");
        using var uw = await AcquireAsync(_paths.Upsampler, ct);
        using var up = new LtxLatentUpsampler(_acc, uw.W);
        return await up.UpsampleAsync(latent, Fz, h, w, adainFactor);
    }

    /// <summary><see cref="UpsampleLatentAsync"/> on the device (rule 4): a device latent [128, Fz, h, w] (read, not modified) to [128, Fz, 2h, 2w] in a buffer the caller owns; AdaIN in float32 on the device.</summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> UpsampleLatentDeviceAsync(ArrayView1D<float, Stride1D.Dense> latent, int Fz, int h, int w, float adainFactor = 1f, CancellationToken ct = default)
    {
        if (_paths.Upsampler == null) throw new InvalidOperationException("the latent upscaler needs LtxPaths.Upsampler");
        using var uw = await AcquireAsync(_paths.Upsampler, ct);
        using var up = new LtxLatentUpsampler(_acc, uw.W);
        return await up.UpsampleDeviceAsync(latent, Fz, h, w, adainFactor);
    }

    /// <summary>The whole pipeline: <see cref="DenoiseAsync"/> (with <see cref="LtxRequest.Upscale"/>: both passes and the upscaler between them), then the VAE decode.</summary>
    public async Task<WanVideo> GenerateAsync(LtxRequest req, IProgress<WanProgress>? progress = null, CancellationToken ct = default)
    {
        var result = await GenerateCoreAsync(req, progress, ct).ConfigureAwait(false);
        // First complete run = this model's warm-up: free ILGPU's compiler caches once (CompilerCachePolicy, browser backends by default).
        CompilerCachePolicy.OnFirstRun(ref _compilerCachesReleased, _acc);
        return result;
    }

    private bool _compilerCachesReleased;

    private async Task<WanVideo> GenerateCoreAsync(LtxRequest req, IProgress<WanProgress>? progress = null, CancellationToken ct = default)
    {
        if (req.Upscale) return await GenerateMultiScaleAsync(req, progress, ct);
        int Fz = (req.Frames - 1) / TemporalRatio + 1, h = req.Height / SpatialRatio, w = req.Width / SpatialRatio;
        if (req.DeviceFrames || req.DeviceRgbaFrames)
        {
            using var dl = await DenoiseDeviceAsync(req, progress, ct);
            return await DecodeDeviceLatentAsync(req, dl, Fz, h, w, progress, ct);
        }
        var latent = await DenoiseAsync(req, progress, ct);
        return await DecodeAsync(req, latent, Fz, h, w, progress, ct);
    }

    private async Task<WanVideo> DecodeAsync(LtxRequest req, float[] latent, int Fz, int h, int w, IProgress<WanProgress>? progress, CancellationToken ct, (int Width, int Height)? resize = null)
    {
        progress?.Report(new WanProgress("decode", 0, "loading the VAE"));
        LtxDecodePlan? plan;
        float[] video = Array.Empty<float>();
        byte[][]? rgba = null; IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>? deviceFrames = null; IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>? rgbaParts = null;
        var decodeNoise = req.DecodeNoiseScale != 0f ? Gaussian(latent.Length, req.Seed + 104729L) : null;
        using (var vw = await AcquireAsync(_paths.Vae, ct))
        using (var vae = new LtxVae(_acc, vw.W) { ResizeTo = resize })
        {
            progress?.Report(new WanProgress("decode", 0, "decoding the video"));
            if (req.DeviceRgbaFrames) rgbaParts = await vae.DecodeDeviceRgbaPartsAsync(latent, Fz, h, w, req.DecodeTimestep, req.DecodeNoiseScale, decodeNoise, req.RgbaRounding);
            else if (req.DeviceFrames) deviceFrames = await vae.DecodeDeviceFramePartsAsync(latent, Fz, h, w, req.DecodeTimestep, req.DecodeNoiseScale, decodeNoise);
            else if (req.RgbaFrames) rgba = await vae.DecodeRgbaFramesAsync(latent, Fz, h, w, req.DecodeTimestep, req.DecodeNoiseScale, decodeNoise);
            else video = await vae.DecodeAsync(latent, Fz, h, w, req.DecodeTimestep, req.DecodeNoiseScale, decodeNoise);
            plan = vae.LastPlan;
        }
        progress?.Report(new WanProgress("decode", 1, $"done ({plan})"));
        return new WanVideo { Data = video, FramesRgba = rgba, DeviceFrameParts = deviceFrames, DeviceRgbaParts = rgbaParts, Width = resize?.Width ?? SpatialRatio * w, Height = resize?.Height ?? SpatialRatio * h,
            Frames = TemporalRatio * (Fz - 1) + 1, Latent = latent };
    }

    // DeviceFrames: the decode reads the latent on the device (WanVideo.Latent stays null, as Wan's device run)
    private async Task<WanVideo> DecodeDeviceLatentAsync(LtxRequest req, MemoryBuffer1D<float, Stride1D.Dense> latent, int Fz, int h, int w, IProgress<WanProgress>? progress, CancellationToken ct,
        (int Width, int Height)? resize = null)
    {
        progress?.Report(new WanProgress("decode", 0, "loading the VAE"));
        var decodeNoise = req.DecodeNoiseScale != 0f ? Gaussian(latent.Length, req.Seed + 104729L) : null;
        IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>>? frames = null;
        IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>>? rgbaParts = null;
        LtxDecodePlan? plan;
        using (var vw = await AcquireAsync(_paths.Vae, ct))
        using (var vae = new LtxVae(_acc, vw.W) { ResizeTo = resize })
        {
            progress?.Report(new WanProgress("decode", 0, "decoding the video"));
            if (req.DeviceRgbaFrames) rgbaParts = await vae.DecodeDeviceRgbaPartsAsync(latent.View, Fz, h, w, req.DecodeTimestep, req.DecodeNoiseScale, decodeNoise, req.RgbaRounding);
            else frames = await vae.DecodeDeviceFramePartsAsync(latent.View, Fz, h, w, req.DecodeTimestep, req.DecodeNoiseScale, decodeNoise);
            plan = vae.LastPlan;
        }
        progress?.Report(new WanProgress("decode", 1, $"done ({plan})"));
        return new WanVideo { Data = Array.Empty<float>(), DeviceFrameParts = frames, DeviceRgbaParts = rgbaParts, Width = resize?.Width ?? SpatialRatio * w, Height = resize?.Height ?? SpatialRatio * h,
            Frames = TemporalRatio * (Fz - 1) + 1 };
    }

    private static LtxRequest Pass(LtxRequest r, int width, int height, float[]? sigmas, float[]? latents, long seed, float[] embedding) => new()
    {
        Prompt = r.Prompt, Width = width, Height = height, Frames = r.Frames, Sigmas = sigmas, FrameRate = r.FrameRate, Seed = seed, DecodeTimestep = r.DecodeTimestep,
        DecodeNoiseScale = r.DecodeNoiseScale, Conditions = r.Conditions, ImageCondNoiseScale = r.ImageCondNoiseScale, PromptEmbedding = embedding, Latents = latents, RgbaFrames = r.RgbaFrames, DeviceFrames = r.DeviceFrames,
    };

    private async Task<WanVideo> GenerateMultiScaleAsync(LtxRequest req, IProgress<WanProgress>? progress, CancellationToken ct)
    {
        if (req.InitialNoise != null || req.Latents != null || req.PosteriorNoise != null || req.ConditionNoise != null || req.StepNoise != null)
            throw new ArgumentException("Upscale runs two passes with their own noise: InitialNoise, Latents and the noise overrides are not used with it");
        if (req.Conditions?.Any(c => c.Rgb == null && c.Images01 == null) == true) throw new ArgumentException("with Upscale every condition must be given as Rgb or Images01 (each pass resizes it to its own size)");
        var (w1, h1) = FirstPassSize(req.Width, req.Height);
        if (w1 < SpatialRatio || h1 < SpatialRatio) throw new ArgumentException($"{req.Width}x{req.Height} is too small for the two-pass recipe (its first pass would be {w1}x{h1})");
        int Fz = (req.Frames - 1) / TemporalRatio + 1;
        void Report(string stage, double f, string msg) => progress?.Report(new WanProgress(stage, f, msg));

        // the prompt once for both passes
        var embedding = req.PromptEmbedding ?? await EncodePromptAsync(req.Prompt, Report, ct);
        var inner = progress == null ? null : new Progress<WanProgress>(p => progress.Report(p.Stage == "denoise" ? p with { Message = "first pass: " + p.Message } : p));
        _pass = "first pass";
        // the latent stays on the device from the first pass through the upscaler (its AdaIN on the device in float32) into the second pass
        MemoryBuffer1D<float, Stride1D.Dense> up;
        using (var first = await DenoiseDeviceAsync(Pass(req, w1, h1, req.Sigmas, null, req.Seed, embedding), inner, ct))
        {
            Report("upscale", 0, "x2 latent upscaler");
            up = await UpsampleLatentDeviceAsync(first.View, Fz, h1 / SpatialRatio, w1 / SpatialRatio, req.AdainFactor, ct);   // drained: the first latent may go
            if (LatentFrameStats) await LogFrameStatsAsync("upscaled", up.View, Fz, 4 * (h1 / SpatialRatio) * (w1 / SpatialRatio), false, 0);
            Report("upscale", 1, "done");
        }
        var inner2 = progress == null ? null : new Progress<WanProgress>(p => progress.Report(p.Stage == "denoise" ? p with { Message = "second pass: " + p.Message } : p));
        _pass = "second pass";
        MemoryBuffer1D<float, Stride1D.Dense> dl;
        using (up)
        {
            var pass2 = Pass(req, 2 * w1, 2 * h1, req.SecondPassSigmas ?? LtxSampler.DistilledSecondPass, null, req.Seed + 7919L, embedding);
            dl = await DenoiseDeviceCoreAsync(pass2, up.View, inner2, ct);
        }
        _pass = "";
        (int Width, int Height)? resize = req.ResizeToRequest && (req.Width != 2 * w1 || req.Height != 2 * h1) ? (req.Width, req.Height) : null;   // the official script's last step
        using (dl)
        {
            if (req.DeviceFrames || req.DeviceRgbaFrames) return await DecodeDeviceLatentAsync(req, dl, Fz, 2 * h1 / SpatialRatio, 2 * w1 / SpatialRatio, progress, ct, resize);
            return await DecodeAsync(req, await dl.View.CopyToHostAsync(), Fz, 2 * h1 / SpatialRatio, 2 * w1 / SpatialRatio, progress, ct, resize);   // WanVideo.Latent: the host result keeps it
        }
    }

    /// <summary>
    /// Text (and conditions) to the denoised latent [128, (F - 1) / 8 + 1, H / 32, W / 32] in model space, before the decode (the reference's <c>output_type="latent"</c>).
    /// </summary>
    public async Task<float[]> DenoiseAsync(LtxRequest req, IProgress<WanProgress>? progress = null, CancellationToken ct = default)
    {
        using var latent = await DenoiseDeviceAsync(req, progress, ct);
        return await latent.View.CopyToHostAsync();
    }

    /// <summary>
    /// <see cref="DenoiseAsync"/> with the result left on the device (rule 4): the latent [128, (F - 1) / 8 + 1, H / 32, W / 32] in model space, channel-major, in a buffer the
    /// caller owns. The sampler already runs on the device, so nothing crosses to the host after the prompt and the starting noise.
    /// </summary>
    public Task<MemoryBuffer1D<float, Stride1D.Dense>> DenoiseDeviceAsync(LtxRequest req, IProgress<WanProgress>? progress = null, CancellationToken ct = default)
        => DenoiseDeviceCoreAsync(req, null, progress, ct);

    // latentsDev: LtxRequest.Latents already on the device (the upscaled first pass), blended into the starting noise there
    internal async Task<MemoryBuffer1D<float, Stride1D.Dense>> DenoiseDeviceCoreAsync(LtxRequest req, ArrayView1D<float, Stride1D.Dense>? latentsDev, IProgress<WanProgress>? progress, CancellationToken ct)
    {
        if (req.Width % SpatialRatio != 0 || req.Height % SpatialRatio != 0) throw new ArgumentException("width and height must be multiples of 32");
        if ((req.Frames - 1) % TemporalRatio != 0 || req.Frames < 1) throw new ArgumentException("the frame count must be 8n + 1");
        int Fz = (req.Frames - 1) / TemporalRatio + 1, h = req.Height / SpatialRatio, w = req.Width / SpatialRatio, N = Fz * h * w;
        void Report(string stage, double f, string msg) => progress?.Report(new WanProgress(stage, f, msg));
        var sigmas = LtxSampler.WithTerminal(req.Sigmas ?? LtxSampler.DistilledFirstPass);

        // 1. text: the prompt through T5, one layer of its weights on the device at a time
        float[] ctx; int rows;
        if (req.PromptEmbedding != null)
        {
            if (req.PromptEmbedding.Length % 4096 != 0 || req.PromptEmbedding.Length == 0) throw new ArgumentException("the prompt embedding must be [rows, 4096]");
            ctx = req.PromptEmbedding; rows = ctx.Length / 4096;
        }
        else
        {
            ctx = await EncodePromptAsync(req.Prompt, Report, ct);
            rows = ctx.Length / 4096;
        }

        var noise = req.InitialNoise != null ? (float[])req.InitialNoise.Clone() : Gaussian(128L * N, req.Seed);
        if (noise.Length != 128L * N) throw new ArgumentException("InitialNoise has the wrong length for this size");
        if (req.Latents != null)
        {
            if (req.Latents.Length != noise.Length) throw new ArgumentException("Latents must be [128, (F - 1) / 8 + 1, H / 32, W / 32]");
            float s0 = sigmas[0];
            for (long i = 0; i < noise.Length; i++) noise[i] = s0 * noise[i] + (1f - s0) * req.Latents[i];        // prepare_latents: sigma * noise + (1 - sigma) * latents
        }
        if (latentsDev is { } ld0 && (ld0.Length != noise.Length || req.Latents != null)) throw new ArgumentException("device latents must be [128, Fz, h, w], without host Latents");
        if (req.Conditions is { Count: > 0 }) return await DenoiseConditionedAsync(req, ctx, rows, noise, latentsDev, sigmas, Fz, h, w, Report, ct);

        // 2. the denoising loop: the latent [128, Fz, h, w] stays on the device, the Euler step runs there too
        int steps = sigmas.Length - 1;
        Report("denoise", 0, "loading the transformer");
        var lk = new LtxKernels(_acc);
        using var dw = await AcquireAsync(_paths.Dit, ct);
        using var dk = new DiTKernels(_acc); using var dit = new LtxDiT(_acc, dk, dw.W);
        Report("denoise", 0, $"running step 1 of {steps}");
        dit.SetGrid(Fz, h, w, (float)TemporalRatio / req.FrameRate, SpatialRatio, SpatialRatio);
        dit.SetContext(0, ctx, rows);
        var lat = _acc.Allocate1D(noise); using var v = _acc.Allocate1D<float>(noise.Length);
        if (latentsDev is { } ld) lk.Blend(lat.View, ld, sigmas[0], 1f - sigmas[0], noise.Length);              // prepare_latents: sigma * noise + (1 - sigma) * latents
        try
        {
        for (int s = 0; s < steps; s++)
        {
            ct.ThrowIfCancellationRequested();
            await dit.ForwardAsync(lat.View, LtxSampler.Timestep(sigmas[s]), 0, v.View);
            if (Preview != null)
            {
                var xs = await lat.View.CopyToHostAsync(); var vs = await v.View.CopyToHostAsync();
                float sg = sigmas[s];
                for (long i = 0; i < xs.Length; i++) xs[i] -= sg * vs[i];
                Preview(new LtxPreview(_pass, s + 1, steps, xs, Fz, h, w));
            }
            if (PreviewRgba != null) await PreviewRgbaAsync(lat.View, v.View, Enumerable.Repeat(sigmas[s], Fz).ToArray(), h, w, N, 1, 0, s + 1, steps);   // channel-first [128, N]
            lk.Axpy(lat.View, v.View, sigmas[s + 1] - sigmas[s], noise.Length);
            if (LatentFrameStats) await LogFrameStatsAsync($"{StatsLabel} step {s + 1}/{steps}", lat.View, Fz, h * w, false, 0);
            await _acc.SynchronizeAsync();                                               // one step at a time: the browser queue must not run ahead
            Report("denoise", (s + 1.0) / steps, $"step {s + 1} of {steps}");
        }
        }
        catch { await _acc.SettleAsync(); lat.Dispose(); throw; }
        return lat;                                                                      // drained by the last step's SynchronizeAsync
    }

    /// <summary>The token positions of a latent block of <paramref name="frames"/> x h x w starting at pixel frame <paramref name="frameIndex"/>: [tokens, 3] (time in seconds, pixel row, pixel column).</summary>
    private static float[] Coords(int frames, int h, int w, int frameIndex, float frameRate)
    {
        var c = new float[frames * h * w * 3];
        float inv = (float)(1.0 / frameRate);                                            // video_coords[:, 0] * (1.0 / frame_rate), in float32
        int n = 0;
        for (int f = 0; f < frames; f++)
        {
            float t = Math.Max(TemporalRatio * f + 1 - TemporalRatio, 0) + frameIndex;    // _scale_video_ids: the causal fix, then the frame index
            for (int i = 0; i < h; i++)
                for (int j = 0; j < w; j++, n++) { c[3 * n] = t * inv; c[3 * n + 1] = SpatialRatio * i; c[3 * n + 2] = SpatialRatio * j; }
        }
        return c;
    }

    /// <summary>The condition's frame count after the reference's trim (<c>trim_conditioning_sequence</c>).</summary>
    private static int ConditionKeep(LtxCondition c, LtxRequest req)
    {
        int frames = c.Frames;
        if ((frames - 1) % TemporalRatio != 0) throw new ArgumentException($"a condition clip must have 8n + 1 frames, not {frames}");
        int keep = Math.Min(frames, req.Frames - c.FrameIndex);
        if (keep < 1) throw new ArgumentException($"the condition at frame {c.FrameIndex} starts after the video ends");
        if (c.Images01 is { } img && (c.Width < 1 || c.Height < 1 || img.Length != 3L * frames * c.Width * c.Height))
            throw new ArgumentException("condition Images01 must be [Frames, Height, Width, 3]");
        return (keep - 1) / TemporalRatio * TemporalRatio + 1;
    }

    /// <summary>The condition's first <paramref name="keep"/> frames as pixels [3, keep, H, W] in [-1, 1] at the output size, in a device buffer the caller owns.</summary>
    internal static async Task<MemoryBuffer1D<float, Stride1D.Dense>> ConditionPixelsAsync(Accelerator acc, LtxCondition c, LtxRequest req, int keep, LtxKernels lk)
    {
        var o = c.Images01 == null ? acc.Allocate1D(ConditionPixels(c, req, keep)) : acc.Allocate1D<float>(3L * keep * req.Height * req.Width);
        try
        {
            if (c.Images01 is { } img) lk.ImageCover(img, o.View, c.Width, c.Height, req.Width, req.Height, keep);
            int loss = c.Compression ?? (c.Pixels == null ? 50 : 0);
            if (loss != 0) await new JpegLossKernels(acc).ApplyAsync(o.View, req.Width, req.Height, keep, 100 - loss, soften: true);
            return o;
        }
        catch { await acc.SettleAsync(); o.Dispose(); throw; }
    }

    /// <summary>The condition's pixels [3, keep, H, W] in [-1, 1] at the output size, from the host forms (<see cref="LtxCondition.Pixels"/>, <see cref="LtxCondition.Rgb"/>).</summary>
    private static float[] ConditionPixels(LtxCondition c, LtxRequest req, int keep)
    {
        int frames = c.Frames;
        int H = req.Height, W = req.Width;
        long plane = (long)H * W;
        var o = new float[3 * keep * plane];
        for (int f = 0; f < keep; f++)
        {
            float[] frame;
            if (c.Pixels != null)
            {
                if (c.Pixels.Length != 3L * frames * plane) throw new ArgumentException("condition Pixels must be [3, Frames, Height, Width] at the output size");
                frame = new float[3 * plane];
                for (int ch = 0; ch < 3; ch++) Array.Copy(c.Pixels, (ch * (long)frames + f) * plane, frame, ch * plane, plane);
            }
            else
            {
                if (c.Rgb == null || c.Width < 1 || c.Height < 1 || c.Rgb.Length != 3L * frames * c.Width * c.Height) throw new ArgumentException("a condition needs Rgb (Frames pictures of Width x Height) or Pixels");
                frame = Wan22Pipeline.PrepareImage(c.Rgb.AsSpan(f * 3 * c.Width * c.Height, 3 * c.Width * c.Height).ToArray(), c.Width, c.Height, W, H);
            }
            for (int ch = 0; ch < 3; ch++) Array.Copy(frame, ch * plane, o, (ch * (long)keep + f) * plane, plane);
        }
        return o;
    }

    /// <summary>
    /// LTXConditionPipeline's sampler. Tokens are packed [N, 128] in (frame, row, column) order: the extra tokens of the conditions at later frames first, then the video's. Each token has a
    /// conditioning strength m (per latent frame or per condition); a step at timestep t gives it the timestep <c>min(t, (1 - m) * 1000)</c>, updates it only once
    /// <c>t / 1000 - 1e-6 &lt; 1 - m</c>, with the flow-matching Euler step from its own sigma to the next lower sigma of the schedule; before every step the hard-conditioned tokens
    /// (m = 1) are reset to their clean latent plus the image-conditioning noise times (t / 1000)^2.
    /// </summary>
    private async Task<MemoryBuffer1D<float, Stride1D.Dense>> DenoiseConditionedAsync(LtxRequest req, float[] ctx, int rows, float[] noise, ArrayView1D<float, Stride1D.Dense>? latentsDev, float[] sigmas, int Fz, int h, int w, Action<string, double, string> Report, CancellationToken ct)
    {
        int hw = h * w, N = Fz * hw, steps = sigmas.Length - 1;
        const int prefix = 2;                                                                      // num_prefix_latent_frames
        var lk = new LtxKernels(_acc);
        var frameMask = new float[Fz];

        // the conditions' sizes first: the token sequence is the extra tokens of the conditions at later frames, then the video's (the pixels are the input pictures, prepared on the host)
        var conds = new List<(LtxCondition C, int Frames, int Nc, int Extra)>();
        foreach (var c in req.Conditions!)
        {
            int frames = ConditionKeep(c, req);
            int nc = (frames - 1) / TemporalRatio + 1, extra = 0;
            if (c.FrameIndex != 0)
            {
                if (frames > 1 && nc < prefix) throw new ArgumentException($"a condition clip at a later frame needs at least {prefix} latent frames ({8 * prefix - 7} frames)");
                extra = frames > 1 && nc > prefix ? prefix : nc;
            }
            conds.Add((c, frames, nc, extra));
        }
        int extraTokens = conds.Sum(e => e.Extra * hw), Nt = extraTokens + N;

        // 2. the token sequence on the device: the starting noise (blended with device latents) packed after the extras, the conditions encoded and blended in there
        var lat = _acc.Allocate1D<float>((long)Nt * 128);
        var coords = new float[Nt * 3];
        var mask = new float[Nt];
        try
        {
            using (var nDev = _acc.Allocate1D(noise))
            {
                if (latentsDev is { } ld) lk.Blend(nDev.View, ld, sigmas[0], 1f - sigmas[0], noise.Length);          // prepare_latents: sigma * noise + (1 - sigma) * latents
                lk.ChannelsToTokens(nDev.View, lat.View, N, extraTokens);
                await _acc.SynchronizeAsync();                                                     // the upload goes
            }
            Report("conditions", 0, "loading the VAE encoder");
            if (_paths.VaeEncoder == null) throw new InvalidOperationException("conditioning needs the VAE encoder (LtxPaths.VaeEncoder)");
            using (var ew = await AcquireAsync(_paths.VaeEncoder, ct))
            using (var enc = new LtxVaeEncoder(_acc, ew.W))
            {
                Report("conditions", 0, "encoding the conditions");
                int extraIndex = 0, at = 0;
                for (int i = 0; i < conds.Count; i++)
                {
                    var (c, frames, nc, extra) = conds[i];
                    float s = c.Strength;
                    var post = req.PosteriorNoise?.ElementAtOrDefault(i) ?? Gaussian(128L * nc * hw, req.Seed + 1000 + i);
                    using var px = await ConditionPixelsAsync(_acc, c, req, frames, lk);
                    using var cl = await enc.EncodeDeviceAsync(px.View, frames, req.Height, req.Width, post);   // [128, nc, h, w], drained
                    if (c.FrameIndex == 0)
                    {
                        int f = Math.Min(nc, Fz);
                        lk.LerpTokens(lat.View, cl.View, s, extraTokens, nc * hw, 0, f * hw);             // torch.lerp(noise, condition, strength)
                        for (int j = 0; j < f; j++) frameMask[j] = s;
                    }
                    else
                    {
                        if (frames > 1 && nc > prefix)
                        {
                            int start = c.FrameIndex / TemporalRatio + prefix, end = Math.Min(start + nc - prefix, Fz);
                            if (end > start) lk.LerpTokens(lat.View, cl.View, s, extraTokens + start * hw, nc * hw, prefix * hw, (end - start) * hw);
                            for (int j = start; j < end; j++) frameMask[j] = s;
                        }
                        var n2 = req.ConditionNoise?.ElementAtOrDefault(extraIndex) ?? Gaussian(128L * extra * hw, req.Seed + 2000 + i);
                        using var n2Dev = _acc.Allocate1D(n2);
                        lk.ExtraTokens(lat.View, n2Dev.View, cl.View, s, at, extra * hw, nc * hw, extra * hw);
                        Array.Copy(Coords(extra, h, w, c.FrameIndex, req.FrameRate), 0, coords, at * 3, extra * hw * 3);
                        for (int k = 0; k < extra * hw; k++) mask[at + k] = s;
                        at += extra * hw;
                        extraIndex++;
                    }
                    await _acc.SynchronizeAsync();                                                 // the pixels, the latent and the noise are disposed at the end of the iteration
                }
            }
            Report("conditions", 1, $"{req.Conditions!.Count} condition(s)");
        }
        catch { await _acc.SettleAsync(); lat.Dispose(); throw; }
        Array.Copy(Coords(Fz, h, w, 0, req.FrameRate), 0, coords, extraTokens * 3, N * 3);
        for (int k = 0; k < N; k++) mask[extraTokens + k] = frameMask[k / hw];

        // runs of tokens with the same strength (the timestep is a function of it)
        var runs = new List<(int Start, int Count, float M)>();
        for (int k = 0; k < Nt; k++)
            if (runs.Count > 0 && runs[^1].M == mask[k]) runs[^1] = (runs[^1].Start, runs[^1].Count + 1, mask[k]);
            else runs.Add((k, 1, mask[k]));
        bool anyHard = runs.Any(r => r.M > 1f - 1e-6f);

        // 3. the denoising loop on the device
        Report("denoise", 0, "loading the transformer");
        using var latOwned = lat;
        using var dw = await AcquireAsync(_paths.Dit, ct);
        using var dk = new DiTKernels(_acc); using var dit = new LtxDiT(_acc, dk, dw.W);
        Report("denoise", 0, $"running step 1 of {steps}");
        dit.SetPositions(coords);
        dit.SetContext(0, ctx, rows);
        long tokenFloats = (long)Nt * 128;
        using var init = _acc.Allocate1D<float>(tokenFloats); init.View.CopyFrom(lat.View);    // the clean conditioned tokens, for the hard-condition resets
        using var v = _acc.Allocate1D<float>(tokenFloats);
        using var stepNoise = anyHard && req.ImageCondNoiseScale > 0 ? _acc.Allocate1D<float>(tokenFloats) : null;
        for (int s = 0; s < steps; s++)
        {
            ct.ThrowIfCancellationRequested();
            float t = LtxSampler.Timestep(sigmas[s]);
            if (stepNoise != null)
            {
                var sn = req.StepNoise?.ElementAtOrDefault(s) ?? Gaussian((long)Nt * 128, req.Seed + 3000 + s);
                if (sn.Length != tokenFloats) throw new ArgumentException("StepNoise entries must be [tokens, 128]");
                stepNoise.View.CopyFromCPU(sn);
                float scale = req.ImageCondNoiseScale * (t / 1000f) * (t / 1000f);
                foreach (var r in runs.Where(r => r.M > 1f - 1e-6f))
                    lk.AddScaled(init.View.SubView((long)r.Start * 128, (long)r.Count * 128), stepNoise.View.SubView((long)r.Start * 128, (long)r.Count * 128), scale,
                        lat.View.SubView((long)r.Start * 128, (long)r.Count * 128), r.Count * 128);
            }
            var segs = new List<LtxTimestepSegment>();
            foreach (var r in runs)
            {
                double tt = Math.Min(t, (1f - r.M) * 1000f);
                if (segs.Count > 0 && segs[^1].Timestep == tt) segs[^1] = segs[^1] with { Count = segs[^1].Count + r.Count };
                else segs.Add(new LtxTimestepSegment(r.Start, r.Count, tt));
            }
            await dit.ForwardAsync(lat.View, segs, 0, v.View, tokenMajor: true);
            StepTap?.Invoke(s, lat.View, v.View);
            if (Preview != null)
            {
                var xs = await lat.View.CopyToHostAsync(); var vs = await v.View.CopyToHostAsync();
                var x0 = new float[128L * N];
                foreach (var r in runs)
                {
                    float sg = Math.Min(t, (1f - r.M) * 1000f) / 1000f;                       // the token's own sigma: 0 for a hard-conditioned token
                    for (int k = Math.Max(r.Start, extraTokens); k < r.Start + r.Count; k++)
                        for (int c = 0; c < 128; c++) x0[(long)c * N + k - extraTokens] = xs[(long)k * 128 + c] - sg * vs[(long)k * 128 + c];
                }
                Preview(new LtxPreview(_pass, s + 1, steps, x0, Fz, h, w));
            }
            if (PreviewRgba != null)
            {
                var fs = new float[Fz];
                for (int f = 0; f < Fz; f++) fs[f] = Math.Min(t, (1f - frameMask[f]) * 1000f) / 1000f;            // each latent frame's own sigma: 0 for a hard-conditioned one
                await PreviewRgbaAsync(lat.View, v.View, fs, h, w, 1, 128, extraTokens * 128, s + 1, steps);       // token-major [Nt, 128], the video after the extras
            }
            foreach (var r in runs)
            {
                if (!(t / 1000f - 1e-6f < 1f - r.M)) continue;                                // tokens_to_denoise_mask: a conditioned token waits until the schedule reaches its strength
                float cur = Math.Min(t, (1f - r.M) * 1000f) / 1000f;
                float next = 0f;
                foreach (var sg in sigmas) if (sg < cur - 1e-6f && sg > next) next = sg;          // the next lower sigma of the schedule (FlowMatchEulerDiscreteScheduler, per-token)
                lk.Axpy(lat.View.SubView((long)r.Start * 128, (long)r.Count * 128), v.View.SubView((long)r.Start * 128, (long)r.Count * 128), next - cur, r.Count * 128);
            }
            if (LatentFrameStats) await LogFrameStatsAsync($"{StatsLabel} step {s + 1}/{steps}", lat.View, Fz, hw, true, extraTokens);
            await _acc.SynchronizeAsync();
            Report("denoise", (s + 1.0) / steps, $"step {s + 1} of {steps}");
        }

        // the video's tokens back to [128, Fz, h, w], on the device
        var latent = _acc.Allocate1D<float>(128L * N);
        lk.TokensToChannels(lat.View, latent.View, N, extraTokens);
        await _acc.SynchronizeAsync();                                                   // the token buffers are disposed on return
        return latent;
    }
}
