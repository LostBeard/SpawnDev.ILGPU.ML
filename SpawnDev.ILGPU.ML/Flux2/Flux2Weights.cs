using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.SkinTokens;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.ILGPU.ML.Wan;

namespace SpawnDev.ILGPU.ML.Flux2;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;
using BV = ArrayView1D<BFloat16, Stride1D.Dense>;

/// <summary>
/// The weights of one FLUX.2 stage, as the encoder and the transformer read them: bf16 tensors straight from the device, and matrices stored as 4-bit blocks
/// (quantize_flux2.py: 5 bits per weight, 2.5 GB for the 3.9B transformer instead of 7.75) dequantised one matrix at a time into a bf16 scratch just before its
/// GEMM, so the normal tensor-core / tiled GEMM runs on them unchanged. <see cref="Matrix"/> returns a view that is only valid until the next call (it may be the shared scratch).
/// </summary>
public sealed class Flux2Weights : IDisposable, IDeviceSized
{
    long IDeviceSized.DeviceBytes => Bytes;

    private readonly GpuWeights _w;
    private readonly Accelerator _acc;
    private Q8Linear? _q8;
    private readonly Flux2Kernels _f;
    private readonly SkinTokensKernels _u;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _scratch;
    private readonly int _wordsPerBlock;
    private readonly IReadOnlyDictionary<string, float>? _f8Scales;                        // 5 = 4-bit blocks, 9 = 8-bit blocks (the file's metadata "quant" says which)

    /// <summary>4 or 8: the bits per quantised weight of this stage (0 when it holds no quantised matrix).</summary>
    public int QuantBits { get; }

    private readonly bool _owns;

    /// <summary>
    /// Wrap a loaded stage. Disposing this disposes <paramref name="weights"/> too, unless <paramref name="ownsWeights"/> is false (a model that keeps the <see cref="GpuWeights"/> itself and only
    /// borrows the block dequantisation: the Wan 2.2 DiT reads bf16, 8-bit and 4-bit exports through it).
    /// </summary>
    /// <param name="f8Scales">the decode scale of every 8-bit float (F8_E4M3) matrix, by name (<see cref="Flux2ComfyFormat.AdaptTransformerAsync"/>)</param>
    public Flux2Weights(Accelerator accelerator, GpuWeights weights, bool ownsWeights = true, IReadOnlyDictionary<string, float>? f8Scales = null)
    {
        _owns = ownsWeights; _acc = accelerator; _f8Scales = f8Scales;
        _w = weights; _f = new Flux2Kernels(accelerator); _u = new SkinTokensKernels(accelerator);
        weights.Metadata.TryGetValue("quant", out var quant);
        QuantBits = quant != null && quant.StartsWith("q8", StringComparison.Ordinal) ? 8 : 4;
        _wordsPerBlock = QuantBits == 8 ? 9 : 5;
        long most = 0;
        foreach (var name in weights.Names)
            if (weights.IsU32(name)) { var s = weights.Shape(name); most = Math.Max(most, (long)s[0] * (s[1] / _wordsPerBlock * 32)); }
            else if (weights.IsF8(name)) { var s = weights.Shape(name); most = Math.Max(most, (long)s[0] * s[1]); }
        if (most > 0) _scratch = accelerator.Allocate1D<uint>(most / 2);
    }

    /// <summary>Stream one stage's safetensors file from a model source (browser OPFS / hub, or HttpClient + a file store on desktop) onto the device.</summary>
    public static Task<Flux2Weights> LoadAsync(Accelerator accelerator, IModelSource source, string repo, string file, CancellationToken cancellationToken = default)
        => LoadAsync(accelerator, source, repo, file, Flux2TextEncoder.Layers, false, cancellationToken);

    /// <summary>The same, reading the first <paramref name="textEncoderLayers"/> layers of a Hugging Face Qwen3 text encoder (FLUX.2: 27; Z-Image: 35).</summary>
    public static Task<Flux2Weights> LoadAsync(Accelerator accelerator, IModelSource source, string repo, string file, int textEncoderLayers, CancellationToken cancellationToken = default)
        => LoadAsync(accelerator, source, repo, file, textEncoderLayers, false, cancellationToken);

    /// <summary>
    /// The same; <paramref name="finalNorm"/> also keeps the text encoder's final norm (<c>model.norm.weight</c>) for a model that reads the last hidden state after it (Qwen-Image's
    /// Qwen2.5-VL-7B: all 28 layers and the norm). ComfyUI's 8-bit "scaled" text encoders (one <c>scale_weight</c> per matrix) stay 8-bit on the device; a vision tower is never read.
    /// </summary>
    public static async Task<Flux2Weights> LoadAsync(Accelerator accelerator, IModelSource source, string repo, string file, int textEncoderLayers, bool finalNorm, CancellationToken cancellationToken = default)
    {
        _ = Trellis2.DiTKernels.BuildGemmAhead(accelerator, Trellis2.TiledGemm.ModeBf16);
        await using var stream = await source.OpenAsync(repo, file, cancellationToken);
        using var empty = JsonDocument.Parse("{}");
        var w = await GpuWeights.LoadAsync(accelerator, stream, empty.RootElement, $"{repo}/{file}", n => Flux2ComfyFormat.TextEncoderFilter(n, textEncoderLayers, finalNorm), cancellationToken);
        try
        {
            // ComfyUI's template files, rewritten into this library's layout as they land: a transformer in Black Forest Labs' layout (flux-2-klein, bf16 or 8-bit floats),
            // a text encoder in Hugging Face Qwen3 names (qwen_3_4b; only its first textEncoderLayers layers were read)
            Dictionary<string, float>? scales = null; (int Q, int Kv)? split = null;
            if (Flux2ComfyFormat.IsHfQwen3(w))
            {
                // the q | k | v split, read before the adapter fuses the three (any Qwen3 size: 0.6B 2048 | 1024 | 1024, 4B 4096 | 1024 | 1024, ...)
                if (w.Has("model.layers.0.self_attn.q_proj.weight")) split = (w.Shape("model.layers.0.self_attn.q_proj.weight")[0], w.Shape("model.layers.0.self_attn.k_proj.weight")[0]);
                scales = await Flux2ComfyFormat.AdaptTextEncoderAsync(accelerator, w, textEncoderLayers);
            }
            else if (Flux2ComfyFormat.IsBflTransformer(w)) scales = await Flux2ComfyFormat.AdaptTransformerAsync(accelerator, w);
            return new Flux2Weights(accelerator, w, true, scales) { FusedQkvSplit = split };
        }
        catch { w.Dispose(); throw; }
    }

    /// <summary>
    /// Load only the vision tower (<c>visual.*</c>) of a Qwen2.5-VL file, such as ComfyUI's <c>qwen_2.5_vl_7b_fp8_scaled.safetensors</c> (for <see cref="QwenImage.QwenVisionEncoder"/>).
    /// Names are kept as stored; an 8-bit scaled file's matrices stay 8-bit with their scales (<see cref="MatrixExact"/>).
    /// </summary>
    public static async Task<Flux2Weights> LoadVisionAsync(Accelerator accelerator, IModelSource source, string repo, string file, CancellationToken cancellationToken = default)
    {
        await using var stream = await source.OpenAsync(repo, file, cancellationToken);
        using var empty = JsonDocument.Parse("{}");
        var w = await GpuWeights.LoadAsync(accelerator, stream, empty.RootElement, $"{repo}/{file}", Flux2ComfyFormat.VisionFilter, cancellationToken);
        try { return new Flux2Weights(accelerator, w, true, await Flux2ComfyFormat.TakeF8ScalesAsync(accelerator, w, "")); }
        catch { w.Dispose(); throw; }
    }

    /// <summary>
    /// The rows of q and of each of k / v in a fused <c>self_attn.qkv_proj</c> when the adapter built it from a Hugging Face Qwen3 file (read before fusing); null for a file
    /// fused by our own export (Qwen3-4B's split).
    /// </summary>
    public (int Q, int Kv)? FusedQkvSplit { get; init; }

    public bool IsQuantized(string name) => _w.IsU32(name);
    /// <summary>Whether the stage holds tensor <paramref name="name"/>.</summary>
    public bool Has(string name) => _w.Has(name);
    /// <summary>Tensor <paramref name="name"/>'s shape.</summary>
    public int[] Shape(string name) => _w.Shape(name);
    /// <summary>Device bytes held (weights plus the dequantisation scratch).</summary>
    public long Bytes => _w.Bytes + (_scratch?.Length ?? 0) * 4;

    /// <summary>A weight matrix [N, K] as bf16: the stored tensor itself, or its dequantisation in the shared scratch (valid until the next call).</summary>
    public BV Matrix(string name)
    {
        if (_w.IsF8(name))
        {
            long count = 1; foreach (int d in _w.Shape(name)) count *= d;
            var dst = _scratch!.View.SubView(0, count / 2).Cast<uint, BFloat16>();
            WanComfyFormat.DecodeF8E4M3(_acc, _w.F8Words(name), dst, _f8Scales != null && _f8Scales.TryGetValue(name, out var sc) ? sc : throw new InvalidOperationException($"{name}: an 8-bit float matrix without a decode scale"));
            return dst;
        }
        if (!_w.IsU32(name)) return _w.BF16(name);
        var s = _w.Shape(name);
        int n = s[0], k = s[1] / _wordsPerBlock * 32;
        if (QuantBits == 8) _f.DequantQ8(_w.U32(name), _scratch!.View, n, k); else _f.DequantQ4(_w.U32(name), _scratch!.View, n, k);
        return _scratch.View.SubView(0, (long)n * k / 2).Cast<uint, BFloat16>();
    }

    /// <summary>
    /// An 8-bit float matrix decoded WITHOUT its scale (exact: every F8_E4M3 value is a bf16 value), paired with <see cref="ActivationScale"/>: the caller multiplies the matrix's input by
    /// the scale instead (s (x W) = (s x) W, and the bias is added after), so no weight is rounded the way <see cref="Matrix"/>'s folded decode (f8 * scale rounded to bf16) rounds it. Matches
    /// ComfyUI's fp32 "manual cast" of fp8_scaled files. Other matrices: <see cref="Matrix"/>. Valid until the next call.
    /// </summary>
    public BV MatrixExact(string name)
    {
        if (!_w.IsF8(name)) return Matrix(name);
        long count = 1; foreach (int d in _w.Shape(name)) count *= d;
        var dst = _scratch!.View.SubView(0, count / 2).Cast<uint, BFloat16>();
        WanComfyFormat.DecodeF8E4M3(_acc, _w.F8Words(name), dst, 1f);
        return dst;
    }

    /// <summary>The factor <see cref="MatrixExact"/> leaves to the input: an 8-bit matrix's decode scale, 1 for every other matrix.</summary>
    public float ActivationScale(string name) => _w.IsF8(name) && _f8Scales != null && _f8Scales.TryGetValue(name, out var s) ? s : 1f;

    /// <summary>
    /// W8A8 (<see cref="Q8Linear"/>): 8-bit matrices multiply straight from their blocks with activations quantised to 8 bits per block of 32, on packed int8 dot products,
    /// instead of a bf16 copy of the matrix and a float GEMM. True turns it on for every 8-bit matrix (ML_W8A8=1): faster on WebGPU with native packed int8 dot products (Chrome:
    /// the packed_4x8_integer_dot_product feature; with the default two-level activation scales the Wan Turbo transformer 1.10x per step), at a cost in quality that depends on
    /// the model (<see cref="AutoW8A8"/>).
    /// Null (the default) = only for a model that opts in on WebGPU with native packed dots; false (ML_W8A8=0) = never.
    /// </summary>
    public static bool? EnableW8A8 { get; set; } = Environment.GetEnvironmentVariable("ML_W8A8") switch { "1" => true, "0" => false, _ => null };

    /// <summary>Matrix names containing any of these stay on the float GEMM (ML_W8A8_SKIP, comma separated): for measuring which layers are sensitive.</summary>
    public static string[] SkipW8A8 { get; set; } = (Environment.GetEnvironmentVariable("ML_W8A8_SKIP") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    /// <summary>Whether <see cref="Linear"/> runs <paramref name="name"/> as W8A8.</summary>
    public bool UsesW8A8(string name) => QuantBits == 8 && _w.IsU32(name) && !SkipW8A8.Any(s => name.Contains(s, StringComparison.Ordinal))
        && (EnableW8A8 ?? (AutoW8A8 && _acc.AcceleratorType == AcceleratorType.WebGPU && _acc.Capabilities.PackedInt8DotProduct));

    /// <summary>
    /// Whether this model takes W8A8 automatically (<see cref="EnableW8A8"/> null): for a model whose W8A8 clips cost no more than its 8-bit weights do (PSNR against the bf16
    /// output within 1.5 dB of the 8-bit float output's). MEASURED with <see cref="Q8Linear"/>'s two-level activation scales: Wan 2.2's DiT qualifies (Turbo 832x480 x33:
    /// 32.4 dB against the bf16 video, the 8-bit weights alone 30.8 dB; Chrome 5.0 -> 4.5 s per step) and opts in; LTX-Video's does not (25.6 vs 32.1 dB), nor do the T5 encoders
    /// (unstable: 0.14 on one prompt with scales per 32). With one scale per 32 values Wan did not qualify either (27.4 dB).
    /// </summary>
    public bool AutoW8A8 { get; set; }

    /// <summary>nn.Linear with the matrix <paramref name="name"/> [N, K]: W8A8 when <see cref="UsesW8A8"/>, else <paramref name="kernels"/>' GEMM on <see cref="Matrix"/>.</summary>
    /// <param name="allowW8A8">false keeps this layer on the float GEMM (mixed precision: a layer whose input carries outliers that 8-bit activations cannot hold)</param>
    public void Linear(DiTKernels kernels, FV x, string name, BV? bias, FV o, int M, int K, int N, DiTKernels.Act act = DiTKernels.Act.None, bool allowW8A8 = true)
    {
        if (allowW8A8 && UsesW8A8(name)) { (_q8 ??= new Q8Linear(_acc)).Linear(x, _w.U32(name), bias, o, M, K, N, act); return; }
        kernels.Linear(x, Matrix(name), bias, o, M, K, N, act);
    }

    /// <summary>A small bf16 tensor (norm weight, bias).</summary>
    public BV Vector(string name) => _w.BF16(name);

    /// <summary>o[t, :] = row ids[t] of the embedding table <paramref name="name"/> ([vocab, C]), fp32.</summary>
    public void Embed(IV ids, string name, FV o, int count, int C)
    {
        if (_w.IsU32(name)) { if (QuantBits == 8) _f.DequantRows8(_w.U32(name), ids, o, count, C); else _f.DequantRows(_w.U32(name), ids, o, count, C); }
        else _u.Embed(ids, _w.BF16(name), o, count, C);
    }

    public void Dispose()
    {
        _scratch?.Dispose(); _scratch = null;
        _q8?.Dispose(); _q8 = null;
        if (_owns) _w.Dispose();
        _u.Dispose();
    }
}
