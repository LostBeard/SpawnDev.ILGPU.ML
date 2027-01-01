using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Multimodal;

/// <summary>
/// GPU (Rule 4 zero-copy) port of the gemma4 "Unified" multimodal projector — the device-side twin of the
/// CPU reference <see cref="Gemma4MultimodalProjector"/>. Turns preprocessed image patches and raw audio
/// frames into LLM-embedding-space vectors [N, EmbedDim] entirely on the accelerator, composed from the
/// existing, individually-verified ML kernels (<see cref="LayerNormKernel"/> double-Welford,
/// <see cref="FusedScaledMatMulKernel"/> as the ggml-layout linear, <see cref="NormalizationKernels"/>
/// weightless RMSNorm, <see cref="ElementWiseKernels.AddBias"/>) plus one small factorized 2D
/// position-embedding add kernel. Bit-for-bit close to the CPU reference (verified by
/// <c>Gemma4ProjectorGpu_*_MatchesCpu</c> PMT tests); the few-hundred media rows are small next to the 7 GB
/// decoder, but keeping them on the GPU removes the per-projection CPU matmul over the 6912→3840 and
/// 3840→3840 weights and is the foundation for a fully GPU-resident media splice.
///
/// Weights are uploaded once at construction and reused for every projection. The output of
/// <see cref="EncodeImageToBufferAsync"/> / <see cref="EncodeAudioToBufferAsync"/> is a GPU buffer the caller
/// owns and disposes (the zero-copy primitive); the <c>*Async</c> host-returning helpers exist for the
/// current host-side splice path and the equivalence tests.
///
/// Forward spec + verbatim llama.cpp citations: Plans/gemma4-multimodal-bringup.md and
/// Plans/gemma4-llamacpp-reference-snippets.md. Math (and the gemma4 quirks it encodes) is identical to the
/// CPU reference — see that class for the per-step commentary.
/// </summary>
public sealed class Gemma4MultimodalProjectorGpu : IDisposable
{
    // gemma4 graph epsilons (verbatim): patch LayerNorms use PyTorch default 1e-5; the weightless
    // pre-projection RMSNorm uses hparams.eps = 1e-6. Identical to the CPU reference.
    private const float LayerNormEps = 1e-5f;
    private const float RmsNormEps = 1e-6f;

    private readonly Accelerator _accel;
    private readonly LayerNormKernel _layerNorm;
    private readonly FusedScaledMatMulKernel _linear;   // ggml-layout linear: out[r,o] = Σ_i x[r,i]·W[o,i] (scale=1)
    private readonly ElementWiseKernels _elem;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _addPosKernel;

    // Weightless RMSNorm (two-pass, double-precision sum-of-squares — identical math to the CPU reference and
    // NormalizationKernels). Own the per-row invRms scratch and REUSE it (resize on growth) instead of the
    // append-forever temp-buffer list NormalizationKernels keeps — that would leak one small buffer per image.
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, float>? _rmsStatsKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _rmsApplyKernel;
    private MemoryBuffer1D<float, Stride1D.Dense>? _invRms;

    // Uploaded weights (owned, disposed in Dispose).
    private readonly MemoryBuffer1D<float, Stride1D.Dense>? _patchEmbdW, _patchEmbdB;
    private readonly MemoryBuffer1D<float, Stride1D.Dense>? _n1w, _n1b, _n2w, _n2b, _n3w, _n3b;
    private readonly MemoryBuffer1D<float, Stride1D.Dense>? _posEmbd, _mmW;
    private readonly MemoryBuffer1D<float, Stride1D.Dense>? _mmAW;

    /// <summary>Embedding dim of the LLM (projection output), 3840 for gemma4 12B.</summary>
    public int EmbedDim { get; }
    /// <summary>Flattened patch length the vision path consumes (6912 = 48*48*3).</summary>
    public int PatchLen { get; }
    /// <summary>Raw audio frame length (640 samples).</summary>
    public int AudioFrameLen { get; }
    /// <summary>Position-embedding table length (1120) — caps the resized grid to this many patches per axis.</summary>
    public int PosTableLen { get; }

    /// <summary>True if the vision projector (gemma4uv) weights are loaded.</summary>
    public bool SupportsVision => _patchEmbdW != null;
    /// <summary>True if the audio projector (gemma4ua) weights are loaded.</summary>
    public bool SupportsAudio => _mmAW != null;

    /// <summary>From a whole-file parsed mmproj: every tensor widened to a host float[] and uploaded. Prefer <see cref="LoadAsync"/>, which streams.</summary>
    public Gemma4MultimodalProjectorGpu(Accelerator accel, MmprojModel mm)
        : this(accel, Gemma4ProjectorWeights.FromMmproj(mm)) { }

    /// <summary>From host weights (the synthetic-weight equivalence tests; a real mmproj loads through <see cref="LoadAsync"/>).</summary>
    public Gemma4MultimodalProjectorGpu(Accelerator accel, Gemma4ProjectorWeights w)
        : this(accel, w.EmbedDim, w.PatchLen, w.AudioFrameLen, w.PosTableLen, Up(accel, w.HasVision ? w.PatchEmbdW : null), Up(accel, w.HasVision ? w.PatchEmbdB : null),
              Up(accel, w.HasVision ? w.PatchNorm1W : null), Up(accel, w.HasVision ? w.PatchNorm1B : null), Up(accel, w.HasVision ? w.PatchNorm2W : null),
              Up(accel, w.HasVision ? w.PatchNorm2B : null), Up(accel, w.HasVision ? w.PatchNorm3W : null), Up(accel, w.HasVision ? w.PatchNorm3B : null),
              Up(accel, w.HasVision ? w.PosEmbd : null), Up(accel, w.HasVision ? w.MmInputProjW : null), Up(accel, w.HasAudio ? w.MmAInputProjW : null)) { }

    private static MemoryBuffer1D<float, Stride1D.Dense>? Up(Accelerator accel, float[]? a) => a == null ? null : accel.Allocate1D(a);

    private Gemma4MultimodalProjectorGpu(Accelerator accel, int embedDim, int patchLen, int audioFrameLen, int posTableLen,
        MemoryBuffer1D<float, Stride1D.Dense>? patchEmbdW, MemoryBuffer1D<float, Stride1D.Dense>? patchEmbdB,
        MemoryBuffer1D<float, Stride1D.Dense>? n1w, MemoryBuffer1D<float, Stride1D.Dense>? n1b, MemoryBuffer1D<float, Stride1D.Dense>? n2w,
        MemoryBuffer1D<float, Stride1D.Dense>? n2b, MemoryBuffer1D<float, Stride1D.Dense>? n3w, MemoryBuffer1D<float, Stride1D.Dense>? n3b,
        MemoryBuffer1D<float, Stride1D.Dense>? posEmbd, MemoryBuffer1D<float, Stride1D.Dense>? mmW, MemoryBuffer1D<float, Stride1D.Dense>? mmAW)
    {
        _accel = accel;
        EmbedDim = embedDim;
        PatchLen = patchLen;
        AudioFrameLen = audioFrameLen;
        PosTableLen = posTableLen;

        _layerNorm = new LayerNormKernel(accel);
        _linear = new FusedScaledMatMulKernel(accel);
        _elem = new ElementWiseKernels(accel);

        _patchEmbdW = patchEmbdW; _patchEmbdB = patchEmbdB;
        _n1w = n1w; _n1b = n1b; _n2w = n2w; _n2b = n2b; _n3w = n3w; _n3b = n3b;
        _posEmbd = posEmbd; _mmW = mmW; _mmAW = mmAW;
    }

    /// <summary>
    /// Load the projector from an mmproj GGUF stream (seekable: a file, an OPFS / hub stream), zero-copy: the header is parsed, then every tensor's
    /// bytes go from the stream to the device (CopyFromStreamAsync: the browser's JS streams never enter the managed heap) and f16 / bf16 are widened
    /// to f32 ON the device. Until 2026-11-29 the pipeline read the whole mmproj (~167 MB) into a byte[] (three copies on the stream path) and
    /// widened every tensor to a host float[] (~209 MB) before uploading (Plans/audit-weight-loading-2026-10-19.md V4). The caller owns the stream.
    /// </summary>
    public static async Task<Gemma4MultimodalProjectorGpu> LoadAsync(Accelerator accel, Stream mmproj, CancellationToken ct = default)
    {
        if (!mmproj.CanSeek) throw new ArgumentException("The mmproj stream must be seekable (a file, OPFS or hub read stream): each tensor is read at its offset.", nameof(mmproj));
        mmproj.Seek(0, SeekOrigin.Begin);
        var mm = await MmprojModel.LoadHeaderAsync(mmproj, ct).ConfigureAwait(false);
        var gguf = mm.Gguf;
        var loaded = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        Action<Index1D, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? h2f = null;
        Action<Index1D, ArrayView1D<BFloat16, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? b2f = null;
        async Task<MemoryBuffer1D<float, Stride1D.Dense>?> Load(string name, bool present)
        {
            var t = present ? mm.FindTensor(name) : null;
            if (t == null) return null;
            long n = t.Dimensions.Aggregate(1L, (a, b) => a * b);
            mmproj.Seek(gguf.GetTensorDataOffset(t), SeekOrigin.Begin);
            var f = accel.Allocate1D<float>(n);
            loaded.Add(f);
            switch (t.Type)
            {
                case GGMLType.F32:
                    await Hub.UploadRoom.CopyAsync(accel, f.View, mmproj, ct).ConfigureAwait(false);
                    break;
                case GGMLType.F16:
                {
                    using var h = accel.Allocate1D<global::ILGPU.Half>(n);
                    await Hub.UploadRoom.CopyAsync(accel, h.View, mmproj, ct).ConfigureAwait(false);
                    h2f ??= accel.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(HalfToF32Impl);
                    h2f((int)n, h.View, f.View);
                    await accel.SynchronizeAsync().ConfigureAwait(false);   // the half staging buffer is freed at the end of this block
                    break;
                }
                case GGMLType.BF16:
                {
                    using var h = accel.Allocate1D<BFloat16>(n);
                    await Hub.UploadRoom.CopyAsync(accel, h.View, mmproj, ct).ConfigureAwait(false);
                    b2f ??= accel.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<BFloat16, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(Bf16ToF32Impl);
                    b2f((int)n, h.View, f.View);
                    await accel.SynchronizeAsync().ConfigureAwait(false);
                    break;
                }
                default:
                    throw new NotSupportedException($"mmproj tensor '{name}' is {t.Type}: the projector loads F32 / F16 / BF16 tensors (a quantized mmproj is not supported yet).");
            }
            return f;
        }
        try
        {
            bool v = mm.HasVisionEncoder, a = mm.HasAudioEncoder;
            var patchEmbdW = await Load("v.patch_embd.weight", v); var patchEmbdB = await Load("v.patch_embd.bias", v);
            var n1w = await Load("v.patch_norm.1.weight", v); var n1b = await Load("v.patch_norm.1.bias", v);
            var n2w = await Load("v.patch_norm.2.weight", v); var n2b = await Load("v.patch_norm.2.bias", v);
            var n3w = await Load("v.patch_norm.3.weight", v); var n3b = await Load("v.patch_norm.3.bias", v);
            var pos = await Load("v.position_embd.weight", v); var mmW = await Load("mm.input_projection.weight", v);
            var mmAW = await Load("mm.a.input_projection.weight", a);
            return new Gemma4MultimodalProjectorGpu(accel, mm.VisionProjectionDim, mm.GetTensorShape("v.patch_embd.weight")?[0] ?? 6912, mm.AudioFrameLength,
                mm.GetTensorShape("v.position_embd.weight")?[1] ?? 1120, patchEmbdW, patchEmbdB, n1w, n1b, n2w, n2b, n3w, n3b, pos, mmW, mmAW);
        }
        catch
        {
            foreach (var b in loaded) b.Dispose();
            throw;
        }
    }

    private static void HalfToF32Impl(Index1D i, ArrayView1D<global::ILGPU.Half, Stride1D.Dense> src, ArrayView1D<float, Stride1D.Dense> dst) => dst[i] = PrecisionConvert.ConvertToSingle(src[i]);
    private static void Bf16ToF32Impl(Index1D i, ArrayView1D<BFloat16, Stride1D.Dense> src, ArrayView1D<float, Stride1D.Dense> dst) => dst[i] = PrecisionConvert.ConvertToSingle(src[i]);

    /// <summary>
    /// Vision forward on the GPU. Input <paramref name="patchesGpu"/> = [nPatches, PatchLen] preprocessed
    /// patch vectors (channel-outermost row-major, /255). Returns a [nPatches, EmbedDim] GPU buffer (caller
    /// owns + disposes) of LLM-space embeddings, to be spliced RAW (no sqrt(n_embd) scale). All intermediate
    /// buffers are disposed after a single drain so this is safe on the command-batched browser backends.
    /// </summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> EncodeImageToBufferAsync(
        ArrayView1D<float, Stride1D.Dense> patchesGpu, int nPatches, int nCols, int nRows)
    {
        if (_patchEmbdW == null) throw new InvalidOperationException("mmproj has no vision encoder.");
        if (patchesGpu.Length != (long)nPatches * PatchLen)
            throw new ArgumentException($"patches length {patchesGpu.Length} != nPatches({nPatches})*PatchLen({PatchLen}).");
        if (nCols > PosTableLen || nRows > PosTableLen)
            throw new ArgumentException($"grid {nCols}x{nRows} exceeds position table length {PosTableLen}.");

        int D = EmbedDim;
        EnsurePosKernel();
        EnsureRmsKernels();

        // Intermediates: distinct buffers everywhere (no input==output aliasing — WebGPU forbids binding the
        // same buffer to two slots). All kept alive until the post-drain disposal below.
        var x1 = _accel.Allocate1D<float>((long)nPatches * PatchLen); // patch_norm.1 output
        var x2 = _accel.Allocate1D<float>((long)nPatches * D);        // patch_embd + bias
        var x3 = _accel.Allocate1D<float>((long)nPatches * D);        // patch_norm.2 (+ pos in place)
        var x5 = _accel.Allocate1D<float>((long)nPatches * D);        // patch_norm.3
        var x6 = _accel.Allocate1D<float>((long)nPatches * D);        // weightless RMSNorm
        var outp = _accel.Allocate1D<float>((long)nPatches * D);      // mm.input_projection

        // 1. patch_norm.1 — LayerNorm over the PatchLen patch dim.
        _layerNorm.Forward(patchesGpu, x1.View, _n1w!.View, _n1b!.View, nPatches, PatchLen, LayerNormEps);
        // 2. patch_embd matmul (PatchLen -> D) + bias.
        _linear.Forward(x1.View, _patchEmbdW.View, x2.View, nPatches, PatchLen, D, 1f);
        _elem.AddBias(x2.View, _patchEmbdB!.View, nPatches * D, D);
        // 3. patch_norm.2 — LayerNorm over D.
        _layerNorm.Forward(x2.View, x3.View, _n2w!.View, _n2b!.View, nPatches, D, LayerNormEps);
        // 4. + factorized 2D position embedding (in place on x3, one store per thread at its own index).
        _addPosKernel!(nPatches * D, x3.View, _posEmbd!.View, D, nCols, PosTableLen);
        // 5. patch_norm.3 — LayerNorm over D (post-position).
        _layerNorm.Forward(x3.View, x5.View, _n3w!.View, _n3b!.View, nPatches, D, LayerNormEps);
        // 6. weightless RMSNorm (embedding_pre_projection_norm).
        RmsNormWeightless(x5.View, x6.View, nPatches, D, RmsNormEps);
        // 7. mm.input_projection (D -> D), no bias/activation.
        _linear.Forward(x6.View, _mmW!.View, outp.View, nPatches, D, D, 1f);

        await _accel.SynchronizeAsync(); // drain before disposing intermediates (browser-safe)
        x1.Dispose(); x2.Dispose(); x3.Dispose(); x5.Dispose(); x6.Dispose();
        return outp;
    }

    /// <summary>
    /// Audio forward on the GPU. Input <paramref name="framesGpu"/> = [nFrames, AudioFrameLen] raw-waveform
    /// frames. Returns a [nFrames, EmbedDim] GPU buffer (caller owns + disposes). Graph:
    /// weightless RMSNorm(AudioFrameLen) -> mm.a.input_projection(AudioFrameLen -> EmbedDim).
    /// </summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> EncodeAudioToBufferAsync(
        ArrayView1D<float, Stride1D.Dense> framesGpu, int nFrames)
    {
        if (_mmAW == null) throw new InvalidOperationException("mmproj has no audio encoder.");
        if (framesGpu.Length != (long)nFrames * AudioFrameLen)
            throw new ArgumentException($"frames length {framesGpu.Length} != nFrames({nFrames})*AudioFrameLen({AudioFrameLen}).");

        EnsureRmsKernels();
        var aRms = _accel.Allocate1D<float>((long)nFrames * AudioFrameLen);
        var outp = _accel.Allocate1D<float>((long)nFrames * EmbedDim);

        RmsNormWeightless(framesGpu, aRms.View, nFrames, AudioFrameLen, RmsNormEps);
        _linear.Forward(aRms.View, _mmAW.View, outp.View, nFrames, AudioFrameLen, EmbedDim, 1f);

        await _accel.SynchronizeAsync();
        aRms.Dispose();
        return outp;
    }

    /// <summary>Upload host patches, run the vision forward on the GPU, return the [nPatches, EmbedDim] GPU
    /// buffer (caller owns + disposes) — NO host readback. The zero-copy splice path: the result stays GPU-side
    /// and its rows are fed straight into the decoder as <c>inputs_embeds</c>.</summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> EncodeImageToBufferAsync(
        float[] patches, int nPatches, int nCols, int nRows)
    {
        using var pin = _accel.Allocate1D(patches); // EncodeImageToBufferAsync drains before returning → safe to dispose
        return await EncodeImageToBufferAsync(pin.View, nPatches, nCols, nRows);
    }

    /// <summary>Upload host frames, run the audio forward on the GPU, return the [nFrames, EmbedDim] GPU buffer
    /// (caller owns + disposes) — NO host readback.</summary>
    public async Task<MemoryBuffer1D<float, Stride1D.Dense>> EncodeAudioToBufferAsync(float[] frames, int nFrames)
    {
        using var pin = _accel.Allocate1D(frames);
        return await EncodeAudioToBufferAsync(pin.View, nFrames);
    }

    /// <summary>Host-returning vision forward (uploads patches, runs on GPU, reads back). Matches the CPU
    /// reference's <see cref="Gemma4MultimodalProjector.EncodeImage"/> signature; used by the equivalence tests.</summary>
    public async Task<float[]> EncodeImageAsync(float[] patches, int nPatches, int nCols, int nRows)
    {
        using var pin = _accel.Allocate1D(patches);
        using var buf = await EncodeImageToBufferAsync(pin.View, nPatches, nCols, nRows);
        return await buf.CopyToHostAsync<float>(0, (long)nPatches * EmbedDim);
    }

    /// <summary>Host-returning audio forward. Matches <see cref="Gemma4MultimodalProjector.EncodeAudio"/>.</summary>
    public async Task<float[]> EncodeAudioAsync(float[] frames, int nFrames)
    {
        using var pin = _accel.Allocate1D(frames);
        using var buf = await EncodeAudioToBufferAsync(pin.View, nFrames);
        return await buf.CopyToHostAsync<float>(0, (long)nFrames * EmbedDim);
    }

    private void EnsurePosKernel()
    {
        _addPosKernel ??= _accel.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int>(AddPositionEmbeddingImpl);
    }

    private void EnsureRmsKernels()
    {
        _rmsStatsKernel ??= _accel.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, float>(RmsNormStatsImpl);
        _rmsApplyKernel ??= _accel.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int>(RmsNormApplyImpl);
    }

    /// <summary>Weightless RMSNorm: out[r,c] = in[r,c] / sqrt(mean(in[r,:]^2) + eps). Two-pass (WebGL-TF safe:
    /// each thread writes one output at its own index), double-precision sum-of-squares. Reuses the per-row
    /// invRms scratch (resize on growth). Caller must keep <paramref name="input"/> != <paramref name="output"/>.</summary>
    private void RmsNormWeightless(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int rows, int C, float eps)
    {
        if (_invRms == null || _invRms.Length < rows)
        {
            _invRms?.Dispose();
            _invRms = _accel.Allocate1D<float>(rows);
        }
        _rmsStatsKernel!(rows, input, _invRms.View, C, eps);
        _rmsApplyKernel!(rows * C, input, output, _invRms.View, C);
    }

    private static void RmsNormStatsImpl(Index1D row,
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> invRms, int C, float eps)
    {
        int offset = row * C;
        double sumSq = 0.0;
        for (int i = 0; i < C; i++) { double v = input[offset + i]; sumSq += v * v; }
        invRms[row] = 1f / MathF.Sqrt((float)(sumSq / C) + eps);
    }

    private static void RmsNormApplyImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> invRms, int C)
    {
        int row = idx / C;
        output[idx] = input[idx] * invRms[row];
    }

    /// <summary>Add the factorized 2D position embedding in place: row p (grid (p%nCols, p/nCols)) gets
    /// tbl_x[:, p%nCols] + tbl_y[:, p/nCols]. posEmbd flat = ne0=D (contiguous), ne1=PosTableLen positions,
    /// ne2=2 axis (0=x at base 0, 1=y at base D*PosTableLen). One thread per element → write index == thread
    /// index (WebGL Transform-Feedback safe). Mirrors CPU AddPositionEmbedding exactly.</summary>
    private static void AddPositionEmbeddingImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView1D<float, Stride1D.Dense> posEmbd,
        int D, int nCols, int posTableLen)
    {
        int p = idx / D;
        int e = idx % D;
        int px = p % nCols;
        int py = p / nCols;
        int yAxisBase = D * posTableLen;
        x[idx] += posEmbd[px * D + e] + posEmbd[yAxisBase + py * D + e];
    }

    public void Dispose()
    {
        _patchEmbdW?.Dispose(); _patchEmbdB?.Dispose();
        _n1w?.Dispose(); _n1b?.Dispose(); _n2w?.Dispose(); _n2b?.Dispose(); _n3w?.Dispose(); _n3b?.Dispose();
        _posEmbd?.Dispose(); _mmW?.Dispose(); _mmAW?.Dispose();
        _invRms?.Dispose();
        _layerNorm.Dispose();
        (_elem as IDisposable)?.Dispose();
    }
}
