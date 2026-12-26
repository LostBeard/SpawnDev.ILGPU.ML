using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Multimodal;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using TypedArray = SpawnDev.SpawnJS.JSObjects.TypedArray;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// A decoded image for <see cref="Gemma4MultimodalPipeline"/>: 8-bit interleaved <b>RGB</b> (HWC,
/// length = Width*Height*3) — not RGBA. Decoding (PNG/JPEG → RGB) is the caller's job —
/// ImageSharp/System.Drawing on desktop, canvas/<see cref="MediaInterop"/> in the browser — so the
/// library stays decoder-agnostic.
/// </summary>
/// <remarks>
/// Browser callers with a JS typed array of RGB bytes should use <see cref="FromRgbTypedArray"/>
/// (one <c>ReadBytes</c> for CPU <see cref="Gemma4ImagePreprocessor"/>) or
/// <see cref="UploadRgbToDevice"/> when they only need the bytes on the GPU. There is no GPU
/// smart_resize/im2col path yet, so generation still goes through host RGB for preprocess.
/// </remarks>
public readonly record struct ImageInput(byte[] Rgb, int Width, int Height)
{
    /// <summary>
    /// Browser path: packed RGB TypedArray (<c>byteLength &gt;= Width*Height*3</c>, not RGBA).
    /// Copies once via <c>ReadBytes</c> for CPU <see cref="Gemma4ImagePreprocessor"/> — prefer this
    /// over converting in the caller. Does not invent a GPU preprocess path.
    /// </summary>
    public static ImageInput FromRgbTypedArray(TypedArray rgbBytes, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(rgbBytes);
        long expected = (long)width * height * 3;
        if (rgbBytes.ByteLength < expected)
            throw new ArgumentException(
                $"RGB TypedArray byteLength {rgbBytes.ByteLength} is shorter than width*height*3 ({expected}). " +
                "ImageInput expects interleaved RGB (3 bytes/pixel), not RGBA.",
                nameof(rgbBytes));
        return new ImageInput(rgbBytes.ReadBytes(0, expected), width, height);
    }

    /// <summary>
    /// Zero-copy JS→GPU upload of packed RGB (<c>Width*Height*3</c> bytes) via
    /// <see cref="MediaInterop.UploadToDevice{T}"/> — bytes never enter the .NET managed heap.
    /// Caller owns the returned buffer. Throws on non-browser accelerators.
    /// </summary>
    /// <remarks>
    /// Useful when RGB is already contiguous in JS and the next consumer is a GPU kernel.
    /// <see cref="Gemma4MultimodalPipeline"/> generation still needs host RGB for
    /// <see cref="Gemma4ImagePreprocessor"/> today — use <see cref="FromRgbTypedArray"/> for that.
    /// </remarks>
    public static MemoryBuffer1D<byte, Stride1D.Dense> UploadRgbToDevice(
        Accelerator accelerator, TypedArray rgbBytes, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        ArgumentNullException.ThrowIfNull(rgbBytes);
        long expected = (long)width * height * 3;
        if (rgbBytes.ByteLength < expected)
            throw new ArgumentException(
                $"RGB TypedArray byteLength {rgbBytes.ByteLength} is shorter than width*height*3 ({expected}). " +
                "Expected interleaved RGB (3 bytes/pixel), not RGBA.",
                nameof(rgbBytes));

        var buf = accelerator.Allocate1D<byte>(expected);
        try
        {
            MediaInterop.UploadToDevice(rgbBytes, buf);
            return buf;
        }
        catch
        {
            buf.Dispose();
            throw;
        }
    }
}

/// <summary>
/// First-class MULTIMODAL generation for Gemma 4 12B "Unified" (encoder-free): text + image + audio + video
/// → text, in one call. Wraps the proven pieces so a consumer never touches the low-level plumbing:
/// gemma4 chat template, host-side token-embedding gather, the mmproj vision/audio projection
/// (<see cref="Gemma4MultimodalProjector"/>), the RAW media-embedding splice between the gemma4 media
/// markers, and the O(n) <c>inputs_embeds</c> KV-cache decode. Mirrors <see cref="GgufTextGenerationPipeline"/>
/// (the text-only twin) — same ergonomics, plus media inputs.
///
/// Usage:
/// <code>
/// using var pipe = await Gemma4MultimodalPipeline.CreateAsync(accel, textGgufPath, mmprojPath);
/// string answer = await pipe.GenerateAsync("Describe this.", images: [new ImageInput(rgb, w, h)]);
/// </code>
///
/// Images are preprocessed via <see cref="Gemma4ImagePreprocessor"/> (smart_resize+PAD_CEIL+im2col), audio
/// via <see cref="Gemma4AudioPreprocessor"/> (16 kHz → 640-sample frames); each media item becomes its own
/// marker-wrapped block (multiple images = VIDEO frames). Text rows are gathered ×sqrt(n_embd); media rows
/// are spliced RAW (gemma4 scales only token embeddings). NOTE: the host-side token-row gather reads the
/// GGUF stream synchronously — desktop-ready; a browser (async-only stream) build is a follow-up.
/// </summary>
public sealed class Gemma4MultimodalPipeline : IDisposable
{
    private readonly Accelerator _accel;
    private readonly Kernels.GpuArgMax _argmax;
    private readonly Stream _textStream;          // kept open for token_embd row gather
    private readonly GGUFModel _model;
    private readonly InferenceSession _session;
    private readonly SentencePieceTokenizer _tok;
    private readonly Gemma4MultimodalProjectorGpu _projector;
    private readonly GGUFTensorInfo _tokenEmbd;
    private readonly GGUFDecodeKVCache _cache;
    private readonly bool _ownsSession;

    private readonly int _nEmbd;
    private readonly float _embScale;
    private readonly int _turnO, _turnC, _eos, _bos, _think, _imgBegin, _imgEnd, _audBegin, _audEnd;
    private readonly int _channelO, _channelC;

    /// <summary>True when the model's own chat template (GGUF <c>tokenizer.chat_template</c>) opens the model turn with an EMPTY thought
    /// block when thinking is off: <c>&lt;|turn&gt;model\n&lt;|channel&gt;thought\n&lt;channel|&gt;</c>. Gemma 4 12B and 26B-A4B do; E2B/E4B don't
    /// (their generation prompt is only <c>&lt;|turn&gt;model\n</c>). Read from the template, not assumed per size.</summary>
    public bool EmptyThoughtWhenThinkingOff { get; }

    /// <summary>The model's SentencePiece tokenizer (from the GGUF vocab).</summary>
    public SentencePieceTokenizer Tokenizer => _tok;
    /// <summary>True if the mmproj carries the vision projector (gemma4uv).</summary>
    public bool SupportsImages { get; }
    /// <summary>True if the mmproj carries the audio projector (gemma4ua).</summary>
    public bool SupportsAudio { get; }

    /// <summary>
    /// Create a pipeline from the text decoder GGUF + the companion mmproj GGUF. Opens the text model with
    /// the <c>inputs_embeds</c> entry, loads the projector, and wires the KV-cache decode. The caller owns
    /// the <paramref name="accelerator"/>; this pipeline owns everything it creates (disposed in Dispose).
    /// </summary>
    public static async Task<Gemma4MultimodalPipeline> CreateAsync(
        Accelerator accelerator, string textGgufPath, string mmprojPath, int maxSeqLen = 4096)
    {
        var stream = File.OpenRead(textGgufPath);              // stays open for token-row gather
        InferenceSession? session = null; Gemma4MultimodalProjectorGpu? projector = null;
        try
        {
        var model = await GGUFParser.ParseHeaderAsync(stream);
        model.SourceStream = stream;
        session = await InferenceSession.CreateFromGGUFFileAsync(accelerator, textGgufPath, acceptInputsEmbeds: true);
        await using (var mmproj = new FileStream(mmprojPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.Asynchronous | FileOptions.RandomAccess))
            projector = await Gemma4MultimodalProjectorGpu.LoadAsync(accelerator, mmproj);   // streamed to the device (zero-copy)
        // (Tried raising GraphExecutor.SyncIntervalNodes to drop the mid-forward drains — it was SLOWER:
        // the periodic command-buffer flushes let the GPU start work while the CPU keeps dispatching, so the
        // default 64 stays. The token-by-token prefill is the real win.)
        return new Gemma4MultimodalPipeline(accelerator, stream, model, session, projector, maxSeqLen, ownsSession: true);
        }
        catch { projector?.Dispose(); session?.Dispose(); stream.Dispose(); throw; }      // the text model stayed on the device when the second file failed
    }

    /// <summary>
    /// Browser/stream create: build the pipeline from async, seekable streams instead of file paths — so a
    /// hub <c>TorrentReadStream</c> / OPFS source can feed it (no local file). <paramref name="openTextGguf"/>
    /// opens a FRESH seekable read stream over the text GGUF each call; it's called TWICE — once for the
    /// session's weight upload, once kept open for the per-row token-embedding gather (two concurrent seekable
    /// readers over the same cached torrent are fine). <paramref name="mmprojStream"/> must be seekable: the projector streams each tensor
    /// from it to the device (<see cref="Gemma4MultimodalProjectorGpu.LoadAsync"/>; it was read whole into a byte[] until 2026-11-29). The caller
    /// owns the accelerator and the stream.
    /// </summary>
    public static async Task<Gemma4MultimodalPipeline> CreateFromStreamsAsync(
        Accelerator accelerator, Func<Task<Stream>> openTextGguf, Stream mmprojStream,
        int maxSeqLen = 4096, Action<string, int>? onProgress = null)
    {
        // 1) Upload the text decoder weights to the GPU from one stream (closed after the upload, or with the session when the model goes on reading it).
        var session = await InferenceSession.FromOwnSourceAsync(await openTextGguf(), s => InferenceSession.CreateFromGGUFStreamAsync(accelerator, s, onProgress, default, acceptInputsEmbeds: true));

        // 2) Keep a second seekable stream open for the host-side token-row gather.
        Stream? gatherStream = null; Gemma4MultimodalProjectorGpu? projector = null;
        try
        {
            gatherStream = await openTextGguf();
            var model = await GGUFParser.ParseHeaderAsync(gatherStream);
            model.SourceStream = gatherStream;

            // 3) mmproj: each tensor streamed to the device.
            projector = await Gemma4MultimodalProjectorGpu.LoadAsync(accelerator, mmprojStream);

            return new Gemma4MultimodalPipeline(accelerator, gatherStream, model, session, projector, maxSeqLen, ownsSession: true);
        }
        catch { projector?.Dispose(); session.Dispose(); gatherStream?.Dispose(); throw; }
    }

    private Gemma4MultimodalPipeline(Accelerator accelerator, Stream textStream, GGUFModel model,
        InferenceSession session, Gemma4MultimodalProjectorGpu projector, int maxSeqLen, bool ownsSession)
    {
        _accel = accelerator;
        _argmax = new Kernels.GpuArgMax(accelerator);
        _textStream = textStream;
        _model = model;
        _session = session;
        _projector = projector;
        _ownsSession = ownsSession;
        _tok = SentencePieceTokenizer.FromGGUF(model)
            ?? throw new InvalidOperationException("GGUF model has no SentencePiece tokenizer metadata.");
        _tokenEmbd = model.Tensors.FirstOrDefault(t => t.Name == "token_embd.weight")
            ?? throw new InvalidOperationException("GGUF model has no token_embd.weight.");
        _nEmbd = (int)model.EmbeddingLength;
        _embScale = MathF.Sqrt(_nEmbd);
        SupportsImages = projector.SupportsVision;
        SupportsAudio = projector.SupportsAudio;

        int Id(string s) => _tok.TryGetId(s, out var v) ? v : -1;
        _turnO = Id("<|turn>"); _turnC = Id("<turn|>"); _eos = Id("<eos>"); _bos = Id("<bos>"); _think = Id("<|think|>");
        _imgBegin = Id("<|image>"); _imgEnd = Id("<image|>"); _audBegin = Id("<|audio>"); _audEnd = Id("<audio|>");
        _channelO = Id("<|channel>"); _channelC = Id("<channel|>");
        // The template's literal for the empty thought block, as it appears in the jinja source ('\n' escaped).
        EmptyThoughtWhenThinkingOff = _channelO >= 0 && _channelC >= 0
            && (model.GetMetadataString("tokenizer.chat_template")?.Contains("'<|channel>thought\\n<channel|>'", StringComparison.Ordinal) ?? false);

        var (kvHeads, hd) = GGUFGraphBuilder.GetKvCacheGeometry(model);
        // bf16 KV cache (the default — ~½ KV VRAM). Geordi's BFloat16 CUDA store/load fix shipped in
        // SpawnDev.ILGPU 4.13.0-local.4; bf16 store/load is now correct on CUDA/OpenCL/WebGPU/WebGL/Wasm.
        _cache = new GGUFDecodeKVCache(accelerator, kvHeads, hd, maxSeqLen);
        _session.EnableGGUFDecode(_cache);
        // Fixed-shape decode loop: recycle per-step output buffers + warm-cache the proven-stable shape readbacks
        // (the cache self-validates via probe→stable→finalize; this loop argmaxes each step's logits before the
        // next step, satisfying the output-recycling contract). See GgufTextGenerationPipeline.
        _session.CacheShapeReadbacks = true;
    }

    /// <summary>
    /// Generate a response to <paramref name="prompt"/> with optional <paramref name="images"/> and
    /// <paramref name="audio"/> (16 kHz mono float samples). Returns the decoded assistant text (includes
    /// gemma4's &lt;|channel&gt;thought block — split on the channel markers for the final answer only).
    /// <paramref name="onToken"/> streams (tokenCount, textSoFar) per token. Greedy decode.
    /// </summary>
    /// <param name="systemPrompt">Optional system text (the system turn, after the thinking toggle).</param>
    public async Task<string> GenerateAsync(string prompt,
        IReadOnlyList<ImageInput>? images = null, IReadOnlyList<float[]>? audio = null,
        int maxNewTokens = 256, bool thinking = true, Func<int, string, Task>? onToken = null, string? systemPrompt = null)
    {
        _session.ResetGGUFDecode();
        var (imageBlocks, audioBlocks) = await ProjectMediaAsync(images, audio);
        try
        {
            // Full single-turn gemma4 chat template (BOS + system + user[+media] + model), media spliced RAW.
            var rows = new List<EmbRow>();
            if (_bos >= 0) await CtrlAsync(rows, _bos);
            await SystemTurnAsync(rows, thinking, systemPrompt);
            // await CtrlAsync(rows, _turnO); await TextAsync(rows, "system\n"); if (thinking && _think >= 0) await CtrlAsync(rows, _think); await TextAsync(rows, "\n"); await CtrlAsync(rows, _turnC); await TextAsync(rows, "\n");   // before 2026-12-23
            await CtrlAsync(rows, _turnO); await TextAsync(rows, "user\n");
            await AppendMediaAsync(rows, imageBlocks, audioBlocks);
            await TextAsync(rows, prompt); await CtrlAsync(rows, _turnC); await TextAsync(rows, "\n");
            await ModelTurnAsync(rows, thinking);
            // await CtrlAsync(rows, _turnO); await TextAsync(rows, "model\n");   // before 2026-12-23
            return await PrefillAndGenerateAsync(rows, maxNewTokens, onToken);
        }
        finally { DisposeBlocks(imageBlocks); DisposeBlocks(audioBlocks); }
    }

    /// <summary>Start a multi-turn chat. The KV cache is reused ACROSS turns (only each new turn is
    /// prefilled — O(new tokens), not O(whole conversation)), so it stays coherent like llama.cpp/ollama
    /// chat. One chat at a time per pipeline (single KV cache); starting a new chat resets the cache.</summary>
    /// <param name="systemPrompt">Optional system text, sent once in the first turn's system block.</param>
    public Gemma4Chat StartChat(bool thinking = true, string? systemPrompt = null) => new Gemma4Chat(this, thinking, systemPrompt);

    /// <summary>The system turn, as gemma4's own chat template (and ChatTemplates' text path) emits it: only when it carries
    /// something — the <c>&lt;|think|&gt;</c> toggle and/or a system prompt. With thinking off and no system prompt there is NO
    /// system turn. (Until 2026-12-23 an EMPTY system turn was always emitted: off-template, and the 12B then reasoned at
    /// length in its thought channel on audio turns instead of emitting the empty thought block thinking-off models give.)</summary>
    /// <summary>The open model turn (the generation prompt): <c>&lt;|turn&gt;model\n</c>, plus the empty thought block
    /// <c>&lt;|channel&gt;thought\n&lt;channel|&gt;</c> when thinking is off and the model's template writes one
    /// (<see cref="EmptyThoughtWhenThinkingOff"/>), so the model starts at its answer instead of writing the block itself.</summary>
    private async Task ModelTurnAsync(List<EmbRow> rows, bool thinking)
    {
        await CtrlAsync(rows, _turnO); await TextAsync(rows, "model\n");
        if (!thinking && EmptyThoughtWhenThinkingOff)
        {
            await CtrlAsync(rows, _channelO); await TextAsync(rows, "thought\n"); await CtrlAsync(rows, _channelC);
        }
    }

    private async Task SystemTurnAsync(List<EmbRow> rows, bool thinking, string? systemPrompt)
    {
        bool think = thinking && _think >= 0, sys = !string.IsNullOrWhiteSpace(systemPrompt);
        if (!think && !sys) return;
        await CtrlAsync(rows, _turnO); await TextAsync(rows, "system\n");
        if (think) await CtrlAsync(rows, _think);
        if (sys) await TextAsync(rows, systemPrompt!.Trim());
        await TextAsync(rows, "\n"); await CtrlAsync(rows, _turnC); await TextAsync(rows, "\n");
    }

    internal void ResetForChat() => _session.ResetGGUFDecode();

    /// <summary>One chat turn: append the user turn (+media) at the RUNNING KV cursor (no reset), generate
    /// the model turn. Turn 0 emits BOS + the system block; later turns first close the prior model turn
    /// (the stop token wasn't cached) before opening the new user turn — so the cached context matches the
    /// canonical multi-turn transcript exactly.</summary>
    internal async Task<string> ChatTurnAsync(Gemma4Chat chat, string text,
        IReadOnlyList<ImageInput>? images, IReadOnlyList<float[]>? audio, int maxNewTokens, Func<int, string, Task>? onToken)
    {
        var (imageBlocks, audioBlocks) = await ProjectMediaAsync(images, audio);
        try
        {
            var rows = new List<EmbRow>();
            if (chat.Turn == 0)
            {
                if (_bos >= 0) await CtrlAsync(rows, _bos);
                await SystemTurnAsync(rows, chat.Thinking, chat.SystemPrompt);
                // await CtrlAsync(rows, _turnO); await TextAsync(rows, "system\n"); if (chat.Thinking && _think >= 0) await CtrlAsync(rows, _think); await TextAsync(rows, "\n"); await CtrlAsync(rows, _turnC); await TextAsync(rows, "\n");   // before 2026-12-23
            }
            else
            {
                await CtrlAsync(rows, _turnC); await TextAsync(rows, "\n");   // close the previous model turn (its <turn|> was generated but not cached)
            }
            await CtrlAsync(rows, _turnO); await TextAsync(rows, "user\n");
            await AppendMediaAsync(rows, imageBlocks, audioBlocks);
            await TextAsync(rows, text); await CtrlAsync(rows, _turnC); await TextAsync(rows, "\n");
            await ModelTurnAsync(rows, chat.Thinking);
            // await CtrlAsync(rows, _turnO); await TextAsync(rows, "model\n");   // before 2026-12-23
            chat.Turn++;
            return await PrefillAndGenerateAsync(rows, maxNewTokens, onToken);
        }
        finally { DisposeBlocks(imageBlocks); DisposeBlocks(audioBlocks); }
    }

    // ── shared building blocks (one-shot GenerateAsync + multi-turn ChatTurnAsync use the same path) ──

    /// <summary>One prefill embedding row, kept ZERO-COPY where possible: a text/control token is gathered
    /// host-side from the GGUF stream (<see cref="Host"/> = the scaled [n_embd] row); a media row is a
    /// sub-view into a GPU projector-output block (<see cref="Gpu"/> + <see cref="Offset"/>) fed straight into
    /// the decoder, no GPU→host→GPU round-trip.</summary>
    private readonly record struct EmbRow(float[]? Host, MemoryBuffer1D<float, Stride1D.Dense>? Gpu, long Offset);

    /// <summary>Project each media item to its RAW [n, n_embd] embedding block (gemma4 splices media unscaled),
    /// kept GPU-RESIDENT: the projector (<see cref="Gemma4MultimodalProjectorGpu"/>) returns a GPU buffer whose
    /// rows are spliced as <c>inputs_embeds</c> sub-views — no readback. Caller disposes the returned buffers
    /// after the prefill consumes them.</summary>
    private async Task<(List<MemoryBuffer1D<float, Stride1D.Dense>> images, List<MemoryBuffer1D<float, Stride1D.Dense>> audio)>
        ProjectMediaAsync(IReadOnlyList<ImageInput>? images, IReadOnlyList<float[]>? audio)
    {
        if (images is { Count: > 0 } && !SupportsImages) throw new InvalidOperationException("mmproj has no vision encoder.");
        if (audio is { Count: > 0 } && !SupportsAudio) throw new InvalidOperationException("mmproj has no audio encoder.");
        var imageBlocks = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        if (images != null)
            foreach (var im in images)
            {
                var (patches, nCols, nRows) = Gemma4ImagePreprocessor.Preprocess(im.Rgb, im.Width, im.Height);
                imageBlocks.Add(await _projector.EncodeImageToBufferAsync(patches, nCols * nRows, nCols, nRows));
            }
        var audioBlocks = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        if (audio != null)
            foreach (var wav in audio)
            {
                var (frames, nFrames) = Gemma4AudioPreprocessor.Frame(wav);
                audioBlocks.Add(await _projector.EncodeAudioToBufferAsync(frames, nFrames));
            }
        return (imageBlocks, audioBlocks);
    }

    private static void DisposeBlocks(List<MemoryBuffer1D<float, Stride1D.Dense>> blocks)
    {
        foreach (var b in blocks) b.Dispose();
    }

    // Token-row helpers gather token_embd rows over the (possibly async, browser) stream — all async.
    private async Task TextAsync(List<EmbRow> rows, string s) { foreach (var t in _tok.Encode(s)) rows.Add(new EmbRow(await ScaledRowAsync(t), null, 0)); }
    private async Task CtrlAsync(List<EmbRow> rows, int t) => rows.Add(new EmbRow(await ScaledRowAsync(t), null, 0));
    private async Task MediaAsync(List<EmbRow> rows, MemoryBuffer1D<float, Stride1D.Dense> block, int begin, int end)
    {
        await CtrlAsync(rows, begin);
        int n = (int)(block.Length / _nEmbd);
        for (int p = 0; p < n; p++) rows.Add(new EmbRow(null, block, (long)p * _nEmbd)); // GPU sub-view, no readback
        await CtrlAsync(rows, end);
    }
    private async Task AppendMediaAsync(List<EmbRow> rows,
        List<MemoryBuffer1D<float, Stride1D.Dense>> imageBlocks, List<MemoryBuffer1D<float, Stride1D.Dense>> audioBlocks)
    {
        foreach (var b in imageBlocks) await MediaAsync(rows, b, _imgBegin, _imgEnd);
        foreach (var b in audioBlocks) await MediaAsync(rows, b, _audBegin, _audEnd);
    }

    /// <summary>Prefill the rows TOKEN-BY-TOKEN (seq=1 each) then greedily generate the model turn. Prefill
    /// token-by-token (not one batched seq=N forward) because the executor's per-node CPU residual scales
    /// super-linearly with sequence length (~107x for seq=32 vs seq=1), so N cheap KV-cache steps beat one
    /// big prefill; only the LAST prefill position's logits matter (they predict token 0), so intermediate
    /// readbacks are skipped. The trailing stop token (&lt;turn|&gt;/&lt;eos&gt;) is NOT fed into the cache —
    /// the next chat turn re-emits &lt;turn|&gt; to close the model turn in-context.</summary>
    private async Task<string> PrefillAndGenerateAsync(List<EmbRow> rows, int maxNewTokens, Func<int, string, Task>? onToken)
    {
        int next = -1;
        // 2026-12-23: batched prefill. Measured on an RTX 2060 (Gemma 4 12B, 64 rows): seq=1 costs 157 ms/row, while a
        // multi-row step costs a near-flat ~1.15-1.2 s for 2..64 rows, so 64 rows/step = 19 ms/row (8.2x) with the same
        // argmax (max |logit diff| 0.28 vs seq=1: GEMM vs GEMV rounding). Chunks come from a fixed size set so only a few
        // step shapes ever compile; a tail under the smallest size goes row by row (a 2-7 row step costs more than that
        // many seq=1 rows). PrefillChunk <= 1 = the old token-by-token prefill.
        if (PrefillChunk > 1)
        {
            int i = 0;
            Dictionary<string, Tensor>? outputs = null;
            while (i < rows.Count)
            {
                int left = rows.Count - i, n = 1;
                foreach (var c in PrefillChunkSizes())
                    if (c <= left) { n = c; break; }
                outputs = n > 1 ? await ForwardBatchAsync(rows, i, n) : await ForwardAsync(rows[i]);
                i += n;
            }
            next = await ReadLastArgMaxAsync(outputs!);   // last prefill position predicts token 0
        }
        else
        for (int i = 0; i < rows.Count; i++)
        {
            var outputs = await ForwardAsync(rows[i]);
            if (i == rows.Count - 1) next = await ReadLastArgMaxAsync(outputs); // last prefill position predicts token 0
        }

        var generated = new List<int>();
        for (int step = 0; step < maxNewTokens; step++)
        {
            generated.Add(next);
            if (onToken != null) await onToken(generated.Count, _tok.Decode(generated.ToArray()));
            if (next == _turnC || next == _eos || step == maxNewTokens - 1) break;
            next = await ReadLastArgMaxAsync(await ForwardAsync(new EmbRow(await ScaledRowAsync(next), null, 0)));
        }
        // Strip the trailing stop token from the RETURNED text (it stays out of the cache either way).
        if (generated.Count > 0 && (generated[^1] == _turnC || generated[^1] == _eos)) generated.RemoveAt(generated.Count - 1);
        return _tok.Decode(generated.ToArray());
    }

    /// <summary>Run one seq=1 inputs_embeds forward (KV-cache decode step) for a single [n_embd] embedding row.
    /// A media row feeds its GPU block sub-view DIRECTLY (zero-copy); a host text/control row is uploaded.</summary>
    /// <summary>Largest prefill step (rows per forward); &lt;= 1 = token-by-token prefill (the behavior before 2026-12-23).
    /// Steps are drawn from PrefillChunk, PrefillChunk/2, ... down to 8.</summary>
    public int PrefillChunk { get; set; } = 64;

    private IEnumerable<int> PrefillChunkSizes()
    {
        for (int c = PrefillChunk; c >= 8; c /= 2) yield return c;
    }

    /// <summary>One multi-row inputs_embeds forward (KV-cache prefill step) for rows[start..start+count): text rows upload
    /// from the host, media rows copy device-to-device from their projector block, into one [1, count, n_embd] input.</summary>
    private async Task<Dictionary<string, Tensor>> ForwardBatchAsync(List<EmbRow> rows, int start, int count)
    {
        using var buf = _accel.Allocate1D<float>((long)count * _nEmbd);
        for (int k = 0; k < count; k++)
        {
            var r = rows[start + k];
            var dst = buf.View.SubView((long)k * _nEmbd, _nEmbd);
            if (r.Gpu != null) dst.CopyFrom(r.Gpu.View.SubView(r.Offset, _nEmbd));
            else dst.CopyFromCPU(r.Host!);
        }
        return await _session.RunDecodeStepAsync(new Dictionary<string, Tensor>
        { ["inputs_embeds"] = new Tensor(buf.View, new[] { 1, count, _nEmbd }, "inputs_embeds") });
    }

    private async Task<Dictionary<string, Tensor>> ForwardAsync(EmbRow row)
    {
        if (row.Gpu != null)
        {
            var view = row.Gpu.View.SubView(row.Offset, _nEmbd);
            return await _session.RunDecodeStepAsync(new Dictionary<string, Tensor>
            { ["inputs_embeds"] = new Tensor(view, new[] { 1, 1, _nEmbd }, "inputs_embeds") });
        }
        using var inBuf = _accel.Allocate1D(row.Host!);
        return await _session.RunDecodeStepAsync(new Dictionary<string, Tensor>
        { ["inputs_embeds"] = new Tensor(inBuf.View, new[] { 1, 1, _nEmbd }, "inputs_embeds") });
    }

    /// <summary>Greedy next-token from the last position's logits via a GPU argmax — reads back one int, not
    /// the ~1 MB vocab row (this path is greedy-only). Browser-portable (async, no sync CopyToCPU).</summary>
    private async Task<int> ReadLastArgMaxAsync(Dictionary<string, Tensor> outputs)
    {
        var logitsT = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
        int vocab = logitsT.Shape[^1];
        long lastOff = (long)(logitsT.ElementCount / vocab - 1) * vocab;
        return await _argmax.ArgMaxAsync(logitsT.Data.SubView(lastOff, vocab), vocab);
    }

    /// <summary>Gather token <paramref name="t"/>'s embedding row from token_embd and scale by sqrt(n_embd)
    /// (the gemma token-embedding scale; media rows bypass this and are spliced raw).</summary>
    private async Task<float[]> ScaledRowAsync(int t)
    {
        var r = await _model.GetTensorRowFloat32Async(_tokenEmbd, t) ?? throw new InvalidOperationException($"no embedding row for token {t}.");
        var o = new float[_nEmbd];
        for (int e = 0; e < _nEmbd; e++) o[e] = r[e] * _embScale;
        return o;
    }

    /// <summary>Disposes the KV-cache, the owned session, and the text stream. The accelerator is caller-owned.</summary>
    public void Dispose()
    {
        _projector.Dispose();
        _cache.Dispose();
        _argmax.Dispose();
        if (_ownsSession) _session.Dispose();
        _textStream.Dispose();
    }
}

/// <summary>
/// A multi-turn chat session over a <see cref="Gemma4MultimodalPipeline"/>. Holds the turn counter; the
/// conversation state itself lives in the pipeline's KV cache (reused across turns). Create with
/// <see cref="Gemma4MultimodalPipeline.StartChat"/>; each <see cref="SendAsync"/> appends a user turn
/// (optionally with images/audio) and returns the model's reply. The same chat works behind the console
/// and the browser demos.
/// </summary>
public sealed class Gemma4Chat
{
    private readonly Gemma4MultimodalPipeline _pipe;

    internal Gemma4Chat(Gemma4MultimodalPipeline pipe, bool thinking, string? systemPrompt = null)
    {
        _pipe = pipe;
        Thinking = thinking;
        SystemPrompt = systemPrompt;
        _pipe.ResetForChat();   // fresh KV cache for this conversation
    }

    /// <summary>Turns sent so far (0 before the first <see cref="SendAsync"/>).</summary>
    public int Turn { get; internal set; }

    /// <summary>Whether the system turn requests gemma4's thinking channel (set at construction).</summary>
    public bool Thinking { get; }

    /// <summary>The system text sent in the first turn's system block (null = none).</summary>
    public string? SystemPrompt { get; }

    /// <summary>Send one user message (+ optional images / 16 kHz mono audio) and get the model's reply.
    /// <paramref name="onToken"/> streams (tokenCount, textSoFar) as it generates.</summary>
    public Task<string> SendAsync(string text,
        IReadOnlyList<ImageInput>? images = null, IReadOnlyList<float[]>? audio = null,
        int maxNewTokens = 256, Func<int, string, Task>? onToken = null)
        => _pipe.ChatTurnAsync(this, text, images, audio, maxNewTokens, onToken);
}
