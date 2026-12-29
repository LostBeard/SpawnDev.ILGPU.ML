using ILGPU;
using ILGPU.Runtime;
using System.Text;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>Why generation stopped.</summary>
public enum StopReason
{
    /// <summary>Hit the model's EOS token.</summary>
    Eos,
    /// <summary>Hit a caller-supplied stop token id.</summary>
    StopToken,
    /// <summary>Matched a caller-supplied stop string.</summary>
    StopString,
    /// <summary>Reached the max-new-tokens budget.</summary>
    Length,
    /// <summary>Cancelled.</summary>
    Cancelled,
}

/// <summary>The result of a generation: the decoded text and accounting.</summary>
public sealed record GenerationResult(string Text, int PromptTokens, int GeneratedTokens, StopReason Stop)
{
    /// <summary>
    /// The ids the model generated, in order: exactly the tokens <see cref="Text"/> was decoded from, as the model emitted them (which can be
    /// a non-canonical tokenization of the text, so re-encoding the text does not reproduce them). The terminating stop / EOS token is NOT
    /// included (neither engine keeps it); a stop STRING's tokens are, as the text before trimming held them. Training pairs use these
    /// (Plans/training-autograd-lora-2026-11-04.md).
    /// </summary>
    public int[] GeneratedTokenIds { get; init; } = Array.Empty<int>();

    /// <summary>
    /// The token id that ended the generation when <see cref="Stop"/> is <see cref="StopReason.Eos"/> or <see cref="StopReason.StopToken"/>
    /// (not in <see cref="GeneratedTokenIds"/>); null for a length limit, a stop string or a cancel. llama 3.1 ends a turn with &lt;|eot_id|&gt; or a
    /// tool call with &lt;|eom_id|&gt;: a training pair appends THIS id, not a guess.
    /// </summary>
    public int? StopTokenId { get; init; }

    /// <summary>How long the generation took, split into prefill and decode (measured inside the engine, so it holds no time of the caller's). Null only on a
    /// result built outside the engines.</summary>
    public GenerationStats? Stats { get; init; }
}

/// <summary>
/// Timing of one generation, measured inside the engine (SpawnDev.Hive keeps a running average per resident model from these).
/// </summary>
/// <remarks>
/// A model's FIRST generation compiles its kernels inside the prefill, so its time to first token is no steady-state number (MEASURED 2026-11-29, tiny
/// llama, batch decoder: 1.6 s on CUDA cold against 0.1 s for the next prefill): an average should skip it or start from the second call.
/// </remarks>
/// <param name="PrefillTokens">Prompt tokens prefilled this call: the prompt minus <paramref name="ReusedPrefixTokens"/>, or the part of it that was read (and is kept) when the request was cancelled before that.</param>
/// <param name="ReusedPrefixTokens">Prompt tokens whose K/V was reused from the previous request (the prefix cache).</param>
/// <param name="TimeToFirstTokenMs">From the start of the call until the first token was known on the host: the prefill plus the first sampling step.</param>
/// <param name="TotalMs">From the start of the call until the last token was known on the host.</param>
/// <param name="GeneratedTokens">Tokens generated (the stop token not counted).</param>
public sealed record GenerationStats(int PrefillTokens, int ReusedPrefixTokens, double TimeToFirstTokenMs, double TotalMs, int GeneratedTokens)
{
    /// <summary>The decode: everything after the first token.</summary>
    public double DecodeMs => Math.Max(0, TotalMs - TimeToFirstTokenMs);
    /// <summary>Prompt tokens prefilled per second (the time to first token counts as the prefill).</summary>
    public double PrefillTokensPerSecond => TimeToFirstTokenMs > 0 ? PrefillTokens * 1000.0 / TimeToFirstTokenMs : 0;
    /// <summary>Tokens per second after the first (the first one's step is inside the time to first token).</summary>
    public double DecodeTokensPerSecond => DecodeMs > 0 && GeneratedTokens > 1 ? (GeneratedTokens - 1) * 1000.0 / DecodeMs : 0;
}

/// <summary>
/// General GGUF text generator on top of <see cref="InferenceSession"/>: the O(n) incremental KV-cache
/// decode (<see cref="InferenceSession.RunDecodeStepAsync(Dictionary{string, Tensor})"/> + <see cref="GGUFDecodeKVCache"/>), the shared
/// <see cref="TextGenerationSampler"/> (greedy / top-k / top-p / repetition penalty), the UTF-8-safe
/// incremental detokenizer (<see cref="SentencePieceStreamingDecoder"/>), and stop handling
/// (EOS + arbitrary stop token ids + arbitrary stop strings). Architecture-agnostic: the caller supplies
/// already-formatted prompt token ids (raw, a chat template, etc.), so this drives qwen / llama / gpt-oss /
/// deepseek / gemma4 alike. Browser-portable (async readback, no sync GPU waits).
/// </summary>
public sealed partial class GgufGenerator : IDisposable, IDeviceSized
{
    /// <summary>
    /// Bytes this generator holds on the device, for <see cref="ModelResidency"/> (which otherwise measures a model by the device's growth during its load): on the batch decoder engine
    /// the decoder's weights, KV store and scratch plus the LoRA adapters this generator loaded; on the generator engine the session's weights and buffers plus the decode KV cache
    /// (sized for the whole max sequence length from the start) and the vision tower.
    /// </summary>
    public long DeviceBytes => _batch != null
        ? _batch.Decoder.DeviceBytes + (_ownedLora?.DeviceBytes ?? 0)
        : _session.DeviceBytes + _cache.DeviceBytes + (Vision?.DeviceBytes ?? 0);

    /// <summary>The device memory that holds a mixture of experts' experts when not all of them are there: what to go below (expertCacheBytes) after a device was lost. Null for other models, and when every expert is on the device.</summary>
    public long? ExpertMemoryBytes => _batch == null ? _session.Experts?.DeviceBytes : null;

    /// <summary>How many experts a token wanted that were not on the device, since the model was loaded. Null for other models, and when every expert is on the device.</summary>
    public long? ExpertMisses => _batch == null ? _session.Experts?.Misses : null;

    /// <summary><see cref="ExpertMisses"/> for each block with experts, in the order of the blocks; the block for drafts, when it is loaded, is the last. Diagnostics.</summary>
    public long[]? ExpertMissesByBlock() => _batch == null ? _session.Experts?.MissesByBlock() : null;

    /// <summary>
    /// For the time while a user reads or types, before the first real question: fills a mixture of experts' memory on the device with the experts that most texts use, the most used first (<see cref="ExpertPopularity"/>), so that the first answer
    /// waits less for them. What was used just before keeps its place in the count, so call it last: behind a warm-up, and behind the system text that the conversations begin with (<see cref="GgufTextGenerationPipeline.WarmUpAsync"/> does all of this).
    /// Not again once a real conversation has begun: by then what it used is worth more than the list. Ends soon after <paramref name="ct"/> says so, without an exception; the experts that came stay, and the generator can be used as soon as the task has
    /// ended, not before. Returns how many experts it brought: 0 for a model without experts or without a measured list, on the batch decoder, and when every expert is on the device.
    /// </summary>
    public Task<int> BringPopularExpertsAsync(CancellationToken ct = default) => _batch != null || _session.Experts is not { } store ? Task.FromResult(0) : store.BringPopularAsync(ct);

    /// <summary>The experts of a mixture of experts are read from the model's file while it answers, because host memory had no room for them at the load (or, in a browser, because they always are): slower on the desktop. False for other models, and when every expert is on the device.</summary>
    public bool ExpertsStayInFile => _batch == null && _session.Experts?.FromFile == true;

    private readonly InferenceSession _session;
    // the batch decoder's engine (CreateAsync chose it): every public member routes to it; the session-path fields are then unset
    private readonly GgufBatchTextEngine? _batch;
    private InferenceSession? _ownedSession;   // CreateAsync's session (the generator engine), disposed with this generator
    private Training.LoraRuntime? _ownedLora;   // CreateAsync's adapters on the batch decoder, disposed with this generator
    private Stream? _ownedStream;

    /// <summary>The underlying decode-enabled <see cref="InferenceSession"/> (owned by the pipeline/creator). The generator engine only: a generator on the batch
    /// decoder (<see cref="Engine"/>) has no session.</summary>
    public InferenceSession Session => _batch == null ? _session
        : throw new InvalidOperationException("this generator decodes with the batch decoder (Engine = BatchDecoder), which has no InferenceSession: create it with engine: GgufEngine.Generator");

    /// <summary>The engine that decodes (<see cref="CreateAsync"/> resolves Auto; the session constructor is always <see cref="GgufEngine.Generator"/>).</summary>
    public GgufEngine Engine => _batch != null ? GgufEngine.BatchDecoder : GgufEngine.Generator;

    /// <summary>Why <see cref="CreateAsync"/> with <see cref="GgufEngine.Auto"/> chose the generator engine ("" when it chose the batch decoder or the caller chose).</summary>
    public string EngineReason { get; private set; } = "";

    /// <summary>The batch decoder when <see cref="Engine"/> is <see cref="GgufEngine.BatchDecoder"/>, else null.</summary>
    public GgufBatchDecoder? BatchDecoder => _batch?.Decoder;

    /// <summary>
    /// LoRA adapters applied unmerged at every step (<see cref="Training.LoraRuntime"/>, PEFT tensors; null = the base model). The batch decoder
    /// engine only (<see cref="Engine"/> = BatchDecoder, which Auto picks for llama / qwen on CUDA, OpenCL and WebGPU); setting it on the
    /// session engine throws. Changing it forgets the reusable prefix. The caller owns the runtime's lifetime.
    /// </summary>
    public Training.LoraRuntime? Lora
    {
        get => _batch?.Decoder.Lora;
        set
        {
            if (_batch == null) throw new NotSupportedException("LoRA adapters at inference need the batch decoder engine (Engine = BatchDecoder)");
            _batch.Decoder.Lora = value;
        }
    }

    /// <summary>The model's parsed GGUF header (the chat template, architecture and tokenizer metadata come from it).</summary>
    public GGUFModel Gguf { get; }

    /// <summary>
    /// Load a GGUF chat model from a seekable stream and pick the faster engine for it: <see cref="GgufBatchDecoder"/> (one sequence, prefix reuse) for qwen2,
    /// qwen3 and llama (llama 3 rope_freqs included) on CUDA, OpenCL and WebGPU (<see cref="GgufTextGenerationPipeline.ChooseEngine"/>; MEASURED 2026-11-01, Qwen2.5-0.5B,
    /// one chat answer: WebGPU 67.8 -> 260.8 tok/s, CUDA 104.6 -> 165.1, OpenCL 47.3 -> 184.0), the session engine otherwise (other architectures, WebGL, Wasm,
    /// the CPU backends). Same <see cref="GenerateAsync"/>: stop tokens and strings, streamed text, the prefix cache (<see cref="LastReusedPrefix"/>), cancel.
    /// <paramref name="model"/>: the header if the caller already parsed it (it is not parsed twice). The weights stream to the GPU (a browser JS stream goes
    /// JS -> GPU, never the .NET heap). Keep <paramref name="gguf"/> open until this generator is disposed: the session engine reads it on demand; the batch
    /// engine disposes it with itself. <paramref name="ownsStream"/>: dispose it with this generator on either engine.
    /// </summary>
    /// <remarks>Seeded sampling is reproducible on each engine, not across them (the batch decoder's device draws take their uniform from seed, sequence and position).
    /// The session engine's graph computes the logits of the last position only: <see cref="Session"/> gives one row, however long its input.</remarks>
    /// <param name="lora">A LoRA adapter to apply at every step (<see cref="Training.LoraAdapterSet.Load"/>), on either engine: the batch decoder gets
    /// a <see cref="Training.LoraRuntime"/> this generator owns; the session engine gets the adapters inserted into its graph at load
    /// (<see cref="Training.GraphAutograd.AddLora"/>), the same unmerged math. Null = the base model.</param>
    /// <param name="expertCacheBytes">Mixture-of-experts models: device memory for the routed experts, see <see cref="InferenceSession.CreateFromGGUFStreamAsync"/>.</param>
    /// <param name="drafts">Whether to load the model's own block for speculative decoding (Qwen4's MTP block) and answer with it, see <see cref="UseDrafts"/>. Null: when that changes nothing but the speed, which
    /// is on CUDA unless <see cref="FusedDequantMatMul.ShapedRows"/> is off or <see cref="FusedDequantMatMul.Int8ActGemv"/> on, and when the device will hold at least 15 % of the experts: with fewer, drafts cost more than they save (<see cref="DraftsLeftOut"/>). True: on every backend. False: never; the block of Qwen4-35B-A3B takes 528 MB of host memory, and prompts that run in parts about 160 MB of the
    /// device for it. Ignored for a file without such a block, by the batch decoder, and with <paramref name="lora"/>: the block does not know the adapter.</param>
    /// <param name="mmproj">The model's vision tower, a GGUF file of its own (mmproj-*.gguf, <see cref="GgufVisionEncoder"/>): pictures can then be part of a prompt, see <see cref="Vision"/>. Read during the call
    /// only. For the models that <see cref="GGUFGraphBuilder.TakesPictures"/> names; others refuse it, and the engine is then the session engine.</param>
    /// <param name="pictures">Load the model so that a tower can be added later, when the first picture comes (<see cref="AddVisionAsync"/>): a chat without pictures then needs no memory for it. Costs one small copy a step, and the engine is the
    /// session engine, as with <paramref name="mmproj"/>, which includes this.</param>
    /// <param name="kvPrecision">What the K/V store holds (<see cref="KVCachePrecision"/>): 16 bits a value, or fp32 at twice the memory for comparisons with a reference. The batch decoder knows F16 and F32:
    /// asked for BF16 it keeps F16, which has the same size. <see cref="KvPrecision"/> says what became of it.</param>
    /// <param name="passes">For a model that goes through some of its blocks several times (Dory 2.0): how often, from 1 to the number it was trained with (<see cref="GGUFModel.Passes"/>). Fewer are faster and need less memory. Null = as the file says.</param>
    public static async Task<GgufGenerator> CreateAsync(Accelerator accelerator, Stream gguf, int maxSeqLen = 4096, GGUFModel? model = null,
        Action<string, int>? onProgress = null, GgufEngine engine = GgufEngine.Auto, bool ownsStream = false, CancellationToken ct = default,
        Training.LoraAdapterSet? lora = null, long? expertCacheBytes = null, bool? drafts = null, Stream? mmproj = null, KVCachePrecision kvPrecision = KVCachePrecision.F16, int? passes = null, bool pictures = false)
    {
        pictures |= mmproj != null;
        if (!gguf.CanSeek) throw new ArgumentException("GgufGenerator.CreateAsync requires a seekable stream.", nameof(gguf));
        if (model == null)
        {
            gguf.Seek(0, SeekOrigin.Begin);
            onProgress?.Invoke("parse", 0);
            model = await GGUFParser.ParseHeaderAsync(gguf, ct).ConfigureAwait(false);
            onProgress?.Invoke("parse", 100);
        }
        if (GGUFGraphBuilder.OnlyEmbeds(model.Architecture)) throw new NotSupportedException($"{model.Name}: a model of the kind '{model.Architecture}' makes vectors of texts and writes none. GgufEmbedder runs it");
        model.ChoosePasses(passes);
        // the batch decoder takes no tower and would leave it out without a word
        if (pictures && !GGUFGraphBuilder.TakesPictures(model)) throw new NotSupportedException($"{model.Architecture}: pictures are not built for this architecture");
        if (pictures && engine == GgufEngine.BatchDecoder) throw new NotSupportedException("GgufEngine.BatchDecoder: it takes no pictures (mmproj)");
        string reason = pictures ? "pictures (mmproj) need the session engine" : "";
        if (engine != GgufEngine.Generator && !pictures)
        {
            var chosen = GgufTextGenerationPipeline.ChooseEngine(accelerator, model, out reason);
            if (chosen == GgufEngine.BatchDecoder)
            {
                var dec = await GgufBatchDecoder.CreateAsync(accelerator, gguf, model, maxSeqLen, 1, GgufBatchDecoder.HalfKvCache && kvPrecision != KVCachePrecision.F32, onProgress, ct).ConfigureAwait(false);
                GgufGenerator? g = null;
                try
                {
                    g = new GgufGenerator(dec, accelerator, model);
                    if (lora != null) { g._ownedLora = Training.LoraRuntime.Load(accelerator, lora); dec.Lora = g._ownedLora; }
                    return g;
                }
                catch { if (g != null) g.Dispose(); else dec.Dispose(); throw; }       // the weights are on the device already
            }
            if (engine == GgufEngine.BatchDecoder) throw new NotSupportedException("GgufEngine.BatchDecoder: " + reason);
        }
        // the tower first: the experts of the language model get what memory is left
        GgufVisionEncoder? vision = null;
        if (mmproj != null)
        {
            vision = await TowerForAsync(accelerator, mmproj, model, maxSeqLen, onProgress, ct).ConfigureAwait(false);
        }
        gguf.Seek(0, SeekOrigin.Begin);
        bool withDrafts = lora == null && (drafts ?? DraftsChangeNoToken(accelerator)), leftOut = false;
        if (withDrafts && drafts == null && GGUFGraphBuilder.HasMtp(model) && PoolWithDrafts(accelerator, ModelNeeds.Of(model, gguf.Length, maxSeqLen, kvPrecision, drafts: true), expertCacheBytes) is var (pool, all) && !DraftsPay(pool, all))
        {
            (withDrafts, leftOut) = (false, true);
            Console.WriteLine($"[GgufGenerator] {model.Name}: loaded without its draft block. With it, the device would hold {Math.Max(pool, 0) >> 20:N0} of {all >> 20:N0} MB of experts, too few for drafts to pay (drafts: true loads it anyway).");
        }
        InferenceSession session;
        try { session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, gguf, onProgress, ct, parsedHeader: model, expertCacheBytes: expertCacheBytes, lastPositionLogits: true, withMtp: withDrafts, withPictures: pictures, contextTokens: maxSeqLen, kvPrecision: kvPrecision,
            graphTransform: lora == null ? null : (graph, weights) => Training.GraphAutograd.AddLora(graph, weights, lora.GgufTargets, lora.Rank, lora.Alpha * lora.Strength, lora.Tensors))
            .ConfigureAwait(false); }
        catch { vision?.Dispose(); throw; }
        try { return new GgufGenerator(session, accelerator, model, maxSeqLen, kvPrecision) { _ownedSession = session, _ownedStream = ownsStream ? gguf : null, EngineReason = reason, Vision = vision, _hasLora = lora != null, DraftsLeftOut = leftOut }; }
        catch { session.Dispose(); vision?.Dispose(); throw; }       // no tokenizer in the file, no room for the K/V store
    }

    /// <summary>Whether a step of several tokens gives each the bits it has alone, so that drafts cannot change an answer: shown for CUDA with the shaped kernels for several rows, on which every
    /// type runs once the block is loaded (<see cref="FusedDequantMatMul.RowsAlike"/>, Plans/qwen4-mtp-2026-12-22.md, "Bits").</summary>
    private static bool DraftsChangeNoToken(Accelerator accelerator) => accelerator.AcceleratorType == AcceleratorType.Cuda && FusedDequantMatMul.ShapedRowsServe(accelerator) && !FusedDequantMatMul.Int8ActGemv;

    /// <summary>
    /// Whether drafts make a model faster whose experts' pool has <paramref name="pool"/> of <paramref name="experts"/> bytes. The draft block takes memory from the pool and brings experts of its own, so with a small pool more experts
    /// have to be uploaded than the drafts save. Measured by Lore (12-28, Qwen4-35B-A3B UD-Q4_K_XL, RTX 2060), time a token with drafts against without, text / code: 26 % of the experts on the device +3 / -11 %, 15 % +8 / -6,
    /// 10 % +12 / -5, 5 % +13 / -5, 0.3 % +52 / +12. For equal parts of both the two are even at 15 %.
    /// </summary>
    internal static bool DraftsPay(long pool, long experts) => pool >= experts * 0.15;

    /// <summary>The bytes of experts the device will hold when the model is loaded with its draft block, and those of all its experts: what <see cref="ExpertStore.ForModel"/> comes to, worked out before the load.</summary>
    internal static (long Pool, long Experts) PoolWithDrafts(Accelerator accelerator, ModelNeeds needs, long? expertCacheBytes)
    {
        if (expertCacheBytes is long given) return (given == 0 ? needs.ExpertBytes : Math.Min(given, needs.ExpertBytes), needs.ExpertBytes);
        if (!accelerator.TryGetFreeMemory(out long free)) return (needs.ExpertBytes, needs.ExpertBytes);       // no pool without that figure
        if (InferenceSession.TraceWeightLoad) Console.WriteLine($"[GGUF-WL] the estimate     : {free >> 20} MB free, less {ExpertStore.Spare(accelerator) >> 20} to spare, {needs.WorkBytes >> 20} of work, {(needs.WeightBytes - needs.ExpertBytes) >> 20} of weights beside the experts");
        return (Math.Min(free - ExpertStore.Spare(accelerator) - needs.WorkBytes - (needs.WeightBytes - needs.ExpertBytes), needs.ExpertBytes), needs.ExpertBytes);
    }

    /// <summary>The model has a draft block that was left out at the load, because with it too few experts would be on the device for drafts to pay (<see cref="CreateAsync"/>, drafts: null).</summary>
    public bool DraftsLeftOut { get; private set; }

    private GgufGenerator(GgufBatchDecoder decoder, Accelerator accelerator, GGUFModel model)
    {
        _session = null!; _cache = null!; _argmax = null!;              // the session engine's; never touched on this engine
        _accelerator = accelerator;
        _tokenizer = SentencePieceTokenizer.FromGGUF(model) ?? throw new InvalidOperationException("GGUF model has no SentencePiece tokenizer metadata.");
        _eosId = _tokenizer.EosId;
        _maxSeqLen = decoder.MaxSeq;
        Gguf = model;
        _batch = new GgufBatchTextEngine(decoder, _tokenizer);
    }
    /// <summary>
    /// The model's vision tower, when it was loaded (<see cref="CreateAsync"/>, mmproj), owned by this generator. A picture in a prompt: <see cref="GgufVisionEncoder.EncodeAsync(byte[], int, int)"/> it, build the prompt with one
    /// token in its place (Qwen: &lt;|image_pad|&gt;, Gemma 4: &lt;|image|&gt;; <see cref="ChatTemplates.BuildChatPrompt"/> with pictures writes the model's own), and give <see cref="GenerateAsync"/> the encoded pictures of the whole prompt, in order.
    /// </summary>
    public GgufVisionEncoder? Vision { get; private set; }

    private static async Task<GgufVisionEncoder> TowerForAsync(Accelerator accelerator, Stream mmproj, GGUFModel model, int maxSeqLen, Action<string, int>? onProgress, CancellationToken ct)
    {
        mmproj.Seek(0, SeekOrigin.Begin); if (GGUFGraphBuilder.WhyTowerDoesNotFit(await GGUFParser.ParseHeaderAsync(mmproj, ct).ConfigureAwait(false), model) is { } why) throw new NotSupportedException(why);       // before anything is loaded
        var vision = await GgufVisionEncoder.CreateAsync(accelerator, mmproj, onProgress, ct).ConfigureAwait(false);
        try { if (vision.MaxTokens > maxSeqLen * 3L / 4) vision.MaxTokens = Math.Max(1, (int)(maxSeqLen * 3L / 4)); }       // one large picture leaves room for the words about it
        catch { vision.Dispose(); throw; }       // Gemma 3's have one size
        return vision;
    }

    /// <summary>
    /// Loads the model's vision tower (mmproj-*.gguf) into a generator that was made with pictures: true, for the first picture of a chat. The conversation so far stays, with everything the prefix cache knows of it. <paramref name="mmproj"/> is
    /// read during the call only. In a mixture of experts whose experts are not all on the device, their pool gives up what the tower needs and the device does not have free; the experts used most come back at once. Not while an answer is
    /// written. When it fails (another model's tower, too little memory), the generator goes on without a tower, and it can be tried again.
    /// </summary>
    public async Task AddVisionAsync(Stream mmproj, Action<string, int>? onProgress = null, CancellationToken ct = default)
    {
        if (Vision != null) throw new InvalidOperationException("the generator has its vision tower already");
        if (_batch != null || !_session.TakesPictures) throw new InvalidOperationException("the model was loaded without a place for pictures: CreateAsync with pictures: true");
        if (!mmproj.CanSeek) throw new ArgumentException("AddVisionAsync requires a seekable stream.", nameof(mmproj));
        async Task Load() => Vision = await TowerForAsync(_accelerator, mmproj, Gguf, _maxSeqLen, onProgress, ct).ConfigureAwait(false);
        if (_session.Experts is not { } store) { await Load().ConfigureAwait(false); return; }
        long lacking = store.LacksFor(await GgufVisionEncoder.WeightBytesAsync(mmproj, ct).ConfigureAwait(false));
        if (lacking <= 0) { await Load().ConfigureAwait(false); return; }
        await DropDecodeCaptureAsync().ConfigureAwait(false);        // it refers to the pool that is closed now
        await store.ResizeAsync(store.DeviceBytes - lacking, Load, ct).ConfigureAwait(false);
    }

    private async Task DropDecodeCaptureAsync()
    {
        if (_decodeCapture is not { } made) return;
        await _accelerator.SynchronizeAsync(); var (stops, steps) = made.Stopped; _stopsBefore = (_stopsBefore.Stops + stops, _stopsBefore.Steps + steps); made.Dispose(); _decodeCapture = null;
    }

    // a number of its own for every picture seen, by its key
    private readonly Dictionary<string, int> _pictureNumbers = new();

    /// <summary>
    /// The prompt with each picture's one pad token made as many as it has tokens, where the pictures then are, and what the prefix cache compares: a picture's tokens all have one id, so there each picture stands with
    /// a negative number of its own, or the second of two pictures of one size would be answered with the first.
    /// </summary>
    internal (int[] Ids, int[] Keys, List<ContextPictures.Picture> Places) PlacePictures(int[] promptIds, IReadOnlyList<EncodedPicture> pictures)
    {
        int pad = (int)Gguf.GetMetadataInt($"{Gguf.Architecture}.ple.image_token_id", -1); string token = GGUFGraphBuilder.PictureToken(Gguf);      // Qwen4's files name it, the others only have it in their vocabulary
        if (pad < 0 && !_tokenizer.TryGetId(token, out pad)) throw new NotSupportedException($"the model has no picture token ({token})");
        var (before, behind, given) = Vision?.Marks ?? (Array.Empty<string>(), Array.Empty<string>(), null); int inside = given ?? pad; var ids = new List<int>(); var keys = new List<int>(); var places = new List<ContextPictures.Picture>();
        void Mark(string mark)
        {
            // line ends that meet are one token, as they are when the whole text is encoded: "user", "\n" and Gemma 3's "\n\n" give "\n\n\n"
            if (mark[0] == '\n' && ids.Count > 0 && places.All(p => p.End < ids.Count) && ids[^1] < _tokenizer.VocabSize && _tokenizer.PieceOf(ids[^1]) is { Length: > 0 } last && last.All(c => c == '\n') && _tokenizer.TryGetId(last + mark, out int joined)) { ids[^1] = keys[^1] = joined; return; }
            if (!_tokenizer.TryGetId(mark, out int id)) throw new NotSupportedException($"the model has no token {mark}"); ids.Add(id); keys.Add(id);
        }
        int here = promptIds.Count(t => t == pad), shown = 0; string? between = Vision?.BetweenLines;
        if (here != pictures.Count) throw new ArgumentException($"the prompt has {here} places for pictures ({token}, {pad}), {pictures.Count} were given", nameof(pictures));
        foreach (int id in promptIds)
        {
            if (id != pad) { ids.Add(id); keys.Add(id); continue; }
            var p = pictures[shown++]; foreach (string mark in before) Mark(mark);
            if (!_pictureNumbers.TryGetValue(p.Key, out int number)) _pictureNumbers[p.Key] = number = -2 - _pictureNumbers.Count;
            // a picture whose lines have a token between them lies in the context as one picture a line
            int parts = between == null ? 1 : p.TokenRows, tokens = p.Tokens / parts; long values = p.AllRows.Length / parts;
            for (int part = 0; part < parts; part++)
            {
                if (part > 0) Mark(between!);
                places.Add(new(ids.Count, p.TokenRows / parts, p.TokenColumns, p.AllRows.SubView(part * values, values)));
                for (int i = 0; i < tokens; i++) { ids.Add(inside); keys.Add(number); }
            }
            foreach (string mark in behind) Mark(mark);
        }
        return (ids.ToArray(), keys.ToArray(), places);
    }

    private readonly Accelerator _accelerator;
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly GGUFDecodeKVCache _cache;
    private readonly GpuArgMax _argmax;
    private readonly int _eosId;
    private readonly int _maxSeqLen;

    /// <summary>The full token sequence (prompt + generated) currently resident in the KV cache from the
    /// previous <see cref="GenerateAsync"/> call; null before the first call. Used to compute the reusable
    /// common prefix on the next request.</summary>
    private int[]? _cachedIds;

    /// <summary>
    /// A run is about to overwrite the K/V rows from <paramref name="p"/> on: until it finishes and records what it
    /// left behind, only the first <paramref name="p"/> rows are known to hold <see cref="_cachedIds"/>. Without this a
    /// run that was CANCELLED (Vertex interrupts a reply when someone speaks) or threw left the record describing
    /// rows it had overwritten, and the next prompt sharing that prefix decoded from another prompt's context:
    /// token soup after every interrupted reply (Vertex BrainTests, 2026-10-12).
    /// </summary>
    private void ForgetCachedRowsFrom(int p) => _cachedIds = p > 0 && _cachedIds != null ? _cachedIds[..p] : null;

    /// <summary>
    /// Records the token sequence the K/V cache now holds, so the next request can reuse it as its prefix: the prompt
    /// then the generated tokens, but only the first <paramref name="written"/> - the rows a step actually wrote. The
    /// old record assumed prompt + every generated token. Wrong twice: a generation cancelled BEFORE its prefill ran
    /// (a cooperative cancel at the loop top, gen=0) recorded a whole prompt whose rows were never written, and the
    /// next request "reused" them (Vertex 2026-10-12: reused 2,847 of 2,949 tokens of nothing -> token soup; also in
    /// 5.3.6); and the LAST sampled token, never fed back, was always counted as resident.
    /// </summary>
    private void RecordResident(int[] promptIds, IReadOnlyList<int> generated, int written)
    {
        if (!EnablePrefixCache) { _cachedIds = null; return; }
        int n = Math.Min(Math.Min(written, promptIds.Length + generated.Count), _maxSeqLen - 1);
        var resident = new int[n];
        for (int i = 0; i < n; i++)
            resident[i] = i < promptIds.Length ? promptIds[i] : generated[i - promptIds.Length];
        _cachedIds = resident;
    }

    /// <summary>Enable KV-prefix caching: on each request, reuse the cached K/V for the longest common token
    /// prefix shared with the previous request (same tokens at the same absolute positions → bit-identical
    /// K/V), prefilling only the new suffix. The #1 win for agentic clients (Claude CLI) that re-send a near-
    /// identical ~14.5K-token prompt every turn. Set false to force a full re-prefill every call (the original
    /// behavior). Default true.</summary>
    public static bool EnablePrefixCache { get; set; } = true;

    /// <summary>Minimum reusable-prefix length to bother with prefix-cache reuse. Below this, a full prefill
    /// is cheap enough that the reuse bookkeeping isn't worth it.</summary>
    private const int MinReusePrefix = 16;

    /// <summary>
    /// The places of this prompt where the states of a recurrent model are kept while it is read (<see cref="InferenceSession.KeepStates"/>). K/V rows are addressed by position, so any common beginning of two prompts can be reused. The
    /// states of Gated DeltaNet, short convolutions and their like describe one cursor: reused anywhere else they are the history of DIFFERENT tokens (the same prompt asked twice had two answers, and garbage on WebGL, 2026-07-16). So a
    /// prompt goes on where the last answer ended, or at one of these places (<see cref="InferenceSession.GoOnFrom"/>).
    /// </summary>
    private IReadOnlyList<(int At, int Mark)> StatesToKeep(int[] promptIds, int from)
    {
        if (!EnablePrefixCache || !_session.HasCursorStates) return Array.Empty<(int, int)>();
        var (system, prompt) = PlacesToGoOn?.Invoke(promptIds) ?? ChatTemplates.PlacesToGoOn(_tokenizer, _chatFormat ??= ChatTemplates.DetectChatFormat(Gguf), promptIds);
        var keep = new List<(int, int)>();
        if (system >= FewestSystemTokensToKeep && system > from) keep.Add((system, 0));
        if (prompt > from && prompt > system) keep.Add((prompt, 1));
        return keep;
    }
    private ChatTemplates.ChatFormat? _chatFormat;
    /// <summary>A system text shorter than this is read again with every new conversation: keeping its state takes a pass through the model of its own.</summary>
    internal int FewestSystemTokensToKeep { get; set; } = 64;
    /// <summary>Tests: the places instead of <see cref="ChatTemplates.PlacesToGoOn"/>, for a model without a chat template.</summary>
    internal Func<int[], (int System, int Prompt)>? PlacesToGoOn { get; set; }

    /// <summary>
    /// Answers use the model's own drafts when they were loaded (<see cref="CreateAsync"/>, drafts). The tokens are those of decoding one at a time, greedy or
    /// sampled with the same <see cref="GenerationConfig.Seed"/>, as far as a step of several tokens gives each the logits it has alone. It does bit for bit on CUDA (unless GGUF_SHAPED_ROWS=0). Elsewhere
    /// other kernels round differently (up to 5e-5 in a logit measured): a near tie, or a draw next to a boundary, can then fall the other way, and the answer goes on differently from there. Qwen4-35B-A3B on an RTX 2060, five texts, greedy: 42.0 -> 36.8 ms a token, code 44.4 -> 34.5.
    /// </summary>
    public bool UseDrafts { get; set; } = true;

    /// <summary>Tests: settings of the next answers' rounds.</summary>
    internal Action<InferenceSession.MtpRounds>? ConfigureRounds { get; set; }

    /// <summary>The last answer's steps with drafts, the tokens drafted for them, and how many were right; null when it was decoded one token at a time.</summary>
    public (int Steps, int Drafted, int Right)? LastDrafts { get; private set; }

    /// <summary>Last request's reused-prefix length P (0 = no reuse / full prefill). Diagnostic for tests.</summary>
    public int LastReusedPrefix { get; private set; }

    /// <summary>A mixture of experts in the browser: how often its recorded steps stopped for an expert that was not on the device, and how many steps that were, over all recordings (a long chat makes a second one). Null without such a recording.</summary>
    public (long Stops, long Steps)? ExpertStops { get { var (stops, steps) = _decodeCapture?.Stopped ?? default; return _stopsBefore.Steps + steps > 0 ? (_stopsBefore.Stops + stops, _stopsBefore.Steps + steps) : null; } }
    private (long Stops, long Steps) _stopsBefore;      // of recordings that were replaced
    /// <inheritdoc cref="WebGPUDecodeCapture.MadeInMs"/>
    public (double All, double Twins)? RecordingMs => _decodeCapture?.MadeInMs;
    /// <summary>
    /// WebGPU decode capture/replay, on by default there since 2026-12-23 (as in the batch decoder; it was opt-in, and a caller
    /// who did not know the switch decoded several times slower): the first single-token decode step captures the decode
    /// graph as a dispatch plan (plus a one-step probe that discovers every KV-cursor-dependent
    /// param - see <see cref="WebGPUDecodeCapture"/>); every subsequent decode step is a patched
    /// single-interop-crossing replay. Measured: 686ms/tok -> ~21ms/tok on the same 4070 (the
    /// per-node dispatch orchestration collapses). No-op on non-WebGPU accelerators. Prefill and
    /// multi-token steps always run the direct path, and so does an answer of a few tokens (recording runs its step six times). Gate:
    /// GGUF_WebGPU_DecodeCapture_TokenIdentical (greedy decode token-identical to the direct path).
    /// </summary>
    public bool EnableWebGPUDecodeCapture
    {
        get => _batch != null ? _batch.Decoder.CaptureWebGPU : _enableCapture;
        set { if (_batch != null) _batch.Decoder.CaptureWebGPU = value; else _enableCapture = value; }
    }
    private bool _enableCapture;
    private const int FewestTokensToRecordFor = 8;
    private WebGPUDecodeCapture? _decodeCapture;
    /// <summary>Recycled input_ids upload buffer (capacity = maxSeqLen). Avoids per-token Allocate1D.</summary>
    private MemoryBuffer1D<float, Stride1D.Dense>? _inputIdsBuf;
    /// <summary>Recycled logits staging for sampling readback. Avoids per-token Allocate1D(vocab).</summary>
    private MemoryBuffer1D<float, Stride1D.Dense>? _logitsReadBuf;
    /// <summary>Diagnostics: (ops, scalar/copy/slot patch counts) of the active decode capture, or null.</summary>
    public (int Ops, int Scalars, int Copies, int Slots)? DecodeCaptureInfo =>
        _decodeCapture is { } c ? (c.DispatchCount, c.PatchCounts.Scalars, c.PatchCounts.Copies, c.PatchCounts.Slots) : null;

    /// <summary>Per-phase ms of the most recent patched replay step (diagnostics), or null.</summary>
    /// <summary>Patch sub-phases of the most recent replay step (diagnostics), or null.</summary>
    public (double Input, double Scalars, double Slots, double Copies)? LastDecodeCapturePatchSplitMs =>
        _decodeCapture is { } cc ? cc.LastPatchSplitMs : null;

    public (double Patch, double Replay, double Sync)? LastDecodeCaptureStepMs =>
        _decodeCapture is { } c ? (c.LastPatchMs, c.LastReplayMs, c.LastSyncMs) : null;

    /// <summary>The model's tokenizer (SentencePiece, from the GGUF vocab).</summary>
    public SentencePieceTokenizer Tokenizer => _tokenizer;

    /// <summary>What the K/V store holds, on either engine.</summary>
    public KVCachePrecision? KvPrecision => _batch != null ? _batch.Decoder.KvCacheIsHalf ? KVCachePrecision.F16 : KVCachePrecision.F32 : _cache.Precision;

    /// <summary>The model's EOS token id.</summary>
    public int EosId => _eosId;

    /// <summary>
    /// Build the generator. <paramref name="model"/> is the parsed GGUF header (tokenizer + per-layer
    /// attention geometry); <paramref name="session"/> is the loaded session for the same model. Allocates
    /// the decode KV-cache (sized to <paramref name="maxSeqLen"/>, holding <paramref name="kvPrecision"/>) and enables incremental decode.
    /// </summary>
    public GgufGenerator(InferenceSession session, Accelerator accelerator, GGUFModel model, int maxSeqLen = 4096, KVCachePrecision kvPrecision = KVCachePrecision.F16)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _accelerator = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        Gguf = model;
        _tokenizer = SentencePieceTokenizer.FromGGUF(model)
            ?? throw new InvalidOperationException("GGUF model has no SentencePiece tokenizer metadata.");

        _cache = GGUFDecodeKVCache.ForModel(accelerator, model, maxSeqLen, kvPrecision);
        _session.EnableGGUFDecode(_cache);
        _session.CacheShapeReadbacks = true; // recycle fixed-shape decode buffers + warm-cache stable readbacks
        _session.OutputsLiveUntilNextRun = true; // the prefill's full-prompt logits too, not only the decode steps'
        _session.DeferCompilerCacheRelease = true; // the session's first run is only the prefill; GenerateAsync releases after the decode too
        _eosId = _tokenizer.EosId;
        _maxSeqLen = maxSeqLen;
        _argmax = new GpuArgMax(accelerator);
        _enableCapture = accelerator.AcceleratorType == AcceleratorType.WebGPU;
    }

    /// <summary>
    /// Generate from already-formatted <paramref name="promptIds"/>. Streams the incremental text delta via
    /// <paramref name="onDelta"/> (UTF-8-safe; partial stop strings are held back and never leak). Stops on
    /// EOS, any id in <paramref name="stopTokenIds"/>, any string in <paramref name="stopStrings"/>, or the
    /// <see cref="GenerationConfig.MaxNewTokens"/> budget. Returns the full decoded text (already trimmed of
    /// the matched stop string).
    /// </summary>
    /// <param name="pictures">The pictures of the prompt, in order, one for each &lt;|image_pad|&gt; in <paramref name="promptIds"/> (see <see cref="Vision"/>): those of earlier turns too.</param>
    public async Task<GenerationResult> GenerateAsync(
        int[] promptIds,
        GenerationConfig? config = null,
        IReadOnlyList<string>? stopStrings = null,
        IReadOnlyList<int>? stopTokenIds = null,
        Func<string, Task>? onDelta = null,
        CancellationToken ct = default,
        IReadOnlyList<EncodedPicture>? pictures = null)
    {
        var result = await GenerateCoreAsync(promptIds, config, stopStrings, stopTokenIds, onDelta, ct, pictures).ConfigureAwait(false);
        // The first complete generate (prefill + decode, both engines) is this model's warm-up: release ILGPU's compiler caches once
        // (CompilerCachePolicy). The session engine's own session defers its release to here (constructor).
        CompilerCachePolicy.OnFirstRun(ref _compilerCachesReleased, _accelerator);
        return result;
    }

    private bool _compilerCachesReleased;

    private async Task<GenerationResult> GenerateCoreAsync(
        int[] promptIds,
        GenerationConfig? config,
        IReadOnlyList<string>? stopStrings,
        IReadOnlyList<int>? stopTokenIds,
        Func<string, Task>? onDelta,
        CancellationToken ct,
        IReadOnlyList<EncodedPicture>? pictures)
    {
        if (pictures is { Count: > 0 } && _session?.TakesPictures != true) throw new InvalidOperationException("the generator was created without a vision tower (CreateAsync, mmproj)");
        if (_batch == null && config != null && (config.MinP > 0f || config.PresencePenalty != 0f || config.Strategy == "sample"))
            throw new NotSupportedException("min-p, the presence penalty and the \"sample\" strategy run on the batch decoder engine (GgufEngine.BatchDecoder); this model runs on the session engine");
        if (_batch != null)
        {
            _batch.EnablePrefixCache = EnablePrefixCache;
            var br = await _batch.GenerateAsync(promptIds, config, stopStrings, stopTokenIds, onDelta, ct).ConfigureAwait(false);
            LastReusedPrefix = _batch.LastReusedPrefix;
            return br;
        }
        int maxNew = config?.MaxNewTokens is int mn && mn > 0 ? mn : 128;

        // Fit prompt + generation into the KV cache (an over-long prompt keeps its most recent tokens: GenerationText.FitPrompt)
        bool truncated;
        int[]? pictureKeys = null; List<ContextPictures.Picture>? places = null;
        if (pictures is { Count: > 0 }) (promptIds, pictureKeys, places) = PlacePictures(promptIds, pictures);
        int asked = promptIds.Length;
        (promptIds, maxNew, truncated) = GenerationText.FitPrompt(promptIds, maxNew, _maxSeqLen);
        if (truncated && places != null) throw new InvalidOperationException($"the prompt has {asked} tokens with its pictures, more than fit ({_maxSeqLen}): leave out earlier turns, or make the pictures smaller (Vision.MaxTokens)");
        int[] keys = pictureKeys ?? promptIds;        // what the prefix cache compares and records
        if (ct.IsCancellationRequested)
        {
            // before anything changes: the cache keeps the conversation it holds
            LastReusedPrefix = 0;
            return new GenerationResult("", promptIds.Length, 0, StopReason.Cancelled) { Stats = new GenerationStats(0, 0, 0, 0, 0) };
        }

        var rng = config?.Seed is int seed ? new Random(seed) : Random.Shared;
        var generated = new List<int>();
        var text = new TextStream(_tokenizer, stopStrings, onDelta, config?.Continuation ?? false);

        // KV-prefix cache: reuse the bit-identical K/V of the longest common token prefix that this prompt
        // shares with the sequence already resident in the cache (same tokens, same absolute positions, so
        // RoPE positions match → token-identical to a full re-prefill). Prefill only the new suffix.
        // P is capped at promptIds.Length-1 (must prefill ≥1 token so there are logits to decode from) and at
        // _cachedIds.Length (can't reuse beyond what's cached). Below MinReusePrefix it's not worth it.
        // CORRECTNESS: reuse is valid ONLY when the prompt was NOT tail-truncated this turn — truncation shifts
        // every kept token to a lower absolute position, so the new prompt's position i no longer matches the
        // cached token at absolute position i (RoPE uses absolute position). A coincidental value match would
        // reuse K/V computed at the wrong position. On truncation, force a full prefill.
        int P = 0;
        if (EnablePrefixCache && !truncated && _cachedIds != null)
        {
            int maxP = Math.Min(_cachedIds.Length, promptIds.Length - 1);
            while (P < maxP && _cachedIds[P] == keys[P]) P++;
            if (P < MinReusePrefix) P = 0;
        }

        // the cursor goes there, or to where a recurrent model's states allow it: the K/V rows of tokens 0..P-1 stay in place (0: an empty context)
        P = _session.GoOnFrom(P);
        int[] stepIds = P > 0 ? promptIds[P..] : promptIds; // prefill tokens for step 0 (whole prompt, or just the new suffix on reuse)
        var keepStates = StatesToKeep(promptIds, P);
        if (_session.TakesPictures) _session.SetPictures(places ?? new());
        LastReusedPrefix = P;
        ForgetCachedRowsFrom(P);
        int written = P;   // K/V rows that hold real data: the reused prefix, plus each step once it has RUN
        StopReason stop = StopReason.Length;
        int? stopTokenId = null;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        double firstTokenMs = -1;   // Stats: when step 0's token was known on the host (after its readback: the GPU work is done)
        int prefilled = stepIds.Length;

        // Generation with the model's own drafts (UseDrafts): the prompt runs through the MTP block as well, then rounds of drafts and checks give one to a few tokens each.
        bool drafting = UseDrafts && _session.HasMtp;
        bool sampling = config?.Strategy is "top_k" or "top_p", penalizing = config?.RepetitionPenalty is float penalty && penalty != 1.0f;
        var chosen = new List<int>();      // with drafts: the answer so far with the tokens of the round that is being chosen, for the penalty
        InferenceSession.MtpRounds? rounds = null;
        var ahead = new Queue<int>(); int used = 1;      // tokens of the last round that are not taken yet, and how many are (Begin's token counts as one)
        LastDrafts = null;

        // The settings of a draw on the device, for the token after `said`; 0 when there is none.
        double Stage(List<int> said) => UseDeviceSampling && (sampling || penalizing && said.Count > 0) ? StageDeviceSample(config, said, rng) : 0.0;

        // The next token from one row of logits: penalty, strategy and random number as the settings say. `staged`: what Stage returned for it.
        async Task<int> ChooseAsync(ArrayView1D<float, Stride1D.Dense> lastLogits, int vocab, List<int> said, double staged)
        {
            bool repPen = penalizing && said.Count > 0;
            if (!sampling && !repPen)
            {
                return await _argmax.ArgMaxAsync(lastLogits, vocab); // greedy on the GPU, read back one int
            }
            else if (UseDeviceSampling)
            {
                // penalty, candidates and draw on the device: one int read (it used to copy the row, synchronise, then read the
                // whole vocabulary: two waits and ~vocab*4 bytes per token)
                var (tok, row) = await DeviceSampleAsync(lastLogits, vocab, staged);
                return tok ?? (config?.Strategy switch
                {
                    "top_k" => TextGenerationSampler.TopK(row!, config.TopK, config.Temperature, _fallbackRng),
                    "top_p" => TextGenerationSampler.TopP(row!, config.TopP, config.Temperature, _fallbackRng),
                    _ => TextGenerationSampler.Greedy(row!),
                });
            }
            else
            {
                var read = EnsureLogitsReadBuf(vocab);
                await read.View.SubView(0, vocab).CopyFromAsync(lastLogits);
                await _accelerator.SynchronizeAsync();
                var logits = await read.CopyToHostAsync<float>(0, vocab);
                if (repPen)
                    TextGenerationSampler.ApplyRepetitionPenalty(logits, RepeatWindow(said, config!), config!.RepetitionPenalty);
                return config?.Strategy switch
                {
                    "top_k" => TextGenerationSampler.TopK(logits, config.TopK, config.Temperature, rng),
                    "top_p" => TextGenerationSampler.TopP(logits, config.TopP, config.Temperature, rng),
                    _ => TextGenerationSampler.Greedy(logits),
                };
            }
        }

        // One more token of the answer. False: it ends the turn.
        async Task<bool> TakeAsync(int next)
        {
            if (firstTokenMs < 0) firstTokenMs = clock.Elapsed.TotalMilliseconds;
            // Stop tokens (EOS + caller list) end the turn WITHOUT contributing text.
            if (next == _eosId) { stop = StopReason.Eos; stopTokenId = next; return false; }
            if (stopTokenIds != null && stopTokenIds.Contains(next)) { stop = StopReason.StopToken; stopTokenId = next; return false; }
            generated.Add(next);
            // the text: a stop string cuts it at its first match and ends the turn; what cannot still start one is streamed
            if (!await text.PushAsync(next)) { stop = StopReason.StopString; return false; }
            return true;
        }

        for (int step = 0; step < maxNew; step++)
        {
            if (ct.IsCancellationRequested) { stop = StopReason.Cancelled; if (step == 0) prefilled = 0; break; }

            if (rounds != null)
            {
                if (ahead.Count == 0) { foreach (int t in await rounds.NextAsync(maxNew - step)) ahead.Enqueue(t); used = 0; }
                used++;
                if (!await TakeAsync(ahead.Dequeue())) break;
                continue;
            }

            IReadOnlyDictionary<string, Tensor>? outputs;
            int? fastToken = null;        // greedy single-fence replay token (skips the logits section)
            float[]? fastLogits = null;   // sampled single-fence replay logits (host array, skips the GPU read)
            bool penaltyApplied = false;  // the device sampler already penalised the row these logits came from
            bool wantSampling = sampling, wantRepPen = penalizing, cancelled = false;
            // a device draw this step: its settings go up NOW, before the forward is queued (on CUDA/OpenCL a later upload waits for the forward)
            double stagedU = Stage(generated);
            {
                bool one = EnableWebGPUDecodeCapture && stepIds.Length == 1;
                // the plan was recorded behind other pictures than this context has: its rotary positions are off, record another
                if (one && _decodeCapture is { } made && !made.Fits(_session)) await DropDecodeCaptureAsync();
                if (one && (_decodeCapture != null || maxNew - step >= FewestTokensToRecordFor && WebGPUDecodeCapture.CanStart(_session)))
                {
                    // Capture on the first single-token step; patched replay ever after (valid at ANY
                    // pastLen - the patches are affine in the cursor - so it survives across turns and
                    // prefix-cache reuse; prefill/multi-token steps below stay on the direct path).
                    if (_decodeCapture == null)
                    {
                        // 🔴 NOTHING ABOUT BUILDING A CAPTURE MAY BE FATAL. A capture is an OPTIMISATION -
                        // replay a recorded dispatch plan instead of walking the graph - and the fallback
                        // right below is a complete, correct decode. So a capture that cannot be built is
                        // a performance outcome, never a failed generation.
                        //
                        // ⚠️ THE NARROW FIX WAS NOT ENOUGH. 5.2.17 made one guard inside TryCaptureAsync
                        // return null instead of throwing ("decode capture parity mismatch"), and the very
                        // next report was a DIFFERENT guard in the same method - "attention slot count
                        // mismatch 44/49" - still killing every chat turn. Guards are exactly the thing
                        // that gets added to over time, so catching them one by one at the throw site is a
                        // losing shape. The contract belongs here, where the fallback lives: whatever goes
                        // wrong, this optimisation is abandoned and the model still answers.
                        try
                        {
                            _decodeCapture = await WebGPUDecodeCapture.TryCaptureAsync(_session, stepIds[0], _argmax);
                        }
                        catch (Exception ex)
                        {
                            // Loud, once - EnableWebGPUDecodeCapture goes false below, so this cannot spam.
                            Console.WriteLine($"[capture] decode capture ABANDONED: {ex.GetType().Name}: "
                                + $"{ex.Message}. Decoding directly; this session will not retry capture.");
                            _decodeCapture = null;
                        }

                        if (_decodeCapture != null)
                            outputs = _decodeCapture.StepOutputs;   // this step's answer (recomputed after the capture's probe passes)
                        else
                        {
                            EnableWebGPUDecodeCapture = false;  // non-WebGPU, or uncapturable: don't retry
                            outputs = await RunDirectAsync();
                        }
                    }
                    else if (!wantSampling && !(wantRepPen && generated.Count > 0))
                    {
                        // Greedy fast path: the plan's folded argmax + ONE fence per token.
                        fastToken = await _decodeCapture.PatchAndDecodeGreedyAsync(stepIds[0], _session.DecodePastLen);
                        outputs = null;
                    }
                    else if (UseDeviceSampling)
                    {
                        // Sampled fast path (the /ai-chat top_p + repetition-penalty config): patch + replay, then the
                        // draw ON THE DEVICE (penalty, candidates, draw): the one-int read is the per-token fence, not
                        // the ~vocab*4-byte logits read
                        var lv = await _decodeCapture.PatchAndReplayKeepLogitsAsync(stepIds[0], _session.DecodePastLen);
                        var (tok, row) = await DeviceSampleAsync(lv, _vocabSize(lv), stagedU);
                        if (tok is int dt) fastToken = dt; else { fastLogits = row; penaltyApplied = true; }
                        outputs = null;
                    }
                    else
                    {
                        // Sampled fast path, host draw (DeviceSampling off): patch + replay + direct host logits read -
                        // still ONE fence per token.
                        fastLogits = await _decodeCapture.PatchAndReadLogitsAsync(stepIds[0], _session.DecodePastLen);
                        outputs = null;
                    }
                }
                else
                    outputs = await RunDirectAsync();

                // null: cancelled while the prompt was read
                async Task<IReadOnlyDictionary<string, Tensor>?> RunDirectAsync()
                {
                    Tensor Upload(int[] ids) => new(UploadInputIds(ids), new[] { 1, ids.Length }, "input_ids");
                    _session.MtpFollows = drafting;
                    try { return await _session.RunPromptAsync(stepIds, step == 0 ? keepStates : Array.Empty<(int, int)>(), Upload, x => _session.RunDecodeStepAsync(x, ct)); }
                    catch (OperationCanceledException) when (ct.IsCancellationRequested) { cancelled = true; return null; }
                    finally { _session.MtpFollows = false; }
                }

            if (cancelled)
            {
                stop = StopReason.Cancelled; written = _session.DecodePastLen; prefilled = written - P;      // the parts of the prompt that were complete stay in the cache
                break;
            }
            written += stepIds.Length;   // this step ran: its tokens are now in the K/V cache

            int next;
            if (fastToken is int ft)
            {
                next = ft;   // greedy replay already produced the token (folded argmax, one fence)
            }
            else if (fastLogits != null)
            {
                // Sampled replay already produced host logits (one fence) - sample on the host (a device-sampler fallback:
                // the row is already penalised, and the draw uses the uniform the device was given).
                if (wantRepPen && generated.Count > 0 && !penaltyApplied)
                    TextGenerationSampler.ApplyRepetitionPenalty(fastLogits, RepeatWindow(generated, config!), config!.RepetitionPenalty);
                var r = penaltyApplied ? _fallbackRng : rng;
                next = config?.Strategy switch
                {
                    "top_k" => TextGenerationSampler.TopK(fastLogits, config.TopK, config.Temperature, r),
                    "top_p" => TextGenerationSampler.TopP(fastLogits, config.TopP, config.Temperature, r),
                    _ => TextGenerationSampler.Greedy(fastLogits),
                };
            }
            else
            {
            var logitsT = outputs!.TryGetValue("logits", out var l) ? l : outputs.Values.First();
            int vocab = logitsT.Shape[^1];
            int seqOut = logitsT.ElementCount / vocab;
            long lastOff = (long)(seqOut - 1) * vocab;
            var lastLogits = logitsT.Data.SubView(lastOff, vocab);

            next = await ChooseAsync(lastLogits, vocab, generated, stagedU);
            }   // end !fastToken (logits path)

            if (!await TakeAsync(next)) break;

            stepIds = new[] { next }; // incremental decode: after the prefill, feed only the new token
            if (drafting && _session.MtpReady)
            {
                rounds = new InferenceSession.MtpRounds(_session) { Ends = t => t == _eosId || stopTokenIds != null && stopTokenIds.Contains(t) }; ConfigureRounds?.Invoke(rounds); rounds.Begin(next);
                chosen.AddRange(generated);
                if (sampling || penalizing)
                    rounds.Choose = async (row, vocab) =>
                    {
                        int token = await ChooseAsync(row, vocab, chosen, Stage(chosen));
                        chosen.Add(token);
                        return token;
                    };
            }
            }
            // _inputIdsBuf / _logitsReadBuf are instance-owned — disposed in Dispose(), never per-token
        }

        double totalMs = clock.Elapsed.TotalMilliseconds;
        if (rounds != null)
        {
            LastDrafts = (rounds.Steps, rounds.Drafted, rounds.Right);
            await rounds.FinishAsync(used);        // what the last round ran beyond the end is taken back
            written = _session.DecodePastLen;
        }
        // Flush the detokenizer + any held-back safe tail (a no-op after a stop string).
        await text.FinishAsync();

        // Record what the KV cache now holds (only rows a step wrote: see RecordResident) so the NEXT request can
        // reuse this turn's prompt+response as its prefix.
        RecordResident(keys, generated, written);

        return new GenerationResult(text.Text, promptIds.Length, generated.Count, stop)
        {
            GeneratedTokenIds = generated.ToArray(), StopTokenId = stopTokenId,
            Stats = new GenerationStats(prefilled, P, firstTokenMs < 0 ? totalMs : firstTokenMs, totalMs, generated.Count),
        };
    }

    /// <summary>
    /// TEST/DIAGNOSTIC: greedy-decode exactly <see cref="GenerationConfig.MaxNewTokens"/> token ids from
    /// <paramref name="promptIds"/>, returning the RAW token ids (no EOS/stop suppression, no detokenization)
    /// and the prefill TTFT (wall time of the first step = prefill + first-token argmax). Drives the exact same
    /// KV-prefix-cache reuse path as <see cref="GenerateAsync"/> (so a reuse run is directly comparable to a
    /// fresh run for the token-identity gate) and updates <see cref="_cachedIds"/> the same way. Greedy only.
    /// </summary>
    public async Task<(int[] ids, double ttftMs)> GenerateFirstTokenIdsAsync(int[] promptIds, GenerationConfig? config = null)
    {
        if (_batch != null) throw new NotSupportedException("GenerateFirstTokenIdsAsync drives the session engine's decode (create the generator with engine: GgufEngine.Generator)");
        int maxNew = config?.MaxNewTokens is int mn && mn > 0 ? mn : 10;

        bool truncated;
        (promptIds, maxNew, truncated) = GenerationText.FitPrompt(promptIds, maxNew, _maxSeqLen);

        // Same prefix-cache reuse decision as GenerateAsync (see that method for the correctness rationale).
        int P = 0;
        if (EnablePrefixCache && !truncated && _cachedIds != null)
        {
            int maxP = Math.Min(_cachedIds.Length, promptIds.Length - 1);
            while (P < maxP && _cachedIds[P] == promptIds[P]) P++;
            if (P < MinReusePrefix) P = 0;
        }
        P = _session.GoOnFrom(P);
        int[] stepIds = P > 0 ? promptIds[P..] : promptIds;
        if (_session.TakesPictures) _session.SetPictures(Array.Empty<ContextPictures.Picture>());      // not those of the answer before
        LastReusedPrefix = P;
        ForgetCachedRowsFrom(P);
        int written = P;

        var generated = new List<int>();
        double ttftMs = 0;
        for (int step = 0; step < maxNew; step++)
        {
            var idView = UploadInputIds(stepIds);
            var sw = step == 0 ? System.Diagnostics.Stopwatch.StartNew() : null;
            var outputs = await _session.RunDecodeStepAsync(new Dictionary<string, Tensor>
            { ["input_ids"] = new Tensor(idView, new[] { 1, stepIds.Length }, "input_ids") });
            written += stepIds.Length;

            var logitsT = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
            int vocab = logitsT.Shape[^1];
            int seqOut = logitsT.ElementCount / vocab;
            long lastOff = (long)(seqOut - 1) * vocab;
            int next = await _argmax.ArgMaxAsync(logitsT.Data.SubView(lastOff, vocab), vocab);
            if (sw != null) { await _accelerator.SynchronizeAsync(); sw.Stop(); ttftMs = sw.Elapsed.TotalMilliseconds; }

            generated.Add(next);
            stepIds = new[] { next };
        }

        RecordResident(promptIds, generated, written);

        return (generated.ToArray(), ttftMs);
    }

    /// <summary>The repetition-penalty window: the last <paramref name="repeatLastN"/> generated
    /// tokens (Ollama's repeat_last_n semantics), or the full history when n &lt;= 0. Penalizing the
    /// FULL history permanently punishes every common grammar token and decays long generations
    /// into word salad - the window keeps the penalty anti-loop, not anti-language.</summary>
    /// <summary>
    /// Sampled steps (and greedy steps with a repetition penalty) draw on the device (<see cref="DeviceSampler"/>: penalty, candidates and draw, one
    /// int read per token) instead of reading the vocabulary's logits to the host. Same strategies and semantics as <see cref="TextGenerationSampler"/>,
    /// the uniform from the generation's own <see cref="Random"/> (seeded runs stay reproducible); ties go to the lower id. Off: the host draws.
    /// Not on WebGL (the host draws there).
    /// </summary>
    public bool DeviceSampling
    {
        get => _batch != null ? _batch.Decoder.DeviceSampling : _deviceSampling;
        set { if (_batch != null) _batch.Decoder.DeviceSampling = value && GgufBatchDecoder.SupportsDeviceDraws(_accelerator); else _deviceSampling = value; }
    }
    private bool _deviceSampling = true;
    private bool UseDeviceSampling => DeviceSampling && DeviceSampler.Supports(_accelerator);
    private DeviceSampler? _deviceSampler;
    private readonly FixedUniform _fallbackRng = new();
    private static int _vocabSize(ArrayView1D<float, Stride1D.Dense> logits) => (int)logits.Length;

    // a Random whose next uniform is set by the caller: a device-sampler fallback samples the row on the host with the uniform the device was given
    private sealed class FixedUniform : Random
    {
        public double U;
        public override double NextDouble() => U;
        protected override double Sample() => U;
    }

    /// <summary>Tokens the device sampler drew since the generator was made (diagnostics: which path a generation took).</summary>
    public int DeviceSampledTokens { get; private set; }
    /// <summary>Steps where the device sampler's candidates could not answer and the host sampled the row (diagnostics).</summary>
    public int DeviceSamplerFallbacks { get; private set; }

    // the step's draw settings to the device (before its forward is queued); returns the uniform (one per sampled token, as the host sampler draws;
    // greedy draws none)
    private double StageDeviceSample(GenerationConfig? config, List<int> generated, Random rng)
    {
        var strategy = config?.Strategy switch { "top_k" => DeviceSampler.Strategy.TopK, "top_p" => DeviceSampler.Strategy.TopP, _ => DeviceSampler.Strategy.Greedy };
        double u = strategy == DeviceSampler.Strategy.Greedy ? 0.0 : rng.NextDouble();
        bool repPen = config?.RepetitionPenalty is float rp && rp != 1f && generated.Count > 0;
        _deviceSampler ??= new DeviceSampler(_accelerator);
        _deviceSampler.Stage(strategy, config?.Temperature ?? 1f, config?.TopP ?? 1f, config?.TopK ?? 0, u,
            repPen ? RepeatWindow(generated, config!) : Array.Empty<int>(), repPen ? config!.RepetitionPenalty : 1f);
        return u;
    }

    // the staged draw: the token, or (null, the penalised row) when the candidates cannot answer (the caller samples the row with _fallbackRng)
    private async Task<(int? Token, float[]? Row)> DeviceSampleAsync(ArrayView1D<float, Stride1D.Dense> logits, int vocab, double u)
    {
        int tok = await _deviceSampler!.SampleAsync(logits, vocab);
        if (tok >= 0) { DeviceSampledTokens++; return (tok, null); }
        DeviceSamplerFallbacks++;
        _fallbackRng.U = u;
        return (null, await logits.SubView(0, vocab).CopyToHostAsync());
    }

    // the tokens the penalty applies to: none while it rests (PenaltyRestFrom)
    private static int[] RepeatWindow(List<int> generated, GenerationConfig config) =>
        TextGenerationSampler.PenaltyWindow(generated, config.RepeatLastN, config.PenaltyRestFrom, config.PenaltyRestTo, out _);

    /// <summary>Upload <paramref name="stepIds"/> into the recycled instance buffer; returns a view of length N.
    /// Buffer is sized to <see cref="_maxSeqLen"/> once and never disposed mid-generation (WebGPU lifetime).</summary>
    private ArrayView1D<float, Stride1D.Dense> UploadInputIds(int[] stepIds)
    {
        int n = stepIds.Length;
        if (n > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(stepIds), n, $"input_ids length {n} exceeds maxSeqLen {_maxSeqLen}");
        _inputIdsBuf ??= _accelerator.Allocate1D<float>(_maxSeqLen);
        var idf = new float[n];
        for (int i = 0; i < n; i++) idf[i] = stepIds[i];
        _inputIdsBuf.View.SubView(0, n).CopyFromCPU(idf);
        return _inputIdsBuf.View.SubView(0, n);
    }

    /// <summary>Recycled logits staging buffer for sampling readback (grows to vocab once).</summary>
    private MemoryBuffer1D<float, Stride1D.Dense> EnsureLogitsReadBuf(int vocab)
    {
        if (_logitsReadBuf == null || _logitsReadBuf.Length < vocab)
        {
            // Grow only between tokens (prior step fully drained). Retire old buffer to Dispose().
            var old = _logitsReadBuf;
            _logitsReadBuf = _accelerator.Allocate1D<float>(vocab);
            old?.Dispose();
        }
        return _logitsReadBuf;
    }

    /// <summary>Releases the decode KV-cache + argmax + recycled decode buffers, the session and stream <see cref="CreateAsync"/> made this generator own, or the
    /// batch decoder. Never a session passed to the constructor, nor the accelerator (caller-owned).</summary>
    public void Dispose()
    {
        Vision?.Dispose();
        if (_batch != null) { _batch.Dispose(); _ownedLora?.Dispose(); _ownedLora = null; _ownedStream?.Dispose(); return; }
        _decodeCapture?.Dispose(); _decodeCapture = null;
        _inputIdsBuf?.Dispose(); _inputIdsBuf = null;
        _logitsReadBuf?.Dispose(); _logitsReadBuf = null;
        _cache.Dispose();
        _argmax.Dispose();
        _ownedSession?.Dispose(); _ownedSession = null;
        _ownedStream?.Dispose(); _ownedStream = null;
    }
}
