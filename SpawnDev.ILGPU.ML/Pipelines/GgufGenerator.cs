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
    private GGUF.PleEmbedSource.TableRead? _tableRead;       // reads the per-layer table into the file cache behind the load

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
    /// <param name="draftModel">The file of a small model that drafts for this one (Gemma 4: <c>mtp-*.gguf</c>, architecture gemma4-assistant), read from its start and not needed afterwards. The answers are written in rounds then, a few
    /// drafts checked in one step (<see cref="UseDrafts"/>). Ignored when <paramref name="drafts"/> is false.</param>
    /// <param name="pictures">Load the model so that a tower can be added later, when the first picture comes (<see cref="AddVisionAsync"/>): a chat without pictures then needs no memory for it. Costs one small copy a step, and the engine is the
    /// session engine, as with <paramref name="mmproj"/>, which includes this.</param>
    /// <param name="kvPrecision">What the K/V store holds (<see cref="KVCachePrecision"/>): 16 bits a value, or fp32 at twice the memory for comparisons with a reference. The batch decoder knows F16 and F32:
    /// asked for another it keeps F16. <see cref="KVCachePrecision.Q8"/> halves the store of a long chat, rounded as llama.cpp rounds, at nearly the same speed on CUDA; models and devices that cannot have it get F16. <see cref="KvPrecision"/> says what became of it.</param>
    /// <param name="passes">For a model that goes through some of its blocks several times (Dory 2.0): how often, from 1 to the number it was trained with (<see cref="GGUFModel.Passes"/>). Fewer are faster and need less memory. Null = as the file says.</param>
    public static async Task<GgufGenerator> CreateAsync(Accelerator accelerator, Stream gguf, int maxSeqLen = 4096, GGUFModel? model = null,
        Action<string, int>? onProgress = null, GgufEngine engine = GgufEngine.Auto, bool ownsStream = false, CancellationToken ct = default,
        Training.LoraAdapterSet? lora = null, long? expertCacheBytes = null, bool? drafts = null, Stream? mmproj = null, KVCachePrecision kvPrecision = KVCachePrecision.F16, int? passes = null, bool pictures = false, Stream? draftModel = null)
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
        // The tokenizer's tables are made while the weights come. A page has one thread, which waits for them only once they stream; before that it is busy with the graph
        Task<SentencePieceTokenizer>? making = null; Task<SentencePieceTokenizer> Tokenizer() => making ??= SentencePieceTokenizer.FromGGUFAsync(model, ct);
        if (OperatingSystem.IsBrowser()) { var told = onProgress; onProgress = (stage, percent) => { if (stage is "upload" or "weights") _ = Tokenizer(); told?.Invoke(stage, percent); }; }
        void BeginTokenizer() { SentencePieceTokenizer.Require(model); if (!OperatingSystem.IsBrowser()) _ = Tokenizer(); }      // refuses a file without a usable vocabulary before its weights are read
        // the batch decoder takes no tower and would leave it out without a word
        if (pictures && !GGUFGraphBuilder.TakesPictures(model)) throw new NotSupportedException($"{model.Architecture}: pictures are not built for this architecture");
        if (pictures && engine == GgufEngine.BatchDecoder) throw new NotSupportedException("GgufEngine.BatchDecoder: it takes no pictures (mmproj)");
        string reason = pictures ? "pictures (mmproj) need the session engine" : "";
        if (engine != GgufEngine.Generator && !pictures)
        {
            var chosen = GgufTextGenerationPipeline.ChooseEngine(accelerator, model, out reason);
            if (chosen == GgufEngine.BatchDecoder)
            {
                BeginTokenizer();
                var dec = await GgufBatchDecoder.CreateAsync(accelerator, gguf, model, maxSeqLen, 1, GgufBatchDecoder.HalfKvCache && kvPrecision != KVCachePrecision.F32, onProgress, ct).ConfigureAwait(false);
                GgufGenerator? g = null;
                try
                {
                    g = new GgufGenerator(dec, accelerator, model, await Tokenizer().ConfigureAwait(false));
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
        try { BeginTokenizer(); } catch { vision?.Dispose(); throw; }
        gguf.Seek(0, SeekOrigin.Begin);
        bool withDrafts = lora == null && (drafts ?? DraftsChangeNoToken(accelerator)), leftOut = false;
        // a store that grows leaves the experts the memory of its later rows: what counts is how a chat begins. In one that has become long, drafts that no longer pay pause by themselves
        int atFirst = expertCacheBytes == null && ExpertStore.InPlace && GGUFDecodeKVCache.CanGrow(accelerator) ? Math.Min(maxSeqLen, ExpertStore.FirstTokens) : maxSeqLen;
        if (withDrafts && drafts == null && GGUFGraphBuilder.HasMtp(model) && PoolWithDrafts(accelerator, ModelNeeds.Of(model, gguf.Length, atFirst, kvPrecision, drafts: true), expertCacheBytes) is var (pool, all) && !DraftsPay(pool, all))
        {
            (withDrafts, leftOut) = (false, true);
            Console.WriteLine($"[GgufGenerator] {model.Name}: loaded without its draft block. With it, the device would hold {Math.Max(pool, 0) >> 20:N0} of {all >> 20:N0} MB of experts, too few for drafts to pay (drafts: true loads it anyway).");
        }
        // the draft model before the language model, as the tower
        InferenceSession? drafter = null;
        if (draftModel != null && drafts != false)
            try
            {
                if (lora != null) throw new NotSupportedException("a draft model beside a LoRA adapter: it was made for the model without it");
                draftModel.Seek(0, SeekOrigin.Begin); var small = await GGUFParser.ParseHeaderAsync(draftModel, ct).ConfigureAwait(false);
                if (GGUFGraphBuilder.WhyDraftModelDoesNotFit(small, model) is { } why) throw new NotSupportedException(why);
                small.DraftsFor = model; draftModel.Seek(0, SeekOrigin.Begin);
                drafter = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, draftModel, null, ct, parsedHeader: small).ConfigureAwait(false);
            }
            catch { vision?.Dispose(); throw; }
        model.GivesHidden = drafter != null; model.StoreGrows = true;
        InferenceSession session;
        try { session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, gguf, onProgress, ct, parsedHeader: model, expertCacheBytes: expertCacheBytes, lastPositionLogits: true, withMtp: withDrafts, withPictures: pictures, contextTokens: maxSeqLen, kvPrecision: kvPrecision,
            graphTransform: lora == null ? null : (graph, weights) => Training.GraphAutograd.AddLora(graph, weights, lora.GgufTargets, lora.Rank, lora.Alpha * lora.Strength, lora.Tensors))
            .ConfigureAwait(false); }
        catch { vision?.Dispose(); drafter?.Dispose(); throw; }
        finally { model.StoreGrows = false; }      // the header may be used for another load
        try { if (drafter != null) session.AttachDraftModel(drafter); }
        catch { session.Dispose(); vision?.Dispose(); drafter!.Dispose(); throw; }
        GgufGenerator? made = null;
        try
        {
            long waiting = System.Diagnostics.Stopwatch.GetTimestamp(); var tokenizer = await Tokenizer().ConfigureAwait(false);
            if (InferenceSession.TraceWeightLoad) Console.WriteLine($"[GGUF-WL] the tokenizer    : waited {System.Diagnostics.Stopwatch.GetElapsedTime(waiting).TotalMilliseconds:F0} ms for it behind the weights{(OperatingSystem.IsBrowser() ? $", {SentencePieceTokenizer.LastTablesMs:F0} ms of work" : "")}");
            made = new GgufGenerator(session, accelerator, model, maxSeqLen, kvPrecision, tokenizer) { _ownedSession = session, _ownedStream = ownsStream ? gguf : null, EngineReason = reason, Vision = vision, _towerBeforeExperts = vision != null && expertCacheBytes == null, _hasLora = lora != null, DraftsLeftOut = leftOut };
            if (made._batch == null && session.PleSource?.ComesBehind == true) made._rest = made.TableBehindAsync(); else await made.BringTableAsync(ct).ConfigureAwait(false);
            made._tableRead = session.Experts?.FromFile == true || session.PleSource?.Table != null ? null : session.PleSource?.BringNear(); return made;       // experts that come from the file need the file cache themselves
        }
        catch { if (made != null) { made._ownedStream = null; made.Dispose(); } else { session.Dispose(); vision?.Dispose(); } throw; }       // no tokenizer in the file, no room for the K/V store
    }

    // What a run takes beside the weights and the K/V store, and a rest, as for a pool of experts (ExpertStore.ReserveBytes: in Chrome nothing for a prompt; one that needs the memory gets it, and the table is gone)
    private Task BringTableAsync(CancellationToken ct) => _batch != null || _session.PleSource is not { } rows ? Task.CompletedTask : rows.BringToDeviceAsync(_accelerator,
        (64L << 20) + (_accelerator.AcceleratorType == AcceleratorType.WebGPU && !DeviceRoom.InWebKit ? 0 : 48 * 4 * Gguf.EmbeddingLength * Math.Min(_maxSeqLen, ExpertStore.PromptChunk)) + Math.Min((_accelerator.DeviceMemoryBudgetBytes ?? _accelerator.MemorySize) / 16, 1L << 30), ct);
    private async Task TableBehindAsync() { try { await BringTableAsync(_restStop.Token).ConfigureAwait(false); } catch (OperationCanceledException) { } }
    private readonly CancellationTokenSource _restStop = new(); private Task? _rest;
    /// <summary>Done when everything that comes to the device behind the load is there: in the browser, Gemma 4's per-layer table. Answers need not wait for it; until then a token takes several times as long, because its step is recorded only once the
    /// table is there. Never fails.</summary>
    public Task RestOfTheLoad => _rest ?? Task.CompletedTask;
    private bool TableComes => _rest is { IsCompleted: false };
    private void HoldTable() { if (_batch == null && _tableInUse == null && !TableComes && _session.PleSource?.Table is { AskedFor: false } table && table.Enter()) _tableInUse = table; }
    private PleDeviceTable? _tableInUse;
    private void LeaveTable() { _tableInUse?.Leave(); _tableInUse = null; }
    /// <summary>Device memory this generator holds only as long as nobody else needs it, beside <see cref="DeviceBytes"/>: Gemma 4's per-layer table, with which a token is written without waiting for the one before it. The accelerator takes it
    /// back when an allocation would not fit (<see cref="MemoryPressure"/>), and it comes again with an answer that finds room.</summary>
    public long SpareDeviceBytes => _batch != null ? 0 : _session.PleSource?.Table?.Bytes ?? 0;

    /// <summary>Whether a step of several tokens gives each the bits it has alone, so that drafts cannot change an answer: shown for CUDA with the shaped kernels for several rows, on which every
    /// type runs once the block is loaded (<see cref="FusedDequantMatMul.RowsAlike"/>, Plans/qwen4-mtp-2026-12-22.md, "Bits").</summary>
    private static bool DraftsChangeNoToken(Accelerator accelerator) => accelerator.AcceleratorType == AcceleratorType.Cuda && FusedDequantMatMul.ShapedRowsServe(accelerator) && !FusedDequantMatMul.Int8ActGemv;

    /// <summary>
    /// Whether a draft model beside <paramref name="model"/> (<see cref="CreateAsync"/>, draftModel) makes its answers faster on this device and changes none of their tokens: on CUDA, and in a browser on the graphics cards whose packed dot products are
    /// known to be fast (<see cref="FusedDequantMatMul.PackedRows"/>), for models whose matrices have the types a few tokens are computed for together there with the bits each has alone. MEASURED (Chrome, RTX 4070, a program of 200 tokens): Gemma 4
    /// E2B Q4_0 163 -> 261 tokens a second, E4B Q4_K_M 99 -> 174; a text, whose drafts are seldom right, 163 -> 159 and 99 -> 97; RTX 2060: 91 -> 127 and 59 -> 86, the text 90 -> 88 and 59 -> 58. Elsewhere drafts have to be asked for.
    /// </summary>
    public static bool DraftModelServes(Accelerator accelerator, GGUFModel model) => accelerator.AcceleratorType == AcceleratorType.WebGPU
        ? FusedDequantMatMul.TokensServe(accelerator) && model.Tensors.All(t => t.Dimensions.Length < 2 || t.Name.StartsWith("per_layer_token_embd") || FusedDequantMatMul.HasTokensAlike(t.Type, t.Dimensions[0], t.Dimensions[1]))
        : DraftsChangeNoToken(accelerator);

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

    private GgufGenerator(GgufBatchDecoder decoder, Accelerator accelerator, GGUFModel model, SentencePieceTokenizer tokenizer)
    {
        _session = null!; _cache = null!; _argmax = null!;              // the session engine's; never touched on this engine
        _accelerator = accelerator;
        _tokenizer = tokenizer;
        _eosId = _tokenizer.EosId;
        _maxSeqLen = decoder.MaxSeq;
        Gguf = model;
        _batch = new GgufBatchTextEngine(decoder, _tokenizer);
    }
    /// <summary>
    /// The model's vision tower, when it was loaded (<see cref="CreateAsync"/>, mmproj), owned by this generator. A picture in a prompt: <see cref="GgufVisionEncoder.EncodeAsync(byte[], int, int)"/> it, build the prompt with one
    /// token in its place (Qwen: &lt;|image_pad|&gt;, Gemma 4: &lt;|image|&gt;; <see cref="ChatTemplates.BuildChatPrompt"/> with pictures writes the model's own), and give <see cref="GenerateAsync"/> the encoded pictures of the whole prompt, in order.
    /// </summary>
    public GgufVisionEncoder? Vision { get => _vision; private set { _vision = value; if (value != null) _marks = (value.Marks, value.BetweenLines); } }
    private GgufVisionEncoder? _vision;
    // how the last tower's pictures stand in a prompt: those of earlier turns are still given when it has gone (RemoveVisionAsync)
    private ((string[] Before, string[] Behind, int? Inside) Marks, string? BetweenLines)? _marks;
    /// <summary>Encoded pictures can stand in a prompt: there is a tower, or there was one.</summary>
    internal bool KnowsPictures => _marks != null;
    private long _poolGaveTower;              // what the pool lost to a tower that came later. Not its size before: a chat that grows or begins again changes that meanwhile
    private bool _towerBeforeExperts;         // the tower was loaded first, and the pool got what was left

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
    /// <param name="contextGoes">Called before a long context that is on the device has to be given up for the tower's room (a mixture of experts whose pool lends its memory to the chat): the last moment to keep it (<see cref="SavePrefixAsync"/>).
    /// The next prompt is then read from its beginning. Not called where everything fits.</param>
    public async Task AddVisionAsync(Stream mmproj, Action<string, int>? onProgress = null, CancellationToken ct = default, Func<CancellationToken, Task>? contextGoes = null)
    {
        if (Vision != null) throw new InvalidOperationException("the generator has its vision tower already");
        if (_batch != null || !_session.TakesPictures) throw new InvalidOperationException("the model was loaded without a place for pictures: CreateAsync with pictures: true");
        if (!mmproj.CanSeek) throw new ArgumentException("AddVisionAsync requires a seekable stream.", nameof(mmproj));
        async Task Load() => Vision = await TowerForAsync(_accelerator, mmproj, Gguf, _maxSeqLen, onProgress, ct).ConfigureAwait(false);
        if (_session.Experts is not { } store) { await Load().ConfigureAwait(false); return; }
        long needs = await GgufVisionEncoder.WeightBytesAsync(mmproj, ct).ConfigureAwait(false);
        if (store.LacksFor(needs) <= 0) { await Load().ConfigureAwait(false); return; }
        await FreeWorkingMemoryAsync().ConfigureAwait(false); long lacking = store.LacksFor(needs);
        // The pool lent its memory to a long chat, and what is left cannot give this much. That chat is often not the one the picture belongs to, and its rows would only go at the first step of the next (Worf, 2027-01-02: 240,000 tokens, then a picture)
        if (lacking > 0 && _session.ChatRowsHeld > 0 && !store.CanBe(store.DeviceBytes - lacking))
        {
            if (contextGoes != null) await contextGoes(ct).ConfigureAwait(false);
            await ForgetContextAsync(ct).ConfigureAwait(false); lacking = store.LacksFor(needs);
        }
        if (lacking <= 0) { await Load().ConfigureAwait(false); return; }
        long had = store.DeviceBytes; await store.ResizeAsync(had - lacking, Load, ct).ConfigureAwait(false); _poolGaveTower = Math.Max(0, had - store.DeviceBytes);
    }

    /// <summary>
    /// Empties the context: the next prompt is read from its beginning. In a mixture of experts whose pool lends memory to the chat, the pool has it back afterwards. Not while an answer is written.
    /// </summary>
    public async Task ForgetContextAsync(CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        if (_batch != null) { _batch.Decoder.CachedIds = null; return; }
        await DropDecodeCaptureAsync().ConfigureAwait(false); _cachedIds = null; _session.ResetGGUFDecode(); await _session.ShrinkStoreAsync(0, ct, 1).ConfigureAwait(false);
    }

    /// <summary>
    /// Whether a context of <paramref name="tokens"/> tokens can be read and written with the tower on the device. False in a mixture of experts whose pool lends memory to the chat, when it would be left with less than the tower takes:
    /// <see cref="RemoveVisionAsync"/> after the pictures are encoded then at least doubles it, and a very long chat may not fit at all without that. True for every other model, and without a tower.
    /// </summary>
    public bool VisionFitsBeside(int tokens)
    {
        if (Vision is not { } tower || _session?.Experts is not { } store || !_session.StoreGrows) return true;
        long left = store.DeviceBytes - _session.ChatRowsMore(Math.Min(tokens, _maxSeqLen)); return left >= tower.DeviceBytes && store.CanBe(left);
    }

    /// <summary>
    /// Takes the model's vision tower off the device, for a chat that goes on in words: some hundred MB up to more than one GB. The conversation stays, pictures and all: the <see cref="EncodedPicture"/>s of earlier turns are still given with every
    /// prompt. In a mixture of experts whose experts are not all on the device, their pool grows by what the tower had taken from it, as far as the device has it free. Not while an answer is written. <see cref="AddVisionAsync"/> brings a tower
    /// back. Without a tower this does nothing.
    /// </summary>
    public async Task RemoveVisionAsync(CancellationToken ct = default)
    {
        if (Vision is not { } tower) return;
        ct.ThrowIfCancellationRequested(); long took = tower.DeviceBytes; await _accelerator.SynchronizeAsync().ConfigureAwait(false);
        Vision = null; tower.Dispose(); await _accelerator.SynchronizeAsync().ConfigureAwait(false);
        long gave = _towerBeforeExperts ? took : _poolGaveTower; _poolGaveTower = 0; _towerBeforeExperts = false;
        if (_session?.Experts is not { } store || gave <= 0) return;
        await FreeWorkingMemoryAsync().ConfigureAwait(false);
        long has = store.DeviceBytes, more = gave; more -= Math.Max(0, store.LacksFor(more));
        if (more < store.SlotBytes) return;
        await store.ResizeAsync(has + more, null, ct).ConfigureAwait(false);
    }

    // Before the experts' pool gets another size. What it keeps free (ExpertStore.Reserve) is for the working memory of a prompt; what earlier prompts have left allocated would be kept free a second time: some hundred MB of experts
    // less after the first picture. The next run allocates it again. The recorded steps go first: they hold that memory, and refer to the pool that is closed.
    private async Task FreeWorkingMemoryAsync()
    {
        void Say(string when) { if (InferenceSession.TraceWeightLoad) Console.WriteLine($"[pool] {when}: {(_accelerator.TryGetFreeMemory(out long f) ? f >> 20 : -1):N0} MB free, {_accelerator.AllocatedDeviceBytes >> 20:N0} allocated, {_session.Experts?.LacksFor(0) >> 20:N0} MB lacking for nothing more"); }
        Say("before"); await DropDecodeCaptureAsync().ConfigureAwait(false); await _accelerator.SynchronizeAsync().ConfigureAwait(false); _session.ForgetRecordedRounds(); _session.ReleaseWorkingMemory(); await _accelerator.SynchronizeAsync().ConfigureAwait(false); Say("working memory released");
    }

    /// <summary>
    /// Memory for larger parts of a long prompt, from the experts' pool, until <see cref="GiveBackAsync"/>. Every part needs nearly all experts of every block. Parts of 1,024 tokens that take turns bring them as seldom as one of 4,096, but one large part uses
    /// the device better. It takes four times the memory, which writing has better use for, so it is lent for the prompt only. Returns what was lent; null, and the
    /// parts stay as they are, where the pool cannot change its size in place, has everything on the device, or is too small.
    /// </summary>
    private async Task<long?> BorrowForPromptAsync(int from, int tokens, CancellationToken ct)
    {
        int part = ExpertStore.LongPart; if (_session.Experts is not { HoldsAll: false } pool || !pool.CanGive && PromptNeeds != 0 || part <= _session.PromptChunk || tokens < part) return null;
        // what the draft block reads of the part has a shifted copy of all its rows (MtpBlock.DeviceBytes)
        long more = ExpertStore.PromptBytes(Gguf, _maxSeqLen, part, 1) - ExpertStore.PromptBytes(Gguf, _maxSeqLen, _session.PromptChunk, ExpertStore.PartsTogether);
        if (_session.MtpFollows) more += 4L * Gguf.EmbeddingLength * Gguf.GetMetadataInt($"{Gguf.Architecture}.hyper_connection.count", 4) * (part - _session.PromptChunk);
        more = Math.Max(0, PromptNeeds ?? more);
        await _session.RoomForAsync((long)from + tokens, ct).ConfigureAwait(false);       // the chat's own rows come first: they have to stay
        await FreeWorkingMemoryAsync().ConfigureAwait(false);
        long lent = await pool.GiveAsync(more, ct).ConfigureAwait(false);
        if (lent < more) { await pool.TakeAsync(lent).ConfigureAwait(false); return null; }
        _partBefore = _session.PromptChunk; _session.PromptChunk = part; _session.PromptPartsTogether = 1; PromptLoans++; return lent;
    }
    private int _partBefore;
    /// <summary>Tests: prompts that were read with memory of the pool.</summary>
    internal int PromptLoans { get; private set; }
    /// <summary>Tests: what larger parts take, in place of the estimate. Memory goes in pieces of 8 MB, more than the whole pool of a tiny model.</summary>
    internal long? PromptNeeds { get; set; }

    /// <summary>The prompt is read, or given up: its working memory goes back to the driver, and the pool has it again. What the run gave (the logits, the row the drafts begin with) is not free memory and stays.</summary>
    private async Task GiveBackAsync(long lent)
    {
        _session.PromptChunk = _partBefore; _session.PromptPartsTogether = null;
        await FreeWorkingMemoryAsync().ConfigureAwait(false); await _session.Experts!.TakeAsync(lent).ConfigureAwait(false);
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
        var (before, behind, given) = _marks?.Marks ?? (Array.Empty<string>(), Array.Empty<string>(), null); int inside = given ?? pad; var ids = new List<int>(); var keys = new List<int>(); var places = new List<ContextPictures.Picture>();
        void Mark(string mark)
        {
            // line ends that meet are one token, as they are when the whole text is encoded: "user", "\n" and Gemma 3's "\n\n" give "\n\n\n"
            if (mark[0] == '\n' && ids.Count > 0 && places.All(p => p.End < ids.Count) && ids[^1] < _tokenizer.VocabSize && _tokenizer.PieceOf(ids[^1]) is { Length: > 0 } last && last.All(c => c == '\n') && _tokenizer.TryGetId(last + mark, out int joined)) { ids[^1] = keys[^1] = joined; return; }
            if (!_tokenizer.TryGetId(mark, out int id)) throw new NotSupportedException($"the model has no token {mark}"); ids.Add(id); keys.Add(id);
        }
        int here = promptIds.Count(t => t == pad), shown = 0; string? between = _marks?.BetweenLines;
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
    /// <para>The third is for a last question that is asked again in other words: where this prompt went on (behind the answer before it), or, when a long text was read at once, shortly before its end, where its question stands. Without it
    /// Qwen4 read 100,352 tokens again for another last line, 246 s on an RTX 2060 (2027-01-02).</para>
    /// </summary>
    private IReadOnlyList<(int At, int Mark)> StatesToKeep(int[] promptIds, int from)
    {
        if (!EnablePrefixCache || !_session.HasCursorStates) return Array.Empty<(int, int)>();
        var (system, prompt) = PlacesToGoOn?.Invoke(promptIds) ?? ChatTemplates.PlacesToGoOn(_tokenizer, _chatFormat ??= ChatTemplates.DetectChatFormat(Gguf), promptIds);
        var keep = new List<(int, int)>();
        if (system >= FewestSystemTokensToKeep && system > from) keep.Add((system, 0));
        if (prompt > from && prompt > system) keep.Add((prompt, 1));
        int question = promptIds.Length - from > LongRead ? promptIds.Length - QuestionTokens : from;
        bool there = _session.KeptAt(0) == question || _session.KeptAt(2) == question;      // (the second place is the end of this prompt from now on)
        if (question > 0 && question != system && question < prompt && !there) { keep.Add((question, 2)); keep.Sort(); }
        return keep;
    }
    private ChatTemplates.ChatFormat? _chatFormat;
    /// <summary>A system text shorter than this is read again with every new conversation: keeping its state takes a pass through the model of its own.</summary>
    internal int FewestSystemTokensToKeep { get; set; } = 64;
    /// <summary>More tokens than this are a long text: reading it takes long enough for one more pass through the model, with which a place before its end is kept.</summary>
    internal int LongRead { get; set; } = 2048;
    /// <summary>How far before the end of a long text that place is: the question behind a pasted text is seldom longer.</summary>
    internal int QuestionTokens { get; set; } = 256;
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
    /// <summary>
    /// How many tokens a warm-up has to write (with <see cref="GenerationConfig.IgnoreEos"/>) for the steps of rounds with a draft model to be recorded and timed in it, instead of in the first answer to the user, which runs at about half speed then.
    /// 0: nothing to learn (no draft model, a device that records nothing, or known already). <see cref="GgufTextGenerationPipeline.WarmUpAsync"/> does it by itself; for an application with a warm-up of its own. A warm-up that was stopped early leaves the number above 0.
    /// </summary>
    public int TokensToKnowRounds => UseDrafts && _batch == null && _session.HasDrafts && _session.Drafter!.Chains && IRecordedRound.Serves(_accelerator) && !_session.RoundsKnown ? 64 : 0;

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
    /// Recorded decode steps. On CUDA since 2026-12-29 (<see cref="CudaDecodeCapture"/>; env GGUF_RECORD_STEPS=0 is the A/B). In the browser:
    /// WebGPU decode capture/replay, on by default there since 2026-12-23 (as in the batch decoder; it was opt-in, and a caller
    /// who did not know the switch decoded several times slower): the first single-token decode step captures the decode
    /// graph as a dispatch plan (plus a one-step probe that discovers every KV-cursor-dependent
    /// param - see <see cref="WebGPUDecodeCapture"/>); every subsequent decode step is a patched
    /// single-interop-crossing replay. Measured: 686ms/tok -> ~21ms/tok on the same 4070 (the
    /// per-node dispatch orchestration collapses). No-op on non-WebGPU accelerators. Prefill and
    /// multi-token steps always run the direct path, and so does an answer of a few tokens (recording runs its step four times). Gate:
    /// GGUF_WebGPU_DecodeCapture_TokenIdentical (greedy decode token-identical to the direct path).
    /// </summary>
    public bool EnableWebGPUDecodeCapture
    {
        get => _batch != null ? _batch.Decoder.CaptureWebGPU : _enableCapture;
        set { if (_batch != null) _batch.Decoder.CaptureWebGPU = value; else _enableCapture = value; }
    }
    private bool _enableCapture;
    /// <summary>
    /// In the browser and on CUDA: a recorded step is queued before the token it goes on from has been read, so the device does not wait for the host between two tokens. The same tokens as without it (false: the A/B). Where the token has to
    /// pass through the host (the rows of a per-layer table: Gemma 4 E2B and E4B, Qwen4; experts that are not all on the device), only what does not depend on it is made ready ahead.
    /// </summary>
    public bool StepsAhead { get; set; } = true;
    /// <summary>Steps of the last answer that were queued ahead of their token (diagnostics).</summary>
    public int StepsRunAhead { get; private set; }
    // Those of the last answer that were queued and thrown away, because the device had to leave the draw to the host.
    internal int StepsAheadForNothing { get; private set; }
    private const int FewestTokensToRecordFor = 8;
    private readonly RecordingTries _recordTries = new();
    /// <summary>Tests: the step is recorded.</summary>
    internal bool HasRecordedStep => _decodeCapture != null;
    internal IRecordedStep? RecordedStep => _decodeCapture;
    /// <summary>Tokens of the last answer that did not fit its form and were drawn again (<see cref="GenerationConfig.Constraint"/>).</summary>
    public int TokensDrawnAgain { get; private set; }
    // A draw the device could not answer costs two steps: where the model is that undecided, the next draws are likely to need the host too.
    private const int StepsToWaitAfterAFallback = 8;

    // A model whose states describe one cursor cannot take a step back. While its tokens are drawn on the device with a step ahead, the states are kept every StepsBetweenKept steps: what ran with a wrong token goes back to them and runs again with the
    // tokens that were said. MEASURED: see Plans/fast-enough-2026-12-29.md, 2027-01-02.
    private const int StepsBetweenKept = 16;
    private MemoryBuffer1D<float, Stride1D.Dense>? _logitsAtKept;
    private int _keptForRedo = -1;
    /// <summary>Before a step is queued whose token may turn out wrong: the states are those at the cursor, and the logits those of the step before it, with the penalty in them.</summary>
    private void KeepForRedo(IRecordedStep plan, int vocab)
    {
        int at = _session.DecodePastLen; if (_keptForRedo >= 0 && _session.StatesSavedAt == _keptForRedo && at - _keptForRedo is >= 0 and < StepsBetweenKept) return;
        if (_logitsAtKept == null || _logitsAtKept.Length != vocab) { _logitsAtKept?.Dispose(); _logitsAtKept = _accelerator.Allocate1D<float>(vocab); }
        _session.SaveStates(); _logitsAtKept.View.CopyFrom(plan.Logits.SubView(0, vocab)); _keptForRedo = at;
    }
    /// <summary>The logits of the step at <paramref name="at"/> once more, whether the penalty is in them, and the states behind it: the step ahead has overwritten both.</summary>
    private async Task<(float[] Logits, bool Penalty)> RedoAsync(IRecordedStep plan, List<int> said, int at)
    {
        if (!_session.HasCursorStates) { await plan.QueueAsync(said[^1], at); return (await plan.Logits.CopyToHostAsync(), false); }
        int from = _session.PutSavedStatesBack(); if (from == at + 1) return (await _logitsAtKept!.View.CopyToHostAsync(), true);
        for (int p = from; p <= at; p++) { await plan.QueueAsync(said[said.Count - 1 - (at - p)], p); _session.DecodeStepReplayed(p); StepsRedone++; }
        return (await plan.Logits.CopyToHostAsync(), false);
    }
    /// <summary>Tests: steps that ran again behind a draw the device left to the host.</summary>
    internal int StepsRedone { get; private set; }
    private IRecordedStep? _decodeCapture;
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
        : this(session, accelerator, model, maxSeqLen, kvPrecision, null) { }

    private GgufGenerator(InferenceSession session, Accelerator accelerator, GGUFModel model, int maxSeqLen, KVCachePrecision kvPrecision, SentencePieceTokenizer? tokenizer)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _accelerator = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        Gguf = model;
        _tokenizer = tokenizer ?? SentencePieceTokenizer.FromGGUF(model)
            ?? throw new InvalidOperationException("GGUF model has no SentencePiece tokenizer metadata.");

        _cache = GGUFDecodeKVCache.ForModel(accelerator, model, maxSeqLen, kvPrecision, session.Experts is { LendsToChat: true } ? ExpertStore.FirstTokens : 0);
        _session.EnableGGUFDecode(_cache);
        _session.CacheShapeReadbacks = true; // recycle fixed-shape decode buffers + warm-cache stable readbacks
        _session.SkipCompletionWaitOnCuda = true;   // the token is read right behind the run: one wait, not two
        _session.OutputsLiveUntilNextRun = true; // the prefill's full-prompt logits too, not only the decode steps'
        _session.DeferCompilerCacheRelease = true; // the session's first run is only the prefill; GenerateAsync releases after the decode too
        _eosId = _tokenizer.EosId;
        _maxSeqLen = maxSeqLen;
        _argmax = new GpuArgMax(accelerator);
        _enableCapture = accelerator.AcceleratorType == AcceleratorType.WebGPU || accelerator.AcceleratorType == AcceleratorType.Cuda && CudaDecodeCapture.Enabled;
        session.Experts?.Settled();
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
        // Gemma 4's per-layer table: it may have been given back since the last answer, or there may be room for it again
        if (!ct.IsCancellationRequested && !TableComes) try { await BringTableAsync(ct).ConfigureAwait(false); } catch (OperationCanceledException) { }      // (the answer says that it was cancelled)
        HoldTable();
        GenerationResult result;
        try { result = await GenerateCoreAsync(promptIds, config, stopStrings, stopTokenIds, onDelta, ct, pictures).ConfigureAwait(false); }
        finally { LeaveTable(); }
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
            _batch.EnablePrefixCache = EnablePrefixCache; _batch.Decoder.StepsAhead = StepsAhead;
            var br = await _batch.GenerateAsync(promptIds, config, stopStrings, stopTokenIds, onDelta, ct).ConfigureAwait(false);
            LastReusedPrefix = _batch.LastReusedPrefix; StepsRunAhead = _batch.Decoder.StepsRunAhead; TokensDrawnAgain = _batch.Decoder.TokensDrawnAgain;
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
        bool drafting = UseDrafts && _session.HasDrafts;
        bool sampling = config?.Strategy is "top_k" or "top_p", penalizing = config?.RepetitionPenalty is float penalty && penalty != 1.0f;
        var chosen = new List<int>();      // with drafts: the answer so far with the tokens of the round that is being chosen, for the penalty
        InferenceSession.MtpRounds? rounds = null;
        bool queued = false; int notAhead = 0; StepsRunAhead = StepsAheadForNothing = 0; _keptForRedo = -1; _recordTries.NewAnswer(); _session.TryRecordingAgain(); _decodeCapture?.BeginAnswer(StepsAhead);      // a step is on the device that goes on from the token taken last; steps to wait before the next one is queued ahead
        var ahead = new Queue<int>(); int used = 1;      // tokens of the last round that are not taken yet, and how many are (Begin's token counts as one)
        LastDrafts = null; int without = 0, ranWithout = 0; long lastRead = 0; var stepMs = new List<double>();      // steps without drafts before the next round, how many have run, and what the recorded ones took
        var form = config?.Constraint; bool formEnded = false; int waitAfterAMisfit = StepsToWaitAfterAFallback; TokensDrawnAgain = 0;
        bool EndsTheAnswer(int t) => t == _eosId && config is not { IgnoreEos: true } || stopTokenIds != null && stopTokenIds.Contains(t);

        // One token as the settings say, drawn on the host from a row the penalty was already applied to.
        int DrawHere(float[] row, Random r) => config?.Strategy switch
        {
            "top_k" => TextGenerationSampler.TopK(row, config.TopK, config.Temperature, r),
            "top_p" => TextGenerationSampler.TopP(row, config.TopP, config.Temperature, r),
            _ => TextGenerationSampler.Greedy(row),
        };

        // Holds a drawn token to the answer's form: one that does not fit is drawn again from the same row, without the tokens that do not fit and with a random number of its own. `rowOf`: that row, and whether the penalty is in it.
        async Task<int> InFormAsync(int token, Func<Task<(float[] Row, bool Penalised)>> rowOf, List<int> said)
        {
            if (form == null || formEnded) return token;      // (behind the end: drafts may have run on past it)
            if (!form.Fits(token))
            {
                var (row, penalised) = await rowOf(); TokensDrawnAgain++;
                if (penalizing && said.Count > 0 && !penalised) TextGenerationSampler.ApplyRepetitionPenalty(row, RepeatWindow(said, config!), config!.RepetitionPenalty);
                form.LeaveOutOf(row); token = DrawHere(row, rng);
            }
            form.Add(token); formEnded = EndsTheAnswer(token);
            return token;
        }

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
                return tok ?? DrawHere(row!, _fallbackRng);
            }
            else
            {
                var read = EnsureLogitsReadBuf(vocab);
                await read.View.SubView(0, vocab).CopyFromAsync(lastLogits);
                await _accelerator.SynchronizeAsync();
                var logits = await read.CopyToHostAsync<float>(0, vocab);
                if (repPen)
                    TextGenerationSampler.ApplyRepetitionPenalty(logits, RepeatWindow(said, config!), config!.RepetitionPenalty);
                return DrawHere(logits, rng);
            }
        }

        // One more token of the answer. False: it ends the turn.
        async Task<bool> TakeAsync(int next)
        {
            if (firstTokenMs < 0) firstTokenMs = clock.Elapsed.TotalMilliseconds;
            // Stop tokens (EOS + caller list) end the turn WITHOUT contributing text.
            if (next == _eosId && config is not { IgnoreEos: true }) { stop = StopReason.Eos; stopTokenId = next; return false; }
            if (stopTokenIds != null && stopTokenIds.Contains(next)) { stop = StopReason.StopToken; stopTokenId = next; return false; }
            generated.Add(next);
            // the text: a stop string cuts it at its first match and ends the turn; what cannot still start one is streamed
            if (!await text.PushAsync(next)) { stop = StopReason.StopString; return false; }
            return true;
        }

        try
        {
        for (int step = 0; step < maxNew; step++)
        {
            if (ct.IsCancellationRequested) { stop = StopReason.Cancelled; if (step == 0) prefilled = 0; break; }

            if (rounds != null && without == 0 && ahead.Count == 0 && (without = rounds.StepsWithout(maxNew - step, _decodeCapture != null)) > 0)
            {
                stepIds = new[] { rounds.Leave() }; _decodeCapture?.BeginAnswer(StepsAhead); written = _session.DecodePastLen; ranWithout = 0; stepMs.Clear(); lastRead = System.Diagnostics.Stopwatch.GetTimestamp();
            }
            if (rounds != null && without == 0)
            {
                if (ahead.Count == 0) { foreach (int t in await rounds.NextAsync(maxNew - step)) ahead.Enqueue(t); used = 0; if (ahead.Count == 0) { step--; continue; } }      // no token: its drafts were not worth the check, a step without them comes next
                used++;
                if (!await TakeAsync(ahead.Dequeue())) break;
                continue;
            }

            IReadOnlyDictionary<string, Tensor>? outputs;
            int? fastToken = null;        // greedy single-fence replay token (skips the logits section)
            float[]? fastLogits = null;   // sampled single-fence replay logits (host array, skips the GPU read)
            bool uniformGiven = false;    // the device tried the draw: the host repeats it with the same random number
            bool penaltyApplied = false;  // the device sampler already penalised the row these logits came from
            bool wantSampling = sampling, wantRepPen = penalizing, cancelled = false;
            ArrayView1D<float, Stride1D.Dense> drawnFrom = default; bool penaltyInIt = false; int ranAt = 0;      // for a token that does not fit: the row this step's token comes from, whether the device applied the penalty to it, and the step's place
            // a device draw this step: its settings go up NOW, before the forward is queued (on CUDA/OpenCL a later upload waits for the forward)
            double stagedU = Stage(generated); var replays = _decodeCapture;
            {
                bool one = EnableWebGPUDecodeCapture && stepIds.Length == 1 && !(drafting && step == 0);      // a prompt of which one token is new: a recorded step gives the drafts nothing to start from
                // the plan was recorded behind other pictures than this context has: its rotary positions are off, record another
                if (one && !queued && _decodeCapture is { } made && !made.Fits(_session)) await DropDecodeCaptureAsync();
                if (_tableInUse?.AskedFor == true && !queued && _decodeCapture == null) LeaveTable();       // somebody needs its memory: the rows come from the host from here on
                if (_decodeCapture == null && _rest != null) HoldTable();      // it may have come meanwhile
                // (a picture near the cursor is no reason to give up recording for good: that kept every later chat of the session slow, too)
                if (one && WebGPUDecodeCapture.StepIsAlike(_session) && (_decodeCapture != null || !TableComes && _recordTries.May && maxNew - step >= FewestTokensToRecordFor && (_accelerator.AcceleratorType == AcceleratorType.Cuda ? CudaDecodeCapture.CanStart(_session) : WebGPUDecodeCapture.CanStart(_session))))
                {
                    // Capture on the first single-token step; patched replay ever after (valid at ANY
                    // pastLen - the patches are affine in the cursor - so it survives across turns and
                    // prefix-cache reuse; prefill/multi-token steps below stay on the direct path).
                    if (_decodeCapture == null)
                    {
                        // Nothing about building a recording may be fatal: whatever goes wrong, the step below runs the ordinary way and the model still answers (5.2.17 and 5.2.18: one check after the other in there killed every chat turn).
                        _decodeCapture = await CudaDecodeCapture.OrNoneAsync<IRecordedStep>(async () => _accelerator.AcceleratorType == AcceleratorType.Cuda ? await CudaDecodeCapture.TryCaptureAsync(_session, stepIds[0], _argmax) : await WebGPUDecodeCapture.TryCaptureAsync(_session, stepIds[0], _argmax), _recordTries);
                        _decodeCapture?.BeginAnswer(StepsAhead);
                        if (_decodeCapture != null)
                            outputs = _decodeCapture.StepOutputs;   // this step's answer (recomputed after the capture's probe passes)
                        else
                        {
                            if (!_recordTries.Left) EnableWebGPUDecodeCapture = false;      // this model's step cannot be recorded, or not on this card
                            outputs = await RunDirectAsync();
                        }
                    }
                    else if (StepsAhead && (!drafting || rounds != null) && _decodeCapture.CanRunAhead && (UseDeviceSampling || !wantSampling && !(wantRepPen && generated.Count > 0)))
                    {
                        // This token's step was queued in the round before, or is now. Its token is chosen on the device, which also writes it into the next step's input: that step is queued before the token is read.
                        // While the next step runs, the host hands out this token.
                        var plan = _decodeCapture; int at = _session.DecodePastLen; bool draws = wantSampling || wantRepPen && generated.Count > 0;
                        if (!queued) await plan.QueueAsync(stepIds[0], at);
                        queued = false; _session.DecodeStepReplayed(at); (drawnFrom, penaltyInIt, ranAt) = (plan.Logits, draws, at);
                        int vocab = _vocabSize(plan.Logits);
                        var token = draws ? _deviceSampler!.SampleAsync(plan.Logits, vocab, plan.Input) : _argmax.FinishAsync(vocab, plan.Input);
                        if (rounds?.ProbeDue(without) == true) await rounds.ProbeAsync(plan.Input, ((IRecordedRound)plan).RecordedOutputs[_session.TrunkResidualName!]);
                        // A draw that the device cannot answer has given that step a wrong token. K/V rows are simply written again; a recurrent state is kept every few steps and goes on from there (RedoAsync).
                        if (notAhead > 0) notAhead--;
                        else if (step + 1 < maxNew && (rounds == null || without > 1) && !(form != null && _session.HasCursorStates) && plan.FitsAt(_session, at + 1)) { if (draws && _session.HasCursorStates) KeepForRedo(plan, vocab); await plan.QueueAsync(null, at + 1); queued = true; StepsRunAhead++; }
                        int read = await token; outputs = null;
                        if (read >= 0) { fastToken = read; if (draws) DeviceSampledTokens++; }
                        else
                        {
                            DeviceSamplerFallbacks++; _fallbackRng.U = stagedU; uniformGiven = true;
                            // the step ahead wrote its logits over this one's: once more, as they were before the penalty
                            if (queued) { queued = false; StepsRunAhead--; StepsAheadForNothing++; notAhead = StepsToWaitAfterAFallback; (fastLogits, penaltyApplied) = await RedoAsync(plan, generated, at); } else (fastLogits, penaltyApplied) = (await plan.Logits.CopyToHostAsync(), true);
                        }
                    }
                    else if (!wantSampling && !(wantRepPen && generated.Count > 0))
                    {
                        // Greedy fast path: the plan's folded argmax + ONE fence per token.
                        fastToken = await _decodeCapture.PatchAndDecodeGreedyAsync(stepIds[0], _session.DecodePastLen);
                        outputs = null; if (form != null) drawnFrom = _decodeCapture.Logits;
                    }
                    else if (UseDeviceSampling)
                    {
                        // Sampled fast path (the /ai-chat top_p + repetition-penalty config): patch + replay, then the
                        // draw ON THE DEVICE (penalty, candidates, draw): the one-int read is the per-token fence, not
                        // the ~vocab*4-byte logits read
                        var lv = await _decodeCapture.PatchAndReplayKeepLogitsAsync(stepIds[0], _session.DecodePastLen);
                        var (tok, row) = await DeviceSampleAsync(lv, _vocabSize(lv), stagedU);
                        if (tok is int dt) fastToken = dt; else { fastLogits = row; penaltyApplied = true; }
                        outputs = null; (drawnFrom, penaltyInIt) = (lv, true);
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
                    _session.MtpFollows = drafting; long? lent = null;
                    try
                    {
                        if (step == 0) lent = await BorrowForPromptAsync(P, stepIds.Length, ct);
                        var read = await _session.RunPromptAsync(stepIds, step == 0 ? keepStates : Array.Empty<(int, int)>(), Upload, x => _session.RunDecodeStepAsync(x, ct));
                        if (lent is long back) { lent = null; await GiveBackAsync(back); }
                        return read;
                    }
                    catch (OperationCanceledException) when (ct.IsCancellationRequested) { if (lent is long back) await GiveBackAsync(back); cancelled = true; return null; }
                    catch when (lent != null) { try { await GiveBackAsync(lent.Value); } catch { /* what failed first is the error to tell */ } throw; }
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
                var r = penaltyApplied || uniformGiven ? _fallbackRng : rng;
                next = DrawHere(fastLogits, r);
            }
            else
            {
            var logitsT = outputs!.TryGetValue("logits", out var l) ? l : outputs.Values.First();
            int vocab = logitsT.Shape[^1];
            int seqOut = logitsT.ElementCount / vocab;
            long lastOff = (long)(seqOut - 1) * vocab;
            var lastLogits = logitsT.Data.SubView(lastOff, vocab);

            next = await ChooseAsync(lastLogits, vocab, generated, stagedU);
            (drawnFrom, penaltyInIt) = (lastLogits, UseDeviceSampling);
            }   // end !fastToken (logits path)

            if (form != null)
                next = await InFormAsync(next, async () =>
                {
                    if (fastLogits != null) return (fastLogits, true);
                    if (queued)
                    {
                        // The step ahead wrote its logits over this one's: once more. A form that lets little through would waste most of the steps ahead, so each misfit doubles the wait until the next one.
                        queued = false; StepsRunAhead--; StepsAheadForNothing++; notAhead = waitAfterAMisfit; waitAfterAMisfit = Math.Min(2 * waitAfterAMisfit, 1 << 20);
                        await _decodeCapture!.QueueAsync(stepIds[0], ranAt); penaltyInIt = false;
                    }
                    return (await drawnFrom.CopyToHostAsync(), penaltyInIt);
                }, generated);

            if (rounds != null)
            {
                long now = System.Diagnostics.Stopwatch.GetTimestamp(); if (replays != null && replays == _decodeCapture) stepMs.Add(System.Diagnostics.Stopwatch.GetElapsedTime(lastRead, now).TotalMilliseconds); lastRead = now;
                chosen.Add(next); ranWithout++; rounds.Took(next, fastToken == next, without);
                // the last one: its hidden row is what the next drafts start from
                if (--without == 0) { rounds.Resume(next, (outputs ?? ((IRecordedRound)_decodeCapture!).RecordedOutputs)[_session.TrunkResidualName!], ranWithout, stepMs); used = 1; }
                else if (without == 1) without += await rounds.GoOnAsync(maxNew - step - 2);
            }
            if (!await TakeAsync(next)) break;

            stepIds = new[] { next }; // incremental decode: after the prefill, feed only the new token
            if (rounds != null) continue;
            if (drafting && _session.DraftsReady)
            {
                rounds = new InferenceSession.MtpRounds(_session) { Ends = EndsTheAnswer, LeavesSteps = true }; ConfigureRounds?.Invoke(rounds); rounds.Begin(next);
                chosen.AddRange(generated);
                if (sampling || penalizing || form != null)
                    rounds.Choose = async (row, vocab) =>
                    {
                        int token = await ChooseAsync(row, vocab, chosen, Stage(chosen));
                        if (form != null) token = await InFormAsync(token, async () => (await row.CopyToHostAsync(), UseDeviceSampling), chosen);
                        chosen.Add(token);
                        return token;
                    };
            }
            }
            // _inputIdsBuf / _logitsReadBuf are instance-owned — disposed in Dispose(), never per-token
        }
        }
        finally
        {
            // The answer ended (or failed) while one more step was queued. Its K/V row lies behind the cursor and is written again before anything reads it. The states of a recurrent model have taken the token in: they are one further.
            if (queued && _session.HasCursorStates) { _session.DecodeStepReplayed(_session.DecodePastLen); written++; }
        }

        double totalMs = clock.Elapsed.TotalMilliseconds;
        if (rounds != null)
        {
            LastDrafts = (rounds.Steps, rounds.Drafted, rounds.Right);
            await rounds.FinishAsync(without > 0 ? 1 : used);        // what the last round ran beyond the end is taken back
            written = _session.DecodePastLen;
        }
        // Flush the detokenizer + any held-back safe tail (a no-op after a stop string).
        await text.FinishAsync();

        // Record what the KV cache now holds (only rows a step wrote: see RecordResident) so the NEXT request can
        // reuse this turn's prompt+response as its prefix.
        RecordResident(keys, queued && stopTokenId is { } last ? generated.Append(last).ToList() : generated, written);      // (that step's token was the stop token)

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
        _restStop.Cancel(); _tableRead?.Dispose(); _tableRead = null;       // before the file goes
        Vision?.Dispose();
        if (_batch != null) { _batch.Dispose(); _ownedLora?.Dispose(); _ownedLora = null; _ownedStream?.Dispose(); return; }
        _decodeCapture?.Dispose(); _decodeCapture = null; _logitsAtKept?.Dispose(); _logitsAtKept = null;
        _inputIdsBuf?.Dispose(); _inputIdsBuf = null;
        _logitsReadBuf?.Dispose(); _logitsReadBuf = null;
        _cache.Dispose();
        _argmax.Dispose();
        _ownedSession?.Dispose(); _ownedSession = null;
        _ownedStream?.Dispose(); _ownedStream = null;
    }
}
