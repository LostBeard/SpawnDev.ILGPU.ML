using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Constructs a ModelGraph from GGUF model metadata and tensor names.
/// GGUF files contain weights + architecture metadata but NO computation graph.
/// This builder creates the full decoder-only transformer graph including:
/// - Token embedding lookup
/// - Per-layer: Norm → Q/K/V projection → Multi-head attention → Residual → Norm → FFN → Residual
/// - Final norm → LM head projection
///
/// Architecture-specific variations:
/// - Norm: RMSNorm (llama/mistral/gemma/qwen) vs LayerNorm (phi/gpt2)
/// - Activation: SiLU (llama/mistral) vs GELU (phi/gpt2)
/// - GQA: nKVHeads &lt; nHeads for grouped-query attention (llama3, mistral)
///
/// Note: RoPE (rotary position embeddings) and causal masking are applied at inference
/// time by the GraphExecutor's attention path, not baked into the static graph.
/// The graph represents the data flow; positional encoding is a runtime concern.
/// </summary>
/// <summary>Raw GGUF block bytes + the GGML quantization type that decodes them.
/// The type MUST travel with the bytes: every GGML layout decodes differently, and
/// decoding one as another produces silent garbage (the K-quant landmine, 2026-06-11).</summary>
/// <param name="Bytes">The raw quantized bytes (in-memory load). Empty when streaming — the bytes are
/// uploaded directly from the file via <paramref name="StreamOffset"/>/<paramref name="StreamByteSize"/>.</param>
/// <param name="StreamOffset">Absolute byte offset of this tensor in the streaming source, or -1 for the
/// in-memory path.</param>
public sealed record GGUFQuantizedWeight(byte[] Bytes, GGMLType Type, long StreamOffset = -1, int StreamByteSize = 0);

/// <summary>Raw NATIVE low-precision (non-block-quantized) weight bytes + the element dtype that reads
/// them. For a BF16/F16 linear weight we keep the on-disk 2-byte elements as-is and decode in-register at
/// the MAC (via <c>MatMulLowPWeight&lt;T&gt;</c>) instead of upcasting to f32 at load - the same
/// no-needless-conversion discipline as the quantized channel, but these decode through the typed
/// <c>ArrayView&lt;BFloat16&gt;</c>/<c>&lt;Half&gt;</c> path, not a fused block-dequant kernel.</summary>
/// <param name="Bytes">Raw element bytes (in-memory load); empty when streaming (see <paramref name="StreamOffset"/>).</param>
/// <param name="DType">Native element dtype (<see cref="TensorDataType.BFloat16"/> or <see cref="TensorDataType.Float16"/>).</param>
/// <param name="StreamOffset">Absolute byte offset in the streaming source, or -1 for the in-memory path.</param>
/// <param name="Transpose">True if this is a linear-B weight stored [N rows][K] that must be transposed to
/// [K, N] at upload (the declared MatMul B orientation), done natively in the element dtype.</param>
public sealed record GGUFLowPWeight(byte[] Bytes, TensorDataType DType, long StreamOffset, int StreamByteSize, bool Transpose);

public static partial class GGUFGraphBuilder
{
    /// <summary>
    /// When true, the LM head computes logits for ONLY the last sequence position at prefill (a Slice on the
    /// final hidden state before output_norm), turning the output projection from an M=seq GEMM into an M=1
    /// GEMV. For autoregressive generation only the last token's logits are sampled, so this is a pure waste
    /// elimination that SCALES with prompt length (the logits node is qwen's single biggest prefill node, and
    /// grows linearly with context). Decode (seq=1) is unaffected (Slice of the last of 1 row is a no-op).
    /// This switch (env <c>GGUF_LAST_POS=1</c>) is the default of a build that does not say which it wants;
    /// <c>GgufGenerator.CreateAsync</c> asks for the last position only.
    /// Do NOT enable for a graph whose ALL-position logits are needed (e.g. perplexity/eval over the prompt).
    /// </summary>
    public static bool EnableLastPositionLogits =
        Environment.GetEnvironmentVariable("GGUF_LAST_POS") == "1";

    /// <param name="acceptInputsEmbeds">When true, the graph takes a pre-computed <c>inputs_embeds</c>
    /// [1, seq, n_embd] tensor and SKIPS the token Gather + gemma sqrt(n_embd) scale. The caller supplies the
    /// full embedding sequence (text rows gathered+scaled host-side, multimodal rows = RAW projected
    /// embeddings — gemma4 splices media embeddings unscaled). The default false path is the unchanged
    /// input_ids text path.</param>
    /// <param name="lastPositionLogits">Compute the logits of the last sequence position only; null = <see cref="EnableLastPositionLogits"/>.</param>
    /// <param name="pictures">The rows of pictures can stand in the places of their tokens (<see cref="Kernels.ContextPictures"/>), for models <see cref="TakesPictures"/> names.</param>
    public static (ModelGraph Graph, Dictionary<string, float[]> Weights,
        Dictionary<string, GGUFQuantizedWeight> QuantizedWeights,
        HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildGraph(GGUFModel model, bool acceptInputsEmbeds = false, bool? lastPositionLogits = null, bool pictures = false)
        => IsQwen3Vision(model) ? BuildQwen3Vision(model) : IsVisionTower(model) ? BuildVision(model) : (model.Pooling?.How ?? (OnlyEmbeds(model.Architecture.ToLowerInvariant()) ? PoolingOf(model) ?? GgufPooling.None : null)) is { } how ? BuildEmbedding(model, how, model.Pooling?.Normalize ?? true)
            : Build(model, acceptInputsEmbeds, lastPositionLogits, residualOutput: false, mtp: false, pictures);

    /// <summary>Whether the file has a block for speculative decoding that <see cref="BuildMtpGraph"/> can build (Qwen4: blk.N with nextn.* tensors behind the trunk).</summary>
    public static bool HasMtp(GGUFModel model) => FindTensor(model, $"blk.{TrunkLayerCount(model)}.nextn.eh_proj.weight") != null && FindTensor(model, "blk.0.hc_attn_norm.weight") != null;

    /// <summary>Whether pictures can stand among a model's tokens here: Qwen4, Qwen3.5, Qwen3-VL and Qwen2.5-VL, whose rope has sections for time, row and column, and Gemma 3 and 4, Inkling 2, Muse Glimmer and Mistral's models, where a picture's tokens are counted like words.</summary>
    public static bool TakesPictures(GGUFModel model) => model.Architecture.ToLowerInvariant() is "qwen4exp" or "qwen35" or "qwen35moe" or "qwen3vl" or "qwen3vlmoe" or "qwen2vl" && RopeSections(model) != null || model.Architecture is "gemma4" or "gemma3" or "muse-glimmer" || IsInkling(model.Architecture) || IsMistral(model);

    /// <summary>The kinds whose query matrix also gives a gate for the output of each head: twice as many rows.</summary>
    private static bool GatesHeads(string kind) => kind is "qwen35" or "qwen35moe" or "qwen4exp" or "qwen3next";

    /// <summary>The rotated pairs that turn by time, row and column (rope.dimension_sections), or null.</summary>
    internal static int[]? RopeSections(GGUFModel model) => model.GetMetadataIntArray($"{model.Architecture}.rope.dimension_sections") is { Length: >= 3 } s ? s : null;

    /// <summary>The name of a hyper-connection model's residual after its last trunk block, before the final mixer: [1, seq, streams * n_embd]. The MTP block starts from it.</summary>
    internal static string ResidualName(GGUFModel model) => $"block_{TrunkLayerCount(model) - 1}_out";
    /// <summary>The same of the MTP block: what the next draft starts from.</summary>
    internal static string MtpResidualName(GGUFModel model) => $"block_{TrunkLayerCount(model)}_out";
    internal const string MtpResidualInput = "mtp_h", MtpLogits = "mtp_logits";

    /// <summary>The trunk with a second output, <see cref="ResidualName"/>, for every position.</summary>
    internal static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildTrunkForMtp(GGUFModel model, bool? lastPositionLogits, bool pictures = false) => Build(model, false, lastPositionLogits, residualOutput: true, mtp: false, pictures);

    /// <summary>
    /// The MTP block as a graph of its own (llama.cpp qwen4exp.cpp graph_mtp). Inputs: input_ids [1, seq] and <see cref="MtpResidualInput"/> [1, seq, streams * n_embd], the residual at the position BEFORE each
    /// token (zero before the first). Outputs: <see cref="MtpLogits"/> of the last position, for the token after next, and <see cref="MtpResidualName"/>. It shares token_embd and output with the trunk by name.
    /// </summary>
    internal static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) BuildMtpGraph(GGUFModel model, bool pictures = false) => HasMtp(model) ? Build(model, false, true, residualOutput: true, mtp: true, pictures)
            : throw new NotSupportedException($"{model.Architecture}: the file has no MTP block.");

    private static (ModelGraph Graph, Dictionary<string, float[]> Weights, Dictionary<string, GGUFQuantizedWeight> QuantizedWeights, HashSet<string> TransposeOnUpload,
        Dictionary<string, GGUFLowPWeight> LowPWeights) Build(GGUFModel model, bool acceptInputsEmbeds, bool? lastPositionLogits, bool residualOutput, bool mtp, bool pictures = false, (GgufPooling How, bool Normalize)? pooled = null)
    {
        var arch = model.Architecture.ToLowerInvariant();
        var graph = new ModelGraph { Name = $"{model.Name} ({arch})" }; var rules = GgufKindRules.Of(model);
        var weights = new Dictionary<string, float[]>();
        var quantizedBytes = new Dictionary<string, GGUFQuantizedWeight>();
        var transposeOnUpload = new HashSet<string>();
        // Native low-precision (BF16/F16) linear weights — kept packed, decoded in-register at the MAC
        // instead of upcast to f32 at load. Travels alongside transposeOnUpload through AddLinear.
        var lowPBytes = new Dictionary<string, GGUFLowPWeight>();

        if (IsInkling(arch))
        {
            if (pooled != null) throw new NotSupportedException($"{arch}: no vector of a text is built from this kind.");
            if (acceptInputsEmbeds || residualOutput || mtp) throw new NotSupportedException($"{arch}: no embeddings from outside and no speculative decoding are built.");
            BuildInkling(model, graph, weights, quantizedBytes, transposeOnUpload, lowPBytes, lastPositionLogits ?? EnableLastPositionLogits, pictures); WarnOfUnused(model, graph);
            return (graph, weights, quantizedBytes, transposeOnUpload, lowPBytes);
        }

        if (IsDory(arch))
        {
            if (pooled != null) throw new NotSupportedException($"{arch}: no vector of a text is built from this kind.");
            if (acceptInputsEmbeds || residualOutput || mtp || pictures) throw new NotSupportedException($"{arch}: no embeddings from outside, no pictures and no speculative decoding are built.");
            BuildDory(model, graph, weights, quantizedBytes, transposeOnUpload, lowPBytes, lastPositionLogits ?? EnableLastPositionLogits); WarnOfUnused(model, graph);
            return (graph, weights, quantizedBytes, transposeOnUpload, lowPBytes);
        }

        if (IsAssistant(arch))
        {
            if (acceptInputsEmbeds || residualOutput || mtp || pictures || pooled != null) throw new NotSupportedException($"{arch}: a draft model gives drafts and nothing else.");
            BuildAssistant(model, graph, weights, quantizedBytes, transposeOnUpload, lowPBytes); return (graph, weights, quantizedBytes, transposeOnUpload, lowPBytes);
        }

        // Extract architecture hyperparameters
        int vocabSize = (int)model.VocabSize;
        int embedDim = (int)model.EmbeddingLength;
        int nLayers = TrunkLayerCount(model);
        int nHeads = QueryHeads(model);
        if (nHeads <= 0) throw new InvalidDataException($"GGUF: {model.Architecture}.attention.head_count is {(model.Metadata.GetValueOrDefault($"{model.Architecture}.attention.head_count") is Array ? "a list with a number for each layer, which is not supported" : nHeads.ToString())}");
        int nKVHeads = (int)model.AttentionHeadCountKV;
        if (nKVHeads == 0) nKVHeads = nHeads;
        int headDim = embedDim / nHeads;

        // Architecture-specific settings. The whole gemma family (gemma, gemma2, gemma3, gemma4) uses
        // RMSNorm + a GELU-gated (GeGLU) MLP — NOT SiLU/SwiGLU like llama. Match by prefix so each new
        // gemma generation is recognized without a hardcoded version list (gemma4 fell to LayerNorm+SiLU,
        // both wrong, before this).
        bool isGemma = arch.StartsWith("gemma", StringComparison.Ordinal);
        // gpt-oss (gptoss) uses RMSNorm (attention.layer_norm_rms_epsilon; llama.cpp openai-moe = LLM_NORM_RMS).
        // Every Qwen decoder (qwen, qwen2, qwen2.5, qwen3, qwen3moe, ...) uses RMSNorm - match the whole family
        // by prefix so a new Qwen arch doesn't silently fall through to the 2-input LayerNorm path (which reads
        // an absent bias -> IndexOutOfRange). qwen3 (arch "qwen3") hit exactly that before this.
        bool useRMSNorm = isGemma || arch.StartsWith("qwen", StringComparison.Ordinal)
            || arch is "llama" or "mistral" or "mistral3" or "lfm2" or "lfm2moe" || IsGptOss(arch) || HasOneParts(model) || model.Metadata.ContainsKey($"{model.Architecture}.attention.layer_norm_rms_epsilon");
        bool useSiLU = !isGemma
            && arch is not "phi" and not "gpt2" and not "falcon" and not "bloom" and not "mpt";

        if (pooled == null) graph.Outputs.Add(new GraphValueInfo { Name = mtp ? MtpLogits : "logits", Shape = new[] { 1, -1, vocabSize } });
        bool causal = pooled == null || !SeesBothWays(model);
        int firstLayer = mtp ? nLayers : 0, endLayer = mtp ? nLayers + 1 : nLayers;     // the trunk, or the one block behind it

        // ═══════════════════════════════════════════════════════════
        //  1. Token embedding lookup (or pre-computed inputs_embeds)
        // ═══════════════════════════════════════════════════════════
        // token_embd is extracted REGARDLESS of the entry mode — it doubles as the tied LM head below.
        var embedWeight = FindTensor(model, "token_embd.weight");
        if (embedWeight != null)
        {
            // GATHER-TABLE role: quantized tables stay compressed (FusedDequantGather
            // decodes looked-up rows in-register). Declared shape is the PHYSICAL
            // row-major order [vocab, n_embd] - GGUF ne is fastest-dim-first
            // [n_embd, vocab], so reverse. Gather(axis 0) then reads token rows as
            // stored; no transpose, no F32 expansion.
            ExtractWeight(model, embedWeight, weights, quantizedBytes, gatherTable: true);
            graph.Initializers[embedWeight.Name] = embedWeight.Shape.Reverse().ToArray();
        }

        string prevOutput;
        if (acceptInputsEmbeds)
        {
            // Multimodal entry: the caller supplies the full [1, seq, n_embd] embedding sequence (text rows
            // gathered+scaled host-side; media rows = RAW projected embeddings). Skip Gather + gemma scale.
            graph.Inputs.Add(new GraphValueInfo { Name = "inputs_embeds", Shape = new[] { 1, -1, embedDim } });
            prevOutput = "inputs_embeds";
        }
        else
        {
            // Text entry: token IDs [1, seq_len] → Gather → (gemma) sqrt(n_embd) scale.
            graph.Inputs.Add(new GraphValueInfo { Name = "input_ids", Shape = new[] { 1, -1 } });
            prevOutput = "input_ids";
            if (embedWeight != null)
            {
                AddNode(graph, "Gather", new[] { embedWeight.Name, prevOutput }, new[] { "embed_out" });
                prevOutput = "embed_out";

                // gemma scales the token embeddings by sqrt(n_embd) right after the lookup
                // (llama.cpp `ggml_scale(inpL, sqrtf(n_embd))`; HF `inputs_embeds * hidden_size**0.5`).
                // There is no metadata key for it - it is a hardcoded gemma constant. RMSNorm is
                // scale-invariant, so the attention/FFN paths don't notice the scale; but the RESIDUAL
                // stream carries the token-identity signal, and without the ~62x boost that signal sits
                // at <1% of the (RMS-normed) sublayer outputs - so every position collapses to the same
                // argmax. Gemma-only; other archs add the embedding to the residual unscaled.
                // (Multimodal media embeddings are spliced RAW host-side, so they intentionally bypass this.)
                // (Granite and MiniCPM scale them too, by a number of the file or of their configuration: GgufKindRules.)
                if (rules.EmbeddingScale != 1f)
                {
                    const string embScaleName = "embed_scale";
                    weights[embScaleName] = new[] { rules.EmbeddingScale };
                    graph.Initializers[embScaleName] = new[] { 1 };
                    AddNode(graph, "Mul", new[] { "embed_out", embScaleName }, new[] { "embed_scaled" });
                    prevOutput = "embed_scaled";
                }
                void Norm()
                {
                    if (!rules.EmbeddingNorm) return;
                    AddNode(graph, "RMSNormalization", new[] { prevOutput }, new[] { "embed_normed" }, Attrs("epsilon", RmsEpsilon(model)));
                    prevOutput = "embed_normed";
                }
                if (!pictures) Norm();
                else
                {
                    if (!TakesPictures(model)) throw new NotSupportedException($"{model.Architecture}: pictures are not built for this architecture.");
                    AddNode(graph, "PictureRows", new[] { prevOutput }, new[] { "embed_pictures" });
                    prevOutput = "embed_pictures"; Norm();      // a picture's rows are normed like the tokens' (Muse Glimmer, the one kind with both)
                }
            }
        }

        // ── Qwen4 (qwen4exp) hyper-connections: hc parallel residual streams [1, seq, hc*n_embd] replace every
        //    layer norm and the output norm (Plans/qwen4exp-arch-spec-2026-12-21.md). The wide residual starts as
        //    hc copies of the embedding. Presence-based: blk.0.hc_attn_norm. ──
        bool isHC = FindTensor(model, "blk.0.hc_attn_norm.weight") != null;
        int hcCount = isHC ? (int)model.GetMetadataInt($"{model.Architecture}.hyper_connection.count", 4) : 1;
        float hcEps = RmsEpsilon(model);
        string? pleEmbd = null;
        if (isHC)
        {
            if (acceptInputsEmbeds)
                throw new NotSupportedException("qwen4exp: inputs_embeds entry is not supported yet (the PLE n-gram hash needs the token ids).");
            if (mtp)
            {
                // eh_proj over [enorm(token) ; hnorm(h) of the stream], stream by stream. hnorm is ONE norm over all streams.
                string nx = $"blk.{nLayers}.nextn"; int wide = hcCount * embedDim;
                graph.Inputs.Add(new GraphValueInfo { Name = MtpResidualInput, Shape = new[] { 1, -1, wide } });
                AddNorm(graph, model, weights, $"{nx}.hnorm", MtpResidualInput, "mtp_hnorm", wide, useRMSNorm: true);
                AddNorm(graph, model, weights, $"{nx}.enorm", prevOutput, "mtp_enorm", embedDim, useRMSNorm: true);
                AddNode(graph, "HCExpand", new[] { "mtp_enorm" }, new[] { "mtp_enorm_streams" }, Attrs("hc", (long)hcCount));
                AddNode(graph, "Reshape", new[] { "mtp_enorm_streams" }, new[] { "mtp_e_rows" }, Attrs("shape", new long[] { 1, -1, embedDim }));
                AddNode(graph, "Reshape", new[] { "mtp_hnorm" }, new[] { "mtp_h_rows" }, Attrs("shape", new long[] { 1, -1, embedDim }));
                AddNode(graph, "Concat", new[] { "mtp_e_rows", "mtp_h_rows" }, new[] { "mtp_eh" }, Attrs("axis", -1L));
                AddLinear(graph, model, weights, $"{nx}.eh_proj", "mtp_eh", "mtp_eh_proj", quantizedBytes, transposeOnUpload, lowPBytes);
                AddNode(graph, "Reshape", new[] { "mtp_eh_proj" }, new[] { "mtp_in" }, Attrs("shape", new long[] { 1, -1, wide }));
                prevOutput = "mtp_in";
            }
            else
            {
                AddNode(graph, "HCExpand", new[] { prevOutput }, new[] { "hc_init" }, Attrs("hc", (long)hcCount));
                prevOutput = "hc_init";
            }
            // PLE n-gram hash embeddings: gathered on the host from the token ids (PleEmbedSource), one node for
            // the whole model; the PLE block(s) below read it.
            var pleSrc = mtp ? null : PleEmbedSource.TryCreate(model);
            if (pleSrc != null)
            {
                pleEmbd = "ple_embd";
                AddNode(graph, "PLEEmbed", new[] { "input_ids" }, new[] { pleEmbd }, Attrs("dim", (long)pleSrc.Dim));
            }
        }

        // ── gemma4 E-models (E2B/E4B): per-layer embeddings (PLE). Ported from llama.cpp src/models/gemma4.cpp
        //    (build_inp_per_layer + project_per_layer_inputs), as HF get_per_layer_inputs / project_per_layer_inputs:
        //      tok  = per_layer_token_embd[id] * sqrt(P)                          [seq, L*P]   (host lookup, PLEEmbed)
        //      proj = RMSNorm_P(inpL_scaled @ per_layer_model_proj / sqrt(n_embd)) * per_layer_proj_norm
        //      ple  = (proj + tok) / sqrt(2)                                      layer il reads columns [il*P, (il+1)*P)
        //    llama.cpp folds the 1/sqrt(n_embd) into the norm eps and the 1/sqrt(2) into the norm weight / tok scale;
        //    the explicit scales here are the same maths. Each block then adds (after residual 2, before
        //    layer_output_scale): post_norm(proj(gelu(inp_gate(x)) * ple_il)). ──
        string? gemmaPle = null;
        int plePerLayer = 0;
        bool pleTable = FindTensor(model, "per_layer_token_embd.weight") != null;      // EmbeddingGemma 2 has the projection part alone
        if (!isHC && (arch.StartsWith("gemma4", StringComparison.Ordinal) && pleTable || arch is "gemma-embedding2" or "gemma3n"))
        {
            if (acceptInputsEmbeds)
                throw new NotSupportedException($"{arch}: per-layer embeddings need the token ids; the inputs_embeds entry is not supported yet.");
            plePerLayer = (int)model.GetMetadataInt($"{arch}.embedding_length_per_layer_input", 0);
            if (plePerLayer <= 0) throw new InvalidDataException($"GGUF: {arch}.embedding_length_per_layer_input is {plePerLayer}");
            int pleWidth = plePerLayer * nLayers;
            string Const(string name, float v)
            {
                weights[name] = new[] { v };
                graph.Initializers[name] = new[] { 1 };
                return name;
            }

            // token part (host-side row lookup; the table never becomes resident)
            if (pleTable)
            {
                AddNode(graph, "PLEEmbed", new[] { "input_ids" }, new[] { "ple_tok" }, Attrs("dim", (long)pleWidth));
                AddNode(graph, "Mul", new[] { "ple_tok", Const("ple_tok_scale", MathF.Sqrt(plePerLayer)) }, new[] { "ple_tok_scaled" });
            }

            // projection part, from the sqrt(n_embd)-scaled token embedding (llama.cpp inpL at il == 0)
            AddLinear(graph, model, weights, "per_layer_model_proj", prevOutput, "ple_proj", quantizedBytes, transposeOnUpload, lowPBytes);
            AddNode(graph, "Mul", new[] { "ple_proj", Const("ple_proj_scale", 1f / MathF.Sqrt(embedDim)) }, new[] { "ple_proj_scaled" });
            AddNode(graph, "Reshape", new[] { "ple_proj_scaled" }, new[] { "ple_proj_rows" }, Attrs("shape", new long[] { 1, -1, plePerLayer }));
            AddNorm(graph, model, weights, "per_layer_proj_norm", "ple_proj_rows", "ple_proj_normed", plePerLayer, useRMSNorm: true);
            AddNode(graph, "Reshape", new[] { "ple_proj_normed" }, new[] { "ple_proj_wide" }, Attrs("shape", new long[] { 1, -1, pleWidth }));

            gemmaPle = "ple_proj_wide";
            if (pleTable)
            {
                AddNode(graph, "Add", new[] { "ple_proj_wide", "ple_tok_scaled" }, new[] { "ple_sum" });
                AddNode(graph, "Mul", new[] { "ple_sum", Const("ple_input_scale", 1f / MathF.Sqrt(2f)) }, new[] { "ple_all" });
                gemmaPle = "ple_all";
            }
        }

        // ═══════════════════════════════════════════════════════════
        //  2. Transformer blocks
        // ═══════════════════════════════════════════════════════════
        // gemma4 E-models (E2B/E4B, as gemma3n): the last `shared_kv_layers` blocks keep no K/V of their own (no attn_k/attn_v
        // tensors) and attend over the K/V of an earlier block. Each block's post-norm/RoPE K and V names are recorded here so a
        // sharing block can feed its FusedAttention the source block's tensors (see KvSourceLayer).
        var attnKv = new Dictionary<int, (string K, string V)>(); int blocksFrom = graph.Nodes.Count; string blocksIn = prevOutput;
        var streams = arch == "gemma3n" ? new ResidualStreams(model, graph, weights, embedDim, quantizedBytes, transposeOnUpload, lowPBytes) : null; if (streams != null) prevOutput = streams.Begin(prevOutput);
        // Where only the last position's logits are wanted, the blocks that share their K/V are run for the last position alone: they write nothing a later position reads, so what they make of the others is thrown away.
        // That is 20 of Gemma 4 E2B's 35 blocks and 18 of E4B's 42. The query keeps its place: its RoPE node counts from the end of the source block's keys ("rows of", its fifth input), as the attention does.
        int lastRowFrom = EnableLastRowBlocks && (lastPositionLogits ?? EnableLastPositionLogits) && causal && !residualOutput && pooled == null && !isHC && rules.Loops <= 1 ? FirstSharedLayer(model) : int.MaxValue;
        for (int layer = firstLayer; layer < endLayer; layer++)
        {
            string pfx = $"blk.{layer}";
            if (layer == lastRowFrom)
                foreach (bool table in new[] { false, true })
                {
                    if ((table ? gemmaPle : prevOutput) is not { } all) continue; string last = LastRowSlices[table ? 1 : 0];
                    AddNode(graph, "Slice", new[] { all }, new[] { last }, new Dictionary<string, JsonElement>
                    {
                        ["starts"] = MLJson.ToElement(new long[] { -1 }), ["ends"] = MLJson.ToElement(new long[] { int.MaxValue }), ["axes"] = MLJson.ToElement(new long[] { 1 }), ["steps"] = MLJson.ToElement(new long[] { 1 }),
                    });
                    if (table) gemmaPle = last; else prevOutput = last;
                }
            string layerIn = streams?.Foretell(layer, prevOutput) ?? prevOutput;

            // ── Attention norm (hyper-connection models: the PLE block, then the stream mixer) ──
            string normOut = $"{pfx}_attn_norm";
            // OLMo 2, EXAONE 4: attention and MLP read the residual as it is, and only what they give is normed
            bool normsBehind = !isHC && FindTensor(model, $"{pfx}.attn_norm.weight") == null && FindTensor(model, $"{pfx}.post_attention_norm.weight") != null && FindTensor(model, $"{pfx}.post_ffw_norm.weight") != null;
            string Scaled(string of)          // what a block adds to the residual
            {
                if (rules.ResidualScale == 1f) return of;
                weights["residual_scale"] = new[] { rules.ResidualScale }; graph.Initializers["residual_scale"] = new[] { 1 };
                AddNode(graph, "Mul", new[] { of, "residual_scale" }, new[] { of + "_scaled" }); return of + "_scaled";
            }
            string? hcInjectAttn = null, hcInjectFfn = null;
            if (isHC)
            {
                if (pleEmbd != null && FindTensor(model, $"{pfx}.ple_key.weight") != null)
                    layerIn = AddPle(graph, model, weights, pfx, layer, layerIn, pleEmbd, hcCount, hcEps, quantizedBytes, transposeOnUpload, lowPBytes);
                hcInjectAttn = AddHCMix(graph, model, weights, $"{pfx}.hc_attn", layerIn, normOut, hcCount, hcEps, quantizedBytes, transposeOnUpload, lowPBytes);
            }
            else if (normsBehind) normOut = layerIn;
            else AddNorm(graph, model, weights, $"{pfx}.attn_norm", layerIn, normOut, embedDim, useRMSNorm);

            // ── Mixer selection ── LFM2 interleaves short-conv layers (blk.N.shortconv.*) with attention
            // layers. A short-conv layer replaces the whole attention sublayer with the gated causal
            // short-conv: in_proj -> ShortConv(B*x gated, causal depthwise conv, then C-gated) -> out_proj.
            // Everything else (and LFM2's own attention layers) takes the attention path in the else below.
            string attnResInput;
            var mixer = MixerOf(model, layer);
            if (mixer == LayerMixer.ShortConv)
            {
                string bcx = $"{pfx}_sc_bcx";
                AddLinear(graph, model, weights, $"{pfx}.shortconv.in_proj", normOut, bcx, quantizedBytes, transposeOnUpload, lowPBytes);
                var convW = FindTensor(model, $"{pfx}.shortconv.conv.weight")!;
                if (!weights.ContainsKey(convW.Name)) { ExtractWeight(model, convW, weights); graph.Initializers[convW.Name] = convW.Shape; }
                string convY = $"{pfx}_sc_y";
                // "layer" attr: lets the incremental-decode conv-state cache (ShortConvStateCache) associate
                // this ShortConv with its per-layer conv history. Unused in full-recompute; read only in decode.
                AddNode(graph, "ShortConv", new[] { bcx, convW.Name }, new[] { convY }, Attrs("layer", (long)layer));
                string scOut = $"{pfx}_sc_out";
                AddLinear(graph, model, weights, $"{pfx}.shortconv.out_proj", convY, scOut, quantizedBytes, transposeOnUpload, lowPBytes);
                attnResInput = scOut;
                if (FindTensor(model, $"{pfx}.post_attention_norm.weight") != null && FindTensor(model, $"{pfx}.ffn_norm.weight") != null)       // LFM3
                {
                    AddNorm(graph, model, weights, $"{pfx}.post_attention_norm", scOut, $"{pfx}_post_attn_norm", embedDim, useRMSNorm); attnResInput = $"{pfx}_post_attn_norm";
                }
            }
            else if (HasDeltaByChannel(model, layer)) attnResInput = AddDeltaByChannel(model, graph, weights, layer, normOut, nHeads, embedDim, quantizedBytes, transposeOnUpload, lowPBytes);
            else if (mixer == LayerMixer.GatedDeltaNet)
            {
                // ── Qwen3-Next Gated DeltaNet (linear-attention) mixer ── the 24 non-full-attn layers of arch
                // qwen35. Projections are graph MatMul nodes; the GatedDeltaNet node does conv+SiLU / L2norm /
                // delta-rule scan / gated-RMSNorm. Dims from ssm.* metadata (group_count=num_k_heads,
                // state_size=head dim, inner_size/state_size=num_v_heads).
                int gdnKHeads = (int)model.GetMetadataInt($"{arch}.ssm.group_count", 16);
                int gdnHeadDim = (int)model.GetMetadataInt($"{arch}.ssm.state_size", 128);
                int gdnInner = (int)model.GetMetadataInt($"{arch}.ssm.inner_size", 4096);
                int gdnVHeads = gdnHeadDim > 0 ? gdnInner / gdnHeadDim : 32;

                bool byKeyHead = HasDeltaByKeyHead(model, layer);        // Qwen3-Next: the value heads of a key head stand side by side

                string qkv = $"{pfx}_gdn_qkv", zGate = $"{pfx}_gdn_z", aProj = $"{pfx}_gdn_a", bProj = $"{pfx}_gdn_b";
                // Qwen4 (qwen4exp) merges the projections that read the same input: attn_qkv_gate = rows [qkv | z],
                // ssm_beta_alpha = rows [beta | alpha]. One MatMul each, then a Split on the last axis.
                if (FindTensor(model, $"{pfx}.attn_qkv_gate.weight") != null)
                {
                    string qkvz = $"{pfx}_gdn_qkvz";
                    AddLinear(graph, model, weights, $"{pfx}.attn_qkv_gate", normOut, qkvz, quantizedBytes, transposeOnUpload, lowPBytes);
                    long cDim = 2L * gdnKHeads * gdnHeadDim + (long)gdnVHeads * gdnHeadDim, zDim = (long)gdnVHeads * gdnHeadDim;
                    AddNode(graph, "Split", new[] { qkvz }, new[] { qkv, zGate }, new Dictionary<string, JsonElement>
                    { ["axis"] = MLJson.ToElement(-1L), ["split"] = MLJson.ToElement(new long[] { cDim, zDim }) });
                }
                else if (FindTensor(model, $"{pfx}.ssm_in.weight") != null) AddDeltaInputOfKeyHeads(graph, model, weights, pfx, normOut, qkv, zGate, gdnKHeads, gdnVHeads, gdnHeadDim, quantizedBytes, transposeOnUpload, lowPBytes);
                else
                {
                    AddLinear(graph, model, weights, $"{pfx}.attn_qkv", normOut, qkv, quantizedBytes, transposeOnUpload, lowPBytes);
                    AddLinear(graph, model, weights, $"{pfx}.attn_gate", normOut, zGate, quantizedBytes, transposeOnUpload, lowPBytes);
                }
                if (FindTensor(model, $"{pfx}.ssm_beta_alpha.weight") != null)
                {
                    string ba = $"{pfx}_gdn_ba";
                    AddLinear(graph, model, weights, $"{pfx}.ssm_beta_alpha", normOut, ba, quantizedBytes, transposeOnUpload, lowPBytes);
                    AddNode(graph, "Split", new[] { ba }, new[] { bProj, aProj }, new Dictionary<string, JsonElement>
                    { ["axis"] = MLJson.ToElement(-1L), ["split"] = MLJson.ToElement(new long[] { gdnVHeads, gdnVHeads }) });
                }
                else if (byKeyHead) AddDeltaGatesOfKeyHeads(graph, model, weights, pfx, normOut, aProj, bProj, gdnKHeads, gdnVHeads, quantizedBytes, transposeOnUpload, lowPBytes);
                else
                {
                    AddLinear(graph, model, weights, $"{pfx}.ssm_alpha", normOut, aProj, quantizedBytes, transposeOnUpload, lowPBytes);
                    AddLinear(graph, model, weights, $"{pfx}.ssm_beta", normOut, bProj, quantizedBytes, transposeOnUpload, lowPBytes);
                }

                // Raw F32 side tensors (conv weight + per-head A_log/dt_bias + the gated-norm weight).
                string RawTensor(string name)
                {
                    var t = FindTensor(model, name)!;
                    if (!weights.ContainsKey(t.Name)) { ExtractWeight(model, t, weights); graph.Initializers[t.Name] = t.Shape; }
                    return t.Name;
                }
                string convWName = RawTensor($"{pfx}.ssm_conv1d.weight");
                string ssmAName = RawTensor($"{pfx}.ssm_a");
                string ssmDtName = RawTensor(FindTensor(model, $"{pfx}.ssm_dt.bias") != null ? $"{pfx}.ssm_dt.bias" : $"{pfx}.ssm_dt");
                string ssmNormName = RawTensor($"{pfx}.ssm_norm.weight");

                string gdnOut = $"{pfx}_gdn_out";
                var gdnAttrs = new Dictionary<string, JsonElement>
                {
                    ["num_k_heads"] = MLJson.ToElement((long)gdnKHeads),
                    ["head_k_dim"] = MLJson.ToElement((long)gdnHeadDim),
                    ["num_v_heads"] = MLJson.ToElement((long)gdnVHeads),
                    ["head_v_dim"] = MLJson.ToElement((long)gdnHeadDim),
                    ["side_by_side"] = MLJson.ToElement(byKeyHead ? (long)(gdnVHeads / gdnKHeads) : 1L),
                    ["layer"] = MLJson.ToElement((long)layer),
                    // Qwen4: the output gate is sigmoid(z) (Qwen3-Next: silu(z)).
                    ["gate_sigmoid"] = MLJson.ToElement(arch == "qwen4exp" ? 1L : 0L),
                    ["epsilon"] = MLJson.ToElement(RmsEpsilon(model)),
                };
                AddNode(graph, "GatedDeltaNet",
                    new[] { qkv, zGate, aProj, bProj, convWName, ssmAName, ssmDtName, ssmNormName },
                    new[] { gdnOut }, gdnAttrs);

                string gdnScOut = $"{pfx}_gdn_scout";
                AddLinear(graph, model, weights, $"{pfx}.ssm_out", gdnOut, gdnScOut, quantizedBytes, transposeOnUpload, lowPBytes);
                attnResInput = gdnScOut;
            }
            else if (mixer == LayerMixer.None) attnResInput = "";
            else if (mixer == LayerMixer.Mamba2) attnResInput = AddMamba2(model, graph, weights, layer, normOut, quantizedBytes, transposeOnUpload, lowPBytes);
            else if (HasLatentKeys(model, layer)) attnResInput = AddLatentAttention(model, graph, weights, layer, normOut, nHeads, embedDim, quantizedBytes, transposeOnUpload, lowPBytes);
            else
            {
            // ── Per-layer attention geometry ──
            // head_dim VARIES per layer (gemma4: 256 sliding / 512 global) — NEVER embedDim/nHeads.
            // GetLayerAttnConfig resolves window / rope-base / rotary-dim / KV-heads / head-dim from the
            // GGUF metadata; for llama/mistral/etc it collapses to one global config (head_dim=embedDim/nHeads,
            // base from rope.freq_base, no window). nHeads (query heads) is constant across layers.
            var cfg = GetLayerAttnConfig(model, layer, nHeads, nKVHeads, headDim);
            int hd = cfg.HeadDim;

            // ── Q, K, V projections (raw) ──
            string qOut = $"{pfx}_q", kOut = $"{pfx}_k", vOut = $"{pfx}_v";
            bool oneMatrix = FindTensor(model, $"{pfx}.attn_qkv.weight") != null;       // Phi-3 keeps the three in one, a row's queries first
            if (oneMatrix)
            {
                AddLinear(graph, model, weights, $"{pfx}.attn_qkv", normOut, $"{pfx}_qkv", quantizedBytes, transposeOnUpload, lowPBytes);
                AddNode(graph, "Split", new[] { $"{pfx}_qkv" }, new[] { qOut, kOut, vOut }, new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(-1L), ["split"] = MLJson.ToElement(new long[] { nHeads * hd * (GatesHeads(arch) ? 2 : 1), cfg.NKVHeads * hd, cfg.NKVHeads * hd }) });
            }
            else AddLinear(graph, model, weights, $"{pfx}.attn_q", normOut, qOut, quantizedBytes, transposeOnUpload, lowPBytes);
            // KV sharing (gemma4 E-models): a sharing block computes only its query; its K/V come from the source block below.
            int kvSource = KvSourceLayer(model, layer);
            bool sharesKv = kvSource != layer;
            if (!sharesKv && !oneMatrix)
                AddLinear(graph, model, weights, $"{pfx}.attn_k", normOut, kOut, quantizedBytes, transposeOnUpload, lowPBytes);
            // gemma4 global layers carry no attn_v: V reuses the RAW K projection
            // (llama.cpp `Vcur = wv ? wv·x : Kcur`). All other archs always have attn_v.
            bool hasV = oneMatrix || FindTensor(model, $"{pfx}.attn_v.weight") != null;
            if (hasV && !sharesKv && !oneMatrix)
                AddLinear(graph, model, weights, $"{pfx}.attn_v", normOut, vOut, quantizedBytes, transposeOnUpload, lowPBytes);
            string vSrc = hasV ? vOut : kOut;

            // ── Qwen3-Next (arch qwen35) GATED full-attention: attn_q is DOUBLE-width per head
            //    ([query(hd) | gate(hd)], 2*nHeads*hd). Split off the gate; the query feeds the normal
            //    attention path, and the merged attention output is later × sigmoid(gate) before attn_output
            //    (HF Qwen3NextAttention: attn_output * torch.sigmoid(gate)). numpy-ref verified.
            string qForAttn = qOut;
            string? qwen35GateFlat = null;
            if (GatesHeads(arch))
            {
                string qg4d = $"{pfx}_qg_4d";        // [1,seq,nHeads,2*hd]
                AddNode(graph, "Reshape", new[] { qOut }, new[] { qg4d },
                    Attrs("shape", new long[] { 1, -1, (long)nHeads, 2L * hd }));
                string query4d = $"{pfx}_q_split", gate4d = $"{pfx}_gate_split";
                AddNode(graph, "Split", new[] { qg4d }, new[] { query4d, gate4d },
                    new Dictionary<string, JsonElement>
                    {
                        ["axis"] = MLJson.ToElement(3L),
                        ["split"] = MLJson.ToElement(new long[] { hd, hd }),
                    });
                // Flatten query back to [1,seq,nHeads*hd] (EmitAttnHead reshapes it to [1,-1,heads,hd]).
                qForAttn = $"{pfx}_q_flat";
                AddNode(graph, "Reshape", new[] { query4d }, new[] { qForAttn },
                    Attrs("shape", new long[] { 1, -1, (long)(nHeads * hd) }));
                // Gate flattened head-major to [1,seq,nHeads*hd] to match the merged attention layout.
                qwen35GateFlat = $"{pfx}_gate_flat";
                AddNode(graph, "Reshape", new[] { gate4d }, new[] { qwen35GateFlat },
                    Attrs("shape", new long[] { 1, -1, (long)(nHeads * hd) }));
            }

            // gemma4-style attention is signalled by the QK-norm tensors. When present we ALSO apply the
            // weightless V RMS-norm and (global layers) the rope_freqs NTK factors — all gemma4 behaviors.
            // Absent (llama/mistral/gemma2/...) = standard attention: no QK-norm, no V-norm.
            bool gemmaAttn = FindTensor(model, $"{pfx}.attn_q_norm.weight") != null;
            // Weightless V RMS-norm is a gemma4 (and gemma3n) behavior ONLY — see UsesWeightlessVNorm.
            bool gemmaVNorm = gemmaAttn && UsesWeightlessVNorm(arch);

            // rope_freqs (per-frequency rotary factors): every layer of the llama lineage (llama 3.x's long-context
            // scaling, ggml's llama graph passes them to each layer's rope), the global (full-attention) layers only
            // of gemma4 (NTK / proportional rope) and of LFM3. Shared model-level tensor; extract once, reference per layer.
            // Until 2026-11-02 only the gemma4 case applied them: llama3.1:8b ignored its factors, which changes
            // nothing at short range and changes the answer once positions reach the scaled frequencies.
            string? freqFactors = null;
            if (cfg.IsGlobal || !arch.StartsWith("gemma4", StringComparison.Ordinal) && arch != "lfm3")
            {
                var rf = FindTensor(model, "rope_freqs.weight");
                if (rf != null)
                {
                    if (!weights.ContainsKey(rf.Name)) { ExtractWeight(model, rf, weights); graph.Initializers[rf.Name] = rf.Shape; }
                    freqFactors = rf.Name;
                }
            }
            // Phi-3 has two tables, for contexts up to the original length and for longer ones. The operator takes one: the session's context decides (GraphExecutor), as in llama.cpp.
            string? longFactors = null;
            if (freqFactors == null && FindTensor(model, "rope_factors_short.weight") is { } near && FindTensor(model, "rope_factors_long.weight") is { } far)
            {
                foreach (var table in new[] { near, far }) if (!weights.ContainsKey(table.Name)) { ExtractWeight(model, table, weights); graph.Initializers[table.Name] = table.Shape; }
                freqFactors = near.Name; longFactors = far.Name;
            }
            // rope.scaling (YaRN, linear): the same per-frequency input, and what YaRN multiplies the rotated Q and K with
            var (ropeFactors, ropeMagnitude) = RopeScaling(model, cfg);
            if (ropeFactors != null)
            {
                string name = $"rope_scaling_{(freqFactors != null ? "freqs_" : "")}{cfg.RopeBase:R}_{cfg.RotaryDim}";
                if (!weights.ContainsKey(name))
                {
                    if (freqFactors != null) { var own = weights[freqFactors]; for (int i = 0; i < ropeFactors.Length; i++) ropeFactors[i] *= own[i]; }
                    weights[name] = ropeFactors; graph.Initializers[name] = new[] { ropeFactors.Length };
                }
                freqFactors = name;
            }

            // Q/K/V: reshape → (QK-norm/weightless-norm) → (RoPE) — ALL drop their PRE-attention transpose now
            // (steps 2+3): FusedAttention reads Q/K/V seq-major (seq_major_q/seq_major_kv below), and the decode
            // KV-cache store is seq-major. RoPE still runs on the pre-transpose [1,seq,heads,hd] layout.
            bool turns = rules.Turns(layer, cfg.Window > 0, model.GetMetadataInt($"{model.Architecture}.attention.sliding_window", rules.Window) > 0);
            string qReshaped = EmitAttnHead(graph, model, weights, pfx, "q", qForAttn, nHeads, hd, cfg,
                gemmaAttn ? $"{pfx}.attn_q_norm" : null, freqFactors, doRope: turns, weightlessNorm: false, longFactors: longFactors,
                skipTranspose: true, rowsOf: sharesKv && layer >= lastRowFrom ? attnKv[kvSource].K : null);
            string kReshaped, vReshaped;
            if (sharesKv)
            {
                // The source block already projected, normed and roped this step's K/V (it runs earlier in the
                // same forward), so attend over its tensors as they are.
                if (!attnKv.TryGetValue(kvSource, out var src))
                    throw new InvalidDataException($"blk.{layer} shares K/V with blk.{kvSource}, which has no K/V of its own.");
                (kReshaped, vReshaped) = src;
            }
            else
            {
                kReshaped = EmitAttnHead(graph, model, weights, pfx, "k", kOut, cfg.NKVHeads, hd, cfg,
                    gemmaAttn ? $"{pfx}.attn_k_norm" : null, freqFactors, doRope: turns, weightlessNorm: false, longFactors: longFactors,
                    skipTranspose: true);
                vReshaped = EmitAttnHead(graph, model, weights, pfx, "v", vSrc, cfg.NKVHeads, hd, cfg,
                    qkNormTensor: null, freqFactors: null, doRope: false, weightlessNorm: gemmaVNorm,
                    skipTranspose: true);
                attnKv[layer] = (kReshaped, vReshaped);
            }

            // ── Fused masked attention: softmax(QKᵀ·scale [+ causal/SWA mask]) · V in one dispatch ──
            // (GQA: n_kv_heads < n_heads; window 0 = global, else sliding.)
            // SCALE: gemma4 uses f_attention_scale = 1.0 (NOT 1/sqrt(head_dim)) - verbatim from llama.cpp
            // src/models/gemma4.cpp `load_arch_hparams`: `hparams.f_attention_scale = 1.0f; // Gemma4 uses
            // self.scaling = 1.0 (no pre-attn scaling)`. The QK-norm (attn_q_norm/attn_k_norm RMS) already
            // normalizes Q/K, so the usual 1/sqrt(d) is folded away. Omitting it (letting the op default to
            // 1/sqrt(head_dim) ≈ 0.044 for the 512-d global heads) made scores ~22x too small → softmax went
            // near-uniform → attention averaged all positions → the residual stream collapsed (cross-position
            // cosine → 1.0 by layer ~23) and content prediction degenerated to whitespace. Pass 1.0 explicitly
            // on the gemma4 QK-norm path; other archs keep the 1/sqrt(head_dim) default.
            string attnValues = $"{pfx}_attn_val";
            var faAttrs = new Dictionary<string, JsonElement>
            {
                ["n_heads"] = MLJson.ToElement((long)nHeads),
                ["n_kv_heads"] = MLJson.ToElement((long)cfg.NKVHeads),
                ["head_dim"] = MLJson.ToElement((long)hd),
                ["causal"] = MLJson.ToElement(causal ? 1L : 0L),
                // the window of a model that sees both ways reaches half as far to each side (llama.cpp: LLAMA_SWA_TYPE_SYMMETRIC); the operator counts the token itself
                ["window"] = MLJson.ToElement(causal || cfg.Window <= 0 ? (long)cfg.Window : cfg.Window / 2 + 1L),
                ["kv_offset"] = MLJson.ToElement(0L),
                // layer index: lets the incremental-decode KV-cache (GGUFDecodeKVCache) associate this
                // FusedAttention node with its per-layer K/V buffer. Unused in the default full-recompute
                // forward; read only in decode mode. See Plans/gemma4-kvcache-decode-plan-2026-06-12.md.
                // A KV-sharing block names its SOURCE block: in decode it reads the source's store, which that block has written already in this step ("kv_shared").
                ["layer"] = MLJson.ToElement((long)kvSource),
                // seq_major_out: FusedAttention writes its output directly in seq-major [1,seq,heads,hd] layout
                // (kernel p[11]) so we can DROP the post-attention Transpose[0,2,1,3] below — the merged Reshape
                // then consumes the attention output directly. Universal: the group kernels scatter to the
                // seq-major base, the per-element kernels (WebGL) enumerate idx in seq-major order (own-slot
                // write, no scatter). Eliminates ~28 transpose dispatches+copies/decode-step. (Tuvok 2026-06-23.)
                ["seq_major_out"] = MLJson.ToElement(1L),
                // seq_major_q: Q is fed seq-major (its pre-attention transpose was dropped, step 2) so
                // FusedAttention reads Q with the seq-major base (p[12]). K/V stay heads-major (step 3 pending).
                ["seq_major_q"] = MLJson.ToElement(1L),
                // seq_major_kv: K/V pre-attention transposes dropped (step 3); the decode KV-cache store is seq-major.
                // FusedAttention reads K/V seq-major (p[13]: kvHead offset hd, per-token stride kvHeads*hd).
                ["seq_major_kv"] = MLJson.ToElement(1L),
            };
            if (sharesKv) faAttrs["kv_shared"] = MLJson.ToElement(1L);
            if (pictures && causal && (cfg.Window > 0 || model.Architecture == "gemma3") && PicturesSeeThemselves(model)) faAttrs["whole_pictures"] = MLJson.ToElement(1L);
            if (rules.ScoreCap > 0f) faAttrs["score_cap"] = MLJson.ToElement(rules.ScoreCap);
            if (rules.ScoreScale > 0f) faAttrs["scale"] = MLJson.ToElement(rules.ScoreScale);
            else if (gemmaAttn)
            {
                // gemma4 folds the 1/sqrt(head_dim) into its QK-norm → attention scale 1.0. gemma2/3 instead
                // scale the query by 1/sqrt(query_pre_attn_scalar) (HF default = head_dim) AFTER the QK-norm, so
                // their softmax scale is 1/sqrt(query_pre_attn_scalar), NOT 1.0. Forcing 1.0 on gemma3 makes the
                // scores ~16x too large (head_dim 256 → sqrt 16) → softmax saturates → garbage generation.
                float gemmaScale = arch.StartsWith("gemma4", StringComparison.Ordinal) || arch is "gemma-embedding2" or "gemma3n"
                    ? 1.0f
                    : 1f / MathF.Sqrt(model.GetMetadataFloat($"{model.Architecture}.attention.query_pre_attn_scalar", hd));
                faAttrs["scale"] = MLJson.ToElement(gemmaScale);
            }
            // Q and K are both longer by the magnitude, so every score is by its square. The sinks below are not scores and stay as they are. (Where only a part of a head turns, the RoPE nodes apply it.)
            if (ropeMagnitude != 1f && cfg.RotaryDim == cfg.HeadDim && turns)
                faAttrs["scale"] = MLJson.ToElement((faAttrs.TryGetValue("scale", out var own) ? own.GetSingle() : 1f / MathF.Sqrt(hd)) * ropeMagnitude * ropeMagnitude);
            // Attention sinks (gpt-oss): a per-head learned logit ([n_head]) added to the softmax
            // denominator (0 value contribution). Presence-based 4th input; absent elsewhere.
            // "attn_sinks.weight" in llama.cpp's files, "attn_sinks" in Ollama's.
            var sinksTensor = FindTensor(model, $"{pfx}.attn_sinks.weight") ?? FindTensor(model, $"{pfx}.attn_sinks");
            if (sinksTensor == null && IsGptOss(arch)) throw new InvalidDataException($"{pfx}: gpt-oss without attn_sinks.");
            string[] faInputs;
            if (sinksTensor != null)
            {
                ExtractWeight(model, sinksTensor, weights);
                graph.Initializers[sinksTensor.Name] = sinksTensor.Shape;
                faInputs = new[] { qReshaped, kReshaped, vReshaped, sinksTensor.Name };
            }
            else faInputs = new[] { qReshaped, kReshaped, vReshaped };
            // Sparse attention (Qwen4's QSA): the blocks each position attends to, once its context holds more than it may keep. See BlockSelectOperator.
            var (blockRatio, blockBudget) = SparseBlocks(model, layer);
            if (blockRatio > 0)
            {
                string keyBlocks = $"{pfx}_key_blocks";
                // float projections stay as the file has them, [out][in] in fp32: a decode step multiplies one row, and over the transposed matrix that takes ten times as long
                bool AsStored(string name) => FindTensor(model, $"{pfx}.indexer.{name}.weight")?.Type is GGMLType.F32 or GGMLType.F16 or GGMLType.BF16;
                string Weight(string name, bool projection)
                {
                    var t = FindTensor(model, $"{pfx}.indexer.{name}.weight") ?? throw new InvalidDataException($"{pfx}.indexer.{name}.weight is missing.");
                    if (projection && !AsStored(name)) ExtractWeight(model, t, weights, quantizedBytes, transposeOnUpload, isLinearB: true, lowPBytes: lowPBytes); else ExtractWeight(model, t, weights);
                    graph.Initializers[t.Name] = t.Shape;
                    return t.Name;
                }
                AddNode(graph, "BlockSelect", new[] { normOut, Weight("q_proj", true), Weight("k_proj", true), Weight("q_norm", false), Weight("k_norm", false) }, new[] { keyBlocks }, new Dictionary<string, JsonElement>
                {
                    ["q_as_stored"] = MLJson.ToElement(AsStored("q_proj") ? 1L : 0L), ["k_as_stored"] = MLJson.ToElement(AsStored("k_proj") ? 1L : 0L),
                    ["layer"] = MLJson.ToElement((long)layer), ["ratio"] = MLJson.ToElement((long)blockRatio), ["budget"] = MLJson.ToElement((long)blockBudget),
                    ["heads"] = MLJson.ToElement(model.GetMetadataInt($"{model.Architecture}.attention.indexer.head_count")), ["width"] = MLJson.ToElement(model.GetMetadataInt($"{model.Architecture}.attention.indexer.key_length")),
                    ["epsilon"] = MLJson.ToElement(RmsEpsilon(model)),
                    ["rope_base"] = MLJson.ToElement(cfg.RopeBase), ["rotary_dim"] = MLJson.ToElement((long)cfg.RotaryDim),
                });
                faInputs = new[] { qReshaped, kReshaped, vReshaped, faInputs.Length > 3 ? faInputs[3] : "", keyBlocks };
                faAttrs["key_block_size"] = MLJson.ToElement((long)blockRatio);
            }
            AddNode(graph, "FusedAttention", faInputs, new[] { attnValues }, faAttrs);

            // ── Merge heads: [1, seq, nHeads, hd] → [1, seq, nHeads*hd] ──
            // FusedAttention already wrote seq-major (seq_major_out above), so the old Transpose[0,2,1,3]
            // ([1,heads,seq,hd]→[1,seq,heads,hd]) is GONE — the Reshape (pure relabel, native CopyFrom) consumes
            // the attention output directly. (nHeads*hd, NOT embedDim: gemma4 attn_output input is 16*256=4096
            // sliding / 16*512=8192 global.)
            string attnMerged = $"{pfx}_attn_merged";
            // Spark 2.5: one gate for each head, not one for each of its values
            bool gateOfHead = hd > 1 && FindTensor(model, $"{pfx}.attn_gate.weight") is { Dimensions.Length: 2 } headGate && headGate.Dimensions[1] == nHeads;
            if (gateOfHead)
            {
                AddLinear(graph, model, weights, $"{pfx}.attn_gate", normOut, $"{pfx}_gate_flat", quantizedBytes, transposeOnUpload, lowPBytes); AddNode(graph, "Sigmoid", new[] { $"{pfx}_gate_flat" }, new[] { $"{pfx}_gate_sig" });
                AddNode(graph, "Reshape", new[] { $"{pfx}_gate_sig" }, new[] { $"{pfx}_gate_heads" }, Attrs("shape", new long[] { 1, -1, nHeads, 1 })); AddNode(graph, "Mul", new[] { attnValues, $"{pfx}_gate_heads" }, new[] { $"{pfx}_attn_gated" }); attnValues = $"{pfx}_attn_gated";
            }
            AddNode(graph, "Reshape", new[] { attnValues }, new[] { attnMerged },
                Attrs("shape", new long[] { 1, -1, (long)(nHeads * hd) }));

            // Qwen3-Next gated attention: attn_output_in = merged × sigmoid(gate) (HF: attn_output *
            // torch.sigmoid(gate)). Applied AFTER head-merge, BEFORE the output projection (numpy-ref order).
            if (qwen35GateFlat != null)
            {
                string sigGate = $"{pfx}_gate_sig";
                AddNode(graph, "Sigmoid", new[] { qwen35GateFlat }, new[] { sigGate });
                string gated = $"{pfx}_attn_gated";
                AddNode(graph, "Mul", new[] { attnMerged, sigGate }, new[] { gated });
                attnMerged = gated;
            }

            else if (!gateOfHead && FindTensor(model, $"{pfx}.attn_gate.weight") != null)
            {
                // Muse-Glimmer, K2-Horizon: the gate has a matrix of its own, which reads what the block's queries read
                AddLinear(graph, model, weights, $"{pfx}.attn_gate", normOut, $"{pfx}_gate_flat", quantizedBytes, transposeOnUpload, lowPBytes);
                if (rules.SoftGate)
                {
                    weights["gate_ln2"] = new[] { 0.6931471805599453f }; weights["gate_log2e"] = new[] { 1.4426950408889634f }; graph.Initializers["gate_ln2"] = graph.Initializers["gate_log2e"] = new[] { 1 };
                    AddNode(graph, "Mul", new[] { $"{pfx}_gate_flat", "gate_ln2" }, new[] { $"{pfx}_gate_ln" }); AddNode(graph, "Softplus", new[] { $"{pfx}_gate_ln" }, new[] { $"{pfx}_gate_soft" }); AddNode(graph, "Mul", new[] { $"{pfx}_gate_soft", "gate_log2e" }, new[] { $"{pfx}_gate_sig" });
                }
                else AddNode(graph, "Sigmoid", new[] { $"{pfx}_gate_flat" }, new[] { $"{pfx}_gate_sig" });
                AddNode(graph, "Mul", new[] { attnMerged, $"{pfx}_gate_sig" }, new[] { $"{pfx}_attn_gated" }); attnMerged = $"{pfx}_attn_gated";
            }

            // ── Output projection ── (gpt-oss names it attn_out; llama/gemma/etc. use attn_output)
            string attnOut = $"{pfx}_attn_out";
            string attnOutPrefix = FindTensor(model, $"{pfx}.attn_output.weight") != null ? $"{pfx}.attn_output" : $"{pfx}.attn_out";
            AddLinear(graph, model, weights, attnOutPrefix, attnMerged, attnOut, quantizedBytes, transposeOnUpload, lowPBytes);

            // ── Post-attention norm (gemma 2/3/4 norm-sandwich: normalize the sublayer OUTPUT before the
            //    residual add). ONLY a real sandwich when a SEPARATE ffn_norm also exists (gemma has both).
            //    qwen3-next (qwen35) has post_attention_norm but NO ffn_norm — there post_attention_norm is
            //    the pre-FFN norm (applied to the residual below), NOT an attn-output sandwich. llama/mistral
            //    have neither and are unaffected. ──
            attnResInput = attnOut;
            bool attnOutputSandwich = normsBehind || FindTensor(model, $"{pfx}.post_attention_norm.weight") != null
                                      && FindTensor(model, $"{pfx}.ffn_norm.weight") != null;
            if (attnOutputSandwich)
            {
                string postAttnOut = $"{pfx}_post_attn_norm";
                AddNorm(graph, model, weights, $"{pfx}.post_attention_norm", attnOut, postAttnOut, embedDim, useRMSNorm, rules.PostNormEpsilon);
                attnResInput = postAttnOut;
            }
            if (HasMamba2(model, layer))
            {
                // Falcon-H1: both read the same normed input, and the block adds both to the residual
                AddNode(graph, "Add", new[] { attnResInput, AddMamba2(model, graph, weights, layer, normOut, quantizedBytes, transposeOnUpload, lowPBytes) }, new[] { $"{pfx}_both" }); attnResInput = $"{pfx}_both";
            }
            } // end attention-mixer else (short-conv layers set attnResInput above)

            // ── Residual 1 + FFN norm ──
            // Fuse the residual Add into the following RMSNorm (AddRMSNorm: 2 nodes → 1, residualOut + normedOut)
            // when it's a plain weighted RMSNorm (qwen/llama; gemma's (1+w) fold is baked into the GGUF weights so
            // RMSNorm is uniform). LayerNorm / no-weight archs keep the separate Add + AddNorm. EXCLUDE the gemma
            // 2/3/4 NORM-SANDWICH (post_attention_norm present): there the residual Add consumes the post-attn-norm
            // output, and fusing it would hide that sandwich wiring (the residual-add must stay a visible Add node
            // fed by post_attention_norm) — keep it unfused so the sandwich semantics are explicit + verified.
            if (mixer != LayerMixer.None) attnResInput = Scaled(attnResInput);
            if ((mixer == LayerMixer.Mamba2 || HasOneParts(model) && mixer != LayerMixer.None) && FindTensor(model, $"{pfx}.ffn_down.weight") == null && FindTensor(model, $"{pfx}.ffn_down_exps.weight") == null)
            {
                AddNode(graph, "Add", new[] { layerIn, attnResInput }, new[] { prevOutput = $"block_{layer}_out" }); continue;       // Mamba 2 itself, Nemotron 3: a block is its mixer and nothing else
            }
            string residual1 = $"{pfx}_res1";
            string ffnNormOut = $"{pfx}_ffn_norm";
            // The pre-FFN norm tensor: ffn_norm when present, else post_attention_norm (qwen3-next/qwen35 uses
            // post_attention_norm AS the pre-FFN norm - it has no separate ffn_norm). gemma has BOTH: its
            // post_attention_norm is the attn-output sandwich (applied above) and ffn_norm is the pre-FFN norm.
            bool hasFfnNorm = FindTensor(model, $"{pfx}.ffn_norm.weight") != null;
            string ffnNormPrefix = hasFfnNorm ? $"{pfx}.ffn_norm" : $"{pfx}.post_attention_norm";
            // Keep the residual Add UNFUSED only for the true gemma sandwich (so its wiring stays explicit).
            bool gemmaSandwich = hasFfnNorm && FindTensor(model, $"{pfx}.post_attention_norm.weight") != null;
            var ffnNormW = (useRMSNorm && !gemmaSandwich) ? FindTensor(model, $"{ffnNormPrefix}.weight") : null;
            if (mixer == LayerMixer.None) { residual1 = layerIn; ffnNormOut = normOut; }       // Nemotron 3: a block is its MLP or its experts and nothing else
            else if (isHC)
            {
                // Hyper-connections: add the mixer output back to every stream with its own weight, then mix the
                // streams down again for the FFN.
                AddNode(graph, "HCCombine", new[] { layerIn, attnResInput, hcInjectAttn! }, new[] { residual1 }, Attrs("hc", (long)hcCount));
                hcInjectFfn = AddHCMix(graph, model, weights, $"{pfx}.hc_ffn", residual1, ffnNormOut, hcCount, hcEps, quantizedBytes, transposeOnUpload, lowPBytes);
            }
            else if (normsBehind)
            {
                AddNode(graph, "Add", new[] { layerIn, attnResInput }, new[] { residual1 });
                ffnNormOut = residual1;
            }
            else if (ffnNormW != null)
            {
                if (model.GetTensorElementCount(ffnNormW) != embedDim) throw new InvalidDataException($"GGUF: '{ffnNormW.Name}' has {model.GetTensorElementCount(ffnNormW)} values for {embedDim}");
                ExtractWeight(model, ffnNormW, weights);
                graph.Initializers[ffnNormW.Name] = ffnNormW.Shape;
                float rmsEps = RmsEpsilon(model);
                AddNode(graph, "AddRMSNorm", new[] { layerIn, attnResInput, ffnNormW.Name },
                    new[] { residual1, ffnNormOut }, NormAttrs(rmsEps, rules.NormGroups));
            }
            else
            {
                if (streams != null) streams.Beside(layer, normOut, attnResInput, residual1);
                else AddNode(graph, "Add", new[] { layerIn, attnResInput }, new[] { residual1 });
                AddNorm(graph, model, weights, ffnNormPrefix, residual1, ffnNormOut, embedDim, useRMSNorm);
            }

            // ── FFN: dense gate/up → activation → down, OR a Mixture-of-Experts block when the model carries
            //    a router (ffn_gate_inp, e.g. gpt-oss). ──
            string ffnOut = $"{pfx}_ffn_out";
            if (FindTensor(model, $"{pfx}.ffn_gate_inp.weight") != null)
            {
                bool sharedExpert = FindTensor(model, $"{pfx}.ffn_down_shexp.weight") != null, beside = FindTensor(model, $"{pfx}.pre_ffw_norm_2.weight") != null;
                string moeOut = sharedExpert || beside ? $"{pfx}_moe_out" : ffnOut, moeIn = ffnNormOut, routerIn = "";
                if (beside)
                {
                    // Gemma 4: the experts stand beside a feed forward part that every token takes. Each of the two has its own norm before and behind it, and the router reads what comes from the attention, brought to a
                    // length of one and times a vector of its own.
                    AddNorm(graph, model, weights, $"{pfx}.pre_ffw_norm_2", residual1, moeIn = $"{pfx}_moe_norm", embedDim, useRMSNorm);
                    var own = FindTensor(model, $"{pfx}.ffn_gate_inp.scale") ?? throw new InvalidDataException($"GGUF: {pfx}.ffn_gate_inp.scale is missing");
                    if (model.GetTensorElementCount(own) != embedDim) throw new InvalidDataException($"GGUF: '{own.Name}' has {model.GetTensorElementCount(own)} values for {embedDim}");
                    ExtractWeight(model, own, weights); graph.Initializers[own.Name] = own.Shape;
                    weights["router_scale"] = new[] { 1f / MathF.Sqrt(embedDim) }; graph.Initializers["router_scale"] = new[] { 1 };
                    AddNode(graph, "RMSNormalization", new[] { residual1, own.Name }, new[] { $"{pfx}_router_norm" }, Attrs("epsilon", RmsEpsilon(model)));
                    AddNode(graph, "Mul", new[] { $"{pfx}_router_norm", "router_scale" }, new[] { routerIn = $"{pfx}_router_in" });
                }
                bool narrower = FindTensor(model, $"{pfx}.ffn_latent_down.weight") != null; string moeRows = narrower ? $"{pfx}_moe_latent_out" : moeOut;
                if (narrower)
                {
                    // Nemotron 3 Super: the experts work on narrower rows, the router reads the wide ones
                    if (FindTensor(model, $"{pfx}.ffn_latent_up.weight") == null) throw new InvalidDataException($"GGUF: {pfx}.ffn_latent_up.weight is missing");
                    routerIn = moeIn; AddLinear(graph, model, weights, $"{pfx}.ffn_latent_down", moeIn, moeIn = $"{pfx}_moe_latent", quantizedBytes, transposeOnUpload, lowPBytes);
                }
                AddMoEFFN(graph, model, weights, pfx, moeIn, moeRows, quantizedBytes, transposeOnUpload, routerIn, useSiLU, layer);
                if (narrower) AddLinear(graph, model, weights, $"{pfx}.ffn_latent_up", moeRows, moeOut, quantizedBytes, transposeOnUpload, lowPBytes);
                if (beside)
                {
                    string g = $"{pfx}_gate", u = $"{pfx}_up", a = $"{pfx}_ffn_act", o = $"{pfx}_mlp_out";
                    AddLinear(graph, model, weights, $"{pfx}.ffn_gate", ffnNormOut, g, quantizedBytes, transposeOnUpload, lowPBytes); AddLinear(graph, model, weights, $"{pfx}.ffn_up", ffnNormOut, u, quantizedBytes, transposeOnUpload, lowPBytes);
                    AddNode(graph, "GeGLU", new[] { g, u }, new[] { a }, Attrs("approximate", "tanh")); AddLinear(graph, model, weights, $"{pfx}.ffn_down", a, o, quantizedBytes, transposeOnUpload, lowPBytes);
                    AddNorm(graph, model, weights, $"{pfx}.post_ffw_norm_1", o, o + "_norm", embedDim, useRMSNorm); AddNorm(graph, model, weights, $"{pfx}.post_ffw_norm_2", moeOut, moeOut + "_norm", embedDim, useRMSNorm);
                    AddNode(graph, "Add", new[] { o + "_norm", moeOut + "_norm" }, new[] { ffnOut });
                }
                if (sharedExpert)
                {
                    // Shared expert (Qwen3-Next / Qwen4): a dense SwiGLU FFN every token runs, scaled by its own
                    // gate sigmoid(ffn_gate_inp_shexp . x) (one value per token), added to the routed experts.
                    string shGate = $"{pfx}_shexp_gate", shUp = $"{pfx}_shexp_up", shAct = $"{pfx}_shexp_act", shOut = $"{pfx}_shexp_out";
                    if (!rules.SquaredRelu) AddLinear(graph, model, weights, $"{pfx}.ffn_gate_shexp", ffnNormOut, shGate, quantizedBytes, transposeOnUpload, lowPBytes);
                    AddLinear(graph, model, weights, $"{pfx}.ffn_up_shexp", ffnNormOut, shUp, quantizedBytes, transposeOnUpload, lowPBytes);
                    if (rules.SquaredRelu) { AddNode(graph, "Relu", new[] { shUp }, new[] { shUp + "_relu" }); AddNode(graph, "Mul", new[] { shUp + "_relu", shUp + "_relu" }, new[] { shAct }); }
                    else AddNode(graph, "SwiGLU", new[] { shGate, shUp }, new[] { shAct });
                    AddLinear(graph, model, weights, $"{pfx}.ffn_down_shexp", shAct, shOut, quantizedBytes, transposeOnUpload, lowPBytes);
                    var gw = FindTensor(model, $"{pfx}.ffn_gate_inp_shexp.weight");
                    if (gw == null) AddNode(graph, "Add", new[] { moeOut, shOut }, new[] { ffnOut });          // Granite, Nemotron 3: every token takes all of it
                    else
                    {
                    // 1-D [n_embd] in the file: declared as a [n_embd, 1] MatMul B (same element order).
                    ExtractWeight(model, gw, weights);
                    graph.Initializers[gw.Name] = new[] { embedDim, 1 };
                    string shLogit = $"{pfx}_shexp_logit", shSig = $"{pfx}_shexp_sig", shGated = $"{pfx}_shexp_gated";
                    AddNode(graph, "MatMul", new[] { ffnNormOut, gw.Name }, new[] { shLogit });
                    AddNode(graph, "Sigmoid", new[] { shLogit }, new[] { shSig });
                    AddNode(graph, "Mul", new[] { shOut, shSig }, new[] { shGated });
                    AddNode(graph, "Add", new[] { moeOut, shGated }, new[] { ffnOut });
                    }
                }
            }
            else
            {
                // ── Dense FFN: gate + up → activation → down ──
                // A file without one of them has another MLP (Phi-3 keeps gate and up in one matrix, GPT-2 and Falcon have no gate): refused here, not at the first node that misses its input
                // Phi-3, GLM-4: gate and up in one matrix, the gate's half first
                bool together = FindTensor(model, $"{pfx}.ffn_gate.weight") == null && FindTensor(model, $"{pfx}.ffn_up.weight") is { Dimensions.Length: 2 } both && FindTensor(model, $"{pfx}.ffn_down.weight") is { Dimensions.Length: 2 } narrow
                    && both.Dimensions[1] == 2 * narrow.Dimensions[0];
                foreach (string part in together || rules.SquaredRelu ? new[] { "ffn_up", "ffn_down" } : new[] { "ffn_gate", "ffn_up", "ffn_down" })
                    if (FindTensor(model, $"{pfx}.{part}.weight") == null) throw new NotSupportedException($"{model.Architecture}: {pfx}.{part}.weight is missing; only MLPs with a gate, an up and a down matrix are built.");
                string gateOut = $"{pfx}_gate", upOut = $"{pfx}_up";
                if (together)
                {
                    long half = FindTensor(model, $"{pfx}.ffn_down.weight")!.Dimensions[0]; AddLinear(graph, model, weights, $"{pfx}.ffn_up", ffnNormOut, $"{pfx}_gate_up", quantizedBytes, transposeOnUpload, lowPBytes);
                    AddNode(graph, "Split", new[] { $"{pfx}_gate_up" }, new[] { gateOut, upOut }, new Dictionary<string, JsonElement> { ["axis"] = MLJson.ToElement(-1L), ["split"] = MLJson.ToElement(new long[] { half, half }) });
                }
                else
                {
                    if (!rules.SquaredRelu) AddLinear(graph, model, weights, $"{pfx}.ffn_gate", ffnNormOut, gateOut, quantizedBytes, transposeOnUpload, lowPBytes);
                    AddLinear(graph, model, weights, $"{pfx}.ffn_up", ffnNormOut, upOut, quantizedBytes, transposeOnUpload, lowPBytes);
                }

                if (streams != null) gateOut = streams.Sparse(layer, gateOut);
                string activated;
                if (rules.SquaredRelu)
                {
                    activated = $"{pfx}_ffn_act"; AddNode(graph, "Relu", new[] { upOut }, new[] { $"{pfx}_ffn_relu" }); AddNode(graph, "Mul", new[] { $"{pfx}_ffn_relu", $"{pfx}_ffn_relu" }, new[] { activated });
                }
                else if (useSiLU && !rules.ExactGelu)
                {
                    // Fused SwiGLU: (gate · sigmoid(gate)) · up in ONE kernel — was Sigmoid + Mul + Mul (3
                    // dispatches/layer → 1; 56 fewer dispatches/decode-step, biggest on WebGPU). Bit-identical.
                    activated = $"{pfx}_ffn_act";
                    AddNode(graph, "SwiGLU", new[] { gateOut, upOut }, new[] { activated });
                }
                else
                {
                    // GELU in its tanh form (Gemma's configs: gelu_pytorch_tanh; llama.cpp: LLM_FFN_GELU). The exact form until 2026-12-22: up to 5e-4 off in every value of the gate
                    string geluOut = $"{pfx}_gate_gelu";
                    AddNode(graph, "Gelu", new[] { gateOut }, new[] { geluOut }, Attrs("approximate", rules.ExactGelu ? "none" : "tanh"));
                    activated = $"{pfx}_ffn_act";
                    AddNode(graph, "Mul", new[] { geluOut, upOut }, new[] { activated });
                }

                AddLinear(graph, model, weights, $"{pfx}.ffn_down", activated, ffnOut, quantizedBytes, transposeOnUpload, lowPBytes);
            }

            // ── Post-FFN norm (gemma norm-sandwich), presence-based. ──
            string ffnResInput = ffnOut;
            if (FindTensor(model, $"{pfx}.post_ffw_norm.weight") != null)
            {
                string postFfwOut = $"{pfx}_post_ffw_norm";
                AddNorm(graph, model, weights, $"{pfx}.post_ffw_norm", ffnOut, postFfwOut, embedDim, useRMSNorm, rules.PostNormEpsilon);
                ffnResInput = postFfwOut;
            }

            ffnResInput = Scaled(ffnResInput);
            // ── Residual 2 ──
            string layerOut = $"block_{layer}_out";
            if (isHC) AddNode(graph, "HCCombine", new[] { residual1, ffnResInput, hcInjectFfn! }, new[] { layerOut }, Attrs("hc", (long)hcCount));
            else AddNode(graph, "Add", new[] { residual1, ffnResInput }, new[] { layerOut });

            // ── gemma4 E-model per-layer embedding residual (llama.cpp gemma4.cpp "per-layer embedding"):
            //    cur = cur + post_norm(proj(gelu(inp_gate(cur)) * ple[layer])). After residual 2, BEFORE out_scale. ──
            if (gemmaPle != null)
            {
                string pleOf = streams?.Correct(layer, layerOut) ?? layerOut;
                string pleSlice = $"{pfx}_ple_in", pleGate = $"{pfx}_ple_gate", pleGelu = $"{pfx}_ple_gelu", pleMul = $"{pfx}_ple_mul";
                string pleProj = $"{pfx}_ple_proj", pleNorm = $"{pfx}_ple_norm", pleOut = $"{pfx}_ple_out";
                AddNode(graph, "Slice", new[] { gemmaPle }, new[] { pleSlice },
                    new Dictionary<string, JsonElement>
                    {
                        ["starts"] = MLJson.ToElement(new long[] { (long)layer * plePerLayer }),
                        ["ends"] = MLJson.ToElement(new long[] { (long)(layer + 1) * plePerLayer }),
                        ["axes"] = MLJson.ToElement(new long[] { 2 }),
                        ["steps"] = MLJson.ToElement(new long[] { 1 }),
                    });
                AddLinear(graph, model, weights, $"{pfx}.inp_gate", pleOf, pleGate, quantizedBytes, transposeOnUpload, lowPBytes);
                AddNode(graph, "Gelu", new[] { pleGate }, new[] { pleGelu }, Attrs("approximate", "tanh"));      // as the feed-forward gate
                AddNode(graph, "Mul", new[] { pleGelu, pleSlice }, new[] { pleMul });
                AddLinear(graph, model, weights, $"{pfx}.proj", pleMul, pleProj, quantizedBytes, transposeOnUpload, lowPBytes);
                AddNorm(graph, model, weights, $"{pfx}.post_norm", pleProj, pleNorm, embedDim, useRMSNorm: true);
                if (streams != null) streams.End(layer, pleNorm, pleOut);
                else AddNode(graph, "Add", new[] { layerOut, pleNorm }, new[] { pleOut });
                layerOut = pleOut;
            }

            // ── Per-layer output scalar (gemma4 layer_output_scale) ──
            // llama.cpp: `if (out_scale) cur *= out_scale` — a per-layer [1] scalar multiply on the WHOLE
            // block output, AFTER residual-2 (not an attention/logit scale). Presence-based; absent elsewhere.
            var outScale = FindTensor(model, $"{pfx}.layer_output_scale.weight");
            if (outScale != null)
            {
                ExtractWeight(model, outScale, weights);
                graph.Initializers[outScale.Name] = outScale.Shape; // [1]
                string scaledOut = $"{pfx}_out_scaled";
                AddNode(graph, "Mul", new[] { layerOut, outScale.Name }, new[] { scaledOut });
                prevOutput = scaledOut;
            }
            else
            {
                prevOutput = layerOut;
            }
            if (pictures && layer < InnerPictureLevels(model)) AddNode(graph, "PictureRows", new[] { prevOutput }, new[] { prevOutput = $"{pfx}_pictured" }, Attrs("level", layer + 1L));
        }

        if (streams != null) prevOutput = streams.Join(prevOutput, lastPositionLogits ?? EnableLastPositionLogits);
        // Nanbeige goes through its blocks several times: the same weights, a K/V store of its own for each time, and the final norm in between unless the file says otherwise.
        int blocksTo = graph.Nodes.Count;
        for (int loop = 1; loop < rules.Loops; loop++)
        {
            string input = prevOutput;
            if (rules.LoopNorm) { input = $"loop_{loop}_norm"; AddNorm(graph, model, weights, FinalNorm(model), prevOutput, input, embedDim, useRMSNorm); }
            var made = new HashSet<string>(graph.Nodes.Skip(blocksFrom).Take(blocksTo - blocksFrom).SelectMany(n => n.Outputs)); string Again(string name) => name == blocksIn ? input : made.Contains(name) ? $"{name}@{loop}" : name;
            for (int i = blocksFrom; i < blocksTo; i++)
            {
                var node = graph.Nodes[i]; var attributes = node.Attributes == null ? null : new Dictionary<string, JsonElement>(node.Attributes);
                if (attributes != null && attributes.TryGetValue("layer", out var block)) attributes["layer"] = MLJson.ToElement(block.GetInt64() + loop * nLayers);
                AddNode(graph, node.OpType, node.Inputs.Select(Again).ToArray(), node.Outputs.Select(Again).ToArray(), attributes);
            }
            prevOutput = $"{(loop == 1 ? prevOutput : prevOutput[..prevOutput.LastIndexOf('@')])}@{loop}";
        }

        // ═══════════════════════════════════════════════════════════
        //  3. Final norm
        // ═══════════════════════════════════════════════════════════
        // Last-position-only logits (opt-in): slice the final hidden state [1, seq, n_embd] to its LAST seq
        // position [1, 1, n_embd] BEFORE output_norm, so output_norm + the LM head run at M=1 (a GEMV) instead
        // of M=seq. Only the last token's logits are sampled in generation, so this is waste elimination that
        // scales with prompt length. Slice on axis 1 (seq) with start=-1 → the last row, resolved against the
        // concrete seq dim each shape-recompile (so it is [1,1,n_embd] at any prefill length and a no-op at
        // seq=1 decode). RMSNorm is per-row, so slice-then-norm == norm-then-slice for the kept row.
        if (residualOutput) graph.Outputs.Add(new GraphValueInfo { Name = prevOutput, Shape = new[] { 1, -1, hcCount * embedDim } });
        string headInput = prevOutput;
        if (lastPositionLogits ?? EnableLastPositionLogits)
        {
            AddNode(graph, "Slice", new[] { prevOutput }, new[] { "last_token_hidden" },
                new Dictionary<string, JsonElement>
                {
                    ["starts"] = MLJson.ToElement(new long[] { -1 }),
                    ["ends"] = MLJson.ToElement(new long[] { int.MaxValue }),
                    ["axes"] = MLJson.ToElement(new long[] { 1 }),
                    ["steps"] = MLJson.ToElement(new long[] { 1 }),
                });
            headInput = "last_token_hidden";
        }

        string finalNormOut = "final_norm_out";
        string HeadInput()                  // Granite, MiniCPM: the logits are divided, which is done to what they are made of
        {
            if (rules.LogitDivisor == 1f) return finalNormOut;
            weights["logit_divisor"] = new[] { rules.LogitDivisor }; graph.Initializers["logit_divisor"] = new[] { 1 };
            AddNode(graph, "Div", new[] { finalNormOut, "logit_divisor" }, new[] { "final_norm_divided" }); return "final_norm_divided";
        }
        // Hyper-connection models have no output_norm: the final stream mixer (output_hc_*, no inject rows) is it.
        if (isHC) AddHCMix(graph, model, weights, mtp ? $"blk.{nLayers}.nextn.hc_head" : "output_hc", headInput, finalNormOut, hcCount, hcEps, quantizedBytes, transposeOnUpload, lowPBytes);
        else AddNorm(graph, model, weights, FinalNorm(model), headInput, finalNormOut, embedDim, useRMSNorm);
        if (pooled is { } way)
        {
            AddPooling(graph, model, finalNormOut, embedDim, way.How, way.Normalize, headInput != prevOutput, weights, quantizedBytes, transposeOnUpload, lowPBytes); WarnOfUnused(model, graph);
            return (graph, weights, quantizedBytes, transposeOnUpload, lowPBytes);
        }

        // ═══════════════════════════════════════════════════════════
        //  4. LM head (output projection)
        // ═══════════════════════════════════════════════════════════
        // Gemma 2 and 4 and Muse-Glimmer cap the final logits softly: logits = cap * tanh(logits / cap), with 30 where the file does not say it
        // (Gemma 3 caps only when it does). The LM head then writes a tensor before the cap, which is applied below to produce "logits".
        float logitCap = model.GetMetadataFloat($"{model.Architecture}.final_logit_softcapping", arch is "gemma2" or "gemma3n" or "gemma4" or "muse-glimmer" ? 30f : 0f);
        string lmHead = logitCap > 0f ? "logits_presoftcap" : mtp ? MtpLogits : "logits";
        var outputWeight = FindTensor(model, "output.weight");
        if (outputWeight != null)
        {
            ExtractWeight(model, outputWeight, weights, quantizedBytes, transposeOnUpload, isLinearB: true, lowPBytes: lowPBytes);
            graph.Initializers[outputWeight.Name] = outputWeight.Shape;
            AddNode(graph, "MatMul", new[] { HeadInput(), outputWeight.Name }, new[] { lmHead });
        }
        else if (embedWeight != null)
        {
            // Tied embeddings: the LM head is embed^T. The fused-MatMul orientation
            // contract (B declared [K, N], storage [N rows][K contig]) makes the RAW
            // embedding storage [vocab][n_embd] directly usable as B = [n_embd, vocab]:
            // register the SAME bytes under an alias declared in GGUF ne order. For a
            // quantized table that is zero-copy (the loader dedupes the upload, one
            // compressed buffer serves Gather AND the head). For an F32 table the alias
            // gets a one-time GPU transpose at upload. Either way: no runtime Transpose
            // node, no per-forward work.
            string headName = embedWeight.Name + "#lm_head";
            graph.Initializers[headName] = embedWeight.Shape; // ne order = [n_embd, vocab] = [K, N]
            if (quantizedBytes.TryGetValue(embedWeight.Name, out var qw))
            {
                quantizedBytes[headName] = qw; // same byte[]/stream-offset -> single GPU upload (deduped)
                weights[headName] = Array.Empty<float>(); // presence marker so the upload loop (iterates `weights`) processes the alias
            }
            else if (weights.TryGetValue(embedWeight.Name, out var fw))
            {
                model.AddDeferredAlias(embedWeight.Name, headName);   // streaming build: the deferred read fills the head too
                weights[headName] = fw; // same float[] reference
                transposeOnUpload.Add(headName); // storage [vocab][n_embd] -> declared [n_embd][vocab]
            }
            AddNode(graph, "MatMul", new[] { HeadInput(), headName }, new[] { lmHead });
        }

        // ── Final logit soft-cap (gemma2/gemma4): logits = cap * tanh(logits / cap) ──
        if (logitCap > 0f)
        {
            const string capName = "logit_softcap";
            weights[capName] = new[] { logitCap };
            graph.Initializers[capName] = new[] { 1 };
            AddNode(graph, "Div", new[] { lmHead, capName }, new[] { "logits_div_cap" });
            AddNode(graph, "Tanh", new[] { "logits_div_cap" }, new[] { "logits_tanh" });
            AddNode(graph, "Mul", new[] { "logits_tanh", capName }, new[] { "logits" });
        }

        if (!mtp) WarnOfUnused(model, graph);
        return (graph, weights, quantizedBytes, transposeOnUpload, lowPBytes);
    }

    // ── Helpers ──

    private static GGUFTensorInfo? FindTensor(GGUFModel model, string name)
        => model.FindTensor(name) ?? (name.EndsWith(".ffn_norm.weight", StringComparison.Ordinal) ? model.FindTensor(name[..^".weight".Length]) : null);      // Falcon-H1's files leave the ending out there

    private static void WarnOfUnused(GGUFModel model, ModelGraph graph)
    {
        var unused = UnusedTensors(model, graph);
        if (unused.Count > 0)
            Console.WriteLine($"[GGUF] WARNING: {model.Name} ({model.Architecture}): {unused.Count} tensors of this file are not used, so the output may not be the model's own: {string.Join(", ", unused.Take(6))}{(unused.Count > 6 ? ", ..." : "")}");
    }

    /// <summary>How a block mixes tokens. Only <see cref="Attention"/> blocks keep keys and values between decode steps.</summary>
    public enum LayerMixer
    {
        Attention, ShortConv, GatedDeltaNet, Mamba2,
        /// <summary>None: the block is an MLP, or experts, and nothing else (Nemotron 3).</summary>
        None
    }

    /// <summary>The mixer of block <paramref name="layer"/>, from the tensors it has (LFM2: shortconv.*; Qwen3-Next: attn_qkv;
    /// Qwen4: attn_qkv_gate). The graph builder and <see cref="GetKvCacheGeometry"/> both use it, so they cannot disagree.</summary>
    public static LayerMixer MixerOf(GGUFModel model, int layer)
        => IsDory(model.Architecture) ? DoryNumbers.Of(model).Pattern[layer] switch { 'M' => LayerMixer.GatedDeltaNet, '-' => LayerMixer.None, _ => LayerMixer.Attention }
         : FindTensor(model, $"blk.{layer}.shortconv.in_proj.weight") != null ? LayerMixer.ShortConv
         : FindTensor(model, $"blk.{layer}.attn_qkv.weight") != null && FindTensor(model, $"blk.{layer}.ssm_out.weight") != null || FindTensor(model, $"blk.{layer}.attn_qkv_gate.weight") != null || HasDeltaByKeyHead(model, layer) || HasDeltaByChannel(model, layer) ? LayerMixer.GatedDeltaNet
         : HasMamba2(model, layer) && FindTensor(model, $"blk.{layer}.attn_output.weight") == null ? LayerMixer.Mamba2
         : HasOneParts(model) && FindTensor(model, $"blk.{layer}.attn_output.weight") == null ? LayerMixer.None
         : LayerMixer.Attention;

    /// <summary>
    /// Tensors of the file that <paramref name="graph"/> does not use: a part of the model that is not built, or one that goes by another name. gpt-oss ran without its attention sinks for months because
    /// llama.cpp calls them attn_sinks.weight and Ollama attn_sinks. Not counted: Qwen4's n-gram table (read row by row), the blocks behind the trunk (speculative decoding), and the keys
    /// and values of blocks that take another block's (Gemma 4 E2B and E4B: the files have them, and no engine reads them).
    /// </summary>
    internal static List<string> UnusedTensors(GGUFModel model, ModelGraph graph)
    {
        int blocks = TrunkLayerCount(model);
        int BlockOf(string name) => name.StartsWith("blk.", StringComparison.Ordinal) && int.TryParse(name.AsSpan(4, Math.Max(0, name.IndexOf('.', 4) - 4)), out int block) ? block : -1;
        bool BehindTheTrunk(string name) => BlockOf(name) >= blocks;
        bool OfASharedBlock(string name) => name.Contains(".attn_k", StringComparison.Ordinal) || name.Contains(".attn_v", StringComparison.Ordinal) ? BlockOf(name) is >= 0 and var b && b < blocks && KvSourceLayer(model, b) != b : false;
        bool table = graph.Nodes.Any(n => n.OpType == "PLEEmbed");
        return model.Tensors.Select(t => t.Name).Where(n => !graph.Initializers.ContainsKey(n) && graph.Once?.Initializers.ContainsKey(n) != true && !BehindTheTrunk(n) && !OfASharedBlock(n) && !(table && n == "per_layer_token_embd.weight")).ToList();
    }

    /// <summary>The blocks the text graph runs. A file counts its blocks for speculative decoding (blk.N + blk.N.nextn.*, MTP) in block_count, whatever its kind: the trunk is block_count - nextn_predict_layers
    /// (llama.cpp: hparams.n_layer()). Until 2026-12-25 only Qwen4's were taken off, so a Qwen3.5 with such a block ran it as one of its own.</summary>
    public static int TrunkLayerCount(GGUFModel model)
    {
        int all = GGUFModel.LayersOf(model.BlockCount); long behind = model.GetMetadataInt($"{model.Architecture}.nextn_predict_layers", 0);
        return behind >= 0 && behind <= all ? all - (int)behind : throw new InvalidDataException($"GGUF: {behind} blocks for speculative decoding of {all}");
    }

    /// <summary>The sparse attention of block <paramref name="layer"/>: positions a block and blocks kept, or (0, 0) when the block attends everything.</summary>
    internal static (int Ratio, int Budget) SparseBlocks(GGUFModel model, int layer)
    {
        long topK = model.GetMetadataInt($"{model.Architecture}.attention.indexer.top_k");
        if (topK <= 0 || !model.Metadata.TryGetValue($"{model.Architecture}.attention.compress_ratios", out var v) || v is not Array ratios || layer >= ratios.Length) return (0, 0);
        int ratio = Convert.ToInt32(ratios.GetValue(layer));
        return ratio > 1 && FindTensor(model, $"blk.{layer}.indexer.k_proj.weight") != null ? (ratio, (int)(topK / ratio)) : (0, 0);
    }

    /// <summary>
    /// The longest context, in tokens, for which the graph built here attends to what the model attends to; <see cref="int.MaxValue"/> when that is every context: a model without sparse
    /// attention, or one whose selection is built (<see cref="SparseBlocks"/>). Qwen4 scores blocks of compress_ratio positions and keeps the best indexer.top_k / compress_ratio of them plus the incomplete tail, so up
    /// to that many complete blocks nothing is dropped (2,051 tokens at top_k 2048, ratio 4). Other sparse attentions (an indexer.top_k without block keys) are not built: past this length their output differs from the model's.
    /// </summary>
    public static int DenseAttentionLimit(GGUFModel model)
    {
        long topK = model.GetMetadataInt($"{model.Architecture}.attention.indexer.top_k");
        if (topK <= 0) return int.MaxValue;
        bool built = true;
        for (int l = 0; l < TrunkLayerCount(model); l++) if (MixerOf(model, l) == LayerMixer.Attention && SparseBlocks(model, l).Ratio == 0) built = false;
        if (built) return int.MaxValue;
        long ratio = 1;
        if (model.Metadata.TryGetValue($"{model.Architecture}.attention.compress_ratios", out var v) && v is Array ratios)
            foreach (var r in ratios) ratio = Math.Max(ratio, Convert.ToInt64(r));
        return (int)Math.Min(int.MaxValue, (topK / ratio + 1) * ratio - 1);
    }

    /// <summary>
    /// The per-block K/V geometry a <see cref="Kernels.GGUFDecodeKVCache"/> for this model needs: one entry per trunk block, 0 heads for
    /// a block that keeps no K/V (short conv, Gated DeltaNet), so the cache allocates nothing for it. In Qwen4 that is 30 of 40 blocks:
    /// 8 MB each at 4096 tokens (bf16), which a 12 GB card needs for its experts.
    /// </summary>
    public static (int[] KvHeads, int[] HeadDims) GetKvCacheGeometry(GGUFModel model)
    {
        if (IsInkling(model.Architecture)) return InklingKvGeometry(model);
        if (IsDory(model.Architecture)) return DoryKvGeometry(model);
        var once = KvGeometry(model, 0, TrunkLayerCount(model)); int loops = GgufKindRules.Of(model).Loops; if (loops == 1) return once;
        return (Enumerable.Repeat(once.KvHeads, loops).SelectMany(h => h).ToArray(), Enumerable.Repeat(once.HeadDims, loops).SelectMany(d => d).ToArray());
    }

    /// <summary>The same for the MTP block's own store: the trunk's blocks keep nothing in it.</summary>
    internal static (int[] KvHeads, int[] HeadDims) GetMtpKvGeometry(GGUFModel model) => KvGeometry(model, TrunkLayerCount(model), TrunkLayerCount(model) + 1);

    private static (int[] KvHeads, int[] HeadDims) KvGeometry(GGUFModel model, int first, int nLayers)
    {
        int nHeads = QueryHeads(model);
        int defaultNKV = (int)model.AttentionHeadCountKV; if (defaultNKV == 0) defaultNKV = nHeads;
        int defaultHeadDim = nHeads > 0 ? (int)model.EmbeddingLength / nHeads : 0;
        var kvHeads = new int[nLayers]; var headDims = new int[nLayers];
        for (int layer = 0; layer < nLayers; layer++)
        {
            var cfg = GetLayerAttnConfig(model, layer, nHeads, defaultNKV, defaultHeadDim);
            headDims[layer] = cfg.HeadDim;
            // A KV-sharing block (gemma4 E-models) reads its source block's store and keeps none of its own.
            kvHeads[layer] = layer >= first && MixerOf(model, layer) == LayerMixer.Attention && KvSourceLayer(model, layer) == layer ? cfg.NKVHeads : 0;
        }
        return (kvHeads, headDims);
    }

    /// <summary>A/B and tests: false = every block runs for every position of a prompt (env GGUF_LAST_ROW_BLOCKS=0). Read when a graph is built.</summary>
    internal static bool EnableLastRowBlocks = Environment.GetEnvironmentVariable("GGUF_LAST_ROW_BLOCKS") != "0";

    /// <summary>What the slices are called that leave a prompt's last position: before the blocks that share their K/V (the hidden rows; the per-layer inputs), and before the head. A graph that wants every row's logits goes without them.</summary>
    internal static readonly string[] LastRowSlices = { "hidden_of_last_row", "ple_of_last_row", "last_token_hidden" };

    /// <summary>The first of the blocks at the end that all read another block's K/V, or int.MaxValue: no such blocks.</summary>
    internal static int FirstSharedLayer(GGUFModel model)
    {
        int first = TrunkLayerCount(model); while (first > 0 && KvSourceLayer(model, first - 1) != first - 1) first--;
        return first == TrunkLayerCount(model) ? int.MaxValue : first;
    }

    /// <summary>
    /// The block whose K/V block <paramref name="layer"/> attends over: itself, except in the gemma4 E-models (E2B/E4B, like
    /// gemma3n), whose last <c>attention.shared_kv_layers</c> blocks carry no attn_k/attn_v and reuse the K/V of the LAST
    /// non-sharing block of the same kind (sliding-window or global). E2B: 35 blocks, 20 shared → blocks 15..34 read block 13
    /// (sliding) or 14 (global). llama.cpp: gemma3n `n_layer_kv_from_start`, "reuse KV cache of the last layer of the same type".
    /// </summary>
    public static int KvSourceLayer(GGUFModel model, int layer)
    {
        int shared = (int)model.GetMetadataInt($"{model.Architecture}.attention.shared_kv_layers", 0);
        if (shared <= 0) return layer;
        int nLayers = TrunkLayerCount(model), firstShared = nLayers - shared;
        if (layer < firstShared || firstShared <= 0) return layer;
        int nHeads = (int)model.AttentionHeadCount;
        int nKv = (int)model.AttentionHeadCountKV; if (nKv == 0) nKv = nHeads;
        int hd = nHeads > 0 ? (int)model.EmbeddingLength / nHeads : 0;
        bool global = GetLayerAttnConfig(model, layer, nHeads, nKv, hd).IsGlobal;
        for (int src = firstShared - 1; src >= 0; src--)
            if (GetLayerAttnConfig(model, src, nHeads, nKv, hd).IsGlobal == global) return src;
        return layer;
    }

    /// <summary>Per-layer attention configuration for archs with interleaved sliding-window/global
    /// attention (gemma3/gemma4). Each field is the value the RoPE + FusedAttention node attributes use.</summary>
    public readonly record struct LayerAttnConfig(
        bool IsGlobal, int Window, float RopeBase, int RotaryDim, int NKVHeads, int HeadDim);

    /// <summary>
    /// Resolve a layer's attention config from the GGUF metadata. `sliding_window_pattern[L]`==true means a
    /// windowed (SWA) layer; ==false (or no pattern) means full/global attention. SWA layers use the *_swa
    /// metadata (window, freq_base_swa, key_length_swa, dimension_count_swa); global layers use the full
    /// values. `head_count_kv` is per-layer (an array) for gemma4 (8 sliding / 1 global) with a scalar fallback.
    /// </summary>
    public static LayerAttnConfig GetLayerAttnConfig(GGUFModel model, int layer, int nHeads, int defaultNKV, int defaultHeadDim)
    {
        if (HasLatentKeys(model, layer)) return LatentConfig(model, layer);
        string a = model.Architecture; if (HasDeltaByChannel(model, layer)) return new LayerAttnConfig(true, 0, model.GetMetadataFloat($"{a}.rope.freq_base", 10000f), 0, nHeads, DeltaChannels(model));      // no keys and values to keep
        object? OfLayer(string k) => model.Metadata.TryGetValue(k, out var v) && v is Array all && layer < all.Length ? all.GetValue(layer) : null;       // a list with an entry for each layer

        var rules = GgufKindRules.Of(model); int slidingWindow = rules.NoWindows ? 0 : (int)model.GetMetadataInt($"{a}.attention.sliding_window", rules.Window);

        // Which blocks have the window, in order of priority: a list with an entry for each (gemma4), the period (newer conversions), the kind's own period, which the file does not hold (llama.cpp: set_swa_pattern).
        // gemma3:270m's file has neither a pattern nor rope.freq_base_swa.
        var windowed = OfLayer($"{a}.attention.sliding_window_pattern");
        int swaPeriod = (int)model.GetMetadataInt($"{a}.attention.sliding_window_pattern", 0);
        if (swaPeriod <= 0 && slidingWindow > 0) swaPeriod = rules.WindowPeriod;

        bool isGlobal;
        if (windowed != null) isGlobal = !Convert.ToBoolean(windowed);
        else if (swaPeriod > 0) isGlobal = (layer % swaPeriod) == (swaPeriod - 1); // every Nth layer global
        else isGlobal = true;

        int nkv = OfLayer($"{a}.attention.head_count_kv") is { } kv ? Convert.ToInt32(kv)
                : (int)model.GetMetadataInt($"{a}.attention.head_count_kv", defaultNKV);
        if (nkv <= 0) nkv = defaultNKV;

        int window = isGlobal ? 0 : slidingWindow;

        float baseFull = model.GetMetadataFloat($"{a}.rope.freq_base", 10000f);
        // Gemma 3's windowed blocks turn by a base of their own, 10000 where the file has none (llama.cpp: rope_freq_base_train_swa). With the global 1e6 instead, 5 of 6 blocks attend wrongly.
        float swaBaseDefault = rules.WindowRopeBase > 0f ? rules.WindowRopeBase : baseFull;
        float ropeBase = isGlobal ? baseFull : model.GetMetadataFloat($"{a}.rope.freq_base_swa", swaBaseDefault);

        // Resolve the REAL head_dim first (key_length), then default the rope dimension to IT — not to
        // embedDim/nHeads. gpt-oss heads don't tile the embedding (64 heads x 64 != 2880), so the caller's
        // defaultHeadDim = embedDim/nHeads = 45 is wrong; key_length = 64 is the truth. With no explicit
        // rope.dimension_count, rotary = full head_dim (llama.cpp openai-moe n_rot = key_length).
        int klFull = (int)model.GetMetadataInt($"{a}.attention.key_length", defaultHeadDim);
        int headDim = isGlobal ? klFull : (int)model.GetMetadataInt($"{a}.attention.key_length_swa", klFull);
        if (headDim <= 0) headDim = defaultHeadDim;

        int dimFull = (int)model.GetMetadataInt($"{a}.rope.dimension_count", headDim);
        int rotaryDim = isGlobal ? dimFull : (int)model.GetMetadataInt($"{a}.rope.dimension_count_swa", dimFull);
        if (rotaryDim <= 0) rotaryDim = headDim;

        // caches are made and kernels run by these numbers, and the tensors are what there is
        long keys = (long)nkv * headDim, queries = (long)nHeads * headDim;
        long? Rows(string of) => model.FindTensor($"blk.{layer}.attn_{of}.weight") is { Dimensions.Length: > 0 } t ? t.Dimensions.Skip(1).Aggregate(1L, (n, d) => n * d) : null;
        if (rotaryDim > headDim || queries <= 0 || Math.Max(keys, queries) > 1 << 20 || Rows("k") is { } k && k != keys || Rows("v") is { } v && v != keys
            || Rows("q") is { } q && q != queries * (GatesHeads(a) ? 2 : 1))            // two: the query and its gate
            throw new InvalidDataException($"GGUF: layer {layer} does not have the {nHeads} heads ({nkv} for keys and values) of {headDim} values, {rotaryDim} of them turned, that the file claims");
        return new LayerAttnConfig(isGlobal, window, ropeBase, rotaryDim, nkv, headDim);
    }

    /// <summary>gpt-oss under both names its files use: "gpt-oss" (llama.cpp's converter) and "gptoss" (Ollama's).</summary>
    public static bool IsGptOss(string arch) => arch.Equals("gpt-oss", StringComparison.OrdinalIgnoreCase) || arch.Equals("gptoss", StringComparison.OrdinalIgnoreCase);

    /// <summary>A/B: YaRN with its frequency range rounded to whole numbers (env GGUF_YARN_TRUNCATE 0/1), instead of what the model says. llama.cpp always rounds: 1 for a comparison of gpt-oss with it.</summary>
    internal static bool? YarnTruncate = Environment.GetEnvironmentVariable("GGUF_YARN_TRUNCATE") is { Length: > 0 } t ? t != "0" : null;

    /// <summary>
    /// The file's rope.scaling for a layer: rotary_dim/2 factors that divide the angles (the RoPE node's freq_factors, null = none) and the factor on the rotated values.
    /// "linear": every frequency divided by the factor. "yarn" (Peng et al. 2023; the formulas as in ggml's rope and openai/gpt-oss' torch/model.py): the slow frequencies divided by it, the
    /// fast ones left alone, a ramp between them, and the rotated values multiplied with 0.1 ln(factor) + 1. It holds from the first token on, not only past the original context length.
    /// The range of the ramp is rounded to whole numbers except for gpt-oss, whose config.json says "truncate": false; a GGUF file has no key for it.
    /// Gemma 3's and OLMo 2's windowed layers are not scaled, those of the others are.
    /// </summary>
    public static (float[]? Factors, float Magnitude) RopeScaling(GGUFModel model, in LayerAttnConfig cfg)
    {
        string a = model.Architecture;
        string? type = model.GetMetadataString($"{a}.rope.scaling.type") ?? (IsGptOss(a) ? "yarn" : null);   // Ollama's gpt-oss files have the factor only
        float factor = model.GetMetadataFloat($"{a}.rope.scaling.factor", model.GetMetadataFloat($"{a}.rope.scale_linear", 0f));
        float given = model.GetMetadataFloat($"{a}.rope.scaling.attn_factor", 1f); if (given == 0f) given = 1f;      // on what is turned, whatever the type; Phi-3's files have nothing but it
        if (type is not ("yarn" or "linear") || factor <= 0f || factor == 1f || !(cfg.IsGlobal || GgufKindRules.Of(model).WindowsScaled)) return (null, given);
        int half = cfg.RotaryDim / 2;
        var factors = new float[half];
        if (type == "linear") { Array.Fill(factors, factor); return (factors, given); }

        double context = model.GetMetadataInt($"{a}.rope.scaling.original_context_length", model.GetMetadataInt($"{a}.context_length", 0));
        if (context <= 0 && IsGptOss(a)) context = 4096;
        if (context <= 0) throw new InvalidDataException($"{a}: YaRN without rope.scaling.original_context_length.");
        double span = cfg.RotaryDim / (2 * Math.Log(cfg.RopeBase));
        double Turns(double n) => span * Math.Log(context / (n * 2 * Math.PI));   // the frequency that turns n times within the original context
        double low = Turns(model.GetMetadataFloat($"{a}.rope.scaling.yarn_beta_fast", 32f)), high = Turns(model.GetMetadataFloat($"{a}.rope.scaling.yarn_beta_slow", 1f));
        if (YarnTruncate ?? !IsGptOss(a)) { low = Math.Floor(low); high = Math.Ceiling(high); }
        low = Math.Max(0, low); high = Math.Min(cfg.RotaryDim - 1, high);
        double ext = model.GetMetadataFloat($"{a}.rope.scaling.yarn_ext_factor", 1f);
        for (int i = 0; i < half; i++)
        {
            double keep = (1 - Math.Clamp((i - low) / Math.Max(0.001, high - low), 0, 1)) * ext;
            factors[i] = (float)(1 / ((1 - keep) / factor + keep));
        }
        double Magnitude(double m) => factor <= 1f ? 1 : 0.1 * m * Math.Log(factor) + 1;
        double all = model.GetMetadataFloat($"{a}.rope.scaling.yarn_log_multiplier", 0f);
        if (all != 0 && a == "deepseek2") return (factors, given);         // in the scores' factor instead: LatentScale
        return (factors, (float)((ext == 0 ? 1 : Magnitude(1) / (all != 0 ? Magnitude(all) : 1)) * given));
    }

    /// <summary>
    /// RoPE pairing convention per architecture, mirroring llama.cpp's
    /// <c>llama_model_rope_type</c> (src/llama-model.cpp). Two styles exist and are NOT
    /// interchangeable - the GGUF conversion bakes the matching layout into the q/k weights:
    /// <list type="bullet">
    /// <item>NORM ("normal" RoPE, GPT-J style): rotates CONSECUTIVE head-dim pairs (2i, 2i+1).
    ///   The LLaMA lineage. <c>convert_hf_to_gguf.py</c> PERMUTES wq/wk at conversion so this
    ///   consecutive-pair rotation reproduces HF's split-half result. → <c>interleaved = 1</c>.</item>
    /// <item>NeoX style: rotates SPLIT-HALF pairs (i, i + rot/2). qwen/qwen2/gemma/falcon/phi/
    ///   gpt-oss. Weights are NOT permuted. → <c>interleaved = 0</c> (the kernel default).</item>
    /// </list>
    /// Applying NeoX to a NORM (permuted) model scrambles every q/k channel → degenerate logits
    /// (the smollm2:360m / llama-arch repetition-loop bug). Returns true for the NORM family.
    /// </summary>
    public static bool UsesNormRope(string arch) => arch switch
    {
        // llama.cpp LLAMA_ROPE_TYPE_NORM group ("operating on pairs of consecutive head values")
        "llama" or "llama4" or "llama-embed" or "llada" or "mistral" or "mistral3" or "mistral4" or "deci" or "baichuan" or "internlm2" or "minicpm" or "xverse" or "olmo" or "cohere" or "cohere2" or "command-r" or "arctic"
            or "deepseek" or "deepseek2" or "bailingmoe3" or "chatglm" or "glm4" or "plm" or "chameleon" or "bailingmoe" or "granite" or "granitemoe" or "granitehybrid" or "smollm3" or "arcee" or "ernie4_5" or "ernie4_5-moe" or "nanbeige" or "muse-glimmer" => true,
        // Everything else we build (qwen, qwen2, gemma*, gptoss, ...) is NeoX / split-half.
        _ => false,
    };

    /// <summary>
    /// Whether the architecture applies a WEIGHTLESS RMS-norm to V (Vcur) before attention. This is a
    /// gemma4 / gemma3n behavior ONLY (llama.cpp src/models/gemma4.cpp `Vcur = ggml_rms_norm(Vcur, eps)`).
    /// Standard Gemma 3 (gemma3.cpp) normalizes Q and K but leaves V RAW ("Vcur proceeds directly to
    /// attention"). Applying it to gemma3 corrupted the attended values → factual retrieval collapsed
    /// (rank-143 "Paris", fluent-but-wrong) while the FFN kept fluency. Gemma2 also has no V-norm.
    /// MUST be gated on arch, NOT on "has QK-norm" (gemma3 AND gemma4 both carry attn_q_norm/attn_k_norm).
    /// </summary>
    public static bool UsesWeightlessVNorm(string arch) =>
        arch.StartsWith("gemma4", StringComparison.Ordinal) || arch is "gemma3n" or "gemma-embedding2";

    /// <summary>
    /// Extract one tensor for GPU loading. ROLE-AWARE routing - the consumer determines
    /// what a correct representation is:
    /// - Quantized + fused-supported (Q4_0/Q8_0/Q4_K/Q6_K) + a consumer with a fused
    ///   kernel (MatMul B, Gather table): RAW BYTES + GGMLType. The tensor stays
    ///   compressed in GPU memory; the fused kernels decode blocks in-register.
    /// - Quantized otherwise: THROW. There is deliberately NO CPU-dequant fallback -
    ///   a multi-hundred-MB CPU pass is unacceptable in interpreted Blazor WASM, and a
    ///   silent F32 expansion blows VRAM. Honest failure until a kernel exists.
    /// - F32/F16: dequantized floats. Linear-B tensors are marked for a one-time GPU
    ///   transpose at upload: GGUF storage is [N rows][K contig] (ne = [K, N]) but the
    ///   declared ONNX MatMul B is [K, N] row-major. (The fused quantized path needs no
    ///   transpose - its kernels read the [N][K] storage directly; that IS the contract.)
    /// </summary>
    private static void ExtractWeight(GGUFModel model, GGUFTensorInfo tensor,
        Dictionary<string, float[]> weights,
        Dictionary<string, GGUFQuantizedWeight>? quantizedBytes = null,
        HashSet<string>? transposeOnUpload = null,
        bool isLinearB = false,
        Dictionary<string, GGUFLowPWeight>? lowPBytes = null,
        bool gatherTable = false)
    {
        // An F16 / BF16 GATHER TABLE (token_embd) takes the raw channel like a quantized one: two bytes a value on the device, rows decoded by
        // FusedDequantGather, and the tied LM head reads the same buffer through FusedDequantMatMul (which multiplies F16 / BF16 rows). Until
        // 2026-11-29 it was widened to a host float[] (smollm2-360m: 94 MB of F16 -> 189 MB of float[]) and uploaded as f32 (audit V1, part 2).
        if (gatherTable && quantizedBytes != null && tensor.Type is GGMLType.F16 or GGMLType.BF16 && tensor.Dimensions.Length == 2)
        {
            long byteSize = GGMLTypes.TypeSize(tensor.Type, model.GetTensorElementCount(tensor));
            if (byteSize > int.MaxValue)
                throw new NotSupportedException($"GGUF tensor '{tensor.Name}' is {byteSize} bytes (> 2 GB) — single-tensor streaming upload not supported.");
            quantizedBytes[tensor.Name] = model.SourceStream != null
                ? new GGUFQuantizedWeight(Array.Empty<byte>(), tensor.Type, model.GetTensorDataOffset(tensor), (int)byteSize)
                : new GGUFQuantizedWeight(model.GetTensorRawBytes(tensor) ?? throw new InvalidDataException(
                    $"GGUF tensor '{tensor.Name}' ({tensor.Type}): raw data out of bounds."), tensor.Type);
            weights[tensor.Name] = Array.Empty<float>(); // presence marker; loader creates a ShapeOnly tensor
            return;
        }
        if (GGUFModel.IsQuantized(tensor.Type))
        {
            if (quantizedBytes != null && Kernels.FusedDequantMatMul.Supports(tensor.Type))
            {
                if (model.SourceStream != null)
                {
                    // Streaming load: record the file offset/size — the bytes stay on disk until the upload
                    // loop streams them straight to a GPU byte buffer (never materialized; a 7 GB model has no
                    // single byte[]). The embedding (Q6_K, ~787 MB) fits int; assert so a future giant tensor
                    // fails loudly rather than silently truncating.
                    long absOffset = model.GetTensorDataOffset(tensor);
                    long byteSize = GGMLTypes.TypeSize(tensor.Type, model.GetTensorElementCount(tensor));
                    if (byteSize > int.MaxValue)
                        throw new NotSupportedException(
                            $"GGUF tensor '{tensor.Name}' is {byteSize} bytes (> 2 GB) — single-tensor streaming upload not supported.");
                    quantizedBytes[tensor.Name] = new GGUFQuantizedWeight(Array.Empty<byte>(), tensor.Type, absOffset, (int)byteSize);
                }
                else
                {
                    var rawBytes = model.GetTensorRawBytes(tensor)
                        ?? throw new InvalidDataException(
                            $"GGUF tensor '{tensor.Name}' ({tensor.Type}): raw data out of bounds.");
                    quantizedBytes[tensor.Name] = new GGUFQuantizedWeight(rawBytes, tensor.Type);
                }
                weights[tensor.Name] = Array.Empty<float>(); // presence marker; loader creates a ShapeOnly tensor
                return;
            }
            throw new NotSupportedException(
                $"GGUF tensor '{tensor.Name}' uses {tensor.Type}" +
                (quantizedBytes == null
                    ? " in a role with no fused dequant kernel (norm/bias)."
                    : ", which has no fused GPU dequant kernel yet (supported: Q4_0 to Q8_0, Q2_K to Q6_K, IQ1_S to IQ4_XS, TQ1_0, TQ2_0, PTQ1_0, Q1_0, Q2_0, MXFP4, NVFP4, F8_E4M3).") +
                " CPU dequantization is deliberately not performed (heavy CPU passes are " +
                "unacceptable in the browser). Re-quantize the model or request a kernel for this type.");
        }

        // Native low-precision LINEAR weight: keep BF16/F16 elements packed and decode in-register at the
        // MAC (MatMulLowPWeight<T>) instead of upcasting to f32 at load - halves the weight's VRAM +
        // upload bandwidth (no-needless-conversion, the same discipline as the quantized channel). Only
        // 2-D linear-B weights take this path (the MatMul B path has a native low-p kernel); norms, biases
        // and the embedding/Gather table stay f32 (tiny, or no native kernel). Transpose is done natively
        // in the element dtype at upload (GGUF [N][K] storage -> declared MatMul B [K, N]).
        if (lowPBytes != null && isLinearB && tensor.Dimensions.Length == 2
            && NativeLowPDType(tensor.Type) is TensorDataType lowPType)
        {
            long elements = model.GetTensorElementCount(tensor);
            if (model.SourceStream != null)
            {
                long absOffset = model.GetTensorDataOffset(tensor);
                long byteSize = GGMLTypes.TypeSize(tensor.Type, elements);
                if (byteSize > int.MaxValue)
                    throw new NotSupportedException(
                        $"GGUF tensor '{tensor.Name}' is {byteSize} bytes (> 2 GB) — single-tensor streaming upload not supported.");
                lowPBytes[tensor.Name] = new GGUFLowPWeight(Array.Empty<byte>(), lowPType, absOffset, (int)byteSize, Transpose: true);
            }
            else
            {
                var rawBytes = model.GetTensorRawBytes(tensor)
                    ?? throw new InvalidDataException(
                        $"GGUF tensor '{tensor.Name}' ({tensor.Type}): raw data out of bounds.");
                lowPBytes[tensor.Name] = new GGUFLowPWeight(rawBytes, lowPType, -1, 0, Transpose: true);
            }
            weights[tensor.Name] = Array.Empty<float>(); // presence marker; loader builds a FromLowP tensor (no f32 buffer)
            return;
        }

        if (isLinearB && tensor.Dimensions.Length == 2)
            transposeOnUpload?.Add(tensor.Name);
        // Streaming build: record the host read; the async loader reads exactly these after the build (GGUFModel.DeferredHostReads). Nothing in
        // the build reads a weight's VALUES (the tied head below only takes the reference, recorded as an alias), so the placeholder is safe.
        if (model.DeferredHostReads != null)
        {
            if (tensor.Type is not (GGMLType.F32 or GGMLType.F16 or GGMLType.BF16))
                throw new NotSupportedException($"GGUF tensor '{tensor.Name}' has unsupported type {tensor.Type}.");
            model.DeferredHostReads.Add((tensor, new List<string> { tensor.Name }));
            weights[tensor.Name] = Array.Empty<float>();
            return;
        }
        var data = model.GetTensorFloat32(tensor)
            ?? throw new NotSupportedException(
                $"GGUF tensor '{tensor.Name}' has unsupported type {tensor.Type}.");
        weights[tensor.Name] = data;
    }

    /// <summary>The non-block-quantized element types we can keep NATIVE (decode in-register at the MAC)
    /// instead of upcasting to f32 at load — maps the GGML element type to the consumer
    /// <see cref="TensorDataType"/>. Returns null for any type that should stay f32 (e.g. F32 itself) or
    /// goes through the block-quant channel.</summary>
    private static TensorDataType? NativeLowPDType(GGMLType t) => t switch
    {
        GGMLType.BF16 => TensorDataType.BFloat16,
        GGMLType.F16 => TensorDataType.Float16,
        _ => null,
    };

    /// <summary>
    /// Emit one attention head-stream as gemma4/llama.cpp wires it (verbatim-matched to
    /// src/models/gemma4.cpp): projection output → Reshape [1, seq, heads, hd] →
    /// (optional QK-norm = weighted RMS over hd) → (optional weightless V RMS-norm over hd) →
    /// (optional RoPE on the PRE-transpose layout, rows_per_position = heads) →
    /// Transpose [0,2,1,3] → [1, heads, seq, hd] (the flat layout FusedAttention expects).
    /// Q/K take a QK-norm + RoPE; V takes the weightless norm and NO RoPE.
    /// </summary>
    private static string EmitAttnHead(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights,
        string pfx, string tag, string projOut, int heads, int hd, LayerAttnConfig cfg,
        string? qkNormTensor, string? freqFactors, bool doRope, bool weightlessNorm, bool skipTranspose = false, string? longFactors = null, string? rowsOf = null)
    {
        // OLMo 2 norms all heads of a row together, before they are heads; K2-Horizon each head with weights of its own
        if (qkNormTensor != null && heads > 1 && FindTensor(model, $"{qkNormTensor}.weight") is { } wide && model.GetTensorElementCount(wide) == (long)heads * hd)
        {
            AddNorm(graph, model, weights, qkNormTensor, projOut, $"{pfx}_{tag}_qknorm", heads * hd, useRMSNorm: true, groups: GgufKindRules.Of(model).HeadsHaveOwnNorms ? heads : 1);
            projOut = $"{pfx}_{tag}_qknorm"; qkNormTensor = null;
        }
        string r4d = $"{pfx}_{tag}_4d";
        AddNode(graph, "Reshape", new[] { projOut }, new[] { r4d },
            Attrs("shape", new long[] { 1, -1, heads, hd }));
        string cur = r4d;

        // QK-norm: weighted RMS over head_dim, BEFORE RoPE (gemma: (1+weight) fold), behind it in Hunyuan. Presence-gated.
        void Norm()
        {
            if (qkNormTensor == null || FindTensor(model, $"{qkNormTensor}.weight") == null) return;
            string normed = $"{pfx}_{tag}_qknorm";
            AddNorm(graph, model, weights, qkNormTensor, cur, normed, hd, useRMSNorm: true, groups: 1);
            cur = normed;
        }
        bool turnsFirst = GgufKindRules.Of(model).TurnsBeforeNorm;
        if (!turnsFirst) Norm();

        // Weightless V RMS-norm (gemma4: `Vcur = ggml_rms_norm(Vcur, eps)`, no learned scale).
        if (weightlessNorm)
        {
            float rmsEps = RmsEpsilon(model);
            string vn = $"{pfx}_{tag}_vnorm";
            AddNode(graph, "RMSNormalization", new[] { cur }, new[] { vn }, Attrs("epsilon", rmsEps));
            cur = vn;
        }

        // RoPE on the pre-transpose [1, seq, heads, hd] layout (rows_per_position = heads). Global gemma4
        // layers also pass freq_factors (rope_freqs, NTK); sliding/other archs pass none.
        if (doRope)
        {
            string roped = $"{pfx}_{tag}_roped";
            var ropeAttrs = new Dictionary<string, JsonElement>
            {
                ["rope_base"] = MLJson.ToElement(cfg.RopeBase),
                ["rotary_dim"] = MLJson.ToElement((long)cfg.RotaryDim),
                ["rows_per_position"] = MLJson.ToElement((long)heads),
                ["kv_offset"] = MLJson.ToElement(0L),
                // Pairing style: NORM/consecutive (interleaved=1) for the LLaMA lineage, else
                // NeoX/split-half (0). MUST match how the GGUF weights were permuted - see UsesNormRope.
                ["interleaved"] = MLJson.ToElement(
                    UsesNormRope(model.Architecture.ToLowerInvariant()) ? 1L : 0L),
            };
            if (tag == "q" && GgufKindRules.Of(model) is { Stretch: > 0f } stretched)
            {
                ropeAttrs["stretch"] = MLJson.ToElement(stretched.Stretch); ropeAttrs["stretch_every"] = MLJson.ToElement((long)stretched.StretchEvery);
            }
            if (cfg.RotaryDim != cfg.HeadDim && RopeScaling(model, cfg).Magnitude is var magnitude && magnitude != 1f) ropeAttrs["magnitude"] = MLJson.ToElement(magnitude);
            if (longFactors != null) ropeAttrs["long_after"] = MLJson.ToElement(model.GetMetadataInt($"{model.Architecture}.rope.scaling.original_context_length", model.GetMetadataInt($"{model.Architecture}.context_length", int.MaxValue)));
            var ins = longFactors != null ? new[] { cur, freqFactors!, "", longFactors } : freqFactors != null ? new[] { cur, freqFactors } : new[] { cur };
            if (rowsOf != null) ins = ins.Concat(Enumerable.Repeat("", 4 - ins.Length)).Append(rowsOf).ToArray();
            AddNode(graph, "RoPE", ins, new[] { roped }, ropeAttrs);
            cur = roped;
        }
        if (turnsFirst) Norm();

        // skipTranspose: the FusedAttention consumer reads this input SEQ-major (p[12] for Q), so the
        // [1,seq,heads,hd]→[1,heads,seq,hd] Transpose is dropped — return the pre-transpose (seq-major) tensor.
        if (skipTranspose)
            return cur;

        string t = $"{pfx}_{tag}_t";
        AddNode(graph, "Transpose", new[] { cur }, new[] { t }, Attrs("perm", new long[] { 0, 2, 1, 3 }));
        return t;
    }

    private static void AddNode(ModelGraph graph, string opType, string[] inputs, string[] outputs,
        Dictionary<string, JsonElement>? attributes = null)
    {
        graph.Nodes.Add(new GraphNode
        {
            OpType = opType,
            Inputs = inputs.ToList(),
            Outputs = outputs.ToList(),
            Attributes = attributes
        });
    }

    private static Dictionary<string, JsonElement> Attrs(string key, object value)
        => new() { [key] = MLJson.ToElement(value) };

    private static Dictionary<string, JsonElement> NormAttrs(float epsilon, int groups)
    {
        var attrs = Attrs("epsilon", epsilon); if (groups > 1) attrs["groups"] = MLJson.ToElement((long)groups); return attrs;
    }

    /// <summary>The name of the norm behind the last block. LFM2's files call it token_embd_norm (llama.cpp: "fix for wrong tensor name"); in other kinds that is a norm of the embedded tokens.</summary>
    private static string FinalNorm(GGUFModel model) => model.Architecture.ToLowerInvariant() is "lfm2" or "lfm2moe" && FindTensor(model, "output_norm.weight") == null ? "token_embd_norm" : "output_norm";

    private static void AddNorm(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights,
        string tensorPrefix, string input, string output, int dim, bool useRMSNorm, float epsilon = 0f, int groups = 0)
    {
        if (groups == 0) groups = GgufKindRules.Of(model).NormGroups;
        var weightTensor = FindTensor(model, $"{tensorPrefix}.weight");
        if (weightTensor != null)
        {
            // Norm weights are 1-D vectors with no fused dequant consumer: F32/F16 only
            // (a quantized norm weight throws in ExtractWeight - honest failure).
            // gemma's `output = x_normed * (1 + weight)` convention is ALREADY BAKED INTO THE GGUF:
            // llama.cpp's convert (conversion/gemma.py, Gemma3/Gemma4 `modify_tensors`) does
            // `data_torch = data_torch + 1` for every `*norm.weight` at conversion, and the graph then
            // uses the stored weight RAW. So the GGUF weights are NOT centered at 0 (verified: gemma4
            // attn_norm ranges -143..193, output_norm up to 604) - they are the final gains. Folding a
            // second +1 here double-counted; for the small-valued qk/post norms (k_norm = 0.1221) that
            // ~9x-inflated the gain and collapsed attention. Use the stored weights verbatim.
            if (model.GetTensorElementCount(weightTensor) != dim) throw new InvalidDataException($"GGUF: '{weightTensor.Name}' has {model.GetTensorElementCount(weightTensor)} values for {dim}");
            ExtractWeight(model, weightTensor, weights);
            graph.Initializers[weightTensor.Name] = weightTensor.Shape;
        }

        if (useRMSNorm)
        {
            // TRUE RMSNorm (no mean-centering). Emitting "LayerNormalization" here was a latent bug:
            // it routed to the mean-centered LayerNorm kernel (wrong) and read an absent bias. Use the
            // model's RMS epsilon (gemma = 1e-6); the RMSNormalization op defaults to 1e-6 too.
            float rmsEps = epsilon > 0f ? epsilon : RmsEpsilon(model);
            AddNode(graph, "RMSNormalization",
                weightTensor != null ? new[] { input, weightTensor.Name } : new[] { input },
                new[] { output },
                NormAttrs(rmsEps, groups));
        }
        else
        {
            var biasTensor = FindTensor(model, $"{tensorPrefix}.bias");
            if (biasTensor != null)
            {
                if (model.GetTensorElementCount(biasTensor) != dim) throw new InvalidDataException($"GGUF: '{biasTensor.Name}' has {model.GetTensorElementCount(biasTensor)} values for {dim}");
                ExtractWeight(model, biasTensor, weights);
                graph.Initializers[biasTensor.Name] = biasTensor.Shape;
            }
            AddNode(graph, "LayerNormalization",
                new[] { input, weightTensor?.Name ?? "", biasTensor?.Name ?? "" }.Where(s => s.Length > 0).ToArray(),
                new[] { output });
        }
    }

    private static void AddLinear(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights,
        string tensorPrefix, string input, string output,
        Dictionary<string, GGUFQuantizedWeight>? quantizedBytes = null,
        HashSet<string>? transposeOnUpload = null,
        Dictionary<string, GGUFLowPWeight>? lowPBytes = null)
    {
        var weightTensor = FindTensor(model, $"{tensorPrefix}.weight");
        if (weightTensor != null)
        {
            // MatMul-B role: declared [K, N] (= GGUF ne order). Quantized stays raw
            // (fused kernel reads the [N][K] storage = the transpose, by contract);
            // BF16/F16 stays NATIVE (decode in-register, transposed at upload in the element dtype);
            // F32 gets a one-time GPU transpose at upload.
            ExtractWeight(model, weightTensor, weights, quantizedBytes, transposeOnUpload, isLinearB: true, lowPBytes: lowPBytes);
            graph.Initializers[weightTensor.Name] = weightTensor.Shape;
        }

        var biasTensor = FindTensor(model, $"{tensorPrefix}.bias");
        string matmulOut = biasTensor != null ? $"{output}_pre_bias" : output;

        if (weightTensor != null)
            AddNode(graph, "MatMul", new[] { input, weightTensor.Name }, new[] { matmulOut });

        if (biasTensor != null)
        {
            ExtractWeight(model, biasTensor, weights);
            graph.Initializers[biasTensor.Name] = biasTensor.Shape;
            AddNode(graph, "Add", new[] { matmulOut, biasTensor.Name }, new[] { output });
        }
    }

    /// <summary>
    /// Emit one hyper-connection stream mixer (Qwen4; llama.cpp build_hc_mix): res [1, seq, hc*n] -> mixedOut
    /// [1, seq, n]. Returns the name of the scatter weights [1, seq, hc] (2*sigmoid(inject), for HCCombine), or
    /// null for a mixer without inject rows (the head). <paramref name="tp"/> is the tensor prefix up to the
    /// underscore: "blk.3.hc_attn", "blk.3.hc_ffn", "output_hc".
    /// </summary>
    private static string? AddHCMix(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights,
        string tp, string res, string mixedOut, int hc, float eps,
        Dictionary<string, GGUFQuantizedWeight> quantizedBytes, HashSet<string> transposeOnUpload, Dictionary<string, GGUFLowPWeight> lowPBytes)
    {
        var gamma = FindTensor(model, $"{tp}_norm.weight")
            ?? throw new InvalidDataException($"hyper-connection mixer '{tp}': {tp}_norm.weight missing.");
        if (!weights.ContainsKey(gamma.Name)) { ExtractWeight(model, gamma, weights); graph.Initializers[gamma.Name] = gamma.Shape; }
        string n = tp.Replace('.', '_');
        string xn = $"{n}_xn", li = $"{n}_li", lo = $"{n}_lo", gate = $"{n}_gate";
        AddNode(graph, "HCNorm", new[] { res, gamma.Name }, new[] { xn }, new Dictionary<string, JsonElement>
        { ["hc"] = MLJson.ToElement((long)hc), ["epsilon"] = MLJson.ToElement(eps) });

        // The converter merges hc_down and hc_inject (both read xn) into one matrix: rows [down | inject].
        bool merged = FindTensor(model, $"{tp}_down_inject.weight") != null;
        bool separateInject = !merged && FindTensor(model, $"{tp}_inject.weight") != null;
        if (separateInject)
        {
            string d = $"{n}_down", j = $"{n}_inj";
            AddLinear(graph, model, weights, $"{tp}_down", xn, d, quantizedBytes, transposeOnUpload, lowPBytes);
            AddLinear(graph, model, weights, $"{tp}_inject", xn, j, quantizedBytes, transposeOnUpload, lowPBytes);
            AddNode(graph, "Concat", new[] { d, j }, new[] { li }, Attrs("axis", -1L));
        }
        else AddLinear(graph, model, weights, merged ? $"{tp}_down_inject" : $"{tp}_down", xn, li, quantizedBytes, transposeOnUpload, lowPBytes);

        bool hasInject = merged || separateInject;
        string? w = hasInject ? $"{n}_w" : null;
        AddNode(graph, "HCGate", new[] { li }, hasInject ? new[] { lo, w! } : new[] { lo }, new Dictionary<string, JsonElement>
        { ["hc"] = MLJson.ToElement((long)hc), ["inject"] = MLJson.ToElement(hasInject ? (long)hc : 0L) });
        AddLinear(graph, model, weights, $"{tp}_up", lo, gate, quantizedBytes, transposeOnUpload, lowPBytes);
        AddNode(graph, "HCMix", new[] { xn, gate }, new[] { mixedOut }, Attrs("hc", (long)hc));
        return w;
    }

    /// <summary>
    /// Emit Qwen4's PLE block (llama.cpp build_ple): res [1, seq, hc*n] plus the n-gram hash embeddings ->
    /// res + gated value + conv. Returns the new residual's name.
    /// </summary>
    private static string AddPle(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights,
        string pfx, int layer, string res, string pleEmbd, int hc, float eps,
        Dictionary<string, GGUFQuantizedWeight> quantizedBytes, HashSet<string> transposeOnUpload, Dictionary<string, GGUFLowPWeight> lowPBytes)
    {
        string Raw(string name)
        {
            var t = FindTensor(model, name) ?? throw new InvalidDataException($"PLE block '{pfx}': {name} missing.");
            if (!weights.ContainsKey(t.Name)) { ExtractWeight(model, t, weights); graph.Initializers[t.Name] = t.Shape; }
            return t.Name;
        }
        Dictionary<string, JsonElement> Norm() => new() { ["hc"] = MLJson.ToElement((long)hc), ["epsilon"] = MLJson.ToElement(eps) };
        string key = $"{pfx}_ple_key", value = $"{pfx}_ple_value", keyN = $"{pfx}_ple_key_n", queryN = $"{pfx}_ple_query_n";
        string gated = $"{pfx}_ple_gated", convIn = $"{pfx}_ple_conv_in", outp = $"{pfx}_ple_out";
        AddLinear(graph, model, weights, $"{pfx}.ple_key", pleEmbd, key, quantizedBytes, transposeOnUpload, lowPBytes);
        AddLinear(graph, model, weights, $"{pfx}.ple_value", pleEmbd, value, quantizedBytes, transposeOnUpload, lowPBytes);
        AddNode(graph, "HCNorm", new[] { key, Raw($"{pfx}.ple_norm_key.weight") }, new[] { keyN }, Norm());
        AddNode(graph, "HCNorm", new[] { res, Raw($"{pfx}.ple_norm_query.weight") }, new[] { queryN }, Norm());
        AddNode(graph, "PLEGate", new[] { keyN, queryN, value }, new[] { gated }, Attrs("hc", (long)hc));
        AddNode(graph, "HCNorm", new[] { gated, Raw($"{pfx}.ple_norm_conv.weight") }, new[] { convIn }, Norm());
        string a = model.Architecture;
        AddNode(graph, "PLEConv", new[] { convIn, Raw($"{pfx}.ple_conv1d.weight"), res, gated }, new[] { outp }, new Dictionary<string, JsonElement>
        {
            // the conv is dilated by the n-gram size (llama.cpp: "depthwise causal conv, dilated by the n-gram size")
            ["dilation"] = MLJson.ToElement(model.GetMetadataInt($"{a}.ple.ngram_size", 1)),
            ["layer"] = MLJson.ToElement((long)layer),
        });
        return outp;
    }

    /// <summary>
    /// Emit a Mixture-of-Experts FFN block (gpt-oss / OpenAI-MoE) as one fused "MoE" node. Extracts the
    /// router (ffn_gate_inp +bias, F32) and the per-expert gate/up/down weights (+biases) — the expert
    /// weights are typically MXFP4 (stay raw, decode in-register via FusedDequantMatMul; the MoEOperator
    /// slices per-expert). Input order matches MoEOperator: [x, gate_inp, gate_inp.b, gate_exps, gate_exps.b,
    /// up_exps, up_exps.b, down_exps, down_exps.b]. n_ff is derived from the gate_exps shape (ggml
    /// [n_embd, n_ff, n_expert]); n_expert / n_expert_used from arch metadata. gpt-oss = SwiGLU-OAI
    /// (alpha 1.702, limit 7) — the MoEOperator defaults match, so no override needed.
    /// </summary>
    private static void AddMoEFFN(ModelGraph graph, GGUFModel model, Dictionary<string, float[]> weights,
        string pfx, string input, string output,
        Dictionary<string, GGUFQuantizedWeight>? quantizedBytes, HashSet<string>? transposeOnUpload, string routerIn = "", bool silu = true, int layer = 0)
    {
        string Reg(string suffix)
        {
            var t = FindTensor(model, $"{pfx}.{suffix}")
                ?? throw new InvalidDataException($"MoE layer '{pfx}': required tensor '{pfx}.{suffix}' missing.");
            // exps are quantized (MXFP4) -> raw bytes via quantizedBytes; router + biases are F32. No transpose:
            // the MoEOperator reads the ggml [N][K] / [.,n_expert] layout natively (FusedDequant + in-op transpose).
            ExtractWeight(model, t, weights, quantizedBytes, transposeOnUpload);
            graph.Initializers[t.Name] = t.Shape;
            return t.Name;
        }

        // llama.cpp's --fuse-gate-up-exps writes an expert's gate and up matrix behind one another into one tensor [n_embd, 2 * n_ff, n_expert]; the node then names it for both
        var joined = FindTensor(model, $"{pfx}.ffn_gate_up_exps.weight");
        // experts without a gate, down(relu(up(x))^2): the node names the up matrices for both, relu(u) * u is that
        var rules = GgufKindRules.Of(model); string gate = rules.SquaredRelu || rules.GeluExperts ? "ffn_up_exps.weight" : "ffn_gate_exps.weight";
        var gateExps = joined ?? FindTensor(model, $"{pfx}.{gate}")
            ?? throw new InvalidDataException($"MoE layer '{pfx}': {gate} missing.");
        // ggml expert weight shape [n_embd, n_ff, n_expert]; n_ff = Dimensions[1].
        int nFf = gateExps.Dimensions.Length >= 2 ? (int)gateExps.Dimensions[1] / (joined != null ? 2 : 1) : 0;
        if (joined != null && gateExps.Dimensions[1] % 2 != 0) throw new InvalidDataException($"MoE layer '{pfx}': {gateExps.Name} has {gateExps.Dimensions[1]} rows for a gate and an up matrix.");
        string a = model.Architecture;
        int nExpert = (int)model.GetMetadataInt($"{a}.expert_count", gateExps.Dimensions.Length >= 3 ? (int)gateExps.Dimensions[2] : 0);
        int nExpertUsed = (int)model.GetMetadataInt($"{a}.expert_used_count", 0);
        if (HasOneParts(model))
        {
            // every block may have a number of its own (Nemotron 3 Puzzle); how many it has, its matrices say
            if (model.GetMetadataIntArray($"{a}.expert_used_count") is { } each) nExpertUsed = layer < each.Length ? each[layer] : 0;
            long has = gateExps.Dimensions.Length >= 3 ? gateExps.Dimensions[2] : 1; if (has > nExpert || has < nExpertUsed) throw new InvalidDataException($"MoE layer '{pfx}': {has} experts, of which a token takes {nExpertUsed}; the file names {nExpert}.");
            nExpert = (int)has;
        }
        if (nFf <= 0 || nExpert <= 0 || nExpertUsed <= 0)
            throw new InvalidDataException($"MoE layer '{pfx}': bad shape/hparams n_ff={nFf} n_expert={nExpert} n_expert_used={nExpertUsed}.");

        // Biases are optional: gpt-oss has all four, the Qwen MoEs none ("" = absent input).
        string Opt(string suffix) => FindTensor(model, $"{pfx}.{suffix}") != null ? Reg(suffix) : "";
        var inputs = new[]
        {
            input,
            Reg("ffn_gate_inp.weight"), Opt("ffn_gate_inp.bias"),
            Reg(joined != null ? "ffn_gate_up_exps.weight" : gate), Opt("ffn_gate_exps.bias"),
            joined?.Name ?? Reg("ffn_up_exps.weight"), Opt("ffn_up_exps.bias"),
            Reg("ffn_down_exps.weight"), Opt("ffn_down_exps.bias"),
            routerIn, Opt(FindTensor(model, $"{pfx}.exp_probs_b") != null ? "exp_probs_b" : "exp_probs_b.bias"), Opt("ffn_down_exps.scale"), joined != null ? Opt("ffn_gate_up_exps.scale") : "",
        };
        var attrs = new Dictionary<string, JsonElement>
        {
            ["n_expert"] = MLJson.ToElement((long)nExpert),
            ["n_expert_used"] = MLJson.ToElement((long)nExpertUsed),
            ["n_ff"] = MLJson.ToElement((long)nFf),
        };
        // gpt-oss: SwiGLU-OAI (the operator's default). Every other MoE here (Qwen) is plain SwiGLU: silu(gate) * up
        // (llama.cpp build_moe_ffn with LLM_FFN_SILU).
        if (!IsGptOss(a))
            attrs["act"] = MLJson.ToElement(rules.SquaredRelu ? "relu" : rules.GeluExperts ? "gelu_up" : silu ? "silu" : "gelu");
        if (rules.SquaredRelu || rules.GeluExperts) attrs["gateless"] = MLJson.ToElement(1L);
        if (rules.ShareOfAll) attrs["share_of_all"] = MLJson.ToElement(1L);
        if (rules.SigmoidExperts) attrs["sigmoid"] = MLJson.ToElement(1L);
        if (rules.AnySum) attrs["any_sum"] = MLJson.ToElement(1L);
        if (rules.ExpertScale != 1f) attrs["w_scale"] = MLJson.ToElement(rules.ExpertScale);
        if (model.GetMetadataInt($"{a}.expert_group_count", 0) is var groups && groups > 1)
        {
            long best = model.GetMetadataInt($"{a}.expert_group_used_count", 0);
            if (groups > nExpert || best > groups || !Kernels.ExpertRouter.GroupsFit(nExpert, nExpertUsed, (int)groups, (int)best)) throw new InvalidDataException($"MoE layer '{pfx}': {nExpertUsed} of {nExpert} experts from the {best} best of {groups} groups.");
            attrs["groups"] = MLJson.ToElement(groups); attrs["groups_used"] = MLJson.ToElement(best);
        }
        AddNode(graph, "MoE", inputs, new[] { output }, attrs);
    }
}
