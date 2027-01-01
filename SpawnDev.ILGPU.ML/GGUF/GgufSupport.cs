using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>How sure it is that a GGUF model runs here (<see cref="GgufSupport"/>).</summary>
public enum GgufStanding
{
    /// <summary>It does not load, or its answers would not be the model's own.</summary>
    NotSupported,
    /// <summary>Everything the file asks for is built, but no real model of this kind was held against another engine yet.</summary>
    Expected,
    /// <summary>Real models of this kind gave the tokens of llama.cpp, Ollama or PyTorch.</summary>
    Checked,
}

/// <summary>What a GGUF model gives for a text.</summary>
public enum GgufTask
{
    /// <summary>More text: <see cref="GgufGenerator"/>.</summary>
    Text,
    /// <summary>A vector, for search by meaning: <see cref="GgufEmbedder"/>.</summary>
    Embedding,
    /// <summary>A score of how well a document answers a query: <see cref="GgufEmbedder.ScoreAsync(string, string, System.Threading.CancellationToken)"/>.</summary>
    Ranking,
}

/// <summary>
/// Whether this library runs a GGUF model, answered from the file's header alone: before anything is downloaded, <see cref="Hub.GgufModelSource.GetSupportAsync"/>. The answer comes from the code that would load the model (the graph is
/// built without its weights, the tokenizer's rules are looked up), so it cannot say something else than loading does. It says nothing about memory: that is <see cref="ModelNeeds"/>.
/// </summary>
/// <param name="Kind">The model's kind as its file names it (<c>general.architecture</c>): qwen35, gemma3, llama, ...</param>
/// <param name="Standing">Whether it runs, and how sure that is.</param>
/// <param name="Engine">What <see cref="GgufEngine.Auto"/> takes for it on CUDA, OpenCL and WebGPU. The other backends always have the general one, <see cref="GgufEngine.Generator"/>.</param>
/// <param name="EngineReason">Why it is not the faster engine; empty when it is.</param>
/// <param name="Missing">What stands in the way, or, of a model that runs, what differs from the original. In words for the user, the first one first.</param>
/// <param name="Chat">The form its chat prompts are written in here. <see cref="ChatTemplates.ChatFormat.Template"/>: the one of the file's own template. <see cref="ChatTemplates.ChatFormat.Unknown"/>: the file has none, or one that cannot be read, and ChatML takes its place.</param>
public sealed record GgufSupport(string Kind, GgufStanding Standing, GgufEngine Engine, string EngineReason, IReadOnlyList<string> Missing, ChatTemplates.ChatFormat Chat)
{
    // Checked: a real file of the kind gave another engine's tokens; the second list has those whose files had experts. Known: its blocks were compared with llama.cpp's description of the kind (src/models), no real file yet.
    // Plans/gguf-kinds-2026-12-25.md has the list with what is missing.
    private static readonly string[] CheckedKinds =
    {
        "qwen2", "qwen3", "llama", "gemma3", "gemma4", "qwen35", "lfm2", "gemma", "gemma2", "mistral3", "granite", "granitehybrid", "minicpm", "internlm2", "olmo2", "nanbeige", "ernie4_5", "k2-horizon", "arcee", "phi3", "qwen3vl", "smollm3", "hunyuan-dense", "nemotron_h", "exaone4", "falcon-h1", "mamba2", "spark2_5", "lfm3", "qwen2vl", "glm4", "seed_oss", "muse-glimmer", "dory2",
        "bert", "nomic-bert", "nomic-bert-moe", "gemma-embedding", "gemma-embedding2",
    }, CheckedExperts = { "qwen4exp", "gpt-oss", "gptoss", "granitemoe", "lfm2moe", "qwen2moe", "qwen3moe", "qwen35moe", "minicpm5_moe", "deepseek2", "qwen3next", "inkling2_loop", "nomic-bert-moe" }, KnownKinds =
    {
        "eurobert", "inkling2", "mistral", "qwen3vlmoe", "nemotron_h_moe", "flint", "bailingmoe3", "kimi-linear", "hy_v3", "gemma3n", "jina-bert-v2",
    };

    // Keys behind "<kind>." that the builder reads or that change nothing: what is not here is named in Missing. A trailing dot stands for all keys that begin so.
    private static readonly string[] Read =
    {
        "context_length", "embedding_length", "block_count", "feed_forward_length", "vocab_size", "tensor_data_layout", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
        "attention.layer_norm_rms_epsilon", "attention.layer_norm_epsilon", "attention.sliding_window", "attention.sliding_window_pattern", "attention.key_length_swa", "attention.value_length_swa", "attention.shared_kv_layers",
        "attention.query_pre_attn_scalar", "attention.recurrent_layers", "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k", "attention.compress_ratios", "attention.compress_rope_freq_base",
        "rope.dimension_count", "rope.dimension_count_swa", "rope.dimension_sections", "rope.freq_base", "rope.freq_base_swa", "rope.scale_linear", "rope.scaling.type", "rope.scaling.factor", "rope.scaling.attn_factor",
        "rope.scaling.original_context_length", "rope.scaling.finetuned", "rope.scaling.yarn_log_multiplier", "rope.scaling.yarn_ext_factor", "rope.scaling.yarn_beta_fast", "rope.scaling.yarn_beta_slow",
        "expert_count", "expert_used_count", "expert_group_count", "expert_group_used_count", "expert_feed_forward_length", "expert_shared_feed_forward_length", "expert_shared_count", "leading_dense_block_count", "embedding_length_per_layer_input", "final_logit_softcapping",
        "hyper_connection.", "ple.", "engram.", "nextn_predict_layers", "full_attention_interval", "shortconv.l_cache", "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank",
        "pooling_type", "moe_every_n_layers", "embedding_length_out", "dense_2_feat_in", "dense_2_feat_out", "dense_3_feat_in", "dense_3_feat_out", "classifier.output_labels", "classifier.pooling_type", "classifier.activation",
        "vision.", "audio.", "mm.", "image_token_index", "spatial_merge_size",       // the other parts of a model that sees or hears, in Ollama's files
    };

    /// <summary>True when the model loads and nothing is known that would make its answers another model's.</summary>
    public bool Runs => Standing != GgufStanding.NotSupported;

    /// <summary>What the model is for.</summary>
    public GgufTask Task { get; init; }

    /// <summary>What models of a kind are for, by its name alone. Of a kind that writes text there can be models for the other two: their headers say so (<see cref="Of"/>).</summary>
    public static GgufTask TaskOfKind(string? kind) => kind != null && GGUFGraphBuilder.OnlyEmbeds(kind) ? GgufTask.Embedding : GgufTask.Text;

    /// <summary>One sentence for a page: what to expect of this model here.</summary>
    public string Text => Standing switch
    {
        GgufStanding.Checked when Task != GgufTask.Text => $"Works here, checked against another engine: a model for {(Task == GgufTask.Embedding ? "search by meaning" : "sorting search results")}, not for chats.",
        GgufStanding.Expected when Task != GgufTask.Text => $"Should work here for {(Task == GgufTask.Embedding ? "search by meaning" : "sorting search results")}, not for chats: models of the kind '{Kind}' are built, but none was checked against another engine yet.",
        GgufStanding.Checked => "Works here, checked against another engine.",
        GgufStanding.Expected => $"Should work here: models of the kind '{Kind}' are built, but none was checked against another engine yet.",
        _ => $"Does not work here yet: {Missing[0]}.",
    };

    /// <summary>The answer for a model whose header was read. No weights are read; <paramref name="fileBytes"/> is the file's size (of all its files, when it is split), 0 when it is not known.</summary>
    public static GgufSupport Of(GGUFModel model, long fileBytes = 0)
    {
        string kind = model.GetMetadataString("general.architecture") ?? ""; var missing = OtherThanAModel(model, kind); bool runs = missing.Count == 0; string why = ""; var task = runs ? TaskOf(model, kind) : GgufTask.Text;
        if (runs)
        {
            missing.AddRange(OfTheHeader(model, kind)); if ((task == GgufTask.Text ? SentencePieceTokenizer.Refused(model) : EmbeddingTokenizer.Refused(model)) is { } tokenizer) missing.Add(tokenizer);
            runs = missing.Count == 0;
            if (Known(kind)) try
            {
                var unused = GGUFGraphBuilder.UnusedTensors(model, ModelNeeds.GraphOf(model, fileBytes > 0 ? fileBytes : model.Tensors.Select(t => model.GetTensorDataOffset(t) + GGMLTypes.BytesInFile(model, t)).DefaultIfEmpty(0).Max()));
                if (unused.Count > 0) { runs = false; missing.Add($"{unused.Count} of its {model.Tensors.Length} tensors belong to parts that are not built ({string.Join(", ", unused.Take(3))}{(unused.Count > 3 ? ", ..." : "")})"); }
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)      // the question gets an answer for every file, also for one whose numbers cannot be right
            {
                runs = false; missing.Add(ex is NotSupportedException or InvalidDataException or ArgumentException ? ex.Message.TrimEnd('.') : $"the numbers in its header do not fit together ({ex.GetType().Name}: {ex.Message.TrimEnd('.')})");
            }
        }
        if (runs && task != GgufTask.Text) why = "it writes no text: GgufEmbedder runs it";
        var engine = runs && task == GgufTask.Text && GgufBatchDecoder.Supports(model, out why) ? GgufEngine.BatchDecoder : GgufEngine.Generator; var chat = task == GgufTask.Text ? ChatTemplates.DetectChatFormat(model) : ChatTemplates.ChatFormat.Unknown;
        if (runs && task == GgufTask.Text && chat == ChatTemplates.ChatFormat.Unknown)
            missing.Add(ChatTemplates.OwnTemplate(model, out var fault) == null && fault == null ? "the file has no chat template: chats are written in the form of ChatML, which the model may not know" : $"its chat template cannot be read here ({fault}): chats are written in the form of ChatML instead");
        // measured against the originals: what converters leave out of these files
        if (runs && kind == "gemma-embedding" && !model.Tensors.Any(t => t.Name == "dense_2.weight")) missing.Add("the file leaves out the model's last two layers (dense_2, dense_3): its vectors are not the original's, and only those of the same file can be compared with each other");
        if (runs && kind == "nomic-bert-moe") missing.Add("files of this kind leave out what the model adds behind its experts: vectors differ a little from the original's (their cosine is 0.999)");
        // a mixture of experts of a kind whose real files had none, or the other way round, is not what was checked
        bool real = (model.GetMetadataInt($"{kind}.expert_count") > 0 ? CheckedExperts : CheckedKinds).Contains(kind);
        return new(kind.Length == 0 ? "unknown" : kind, !runs ? GgufStanding.NotSupported : real ? GgufStanding.Checked : GgufStanding.Expected, engine, engine == GgufEngine.BatchDecoder ? "" : why, missing, chat) { Task = task };
    }

    private static GgufTask TaskOf(GGUFModel model, string kind)
    {
        GgufPooling? how; try { how = GGUFGraphBuilder.PoolingOf(model); } catch (NotSupportedException) { return GgufTask.Embedding; }        // building the graph says which way it is
        return how == GgufPooling.Rank ? GgufTask.Ranking : how is not (null or GgufPooling.None) || GGUFGraphBuilder.OnlyEmbeds(kind) ? GgufTask.Embedding : GgufTask.Text;
    }

    /// <summary>
    /// What is known of a kind (<c>general.architecture</c>) by its name alone, for a list of models whose headers were not read. A file of a kind that works can still ask for something that is not built, and a mixture of experts of a kind that was
    /// checked without them is only expected to work: ask <see cref="Of"/> about the one that is chosen.
    /// </summary>
    public static GgufStanding OfKind(string? kind) => kind == null ? GgufStanding.NotSupported : CheckedKinds.Contains(kind) || CheckedExperts.Contains(kind) ? GgufStanding.Checked : KnownKinds.Contains(kind) ? GgufStanding.Expected : GgufStanding.NotSupported;

    /// <summary>Loading says what the header tells against a model, because the graph of an unknown kind is built all the same: it may be right, and nothing shows that it is not.</summary>
    internal static void Warn(GGUFModel model)
    {
        string kind = model.GetMetadataString("general.architecture") ?? ""; if (kind == "clip" || GGUFGraphBuilder.IsAssistant(kind)) return;
        foreach (string text in OfTheHeader(model, kind)) Console.WriteLine($"[GGUF] WARNING: {model.Name}: {text}. The answers may not be the model's own.");
    }

    private static List<string> OtherThanAModel(GGUFModel model, string kind)
    {
        var found = new List<string>(); string? type = model.GetMetadataString("general.type");
        if (model.GetMetadataInt("split.count", 1) is var files && files > model.FileCount) found.Add($"this is file {model.GetMetadataInt("split.no") + 1} of {files} of a model. The answer needs the headers of all of them (GetSupportAsync reads them, and so does GGUFSplitStream)");
        else if (kind == "clip" || type is "mmproj" or "clip-vision") found.Add("this file is the part of another model that sees or hears (mmproj). It is opened together with the language model");
        else if (GGUFGraphBuilder.IsAssistant(kind)) found.Add("this file is a small model that drafts for another one. It is opened together with that model (draftModel)");
        else if (type == "adapter") found.Add("this file is a LoRA adapter. It is opened together with the model it was made for");
        else if (type == "imatrix") found.Add("this file has measurements for quantizing a model, and no model");
        else if (model.Tensors.Length == 0 || model.EmbeddingLength <= 0 || model.BlockCount <= 0) found.Add(kind.Length == 0 ? "the file does not name the kind of its model" : "the file has no language model");
        return found;
    }

    private static bool Known(string kind) => OfKind(kind) != GgufStanding.NotSupported;

    /// <summary>What the header asks for and nothing here does: an unknown kind, keys that change the calculation.</summary>
    internal static List<string> OfTheHeader(GGUFModel model, string kind)
    {
        var missing = new List<string>(); string front = kind + "."; var own = GgufKindRules.Keys(kind);
        if (!Known(kind)) { missing.Add(kind.Length == 0 ? "the file does not name the kind of its model" : $"models of the kind '{kind}' are not known here"); return missing; }      // every key of its own would follow
        bool vectors = TaskOf(model, kind) != GgufTask.Text;        // only those may see both ways: what writes text cannot
        foreach (var (key, value) in model.Metadata.OrderBy(m => m.Key, StringComparer.Ordinal))
            if (key.StartsWith(front, StringComparison.Ordinal) && key[front.Length..] is var name && !own.Contains(name) && !Read.Any(r => r[^1] == '.' ? name.StartsWith(r, StringComparison.Ordinal) : name == r) && !ChangesNothing(kind, name, value) && !(vectors && name == "attention.causal"))
                missing.Add($"the file sets {key}{(value is Array ? "" : $" = {Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture)}")}, which nothing here applies");
        if (model.GetMetadataString(front + "rope.scaling.type") is { } scaling && scaling is not ("none" or "linear" or "yarn" or "longrope")) missing.Add($"the file sets {front}rope.scaling.type = {scaling}, which nothing here applies");
        long keys = model.GetMetadataInt(front + "attention.key_length"), values = model.GetMetadataInt(front + "attention.value_length");
        if (keys > 0 && values > 0 && keys != values && !GGUFGraphBuilder.ValuesAreKeys(model)) missing.Add($"its heads have {keys} values for keys and {values} for values, and only equal numbers are built");
        return missing;
    }

    /// <summary>A key that is not read, with the value it has where it is left out.</summary>
    private static bool ChangesNothing(string kind, string name, object value) => (name, value) switch
    {
        ("attention.causal", true) or ("use_parallel_residual", false) or ("hidden_activation", _) => true,
        ("expert_gating_func", _) => Convert.ToInt64(value) is var how && (kind is "lfm2moe" or "k2-horizon" or "minicpm5_moe" or "deepseek2" or "flint" or "bailingmoe3" or "kimi-linear" or "hy_v3" ? how is 1 or 2 : how == (kind == "qwen4exp" ? 2 : 1)),       // 1 = softmax, 2 = a sigmoid for each (Qwen4's files say so, and llama.cpp takes the softmax for them)
        ("expert_weights_scale", _) when kind == "lfm2moe" => true,                                             // not read by llama.cpp either
        ("expert_weights_scale" or "logit_scale" or "residual_scale" or "embedding_scale", not Array) => Convert.ToDouble(value) is 0 or 1,
        ("attention.scale" or "attention.clamp_kqv" or "attention.max_alibi_bias" or "attn_logit_softcapping" or "router_logit_softcapping" or "attention.temperature_scale", not Array) => Convert.ToDouble(value) == 0,
        ("swiglu_clamp_exp" or "swiglu_clamp_shexp", _) => (value is Array limits ? limits.Cast<object>() : new[] { value }).All(v => Convert.ToDouble(v) <= 1e-6),       // the largest value of the MLP's factors; 0 = none
        ("n_deepstack_layers", _) when kind is "qwen3vl" or "qwen3vlmoe" => true,                               // how many blocks take a picture's inner layers; a text has none
        ("num_loops" or "moe_every_n_layers", not Array) => Convert.ToDouble(value) == 1,
        _ => false,
    };
}
