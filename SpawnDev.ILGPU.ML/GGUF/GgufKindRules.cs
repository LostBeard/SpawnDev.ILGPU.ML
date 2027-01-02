namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// What sets a kind of model (<c>general.architecture</c>) apart where its file does not show it by a tensor: the numbers and rules that llama.cpp has in the source of each kind (src/models, MIT) and that the kinds' papers and
/// configurations give. A kind without an entry is a plain llama. MLTestBase.GgufKindsTests compares each with llama.cpp on a small model.
/// </summary>
internal readonly record struct GgufKindRules()
{
    /// <summary>The token embeddings, what a block adds to the residual, and the logits: factors, and a divisor.</summary>
    public float EmbeddingScale { get; init; } = 1;
    public float ResidualScale { get; init; } = 1;
    public float LogitDivisor { get; init; } = 1;
    /// <summary>The factor of the attention scores; 0 = 1 / sqrt(width of a head).</summary>
    public float ScoreScale { get; init; }
    /// <summary>Scores s become cap * tanh(s / cap); 0 = they stay.</summary>
    public float ScoreCap { get; init; }

    /// <summary>With a window of attention and no list of its blocks in the file: every n-th block sees everything. 0 = all do, <see cref="int.MaxValue"/> = none does.</summary>
    public int WindowPeriod { get; init; }
    /// <summary>What the file says about a window does not hold.</summary>
    public bool NoWindows { get; init; }
    /// <summary>The window where the file names none.</summary>
    public int Window { get; init; }
    /// <summary>The rotary base of the windowed blocks where the file has none for them; 0 = that of the others.</summary>
    public float WindowRopeBase { get; init; }
    /// <summary>rope.scaling holds for the windowed blocks too.</summary>
    public bool WindowsScaled { get; init; }

    /// <summary>Which blocks turn their queries and keys: all, none, all but every n-th, or only those with a window.</summary>
    public bool NeverTurns { get; init; }
    public int StraightEvery { get; init; }
    public bool TurnsWindowsOnly { get; init; }
    /// <summary>The file says for each block whether it turns them.</summary>
    public bool[]? TurnsIn { get; init; }
    /// <summary>The norms of the queries and keys stand behind the turning. Their weights differ along a head, so the order counts.</summary>
    public bool TurnsBeforeNorm { get; init; }
    /// <summary>Queries grow with their position: by 1 + this * ln(1 + position / <see cref="StretchEvery"/>), in whole steps.</summary>
    public float Stretch { get; init; }
    public int StretchEvery { get; init; }

    /// <summary>The embedding is brought to a length of one per value (an RMS norm without weights) before the first block.</summary>
    public bool EmbeddingNorm { get; init; }
    /// <summary>The epsilon of the norms behind the attention and the MLP when it is not the file's; 0 = the file's.</summary>
    public float PostNormEpsilon { get; init; }

    /// <summary>The norms of the embedding take it in this many equal parts, each with its own length (their weights stay as wide as the embedding).</summary>
    public int NormGroups { get; init; } = 1;
    /// <summary>The norms of the queries and keys have weights for each head, not one set for all of them.</summary>
    public bool HeadsHaveOwnNorms { get; init; }
    /// <summary>The gate on the heads' output is log2(1 + 2^x), not a sigmoid.</summary>
    public bool SoftGate { get; init; }

    /// <summary>The MLP is down(relu(up(x))^2), without a gate.</summary>
    public bool SquaredRelu { get; init; }
    /// <summary>The experts have no gate and the exact GELU between their two matrices.</summary>
    public bool GeluExperts { get; init; }
    /// <summary>The MLP's gate goes through GELU in its exact form, with the error function.</summary>
    public bool ExactGelu { get; init; }

    /// <summary>An expert's weight is its share of the softmax over all experts, not over the chosen ones.</summary>
    public bool ShareOfAll { get; init; }
    /// <summary>An expert's weight comes from its own sigmoid, not from the softmax.</summary>
    public bool SigmoidExperts { get; init; }
    /// <summary>The sum of the chosen experts' sigmoids counts as it is, however small.</summary>
    public bool AnySum { get; init; }
    /// <summary>What the weights of the experts are multiplied by.</summary>
    public float ExpertScale { get; init; } = 1;
    /// <summary>How often the blocks are gone through, and whether the final norm stands between two times.</summary>
    public int Loops { get; init; } = 1;
    public bool LoopNorm { get; init; }

    /// <summary>The keys behind "kind." that these rules read, beside those every kind may have (<see cref="GgufSupport"/>).</summary>
    public static string[] Keys(string kind) => kind.ToLowerInvariant() switch
    {
        "gemma2" => new[] { "attn_logit_softcapping" },
        "gemma3n" => new[] { "altup.active_idx", "altup.num_inputs", "activation_sparsity_scale" },
        "granite" or "granitemoe" or "granitehybrid" => new[] { "embedding_scale", "residual_scale", "logit_scale", "attention.scale" },
        "minicpm" => new[] { "embedding_scale", "residual_scale", "logit_scale" },
        "mistral3" => new[] { "attention.temperature_scale" },
        "nanbeige" => new[] { "num_loops", "skip_loop_final_norm" },
        "muse-glimmer" => new[] { "logit_scale" },
        "nemotron_h" or "nemotron_h_moe" => new[] { "expert_weights_scale", "expert_weights_norm", "moe_latent_size" },
        "deepseek2" => new[] { "attention.q_lora_rank", "attention.kv_lora_rank", "attention.key_length_mla", "attention.value_length_mla", "expert_weights_scale", "expert_weights_norm" },
        "bailingmoe3" => new[] { "attention.q_lora_rank", "attention.kv_lora_rank", "attention.key_length_mla", "attention.value_length_mla", "kda.head_dim", "kda.safe_gate", "kda.gate_lower_bound", "expert_weights_scale", "expert_weights_norm" },
        "kimi-linear" => new[] { "attention.q_lora_rank", "attention.kv_lora_rank", "attention.key_length_mla", "attention.value_length_mla", "kda.head_dim", "expert_weights_scale" },
        "k2-horizon" => new[] { "attention.group_norm_groups", "expert_weights_scale", "expert_weights_norm" },
        "minicpm5_moe" or "hy_v3" => new[] { "expert_weights_scale", "expert_weights_norm" },
        "flint" => new[] { "attention.rope_pattern", "expert_weights_scale", "expert_weights_norm" },
        "inkling2" or "inkling2_loop" => new[] { "vocab_size_unpadded", "attention.relative_length", "attention.relative_extent", "attention.qk_clip", "attention.relative_clip", "attention.log_scale_floor", "attention.log_scale_alpha",
            "activation.situ_beta", "activation.situ_linear_beta", "attn_res.block_size", "expert_weights_scale", "loop.count", "loop.start", "loop.end", "loop.gate_rank", "loop.varying" },
        "dory2" => new[] { "input_layer_count", "recurrent_layer_count", "output_layer_count", "num_loops", "layer_pattern", "recurrent_kv_cache_mode", "loop_conditioning.hidden_size", "loop_conditioning.max_loops", "loop_adapter_rank",
            "loop_input_mixing", "ssm.householder_count" },
        _ => Array.Empty<string>(),
    };

    /// <summary>Whether a block turns its queries and keys by their positions.</summary>
    public bool Turns(int layer, bool windowed, bool hasWindows) => TurnsIn != null ? TurnsIn[layer] : !NeverTurns && (StraightEvery <= 0 || (layer + 1) % StraightEvery != 0) && (!TurnsWindowsOnly || windowed || !hasWindows);

    /// <summary>Whether the attention of this kind changes its scores before the softmax: by a cap (Gemma 2) or by how far a key lies behind (Inkling 2). Those kernels read no K/V store in 8 bits.</summary>
    public static bool ChangesScores(GGUFModel model) => Of(model).ScoreCap > 0f || model.Architecture.StartsWith("inkling2", StringComparison.OrdinalIgnoreCase);

    public static GgufKindRules Of(GGUFModel model)
    {
        string a = model.Architecture; float embd = model.EmbeddingLength, heads = Math.Max(1, model.AttentionHeadCount), blocks = GGUFGraphBuilder.TrunkLayerCount(model);
        float Key(string name, float without) => model.GetMetadataFloat($"{a}.{name}", without);
        float Factor(string name, float without) => Key(name, without) is var f && f == 0f ? 1f : f;            // llama.cpp: 0 = the model has none
        switch (a.ToLowerInvariant())
        {
            case "gemma" or "gemma4": return new() { EmbeddingScale = MathF.Sqrt(embd) };
            // the largest of each has scores by the width of the embedding over the heads, which is not the width of a head there (Gemma's config.py: query_pre_attn_scalar)
            case "gemma2": return new() { EmbeddingScale = MathF.Sqrt(embd), ScoreScale = blocks == 46 ? 1f / MathF.Sqrt(embd / heads) : 0f, ScoreCap = Key("attn_logit_softcapping", 50f), WindowPeriod = 2, Window = 4096, WindowsScaled = true };
            case "gemma-embedding" or "gemma-embedding2": return new() { EmbeddingScale = MathF.Sqrt(embd), WindowPeriod = 6, WindowRopeBase = 10000f };
            case "gemma3n": return new() { EmbeddingScale = MathF.Sqrt(embd), WindowPeriod = 5, WindowRopeBase = 10000f };
            case "gemma3": return new() { EmbeddingScale = MathF.Sqrt(embd), ScoreScale = blocks == 62 ? 1f / MathF.Sqrt(embd / heads) : 0f, WindowPeriod = 6, WindowRopeBase = 10000f };
            case "gpt-oss" or "gptoss": return new() { WindowPeriod = 2, WindowsScaled = true };                // blocks 0, 2, 4, ... are windowed; the file does not say so either
            case "granite" or "granitemoe" or "granitehybrid":
                return new() { EmbeddingScale = Factor("embedding_scale", 1f), ResidualScale = Factor("residual_scale", 1f), LogitDivisor = Factor("logit_scale", 1f), ScoreScale = Key("attention.scale", 0f),
                    NeverTurns = model.Metadata.TryGetValue($"{a}.rope.scaling.finetuned", out var turned) && turned is false };
            // files from before the three keys: the numbers of MiniCPM's configuration, whose logits are divided by the width over 256
            case "minicpm": return new() { EmbeddingScale = Factor("embedding_scale", 12f), ResidualScale = Factor("residual_scale", 1.4f / MathF.Sqrt(Math.Max(1, blocks))), LogitDivisor = Factor("logit_scale", embd / 256f) };
            case "mistral3": return new() { Stretch = Key("attention.temperature_scale", 0f), StretchEvery = (int)Math.Max(1, model.GetMetadataInt($"{a}.rope.scaling.original_context_length", model.GetMetadataInt($"{a}.context_length", 0))) };
            case "nomic-bert-moe": return new() { ShareOfAll = true, GeluExperts = true };
            case "deepseek2":
            {
                // files from before the key: softmax, except in GLM-4.7-Flash, which llama.cpp knows by its size
                long gating = model.GetMetadataInt($"{a}.expert_gating_func", 0), words = model.FindTensor("token_embd.weight") is { Dimensions.Length: 2 } table ? table.Dimensions[1] : 0;
                return new() { SigmoidExperts = gating == 2 || gating == 0 && model.BlockCount is 47 or 48 && words == 154880, ExpertScale = Factor("expert_weights_scale", 1f), ShareOfAll = !(model.Metadata.TryGetValue($"{a}.expert_weights_norm", out var even) && even is true) };
            }
            case "qwen2moe": return new() { ShareOfAll = true };
            case "inkling2" or "inkling2_loop": return new() { SigmoidExperts = true, AnySum = true, ExpertScale = Factor("expert_weights_scale", 1f) };      // the rest: GGUFGraphBuilder.Inkling.cs
            case "lfm2moe": return new() { SigmoidExperts = model.GetMetadataInt($"{a}.expert_gating_func", 1) == 2 };        // llama.cpp reads no expert_weights_scale for them
            case "lfm2": return new() { WindowPeriod = int.MaxValue, WindowsScaled = true };                    // a window in the file holds for every block with heads
            case "k2-horizon":
            {
                long groups = Math.Max(1, model.GetMetadataInt($"{a}.attention.group_norm_groups", 1)); if (embd % groups != 0) throw new InvalidDataException($"GGUF: {a}.attention.group_norm_groups is {groups}, for {embd} values");
                return new() { NormGroups = (int)groups, HeadsHaveOwnNorms = true, SoftGate = true, SigmoidExperts = model.GetMetadataInt($"{a}.expert_gating_func", 2) != 1, ExpertScale = Factor("expert_weights_scale", 1f),
                    ShareOfAll = !(model.Metadata.TryGetValue($"{a}.expert_weights_norm", out var normed) && normed is true) };
            }
            case "minicpm5_moe" or "hy_v3" or "bailingmoe3":
                return new() { SigmoidExperts = model.GetMetadataInt($"{a}.expert_gating_func", 2) != 1, ExpertScale = Factor("expert_weights_scale", 1f), ShareOfAll = !(model.Metadata.TryGetValue($"{a}.expert_weights_norm", out var shares) && shares is true) };
            // nothing turns in it, and its experts' weights always sum to one, whatever the file says (llama.cpp: kimi-linear.cpp)
            case "kimi-linear": return new() { NeverTurns = true, SigmoidExperts = model.GetMetadataInt($"{a}.expert_gating_func", 2) != 1, ExpertScale = Factor("expert_weights_scale", 1f) };
            case "flint":
            {
                if (model.Metadata.GetValueOrDefault($"{a}.attention.rope_pattern") is not Array turning || turning.Length < blocks) throw new InvalidDataException($"GGUF: {a}.attention.rope_pattern has no entry for each of {blocks} blocks");
                return new() { WindowsScaled = true, TurnsIn = turning.Cast<object>().Select(Convert.ToBoolean).ToArray(), SigmoidExperts = model.GetMetadataInt($"{a}.expert_gating_func", 1) == 2, ExpertScale = Factor("expert_weights_scale", 1f),
                    ShareOfAll = !(model.Metadata.TryGetValue($"{a}.expert_weights_norm", out var weights) && weights is true) };
            }
            case "nanbeige":
            {
                long loops = model.GetMetadataInt($"{a}.num_loops", 1); if (loops < 1 || loops * blocks > 1024) throw new InvalidDataException($"GGUF: {a}.num_loops is {loops}, with {model.BlockCount} blocks");
                return new() { Loops = (int)loops, LoopNorm = !(model.Metadata.TryGetValue($"{a}.skip_loop_final_norm", out var skip) && skip is true) };
            }
            case "phi3": return new() { NoWindows = true };        // llama.cpp and the converter agree that the window in its files is not used
            case "olmo2": return new() { WindowPeriod = 4 };
            case "exaone4": return new() { WindowPeriod = 4, WindowsScaled = true, TurnsWindowsOnly = true };
            case "muse-glimmer": return new() { WindowPeriod = 4, WindowsScaled = true, TurnsWindowsOnly = true, EmbeddingNorm = true, PostNormEpsilon = 1e-8f, LogitDivisor = 1f / Factor("logit_scale", 1f) };
            case "hunyuan-dense": return new() { TurnsBeforeNorm = true };
            case "smollm3": return new() { StraightEvery = 4 };
            case "arcee": return new() { SquaredRelu = true };
            case "nemotron_h" or "nemotron_h_moe":
                return new() { SquaredRelu = true, NeverTurns = true, SigmoidExperts = true, ExpertScale = Factor("expert_weights_scale", 1f), ShareOfAll = !(model.Metadata.TryGetValue($"{a}.expert_weights_norm", out var weighed) && weighed is true) };
            case "spark2_5": return new() { WindowsScaled = true, ExactGelu = true };        // which blocks have the window, the file says
            default: return a.StartsWith("gemma", StringComparison.OrdinalIgnoreCase) ? new() { EmbeddingScale = MathF.Sqrt(embd) } : new();
        }
    }
}
