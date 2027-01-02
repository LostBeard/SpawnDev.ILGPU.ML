namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// Token sampling strategies for autoregressive text generation.
/// Used by text-generation, translation, summarization, and image captioning pipelines.
/// All methods operate on CPU logits arrays (small, not worth GPU dispatch).
/// </summary>
public static class TextGenerationSampler
{
    /// <summary>
    /// Greedy sampling: always pick the token with highest probability.
    /// Deterministic, fast, but can produce repetitive output.
    /// </summary>
    public static int Greedy(float[] logits)
    {
        int bestIdx = 0;
        float bestVal = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    /// <summary>
    /// Top-K sampling: sample from the K most likely tokens.
    /// </summary>
    /// <param name="logits">Raw logits (pre-softmax)</param>
    /// <param name="k">Number of top tokens to consider</param>
    /// <param name="temperature">Temperature for softmax (lower = more deterministic)</param>
    /// <param name="rng">Random number generator</param>
    public static int TopK(float[] logits, int k, float temperature = 1.0f, Random? rng = null)
    {
        rng ??= Random.Shared;
        k = Math.Min(k, logits.Length);

        // CANDIDATE PRUNING (2026-07-03, same as TopP): the top-K by logit all sit within a window of
        // the max unless K is enormous - prune to logit >= max - 20*T first, then argsort the
        // (usually tiny) candidate set instead of the full ~152K vocab (the full Array.Sort was
        // ~100-250ms/token in non-AOT WASM). If pruning leaves fewer than K candidates, the missing
        // ones carried < e^-20 relative probability each - sampling among the survivors is the same
        // distribution to ~1e-4 mass.
        float pruneMax = float.MinValue;
        for (int i = 0; i < logits.Length; i++)
            if (logits[i] > pruneMax) pruneMax = logits[i];
        float pruneCutoff = pruneMax - 20f * temperature;
        var candIdx = new List<int>(Math.Max(256, k));
        for (int i = 0; i < logits.Length; i++)
            if (logits[i] >= pruneCutoff) candIdx.Add(i);
        var candLogits = new float[candIdx.Count];
        for (int i = 0; i < candIdx.Count; i++) candLogits[i] = logits[candIdx[i]];
        k = Math.Min(k, candIdx.Count);
        var candOrder = ArgsortDescending(candLogits);
        var indices = new int[candOrder.Length];
        for (int i = 0; i < candOrder.Length; i++) indices[i] = candIdx[candOrder[i]];

        // Apply temperature and softmax over top-K only
        var probs = new float[k];
        float maxLogit = float.MinValue;
        for (int i = 0; i < k; i++)
            if (logits[indices[i]] > maxLogit) maxLogit = logits[indices[i]];

        double sum = 0;
        for (int i = 0; i < k; i++)
        {
            probs[i] = MathF.Exp((logits[indices[i]] - maxLogit) / temperature);
            sum += probs[i];
        }
        for (int i = 0; i < k; i++) probs[i] = (float)(probs[i] / sum);

        // Sample
        return indices[SampleFromDistribution(probs, rng)];
    }

    /// <summary>
    /// Top-P (nucleus) sampling: sample from the smallest set of tokens
    /// whose cumulative probability exceeds P.
    /// </summary>
    /// <param name="logits">Raw logits (pre-softmax)</param>
    /// <param name="p">Cumulative probability threshold (e.g., 0.9)</param>
    /// <param name="temperature">Temperature for softmax</param>
    /// <param name="rng">Random number generator</param>
    public static int TopP(float[] logits, float p = 0.9f, float temperature = 1.0f, Random? rng = null)
    {
        rng ??= Random.Shared;

        // CANDIDATE PRUNING (2026-07-03): the nucleus never contains a token whose scaled logit sits
        // more than LogitWindow below the max - e^-20 ≈ 2e-9, so even 150K such tokens contribute
        // < 3e-4 total probability mass, far below any p cutoff. Pruning first means the softmax
        // EXP and the argsort run over ~10s-100s of candidates instead of the FULL vocabulary
        // (qwen2.5 = 151,936). This is the difference between ~1ms and ~100-250ms PER TOKEN in
        // non-AOT Blazor WASM (152K MathF.Exp + a 152K Array.Sort each step made the /ai-chat page
        // sampler-bound). The nucleus itself is mathematically unchanged (same candidates, same
        // order, same renormalization) up to the negligible pruned mass.
        const float LogitWindow = 20f;
        float maxLogit = float.MinValue;
        for (int i = 0; i < logits.Length; i++)
            if (logits[i] > maxLogit) maxLogit = logits[i];
        float cutoff = maxLogit - LogitWindow * temperature;   // (l - max)/T >= -window

        var candIdx = new List<int>(256);
        for (int i = 0; i < logits.Length; i++)
            if (logits[i] >= cutoff) candIdx.Add(i);

        int nCand = candIdx.Count;
        var probs = new float[nCand];
        double sum = 0;      // over as many as the vocabulary has: in single precision the nucleus ended up to three tokens early (2027-01-02)
        for (int i = 0; i < nCand; i++)
        {
            probs[i] = MathF.Exp((logits[candIdx[i]] - maxLogit) / temperature);
            sum += probs[i];
        }
        for (int i = 0; i < nCand; i++) probs[i] = (float)(probs[i] / sum);

        // Sort candidates by probability (descending). MUST be Array.Sort, not LINQ (interpreted-
        // WASM delegate cost - see ArgsortDescending). Now over the pruned candidate set only.
        var sortedIndices = ArgsortDescending(probs);

        // Find nucleus (smallest set where cumulative prob >= p)
        double cumulative = 0;
        int nucleusSize = 0;
        for (int i = 0; i < sortedIndices.Length; i++)
        {
            cumulative += probs[sortedIndices[i]];
            nucleusSize = i + 1;
            if (cumulative >= p) break;
        }

        // Renormalize within nucleus
        var nucleusProbs = new float[nucleusSize];
        double nucleusSum = 0;
        for (int i = 0; i < nucleusSize; i++)
        {
            nucleusProbs[i] = probs[sortedIndices[i]];
            nucleusSum += nucleusProbs[i];
        }
        for (int i = 0; i < nucleusSize; i++) nucleusProbs[i] = (float)(nucleusProbs[i] / nucleusSum);

        // Sample from nucleus
        int sampledIdx = SampleFromDistribution(nucleusProbs, rng);
        return candIdx[sortedIndices[sampledIdx]];
    }

    /// <summary>
    /// The tokens of an answer that its next token is penalised for: the last <paramref name="lastN"/> (0 or less: all) of those outside the passages from <paramref name="from"/> to <paramref name="to"/>, both ends belonging
    /// to the passage (<see cref="GenerationConfig.PenaltyRestFrom"/>). None while a passage is open (<paramref name="rests"/>).
    /// </summary>
    internal static int[] PenaltyWindow(IReadOnlyList<int> said, int lastN, int? from, int? to, out bool rests)
    {
        var outside = OutsidePassages(said, from, to, out rests);
        if (rests) return Array.Empty<int>();
        int count = lastN > 0 ? Math.Min(lastN, outside.Count) : outside.Count; var window = new int[count];
        for (int i = 0; i < count; i++) window[i] = outside[outside.Count - count + i];
        return window;
    }

    /// <summary>The tokens of an answer outside its passages, also while one is open (<paramref name="rests"/>): what the device's ring holds.</summary>
    internal static IReadOnlyList<int> OutsidePassages(IReadOnlyList<int> said, int? from, int? to, out bool rests)
    {
        rests = false;
        if (from == null) return said;
        var kept = new List<int>(said.Count);
        foreach (int token in said)
        {
            bool inside = rests || token == from;
            if (token == from) rests = true;
            if (token == to) rests = false;
            if (!inside) kept.Add(token);
        }
        return kept;
    }

    /// <summary>
    /// Apply repetition penalty to logits for tokens that have already appeared.
    /// Reduces the probability of repeating tokens.
    /// </summary>
    /// <param name="logits">Logits to modify (in-place)</param>
    /// <param name="previousTokens">Tokens that have appeared so far</param>
    /// <param name="penalty">Penalty factor (>1.0 reduces repetition, 1.0 = no effect)</param>
    public static void ApplyRepetitionPenalty(float[] logits, int[] previousTokens, float penalty = 1.2f)
    {
        if (penalty == 1.0f) return;
        // once per DISTINCT token: transformers' RepetitionPenaltyLogitsProcessor gathers every listed id's ORIGINAL logit, penalises it and scatters it
        // back, so a token listed k times is penalised once (llama.cpp's penalties sampler likewise). This loop used to compound penalty^k (1.3^5 = 3.7x for
        // a token seen five times in the window).
        var seen = new HashSet<int>();
        foreach (int token in previousTokens)
        {
            if (token >= 0 && token < logits.Length && seen.Add(token))
            {
                if (logits[token] > 0)
                    logits[token] /= penalty;
                else
                    logits[token] *= penalty;
            }
        }
    }

    /// <summary>
    /// Presence penalty (in place): subtract <paramref name="presence"/> from the logit of every DISTINCT token in <paramref name="previousTokens"/> (OpenAI's / llama.cpp's
    /// presence penalty: once per token, however often it appeared). Applied after <see cref="ApplyRepetitionPenalty"/> on the same window.
    /// </summary>
    public static void ApplyPresencePenalty(float[] logits, int[] previousTokens, float presence)
    {
        if (presence == 0f) return;
        var seen = new HashSet<int>();
        foreach (int token in previousTokens)
            if (token >= 0 && token < logits.Length && seen.Add(token)) logits[token] -= presence;
    }

    /// <summary>
    /// Apply temperature to logits (in-place). Lower temperature = more deterministic.
    /// </summary>
    public static void ApplyTemperature(float[] logits, float temperature)
    {
        if (temperature == 1.0f) return;
        float invTemp = 1.0f / temperature;
        for (int i = 0; i < logits.Length; i++)
            logits[i] *= invTemp;
    }

    // ── Helpers ──

    /// <summary>
    /// Indices of <paramref name="values"/> ordered by value DESCENDING. Uses Array.Sort on primitive
    /// arrays (negated keys → ascending sort == descending by value) rather than LINQ OrderByDescending.
    /// This is a hard requirement, not a micro-opt: token-generation runs in INTERPRETED Blazor WASM
    /// (RunAOTCompilation=false), where LINQ's iterator + per-element keySelector delegate + boxed
    /// comparer over the full ~50k-token vocabulary cost ~tens of seconds PER call and hung multi-token
    /// top-p/top-k sampling. Array.Sort compares the float keys intrinsically (no interpreted delegate),
    /// which is orders of magnitude faster under the interpreter. Ties order arbitrarily (introsort is
    /// not stable), which is fine for sampling and still deterministic for identical input.
    /// </summary>
    private static int[] ArgsortDescending(float[] values)
    {
        int n = values.Length;
        var keys = new float[n];
        var idx = new int[n];
        for (int i = 0; i < n; i++) { keys[i] = -values[i]; idx[i] = i; }
        Array.Sort(keys, idx);
        return idx;
    }

    private static int SampleFromDistribution(float[] probs, Random rng)
    {
        float r = (float)rng.NextDouble();
        double cumulative = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            cumulative += probs[i];
            if (r <= cumulative) return i;
        }
        return probs.Length - 1;
    }
}

/// <summary>
/// Configuration for text generation.
/// </summary>
public class GenerationConfig
{
    /// <summary>The same settings for an answer of at most <paramref name="tokens"/> tokens.</summary>
    internal GenerationConfig ForTokens(int tokens) { var c = (GenerationConfig)MemberwiseClone(); c.MaxNewTokens = tokens; return c; }

    /// <summary>Maximum number of new tokens to generate. NULL (the default) means "defer to the
    /// pipeline's own MaxNewTokens" - so passing a GenerationConfig for sampling does NOT silently
    /// override an explicitly-set TextGenerationPipeline.MaxNewTokens. Set a value here only to make
    /// the config itself the source of truth for the token count.</summary>
    public int? MaxNewTokens { get; set; } = null;

    /// <summary>
    /// The generation CONTINUES text already shown (SpawnDev.Hive resuming a partial reply on another peer: the partial's tokens follow the assistant-turn
    /// opener and generation goes on). On a SentencePiece vocab the streamed text then keeps its first token's leading space, which is the space between
    /// the partial and the resumed text; a fresh reply (false, the default) drops it. Byte-level BPE vocabs (llama 3, qwen, smollm) are the same either way.
    /// GgufGenerator, both engines (<see cref="SentencePieceTokenizer.CreateStreamingDecoder(bool)"/>).
    /// </summary>
    public bool Continuation { get; set; }

    /// <summary>
    /// Sampling strategy: "greedy", "top_k", "top_p", or "sample" (every filter at once, as ComfyUI's TextGenerate sampling mode: temperature, then top-k when <see cref="TopK"/> &gt; 0,
    /// then the nucleus of <see cref="TopP"/>, then <see cref="MinP"/>; GgufEngine.BatchDecoder).
    /// </summary>
    public string Strategy { get; set; } = "greedy";

    /// <summary>Temperature for sampling (lower = more deterministic).</summary>
    public float Temperature { get; set; } = 1.0f;

    /// <summary>K value for top-K sampling.</summary>
    public int TopK { get; set; } = 50;

    /// <summary>P value for top-P (nucleus) sampling.</summary>
    public float TopP { get; set; } = 0.9f;

    /// <summary>
    /// Min-p in [0, 1] (0 = off, 1 = only the best token and its ties): after top-k and the nucleus, keep only the tokens whose probability is at least <see cref="MinP"/> times the best one's (Hugging Face's MinPLogitsWarper order;
    /// the best token always stays). GgufEngine.BatchDecoder.
    /// </summary>
    public float MinP { get; set; } = 0f;

    /// <summary>Presence penalty (0 = off): subtracted from the logit of every distinct token in the <see cref="RepeatLastN"/> window, after the repetition penalty. GgufEngine.BatchDecoder.</summary>
    public float PresencePenalty { get; set; } = 0f;

    /// <summary>Repetition penalty (>1.0 reduces repetition).</summary>
    public float RepetitionPenalty { get; set; } = 1.0f;

    /// <summary>
    /// The token that opens a passage in which neither the repetition nor the presence penalty is applied, and <see cref="PenaltyRestTo"/> the one that closes it: for a tool call the ids of its opening and closing tokens.
    /// JSON repeats its quotes, braces and names, and a penalty breaks it. The passage and its two ends are not counted afterwards either: the text behind a call may repeat what the call said.
    /// Null (the default): the penalties always apply. A passage that is never closed goes on to the end. Counts in generated tokens only.
    /// </summary>
    public int? PenaltyRestFrom { get; set; }

    /// <summary>The token that ends the passage begun by <see cref="PenaltyRestFrom"/>; the penalties apply again to the token after it.</summary>
    public int? PenaltyRestTo { get; set; }

    /// <summary>How many of the MOST RECENT generated tokens the repetition penalty applies to
    /// (Ollama's repeat_last_n; 64 matches its default). 0 or negative = penalize the entire
    /// generated history - which measurably degrades long generations: by token ~150 every common
    /// grammar token is permanently penalized and small models decay into word salad (observed on
    /// qwen2.5-1.5b at penalty 1.15, 256-token answers).</summary>
    public int RepeatLastN { get; set; } = 64;

    /// <summary>Optional RNG seed for reproducible sampling. Null → non-deterministic (Random.Shared).
    /// Set for unit tests that must assert identical output across runs.</summary>
    public int? Seed { get; set; }

    /// <summary>End-of-sequence token ID. Generation stops when this is produced.</summary>
    public int EosTokenId { get; set; } = -1;

    /// <summary>GgufGenerator: go on behind the model's own end token, until <see cref="MaxNewTokens"/>, a stop token or a stop string of the caller. For measuring: how fast a model writes can only be told from an answer
    /// of a known length, and a prompt of made-up tokens is often answered with one.</summary>
    public bool IgnoreEos { get; set; }

    /// <summary>
    /// Holds the answer to a form, such as a JSON schema (null, the default: the model writes what it likes). One object for ONE answer: give the next request a new one. A token that does not fit is drawn again, which
    /// costs reading its row of logits and, where a step already ran ahead, that step (<see cref="TokenConstraint"/>). GgufGenerator (both engines, with and without drafts) and TextGenerationPipeline.
    /// </summary>
    public TokenConstraint? Constraint { get; set; }

    /// <summary>Pad token ID.</summary>
    public int PadTokenId { get; set; } = 0;

    /// <summary>Whether to return the input tokens as part of the output.</summary>
    public bool ReturnInputTokens { get; set; } = true;
}
