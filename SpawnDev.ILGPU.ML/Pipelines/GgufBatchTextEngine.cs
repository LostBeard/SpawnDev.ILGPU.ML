using SpawnDev.ILGPU.ML.Preprocessing;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// One answer at a time on <see cref="GgufBatchDecoder"/> (one sequence), with what a chat needs from <see cref="GgufGenerator"/>: the prompt fitted into the
/// cache, the conversation's prefix reused across requests (only the new part of the next turn is prefilled), greedy / top-k / top-p with the repetition
/// penalty, stop tokens and stop strings, UTF-8-safe streamed text and the stop reason. <see cref="GgufTextGenerationPipeline"/> uses it for the architectures
/// the decoder loads (qwen2, qwen3, llama, mistral3; llama 3 rope_freqs included) on CUDA, OpenCL and WebGPU.
/// </summary>
/// <remarks>
/// Seeded sampling is reproducible on this engine, not across engines: the decoder's device draws take their uniform from (seed, sequence, position), the
/// generator from a <see cref="Random"/>(seed). Top-k draws on the host (the device draw kernel is top-p only): the candidates are read each step, the row only
/// when k passes them.
/// </remarks>
internal sealed class GgufBatchTextEngine : IDisposable
{
    private readonly GgufBatchDecoder _dec;
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly int _eosId;

    public GgufBatchTextEngine(GgufBatchDecoder decoder, SentencePieceTokenizer tokenizer)
    {
        _dec = decoder;
        _tokenizer = tokenizer;
        _eosId = tokenizer.EosId;
    }

    public GgufBatchDecoder Decoder => _dec;

    /// <summary>Reuse the K/V of the longest prefix a request shares with the previous request's prompt and answer (as <see cref="GgufGenerator.EnablePrefixCache"/>).</summary>
    public bool EnablePrefixCache { get; set; } = true;

    public int LastReusedPrefix => _dec.LastReusedPrefix;

    public async Task<GenerationResult> GenerateAsync(int[] promptIds, GenerationConfig? config = null, IReadOnlyList<string>? stopStrings = null,
        IReadOnlyList<int>? stopTokenIds = null, Func<string, Task>? onDelta = null, CancellationToken ct = default)
    {
        int maxNew = config?.MaxNewTokens is int mn && mn > 0 ? mn : 128;
        bool truncated;
        (promptIds, maxNew, truncated) = GenerationText.FitPrompt(promptIds, maxNew, _dec.MaxSeq);
        // the strategy: greedy, top-k (k best, then all of their mass), top-p (the nucleus), or "sample" (top-k when TopK > 0, then the nucleus, then min-p: ComfyUI's
        // TextGenerate sampling mode)
        float T = config?.Temperature ?? 1f, topP = 1f, minP = 0f;
        int topK = 0;
        switch (config?.Strategy)
        {
            case "top_k": topK = Math.Max(1, config.TopK); minP = config.MinP; break;
            case "top_p": topP = config.TopP; minP = config.MinP; break;
            case "sample": topK = Math.Max(0, config.TopK); topP = config.TopP > 0f && config.TopP <= 1f ? config.TopP : 1f; minP = config.MinP; break;
            default: T = 0f; break;
        }
        if (!(T > 0f)) { T = 0f; topK = 0; topP = 1f; minP = 0f; }
        float penalty = config?.RepetitionPenalty ?? 1f, presence = config?.PresencePenalty ?? 0f;
        int window = config?.RepeatLastN ?? 64;
        int seed = config?.Seed ?? Random.Shared.Next();
        var stops = new HashSet<int>(stopTokenIds ?? Array.Empty<int>());
        if (_eosId >= 0 && config is not { IgnoreEos: true }) stops.Add(_eosId);
        var text = new TextStream(_tokenizer, stopStrings, onDelta, config?.Continuation ?? false);
        int produced = 0;
        var ids = new List<int>();
        StopReason stop;
        int? stopTokenId = null;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        double firstTokenMs = -1;   // Stats: when the first token reached the host (the callback runs after its readback)
        try
        {
            await _dec.GenerateAsync(promptIds, 1, maxNew, T, topP, seed, stops, ct: ct, repetitionPenalty: penalty, repeatLastN: window,
                reusePrefix: EnablePrefixCache && !truncated, shouldContinue: (_, token) =>
                {
                    if (firstTokenMs < 0) firstTokenMs = clock.Elapsed.TotalMilliseconds;
                    produced++; ids.Add(token); return text.PushAsync(token);
                }, topK: topK, minP: minP, presencePenalty: presence, penaltyRestFrom: config?.PenaltyRestFrom, penaltyRestTo: config?.PenaltyRestTo,
                constraints: config?.Constraint is { } form ? new[] { form } : null).ConfigureAwait(false);
            int stopToken = _dec.LastStopTokens.Length > 0 ? _dec.LastStopTokens[0] : -1;
            if (stopToken >= 0 && !text.StoppedOnString) stopTokenId = stopToken;
            stop = text.StoppedOnString ? StopReason.StopString
                : stopToken >= 0 ? (stopToken == _eosId ? StopReason.Eos : StopReason.StopToken)
                : StopReason.Length;
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            // as the generator: a cancelled request returns what it produced so far
            stop = StopReason.Cancelled;
        }
        double totalMs = clock.Elapsed.TotalMilliseconds;
        await text.FinishAsync().ConfigureAwait(false);
        int reused = _dec.LastReusedPrefix;
        return new GenerationResult(text.Text, promptIds.Length, produced, stop)
        {
            GeneratedTokenIds = ids.ToArray(), StopTokenId = stopTokenId,
            Stats = new GenerationStats(_dec.LastPromptRows, reused, firstTokenMs < 0 ? totalMs : firstTokenMs, totalMs, produced),
        };
    }

    public void Dispose() => _dec.Dispose();
}
