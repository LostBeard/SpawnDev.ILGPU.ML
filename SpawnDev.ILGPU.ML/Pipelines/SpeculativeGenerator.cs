namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// Same-device speculative decoding, greedy (Plans/speculative-decoding-2026-11-29.md): a small <c>draft</c> model proposes up to k tokens one cheap step at
/// a time, and the <c>target</c> model checks them all in ONE forward (<see cref="GgufBatchDecoder.VerifyAsync"/>), keeping the longest prefix that matches
/// its own choices plus its own next token. The output is the target's greedy output: every emitted token is the target's argmax after the tokens before it
/// (a rejected proposal costs speed, never a different token). The two decoders must share a tokenizer (checked: the same vocabulary size; the caller
/// owns the rest) and each have one live sequence; they are not disposed here.
/// </summary>
public sealed class SpeculativeGenerator
{
    private readonly GgufBatchDecoder _target, _draft;

    /// <summary>Tokens the draft proposes a round (1 .. the target's <see cref="GgufBatchDecoder.MaxBatch"/> - 1: the check runs k + 1 rows).</summary>
    public int K { get; }

    /// <summary>Counts of the last <see cref="GenerateAsync"/>: rounds (target forwards after the prompt), tokens proposed, tokens accepted.</summary>
    public (int Rounds, int Proposed, int Accepted) LastStats { get; private set; }

    /// <summary>Wall time of the last <see cref="GenerateAsync"/>'s rounds, split: the draft's steps, the target's checks (each includes its readback wait), in ms.</summary>
    public (double DraftMs, double VerifyMs) LastTimings { get; private set; }

    /// <summary>The share of proposed tokens the target kept in the last <see cref="GenerateAsync"/> (0 when none were proposed).</summary>
    public double AcceptanceRate => LastStats.Proposed == 0 ? 0 : (double)LastStats.Accepted / LastStats.Proposed;

    /// <param name="target">the model whose greedy output this produces</param>
    /// <param name="draft">the cheap proposer (same tokenizer)</param>
    /// <param name="k">tokens proposed a round</param>
    public SpeculativeGenerator(GgufBatchDecoder target, GgufBatchDecoder draft, int k)
    {
        if (ReferenceEquals(target, draft)) throw new ArgumentException("the draft must be its own decoder (its cache holds other rows)");
        if (target.Vocab != draft.Vocab) throw new ArgumentException($"the models do not share a vocabulary ({target.Vocab} vs {draft.Vocab} tokens)");
        if (k < 1 || k + 1 > target.MaxBatch) throw new ArgumentOutOfRangeException(nameof(k), $"1..{target.MaxBatch - 1} (the target's MaxBatch - 1)");
        _target = target; _draft = draft; K = k;
    }

    /// <summary>
    /// The target's greedy continuation of <paramref name="promptIds"/>: up to <paramref name="maxNew"/> tokens, ending after the first of
    /// <paramref name="stopIds"/> (which is included, as <see cref="GgufBatchDecoder.GenerateAsync"/> returns it). <paramref name="onToken"/> sees each token
    /// as it is accepted.
    /// </summary>
    public async Task<int[]> GenerateAsync(int[] promptIds, int maxNew, IReadOnlyCollection<int> stopIds, Action<int>? onToken = null, CancellationToken ct = default)
    {
        var outp = new List<int>(maxNew);
        int rounds = 0, proposed = 0, accepted = 0;
        long draftTicks = 0, verifyTicks = 0;
        try
        {
            if (maxNew <= 0) return Array.Empty<int>();
            await _target.PrefillAsync(promptIds, 0f, ct).ConfigureAwait(false);
            await _draft.PrefillAsync(promptIds, 0f, ct).ConfigureAwait(false);
            int x = await _target.SampleAsync(0, 1f, Rng).ConfigureAwait(false);
            if (Emit(x)) return outp.ToArray();
            // the tokens the draft has not run yet (always ending with x, the last emitted token; two when it accepted every proposal last round)
            int[] pending = { x };
            while (true)
            {
                ct.ThrowIfCancellationRequested();
                int p = _target.Position;                                       // x's position
                int k = Math.Min(K, Math.Min(maxNew - outp.Count - 1, Math.Min(_target.MaxSeq - p - 1, _draft.MaxSeq - _draft.Position - pending.Length)));
                var d = new int[Math.Max(k, 0)];
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                if (k > 0)
                {
                    // the draft: its pending tokens, then k - 1 steps on its own proposals
                    if (pending.Length == 1) { await _draft.StepAsync(pending, 0f, ct).ConfigureAwait(false); d[0] = await _draft.SampleAsync(0, 1f, Rng).ConfigureAwait(false); }
                    else d[0] = (await _draft.VerifyAsync(pending, ct).ConfigureAwait(false))[^1];
                    for (int i = 1; i < k; i++) { await _draft.StepAsync(new[] { d[i - 1] }, 0f, ct).ConfigureAwait(false); d[i] = await _draft.SampleAsync(0, 1f, Rng).ConfigureAwait(false); }
                }
                // the target: x and the proposals in one forward; t[i] = its choice after x, d[0..i)
                var check = new int[k + 1]; check[0] = x; Array.Copy(d, 0, check, 1, k);
                long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
                var t = await _target.VerifyAsync(check, ct).ConfigureAwait(false);
                draftTicks += t1 - t0; verifyTicks += System.Diagnostics.Stopwatch.GetTimestamp() - t1;
                rounds++; proposed += k;
                int j = 0;
                while (j < k && d[j] == t[j]) j++;
                accepted += j;
                for (int i = 0; i < j; i++) if (Emit(d[i])) return outp.ToArray();
                x = t[j];
                if (Emit(x)) return outp.ToArray();
                // keep the rows of the old x and d[0..j) (positions p .. p + j): the target wrote them all; the draft wrote the old x at p and d[0..k-1) after it
                // (it never ran its last proposal), so with every proposal accepted it still owes d[k-1]
                _target.Rewind(p + j + 1);
                if (k == 0) pending = [.. pending, x];                         // the draft ran nothing (no room left in its cache): it owes all of them
                else if (j < k) { _draft.Rewind(p + j + 1); pending = new[] { x }; }
                else pending = new[] { d[k - 1], x };
            }
        }
        finally
        {
            LastStats = (rounds, proposed, accepted);
            LastTimings = (draftTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency, verifyTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
        }

        bool Emit(int tok)
        {
            outp.Add(tok); onToken?.Invoke(tok);
            return stopIds.Contains(tok) || outp.Count >= maxNew;
        }
    }

    private static readonly Random Rng = new(0);                               // unread: greedy draws are the argmax
}
