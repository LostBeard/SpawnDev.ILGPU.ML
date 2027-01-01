using SpawnDev.ILGPU.ML.Preprocessing;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// Whisper's time tokens, one for each 20 ms of its 30 s, each written before and behind a sentence. The model alone does not keep to that, so the choice of a token follows the rules of its own decoder (openai/whisper, decoding.py,
/// ApplyTimestampRules, MIT): a time first, within the first second; times in pairs, except before the end; never back in time; and a time wherever all times together are more likely than the best word.
/// </summary>
internal static class WhisperTimes
{
    internal const double Step = 0.02;
    /// <summary>The first sentence begins within a second.</summary>
    private const int LatestStart = 50;

    /// <summary>The next token, greedy.</summary>
    /// <param name="said">What was written so far, without the prompt.</param>
    /// <param name="eot">The end of the text. Words are below it, times from <paramref name="begin"/> on, and what lies between is never written.</param>
    /// <param name="word">The most likely word, with its logit in <paramref name="wordValue"/>.</param>
    /// <param name="rest">The logits from <paramref name="eot"/> on.</param>
    public static int Next(IReadOnlyList<int> said, int eot, int begin, int word, float wordValue, ReadOnlySpan<float> rest)
    {
        bool first = said.Count == 0, time = !first && said[^1] >= begin, timeBefore = said.Count < 2 || said[^2] >= begin;
        int latest = -1; for (int i = said.Count - 1; i >= 0 && latest < 0; i--) if (said[i] >= begin) latest = said[i] - begin;
        var times = rest[Math.Min(rest.Length, begin - eot)..];
        // behind a sentence's end: the next one's begin, which may be the same moment, or the end of the text
        bool open = time && !timeBefore; int from = latest < 0 ? 0 : open ? latest : latest + 1, to = time && timeBefore ? 0 : first ? Math.Min(times.Length, LatestStart + 1) : times.Length;

        int best = -1; float value = float.NegativeInfinity;
        if (!first && !open) (best, value) = (word, wordValue);
        if (!first && rest[0] > value) (best, value) = (eot, rest[0]);

        int at = -1; float most = float.NegativeInfinity; for (int i = from; i < to; i++) if (times[i] > most) (at, most) = (i, times[i]);
        if (at < 0) return best < 0 ? eot : best;
        double sum = 0; for (int i = from; i < to; i++) sum += Math.Exp(times[i] - most);
        return best < 0 || most + Math.Log(sum) > value ? begin + at : best;
    }

    /// <summary>The sentences between the times of <paramref name="said"/>. One whose end was not written ends with the sound.</summary>
    /// <param name="seconds">How long the sound is: times behind its end (the model hears silence up to 30 s) are its end.</param>
    public static TranscriptionSegment[] Segments(IEnumerable<int> said, int eot, int begin, double seconds, Func<int[], string> decode)
    {
        var all = new List<TranscriptionSegment>(); var words = new List<int>(); double? start = null;
        void Close(double end)
        {
            if (words.Count > 0 && decode(words.ToArray()).Trim() is { Length: > 0 } text) all.Add(new() { Text = text, StartTimeSeconds = Math.Min(start ?? 0, seconds), EndTimeSeconds = Math.Min(Math.Max(end, start ?? 0), seconds) });
            words.Clear(); start = null;
        }
        foreach (int token in said)
        {
            if (token < eot) { words.Add(token); continue; }
            if (token < begin) continue;
            double now = (token - begin) * Step;
            if (words.Count > 0) Close(now); else start = now;
        }
        Close(seconds);
        return all.ToArray();
    }
}
