namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// The retry policy both model downloaders share (<see cref="HttpModelDownloader"/> in the browser, <see cref="HttpClientModelSource"/> on the desktop): a
/// transient failure is retried in place, resuming from the last durable byte the store holds, instead of failing the load. An attempt that got further resets
/// the count, so a flaky but working connection finishes; <see cref="MaxAttemptsWithoutProgress"/> attempts in a row that add nothing give up with the last
/// error. Before 2026-11-29 one dropped connection failed the whole load ("Failed to fetch" 0.92 GB into a 6.39 GB text encoder on the live /video page) and
/// only a reload resumed it.
/// </summary>
public static class ModelDownloadRetry
{
    /// <summary>Attempts in a row that add no bytes before a download gives up (an attempt that got further resets the count). Default 5.</summary>
    public static int MaxAttemptsWithoutProgress { get; set; } = 5;

    /// <summary>The wait before the next attempt, by attempts in a row without progress (0 = the last one made progress): 1, 2, 4, 8 s, at most 16 s.</summary>
    internal static Func<int, TimeSpan> Delay { get; set; } = stalled => TimeSpan.FromSeconds(Math.Min(16, 1 << Math.Min(stalled, 4)));

    /// <summary>
    /// A failure worth another attempt from the last durable byte. The caller has already ruled out its own cancellation, so an OperationCanceledException
    /// here is a timeout (HttpClient's). Transient: the network (fetch() rejects with a TypeError: Chrome "Failed to fetch", Firefox "NetworkError ...",
    /// Safari "Load failed"; HttpClient throws HttpRequestException without a status, or an IOException for a reset), a server or rate-limit status (5xx,
    /// 429, 408), a body that ended early. Not transient: a 4xx (the file is not there, or not ours), a file that cannot be assembled.
    /// </summary>
    internal static bool IsTransient(Exception ex)
    {
        if (ex is OperationCanceledException) return true;
        if (ex is HttpRequestException h)
        {
            if (h.StatusCode is { } s) return (int)s >= 500 || (int)s == 429 || (int)s == 408;
            return true;
        }
        if (ex is IOException io) return !io.Message.Contains("cannot be assembled", StringComparison.Ordinal);
        string m = ex.Message;
        return m.Contains("Failed to fetch", StringComparison.OrdinalIgnoreCase) || m.Contains("NetworkError", StringComparison.OrdinalIgnoreCase)
            || m.Contains("Load failed", StringComparison.OrdinalIgnoreCase) || m.Contains("network error", StringComparison.OrdinalIgnoreCase)
            || m.Contains("ERR_", StringComparison.Ordinal);
    }

    /// <summary>
    /// Runs <paramref name="attempt"/> (given the byte to resume from) until it succeeds, retrying transient failures with <paramref name="bytesHeld"/> read
    /// after each failure as the next resume point. <paramref name="onRetry"/> runs once per retry, so the count survives a download that finally gives up.
    /// </summary>
    internal static async Task RunAsync(string key, long resumeFrom, Func<long, Task> attempt, Func<Task<long>> bytesHeld, Action? onRetry, CancellationToken ct)
    {
        int stalled = 0;
        for (int n = 1; ; n++)
        {
            try
            {
                await attempt(resumeFrom).ConfigureAwait(false);
                return;
            }
            catch (Exception ex) when (!ct.IsCancellationRequested && IsTransient(ex))
            {
                long held = await bytesHeld().ConfigureAwait(false);
                stalled = held > resumeFrom ? 0 : stalled + 1;
                if (stalled >= MaxAttemptsWithoutProgress) throw;
                onRetry?.Invoke();
                Console.WriteLine($"[ModelDownload] {key}: attempt {n} failed at {held:N0} bytes ({ex.Message}); resuming");
                await Task.Delay(Delay(stalled), ct).ConfigureAwait(false);
                resumeFrom = held;
            }
        }
    }
}
