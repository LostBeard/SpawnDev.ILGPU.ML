using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// The retry policy both model downloaders share (<see cref="HttpModelDownloader"/> in the browser, <see cref="HttpClientModelSource"/> on the desktop): a
/// transient failure is retried in place, resuming from the last durable byte the store holds, instead of failing the load. An attempt that got further resets
/// the count, so a flaky but working connection finishes; <see cref="MaxAttemptsWithoutProgress"/> attempts in a row that add nothing give up with the last
/// error. Before 2026-11-29 one dropped connection failed the whole load ("Failed to fetch" 0.92 GB into a 6.39 GB text encoder on the live /video page) and
/// only a reload resumed it.
/// </summary>
/// <summary>The store is full and nothing it may evict would make room for <see cref="Key"/> (<see cref="ModelDownloadRetry"/>).</summary>
public sealed class ModelStoreFullException(string key, long bytesHeld, string message, Exception inner) : IOException(message, inner)
{
    /// <summary>The entry that could not be stored.</summary>
    public string Key { get; } = key;
    /// <summary>Its bytes already durable in the store (a resumable partial).</summary>
    public long BytesHeld { get; } = bytesHeld;
}

/// <summary>
/// The store failed a WRITE for a reason other than a full quota (12-15, Lore: Chrome's OPFS writable stream threw "Failed to write data to data pipe"
/// seconds after a quota eviction let a download resume). Not retried in place (the store, not the network, failed); the downloader streams the model
/// uncached instead when <see cref="HttpModelDownloader.StreamUncachedWhenFull"/> is on, as for a full store. In Safari a FULL DISK is this one, too (InvalidStateError, UnknownError).
/// </summary>
public sealed class ModelStoreWriteException(string message, Exception inner) : IOException(message, inner);

/// <summary>A download arrived whole, but its sha256 is not the published one: the file was removed. Only for a hash of all its bytes; a download that could not be checked is kept and throws nothing.</summary>
public sealed class ModelDamagedException(string message) : IOException(message);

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
        if (ex is ModelStoreWriteException || ex is ModelStoreFullException) return false;
        if (ex is IOException io) return !io.Message.Contains("cannot be assembled", StringComparison.Ordinal);
        string m = ex.Message;
        return m.Contains("Failed to fetch", StringComparison.OrdinalIgnoreCase) || m.Contains("NetworkError", StringComparison.OrdinalIgnoreCase)
            || m.Contains("Load failed", StringComparison.OrdinalIgnoreCase) || m.Contains("network error", StringComparison.OrdinalIgnoreCase)
            || m.Contains("ERR_", StringComparison.Ordinal);
    }

    /// <summary>The store refused a write because the origin's storage quota is full (the browser's QuotaExceededError: "The operation failed because it
    /// would cause the application to exceed its storage quota"). Matched by the DOMException's name and by its message, so it holds however it is wrapped.</summary>
    internal static bool IsQuotaExceeded(Exception ex)
    {
        for (var e = ex; e != null; e = e.InnerException)
        {
            if (e is JSException j && j.Name == "QuotaExceededError") return true;
            if (e.Message.Contains("QuotaExceeded", StringComparison.OrdinalIgnoreCase) || e.Message.Contains("exceed its storage quota", StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    /// <summary>The disk is full (desktop): Windows' ERROR_DISK_FULL and ERROR_HANDLE_DISK_FULL, ENOSPC elsewhere, where .NET gives the bare number. An IOException like a dropped connection's, but waiting does not help.</summary>
    internal static bool IsDiskFull(Exception ex)
    {
        for (var e = ex; e != null; e = e.InnerException)
            if (e is IOException && (OperatingSystem.IsWindows() ? e.HResult is unchecked((int)0x80070070) or unchecked((int)0x80070027) : e.HResult == 28)) return true;
        return false;
    }

    /// <summary>Make-room rounds a download may take after a full quota before it gives up (each must free something). Default 3.</summary>
    public static int MaxQuotaRecoveries { get; set; } = 3;

    /// <summary>
    /// Runs <paramref name="attempt"/> (given the byte to resume from) until it succeeds, retrying transient failures with <paramref name="bytesHeld"/> read
    /// after each failure as the next resume point. <paramref name="onRetry"/> runs once per retry, so the count survives a download that finally gives up.
    /// A full storage quota (<see cref="IsQuotaExceeded"/>, 12-15: Lore, a fresh BrowserStack Mac profile, the third model of a session failed with it) calls
    /// <paramref name="makeRoom"/> (given the bytes held; returns the bytes it freed, e.g. evicting least-recently-used cache entries other than this one) and
    /// resumes from the last durable byte; when nothing can be freed the download fails with a message that says the storage is full.
    /// </summary>
    internal static async Task RunAsync(string key, long resumeFrom, Func<long, Task> attempt, Func<Task<long>> bytesHeld, Action? onRetry, CancellationToken ct,
        Func<long, Task<long>>? makeRoom = null)
    {
        int stalled = 0, quotaRounds = 0;
        for (int n = 1; ; n++)
        {
            try
            {
                await attempt(resumeFrom).ConfigureAwait(false);
                return;
            }
            catch (Exception ex) when (!ct.IsCancellationRequested && IsQuotaExceeded(ex))
            {
                long held = await bytesHeld().ConfigureAwait(false);
                long freed = makeRoom != null && quotaRounds < MaxQuotaRecoveries ? await makeRoom(held).ConfigureAwait(false) : 0;
                quotaRounds++;
                if (freed <= 0)
                    throw new ModelStoreFullException(key, held, $"The browser's storage for this site is full: {key} could not be stored ({held:N0} bytes held) and " +
                        $"removing other cached models would not make enough room. Free some disk space or clear the site's stored models, then load again. ({ex.Message})", ex);
                onRetry?.Invoke();
                Console.WriteLine($"[ModelDownload] {key}: storage quota full at {held:N0} bytes; freed {freed:N0} bytes of other cached models, resuming");
                resumeFrom = held;
            }
            catch (Exception ex) when (!ct.IsCancellationRequested && IsDiskFull(ex))
            {
                // until 2026-12-29 this was tried again like a dropped connection, and failed with the system's message half a minute later
                long held = await bytesHeld().ConfigureAwait(false);
                throw new ModelStoreFullException(key, held, $"The disk is full: {key} could not be stored. The {held:N0} bytes that arrived are kept: free some disk space, then load again. ({ex.Message})", ex);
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
