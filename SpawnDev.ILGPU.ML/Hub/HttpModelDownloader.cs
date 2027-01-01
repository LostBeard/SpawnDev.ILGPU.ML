using System.Collections.Concurrent;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>A download that is running right now.</summary>
/// <param name="Key">Store key being filled.</param>
/// <param name="Url">Where the bytes are coming from.</param>
/// <param name="BytesReceived">Bytes pulled so far, including any carried by a resume.</param>
/// <param name="TotalBytes">Expected total, or -1 when the origin did not say.</param>
/// <param name="Resumed">True when this continued an interrupted download.</param>
/// <param name="BytesPerSecond">Throughput over this attempt, 0 until enough time has passed to mean anything.</param>
public readonly record struct ActiveModelDownload(
    string Key, string Url, long BytesReceived, long TotalBytes, bool Resumed, double BytesPerSecond)
{
    /// <summary>Completion fraction in [0,1], or null when the total is unknown.</summary>
    public double? Fraction => TotalBytes > 0 ? Math.Clamp((double)BytesReceived / TotalBytes, 0d, 1d) : null;
}

/// <summary>
/// Downloads a file over HTTP into an <see cref="IResumableModelStore"/>, resuming an interrupted transfer
/// and never letting the payload touch the .NET/WASM managed heap.
/// </summary>
/// <remarks>
/// <para>
/// This is the TRANSPORT, and it is deliberately a separate object from the store. It knows about
/// <c>fetch</c>, ranges, ETags and retries; it knows nothing about OPFS. The store knows about durability;
/// it knows nothing about HTTP. Fusing the two is how model delivery ended up welded to one transport in
/// the first place - a torrent or file-system downloader drops in against the same store.
/// </para>
/// <para>
/// 🔴 The payload goes <c>fetch</c> -&gt; <see cref="Uint8Array"/> -&gt; store, and only a chunk's
/// <c>length</c> (a number) is ever read into .NET. Chunks are coalesced into one JS-side staging buffer
/// before each store write, because <c>fetch</c> delivers ~20 KB chunks while OPFS wants far larger ones
/// (MEASURED: 64 KiB reads ~85 MB/s, 16 MiB ~1560-1990 MB/s).
/// </para>
/// </remarks>
public class HttpModelDownloader
{
    /// <summary>Checkpoint the resume point every this many bytes, so an interrupted transfer resumes near where it stopped.</summary>
    private const long CheckpointInterval = 8L * 1024 * 1024;

    private readonly SpawnJSRuntime _js;
    private readonly IResumableModelStore _store;
    private readonly Dictionary<string, SemaphoreSlim> _keyGates = new();

    /// <summary>
    /// Coalesce incoming <c>fetch</c> chunks into a JS-side buffer of this size before writing to the
    /// store. 0 writes each chunk straight through. Default 16 MiB - see the class remarks.
    /// </summary>
    public int WriteBufferSize { get; set; } = 16 * 1024 * 1024;

    /// <summary>Minimum gap between progress reports. The final report is always sent.</summary>
    public int ProgressIntervalMs { get; set; } = 100;

    // ── FETCH vs OPFS-WRITE split ───────────────────────────────────────────────────────────────
    //
    // 🔴 "DOWNLOAD" IS TWO THINGS AND THIS PATH TIMED NEITHER. A download here is fetch -> coalesce
    // JS-side -> write to the store, and the reported MB/s covers all of it. MEASURED 2026-09-15:
    // Qwen3-1.7B (1.83 GB) downloaded at 41.6 MB/s, which I reported as "network bound". TJ: "not even
    // close. those files are downloading from a VM on this very same 1 GB/s lan." He is right - a
    // gigabit LAN should deliver 100+ MB/s, so 41.6 is about a third of the link and the bottleneck is
    // something we own, not the wire.
    //
    // Without this split there is no way to tell a slow SERVER/link from slow OPFS WRITES, and the
    // upload path had exactly this blind spot until it was instrumented an hour earlier (where it
    // turned out the GPU write was free and the read dominated 11.5:1). Same mistake, same fix:
    // measure the two halves instead of naming one.
    //
    // Cheap enough to leave on: two Stopwatch timestamps per fetch chunk.

    /// <summary>Cumulative ms inside <c>reader.Read()</c> - the fetch/network half. Reset per download.</summary>
    public static double LastFetchMs { get; private set; }
    /// <summary>Cumulative ms writing to the store (OPFS) including coalesced flushes. Reset per download.</summary>
    public static double LastStoreWriteMs { get; private set; }
    /// <summary>Bytes seen by the fetch half. Reset per download.</summary>
    public static long LastFetchBytes { get; private set; }

    private static void ResetTransferCensus()
    {
        LastFetchMs = 0; LastStoreWriteMs = 0; LastFetchBytes = 0; LastFetchChunks = 0;
        LastCheckpointMs = 0; LastCheckpoints = 0; LastCoalesceMs = 0;
    }
    /// <summary>Fetch chunks seen. Reset per download - the loop cost scales with THIS, not with bytes.</summary>
    public static long LastFetchChunks { get; private set; }
    /// <summary>
    /// Requests of the last download sent to its source URL itself rather than to where the source resolved: on Hugging Face one "resolver" call each
    /// (3,000 per 5 minutes per client). On a source that redirects: the first request, plus one per segment that found its signed URL expired (the segments
    /// go to the resolved URL). On one that does not: every request.
    /// </summary>
    public static long LastResolveRequests { get; private set; }

    // ⚠️ THE UNACCOUNTED TIME HAD (AT LEAST) TWO CANDIDATES AND DIVIDING BY ONE OF THEM PROVED NOTHING.
    // 12,211 ms of a 44 s download sat outside fetch and store-write. That is 132 us x 92,182 fetch
    // chunks (per-chunk interop) OR 56 ms x ~218 checkpoints (an OPFS flush + a resume-state write every
    // 8 MiB) - both divide neatly, and I asserted the first. TJ: "that does not seem correct."
    // These time the two suspects directly so the remainder is a real remainder.

    /// <summary>Cumulative ms in the every-8-MiB checkpoint (dest.FlushAsync + store.SetStateAsync).</summary>
    public static double LastCheckpointMs { get; private set; }
    /// <summary>Checkpoints taken. Reset per download.</summary>
    public static long LastCheckpoints { get; private set; }
    /// <summary>Cumulative ms in the JS-side coalescing copy (<c>writeBuffer.Set</c>) plus chunk length reads.</summary>
    public static double LastCoalesceMs { get; private set; }
    private static void AddFetch(double ms, long bytes) { LastFetchMs += ms; LastFetchBytes += bytes; LastFetchChunks++; }
    private static void AddStoreWrite(double ms) { LastStoreWriteMs += ms; }

    /// <summary>Chunks delivered by <c>fetch</c> during the most recent download (diagnostic).</summary>
    public long LastDownloadChunks { get; private set; }

    /// <summary>Store writes issued during the most recent download (diagnostic).</summary>
    public long LastDownloadWrites { get; private set; }

    /// <summary>Bytes transferred during the most recent download, excluding anything carried by a resume.</summary>
    public long LastDownloadBytes { get; private set; }

    private sealed class Tracker
    {
        public string Url = "";
        public long Received, Total = -1, StartedAt, StartReceived;
        public bool Resumed;
    }

    private readonly ConcurrentDictionary<string, Tracker> _active = new();

    /// <summary>
    /// Every download currently in flight through this downloader, for a cache/status UI.
    /// </summary>
    /// <remarks>
    /// The page showing progress is almost never the page doing the download, so per-call
    /// <see cref="IProgress{T}"/> cannot answer "what is downloading right now". This can, which is why the
    /// downloader should be a shared instance rather than one per caller.
    /// </remarks>
    public IReadOnlyList<ActiveModelDownload> ActiveDownloads =>
        _active.Select(kv =>
        {
            var t = kv.Value;
            var seconds = Math.Max(0.001, (Environment.TickCount64 - t.StartedAt) / 1000.0);
            // Rate over THIS attempt only - bytes carried in by a resume were not transferred now, and
            // counting them would show a wildly inflated speed for the first second of every resume.
            var rate = seconds < 0.25 ? 0 : (t.Received - t.StartReceived) / seconds;
            return new ActiveModelDownload(kv.Key, t.Url, t.Received, t.Total, t.Resumed, rate);
        }).ToList();

    /// <summary>Raised when a download starts, makes progress, or finishes - for a UI that wants to refresh
    /// without polling. Fired on the download's own execution context; marshal to the UI yourself.</summary>
    public event Action? ActiveDownloadsChanged;

    /// <summary>Create a downloader that fills <paramref name="store"/>.</summary>
    public HttpModelDownloader(SpawnJSRuntime js, IResumableModelStore store)
    {
        _js = js ?? throw new ArgumentNullException(nameof(js));
        _store = store ?? throw new ArgumentNullException(nameof(store));
    }

    /// <summary>
    /// Return a readable stream for <paramref name="key"/>, downloading from <paramref name="url"/> only if
    /// the store does not already hold it complete. Concurrent calls for the same key do not race: the
    /// second waits and is then served from the store rather than downloading again.
    /// </summary>
    public Task<Stream> GetOrDownloadAsync(string url, string key,
        IProgress<ModelDownloadProgress>? progress = null, CancellationToken cancellationToken = default) => GetOrDownloadAsync(url, key, progress, false, cancellationToken);

    /// <summary><see cref="GetOrDownloadAsync(string, string, IProgress{ModelDownloadProgress}, CancellationToken)"/>; <paramref name="mustStore"/>: for a model that needs its stored file (a mixture of experts reads experts from it
    /// while it answers) or is too large to be fetched every time: when the store takes no more this fails with <see cref="ModelStoreFullException"/> or <see cref="ModelStoreWriteException"/>, whatever <see cref="StreamUncachedWhenFull"/>
    /// says, and what was stored so far stays: the next call goes on from there.</summary>
    public async Task<Stream> GetOrDownloadAsync(string url, string key, IProgress<ModelDownloadProgress>? progress, bool mustStore, CancellationToken cancellationToken)
    {
        var gate = GetGate(key);
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        IAsyncDisposable? alone = null;
        try
        {
            bool Hit(ModelStoreState s) => s.Complete && (SameSource(s.SourceRef, url) || string.IsNullOrEmpty(s.SourceRef));
            var state = await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
            // Stored whole, but its page was ended before the hash was compared, or the site did not answer then: that comes first now, as if it had just arrived, so under the same lock
            async Task<string?> UncomparedAsync(ModelStoreState s) => CheckDownloads && Hit(s) && _store is IUncomparedStore h ? await h.GetUncomparedAsync(key, cancellationToken).ConfigureAwait(false) : null;
            string? uncompared = await UncomparedAsync(state).ConfigureAwait(false);
            // One tab at a time loads an entry (the gate above is this page's only). The others wait and show how far it is; then they find the model stored, or go on from where a tab that was closed has stopped.
            if ((!Hit(state) || uncompared != null) && _store is IExclusiveModelStore shared)
            {
                // not at the first try: another tab's sweep, or a removal, has an entry for a moment only
                bool again = false; for (long seen = -1; (alone = await shared.TryHoldAsync(key, cancellationToken).ConfigureAwait(false)) == null; again = true)
                {
                    var other = await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
                    if (again && other.BytesWritten != seen) progress?.Report(new ModelDownloadProgress(seen = other.BytesWritten, other.TotalBytes, true) { InAnotherTab = true });
                    await Task.Delay(250, cancellationToken).ConfigureAwait(false);
                }
                state = await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
                uncompared = await UncomparedAsync(state).ConfigureAwait(false);
            }
            if (uncompared != null) await CompareLaterAsync(url, key, uncompared, cancellationToken).ConfigureAwait(false);

            // Hit: complete, and either from this URL or from nowhere. An empty SourceRef means the entry
            // was handed to the store directly (a torrent stream, a picked file); re-downloading it over
            // HTTP because we cannot prove its origin would defeat the point of storing it.
            // The Hugging Face twin of a models-host URL counts as this URL: both hosts serve the same bytes (every mirrored file was
            // checked sha256 against Hugging Face), and entries written before 2026-10-25 recorded the URL the bytes came from, so
            // every unmirrored model missed and downloaded again on every load (Lore: 2.1 GB per session, 6.9 GB for SDXL).
            if (Hit(state))
            {
                progress?.Report(new ModelDownloadProgress(state.BytesWritten, state.BytesWritten, false));
                return await OpenOrThrowAsync(key, cancellationToken).ConfigureAwait(false);
            }

            // Resume only a partial that was for THIS url. A transient failure is retried in place from the last durable byte (ModelDownloadRetry);
            // each retry re-reads the entry this download wrote, so it resumes with that entry's ETag.
            long resumeFrom = !state.Complete && SameSource(state.SourceRef, url) ? state.BytesWritten : 0;
            bool first = true;
            try
            {
            await ModelDownloadRetry.RunAsync(key, resumeFrom, async from =>
            {
                var s = first ? state : await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
                first = false;
                try { await DownloadAsync(url, key, from, s.ETag, progress, cancellationToken).ConfigureAwait(false); }
                // An aborted request fails with the browser's own error, wherever the download was waiting. Who cancels with a token expects the token's exception (12-23: "Cancel" on the AI Chat page showed
                // "signal is aborted without reason": the segments had no such translation, only the streaming loop).
                catch (Exception ex) when (cancellationToken.IsCancellationRequested && ex is not OperationCanceledException) { throw new OperationCanceledException($"Model download cancelled: {url}", ex, cancellationToken); }
            }, async () => (await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false)).BytesWritten, () => LastRetries++, cancellationToken,
            makeRoom: async held =>
            {
                // a full quota: evict least-recently-used entries other than this one (OpfsModelCache.TrimAsync: partial downloads first) until the rest of
                // this file fits, as far as the cache's own bytes allow
                if (_store is not OpfsModelCache cache) return 0;
                var st = await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
                if (st.TotalBytes > 0)
                {
                    // the store is full NOW, so the rest of this file needs that much evicted: all of it or nothing (a file that cannot fit is streamed, and
                    // the models it would have displaced stay cached). Never this page session's own models (TJ 12-15).
                    long freedForRest = await cache.FreeAtLeastAsync(Math.Max(1, st.TotalBytes - held), new[] { key }, OpfsModelCache.SessionStartMs, cancellationToken).ConfigureAwait(false);
                    LastQuotaEvictedBytes += freedForRest;
                    return freedForRest;
                }
                long need = 64L << 20;   // a source that hides its size: make some room and try
                long stored = await ((IModelStore)cache).GetTotalSizeAsync(cancellationToken).ConfigureAwait(false);
                // never this page session's own models (TJ 12-15): what a session just downloaded is not thrown away to make room for its next model
                var (_, freed) = await cache.TrimAsync(Math.Max(0, stored - need), new[] { key }, OpfsModelCache.SessionStartMs, cancellationToken).ConfigureAwait(false);
                LastQuotaEvictedBytes += freed;
                return freed;
            }).ConfigureAwait(false);
            }
            catch (Exception storeEx) when (StreamUncachedWhenFull && !mustStore && !cancellationToken.IsCancellationRequested && storeEx is ModelStoreFullException or ModelStoreWriteException)
            {
                // ModelStoreWriteException (12-15, Lore): the store failed a write for another reason ("Failed to write data to data pipe" after a quota
                // eviction): the same answer, the run finishes on the uncached stream.
                // Full, and only this session's models (or nothing) are cached: stream THIS model straight from the source instead of failing the run (TJ 12-15,
                // option c); this load reads ranges with fetch, bytes kept in JS. Its partial is REMOVED: on a full store the next download's room-making
                // evicts partials first, so a kept partial was written, evicted and written again every model (Lore, a fresh BrowserStack Mac profile), and
                // the room it holds is room the next file needs.
                var st = await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
                if (st.TotalBytes <= 0) throw;   // a source that hides its size cannot be streamed by ranges
                long heldBytes = storeEx is ModelStoreFullException full ? full.BytesHeld : st.BytesWritten;
                string why = storeEx is ModelStoreFullException ? "storage full and evicting other sessions' models would not make enough room" : $"the cache refused a write ({storeEx.InnerException?.Message ?? storeEx.Message})";
                try { await _store.RemoveAsync(key, cancellationToken).ConfigureAwait(false); } catch { /* best effort: a partial left behind is evictable */ }
                LastStreamedUncached++;
                Console.WriteLine($"[ModelDownload] {key}: {why}: streaming uncached ({st.TotalBytes:N0} bytes; the {heldBytes:N0}-byte partial removed)");
                progress?.Report(new ModelDownloadProgress(st.TotalBytes, st.TotalBytes, false));
                return new FetchRangeStream(url, st.TotalBytes);
            }
            BeforeCompare?.Invoke(key);
            if (_hashed.TryRemove(key, out var hashed) && await CheckAsync(url, key, hashed.Sha256, hashed.WhyNot, cancellationToken).ConfigureAwait(false)) _fetchedFrom.TryRemove(key, out _);
            else await RecordContentIdAsync(key, cancellationToken).ConfigureAwait(false);
            return await OpenOrThrowAsync(key, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            // Here rather than inside DownloadAsync, so the entry cannot survive ANY exit path - success,
            // throw, or cancellation. A stuck entry would show as a download that never finishes in the UI.
            if (_active.TryRemove(key, out _)) ActiveDownloadsChanged?.Invoke();
            try { if (alone != null) await alone.DisposeAsync().ConfigureAwait(false); }
            finally { gate.Release(); }
        }
    }

    private static bool SameSource(string? stored, string url) => stored == url || (stored != null && stored == ModelsHost.GetFallbackUrl(url));

    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, string> _fetchedFrom = new(StringComparer.Ordinal);

    /// <summary>Files up to this size get their sha256 computed from the stored copy when no host publishes one (a small git file: config.json,
    /// tokenizer.json): in JS (<see cref="OpfsModelCache.ComputeSha256Async"/>), which holds the copy in JS memory while it hashes; nothing enters .NET.</summary>
    public static long HashLocallyMaxBytes { get; set; } = 16L * 1024 * 1024;

    /// <summary>
    /// After a completed download, records which bytes the entry holds (<see cref="IContentIdStore"/>), for <see cref="IModelSource.GetContentIdAsync"/>:
    /// the models host's published sha256 when the bytes came from it (its mirror manifest), else the sha256 of the stored copy when it is small. A large
    /// file from Hugging Face gets none here: a branch revision can move, and hashing gigabytes in the browser is not done silently.
    /// </summary>
    private async Task RecordContentIdAsync(string key, CancellationToken ct)
    {
        if (_store is not IContentIdStore ids) return;
        try
        {
            ModelContentId? id = _fetchedFrom.TryRemove(key, out var from) ? await ModelsHost.MirrorContentIdAsync(from).ConfigureAwait(false) : null;
            if (id == null && _store is OpfsModelCache opfs)
            {
                // hashed in JS: a download must not take its bytes into the managed heap (OpfsModelCache_DownloadDoesNotEnterManagedHeap)
                var state = await _store.GetStateAsync(key, ct).ConfigureAwait(false);
                if (state.Complete && state.BytesWritten <= HashLocallyMaxBytes && await opfs.ComputeSha256Async(key).ConfigureAwait(false) is { } sha)
                    id = new ModelContentId(sha, null);
            }
            if (id != null) await ids.SetContentIdAsync(key, id.Value, ct).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Console.WriteLine($"[HttpModelDownloader] {key}: no content id recorded ({ex.Message})");   // the model is fine; only cross-peer sharing of it is off
        }
    }

    /// <summary>
    /// Holds a download in a browser against the sha256 that the models host or Hugging Face publishes, as <see cref="HttpClientModelSource"/> does on the desktop: the bytes are hashed in a worker while they arrive, outside the
    /// .NET heap. A file whose hash is neither of the published ones is removed, and the download fails with an <see cref="IOException"/>. When there is no hash (no worker here, a store that keeps no
    /// <see cref="IHashStateStore">states</see>) or nothing is published, the file stays, and the console says that it was not checked. Default false until its speed is known on phones.
    /// </summary>
    public static bool CheckDownloads { get; set; }

    /// <summary>What <see cref="CheckDownloads"/> found for the most recent download: the sha256 that is published for it too, or null and in <see cref="LastNotChecked"/> why there is none.</summary>
    public string? LastCheckedSha256 { get; private set; }
    /// <summary>Why the most recent download was not checked; null when it was, or when <see cref="CheckDownloads"/> is off.</summary>
    public string? LastNotChecked { get; private set; }

    /// <summary>Tests: called when a file is stored whole and before its hash is compared; what it throws ends the open there, as a page that is closed does.</summary>
    internal static Action<string>? BeforeCompare;

    /// <summary>The finished hash: for the comparison that follows, and in the entry before it counts as complete, for a page that does not live to see it.</summary>
    private async Task KeepHashOfAsync(string key, (string? Sha256, string? WhyNot) hash, CancellationToken ct)
    {
        _hashed[key] = hash;
        if (hash.Sha256 is { } sha && _store is IUncomparedStore marks) await marks.SetUncomparedAsync(key, sha, ct).ConfigureAwait(false);
    }

    /// <summary>Tests: changes a part before it is written, as a bad line or host would.</summary>
    internal static Action<string, long, Uint8Array>? DamagePart;

    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, (string? Sha256, string? WhyNot)> _hashed = new(StringComparer.Ordinal);

    /// <summary>How long the open of a stored model waits for the published hashes, when its own was never compared. Without an answer the model opens, and the next open asks again.</summary>
    internal static TimeSpan CompareLaterWaits { get; set; } = TimeSpan.FromSeconds(5);

    private async Task CompareLaterAsync(string url, string key, string sha, CancellationToken ct)
    {
        if (HuggingFaceFileOf(url) is { } file)
        {
            // both lists are asked for once in a page, so the comparison finds the answers of these two
            var answers = Task.WhenAll(ModelsHost.MirrorContentIdAsync(HuggingFaceClient.GetDownloadUrl(file.Repo, file.Path, file.Revision)), ModelsHost.HuggingFaceContentIdAsync(file.Repo, file.Path, file.Revision));
            if (await Task.WhenAny(answers, Task.Delay(CompareLaterWaits, ct)).ConfigureAwait(false) != answers)
            {
                ct.ThrowIfCancellationRequested(); LastCheckedSha256 = null; LastNotChecked = "the site that publishes it did not answer; the next time this model is opened, it is compared";
                Console.WriteLine($"[HttpModelDownloader] {key}: not checked against a published sha256: {LastNotChecked}"); return;
            }
        }
        await CheckAsync(url, key, sha, null, ct).ConfigureAwait(false);
    }

    /// <summary>The hash of a finished download against what is published for it. The rules are those of HttpClientModelSource.CheckAndRecordAsync. True: it is one of them, and recorded.</summary>
    private async Task<bool> CheckAsync(string url, string key, string? sha, string? whyNot, CancellationToken ct)
    {
        LastCheckedSha256 = LastNotChecked = null;
        if (sha == null) return NotChecked(whyNot ?? "there is no hash");
        if (HuggingFaceFileOf(url) is not { } file) { await SettledAsync().ConfigureAwait(false); return NotChecked("nobody publishes a sha256 for this address"); }
        _fetchedFrom.TryGetValue(key, out var from); bool mirrorServed = from != null && ModelsHost.GetFallbackUrl(from) != null;
        string mirrorUrl = HuggingFaceClient.GetDownloadUrl(file.Repo, file.Path, file.Revision);
        for (int asked = 0; ; asked++)      // a second time with fresh answers: the lists may be older than the file
        {
            if (asked > 0) ModelsHost.AskAgain(file.Repo, file.Revision);
            var mirrored = await ModelsHost.MirrorContentIdAsync(mirrorUrl).ConfigureAwait(false);
            var original = mirrored?.Sha256 == sha ? null : await ModelsHost.HuggingFaceContentIdAsync(file.Repo, file.Path, file.Revision).ConfigureAwait(false);
            if (mirrored?.Sha256 == sha || original?.Sha256 == sha)
            {
                LastCheckedSha256 = sha;
                if (_store is IContentIdStore ids)
                    try { await ids.SetContentIdAsync(key, new ModelContentId(sha, mirrored is { } same && same.Sha256 == sha ? same.Commit : original?.Commit), ct).ConfigureAwait(false); }
                    catch (Exception ex) when (ex is not OperationCanceledException) { Console.WriteLine($"[HttpModelDownloader] {key}: no content id recorded ({ex.Message})"); }     // the model is fine all the same
                await SettledAsync().ConfigureAwait(false);
                return true;
            }
            if (original == null && !(mirrorServed && mirrored != null))
            {
                if (!await ModelsHost.HuggingFaceAnsweredAsync(file.Repo, file.Revision).ConfigureAwait(false)) return NotChecked("the site that publishes it did not answer; the next time this model is opened, it is compared");
                await SettledAsync().ConfigureAwait(false);
                return NotChecked("the source of these bytes publishes no sha256 for them");
            }
            if (asked == 0) continue;
            await _store.RemoveAsync(key, ct).ConfigureAwait(false);
            throw new ModelDamagedException($"{file.Repo}/{file.Path} arrived damaged and was removed: its sha256 is {sha}, published are {string.Join(" and ", new[] { mirrored is { } m ? $"{m.Sha256} (models host)" : null,
                original is { } o ? $"{o.Sha256} (Hugging Face)" : null }.Where(x => x != null))}. Downloading it again may help; if not, something between this computer and the host changes the file.");
        }

        async Task SettledAsync() { if (_store is IUncomparedStore marks) await marks.SetUncomparedAsync(key, null, ct).ConfigureAwait(false); }
        bool NotChecked(string why) { LastNotChecked = why; Console.WriteLine($"[HttpModelDownloader] {key}: not checked against a published sha256: {why}"); return false; }
    }

    /// <summary>Repository, file and revision of an address on the models host or Hugging Face (.../org/repo/resolve/revision/file); null for any other.</summary>
    internal static (string Repo, string Path, string Revision)? HuggingFaceFileOf(string url)
    {
        string plain = url.Split('?', '#')[0];
        foreach (var host in new[] { ModelsHost.BaseUrl, ModelsHost.HuggingFaceBaseUrl })
        {
            var prefix = host.TrimEnd('/') + "/";
            if (host.Length == 0 || !plain.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) continue;
            var seg = plain[prefix.Length..].Split('/');
            if (seg.Length < 5 || seg[0] == "datasets" || seg[2] != "resolve") continue;
            return ($"{seg[0]}/{seg[1]}", Uri.UnescapeDataString(string.Join('/', seg[4..])), Uri.UnescapeDataString(seg[3]));
        }
        return null;
    }

    /// <summary>Bytes of other cached models evicted to make room after a full storage quota, over this downloader's life.</summary>
    public long LastQuotaEvictedBytes { get; private set; }

    /// <summary>Loads served by streaming uncached because the store was full (<see cref="StreamUncachedWhenFull"/>), over this downloader's life.</summary>
    public int LastStreamedUncached { get; private set; }

    /// <summary>
    /// When the store is full and only this page session's models could be evicted, stream the model straight from the source (fetch ranges, bytes kept in JS)
    /// instead of failing the load (TJ 12-15); its partial download is removed. False: such a load fails with <see cref="ModelStoreFullException"/>. Default true.
    /// </summary>
    public bool StreamUncachedWhenFull { get; set; } = true;

    /// <summary>Attempts retried after a transient failure (<see cref="ModelDownloadRetry"/>), over this downloader's life.</summary>
    public int LastRetries { get; private set; }

    /// <summary>
    /// When nothing at all has arrived for this long, the part everything waits for is asked for a second time, and the first answer counts: a connection can go silent without an error. Longer on a line whose parts take long (four times the last one).
    /// The first request goes on, so a slow line loses nothing. Default 15 seconds.
    /// </summary>
    public TimeSpan AskAgainAfter { get; set; } = TimeSpan.FromSeconds(15);

    /// <summary>Tests: the watch of the most recent download attempt.</summary>
    internal RangeWatch? LastWatch;

    /// <summary>Test hook: called before each fetch (an attempt's first request and every range after it) with (key, start byte); a non-null message makes that
    /// fetch fail as a dropped connection would.</summary>
    internal static Func<string, long, string?>? InjectFetchFailure;
    /// <summary>Tests: awaited before a piece from the second on is asked for, so that a download is waiting for it.</summary>
    internal static Func<string, long, Task>? HoldFetch;
    /// <summary>Tests: given the key, an error message to throw from the store write instead of writing (null: write).</summary>
    internal static Func<string, string?>? InjectWriteFailure;

    private async Task<Stream> OpenOrThrowAsync(string key, CancellationToken ct)
        => await _store.OpenReadAsync(key, ct).ConfigureAwait(false)
           ?? throw new IOException($"Store has no readable entry for '{key}' after a successful download.");

    /// <summary>
    /// Bytes pulled per ranged request in the segmented path. One <c>fetch</c> + one
    /// <c>response.bytes()</c> + one store write per segment.
    /// </summary>
    /// <remarks>
    /// 🔴 WHY SEGMENTS INSTEAD OF A CHUNK LOOP. Streaming the body pulls ~20 KB per
    /// <c>reader.Read()</c>, and each iteration crosses .NET-&gt;JS several times (read the result's
    /// value, read its length, copy it into the staging buffer, dispose the chunk, dispose the result).
    /// MEASURED 2026-09-15 on Qwen3-1.7B (1.83 GB) over the hub:
    /// <code>
    ///   DOWNLOAD 43.6s | fetch 29,356 ms | store write 2,211 ms
    ///   90,692 fetch chunks of 20 KiB
    ///   checkpoints  1,178 ms (109)   coalesce Set 1,164 ms   UNATTRIBUTED 9,690 ms
    /// </code>
    /// 9.7 s - 22% of the download - was per-iteration interop, and neither of the two things I first
    /// blamed (checkpointing, the staging copy) accounted for it: both were ~1.2 s. 9,690 ms over 90,692
    /// iterations is 107 us each, which is 4-5 SpawnJS crossings at the 4-19 us a bare crossing measured.
    /// <para>
    /// A 64 MiB segment fetched with <c>response.bytes()</c> is ONE Uint8Array in ONE crossing, so the
    /// whole file costs ~28 iterations instead of 90,692 - and the bytes still never touch the .NET heap.
    /// </para>
    /// <para>
    /// ⚠️ It also keeps everything the chunk loop gave us: progress per segment, a durable checkpoint per
    /// segment (resume granularity is one segment, still durable), and If-Range so a
    /// file that changes mid-download restarts instead of splicing two versions together.
    /// </para>
    /// <para>
    /// ⚠️ THIS IS NOW ONLY THE CEILING - the actual segment is sized by TIME, see
    /// <see cref="TargetSecondsPerSegment"/>. It was a flat 64 MiB until TJ called it (2026-09-15):
    /// *"64mb is kind of big if that is the progress
    /// increment for downloads... js interop calls are not that intensive and good feedback for the user
    /// is better than shaving a few seconds off. not everyone has fiber."* Both halves are right:
    /// <list type="bullet">
    /// <item>On a 2 MB/s link a 64 MiB step is a bar that freezes for <b>32 seconds</b> at a time.</item>
    /// <item>A segment is also the durable checkpoint, so a drop re-downloaded up to 64 MiB - worst
    /// exactly on the connections that drop.</item>
    /// <item>The interop it was buying is measurably nothing. The streaming loop's 9.7 s of interop was
    /// 90,692 iterations = <b>0.107 ms each</b>; 4 MiB segments make a 1.83 GB file 458 requests ≈ 0.05 s.
    /// Optimising that against a frozen progress bar was the wrong trade.</item>
    /// </list>
    /// MEASURED on the 1.83 GB model, same machine and hub, four rules:
    /// <code>
    ///   64 MiB fixed                35.8 s  48.8 MB/s    31 reports
    ///    4 MiB fixed                46.3 s  37.8 MB/s   441 reports   &lt;-- 29% SLOWER
    ///   time-sized, 64 MiB cap      35.0 s  49.9 MB/s    71 reports
    ///   time-sized, 16 MiB cap      35.9 s  48.7 MB/s   113 reports   &lt;-- SHIPPED
    /// </code>
    /// 16 MiB costs nothing measurable against 64 MiB and gives 3.6x the progress updates, so it is the
    /// ceiling. Peak JS memory is <c>SegmentBytes x DownloadParallelism</c> = 64 MiB, down from 256 MiB.
    /// <para>
    /// ⚠️ The ceiling alone is NOT the fix - sizing by time is. A fixed 16 MiB on a 2 MB/s link is still
    /// an 8-second freeze; the time rule picks ~3 MiB there and only reaches this cap when the connection
    /// can actually fill it.
    /// </para>
    /// </para>
    /// </remarks>
    public int SegmentBytes { get; set; } = 16 * 1024 * 1024;   // TJ 2026-09-15: "middle ground... 16mb"

    /// <summary>
    /// Smallest segment the adaptive sizing will pick, and the size of the FIRST bounded range.
    /// </summary>
    /// <remarks>
    /// 🔴 THE BUG THIS EXISTS FOR (2026-09-15, caught by `OpfsModelCache_ProgressFiresDuringDownload` on
    /// all three browser backends): the segmented path reports progress ONCE PER SEGMENT, so a file
    /// smaller than one segment produced exactly two reports - 0% and 100% - and a progress bar that
    /// never moves. The 2 MB test file fit inside a single 64 MiB segment; the 1.83 GB benchmark hid it
    /// completely because 28 segments look like healthy progress. **A granularity chosen for throughput
    /// silently became the granularity of the UI.**
    ///
    /// The first range is issued BEFORE the total is known (that is the point - its 206 Content-Range is
    /// what tells us the total), so it cannot itself be sized from the total. It is therefore this
    /// probe-sized request, and every later segment is sized from the total that came back. One extra
    /// round trip on a multi-GB download is noise; a dead progress bar on every small model is not.
    /// </remarks>
    public int MinSegmentBytes { get; set; } = 512 * 1024;

    /// <summary>
    /// How long ONE segment should take to fetch. This - not a byte count - is what sizes a segment, so
    /// the progress bar updates at roughly this interval on ANY connection.
    /// </summary>
    /// <remarks>
    /// 🔴 SIZING BY BYTES CANNOT SATISFY BOTH ENDS, MEASURED 2026-09-15 on the 1.83 GB model:
    /// <code>
    ///   64 MiB segments   35.8 s  48.8 MB/s   31 reports
    ///    4 MiB segments   46.3 s  37.8 MB/s  441 reports   &lt;-- 29% SLOWER
    /// </code>
    /// The 4 MiB cost is NOT interop (that is 0.107 ms per iteration, nothing). It is per-request latency
    /// and a fresh TCP ramp per range: at 48 MB/s a 4 MiB segment is over in ~100 ms, so the overhead is
    /// most of it. **But that is only true on a fast link.** At 2 MB/s the same 4 MiB segment takes 2 s
    /// and the identical overhead is ~1% - invisible. The variable that actually matters is TIME, and
    /// sizing by time gives both ends what they need:
    /// <list type="bullet">
    /// <item>fast link  -&gt; large segments, full throughput, and the bar still ticks every ~1.5 s
    /// because the whole download is short;</item>
    /// <item>slow link  -&gt; small segments, a bar that moves every ~1.5 s, and finer resume
    /// checkpoints, which is exactly where a dropped connection is likely.</item>
    /// </list>
    /// </remarks>
    public double TargetSecondsPerSegment { get; set; } = 1.5;

    /// <summary>
    /// Segment size from the MEASURED per-connection rate. Each segment is fetched on its own connection,
    /// so bytes/elapsed summed over completed fetches is the right rate for "how long will one more take"
    /// - it is per-connection by construction, which is why the parallel-inflated wall-clock figure does
    /// not distort it. Falls back to <see cref="MinSegmentBytes"/> until there is a sample.
    /// </summary>
    private long EffectiveSegmentBytes()
    {
        if (LastFetchMs <= 0 || LastFetchBytes <= 0) return MinSegmentBytes;
        return SegmentBytesForRate(LastFetchBytes / LastFetchMs, TargetSecondsPerSegment,
                                   MinSegmentBytes, SegmentBytes);
    }

    /// <summary>
    /// The sizing law, as a pure function so it can be gated directly: how many bytes to ask for when one
    /// connection is moving <paramref name="bytesPerMs"/> and a segment should take
    /// <paramref name="targetSeconds"/>. Clamped to [<paramref name="min"/>, <paramref name="max"/>].
    /// </summary>
    /// <remarks>
    /// Public because the behaviour that matters to a user - "the bar moves about every
    /// <paramref name="targetSeconds"/> seconds on ANY connection" - lives entirely here, and a test that
    /// only watches a 2 MB download over a fast LAN cannot observe it.
    /// </remarks>
    public static long SegmentBytesForRate(double bytesPerMs, double targetSeconds, long min, long max)
    {
        if (!(bytesPerMs > 0) || !(targetSeconds > 0)) return min;
        var want = bytesPerMs * targetSeconds * 1000.0;
        if (want <= min) return min;
        if (want >= max) return max;
        return (long)want;
    }

    /// <summary>
    /// Fetch the file as bounded ranges instead of streaming one body. <b>Default FALSE - it MEASURED
    /// SLOWER.</b>
    /// </summary>
    /// <remarks>
    /// 🔴 A NEGATIVE RESULT, KEPT SO IT IS NOT RE-TRIED. Segmenting removes the per-chunk interop the
    /// streaming loop pays (see <see cref="SegmentBytes"/>) and it does remove it - but the download gets
    /// SLOWER overall. MEASURED 2026-09-15, Qwen3-1.7B (1.83 GB) over the hub, same machine, same file:
    /// <code>
    ///                     streaming          segmented 64 MiB
    ///   DOWNLOAD          43.6s 40.1 MB/s    46.6s 37.6 MB/s
    ///     fetch           29.4s 60 MB/s      43.4s 40 MB/s
    ///     store write      2.2s               1.9s
    ///     unattributed     9.7s               0.5s     &lt;-- the interop really did go away
    ///     iterations     90,692                 28
    /// </code>
    /// The 9.7 s of interop vanished exactly as intended, and it bought nothing: fetch throughput fell
    /// from 60 to 40 MB/s and the total rose by 3 s.
    /// <para>
    /// ⚠️ WHY, AND IT IS THE LESSON: one streaming body downloads WHILE we process it. Discrete range
    /// requests serialize - request, wait for the whole segment, write, request again - with no overlap
    /// and a fresh ramp per request. The streaming loop's "29.4 s of fetch" was overlapping with our own
    /// work, so treating it as pure cost and the 9.7 s as pure waste was reading a concurrency window as
    /// a bill. Overlapping the next fetch with the current write would recover the serialization but not
    /// the per-request throughput drop, so it still cannot beat 43.6 s.
    /// </para>
    /// <para>
    /// Kept because it is the correct path for an origin that cannot stream, and because the numbers
    /// above are worth more than the code.
    /// </para>
    /// </remarks>
    public bool UseSegmentedDownload { get; set; } = true;

    /// <summary>
    /// How many ranged requests to keep in flight. 1 = serial, which measured SLOWER than streaming.
    /// </summary>
    /// <remarks>
    /// 🔴 THE HUB LIMIT IS PER-CONNECTION, MEASURED WITH curl FROM THIS MACHINE 2026-09-15:
    /// <code>
    ///   single stream   38.9 MB/s
    ///   4 parallel      23.2 + 22.8 + 13.1 + 13.1 = 72.1 MB/s aggregate
    /// </code>
    /// A single connection leaves more than half the available throughput unused - and the browser's
    /// 40.1 MB/s wall-clock download matches curl's single-stream number exactly, so the transport was
    /// never our code.
    /// <para>
    /// ⚠️ THIS IS WHY PARALLEL HELPS WHERE SEGMENTING ALONE DID NOT. Serial 64 MiB ranges were SLOWER
    /// than streaming (46.6s vs 43.6s) because they removed the overlap a streaming body gets for free.
    /// Parallel ranges add capacity that is provably idle instead of removing work that was overlapping.
    /// </para>
    /// <para>
    /// ⚠️ FETCHED IN PARALLEL, WRITTEN IN ORDER: the store's write stream is sequential, so segments are
    /// requested concurrently and each written only when it is next in sequence. Peak JS memory is about
    /// <c>SegmentBytes x DownloadParallelism</c>.
    /// </para>
    /// </remarks>
    public int DownloadParallelism { get; set; } = 4;

    private async Task DownloadAsync(string url, string key, long resumeFrom, string? knownETag,
        IProgress<ModelDownloadProgress>? progress, CancellationToken ct)
    {
        // The entry records the REQUESTED url (sourceRef): GetOrDownloadAsync recognises a hit by it. The bytes may come from elsewhere: a file the models
        // host does not mirror (its mirrors.json says so) goes straight to Hugging Face, and a failed request falls back there.
        string sourceRef = url;
        url = await ModelsHost.PreferredUrlAsync(url).ConfigureAwait(false);
        var headers = new Dictionary<string, string>();
        // Segmented: ask for a BOUNDED range from the start, so the first response is a 206 carrying
        // Content-Range (which gives the true total) and a body small enough to take in one
        // response.bytes(). An origin that ignores Range answers 200 with the whole body and we fall
        // back to the streaming chunk loop below, exactly as before.
        if (UseSegmentedDownload && SegmentBytes > 0)
        {
            // Probe-sized, NOT SegmentBytes: see MinSegmentBytes. The total is unknown here, and a
            // first range big enough to swallow a small file entirely is what killed the progress bar.
            headers["Range"] = $"bytes={resumeFrom}-{resumeFrom + MinSegmentBytes - 1}";
            if (!string.IsNullOrEmpty(knownETag)) headers["If-Range"] = knownETag!;
        }
        else if (resumeFrom > 0)
        {
            headers["Range"] = $"bytes={resumeFrom}-";
            // If the origin's copy changed since our partial was written it answers 200 with the whole body
            // instead of 206, and we start over rather than splicing two different files together.
            if (!string.IsNullOrEmpty(knownETag)) headers["If-Range"] = knownETag!;
        }

        // 🔴 Cancellation must reach the NETWORK, not just this loop. Checking the token between chunks
        // leaves the HTTP request itself running: the browser keeps pulling the body, the connection and
        // bandwidth stay committed, and a cancel during a multi-GB model frees nothing. An AbortController
        // wired to the token aborts the fetch itself, and also unblocks a `reader.Read()` that is parked on
        // a stalled origin - which a token check between chunks can never do, because it never gets to run.
        // The first response may be asked for twice (RangeWatch), so each request has a controller of its own; the one that answers keeps it until its body is read.
        using var firstRequests = new Requests();
        var watch = LastWatch = new RangeWatch(AskAgainAfter);

        // Fetch from the RUNTIME, not from `window`: there is no `window` in a worker, and a model SHOULD be
        // loadable from a worker. SpawnJSRuntime.Fetch calls fetch() on whatever the global scope is.
        async Task<(Response Response, string From, string Landed)> FetchFirstAsync(string from)
        {
            if (InjectFetchFailure?.Invoke(key, resumeFrom) is string injected) throw new Exception(injected);   // tests: a dropped connection
            return await FetchFirstCoreAsync(from).ConfigureAwait(false);
        }
        // A models host that takes the request and then says nothing would be asked for ever: only an error led to Hugging Face (Data, 2026-12-29). So the second request of a NEW download goes there. The first one goes on, and
        // an error of the second source does not count while the first may still answer. A download that has bytes already stays with its source.
        Task<(Response Response, string From, string Landed)> FetchFirstCoreAsync(string from) => watch.RunAsync(async (again, stop) =>
        {
            string? twin = again && resumeFrom == 0 ? ModelsHost.GetFallbackUrl(from) : null;
            if (again) SayAskedAgain(resumeFrom, twin);
            var send = twin == null ? headers : headers.Where(h => h.Key != "If-Range").ToDictionary(h => h.Key, h => h.Value);
            bool ranged = send.ContainsKey("Range");
            var ask = new FetchOptions
            {
                Headers = send.Count > 0 ? send : null,
                Signal = firstRequests.Add(ct, stop),
                Cache = ranged ? "no-store" : null,      // BrowserCache.RangeNoStore
            };
            var (answer, at) = ranged ? await RangeFetch.AskAsync(_js, twin ?? from, ask).ConfigureAwait(false) : (await _js.Fetch(twin ?? from, ask).ConfigureAwait(false), twin ?? from);
            if (twin == null || answer.Ok) return (Response: answer, From: twin ?? from, Landed: at);
            int said = (int)answer.Status; answer.Dispose();
            throw new HttpRequestException($"{twin}: {said}", null, (System.Net.HttpStatusCode)said);
        }, () => true, late => late.Response.Dispose(), ct);
        void SayAskedAgain(long at, string? elsewhere = null) => Console.WriteLine($"[ModelDownload] {key}: nothing arrived for {watch.LimitMs / 1000:F0} s, the part at byte {at:N0} is asked for again{(elsewhere == null ? "" : ", at " + new Uri(elsewhere).Host)}");

        Response? response = null; string landed = url;
        string? fallbackUrl = ModelsHost.GetFallbackUrl(url);
        string? failure = null;
        try
        {
            (response, var from, landed) = await FetchFirstAsync(url).ConfigureAwait(false);
            if (from != url) { ModelsHost.ReportFallback(url, from, "no answer"); url = from; fallbackUrl = null; }
            if (fallbackUrl != null && !response.Ok && ModelsHost.ShouldFallBack((System.Net.HttpStatusCode)(int)response.Status))
            {
                failure = $"HTTP {(int)response.Status}";
                response.Dispose(); response = null;
            }
        }
        catch (Exception ex) when (ct.IsCancellationRequested)
        {
            // An aborted fetch surfaces as a JS AbortError. Callers cancel with a token and expect the
            // token's exception, so translate rather than leaking the transport's error type.
            throw new OperationCanceledException($"Model download cancelled: {url}", ex, ct);
        }
        catch (Exception ex) when (fallbackUrl != null)
        {
            failure = ex.Message;   // fetch() rejects on a network error, a CORS refusal or a TLS failure; Hugging Face is a second chance
        }
        if (response == null)
        {
            // The models host could not give the file. Hugging Face has the same path layout, so try its twin, ONCE and only here at the
            // start: a later segment carries validators (If-Range) of the first source, so a download never changes source half way.
            ModelsHost.ReportFallback(url, fallbackUrl!, failure ?? "no response");
            url = fallbackUrl!;
            try { (response, _, landed) = await FetchFirstAsync(url).ConfigureAwait(false); }
            catch (Exception ex) when (ct.IsCancellationRequested)
            {
                throw new OperationCanceledException($"Model download cancelled: {url}", ex, ct);
            }
        }
        using var _response = response;
        _fetchedFrom[key] = url;   // the host the bytes come from (the models host, or Hugging Face after a fallback): what a content id may be claimed from

        // fetch() does NOT throw on 404/500 - it resolves with Ok=false and an ERROR BODY. Nothing is opened
        // or written before this check, so a failed response can never reach the store.
        if (!response.Ok)
            throw new HttpRequestException(
                $"Model download failed: {(int)response.Status} {response.StatusText} for {url}", null, (System.Net.HttpStatusCode)(int)response.Status);

        var status = (int)response.Status;
        var resumed = resumeFrom > 0 && status == 206;
        if (resumeFrom > 0 && status != 206)
            resumeFrom = 0;   // origin ignored the Range, or If-Range failed: take the full body

        long total;
        bool totalExact, encoded;
        string? etag;
        using (var respHeaders = response.Headers)
        {
            total = ParseTotalBytes(respHeaders, resumeFrom, status, out totalExact);
            // hidden cross-origin (not CORS-safelisted): absent proves nothing, so a longer body than Content-Length is accepted too
            encoded = NullIfEmpty(respHeaders.Get("content-encoding")) != null;
            etag = NullIfEmpty(respHeaders.Get("etag"));
        }

        await _store.SetStateAsync(key, sourceRef, total, resumeFrom, false, etag, ct).ConfigureAwait(false);

        var tracker = new Tracker
        {
            Url = url, Received = resumeFrom, Total = total, Resumed = resumed,
            StartedAt = Environment.TickCount64, StartReceived = resumeFrom,
        };
        _active[key] = tracker;
        ActiveDownloadsChanged?.Invoke();

        long received = resumeFrom;   // pulled off the network
        long written = resumeFrom;    // durable in the store (lags `received` while buffering)

        // Report ONCE up front, as soon as the total is known and before a single byte is read. Without
        // this a caller cannot render a progress bar at all until the first interval elapses - and for a
        // file that finishes faster than ProgressIntervalMs the ONLY report was the final 100%, which is
        // indistinguishable from no progress reporting at all. It also hands the UI the total immediately.
        progress?.Report(new ModelDownloadProgress(received, total, resumed));

        // Deliberately NOT `TickCount64`: seeding with "now" suppressed the first in-loop report for a
        // whole interval. Seeding a full interval in the past means the next chunk reports immediately, so
        // a short download still produces real intermediate progress.
        var lastReport = Environment.TickCount64 - ProgressIntervalMs;
        var lastCheckpoint = written;
        ResetTransferCensus();
        LastResolveRequests = 1;
        // Where the segments go: the first response's final URL (fetch followed the redirect). Hugging Face answers /resolve/ with a 302 to a signed CDN URL
        // and counts every /resolve/ request against its resolver limit (3,000 per 5 minutes per client): segments sent to `url` each cost one (2026-11-19,
        // Lore). A segment that fails on it resolves again (a signed URL expires).
        string rangeUrl = landed;
        long chunkCount = 0, writeCount = 0;
        Uint8Array? writeBuffer = null;
        long bufferFill = 0;

        var dest = await _store.OpenWriteAsync(key, resumeFrom, ct).ConfigureAwait(false);
        await using (dest.ConfigureAwait(false))
        {
            using var hash = CheckDownloads ? await DownloadHash.BeginAsync(_store, key, resumeFrom, ct).ConfigureAwait(false) : null;
            // behind a checkpoint, in this loop only: the hash itself runs beside it (IHashStateStore)
            async Task KeepHashAsync() { if (hash?.TakeState() is { } state && _store is IHashStateStore states) await states.AddHashStateAsync(key, state, ct).ConfigureAwait(false); }
            // ── SEGMENTED PATH: one fetch + one response.bytes() + one store write per 64 MiB ────────
            // Taken only when the origin honoured the bounded Range (206). Otherwise fall through to the
            // streaming loop, which is unchanged and remains the fallback for origins without ranges.
            if (UseSegmentedDownload && SegmentBytes > 0 && status == 206)
            {
                // Fetch segments CONCURRENTLY, write them IN ORDER. The store's write stream is
                // sequential, so a completed later segment waits its turn; the win is purely that the
                // network has several requests outstanding at once (see DownloadParallelism).
                async Task<Uint8Array> FetchSegmentAsync(long start, long len, CancellationToken stop)
                {
                    var h = new Dictionary<string, string>
                    {
                        ["Range"] = $"bytes={start}-{start + len - 1}",
                    };
                    // If-Range: a file that changed underneath us answers 200, and we fail loudly rather
                    // than splicing two different versions together.
                    if (!string.IsNullOrEmpty(etag)) h["If-Range"] = etag!;

                    if (InjectFetchFailure?.Invoke(key, start) is string injected) throw new Exception(injected);   // tests: a dropped connection
                    if (HoldFetch is { } hold) await hold(key, start).ConfigureAwait(false);
                    stop.ThrowIfCancellationRequested();
                    using var own = new Requests(); var signal = own.Add(stop);
                    var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    if (rangeUrl == url) LastResolveRequests++;   // a source that did not redirect: every segment goes to it
                    var (r, _) = await RangeFetch.AskAsync(_js, rangeUrl, new FetchOptions { Headers = h, Signal = signal, Cache = "no-store" }).ConfigureAwait(false);
                    if (!r.Ok && (int)r.Status != 416 && rangeUrl != url)
                    {
                        // the resolved URL failed (a signed URL expires): resolve again through the source and use where it lands now
                        r.Dispose();
                        LastResolveRequests++;
                        (r, string now) = await RangeFetch.AskAsync(_js, url, new FetchOptions { Headers = h, Signal = signal, Cache = "no-store" }).ConfigureAwait(false);
                        if (r.Ok) rangeUrl = now;
                    }
                    using (r)
                    {
                        if ((int)r.Status == 416 && total <= 0) return new Uint8Array(0);   // past the end of a file whose size the host hides
                        if (!r.Ok)
                            throw new HttpRequestException(
                                $"Model download failed mid-file: {(int)r.Status} {r.StatusText} " +
                                $"for {url} at byte {start}", null, (System.Net.HttpStatusCode)(int)r.Status);
                        if ((int)r.Status != 206)
                            throw new IOException(
                                $"Origin stopped honouring Range at byte {start} for {url} " +
                                $"(status {(int)r.Status}). The file may have changed mid-download; the " +
                                "partial is checkpointed, so a retry resumes from the last durable byte.");
                        var bytes = await r.Bytes().ConfigureAwait(false);
                        AddFetch((System.Diagnostics.Stopwatch.GetTimestamp() - t0)
                                 * (1000.0 / System.Diagnostics.Stopwatch.Frequency), bytes.Length);
                        return bytes;
                    }
                }

                using var ranges = CancellationTokenSource.CreateLinkedTokenSource(ct);
                long awaited = resumeFrom;      // the start of the range everything waits for: only that one is asked for twice
                Task<Uint8Array> WatchedSegmentAsync(long start, long len) => watch.RunAsync((again, stop) => { if (again) SayAskedAgain(start); return FetchSegmentAsync(start, len, stop); }, () => awaited == start, late => late.Dispose(), ranges.Token);
                var inFlight = new Queue<(long Start, long Requested, Task<Uint8Array> Data)>();
                // The first segment's response is already in hand - consume it as segment 0.
                var firstT0 = System.Diagnostics.Stopwatch.GetTimestamp();
                var firstBytes = await watch.RunAsync(async (again, stop) =>
                {
                    if (again) { SayAskedAgain(resumeFrom); return await FetchSegmentAsync(resumeFrom, MinSegmentBytes, stop).ConfigureAwait(false); }
                    using var giveUp = stop.Register(firstRequests.Abort); return await response.Bytes().ConfigureAwait(false);
                }, () => true, late => late.Dispose(), ct).ConfigureAwait(false);
                AddFetch((System.Diagnostics.Stopwatch.GetTimestamp() - firstT0)
                         * (1000.0 / System.Diagnostics.Stopwatch.Frequency), firstBytes.Length);
                inFlight.Enqueue((resumeFrom, MinSegmentBytes, Task.FromResult(firstBytes)));
                if (total <= 0 && firstBytes.Length < MinSegmentBytes) { total = resumeFrom + firstBytes.Length; tracker.Total = total; }   // the first range reached the end

                long nextRequestAt = resumeFrom + firstBytes.Length;
                // NOW the total is known (the first 206 carried Content-Range), so size the rest of the
                // segments to produce a bar with real steps instead of one 64 MiB jump.
                int parallel = Math.Max(1, DownloadParallelism);
                while (inFlight.Count < parallel && (total <= 0 || nextRequestAt < total))
                {
                    var seg = EffectiveSegmentBytes();
                    inFlight.Enqueue((nextRequestAt, seg, WatchedSegmentAsync(nextRequestAt, seg)));
                    nextRequestAt += seg;
                }

                try
                {
                    bool atEnd = false;      // unknown total: a short or empty segment ended the file
                    while (inFlight.Count > 0)
                    {
                        ct.ThrowIfCancellationRequested();
                        var (segStart, segRequested, segTask) = inFlight.Dequeue(); awaited = segStart;
                        using var segBytes = await segTask.ConfigureAwait(false);
                        var segLen = segBytes.Length;
                        if (atEnd)
                        {
                            if (segLen > 0) throw new IOException($"Origin sent a short range before byte {segStart} of {url} and more data after it: the file cannot be assembled.");
                            continue;
                        }
                        // the segments are written back to back, so each one must be exactly the bytes asked for
                        long segExpected = total > 0 ? Math.Min(segRequested, total - segStart) : segRequested;
                        if (segLen != segExpected && (total > 0 || segLen > segExpected))
                            throw new IOException($"Model download of {url}: the range at byte {segStart} returned {segLen} bytes, expected {segExpected}.");
                        if (segLen < segExpected) atEnd = true;      // unknown total
                        if (segLen == 0) continue;

                        DamagePart?.Invoke(key, segStart, segBytes);
                        await WriteChunkAsync(key, dest, segBytes, ct).ConfigureAwait(false);
                        if (hash != null) await hash.AppendAsync(segBytes, true).ConfigureAwait(false);     // written: the array itself can go to the hash
                        writeCount++;
                        written += segLen;
                        received += segLen;

                        // Durable checkpoint per segment - resume granularity is SegmentBytes.
                        var _cT0 = System.Diagnostics.Stopwatch.GetTimestamp();
                        await dest.FlushAsync(ct).ConfigureAwait(false);
                        await _store.SetStateAsync(key, sourceRef, total, written, false, etag, ct).ConfigureAwait(false);
                        await KeepHashAsync().ConfigureAwait(false);
                        LastCheckpointMs += (System.Diagnostics.Stopwatch.GetTimestamp() - _cT0)
                                            * (1000.0 / System.Diagnostics.Stopwatch.Frequency);
                        LastCheckpoints++;

                        tracker.Received = received;
                        progress?.Report(new ModelDownloadProgress(received, total, resumed));
                        ActiveDownloadsChanged?.Invoke();

                        if (total > 0 && received >= total) break;
                        // Top the pipeline back up.
                        if (!atEnd && (total <= 0 || nextRequestAt < total))
                        {
                            // Re-sized per request, so the segment tracks the connection as it ramps up
                            // (or degrades) instead of being fixed by the first sample.
                            var seg = EffectiveSegmentBytes();
                            inFlight.Enqueue((nextRequestAt, seg, WatchedSegmentAsync(nextRequestAt, seg)));
                            nextRequestAt += seg;
                        }
                    }
                }
                finally
                {
                    // Drain anything still outstanding so a failure cannot leave fetches running. Stopped first: a silent one would keep the failure from being reported.
                    ranges.Cancel();
                    while (inFlight.Count > 0)
                    {
                        try { (await inFlight.Dequeue().Data.ConfigureAwait(false)).Dispose(); }
                        catch { /* already failing; nothing to add */ }
                    }
                }

                await dest.FlushAsync(ct).ConfigureAwait(false);
                if (total > 0 && written != total)
                {
                    await _store.SetStateAsync(key, sourceRef, total, written, false, etag, ct).ConfigureAwait(false);
                    throw new IOException($"Model download truncated for {url}: got {written} of {total} bytes. The partial entry was kept and the next attempt will resume it.");
                }
                total = written;     // the host hid the size: it is what arrived
                if (hash != null) await KeepHashOfAsync(key, await hash.FinishAsync(written).ConfigureAwait(false), ct).ConfigureAwait(false);
                await _store.SetStateAsync(key, sourceRef, total, written, true, etag, ct).ConfigureAwait(false);
                progress?.Report(new ModelDownloadProgress(received, total, resumed));
                LastDownloadChunks = LastFetchChunks;
                LastDownloadWrites = writeCount;
                LastDownloadBytes = written - resumeFrom;
                _active.TryRemove(key, out _);
                ActiveDownloadsChanged?.Invoke();
                return;
            }

            using var body = response.Body ?? throw new InvalidOperationException($"Response for {url} had no body.");
            using var reader = body.GetReader();
            try
            {
                while (true)
                {
                    if (ct.IsCancellationRequested)
                    {
                        await reader.Cancel().ConfigureAwait(false);
                        ct.ThrowIfCancellationRequested();
                    }

                    var _fetchT0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    using var result = await reader.Read().ConfigureAwait(false);
                    AddFetch((System.Diagnostics.Stopwatch.GetTimestamp() - _fetchT0)
                             * (1000.0 / System.Diagnostics.Stopwatch.Frequency),
                             result.Done || result.Value == null ? 0 : result.Value.Length);
                    if (result.Done) break;

                    // 🔴 The chunk stays a JS Uint8Array from here to the store. Never ReadBytes() it.
                    using var chunk = result.Value;
                    if (chunk == null) continue;
                    var chunkLength = chunk.Length;
                    if (chunkLength == 0) continue;
                    chunkCount++;

                    if (WriteBufferSize <= 0 || chunkLength >= WriteBufferSize)
                    {
                        await FlushAsync().ConfigureAwait(false);   // keep byte order
                        await WriteChunkAsync(key, dest, chunk, ct).ConfigureAwait(false);
                        if (hash != null) await hash.AppendAsync(chunk, true).ConfigureAwait(false);
                        writeCount++;
                        written += chunkLength;
                    }
                    else
                    {
                        if (bufferFill + chunkLength > WriteBufferSize) await FlushAsync().ConfigureAwait(false);
                        // TypedArray.set: a JS-side copy into the staging buffer, no managed array involved.
                        var _coT0 = System.Diagnostics.Stopwatch.GetTimestamp();
                        writeBuffer ??= new Uint8Array(WriteBufferSize);
                        writeBuffer.Set(chunk, bufferFill);
                        LastCoalesceMs += (System.Diagnostics.Stopwatch.GetTimestamp() - _coT0)
                                          * (1000.0 / System.Diagnostics.Stopwatch.Frequency);
                        bufferFill += chunkLength;
                    }
                    received += chunkLength;

                    // Checkpoint only what is DURABLE - `written`, never `received`. A resume trusts this.
                    if (written - lastCheckpoint >= CheckpointInterval)
                    {
                        var _cpT0 = System.Diagnostics.Stopwatch.GetTimestamp();
                        await dest.FlushAsync(ct).ConfigureAwait(false);
                        await _store.SetStateAsync(key, sourceRef, total, written, false, etag, ct).ConfigureAwait(false);
                        await KeepHashAsync().ConfigureAwait(false);
                        LastCheckpointMs += (System.Diagnostics.Stopwatch.GetTimestamp() - _cpT0)
                                            * (1000.0 / System.Diagnostics.Stopwatch.Frequency);
                        LastCheckpoints++;
                        lastCheckpoint = written;
                    }

                    tracker.Received = received;

                    var now = Environment.TickCount64;
                    if (now - lastReport >= ProgressIntervalMs)
                    {
                        progress?.Report(new ModelDownloadProgress(received, total, resumed));
                        // Same cadence for the shared view, so a cache UI refreshes without polling and
                        // without a JS crossing per chunk.
                        ActiveDownloadsChanged?.Invoke();
                        lastReport = now;
                    }
                }

                await FlushAsync().ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                // Record only what actually landed. The staging buffer is deliberately NOT flushed: a
                // failure mid-fill leaves its tail indeterminate, and writing it would corrupt the resume.
                // CancellationToken.None on purpose - this bookkeeping is exactly what a CANCELLED download
                // needs, so passing the cancelled token would skip it and throw away the resume point.
                try
                {
                    await dest.FlushAsync(CancellationToken.None).ConfigureAwait(false);
                    await _store.SetStateAsync(key, sourceRef, total, written, false, etag, CancellationToken.None)
                        .ConfigureAwait(false);
                }
                catch { /* the original failure is the one worth reporting */ }

                // An aborted read surfaces as a JS AbortError; callers cancelled with a token and expect
                // the token's exception.
                if (ct.IsCancellationRequested && ex is not OperationCanceledException)
                    throw new OperationCanceledException($"Model download cancelled: {url}", ex, ct);
                throw;
            }
            finally
            {
                writeBuffer?.Dispose();
            }

            await dest.FlushAsync(ct).ConfigureAwait(false);
            if (hash != null) await KeepHashOfAsync(key, await hash.FinishAsync(written).ConfigureAwait(false), ct).ConfigureAwait(false);

            async Task FlushAsync()
            {
                if (bufferFill == 0 || writeBuffer == null) return;
                if (bufferFill == WriteBufferSize)
                {
                    await WriteChunkAsync(key, dest, writeBuffer, ct).ConfigureAwait(false);
                    if (hash != null) await hash.AppendAsync(writeBuffer, false).ConfigureAwait(false);     // it is filled again
                }
                else
                {
                    // SubArray is a VIEW onto the same storage - writes the filled prefix, copies nothing.
                    using var view = writeBuffer.SubArray(0, bufferFill);
                    await WriteChunkAsync(key, dest, view, ct).ConfigureAwait(false);
                    if (hash != null) await hash.AppendAsync(view, false).ConfigureAwait(false);
                }
                writeCount++;
                written += bufferFill;
                bufferFill = 0;
            }
        }

        LastDownloadChunks = chunkCount;
        LastDownloadWrites = writeCount;
        LastDownloadBytes = received - resumeFrom;

        // A short read is a truncated download, not a model. Leave the entry incomplete so the next attempt
        // resumes it, rather than caching it and failing much later inside a proto reader.
        if (total > 0 && written != total && (totalExact || (written < total && !encoded)))
        {
            await _store.SetStateAsync(key, sourceRef, total, written, false, etag, ct).ConfigureAwait(false);
            throw new IOException(
                $"Model download truncated for {url}: got {written} of {total} bytes. " +
                "The partial entry was kept and the next attempt will resume it.");
        }

        total = written;   // the bytes stored: a compressed Content-Length was only a hint
        await _store.SetStateAsync(key, sourceRef, total, written, true, etag, ct).ConfigureAwait(false);
        progress?.Report(new ModelDownloadProgress(received, total, resumed));
    }

    /// <summary>
    /// Write a JS-side chunk to the store's stream without a managed copy when the stream supports it.
    /// </summary>
    /// <remarks>An <c>IJSWriteStream</c> takes the <see cref="Uint8Array"/> directly. Anything else is a
    /// non-JS store (a desktop file store), where a managed copy is the only option and is correct.</remarks>
    private static async Task WriteChunkAsync(string key, Stream dest, Uint8Array chunk, CancellationToken ct)
    {
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        try
        {
            if (InjectWriteFailure?.Invoke(key) is string injected) throw new Exception(injected);   // tests: the store refuses a write
            if (dest is SpawnDev.SpawnJS.Toolbox.IJSWriteStream js)
            {
                await js.WriteUint8ArrayAsync(chunk, ct).ConfigureAwait(false);
                return;
            }
            await dest.WriteAsync(chunk.ReadBytes(), ct).ConfigureAwait(false);
        }
        catch (Exception ex) when (!ct.IsCancellationRequested && ex is not OperationCanceledException && !ModelDownloadRetry.IsQuotaExceeded(ex))
        {
            // a full quota keeps its own path (evict, resume); any other refused write is the STORE failing, not the network: see ModelStoreWriteException.
            // SAFARI WITH A FULL DISK COMES THIS WAY: no QuotaExceededError there, but InvalidStateError ("Failed to write to file") at a write and UnknownError ("... unknown transient reason (e.g. out of memory)") when a file is opened, while
            // navigator.storage still promises 82 GB (seen on a Mac with Safari 27, 2026-12-24). It could be another failure, too, so no other model is evicted for it.
            throw new ModelStoreWriteException($"The model cache could not store {key}: {ex.Message}", ex);
        }
        finally
        {
            AddStoreWrite((System.Diagnostics.Stopwatch.GetTimestamp() - t0)
                          * (1000.0 / System.Diagnostics.Stopwatch.Frequency));
        }
    }

    /// <summary>
    /// Total file size from the response headers. For a 206 that is the total after the '/' in
    /// <c>Content-Range: bytes A-B/TOTAL</c>; a 206's Content-Length is the PART length, never the file size.
    /// </summary>
    private static long ParseTotalBytes(Headers headers, long resumeFrom, int status, out bool exact)
    {
        exact = false;
        var contentRange = headers.Get("content-range");
        if (!string.IsNullOrEmpty(contentRange))
        {
            var slash = contentRange.LastIndexOf('/');
            if (slash >= 0 && long.TryParse(contentRange[(slash + 1)..].Trim(), out var fromRange))
            {
                exact = true;
                return fromRange;
            }
        }
        // A 206 whose Content-Range is hidden (not CORS-safelisted: GitHub Pages cross-origin): its Content-Length is this PART. Taking it as the file's size ended the download
        // after the first segment and marked a 14 MB model complete at 512 KB. The size is unknown; the segments find the end.
        if (status == 206) return -1;
        // a hint only: the COMPRESSED size when the response is content-encoded, while fetch hands back decoded bytes
        var contentLength = headers.Get("content-length");
        if (!string.IsNullOrEmpty(contentLength) && long.TryParse(contentLength, out var len))
            return resumeFrom + len;
        return -1;
    }

    /// <summary>Requests that can be aborted: by the tokens they were added with, or all together.</summary>
    internal sealed class Requests : IDisposable
    {
        private readonly List<IDisposable> _ends = new(); private readonly List<AbortController> _open = new();
        public AbortSignal Add(params CancellationToken[] stops)
        {
            var abort = new AbortController(); var signal = abort.Signal; _open.Add(abort);
            foreach (var stop in stops) _ends.Add(stop.Register(() => Abort(abort)));
            _ends.Add(signal); _ends.Add(abort); return signal;
        }
        public void Abort() { foreach (var abort in _open) Abort(abort); }
        private static void Abort(AbortController abort) { try { abort.Abort(); } catch { /* already gone */ } }
        public void Dispose() { foreach (var end in _ends) end.Dispose(); }
    }

    private SemaphoreSlim GetGate(string key)
    {
        lock (_keyGates)
        {
            if (!_keyGates.TryGetValue(key, out var gate))
                _keyGates[key] = gate = new SemaphoreSlim(1, 1);
            return gate;
        }
    }

    private static string? NullIfEmpty(string? value) => string.IsNullOrEmpty(value) ? null : value;
}
