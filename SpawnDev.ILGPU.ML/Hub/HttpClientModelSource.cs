namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// Serves models over HTTP from the SpawnDev models host (Hugging Face as the fallback) into an <see cref="IResumableModelStore"/>, using
/// <see cref="HttpClient"/> - the desktop counterpart to <see cref="HubModelSource"/>.
/// </summary>
/// <remarks>
/// <para>
/// Same job, same store contract, different transport: <see cref="HubModelSource"/> uses the browser's
/// <c>fetch</c> so the payload can stay in JS, which is meaningless on desktop. Pair this with
/// <see cref="FileModelStore"/> and a console app gets resumable, cancellable, cached model delivery with
/// no WebTorrent and no browser.
/// </para>
/// <para>
/// ⚠️ The models host first, never huggingface.co directly: it keeps us out of HuggingFace's rate limiter, and the
/// download falls back to Hugging Face by itself when the host cannot give a file (<see cref="ModelsHost"/>).
/// </para>
/// </remarks>
public class HttpClientModelSource : ICachingModelSource
{
    /// <summary>Checkpoint the resume point every this many bytes.</summary>
    private const long CheckpointInterval = 8L * 1024 * 1024;

    private readonly HttpClient _http;
    private readonly IResumableModelStore _store;
    private readonly Dictionary<string, SemaphoreSlim> _keyGates = new();

    /// <summary>Copy buffer / write size. 16 MiB matches ILGPU's stream chunk default.</summary>
    public int BufferSize { get; set; } = 16 * 1024 * 1024;

    /// <summary>Minimum gap between progress reports. The final report is always sent.</summary>
    public int ProgressIntervalMs { get; set; } = 100;

    /// <summary>
    /// How long a download may wait for the next bytes before the connection counts as broken and the file is asked for again from the bytes already
    /// stored. It starts again with every chunk that arrives, so a slow line never trips it. Without it a host that stopped sending in the middle of a file
    /// held the download, and everyone waiting for it, forever (<see cref="HttpClient.Timeout"/> ends with the headers).
    /// </summary>
    public TimeSpan StallTimeout { get; set; } = StallLimitedStream.DefaultLimit;

    /// <summary>Git revision requested (only <c>main</c> is on the models host; any other comes from Hugging Face).</summary>
    public string Revision { get; set; } = "main";

    /// <summary>The store being filled, for listing, sizing and eviction.</summary>
    public IModelStore Store => _store;

    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, ActiveModelDownload> _active = new();

    /// <inheritdoc/>
    public IReadOnlyList<ActiveModelDownload> ActiveDownloads => _active.Values.ToList();

    /// <summary>Create a source over <paramref name="http"/> filling <paramref name="store"/>.</summary>
    public HttpClientModelSource(HttpClient http, IResumableModelStore store)
    {
        _http = http ?? throw new ArgumentNullException(nameof(http));
        _store = store ?? throw new ArgumentNullException(nameof(store));
    }

    /// <summary>Create a source over a <see cref="FileModelStore"/> at the default per-user location.</summary>
    public HttpClientModelSource(HttpClient http) : this(http, FileModelStore.Default()) { }

    /// <summary>
    /// After a completed download: the sha256 of the stored copy (a few seconds for a multi-GB file on a desktop, against minutes of download) is held against the ones that are published for the file, the mirror manifest's and
    /// Hugging Face's own, and recorded as the entry's content id (<see cref="IContentIdStore"/>). Bytes that are neither of the two are not the model: a damaged download would load, and give wrong results or none. The entry is then
    /// removed and an <see cref="IOException"/> says so. Nothing is downloaded a second time unasked. Kept without a check: a file no sha256 is published for (small git files), and one whose hosts give no answer. The latter stays marked
    /// (<see cref="IUncomparedStore"/>), so the next open compares it, as it does when the app was ended in here.
    /// </summary>
    /// <param name="hashed">The sha256 of the stored bytes when an earlier open has computed it already, else null</param>
    private async Task CheckAndRecordAsync(string repoId, string filePath, string key, string url, string? hashed, CancellationToken ct)
    {
        BeforeCompare?.Invoke(key);
        string sha = hashed ?? "";
        if (hashed == null)
        await using (var s = await _store.OpenReadAsync(key, ct).ConfigureAwait(false))
        {
            if (s == null) return;
            sha = Convert.ToHexStringLower(await System.Security.Cryptography.SHA256.HashDataAsync(s, ct).ConfigureAwait(false));
        }
        _fetchedFrom.TryRemove(key, out var from); bool mirrorServed = from != null && ModelsHost.GetFallbackUrl(from) != null;
        ModelContentId? mirrored = null, original = null; bool known = false;
        for (int asked = 0; asked < 2 && !known; asked++)       // a second time with fresh answers: the lists may be older than the file
        {
            if (asked > 0) ModelsHost.AskAgain(repoId, Revision);
            mirrored = await ModelsHost.MirrorContentIdAsync(url).ConfigureAwait(false); original = mirrored?.Sha256 == sha ? null : await ModelsHost.HuggingFaceContentIdAsync(repoId, filePath, Revision).ConfigureAwait(false);
            known = mirrored?.Sha256 == sha || original?.Sha256 == sha;
            if (!known && original == null && !(mirrorServed && mirrored != null)) break;       // the source of these bytes says nothing about them
            if (!known && asked == 1)
            {
                await _store.RemoveAsync(key, ct).ConfigureAwait(false);
                throw new IOException($"{repoId}/{filePath} arrived damaged and was removed: its sha256 is {sha}, published are {string.Join(" and ", new[] { mirrored is { } m ? $"{m.Sha256} (models host)" : null, original is { } o ? $"{o.Sha256} (Hugging Face)" : null }.Where(p => p != null))}. " +
                    "Downloading it again may help; if not, something between this computer and the host changes the file.");
            }
        }
        // settled: it is the published file, or nobody publishes a sha256 for it. No answer is neither: then the hash is kept, and only compared at the next open.
        bool settled = known || await ModelsHost.HuggingFaceAnsweredAsync(repoId, Revision).ConfigureAwait(false);
        if (_store is IUncomparedStore marks) await marks.SetUncomparedAsync(key, settled ? null : sha, ct).ConfigureAwait(false);
        if (_store is not IContentIdStore ids) return;
        try { await ids.SetContentIdAsync(key, new ModelContentId(sha, mirrored is { } same && same.Sha256 == sha ? same.Commit : null), ct).ConfigureAwait(false); }
        catch (Exception ex) when (ex is not OperationCanceledException) { Console.WriteLine($"[HttpClientModelSource] {key}: no content id recorded ({ex.Message})"); }     // the model is fine all the same
    }

    /// <summary>Tests: called when a file is stored whole and before it is compared; what it throws ends the open there, as an app that is closed does.</summary>
    internal static Action<string>? BeforeCompare;

    /// <summary>
    /// Does anybody say what a stored, never compared file must be, within the time an open may wait for it (<see cref="HttpModelDownloader.CompareLaterWaits"/>)? Asked before the file is hashed: without an answer the model opens as it
    /// is, unread, and the next open asks again.
    /// </summary>
    private async Task<bool> AnswersAsync(string repoId, string filePath, string url, CancellationToken ct)
    {
        var mirror = ModelsHost.MirrorContentIdAsync(url); var both = Task.WhenAll(mirror, ModelsHost.HuggingFaceContentIdAsync(repoId, filePath, Revision));
        if (await Task.WhenAny(both, Task.Delay(HttpModelDownloader.CompareLaterWaits, ct)).ConfigureAwait(false) != both) { ct.ThrowIfCancellationRequested(); return false; }
        return await mirror.ConfigureAwait(false) != null || await ModelsHost.HuggingFaceAnsweredAsync(repoId, Revision).ConfigureAwait(false);
    }

    /// <summary>The address the bytes of a download came from: the models host's, or Hugging Face's after a fallback.</summary>
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, string> _fetchedFrom = new(StringComparer.Ordinal);

    /// <inheritdoc/>
    public async Task<string?> GetContentIdAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        var key = CacheKey(repoId, filePath);
        if (_store is IContentIdStore ids && await ids.GetContentIdAsync(key, cancellationToken).ConfigureAwait(false) is { } recorded) return recorded.Id;
        var state = await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
        if (state.Complete) return null;   // a copy written before ids were recorded: nothing proves which bytes it holds
        // not here yet: the id the next download will have, where the host publishes one (a branch can move before OpenAsync; ask again after it)
        // the models host's published sha256, else Hugging Face's own (an unmirrored repo or file: the download falls back to Hugging Face)
        var url = HuggingFaceClient.GetDownloadUrl(repoId, filePath, Revision);
        return (await ModelsHost.MirrorContentIdAsync(url).ConfigureAwait(false))?.Id
            ?? (await ModelsHost.HuggingFaceContentIdAsync(repoId, filePath, Revision).ConfigureAwait(false))?.Id;
    }

    /// <inheritdoc/>
    public Task<IReadOnlyList<ModelFileUpdate>> CheckForUpdatesAsync(string repoId, IReadOnlyList<string> filePaths, CancellationToken cancellationToken = default)
        => ModelUpdates.CheckAsync(repoId, filePaths, Revision, async file => _store is IContentIdStore ids ? (await ids.GetContentIdAsync(CacheKey(repoId, file), cancellationToken).ConfigureAwait(false))?.Sha256 : null, null, cancellationToken,
            file => _store.OpenReadAsync(CacheKey(repoId, file), cancellationToken), file => ModelUpdates.SizeInAsync(_store, CacheKey(repoId, file), cancellationToken));

    /// <inheritdoc/>
    public Task<string?> HashStoredAsync(string repoId, string filePath, IProgress<long>? progress = null, CancellationToken cancellationToken = default) => ModelUpdates.HashStoredAsync(_store, CacheKey(repoId, filePath), progress, cancellationToken);

    /// <inheritdoc/>
    public Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        => OpenAsync(repoId, filePath, null, cancellationToken);

    /// <summary>Open a model file, reporting progress for this call.</summary>
    public async Task<Stream> OpenAsync(string repoId, string filePath,
        IProgress<ModelDownloadProgress>? progress, CancellationToken cancellationToken = default)
    {
        var url = HuggingFaceClient.GetDownloadUrl(repoId, filePath, Revision);
        var key = CacheKey(repoId, filePath);

        var gate = GetGate(key);
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var state = await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
            if (state.Complete && (state.SourceRef == url || string.IsNullOrEmpty(state.SourceRef)))
            {
                // stored whole, but the app was ended before it was compared, or nobody answered then
                if (_store is IUncomparedStore marks && await marks.GetUncomparedAsync(key, cancellationToken).ConfigureAwait(false) is { } mark && await AnswersAsync(repoId, filePath, url, cancellationToken).ConfigureAwait(false))
                    await CheckAndRecordAsync(repoId, filePath, key, url, mark.Length == 64 ? mark : null, cancellationToken).ConfigureAwait(false);
                progress?.Report(new ModelDownloadProgress(state.BytesWritten, state.BytesWritten, false));
                return await OpenOrThrowAsync(key, cancellationToken).ConfigureAwait(false);
            }

            // A transient failure is retried in place from the last durable byte (ModelDownloadRetry, shared with the browser's HttpModelDownloader);
            // each retry re-reads the entry this download wrote, so it resumes with that entry's ETag.
            long resumeFrom = !state.Complete && state.SourceRef == url ? state.BytesWritten : 0;
            bool first = true;
            await ModelDownloadRetry.RunAsync(key, resumeFrom, async from =>
            {
                var s = first ? state : await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false);
                first = false;
                await DownloadAsync(url, key, from, s.ETag, progress, cancellationToken).ConfigureAwait(false);
            }, async () => (await _store.GetStateAsync(key, cancellationToken).ConfigureAwait(false)).BytesWritten, null, cancellationToken).ConfigureAwait(false);
            await CheckAndRecordAsync(repoId, filePath, key, url, null, cancellationToken).ConfigureAwait(false);
            return await OpenOrThrowAsync(key, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            // Here, not in DownloadAsync, so the entry cannot survive any exit path - success, throw or
            // cancellation. A stuck entry shows in a UI as a download that never finishes.
            _active.TryRemove(key, out _);
            gate.Release();
        }
    }

    /// <inheritdoc/>
    public async Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        var stream = await OpenAsync(repoId, filePath, cancellationToken).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            using var ms = new MemoryStream();
            await stream.CopyToAsync(ms, cancellationToken).ConfigureAwait(false);
            return ms.ToArray();
        }
    }

    /// <summary>The store key for a repo file. Stable across runs, and distinct per revision.</summary>
    public string CacheKey(string repoId, string filePath)
        => $"hf_{repoId.Replace('/', '_')}_{Revision}_{filePath.Replace('/', '_')}";

    private async Task<Stream> OpenOrThrowAsync(string key, CancellationToken ct)
        => await _store.OpenReadAsync(key, ct).ConfigureAwait(false)
           ?? throw new IOException($"Store has no readable entry for '{key}' after a successful download.");

    private async Task DownloadAsync(string url, string key, long resumeFrom, string? knownETag,
        IProgress<ModelDownloadProgress>? progress, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Get, url);
        if (resumeFrom > 0)
        {
            req.Headers.Range = new System.Net.Http.Headers.RangeHeaderValue(resumeFrom, null);
            // If the origin's copy changed it answers 200 with the whole body instead of 206, and we start
            // over rather than splicing two different files together.
            if (!string.IsNullOrEmpty(knownETag))
                req.Headers.TryAddWithoutValidation("If-Range", knownETag);
        }

        // ResponseHeadersRead: do not buffer the body. Without it HttpClient reads the WHOLE model into
        // memory before this method sees a single byte, which defeats streaming entirely.
        using var res = await ModelsHost.SendAsync(_http, req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        if (!res.IsSuccessStatusCode)
            throw new HttpRequestException(
                $"Model download failed: {(int)res.StatusCode} {res.ReasonPhrase} for {url}", null, res.StatusCode);      // the status decides whether asking again makes sense

        if (res.RequestMessage?.RequestUri is { IsAbsoluteUri: true } from) _fetchedFrom[key] = from.AbsoluteUri;      // after a redirect it is a storage address, which is not the models host either

        var resumed = resumeFrom > 0 && res.StatusCode == System.Net.HttpStatusCode.PartialContent;
        if (resumeFrom > 0 && !resumed) resumeFrom = 0;   // origin ignored Range, or If-Range failed

        // Content-Range gives the exact total; Content-Length is only a hint when the response may be compressed (see InferenceSession.DownloadBytesChunkedAsync)
        bool totalExact = res.Content.Headers.ContentRange?.Length is > 0;
        bool encoded = res.Content.Headers.ContentEncoding.Count > 0;
        long total = res.Content.Headers.ContentRange?.Length
                     ?? (res.Content.Headers.ContentLength is { } len ? resumeFrom + len : -1);
        var etag = res.Headers.ETag?.Tag;

        await _store.SetStateAsync(key, url, total, resumeFrom, false, etag, ct).ConfigureAwait(false);

        long written = resumeFrom;
        var startedAt = Environment.TickCount64;
        var startReceived = resumeFrom;
        var lastReport = startedAt - ProgressIntervalMs;
        var lastCheckpoint = written;
        progress?.Report(new ModelDownloadProgress(written, total, resumed));
        _active[key] = new ActiveModelDownload(key, url, written, total, resumed, 0);

        var body = new StallLimitedStream(await res.Content.ReadAsStreamAsync(ct).ConfigureAwait(false), StallTimeout, url);
        await using (body.ConfigureAwait(false))
        {
            var dest = await _store.OpenWriteAsync(key, resumeFrom, ct).ConfigureAwait(false);
            await using (dest.ConfigureAwait(false))
            {
                var buffer = new byte[BufferSize];
                try
                {
                    while (true)
                    {
                        int read = await body.ReadAsync(buffer, ct).ConfigureAwait(false);
                        if (read == 0) break;
                        await dest.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
                        written += read;

                        if (written - lastCheckpoint >= CheckpointInterval)
                        {
                            await dest.FlushAsync(ct).ConfigureAwait(false);
                            await _store.SetStateAsync(key, url, total, written, false, etag, ct).ConfigureAwait(false);
                            lastCheckpoint = written;
                        }

                        var now = Environment.TickCount64;
                        if (now - lastReport >= ProgressIntervalMs)
                        {
                            progress?.Report(new ModelDownloadProgress(written, total, resumed));
                            var secs = Math.Max(0.001, (now - startedAt) / 1000.0);
                            _active[key] = new ActiveModelDownload(key, url, written, total, resumed,
                                secs < 0.25 ? 0 : (written - startReceived) / secs);
                            lastReport = now;
                        }
                    }
                }
                catch
                {
                    // Record what landed so the next attempt resumes. CancellationToken.None on purpose:
                    // this bookkeeping is exactly what a CANCELLED download needs, and the cancelled token
                    // would skip it and throw away the resume point.
                    try
                    {
                        await dest.FlushAsync(CancellationToken.None).ConfigureAwait(false);
                        await _store.SetStateAsync(key, url, total, written, false, etag, CancellationToken.None)
                            .ConfigureAwait(false);
                    }
                    catch { /* the original failure is the one worth reporting */ }
                    throw;
                }

                await dest.FlushAsync(ct).ConfigureAwait(false);
            }
        }

        // A short read is a truncated download, not a model.
        if (total > 0 && written != total && (totalExact || (written < total && !encoded)))
        {
            await _store.SetStateAsync(key, url, total, written, false, etag, ct).ConfigureAwait(false);
            throw new IOException(
                $"Model download truncated for {url}: got {written} of {total} bytes. " +
                "The partial entry was kept and the next attempt will resume it.");
        }

        total = written;   // the bytes stored: a compressed Content-Length was only a hint
        if (_store is IUncomparedStore uncompared) await uncompared.SetUncomparedAsync(key, IUncomparedStore.NotHashed, ct).ConfigureAwait(false);      // before it counts as complete
        await _store.SetStateAsync(key, url, total, written, true, etag, ct).ConfigureAwait(false);
        progress?.Report(new ModelDownloadProgress(written, total, resumed));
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
}
