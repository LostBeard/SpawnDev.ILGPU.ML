using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>One complete hub file in a browser's model cache (<see cref="HubModelSource.ListCachedFilesAsync"/>): repo id, path in the repo, bytes held, content id when one was recorded.</summary>
public sealed record CachedModelFile(string Repo, string File, long SizeBytes, string? ContentId)
{
    /// <summary>The name of the user's own file that stands for it (<see cref="OpfsModelCache.LinkAsync"/>); null: its bytes are in the cache.</summary>
    public string? LinkedFile { get; init; }
}

/// <summary>
/// Serves models over plain HTTP from the SpawnDev models host (<see cref="ModelsHost"/>: https://models.spawndev.com), cached in OPFS - <b>no WebTorrent</b>.
/// </summary>
/// <remarks>
/// <para>
/// The default <see cref="IModelSource"/>. A model is fetched once from the models host
/// straight into OPFS (see <see cref="OpfsModelCache"/>: the payload never enters the .NET/WASM managed
/// heap), and every later open is served from that cache with no network at all. Interrupted downloads
/// resume; truncated ones are never served.
/// </para>
/// <para>
/// The models host is static files on Cloudflare R2 (free egress, CORS open, Range works). Hugging Face is the fallback: it uses the same path
/// layout, so when the models host cannot give a file (not mirrored yet, an outage) the transports retry the twin URL on huggingface.co by themselves
/// (<see cref="ModelsHost.GetFallbackUrl"/>). The old hub (hub.spawndev.com) no longer serves models.
/// </para>
/// <code>
/// var source = new HubModelSource(js);
/// var pipe = await DepthEstimationPipeline.CreateFromHubAsync(accelerator, source, repoId);
/// </code>
/// </remarks>
public class HubModelSource : ICachingModelSource, IDisposable
{
    private readonly OpfsModelCache _cache;
    private readonly bool _ownsCache;
    private readonly HttpClient? _http;

    /// <summary>Fired during a download with (bytesReceived, totalBytes); totalBytes is -1 when unknown.</summary>
    public event Action<long, long>? OnProgress;

    /// <summary>Create a source backed by its own OPFS cache.</summary>
    /// <param name="js">The SpawnJS runtime - used for <c>fetch</c> and <c>navigator.storage</c> in any scope.</param>
    /// <param name="http">
    /// Optional, and needed ONLY by <see cref="OpenForInspectionAsync"/>. Every other path uses
    /// <c>fetch</c> so the payload stays JS-side; inspection deliberately does not, because it reads a few
    /// hundred KB of structure and must NOT cache the file.
    /// </param>
    public HubModelSource(SpawnJSRuntime js, HttpClient? http = null)
    {
        _cache = new OpfsModelCache(js);
        _ownsCache = true;
        _http = http;
    }

    /// <summary>Create a source over an existing cache, so several sources share one OPFS store.</summary>
    /// <param name="cache">The shared OPFS cache.</param>
    /// <param name="http">Optional; needed only by <see cref="OpenForInspectionAsync"/> (see the other constructor).</param>
    public HubModelSource(OpfsModelCache cache, HttpClient? http = null)
    {
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _ownsCache = false;
        _http = http;
    }

    /// <summary>The OPFS cache backing this source, for listing, sizing and eviction.</summary>
    public IModelStore Store => _cache;

    /// <summary>The OPFS cache behind <see cref="Store"/> (its LRU trim and storage diagnostics).</summary>
    public OpfsModelCache Cache => _cache;

    /// <summary>
    /// Downloads running right now through this source - for a cache/status page.
    /// </summary>
    /// <remarks>Only meaningful if this source is SHARED (registered in DI). A page that constructs its own
    /// source sees only its own downloads, which is exactly the wrong answer for a cache UI.</remarks>
    public IReadOnlyList<ActiveModelDownload> ActiveDownloads => _cache.Downloader.ActiveDownloads;

    /// <summary>Raised when a download starts, progresses or ends. Marshal to the UI thread yourself.</summary>
    public event Action? ActiveDownloadsChanged
    {
        add => _cache.Downloader.ActiveDownloadsChanged += value;
        remove => _cache.Downloader.ActiveDownloadsChanged -= value;
    }

    /// <summary>Git revision requested from the hub. The hub's web seed serves the default revision.</summary>
    public string Revision { get; set; } = "main";

    /// <summary>
    /// True when the browser storage backing this source is usable (a secure context on a supporting
    /// browser). False means nothing can be cached and every load re-downloads.
    /// </summary>
    /// <remarks>A cache UI needs this to tell "storage unavailable" apart from "nothing cached yet" - the
    /// listing is empty either way, and only one of them is worth warning the user about.</remarks>
    public Task<bool> IsAvailableAsync() => _cache.IsAvailableAsync();

    /// <summary>The browser's storage quota and usage for this origin, or null when unavailable. See <see cref="BrowserStorageEstimate"/>: the quota is not always a limit.</summary>
    public Task<BrowserStorageEstimate?> GetStorageEstimateAsync() => _cache.GetStorageEstimateAsync();

    /// <summary>
    /// Asks the browser to keep what this site stores, and says whether it does. Without that a browser may delete it when the disk fills up, and Firefox gives a site 10 GB at most; with it half of the disk. Firefox asks the
    /// user, so call it from a click; Chrome decides by itself, without a question. True at once when it was granted before.
    /// </summary>
    public async Task<bool> KeepStoredAsync()
    {
        try
        {
            using var navigator = SpawnJSRuntime.Instance!.Get<Navigator>("navigator"); using var storage = navigator.Storage;
            return await storage.Persisted().ConfigureAwait(false) || await storage.Persist().ConfigureAwait(false);
        }
        catch (JSException) { return false; }      // a private window, or a page that is not on https
    }

    /// <inheritdoc/>
    public Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        => OpenAsync(repoId, filePath, null, cancellationToken);

    /// <summary>
    /// Open a model file, reporting progress for THIS call only.
    /// </summary>
    /// <remarks>
    /// ⚠️ Prefer this over the <see cref="OnProgress"/> event when the source is shared (the normal case -
    /// it should be a DI singleton). The event fires for every download through the source, including ones
    /// started by other pages, and a subscriber that outlives the page leaks. A per-call
    /// <see cref="IProgress{T}"/> is scoped to the caller and needs no unsubscribe.
    /// </remarks>
    public Task<Stream> OpenAsync(string repoId, string filePath,
        IProgress<ModelDownloadProgress>? progress, CancellationToken cancellationToken = default) => OpenAsync(repoId, filePath, progress, false, cancellationToken);

    /// <summary>The same; <paramref name="mustStore"/>: fails when the browser's storage takes no more, instead of reading the model from the network every time
    /// (<see cref="HttpModelDownloader.GetOrDownloadAsync(string, string, IProgress{ModelDownloadProgress}, bool, CancellationToken)"/>).</summary>
    public async Task<Stream> OpenAsync(string repoId, string filePath, IProgress<ModelDownloadProgress>? progress, bool mustStore, CancellationToken cancellationToken)
    {
        if (UserFiles.Is(repoId)) return await _cache.OpenCachedAsync(CacheKey(repoId, filePath), cancellationToken).ConfigureAwait(false) ?? throw new ModelLinkException(CacheKey(repoId, filePath), filePath, ModelLinkFault.Gone, $"'{filePath}' is a file of the user and is not linked here: choose it again.");
        var url = HuggingFaceClient.GetDownloadUrl(repoId, filePath, Revision);
        return await _cache.OpenOrDownloadAsync(url, CacheKey(repoId, filePath), Combine(progress), mustStore, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Open an arbitrary URL (a model bundled with the page, a hub archive member) as a seekable JS-side stream, downloading it into the same OPFS cache first when needed: the bytes never enter the .NET heap.
    /// <paramref name="expectedBytes"/> (when known) is verified against the cached entry; a short or long one (a truncated body served from a browser HTTP cache) is removed from the cache and reported, not used.
    /// </summary>
    public async Task<Stream> OpenUrlAsync(string url, string cacheKey, long expectedBytes = -1, IProgress<ModelDownloadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        var stream = await _cache.OpenOrDownloadAsync(url, cacheKey, Combine(progress), cancellationToken).ConfigureAwait(false);
        if (expectedBytes >= 0 && stream.Length != expectedBytes)
        {
            long got = stream.Length;
            await stream.DisposeAsync().ConfigureAwait(false);
            string then;
            if ((await _cache.ListLinkedAsync().ConfigureAwait(false)).FirstOrDefault(l => l.Key == cacheKey) is { } link) throw new InvalidDataException($"the linked file '{link.FileName}' is {got} bytes, expected {expectedBytes}: it is another version of the model. Link the right file, or end the link to download it.");
            try { await _cache.RemoveAsync(cacheKey).ConfigureAwait(false); then = "the cached copy was removed (a truncated or stale body); reload to download it again."; }
            catch (IOException) { then = "and the cached copy is open in another tab or page, so it could not be removed: close that tab and load the model again."; }
            throw new InvalidDataException($"'{url}' is {got} bytes, expected {expectedBytes}: {then}");
        }
        return stream;
    }

    /// <summary>Feed both the per-call sink and the source-wide <see cref="OnProgress"/> event.</summary>
    private IProgress<ModelDownloadProgress>? Combine(IProgress<ModelDownloadProgress>? progress)
    {
        if (OnProgress == null) return progress;
        return new RelayProgress(p =>
        {
            progress?.Report(p);
            OnProgress?.Invoke(p.BytesReceived, p.TotalBytes);
        });
    }

    /// <summary>Synchronous <see cref="IProgress{T}"/> - unlike <see cref="Progress{T}"/> it does not post
    /// to a SynchronizationContext, so reports arrive in order and before the download returns.</summary>
    private sealed class RelayProgress : IProgress<ModelDownloadProgress>
    {
        private readonly Action<ModelDownloadProgress> _onReport;
        public RelayProgress(Action<ModelDownloadProgress> onReport) => _onReport = onReport;
        public void Report(ModelDownloadProgress value) => _onReport(value);
    }

    /// <inheritdoc/>
    public async Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        // Small file, so the whole-file read is the point - but still go through the cache rather than
        // re-fetching on every call, and still read it from the OPFS stream rather than a second download.
        var stream = await OpenAsync(repoId, filePath, cancellationToken).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            using var ms = new MemoryStream();
            await stream.CopyToAsync(ms, cancellationToken).ConfigureAwait(false);
            return ms.ToArray();
        }
    }

    /// <summary>
    /// Open an OLLAMA model layer from the hub - the twin of <see cref="OpenAsync"/> for models addressed
    /// as <c>model:tag/layer</c> rather than repo/path.
    /// </summary>
    /// <remarks>
    /// Deliberately NOT part of <see cref="IModelSource"/>: Ollama uses a different addressing scheme, and
    /// bending it into repo/path coordinates would be a lie that every implementer then has to honour.
    /// <c>HubModelStream</c> keeps its Ollama entry point outside the interface for the same reason.
    /// <para>
    /// The hub's <c>/ollama</c> web seed resolves the registry manifest and serves the layer blob, so this
    /// is the same download-into-OPFS path as everything else - resumable, cancellable, cached.
    /// </para>
    /// </remarks>
    /// <param name="model">Ollama model name, e.g. <c>gemma4</c>.</param>
    /// <param name="tag">Tag, e.g. <c>12b</c>.</param>
    /// <param name="layer"><c>model</c> (GGUF weights) | <c>projector</c> (mmproj) | <c>params</c> | <c>template</c> | <c>license</c>.</param>
    /// <param name="cancellationToken">Cancels the download; a cancelled one stays resumable.</param>
    public Task<Stream> OpenOllamaAsync(string model, string tag, string layer,
        CancellationToken cancellationToken = default)
        => OpenOllamaAsync(model, tag, layer, null, cancellationToken);

    /// <summary>Open an Ollama layer, reporting progress for THIS call only. See <see cref="OpenAsync"/>.</summary>
    public Task<Stream> OpenOllamaAsync(string model, string tag, string layer,
        IProgress<ModelDownloadProgress>? progress, CancellationToken cancellationToken = default)
        => OpenOllamaAsync(model, tag, layer, progress, false, cancellationToken);

    /// <summary>The same; <paramref name="mustStore"/>: fails when the browser's storage takes no more, as in <see cref="OpenAsync(string, string, IProgress{ModelDownloadProgress}, bool, CancellationToken)"/>.</summary>
    public async Task<Stream> OpenOllamaAsync(string model, string tag, string layer,
        IProgress<ModelDownloadProgress>? progress, bool mustStore, CancellationToken cancellationToken)
    {
        var url = ModelsHost.GetOllamaUrl(model, tag, layer);
        return await _cache.OpenOrDownloadAsync(url, OllamaCacheKey(model, tag, layer), Combine(progress), mustStore, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Open a model for STRUCTURE INSPECTION: a seekable range stream that fetches only the bytes actually
    /// read, and caches nothing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// ⚠️ Deliberately NOT <see cref="OpenAsync"/>. That downloads and caches the whole file, which is right
    /// for loading a model and wrong for inspecting one: <c>ModelInspectorHelper</c> seeks past every weight
    /// blob, so inspecting a multi-GB checkpoint should cost a few hundred KB. Routing inspection through
    /// the cache would download gigabytes to read a graph, and fill the cache with models nobody loaded.
    /// </para>
    /// <para>
    /// This is the one path that uses <see cref="HttpClient"/> rather than <c>fetch</c>, so its bytes do
    /// enter the managed heap - acceptable precisely because it reads structure, never weights. Supply an
    /// <c>HttpClient</c> to the constructor to use it.
    /// </para>
    /// <para>
    /// Uses <c>HEAD</c> for the size, falling back to a 0-0 range GET. Both work against the hub as of
    /// 2026-09-14; before that HEAD returned 405 and only the range probe worked.
    /// </para>
    /// </remarks>
    /// <returns>
    /// The concrete <see cref="HttpRangeStream"/>, not just a <see cref="Stream"/>, so a caller can assert
    /// on <see cref="HttpRangeStream.BytesFetched"/>. "Structure only" is a claim about how much crossed the
    /// wire, and a regression that quietly starts reading weight blobs still returns perfectly correct
    /// structure - without that counter the property is untestable.
    /// </returns>
    public async Task<HttpRangeStream> OpenForInspectionAsync(string repoId, string filePath,
        CancellationToken cancellationToken = default)
    {
        if (_http == null)
            throw new InvalidOperationException(
                "OpenForInspectionAsync needs an HttpClient. Pass one to the HubModelSource constructor - " +
                "inspection reads structure over ranged HTTP instead of caching the whole model.");

        var url = HuggingFaceClient.GetDownloadUrl(repoId, filePath, Revision);
        var size = await ProbeSizeAsync(_http, url, cancellationToken).ConfigureAwait(false);
        if (size <= 0)
            throw new IOException($"Could not determine the size of {url}; cannot open a range stream over it.");
        return new HttpRangeStream(_http, url, size);
    }

    /// <summary>Total size of a URL: a 0-0 range GET reading <c>Content-Range</c>, with HEAD as a fallback.</summary>
    /// <remarks>
    /// ⚠️ Range probe FIRST, deliberately, and it should STAY that way. The hub does answer HEAD now (proxy
    /// fix deployed 2026-09-14; before that it was 405), but that is not the reason for the order: a 0-0
    /// range GET with <see cref="HttpCompletionOption.ResponseHeadersRead"/> is exactly one request and no
    /// body, same as HEAD, and it works against origins that refuse HEAD as well as those that do not.
    /// There is nothing to gain by trying the narrower probe first, and a 405 costs a wasted round trip plus
    /// a console error on every inspection. HEAD remains the fallback for an origin that refuses ranges.
    /// </remarks>
    private static Task<long> ProbeSizeAsync(HttpClient http, string url, CancellationToken ct) => ModelsHost.ProbeSizeAsync(http, url, ct);

    /// <summary>The cached copy's length, else the hub's size for the file (one ranged request, no download); null without an HttpClient or when the hub gives no size.</summary>
    public async Task<long?> GetSizeAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        await using (var cached = await Store.OpenReadAsync(CacheKey(repoId, filePath), cancellationToken).ConfigureAwait(false))
            if (cached != null) return cached.Length;
        if (_http == null || UserFiles.Is(repoId)) return null;
        long size = await ProbeSizeAsync(_http, HuggingFaceClient.GetDownloadUrl(repoId, filePath, Revision), cancellationToken).ConfigureAwait(false);
        return size > 0 ? size : null;
    }

    /// <summary>
    /// The content id of the bytes <see cref="OpenAsync"/> returns: the id recorded with the cached copy (the models host's published sha256, or the copy's
    /// own for a small file); for a file not cached yet, the id of what the next download would get: the models host's published sha256, else (a repo or file
    /// the host does not mirror: the download falls back to Hugging Face) Hugging Face's own sha256 at <see cref="Revision"/>
    /// (<see cref="ModelsHost.HuggingFaceContentIdAsync"/>). Null for a copy cached before ids were recorded, or a file neither publishes a sha256 for.
    /// </summary>
    public async Task<string?> GetContentIdAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        var key = CacheKey(repoId, filePath);
        if (await _cache.GetContentIdAsync(key, cancellationToken).ConfigureAwait(false) is { } recorded) return recorded.Id;
        if (UserFiles.Is(repoId) || await _cache.IsCompleteAsync(key).ConfigureAwait(false)) return null;
        return (await ModelsHost.MirrorContentIdAsync(HuggingFaceClient.GetDownloadUrl(repoId, filePath, Revision)).ConfigureAwait(false))?.Id
            ?? (await ModelsHost.HuggingFaceContentIdAsync(repoId, filePath, Revision).ConfigureAwait(false))?.Id;
    }

    /// <inheritdoc/>
    public Task<IReadOnlyList<ModelFileUpdate>> CheckForUpdatesAsync(string repoId, IReadOnlyList<string> filePaths, CancellationToken cancellationToken = default)
        => ModelUpdates.CheckAsync(repoId, filePaths, Revision, async file => (await _cache.GetContentIdAsync(CacheKey(repoId, file), cancellationToken).ConfigureAwait(false))?.Sha256, null, cancellationToken,
            file => ((IModelStore)_cache).OpenReadAsync(CacheKey(repoId, file), cancellationToken), file => ModelUpdates.SizeInAsync(_cache, CacheKey(repoId, file), cancellationToken));

    /// <inheritdoc/>
    public Task<string?> HashStoredAsync(string repoId, string filePath, IProgress<long>? progress = null, CancellationToken cancellationToken = default) => ModelUpdates.HashStoredAsync(_cache, CacheKey(repoId, filePath), progress, cancellationToken);

    /// <summary>
    /// Every complete hub file this cache holds, as (repo, file, size, content id): what a browser can advertise it has (Lore 12-07: the hive's planner charges a
    /// download for a model a peer does not list). Read from the cache alone, no request: the repo and path come from the URL recorded with each entry and are kept
    /// only when they give back the entry's own key (<see cref="CacheKey"/> at this source's <see cref="Revision"/>), so a key is never guessed from its lossy name.
    /// The content id is the one recorded with the copy (<see cref="GetContentIdAsync"/>'s first answer), null when none was. Partial downloads, Ollama layers and
    /// files cached under other keys (<see cref="OpenUrlAsync"/>) are not listed.
    /// </summary>
    public async Task<IReadOnlyList<CachedModelFile>> ListCachedFilesAsync(CancellationToken cancellationToken = default)
    {
        var o = new List<CachedModelFile>();
        foreach (var entry in await _cache.ListAsync(cancellationToken).ConfigureAwait(false))
        {
            cancellationToken.ThrowIfCancellationRequested();
            string key = entry.Key;
            if (!entry.Complete || !key.StartsWith("hf_", StringComparison.Ordinal)) continue;
            if (await _cache.GetSourceUrlAsync(key).ConfigureAwait(false) is not { } url || ParseRepoFile(url, key, Revision) is not { } rf) continue;
            var id = await _cache.GetContentIdAsync(key, cancellationToken).ConfigureAwait(false);
            o.Add(new CachedModelFile(rf.Repo, rf.File, entry.SizeBytes, id?.Id) { LinkedFile = entry.LinkedFile });
        }
        return o;
    }

    // {base}/{repo}/resolve/{revision}/{file} (Hugging Face or the models host; a base with a path of its own: the repo is the shortest tail that gives back the key)
    internal static (string Repo, string File)? ParseRepoFile(string url, string key, string revision)
    {
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri)) return null;
        var path = Uri.UnescapeDataString(uri.AbsolutePath);
        int r = path.IndexOf("/resolve/", StringComparison.Ordinal);
        if (r < 0) return null;
        var head = path[..r].Trim('/').Split('/');
        var rest = path[(r + "/resolve/".Length)..];
        int slash = rest.IndexOf('/');
        if (slash <= 0 || rest[..slash] != revision) return null;
        var file = rest[(slash + 1)..];
        for (int k = 1; k <= head.Length; k++)
        {
            var repo = string.Join('/', head[^k..]);
            if (KeyFor(repo, file, revision) == key) return (repo, file);
        }
        return null;
    }

    /// <summary>The OPFS cache key for a repo file. Stable across runs, and distinct per revision.</summary>
    public string CacheKey(string repoId, string filePath) => KeyFor(repoId, filePath, Revision);

    internal static string KeyFor(string repoId, string filePath, string revision)
        => $"hf_{repoId.Replace('/', '_')}_{revision}_{filePath.Replace('/', '_')}";

    /// <summary>The OPFS cache key for an Ollama layer.</summary>
    public static string OllamaCacheKey(string model, string tag, string layer)
        => $"ollama_{model.Replace('/', '_')}_{tag.Replace('/', '_')}_{layer.Replace('/', '_')}";

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_ownsCache) _cache.Dispose();
        GC.SuppressFinalize(this);
    }
}
