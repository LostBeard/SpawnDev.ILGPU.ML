using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.WebTorrent;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// Opens a <b>seekable</b> <see cref="Stream"/> over a model file mirrored on the models host (<see cref="ModelsHost"/>,
/// <c>models.spawndev.com</c>) as a WebTorrent torrent — <b>without downloading the whole model</b>.
/// <para>
/// 2026-12-15 (TJ): <c>hub.spawndev.com</c> is a WebTorrent TRACKER only; its old model proxy (<c>/magnet</c>, <c>/hf</c>,
/// <c>/ollama</c>, <c>/model</c>) is retired. Every mirrored file has a <c>{file}.torrent</c> beside it on the models host (the
/// hub's torrent shape: BEP 52 hybrid, web seeds = the models host file then Hugging Face, tracker = the hub), and this class
/// builds the magnet itself from it: <c>xt</c> = its v1 + v2 info-hashes, <c>xs</c> = the <c>.torrent</c> URL (metadata
/// resolved <b>peer-free</b>), <c>ws</c> = the file, <c>tr</c> = <see cref="TrackerUrl"/>. <see cref="OpenAsync"/> adds the
/// file itself as a lazy-hash web-seed torrent, so it needs no <c>.torrent</c> at all.
/// </para>
/// <para>
/// Because <see cref="ModelInspectorHelper.InspectAsync(Stream, System.Threading.CancellationToken)"/>
/// seeks past every weight blob when the stream <c>CanSeek</c> (and the torrent stream can), inspecting
/// a multi-GB checkpoint downloads only the few hundred KB of graph structure — never the weights.
/// </para>
/// <code>
/// // DI: WebTorrentClient (singleton) + HttpClient are already registered.
/// var hub = new HubModelStream(webTorrentClient, httpClient);
/// var (inspection, compat) = await hub.InspectWithCompatibilityAsync(
///     "onnx-community/mobilenetv3_small_100.lamb_in1k", "onnx/model.onnx");
/// </code>
/// </summary>
public class HubModelStream : IModelSource
{
    /// <summary>
    /// <see cref="IModelSource"/> over the torrent path: same call a pipeline makes against
    /// <see cref="HubModelSource"/>, delivered as a lazy-hash torrent instead of plain HTTP. This is what
    /// makes WebTorrent an opt-in UPGRADE rather than a requirement - swap the source, change nothing else.
    /// </summary>
    /// <remarks>
    /// The torrent is deliberately left in the client rather than removed when the stream is disposed.
    /// <see cref="RemoveAsync"/> disposes the model's AsyncFSMemory Blobs, and the WebTorrent store's cached
    /// <c>File</c> REFERENCES those blobs (<c>new File([blob])</c> is a reference, not a copy), so removing
    /// mid-load raced an in-flight read and produced intermittent NotReadableError. Callers that want the
    /// torrent gone call <see cref="RemoveAsync"/> themselves once the model is fully on the GPU.
    /// </remarks>
    async Task<Stream> IModelSource.OpenAsync(string repoId, string filePath, CancellationToken cancellationToken)
    {
        var model = await OpenAsync(repoId, filePath, deselect: false, cancellationToken).ConfigureAwait(false);
        return model.Stream;
    }

    /// <inheritdoc/>
    Task<byte[]> IModelSource.FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken)
        => FetchBytesAsync(repoId, filePath, cancellationToken);

    /// <summary>The public SpawnDev WebTorrent hub: the tracker the magnets announce to (<see cref="TrackerUrl"/>).</summary>
    /// <remarks>
    /// The public hub is a WebTorrent TRACKER only: since 2026-10-20 it serves no plain downloads (those come from <see cref="ModelsHost"/>,
    /// https://models.spawndev.com), and since 2026-12-15 no torrent proxy either (<c>/magnet</c>, <c>/hf</c>, <c>/ollama</c>): the files,
    /// their <c>{file}.torrent</c> and the web seeds all come from <see cref="ModelsBaseUrl"/>.
    /// </remarks>
    public const string DefaultHubBaseUrl = "https://hub.spawndev.com:44365";

    private readonly WebTorrentClient _client;
    private readonly HttpClient _http;

    /// <summary>Base URL of the hub: the WebTorrent tracker (<see cref="TrackerUrl"/> is derived from it). Defaults to
    /// <see cref="DefaultHubBaseUrl"/>; point at your own deployment to override.</summary>
    public string HubBaseUrl { get; set; } = DefaultHubBaseUrl;

    /// <summary>Where the model files and their <c>{file}.torrent</c> come from. Defaults to <see cref="ModelsHost.BaseUrl"/>.</summary>
    public string ModelsBaseUrl { get; set; } = ModelsHost.BaseUrl;

    /// <summary>The tracker announce URL put in the magnets this class builds. Defaults to <c>wss://{hub host}/announce</c>.</summary>
    public string TrackerUrl
    {
        get => _trackerUrl ?? $"wss://{new Uri(HubBaseUrl).Authority}/announce";
        set => _trackerUrl = value;
    }
    private string? _trackerUrl;

    private string FileUrl(string repoId, string filePath) => $"{ModelsBaseUrl.TrimEnd('/')}/{repoId.Trim('/')}/resolve/main/{filePath.TrimStart('/')}";
    private string OllamaUrl(string model, string tag, string layer)
        => $"{ModelsBaseUrl.TrimEnd('/')}/ollama/{model.Trim('/')}/{tag.Trim('/')}/{model.Trim('/')}-{tag.Trim('/')}-{layer.Trim('/')}.gguf";

    /// <summary>Max time to fetch a file's <c>.torrent</c> from the models host (a few KB; the hub's server-side preparation is gone).</summary>
    public TimeSpan PrepareTimeout { get; set; } = TimeSpan.FromMinutes(1);

    /// <summary>Max time to wait for torrent metadata after adding the magnet (xs= fetch is normally sub-second).</summary>
    public TimeSpan MetadataTimeout { get; set; } = TimeSpan.FromSeconds(60);

    /// <summary>A source over <paramref name="client"/> (the torrents) and <paramref name="http"/> (the <c>.torrent</c> files and plain web-seed reads).</summary>
    public HubModelStream(WebTorrentClient client, HttpClient http)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _http = http ?? throw new ArgumentNullException(nameof(http));
    }

    /// <summary>JSON shape the retired hub <c>/magnet</c> endpoint returned. Unused since 2026-12-15 (the magnet is built locally).</summary>
    [Obsolete("The hub's /magnet endpoint is retired (2026-12-15): GetMagnetAsync builds the magnet from the models host's {file}.torrent.")]
    public sealed record HubMagnetResult(string MagnetUri, string RepoId, string FilePath, string WebSeed);

    /// <summary>A model opened as a torrent: a seekable read stream, plus the live torrent + file entry. <see cref="Torrent"/> +
    /// <see cref="File"/> may be null for a stream served without a torrent; use <see cref="Length"/> (which falls back to the stream)
    /// and <see cref="Stream"/>.</summary>
    public sealed record HubModel(Torrent? Torrent, TorrentFileInfo? File, Stream Stream)
    {
        /// <summary>Total file length — from the torrent file entry (P2P) or the stream (raw-HTTP cold load).</summary>
        public long Length => File?.Length ?? Stream.Length;
    }

    /// <summary>
    /// The magnet URI of a mirrored model file, built from its <c>{file}.torrent</c> on the models host (no hub round trip):
    /// <c>xt</c> = the torrent's v1 (+ v2) info-hash, <c>xs</c> = the <c>.torrent</c> URL, <c>ws</c> = the file, <c>tr</c> = <see cref="TrackerUrl"/>.
    /// Throws <see cref="FileNotFoundException"/> when the file has no <c>.torrent</c> yet.
    /// </summary>
    /// <param name="repoId">Hugging Face repo id, e.g. <c>onnx-community/mobilenetv3_small_100.lamb_in1k</c>.</param>
    /// <param name="filePath">File path within the repo, e.g. <c>onnx/model.onnx</c>.</param>
    /// <param name="ct">Cancels the <c>.torrent</c> fetch.</param>
    public Task<string> GetMagnetAsync(string repoId, string filePath, CancellationToken ct = default)
        => BuildMagnetAsync(FileUrl(repoId, filePath), filePath.Split('/')[^1], ct);

    /// <summary>The magnet for <paramref name="fileUrl"/> from the <c>.torrent</c> beside it (see <see cref="GetMagnetAsync"/>).</summary>
    private async Task<string> BuildMagnetAsync(string fileUrl, string displayName, CancellationToken ct)
    {
        string torrentUrl = fileUrl + ".torrent";
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(PrepareTimeout);
        byte[] bytes;
        try
        {
            using var resp = await _http.GetAsync(torrentUrl, cts.Token).ConfigureAwait(false);
            if (resp.StatusCode == System.Net.HttpStatusCode.NotFound)
                throw new FileNotFoundException($"The models host has no .torrent for {fileUrl} yet ({torrentUrl}): the mirror's --torrents step builds it.", torrentUrl);
            resp.EnsureSuccessStatusCode();
            bytes = await resp.Content.ReadAsByteArrayAsync(cts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            throw new TimeoutException($"Fetching {torrentUrl} took longer than {PrepareTimeout.TotalSeconds:F0} s.");
        }
        var parsed = TorrentParser.Parse(bytes);
        if (string.IsNullOrEmpty(parsed.InfoHash)) throw new InvalidDataException($"{torrentUrl} has no info-hash.");
        var sb = new StringBuilder("magnet:?xt=urn:btih:").Append(parsed.InfoHash);
        if (!string.IsNullOrEmpty(parsed.V2InfoHash)) sb.Append("&xt=urn:btmh:1220").Append(parsed.V2InfoHash);   // BEP 52 hybrid: 0x12 0x20 = sha2-256
        sb.Append("&dn=").Append(Uri.EscapeDataString(displayName))
          .Append("&tr=").Append(Uri.EscapeDataString(TrackerUrl))
          .Append("&ws=").Append(Uri.EscapeDataString(fileUrl))
          .Append("&xs=").Append(Uri.EscapeDataString(torrentUrl));
        return sb.ToString();
    }

    /// <summary>
    /// Open a seekable read stream over a hub-served model. The returned <see cref="HubModel.Stream"/>
    /// downloads torrent pieces on demand; dispose it when done. The torrent stays in the client
    /// (so a subsequent open / load reuses already-downloaded pieces).
    /// </summary>
    /// <param name="repoId">Hugging Face repo id of the mirrored file.</param>
    /// <param name="filePath">File path within the repo.</param>
    /// <param name="deselect">
    /// When <c>true</c>, the torrent is added DESELECTED: no piece is selected up front, so only the
    /// pieces a read actually touches are fetched (SpawnDev.WebTorrent 3.2.5 Fix B). This is what makes
    /// inspecting a multi-GB checkpoint pull only graph structure, never weights. When <c>false</c>
    /// (default) the whole file is selected so a plain read / model load downloads it in the background.
    /// </param>
    /// <param name="ct">Cancels adding the torrent and waiting for its metadata.</param>
    public async Task<HubModel> OpenAsync(string repoId, string filePath, bool deselect = false, CancellationToken ct = default)
    {
        // Add a LAZY-HASH torrent with the models host file as its web seed (SpawnDev.WebTorrent 3.2.11+; the hub's /hf web seed until
        // 2026-12-15, when the hub became a tracker only: an OPFS cache keyed on the old /hf URL downloads once more). The model becomes a
        // PERSISTENT torrent from the first byte: it downloads on demand from the web seed, computes its infohash
        // as it goes, caches pieces to OPFS under a stable URL-derived key, and RESTORES on reload with ZERO
        // re-download — and it shows on the Model Cache page. This replaces the old non-persistent HttpRangeStream
        // fallback, which made NO torrent when the hub wasn't "ready", so every page refresh re-downloaded the whole
        // model and it never appeared on /cache. The /hf web seed serves immediately (the hub caches missing chunks
        // on demand), so the load still starts without waiting for the hub's first full server-side download.
        // (Phase 2 will adopt the hub's existing .torrent when ready to also seed P2P; the re-download fix is here.)
        return await OpenTorrentAsync(FileUrl(repoId, filePath), repoId, filePath, deselect, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Open a SEEKABLE stream over the hub's <c>/hf</c> web seed using plain HTTP range requests - no
    /// WebTorrent, no magnet, no swarm.
    /// </summary>
    /// <remarks>
    /// <see cref="OpenAsync"/> is the right default: it makes the model a persistent torrent that caches to
    /// OPFS and restores across reloads. This is the SIMPLE path, and it exists because the two have very
    /// different failure surfaces. <see cref="OpenAsync"/> depends on torrent metadata, lazy-hash and peer
    /// discovery; this depends on one thing - our hub answering a range request. When a structure-only
    /// inspection is the whole job and the file is read once, that smaller surface is worth having, and it is
    /// what makes a HUB test a test of the HUB rather than of the swarm.
    ///
    /// The stream reports <see cref="HttpRangeStream.BytesFetched"/>, so a caller can verify it really did
    /// skip the weights.
    /// </remarks>
    public async Task<HttpRangeStream> OpenWebSeedAsync(string repoId, string filePath, CancellationToken ct = default)
    {
        var url = FileUrl(repoId, filePath);
        long size = await ProbeSizeAsync(url, ct).ConfigureAwait(false);
        return new HttpRangeStream(_http, url, size);
    }

    /// <summary>Fetch a SMALL hub file fully into a byte[] via a plain HTTP GET of the /hf web seed. Use for a
    /// KB-scale structure file (e.g. an external-data model's <c>model.onnx</c>, which holds only the graph — the
    /// weights live in <c>model.onnx_data</c>). Streaming that big weights file stays on the zero-copy torrent
    /// path; fetching the tiny structure over HTTP also sidesteps a WebTorrent lazy-hash collision when two
    /// web-seed files share a directory (<c>onnx/model.onnx</c> + <c>onnx/model.onnx_data</c>). Do NOT use for
    /// large single-file weights — that belongs on <see cref="OpenAsync"/>.</summary>
    public async Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken ct = default)
    {
        var url = FileUrl(repoId, filePath);
        using var resp = await _http.GetAsync(url, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadAsByteArrayAsync(ct).ConfigureAwait(false);
    }

    /// <summary>Add a torrent (magnet URI OR an http(s) web-seed URL — the latter is a Lazy-Hash add) and open a
    /// seekable read stream over its (single) file. The torrent is persistent: pieces cache to OPFS and restore on
    /// reload, so a subsequent open reuses them with no re-download.</summary>
    private async Task<HubModel> OpenTorrentAsync(string magnetOrUrl, string repoId, string filePath, bool deselect, CancellationToken ct)
    {
        using var metaCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        metaCts.CancelAfter(MetadataTimeout);
        var opts = deselect ? new AddTorrentOptions { Deselect = true } : null;
        var torrent = await _client.AddAsync(magnetOrUrl, opts, metaCts.Token).ConfigureAwait(false);
        if (torrent.Files == null || torrent.Files.Length == 0)
            throw new InvalidOperationException($"Torrent for '{repoId}/{filePath}' resolved metadata but exposes no files.");
        var file = torrent.Files[0];
        return new HubModel(torrent, file, file.CreateReadStream());
    }

    /// <summary>Total size of a hub web-seed resource via a 0-0 range probe (Content-Range '…/TOTAL').</summary>
    private async Task<long> ProbeSizeAsync(string url, CancellationToken ct)
    {
        // The web seed streams WHILE the hub is still caching the model (the "preparing" state) — proven: a range
        // request returns the real Content-Range total + serves bytes during preparing. But in the FIRST instants
        // of a cold model the hub hasn't resolved the total yet, so a 0-0 probe can transiently come back with
        // status 502/503 or a 206 whose Content-Range total isn't set (leaving only the 1-byte partial
        // Content-Length). That window closes within seconds (one origin HEAD), so RETRY through it rather than
        // failing — preserving the download-while-caching design (no waiting for the hub to finish acquiring).
        var deadline = TimeSpan.FromSeconds(45);
        var delay = TimeSpan.FromMilliseconds(500);
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(deadline);
        long lastSize = -1; int lastStatus = 0; object? lastCr = null, lastCl = null;
        try
        {
            while (true)
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, url);
                req.Headers.Range = new System.Net.Http.Headers.RangeHeaderValue(0, 0);
                using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, cts.Token).ConfigureAwait(false);
                lastStatus = (int)resp.StatusCode;
                lastCr = resp.Content.Headers.ContentRange; lastCl = resp.Content.Headers.ContentLength;
                if (resp.IsSuccessStatusCode)
                {
                    // Trust ONLY the Content-Range TOTAL (`bytes 0-0/TOTAL`), or a full-200 Content-Length. A 206's
                    // Content-Length is the partial (1 byte) — never the file size.
                    long size = resp.Content.Headers.ContentRange?.Length
                                ?? (resp.StatusCode == System.Net.HttpStatusCode.OK ? resp.Content.Headers.ContentLength ?? -1 : -1);
                    if (size > 1) return size;
                    lastSize = size;
                }
                else if (lastStatus is not (502 or 503 or 504))
                    resp.EnsureSuccessStatusCode(); // a real error (404/403/…) — throw now, don't spin
                await Task.Delay(delay, cts.Token).ConfigureAwait(false);
                if (delay < TimeSpan.FromSeconds(3)) delay += TimeSpan.FromMilliseconds(500);
            }
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            throw new TimeoutException(
                $"Hub web seed did not report a usable file size for {url} within {deadline.TotalSeconds:F0}s " +
                $"(last status {lastStatus}, content-range '{lastCr}', content-length {lastCl}, size {lastSize}). " +
                "In a browser, also confirm the /hf endpoint exposes Content-Range via CORS.");
        }
    }

    /// <summary>The magnet URI of an OLLAMA model layer mirrored on the models host (<c>/ollama/{model}/{tag}/{model}-{tag}-{layer}.gguf</c>),
    /// built from the <c>.torrent</c> beside it like <see cref="GetMagnetAsync"/>. <paramref name="layer"/>: <c>model</c> | <c>projector</c>.</summary>
    public Task<string> GetOllamaMagnetAsync(string model, string tag, string layer, CancellationToken ct = default)
        => BuildMagnetAsync(OllamaUrl(model, tag, layer), $"{model.Trim('/')}-{tag.Trim('/')}-{layer.Trim('/')}.gguf", ct);

    /// <summary>Open a seekable read stream over an OLLAMA model layer served by the hub (twin of
    /// <see cref="OpenAsync"/>). The returned file can be re-streamed with <c>HubModel.File.CreateReadStream()</c>
    /// for callers needing two concurrent readers (e.g. weight upload + token gather).</summary>
    public async Task<HubModel> OpenOllamaAsync(string model, string tag, string layer, bool deselect = false, CancellationToken ct = default)
    {
        // Add a LAZY-HASH torrent with the models host's Ollama layer as its web seed (the hub's /ollama until 2026-12-15): the layer becomes a
        // PERSISTENT torrent — caches to OPFS, restores on reload with ZERO re-download, shows on /cache — replacing
        // the old non-persistent HttpRangeStream fallback that re-downloaded every refresh. The web seed serves
        // immediately while the hub caches missing chunks. (Hub-.torrent / P2P adoption when ready is Phase 2.)
        var seedUrl = OllamaUrl(model, tag, layer);
        return await OpenTorrentAsync(seedUrl, model, $"{tag}/{layer}", deselect, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Remove a previously-<see cref="OpenAsync"/>'d model's torrent from the client. Call this once the
    /// model is fully loaded (after disposing its <see cref="HubModel.Stream"/>) so the per-file torrents
    /// do NOT accumulate: an open torrent keeps its own web-seed connection running, and in the browser
    /// every torrent's piece-receive + SHA verify + OPFS write share the single WASM thread — so N open
    /// torrents = N concurrent downloads that starve the model currently being uploaded to the GPU (a
    /// multi-file model like SD-Turbo otherwise crawls even though the hub serves fast). Removing each
    /// torrent after its model loads keeps exactly one active at a time.
    /// </summary>
    public Task RemoveAsync(HubModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        // A cold raw-HTTP model has no torrent in the client — nothing to remove.
        return model.Torrent != null ? _client.RemoveAsync(model.Torrent) : Task.CompletedTask;
    }

    /// <summary>
    /// Inspect a hub-served model's structure WITHOUT downloading its weights — the inspector seeks
    /// past every weight blob, so only graph-structure pieces are fetched over the wire.
    /// </summary>
    public async Task<InspectionResult> InspectAsync(string repoId, string filePath, CancellationToken ct = default)
    {
        // deselect: true — inspection seeks past every weight blob, so only structure pieces are fetched.
        var model = await OpenAsync(repoId, filePath, deselect: true, ct).ConfigureAwait(false);
        try
        {
            return await ModelInspectorHelper.InspectAsync(model.Stream, ct).ConfigureAwait(false);
        }
        finally
        {
            await model.Stream.DisposeAsync().ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Inspect structure AND check operator compatibility from a single seekable pass over the
    /// hub-served model — weights are skipped, structure is read once.
    /// </summary>
    public async Task<(InspectionResult Inspection, CompatibilityResult Compatibility)> InspectWithCompatibilityAsync(
        string repoId, string filePath, Operators.OperatorRegistry? registry = null, CancellationToken ct = default)
    {
        // deselect: true — single seekable pass reads only structure pieces, never weights.
        var model = await OpenAsync(repoId, filePath, deselect: true, ct).ConfigureAwait(false);
        try
        {
            return await ModelInspectorHelper.InspectWithCompatibilityAsync(model.Stream, registry, ct).ConfigureAwait(false);
        }
        finally
        {
            await model.Stream.DisposeAsync().ConfigureAwait(false);
        }
    }
}


