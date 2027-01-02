namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// Where models come from: <c>https://models.spawndev.com</c> (Cloudflare R2: free egress, plain static files, CORS open, Range works), with
/// Hugging Face as the fallback. The two use the SAME path layout (<c>{org}/{repo}/resolve/{revision}/{file}</c>), so a URL on the models host
/// maps to its Hugging Face twin by swapping the host. The SpawnDev hub (hub.spawndev.com) no longer serves models; it keeps the WebTorrent
/// tracker only, and redirects its old <c>/hf</c>, <c>/ollama</c> and <c>/src</c> endpoints here for clients already in the wild.
/// </summary>
/// <remarks>
/// <para>
/// 🔴 Every file served here must be reachable the same way a browser would fetch it: the host allows any request header and answers
/// Range with 206 on the FIRST request too, and Cloudflare compression and edge caching are OFF on it (see
/// <c>Projects\models.spawndev.com\README.md</c> for why each is off: each one broke browser downloads once).
/// </para>
/// <para>
/// Layout of the files that are not Hugging Face repos: Ollama layers at <c>ollama/{model}/{tag}/{model}-{tag}-{layer}.gguf</c>, members of a
/// release archive (an archive cannot be range-read, so its members are stored as plain files) at
/// <c>{host}{path of the archive without its extension}/{member without its top folder}</c>, for example
/// <c>github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-zh-en-emilia/vocos_24khz.onnx</c>.
/// </para>
/// </remarks>
public static class ModelsHost
{
    /// <summary>The SpawnDev models host.</summary>
    public const string DefaultBaseUrl = "https://models.spawndev.com";

    /// <summary>The Hugging Face origin: the fallback, with the same path layout.</summary>
    public const string HuggingFaceBaseUrl = "https://huggingface.co";

    /// <summary>The base URL downloads use. Point it at your own copy of the layout (or at <see cref="HuggingFaceBaseUrl"/>) to override.</summary>
    public static string BaseUrl { get; set; } = DefaultBaseUrl;

    /// <summary>
    /// Raised (url that failed, the Hugging Face url tried instead, why) each time a download falls back. For logs and tests; null by default so the
    /// library stays quiet.
    /// </summary>
    public static event Action<string, string, string>? Fallback;

    /// <summary>Where <paramref name="file"/> of <paramref name="repoId"/> lives on the models host: <c>{base}/{repo}/resolve/{revision}/{file}</c>.</summary>
    public static string GetUrl(string repoId, string file, string revision = "main")
    {
        UserFiles.NotInARequest(repoId);
        return $"{BaseUrl.TrimEnd('/')}/{repoId.Trim('/')}/resolve/{revision}/{file.TrimStart('/')}";
    }

    /// <summary>Where an Ollama model layer lives: the name the hub cached it under.</summary>
    public static string GetOllamaUrl(string model, string tag, string layer)
        => $"{BaseUrl.TrimEnd('/')}/ollama/{model.Trim('/')}/{tag.Trim('/')}/{model.Trim('/')}-{tag.Trim('/')}-{layer.Trim('/')}.gguf";

    // ---- Ollama-layout installs (an installer writes the cache Ollama reads: the registry manifest and every blob it references, by digest) ----

    /// <summary>
    /// Where the registry manifest of an Ollama model lives: <c>{base}/ollama/{model}/{tag}/manifest</c>, the registry's bytes verbatim (so the digests in it
    /// are the registry's).
    /// </summary>
    public static string GetOllamaManifestUrl(string model, string tag)
        => $"{BaseUrl.TrimEnd('/')}/ollama/{model.Trim('/')}/{tag.Trim('/')}/manifest";

    /// <summary>
    /// Where an Ollama blob lives by its digest: <c>{base}/ollama/blobs/sha256-{hex}</c> (content-addressed, shared by every model and tag that references it,
    /// immutable). <paramref name="digest"/>: <c>sha256:{hex}</c> as a manifest writes it, or <c>sha256-{hex}</c> as the cache names files.
    /// </summary>
    public static string GetOllamaBlobUrl(string digest)
    {
        var d = digest.Trim();
        if (d.StartsWith("sha256:", StringComparison.Ordinal) || d.StartsWith("sha256-", StringComparison.Ordinal)) d = d[7..];
        if (d.Length != 64 || !d.All(Uri.IsHexDigit)) throw new ArgumentException($"'{digest}' is not a sha256 digest (sha256:<64 hex>)", nameof(digest));
        return $"{BaseUrl.TrimEnd('/')}/ollama/blobs/sha256-{d.ToLowerInvariant()}";
    }

    /// <summary>The list of Ollama models hosted for install: <c>{base}/ollama/index.json</c>.</summary>
    public static string GetOllamaIndexUrl() => $"{BaseUrl.TrimEnd('/')}/ollama/index.json";

    private static readonly string[] ArchiveExtensions = { ".tar.bz2", ".tar.gz", ".tgz", ".zip" };

    /// <summary>
    /// Where a member of a release archive lives on the models host (the archive itself is not served: a compressed archive cannot be range-read).
    /// <paramref name="member"/> is the path inside the archive INCLUDING its top folder, as the archive lists it
    /// (<c>sherpa-onnx-zipvoice-distill-zh-en-emilia/vocos_24khz.onnx</c>).
    /// </summary>
    public static string GetArchiveMemberUrl(string archiveUrl, string member)
    {
        if (!Uri.TryCreate(archiveUrl, UriKind.Absolute, out var u)) throw new ArgumentException("not an absolute URL", nameof(archiveUrl));
        var path = Uri.UnescapeDataString(u.AbsolutePath);
        var ext = ArchiveExtensions.FirstOrDefault(e => path.EndsWith(e, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException($"'{archiveUrl}' is not a known archive type ({string.Join(", ", ArchiveExtensions)})", nameof(archiveUrl));
        int slash = member.IndexOf('/');
        if (slash < 0 || slash == member.Length - 1) throw new ArgumentException($"member '{member}' must sit under the archive's top folder", nameof(member));
        return $"{BaseUrl.TrimEnd('/')}/{u.Host}{path[..^ext.Length]}/{member[(slash + 1)..]}";
    }

    /// <summary>
    /// The Hugging Face twin of a URL on the models host, or null when there is none (the URL is not on the models host, or it is an Ollama layer or an
    /// archive member, which have no Hugging Face equivalent).
    /// </summary>
    public static string? GetFallbackUrl(string url)
    {
        var prefix = BaseUrl.TrimEnd('/') + "/";
        if (!url.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) return null;
        var path = url[prefix.Length..];
        var seg = path.Split('?')[0].Split('/');                   // [datasets/]org/repo/resolve/revision/file...
        int d = seg.Length > 0 && seg[0] == "datasets" ? 1 : 0;
        if (seg.Length < 5 + d || seg[2 + d] != "resolve") return null;
        return $"{HuggingFaceBaseUrl}/{path}";
    }

    // ---------------------------------------------------------------------------------------------------
    // mirror manifests: <repo>/mirror-manifest.json (revision, per-file size + sha256), written by the mirror tool
    // ---------------------------------------------------------------------------------------------------

    private sealed record MirrorManifest(string? Revision, Dictionary<string, string?> Sha256ByFile);
    private static readonly Dictionary<string, Task<MirrorManifest?>> Manifests = new(StringComparer.Ordinal);

    /// <summary>
    /// The content id the models host publishes for a file it serves (<paramref name="url"/> on the models host): the sha256 in the repo's
    /// <c>mirror-manifest.json</c> (the mirror tool hashed every byte on the way and compared it to Hugging Face's own sha256) and the commit it
    /// mirrored. Null when the URL is not a repo file on the models host, the manifest cannot be read, or it has no sha256 for the file (Hugging Face
    /// publishes one only for LFS files: the weights; a small git file such as config.json has none). One manifest read per repo per process.
    /// </summary>
    public static async Task<ModelContentId?> MirrorContentIdAsync(string url)
    {
        var prefix = BaseUrl.TrimEnd('/') + "/";
        if (!url.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) return null;
        var seg = url[prefix.Length..].Split('?')[0].Split('/');
        if (seg.Length < 5 || seg[0] == "datasets" || seg[2] != "resolve") return null;   // org/repo/resolve/revision/file...
        // a file the host does not have, by its index, has no manifest to ask for: a red 404 in a browser's console at every download of an unmirrored model (Data, 2026-12-29)
        if (await PreferredUrlAsync(url).ConfigureAwait(false) != url) return null;
        string repo = seg[0] + "/" + seg[1], file = Uri.UnescapeDataString(string.Join('/', seg[4..]));
        Task<MirrorManifest?> task;
        lock (Manifests)
        {
            if (!Manifests.TryGetValue(repo, out task!)) Manifests[repo] = task = LoadManifestAsync($"{prefix}{repo}/mirror-manifest.json");
        }
        var m = await task.ConfigureAwait(false);
        return m != null && m.Sha256ByFile.TryGetValue(file, out var sha) && sha is { Length: 64 } ? new ModelContentId(sha.ToLowerInvariant(), m.Revision) : null;
    }

    /// <summary>How many manifests were requested from the host in this process (tests).</summary>
    internal static int ManifestLoadAttempts;

    /// <summary>Tests: answers a request for a list (a manifest, Hugging Face's tree) in the hosts' place; null: ask them.</summary>
    internal static Func<string, HttpResponseMessage?>? AnswerInstead;
    // past the browser's cache: neither host says how long a list holds, so a browser may guess, and a list from before a file was replaced calls the new file damaged and the old one current
    private static async Task<HttpResponseMessage> ListAsync(string url)
    {
        if (AnswerInstead?.Invoke(url) is { } played) return played;
        using var request = new HttpRequestMessage(HttpMethod.Get, url); BrowserCache.SetMode(request, "no-cache"); return await IndexHttp.SendAsync(request).ConfigureAwait(false);
    }

    /// <summary>
    /// What the hosts publish for a repo NOW, asked anew and not from what this process has read before: the mirror's list (only with <paramref name="askMirror"/>) and Hugging Face's, each null without an answer. An answer is also what
    /// later questions get; without one, what was known stays known. <c>GitHashes</c>: the small files of Hugging Face's list, which have no sha256 there, with git's own hash in its place (<see cref="ModelUpdates.GitHash"/>).
    /// </summary>
    internal static async Task<(Dictionary<string, ModelFileHash>? Mirror, Dictionary<string, ModelFileHash>? HuggingFace, Dictionary<string, ModelFileHash> GitHashes)> AskAnewAsync(string repoId, string revision, bool askMirror)
    {
        var mirrorSizes = new Dictionary<string, long>(StringComparer.Ordinal); var more = new TreeDetails();
        var mirror = askMirror ? LoadManifestAsync($"{BaseUrl.TrimEnd('/')}/{repoId}/mirror-manifest.json", mirrorSizes) : Task.FromResult<MirrorManifest?>(null); var tree = LoadHfTreeAsync(repoId, revision, more);
        var m = await mirror.ConfigureAwait(false); var t = await tree.ConfigureAwait(false);
        if (m != null) lock (Manifests) Manifests[repoId] = mirror;
        if (t != null && more.Whole) lock (HfTrees) HfTrees[repoId + "@" + revision] = tree;
        return (m?.Sha256ByFile.Where(f => f.Value is { Length: 64 }).ToDictionary(f => f.Key, f => new ModelFileHash(f.Value!.ToLowerInvariant(), mirrorSizes.TryGetValue(f.Key, out long n) ? n : null, null), StringComparer.Ordinal),
            t?.ToDictionary(f => f.Key, f => new ModelFileHash(f.Value, more.Sizes.TryGetValue(f.Key, out long n) ? n : null, more.Changed.TryGetValue(f.Key, out var at) ? at : null), StringComparer.Ordinal), t == null ? new() : more.Small);
    }

    /// <summary>What Hugging Face's list says beside the hashes: sizes and the time of the commit that last changed each file.</summary>
    private sealed class TreeDetails { public readonly Dictionary<string, long> Sizes = new(StringComparer.Ordinal); public readonly Dictionary<string, DateTimeOffset> Changed = new(StringComparer.Ordinal); public readonly Dictionary<string, ModelFileHash> Small = new(StringComparer.Ordinal); public bool Whole; }

    private static async Task<MirrorManifest?> LoadManifestAsync(string manifestUrl, Dictionary<string, long>? sizes = null)
    {
        Interlocked.Increment(ref ManifestLoadAttempts);
        try
        {
            using var res = await ListAsync(manifestUrl).ConfigureAwait(false);
            if (!res.IsSuccessStatusCode) return null;
            using var doc = System.Text.Json.JsonDocument.Parse(await res.Content.ReadAsStringAsync().ConfigureAwait(false));
            var root = doc.RootElement;
            string? revision = root.TryGetProperty("revision", out var r) && r.ValueKind == System.Text.Json.JsonValueKind.String ? r.GetString() : null;
            var map = new Dictionary<string, string?>(StringComparer.Ordinal);
            foreach (var f in root.GetProperty("files").EnumerateArray())
                if (f.TryGetProperty("name", out var n) && n.GetString() is { } name)
                {
                    if (sizes != null && f.TryGetProperty("size", out var z) && z.ValueKind == System.Text.Json.JsonValueKind.Number) sizes[name] = z.GetInt64();
                    map[name] = f.TryGetProperty("sha256", out var s) && s.ValueKind == System.Text.Json.JsonValueKind.String ? s.GetString() : null;
                }
            return new MirrorManifest(revision, map);
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException or KeyNotFoundException or InvalidOperationException)
        {
            return null;
        }
    }

    // ---------------------------------------------------------------------------------------------------
    // Hugging Face's own sha256 (the tree API's lfs.oid): what a download falls back to when the models host does not have the file
    // ---------------------------------------------------------------------------------------------------

    private static readonly Dictionary<string, Task<Dictionary<string, string>?>> HfTrees = new(StringComparer.Ordinal);

    /// <summary>Forgets what was read about a repo (the mirror's manifest, Hugging Face's list), so that the next question asks the hosts again: a branch can move while a process runs.</summary>
    internal static void AskAgain(string repoId, string revision)
    {
        lock (Manifests) Manifests.Remove(repoId);
        lock (HfTrees) HfTrees.Remove(repoId + "@" + revision);
    }

    /// <summary>
    /// The sha256 Hugging Face publishes for <paramref name="filePath"/> in <paramref name="repoId"/> at <paramref name="revision"/>: the tree API's
    /// <c>lfs.oid</c>, the exact bytes a download of that revision gets (the same claim a mirror manifest makes for the copy it serves). For a repo, or a file,
    /// the models host does not mirror: a downloader falls back to Hugging Face for it, so this is its id. Null for a non-LFS file (Hugging Face publishes
    /// no sha256 for small git files), a gated / missing repo, or any error. One tree listing (all pages) per repo and revision per process.
    /// (2026-11-30, Lore: a browser naming the weights it wants to OFFLOAD, not download, got null for every unmirrored repo.)
    /// </summary>
    public static async Task<ModelContentId?> HuggingFaceContentIdAsync(string repoId, string filePath, string revision = "main")
    {
        if (string.IsNullOrEmpty(repoId) || string.IsNullOrEmpty(filePath) || UserFiles.Is(repoId)) return null;
        string key = repoId + "@" + revision;
        Task<Dictionary<string, string>?> task;
        lock (HfTrees)
        {
            if (!HfTrees.TryGetValue(key, out task!)) HfTrees[key] = task = LoadHfTreeAsync(repoId, revision);
        }
        var map = await task.ConfigureAwait(false);
        // a pinned commit (40 hex) is the commit; a branch ("main") names none
        string? commit = revision.Length == 40 && revision.All(Uri.IsHexDigit) ? revision.ToLowerInvariant() : null;
        return map != null && map.TryGetValue(filePath, out var sha) ? new ModelContentId(sha, commit) : null;
    }

    /// <summary>Did Hugging Face's list for the repo arrive? Then a file without a sha256 in it has none; without the list nothing is known. Asks nothing that was not asked before.</summary>
    internal static async Task<bool> HuggingFaceAnsweredAsync(string repoId, string revision)
    {
        Task<Dictionary<string, string>?>? task;
        lock (HfTrees) HfTrees.TryGetValue(repoId + "@" + revision, out task);
        return task != null && await task.ConfigureAwait(false) != null;
    }

    private static async Task<Dictionary<string, string>?> LoadHfTreeAsync(string repoId, string revision, TreeDetails? more = null)
    {
        try
        {
            var map = new Dictionary<string, string>(StringComparer.Ordinal);
            string? url = $"{HuggingFaceBaseUrl}/api/models/{repoId}/tree/{Uri.EscapeDataString(revision)}?recursive=true{(more != null ? "&expand=true" : "")}";      // expand: with the last commit of each file, in the same request
            for (int page = 0; url != null && page < 50; page++)
            {
                using var res = await ListAsync(url).ConfigureAwait(false);
                if (!res.IsSuccessStatusCode) return map.Count > 0 ? map : null;
                using (var doc = System.Text.Json.JsonDocument.Parse(await res.Content.ReadAsStringAsync().ConfigureAwait(false)))
                    foreach (var e in doc.RootElement.EnumerateArray())
                    {
                        if (more != null && !e.TryGetProperty("lfs", out _) && e.TryGetProperty("path", out var small) && small.GetString() is { } its && e.TryGetProperty("oid", out var git) && git.GetString() is { Length: 40 } blob
                            && !(e.TryGetProperty("type", out var kind) && kind.GetString() == "directory"))
                            more.Small[its] = new(blob.ToLowerInvariant(), e.TryGetProperty("size", out var length) && length.ValueKind == System.Text.Json.JsonValueKind.Number ? length.GetInt64() : null, LastChanged(e));
                        if (e.TryGetProperty("path", out var p) && p.GetString() is { } path && e.TryGetProperty("lfs", out var lfs)
                            && lfs.ValueKind == System.Text.Json.JsonValueKind.Object && lfs.TryGetProperty("oid", out var oid)
                            && oid.GetString() is { Length: 64 } sha)
                        {
                            map[path] = sha.ToLowerInvariant();
                            if (more == null) continue;
                            if (lfs.TryGetProperty("size", out var z) && z.ValueKind == System.Text.Json.JsonValueKind.Number) more.Sizes[path] = z.GetInt64();
                            if (LastChanged(e) is { } when) more.Changed[path] = when;
                        }
                    }
                url = NextPage(res); if (more != null) more.Whole = url == null;                                                  // the tree API pages large repos with a Link: <...>; rel="next" header
            }
            return map;
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException or InvalidOperationException)
        {
            return null;
        }
    }

    private static DateTimeOffset? LastChanged(System.Text.Json.JsonElement file)
        => file.TryGetProperty("lastCommit", out var c) && c.ValueKind == System.Text.Json.JsonValueKind.Object && c.TryGetProperty("date", out var at) && at.ValueKind == System.Text.Json.JsonValueKind.String && at.TryGetDateTimeOffset(out var when) ? when : null;

    private static string? NextPage(HttpResponseMessage res)
    {
        if (!res.Headers.TryGetValues("Link", out var links)) return null;
        foreach (var link in links)
            foreach (var part in link.Split(','))
                if (part.Contains("rel=\"next\"", StringComparison.Ordinal) && part.IndexOf('<') is int a and >= 0 && part.IndexOf('>', a) is int b and > 0)
                    return part[(a + 1)..b];
        return null;
    }

    /// <summary>True for an answer that means "this host cannot give you the file right now" and a second source might: not found, forbidden, rate limited, server errors.</summary>
    public static bool ShouldFallBack(System.Net.HttpStatusCode status)
        => status is System.Net.HttpStatusCode.NotFound or System.Net.HttpStatusCode.Forbidden or System.Net.HttpStatusCode.TooManyRequests
            or System.Net.HttpStatusCode.RequestTimeout || (int)status >= 500;

    /// <summary>Total size of a URL: a 0-0 range GET reading <c>Content-Range</c>, with HEAD as a fallback; falls back to Hugging Face like every other request here.</summary>
    /// <remarks>
    /// Range probe FIRST, deliberately: a 0-0 range GET with <see cref="HttpCompletionOption.ResponseHeadersRead"/> is exactly one request and no body,
    /// same as HEAD, and it works against origins that refuse HEAD as well as those that do not. HEAD remains the fallback for an origin that refuses ranges.
    /// </remarks>
    public static async Task<long> ProbeSizeAsync(HttpClient http, string url, CancellationToken ct = default)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, url);
            req.Headers.Range = new System.Net.Http.Headers.RangeHeaderValue(0, 0);
            BrowserCache.RangeNoStore(req);
            using var res = await SendAsync(http, req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (res.IsSuccessStatusCode)
            {
                // A 206's Content-Length is the PART (1 byte) - only Content-Range carries the file size.
                var total = res.Content.Headers.ContentRange?.Length;
                if (total is > 0) return total.Value;
                // a compressed response's Content-Length is not the file's size
                if (res.StatusCode == System.Net.HttpStatusCode.OK && res.Content.Headers.ContentEncoding.Count == 0 && res.Content.Headers.ContentLength is > 0 and var full)
                    return full;
                // Content-Range is not CORS-safelisted: a host that does not expose it (GitHub Pages) answers 206 with no visible total. An open-ended range asks for the rest
                // of the file, and its Content-Length (which IS visible) is then the file's size: with a Range header the browser asks for identity. The body is not read. HEAD
                // is no substitute: without a Range header the browser asks for gzip, and the Content-Length is the compressed size with its Content-Encoding hidden.
                if (OperatingSystem.IsBrowser() && res.StatusCode == System.Net.HttpStatusCode.PartialContent)
                {
                    using var rest = new HttpRequestMessage(HttpMethod.Get, url);
                    rest.Headers.Range = new System.Net.Http.Headers.RangeHeaderValue(0, null);
                    BrowserCache.RangeNoStore(rest);
                    rest.Options.Set(new HttpRequestOptionsKey<bool>("WebAssemblyEnableStreamingResponse"), true);   // the body is never buffered: disposing the response aborts it
                    using var restRes = await SendAsync(http, rest, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                    if (restRes.StatusCode == System.Net.HttpStatusCode.PartialContent && restRes.Content.Headers.ContentLength is > 0 and var size)
                        return size;
                }
            }
        }
        catch (HttpRequestException) { /* fall through to HEAD */ }

        using var head = new HttpRequestMessage(HttpMethod.Head, url);
        using var headRes = await SendAsync(http, head, HttpCompletionOption.ResponseContentRead, ct).ConfigureAwait(false);
        headRes.EnsureSuccessStatusCode();
        return headRes.Content.Headers.ContentEncoding.Count == 0 ? headRes.Content.Headers.ContentLength ?? -1 : -1;
    }

    // ---------------------------------------------------------------------------------------------------
    // mirror index: which repos and files the models host has (mirrors.json, written by the mirror tool)
    // ---------------------------------------------------------------------------------------------------

    /// <summary>The index file at the root of the models host: <c>{"repos": {"org/repo": ["file", ...]}}</c>, every mirrored repo and its files.</summary>
    public const string MirrorIndexFile = "mirrors.json";

    /// <summary>
    /// Consult <see cref="MirrorIndexFile"/> before asking the models host for a file (default on): a repo or file that is not mirrored goes straight to
    /// Hugging Face, instead of a request that the host answers 404 (one red console line per file in a browser, and a wasted round trip). When the index
    /// cannot be read (a custom <see cref="BaseUrl"/> without one, no network) every file is tried on the host first, as before.
    /// </summary>
    public static bool UseMirrorIndex { get; set; } = true;

    private static readonly HttpClient IndexHttp = new() { Timeout = TimeSpan.FromSeconds(20) };
    private static readonly object IndexLock = new();
    private static Task<Dictionary<string, HashSet<string>>?>? _index;
    private static string? _indexBase;
    private static DateTime _indexStartedUtc;

    /// <summary>
    /// How long a failed read of the index stands before the next request reads it again. A read that failed used to stand for the life of the process
    /// (2026-11-27: one 20 s timeout in a sweep left that process sending every unmirrored file to the models host first; in a browser tab that is a
    /// 404 and a wasted round trip per file until the page reloads). A read that succeeded is kept as before (<see cref="ResetMirrorIndex"/>).
    /// </summary>
    internal static TimeSpan MirrorIndexRetryAfter { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>How many times the index was requested from the host in this process (tests).</summary>
    internal static int MirrorIndexLoadAttempts;

    private static Task<Dictionary<string, HashSet<string>>?> MirrorIndexAsync()
    {
        lock (IndexLock)
        {
            var b = BaseUrl.TrimEnd('/');
            bool failed = _index is { IsCompleted: true } t && (!t.IsCompletedSuccessfully || t.Result == null);
            if (_index == null || _indexBase != b || (failed && DateTime.UtcNow - _indexStartedUtc >= MirrorIndexRetryAfter))
            {
                _indexBase = b; _indexStartedUtc = DateTime.UtcNow;
                Interlocked.Increment(ref MirrorIndexLoadAttempts);
                _index = LoadIndexAsync(b);
            }
            return _index;
        }
    }

    private static async Task<Dictionary<string, HashSet<string>>?> LoadIndexAsync(string baseUrl)
    {
        try
        {
            using var res = await IndexHttp.GetAsync($"{baseUrl}/{MirrorIndexFile}").ConfigureAwait(false);
            if (!res.IsSuccessStatusCode) return null;
            using var doc = System.Text.Json.JsonDocument.Parse(await res.Content.ReadAsStringAsync().ConfigureAwait(false));
            var repos = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
            foreach (var r in doc.RootElement.GetProperty("repos").EnumerateObject())
                repos[r.Name] = new HashSet<string>(r.Value.EnumerateArray().Select(f => f.GetString() ?? ""), StringComparer.Ordinal);
            return repos;
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException or KeyNotFoundException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>
    /// The URL to ask first for <paramref name="url"/>: itself, or its Hugging Face twin when the mirror index says the models host does not have that file
    /// (see <see cref="UseMirrorIndex"/>). A URL that is not a repo file on the models host comes back unchanged.
    /// </summary>
    public static async Task<string> PreferredUrlAsync(string url)
    {
        if (!UseMirrorIndex) return url;
        var alt = GetFallbackUrl(url);
        if (alt == null) return url;
        var idx = await MirrorIndexAsync().ConfigureAwait(false);
        if (idx == null) return url;
        var path = url[(BaseUrl.TrimEnd('/').Length + 1)..].Split('?')[0];
        var seg = path.Split('/');                                  // [datasets/]org/repo/resolve/revision/file...
        int d = seg[0] == "datasets" ? 1 : 0;
        string repo = string.Join('/', seg.Take(2 + d)), file = Uri.UnescapeDataString(string.Join('/', seg.Skip(4 + d)));
        return idx.TryGetValue(repo, out var files) && files.Contains(file) ? url : alt;
    }

    /// <summary>Forget the loaded mirror index (it is read again on the next request): for tests, or after a new repo was mirrored.</summary>
    public static void ResetMirrorIndex() { lock (IndexLock) { _index = null; _indexBase = null; } }

    /// <summary>Tell listeners a download fell back. Called by the transports.</summary>
    public static void ReportFallback(string failedUrl, string fallbackUrl, string reason) => Fallback?.Invoke(failedUrl, fallbackUrl, reason);

    // the browser handler's per-request options (response streaming, fetch cache mode): without them a fallback download was buffered whole
    private static void CopyOptions(HttpRequestMessage from, HttpRequestMessage to)
    {
        foreach (var o in from.Options) ((IDictionary<string, object?>)to.Options)[o.Key] = o.Value;
    }

    /// <summary>
    /// <c>http.SendAsync</c> that falls back to the Hugging Face twin when the request is for the models host and it answers
    /// <see cref="ShouldFallBack"/> or cannot be reached. Any other request goes through untouched.
    /// </summary>
    /// <param name="fallbackAuthorization">Sent ONLY on the Hugging Face request (a token for a gated model belongs to Hugging Face, never to the models host).</param>
    public static async Task<HttpResponseMessage> SendAsync(HttpClient http, HttpRequestMessage request,
        HttpCompletionOption completion = HttpCompletionOption.ResponseContentRead, CancellationToken cancellationToken = default,
        System.Net.Http.Headers.AuthenticationHeaderValue? fallbackAuthorization = null)
    {
        // A relative request URI is resolved by HttpClient against its BaseAddress (the Blazor pattern, and the tests' "models/..." paths): resolve it the same way
        // to decide whether it is on the models host; one that stays relative has no Hugging Face twin and goes through untouched.
        var requestUri = request.RequestUri is { IsAbsoluteUri: false } rel && http.BaseAddress != null ? new Uri(http.BaseAddress, rel) : request.RequestUri;
        var alt = requestUri is { IsAbsoluteUri: true } uri ? GetFallbackUrl(uri.AbsoluteUri) : null;
        if (alt == null) return await http.SendAsync(request, completion, cancellationToken).ConfigureAwait(false);

        // not mirrored (the index says so): straight to Hugging Face, no 404 from the models host first
        if (await PreferredUrlAsync(requestUri!.AbsoluteUri).ConfigureAwait(false) == alt)
        {
            var direct = new HttpRequestMessage(request.Method, alt);   // not disposed here: the returned response may still reference it
            foreach (var h in request.Headers) direct.Headers.TryAddWithoutValidation(h.Key, h.Value);
            CopyOptions(request, direct);
            if (fallbackAuthorization != null) direct.Headers.Authorization = fallbackAuthorization;
            return await http.SendAsync(direct, completion, cancellationToken).ConfigureAwait(false);
        }

        string reason;
        try
        {
            var response = await http.SendAsync(request, completion, cancellationToken).ConfigureAwait(false);
            if (!ShouldFallBack(response.StatusCode)) return response;
            reason = $"HTTP {(int)response.StatusCode}";
            response.Dispose();
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException && !cancellationToken.IsCancellationRequested)
        {
            reason = ex.GetType().Name + ": " + ex.Message;
        }
        ReportFallback(requestUri!.AbsoluteUri, alt, reason);
        var second = new HttpRequestMessage(request.Method, alt);   // not disposed here: the returned response may still reference it
        foreach (var h in request.Headers) second.Headers.TryAddWithoutValidation(h.Key, h.Value);
        CopyOptions(request, second);
        if (fallbackAuthorization != null) second.Headers.Authorization = fallbackAuthorization;
        return await http.SendAsync(second, completion, cancellationToken).ConfigureAwait(false);
    }
}
