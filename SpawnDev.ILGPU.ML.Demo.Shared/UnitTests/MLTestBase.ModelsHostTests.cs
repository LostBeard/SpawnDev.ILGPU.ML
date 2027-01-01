using System.Net;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// <see cref="ModelsHost"/>: where models come from (https://models.spawndev.com, Hugging Face as the fallback). Real requests to the real hosts,
/// no mocks: the URL shapes are checked against what the host actually serves, and the fallback is exercised with files that exist on Hugging Face
/// and are NOT on the models host.
/// </summary>
/// <remarks>
/// Fixtures: <c>Xenova/distilgpt2/generation_config.json</c> (124 bytes) is on Hugging Face and deliberately NOT mirrored, so a request for it on the
/// models host is a 404 that the fallback must turn into a 200. If it ever gets mirrored these tests fail loudly (the first one asserts it is
/// absent), and another unmirrored file must be chosen.
/// </remarks>
public abstract partial class MLTestBase
{
    private const string UnmirroredRepo = "Xenova/distilgpt2", UnmirroredFile = "generation_config.json";
    private const int UnmirroredBytes = 124;
    private const string SherpaVocoderArchive = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-zh-en-emilia.tar.bz2";
    private const string SherpaVocoderMember = "sherpa-onnx-zipvoice-distill-zh-en-emilia/vocos_24khz.onnx";

    /// <summary>Records the fallbacks one test provokes (only the ones for its own URLs, so tests running side by side cannot see each other's).</summary>
    private sealed class FallbackLog : IDisposable
    {
        private readonly Func<string, bool> _mine;
        public readonly List<(string Failed, string Tried, string Why)> Events = new();
        public FallbackLog(Func<string, bool> mine) { _mine = mine; ModelsHost.Fallback += OnFallback; }
        private void OnFallback(string failed, string tried, string why) { if (_mine(failed)) lock (Events) Events.Add((failed, tried, why)); }
        public void Dispose() => ModelsHost.Fallback -= OnFallback;
    }

    /// <summary>Every URL shape is built the way the host stores it, and the fallback maps by swapping the host. Pure: no network.</summary>
    [TestMethod(Timeout = 30000)]
    public async Task ModelsHost_BuildsEveryUrlShapeAndMapsToItsHuggingFaceTwin() => await RunTest(async accelerator =>
    {
        var b = ModelsHost.BaseUrl.TrimEnd('/');
        Ur_Expect(ModelsHost.GetUrl("Xenova/distilgpt2", "onnx/decoder_model.onnx") == $"{b}/Xenova/distilgpt2/resolve/main/onnx/decoder_model.onnx", "repo file url");
        Ur_Expect(HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "tokenizer.json") == $"{b}/Xenova/distilgpt2/resolve/main/tokenizer.json", "GetDownloadUrl builds the models-host url");
        Ur_Expect(HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "tokenizer.json", "abc123") == "https://huggingface.co/Xenova/distilgpt2/resolve/abc123/tokenizer.json", "only main is mirrored: another revision is Hugging Face's");
        Ur_Expect(ModelsHost.GetOllamaUrl("gemma4", "12b", "model") == $"{b}/ollama/gemma4/12b/gemma4-12b-model.gguf", "an Ollama layer is stored under the name the hub cached it by");
        Ur_Expect(ModelsHost.GetArchiveMemberUrl(SherpaVocoderArchive, SherpaVocoderMember)
            == $"{b}/github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-zh-en-emilia/vocos_24khz.onnx", "an archive member is a plain file under the archive's url minus the extension");
        // the Ollama-layout install shapes (manifest verbatim, blobs by digest, index; served: ModelsHost_ServesEveryUrlShapeItBuilds)
        const string hex = "667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29";
        Ur_Expect(ModelsHost.GetOllamaManifestUrl("llama3.1", "8b") == $"{b}/ollama/llama3.1/8b/manifest", "an Ollama manifest url");
        Ur_Expect(ModelsHost.GetOllamaBlobUrl("sha256:" + hex) == $"{b}/ollama/blobs/sha256-{hex}", "a blob by the digest a manifest writes");
        Ur_Expect(ModelsHost.GetOllamaBlobUrl("sha256-" + hex.ToUpperInvariant()) == $"{b}/ollama/blobs/sha256-{hex}", "a blob by the cache's file name, lower-cased");
        Ur_Expect(ModelsHost.GetOllamaIndexUrl() == $"{b}/ollama/index.json", "the install index url");
        Ur_Expect(ModelsHost.GetFallbackUrl(ModelsHost.GetOllamaBlobUrl("sha256:" + hex)) == null, "an Ollama blob has no Hugging Face twin");
        foreach (var badDigest in new[] { "sha256:abc", "md5:" + hex, hex + "00", "sha256:" + hex[..63] + "g" })
        {
            bool refused = false;
            try { ModelsHost.GetOllamaBlobUrl(badDigest); } catch (ArgumentException) { refused = true; }
            Ur_Expect(refused, $"a malformed digest is refused: {badDigest}");
        }

        Ur_Expect(ModelsHost.GetFallbackUrl($"{b}/Xenova/distilgpt2/resolve/main/tokenizer.json") == "https://huggingface.co/Xenova/distilgpt2/resolve/main/tokenizer.json", "repo file -> Hugging Face twin");
        Ur_Expect(ModelsHost.GetFallbackUrl($"{b}/datasets/LostBeard/spawnscene-samples/resolve/main/a/001.jpg") == "https://huggingface.co/datasets/LostBeard/spawnscene-samples/resolve/main/a/001.jpg", "dataset -> Hugging Face twin");
        Ur_Expect(ModelsHost.GetFallbackUrl($"{b}/Xenova/distilgpt2/resolve/main/tokenizer.json?_dl=1") == "https://huggingface.co/Xenova/distilgpt2/resolve/main/tokenizer.json?_dl=1", "the query string travels with it");
        Ur_Expect(ModelsHost.GetFallbackUrl($"{b}/ollama/gemma4/12b/gemma4-12b-model.gguf") == null, "an Ollama layer has no Hugging Face twin");
        Ur_Expect(ModelsHost.GetFallbackUrl(ModelsHost.GetArchiveMemberUrl(SherpaVocoderArchive, SherpaVocoderMember)) == null, "an archive member has no Hugging Face twin");
        Ur_Expect(ModelsHost.GetFallbackUrl("https://example.com/a/b/resolve/main/c") == null, "a foreign host is never rewritten");
        Ur_Expect(ModelsHost.GetFallbackUrl("https://huggingface.co/a/b/resolve/main/c") == null, "a Hugging Face url has nothing to fall back to");

        foreach (var s in new[] { HttpStatusCode.NotFound, HttpStatusCode.Forbidden, HttpStatusCode.TooManyRequests, HttpStatusCode.RequestTimeout, HttpStatusCode.BadGateway, HttpStatusCode.ServiceUnavailable })
            Ur_Expect(ModelsHost.ShouldFallBack(s), $"{(int)s} falls back");
        foreach (var s in new[] { HttpStatusCode.OK, HttpStatusCode.PartialContent, HttpStatusCode.NotModified, HttpStatusCode.RequestedRangeNotSatisfiable })
            Ur_Expect(!ModelsHost.ShouldFallBack(s), $"{(int)s} does not fall back");

        bool threw = false;
        try { ModelsHost.GetArchiveMemberUrl("https://example.com/model.onnx", "a/b"); } catch (ArgumentException) { threw = true; }
        Ur_Expect(threw, "a url that is not an archive is refused");
        threw = false;
        try { ModelsHost.GetArchiveMemberUrl(SherpaVocoderArchive, "no-top-folder.onnx"); } catch (ArgumentException) { threw = true; }
        Ur_Expect(threw, "a member without its top folder is refused");
        await Task.CompletedTask;
    });

    /// <summary>
    /// What the builders produce is what the host SERVES, for every shape (repo file, dataset file, Ollama layer, archive member): no fallback happens,
    /// because a fallback here would hide a file missing from the host - the exact mistake the fallback makes invisible.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_ServesEveryUrlShapeItBuilds() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var urls = new (string What, string Url)[]
        {
            ("repo file", HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "tokenizer.json")),
            ("dataset file", ModelsHost.GetUrl("datasets/LostBeard/spawnscene-samples", "pinecone/001.jpg")),
            ("ollama layer", ModelsHost.GetOllamaUrl("gemma3", "4b", "license")),
            ("archive member", ModelsHost.GetArchiveMemberUrl(SherpaVocoderArchive, SherpaVocoderMember)),
            // the Ollama-layout install shapes (llama3.1:8b, hosted 2026-11-01): the manifest, a blob by digest (the 12 KB license), the index
            ("ollama manifest", ModelsHost.GetOllamaManifestUrl("llama3.1", "8b")),
            ("ollama blob", ModelsHost.GetOllamaBlobUrl("sha256:0ba8f0e314b4264dfd19df045cde9d4c394a52474bf92ed6a3de22a4ca31a177")),
            ("ollama index", ModelsHost.GetOllamaIndexUrl()),
        };
        using var log = new FallbackLog(u => urls.Any(x => x.Url == u));
        foreach (var (what, url) in urls)
        {
            long size;
            try { size = await ModelsHost.ProbeSizeAsync(http, url); }
            catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException)
            { throw new UnsupportedTestException($"models host unreachable ({ex.GetType().Name}) - needs internet"); }
            Ur_Expect(size > 0, $"{what}: the host serves {url} (size {size})");
        }
        Ur_Expect(log.Events.Count == 0, $"no request fell back to Hugging Face: {string.Join("; ", log.Events.Select(e => e.Failed + " (" + e.Why + ")"))}");
    });

    /// <summary>
    /// A file the host lacks (404) is fetched from Hugging Face's twin URL by itself, once, and a file nobody has is still a 404. Real network on both sides.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_FallsBackToHuggingFaceForAFileTheHostLacks() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var url = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, UnmirroredFile);
        var nowhere = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, "definitely-not-a-real-file.bin");
        using var log = new FallbackLog(u => u == url || u == nowhere);
        using var noIndex = new MirrorIndexOff();             // the fallback itself: the mirror index would send the fixture straight to Hugging Face

        HttpResponseMessage direct;
        try { direct = await http.GetAsync(url); }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException)
        { throw new UnsupportedTestException($"models host unreachable ({ex.GetType().Name}) - needs internet"); }
        using (direct)
            Ur_Expect(direct.StatusCode == HttpStatusCode.NotFound, $"the fixture must NOT be mirrored on the models host (got {(int)direct.StatusCode}); pick another unmirrored file");

        using (var req = new HttpRequestMessage(HttpMethod.Get, url))
        using (var res = await ModelsHost.SendAsync(http, req))
        {
            Ur_Expect(res.StatusCode == HttpStatusCode.OK, $"the fallback answered {(int)res.StatusCode}");
            Ur_Expect((await res.Content.ReadAsByteArrayAsync()).Length == UnmirroredBytes, "the bytes are the file's");
        }
        Ur_Expect(log.Events.Count == 1 && log.Events[0].Failed == url && log.Events[0].Tried == $"https://huggingface.co/{UnmirroredRepo}/resolve/main/{UnmirroredFile}",
            $"exactly one fallback, to the Hugging Face twin: {string.Join("; ", log.Events.Select(e => e.Tried))}");

        var viaClient = await new HuggingFaceClient(http).DownloadFileAsync(UnmirroredRepo, UnmirroredFile);
        Ur_Expect(viaClient.Length == UnmirroredBytes, $"HuggingFaceClient.DownloadFileAsync falls back too ({viaClient.Length} bytes)");

        using (var req = new HttpRequestMessage(HttpMethod.Get, nowhere))
        using (var res = await ModelsHost.SendAsync(http, req))
            Ur_Expect(res.StatusCode == HttpStatusCode.NotFound, $"a file nobody has is still a 404, not a hang or a 200 (got {(int)res.StatusCode})");
    });

    /// <summary>
    /// 🔴 A Hugging Face token belongs to Hugging Face: the request to the models host must not carry it, the fallback request to huggingface.co must.
    /// A spy handler sits on the REAL network path and records what was sent (desktop: the browser's fetch cannot be spied on this way).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_TheHuggingFaceTokenNeverReachesTheModelsHost() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("a request spy needs HttpClientHandler, which the browser does not have");
        var spy = new RequestSpy(new HttpClientHandler());
        using var http = new HttpClient(spy) { Timeout = TimeSpan.FromMinutes(1) };
        using (new MirrorIndexOff())                          // the fallback path: models host first, then Hugging Face
        {
            try { await new HuggingFaceClient(http, "hf_test_token_not_a_real_one").DownloadFileAsync(UnmirroredRepo, UnmirroredFile); }
            catch (HttpRequestException) { /* Hugging Face rejects a fake token with 401: only what was SENT matters here */ }
        }

        var toModels = spy.Requests.Where(r => r.Host.Contains("models.spawndev.com")).ToList();
        var toHf = spy.Requests.Where(r => r.Host.EndsWith("huggingface.co")).ToList();
        Ur_Expect(toModels.Count >= 1, "the models host was tried first");
        Ur_Expect(toModels.All(r => !r.HasAuthorization), "no request to the models host carries the token");
        Ur_Expect(toHf.Count >= 1 && toHf.All(r => r.HasAuthorization), $"the fallback request to Hugging Face carries it ({toHf.Count} request(s))");

        // with the mirror index (the default): an unmirrored file never touches the models host, and the token still goes to Hugging Face
        spy.Requests.Clear();
        try { await new HuggingFaceClient(http, "hf_test_token_not_a_real_one").DownloadFileAsync(UnmirroredRepo, UnmirroredFile); }
        catch (HttpRequestException) { }
        Ur_Expect(spy.Requests.All(r => !r.Host.Contains("models.spawndev.com")), $"index on: no request to the models host ({string.Join(", ", spy.Requests.Select(r => r.Host))})");
        Ur_Expect(spy.Requests.Count(r => r.Host.EndsWith("huggingface.co")) >= 1 && spy.Requests.Where(r => r.Host.EndsWith("huggingface.co")).All(r => r.HasAuthorization), "index on: the direct Hugging Face request carries the token");
        await Task.CompletedTask;
    });

    /// <summary>
    /// 🔴 A relative request URI (the Blazor pattern: an HttpClient with a BaseAddress and "models/x.onnx" paths, which the whole CreateFromFile test family uses) is resolved
    /// against BaseAddress, not rejected: a relative URI on a foreign host goes through untouched, one that resolves onto the models host still falls back to its
    /// Hugging Face twin. Offline and deterministic: a stub handler answers instead of the network (it is not an HttpClientHandler, so it runs in the browser too).
    /// This crashed with "This operation is not supported for a relative URI" in ModelsHost.SendAsync and took 22 tests down on every lane.
    /// </summary>
    [TestMethod(Timeout = 30000)]
    public async Task ModelsHost_RelativeRequestUriIsResolvedAgainstTheBaseAddress() => await RunTest(async accelerator =>
    {
        var seen = new List<string>();
        var stub = new StubHandler(r =>
        {
            seen.Add(r.RequestUri!.AbsoluteUri);
            return new HttpResponseMessage(r.RequestUri.Host.Contains("models") ? HttpStatusCode.NotFound : HttpStatusCode.OK) { Content = new ByteArrayContent(new byte[] { 1, 2, 3 }) };
        });

        // 1. foreign host: untouched, one request, answered as is
        using (var http = new HttpClient(stub) { BaseAddress = new Uri("https://app.example.test/") })
        using (var req = new HttpRequestMessage(HttpMethod.Get, "models/squeezenet/model.onnx"))
        using (var res = await ModelsHost.SendAsync(http, req))
        {
            Ur_Expect(res.StatusCode == HttpStatusCode.OK, $"a relative url on a foreign host goes through ({(int)res.StatusCode})");
            Ur_Expect(seen.Count == 1 && seen[0] == "https://app.example.test/models/squeezenet/model.onnx", $"one request, resolved against the base address: {string.Join(", ", seen)}");
        }

        // 2. resolves onto the models host: 404 there, falls back to the Hugging Face twin
        seen.Clear();
        var fallbacks = new List<(string Failed, string Tried)>();
        void OnFallback(string failed, string tried, string why) { lock (fallbacks) fallbacks.Add((failed, tried)); }
        var modelsBase = new Uri(ModelsHost.BaseUrl.TrimEnd('/') + "/");
        ModelsHost.Fallback += OnFallback;
        using var noIndex = new MirrorIndexOff();             // the stub plays both hosts; the real index would route this file straight to Hugging Face
        try
        {
            using var http = new HttpClient(stub) { BaseAddress = modelsBase };
            using var req = new HttpRequestMessage(HttpMethod.Get, "Xenova/distilgpt2/resolve/main/generation_config.json");
            using var res = await ModelsHost.SendAsync(http, req);
            Ur_Expect(res.StatusCode == HttpStatusCode.OK, $"the fallback answered ({(int)res.StatusCode})");
            Ur_Expect(seen.Count == 2 && seen[1] == "https://huggingface.co/Xenova/distilgpt2/resolve/main/generation_config.json", $"models host first, then the Hugging Face twin: {string.Join(", ", seen)}");
            Ur_Expect(fallbacks.Count == 1 && fallbacks[0].Failed == modelsBase + "Xenova/distilgpt2/resolve/main/generation_config.json", $"the fallback event carries the resolved url: {string.Join("; ", fallbacks.Select(f => f.Failed))}");
        }
        finally { ModelsHost.Fallback -= OnFallback; }
        await Task.CompletedTask;
    });

    /// <summary>
    /// The OPFS cache HITS for a file the models host does not mirror (Lore 10-25: the downloader recorded the Hugging Face URL it fetched from, the hit check compared
    /// with the requested models-host URL, so every unmirrored model downloaded again on every load). The entry records the requested URL; a second open starts no
    /// download; an entry written by the old code (recording the Hugging Face twin) is a hit too. Browser only.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_OpfsCacheHitsForAnUnmirroredFile() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var url = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, UnmirroredFile);
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-modelshost" };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var source = new HubModelSource(cache, http);
        const string key = "modelshost-cachehit-fixture";
        await cache.RemoveAsync(key);
        int downloads = 0;
        void OnActive() => downloads++;
        cache.Downloader.ActiveDownloadsChanged += OnActive;
        try
        {
            await using (var s1 = await source.OpenUrlAsync(url, key, UnmirroredBytes)) Ur_Expect(s1.Length == UnmirroredBytes, $"first open: {s1.Length} bytes");
            var state = await cache.GetStateAsync(key);
            Ur_Expect(state.Complete && state.SourceRef == url, $"the entry records the requested url: '{state.SourceRef}'");
            Ur_Expect(downloads > 0, "the first open downloaded");
            downloads = 0;
            await using (var s2 = await source.OpenUrlAsync(url, key, UnmirroredBytes)) Ur_Expect(s2.Length == UnmirroredBytes, $"second open: {s2.Length} bytes");
            Ur_Expect(downloads == 0, $"the second open is a cache hit: {downloads} download event(s)");
            // an entry the old code wrote: SourceRef = the Hugging Face twin
            var twin = ModelsHost.GetFallbackUrl(url)!;
            await cache.SetStateAsync(key, twin, state.TotalBytes, state.BytesWritten, true, state.ETag);
            await using (var s3 = await source.OpenUrlAsync(url, key, UnmirroredBytes)) Ur_Expect(s3.Length == UnmirroredBytes, $"legacy entry: {s3.Length} bytes");
            Ur_Expect(downloads == 0, $"an entry recording the Hugging Face twin is a hit too: {downloads} download event(s)");
        }
        finally
        {
            cache.Downloader.ActiveDownloadsChanged -= OnActive;
            await cache.RemoveAsync(key);
        }
    });

    /// <summary>
    /// The browser clears the origin's storage while the page is open (2026-11-24, Lore, the live site in Chrome: OPFS went to 0 entries mid-session and
    /// every model load after that failed with "A requested file or directory could not be found at the time an operation was processed", downloads
    /// included). The cache holds one OPFS directory handle for the page's life; once its directory is deleted, every operation through it throws
    /// NotFoundError. Simulated exactly: cache a file, delete the cache DIRECTORY from the OPFS root behind the cache's back, open again - it must download
    /// again and succeed, and the directory must exist again afterwards. Browser only.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_OpfsCacheRecoversWhenTheBrowserClearsStorage() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var url = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, UnmirroredFile);
        const string dirName = "ilgpu-ml-test-storage-cleared";
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var source = new HubModelSource(cache, http);
        const string key = "storage-cleared-fixture";
        await cache.RemoveAsync(key);
        int downloads = 0;
        void OnActive() => downloads++;
        cache.Downloader.ActiveDownloadsChanged += OnActive;
        using var navigator = js.Get<Navigator>("navigator");
        using var storage = navigator.Storage;
        using var root = await storage.GetDirectory();
        try
        {
            await using (var s1 = await source.OpenUrlAsync(url, key, UnmirroredBytes)) Ur_Expect(s1.Length == UnmirroredBytes, $"first open: {s1.Length} bytes");
            Ur_Expect(downloads > 0, "the first open downloaded");

            // what the browser's storage clearing does: the whole cache directory disappears while the cache still holds its handle
            await root.RemoveEntry(dirName, recursive: true);
            bool gone;
            try { using var probe = await root.GetDirectoryHandle(dirName); gone = false; } catch { gone = true; }
            Ur_Expect(gone, "the cache directory was deleted behind the cache's back (the precondition of this test)");

            downloads = 0;
            await using (var s2 = await source.OpenUrlAsync(url, key, UnmirroredBytes))
                Ur_Expect(s2.Length == UnmirroredBytes, $"after the storage was cleared the open still works: {s2.Length} bytes");
            Ur_Expect(downloads > 0, "the entry was gone, so it downloaded again");
            using var again = await root.GetDirectoryHandle(dirName);   // throws if the cache did not recreate its directory
            downloads = 0;
            await using (var s3 = await source.OpenUrlAsync(url, key, UnmirroredBytes)) Ur_Expect(s3.Length == UnmirroredBytes, $"third open: {s3.Length} bytes");
            Ur_Expect(downloads == 0, $"and the cache works normally again (a hit): {downloads} download event(s)");
        }
        finally
        {
            cache.Downloader.ActiveDownloadsChanged -= OnActive;
            try { await cache.RemoveAsync(key); } catch { }
        }
    });

    /// <summary>Turns <see cref="ModelsHost.UseMirrorIndex"/> off for a block (the fallback tests exercise the path the index avoids).</summary>
    /// <summary>
    /// A failed read of the mirror index is read again after <c>ModelsHost.MirrorIndexRetryAfter</c>, not kept for the life of the process (2026-11-27: one
    /// 20 s timeout in the 5.8.38 sweep left that process sending an unmirrored file to the models host, and ModelsHost_TheHuggingFaceTokenNeverReachesTheModelsHost
    /// failed on it). Offline: the models host is the discard port (connection refused at once, so every read fails).
    /// </summary>
    [TestMethod(Timeout = 30000)]
    public async Task ModelsHost_AFailedMirrorIndexReadIsRetried() => await RunTest(async accelerator =>
    {
        var savedBase = ModelsHost.BaseUrl; var savedRetry = ModelsHost.MirrorIndexRetryAfter; var savedUse = ModelsHost.UseMirrorIndex;
        try
        {
            ModelsHost.UseMirrorIndex = true;
            ModelsHost.BaseUrl = "http://127.0.0.1:9";
            ModelsHost.ResetMirrorIndex();
            var url = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, UnmirroredFile);
            int start = ModelsHost.MirrorIndexLoadAttempts;

            ModelsHost.MirrorIndexRetryAfter = TimeSpan.FromHours(1);          // inside the window: the failure stands, no new read
            Ur_Expect(await ModelsHost.PreferredUrlAsync(url) == url, "with no index the models host is asked first");
            await ModelsHost.PreferredUrlAsync(url);
            int inWindow = ModelsHost.MirrorIndexLoadAttempts - start;
            Ur_Expect(inWindow == 1, $"inside the retry window the failed index is read once, not per request ({inWindow} reads)");

            ModelsHost.MirrorIndexRetryAfter = TimeSpan.Zero;                   // the window has passed: the next request reads the index again
            await ModelsHost.PreferredUrlAsync(url);
            await ModelsHost.PreferredUrlAsync(url);
            int after = ModelsHost.MirrorIndexLoadAttempts - start;
            Ur_Expect(after == 3, $"after the window every request reads the failed index again until it is read ({after} reads, expected 3)");
            Console.WriteLine($"[ModelsHost] failed mirror index: {inWindow} read inside the window, {after} after it");
        }
        finally
        {
            ModelsHost.BaseUrl = savedBase; ModelsHost.MirrorIndexRetryAfter = savedRetry; ModelsHost.UseMirrorIndex = savedUse;
            ModelsHost.ResetMirrorIndex();
        }
    });

    private sealed class MirrorIndexOff : IDisposable
    {
        private readonly bool _was = ModelsHost.UseMirrorIndex;
        public MirrorIndexOff() => ModelsHost.UseMirrorIndex = false;
        public void Dispose() => ModelsHost.UseMirrorIndex = _was;
    }

    /// <summary>
    /// The mirror index (<c>mirrors.json</c> on the models host): a file the host does not mirror goes STRAIGHT to Hugging Face (no 404 on the host, no
    /// fallback event: in a browser each such 404 was a red console line), a mirrored file stays on the host. Real network.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_MirrorIndexSendsUnmirroredFilesStraightToHuggingFace() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        if (!ModelsHost.UseMirrorIndex) throw new Exception("the mirror index is off by default");
        var unmirrored = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, UnmirroredFile);
        var mirrored = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, "tokenizer_config.json");
        ModelsHost.ResetMirrorIndex();
        string pu, pm;
        try { pu = await ModelsHost.PreferredUrlAsync(unmirrored); pm = await ModelsHost.PreferredUrlAsync(mirrored); }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException) { throw new UnsupportedTestException("models host unreachable - needs internet"); }
        Ur_Expect(pu == $"https://huggingface.co/{UnmirroredRepo}/resolve/main/{UnmirroredFile}", $"an unmirrored file goes to Hugging Face first: {pu}");
        Ur_Expect(pm == mirrored, $"a mirrored file stays on the models host: {pm}");
        Ur_Expect(await ModelsHost.PreferredUrlAsync("https://example.com/a/b/resolve/main/c") == "https://example.com/a/b/resolve/main/c", "a foreign url is untouched");
        using var log = new FallbackLog(u => u == unmirrored);
        using (var req = new HttpRequestMessage(HttpMethod.Get, unmirrored))
        using (var res = await ModelsHost.SendAsync(http, req))
        {
            Ur_Expect(res.StatusCode == HttpStatusCode.OK, $"the direct request answered {(int)res.StatusCode}");
            Ur_Expect((await res.Content.ReadAsByteArrayAsync()).Length == UnmirroredBytes, "the bytes are the file's");
        }
        Ur_Expect(log.Events.Count == 0, $"no fallback: the models host was never asked ({log.Events.Count} fallback(s))");
    });

    /// <summary>
    /// The published hash of a file that the models host does not have by its index: nothing is asked for its manifest (a red 404 in the browser's console at every download of an unmirrored model, found by Data on 2026-12-29).
    /// A repo that it has is asked once. Real network.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_NoManifestIsAskedForWhatIsNotMirrored() => await RunTest(async accelerator =>
    {
        if (!ModelsHost.UseMirrorIndex) throw new Exception("the mirror index is off by default");
        const string nobody = "spawndev-tests/not-on-the-models-host";
        ModelsHost.ResetMirrorIndex(); ModelsHost.AskAgain(nobody, "main"); ModelsHost.AskAgain(UnmirroredRepo, "main");
        var mirrored = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, "tokenizer_config.json");
        int before = ModelsHost.ManifestLoadAttempts;
        var none = await ModelsHost.MirrorContentIdAsync(HuggingFaceClient.GetDownloadUrl(nobody, "model.gguf"));
        if (ModelsHost.ManifestLoadAttempts != before && await ModelsHost.PreferredUrlAsync(HuggingFaceClient.GetDownloadUrl(nobody, "model.gguf")) == HuggingFaceClient.GetDownloadUrl(nobody, "model.gguf"))
            throw new UnsupportedTestException("the models host's index did not arrive - needs internet");
        Ur_Expect(none == null, $"a file nobody has got the id {none}");
        Ur_Expect(ModelsHost.ManifestLoadAttempts == before, $"{ModelsHost.ManifestLoadAttempts - before} manifests were asked for a repo that is not mirrored");
        await ModelsHost.MirrorContentIdAsync(mirrored); await ModelsHost.MirrorContentIdAsync(mirrored);
        Ur_Expect(ModelsHost.ManifestLoadAttempts == before + 1, $"{ModelsHost.ManifestLoadAttempts - before} manifests were asked for a mirrored repo, not 1");
    });

    private sealed class StubHandler(Func<HttpRequestMessage, HttpResponseMessage> answer) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) => Task.FromResult(answer(request));
    }

    private sealed class RequestSpy(HttpMessageHandler inner) : DelegatingHandler(inner)
    {
        public readonly List<(string Host, bool HasAuthorization)> Requests = new();
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            lock (Requests) Requests.Add((request.RequestUri!.Host, request.Headers.Authorization != null));
            return base.SendAsync(request, cancellationToken);
        }
    }

    /// <summary>The browser downloader (fetch into OPFS) falls back at the START of a download, and the stream reader falls back per range. Browser only.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_TheBrowserTransportsFallBackToHuggingFaceToo() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var url = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, UnmirroredFile);
        using var log = new FallbackLog(u => u == url);

        // 1. the OPFS downloader (HttpModelDownloader): the first request 404s on the models host, the twin is fetched and cached (index off: it is the fallback under test).
        using var noIndex = new MirrorIndexOff();
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-modelshost" };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var source = new HubModelSource(cache, http);
        const string key = "modelshost-fallback-fixture";
        await cache.RemoveAsync(key);
        try
        {
            await using (var stream = await source.OpenUrlAsync(url, key, UnmirroredBytes))
                Ur_Expect(stream.Length == UnmirroredBytes, $"the downloader fetched the twin: {stream.Length} bytes");
            Ur_Expect(log.Events.Count == 1 && log.Events[0].Tried.StartsWith("https://huggingface.co/"), $"the downloader fell back once: {log.Events.Count}");
        }
        finally { await cache.RemoveAsync(key); }

        // 2. FetchRangeStream (the streaming path): a range the models host cannot give is read from Hugging Face for the rest of the stream.
        log.Events.Clear();
        await using (var ranged = new FetchRangeStream(url, UnmirroredBytes))
        {
            using var first = await ranged.ReadUint8ArrayAsync(50);
            Ur_Expect(first.Length == 50, $"the first range arrived ({first.Length} bytes)");
            using var rest = await ranged.ReadUint8ArrayAsync(100);
            Ur_Expect(rest.Length == UnmirroredBytes - 50, $"the rest arrived too ({rest.Length} bytes)");
            Ur_Expect(ranged.NetworkErrorRetries == 0, $"an HTTP error answer (404) falls back at once, no models-host retry ({ranged.NetworkErrorRetries})");
        }
        Ur_Expect(log.Events.Count == 1, $"the range stream fell back exactly once ({log.Events.Count})");
    });

    /// <summary>
    /// A FAST network failure on the models host (no HTTP answer: connection refused here, a reset in the wild) is retried on the models host once
    /// before the stream falls back to Hugging Face for good: one transient reset used to hand a whole 0.5 GB load to Hugging Face (89 s -> 302 s,
    /// 2026-11-23). The models host is pointed at a closed local port, so every attempt fails at the network level: the range must be retried once,
    /// then fall back once, and the bytes still arrive. Browser only (FetchRangeStream).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_FetchRangeStream_RetriesANetworkFailureOnceBeforeFallingBack() => await RunTest(async accelerator =>
    {
        RequireBrowserRuntime();
        var saved = ModelsHost.BaseUrl;
        try
        {
            ModelsHost.BaseUrl = "http://127.0.0.1:9";   // the discard port: nothing listens, the connection is refused at once
            var url = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, UnmirroredFile);
            Ur_Expect(url.StartsWith("http://127.0.0.1:9/"), $"the URL points at the unreachable models host: {url}");
            Ur_Expect(ModelsHost.GetFallbackUrl(url)?.StartsWith("https://huggingface.co/") == true, "and has a Hugging Face twin");
            using var log = new FallbackLog(u => u == url);
            await using var ranged = new FetchRangeStream(url, UnmirroredBytes);
            using var all = await ranged.ReadUint8ArrayAsync((int)UnmirroredBytes);
            Ur_Expect(all.Length == UnmirroredBytes, $"the bytes arrived from the twin ({all.Length} of {UnmirroredBytes})");
            Ur_Expect(ranged.NetworkErrorRetries == 1, $"the network failure was retried on the models host exactly once ({ranged.NetworkErrorRetries})");
            Ur_Expect(log.Events.Count == 1, $"then the stream fell back exactly once ({log.Events.Count})");
        }
        finally { ModelsHost.BaseUrl = saved; }
    });
}
