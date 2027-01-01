using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A connection that goes silent without an error (Tuvok, 2026-12-24: 43 seconds without a byte on the picture page, no fetch failed). (1) Four ranges that never answer: each is asked for a second time, the download finishes, and none of it counts as a
    /// failed attempt. (2) Nothing answers for a while, the second requests neither, then the line is back: it finishes. (3) A first response and a first part that never come. (4) A slow line, every range later than the limit: the first requests win, nothing
    /// they fetched is thrown away, and it is not asked twice for every range. (5) Cancelled in the middle of the silence: it ends at once.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task HttpModelDownloader_ASilentConnectionIsAskedAgain() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); string key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".silent";
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-silent", PartBytes = 256 * 1024 }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        var down = cache.Downloader; down.MinSegmentBytes = 64 * 1024; down.SegmentBytes = 128 * 1024; down.AskAgainAfter = TimeSpan.FromMilliseconds(400); var clock = System.Diagnostics.Stopwatch.StartNew(); var never = new TaskCompletionSource().Task;
        try
        {
            byte[] right; await using (var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key + ".right")) right = await All(s);
            async Task<(RangeWatch Watch, long Ms)> Load(string what, Func<string, long, Task>? hold, string? fetch = null)
            {
                await cache.RemoveAsync(key); int retries = down.LastRetries; HttpModelDownloader.HoldFetch = hold; if (fetch != null) js.CallVoid("eval", fetch); clock.Restart(); using var late = new CancellationTokenSource(20_000);
                try
                {
                    await using var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, null, late.Token); long ms = clock.ElapsedMilliseconds; if (!(await All(s)).AsSpan().SequenceEqual(right)) throw new Exception($"{what}: other bytes");
                    if (down.LastRetries != retries) throw new Exception($"{what}: counted as {down.LastRetries - retries} failed attempts"); Console.WriteLine($"[Silent] {what}: {ms} ms, asked again {down.LastWatch!.Asked}, of these answered first {down.LastWatch.Won}"); return (down.LastWatch, ms);
                }
                catch (OperationCanceledException) { throw new Exception($"{what}: still waiting after 20 s, asked again {down.LastWatch!.Asked} times"); }
                finally { HttpModelDownloader.HoldFetch = null; js.CallVoid("eval", "self.fetchAsBefore?.()"); }
            }

            // with a limit of a second: one after another they would take four
            down.AskAgainAfter = TimeSpan.FromSeconds(1); int asked = 0; var four = await Load("four ranges never answer", (k, start) => k == key && ++asked <= 4 ? never : Task.CompletedTask);
            if (four.Watch.Won != 4 || four.Watch.Asked != 4) throw new Exception($"four silent ranges: asked again {four.Watch.Asked}, answered first {four.Watch.Won}, want 4 and 4"); if (four.Ms > 3000) throw new Exception($"four silent ranges took {four.Ms} ms: the other three had to wait for the limit again");
            down.AskAgainAfter = TimeSpan.FromMilliseconds(400);

            var outage = await Load("nothing answers for 2 s", (k, start) => k == key && clock.ElapsedMilliseconds < 2000 ? never : Task.CompletedTask); if (outage.Watch.Asked < 5) throw new Exception($"a line that was gone for 2 s: asked again only {outage.Watch.Asked} times");

            // the browser's fetch itself: the first request never answers; then one whose headers come and whose body does not
            const string patch = "(() => { const was = self.fetch; let n = 0; self.fetchAsBefore = () => { self.fetch = was; delete self.fetchAsBefore }; self.fetch = (...a) => { if (!String(a[0]?.url ?? a[0]).includes('tokenizer.json') || n++) return was.apply(self, a); return FIRST } })()";
            var noAnswer = await Load("the first request never answers", null, patch.Replace("FIRST", "new Promise(() => {})")); if (noAnswer.Watch.Won < 1) throw new Exception("the first request was silent, and no second one won");
            var noBody = await Load("the first body never comes", null, patch.Replace("FIRST", "was.apply(self, a).then(r => { r.bytes = r.arrayBuffer = () => new Promise(() => {}); return r })")); if (noBody.Watch.Won < 1) throw new Exception("the first body was silent, and no second request won");

            var slow = await Load("a slow line", (k, start) => k == key ? Task.Delay(1000) : Task.CompletedTask);
            if (slow.Watch.Won != 0) throw new Exception($"a slow line: {slow.Watch.Won} ranges were taken from a second request"); if (slow.Watch.Asked is < 1 or > 3) throw new Exception($"a slow line: asked again {slow.Watch.Asked} times, want one or two");

            await cache.RemoveAsync(key); HttpModelDownloader.HoldFetch = (_, _) => never; using var stop = new CancellationTokenSource(); var load = cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, null, stop.Token); await Task.Delay(900); if (load.IsCompleted) throw new Exception("it did not wait");
            clock.Restart(); stop.Cancel(); try { await load.WaitAsync(TimeSpan.FromSeconds(20)); throw new Exception("cancelled, and it loaded"); } catch (OperationCanceledException) { } if (clock.ElapsedMilliseconds > 1000) throw new Exception($"cancelled in the silence: it ended after {clock.ElapsedMilliseconds} ms");
        }
        finally { HttpModelDownloader.HoldFetch = null; js.CallVoid("eval", "self.fetchAsBefore?.()"); await cache.ClearAllAsync(); }
        static async Task<byte[]> All(Stream s) { var b = new byte[s.Length]; s.Position = 0; await s.ReadExactlyAsync(b); return b; }
    });

    /// <summary>
    /// A models host that takes the request and never answers (Data, 2026-12-29: it was asked again and again, and Hugging Face never): a new download goes to Hugging Face with its second request, in the downloader with a store and in the
    /// plain one. When Hugging Face answers with an error and the host is only slow, the host's answer counts. A body that stops ends the plain download with an error. Browser, real network.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelsHost_ThatNeverAnswers_GivesWayToHuggingFace() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        string url = HuggingFaceClient.GetDownloadUrl(UnmirroredRepo, "tokenizer_config.json"), twin = ModelsHost.GetFallbackUrl(url)!, key = OpfsModelCache.UrlToCacheKey(url) + ".mute";
        if (await ModelsHost.PreferredUrlAsync(url) != url) throw new UnsupportedTestException("the models host does not have the test's file");
        byte[] right; try { right = await http.GetByteArrayAsync(twin); } catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException) { throw new UnsupportedTestException("no network"); }
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-mute" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        var limit = TimeSpan.FromMilliseconds(500); cache.Downloader.AskAgainAfter = limit; var (askWas, stallWas) = (BrowserModelDownload.AskAgainAfter, BrowserModelDownload.StallTimeout); BrowserModelDownload.AskAgainAfter = limit;
        // HOST: what a request to the models host for the file does; TWIN: the same for Hugging Face's
        void Patch(string host, string other) => js.CallVoid("eval", $$"""(() => { const was = self.fetch; self.fetchAsBefore = () => { self.fetch = was; delete self.fetchAsBefore }; self.fetch = (...a) => { const u = String(a[0]?.url ?? a[0]); if (u.startsWith('{{url}}')) return {{host}}; if (u.startsWith('{{twin}}')) return {{other}}; return was.apply(self, a) } })()""");
        const string real = "was.apply(self, a)", never = "new Promise(() => {})", late = "new Promise(r => setTimeout(r, 1500)).then(() => was.apply(self, a))", missing = "Promise.resolve(new Response('', { status: 404 }))";
        async Task<byte[]> Stored(CancellationToken ct) { await cache.RemoveAsync(key); await using var s = await cache.OpenOrDownloadAsync(url, key, null, ct); return await All(s); }
        async Task<byte[]> Plain(CancellationToken ct) { await using var s = await BrowserModelDownload.TryOpenAsync(http, url, null, ct) ?? throw new Exception("not a browser"); return await All(s); }
        try
        {
            foreach (var (name, load) in new (string, Func<CancellationToken, Task<byte[]>>)[] { ("with a store", Stored), ("plain", Plain) })
                foreach (var (what, host, other, fallbacks) in new[] { ("the host never answers", never, real, 1), ("the host is slow, Hugging Face has no such file", late, missing, 0) })
                {
                    using var stop = new CancellationTokenSource(20_000); using var log = new FallbackLog(u => u == url); byte[] got;
                    try { Patch(host, other); got = await load(stop.Token); }
                    catch (OperationCanceledException) { throw new Exception($"{name}, {what}: still waiting after 20 s"); }
                    finally { js.CallVoid("eval", "self.fetchAsBefore?.()"); }
                    if (!got.AsSpan().SequenceEqual(right)) throw new Exception($"{name}, {what}: {got.Length} other bytes, not {right.Length}");
                    if (log.Events.Count != fallbacks) throw new Exception($"{name}, {what}: {log.Events.Count} fallbacks said, not {fallbacks}");
                }
            // the headers come, then nothing
            BrowserModelDownload.StallTimeout = TimeSpan.FromSeconds(1); using var end = new CancellationTokenSource(20_000);
            try { Patch("Promise.resolve(new Response(new ReadableStream({ pull: () => new Promise(() => {}) })))", never); await Plain(end.Token); throw new Exception("a body that never comes, and it loaded"); }
            catch (IOException ex) when (ex.InnerException is TimeoutException) { }
            catch (OperationCanceledException) { throw new Exception("a body that never comes: still waiting after 20 s"); }
        }
        finally { js.CallVoid("eval", "self.fetchAsBefore?.()"); (BrowserModelDownload.AskAgainAfter, BrowserModelDownload.StallTimeout) = (askWas, stallWas); await cache.ClearAllAsync(); }
        static async Task<byte[]> All(Stream s) { using var m = new MemoryStream(); await s.CopyToAsync(m); return m.ToArray(); }
    });

    private sealed class StatusHandler(Func<int, System.Net.HttpStatusCode> status) : HttpMessageHandler
    {
        public int Asked;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) => Task.FromResult(new HttpResponseMessage(status(++Asked)) { RequestMessage = request, Content = new ByteArrayContent(new byte[] { 1, 2, 3 }) });
    }

    /// <summary>
    /// What a host answers decides whether a download is tried again (Worf, 2026-12-25: a file that is not there was asked for five times, 15 seconds long, because the error did not say its status). Not there, or not for you: once, and the caller
    /// gets the status. Too busy: again, until it is there.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task HttpClientModelSource_AMissingFileIsAskedForOnce() => await RunTest(async accelerator =>
    {
        _ = accelerator; if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("file store: desktop"); var delayWas = ModelDownloadRetry.Delay; string dir = Path.Combine(Path.GetTempPath(), "ilgpu-ml-test-status-" + Guid.NewGuid().ToString("N"));
        try
        {
            ModelDownloadRetry.Delay = _ => TimeSpan.Zero;
            foreach (var status in new[] { System.Net.HttpStatusCode.NotFound, System.Net.HttpStatusCode.Forbidden })
            {
                using var host = new StatusHandler(_ => status); using var http = new HttpClient(host); System.Net.HttpStatusCode? got = null;
                try { await using var s = await new HttpClientModelSource(http, new FileModelStore(Path.Combine(dir, $"{status}"))).OpenAsync("acme/model", "weights.bin"); throw new Exception($"{status}, and it loaded"); } catch (HttpRequestException ex) { got = ex.StatusCode; }
                if (got != status || host.Asked != 1) throw new Exception($"{status}: the error says {got?.ToString() ?? "nothing"}, and the host was asked {host.Asked} times");
            }
            using var busy = new StatusHandler(n => n < 3 ? System.Net.HttpStatusCode.ServiceUnavailable : System.Net.HttpStatusCode.OK); using var again = new HttpClient(busy); await using var there = await new HttpClientModelSource(again, new FileModelStore(Path.Combine(dir, "busy"))).OpenAsync("acme/model", "weights.bin");
            if (busy.Asked != 3 || there.Length != 3) throw new Exception($"a host that is too busy twice was asked {busy.Asked} times, {there.Length} bytes");
        }
        finally { ModelDownloadRetry.Delay = delayWas; try { Directory.Delete(dir, true); } catch (IOException) { } }
    });

    /// <summary>A store on a disk with room for this many bytes; the error is the one the system gives.</summary>
    private sealed class SmallDisk(string dir) : FileModelStore(dir), IResumableModelStore
    {
        public long Room; public int Refused;
        async Task<Stream> IResumableModelStore.OpenWriteAsync(string key, long startOffset, CancellationToken ct) => new Limited(await OpenWriteAsync(key, startOffset, ct), this);
        private sealed class Limited(Stream file, SmallDisk disk) : Stream
        {
            public override bool CanRead => false; public override bool CanSeek => false; public override bool CanWrite => true;
            public override long Length => file.Length; public override long Position { get => file.Position; set => throw new NotSupportedException(); }
            public override ValueTask WriteAsync(ReadOnlyMemory<byte> bytes, CancellationToken ct = default)
            {
                if (file.Position + bytes.Length <= disk.Room) return file.WriteAsync(bytes, ct);
                disk.Refused++; throw new IOException("There is not enough space on the disk.", OperatingSystem.IsWindows() ? unchecked((int)0x80070070) : 28);
            }
            public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException(); public override void SetLength(long value) => throw new NotSupportedException();
            public override void Flush() => file.Flush(); public override Task FlushAsync(CancellationToken ct) => file.FlushAsync(ct);
            public override ValueTask DisposeAsync() => file.DisposeAsync(); protected override void Dispose(bool disposing) { if (disposing) file.Dispose(); }
        }
    }

    /// <summary>A host that has one file and gives the rest of it when asked for a range.</summary>
    private sealed class RangeHost(byte[] file) : HttpMessageHandler
    {
        public readonly List<long> From = new();
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            long from = request.Headers.Range?.Ranges.First().From ?? 0; From.Add(from);
            var body = new ByteArrayContent(file[(int)from..]); if (from > 0) body.Headers.ContentRange = new System.Net.Http.Headers.ContentRangeHeaderValue(from, file.Length - 1, file.Length);
            return Task.FromResult(new HttpResponseMessage(from > 0 ? System.Net.HttpStatusCode.PartialContent : System.Net.HttpStatusCode.OK) { RequestMessage = request, Content = body });
        }
    }

    /// <summary>A full disk on the desktop is said at once, not tried again like a dropped connection; what arrived is kept, and with room again the download goes on from there.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task HttpClientModelSource_AFullDiskIsSaidAtOnce() => await RunTest(async accelerator =>
    {
        _ = accelerator; if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("file store: desktop");
        var delayWas = ModelDownloadRetry.Delay; int waits = 0; string dir = Path.Combine(Path.GetTempPath(), "ilgpu-ml-test-full-" + Guid.NewGuid().ToString("N"));
        try
        {
            ModelDownloadRetry.Delay = _ => { waits++; return TimeSpan.Zero; };
            var file = new byte[12 << 20]; new Random(5).NextBytes(file);
            using var host = new RangeHost(file); using var http = new HttpClient(host); var disk = new SmallDisk(dir) { Room = 7 << 20 }; var source = new HttpClientModelSource(http, disk) { BufferSize = 1 << 20 }; ModelStoreFullException? said = null;
            try { await using var s = await source.OpenAsync("acme/model", "weights.bin"); throw new Exception("a full disk, and it loaded"); } catch (ModelStoreFullException ex) { said = ex; }
            if (disk.Refused != 1 || waits != 0) throw new Exception($"a full disk was written to {disk.Refused} times, with {waits} waits between");
            if (said.BytesHeld is <= 0 or > 7 << 20 || !said.Message.Contains("disk is full", StringComparison.Ordinal)) throw new Exception($"{said.BytesHeld} bytes held: {said.Message}");
            int asked = host.From.Count; disk.Room = long.MaxValue;
            await using var there = await source.OpenAsync("acme/model", "weights.bin"); using var got = new MemoryStream(); await there.CopyToAsync(got);
            if (!got.ToArray().AsSpan().SequenceEqual(file)) throw new Exception("with room again: other bytes");
            if (host.From[asked] != said.BytesHeld) throw new Exception($"with room again the download went on from {host.From[asked]}, not from {said.BytesHeld}");
        }
        finally { ModelDownloadRetry.Delay = delayWas; try { Directory.Delete(dir, true); } catch (IOException) { } }
    });

    /// <summary>
    /// A dropped connection in the middle of a model download is retried in place, resuming from the last durable byte, instead of failing the load
    /// (2026-11-29: the live /video page failed with "Failed to fetch" 0.92 GB into a 6.39 GB text encoder, and only a reload resumed it). Real hub,
    /// real OPFS, small segments; a test hook makes one range fetch fail the way fetch() does on a network drop. (1) One drop: the download finishes,
    /// one retry, the final attempt fetched only the rest, and the bytes equal a reference copy. (2) A source that never gets further: it gives up after
    /// MaxAttemptsWithoutProgress attempts with the network error. (3) A 404 is not retried.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task HttpModelDownloader_ADroppedConnectionResumesInPlace() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var delayWas = ModelDownloadRetry.Delay;
        int maxWas = ModelDownloadRetry.MaxAttemptsWithoutProgress;
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-retry", PartBytes = 256 * 1024 };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        cache.Downloader.MinSegmentBytes = 64 * 1024;
        cache.Downloader.SegmentBytes = 128 * 1024;
        var notes = new List<string>();
        try
        {
            ModelDownloadRetry.Delay = _ => TimeSpan.FromMilliseconds(20);
            string keyRef = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".retry-ref", key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".retry";
            await cache.RemoveAsync(keyRef); await cache.RemoveAsync(key);

            byte[] full;
            await using (var reference = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, keyRef))
            {
                full = new byte[reference.Length];
                reference.Position = 0;
                await reference.ReadExactlyAsync(full);
            }
            long total = full.Length;
            if (total < 512 * 1024) throw new Exception($"setup: the test file is {total} bytes; the test needs several segments");

            // (1) one dropped connection past the first third
            int injected = 0;
            HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total / 3 && Interlocked.Increment(ref injected) == 1 ? "TypeError: Failed to fetch" : null;
            int retriesBefore = cache.Downloader.LastRetries;
            await using (var got = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key))
            {
                var bytes = new byte[got.Length];
                got.Position = 0;
                await got.ReadExactlyAsync(bytes);
                if (!bytes.AsSpan().SequenceEqual(full)) throw new Exception($"the resumed download differs from the reference ({bytes.Length} vs {total} bytes)");
            }
            int retries = cache.Downloader.LastRetries - retriesBefore;
            long lastAttempt = cache.Downloader.LastDownloadBytes;
            notes.Add($"one drop: {retries} retry, the last attempt fetched {lastAttempt:N0} of {total:N0} bytes, bytes identical");
            if (injected < 1) throw new Exception("the injected failure never fired: the test proves nothing");
            if (retries != 1) throw new Exception($"{retries} retries for one dropped connection");
            if (lastAttempt <= 0 || lastAttempt >= total) throw new Exception($"the retry fetched {lastAttempt:N0} of {total:N0} bytes: it restarted instead of resuming");

            // (2) a source that never gets further: give up with the network error
            await cache.RemoveAsync(key);
            ModelDownloadRetry.MaxAttemptsWithoutProgress = 3;
            HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total / 3 ? "TypeError: Failed to fetch" : null;
            retriesBefore = cache.Downloader.LastRetries;
            string? stuck = null;
            try { await using var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key); }
            catch (Exception ex) { stuck = ex.Message; }
            retries = cache.Downloader.LastRetries - retriesBefore;
            notes.Add($"never progressing: gave up after {retries} retries with '{stuck}'");
            if (stuck == null || !stuck.Contains("Failed to fetch")) throw new Exception($"a download that never progresses did not fail with the network error: {stuck ?? "it succeeded"}");
            // the first attempt got to a third of the file before its failure (a retry), then two attempts that added nothing (two more), then the third gives up
            if (retries != 3) throw new Exception($"{retries} retries for a source that stops at a third of the file (want 3: one after progress, two without, limit 3)");

            // (3) a 404 is final
            HttpModelDownloader.InjectFetchFailure = null;
            string missing = HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "no-such-file-for-the-retry-test.json");
            retriesBefore = cache.Downloader.LastRetries;
            string? notFound = null;
            try { await using var m = await cache.OpenOrDownloadAsync(missing, OpfsModelCache.UrlToCacheKey(missing)); }
            catch (HttpRequestException ex) { notFound = ex.Message; }
            retries = cache.Downloader.LastRetries - retriesBefore;
            notes.Add($"404: {retries} retries ('{notFound}')");
            if (notFound == null) throw new Exception("a missing file did not fail with HttpRequestException");
            if (retries != 0) throw new Exception($"a 404 was retried {retries} times");

            await cache.RemoveAsync(keyRef); await cache.RemoveAsync(key);
        }
        finally
        {
            HttpModelDownloader.InjectFetchFailure = null;
            ModelDownloadRetry.Delay = delayWas;
            ModelDownloadRetry.MaxAttemptsWithoutProgress = maxWas;
        }
        var line = string.Join("; ", notes);
        Console.WriteLine("[DownloadRetry] " + line);
        return line;
    });

    /// <summary>
    /// A full browser storage quota while a model downloads (12-15, Lore: on a fresh BrowserStack Mac profile the third model of a SpawnGen session failed with
    /// "The operation failed because it would cause the application to exceed its storage quota"). TJ's rule: models from EARLIER sessions are evicted (least
    /// recently used) to make room and the download resumes; models THIS page session opened are never thrown away: when only those are left, the model is
    /// streamed uncached from the source instead (the run finishes, it downloads again next time). A test hook raises the browser's quota error on one range.
    /// (1) An earlier session's entry: evicted, the download finishes with the reference's bytes. (2) Only this session's entry: kept; the load streams uncached
    /// with the reference's bytes. (2b) The store refuses a write for another reason (12-15, Lore: "Failed to write data to data pipe" after an eviction):
    /// the load streams uncached too, the partial removed. (3) StreamUncachedWhenFull off: the load fails saying the storage is full (ModelStoreFullException).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> HttpModelDownloader_AFullQuotaEvictsAndResumes() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var delayWas = ModelDownloadRetry.Delay;
        long sessionWas = OpfsModelCache.SessionStartMs;
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-quota", PartBytes = 256 * 1024 };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        cache.Downloader.MinSegmentBytes = 64 * 1024;
        cache.Downloader.SegmentBytes = 128 * 1024;
        const string QuotaError = "QuotaExceededError: The operation failed because it would cause the application to exceed its storage quota.";
        var notes = new List<string>();
        async Task<byte[]> ReadAll(Stream st) { var b = new byte[st.Length]; st.Position = 0; await st.ReadExactlyAsync(b); return b; }
        try
        {
            ModelDownloadRetry.Delay = _ => TimeSpan.FromMilliseconds(20);
            await ((IModelStore)cache).ClearAsync();
            string other = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".quota-other", key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".quota";
            byte[] full;
            await using (var reference = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, other)) full = await ReadAll(reference);
            long total = full.Length;
            if (total < 512 * 1024) throw new Exception($"setup: the test file is {total} bytes; the test needs several segments");

            // (1) the other entry belongs to an EARLIER session (the session starts after its last use): it is evicted, the download resumes and finishes
            OpfsModelCache.SessionStartMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() + 1000;
            int fired = 0;
            HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total / 3 && Interlocked.Increment(ref fired) == 1 ? QuotaError : null;
            long evictedBefore = cache.Downloader.LastQuotaEvictedBytes;
            int streamedBefore = cache.Downloader.LastStreamedUncached;
            await using (var got = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key))
                if (!(await ReadAll(got)).AsSpan().SequenceEqual(full)) throw new Exception("(1) the download after the full quota differs from the reference");
            long evicted = cache.Downloader.LastQuotaEvictedBytes - evictedBefore;
            bool otherGone = !await ((IModelStore)cache).ExistsAsync(other);
            notes.Add($"earlier session's entry: evicted {evicted:N0} bytes ({(otherGone ? "removed" : "STILL THERE")}), download finished, bytes identical");
            if (fired < 1) throw new Exception("(1) the injected quota error never fired: the test proves nothing");
            if (evicted <= 0 || !otherGone) throw new Exception($"(1) {evicted:N0} bytes evicted, the earlier session's entry {(otherGone ? "gone" : "still cached")}: no room was made");
            if (cache.Downloader.LastStreamedUncached != streamedBefore) throw new Exception("(1) streamed uncached although an earlier session's entry could be evicted");

            // (1b) an earlier session's entry too small to make the room: kept (evicting it would gain nothing), and the load streams uncached
            HttpModelDownloader.InjectFetchFailure = null;
            await cache.RemoveAsync(key);
            string small = key + "-small", smallUrl = OpfsCacheTestUrl.Replace("tokenizer.json", "config.json", StringComparison.Ordinal);
            if (smallUrl == OpfsCacheTestUrl) throw new Exception("(1b) setup: no small file beside the test file");
            await using (var sm = await cache.OpenOrDownloadAsync(smallUrl, small))
                if (sm.Length <= 0 || sm.Length >= total / 3) throw new Exception($"(1b) setup: the small file is {sm.Length} bytes");
            HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total / 3 ? QuotaError : null;
            evictedBefore = cache.Downloader.LastQuotaEvictedBytes; streamedBefore = cache.Downloader.LastStreamedUncached;
            await using (var streamed = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key))
            {
                if (streamed is not FetchRangeStream) throw new Exception($"(1b) expected the uncached stream, got {streamed.GetType().Name}");
                if (!(await ReadAll(streamed)).AsSpan().SequenceEqual(full)) throw new Exception("(1b) the uncached stream differs from the reference");
            }
            if (!await ((IModelStore)cache).ExistsAsync(small) || cache.Downloader.LastQuotaEvictedBytes != evictedBefore)
                throw new Exception("(1b) an entry too small to make room was evicted");
            if (cache.Downloader.LastStreamedUncached - streamedBefore != 1) throw new Exception("(1b) the load did not stream uncached");
            notes.Add("earlier entry too small to make room: kept, streamed uncached");
            HttpModelDownloader.InjectFetchFailure = null;
            await cache.RemoveAsync(small);
            streamedBefore = cache.Downloader.LastStreamedUncached;

            // (2) only THIS session's entry is cached: it is kept, and the load streams uncached
            OpfsModelCache.SessionStartMs = sessionWas;
            await cache.RemoveAsync(key);
            await using (var again = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, other)) { }   // opened now: this session's
            HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total / 3 ? QuotaError : null;
            evictedBefore = cache.Downloader.LastQuotaEvictedBytes;
            await using (var streamed = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key))
            {
                if (streamed is not FetchRangeStream) throw new Exception($"(2) expected the uncached stream (FetchRangeStream), got {streamed.GetType().Name}");
                if (!(await ReadAll(streamed)).AsSpan().SequenceEqual(full)) throw new Exception("(2) the uncached stream differs from the reference");
            }
            bool otherKept = await ((IModelStore)cache).ExistsAsync(other);
            if ((await cache.GetStateAsync(key)).Exists) throw new Exception("(2) the streamed model's partial was kept: the next download would evict and rewrite it");
            notes.Add($"only this session's entry: {(otherKept ? "kept" : "EVICTED")}, streamed uncached ({cache.Downloader.LastStreamedUncached - streamedBefore}), bytes identical");
            if (!otherKept || cache.Downloader.LastQuotaEvictedBytes != evictedBefore) throw new Exception("(2) this session's entry was evicted");
            if (cache.Downloader.LastStreamedUncached - streamedBefore != 1) throw new Exception("(2) the load did not stream uncached");

            // (2b) a write the store refuses for another reason (Chrome's OPFS: "Failed to write data to data pipe"): streamed uncached as well
            HttpModelDownloader.InjectFetchFailure = null;
            await cache.RemoveAsync(key);
            int writeFired = 0;
            HttpModelDownloader.InjectWriteFailure = k => k == key && Interlocked.Increment(ref writeFired) == 3 ? "Failed to write data to data pipe" : null;
            streamedBefore = cache.Downloader.LastStreamedUncached;
            await using (var streamed = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key))
            {
                if (streamed is not FetchRangeStream) throw new Exception($"(2b) expected the uncached stream after a refused write, got {streamed.GetType().Name}");
                if (!(await ReadAll(streamed)).AsSpan().SequenceEqual(full)) throw new Exception("(2b) the uncached stream differs from the reference");
            }
            HttpModelDownloader.InjectWriteFailure = null;
            if (writeFired < 3) throw new Exception("(2b) the injected write failure never fired: the test proves nothing");
            if ((await cache.GetStateAsync(key)).Exists) throw new Exception("(2b) the partial was kept after the refused write");
            if (cache.Downloader.LastStreamedUncached - streamedBefore != 1) throw new Exception("(2b) the load did not stream uncached");
            notes.Add("refused write: streamed uncached, partial removed, bytes identical");
            HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total / 3 ? QuotaError : null;   // (3) needs the full quota again

            // (3) streaming uncached turned off: a clear failure
            cache.Downloader.StreamUncachedWhenFull = false;
            await cache.RemoveAsync(key);
            string? failure = null;
            try { await using var s3 = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key); }
            catch (ModelStoreFullException ex) { failure = ex.Message; }
            notes.Add($"streaming off: {(failure == null ? "NO FAILURE" : failure.Substring(0, Math.Min(70, failure.Length)))}");
            if (failure == null || !failure.Contains("storage for this site is full", StringComparison.Ordinal))
                throw new Exception($"(3) with streaming off the load should fail saying the storage is full; got: {failure ?? "success"}");
            // (4) a model that needs its stored file: the same failure with streaming on, what was stored stays, and with room again the download goes on from there
            cache.Downloader.StreamUncachedWhenFull = true; await cache.RemoveAsync(key); streamedBefore = cache.Downloader.LastStreamedUncached; failure = null;
            try { await using var s4 = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, null, true, CancellationToken.None); } catch (ModelStoreFullException ex) { failure = ex.Message; }
            long kept = (await cache.GetStateAsync(key)).BytesWritten; if (failure == null || kept <= 0 || cache.Downloader.LastStreamedUncached != streamedBefore) throw new Exception($"(4) a model that must be stored: failure '{failure}', {kept} bytes kept, {cache.Downloader.LastStreamedUncached - streamedBefore} streamed");
            HttpModelDownloader.InjectFetchFailure = null; var went = new SyncProgress();
            await using (var s4 = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, went, true, CancellationToken.None)) if (s4 is FetchRangeStream || !(await ReadAll(s4)).AsSpan().SequenceEqual(full)) throw new Exception("(4) with room again the stored model differs from the reference");
            if (went.Reports.Count == 0 || went.Reports[0].BytesReceived < kept) throw new Exception($"(4) the download began at {(went.Reports.Count == 0 ? -1 : went.Reports[0].BytesReceived)}, {kept} bytes were there"); notes.Add($"must be stored: failed with {kept:N0} bytes kept, went on from there");
            // (5) the same through HubModelSource for a model in Ollama's layout (7 GB, of which the full storage lets about 1 MB through): it fails when it must be stored, else it is streamed
            string big = HubModelSource.OllamaCacheKey("gemma4", "12b", "model"); using (var hub = new HubModelSource(cache))
            {
                HttpModelDownloader.InjectFetchFailure = (k, start) => k == big && start >= 1 << 20 ? QuotaError : null; streamedBefore = cache.Downloader.LastStreamedUncached; failure = null;
                try { await using var s5 = await hub.OpenOllamaAsync("gemma4", "12b", "model", null, true, CancellationToken.None); } catch (ModelStoreFullException ex) { failure = ex.Message; }
                if (failure == null || cache.Downloader.LastStreamedUncached != streamedBefore) throw new Exception($"(5) an Ollama model that must be stored: failure '{failure}', {cache.Downloader.LastStreamedUncached - streamedBefore} streamed");
                await cache.RemoveAsync(big); await using var free = await hub.OpenOllamaAsync("gemma4", "12b", "model", null); if (free is not FetchRangeStream || free.Length < 1L << 32) throw new Exception($"(5) without it: {free.GetType().Name} of {free.Length} bytes");
                notes.Add("an Ollama model: fails when it must be stored, is streamed when not");
            }
            await cache.RemoveAsync(big); await cache.RemoveAsync(key); await cache.RemoveAsync(other);
        }
        finally
        {
            HttpModelDownloader.InjectFetchFailure = null;
            HttpModelDownloader.InjectWriteFailure = null;
            ModelDownloadRetry.Delay = delayWas;
            OpfsModelCache.SessionStartMs = sessionWas;
            cache.Downloader.StreamUncachedWhenFull = true;
        }
        var line = string.Join("; ", notes);
        Console.WriteLine("[DownloadRetry] " + line);
        return line;
    });
}
