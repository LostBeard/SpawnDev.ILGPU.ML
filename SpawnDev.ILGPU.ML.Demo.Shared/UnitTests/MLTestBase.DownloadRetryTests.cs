using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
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
            await cache.RemoveAsync(key); await cache.RemoveAsync(other);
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
