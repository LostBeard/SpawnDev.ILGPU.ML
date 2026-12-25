using System.Diagnostics;
using SpawnDev.SpawnJS.Toolbox;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// <see cref="OpfsModelCache"/> - HTTP model delivery straight into OPFS, with no WebTorrent and no trip
/// through the .NET/WASM managed heap.
/// </summary>
/// <remarks>
/// These are browser-lane tests: OPFS does not exist on the desktop lanes, which skip via
/// <see cref="UnsupportedTestException"/>. The source is the SpawnDev models host, not huggingface.co - it
/// supplies CORS, answers Range from the first byte, and falls back to Hugging Face by itself.
/// </remarks>
public abstract partial class MLTestBase
{
    /// <summary>A real models-host file, big enough to arrive in many chunks and to make a resume meaningful.</summary>
    private static readonly string OpfsCacheTestUrl = HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "tokenizer.json");

    /// <summary>Browser-lane guard shared by every test here.</summary>
    private static SpawnJSRuntime RequireBrowserRuntime()
    {
        var js = SpawnJSRuntime.Instance;
        if (js == null || !js.IsBrowser)
            throw new UnsupportedTestException("OpfsModelCache is browser-only (no OPFS on this lane)");
        return js;
    }

    /// <summary>
    /// Download through the cache, then prove the SECOND open is served from OPFS and is byte-identical.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_DownloadsCachesAndServes() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-opfscache" };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        var key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl);
        await cache.RemoveAsync(key);   // cold start, every run

        // Independent expectation: ask the server directly, via HttpClient rather than via the cache, so
        // the assertion below is a cross-check and not the cache agreeing with itself.
        long expected = await ContentLengthAsync(http, OpfsCacheTestUrl, default);
        if (expected <= 0) throw new UnsupportedTestException("Hub did not report a content-length");

        if (await cache.IsCompleteAsync(key))
            throw new Exception("Entry reported complete before anything was downloaded.");

        var reports = new List<ModelDownloadProgress>();
        var progress = new Progress<ModelDownloadProgress>(p => reports.Add(p));

        long firstLength;
        byte[] firstHead;
        var stream = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, progress);
        await using (stream.ConfigureAwait(false))
        {
            firstLength = stream.Length;
            firstHead = new byte[64];
            stream.Position = 0;
            await stream.ReadExactlyAsync(firstHead);
        }

        if (firstLength != expected)
            throw new Exception($"Downloaded length {firstLength} != server content-length {expected}.");
        if (!await cache.IsCompleteAsync(key))
            throw new Exception("Entry is not marked complete after a successful download.");

        // Progress must have been reported and must finish at 100%. A Progress<T> post is async, so the
        // final report may still be in flight; assert on what did arrive plus the final state.
        Console.WriteLine($"[OpfsCache] progress reports: {reports.Count}");
        if (reports.Count == 0)
            throw new Exception("No progress was reported for a 2 MB download.");
        var last = reports[^1];
        Console.WriteLine($"[OpfsCache] last report: {last.BytesReceived}/{last.TotalBytes} " +
                          $"({last.Fraction:P1}) resumed={last.Resumed}");
        if (last.TotalBytes != expected)
            throw new Exception($"Progress total {last.TotalBytes} != server content-length {expected}.");

        // Second open: this must come straight off OPFS. Nothing re-downloads, and the bytes must match.
        var again = await cache.OpenCachedAsync(key)
            ?? throw new Exception("OpenCachedAsync returned null for an entry that reports complete.");
        await using (again.ConfigureAwait(false))
        {
            if (again.Length != firstLength)
                throw new Exception($"Cached length {again.Length} != first length {firstLength}.");
            var head = new byte[64];
            again.Position = 0;
            await again.ReadExactlyAsync(head);
            for (int i = 0; i < head.Length; i++)
                if (head[i] != firstHead[i])
                    throw new Exception($"Cached bytes differ from downloaded bytes at offset {i}.");
        }

        // It must be a JS-side stream, which is the whole point - that is what lets InferenceSession
        // upload weights JS->GPU without the model entering the managed heap.
        if (again is not SpawnDev.SpawnJS.Toolbox.IJSReadStream)
            throw new Exception($"Cached stream is {again.GetType().Name}, not an IJSReadStream.");

        Console.WriteLine($"[OpfsCache] {firstLength:N0} bytes cached and re-served from OPFS: PASS");
        await cache.RemoveAsync(key);
    });

    /// <summary>
    /// 🔴 The treason guard: downloading a 2 MB file must not allocate 2 MB of managed heap.
    /// </summary>
    /// <remarks>
    /// This is the test that would have caught <see cref="ModelCache"/>'s download path, which reads every
    /// chunk with <c>Uint8Array.ReadBytes()</c>, accumulates a <c>List&lt;byte[]&gt;</c>, and then
    /// concatenates it into one more <c>byte[]</c> - roughly 2x the file in managed allocations. Here the
    /// payload is only ever a JS <see cref="Uint8Array"/> handed from <c>fetch</c> to OPFS, so the managed
    /// allocation is interop bookkeeping and stays a small fraction of the file.
    /// <para>
    /// The threshold is 50% of the file rather than something tight: the point is to catch a whole-file
    /// copy (which lands at 100-200%), not to police ordinary interop overhead. RED-CHECKED by reinstating
    /// a per-chunk <c>ReadBytes()</c> and confirming this fails.
    /// </para>
    /// </remarks>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_DownloadDoesNotEnterManagedHeap() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-opfscache" };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        var key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".zerocopy";
        await cache.RemoveAsync(key);

        // Settle anything pending so the delta below is about the download and not about warm-up.
        GC.Collect();
        GC.WaitForPendingFinalizers();
        var before = GC.GetTotalAllocatedBytes(precise: true);

        long length;
        var stream = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key);
        await using (stream.ConfigureAwait(false))
        {
            length = stream.Length;   // NOTE: deliberately never read the payload into .NET here
        }

        var allocated = GC.GetTotalAllocatedBytes(precise: true) - before;
        var ratio = (double)allocated / length;
        Console.WriteLine($"[OpfsCache] file {length:N0} B, managed alloc during download {allocated:N0} B " +
                          $"({ratio:P1} of the file)");

        // What the source actually delivered, and what it cost in OPFS writes. This is the number that says
        // whether coalescing into WriteBufferSize is earning anything on this source.
        var avgChunk = cache.LastDownloadChunks > 0 ? cache.LastDownloadBytes / cache.LastDownloadChunks : 0;
        Console.WriteLine($"[OpfsCache] fetch chunks: {cache.LastDownloadChunks} (avg {avgChunk:N0} B) -> " +
                          $"OPFS writes: {cache.LastDownloadWrites} (buffer {cache.WriteBufferSize:N0} B)");

        if (length <= 0) throw new Exception("Downloaded nothing.");
        if (allocated > length / 2)
            throw new Exception(
                $"Download allocated {allocated:N0} bytes of managed heap for a {length:N0} byte file " +
                $"({ratio:P1}). Bulk bytes are crossing into .NET - the chunk must stay a Uint8Array from " +
                "fetch to OPFS.");

        Console.WriteLine("[OpfsCache] zero-copy download: PASS");
        await cache.RemoveAsync(key);
    });

    /// <summary>
    /// An interrupted download RESUMES from what it already has, and the resumed file is byte-correct.
    /// </summary>
    /// <remarks>
    /// The interruption is simulated the way it actually happens - a partial file plus a sidecar that says
    /// "incomplete, this many bytes confirmed" - so this exercises the real Range request, the real 206
    /// handling, and the real resume arithmetic. VERIFIED against the live hub: it answers
    /// <c>206</c> with <c>content-range: bytes N-…/TOTAL</c> and exposes Content-Range via CORS.
    /// </remarks>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_ResumesAPartialDownload() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-opfscache", PartBytes = 256 * 1024 };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        var key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".resume";
        await cache.RemoveAsync(key);

        // A complete reference copy to compare against.
        byte[] full;
        long total;
        var reference = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key);
        await using (reference.ConfigureAwait(false))
        {
            total = reference.Length;
            full = new byte[total];
            reference.Position = 0;
            await reference.ReadExactlyAsync(full);
        }

        // Now cut it back to a partial and re-open: the cache must fetch only the tail.
        long cut = await TruncateCacheEntryAsync(js, cache.CacheDirectoryName, key, OpfsCacheTestUrl, total / 3, total);
        if (cut <= 0 || cut >= total) throw new Exception($"setup: the entry was cut to {cut} of {total} bytes; the test needs a part boundary in between");

        if (await cache.IsCompleteAsync(key))
            throw new Exception("Entry still reports complete after being truncated - the sidecar is not being honoured.");

        var reports = new List<ModelDownloadProgress>();
        var progress = new Progress<ModelDownloadProgress>(p => reports.Add(p));

        var resumed = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, progress);
        await using (resumed.ConfigureAwait(false))
        {
            if (resumed.Length != total)
                throw new Exception($"Resumed length {resumed.Length} != original {total}.");
            var bytes = new byte[total];
            resumed.Position = 0;
            await resumed.ReadExactlyAsync(bytes);
            for (long i = 0; i < total; i++)
                if (bytes[i] != full[i])
                    throw new Exception($"Resumed file differs from the reference at offset {i}.");
        }

        if (cache.LastDownloadBytes != total - cut)
            throw new Exception($"The resume transferred {cache.LastDownloadBytes:N0} bytes; the missing tail is {total - cut:N0} (of {total:N0}).");
        var sawResume = reports.Exists(r => r.Resumed);
        Console.WriteLine($"[OpfsCache] resumed from {cut:N0}/{total:N0}; reports={reports.Count}; " +
                          $"flagged-resumed={sawResume}");
        if (!sawResume)
            throw new Exception(
                "No progress report was flagged Resumed - the hub answered 200 instead of 206, so the whole " +
                "file was re-downloaded rather than resumed.");

        Console.WriteLine("[OpfsCache] resume: PASS");
        await cache.RemoveAsync(key);
    });

    /// <summary>
    /// A failed response is NEVER cached. <c>fetch</c> resolves on 404 with an error BODY, and caching that
    /// body is how a 15-byte error page once became a permanently-cached "model" that failed identically on
    /// every later run until the cache was cleared by hand.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task OpfsModelCache_FailedDownloadIsNotCached() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-opfscache" };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        var badUrl = HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "definitely-not-a-real-file.bin");
        var key = OpfsModelCache.UrlToCacheKey(badUrl);
        await cache.RemoveAsync(key);

        var threw = false;
        try
        {
            var s = await cache.OpenOrDownloadAsync(badUrl, key);
            await s.DisposeAsync();
        }
        catch (HttpRequestException ex)
        {
            threw = true;
            Console.WriteLine($"[OpfsCache] failed download threw as expected: {ex.Message}");
        }

        if (!threw)
            throw new Exception("A 404 download did not throw - an error body may have been cached as a model.");
        if (await cache.IsCompleteAsync(key))
            throw new Exception("A failed download left a COMPLETE cache entry behind.");

        Console.WriteLine("[OpfsCache] failed download not cached: PASS");
        await cache.RemoveAsync(key);
    });

    /// <summary>
    /// 🔴 IModelStore.PutAsync stores bytes from ANY Stream - and a JS-side source stays JS-side.
    /// </summary>
    /// <remarks>
    /// This is the transport-agnostic entry point: a torrent piece stream, a picked file, an HTTP response
    /// and a MemoryStream all arrive the same way. The zero-copy half is not wishful thinking - the copy
    /// uses Stream.CopyToAsync, and JSReadStreamBase overrides it to pump Uint8Array chunks JS-side when the
    /// destination is an IJSWriteStream. So this test puts an entry from ANOTHER OPFS entry (both JS-side)
    /// and asserts the managed allocation stays far below the payload, the same way the download guard does.
    /// </remarks>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_PutFromStreamStoresAndStaysJSSide() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-opfscache" };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        IModelStore store = cache;
        var sourceKey = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".putsrc";
        var destKey = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".putdst";
        await cache.RemoveAsync(sourceKey);
        await cache.RemoveAsync(destKey);

        // Get a real JS-side source stream (an OPFS entry), which is an IJSReadStream.
        long total;
        byte[] head = new byte[64];
        var src = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, sourceKey);
        await using (src.ConfigureAwait(false))
        {
            total = src.Length;
            src.Position = 0;
            await src.ReadExactlyAsync(head);
        }

        if (await store.ExistsAsync(destKey))
            throw new Exception("Destination reported present before anything was stored.");

        var reopened = await cache.OpenCachedAsync(sourceKey)
            ?? throw new Exception("Source entry vanished.");
        long allocated;
        await using (reopened.ConfigureAwait(false))
        {
            if (reopened is not SpawnDev.SpawnJS.Toolbox.IJSReadStream)
                throw new Exception($"Source is {reopened.GetType().Name}, not an IJSReadStream - the " +
                                    "zero-copy assertion below would be measuring the wrong thing.");
            GC.Collect();
            GC.WaitForPendingFinalizers();
            var before = GC.GetTotalAllocatedBytes(precise: true);
            await store.PutAsync(destKey, reopened);
            allocated = GC.GetTotalAllocatedBytes(precise: true) - before;
        }

        if (!await store.ExistsAsync(destKey))
            throw new Exception("Stored entry does not report as present and complete.");

        var dst = await store.OpenReadAsync(destKey)
            ?? throw new Exception("OpenReadAsync returned null for an entry that reports present.");
        await using (dst.ConfigureAwait(false))
        {
            if (dst.Length != total)
                throw new Exception($"Stored length {dst.Length} != source length {total}.");
            var got = new byte[64];
            dst.Position = 0;
            await dst.ReadExactlyAsync(got);
            for (int i = 0; i < got.Length; i++)
                if (got[i] != head[i])
                    throw new Exception($"Stored bytes differ from the source at offset {i}.");
        }

        var ratio = (double)allocated / total;
        Console.WriteLine($"[OpfsCache] PutAsync copied {total:N0} B JS->JS, managed alloc {allocated:N0} B ({ratio:P1})");
        if (allocated > total / 2)
            throw new Exception(
                $"PutAsync allocated {allocated:N0} bytes of managed heap for a {total:N0} byte JS-side " +
                $"source ({ratio:P1}). The CopyToAsync JS fast path is not being taken.");

        // And the stored entry must satisfy a plain OpenOrDownloadAsync without re-fetching it, even though
        // it has no origin URL recorded.
        var viaOpen = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, destKey);
        await using (viaOpen.ConfigureAwait(false))
        {
            if (viaOpen.Length != total)
                throw new Exception($"OpenOrDownloadAsync re-fetched a PutAsync entry: {viaOpen.Length} != {total}.");
        }

        Console.WriteLine("[OpfsCache] PutAsync from Stream: PASS");
        await cache.RemoveAsync(sourceKey);
        await cache.RemoveAsync(destKey);
    });

    /// <summary>Records progress SYNCHRONOUSLY, unlike <see cref="Progress{T}"/>.</summary>
    /// <remarks>
    /// 🔴 <c>Progress&lt;T&gt;.Report</c> POSTS to the captured SynchronizationContext, so its callbacks can
    /// still be in flight when the download returns. Counting reports through it measures the scheduler, not
    /// the downloader - which is exactly why the original "progress reports: 1" reading was not evidence of
    /// anything. <c>IProgress&lt;T&gt;</c> implemented directly is invoked inline.
    /// </remarks>
    private sealed class SyncProgress : IProgress<ModelDownloadProgress>
    {
        public readonly List<ModelDownloadProgress> Reports = new();
        public void Report(ModelDownloadProgress value) => Reports.Add(value);
    }

    /// <summary>
    /// 🔴 Progress must fire DURING a download, not only at the end.
    /// </summary>
    /// <remarks>
    /// The bug this guards: <c>lastReport</c> was seeded with <c>TickCount64</c>, suppressing the first
    /// in-loop report for a full <c>ProgressIntervalMs</c>, and nothing reported when the total became
    /// known. A file that finished faster than the interval therefore produced ONE report - the final 100% -
    /// which is indistinguishable from no progress at all, and useless for a progress bar.
    /// <para>
    /// Asserts on INTERMEDIATE reports (<c>BytesReceived &lt; TotalBytes</c>), because a test that only
    /// counts reports passes on a single final 100%.
    /// </para>
    /// </remarks>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_ProgressFiresDuringDownload() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-opfscache" };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        var key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".progress";
        await cache.RemoveAsync(key);

        // Report every chunk, so this measures the mechanism rather than the wall clock of one lane.
        cache.Downloader.ProgressIntervalMs = 0;

        var sink = new SyncProgress();
        var stream = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, sink);
        long total;
        await using (stream.ConfigureAwait(false)) total = stream.Length;

        var reports = sink.Reports;
        Console.WriteLine($"[OpfsCache] progress reports during download: {reports.Count}");
        if (reports.Count == 0)
            throw new Exception("No progress reported at all.");

        // 1) A report before any payload arrived, so a UI can render immediately with the total.
        var first = reports[0];
        if (first.BytesReceived != 0)
            throw new Exception($"First report was {first.BytesReceived} bytes, expected 0 - nothing " +
                                "reported before the transfer started, so a bar cannot render up front.");

        // 2) At least one report while genuinely mid-flight. This is the assertion that fails if only the
        //    final 100% is ever sent.
        int intermediate = reports.Count(r => r.BytesReceived > 0 && r.TotalBytes > 0 && r.BytesReceived < r.TotalBytes);
        if (intermediate == 0)
            throw new Exception(
                $"{reports.Count} report(s), but NONE were intermediate - progress only fired at the end, " +
                "which is useless as a progress bar.");

        // 3) Monotonic and terminating at 100%.
        long prev = -1;
        foreach (var r in reports)
        {
            if (r.BytesReceived < prev)
                throw new Exception($"Progress went backwards: {prev} -> {r.BytesReceived}.");
            prev = r.BytesReceived;
        }
        var last = reports[^1];
        if (last.BytesReceived != total || last.TotalBytes != total)
            throw new Exception($"Final report {last.BytesReceived}/{last.TotalBytes} != actual {total}.");

        var mid = reports.First(r => r.BytesReceived > 0 && r.BytesReceived < r.TotalBytes);
        Console.WriteLine($"[OpfsCache] {reports.Count} reports, {intermediate} intermediate; " +
                          $"first={first.BytesReceived}/{first.TotalBytes}, " +
                          $"a mid report={mid.BytesReceived}/{mid.TotalBytes} ({mid.Fraction:P1}), " +
                          $"last={last.BytesReceived}/{last.TotalBytes}");
        Console.WriteLine("[OpfsCache] progress fires during download: PASS");
        await cache.RemoveAsync(key);
    });

    /// <summary>
    /// 🔴 A download is cancellable, and a cancelled one leaves a RESUMABLE partial - never a usable entry.
    /// </summary>
    /// <remarks>
    /// Cancellation has to reach the network, not just the loop. Checking the token between chunks leaves
    /// the HTTP request running - bandwidth and connection stay committed, and on a multi-GB model a cancel
    /// would free nothing - so the fetch is wired to an AbortController. This asserts three things that each
    /// failed independently in earlier shapes: it throws OperationCanceledException (not a raw JS
    /// AbortError), it does NOT leave a complete entry, and what it kept is resumable to a byte-correct file.
    /// </remarks>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_DownloadIsCancellable() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-opfscache" };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        var key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".cancel";
        await cache.RemoveAsync(key);

        // Reference copy, so the resumed result can be compared byte for byte.
        byte[] full;
        long total;
        var reference = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key + ".ref");
        await using (reference.ConfigureAwait(false))
        {
            total = reference.Length;
            full = new byte[total];
            reference.Position = 0;
            await reference.ReadExactlyAsync(full);
        }

        // Cancel as soon as the first bytes land - mid-transfer, not before it starts.
        using var cts = new CancellationTokenSource();
        cache.Downloader.ProgressIntervalMs = 0;
        var seen = 0L;
        var trigger = new CancelAfterFirstBytes(cts, p => seen = p.BytesReceived);

        var threw = false;
        try
        {
            var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, trigger, cts.Token);
            await s.DisposeAsync();
        }
        catch (OperationCanceledException)
        {
            threw = true;
        }

        if (!threw)
        {
            // A very fast lane can finish before the cancel is observed. That is not a failure of
            // cancellation, but it does mean this run proved nothing - say so rather than passing quietly.
            throw new UnsupportedTestException(
                $"Download completed before cancellation could be observed (saw {seen:N0} bytes); " +
                "this lane is too fast to exercise the cancel path with a 2 MB file.");
        }

        if (await cache.IsCompleteAsync(key))
            throw new Exception("A cancelled download left a COMPLETE cache entry behind.");

        // What survived must be a valid prefix AND must resume to a byte-correct file.
        var resumed = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key);
        await using (resumed.ConfigureAwait(false))
        {
            if (resumed.Length != total)
                throw new Exception($"Resumed-after-cancel length {resumed.Length} != {total}.");
            var bytes = new byte[total];
            resumed.Position = 0;
            await resumed.ReadExactlyAsync(bytes);
            for (long i = 0; i < total; i++)
                if (bytes[i] != full[i])
                    throw new Exception($"Resumed-after-cancel file differs from the reference at offset {i}.");
        }

        Console.WriteLine($"[OpfsCache] cancelled after {seen:N0} bytes, resumed to a byte-correct {total:N0}: PASS");
        await cache.RemoveAsync(key);
        await cache.RemoveAsync(key + ".ref");
    });

    /// <summary>
    /// Cache management: list with sizes, remove one, clear all - through <see cref="IModelStore"/>.
    /// </summary>
    /// <remarks>
    /// A cache a user cannot inspect or reclaim is a disk leak. This drives the whole surface a management
    /// UI needs and checks the numbers are real: listed sizes must match the actual entries, removing one
    /// must leave the others, and clearing must take the sidecars with the payloads (an orphan sidecar
    /// reads back as a phantom entry).
    /// </remarks>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_ListsRemovesAndClearsWithSizes() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();

        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-mgmt" };
        if (!await cache.IsAvailableAsync())
            throw new UnsupportedTestException("OPFS unavailable in this context");

        IModelStore store = cache;
        await store.ClearAsync();
        if ((await store.ListAsync()).Count != 0)
            throw new Exception("Store is not empty after ClearAsync.");
        if (await store.GetTotalSizeAsync() != 0)
            throw new Exception("Total size is non-zero after ClearAsync.");

        // Two entries from one download, so both sizes are known exactly.
        var keyA = "mgmt-a";
        var keyB = "mgmt-b";
        long size;
        var src = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, keyA);
        await using (src.ConfigureAwait(false)) size = src.Length;

        var copy = await store.OpenReadAsync(keyA) ?? throw new Exception("Entry A missing.");
        await using (copy.ConfigureAwait(false)) await store.PutAsync(keyB, copy);

        var listed = await store.ListAsync();
        Console.WriteLine($"[OpfsCache] listed {listed.Count} entries: " +
                          string.Join(", ", listed.Select(e => $"{e.Key}={e.SizeBytes:N0}{(e.Complete ? "" : " (partial)")}")));
        if (listed.Count != 2)
            throw new Exception($"Expected 2 entries, listed {listed.Count}.");
        foreach (var e in listed)
        {
            if (e.SizeBytes != size)
                throw new Exception($"Listed size for '{e.Key}' is {e.SizeBytes}, actual is {size}.");
            if (!e.Complete)
                throw new Exception($"Entry '{e.Key}' listed as incomplete after a successful store.");
        }

        var totalAfterTwo = await store.GetTotalSizeAsync();
        if (totalAfterTwo < size * 2)
            throw new Exception($"Total size {totalAfterTwo:N0} is less than the two payloads ({size * 2:N0}).");

        // Individual removal leaves the other entry intact.
        await store.RemoveAsync(keyA);
        var afterRemove = await store.ListAsync();
        if (afterRemove.Count != 1 || afterRemove[0].Key != keyB)
            throw new Exception($"After removing '{keyA}', expected only '{keyB}', got " +
                                $"[{string.Join(",", afterRemove.Select(e => e.Key))}].");
        if (await store.ExistsAsync(keyA))
            throw new Exception($"'{keyA}' still reports present after removal.");
        if (!await store.ExistsAsync(keyB))
            throw new Exception($"Removing '{keyA}' also destroyed '{keyB}'.");

        var totalAfterRemove = await store.GetTotalSizeAsync();
        if (totalAfterRemove >= totalAfterTwo)
            throw new Exception($"Total size did not drop after removal: {totalAfterTwo:N0} -> {totalAfterRemove:N0}.");
        Console.WriteLine($"[OpfsCache] total {totalAfterTwo:N0} -> {totalAfterRemove:N0} after removing one");

        // Clear takes everything, sidecars included.
        await store.ClearAsync();
        if ((await store.ListAsync()).Count != 0)
            throw new Exception("Entries survived ClearAsync.");
        if (await store.GetTotalSizeAsync() != 0)
            throw new Exception("Bytes survived ClearAsync - sidecars were probably orphaned.");
        if (await store.ExistsAsync(keyB))
            throw new Exception($"'{keyB}' still reports present after ClearAsync.");

        Console.WriteLine("[OpfsCache] list / remove / clear with sizes: PASS");
    });

    /// <summary>Cancels the moment the first non-zero progress report arrives.</summary>
    private sealed class CancelAfterFirstBytes : IProgress<ModelDownloadProgress>
    {
        private readonly CancellationTokenSource _cts;
        private readonly Action<ModelDownloadProgress> _observe;
        public CancelAfterFirstBytes(CancellationTokenSource cts, Action<ModelDownloadProgress> observe)
        { _cts = cts; _observe = observe; }
        public void Report(ModelDownloadProgress value)
        {
            _observe(value);
            if (value.BytesReceived > 0) _cts.Cancel();
        }
    }

    /// <summary>
    /// The store as Safari uses it: parts written through a worker, under another name until they are whole (OPFSFileWriter). The bytes, a cancelled download that keeps its last part, a page that ends in the middle of a part, and the sweep, which
    /// removes what such a page left and never what another writer is writing.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_ThroughAWorker_AsInSafari() => await RunTest(async accelerator =>
    {
        const int Part = 200_000, Size = 1_050_000; const string dirName = "ilgpu-ml-test-worker"; var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName, PartBytes = Part };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var navigator = js.Get<Navigator>("navigator"); using var storage = navigator.Storage; using var root = await storage.GetDirectory(); using var dir = await root.GetDirectoryHandle(dirName);
        async Task<List<string>> Names(string key) { var l = new List<string>(); using var parts = await dir.GetDirectoryHandle(key + ".parts"); foreach (var e in await parts.ValuesList()) { l.Add(e.Name); e.Dispose(); } l.Sort(StringComparer.Ordinal); return l; }
        // the names, with each unfinished one as its part and "writing": the number between them is the writer's own
        async Task<string> Now(string key) => string.Join(",", (await Names(key)).Select(n => n.EndsWith(OPFSFileWriter.Ending) ? n[..6] + " writing" : n));
        async Task Right(string key, string what)
        {
            await using var s = await cache.OpenCachedAsync(key) ?? throw new Exception($"{what}: not there"); if (s.Length != Size) throw new Exception($"{what}: {s.Length} bytes"); var b = new byte[Size]; s.Position = 0; await s.ReadExactlyAsync(b);
            for (int i = 0; i < Size; i++) if (b[i] != PlaceStream.At(i)) throw new Exception($"{what}: byte {i} is wrong");
            if ((await Names(key)).Any(n => n.EndsWith(OPFSFileWriter.Ending))) throw new Exception($"{what}: left behind {string.Join(",", await Names(key))}");
        }
        var was = OPFSFileWriter.InWorker; OPFSFileWriter.InWorker = true; Stream? live = null;
        try
        {
            await cache.PutAsync("whole", new PlaceStream(Size)); if ((await Names("whole")).Count != 6) throw new Exception("parts: " + string.Join(",", await Names("whole"))); await Right("whole", "stored at once");

            // a download that stops keeps all it wrote, its last part too, and goes on after it
            await using (var w = await ((IResumableModelStore)cache).OpenWriteAsync("stopped", 0)) await w.WriteAsync(Piece(0, 450_000));
            if (string.Join(",", await Names("stopped")) != "000000,000001,000002") throw new Exception("after stopping: " + string.Join(",", await Names("stopped")));
            await using (var w = await ((IResumableModelStore)cache).OpenWriteAsync("stopped", 450_000)) await w.WriteAsync(Piece(450_000, Size - 450_000));
            var sizes = await Names("stopped"); if (sizes.Any(n => n.EndsWith(OPFSFileWriter.Ending))) throw new Exception("after going on: " + string.Join(",", sizes));

            // the page ends in the middle of the third part: two parts count, the third is there under another name, uses the disk, and is swept
            var ended = await ((IResumableModelStore)cache).OpenWriteAsync("ended", 0); await ended.WriteAsync(Piece(0, 450_000)); OPFSFileWriter.EndWorker();
            if (await Now("ended") != "000000,000001,000002 writing") throw new Exception("after the page ended: " + await Now("ended"));
            var listed = (await cache.ListCachedAsync()).Single(e => e.Key == "ended"); if (listed.SizeBytes != 450_000) throw new Exception($"the list says {listed.SizeBytes} bytes, the disk has 450,000");
            // another tab writes meanwhile: its unfinished part stays, whatever the sweep takes
            live = await ((IResumableModelStore)cache).OpenWriteAsync("live", 0); await live.WriteAsync(Piece(0, 50_000));
            long freed = 0; for (int tries = 0; freed == 0 && tries < 40; tries++) { freed = await cache.SweepOrphansAsync(); if (freed == 0) await Task.Delay(50); }      // the ended worker's locks go a moment later
            if (freed != 50_000) throw new Exception($"{freed} bytes swept, the ended page left 50,000"); if (await Now("ended") != "000000,000001") throw new Exception("after the sweep: " + await Now("ended"));
            if (await Now("live") != "000000 writing") throw new Exception("the sweep took what is being written: " + await Now("live"));
            // and a second tab that loads the same model takes nothing from the first: both end, with the same bytes. Chrome refuses to remove what is being written, Safari 26 and iOS do not: so nobody may even ask for it
            js.CallVoid("eval", "(() => { const p = FileSystemDirectoryHandle.prototype, was = p.removeEntry; self.removeAsked = []; p.removeEntry = function (name, ...rest) { self.removeAsked.push(name); return was.call(this, name, ...rest) }; self.removeAsBefore = () => { p.removeEntry = was; delete self.removeAsBefore } })()");
            await using (var second = await ((IResumableModelStore)cache).OpenWriteAsync("live", 0))
            {
                js.CallVoid("removeAsBefore"); var asked = js.Get<string[]>("removeAsked"); if (asked.Any(n => n.EndsWith(OPFSFileWriter.Ending))) throw new Exception("the second tab wants to remove " + string.Join(",", asked));
                await second.WriteAsync(Piece(0, 30_000)); if (await Now("live") != "000000 writing,000000 writing") throw new Exception("two tabs: " + await Now("live"));
                await live.WriteAsync(Piece(50_000, 10_000)); await live.DisposeAsync(); if (await Now("live") != "000000,000000 writing") throw new Exception("the first tab is through: " + await Now("live"));
                await second.WriteAsync(Piece(30_000, 30_000));
            }
            if (await Now("live") != "000000") throw new Exception("both tabs are through: " + await Now("live"));
            await using (var w = await ((IResumableModelStore)cache).OpenWriteAsync("ended", 2 * Part)) await w.WriteAsync(Piece(2 * Part, Size - 2 * Part)); if ((await Names("ended")).Count != 6) throw new Exception("after going on: " + string.Join(",", await Names("ended")));
        }
        finally { js.CallVoid("eval", "self.removeAsBefore?.()"); if (live != null) await live.DisposeAsync(); OPFSFileWriter.InWorker = was; await cache.ClearAllAsync(); }
        static byte[] Piece(long at, int n) { var b = new byte[n]; for (int i = 0; i < n; i++) b[i] = PlaceStream.At(at + i); return b; }
    });

    /// <summary>A store as one tab uses it, which can be made to wait: to put two tabs in an order instead of hoping for it.</summary>
    private sealed class StoreOfATab(IResumableModelStore store) : IResumableModelStore, IExclusiveModelStore
    {
        public Task<IAsyncDisposable?> TryHoldAsync(string key, CancellationToken ct = default) => ((IExclusiveModelStore)store).TryHoldAsync(key, ct);
        public Func<Task>? BeforeWriting, BeforeComplete;
        public Task<bool> ExistsAsync(string key, CancellationToken ct = default) => store.ExistsAsync(key, ct);
        public Task<Stream?> OpenReadAsync(string key, CancellationToken ct = default) => store.OpenReadAsync(key, ct);
        public Task PutAsync(string key, Stream source, IProgress<ModelDownloadProgress>? progress = null, CancellationToken ct = default) => store.PutAsync(key, source, progress, ct);
        public Task RemoveAsync(string key, CancellationToken ct = default) => store.RemoveAsync(key, ct);
        public Task<IReadOnlyList<ModelStoreEntry>> ListAsync(CancellationToken ct = default) => store.ListAsync(ct);
        public Task<long> GetTotalSizeAsync(CancellationToken ct = default) => store.GetTotalSizeAsync(ct);
        public Task ClearAsync(CancellationToken ct = default) => store.ClearAsync(ct);
        public Task<ModelStoreState> GetStateAsync(string key, CancellationToken ct = default) => store.GetStateAsync(key, ct);
        public async Task<Stream> OpenWriteAsync(string key, long startOffset, CancellationToken ct = default) { if (BeforeWriting != null) await BeforeWriting(); return await store.OpenWriteAsync(key, startOffset, ct); }
        public async Task SetStateAsync(string key, string sourceRef, long totalBytes, long bytesWritten, bool complete, string? etag, CancellationToken ct = default)
        { if (complete && BeforeComplete != null) await BeforeComplete(); await store.SetStateAsync(key, sourceRef, totalBytes, bytesWritten, complete, etag, ct); }
    }

    /// <summary>
    /// Two tabs load the same model: the second starts while the first is downloading, and would write when the first is through and reads its model. The first keeps its model, the entry stays complete, and the second gets the same bytes without
    /// fetching them again.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_TwoTabsLoadOneModel() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); string key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl);
        OpfsModelCache Store() => new(js) { CacheDirectoryName = "ilgpu-ml-test-twotabs", PartBytes = 256 * 1024 };
        using var alone = Store(); using var one = Store(); using var two = Store(); if (!await alone.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        try
        {
            byte[] right; await using (var s = await alone.OpenOrDownloadAsync(OpfsCacheTestUrl, "right")) right = await All(s);
            TaskCompletionSource firstWrites = new(), secondWants = new(), firstReads = new();
            var first = new HttpModelDownloader(js, new StoreOfATab(one) { BeforeWriting = () => { firstWrites.TrySetResult(); return Task.CompletedTask; }, BeforeComplete = () => Task.WhenAny(secondWants.Task, Task.Delay(2000)) });
            var second = new HttpModelDownloader(js, new StoreOfATab(two) { BeforeWriting = async () => { secondWants.TrySetResult(); await firstReads.Task.WaitAsync(TimeSpan.FromSeconds(30)); } });
            var a = first.GetOrDownloadAsync(OpfsCacheTestUrl, key);
            if (await Task.WhenAny(firstWrites.Task, a) == a) await a;
            var b = second.GetOrDownloadAsync(OpfsCacheTestUrl, key);
            await using var model = await a; if (!(await All(model)).AsSpan().SequenceEqual(right)) throw new Exception("the first tab has other bytes");
            firstReads.TrySetResult(); int reads = 0;
            // the first tab uses its model while the second one goes on
            do
            {
                byte[] got; try { got = await All(model); } catch (Exception e) { throw new Exception($"read {reads}: the first tab lost its model while the second was loading it: {e.GetType().Name}: {e.Message}"); }
                if (!got.AsSpan().SequenceEqual(right)) throw new Exception($"read {reads}: the first tab reads other bytes");
                if (!await alone.IsCompleteAsync(key)) throw new Exception($"read {reads}: the model the first tab has stored is not complete any more"); reads++;
            } while (!b.IsCompleted);
            await using var again = await b; if (!(await All(again)).AsSpan().SequenceEqual(right)) throw new Exception("the second tab has other bytes");
            if (!(await All(model)).AsSpan().SequenceEqual(right)) throw new Exception("the first tab reads other bytes at the end");
            if (second.LastDownloadBytes != 0) throw new Exception($"the second tab fetched {second.LastDownloadBytes} bytes that were stored already");
            // somebody has an entry for a moment, as a sweep does: the page does not speak of another tab
            int told = 0; var moment = await two.TryHoldAsync("moment") ?? throw new Exception("nobody has this entry, and it was not given");
            var c = one.OpenOrDownloadAsync(OpfsCacheTestUrl, "moment", new ProgressNow(p => { if (p.InAnotherTab) told++; })); await Task.Delay(100); await moment.DisposeAsync(); await (await c).DisposeAsync();
            if (told != 0) throw new Exception("the page spoke of another tab, which had the entry for 100 ms");
        }
        finally { await alone.ClearAllAsync(); }
        static async Task<byte[]> All(Stream s) { var b = new byte[s.Length]; s.Position = 0; await s.ReadExactlyAsync(b); return b; }
    });

    private sealed class ProgressNow(Action<ModelDownloadProgress> report) : IProgress<ModelDownloadProgress> { public void Report(ModelDownloadProgress p) => report(p); }

    /// <summary>
    /// Another tab (a worker that has the browser's lock on the entry) is loading a model: this one shows how far it is, stops waiting at once when it is cancelled, can neither remove nor sweep what the other writes, and goes on from the
    /// other's bytes when that tab is closed.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_WaitsForTheTabThatLoads() => await RunTest(async accelerator =>
    {
        const string dirName = "ilgpu-ml-test-waits"; const int Part = 256 * 1024, Left = 1000; var js = RequireBrowserRuntime(); string key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl);
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName, PartBytes = Part }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        var store = (IResumableModelStore)cache; var was = OPFSFileWriter.InWorker;
        try
        {
            byte[] right; await using (var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, "right")) { right = new byte[s.Length]; s.Position = 0; await s.ReadExactlyAsync(right); }
            // the other tab: it has the lock, two parts are stored, and one that is not whole lies beside them
            js.Set("otherTabsLock", "SpawnDev.ILGPU.ML model " + dirName + "/" + key);
            js.CallVoid("eval", "self.otherTab = new Worker(URL.createObjectURL(new Blob(['onmessage = e => navigator.locks.request(e.data, () => { postMessage(1); return new Promise(() => {}) })'], { type: 'text/javascript' }))); self.otherTabLoads = false; self.otherTab.onmessage = () => { self.otherTabLoads = true }; self.otherTab.postMessage(self.otherTabsLock)");
            for (int i = 0; !js.Get<bool>("otherTabLoads"); i++) { if (i == 100) throw new Exception("the worker did not get the lock"); await Task.Delay(50); }
            string? etag = (await store.GetStateAsync("right")).ETag; await store.SetStateAsync(key, OpfsCacheTestUrl, right.Length, 0, false, etag);
            await using (var w = await store.OpenWriteAsync(key, 0)) await w.WriteAsync(right.AsMemory(0, 2 * Part));
            using (var navigator = js.Get<Navigator>("navigator")) using (var storage = navigator.Storage) using (var root = await storage.GetDirectory()) using (var dir = await root.GetDirectoryHandle(dirName)) using (var parts = await dir.GetDirectoryHandle(key + ".parts"))
            { OPFSFileWriter.InWorker = true; var w = await OPFSFileWriter.Create(parts, "000002"); await w.Write(new byte[Left], 0); OPFSFileWriter.EndWorker(); OPFSFileWriter.InWorker = was; await Task.Delay(300); }

            async Task<(Task<Stream> Load, CancellationTokenSource Stop)> Wait()
            {
                ModelDownloadProgress seen = default; var stop = new CancellationTokenSource(); var load = cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, new ProgressNow(p => { if (p.InAnotherTab) seen = p; }), stop.Token);
                for (int i = 0; !seen.InAnotherTab; i++) { if (load.IsCompleted) { await load; throw new Exception("it did not wait for the other tab"); } if (i == 100) throw new Exception("no word of the other tab in 5 s"); await Task.Delay(50); }
                if (seen.BytesReceived != 2 * Part || seen.TotalBytes != right.Length) throw new Exception($"it shows {seen.BytesReceived} of {seen.TotalBytes} bytes, the other tab has {2 * Part} of {right.Length}"); return (load, stop);
            }
            var (waiting, cancel) = await Wait(); await Task.Delay(300); var clock = Stopwatch.StartNew(); cancel.Cancel();
            try { await waiting; throw new Exception("cancelled, and it loaded"); } catch (OperationCanceledException) { } if (clock.ElapsedMilliseconds > 200) throw new Exception($"a cancelled wait ended after {clock.ElapsedMilliseconds} ms");

            string? refused = null; try { await cache.RemoveAsync(key); } catch (IOException e) { refused = e.Message; } if (refused?.Contains("another tab") != true) throw new Exception("removed what another tab is loading: " + (refused ?? "no error"));
            refused = null; try { await cache.ClearAllAsync(); } catch (IOException e) { refused = e.Message; } if (refused?.Contains(key) != true) throw new Exception("cleared what another tab is loading: " + (refused ?? "no error"));
            if (await cache.IsCompleteAsync("right")) throw new Exception("the entry nobody is loading was not cleared");
            cache.OrphanSwapMinAge = TimeSpan.Zero; long swept = await cache.SweepOrphansAsync(); if (swept != 0) throw new Exception($"{swept} bytes swept in the entry another tab is loading");
            if ((await store.GetStateAsync(key)).BytesWritten != 2 * Part) throw new Exception("the other tab's parts are gone");

            // the other tab is closed
            (waiting, _) = await Wait(); js.CallVoid("eval", "self.otherTab.terminate()"); clock.Restart();
            await using var model = await waiting.WaitAsync(TimeSpan.FromSeconds(60)); var got = new byte[model.Length]; model.Position = 0; await model.ReadExactlyAsync(got); if (!got.AsSpan().SequenceEqual(right)) throw new Exception("other bytes after the other tab was closed");
            if (cache.LastDownloadBytes != right.Length - 2 * Part) throw new Exception($"{cache.LastDownloadBytes} bytes fetched, {right.Length - 2 * Part} were missing");
        }
        finally { js.CallVoid("eval", "self.otherTab?.terminate(); delete self.otherTab; delete self.otherTabsLock; delete self.otherTabLoads"); OPFSFileWriter.InWorker = was; await Task.Delay(200); await cache.ClearAllAsync(); }
    });

    /// <summary>
    /// A model another tab reads from cannot be deleted, in every browser: Safari 26 and iOS delete open files under their reader, so the other tab here (a worker) has only the lock an open range reader takes. And a reader of ours takes that lock, shares it,
    /// and gives it back.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_AModelAnotherTabReadsStays() => await RunTest(async accelerator =>
    {
        const string dirName = "ilgpu-ml-test-inuse"; var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName, PartBytes = 100_000 }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        string use = OpfsEntryStream.UseLock(dirName + "/model"); using var navigator = js.Get<Navigator>("navigator"); using var locks = navigator.Locks;
        async Task<int> Uses() => (await locks.Query()).Held?.Count(l => l.Name == use && l.Mode == "shared") ?? 0;
        async Task Become(int want, string what) { for (int i = 0; await Uses() != want; i++) { if (i == 40) throw new Exception($"{what}: {await Uses()} readers' locks, want {want}"); await Task.Delay(50); } }
        async Task<string> Refused(Func<Task> delete) { try { await delete(); return "no error"; } catch (IOException e) { return e.Message; } }
        try
        {
            await cache.PutAsync("model", new MemoryStream(new byte[300_000]));
            await using (var ours = (OpfsEntryStream)(await cache.OpenCachedAsync("model"))!)
            {
                if (await Uses() != 0) throw new Exception("a lock before the first range"); using (await ours.ReadRangesAsync(new long[] { 5, 250_000 }, 100)) await Become(1, "our reader is open");
                js.Set("otherTabsLock", use); js.CallVoid("eval", "self.otherTab = new Worker(URL.createObjectURL(new Blob(['onmessage = e => navigator.locks.request(e.data, { mode: \"shared\" }, () => new Promise(() => {}))'], { type: 'text/javascript' }))); self.otherTab.postMessage(self.otherTabsLock)");
                await Become(2, "another tab reads, too");
            }
            await Become(1, "our reader is closed");
            string said = await Refused(() => cache.RemoveAsync("model")); if (!said.Contains("another tab")) throw new Exception("deleted what another tab reads: " + said);
            said = await Refused(cache.ClearAllAsync); if (!said.Contains("another tab")) throw new Exception("cleared what another tab reads: " + said);
            if (!await cache.IsCompleteAsync("model") || await cache.GetCacheSizeAsync() < 300_000) throw new Exception("the refused deletes took a part of it");
            js.CallVoid("eval", "self.otherTab.terminate()"); await cache.RemoveAsync("model"); if (await cache.GetCacheSizeAsync() != 0) throw new Exception("the other tab is closed, and the model is still there");
        }
        finally { js.CallVoid("eval", "self.otherTab?.terminate(); delete self.otherTab; delete self.otherTabsLock"); await Task.Delay(200); await cache.ClearAllAsync(); }
    });

    /// <summary>
    /// One tab opens a model while another one writes its record (every open writes when it was): the record can be missing in Chrome or empty in Safari for a moment, and the model must never look as if it were not there. Both ways to write.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_ARecordBeingWrittenIsNotMissing() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); var was = OPFSFileWriter.InWorker; OpfsModelCache Tab() => new(js) { CacheDirectoryName = "ilgpu-ml-test-record" }; using var one = Tab(); using var two = Tab(); if (!await one.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        try
        {
            foreach (bool inWorker in new[] { false, true })
            {
                OPFSFileWriter.InWorker = inWorker; await one.PutAsync("model", new MemoryStream(new byte[1000])); var id = new ModelContentId(new string('a', 64), null); bool writing = true; int reads = 0, missing = 0, writes = 0; var clock = Stopwatch.StartNew();
                async Task Write() { try { while (clock.ElapsedMilliseconds < 3000) { await one.SetContentIdAsync("model", id); writes++; } } finally { writing = false; } }
                async Task Read() { while (writing) { if (!await two.IsCompleteAsync("model")) missing++; reads++; } }
                await Task.WhenAll(Write(), Read(), Read(), Read()); Console.WriteLine($"[Record] in a worker {inWorker}: {writes} writes, {reads} reads, {missing} missing");
                if (missing > 0) throw new Exception($"in a worker {inWorker}: {missing} of {reads} reads did not find a stored model while its record was written {writes} times"); if (reads < 20 || writes < 20) throw new Exception($"only {reads} reads and {writes} writes: the test proves nothing");
                // an empty record: somebody is writing it, however long that takes; and one that stays empty is none in the end
                using (var root = await js.Get<Navigator>("navigator").Storage.GetDirectory()) using (var dir = await root.GetDirectoryHandle("ilgpu-ml-test-record")) using (var record = await dir.GetFileHandle("model.meta"))
                {
                    string text; using (var f = await record.GetFile()) text = await f.Text(); if (!text.Contains("complete=1")) throw new Exception("the record is another file");
                    async Task Put(string t) { using var w = await record.CreateWritable(); await w.Write(t); await w.Close(); }
                    await Put(""); var late = two.IsCompleteAsync("model"); await Task.Delay(1500); if (late.IsCompleted) throw new Exception("an empty record counted as none after 1.5 s"); await Put(text); if (!await late) throw new Exception("the record is whole again, and the model is not complete");
                    await Put(""); clock.Restart(); if (await two.IsCompleteAsync("model")) throw new Exception("an empty record says complete"); if (clock.ElapsedMilliseconds is < 4500 or > 9000) throw new Exception($"a record that stays empty: none after {clock.ElapsedMilliseconds} ms"); await Put(text);
                }
                if (await one.IsCompleteAsync("not there")) throw new Exception("a model that is not there is complete"); await one.RemoveAsync("model"); clock.Restart(); if (await two.IsCompleteAsync("model") || clock.ElapsedMilliseconds > 200) throw new Exception($"a removed model: {clock.ElapsedMilliseconds} ms to say that it is not there");
            }
        }
        finally { OPFSFileWriter.InWorker = was; await one.ClearAllAsync(); }
    });

    /// <summary>
    /// A part that is larger than a part can be: Safari stored whole chunks where parts of them were written (SpawnJS before 3.0.20). An interrupted download would have gone on from the sum of such parts, and the model would have been wrong
    /// without a word. The entry ends before the first wrong part, and the download goes on from there.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_APartThatIsTooLargeIsNotContinued() => await RunTest(async accelerator =>
    {
        const int Part = 256 * 1024; var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-toolarge", PartBytes = Part }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        string key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl);
        async Task<byte[]> Read() { await using var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key); var b = new byte[s.Length]; s.Position = 0; await s.ReadExactlyAsync(b); return b; }
        try
        {
            var right = await Read(); if (right.Length < 4 * Part) throw new Exception($"the file has {right.Length} bytes, the test needs four parts");
            using var navigator = js.Get<Navigator>("navigator"); using var storage = navigator.Storage; using var root = await storage.GetDirectory(); using var dir = await root.GetDirectoryHandle("ilgpu-ml-test-toolarge");
            using (var parts = await dir.GetDirectoryHandle(key + ".parts"))
            {
                var names = new List<string>(); foreach (var e in await parts.ValuesList()) { names.Add(e.Name); e.Dispose(); } names.Sort(StringComparer.Ordinal);
                using (var second = await parts.GetFileHandle(names[1])) { using var w = await second.CreateWritable(); await w.Write(new byte[Part + 1]); await w.Close(); }      // one byte more than a part; the first part has exactly its size and stays
                for (int i = 3; i < names.Count; i++) await parts.RemoveEntry(names[i]);                                                                                              // and the download stopped after three
            }
            if (await cache.IsCompleteAsync(key)) throw new Exception("complete with a wrong part");
            long held = (await cache.GetStateAsync(key)).BytesWritten; if (held != Part) throw new Exception($"{held} bytes count as stored, only the first part of {Part} is right");
            var again = await Read(); if (!again.AsSpan().SequenceEqual(right)) throw new Exception("the bytes differ after going on"); if (cache.LastDownloadBytes != right.Length - Part) throw new Exception($"{cache.LastDownloadBytes} bytes fetched, {right.Length - Part} were missing");
        }
        finally { await cache.ClearAllAsync(); }
    });

    /// <summary>
    /// EVERY cache operation works after the browser clears the origin's storage, not only a load (Lore 2026-11-24, 5.8.28-local.3: with a cache cap set the
    /// plan trims first, TrimAsync listed through the stale directory handle and threw before the load's own recovery could run). The cache directory is
    /// deleted behind the cache's back before each operation.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_EveryOperationRecoversWhenTheBrowserClearsStorage() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        const string dirName = "ilgpu-ml-test-cleared-ops", key = "fixture";
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName };
        // two first callers at once: the second must wait for the directory, not read "OPFS is not available"
        var available = await Task.WhenAll(cache.IsAvailableAsync(), cache.IsAvailableAsync());
        if (!available[0] && !available[1]) throw new UnsupportedTestException("OPFS unavailable in this context");
        if (available[0] != available[1]) throw new Exception($"two concurrent first calls disagree: {available[0]}, {available[1]}");
        using var hub = new HubModelSource(cache, http);
        using var navigator = js.Get<Navigator>("navigator");
        using var storage = navigator.Storage;
        using var root = await storage.GetDirectory();
        var payload = new byte[5000];
        for (int i = 0; i < payload.Length; i++) payload[i] = (byte)(i * 7 + 1);

        async Task AfterClear(string what, Func<Task> operation)
        {
            await cache.PutAsync(key, new MemoryStream(payload));
            if (!await cache.IsCompleteAsync(key)) throw new Exception($"{what}: setup did not store the fixture");
            await root.RemoveEntry(dirName, recursive: true);
            try { await operation(); }
            catch (Exception ex) { throw new Exception($"{what} after the storage was cleared: {ex.Message}", ex); }
            // and the cache stores again. Not "its folder is there again": Safari lists a folder that is gone as an empty one, so a listing alone has no reason to make it anew
            await cache.PutAsync(key + ".after", new MemoryStream(payload));
            if (!await cache.IsCompleteAsync(key + ".after")) throw new Exception($"{what} after the storage was cleared: nothing can be stored any more");
        }
        try
        {
            await AfterClear("ListCachedAsync", async () => { var l = await cache.ListCachedAsync(); if (l.Count != 0) throw new Exception($"{l.Count} entries"); });
            await AfterClear("GetCacheSizeAsync", async () => { var n = await cache.GetCacheSizeAsync(); if (n != 0) throw new Exception($"{n} bytes"); });
            await AfterClear("TrimAsync", async () => { var t = await cache.TrimAsync(1); if (t != (0L, 0L)) throw new Exception($"{t}"); });
            await AfterClear("ClearAllAsync", () => cache.ClearAllAsync());
            await AfterClear("PutAsync", async () =>
            {
                await cache.PutAsync("other", new MemoryStream(payload));
                await using var s = await cache.OpenCachedAsync("other") ?? throw new Exception("the stored entry is not there");
                var got = new byte[payload.Length];
                await s.ReadExactlyAsync(got);
                if (!got.AsSpan().SequenceEqual(payload)) throw new Exception("stored bytes differ");
            });
            // Lore's case: plan with a cap (it trims), then load what was planned
            await AfterClear("PlanCacheAsync with a cap", async () =>
            {
                var ranged = new RangeStreamModelSource(hub) { MaxCacheBytes = 1L << 30 };
                var (cached, streamed) = await ranged.PlanCacheAsync(new[] { (Rs_Repo, "merges.txt") }, (BrowserStorageEstimate?)null);
                if (cached != Rs_MergesTxt || streamed != 0) throw new Exception($"cached {cached}, streamed {streamed}");
                await using var s = await ranged.OpenAsync(Rs_Repo, "merges.txt");
                if (s.Length != Rs_MergesTxt) throw new Exception($"length {s.Length}");
            });
            // several loads hit the stale handle at once
            await AfterClear("parallel loads", async () =>
            {
                var streams = await Task.WhenAll(hub.OpenAsync(Rs_Repo, "merges.txt"), hub.OpenAsync(Rs_Repo, "vocab.json"), hub.OpenAsync(Rs_Repo, "merges.txt"));
                var lengths = streams.Select(s => s.Length).ToArray();
                foreach (var s in streams) await s.DisposeAsync();
                if (!lengths.SequenceEqual(new[] { Rs_MergesTxt, Rs_VocabJson, Rs_MergesTxt })) throw new Exception($"lengths {string.Join(", ", lengths)}");
            });
            Console.WriteLine("[OpfsCache] every operation recovers after the storage was cleared: PASS");
        }
        finally { try { await root.RemoveEntry(dirName, recursive: true); } catch { } }
    });

    /// <summary>
    /// Continuing a download into a file that vanished must FAIL, not extend an empty file to the resume point: the gap would be zeros that count as
    /// downloaded bytes, and the finished file has the right length.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task OpfsModelCache_ContinuingAVanishedFileFailsInsteadOfZeroFilling() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        const string dirName = "ilgpu-ml-test-vanished", key = "partial";
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var navigator = js.Get<Navigator>("navigator");
        using var storage = navigator.Storage;
        using var root = await storage.GetDirectory();
        try
        {
            var w = await cache.OpenWriteAsync(key, 0);
            await using (w.ConfigureAwait(false)) { await w.WriteAsync(new byte[4000]); await w.FlushAsync(); }
            await cache.SetStateAsync(key, "http://example/x", 8000, 4000, false, null);
            if ((await cache.GetStateAsync(key)).BytesWritten != 4000) throw new Exception("setup: the partial entry is not resumable");
            using (var dir = await root.GetDirectoryHandle(dirName)) await dir.RemoveEntry(key + ".parts", recursive: true);
            bool failed = false;
            try { await using var s = await cache.OpenWriteAsync(key, 4000); }
            catch (IOException) { failed = true; }
            if (!failed) throw new Exception("continuing at 4000 in a vanished file succeeded: the first 4000 bytes are zeros");
            var state = await cache.GetStateAsync(key);
            if (state.BytesWritten != 0) throw new Exception($"after the failure {state.BytesWritten} bytes still count as downloaded");
            Console.WriteLine("[OpfsCache] continuing a vanished file fails, nothing counts as downloaded: PASS");
        }
        finally { try { await root.RemoveEntry(dirName, recursive: true); } catch { } }
    });

    /// <summary>
    /// Cut a cache entry back to the committed parts that fit in <paramref name="keepBytes"/> and rewrite its sidecar to say "incomplete": the state a
    /// download that was closed part-way leaves. Returns the bytes kept (a part boundary).
    /// </summary>
    private static async Task<long> TruncateCacheEntryAsync(SpawnJSRuntime js, string cacheDirName, string key,
        string url, long keepBytes, long total)
    {
        using var navigator = js.Get<Navigator>("navigator");
        using var storage = navigator.Storage;
        using var root = await storage.GetDirectory();
        using var dir = await root.GetDirectoryHandle(cacheDirName, create: true);
        using var parts = await dir.GetDirectoryHandle(key + ".parts");

        long kept = 0;
        bool cutting = false;
        for (int i = 0; ; i++)
        {
            string name = i.ToString("D6", System.Globalization.CultureInfo.InvariantCulture);
            long size;
            try { using var h = await parts.GetFileHandle(name); size = await h.GetSize(); }
            catch { break; }
            if (!cutting && kept + size <= keepBytes) { kept += size; continue; }
            cutting = true;
            await parts.RemoveEntry(name);
        }

        var meta = $"v=1\nurl={url}\ntotal={total}\nreceived={kept}\ncomplete=0\netag=\n";
        using var metaHandle = await dir.GetFileHandle(key + ".meta", create: true);
        using var writable = await metaHandle.CreateWritable();
        using var bytes = new Uint8Array(System.Text.Encoding.UTF8.GetBytes(meta));
        await writable.Write(bytes);
        await writable.Close();
        return kept;
    }

    /// <summary>
    /// 🔴 A download whose writer DIES (the browser is closed, the tab crashes: nothing is closed, nothing is disposed) keeps what it had committed, the
    /// next attempt continues from there, and the dead attempt leaves nothing on disk beyond one part.
    /// </summary>
    /// <remarks>
    /// The failure this guards (2026-11-27, the live /video demo): with one file per entry Chrome held a download's bytes in a swap file until close, so
    /// a browser closed mid-download left the real file at 0 bytes and the swap file (1.02 GB measured, 6 GB for the text encoder) on disk for good,
    /// and the retry downloaded the file again from byte 0. TJ's OS drive nearly filled. The older resume test cut a finished file back with a clean
    /// close, which is not how a download dies, and passed all along.
    /// Here the writer is ABANDONED: written to, never flushed, closed or disposed. RED-CHECKED against the one-file store: it reports 0 resumable
    /// bytes and the test fails on the first assertion.
    /// </remarks>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_ADownloadWhoseWriterDiesKeepsItsPartsAndContinues() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        const string dirName = "ilgpu-ml-test-dead-writer", key = "model";
        const int part = 256 * 1024;
        using var navigator = js.Get<Navigator>("navigator");
        using var storage = navigator.Storage;
        using var root = await storage.GetDirectory();
        try { await root.RemoveEntry(dirName, recursive: true); } catch { }
        object? abandoned = null;
        try
        {
            // the reference bytes, through another cache directory
            byte[] full;
            using (var refCache = new OpfsModelCache(js) { CacheDirectoryName = dirName + "-ref" })
            {
                if (!await refCache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
                var r = await refCache.OpenOrDownloadAsync(OpfsCacheTestUrl, "ref");
                await using (r.ConfigureAwait(false)) { full = new byte[r.Length]; await r.ReadExactlyAsync(full); }
            }
            long total = full.Length;
            if (total < 4L * part) throw new UnsupportedTestException($"the test file is {total} bytes; the test needs at least {4 * part}");

            // the dying attempt: two thirds of the file written and acknowledged in the sidecar, then nothing - no flush, no close, no dispose
            long sent = total * 2 / 3;
            using (var first = new OpfsModelCache(js) { CacheDirectoryName = dirName, PartBytes = part })
            {
                var w = await first.OpenWriteAsync(key, 0);
                abandoned = w;
                for (long o = 0; o < sent; o += 100_000) await w.WriteAsync(full.AsMemory((int)o, (int)Math.Min(100_000, sent - o)));
                await first.SetStateAsync(key, OpfsCacheTestUrl, total, sent, false, null);
            }

            // a new session
            using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName, PartBytes = part };
            var state = await cache.GetStateAsync(key);
            long committed = sent / part * part;
            Console.WriteLine($"[OpfsCache] dead writer: {sent:N0} of {total:N0} bytes were written, the store offers {state.BytesWritten:N0} to continue from (committed parts: {committed:N0})");
            if (state.Complete) throw new Exception("the interrupted entry reports complete");
            if (state.BytesWritten != committed)
                throw new Exception($"After a writer died with {sent:N0} bytes written the store offers {state.BytesWritten:N0} bytes to continue from; the committed parts hold {committed:N0}. " +
                                    "Zero means the attempt's bytes are lost (and, with a single file, still on disk in a swap file).");

            var reports = new List<ModelDownloadProgress>();
            var stream = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key, new Progress<ModelDownloadProgress>(p => reports.Add(p)));
            await using (stream.ConfigureAwait(false))
            {
                if (stream.Length != total) throw new Exception($"the continued file is {stream.Length} bytes, expected {total}");
                var got = new byte[total];
                await stream.ReadExactlyAsync(got);
                for (long i = 0; i < total; i++) if (got[i] != full[i]) throw new Exception($"the continued file differs from the reference at offset {i}");
            }
            if (cache.LastDownloadBytes != total - committed)
                throw new Exception($"The second attempt transferred {cache.LastDownloadBytes:N0} bytes; only the {total - committed:N0} after the committed parts were missing.");

            // the disk: the model once, plus at most the one part the dead writer never committed (and the sidecar)
            long held = await cache.GetCacheSizeAsync();
            Console.WriteLine($"[OpfsCache] dead writer: second attempt transferred {cache.LastDownloadBytes:N0} bytes; the cache directory holds {held:N0} bytes for a {total:N0} byte model");
            if (held > total + part + 4096)
                throw new Exception($"The cache directory holds {held:N0} bytes for a {total:N0} byte model: the dead attempt left {held - total:N0} bytes behind (allowed: one part of {part:N0}).");
            Console.WriteLine("[OpfsCache] a download whose writer died continues from its committed parts and leaves no more than a part: PASS");
        }
        finally
        {
            GC.KeepAlive(abandoned);
            try { await root.RemoveEntry(dirName, recursive: true); } catch { }
            try { await root.RemoveEntry(dirName + "-ref", recursive: true); } catch { }
        }
    });

    /// <summary>
    /// <see cref="OpfsModelCache.SweepOrphansAsync()"/> never costs a write that is in progress: a swap file younger than
    /// <see cref="OpfsModelCache.OrphanSwapMinAge"/> is not touched, and when the age rule is switched off the writer still commits its bytes
    /// (MEASURED 2026-11-27: Chrome refuses to remove the swap file of a writer that is alive). Chrome only: other browsers keep no visible swap
    /// file, and the test skips there.
    /// The removal of a DEAD writer's swap file cannot be made to happen inside one page (the writer has to die with its browser):
    /// <c>tools/demo-smoke/video_demo_run.py --kill-after-gb</c> ends Chrome mid-download and checks that no swap file is left afterwards.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task OpfsModelCache_SweepNeverCostsAWriteInProgress() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        const string dirName = "ilgpu-ml-test-orphans";
        using var navigator = js.Get<Navigator>("navigator");
        using var storage = navigator.Storage;
        using var root = await storage.GetDirectory();
        try { await root.RemoveEntry(dirName, recursive: true); } catch { }
        object? abandoned = null;
        try
        {
            using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName };
            if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
            using var dir = await root.GetDirectoryHandle(dirName);

            // a write in progress, as another tab's would be
            const int size = 300_000;
            using var handle = await dir.GetFileHandle("old-model", create: true);
            var writable = await handle.CreateWritable();
            abandoned = writable;
            using (var bytes = new Uint8Array(new byte[size])) await writable.Write(bytes);

            async Task<List<string>> SwapFilesAsync()
            {
                var names = new List<string>();
                foreach (var e in await dir.ValuesList()) { using var h = e; if (h.Name.EndsWith(".crswap", StringComparison.Ordinal)) names.Add(h.Name); }
                return names;
            }
            if ((await SwapFilesAsync()).Count == 0) throw new UnsupportedTestException("this browser keeps no visible swap file for an open writable");

            long freed = await cache.SweepOrphansAsync();
            if (freed != 0 || (await SwapFilesAsync()).Count == 0)
                throw new Exception($"a swap file a few milliseconds old was removed ({freed} bytes freed): it could be another tab's write in progress");

            cache.OrphanSwapMinAge = TimeSpan.Zero;
            freed = await cache.SweepOrphansAsync();
            int leftWhileOpen = (await SwapFilesAsync()).Count;
            await writable.Close();
            long committed = await handle.GetSize();
            Console.WriteLine($"[OpfsCache] sweep with the age rule off: freed {freed:N0} bytes, swap files left while the writer was open: {leftWhileOpen}; the writer then committed {committed:N0} bytes");
            if (committed != size) throw new Exception($"a write in progress lost its bytes to the sweep: the file holds {committed} of {size} bytes");
            if ((await SwapFilesAsync()).Count != 0) throw new Exception("a swap file is left after the writer closed");
            Console.WriteLine("[OpfsCache] a sweep never costs a write in progress: PASS");
        }
        finally
        {
            GC.KeepAlive(abandoned);
            try { await root.RemoveEntry(dirName, recursive: true); } catch { }
        }
    });

    /// <summary>
    /// Reading a big entry end to end the way a model upload does (IJSReadStream, 16 MiB at a time): stored as parts (every download since 5.8.36; the
    /// cache serves a Blob over the part files) against stored as one file (entries written before 5.8.36; served by OPFSStream). Same 384 MiB
    /// (3 parts of 128 MiB), three reads each, alternating; both reads must return the same bytes. Lore's SpawnGen visits (2026-11-27) read one-file
    /// entries only, so the parted path for big models had no measurement. MB/s go to the console.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "Benchmark")]
    public async Task Benchmark_OpfsModelCache_PartedVsOneFileRead() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        const string dirName = "ilgpu-ml-test-partread";
        const int chunk = 16 << 20, chunks = 24;                       // 384 MiB
        const long total = (long)chunk * chunks;
        using var navigator = js.Get<Navigator>("navigator");
        using var storage = navigator.Storage;
        using var root = await storage.GetDirectory();
        try { await root.RemoveEntry(dirName, recursive: true); } catch { }
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        try
        {
            // the same bytes for both: one 16 MiB pattern repeated (the byte at offset o is (o * 31 + o / 4093) & 255)
            var pattern = new byte[chunk];
            for (int i = 0; i < chunk; i++) pattern[i] = (byte)((i * 31 + i / 4093) & 255);
            using (var src = new RepeatStream(pattern, chunks)) await cache.PutAsync("parted", src);        // parts of PartBytes (128 MiB)
            using (var dir = await root.GetDirectoryHandle(dirName, create: true))
            {
                using (var fh = await dir.GetFileHandle("onefile", create: true))
                using (var w = await fh.CreateWritable())
                using (var u = new Uint8Array(pattern))
                {
                    for (int c = 0; c < chunks; c++) await w.Write(u);
                    await w.Close();
                }
                var meta = $"v=1\nurl=\ntotal={total}\nreceived={total}\ncomplete=1\netag=\n";
                using var mh = await dir.GetFileHandle("onefile.meta", create: true);
                using var mw = await mh.CreateWritable();
                using var mb = new Uint8Array(System.Text.Encoding.UTF8.GetBytes(meta));
                await mw.Write(mb); await mw.Close();
            }
            async Task<(double Ms, string Type, byte[] Probe)> ReadAll(string key)
            {
                Stream s;
                if (key == "onefile-blob")
                {
                    // the one-file entry through the same reader the parts use (a BlobStream over its File): splits "Blob reader" from "several parts"
                    using var d = await root.GetDirectoryHandle(dirName);
                    using var h = await d.GetFileHandle("onefile");
                    s = new SpawnDev.SpawnJS.Toolbox.BlobStream(await h.GetFile());
                }
                else s = await cache.OpenCachedAsync(key) ?? throw new Exception($"'{key}' did not open as a complete entry");
                await using (s.ConfigureAwait(false))
                {
                    if (s.Length != total) throw new Exception($"'{key}' is {s.Length} bytes, expected {total}");
                    var jr = s as SpawnDev.SpawnJS.Toolbox.IJSReadStream ?? throw new Exception($"'{key}' opened as {s.GetType().Name}, not an IJSReadStream");
                    var probe = new byte[chunks * 8];
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    long read = 0; int c = 0;
                    while (read < total)
                    {
                        using var a = await jr.ReadUint8ArrayAsync(chunk);
                        long n = a.Length; if (n <= 0) break;
                        if (c < chunks) { using var sub = a.SubArray(0, 8); var head = sub.ReadBytes(); System.Array.Copy(head, 0, probe, c * 8, Math.Min(8, head.Length)); }
                        read += n; c++;
                    }
                    double ms = sw.Elapsed.TotalMilliseconds;
                    if (read != total) throw new Exception($"'{key}' read {read} of {total} bytes");
                    return (ms, s.GetType().Name, probe);
                }
            }
            var parted = new List<double>(); var one = new List<double>(); var oneBlob = new List<double>(); string pType = "", oType = ""; byte[]? pProbe = null, oProbe = null, bProbe = null;
            for (int round = 0; round < 3; round++)
            {
                var p = await ReadAll("parted"); parted.Add(p.Ms); pType = p.Type; pProbe = p.Probe;
                var o = await ReadAll("onefile"); one.Add(o.Ms); oType = o.Type; oProbe = o.Probe;
                var b = await ReadAll("onefile-blob"); oneBlob.Add(b.Ms); bProbe = b.Probe;
            }
            if (!pProbe!.AsSpan().SequenceEqual(oProbe) || !bProbe!.AsSpan().SequenceEqual(oProbe)) throw new Exception("the three reads returned different bytes");
            parted.Sort(); one.Sort(); oneBlob.Sort();
            double mbps(double ms) => total / 1e6 / (ms / 1000);
            var report = $"384 MiB read in 16 MiB pieces, median of 3: parts ({pType}, 3 x 128 MiB) {parted[1]:F0} ms = {mbps(parted[1]):F0} MB/s; "
                + $"one file ({oType}) {one[1]:F0} ms = {mbps(one[1]):F0} MB/s; one file through BlobStream {oneBlob[1]:F0} ms = {mbps(oneBlob[1]):F0} MB/s";
            Console.WriteLine("[OpfsCache] " + report);
            return report;
        }
        finally { try { await root.RemoveEntry(dirName, recursive: true); } catch { } }
    });

    /// <summary>A read-only stream of <paramref name="block"/> repeated <paramref name="count"/> times (synthetic test content, nothing allocated per read).</summary>
    private sealed class RepeatStream(byte[] block, int count) : Stream
    {
        private long _pos;
        private readonly long _len = (long)block.Length * count;
        public override bool CanRead => true; public override bool CanSeek => false; public override bool CanWrite => false;
        public override long Length => _len;
        public override long Position { get => _pos; set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int n)
        {
            int done = 0;
            while (done < n && _pos < _len)
            {
                int at = (int)(_pos % block.Length), take = (int)Math.Min(Math.Min(n - done, block.Length - at), _len - _pos);
                Buffer.BlockCopy(block, at, buffer, offset + done, take);
                done += take; _pos += take;
            }
            return done;
        }
        public override void Flush() { }
        public override long Seek(long o, SeekOrigin s) => throw new NotSupportedException();
        public override void SetLength(long v) => throw new NotSupportedException();
        public override void Write(byte[] b, int o, int n) => throw new NotSupportedException();
    }

    /// <summary>
    /// What reopening a complete multi-part entry costs: the Wan umT5 encoder opens its 6.4 GB file once per layer (24 layers + the final norm,
    /// UmT5Encoder.LoadLayerAsync), and the file is 48 parts of 128 MiB. Here the 2.1 MB test file is stored as 48 parts and reopened 25 times; each open
    /// reads 8 bytes near the end (the last part) and must match the first open's bytes. The per-open time goes to the console.
    /// </summary>
    [TestMethod(Timeout = 120000, Category = "Benchmark")]
    public async Task Benchmark_OpfsModelCache_ReopenAPartedEntry() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        const string dirName = "ilgpu-ml-test-reopen";
        using var probe = new OpfsModelCache(js) { CacheDirectoryName = dirName };
        if (!await probe.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        var key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".reopen";
        await probe.RemoveAsync(key);
        long total;
        {
            var s = await probe.OpenOrDownloadAsync(OpfsCacheTestUrl, key + ".size");
            await using (s.ConfigureAwait(false)) total = s.Length;
            await probe.RemoveAsync(key + ".size");
        }
        const int parts = 48, opens = 25;
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = dirName, PartBytes = (total + parts - 1) / parts };
        try
        {
            var tail = new byte[8]; long at = total - 16;
            var first = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key);              // downloads and commits 48 parts
            await using (first.ConfigureAwait(false)) { first.Position = at; await first.ReadExactlyAsync(tail); }
            var times = new List<double>();
            var got = new byte[8];
            for (int i = 0; i < opens; i++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key);              // the same URL, as the encoder's reopen passes it
                await using (s.ConfigureAwait(false)) { s.Position = at; await s.ReadExactlyAsync(got); }
                times.Add(sw.Elapsed.TotalMilliseconds);
                if (!got.AsSpan().SequenceEqual(tail)) throw new Exception($"open {i + 1}: the last part's bytes differ from the first open's");
            }
            times.Sort();
            double sum = 0; foreach (var t in times) sum += t;
            // the split: IsCompleteAsync reads the sidecar and lists the parts (sizes) like an open, without the Blob, the read or the sidecar write an open makes
            var check = new List<double>();
            for (int i = 0; i < opens; i++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                if (!await cache.IsCompleteAsync(key)) throw new Exception("the entry stopped being complete");
                check.Add(sw.Elapsed.TotalMilliseconds);
            }
            check.Sort();
            var report = $"reopen of a complete {parts}-part entry ({total:N0} bytes), {opens} opens with an 8-byte read in the last part: median {times[opens / 2]:F1} ms, max {times[^1]:F1} ms, total {sum:F0} ms; IsCompleteAsync (sidecar + part listing) median {check[opens / 2]:F1} ms";
            Console.WriteLine("[OpfsCache] " + report);
            return report;
        }
        finally { await cache.RemoveAsync(key); }
    });
}
