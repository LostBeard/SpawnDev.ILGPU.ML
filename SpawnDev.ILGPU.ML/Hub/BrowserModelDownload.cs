using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// A model URL as a seekable stream whose bytes stay in JavaScript, for the <see cref="InferenceSession"/> loaders that take a URL and an
/// <see cref="HttpClient"/> (CreateFromFileAsync, CreateFromOnnxAsync, CreateFromGGUFAsync, CreateFromTFLiteAsync).
/// Until 12-16 those downloaded the whole model into a .NET byte[] (TJ: "putting the whole model in .net wasm memory is not correct procedure"; GPT-2's 330 MB
/// ran out of memory in a page that had loaded models before). Nothing is cached here: an app that wants the file kept uses <see cref="HubModelSource"/>.
/// </summary>
internal static class BrowserModelDownload
{
    /// <summary>Downloaded pieces are handed to a Blob (which the browser may keep on disk) in batches of this many bytes, not held as arrays to the end.</summary>
    private const int BlobBatchBytes = 16 << 20;

    /// <summary>When no answer has come for this long, the file is asked for a second time, at Hugging Face if it has a twin there (<see cref="RangeWatch"/>); the first answer counts.</summary>
    internal static TimeSpan AskAgainAfter { get; set; } = TimeSpan.FromSeconds(15);
    /// <summary>A body that brings no byte for this long ends the download with an error: a connection can go silent without one, and the load waited for ever.</summary>
    internal static TimeSpan StallTimeout { get; set; } = StallLimitedStream.DefaultLimit;

    /// <summary>Bytes of models read into JavaScript here, in all (tests: the route really ran).</summary>
    internal static long BytesDownloaded;

    /// <summary>
    /// Downloads <paramref name="url"/> (relative to the client's BaseAddress if it is) with the browser's fetch, the client's default headers and the models
    /// host's Hugging Face fallback. Null when this is not a browser: the caller then uses its HttpClient. Dispose the stream after the load.
    /// </summary>
    public static async Task<Stream?> TryOpenAsync(HttpClient http, string url, Action<string, int>? onProgress, CancellationToken ct = default)
    {
        if (!OperatingSystem.IsBrowser()) return null;
        var js = SpawnJSRuntime.Instance;
        var absolute = http.BaseAddress != null ? new Uri(http.BaseAddress, url).AbsoluteUri : url;
        var headers = new Dictionary<string, string>();
        foreach (var h in http.DefaultRequestHeaders) headers[h.Key] = string.Join(", ", h.Value);

        using var requests = new HttpModelDownloader.Requests();      // each request has a controller of its own; the one that answers keeps it until its body is read
        var watch = new RangeWatch(AskAgainAfter);
        // no-cache: revalidate, a file may have been replaced at the same URL (as DownloadBytesChunkedAsync)
        Task<(Response Response, string From)> Fetch(string from) => watch.RunAsync(async (again, stop) =>
        {
            string? other = again ? ModelsHost.GetFallbackUrl(from) : null;
            var answer = await js.Fetch(other ?? from, new FetchOptions { Headers = headers.Count > 0 ? headers : null, Signal = requests.Add(ct, stop), Cache = "no-cache" }).ConfigureAwait(false);
            if (other == null || answer.Ok) return (Response: answer, From: other ?? from);
            int said = (int)answer.Status; answer.Dispose();      // no answer to count while the first host may still give one
            throw new HttpRequestException($"{other}: {said}", null, (System.Net.HttpStatusCode)said);
        }, () => true, late => late.Response.Dispose(), ct);

        var first = await ModelsHost.PreferredUrlAsync(absolute).ConfigureAwait(false);
        var twin = ModelsHost.GetFallbackUrl(first);
        Response? response = null;
        string? failure = null;
        try
        {
            (response, var from) = await Fetch(first).ConfigureAwait(false);
            if (from != first) { ModelsHost.ReportFallback(first, from, "no answer"); twin = null; }
            if (twin != null && !response.Ok && ModelsHost.ShouldFallBack((System.Net.HttpStatusCode)(int)response.Status))
            {
                failure = $"HTTP {(int)response.Status}";
                response.Dispose(); response = null;
            }
        }
        catch (Exception ex) when (ct.IsCancellationRequested) { throw new OperationCanceledException($"Model download cancelled: {absolute}", ex, ct); }
        catch (Exception ex) when (twin != null) { failure = ex.Message; }
        if (response == null)
        {
            ModelsHost.ReportFallback(first, twin!, failure ?? "no response");
            (response, _) = await Fetch(twin!).ConfigureAwait(false);
        }
        using var _response = response;
        if (!response.Ok)   // fetch resolves on a 404 with an error body
            throw new HttpRequestException($"Model download failed: {(int)response.Status} {response.StatusText} for {absolute}", null, (System.Net.HttpStatusCode)(int)response.Status);

        // Content-Length is a progress hint only: with Content-Encoding it is the compressed size and the body is longer
        long hint = 0;
        using (var h = response.Headers) long.TryParse(h.Get("Content-Length"), out hint);
        using var body = response.Body ?? throw new InvalidOperationException($"The response for {absolute} had no body.");
        using var reader = body.GetReader();
        var blobs = new List<Blob>();
        var batch = new List<Uint8Array>();
        long total = 0, batched = 0;
        int lastPercent = -1;
        async Task<ReadableStreamReaderReadResponse> NextAsync()
        {
            try { return await reader.Read().WaitAsync(StallTimeout, ct).ConfigureAwait(false); }
            catch (TimeoutException ex) { requests.Abort(); throw new IOException($"{absolute}: no bytes for {StallTimeout.TotalSeconds:0.#} s", ex); }
            catch (OperationCanceledException) { requests.Abort(); throw; }
        }
        void FlushBatch()
        {
            if (batch.Count == 0) return;
            blobs.Add(new Blob(batch.ToArray()));
            foreach (var a in batch) a.Dispose();
            batch.Clear(); batched = 0;
        }
        try
        {
            while (true)
            {
                ct.ThrowIfCancellationRequested();
                using var read = await NextAsync().ConfigureAwait(false);
                if (read.Done) break;
                var chunk = read.Value;   // a JS Uint8Array; its bytes never enter the .NET heap
                if (chunk == null) continue;
                total += chunk.Length; batched += chunk.Length;
                batch.Add(chunk);
                if (batched >= BlobBatchBytes) FlushBatch();
                int percent = hint > 0 ? (int)Math.Min(99, total * 100 / hint) : 0;
                if (percent != lastPercent) { lastPercent = percent; onProgress?.Invoke("download", percent); }
            }
            FlushBatch();
            Interlocked.Add(ref BytesDownloaded, total);
            return new BlobStream(new Blob((IEnumerable<Blob>)blobs));   // a Blob of Blobs references them: no copy
        }
        finally
        {
            foreach (var a in batch) a.Dispose();
            foreach (var b in blobs) b.Dispose();   // the handles; the joined Blob keeps the data
        }
    }
}
