using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Content ids (IModelSource.GetContentIdAsync, "sha256:&lt;hex&gt;" of the exact bytes OpenAsync returns), for SpawnDev.Hive's cross-peer cache (Lore, 2026-11-29;
/// Plans/content-id-2026-11-29.md).
/// </summary>
public abstract partial class MLTestBase
{
    private static string Sha256Hex(byte[] b) => Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(b));

    /// <summary>
    /// Browser (real hub, real OPFS): a small file (distilgpt2 tokenizer.json: the host publishes no sha256 for a git file) downloaded into the cache gets the
    /// sha256 of its own bytes recorded; a new download record (SetStateAsync) drops it; a legacy complete entry without one answers null. The models host's
    /// manifest gives the published sha256 + commit for a mirrored LFS weight (distilgpt2 onnx/decoder_model.onnx) without downloading it, and null for the
    /// small file.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ContentId_OpfsCache_RecordsTheBytesAndDropsOnChange() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-contentid" };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        var key = OpfsModelCache.UrlToCacheKey(OpfsCacheTestUrl) + ".cid";
        await cache.RemoveAsync(key);
        var notes = new List<string>();

        byte[] bytes;
        await using (var s = await cache.OpenOrDownloadAsync(OpfsCacheTestUrl, key))
        {
            bytes = new byte[s.Length];
            s.Position = 0;
            await s.ReadExactlyAsync(bytes);
        }
        var id = await cache.GetContentIdAsync(key);
        string want = Sha256Hex(bytes);
        notes.Add($"small file: recorded {(id?.Sha256 ?? "none")[..Math.Min(12, (id?.Sha256 ?? "none").Length)]}.. (bytes {want[..12]}..)");
        if (id?.Sha256 != want) throw new Exception($"the recorded id {id?.Id ?? "null"} is not the sha256 of the stored bytes ({want})");

        // any new download record drops the id: the bytes may change from here on
        var state = await cache.GetStateAsync(key);
        await cache.SetStateAsync(key, state.SourceRef ?? OpfsCacheTestUrl, state.TotalBytes, state.BytesWritten, true, state.ETag);
        if (await cache.GetContentIdAsync(key) != null) throw new Exception("a new download record kept the old content id");
        notes.Add("a new record drops it: yes");

        // the models host's manifest: a published sha256 + commit for an LFS weight, none for a git file
        var weight = await ModelsHost.MirrorContentIdAsync(ModelsHost.GetUrl("Xenova/distilgpt2", "onnx/decoder_model.onnx"));
        var small = await ModelsHost.MirrorContentIdAsync(ModelsHost.GetUrl("Xenova/distilgpt2", "tokenizer.json"));
        notes.Add($"manifest: weight {weight?.Id[..19] ?? "none"}.. commit {weight?.Commit?[..8] ?? "none"}; git file {(small == null ? "none" : small.Value.Id)}");
        if (weight is not { Sha256.Length: 64, Commit.Length: 40 }) throw new Exception($"the mirror manifest gave no sha256 + commit for an LFS weight: {weight?.Id ?? "null"}");
        if (small != null) throw new Exception($"the manifest has no sha256 for a git file, but the client claimed {small.Value.Id}");

        await cache.RemoveAsync(key);
        var line = string.Join("; ", notes);
        Console.WriteLine("[ContentId] " + line);
        return line;
    });

    /// <summary>
    /// Desktop: HttpClientModelSource over a FileModelStore records the sha256 of the downloaded file (hashed from disk: exact by construction) and returns it
    /// as "sha256:&lt;hex&gt;"; LocalFolderModelSource hashes a file and hashes again after it changes.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ContentId_Desktop_FileStoreAndLocalFolder() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("desktop stores (the browser one is ContentId_OpfsCache_RecordsTheBytesAndDropsOnChange)");
        var dir = Path.Combine(AppContext.BaseDirectory, "_contentid-test-" + Guid.NewGuid().ToString("N")[..8]);
        var notes = new List<string>();
        try
        {
            using var http = new HttpClient();
            var source = new HttpClientModelSource(http, new FileModelStore(Path.Combine(dir, "store")));
            byte[] bytes;
            await using (var s = await source.OpenAsync("Xenova/distilgpt2", "tokenizer.json"))
            {
                using var ms = new MemoryStream();
                await s.CopyToAsync(ms);
                bytes = ms.ToArray();
            }
            var id = await source.GetContentIdAsync("Xenova/distilgpt2", "tokenizer.json");
            notes.Add($"HttpClientModelSource: {id?[..19] ?? "null"}..");
            if (id != "sha256:" + Sha256Hex(bytes)) throw new Exception($"the id {id ?? "null"} is not the sha256 of the downloaded bytes");

            Directory.CreateDirectory(dir);
            var file = Path.Combine(dir, "local.bin");
            await File.WriteAllBytesAsync(file, new byte[] { 1, 2, 3 });
            var local = new LocalFolderModelSource(dir);
            var a = await local.GetContentIdAsync("", "local.bin");
            await File.WriteAllBytesAsync(file, new byte[] { 1, 2, 3, 4 });
            File.SetLastWriteTimeUtc(file, DateTime.UtcNow.AddSeconds(5));
            var b = await local.GetContentIdAsync("", "local.bin");
            notes.Add($"LocalFolder: {a?[..19]}.. then {b?[..19]}..");
            if (a != "sha256:" + Sha256Hex(new byte[] { 1, 2, 3 }) || b != "sha256:" + Sha256Hex(new byte[] { 1, 2, 3, 4 }))
                throw new Exception($"LocalFolderModelSource ids {a} / {b} are not the files' sha256");
            if (await local.GetContentIdAsync("", "missing.bin") != null) throw new Exception("a missing file has an id");
        }
        finally { try { Directory.Delete(dir, true); } catch { } }
        var line = string.Join("; ", notes);
        Console.WriteLine("[ContentId] " + line);
        return line;
    });
}
