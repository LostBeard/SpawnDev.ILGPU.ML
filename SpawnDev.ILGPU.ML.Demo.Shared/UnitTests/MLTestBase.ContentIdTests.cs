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
    /// A file neither cached nor mirrored (Lore, 2026-11-30: a browser names the weights it wants to OFFLOAD, not download): GetContentIdAsync falls back to
    /// Hugging Face's own sha256 at the source's Revision (the bytes the download would fall back to). Pinned to a commit of circlestone-labs/Anima (not
    /// mirrored), checked against the sha256 Hugging Face's resolve endpoint sends for the same file (X-Linked-ETag, read independently 2026-11-30); a
    /// non-LFS file answers null. On the browser source (HubModelSource) and the desktop one (HttpClientModelSource), no download either way.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ContentId_UnmirroredUncached_FallsBackToHuggingFaceSha256() => await RunTest(async accelerator =>
    {
        const string repo = "circlestone-labs/Anima", commit = "6e0b2da2112573380abfb6a1435a60a994b254f2";
        const string vae = "split_files/vae/qwen_image_vae.safetensors", want = "sha256:a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f";
        var notes = new List<string>();
        var direct = await ModelsHost.HuggingFaceContentIdAsync(repo, vae, commit);
        var gitFile = await ModelsHost.HuggingFaceContentIdAsync(repo, "anima_comparison.json", commit);
        notes.Add($"HF fallback {direct?.Id[..19] ?? "null"}.. commit {direct?.Commit?[..8] ?? "none"}; git file {(gitFile == null ? "null" : gitFile.Value.Id)}");
        if (direct?.Id != want || direct?.Commit != commit) throw new Exception($"Hugging Face's sha256 for {vae} at {commit[..8]}: got {direct?.Id ?? "null"} (commit {direct?.Commit ?? "none"}), want {want}");
        if (gitFile != null) throw new Exception($"a non-LFS file has no published sha256, but got {gitFile.Value.Id}");
        if (await ModelsHost.MirrorContentIdAsync(ModelsHost.GetUrl(repo, vae)) != null) throw new Exception($"{repo} is mirrored now: pick an unmirrored repo for this test");

        string? viaSource;
        if (OperatingSystem.IsBrowser())
        {
            var js = RequireBrowserRuntime();
            using var hub = new HubModelSource(js) { Revision = commit };
            viaSource = await hub.GetContentIdAsync(repo, vae);
            notes.Add($"HubModelSource (uncached): {viaSource?[..19] ?? "null"}..");
        }
        else
        {
            var dir = Path.Combine(AppContext.BaseDirectory, "_contentid-hf-" + Guid.NewGuid().ToString("N")[..8]);
            try
            {
                using var http = new HttpClient();
                var source = new HttpClientModelSource(http, new FileModelStore(dir)) { Revision = commit };
                viaSource = await source.GetContentIdAsync(repo, vae);
                notes.Add($"HttpClientModelSource (uncached): {viaSource?[..19] ?? "null"}..");
            }
            finally { try { Directory.Delete(dir, true); } catch { } }
        }
        if (viaSource != want) throw new Exception($"the source's id for an uncached, unmirrored file is {viaSource ?? "null"}, want {want}");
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

    /// <summary>Sends requests on, and changes one byte of every answer while <see cref="Damage"/> is set. Addresses under "no-host-knows-this/" are answered here with 1,000 bytes.</summary>
    private sealed class DamagingHandler() : DelegatingHandler(new HttpClientHandler())
    {
        public bool Damage; public int Requests;
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests++;
            if (request.RequestUri!.AbsoluteUri.Contains("no-host-knows-this/")) return new HttpResponseMessage(System.Net.HttpStatusCode.OK) { Content = new ByteArrayContent(Enumerable.Range(0, 1000).Select(i => (byte)i).ToArray()), RequestMessage = request };
            var answer = await base.SendAsync(request, cancellationToken); if (!Damage || !answer.IsSuccessStatusCode) return answer;
            var bytes = await answer.Content.ReadAsByteArrayAsync(cancellationToken); bytes[bytes.Length / 2] ^= 1; answer.Content = new ByteArrayContent(bytes); return answer;
        }
    }

    /// <summary>
    /// A download whose bytes are not the published ones is removed, and the error names the file and both hashes (Worf: a damaged model loads, and gives noise). An intact one stays, also when the lists read earlier in the process
    /// are older than the file, and so does one that no host publishes a hash for.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ContentId_Desktop_ADamagedDownload_IsRemovedAndNamed() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("HttpClientModelSource is the desktop's");
        const string repo = "onnx-community/Kokoro-82M-v1.0-ONNX", file = "voices/af_alloy.bin"; var dir = Path.Combine(AppContext.BaseDirectory, "_contentid-damaged-" + Guid.NewGuid().ToString("N")[..8]);
        try
        {
            using var handler = new DamagingHandler(); using var http = new HttpClient(handler); var store = new FileModelStore(dir); var source = new HttpClientModelSource(http, store); string key = source.CacheKey(repo, file);
            string published = (await ModelsHost.MirrorContentIdAsync(ModelsHost.GetUrl(repo, file)) ?? await ModelsHost.HuggingFaceContentIdAsync(repo, file))?.Sha256 ?? throw new UnsupportedTestException("neither host answers");

            handler.Damage = true; string? said = null; int before = handler.Requests;
            try { (await source.OpenAsync(repo, file)).Dispose(); } catch (IOException ex) { said = ex.Message; }
            if (said == null) throw new Exception("a file with one changed byte was accepted");
            if (!said.Contains(file) || !said.Contains(published)) throw new Exception($"the error names neither the file nor the published sha256: {said}");
            if (handler.Requests != before + 1) throw new Exception($"{handler.Requests - before} requests for one download: a damaged file is not fetched again unasked");
            if ((await store.GetStateAsync(key)).BytesWritten != 0 || await store.OpenReadAsync(key) != null) throw new Exception("the damaged file is still in the store");

            handler.Damage = false; await using (var s = await source.OpenAsync(repo, file)) { using var ms = new MemoryStream(); await s.CopyToAsync(ms); if (Sha256Hex(ms.ToArray()) != published) throw new Exception("not the published bytes"); }
            if (await source.GetContentIdAsync(repo, file) != "sha256:" + published) throw new Exception("no id for the intact file");

            // both lists of the process say something else than the file: it is newer than they are
            var hidden = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static; string wrong = new('0', 64);
            var trees = (Dictionary<string, Task<Dictionary<string, string>?>>)typeof(ModelsHost).GetField("HfTrees", hidden)!.GetValue(null)!; lock (trees) trees[repo + "@main"] = Task.FromResult<Dictionary<string, string>?>(new() { [file] = wrong });
            await store.RemoveAsync(key); var stale = await ModelsHost.HuggingFaceContentIdAsync(repo, file); if (stale?.Sha256 != wrong) throw new Exception("the test's outdated list is not used");
            var manifests = typeof(ModelsHost).GetField("Manifests", hidden)!.GetValue(null)!; var kind = typeof(ModelsHost).GetNestedType("MirrorManifest", System.Reflection.BindingFlags.NonPublic)!;
            var outdated = typeof(Task).GetMethod(nameof(Task.FromResult))!.MakeGenericMethod(kind).Invoke(null, new[] { Activator.CreateInstance(kind, "old", new Dictionary<string, string?> { [file] = wrong }) });
            lock (manifests) ((System.Collections.IDictionary)manifests)[repo] = outdated;
            if ((await ModelsHost.MirrorContentIdAsync(ModelsHost.GetUrl(repo, file)))?.Sha256 != wrong) throw new Exception("the test's outdated manifest is not used");
            (await source.OpenAsync(repo, file)).Dispose(); if (await source.GetContentIdAsync(repo, file) != "sha256:" + published) throw new Exception("an intact file was not kept beside an outdated list");

            (await source.OpenAsync("no-host-knows-this/model", "weights.bin")).Dispose(); string own = "sha256:" + Sha256Hex(Enumerable.Range(0, 1000).Select(i => (byte)i).ToArray());
            if (await source.GetContentIdAsync("no-host-knows-this/model", "weights.bin") != own) throw new Exception("a file without a published hash was not kept with its own");
            string line = $"damaged: \"{said[..Math.Min(160, said.Length)]}...\"; intact, outdated list and unpublished kept"; Console.WriteLine("[ContentId] " + line); return line;
        }
        finally { try { Directory.Delete(dir, true); } catch { } }
    });

    /// <summary>As if neither the models host nor Hugging Face had answered when they were asked for a repository's published hashes. <see cref="ModelsHost.AskAgain"/> ends it.</summary>
    private static void NobodyAnswers(string repo)
    {
        var hidden = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static; var trees = (Dictionary<string, Task<Dictionary<string, string>?>>)typeof(ModelsHost).GetField("HfTrees", hidden)!.GetValue(null)!; var manifests = typeof(ModelsHost).GetField("Manifests", hidden)!.GetValue(null)!;
        var kind = typeof(ModelsHost).GetNestedType("MirrorManifest", System.Reflection.BindingFlags.NonPublic)!; var nothing = typeof(Task).GetMethod(nameof(Task.FromResult))!.MakeGenericMethod(kind).Invoke(null, new object?[] { null });
        lock (trees) trees[repo + "@main"] = Task.FromResult<Dictionary<string, string>?>(null); lock (manifests) ((System.Collections.IDictionary)manifests)[repo] = nothing;
    }

    /// <summary>
    /// An app that is ended when a download is stored whole and not compared yet (hashing a large model takes a while): the next open compares it. Damaged: removed, with the error. Whole: opened, and never compared again. Nobody
    /// answers: opened unread, and compared once somebody does, without hashing it twice. An entry from before the mark existed is opened as it is. (Tuvok and Lore, 2026-12-27)
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ContentId_Desktop_AnAppEndedBeforeTheComparison_ComparesAtTheNextOpen() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("HttpClientModelSource is the desktop's");
        const string repo = "onnx-community/Kokoro-82M-v1.0-ONNX", file = "voices/af_bella.bin"; var dir = Path.Combine(AppContext.BaseDirectory, "_contentid-ended-" + Guid.NewGuid().ToString("N")[..8]);
        int compared = 0; void Count(string _) => compared++; void End(string _) => throw new InvalidOperationException("the app is ended");
        try
        {
            using var handler = new DamagingHandler(); using var http = new HttpClient(handler); string published = (await ModelsHost.MirrorContentIdAsync(ModelsHost.GetUrl(repo, file)) ?? await ModelsHost.HuggingFaceContentIdAsync(repo, file))?.Sha256 ?? throw new UnsupportedTestException("neither host answers");
            // each start of the app: a store and a source of its own
            (FileModelStore Store, HttpClientModelSource Source, string Key) Start() { var st = new FileModelStore(dir); var so = new HttpClientModelSource(http, st); return (st, so, so.CacheKey(repo, file)); }
            async Task EndedAsync(bool damaged)
            {
                var (st, so, k) = Start(); await st.RemoveAsync(k); handler.Damage = damaged; HttpClientModelSource.BeforeCompare = End;
                try { (await so.OpenAsync(repo, file)).Dispose(); throw new Exception("setup: the app was not ended"); } catch (InvalidOperationException ex) when (ex.Message.Contains("the app is ended")) { }
                handler.Damage = false; HttpClientModelSource.BeforeCompare = Count; compared = 0;
                if (!(await st.GetStateAsync(k)).Complete || await st.GetUncomparedAsync(k) != IUncomparedStore.NotHashed) throw new Exception($"the entry does not say that it was not compared: {await st.GetUncomparedAsync(k) ?? "nothing"}");
            }
            async Task<string> ReadAsync(HttpClientModelSource so) { await using var s = await so.OpenAsync(repo, file); using var ms = new MemoryStream(); await s.CopyToAsync(ms); return Sha256Hex(ms.ToArray()); }

            await EndedAsync(damaged: true); var (store, source, key) = Start(); int before = handler.Requests; string? said = null;
            try { await ReadAsync(source); } catch (IOException ex) { said = ex.Message; }
            if (said == null || !said.Contains(published)) throw new Exception($"damaged, and the app ended: it was opened, or the error does not say why ({said ?? "no error"})"); if (handler.Requests != before || (await store.GetStateAsync(key)).Exists) throw new Exception("it was loaded again unasked, or is still there");

            await EndedAsync(damaged: false); (store, source, key) = Start(); if (await ReadAsync(source) != published || compared != 1) throw new Exception($"whole: other bytes, or compared {compared} times"); if (await store.GetUncomparedAsync(key) != null) throw new Exception("whole and compared, and still marked");
            (store, source, key) = Start(); await ReadAsync(source); if (compared != 1 || handler.Requests != before + 1) throw new Exception($"a compared file is compared or loaded again ({compared}, {handler.Requests - before})");

            // nobody answers at the open: unread, and still marked. Then somebody does.
            await EndedAsync(damaged: true); NobodyAnswers(repo); (store, source, key) = Start(); if (await ReadAsync(source) == published) throw new Exception("setup: nothing was changed"); if (compared != 0 || await store.GetUncomparedAsync(key) == null) throw new Exception("nobody answered: it was hashed for nothing, or the mark is gone");
            ModelsHost.AskAgain(repo, "main"); (store, source, key) = Start(); said = null; try { await ReadAsync(source); } catch (IOException ex) { said = ex.Message; } if (said == null) throw new Exception("damaged, and not noticed when somebody answered again");
            // nobody answers right after the download: its hash is kept, and only compared later
            NobodyAnswers(repo); (store, source, key) = Start(); await ReadAsync(source); if (await store.GetUncomparedAsync(key) != published) throw new Exception($"the hash is not kept for later: {await store.GetUncomparedAsync(key) ?? "nothing"}");
            ModelsHost.AskAgain(repo, "main"); (store, source, key) = Start(); await ReadAsync(source); if (await store.GetUncomparedAsync(key) != null) throw new Exception("compared later, and still marked");

            // from before the mark: no word in the entry, so nothing is read or asked
            await store.SetStateAsync(key, HuggingFaceClient.GetDownloadUrl(repo, file), (await store.GetStateAsync(key)).BytesWritten, (await store.GetStateAsync(key)).BytesWritten, true, null); compared = 0; (store, source, key) = Start(); await ReadAsync(source); if (compared != 0) throw new Exception("an entry of an earlier version is hashed at its next open");
            string line = "ended before the comparison: damaged removed, whole compared once; no answer: opened, compared later; an older entry opened as it is"; Console.WriteLine("[ContentId] " + line); return line;
        }
        finally { HttpClientModelSource.BeforeCompare = null; ModelsHost.AskAgain(repo, "main"); try { Directory.Delete(dir, true); } catch { } }
    });
}
