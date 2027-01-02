using System.Net;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// "Is there a newer version of my stored files?": a publisher replaces a file under its name, and the hosts are asked anew, not what this process read before. A mirror that is behind its source offers nothing, a host without an answer
    /// gives "unknown" and takes nothing away that was known. The hosts are played here, no network.
    /// </summary>
    [TestMethod]
    public async Task ModelUpdates_AReplacedFile_IsNoticed() => await RunPureTest(async () =>
    {
        const string repo = "spawndev-tests/replaced", old = "model-Q4.gguf", kept = "mmproj.gguf", small = "config.json"; string A = new('a', 64), B = new('b', 64), C = new('c', 64), K = new('d', 64); string? tree = null, manifest = null; int asked = 0;
        static HttpResponseMessage Json(string text) => new(HttpStatusCode.OK) { Content = new StringContent(text) };
        string Tree(string sha) => $"[{{\"path\":\"{old}\",\"lfs\":{{\"oid\":\"{sha}\",\"size\":5000000000}},\"lastCommit\":{{\"id\":\"1\",\"date\":\"2026-12-27T20:10:55.000Z\"}}}},{{\"path\":\"{kept}\",\"lfs\":{{\"oid\":\"{K}\",\"size\":7}}}},{{\"path\":\"{small}\",\"oid\":\"1\"}}]";
        string Manifest(string sha) => $"{{\"revision\":\"r\",\"files\":[{{\"name\":\"{old}\",\"size\":5000000001,\"sha256\":\"{sha}\"}},{{\"name\":\"{kept}\",\"size\":7,\"sha256\":\"{K}\"}},{{\"name\":\"{small}\",\"sha256\":null}}]}}";
        var before = ModelsHost.AnswerInstead;
        try
        {
            ModelsHost.AnswerInstead = url =>
            {
                if (!url.Contains(repo)) return before?.Invoke(url); asked++; var text = url.EndsWith("/mirror-manifest.json") ? manifest : tree; return text == null ? new HttpResponseMessage(HttpStatusCode.ServiceUnavailable) { Content = new StringContent("") } : Json(text);
            };
            async Task Is(string what, bool mirrored, string? stored, ModelFileState want, string? next, int requests, string revision = "main", string file = old)
            {
                asked = 0; var got = await ModelUpdates.CheckAsync(repo, new[] { kept, file }, revision, f => Task.FromResult(f == kept ? K : stored), _ => Task.FromResult(mirrored), default);
                if (got.Count != 2 || got[0].File != kept || got[1].File != file) throw new Exception($"{what}: not an answer for each file");
                if (got[1].State != want || got[1].PublishedSha256 != next || (want == ModelFileState.Unknown) != (got[1].Why != null) || asked != requests) throw new Exception($"{what}: {got[1]}, {asked} requests; expected {want}, {next}, {requests}");
            }
            tree = Tree(A); await Is("nothing changed", false, A, ModelFileState.Same, A, 1);
            // the process has read the old list, and it is the new one that counts
            if ((await ModelsHost.HuggingFaceContentIdAsync(repo, old))?.Sha256 != A) throw new Exception("the answer was not kept for later questions");
            tree = Tree(B); await Is("replaced at Hugging Face", false, A, ModelFileState.Newer, B, 1); if ((await ModelsHost.HuggingFaceContentIdAsync(repo, old))?.Sha256 != B) throw new Exception("later questions get the old answer");
            var sized = (await ModelUpdates.CheckAsync(repo, new[] { old }, "main", _ => Task.FromResult<string?>(A), _ => Task.FromResult(false), default))[0]; if (sized.PublishedBytes != 5000000000 || sized.PublishedAt != new DateTimeOffset(2026, 12, 27, 20, 10, 55, TimeSpan.Zero)) throw new Exception($"the new version has {sized.PublishedBytes} bytes, of {sized.PublishedAt}");
            tree = null; await Is("no answer", false, A, ModelFileState.Unknown, null, 1); if ((await ModelsHost.HuggingFaceContentIdAsync(repo, old))?.Sha256 != B) throw new Exception("a host that did not answer made this process forget what it knew");
            tree = Tree(B); await Is("nothing recorded about the stored copy", false, null, ModelFileState.Unknown, B, 1); await Is("a small file has no published sha256", false, C, ModelFileState.Unknown, null, 1, file: small);
            await Is("a commit never changes", false, A, ModelFileState.Same, A, 0, revision: new string('1', 40));

            manifest = Manifest(A); await Is("the mirror is behind, and so is the stored copy", true, A, ModelFileState.Same, A, 2); await Is("the mirror is behind the stored copy", true, B, ModelFileState.Same, A, 2);
            await Is("the mirror has neither the stored version nor the current one", true, C, ModelFileState.Unknown, A, 2); manifest = Manifest(B); await Is("the mirror was refreshed", true, A, ModelFileState.Newer, B, 2);
            sized = (await ModelUpdates.CheckAsync(repo, new[] { old }, "main", _ => Task.FromResult<string?>(A), _ => Task.FromResult(true), default))[0]; if (sized.PublishedBytes != 5000000001 || sized.PublishedAt?.Day != 27) throw new Exception($"from the mirror: {sized}");
            // no hash of the stored copy, but its size: another one is another file
            async Task Sized(string what, bool mirrored, long? has, ModelFileState want)
            {
                var got = (await ModelUpdates.CheckAsync(repo, new[] { old }, "main", _ => Task.FromResult<string?>(null), _ => Task.FromResult(mirrored), default, null, _ => Task.FromResult(has)))[0];
                if (got.State != want || got.StoredSha256 != null || (want == ModelFileState.Unknown) != (got.Why != null)) throw new Exception($"{what}: {got}, expected {want}");
            }
            await Sized("another size", false, 4999999936, ModelFileState.Newer); await Sized("the published size proves nothing", false, 5000000000, ModelFileState.Unknown); await Sized("not stored whole", false, null, ModelFileState.Unknown);
            await Sized("another size, mirrored", true, 4999999936, ModelFileState.Newer); await Sized("the mirror's size", true, 5000000001, ModelFileState.Unknown);
            manifest = Manifest(A); await Sized("another size, and the mirror is behind", true, 4999999936, ModelFileState.Unknown); manifest = Manifest(B);
            tree = null; await Is("only the mirror answers, with other bytes", true, A, ModelFileState.Unknown, B, 2); await Is("only the mirror answers, with the same bytes", true, B, ModelFileState.Same, B, 2);
            tree = Tree(B); manifest = null; await Is("the mirror does not answer", true, A, ModelFileState.Unknown, null, 2);
        }
        finally { ModelsHost.AnswerInstead = before; ModelsHost.AskAgain(repo, "main"); }
    });

    /// <summary>A stored file without a recorded hash: hashed once on request, in parts, and recorded, so that the next question about a newer version is answered; one that is stored in part only, or not at all, gives nothing.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelUpdates_AStoredFile_IsHashedOnRequest() => await RunTest(async accelerator =>
    {
        const string repo = "spawndev-tests/hashed", file = "model.gguf"; var bytes = new byte[700_001]; new Random(5).NextBytes(bytes); string want = Sha256Hex(bytes); int partWas = ModelUpdates.HashPartBytes; string dir = "_hash-stored-" + Guid.NewGuid().ToString("N")[..8];
        OpfsModelCache? cache = null; HttpClient? http = null; IModelSource source; IModelStore store; string key;
        if (OperatingSystem.IsBrowser()) { cache = new OpfsModelCache(RequireBrowserRuntime()) { CacheDirectoryName = dir, PartBytes = 256 * 1024 }; var hub = new HubModelSource(cache); source = hub; store = cache; key = hub.CacheKey(repo, file); }
        else { http = new HttpClient(); var files = new FileModelStore(Path.Combine(AppContext.BaseDirectory, dir)); var desk = new HttpClientModelSource(http, files); source = desk; store = files; key = desk.CacheKey(repo, file); }
        var before = ModelsHost.AnswerInstead;
        try
        {
            ModelUpdates.HashPartBytes = 100_000;
            ModelsHost.AnswerInstead = url => !url.Contains(repo) ? before?.Invoke(url) : new(HttpStatusCode.OK) { Content = new StringContent($"[{{\"path\":\"{file}\",\"lfs\":{{\"oid\":\"{want}\",\"size\":{bytes.Length}}}}}]") };
            if (await source.HashStoredAsync(repo, file) != null) throw new Exception("a hash of a file that is not stored");
            await store.PutAsync(key, new MemoryStream(bytes)); var state = (await source.CheckForUpdatesAsync(repo, new[] { file }))[0]; if (state.State != ModelFileState.Unknown || state.StoredSha256 != null) throw new Exception($"setup: {state}");
            var seen = new ReportedBytes(); string? got = await source.HashStoredAsync(repo, file, seen); if (got != want) throw new Exception($"{got ?? "nothing"} instead of {want}"); if (seen.Last != bytes.Length || seen.Count < (OperatingSystem.IsBrowser() ? 8 : 1)) throw new Exception($"{seen.Count} reports, the last of {seen.Last} bytes");
            state = (await source.CheckForUpdatesAsync(repo, new[] { file }))[0]; if (state.State != ModelFileState.Same) throw new Exception($"after hashing: {state}");
            seen = new(); if (await source.HashStoredAsync(repo, file, seen) != want || seen.Count != 0) throw new Exception("a recorded file is read again");
            // a shorter one without a record: its size alone says that it is another file
            await store.RemoveAsync(key); await store.PutAsync(key, new MemoryStream(bytes, 0, bytes.Length - 64)); state = (await source.CheckForUpdatesAsync(repo, new[] { file }))[0]; if (state.State != ModelFileState.Newer || state.StoredSha256 != null || state.Why != null) throw new Exception($"64 bytes less: {state}");
            if (!OperatingSystem.IsBrowser()) return;
            // a shared worker cannot start workers
            ModelUpdates.NoWorkers = true; await store.RemoveAsync(key); await store.PutAsync(key, new MemoryStream(bytes)); seen = new(); got = await source.HashStoredAsync(repo, file, seen);
            if (got != want || seen.Last != bytes.Length || seen.Count < 6) throw new Exception($"without a worker: {got ?? "nothing"} instead of {want}, {seen.Count} reports, the last of {seen.Last} bytes");
        }
        finally
        {
            ModelsHost.AnswerInstead = before; ModelUpdates.HashPartBytes = partWas; ModelUpdates.NoWorkers = false; ModelsHost.AskAgain(repo, "main"); try { await store.RemoveAsync(key); } catch { }
            cache?.Dispose(); http?.Dispose(); if (!OperatingSystem.IsBrowser()) try { Directory.Delete(Path.Combine(AppContext.BaseDirectory, dir), true); } catch { }
        }
    });

    /// <summary>Small files have no sha256 at Hugging Face: a stored one is compared by git's hash, with or without a record of its own; a mirrored one that differs may be the newer one, so that stays unknown.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task ModelUpdates_ASmallFile_IsComparedByGitsHash() => await RunPureTest(async () =>
    {
        const string repo = "spawndev-tests/small", file = "tokenizer.json"; byte[] kept = System.Text.Encoding.ASCII.GetBytes("hello\n"); const string Hello = "ce013625030ba8dba906f756967f9e9ca394464a";      // git hash-object of "hello\n"
        if (ModelUpdates.GitHash(kept) != Hello) throw new Exception($"git's hash: {ModelUpdates.GitHash(kept)}");
        var before = ModelsHost.AnswerInstead; string published = Hello, more = "";
        try
        {
            ModelsHost.AnswerInstead = url => !url.Contains(repo) ? before?.Invoke(url) : url.EndsWith("/mirror-manifest.json") ? new(HttpStatusCode.OK) { Content = new StringContent($"{{\"revision\":\"r\",\"files\":[{{\"name\":\"{file}\",\"size\":7,\"sha256\":\"{new string('a', 64)}\"}}]}}") }
                : new(HttpStatusCode.OK) { Content = new StringContent($"[{{\"type\":\"file\",\"path\":\"{file}\",\"oid\":\"{published}\",\"size\":6{more},\"lastCommit\":{{\"id\":\"1\",\"date\":\"2026-12-27T20:10:55.000Z\"}}}}]") };
            async Task Is(string what, ModelFileState want, string? recorded = null, bool mirrored = false, byte[]? bytes = null, bool stored = true)
            {
                var got = (await ModelUpdates.CheckAsync(repo, new[] { file }, "main", _ => Task.FromResult(recorded), _ => Task.FromResult(mirrored), default, _ => Task.FromResult<Stream?>(stored ? new MemoryStream(bytes ?? kept) : null)))[0];
                if (got.State != want || (want == ModelFileState.Unknown) != (got.Why != null) || want != ModelFileState.Unknown && (got.PublishedBytes != 6 || got.PublishedAt?.Day != 27)) throw new Exception($"{what}: {got}, expected {want}");
            }
            string other = new('c', 64);
            await Is("the same bytes, no record", ModelFileState.Same); await Is("the same bytes, recorded", ModelFileState.Same, other); await Is("the same bytes, mirrored", ModelFileState.Same, other, true);
            await Is("other bytes", ModelFileState.Newer, bytes: new byte[6]); await Is("other bytes, mirrored", ModelFileState.Unknown, other, true, new byte[6]); await Is("not stored", ModelFileState.Unknown, stored: false);
            published = new string('1', 40); await Is("replaced", ModelFileState.Newer, other);
            more = $",\"lfs\":{{\"oid\":\"{other}\",\"size\":6}}"; published = Hello; await Is("a large file is compared by its sha256 only", ModelFileState.Unknown);
        }
        finally { ModelsHost.AnswerInstead = before; ModelsHost.AskAgain(repo, "main"); }
    });

    private sealed class ReportedBytes : IProgress<long> { public int Count; public long Last; public void Report(long value) { Count++; Last = value; } }
}
