using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A file of the user as an entry of the cache (<see cref="OpfsModelCache.LinkAsync"/>): found, listed, opened through the hub source without a request (the repository does not exist), read front to back, in ranges (with sync handles,
    /// and without, as for a real file of the user, which has none) and by the hash's way, by another cache object too; it uses none of the cache's space and no trim ends it; changed, gone and linked again say what they are; removing and
    /// clearing leave the file. The files are in the origin's own storage: a test cannot answer the browser's file dialog, so the question for permission is not in here.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_ALinkedFile_IsReadWhereItIs() => await RunTest(async accelerator =>
    {
        const string Repo = "nobody/there-is-no-such-repository", Name = "models/of=the user.gguf"; const int Size = 1_000_003;
        void Must(bool ok, string what) { if (!ok) throw new Exception(what); }
        using var cache = await RangeTestCache("ilgpu-ml-test-linked", 100_000);
        using var navigator = RequireBrowserRuntime().Get<Navigator>("navigator"); using var storage = navigator.Storage; using var root = await storage.GetDirectory();
        using var folder = await root.GetDirectoryHandle("ilgpu-ml-test-users-folder", create: true);
        var bytes = new byte[Size]; new Random(11).NextBytes(bytes);
        async Task<FileSystemFileHandle> Write(string name, byte[] what)
        {
            var h = await folder.GetFileHandle(name, create: true);
            await using var w = await OPFSFileWriter.Create(folder, name); using var js = new Uint8Array(what); await w.Write(js, 0); await w.CloseAsync(); return h;
        }
        async Task<ModelLinkFault> Fault(Func<Task> call, string what)
        {
            try { await call(); } catch (ModelLinkException e) { Must(e.InnerException == null && !OpfsModelCache.IsStorageGone(e), $"{what}: taken for a lost cache"); return e.Fault; }
            throw new Exception($"{what}: no ModelLinkException");
        }
        bool syncWas = OPFSRangeReader.SyncAccessEnabled;
        try
        {
            using var file = await Write("model.gguf", bytes); using var hub = new HubModelSource(cache, GetHttpClient());
            string key = hub.CacheKey(Repo, Name), sha = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes)).ToLowerInvariant();
            await cache.PutAsync("own", new MemoryStream(bytes, 0, 1000)); long before = await cache.GetCacheSizeAsync();
            try { await cache.LinkAsync("own", file); throw new Exception("a link took the place of stored bytes"); } catch (InvalidOperationException) { }
            await cache.LinkAsync(key, file, HuggingFaceClient.GetDownloadUrl(Repo, Name), sha);

            long more = await cache.GetCacheSizeAsync() - before; Must(more is > 0 and < 2000, $"the link takes {more} bytes of the cache");
            Must(await cache.IsCompleteAsync(key) && await cache.CheckLinkAsync(key) == null && await cache.CheckLinkAsync("own") == null, "the link is not there, or has a fault");
            var state = await cache.GetStateAsync(key); Must(state.Complete && state.BytesWritten == Size, $"state: {state}");
            var listed = await cache.ListAsync(); Must(listed.Count == 2 && listed.Single(e => e.Key == key) is { SizeBytes: Size, Complete: true, LinkedFile: "model.gguf" } && listed.Single(e => e.Key == "own").LinkedFile == null, "listed: " + string.Join(", ", listed));
            var hubs = await hub.ListCachedFilesAsync(); Must(hubs.Count == 1 && hubs[0].Repo == Repo && hubs[0].File == Name && hubs[0].LinkedFile == "model.gguf" && hubs[0].ContentId == "sha256:" + sha, "of the hub: " + string.Join(", ", hubs));

            // another cache object, as another tab or worker has it
            using var other = new OpfsModelCache(RequireBrowserRuntime()) { CacheDirectoryName = cache.CacheDirectoryName, PartBytes = cache.PartBytes }; using var otherHub = new HubModelSource(other, GetHttpClient());
            foreach (bool sync in new[] { true, false })
            {
                OPFSRangeReader.SyncAccessEnabled = sync; await using var s = await otherHub.OpenAsync(Repo, Name); var all = new MemoryStream(); await s.CopyToAsync(all); Must(all.ToArray().AsSpan().SequenceEqual(bytes), "other bytes, front to back");
                long[] at = [Size - 72, 0, 99_990, 500_000]; using var got = await ((IRangeReadStream)s).ReadRangesAsync(at, 72) ?? throw new Exception("no ranges"); CheckShared(got, sync, "a linked file");
                Must(got.ReadBytes().AsSpan().SequenceEqual(at.SelectMany(o => bytes.AsSpan((int)o, 72).ToArray()).ToArray()), $"other bytes in ranges, sync handles {sync}");
            }
            using (var part = await cache.ReadStoredAsync(key, 123_456, 1000)) Must(part.ReadBytes().AsSpan().SequenceEqual(bytes.AsSpan(123_456, 1000)), "other bytes at the hash's way");
            Must(await cache.ComputeSha256Async(key) == sha, "another sha256");

            await cache.TrimAsync(0); Must(await cache.IsCompleteAsync(key) && !await cache.IsCompleteAsync("own"), "a trim to nothing: the link has to stay, the stored file to go");
            try { await using var w = await cache.OpenWriteAsync(key, 0); throw new Exception("a download writes over a link"); } catch (InvalidOperationException) { }

            bytes[5] ^= 1; using (await Write("model.gguf", bytes[..^1])) { }
            Must(await Fault(async () => (await hub.OpenAsync(Repo, Name)).Dispose(), "changed") == ModelLinkFault.Changed && await cache.CheckLinkAsync(key) == ModelLinkFault.Changed, "a changed file is not called changed");
            await cache.LinkAsync(key, file); await using (var s = await hub.OpenAsync(Repo, Name)) Must(s.Length == Size - 1, "linked again: another size");
            await folder.RemoveEntry("model.gguf");
            Must(await Fault(async () => (await hub.OpenAsync(Repo, Name)).Dispose(), "gone") == ModelLinkFault.Gone && await cache.IsCompleteAsync(key), "a deleted file is not called gone, or the link went with it");

            // a file without a repository: found while it is linked, and otherwise nobody is asked for it
            const string Own = UserFiles.Prefix + "3f2a"; using (var h = await Write("plain.gguf", bytes)) await cache.LinkAsync(hub.CacheKey(Own, "plain.gguf"), h);
            async Task Questions(bool linked)
            {
                Must(await hub.GetSizeAsync(Own, "plain.gguf") == (linked ? (long?)Size : null) && await hub.GetContentIdAsync(Own, "plain.gguf") == null, $"size or content id, linked {linked}");
                Must((await hub.CheckForUpdatesAsync(Own, ["plain.gguf"])) is [{ State: ModelFileState.Unknown }], $"a newer version, linked {linked}"); Must(!(await hub.ListCachedFilesAsync()).Any(f => UserFiles.Is(f.Repo)), "named among what others may know");
            }
            using (var performance = RequireBrowserRuntime().Get<Performance>("performance"))
            {
                int Requests() { return performance.JSRef!.Call<string, PerformanceEntry[]>("getEntriesByType", "resource").Count(e => { using (e) return e.Name.Contains("user-file", StringComparison.Ordinal) || e.Name.Contains("plain.gguf", StringComparison.Ordinal); }); }
                performance.JSRef!.CallVoid("clearResourceTimings");      // it holds 250 entries and then no more
                await Questions(true); await using (var s = await hub.OpenAsync(Own, "plain.gguf")) Must(s.Length == Size, "a file without a repository: another size");
                await cache.RemoveAsync(hub.CacheKey(Own, "plain.gguf")); await Questions(false);
                Must(await Fault(async () => (await hub.OpenAsync(Own, "plain.gguf")).Dispose(), "not linked") == ModelLinkFault.Gone, "not linked: another fault");
                try { HuggingFaceClient.GetDownloadUrl(Own, "plain.gguf"); throw new Exception("an address for a file of the user"); } catch (InvalidOperationException e) { Must(!e.Message.Contains("3f2a"), "the name is in the error"); }
                Must(Requests() == 0, "the name of a user's file went out");
            }

            using var second = await Write("second.gguf", bytes); await cache.LinkAsync(key, second); await using (var open = await cache.OpenCachedAsync(key)) Must(await cache.UnlinkAsync(key), "not unlinked");
            Must(!await cache.IsCompleteAsync(key) && await cache.OpenCachedAsync(key) == null && !await cache.UnlinkAsync(key) && (await cache.ListLinkedAsync()).Count == 0, "the link is still there");
            await cache.LinkAsync("a", second); await cache.LinkAsync("b", second); await cache.ClearAllAsync(); Must((await cache.ListAsync()).Count == 0, "links outlive ClearAllAsync");
            Must(await second.GetSize() == Size, "the user's file was touched");
        }
        finally { OPFSRangeReader.SyncAccessEnabled = syncWas; await cache.ClearAllAsync(); try { await root.RemoveEntry("ilgpu-ml-test-users-folder", recursive: true); } catch { /* the next run begins with it */ } }
    });
}
